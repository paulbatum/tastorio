//! Seed-agnostic build blocks placed on `Sites`: steam power with labs and assemblers, a self-feeding burner coal
//! loop, and a row of stone furnaces.
//!
//! Each finder returns entity placements plus one clear `stand` point from which the
//! character reaches every entity (`reach_distance - REACH_MARGIN` to the entity's position). Positions are entity
//! centres, as in Factorio: 2x2 entities sit on tile corners, odd-sized ones on tile centres.

use anyhow::{Result, bail};
use rustc_hash::FxHashSet;

use crate::sites::{WalkMap, at, box_tiles, cmp_key, cmp_point, dist, footprint};
use crate::types::{
    Box2D, CoalLoop, Direction, EntityPlacement, EntityProto, FurnaceRow, Point, PowerLabBlock, Prototypes, SeedMap,
    Sites, Tile,
};

pub const REACH_MARGIN: f64 = 0.6;
pub const STAND_TRIES: usize = 12;
/// Power chain in the frame of a pump facing north (water to its north), as offsets from the pump for side
/// s = +-1: the pump outputs south into the boiler's water input; the boiler's steam output feeds the engine.
const BOILER_OFFSET: (f64, f64) = (0.5, 2.0);
const ENGINE_OFFSET: (f64, f64) = (4.0, 2.0);
const INLAND_OFFSET: (f64, f64) = (3.0, 6.0);
/// Whether an inserter facing `d` picks up and drops at its prototype vectors turned opposite to `d`. Measured
/// headless: a north-facing inserter picks up at `pickup_position` (north) and drops at `insert_position` (south),
/// so the vectors turn with the direction itself.
pub const INSERTER_DIR_FLIP: bool = false;
pub const FURNACE_SEARCH_RADIUS: i32 = 32;

/// Tiles (as centre offsets, pump facing north) that must be water: offshore-pump's second buildability rule.
fn pump_water() -> impl Iterator<Item = Point> {
    [-1.0, 0.0, 1.0].into_iter().flat_map(|dx| [-2.0, -1.0].into_iter().map(move |dy| Point::new(dx, dy)))
}

/// One coal loop layout: (drill corner offset, direction) per drill.
type LoopTemplate = Vec<((i32, i32), Direction)>;

/// Self-feeding burner drill cycles: each drill feeds the next and the last the first.
fn coal_loops(size: usize) -> Option<Vec<LoopTemplate>> {
    use Direction::*;
    match size {
        2 => Some(vec![vec![((0, 0), East), ((2, 0), West)], vec![((0, 0), South), ((0, 2), North)]]),
        4 => Some(vec![
            vec![((0, 0), East), ((2, 0), South), ((2, 2), West), ((0, 2), North)],
            vec![((0, 0), South), ((0, 2), East), ((2, 2), North), ((2, 0), West)],
        ]),
        _ => None,
    }
}

fn placement(item: &str, position: Point, direction: Option<Direction>) -> EntityPlacement {
    EntityPlacement { item: item.to_string(), position, direction }
}

/// `offset` rotated clockwise from north to `direction` (y points south).
pub fn turn(offset: Point, direction: Option<Direction>) -> Point {
    let (mut x, mut y) = (offset.x, offset.y);
    for _ in 0..direction.unwrap_or_default().quarter_turns() {
        (x, y) = (-y, x);
    }
    Point::new(x, y)
}

pub fn shift(point: Point, offset: Point) -> Point {
    Point::new(point.x + offset.x, point.y + offset.y)
}

/// `box` rotated clockwise from north to `direction` (see `validator::rotate`).
pub fn rotate(b: Box2D, direction: Option<Direction>) -> Box2D {
    let mut corners = [b.left_top, b.right_bottom];
    for _ in 0..direction.unwrap_or_default().quarter_turns() {
        corners = corners.map(|c| Point::new(-c.y, c.x));
    }
    Box2D::new(
        corners[0].x.min(corners[1].x),
        corners[0].y.min(corners[1].y),
        corners[0].x.max(corners[1].x),
        corners[0].y.max(corners[1].y),
    )
}

pub fn overlaps(a: Box2D, b: Box2D) -> bool {
    a.left_top.x < b.right_bottom.x
        && b.left_top.x < a.right_bottom.x
        && a.left_top.y < b.right_bottom.y
        && b.left_top.y < a.right_bottom.y
}

/// The entity an item places (Prototypes.placed_entity).
fn placed_entity<'p>(item: &str, prototypes: &'p Prototypes) -> &'p EntityProto {
    prototypes
        .items
        .get(item)
        .and_then(|i| i.place_result.as_ref())
        .and_then(|name| prototypes.entities.get(name))
        .unwrap_or_else(|| panic!("item {item:?} places no known entity"))
}

pub fn collision(p: &EntityPlacement, prototypes: &Prototypes) -> Box2D {
    at(rotate(placed_entity(&p.item, prototypes).collision_box, p.direction), p.position)
}

pub fn placement_tiles(p: &EntityPlacement, prototypes: &Prototypes) -> Vec<Tile> {
    box_tiles(collision(p, prototypes))
}

pub fn occupied<'a>(
    placements: impl IntoIterator<Item = &'a EntityPlacement>,
    prototypes: &Prototypes,
) -> FxHashSet<Tile> {
    placements.into_iter().flat_map(|p| placement_tiles(p, prototypes)).collect()
}

/// The tile a mining drill drops its output on.
pub fn drill_output(drill: &EntityPlacement, prototypes: &Prototypes) -> Tile {
    let entity = placed_entity(&drill.item, prototypes);
    let v = &prototypes.raw[&entity.kind][&entity.name]["vector_to_place_result"];
    let offset = Point::new(v[0].as_f64().expect("vector_to_place_result"), v[1].as_f64().expect("vector_to_place_result"));
    Tile::containing(shift(drill.position, turn(offset, drill.direction)))
}

fn reach(prototypes: &Prototypes) -> f64 {
    prototypes.character.reach_distance - REACH_MARGIN
}

fn pole_value(prototypes: &Prototypes, key: &str) -> f64 {
    prototypes.raw["electric-pole"]["small-electric-pole"][key].as_f64().unwrap_or_else(|| panic!("small-electric-pole {key}"))
}

fn supply(pole: Point, r: f64) -> Box2D {
    Box2D::new(pole.x - r, pole.y - r, pole.x + r, pole.y + r)
}

fn rotated(direction: Direction, quarter_turns: u8) -> Direction {
    Direction::ALL[((direction.quarter_turns() + quarter_turns) % 4) as usize]
}

type Chain = ([EntityPlacement; 3], FxHashSet<Tile>, Point);

/// Pump, boiler, and engine placements whose pump sits on shoreline tile `tile`, with the land point to stand near.
fn power_chains_at(tile: Tile, sites: &Sites, water: &FxHashSet<Tile>, prototypes: &Prototypes) -> Vec<Chain> {
    let mut out = Vec::new();
    let pump_at = tile.centre();
    for direction in Direction::ALL {
        let dir = Some(direction);
        if !pump_water().all(|o| water.contains(&Tile::containing(shift(pump_at, turn(o, dir))))) {
            continue;
        }
        let pump = placement("offshore-pump", pump_at, dir);
        let pump_tiles: FxHashSet<Tile> = placement_tiles(&pump, prototypes).into_iter().collect();
        // obstacles = blocked - water
        if pump_tiles.iter().any(|t| sites.blocked.contains(t) && !water.contains(t)) {
            continue;
        }
        for side in [1.0, -1.0] {
            let boiler_turns = if side > 0.0 { 1 } else { 3 }; // (index + 2 - side) % 4
            let boiler = placement(
                "boiler",
                shift(pump_at, turn(Point::new(BOILER_OFFSET.0 * side, BOILER_OFFSET.1), dir)),
                Some(rotated(direction, boiler_turns)),
            );
            let engine = placement(
                "steam-engine",
                shift(pump_at, turn(Point::new(ENGINE_OFFSET.0 * side, ENGINE_OFFSET.1), dir)),
                Some(rotated(direction, 1)),
            );
            let mut tiles = placement_tiles(&boiler, prototypes);
            tiles.extend(placement_tiles(&engine, prototypes));
            if tiles.iter().any(|t| sites.blocked.contains(t) || pump_tiles.contains(t)) {
                continue;
            }
            let inland = shift(pump_at, turn(Point::new(INLAND_OFFSET.0 * side, INLAND_OFFSET.1), dir));
            let mut taken = pump_tiles.clone();
            taken.extend(tiles);
            out.push(([pump.clone(), boiler, engine], taken, inland));
        }
    }
    out
}

/// Greedily place `machines` (3x3) and small poles around `stand`, every machine powered from the engine.
fn electrify(
    chain: &[EntityPlacement; 3],
    taken: &FxHashSet<Tile>,
    stand: Point,
    machines: &[&str],
    sites: &Sites,
    prototypes: &Prototypes,
) -> Option<(Vec<EntityPlacement>, Vec<EntityPlacement>)> {
    let limit = reach(prototypes);
    let wire = pole_value(prototypes, "maximum_wire_distance");
    let supply_r = pole_value(prototypes, "supply_area_distance");
    let (sx, sy) = (stand.x.floor() as i32, stand.y.floor() as i32);
    // `sites.blocked` stays borrowed; `extra` holds everything this block adds.
    let mut extra: FxHashSet<Tile> = taken.clone();
    extra.insert(Tile::new(sx, sy));
    let is_blocked = |extra: &FxHashSet<Tile>, t: &Tile| sites.blocked.contains(t) || extra.contains(t);
    // Keep one clear exit corridor from `stand` so placed labs/poles never box the character in.
    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let ray: Vec<Tile> = (1..9).map(|k| Tile::new(sx + k * dx, sy + k * dy)).collect();
        if ray.iter().all(|t| !is_blocked(&extra, t)) {
            extra.extend(ray);
            break;
        }
    }
    let mut spots: Vec<Point> = Vec::new();
    for dx in (-limit).floor() as i32..limit.ceil() as i32 + 1 {
        for dy in (-limit).floor() as i32..limit.ceil() as i32 + 1 {
            let p = Point::new((sx + dx) as f64 + 0.5, (sy + dy) as f64 + 0.5);
            if dist(p, stand) <= limit {
                spots.push(p);
            }
        }
    }
    spots.sort_by(|a, b| dist(*a, stand).total_cmp(&dist(*b, stand)));
    let mut poles: Vec<Point> = Vec::new();

    let pole_for = |extra: &FxHashSet<Tile>, poles: &[Point], b: Box2D, also: &FxHashSet<Tile>| -> Option<Point> {
        spots.iter().copied().find(|&spot| {
            let tile = Tile::containing(spot);
            !is_blocked(extra, &tile)
                && !also.contains(&tile)
                && overlaps(supply(spot, supply_r), b)
                && (poles.is_empty() || poles.iter().any(|p| dist(spot, *p) <= wire))
        })
    };

    let first = pole_for(&extra, &poles, collision(&chain[2], prototypes), &FxHashSet::default())?;
    poles.push(first);
    extra.insert(Tile::containing(first));
    let mut placed = Vec::new();
    for item in machines {
        let mut choice: Option<(EntityPlacement, FxHashSet<Tile>, Option<Point>)> = None;
        for &spot in &spots {
            let machine = placement(item, spot, None);
            let tiles: FxHashSet<Tile> = placement_tiles(&machine, prototypes).into_iter().collect();
            if tiles.iter().any(|t| is_blocked(&extra, t)) {
                continue;
            }
            let b = collision(&machine, prototypes);
            if poles.iter().any(|p| overlaps(supply(*p, supply_r), b)) {
                choice = Some((machine, tiles, None));
                break;
            }
            if choice.is_none()
                && let Some(pole) = pole_for(&extra, &poles, b, &tiles)
            {
                choice = Some((machine, tiles, Some(pole)));
            }
        }
        let (machine, tiles, pole) = choice?;
        placed.push(machine);
        extra.extend(tiles);
        if let Some(pole) = pole {
            poles.push(pole);
            extra.insert(Tile::containing(pole));
        }
    }
    Some((poles.into_iter().map(|p| placement("small-electric-pole", p, None)).collect(), placed))
}

/// Offshore pump, boiler, and steam engine on the shoreline nearest spawn, powering labs and assemblers.
pub fn find_power_lab_block(
    sites: &Sites,
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    num_labs: usize,
    num_assemblers: usize,
) -> Result<PowerLabBlock> {
    let water: FxHashSet<Tile> = seed_map.water_tiles.iter().map(|t| Tile::new(t.x, t.y)).collect();
    let limit = reach(prototypes);
    let machines: Vec<&str> =
        std::iter::repeat_n("lab", num_labs).chain(std::iter::repeat_n("assembling-machine-1", num_assemblers)).collect();
    let mut shore: Vec<Tile> = water
        .iter()
        .flat_map(|t| [(0, 1), (1, 0), (0, -1), (-1, 0)].map(|(dx, dy)| Tile::new(t.x + dx, t.y + dy)))
        .filter(|t| !water.contains(t))
        .collect::<FxHashSet<_>>()
        .into_iter()
        .collect();
    shore.sort_by(|a, b| dist(a.centre(), sites.spawn).total_cmp(&dist(b.centre(), sites.spawn)).then(a.cmp(b)));
    for tile in shore {
        if sites.blocked.contains(&tile) {
            continue;
        }
        for (chain, taken, inland) in power_chains_at(tile, sites, &water, prototypes) {
            let mut stands = Vec::new();
            let (ix, iy) = (inland.x.floor() as i32, inland.y.floor() as i32);
            for dx in -10..=10 {
                for dy in -10..=10 {
                    let t = Tile::new(ix + dx, iy + dy);
                    let point = t.centre();
                    if !sites.blocked.contains(&t)
                        && !taken.contains(&t)
                        && sites.clear(point)
                        && chain.iter().all(|e| dist(point, e.position) <= limit)
                    {
                        stands.push(point);
                    }
                }
            }
            stands.sort_by(|a, b| dist(*a, inland).total_cmp(&dist(*b, inland)));
            for &stand in stands.iter().take(STAND_TRIES) {
                if let Some((poles, mut placed)) = electrify(&chain, &taken, stand, &machines, sites, prototypes) {
                    let assemblers = placed.split_off(num_labs.min(placed.len()));
                    let [pump, boiler, engine] = chain;
                    return Ok(PowerLabBlock {
                        pump,
                        boiler,
                        engine,
                        poles,
                        labs: placed,
                        assemblers,
                        stand,
                        distance: dist(stand, sites.spawn),
                    });
                }
            }
        }
    }
    bail!("no shoreline fits a power block with {num_labs} labs and {num_assemblers} assemblers")
}

/// `size` burner drills on coal nearest spawn, each dropping coal into the next one's fuel slot.
pub fn find_coal_loop(sites: &Sites, seed_map: &SeedMap, prototypes: &Prototypes, size: usize) -> Result<CoalLoop> {
    let Some(templates) = coal_loops(size) else { bail!("coal loops have 2 or 4 drills, not {size}") };
    let coal: FxHashSet<Tile> = seed_map
        .resources
        .iter()
        .filter(|r| r.name == "coal")
        .map(|r| Tile::containing(Point::new(r.x, r.y)))
        .collect();
    let limit = reach(prototypes);
    let mut ordered: Vec<Tile> = coal.iter().copied().collect();
    ordered.sort_by(|a, b| dist(a.centre(), sites.spawn).total_cmp(&dist(b.centre(), sites.spawn)).then(a.cmp(b)));
    for t in ordered {
        for template in &templates {
            let drills: Vec<EntityPlacement> = template
                .iter()
                .map(|&((dx, dy), d)| {
                    placement("burner-mining-drill", Point::new((t.x + 1 + dx) as f64, (t.y + 1 + dy) as f64), Some(d))
                })
                .collect();
            let tiles: FxHashSet<Tile> = drills.iter().flat_map(|d| footprint(d.position)).collect();
            if tiles.iter().any(|t| !coal.contains(t) || sites.blocked.contains(t)) {
                continue;
            }
            let (x0, x1) = (tiles.iter().map(|t| t.x).min().unwrap(), tiles.iter().map(|t| t.x).max().unwrap());
            let (y0, y1) = (tiles.iter().map(|t| t.y).min().unwrap(), tiles.iter().map(|t| t.y).max().unwrap());
            let mut best: Option<Point> = None;
            for tx in x0 - 1..x1 + 2 {
                for ty in y0 - 1..y1 + 2 {
                    let tile = Tile::new(tx, ty);
                    if tiles.contains(&tile) {
                        continue;
                    }
                    let p = tile.centre();
                    if !sites.clear(p) || !drills.iter().all(|d| dist(p, d.position) <= limit) {
                        continue;
                    }
                    let key = (dist(p, sites.spawn), p);
                    if best.is_none_or(|b| cmp_key(key, (dist(b, sites.spawn), b)).is_lt()) {
                        best = Some(p);
                    }
                }
            }
            if let Some(stand) = best {
                return Ok(CoalLoop { drills, stand, distance: dist(stand, sites.spawn) });
            }
        }
    }
    bail!("no coal fits a {size}-drill loop")
}

/// Furnace corner positions along the aisle through `stand`: one side, the other, then both sides.
fn furnace_rows(stand: Tile, count: i32) -> Vec<Vec<(i32, i32)>> {
    let (sx, sy) = (stand.x, stand.y);
    let mut rows = Vec::with_capacity(6);
    for horizontal in [true, false] {
        let sides: Vec<Vec<(i32, i32)>> = [-1, 2]
            .into_iter()
            .map(|side| {
                (-count..=count)
                    .map(|i| if horizontal { (sx + 2 * i, sy + side) } else { (sx + side, sy + 2 * i) })
                    .collect()
            })
            .collect();
        let both: Vec<(i32, i32)> = sides[0].iter().chain(&sides[1]).copied().collect();
        rows.extend(sides);
        rows.push(both);
    }
    rows
}

/// `count` stone furnaces along an aisle nearest `near`, all reachable from one stand in the aisle, and with the
/// stand still reachable on foot from spawn once the furnaces are built.
pub fn find_furnace_row(
    sites: &Sites,
    prototypes: &Prototypes,
    near: Point,
    count: usize,
    avoid: Option<&FxHashSet<Tile>>,
) -> Result<FurnaceRow> {
    let empty = FxHashSet::default();
    let avoid = avoid.unwrap_or(&empty);
    let is_blocked = |t: &Tile| sites.blocked.contains(t) || avoid.contains(t);
    let limit = reach(prototypes);
    let (nx, ny) = (near.x.floor() as i32, near.y.floor() as i32);
    let mut tiles: Vec<Tile> = Vec::new();
    for dx in -FURNACE_SEARCH_RADIUS..=FURNACE_SEARCH_RADIUS {
        for dy in -FURNACE_SEARCH_RADIUS..=FURNACE_SEARCH_RADIUS {
            tiles.push(Tile::new(nx + dx, ny + dy));
        }
    }
    tiles.sort_by(|a, b| dist(a.centre(), near).total_cmp(&dist(b.centre(), near)).then(a.cmp(b)));
    for tile in tiles {
        let stand = tile.centre();
        if is_blocked(&tile) || !sites.clear(stand) {
            continue;
        }
        for row in furnace_rows(tile, count as i32) {
            let mut slots: Vec<Point> = row
                .iter()
                .map(|&(x, y)| Point::new(x as f64, y as f64))
                .filter(|&p| dist(p, stand) <= limit && !footprint(p).iter().any(&is_blocked))
                .collect();
            if slots.len() < count {
                continue;
            }
            slots.sort_by(|a, b| cmp_key((dist(*a, stand), *a), (dist(*b, stand), *b)));
            slots.truncate(count);
            slots.sort_by(|a, b| cmp_point(*a, *b));
            let furnaces: Vec<EntityPlacement> = slots.iter().map(|&p| placement("stone-furnace", p, None)).collect();
            let built = occupied(&furnaces, prototypes);
            let after = WalkMap::new(vec![&sites.walk_blocked, avoid, &built]);
            if !after.clear(sites.spawn) {
                continue;
            }
            let Ok(route) = after.route(sites.spawn, stand) else { continue };
            let mut prev = sites.spawn;
            let walkable = route.iter().all(|&p| after.walkable(std::mem::replace(&mut prev, p), p));
            if walkable {
                return Ok(FurnaceRow { furnaces, stand });
            }
        }
    }
    bail!("no room for {count} furnaces near ({}, {})", near.x, near.y)
}

#[derive(Debug, Clone, PartialEq)]
pub struct PowerChain {
    pub pump: EntityPlacement,
    pub boiler: EntityPlacement,
    pub engines: [EntityPlacement; 2],
    pub inserter: EntityPlacement,
    pub chest: EntityPlacement,
}

impl PowerChain {
    pub fn entities(&self) -> [&EntityPlacement; 6] {
        [&self.pump, &self.boiler, &self.engines[0], &self.engines[1], &self.inserter, &self.chest]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PowerBlock {
    pub chains: Vec<PowerChain>,
    pub stand: Point,
    pub tiles: FxHashSet<Tile>,
}

#[derive(Debug, Clone, Copy)]
pub struct PowerSpec {
    pub chains: usize,
}

const ENGINE2_OFFSET: (f64, f64) = (9.0, 2.0);
const FEED_CANDIDATES: [f64; 3] = [2.0, 1.0, 3.0];

fn nearby_tiles(near: Point, radius: i32) -> Vec<Tile> {
    let origin = Tile::containing(near);
    let mut tiles: Vec<_> = (-radius..=radius)
        .flat_map(|dx| (-radius..=radius).map(move |dy| Tile::new(origin.x + dx, origin.y + dy)))
        .filter(|t| dist(t.centre(), near) <= radius as f64)
        .collect();
    tiles.sort_by(|a, b| dist(a.centre(), near).total_cmp(&dist(b.centre(), near)).then(a.cmp(b)));
    tiles
}

fn fuelled_chain(
    base: [EntityPlacement; 3],
    taken: FxHashSet<Tile>,
    sites: &Sites,
    p: &Prototypes,
    avoid: &FxHashSet<Tile>,
) -> Option<PowerChain> {
    let [pump, boiler, engine] = base;
    if !taken.is_disjoint(avoid) {
        return None;
    }
    let dir = pump.direction?;
    let side = if boiler.direction == Some(rotated(dir, 1)) { 1.0 } else { -1.0 };
    let local = |x, y| shift(pump.position, turn(Point::new(x * side, y), Some(dir)));
    let second = placement("steam-engine", local(ENGINE2_OFFSET.0, ENGINE2_OFFSET.1), engine.direction);
    let free = |t: &Tile| !sites.blocked.contains(t) && !avoid.contains(t) && !taken.contains(t);
    let second_tiles = placement_tiles(&second, p);
    if !second_tiles.iter().all(free) {
        return None;
    }

    let pickup = rotated(dir, if side > 0.0 { 3 } else { 1 });
    let facing = if INSERTER_DIR_FLIP { rotated(pickup, 2) } else { pickup };
    let boiler_box = collision(&boiler, p);
    for y in FEED_CANDIDATES {
        let inserter = placement("burner-inserter", local(-1.0, y), Some(facing));
        let chest = placement("iron-chest", local(-2.0, y), None);
        let drop = shift(inserter.position, turn(Point::new(0.0, 1.2), Some(pickup)));
        if drop.x < boiler_box.left_top.x
            || drop.x > boiler_box.right_bottom.x
            || drop.y < boiler_box.left_top.y
            || drop.y > boiler_box.right_bottom.y
        {
            continue;
        }
        if [inserter.position, chest.position]
            .map(Tile::containing)
            .iter()
            .all(|t| free(t) && !second_tiles.contains(t))
        {
            return Some(PowerChain { pump, boiler, engines: [engine, second], inserter, chest });
        }
    }
    None
}

/// A shore-based steam plant serviceable from one stand. The initial GOTLAP presets use one chain.
pub fn find_power_block(
    sites: &Sites,
    map: &SeedMap,
    p: &Prototypes,
    spec: &PowerSpec,
    anchor: Point,
    avoid: &FxHashSet<Tile>,
) -> Result<PowerBlock> {
    if spec.chains != 1 {
        bail!("expected one power chain, requested {}", spec.chains);
    }
    let water: FxHashSet<_> = map.water_tiles.iter().map(|t| Tile::new(t.x, t.y)).collect();
    let mut shore: Vec<_> = water
        .iter()
        .flat_map(|t| [(0, 1), (0, -1), (1, 0), (-1, 0)].map(|(dx, dy)| Tile::new(t.x + dx, t.y + dy)))
        .filter(|t| !water.contains(t))
        .collect::<FxHashSet<_>>()
        .into_iter()
        .collect();
    shore.sort_by(|a, b| {
        dist(a.centre(), anchor)
            .total_cmp(&dist(b.centre(), anchor))
            .then_with(|| dist(a.centre(), sites.spawn).total_cmp(&dist(b.centre(), sites.spawn)))
            .then(a.cmp(b))
    });
    for tile in shore.into_iter().take(4000) {
        if sites.blocked.contains(&tile) || avoid.contains(&tile) {
            continue;
        }
        for (base, taken, inland) in power_chains_at(tile, sites, &water, p) {
            let Some(chain) = fuelled_chain(base, taken, sites, p, avoid) else { continue };
            let tiles = occupied(chain.entities(), p);
            let stands = nearby_tiles(inland, 15)
                .into_iter()
                .filter(|t| {
                    !sites.blocked.contains(t)
                        && !avoid.contains(t)
                        && !tiles.contains(t)
                        && sites.clear(t.centre())
                        && chain.entities().iter().all(|e| dist(e.position, t.centre()) <= reach(p))
                })
                .map(|t| t.centre())
                .take(STAND_TRIES)
                .collect::<Vec<_>>();
            let mut block = PowerBlock { chains: vec![chain], stand: inland, tiles };
            for stand in stands {
                block.stand = stand;
                if block.first_pole(sites, p, avoid).is_ok() {
                    return Ok(block);
                }
            }
        }
    }
    bail!("no shore near {anchor:?} fits a fuelled two-engine chain")
}

impl PowerBlock {
    /// The starting pole for the first cell link. Prefer the outboard engine, then the inboard engine.
    pub fn first_pole(&self, sites: &Sites, p: &Prototypes, avoid: &FxHashSet<Tile>) -> Result<EntityPlacement> {
        let spots = nearby_tiles(self.stand, reach(p).ceil() as i32);
        let radius = pole_value(p, "supply_area_distance");
        for engine in self.chains.iter().flat_map(|c| c.engines.iter().rev()) {
            let bounds = collision(engine, p);
            if let Some(tile) = spots.iter().find(|t| {
                t.centre() != self.stand
                    && dist(t.centre(), self.stand) <= reach(p)
                    && !self.tiles.contains(t)
                    && !sites.blocked.contains(t)
                    && !avoid.contains(t)
                    && overlaps(supply(t.centre(), radius), bounds)
            }) {
                return Ok(placement("small-electric-pole", tile.centre(), None));
            }
        }
        bail!("no clear pole supplies the engines")
    }
}

/// Return up to `count` loops. A conflicting opening makes the candidate infeasible.
pub fn find_coal_loops(
    sites: &Sites,
    map: &SeedMap,
    p: &Prototypes,
    size: usize,
    count: usize,
    avoid: &FxHashSet<Tile>,
) -> Vec<CoalLoop> {
    if count == 0 {
        return Vec::new();
    }
    let mut remaining = sites.clone();
    remaining.blocked.extend(avoid);
    remaining.walk_blocked.extend(avoid);
    let mut loops = Vec::new();
    for i in 0..count {
        let available = if i == 0 { sites } else { &remaining };
        let found = find_coal_loop(available, map, p, size)
            .or_else(|e| if size == 4 { find_coal_loop(available, map, p, 2) } else { Err(e) });
        let Ok(found) = found else { break };
        let mut tiles = occupied(&found.drills, p);
        tiles.insert(Tile::containing(found.stand));
        if !tiles.is_disjoint(avoid) {
            break;
        }
        remaining.blocked.extend(&tiles);
        remaining.walk_blocked.extend(tiles);
        loops.push(found);
    }
    loops
}

#[derive(Debug, Clone, PartialEq)]
pub struct MachineCell {
    pub stand: Point,
    pub slots: Vec<Point>,
    pub poles: Vec<EntityPlacement>,
    /// Keep these tiles free of construction, but walkable during routing.
    pub exit_corridor: Vec<Tile>,
}

impl MachineCell {
    pub fn reserved_tiles(&self) -> FxHashSet<Tile> {
        let mut tiles: FxHashSet<_> = self.exit_corridor.iter().copied().collect();
        tiles.insert(Tile::containing(self.stand));
        tiles.extend(self.poles.iter().map(|e| Tile::containing(e.position)));
        tiles.extend(self.slots.iter().flat_map(|&s| box_tiles(supply(s, 1.5))));
        tiles
    }
}

fn machine_cell(
    stand: Point,
    dir: Direction,
    sites: &Sites,
    p: &Prototypes,
    avoid: &FxHashSet<Tile>,
) -> Option<MachineCell> {
    let local = |x: i32, y: i32| shift(stand, turn(Point::new(x as f64, y as f64), Some(dir)));
    let clear = |t: &Tile| !sites.blocked.contains(t) && !avoid.contains(t);
    let exit_corridor: Vec<_> = (-3..=-1)
        .flat_map(|y| (-1..=1).map(move |x| local(x, y)))
        .chain((-9..=-4).map(|y| local(0, y)))
        .map(Tile::containing)
        .collect();
    if !clear(&Tile::containing(stand)) || !exit_corridor.iter().all(clear) {
        return None;
    }
    let mut poles: Vec<EntityPlacement> = Vec::new();
    let wire = pole_value(p, "maximum_wire_distance");
    for x in [-9, -3, 3, 9] {
        let pos = [0, -1, 1].map(|dx| local(x + dx, 0)).into_iter().find(|&s| {
            clear(&Tile::containing(s))
                && dist(s, stand) <= reach(p)
                && poles.last().is_none_or(|prev| dist(prev.position, s) <= wire)
        })?;
        poles.push(placement("small-electric-pole", pos, None));
    }
    let radius = pole_value(p, "supply_area_distance");
    let mut slots = Vec::new();
    for y in [-2, 2] {
        for k in -3..=3 {
            if y == -2 && k == 0 {
                continue;
            }
            let pos = local(3 * k, y);
            let bounds = supply(pos, 1.5);
            if dist(pos, stand) <= reach(p)
                && box_tiles(bounds).iter().all(clear)
                && poles.iter().any(|pole| overlaps(supply(pole.position, radius), bounds))
            {
                slots.push(pos);
            }
        }
    }
    if slots.len() < 8 {
        return None;
    }
    slots.sort_by(|a, b| cmp_key((dist(*a, stand), *a), (dist(*b, stand), *b)));
    Some(MachineCell { stand, slots, poles, exit_corridor })
}

pub fn find_machine_cells(
    sites: &Sites,
    p: &Prototypes,
    near: Point,
    n_machines: usize,
    avoid: &FxHashSet<Tile>,
) -> Result<Vec<MachineCell>> {
    let mut cells = Vec::new();
    let mut remaining = n_machines;
    let mut reserved = avoid.clone();
    for tile in nearby_tiles(near, 40) {
        if remaining == 0 {
            break;
        }
        if let Some(cell) = [Direction::North, Direction::East]
            .into_iter()
            .find_map(|dir| machine_cell(tile.centre(), dir, sites, p, &reserved))
        {
            reserved.extend(cell.reserved_tiles());
            remaining = remaining.saturating_sub(cell.slots.len());
            cells.push(cell);
        }
    }
    if remaining > 0 {
        bail!("no room near {near:?} for the remaining {remaining} machines");
    }
    Ok(cells)
}

/// Intermediate poles between the nearest existing endpoints. An empty link can be checked
/// against direct wire reach; when no route fits, no partial chain is returned.
pub fn connect_poles(from: &[Point], to: &[Point], sites: &Sites, avoid: &FxHashSet<Tile>) -> Vec<EntityPlacement> {
    let Some((mut cur, goal)) = from
        .iter()
        .flat_map(|&a| to.iter().map(move |&b| (a, b)))
        .min_by(|(a, b), (c, d)| dist(*a, *b).total_cmp(&dist(*c, *d)))
    else {
        return Vec::new();
    };
    let mut links = Vec::new();
    while dist(cur, goal) > 7.5 {
        let d = dist(cur, goal);
        let ideal = Point::new(cur.x + (goal.x - cur.x) * 7.0 / d, cur.y + (goal.y - cur.y) * 7.0 / d);
        let centre = Tile::containing(ideal);
        let next = (-2..=2)
            .flat_map(|dx| (-2..=2).map(move |dy| Tile::new(centre.x + dx, centre.y + dy)))
            .filter(|t| !sites.blocked.contains(t) && !avoid.contains(t))
            .map(|t| t.centre())
            .filter(|&pt| dist(cur, pt) <= 7.0 && dist(pt, goal) < d)
            .min_by(|a, b| cmp_key((dist(*a, goal), *a), (dist(*b, goal), *b)));
        let Some(next) = next else { return Vec::new() };
        links.push(placement("small-electric-pole", next, None));
        cur = next;
    }
    links
}

/// Check the copper-wire component and the actual engine and machine collision boxes it supplies.
pub fn check_power_network(
    power: &PowerBlock,
    machines: &[EntityPlacement],
    poles: &[EntityPlacement],
    p: &Prototypes,
) -> bool {
    if poles.is_empty() {
        return false;
    }
    let wire = pole_value(p, "maximum_wire_distance");
    let radius = pole_value(p, "supply_area_distance");
    let supplied =
        |e: &EntityPlacement| poles.iter().any(|pole| overlaps(supply(pole.position, radius), collision(e, p)));
    if !power.chains.iter().flat_map(|c| &c.engines).any(supplied) || !machines.iter().all(supplied) {
        return false;
    }
    let mut seen = vec![false; poles.len()];
    seen[0] = true;
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        for (j, pole) in poles.iter().enumerate() {
            if !seen[j] && dist(poles[i].position, pole.position) <= wire {
                seen[j] = true;
                stack.push(j);
            }
        }
    }
    seen.into_iter().all(|s| s)
}

#[derive(Debug, Clone, PartialEq)]
pub struct RailSite {
    pub rails: [EntityPlacement; 2],
    pub loco: EntityPlacement,
    pub stand: Point,
}

/// Search the existing cell stands in order. Put construction-only reservations (cell stands and
/// exits) in `sites.blocked`, and occupied footprints in `avoid` so the exits remain walkable.
pub fn find_rail_site(sites: &Sites, p: &Prototypes, near: &[Point], avoid: &FxHashSet<Tile>) -> Result<RailSite> {
    let mut bounds = near.to_vec();
    bounds.push(sites.spawn);
    let connected = crate::sites::PoiRouter::grid(
        |t| sites.walk_blocked.contains(&t) || avoid.contains(&t),
        &bounds,
        48,
        crate::sites::WALK_SPEED,
    )
    .connected_walkable_from(sites.spawn);
    for &preferred in near {
        let origin = Tile::containing(preferred);
        let mut anchors: Vec<Point> = (-14..=15)
            .flat_map(|dx| (-14..=15).map(move |dy| (origin.x + dx, origin.y + dy)))
            .filter(|(x, y)| x % 2 != 0 && y % 2 != 0)
            .map(|(x, y)| Point::new(x as f64, y as f64))
            .filter(|&a| dist(a, preferred) <= 14.0)
            .collect();
        anchors.sort_by(|a, b| cmp_key((dist(*a, preferred), *a), (dist(*b, preferred), *b)));
        for anchor in anchors {
            for dir in [Direction::North, Direction::East] {
                let offset = if dir == Direction::North { Point::new(0.0, 1.0) } else { Point::new(1.0, 0.0) };
                let joint = shift(anchor, offset);
                let rails = [anchor, shift(joint, offset)].map(|pos| placement("rail", pos, Some(dir)));
                let loco = placement("locomotive", joint, Some(dir));
                let free = |t: &Tile| !sites.blocked.contains(t) && !avoid.contains(t);
                let ring = if dir == Direction::North {
                    Box2D::new(-2.0, -3.0, 2.0, 3.0)
                } else {
                    Box2D::new(-3.0, -2.0, 3.0, 2.0)
                };
                let loco_tiles = placement_tiles(&loco, p);
                if !box_tiles(at(ring, joint)).iter().all(free) || !loco_tiles.iter().all(free) {
                    continue;
                }
                let in_reach = |s: Point| {
                    !loco_tiles.contains(&Tile::containing(s))
                        && dist(joint, s) <= 9.0
                        && rails.iter().all(|r| dist(r.position, s) <= 9.0)
                };
                let stand = if connected.contains(&Tile::containing(preferred)) && sites.clear(preferred) && in_reach(preferred) {
                    Some(preferred)
                } else {
                    nearby_tiles(joint, 9)
                        .into_iter()
                        .map(|t| t.centre())
                        .filter(|&s| {
                            let tile = Tile::containing(s);
                            in_reach(s) && free(&tile) && connected.contains(&tile)
                        })
                        .min_by(|a, b| cmp_key((dist(*a, preferred), *a), (dist(*b, preferred), *b)))
                };
                if let Some(stand) = stand {
                    return Ok(RailSite { rails, loco, stand });
                }
            }
        }
    }
    bail!("no clear odd-grid rail pair reachable near {near:?}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sites::test_support::corpus;

    fn pt(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    #[test]
    fn turn_rotates_clockwise() {
        assert_eq!(turn(pt(1.0, 0.0), None), pt(1.0, 0.0));
        assert_eq!(turn(pt(0.0, -1.0), Some(Direction::East)), pt(1.0, 0.0));
        assert_eq!(turn(pt(0.0, -1.0), Some(Direction::South)), pt(0.0, 1.0));
        assert_eq!(turn(pt(0.0, -1.0), Some(Direction::West)), pt(-1.0, 0.0));
        assert_eq!(shift(pt(1.0, 2.0), pt(0.5, -0.5)), pt(1.5, 1.5));
    }

    #[test]
    fn rotate_box() {
        let b = Box2D::new(-0.6, -1.05, 0.6, 0.3);
        assert_eq!(rotate(b, Some(Direction::East)), Box2D::new(-0.3, -0.6, 1.05, 0.6));
        assert_eq!(rotate(b, Some(Direction::South)), Box2D::new(-0.6, -0.3, 0.6, 1.05));
        assert!(overlaps(Box2D::new(0.0, 0.0, 1.0, 1.0), Box2D::new(0.5, 0.5, 2.0, 2.0)));
        assert!(!overlaps(Box2D::new(0.0, 0.0, 1.0, 1.0), Box2D::new(1.0, 0.0, 2.0, 1.0)));
    }

    #[test]
    fn furnace_rows_layout() {
        let rows = furnace_rows(Tile::new(0, 0), 1);
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0], vec![(-2, -1), (0, -1), (2, -1)]);
        assert_eq!(rows[1], vec![(-2, 2), (0, 2), (2, 2)]);
        assert_eq!(rows[2].len(), 6);
        assert_eq!(rows[3], vec![(-1, -2), (-1, 0), (-1, 2)]);
    }

    #[test]
    fn prototype_helpers() {
        let Some((p, _, _)) = corpus(346705522) else { return };
        let drill = placement("burner-mining-drill", pt(-5.0, 27.0), Some(Direction::South));
        // vector_to_place_result (-0.35, -1.3) turned south -> (0.35, 1.3)
        assert_eq!(drill_output(&drill, p), Tile::new(-5, 28));
        let north = placement("burner-mining-drill", pt(-5.0, 29.0), Some(Direction::North));
        assert_eq!(drill_output(&north, p), Tile::new(-6, 27));
        let furnace = placement("stone-furnace", pt(2.0, 12.0), None);
        assert_eq!(placement_tiles(&furnace, p), vec![
            Tile::new(1, 11),
            Tile::new(1, 12),
            Tile::new(2, 11),
            Tile::new(2, 12)
        ]);
        let engine = placement("steam-engine", pt(-36.5, 17.5), Some(Direction::North));
        assert_eq!(placement_tiles(&engine, p).len(), 15);
        let east = placement("steam-engine", pt(-36.5, 17.5), Some(Direction::East));
        assert_eq!(placement_tiles(&east, p).len(), 15);
        assert_eq!(occupied([&furnace, &furnace], p).len(), 4);
    }

    fn summary(b: &PowerLabBlock) -> Vec<(String, Point, Option<Direction>)> {
        b.entities().map(|e| (e.item.clone(), e.position, e.direction)).collect()
    }

    fn e(item: &str, x: f64, y: f64, d: Option<Direction>) -> (String, Point, Option<Direction>) {
        (item.to_string(), pt(x, y), d)
    }

    #[test]
    fn corpus_346705522_blocks_golden() {
        use Direction::*;
        let Some((p, map, s)) = corpus(346705522) else { return };
        let c2 = find_coal_loop(&s, &map, p, 2).unwrap();
        let got: Vec<_> = c2.drills.iter().map(|d| (d.position, d.direction)).collect();
        assert_eq!(got, vec![(pt(-5.0, 27.0), Some(South)), (pt(-5.0, 29.0), Some(North))]);
        assert_eq!(c2.stand, pt(-3.5, 25.5));
        // Each drill feeds the next.
        for (i, d) in c2.drills.iter().enumerate() {
            assert!(footprint(c2.drills[(i + 1) % 2].position).contains(&drill_output(d, p)));
        }
        let c4 = find_coal_loop(&s, &map, p, 4).unwrap();
        let got: Vec<_> = c4.drills.iter().map(|d| (d.position, d.direction)).collect();
        assert_eq!(got, vec![
            (pt(-7.0, 27.0), Some(East)),
            (pt(-5.0, 27.0), Some(South)),
            (pt(-5.0, 29.0), Some(West)),
            (pt(-7.0, 29.0), Some(North))
        ]);
        assert_eq!(c4.stand, pt(-3.5, 25.5));
        for (i, d) in c4.drills.iter().enumerate() {
            assert!(footprint(c4.drills[(i + 1) % 4].position).contains(&drill_output(d, p)));
        }
        assert!(find_coal_loop(&s, &map, p, 3).is_err());

        let b = find_power_lab_block(&s, &map, p, 5, 2).unwrap();
        assert_eq!(summary(&b), vec![
            e("offshore-pump", -38.5, 13.5, Some(West)),
            e("boiler", -36.5, 14.0, Some(South)),
            e("steam-engine", -36.5, 17.5, Some(North)),
            e("small-electric-pole", -33.5, 16.5, None),
            e("small-electric-pole", -30.5, 17.5, None),
            e("small-electric-pole", -34.5, 14.5, None),
            e("small-electric-pole", -34.5, 18.5, None),
            e("lab", -32.5, 14.5, None),
            e("lab", -32.5, 18.5, None),
            e("lab", -29.5, 14.5, None),
            e("lab", -29.5, 19.5, None),
            e("lab", -32.5, 11.5, None),
            e("assembling-machine-1", -35.5, 11.5, None),
            e("assembling-machine-1", -32.5, 21.5, None),
        ]);
        assert_eq!(b.stand, pt(-32.5, 16.5));
        let all: Vec<_> = b.entities().collect();
        let tiles = occupied(all.iter().copied(), p);
        let total: usize = all.iter().map(|e| placement_tiles(e, p).len()).sum();
        assert_eq!(tiles.len(), total, "power block entities overlap");

        let f = find_furnace_row(&s, p, s.iron_slots[0].stand, 8, None).unwrap();
        let xs: Vec<Point> = f.furnaces.iter().map(|e| e.position).collect();
        assert_eq!(xs, (0..8).map(|i| pt(2.0 + 2.0 * i as f64, 12.0)).collect::<Vec<_>>());
        assert_eq!(f.stand, pt(8.5, 13.5));
    }

    #[test]
    fn corpus_785026941_blocks_golden() {
        use Direction::*;
        let Some((p, map, s)) = corpus(785026941) else { return };
        let c2 = find_coal_loop(&s, &map, p, 2).unwrap();
        let got: Vec<_> = c2.drills.iter().map(|d| (d.position, d.direction)).collect();
        assert_eq!(got, vec![(pt(8.0, -47.0), Some(East)), (pt(10.0, -47.0), Some(West))]);
        assert_eq!(c2.stand, pt(6.5, -45.5));
        let c4 = find_coal_loop(&s, &map, p, 4).unwrap();
        assert_eq!(c4.drills[0].position, pt(8.0, -49.0));
        assert_eq!(c4.stand, pt(6.5, -45.5));
        let b = find_power_lab_block(&s, &map, p, 5, 2).unwrap();
        assert_eq!(summary(&b), vec![
            e("offshore-pump", -29.5, 35.5, Some(South)),
            e("boiler", -29.0, 33.5, Some(East)),
            e("steam-engine", -25.5, 33.5, Some(West)),
            e("small-electric-pole", -26.5, 30.5, None),
            e("small-electric-pole", -30.5, 29.5, None),
            e("small-electric-pole", -25.5, 30.5, None),
            e("small-electric-pole", -23.5, 25.5, None),
            e("lab", -28.5, 29.5, None),
            e("lab", -25.5, 27.5, None),
            e("lab", -28.5, 26.5, None),
            e("lab", -31.5, 27.5, None),
            e("lab", -31.5, 31.5, None),
            e("assembling-machine-1", -22.5, 27.5, None),
            e("assembling-machine-1", -25.5, 24.5, None),
        ]);
        assert_eq!(b.stand, pt(-26.5, 29.5));
        let f = find_furnace_row(&s, p, s.iron_slots[0].stand, 8, None).unwrap();
        let xs: Vec<Point> = f.furnaces.iter().map(|e| e.position).collect();
        assert_eq!(xs, (0..8).map(|i| pt(21.0 + 2.0 * i as f64, -2.0)).collect::<Vec<_>>());
        assert_eq!(f.stand, pt(27.5, -0.5));
    }

    #[test]
    fn furnace_row_respects_avoid_and_stays_reachable() {
        let Some((p, _, s)) = corpus(346705522) else { return };
        let first = find_furnace_row(&s, p, s.iron_slots[0].stand, 8, None).unwrap();
        let avoid = occupied(&first.furnaces, p);
        let second = find_furnace_row(&s, p, s.iron_slots[0].stand, 8, Some(&avoid)).unwrap();
        let second_tiles = occupied(&second.furnaces, p);
        assert!(second_tiles.is_disjoint(&avoid));
        // Spawn still walks to the stand with both rows built.
        let after = WalkMap::new(vec![&s.walk_blocked, &avoid, &second_tiles]);
        let route = after.route(s.spawn, second.stand).unwrap();
        let mut prev = s.spawn;
        for &w in &route {
            assert!(after.walkable(prev, w));
            prev = w;
        }
        for f in &second.furnaces {
            assert!(dist(f.position, second.stand) <= p.character.reach_distance - REACH_MARGIN);
        }
    }

    #[test]
    fn power_block_two_engines_feed_geometry() {
        for seed in [346705522, 785026941] {
            let Some((p, map, s)) = corpus(seed) else { return };
            let mut avoid = FxHashSet::default();
            for _ in 0..2 {
                let block = find_power_block(&s, &map, p, &PowerSpec { chains: 1 }, s.spawn, &avoid).unwrap();
                let [chain] = block.chains.as_slice() else { panic!("expected one power chain") };
                assert_eq!(block.tiles, occupied(chain.entities(), p));
                assert_eq!(
                    block.tiles.len(),
                    chain.entities().iter().map(|e| placement_tiles(e, p).len()).sum::<usize>()
                );
                assert!(block.tiles.is_disjoint(&avoid));
                assert!(!block.tiles.contains(&Tile::containing(block.stand)));
                assert!(chain.entities().iter().all(|e| dist(e.position, block.stand) <= reach(p)));
                let [first, second] = &chain.engines;
                assert_eq!(first.direction, second.direction);
                assert_eq!(dist(first.position, second.position), 5.0);
                let away =
                    Point::new(first.position.x - chain.boiler.position.x, first.position.y - chain.boiler.position.y);
                assert_eq!(second.position, shift(first.position, Point::new(away.x * 5.0 / 3.5, away.y * 5.0 / 3.5)));
                let face = chain.inserter.direction.unwrap();
                let dir = Some(if INSERTER_DIR_FLIP { rotated(face, 2) } else { face });
                let proto = &p.raw["inserter"]["burner-inserter"];
                let target = |key: &str| {
                    let v = &proto[key];
                    shift(chain.inserter.position, turn(pt(v[0].as_f64().unwrap(), v[1].as_f64().unwrap()), dir))
                };
                assert_eq!(target("pickup_position"), chain.chest.position);
                let b = collision(&chain.boiler, p);
                let drop = target("insert_position");
                assert!(
                    drop.x > b.left_top.x
                        && drop.x < b.right_bottom.x
                        && drop.y > b.left_top.y
                        && drop.y < b.right_bottom.y
                );
                avoid.extend(block.tiles);
            }
        }
    }

    #[test]
    fn feed_candidates_work_on_both_sides_of_each_shore_orientation() {
        let Some(p) = crate::sites::test_support::prototypes() else { return };
        let tile = Tile::new(0, 0);
        for dir in Direction::ALL {
            let local = |x, y| shift(tile.centre(), turn(pt(x, y), Some(dir)));
            let water: FxHashSet<_> = pump_water().map(|v| Tile::containing(local(v.x, v.y))).collect();
            let sites = Sites { blocked: water.clone(), ..Sites::default() };
            let bases = power_chains_at(tile, &sites, &water, p);
            assert_eq!(bases.len(), 2);
            for (base, taken, _) in bases {
                let side = if base[1].direction == Some(rotated(dir, 1)) { 1.0 } else { -1.0 };
                let mut avoid = FxHashSet::default();
                for y in [2.0, 1.0, 3.0] {
                    let chain = fuelled_chain(base.clone(), taken.clone(), &sites, p, &avoid).unwrap();
                    assert_eq!(chain.inserter.position, local(-side, y));
                    assert_eq!(chain.chest.position, local(-2.0 * side, y));
                    avoid.insert(Tile::containing(chain.chest.position));
                }
                assert!(fuelled_chain(base, taken, &sites, p, &avoid).is_none());
            }
        }
    }

    #[test]
    fn coal_loops_disjoint_and_loop0_matches_find_coal_loop() {
        for seed in [346705522, 785026941] {
            let Some((p, map, s)) = corpus(seed) else { return };
            let mut taken = FxHashSet::default();
            let loops = find_coal_loops(&s, &map, p, 4, 3, &taken);
            assert_eq!(loops.len(), 3);
            assert_eq!(loops[0], find_coal_loop(&s, &map, p, 4).unwrap());
            for c in &loops {
                assert!(taken.insert(Tile::containing(c.stand)));
                for (i, d) in c.drills.iter().enumerate() {
                    assert!(footprint(d.position).into_iter().all(|t| taken.insert(t)));
                    assert!(footprint(c.drills[(i + 1) % c.drills.len()].position).contains(&drill_output(d, p)));
                }
            }
            // Leave only a two-drill patch beyond the opening.
            let mut map = map;
            let keep: FxHashSet<_> =
                loops[0].drills.iter().chain(&loops[1].drills[..2]).flat_map(|d| footprint(d.position)).collect();
            map.resources.retain(|r| r.name != "coal" || keep.contains(&Tile::containing(pt(r.x, r.y))));
            let limited = find_coal_loops(&s, &map, p, 4, 3, &FxHashSet::default());
            assert_eq!(limited.iter().map(|c| c.drills.len()).collect::<Vec<_>>(), [4, 2]);
        }
    }

    #[test]
    fn machine_cell_template_and_shifted_poles() {
        let Some(p) = crate::sites::test_support::prototypes() else { return };
        let sites = Sites::default();
        let stand = pt(20.5, 20.5);
        let mut avoid = FxHashSet::default();
        for dir in [Direction::North, Direction::East] {
            let cell = machine_cell(stand, dir, &sites, p, &avoid).unwrap();
            assert_eq!((cell.slots.len(), cell.poles.len(), cell.exit_corridor.len()), (13, 4, 15));
            assert_eq!(cell.reserved_tiles().len(), 13 * 9 + 4 + 15 + 1);
            avoid.insert(Tile::containing(cell.poles[0].position));
            let shifted = machine_cell(stand, dir, &sites, p, &avoid).unwrap();
            assert_eq!(dist(shifted.poles[0].position, cell.poles[0].position), 1.0);
            avoid.insert(cell.exit_corridor[0]);
            assert!(machine_cell(stand, dir, &sites, p, &avoid).is_none());
            avoid.clear();
        }
    }

    #[test]
    fn connect_poles_avoids_blockage_and_never_returns_partial_link() {
        let sites = Sites::default();
        let from = [pt(0.5, 0.5)];
        let to = [pt(21.5, 0.5)];
        let mut avoid = FxHashSet::from_iter([Tile::new(7, 0)]);
        let links = connect_poles(&from, &to, &sites, &avoid);
        assert!(!links.is_empty());
        let mut prev = from[0];
        for pole in links {
            assert!(dist(prev, pole.position) <= 7.0);
            assert!(!avoid.contains(&Tile::containing(pole.position)));
            prev = pole.position;
        }
        assert!(dist(prev, to[0]) <= 7.5);
        avoid.extend((10..=20).flat_map(|x| (-5..=5).map(move |y| Tile::new(x, y))));
        assert!(connect_poles(&from, &to, &sites, &avoid).is_empty());
    }

    #[test]
    fn horizontal_rail_pair_preserves_reserved_service_stand() {
        let Some(p) = crate::sites::test_support::prototypes() else { return };
        // Only the horizontal pair at (1,1), (3,1) and its ring fit.
        let preferred = pt(2.5, 5.5);
        let mut sites = Sites { spawn: preferred, ..Sites::default() };
        for x in -17..=19 {
            for y in -15..=22 {
                if !((-1..5).contains(&x) && (-1..3).contains(&y)) {
                    sites.blocked.insert(Tile::new(x, y));
                }
            }
        }
        let avoid = FxHashSet::default();
        let rail = find_rail_site(&sites, p, &[preferred], &avoid).unwrap();
        assert_eq!(rail.stand, preferred);
        assert_eq!(rail.rails[0], placement("rail", pt(1.0, 1.0), Some(Direction::East)));
        assert_eq!(rail.loco, placement("locomotive", pt(2.0, 1.0), Some(Direction::East)));
        // Blocking only the outer corner of the ring rules out the entire pair.
        sites.blocked.insert(Tile::new(-1, -1));
        assert!(find_rail_site(&sites, p, &[preferred], &avoid).is_err());
    }

    #[test]
    fn rail_site_odd_grid_clear_and_reachable() {
        for seed in [346705522, 785026941] {
            let Some((p, _, s)) = corpus(seed) else { return };
            let preferred = s.iron_slots[0].stand;
            let mut avoid = FxHashSet::default();
            for _ in 0..2 {
                let r = find_rail_site(&s, p, &[preferred], &avoid).unwrap();
                let [a, b] = &r.rails;
                assert_eq!(a.direction, b.direction);
                assert_eq!(a.direction, r.loco.direction);
                assert_eq!(
                    r.loco.position,
                    pt((a.position.x + b.position.x) / 2.0, (a.position.y + b.position.y) / 2.0)
                );
                assert_eq!(dist(a.position, b.position), 2.0);
                for rail in &r.rails {
                    for coord in [rail.position.x, rail.position.y] {
                        assert_eq!(coord.abs() % 2.0, 1.0);
                    }
                    for t in footprint(rail.position) {
                        for dx in -1..=1 {
                            for dy in -1..=1 {
                                let ring = Tile::new(t.x + dx, t.y + dy);
                                assert!(!s.blocked.contains(&ring) && !avoid.contains(&ring));
                            }
                        }
                    }
                }
                assert!(r.rails.iter().chain([&r.loco]).all(|e| dist(r.stand, e.position) <= 9.0));
                let loco_tiles = placement_tiles(&r.loco, p);
                assert!(!loco_tiles.contains(&Tile::containing(r.stand)));
                assert!(WalkMap::new(vec![&s.walk_blocked, &avoid]).route(s.spawn, r.stand).is_ok());
                avoid.extend(loco_tiles);
            }
        }
    }

    /// Exercise the preset C construction order through the rail pair, independently of the goal executor.
    fn preset_c_blocks(s: &Sites, map: &SeedMap, p: &Prototypes) -> Result<()> {
        let mut avoid = FxHashSet::default();
        for slot in
            s.iron_slots.iter().take(14).chain(s.copper_slots.iter().take(4)).chain(s.stone_slots.iter().take(2))
        {
            avoid.extend(footprint(slot.drill));
            avoid.extend(footprint(slot.furnace));
        }
        let loops = find_coal_loops(s, map, p, 4, 3, &avoid);
        let first = loops.first().ok_or_else(|| anyhow::anyhow!("no opening coal loop"))?;
        let stands: Vec<_> = s
            .iron_slots
            .iter()
            .take(6)
            .chain(s.copper_slots.iter().take(2))
            .map(|s| s.stand)
            .chain([first.stand])
            .collect();
        let anchor = pt(
            stands.iter().map(|p| p.x).sum::<f64>() / stands.len() as f64,
            stands.iter().map(|p| p.y).sum::<f64>() / stands.len() as f64,
        );
        for c in loops {
            avoid.extend(occupied(&c.drills, p));
            avoid.insert(Tile::containing(c.stand));
        }
        let power = find_power_block(s, map, p, &PowerSpec { chains: 1 }, anchor, &avoid)?;
        avoid.extend(&power.tiles);
        avoid.insert(Tile::containing(power.stand));
        let source = power.first_pole(s, p, &avoid)?;
        avoid.insert(Tile::containing(source.position));
        let cells = find_machine_cells(s, p, power.stand, 22, &avoid)?;
        for cell in &cells {
            assert!(cell.reserved_tiles().is_disjoint(&avoid));
            avoid.extend(cell.reserved_tiles());
        }
        let mut poles = vec![source];
        let mut machines = Vec::new();
        for cell in &cells {
            assert!(cell.slots.len() >= 8 && cell.slots.len() <= 13);
            assert!(cell.slots.windows(2).all(|w| dist(w[0], cell.stand) <= dist(w[1], cell.stand)));
            let sources: Vec<_> = poles.iter().map(|e| e.position).collect();
            let targets: Vec<_> = cell.poles.iter().map(|e| e.position).collect();
            let links = connect_poles(&sources, &targets, s, &avoid);
            avoid.extend(occupied(&links, p));
            poles.extend(links);
            poles.extend(cell.poles.iter().cloned());
            for &pos in &cell.slots {
                assert!(dist(pos, cell.stand) <= reach(p));
                machines.push(placement(if machines.len() < 10 { "lab" } else { "assembling-machine-1" }, pos, None));
            }
        }
        if !check_power_network(&power, &machines, &poles, p) {
            bail!("disconnected power network");
        }
        let far = pt(500.5, 500.5);
        poles.push(placement("small-electric-pole", far, None));
        assert!(!check_power_network(&power, &machines, &poles, p));
        poles.pop();
        machines.push(placement("lab", far, None));
        assert!(!check_power_network(&power, &machines, &poles, p));
        let row = find_furnace_row(s, p, cells[0].stand, 6, Some(&avoid))?;
        avoid.extend(occupied(&row.furnaces, p));
        let near: Vec<_> = cells.iter().map(|c| c.stand).collect();
        let mut rail_sites = s.clone();
        for cell in &cells {
            for tile in cell.exit_corridor.iter().copied().chain([Tile::containing(cell.stand)]) {
                avoid.remove(&tile);
                rail_sites.blocked.insert(tile);
            }
        }
        let rail = find_rail_site(&rail_sites, p, &near, &avoid)?;
        assert!(occupied(rail.rails.iter().chain([&rail.loco]), p).is_disjoint(&avoid));
        Ok(())
    }

    #[test]
    fn machine_cells_reach_and_power() {
        for seed in [346705522, 785026941] {
            let Some((p, map, _)) = corpus(seed) else { return };
            preset_c_blocks(&crate::sites::extract_sites_with(&map, p, 24), &map, p).unwrap();
        }
    }

    #[test]
    #[ignore = "release-mode sweep over cached seed maps"]
    fn gotlap_layout_sweep() {
        use crate::bench::{DEFAULT_SEEDS, EDGE_CASE_SEEDS, STRESS_SEEDS};
        let Some(p) = crate::sites::test_support::prototypes() else { return };
        let mut failures = Vec::new();
        for seed in STRESS_SEEDS.into_iter().chain(EDGE_CASE_SEEDS.iter().copied()) {
            let Some(map) = crate::sites::test_support::seed_map(seed) else { continue };
            let result = preset_c_blocks(&crate::sites::extract_sites_with(&map, p, 24), &map, p);
            println!("{seed}: {result:?}");
            if result.is_err() {
                failures.push(seed);
            }
        }
        assert!(!failures.iter().any(|s| DEFAULT_SEEDS.contains(s)), "{failures:?}");
        assert!(failures.iter().filter(|s| STRESS_SEEDS.contains(s)).count() <= 2, "{failures:?}");
    }
}
