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
}
