//! Shared actions for the burner opening. The goals choose their own legal moves.
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use crate::blocks::drill_output;
use crate::layout::BaseLayout;
use crate::sim::{CoalLoopState, Metal, SimResult, SimState, StoneDrillState, note, sim_bail};
use crate::sites::{at, dist};
use crate::types::{CoalLoop, DrillFurnaceSlot, EntityPlacement, Point, Prototypes, SeedMap, Sites, Tile, Wreck};
use crate::validator::distance;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
// Entity mining ticks: minable time / character mining speed (the runner's `mine` ends when the entity is gone).
pub const HUGE_ROCK_TICKS: i64 = 360;
pub const BIG_ROCK_TICKS: i64 = 240;
pub const TREE_TICKS: i64 = 60;
/// Hand-mining tiles must hold more ore than any schedule mines from one (stone: <= 180).
pub const HANDMINE_MIN_ORE: i64 = 250;
/// Ore hand-mined by [`OpeningTask::MineOre`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ore {
    Coal,
    Stone,
}

impl Ore {
    pub fn item(self) -> &'static str {
        match self {
            Ore::Coal => "coal",
            Ore::Stone => "stone",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpeningTask {
    LootWrecks {
        count: usize,
    },
    MineHugeRock {
        idx: usize,
    },
    MineBigRock {
        idx: usize,
    },
    ChopTree {
        search_off_grid: bool,
    },
    PlaceIronSmelters {
        count: usize,
        initial_coal: i64,
    },
    HandmineIron {
        count: i64,
    },
    /// Hand-mine `count` coal or stone ore (no-huge-rock openings).
    MineOre {
        item: Ore,
        count: i64,
    },
    BuildCoalLoop,
    BuildStoneDrills {
        count: usize,
    },
    PlaceCopperSmelters {
        count: usize,
        initial_coal: i64,
    },
}

impl fmt::Display for OpeningTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            OpeningTask::LootWrecks { count } => write!(f, "LootWrecks(count={count})"),
            OpeningTask::MineHugeRock { idx } => write!(f, "MineHugeRock(idx={idx})"),
            OpeningTask::MineBigRock { idx } => write!(f, "MineBigRock(idx={idx})"),
            OpeningTask::ChopTree { .. } => write!(f, "ChopTree()"),
            OpeningTask::PlaceIronSmelters { count, initial_coal } => {
                write!(f, "PlaceIronSmelters(count={count}, initial_coal={initial_coal})")
            }
            OpeningTask::HandmineIron { count } => write!(f, "HandmineIron(count={count})"),
            OpeningTask::MineOre { item, count } => write!(f, "MineOre(item='{}', count={count})", item.item()),
            OpeningTask::BuildCoalLoop => write!(f, "BuildCoalLoop()"),
            OpeningTask::BuildStoneDrills { count } => write!(f, "BuildStoneDrills(count={count})"),
            OpeningTask::PlaceCopperSmelters { count, initial_coal } => {
                write!(f, "PlaceCopperSmelters(count={count}, initial_coal={initial_coal})")
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpeningProgress {
    pub wrecks_done: bool,
    pub wrecks_looted: usize,
    pub huge_mined: u64,
    pub big_mined: u64,
    pub used_trees: Vec<usize>,
    pub handmined: bool,
    pub coal_mined: i64,
    pub stone_mined: i64,
    pub iron_built: usize,
    pub coal_built: bool,
    pub stone_built: usize,
    pub copper_built: usize,
}

/// `v` rounded to 2 decimal places.
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// A clear spot about 2 tiles from `target`, preferring the side facing spawn.
pub fn approach(sites: &Sites, target: Point) -> SimResult<Point> {
    approach_where(sites, target, |_| true).ok_or_else(|| {
        crate::sim::SimError(format!("no clear spot next to ({}, {})", target.x, target.y))
    })
}

fn approach_where(sites: &Sites, target: Point, mut usable: impl FnMut(Point) -> bool) -> Option<Point> {
    let toward = (sites.spawn.y - target.y).atan2(sites.spawn.x - target.x);
    for radius in [2.0, 2.5, 3.0, 3.5] {
        for k in 0..16i32 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let angle = toward + sign * ((k + 1) / 2) as f64 * std::f64::consts::PI / 8.0;
            let point = Point::new(round2(target.x + radius * angle.cos()), round2(target.y + radius * angle.sin()));
            if sites.clear(point) && usable(point) {
                return Some(point);
            }
        }
    }
    None
}

/// A clear point within reach of `wreck` on the side facing `toward`.
pub fn loot_point(sites: &Sites, wreck: &Wreck, toward: Point, prototypes: &Prototypes) -> SimResult<Point> {
    let reach = prototypes.character.reach_distance - 1.0;
    let Some(entity) = prototypes.entities.get(&wreck.name) else { sim_bail!("unknown wreck {}", wreck.name) };
    let bx = at(entity.selection_box, wreck.position);
    // Walk along the ray from wreck toward `toward` as far as reach allows.
    let angle = (toward.y - wreck.position.y).atan2(toward.x - wreck.position.x);
    for r in [reach, reach - 0.5, reach - 1.0, reach - 2.0, 5.0, 3.5] {
        for k in 0..16i32 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let a = angle + sign * ((k + 1) / 2) as f64 * std::f64::consts::PI / 16.0;
            let pt = Point::new(round2(wreck.position.x + r * a.cos()), round2(wreck.position.y + r * a.sin()));
            if sites.clear(pt) && distance(pt, bx) <= reach {
                return Ok(pt);
            }
        }
    }
    approach(sites, wreck.position)
}

/// [`loot_point`] on `sites`, moved to one clear on `sites_after` when a planned building covers it.
pub fn loot_point_after(sites: &Sites, sites_after: &Sites, wreck: &Wreck, toward: Point, prototypes: &Prototypes) -> SimResult<Point> {
    match loot_point(sites, wreck, toward, prototypes) {
        Ok(lp) if sites_after.clear(lp) => Ok(lp),
        _ => loot_point(sites_after, wreck, toward, prototypes),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Layout extraction
// ---------------------------------------------------------------------------------------------------------------

/// Whether the character can stand at `pt` and walk to spawn once everything is built: `pt` is clear on
/// `sites_after` and its tile lies in `reach` (spawn's connected component of `sites_after`).
pub(crate) fn spawn_connected(sites_after: &Sites, reach: &FxHashSet<Tile>, pt: Point) -> bool {
    sites_after.clear(pt) && reach.contains(&Tile::containing(pt))
}

/// `slot.stand` if it stays connected to spawn after all buildings are placed, else a nearby connected stand.
pub fn safe_stand(sites_after: &Sites, reach: &FxHashSet<Tile>, slot: &DrillFurnaceSlot, prototypes: &Prototypes) -> Point {
    let limit = prototypes.character.reach_distance - 0.8;
    let connected = |pt: Point| dist(pt, slot.drill) <= limit && dist(pt, slot.furnace) <= limit && spawn_connected(sites_after, reach, pt);
    if connected(slot.stand) {
        return slot.stand;
    }
    let (cx, cy) = (slot.drill.x.floor() as i32, slot.drill.y.floor() as i32);
    let mut cands: Vec<Point> = (-9..10).flat_map(|dx| (-9..10).map(move |dy| Tile::new(cx + dx, cy + dy).centre())).collect();
    cands.sort_by(|a, b| dist(*a, sites_after.spawn).total_cmp(&dist(*b, sites_after.spawn)));
    cands.into_iter().find(|&pt| connected(pt)).unwrap_or(slot.stand)
}

/// Order-independent fingerprint of a tile set (for memo keys).
pub(crate) fn tiles_fingerprint(tiles: &FxHashSet<Tile>) -> (u64, usize) {
    let mut sum = 0u64;
    for t in tiles {
        let mut h = FxHasher::default();
        t.hash(&mut h);
        let mut z = h.finish().wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        sum = sum.wrapping_add(z ^ (z >> 31));
    }
    (sum, tiles.len())
}

type ReachKey = ((u64, usize), (u64, u64), (u64, u64));

pub(crate) fn reachable_with(sites: &Sites, fingerprint: (u64, usize), target: Point) -> bool {
    static MEMO: OnceLock<Mutex<FxHashMap<ReachKey, bool>>> = OnceLock::new();
    let memo = MEMO.get_or_init(Default::default);
    let key = (fingerprint, (sites.spawn.x.to_bits(), sites.spawn.y.to_bits()), (target.x.to_bits(), target.y.to_bits()));
    if let Some(&found) = memo.lock().unwrap().get(&key) {
        return found;
    }
    let found = approach(sites, target).is_ok_and(|ap| sites.route(ap, sites.spawn).is_ok());
    memo.lock().unwrap().insert(key, found);
    found
}

/// Whether terrain lets the character walk between spawn and `approach(sites, target)`. Routing from the target
/// end fails fast when it sits in an enclosed pocket. Memoised per terrain, since every macro candidate asks.
pub fn reachable(sites: &Sites, target: Point) -> bool {
    reachable_with(sites, tiles_fingerprint(&sites.walk_blocked), target)
}

pub(crate) fn ore_ok(amount: i64) -> bool {
    amount >= HANDMINE_MIN_ORE
}

/// A clear (stand, `ore` tile) pair nearest `near` within resource reach (2.7 - margin), on a tile holding at
/// least [`HANDMINE_MIN_ORE`] so repeated hand-mining never exhausts it. With `reach`, the stand's tile must be in
/// it (spawn's connected component).
pub fn find_handmine_ore(
    sites_after: &Sites,
    seed_map: &SeedMap,
    ore: &str,
    near: Point,
    occupied_tiles: &FxHashSet<Tile>,
    reach: Option<&FxHashSet<Tile>>,
    prototypes: &Prototypes,
) -> Option<(Point, Point)> {
    let res_reach = prototypes.character.reach_resource_distance - 0.25;
    let ore_tiles: FxHashSet<Tile> = seed_map
        .resources
        .iter()
        .filter(|r| r.name == ore && ore_ok(r.amount))
        .map(|r| Tile::containing(Point::new(r.x, r.y)))
        .filter(|t| !occupied_tiles.contains(t))
        .collect();
    if ore_tiles.is_empty() {
        return None;
    }
    let (cx, cy) = (near.x.floor() as i32, near.y.floor() as i32);
    let mut others: Vec<Point> = (-4..5)
        .flat_map(|dx| (-4..5).map(move |dy| (dx, dy)))
        .filter(|&(dx, dy)| dx != 0 || dy != 0)
        .map(|(dx, dy)| Tile::new(cx + dx, cy + dy).centre())
        .collect();
    others.sort_by(|a, b| dist(*a, near).total_cmp(&dist(*b, near)));
    for st in std::iter::once(near).chain(others) {
        if !sites_after.clear(st) || reach.is_some_and(|r| !r.contains(&Tile::containing(st))) {
            continue;
        }
        let (sx, sy) = (st.x.floor() as i32, st.y.floor() as i32);
        let mut best: Option<(f64, Point)> = None;
        for tx in sx - 3..sx + 4 {
            for ty in sy - 3..sy + 4 {
                let c = Tile::new(tx, ty).centre();
                let d = dist(st, c);
                if ore_tiles.contains(&Tile::new(tx, ty)) && d <= res_reach && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, c));
                }
            }
        }
        if let Some((_, c)) = best {
            return Some((st, c));
        }
    }
    None
}

pub fn ensure_stone_for(sim: &mut SimState<'_>, need: i64) -> SimResult<()> {
    if sim.inv.get("stone") >= need {
        return Ok(());
    }
    if sim.stone_drills.is_empty() {
        sim_bail!("insufficient stone ({} < {need}) with no stone drills", sim.inv.get("stone"));
    }
    sim.ensure_stone(need)
}

pub fn ensure_coal_for(sim: &mut SimState<'_>, need: i64) -> SimResult<()> {
    if sim.inv.get("coal") >= need {
        return Ok(());
    }
    if sim.coal_state.is_none() {
        sim_bail!("insufficient coal ({} < {need}) before coal loop", sim.inv.get("coal"));
    }
    sim.ensure_coal(need)
}

fn placement(item: &str, position: Point) -> EntityPlacement {
    EntityPlacement { item: item.into(), position, direction: None }
}

pub fn loot_wrecks(sim: &mut SimState<'_>, sites: &Sites, wrecks: &[Wreck], toward: Point) -> SimResult<()> {
    for w in wrecks {
        let lp = loot_point(sites, w, toward, sim.p)?;
        sim.walk_to(lp, &note!(sim, "Walk to {}", w.name))?;
        let plates = w.items["iron-plate"];
        sim.take(w.position, "iron-plate", plates, "chest", &note!(sim, "Loot {plates} iron plates"));
    }
    Ok(())
}

pub fn mine_huge_rock(sim: &mut SimState<'_>, sites: &Sites, rock: Point) -> SimResult<()> {
    walk_to_rock(sim, sites, rock, "Walk to huge rock")?;
    sim.mine_entity(rock, HUGE_ROCK_TICKS, &[("stone", 24), ("coal", 24)], "Mine huge rock (guaranteed >=24 stone, >=24 coal)");
    Ok(())
}

pub fn mine_big_rock(sim: &mut SimState<'_>, sites: &Sites, rock: Point) -> SimResult<()> {
    walk_to_rock(sim, sites, rock, "Walk to big rock for guaranteed stone")?;
    sim.mine_entity(rock, BIG_ROCK_TICKS, &[("stone", 19)], "Mine big rock (+19..20 guaranteed stone)");
    Ok(())
}

fn walk_to_rock(sim: &mut SimState<'_>, sites: &Sites, rock: Point, comment: &str) -> SimResult<()> {
    let stand = approach(sites, rock)?;
    if let Err(error) = sim.walk_to(stand, comment) {
        // An opening build can cut off the original stand. Try the other sides of the rock.
        let reach = sim.p.character.reach_resource_distance - 0.1;
        if approach_where(sites, rock, |p| p != stand && dist(p, rock) <= reach && sim.walk_to(p, comment).is_ok()).is_none() {
            return Err(error);
        }
    }
    Ok(())
}

pub fn chop_tree(sim: &mut SimState<'_>, layout: &BaseLayout, used_trees: &[usize], search_off_grid: bool) -> SimResult<usize> {
    let trees = &layout.sites.trees;
    let mut cands: Vec<(f64, usize)> = trees
        .iter()
        .enumerate()
        .filter(|&(i, _)| !used_trees.contains(&i) && layout.tree_wood.get(i).is_some_and(|&w| w > 0))
        .map(|(i, &t)| (dist(t, sim.pos), i))
        .collect();
    let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    let limit = if search_off_grid { cands.len() } else { 30.min(cands.len()) };
    if limit < cands.len() {
        // Only the nearest `limit` trees are tried: select them before sorting.
        cands.select_nth_unstable_by(limit, order);
        cands.truncate(limit);
    }
    cands.sort_by(order);
    let mut chosen = None;
    for &(_, i) in &cands {
        let tree = trees[i];
        let in_spawn_reach = |p| layout.spawn_reach.is_empty() || layout.spawn_reach.contains(&Tile::containing(p));
        let stand = if !search_off_grid {
            approach(&layout.sites_after, tree).ok().filter(|&p| in_spawn_reach(p))
        } else {
            approach_where(&layout.sites_after, tree, |point| {
                // Leave room for the runner's arrival tolerance before mining.
                if dist(tree, point) > sim.p.character.reach_resource_distance - 0.1 {
                    return false;
                }
                if layout.route_cache.poi.as_ref().is_some_and(|grid| !grid.on_grid(point)) {
                    // A remote grove can be outside the factory's POI grid and still reachable.
                    return layout.route_cache.walk_time(layout.sites.spawn, point).is_ok();
                }
                in_spawn_reach(point)
            })
        };
        if let Some(ap) = stand {
            chosen = Some((i, ap));
            break;
        }
    }
    let Some((i, ap)) = chosen else { sim_bail!("no reachable tree to chop") };
    sim.walk_to(ap, "Walk to tree for wood")?;
    let wood = layout.tree_wood[i];
    sim.mine_entity(trees[i], TREE_TICKS, &[("wood", wood)], &note!(sim, "Chop tree for {wood} wood"));
    Ok(i)
}

pub fn place_smelters(
    sim: &mut SimState<'_>,
    metal: Metal,
    slots: &[DrillFurnaceSlot],
    start_idx: usize,
    count: usize,
    initial_coal: i64,
    use_kit: bool,
) -> SimResult<()> {
    let label = match metal {
        Metal::Iron => "iron",
        Metal::Copper => "copper",
    };
    if start_idx + count > slots.len() {
        sim_bail!("not enough {label} slots");
    }
    // Slot 0 uses the starting drill + furnace in inventory.
    let craft_count = (count - usize::from(use_kit)) as i64;
    let coal = (initial_coal + sim.initial_furnace_fuel(initial_coal)) * count as i64;
    if craft_count > 0 {
        let refuel = if sim.coal_state.is_some() { 2 } else { 0 };
        sim.wait_and_harvest_plates(Metal::Iron, 9 * craft_count, refuel, 0)?;
        ensure_stone_for(sim, 10 * craft_count)?;
        ensure_coal_for(sim, coal)?;
        sim.craft("burner-mining-drill", craft_count, &note!(sim, "Craft {craft_count} {label} drills"))?;
        sim.craft("stone-furnace", craft_count, &note!(sim, "Craft {craft_count} {label} furnaces"))?;
    } else {
        ensure_coal_for(sim, coal)?;
    }
    for idx in start_idx..start_idx + count {
        sim.place_smelter(&slots[idx], metal, initial_coal, &note!(sim, "{label} {}", idx + 1), "coal")?;
    }
    Ok(())
}

pub fn handmine_iron(sim: &mut SimState<'_>, target: Option<(Point, Point)>, count: i64) -> SimResult<()> {
    let Some((stand, ore_tile)) = target else { sim_bail!("no hand-mining iron tile") };
    if sim.iron_smelters.is_empty() {
        sim_bail!("no iron smelter to feed");
    }
    sim.walk_to(stand, "Walk to iron ore for early hand-mining")?;
    sim.mine_ore(ore_tile, count, crate::sim::MINE_ORE_TICKS, "iron-ore", &note!(sim, "Hand-mine {count} iron ore"));
    sim.feed_smelter_ore(Metal::Iron, 0, count, &note!(sim, "Feed {count} hand-mined iron ore to furnace 1"))?;
    Ok(())
}

pub fn mine_ore(sim: &mut SimState<'_>, target: Option<(Point, Point)>, item: Ore, count: i64) -> SimResult<()> {
    let Some((stand, ore_tile)) = target else { sim_bail!("no hand-mining {} tile", item.item()) };
    sim.walk_to(stand, &note!(sim, "Walk to {} ore for hand-mining", item.item()))?;
    sim.mine_ore(ore_tile, count, crate::sim::MINE_ORE_TICKS, item.item(), &note!(sim, "Hand-mine {count} {}", item.item()));
    Ok(())
}

pub fn build_coal_loop<'a>(sim: &mut SimState<'a>, coal_loop: &'a CoalLoop) -> SimResult<CoalLoopState<'a>> {
    let n_coal = coal_loop.drills.len() as i64;
    // Spare coal beyond the loop's seed keeps the iron smelters burning until the loop exists.
    sim.wait_and_harvest_plates(Metal::Iron, 9 * n_coal, 2, n_coal)?;
    ensure_stone_for(sim, 5 * n_coal)?;
    ensure_coal_for(sim, n_coal)?;
    sim.craft("burner-mining-drill", n_coal, &note!(sim, "Craft {n_coal} drills for coal loop"))?;
    sim.walk_to(coal_loop.stand, "Walk to coal loop")?;
    for (idx, d) in coal_loop.drills.iter().enumerate() {
        sim.build(d, &note!(sim, "Place coal loop drill {}", idx + 1))?;
        sim.put(d.position, "coal", 1, "fuel", &note!(sim, "Seed coal loop drill {}", idx + 1))?;
    }
    Ok(CoalLoopState { coal_loop, start_tick: sim.tick, taken: vec![0; n_coal as usize] })
}

pub fn build_stone_drills(sim: &mut SimState<'_>, slots: &[DrillFurnaceSlot], count: usize) -> SimResult<()> {
    if count > slots.len() {
        sim_bail!("not enough stone slots");
    }
    let n = count as i64;
    sim.wait_and_harvest_plates(Metal::Iron, 9 * n, 4, 0)?;
    ensure_stone_for(sim, 5 * n)?;
    ensure_coal_for(sim, 4 * n)?;
    sim.craft("burner-mining-drill", n, &note!(sim, "Craft {n} stone drills"))?;
    sim.craft("wooden-chest", n, &note!(sim, "Craft {n} wooden chests for stone"))?;
    for (idx, s) in slots[..count].iter().enumerate() {
        let drill_pl = EntityPlacement { item: "burner-mining-drill".into(), position: s.drill, direction: Some(s.direction) };
        let out = drill_output(&drill_pl, sim.p);
        let chest_pos = out.centre();
        sim.ensure_stand(s.stand, s.drill, &note!(sim, "Walk to stone drill {}", idx + 1))?;
        sim.build(&drill_pl, &note!(sim, "Place stone drill {}", idx + 1))?;
        sim.build(&placement("wooden-chest", chest_pos), &note!(sim, "Place stone chest {}", idx + 1))?;
        sim.put(s.drill, "coal", 4, "fuel", &note!(sim, "Fuel stone drill {}", idx + 1))?;
        sim.stone_drills.push(StoneDrillState::new(s.drill, chest_pos, s.stand, sim.tick, sim.tick + 4 * 1500));
    }
    Ok(())
}

pub fn execute_open<'a>(
    sim: &mut SimState<'a>,
    next: &mut OpeningProgress,
    task: OpeningTask,
    layout: &BaseLayout,
    coal_loop: &'a CoalLoop,
) -> SimResult<()> {
    match task {
        OpeningTask::LootWrecks { count } => {
            let wrecks = &layout.iron_wrecks[..count.min(layout.iron_wrecks.len())];
            loot_wrecks(sim, &layout.sites, wrecks, layout.iron_slots[0].stand)?;
            next.wrecks_done = true;
            next.wrecks_looted = wrecks.len();
        }
        OpeningTask::MineHugeRock { idx } => {
            mine_huge_rock(sim, &layout.sites, layout.huge_rocks[idx])?;
            next.huge_mined |= 1 << idx;
        }
        OpeningTask::MineBigRock { idx } => {
            mine_big_rock(sim, &layout.sites, layout.big_rocks[idx])?;
            next.big_mined |= 1 << idx;
        }
        OpeningTask::ChopTree { search_off_grid } => {
            next.used_trees.push(chop_tree(sim, layout, &next.used_trees, search_off_grid)?);
        }
        OpeningTask::PlaceIronSmelters { count, initial_coal } => {
            place_smelters(sim, Metal::Iron, &layout.iron_slots, next.iron_built, count, initial_coal, next.iron_built == 0)?;
            next.iron_built += count;
        }
        OpeningTask::PlaceCopperSmelters { count, initial_coal } => {
            place_smelters(sim, Metal::Copper, &layout.copper_slots, next.copper_built, count, initial_coal, false)?;
            next.copper_built += count;
        }
        OpeningTask::HandmineIron { count } => {
            handmine_iron(sim, layout.handmine_ore, count)?;
            next.handmined = true;
        }
        OpeningTask::MineOre { item, count } => {
            let target = if item == Ore::Coal { layout.handmine_coal } else { layout.handmine_stone };
            mine_ore(sim, target, item, count)?;
            match item {
                Ore::Coal => next.coal_mined += count,
                Ore::Stone => next.stone_mined += count,
            }
        }
        OpeningTask::BuildCoalLoop => {
            sim.coal_state = Some(build_coal_loop(sim, coal_loop)?);
            next.coal_built = true;
        }
        OpeningTask::BuildStoneDrills { count } => {
            build_stone_drills(sim, &layout.stone_slots, count)?;
            next.stone_built = count;
        }
    }
    Ok(())
}
