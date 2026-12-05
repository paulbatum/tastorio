//! Two-level hybrid schedule optimizer for Steel Axe%.
//!
//! Level 1 generates a small candidate set of macro configurations (iron/copper/lab/steel-furnace counts, rocks-only
//! vs stone drills) from the seed's sites. Level 2 runs, for each candidate in parallel, a beam search over atomic
//! macro-tasks executed on the fast cloneable [`SimState`]. Walks between the layout's static points of interest
//! (stands, rock approaches, wreck loot points) use exact routes precomputed by the layout's `PoiRouter`, so search
//! times them exactly; only dynamic targets (trees, stepping off footprints) are estimated. The top finalists are
//! then replayed with exact routing, and the winner once more with `record_steps` to emit the `Plan`.

use std::collections::BTreeSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde_json::Value;

use crate::blocks::{drill_output, find_coal_loop, find_furnace_row, find_power_lab_block, occupied};
use crate::sim::{CoalLoopState, Metal, RouteCache, SimResult, SimState, StoneDrillState, note, sim_bail};
use crate::sites::{PoiRouter, at, dist, extract_sites, footprint};
use crate::types::{
    CoalLoop, DrillFurnaceSlot, EntityPlacement, FurnaceRow, Plan, Point, PowerLabBlock, Prototypes, SeedMap, Sites,
    Tile, Wreck,
};
use crate::validator::distance;

pub const BOILER_COAL_TICKS: i64 = 600; // conservative boiler burn ticks per coal under lab+assembler load
pub const RED_CRAFT_TICKS: i64 = 333; // hand-craft ticks per red science including its gear (301 + 32)
pub const RED_LAB_TICKS: i64 = 300; // steel-processing lab ticks per red science
pub const NEAR_ROCK: f64 = 65.0; // rocks farther than this from spawn are not worth an opening detour
// Entity mining ticks: minable time / character mining speed (the runner's `mine` ends when the entity is gone).
pub const HUGE_ROCK_TICKS: i64 = 360;
pub const BIG_ROCK_TICKS: i64 = 240;
pub const TREE_TICKS: i64 = 60;
/// Hand-mining tiles must hold more ore than any schedule mines from one (stone: <= 180).
pub const HANDMINE_MIN_ORE: i64 = 250;

/// Macro buildout configuration evaluated by the Level-2 schedule search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScheduleConfig {
    pub n_iron_drills: usize,
    pub n_copper_drills: usize,
    pub n_coal_drills: usize,
    pub n_stone_drills: usize,
    pub n_labs: usize,
    pub n_assemblers: usize,
    pub use_automation: bool,
    pub n_steel_furnaces: usize,
}

impl fmt::Display for ScheduleConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = |v: bool| if v { "True" } else { "False" };
        write!(
            f,
            "ScheduleConfig(n_iron_drills={}, n_copper_drills={}, n_coal_drills={}, n_stone_drills={}, n_labs={}, \
             n_assemblers={}, use_automation={}, n_steel_furnaces={})",
            self.n_iron_drills,
            self.n_copper_drills,
            self.n_coal_drills,
            self.n_stone_drills,
            self.n_labs,
            self.n_assemblers,
            b(self.use_automation),
            self.n_steel_furnaces
        )
    }
}

/// Precomputed non-overlapping geometric blocks and resource targets for a seed + [`ScheduleConfig`].
#[derive(Debug)]
pub struct SteelAxeLayout {
    pub sites: Arc<Sites>,
    pub sites_after: Arc<Sites>,
    /// Routes over `sites`, with `sites_after` as the static (all-buildings) map.
    pub route_cache: RouteCache,
    pub iron_slots: Vec<DrillFurnaceSlot>,
    pub copper_slots: Vec<DrillFurnaceSlot>,
    pub stone_slots: Vec<DrillFurnaceSlot>,
    pub coal_loop: CoalLoop,
    pub power_block: PowerLabBlock,
    pub steel_row: FurnaceRow,
    pub iron_wrecks: Vec<Wreck>,
    pub huge_rocks: Vec<Point>,
    pub big_rocks: Vec<Point>,
    /// (stand, ore_tile) for early iron hand-mining.
    pub handmine_ore: Option<(Point, Point)>,
    /// (stand, ore_tile) for opening coal without huge rocks.
    pub handmine_coal: Option<(Point, Point)>,
    /// (stand, ore_tile) for stone without rocks.
    pub handmine_stone: Option<(Point, Point)>,
    pub poles_crafts: i64,
    pub need_wood: i64,
    /// Wood each of `sites.trees` yields when chopped (0 if unknown).
    pub tree_wood: Vec<i64>,
    /// Tiles connected to spawn on foot once every planned building stands (empty: unknown, skip the check).
    pub spawn_reach: FxHashSet<Tile>,
}

// ---------------------------------------------------------------------------------------------------------------
// Atomic macro-tasks
// ---------------------------------------------------------------------------------------------------------------

/// Ore hand-mined by [`Task::MineOre`].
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
pub enum Task {
    LootWrecks { count: usize },
    MineHugeRock { idx: usize },
    MineBigRock { idx: usize },
    ChopTree,
    PlaceIronSmelters { count: usize, initial_coal: i64 },
    HandmineIron { count: i64 },
    /// Hand-mine `count` coal or stone ore (no-huge-rock openings).
    MineOre { item: Ore, count: i64 },
    BuildCoalLoop,
    BuildStoneDrills { count: usize },
    PlaceCopperSmelters { count: usize, initial_coal: i64 },
    BuildPowerAndLabs,
    RunAutomationAndAssemblers,
    CollectAssemblersAndLoadLabs,
    /// Harvest plates and queue `batch` hand-crafted red science; crafting overlaps whatever comes next.
    QueueRedScience { batch: i64 },
    /// Walk to the labs and load queued red science: all of it (`wait_all`) or only what is crafted on arrival.
    LoadRedScience { wait_all: bool },
    /// Harvest the 250 iron plates for steel ahead of the final lab load.
    StockpileSteelIron,
    BuildSteelRow,
    SmeltSteelAndFinish,
}

/// Tasks as `Name(field=value, ...)`, with booleans as `True`/`False` and strings single-quoted.
impl fmt::Display for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = |v: bool| if v { "True" } else { "False" };
        match *self {
            Task::LootWrecks { count } => write!(f, "LootWrecks(count={count})"),
            Task::MineHugeRock { idx } => write!(f, "MineHugeRock(idx={idx})"),
            Task::MineBigRock { idx } => write!(f, "MineBigRock(idx={idx})"),
            Task::ChopTree => write!(f, "ChopTree()"),
            Task::PlaceIronSmelters { count, initial_coal } => {
                write!(f, "PlaceIronSmelters(count={count}, initial_coal={initial_coal})")
            }
            Task::HandmineIron { count } => write!(f, "HandmineIron(count={count})"),
            Task::MineOre { item, count } => write!(f, "MineOre(item='{}', count={count})", item.item()),
            Task::BuildCoalLoop => write!(f, "BuildCoalLoop()"),
            Task::BuildStoneDrills { count } => write!(f, "BuildStoneDrills(count={count})"),
            Task::PlaceCopperSmelters { count, initial_coal } => {
                write!(f, "PlaceCopperSmelters(count={count}, initial_coal={initial_coal})")
            }
            Task::BuildPowerAndLabs => write!(f, "BuildPowerAndLabs()"),
            Task::RunAutomationAndAssemblers => write!(f, "RunAutomationAndAssemblers()"),
            Task::CollectAssemblersAndLoadLabs => write!(f, "CollectAssemblersAndLoadLabs()"),
            Task::QueueRedScience { batch } => write!(f, "QueueRedScience(batch={batch})"),
            Task::LoadRedScience { wait_all } => write!(f, "LoadRedScience(wait_all={})", b(wait_all)),
            Task::StockpileSteelIron => write!(f, "StockpileSteelIron()"),
            Task::BuildSteelRow => write!(f, "BuildSteelRow()"),
            Task::SmeltSteelAndFinish => write!(f, "SmeltSteelAndFinish()"),
        }
    }
}

/// Schedule progress. Rocks are bitmasks over `layout.huge_rocks`/`big_rocks` indices; trees are indices into
/// `sites.trees`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Progress {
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
    pub power_built: bool,
    pub auto_started: bool,
    pub red_queued: i64,
    pub red_loaded: i64,
    pub steel_iron: bool,
    pub steel_row_built: bool,
    pub done: bool,
}

/// Beam deduplication key: progress with mined/used sets reduced to their sizes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProgressKey {
    flags: [bool; 8],
    counts: [i64; 11],
}

impl Progress {
    pub fn key(&self) -> ProgressKey {
        ProgressKey {
            flags: [
                self.wrecks_done,
                self.handmined,
                self.coal_built,
                self.power_built,
                self.auto_started,
                self.steel_iron,
                self.steel_row_built,
                self.done,
            ],
            counts: [
                self.wrecks_looted as i64,
                self.huge_mined.count_ones() as i64,
                self.big_mined.count_ones() as i64,
                self.used_trees.len() as i64,
                self.coal_mined,
                self.stone_mined,
                self.iron_built as i64,
                self.stone_built as i64,
                self.copper_built as i64,
                self.red_queued,
                self.red_loaded,
            ],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScheduleSearchResult {
    pub config: ScheduleConfig,
    pub layout: Arc<SteelAxeLayout>,
    pub tasks: Vec<Task>,
    pub est_ticks: i64,
    pub candidates_evaluated: usize,
    pub states_expanded: usize,
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry helpers (baseline.approach, burner.loot_point)
// ---------------------------------------------------------------------------------------------------------------

/// `v` rounded to 2 decimal places.
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// A clear spot about 2 tiles from `target`, preferring the side facing spawn.
pub fn approach(sites: &Sites, target: Point) -> SimResult<Point> {
    let toward = (sites.spawn.y - target.y).atan2(sites.spawn.x - target.x);
    for radius in [2.0, 2.5, 3.0, 3.5] {
        for k in 0..16i32 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let angle = toward + sign * ((k + 1) / 2) as f64 * std::f64::consts::PI / 8.0;
            let point = Point::new(round2(target.x + radius * angle.cos()), round2(target.y + radius * angle.sin()));
            if sites.clear(point) {
                return Ok(point);
            }
        }
    }
    sim_bail!("no clear spot next to ({}, {})", target.x, target.y)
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

// ---------------------------------------------------------------------------------------------------------------
// Layout extraction
// ---------------------------------------------------------------------------------------------------------------

/// Grid margin (tiles) around the layout's points of interest for its [`PoiRouter`].
pub const POI_MARGIN: i32 = 24;

/// Whether the character can stand at `pt` and walk to spawn once everything is built: `pt` is clear on
/// `sites_after` and its tile lies in `reach` (spawn's connected component of `sites_after`).
fn spawn_connected(sites_after: &Sites, reach: &FxHashSet<Tile>, pt: Point) -> bool {
    sites_after.clear(pt) && reach.contains(&Tile::containing(pt))
}

/// `slot.stand` if it stays connected to spawn after all buildings are placed, else a nearby connected stand.
fn safe_stand(sites_after: &Sites, reach: &FxHashSet<Tile>, slot: &DrillFurnaceSlot, prototypes: &Prototypes) -> Point {
    let limit = prototypes.character.reach_distance - 0.8;
    let connected = |pt: Point| {
        dist(pt, slot.drill) <= limit && dist(pt, slot.furnace) <= limit && spawn_connected(sites_after, reach, pt)
    };
    if connected(slot.stand) {
        return slot.stand;
    }
    let (cx, cy) = (slot.drill.x.floor() as i32, slot.drill.y.floor() as i32);
    let mut cands: Vec<Point> =
        (-9..10).flat_map(|dx| (-9..10).map(move |dy| Tile::new(cx + dx, cy + dy).centre())).collect();
    cands.sort_by(|a, b| dist(*a, sites_after.spawn).total_cmp(&dist(*b, sites_after.spawn)));
    cands.into_iter().find(|&pt| connected(pt)).unwrap_or(slot.stand)
}

/// Order-independent fingerprint of a tile set (for memo keys).
fn tiles_fingerprint(tiles: &FxHashSet<Tile>) -> (u64, usize) {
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

fn reachable_with(sites: &Sites, fingerprint: (u64, usize), target: Point) -> bool {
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

fn ore_ok(amount: i64) -> bool {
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

fn nearest_ore(seed_map: &SeedMap, ore: &str, origin: Point, occupied_tiles: &FxHashSet<Tile>) -> Option<Point> {
    let mut best: Option<(f64, Point)> = None;
    for r in &seed_map.resources {
        if r.name != ore || !ore_ok(r.amount) {
            continue;
        }
        let t = Tile::containing(Point::new(r.x, r.y));
        if occupied_tiles.contains(&t) {
            continue;
        }
        let c = t.centre();
        let d = dist(c, origin);
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c)
}

fn is_big_rock(name: &str) -> bool {
    name == "big-rock" || name == "big-sand-rock"
}

/// Extract all non-overlapping geometric blocks and resource targets for `cfg`.
pub fn build_layout(sites: &Arc<Sites>, seed_map: &SeedMap, prototypes: &Prototypes, cfg: &ScheduleConfig) -> Result<SteelAxeLayout> {
    let n_iron = cfg.n_iron_drills.min(sites.iron_slots.len());
    let n_copper = cfg.n_copper_drills.min(sites.copper_slots.len());
    let n_stone = cfg.n_stone_drills.min(sites.stone_slots.len());
    let n_asms = if cfg.use_automation { cfg.n_assemblers } else { 0 };

    let coal_loop = find_coal_loop(sites, seed_map, prototypes, cfg.n_coal_drills)
        .or_else(|_| find_coal_loop(sites, seed_map, prototypes, 2))?;
    let power_block = find_power_lab_block(sites, seed_map, prototypes, cfg.n_labs, n_asms)?;
    let iron_slots = &sites.iron_slots[..n_iron];
    let copper_slots = &sites.copper_slots[..n_copper];
    let stone_slots = &sites.stone_slots[..n_stone];
    let Some(first_iron) = iron_slots.first() else { bail!("no iron slots") };

    let mut avoid: FxHashSet<Tile> = FxHashSet::default();
    for s in iron_slots.iter().chain(copper_slots).chain(stone_slots) {
        avoid.extend(footprint(s.drill));
        avoid.extend(footprint(s.furnace));
    }
    avoid.extend(occupied(&coal_loop.drills, prototypes));
    avoid.extend(occupied(power_block.entities(), prototypes));
    let steel_row = find_furnace_row(sites, prototypes, first_iron.stand, cfg.n_steel_furnaces, Some(&avoid))?;
    avoid.extend(occupied(&steel_row.furnaces, prototypes));

    let mut after = (**sites).clone();
    after.walk_blocked.extend(avoid.iter().copied());
    let sites_after = Arc::new(after);
    let speed = prototypes.character.running_speed;
    let stone_near = nearest_ore(seed_map, "stone", sites.spawn, &avoid);

    let iron_wrecks: Vec<Wreck> =
        sites.wrecks.iter().filter(|w| w.items.get("iron-plate").copied().unwrap_or(0) > 0).cloned().collect();
    // Search walks to rocks are timed on the exact router, but still drop rocks terrain makes unreachable.
    let fp = tiles_fingerprint(&sites.walk_blocked);
    let first4 = &sites.huge_rocks[..sites.huge_rocks.len().min(4)];
    let mut huge_rocks: Vec<Point> =
        first4.iter().copied().filter(|&r| dist(r, sites.spawn) <= 85.0 && reachable_with(sites, fp, r)).collect();
    if huge_rocks.is_empty() {
        huge_rocks = first4.iter().copied().filter(|&r| reachable_with(sites, fp, r)).take(1).collect();
    }
    let mut big_near: Vec<Point> = seed_map
        .rocks
        .iter()
        .filter(|r| is_big_rock(&r.name))
        .map(|r| Point::new(r.x, r.y))
        .filter(|&p| dist(p, sites.spawn) <= 85.0)
        .collect();
    big_near.sort_by(|a, b| dist(*a, sites.spawn).total_cmp(&dist(*b, sites.spawn)));
    let big_rocks: Vec<Point> = big_near.into_iter().filter(|&r| reachable_with(sites, fp, r)).take(10).collect();

    // One walk grid over sites_after covering every static point of interest (restanded stands stay within
    // reach of their drills, so well inside the margin).
    let mut bounds = vec![sites.spawn, coal_loop.stand, power_block.stand, steel_row.stand];
    for s in iron_slots.iter().chain(copper_slots).chain(stone_slots) {
        bounds.extend([s.stand, s.drill, s.furnace]);
    }
    bounds.extend(iron_wrecks.iter().map(|w| w.position));
    bounds.extend(huge_rocks.iter().chain(&big_rocks).copied());
    bounds.extend(stone_near);
    let grid = PoiRouter::grid(|t| sites_after.walk_blocked.contains(&t), &bounds, POI_MARGIN, speed);
    let reach = grid.connected_walkable_from(sites.spawn);
    // A blocked spawn leaves `reach` empty; then skip connectivity filtering rather than reject every stand.
    let reach_filter = (!reach.is_empty()).then_some(&reach);

    let restand = |slots: &[DrillFurnaceSlot]| -> Vec<DrillFurnaceSlot> {
        slots
            .iter()
            .map(|s| match reach_filter {
                Some(r) => DrillFurnaceSlot { stand: safe_stand(&sites_after, r, s, prototypes), ..s.clone() },
                None => s.clone(),
            })
            .collect()
    };
    let iron_slots = restand(iron_slots);
    let copper_slots = restand(copper_slots);
    let stone_slots = restand(stone_slots);
    let handmine = |ore: &str, near: Point| find_handmine_ore(&sites_after, seed_map, ore, near, &avoid, reach_filter, prototypes);
    let handmine_ore = handmine("iron-ore", iron_slots[0].stand);
    let handmine_coal = handmine("coal", coal_loop.stand);
    let handmine_stone = stone_near.and_then(|near| handmine("stone", near));

    // Exact routes between the static walk targets `execute_task` uses.
    let mut pois = vec![sites.spawn, coal_loop.stand, power_block.stand, steel_row.stand];
    pois.extend(iron_slots.iter().chain(&copper_slots).chain(&stone_slots).map(|s| s.stand));
    pois.extend(iron_wrecks.iter().filter_map(|w| loot_point(sites, w, iron_slots[0].stand, prototypes).ok()));
    pois.extend(huge_rocks.iter().chain(&big_rocks).filter_map(|&r| approach(sites, r).ok()));
    pois.extend([handmine_ore, handmine_coal, handmine_stone].into_iter().flatten().map(|(stand, _)| stand));
    let mut seen = FxHashSet::default();
    pois.retain(|&p| {
        grid.on_grid(p)
            && sites_after.clear(p)
            && reach_filter.is_none_or(|r| r.contains(&Tile::containing(p)))
            && seen.insert((p.x.to_bits(), p.y.to_bits()))
    });
    let router = Arc::new(grid.with_pois(&pois));
    let route_cache = RouteCache::new(sites.clone(), Some(sites_after.clone()), speed).with_poi_router(router);
    let poles_crafts = power_block.poles.len().div_ceil(2) as i64;
    let need_wood = 2 * n_stone as i64 + poles_crafts;
    let tree_names: FxHashMap<(u64, u64), &str> =
        seed_map.trees.iter().map(|t| ((t.x.to_bits(), t.y.to_bits()), t.name.as_str())).collect();
    let tree_wood = sites
        .trees
        .iter()
        .map(|t| {
            let Some(e) = tree_names.get(&(t.x.to_bits(), t.y.to_bits())).and_then(|n| prototypes.entities.get(*n)) else {
                return 0;
            };
            e.minable_results.iter().filter(|(item, _)| item == "wood").map(|(_, n)| n.floor() as i64).sum()
        })
        .collect();

    Ok(SteelAxeLayout {
        sites: sites.clone(),
        sites_after,
        route_cache,
        iron_slots,
        copper_slots,
        stone_slots,
        coal_loop,
        power_block,
        steel_row,
        iron_wrecks,
        huge_rocks,
        big_rocks,
        handmine_ore,
        handmine_coal,
        handmine_stone,
        poles_crafts,
        need_wood,
        tree_wood,
        spawn_reach: reach,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Task execution on SimState
// ---------------------------------------------------------------------------------------------------------------

fn ensure_stone_for(sim: &mut SimState<'_>, need: i64) -> SimResult<()> {
    if sim.inv.get("stone") >= need {
        return Ok(());
    }
    if sim.stone_drills.is_empty() {
        sim_bail!("insufficient stone ({} < {need}) with no stone drills", sim.inv.get("stone"));
    }
    sim.ensure_stone(need)
}

fn ensure_coal_for(sim: &mut SimState<'_>, need: i64) -> SimResult<()> {
    if sim.inv.get("coal") >= need {
        return Ok(());
    }
    if sim.coal_state.is_none() {
        sim_bail!("insufficient coal ({} < {need}) before coal loop", sim.inv.get("coal"));
    }
    sim.ensure_coal(need)
}

fn top_up_boiler(sim: &mut SimState<'_>, layout: &SteelAxeLayout, min_remaining: i64) -> SimResult<()> {
    if !sim.power_built {
        return Ok(());
    }
    if sim.boiler_fuel_until - sim.tick < min_remaining && sim.inv.get("coal") >= 10 {
        sim.put(layout.power_block.boiler.position, "coal", 10, "fuel", "Top up boiler with coal")?;
        sim.boiler_fuel_until = sim.boiler_fuel_until.max(sim.tick) + 10 * BOILER_COAL_TICKS;
    }
    Ok(())
}

fn placement(item: &str, position: Point) -> EntityPlacement {
    EntityPlacement { item: item.into(), position, direction: None }
}

/// Split `total` across `n` as evenly as possible, earlier entries first.
fn spread(total: usize, n: usize) -> Vec<i64> {
    (0..n).map(|i| (total / n + usize::from(i < total % n)) as i64).collect()
}

/// Execute one atomic `task` on `sim` in place and return the updated [`Progress`].
pub fn execute_task<'a>(
    sim: &mut SimState<'a>,
    prog: &Progress,
    task: Task,
    layout: &'a SteelAxeLayout,
    cfg: &ScheduleConfig,
) -> SimResult<Progress> {
    let mut next = prog.clone();
    match task {
        Task::LootWrecks { count } => {
            let wrecks = &layout.iron_wrecks[..count.min(layout.iron_wrecks.len())];
            for w in wrecks {
                let lp = loot_point(&layout.sites, w, layout.iron_slots[0].stand, sim.p)?;
                sim.walk_to(lp, &note!(sim, "Walk to {}", w.name))?;
                let plates = w.items["iron-plate"];
                sim.take(w.position, "iron-plate", plates, "chest", &note!(sim, "Loot {plates} iron plates"));
            }
            next.wrecks_done = true;
            next.wrecks_looted = wrecks.len();
        }
        Task::MineHugeRock { idx } => {
            let rock = layout.huge_rocks[idx];
            sim.walk_to(approach(&layout.sites, rock)?, "Walk to huge rock")?;
            sim.mine_entity(rock, HUGE_ROCK_TICKS, &[("stone", 24), ("coal", 24)], "Mine huge rock (guaranteed >=24 stone, >=24 coal)");
            next.huge_mined |= 1 << idx;
        }
        Task::MineBigRock { idx } => {
            let rock = layout.big_rocks[idx];
            sim.walk_to(approach(&layout.sites, rock)?, "Walk to big rock for guaranteed stone")?;
            sim.mine_entity(rock, BIG_ROCK_TICKS, &[("stone", 19)], "Mine big rock (+19..20 guaranteed stone)");
            next.big_mined |= 1 << idx;
        }
        Task::ChopTree => {
            let trees = &layout.sites.trees;
            let mut cands: Vec<(f64, usize)> = trees
                .iter()
                .enumerate()
                .filter(|(i, _)| !prog.used_trees.contains(i))
                .map(|(i, &t)| (dist(t, sim.pos), i))
                .collect();
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut chosen = None;
            for &(_, i) in cands.iter().filter(|&&(_, i)| layout.tree_wood.get(i).is_some_and(|&w| w > 0)).take(30) {
                let Ok(ap) = approach(&layout.sites_after, trees[i]) else { continue };
                let connected = layout.spawn_reach.is_empty() || layout.spawn_reach.contains(&Tile::containing(ap));
                if layout.sites_after.clear(ap) && connected {
                    chosen = Some((i, ap));
                    break;
                }
            }
            let Some((i, ap)) = chosen else { sim_bail!("no reachable tree to chop") };
            sim.walk_to(ap, "Walk to tree for wood")?;
            let wood = layout.tree_wood[i];
            sim.mine_entity(trees[i], TREE_TICKS, &[("wood", wood)], &note!(sim, "Chop tree for {wood} wood"));
            next.used_trees.push(i);
        }
        Task::PlaceIronSmelters { count, initial_coal } => {
            let start_idx = prog.iron_built;
            if start_idx + count > layout.iron_slots.len() {
                sim_bail!("not enough iron slots");
            }
            // Slot 0 uses the starting drill + furnace in inventory.
            let craft_count = (count - usize::from(start_idx == 0)) as i64;
            if craft_count > 0 {
                let refuel = if sim.coal_state.is_some() { 2 } else { 0 };
                sim.wait_and_harvest_plates(Metal::Iron, 9 * craft_count, refuel, 0)?;
                ensure_stone_for(sim, 10 * craft_count)?;
                ensure_coal_for(sim, 2 * initial_coal * count as i64)?;
                sim.craft("burner-mining-drill", craft_count, &note!(sim, "Craft {craft_count} iron drills"))?;
                sim.craft("stone-furnace", craft_count, &note!(sim, "Craft {craft_count} iron furnaces"))?;
            } else {
                ensure_coal_for(sim, 2 * initial_coal * count as i64)?;
            }
            for idx in start_idx..start_idx + count {
                sim.place_smelter(&layout.iron_slots[idx], Metal::Iron, initial_coal, &note!(sim, "iron {}", idx + 1), "coal")?;
            }
            next.iron_built = start_idx + count;
        }
        Task::HandmineIron { count } => {
            let Some((stand, ore_tile)) = layout.handmine_ore else { sim_bail!("no hand-mining iron tile") };
            if sim.iron_smelters.is_empty() {
                sim_bail!("no iron smelter to feed");
            }
            sim.walk_to(stand, "Walk to iron ore for early hand-mining")?;
            sim.mine_ore(ore_tile, count, crate::sim::MINE_ORE_TICKS, "iron-ore", &note!(sim, "Hand-mine {count} iron ore"));
            sim.feed_smelter_ore(Metal::Iron, 0, count, &note!(sim, "Feed {count} hand-mined iron ore to furnace 1"))?;
            next.handmined = true;
        }
        Task::MineOre { item, count } => {
            let target = if item == Ore::Coal { layout.handmine_coal } else { layout.handmine_stone };
            let Some((stand, ore_tile)) = target else { sim_bail!("no hand-mining {} tile", item.item()) };
            sim.walk_to(stand, &note!(sim, "Walk to {} ore for hand-mining", item.item()))?;
            sim.mine_ore(ore_tile, count, crate::sim::MINE_ORE_TICKS, item.item(), &note!(sim, "Hand-mine {count} {}", item.item()));
            match item {
                Ore::Coal => next.coal_mined += count,
                Ore::Stone => next.stone_mined += count,
            }
        }
        Task::BuildCoalLoop => {
            let n_coal = layout.coal_loop.drills.len() as i64;
            // Spare coal beyond the loop's seed keeps the iron smelters burning until the loop exists.
            sim.wait_and_harvest_plates(Metal::Iron, 9 * n_coal, 2, n_coal)?;
            ensure_stone_for(sim, 5 * n_coal)?;
            ensure_coal_for(sim, n_coal)?;
            sim.craft("burner-mining-drill", n_coal, &note!(sim, "Craft {n_coal} drills for coal loop"))?;
            sim.walk_to(layout.coal_loop.stand, "Walk to coal loop")?;
            for (idx, d) in layout.coal_loop.drills.iter().enumerate() {
                sim.build(d, &note!(sim, "Place coal loop drill {}", idx + 1))?;
                sim.put(d.position, "coal", 1, "fuel", &note!(sim, "Seed coal loop drill {}", idx + 1))?;
            }
            sim.coal_state = Some(CoalLoopState { coal_loop: &layout.coal_loop, start_tick: sim.tick, taken: vec![0; n_coal as usize] });
            next.coal_built = true;
        }
        Task::BuildStoneDrills { count } => {
            if count > layout.stone_slots.len() {
                sim_bail!("not enough stone slots");
            }
            let n = count as i64;
            sim.wait_and_harvest_plates(Metal::Iron, 9 * n, 4, 0)?;
            ensure_stone_for(sim, 5 * n)?;
            ensure_coal_for(sim, 4 * n)?;
            sim.craft("burner-mining-drill", n, &note!(sim, "Craft {n} stone drills"))?;
            sim.craft("wooden-chest", n, &note!(sim, "Craft {n} wooden chests for stone"))?;
            for (idx, s) in layout.stone_slots[..count].iter().enumerate() {
                let drill_pl = EntityPlacement { item: "burner-mining-drill".into(), position: s.drill, direction: Some(s.direction) };
                let out = drill_output(&drill_pl, sim.p);
                let chest_pos = out.centre();
                sim.ensure_stand(s.stand, s.drill, &note!(sim, "Walk to stone drill {}", idx + 1))?;
                sim.build(&drill_pl, &note!(sim, "Place stone drill {}", idx + 1))?;
                sim.build(&placement("wooden-chest", chest_pos), &note!(sim, "Place stone chest {}", idx + 1))?;
                sim.put(s.drill, "coal", 4, "fuel", &note!(sim, "Fuel stone drill {}", idx + 1))?;
                sim.stone_drills.push(StoneDrillState::new(s.drill, chest_pos, s.stand, sim.tick, sim.tick + 4 * 1500));
            }
            next.stone_built = count;
        }
        Task::PlaceCopperSmelters { count, initial_coal } => {
            let start_idx = prog.copper_built;
            if start_idx + count > layout.copper_slots.len() {
                sim_bail!("not enough copper slots");
            }
            let n = count as i64;
            let refuel = if sim.coal_state.is_some() { 2 } else { 0 };
            sim.wait_and_harvest_plates(Metal::Iron, 9 * n, refuel, 0)?;
            ensure_stone_for(sim, 10 * n)?;
            ensure_coal_for(sim, 2 * initial_coal * n)?;
            sim.craft("burner-mining-drill", n, &note!(sim, "Craft {n} copper drills"))?;
            sim.craft("stone-furnace", n, &note!(sim, "Craft {n} copper furnaces"))?;
            for idx in start_idx..start_idx + count {
                sim.place_smelter(&layout.copper_slots[idx], Metal::Copper, initial_coal, &note!(sim, "copper {}", idx + 1), "coal")?;
            }
            next.copper_built = start_idx + count;
        }
        Task::BuildPowerAndLabs => {
            let n_labs = cfg.n_labs as i64;
            let need_iron = 42 + 36 * n_labs + if cfg.use_automation { 20 } else { 0 };
            let need_cop = layout.poles_crafts + 15 * n_labs + if cfg.use_automation { 10 } else { 0 };
            sim.wait_and_harvest_plates(Metal::Iron, need_iron, 4, 0)?;
            sim.wait_and_harvest_plates(Metal::Copper, need_cop, 4, 0)?;
            // Ensure tech triggers (`steam-power` at 50 iron, `electronics` at 10 copper) have fired.
            let iron_total = sim.iron_smelted_total();
            if iron_total < 50 {
                sim.wait_and_harvest_plates(Metal::Iron, need_iron + (50 - iron_total), 4, 0)?;
            }
            let copper_total = sim.copper_smelted_total();
            if copper_total < 10 {
                sim.wait_and_harvest_plates(Metal::Copper, need_cop + (10 - copper_total), 4, 0)?;
            }
            ensure_stone_for(sim, 5)?;
            let boiler_coal = if cfg.use_automation { 25 } else { 25.min(10 + 4 * n_labs) };
            ensure_coal_for(sim, boiler_coal)?;

            // Queue crafts before walking so walking to the shoreline overlaps with hand-crafting.
            sim.craft("offshore-pump", 1, "Craft offshore pump")?;
            sim.craft("boiler", 1, "Craft boiler")?;
            sim.craft("steam-engine", 1, "Craft steam engine")?;
            sim.craft("small-electric-pole", layout.poles_crafts, "Craft power poles")?;
            sim.craft("lab", n_labs, &note!(sim, "Craft {n_labs} labs (triggers automation-science-pack)"))?;

            let pb = &layout.power_block;
            sim.walk_to(pb.stand, "Walk to shoreline power & lab block")?;
            sim.build(&pb.pump, "Place offshore pump")?;
            sim.build(&pb.boiler, "Place boiler")?;
            sim.put(pb.boiler.position, "coal", boiler_coal, "fuel", "Fuel boiler with coal")?;
            let boiler_rate = if cfg.use_automation { BOILER_COAL_TICKS } else { 3600 / n_labs.max(1) };
            sim.boiler_fuel_until = sim.tick + boiler_coal * boiler_rate;
            sim.build(&pb.engine, "Place steam engine")?;
            for (idx, pole) in pb.poles.iter().enumerate() {
                sim.build(pole, &note!(sim, "Place small electric pole {}", idx + 1))?;
            }
            for (idx, lab) in pb.labs.iter().enumerate() {
                sim.build(lab, &note!(sim, "Place lab {}", idx + 1))?;
            }
            sim.power_built = true;
            sim.labs_built = cfg.n_labs;
            if !cfg.use_automation {
                sim.set_tech("steel-processing", "Queue steel-processing research");
            }
            next.power_built = true;
        }
        Task::RunAutomationAndAssemblers => {
            let pb = &layout.power_block;
            let n_asms = cfg.n_assemblers;
            if n_asms == 0 || pb.assemblers.len() < n_asms {
                sim_bail!("automation needs assemblers");
            }
            sim.wait_and_harvest_plates(Metal::Iron, 20, 8, 0)?;
            sim.wait_and_harvest_plates(Metal::Copper, 10, 6, 0)?;
            sim.craft("automation-science-pack", 10, "Hand-craft 10 red science for automation")?;
            sim.walk_to(pb.stand, "Walk to power block for automation")?;
            sim.set_tech("automation", "Queue automation research");
            let t_auto_done = sim.load_labs(&pb.labs, 10, 600)?;
            sim.automation_done_tick = Some(t_auto_done);

            let need_iron = 22 * n_asms as i64 + 100;
            let need_cop = (4.5 * n_asms as f64).ceil() as i64 + 50;
            sim.wait_and_harvest_plates(Metal::Iron, need_iron, 8, 0)?;
            sim.wait_and_harvest_plates(Metal::Copper, need_cop, 6, 0)?;
            sim.harvest_coal_loop()?;
            if sim.tick < t_auto_done {
                sim.wait(t_auto_done - sim.tick, "Wait for automation research to finish");
            }

            sim.craft("assembling-machine-1", n_asms as i64, &note!(sim, "Craft {n_asms} assembling-machine-1"))?;
            sim.craft("iron-gear-wheel", 50, "Craft 50 gears for steel-processing red science")?;
            sim.walk_to(pb.stand, "Return to power block to place assemblers")?;
            top_up_boiler(sim, layout, 18000)?;
            sim.set_tech("steel-processing", "Queue steel-processing research");
            let per_asm = spread(50, n_asms);
            sim.wait_for_item("iron-gear-wheel", 50)?;
            for (idx, asm) in pb.assemblers.iter().enumerate().take(n_asms) {
                sim.build(asm, &note!(sim, "Place red science assembler {}", idx + 1))?;
                sim.set_recipe(asm.position, "automation-science-pack", &note!(sim, "Set assembler {} to red science", idx + 1));
                sim.put(asm.position, "copper-plate", per_asm[idx], "input", "Load copper into assembler")?;
                sim.put(asm.position, "iron-gear-wheel", per_asm[idx], "input", "Load gears into assembler")?;
            }
            sim.asm_done_tick = sim.tick + per_asm.iter().max().unwrap() * 600 + 60;
            sim.asm_packs = per_asm;
            next.auto_started = true;
        }
        Task::CollectAssemblersAndLoadLabs => {
            let pb = &layout.power_block;
            sim.walk_to(pb.stand, "Return to assemblers to load labs")?;
            top_up_boiler(sim, layout, 12000)?;
            if sim.tick < sim.asm_done_tick {
                sim.wait(sim.asm_done_tick - sim.tick, "Wait for assemblers to finish 50 red science");
            }
            for (idx, asm) in pb.assemblers.iter().enumerate().take(sim.asm_packs.len()) {
                let packs = sim.asm_packs[idx];
                sim.take(asm.position, "automation-science-pack", packs, "output", &note!(sim, "Take {packs} red science from assembler {}", idx + 1));
            }
            sim.lab_busy_until = vec![0; pb.labs.len()];
            let t_sp_done = sim.load_labs(&pb.labs, 50, 300)?;
            sim.steel_processing_done_tick = Some(t_sp_done);
            next.red_loaded = 50;
        }
        Task::QueueRedScience { batch } => {
            sim.wait_and_harvest_plates(Metal::Iron, 2 * batch, 4, 0)?;
            sim.wait_and_harvest_plates(Metal::Copper, batch, 4, 0)?;
            if sim.boiler_fuel_until - sim.tick < 8000 && sim.inv.get("coal") < 10 {
                sim.harvest_coal_loop()?;
            }
            sim.craft("automation-science-pack", batch, &note!(sim, "Hand-craft {batch} red science"))?;
            next.red_queued += batch;
        }
        Task::LoadRedScience { wait_all } => {
            let pb = &layout.power_block;
            sim.walk_to(pb.stand, "Walk to labs to load red science")?;
            top_up_boiler(sim, layout, 8000)?;
            let mut count = prog.red_queued - prog.red_loaded;
            if !wait_all {
                // Count only packs already crafted when the walk's final leg starts.
                sim.sync_crafts();
                count = count.min(sim.inv.get("automation-science-pack"));
                if count <= 0 {
                    sim_bail!("no red science crafted yet");
                }
            }
            let t_done = sim.load_labs(&pb.labs, count, RED_LAB_TICKS)?;
            next.red_loaded = prog.red_loaded + count;
            if next.red_loaded >= 50 {
                sim.steel_processing_done_tick = Some(t_done);
            }
        }
        Task::StockpileSteelIron => {
            sim.wait_and_harvest_plates(Metal::Iron, 250, 4, 0)?;
            next.steel_iron = true;
        }
        Task::BuildSteelRow => {
            let n_steel = layout.steel_row.furnaces.len() as i64;
            ensure_stone_for(sim, 5 * n_steel)?;
            // 1 coal = 4 MJ = 44.4s = 2.77 steel plates; 2 coal handles up to 5 steel plates (> max 4 per furnace on
            // >= 13 furnaces).
            let per_sf_coal = if n_steel >= 25 { 1 } else { 2 };
            ensure_coal_for(sim, per_sf_coal * n_steel)?;
            sim.craft("stone-furnace", n_steel, &note!(sim, "Craft {n_steel} steel furnaces"))?;
            sim.walk_to(layout.steel_row.stand, "Walk to steel smelting row")?;
            for (idx, f) in layout.steel_row.furnaces.iter().enumerate() {
                sim.build(f, &note!(sim, "Place steel furnace {}", idx + 1))?;
                sim.put(f.position, "coal", per_sf_coal, "fuel", &note!(sim, "Fuel steel furnace {}", idx + 1))?;
            }
            sim.steel_row_built = true;
            next.steel_row_built = true;
        }
        Task::SmeltSteelAndFinish => {
            if next.red_loaded < next.red_queued {
                // Partial loads count the packs crafted on arrival, so an exact-routing replay can leave some behind.
                next = execute_task(sim, &next, Task::LoadRedScience { wait_all: true }, layout, cfg)?;
            }
            let n_steel = layout.steel_row.furnaces.len();
            if n_steel == 0 {
                sim_bail!("no steel furnaces");
            }
            sim.wait_and_harvest_plates(Metal::Iron, 250, 4, 0)?;
            sim.walk_to(layout.steel_row.stand, "Walk to steel row to load 250 iron plates")?;
            let sp_done = sim.tech_done_tick("steel-processing").unwrap_or(sim.tick);
            if sim.tick < sp_done {
                sim.wait(sp_done - sim.tick, "Wait for steel-processing research to finish");
            }
            let per_sf = spread(50, n_steel);
            for (idx, f) in layout.steel_row.furnaces.iter().enumerate() {
                let k = per_sf[idx];
                if k > 0 {
                    sim.put(f.position, "iron-plate", k * 5, "input", &note!(sim, "Load {} iron plates for {k} steel", k * 5))?;
                }
            }
            sim.wait(per_sf.iter().max().unwrap() * 960 + 180, "Wait for 50 steel plates to smelt (triggers steel-axe!)");
            sim.pause("Steel Axe% complete!");
            next.done = true;
        }
    }
    Ok(next)
}

// ---------------------------------------------------------------------------------------------------------------
// Beam search over task sequences
// ---------------------------------------------------------------------------------------------------------------

fn total_stone_remaining(prog: &Progress, cfg: &ScheduleConfig, layout: &SteelAxeLayout) -> i64 {
    let rem_iron = layout.iron_slots.len().saturating_sub(prog.iron_built.max(1)) as i64;
    let rem_cop = layout.copper_slots.len().saturating_sub(prog.copper_built) as i64;
    let rem_coal = if prog.coal_built { 0 } else { layout.coal_loop.drills.len() as i64 };
    let rem_stone_d = layout.stone_slots.len().saturating_sub(prog.stone_built) as i64;
    let rem_boiler = if prog.power_built { 0 } else { 1 };
    let rem_steel = if prog.steel_row_built { 0 } else { cfg.n_steel_furnaces as i64 };
    10 * rem_iron + 10 * rem_cop + 5 * rem_coal + 5 * rem_stone_d + 5 * rem_boiler + 5 * rem_steel
}

fn first_unset(mask: u64, n: usize) -> Option<usize> {
    (0..n).find(|&i| mask & (1 << i) == 0)
}

/// The feasible, non-dominated next macro-tasks from `(sim, prog)`.
pub fn legal_next_tasks(sim: &mut SimState<'_>, prog: &Progress, layout: &SteelAxeLayout, cfg: &ScheduleConfig) -> Vec<Task> {
    if prog.done {
        return vec![];
    }
    let mut tasks = Vec::new();
    let n_iron = layout.iron_slots.len();
    let n_copper = layout.copper_slots.len();
    let n_stone = layout.stone_slots.len();
    let n_coal = layout.coal_loop.drills.len() as i64;
    let coal = sim.inv.get("coal");
    let stone = sim.inv.get("stone");
    let wood = sim.inv.get("wood");

    // 1. Opening wreck choice (once, before placing iron 1).
    if !prog.wrecks_done && prog.iron_built == 0 && prog.huge_mined == 0 {
        let max_w = 3.min(layout.iron_wrecks.len());
        for k in BTreeSet::from([0, 2.min(max_w), max_w]) {
            tasks.push(Task::LootWrecks { count: k });
        }
        return tasks;
    }

    // 2. Opening coal/stone before iron 1: prefer a nearby huge rock, else hand-mine coal ore.
    let near_huge = !layout.huge_rocks.is_empty() && dist(layout.huge_rocks[0], layout.sites.spawn) <= NEAR_ROCK;
    if prog.iron_built == 0 {
        if near_huge && prog.huge_mined & 1 == 0 {
            return vec![Task::MineHugeRock { idx: 0 }];
        }
        if coal < 10 {
            if layout.handmine_coal.is_some() {
                return vec![Task::MineOre { item: Ore::Coal, count: 24 }];
            }
            if !layout.huge_rocks.is_empty() && prog.huge_mined & 1 == 0 {
                return vec![Task::MineHugeRock { idx: 0 }];
            }
        }
        return vec![Task::PlaceIronSmelters { count: 1, initial_coal: 3 }];
    }

    // 4. Optional early hand-mining into iron smelter 1.
    if prog.iron_built == 1 && !prog.handmined && layout.handmine_ore.is_some() {
        tasks.push(Task::HandmineIron { count: 6 });
    }

    // Enough stone (or passive stone drills) for `need` stone?
    let can_afford_stone = |need: i64| stone >= need || prog.stone_built > 0;

    // 5. Mine extra rocks / ore only when actually short on coal or stone.
    let need_pre_coal = if prog.iron_built < 2 { 6 + n_coal } else { n_coal };
    if !prog.coal_built && coal < need_pre_coal && layout.handmine_coal.is_some() && prog.coal_mined < 48 {
        tasks.push(Task::MineOre { item: Ore::Coal, count: 12 });
    }
    let stone_rem = total_stone_remaining(prog, cfg, layout);
    if prog.stone_built == 0 && stone < stone_rem {
        if let Some(hr) = first_unset(prog.huge_mined, layout.huge_rocks.len()) {
            tasks.push(Task::MineHugeRock { idx: hr });
        }
        if let Some(br) = first_unset(prog.big_mined, layout.big_rocks.len()) {
            tasks.push(Task::MineBigRock { idx: br });
        } else if layout.handmine_stone.is_some() && prog.stone_mined < 160 {
            tasks.push(Task::MineOre { item: Ore::Stone, count: 20 });
        }
    }

    // 6. Chop a tree if we still need wood for stone chests or power poles.
    let wood_needed_still = (if prog.stone_built == 0 { 2 * n_stone as i64 } else { 0 })
        + if prog.power_built { 0 } else { layout.poles_crafts };
    if wood < wood_needed_still && prog.used_trees.len() < layout.sites.trees.len() {
        tasks.push(Task::ChopTree);
    }

    // 7. Coal loop (once iron >= 2 so 2 drills easily produce 36 plates before fuel runs out).
    if !prog.coal_built && prog.iron_built >= 2 && can_afford_stone(5 * n_coal) && coal >= n_coal {
        tasks.push(Task::BuildCoalLoop);
    }

    // 8. Stone drills (if configured).
    if n_stone > 0 && prog.stone_built == 0 && prog.coal_built && wood >= 2 * n_stone as i64 && can_afford_stone(5 * n_stone as i64) {
        tasks.push(Task::BuildStoneDrills { count: n_stone });
    }

    // 9. Expand iron smelters (ramping up to 4 drills before the coal loop if there is rock coal).
    if prog.iron_built < n_iron && (prog.red_queued == 0 || prog.red_loaded >= 50) {
        let rem = n_iron - prog.iron_built;
        if !prog.coal_built {
            let max_pre = rem.min(4usize.saturating_sub(prog.iron_built));
            for b in BTreeSet::from([1, 2.min(max_pre)]) {
                if b > 0 && can_afford_stone(10 * b as i64) && coal >= 6 * b as i64 + n_coal {
                    tasks.push(Task::PlaceIronSmelters { count: b, initial_coal: 3 });
                }
            }
        } else {
            // With the coal loop running, offer smooth ramp batches (2, 4, or all remaining).
            for b in BTreeSet::from([2.min(rem), 4.min(rem), rem]) {
                if can_afford_stone(10 * b as i64) {
                    tasks.push(Task::PlaceIronSmelters { count: b, initial_coal: 3 });
                }
            }
        }
    }

    // 10. Copper smelters (even before the coal loop with rock coal, so copper starts smelting early).
    if prog.copper_built == 0
        && prog.iron_built >= 2
        && can_afford_stone(10 * n_copper as i64)
        && (prog.coal_built || coal >= 6 * n_copper as i64 + n_coal)
    {
        tasks.push(Task::PlaceCopperSmelters { count: n_copper, initial_coal: 3 });
    }

    // 11. Power + labs (once copper is running and wood + stone are available).
    if !prog.power_built
        && prog.coal_built
        && prog.copper_built > 0
        && prog.iron_built >= 2
        && wood >= layout.poles_crafts
        && can_afford_stone(5)
    {
        tasks.push(Task::BuildPowerAndLabs);
    }

    // 12. Science (automation vs decoupled hand-crafted queue + lab delivery).
    if prog.power_built {
        if cfg.use_automation {
            if !prog.auto_started {
                tasks.push(Task::RunAutomationAndAssemblers);
            } else if prog.red_loaded < 50 {
                tasks.push(Task::CollectAssemblersAndLoadLabs);
            }
        } else {
            if prog.red_queued < 50 {
                let rem_q = 50 - prog.red_queued;
                // A small initial kick (10) starts the crafting queue immediately; larger follow-ups keep it full.
                let batches = if prog.red_queued == 0 {
                    BTreeSet::from([10.min(rem_q), 25.min(rem_q), rem_q])
                } else {
                    BTreeSet::from([20.min(rem_q), rem_q])
                };
                for b in batches {
                    tasks.push(Task::QueueRedScience { batch: b });
                }
            }
            if prog.red_queued > prog.red_loaded {
                sim.sync_crafts();
                if sim.inv.get("automation-science-pack") >= 5 {
                    tasks.push(Task::LoadRedScience { wait_all: false });
                }
                if prog.red_queued >= 50 || prog.red_queued - prog.red_loaded >= 25 {
                    tasks.push(Task::LoadRedScience { wait_all: true });
                }
            }
            if prog.red_queued >= 50 && !prog.steel_iron && prog.iron_built >= 4 {
                tasks.push(Task::StockpileSteelIron);
            }
        }
    }

    // 13. Steel furnace row: build before queuing red science so the furnaces never block behind a long craft queue.
    if !prog.steel_row_built
        && prog.coal_built
        && prog.iron_built >= 4.min(n_iron)
        && (prog.red_queued == 0 || prog.red_loaded >= 50)
        && can_afford_stone(5 * layout.steel_row.furnaces.len() as i64)
    {
        tasks.push(Task::BuildSteelRow);
    }

    // 14. Final steel smelt.
    if prog.power_built && prog.red_loaded >= 50 && prog.steel_row_built {
        tasks.push(Task::SmeltSteelAndFinish);
    }

    tasks
}

/// Admissible-ish lower bound on remaining ticks from `(sim, prog)` to Steel Axe% completion.
pub fn estimate_remaining_ticks(sim: &SimState<'_>, prog: &Progress, layout: &SteelAxeLayout, cfg: &ScheduleConfig) -> i64 {
    if prog.done {
        return 0;
    }
    let rem_iron_drills = layout.iron_slots.len().saturating_sub(prog.iron_built.max(1)) as i64;
    let rem_cop_drills = layout.copper_slots.len().saturating_sub(prog.copper_built) as i64;
    let rem_coal = if prog.coal_built { 0 } else { layout.coal_loop.drills.len() as i64 };
    let rem_red = (50 - prog.red_loaded).max(0);
    let (n_labs, n_asms) = (cfg.n_labs as i64, cfg.n_assemblers as i64);

    let iron_needed = 9 * (rem_iron_drills + rem_cop_drills + rem_coal)
        + if prog.power_built { 0 } else { 42 + 36 * n_labs }
        + if cfg.use_automation && !prog.auto_started { 20 + 22 * n_asms } else { 0 }
        + if cfg.use_automation { 0 } else { 2 * (50 - prog.red_queued).max(0) }
        + if prog.steel_iron { 0 } else { 250 }
        - sim.inv.get("iron-plate");
    // Credit actual built iron drills so the beam rewards scaling iron capacity early.
    let iron_rate = sim.iron_smelters.len().max(1) as f64 / 260.0;
    let iron_ticks = ((iron_needed as f64 / iron_rate) as i64).max(0);

    // Steel smelting time after steel-processing finishes.
    let n_steel = layout.steel_row.furnaces.len().max(1) as i64;
    let steel_smelt_ticks = (50 + n_steel - 1) / n_steel * 960 + 180;
    let ceil_div = |a: i64, b: i64| (a + b - 1) / b;
    let (sp_rem, craft_rem);
    if prog.red_loaded >= 50 {
        sp_rem = (sim.tech_done_tick("steel-processing").unwrap_or(sim.tick) - sim.tick).max(0);
        craft_rem = 0;
    } else {
        let mut sp = ceil_div(rem_red, n_labs.max(1)) * RED_LAB_TICKS;
        craft_rem = if cfg.use_automation {
            0
        } else {
            (50 - prog.red_queued).max(0) * RED_CRAFT_TICKS + (sim.craft_end - sim.tick).max(0)
        };
        if cfg.use_automation && !prog.auto_started {
            sp += ceil_div(10, n_labs.max(1)) * 600 + ceil_div(50, n_asms.max(1)) * 600;
        } else if cfg.use_automation && prog.auto_started {
            sp += (sim.asm_done_tick - sim.tick).max(0);
        }
        sp_rem = sp;
    }
    iron_ticks.max(sp_rem).max(craft_rem) + steel_smelt_ticks
}

/// Beam search over macro-task sequences for one `cfg`. None if the layout or every schedule is infeasible.
pub fn search_schedule_for_config(
    sites: &Arc<Sites>,
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    cfg: &ScheduleConfig,
    beam_width: usize,
    max_depth: usize,
) -> Option<ScheduleSearchResult> {
    let layout = Arc::new(build_layout(sites, seed_map, prototypes, cfg).ok()?);
    let (tasks, est_ticks, states_expanded) = beam_search(&layout, prototypes, cfg, beam_width, max_depth)?;
    Some(ScheduleSearchResult { config: *cfg, layout, tasks, est_ticks, candidates_evaluated: 1, states_expanded })
}

type BeamEntry<'a> = (i64, SimState<'a>, Progress, Vec<Task>);

fn beam_search(
    layout: &SteelAxeLayout,
    prototypes: &Prototypes,
    cfg: &ScheduleConfig,
    beam_width: usize,
    max_depth: usize,
) -> Option<(Vec<Task>, i64, usize)> {
    let init = SimState::new(&layout.route_cache, prototypes, false, true);
    let mut beam: Vec<BeamEntry<'_>> = vec![(0, init, Progress::default(), Vec::new())];
    let mut best_done: Option<(i64, Vec<Task>)> = None;
    let mut states_expanded = 0;

    for _ in 0..max_depth {
        if beam.is_empty() {
            break;
        }
        // Insertion-ordered map: a better state for a key replaces the old one in place.
        let mut next: Vec<BeamEntry<'_>> = Vec::new();
        let mut index: FxHashMap<ProgressKey, usize> = FxHashMap::default();
        for (_, mut sim, prog, tasks) in beam {
            if best_done.as_ref().is_some_and(|b| sim.tick >= b.0) {
                continue;
            }
            for task in legal_next_tasks(&mut sim, &prog, layout, cfg) {
                states_expanded += 1;
                let mut child = sim.clone_with(Some(false));
                let Ok(cprog) = execute_task(&mut child, &prog, task, layout, cfg) else { continue };
                let mut ctasks = tasks.clone();
                ctasks.push(task);
                if cprog.done {
                    if best_done.as_ref().is_none_or(|b| child.tick < b.0) {
                        best_done = Some((child.tick, ctasks));
                    }
                    continue;
                }
                if best_done.as_ref().is_some_and(|b| child.tick >= b.0) {
                    continue;
                }
                let score = child.tick + estimate_remaining_ticks(&child, &cprog, layout, cfg);
                let key = cprog.key();
                match index.get(&key) {
                    None => {
                        index.insert(key, next.len());
                        next.push((score, child, cprog, ctasks));
                    }
                    Some(&i) => {
                        if child.tick < next[i].1.tick {
                            next[i] = (score, child, cprog, ctasks);
                        }
                    }
                }
            }
        }
        next.sort_by_key(|e| (e.0, e.1.tick));
        next.truncate(beam_width);
        beam = next;
    }
    let (ticks, tasks) = best_done?;
    Some((tasks, ticks, states_expanded))
}

/// A compact set of macro candidates for the Level-2 schedule search.
pub fn generate_macro_candidates(sites: &Sites, seed_map: &SeedMap) -> Vec<ScheduleConfig> {
    // Estimate guaranteed stone from nearby rocks (within 65 tiles of spawn).
    let nearby_huge = sites.huge_rocks.iter().take(3).filter(|&&r| dist(r, sites.spawn) <= 65.0).count() as i64;
    let nearby_big = seed_map
        .rocks
        .iter()
        .filter(|r| is_big_rock(&r.name) && dist(Point::new(r.x, r.y), sites.spawn) <= 65.0)
        .count() as i64;
    let rock_stone = nearby_huge * 24 + nearby_big.min(10) * 19;

    let options = |max: usize, wanted: [usize; 2]| -> Vec<usize> {
        let set: BTreeSet<usize> = wanted.into_iter().filter(|&n| n <= max).collect();
        if set.is_empty() { vec![max] } else { set.into_iter().collect() }
    };
    let iron_opts = options(sites.iron_slots.len(), [6, 8]);
    let cop_opts = options(sites.copper_slots.len(), [2, 3]);

    let mut candidates: Vec<ScheduleConfig> = Vec::new();
    for &n_iron in &iron_opts {
        for &n_cop in &cop_opts {
            for n_steel in [13usize, 17] {
                let total_stone_need = 10 * (n_iron as i64 - 1) + 10 * n_cop as i64 + 20 + 5 + 5 * n_steel as i64;
                let n_stone = if rock_stone >= total_stone_need - 60 { 0 } else { 2 };
                for n_labs in [1usize, 2] {
                    let c = ScheduleConfig {
                        n_iron_drills: n_iron,
                        n_copper_drills: n_cop,
                        n_coal_drills: 4,
                        n_stone_drills: n_stone,
                        n_labs,
                        n_assemblers: 0,
                        use_automation: false,
                        n_steel_furnaces: n_steel,
                    };
                    if !candidates.contains(&c) {
                        candidates.push(c);
                    }
                }
            }
        }
    }
    candidates
}

fn replay<'a>(result: &'a ScheduleSearchResult, prototypes: &'a Prototypes, record_steps: bool) -> SimResult<SimState<'a>> {
    let layout = &*result.layout;
    let mut sim = SimState::new(&layout.route_cache, prototypes, record_steps, false);
    let mut prog = Progress::default();
    for &task in &result.tasks {
        prog = execute_task(&mut sim, &prog, task, layout, &result.config)?;
    }
    if !prog.done {
        sim_bail!("replayed schedule did not finish");
    }
    Ok(sim)
}

/// Replay the winning task sequence with exact routing and recorded steps to emit the `Plan`.
pub fn replay_schedule(result: &ScheduleSearchResult, prototypes: &Prototypes, map_gen_settings: Option<Value>) -> Result<Plan> {
    let sim = replay(result, prototypes, true).map_err(|e| anyhow!("replay failed: {e}"))?;
    Ok(sim.to_plan("research steel-axe", map_gen_settings))
}

/// Replay `result.tasks` with exact routing (no steps) to get the true simulated ticks.
pub fn exact_replay_ticks(result: &ScheduleSearchResult, prototypes: &Prototypes) -> Option<i64> {
    replay(result, prototypes, false).ok().map(|sim| sim.tick)
}

/// Level-1 candidate generation + parallel Level-2 beam search, then exact-route the top finalists.
pub fn optimize_steel_axe_schedule(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    verbose: bool,
) -> Result<ScheduleSearchResult> {
    let sites = Arc::new(extract_sites(seed_map, prototypes));
    let candidates = generate_macro_candidates(&sites, seed_map);
    let n = candidates.len();
    let searched: Vec<Option<ScheduleSearchResult>> = candidates
        .par_iter()
        .enumerate()
        .map(|(idx, cfg)| {
            let res = search_schedule_for_config(&sites, seed_map, prototypes, cfg, beam_width, 40);
            if verbose {
                match &res {
                    Some(r) => println!(
                        "  [{}/{n}] iron={} cop={} stone={} labs={} steel={} -> fast_est={}t ({:.1}s, {} states)",
                        idx + 1,
                        cfg.n_iron_drills,
                        cfg.n_copper_drills,
                        cfg.n_stone_drills,
                        cfg.n_labs,
                        cfg.n_steel_furnaces,
                        r.est_ticks,
                        r.est_ticks as f64 / 60.0,
                        r.states_expanded
                    ),
                    None => println!("  [{}/{n}] {cfg} -> infeasible", idx + 1),
                }
            }
            res
        })
        .collect();
    let evaluated = searched.len();
    let mut results: Vec<ScheduleSearchResult> = searched.into_iter().flatten().collect();
    let total_expanded: usize = results.iter().map(|r| r.states_expanded).sum();
    if results.is_empty() {
        bail!("No feasible Steel Axe% schedule found across all macro candidates");
    }

    // Re-evaluate the top 8 finalists with exact routing so obstacle detours are accounted for accurately.
    results.sort_by_key(|r| r.est_ticks);
    results.truncate(8);
    let exact: Vec<Option<i64>> = results.par_iter().map(|r| exact_replay_ticks(r, prototypes)).collect();
    let mut best: Option<ScheduleSearchResult> = None;
    for (finalist, exact_t) in results.into_iter().zip(exact) {
        let Some(exact_t) = exact_t else { continue };
        if verbose {
            let c = &finalist.config;
            println!(
                "  exact replay: iron={} cop={} stone={} labs={} steel={} -> {exact_t}t ({:.1}s)",
                c.n_iron_drills,
                c.n_copper_drills,
                c.n_stone_drills,
                c.n_labs,
                c.n_steel_furnaces,
                exact_t as f64 / 60.0
            );
        }
        if best.as_ref().is_none_or(|b| exact_t < b.est_ticks) {
            best = Some(ScheduleSearchResult { est_ticks: exact_t, ..finalist });
        }
    }
    let best = best.ok_or_else(|| anyhow!("No finalist survived exact replay"))?;
    Ok(ScheduleSearchResult { candidates_evaluated: evaluated, states_expanded: total_expanded, ..best })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::test_support::mini_map;

    fn pt(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    fn fixture() -> Option<(&'static Prototypes, Arc<Sites>)> {
        let p = Prototypes::shared().ok()?;
        Some((p, Arc::new(extract_sites(&mini_map(), p))))
    }

    #[test]
    fn enclosed_rocks_are_unreachable() {
        let Some((_, sites)) = fixture() else { return };
        let rock = pt(-20.0, 20.0);
        assert!(reachable(&sites, rock));
        let mut walled = (*sites).clone();
        for x in -26..-14 {
            for y in 14..26 {
                if (x + 20i32).abs().max((y - 20i32).abs()) == 5 {
                    walled.walk_blocked.insert(Tile::new(x, y));
                }
            }
        }
        assert!(!reachable(&walled, rock));
    }

    #[test]
    fn handmine_skips_nearly_empty_tiles() {
        let Some((p, sites)) = fixture() else { return };
        let mut seed_map = mini_map();
        let near = pt(-38.5, 14.5);
        let none = FxHashSet::default();
        let (_, ore) = find_handmine_ore(&sites, &seed_map, "iron-ore", near, &none, None, p).unwrap();
        let tile = Tile::containing(ore);
        for r in &mut seed_map.resources {
            if Tile::containing(Point::new(r.x, r.y)) == tile {
                r.amount = HANDMINE_MIN_ORE - 1;
            }
        }
        let (_, other) = find_handmine_ore(&sites, &seed_map, "iron-ore", near, &none, None, p).unwrap();
        assert_ne!(other, ore);
        for r in &mut seed_map.resources {
            r.amount = 61;
        }
        assert!(find_handmine_ore(&sites, &seed_map, "iron-ore", near, &none, None, p).is_none());
    }

    #[test]
    fn smelt_steel_loads_red_science_left_over_from_partial_loads() {
        let Some((p, sites)) = fixture() else { return };
        let dummy = |item: &str| placement(item, pt(0.0, 0.0));
        let layout = SteelAxeLayout {
            sites: sites.clone(),
            sites_after: sites.clone(),
            route_cache: RouteCache::new(sites.clone(), None, p.character.running_speed),
            iron_slots: vec![],
            copper_slots: vec![],
            stone_slots: vec![],
            coal_loop: CoalLoop { drills: vec![], stand: pt(0.0, 0.0), distance: 0.0 },
            power_block: PowerLabBlock {
                pump: dummy("offshore-pump"),
                boiler: dummy("boiler"),
                engine: dummy("steam-engine"),
                poles: vec![],
                labs: vec![placement("lab", pt(5.5, 8.5))],
                assemblers: vec![],
                stand: pt(5.5, 5.5),
                distance: 0.0,
            },
            steel_row: FurnaceRow { furnaces: vec![placement("stone-furnace", pt(12.0, 8.0))], stand: pt(12.5, 5.5) },
            iron_wrecks: vec![],
            huge_rocks: vec![],
            big_rocks: vec![],
            handmine_ore: None,
            handmine_coal: None,
            handmine_stone: None,
            poles_crafts: 0,
            need_wood: 0,
            tree_wood: vec![],
            spawn_reach: FxHashSet::default(),
        };
        let cfg = ScheduleConfig {
            n_iron_drills: 2,
            n_copper_drills: 1,
            n_coal_drills: 2,
            n_stone_drills: 0,
            n_labs: 1,
            n_assemblers: 0,
            use_automation: false,
            n_steel_furnaces: 1,
        };
        let mut sim = SimState::new(&layout.route_cache, p, true, false);
        sim.inv.add("automation-science-pack", 5);
        sim.inv.add("iron-plate", 250);
        let prog = Progress { power_built: true, red_queued: 50, red_loaded: 45, steel_row_built: true, ..Default::default() };
        let prog = execute_task(&mut sim, &prog, Task::SmeltSteelAndFinish, &layout, &cfg).unwrap();
        assert!(prog.done);
        assert_eq!(prog.red_loaded, 50);
        assert_eq!(sim.inv.get("automation-science-pack"), 0);
        let loads: Vec<i64> = sim
            .steps
            .iter()
            .filter(|s| s.kind == crate::types::StepKind::Put && s.item.as_deref() == Some("automation-science-pack"))
            .map(|s| s.amount.unwrap())
            .collect();
        assert_eq!(loads, vec![5]);
        assert!(sim.tech_done_tick("steel-processing").is_some());
    }

    /// Full prototypes plus a corpus seed map and its sites (None when fixtures are missing).
    fn corpus_full(seed: u64) -> Option<(&'static Prototypes, SeedMap, Arc<Sites>)> {
        let p = Prototypes::shared().ok()?;
        let map = crate::sites::test_support::seed_map(seed)?;
        let sites = Arc::new(extract_sites(&map, p));
        Some((p, map, sites))
    }

    #[test]
    fn layout_poi_router_covers_static_walk_targets() {
        let Some((p, map, sites)) = corpus_full(346705522) else { return };
        let cfg = generate_macro_candidates(&sites, &map)[0];
        let started = std::time::Instant::now();
        let layout = build_layout(&sites, &map, p, &cfg).unwrap();
        eprintln!("build_layout {:?}", started.elapsed());
        let poi = layout.route_cache.poi.as_deref().expect("layout builds a PoiRouter");
        assert!(!layout.spawn_reach.is_empty());
        let mut stands = vec![layout.coal_loop.stand, layout.power_block.stand, layout.steel_row.stand];
        stands.extend(layout.iron_slots.iter().chain(&layout.copper_slots).chain(&layout.stone_slots).map(|s| s.stand));
        stands.extend(layout.handmine_ore.iter().chain(&layout.handmine_coal).chain(&layout.handmine_stone).map(|h| h.0));
        let empty: Arc<[Tile]> = Arc::from(Vec::new());
        for &stand in &stands {
            assert!(layout.spawn_reach.contains(&Tile::containing(stand)), "{stand:?} not spawn-connected");
            assert!(poi.poi_index(stand).is_some(), "{stand:?} is not a POI");
            let (route, ticks) = layout.route_cache.route(sites.spawn, stand, &empty).unwrap();
            let (exact, exact_ticks) = layout.route_cache.poi_route(sites.spawn, stand).unwrap();
            assert!(Arc::ptr_eq(&route, &exact) && ticks == exact_ticks);
            // Valid with every planned building in place.
            let mut prev = sites.spawn;
            for &w in route.iter() {
                assert!(layout.sites_after.walkable(prev, w), "{prev:?} -> {w:?}");
                prev = w;
            }
            assert_eq!(prev, stand);
        }
        // Every rock and wreck walk target is routed exactly too (when clear once everything is built).
        for &rock in layout.huge_rocks.iter().chain(&layout.big_rocks) {
            let ap = approach(&sites, rock).unwrap();
            if layout.sites_after.clear(ap) && layout.spawn_reach.contains(&Tile::containing(ap)) {
                assert!(poi.poi_index(ap).is_some(), "rock approach {ap:?}");
            }
        }
    }

    #[test]
    fn safe_stand_moves_off_an_enclosed_stand() {
        let Some((p, sites)) = fixture() else { return };
        let slot = sites.iron_slots[0].clone();
        let t = Tile::containing(slot.stand);
        let mut after = (*sites).clone();
        // A ring around the stand's tile cuts it off from spawn.
        for dx in -1..=1 {
            for dy in -1..=1 {
                if dx != 0 || dy != 0 {
                    after.walk_blocked.insert(Tile::new(t.x + dx, t.y + dy));
                }
            }
        }
        let grid = PoiRouter::grid(|t| after.walk_blocked.contains(&t), &[after.spawn, slot.stand], POI_MARGIN, 0.15);
        let reach = grid.connected_walkable_from(after.spawn);
        assert!(!reach.contains(&t));
        let stand = safe_stand(&after, &reach, &slot, p);
        assert_ne!(stand, slot.stand);
        assert!(spawn_connected(&after, &reach, stand));
        let limit = p.character.reach_distance - 0.8;
        assert!(dist(stand, slot.drill) <= limit && dist(stand, slot.furnace) <= limit);
        assert!(after.route(stand, after.spawn).is_ok());
        // Hand-mining stands honour the same connectivity.
        let near = slot.stand;
        let map = mini_map();
        let none = FxHashSet::default();
        if let Some((st, _)) = find_handmine_ore(&after, &map, "iron-ore", near, &none, Some(&reach), p) {
            assert!(reach.contains(&Tile::containing(st)));
        }
    }

    #[test]
    fn search_estimate_matches_exact_replay() {
        let Some((p, map, sites)) = corpus_full(346705522) else { return };
        let cfg = generate_macro_candidates(&sites, &map)[0];
        let started = std::time::Instant::now();
        let r = search_schedule_for_config(&sites, &map, p, &cfg, 4, 40).expect("feasible");
        let searched = started.elapsed();
        let exact = exact_replay_ticks(&r, p).expect("replays");
        eprintln!("search {searched:?}: est {} exact {exact}", r.est_ticks);
        // Static walks are exact in search; only dynamic targets (trees, stepping off footprints) are estimated.
        assert!((exact - r.est_ticks).abs() * 200 <= exact, "est {} vs exact {exact}", r.est_ticks);
    }

    #[test]
    fn task_display_golden() {
        assert_eq!(Task::MineOre { item: Ore::Coal, count: 24 }.to_string(), "MineOre(item='coal', count=24)");
        assert_eq!(Task::LoadRedScience { wait_all: false }.to_string(), "LoadRedScience(wait_all=False)");
        assert_eq!(Task::ChopTree.to_string(), "ChopTree()");
    }
}
