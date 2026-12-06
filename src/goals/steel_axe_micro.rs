//! Steel Axe% on the micro-action engine (`docs/macro-micro-planner.md`, Sections 3-7).
//!
//! Two [`MicroDomain`]s share one vocabulary of [`SteelAxeMicroAction`]s built only from non-blocking [`SimState`]
//! operations: every action may walk, mine, or take a 1-tick dispatch, but items it builds or puts must be held or
//! queued to land by reach entry, and waiting goes through an explicit [`SteelAxeMicroAction::WaitNextEvent`].
//! - [`SteelAxeSplit1`]: spawn until the power block and labs are placed and the boiler is fuelled.
//! - [`SteelAxeSplit2`]: from there until the 50th steel plate is smelted, overlapping the remaining smelters and
//!   the steel row with red science crafting, partial lab loads (gated on boiler fuel), and partial steel-row loads
//!   once `steel-processing` is researched.
//!
//! [`optimize_steel_axe_micro`] runs [`crate::micro::time_beam_search_shared`] on Split 1 for every macro candidate,
//! seeds Split 2 with the diverse Split-1 frontier, and exact-replays the top finalists, recomputing event-relative
//! waits on the exact sim.

use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde_json::Value;

use crate::bench::{self, BenchConfig, SeedRun};
use crate::blocks::drill_output;
use crate::goals::opening::{chop_tree, loot_point, loot_point_after, mine_big_rock, mine_huge_rock};
use crate::goals::steel_axe::{
    RED_CRAFT_TICKS, RED_LAB_TICKS, SPEC, ScheduleConfig, SteelAxe, SteelAxeLayout, VERIFY_STALL_TICKS,
};
use crate::micro::{
    BillOfMaterials, MicroDomain, MicroSearchStats, SeedState, SharedCutoff, TimeBeamOptions, time_beam_search_shared,
};
use crate::search::ScheduleDomain;
use crate::sim::{
    ARRIVAL_MARGIN, CoalLoopState, LAB_DONE_MARGIN, LOW_FUEL_TICKS, MINE_ORE_TICKS, Metal, SMELT_TICKS_DRILL, SimError,
    SimEventKind, SimResult, SimState, StoneDrillState, note, sim_bail,
};
use crate::sites::{dist, walk_ticks};
use crate::types::{DrillFurnaceSlot, EntityPlacement, Plan, Point, Prototypes, SeedMap, SeedResult};

/// Comment of the pause step closing a replayed schedule.
pub const COMPLETE_PAUSE: &str = "Steel Axe% complete!";

/// Hand-crafts queue only while the committed queue is shorter than this, so urgent items can slip in.
pub const CRAFT_HORIZON: i64 = 900;
/// Split 2's horizon: red science dominates the queue, so a longer one lets trips run while it keeps crafting.
pub const SPLIT2_CRAFT_HORIZON: i64 = 2400;
/// Crafts chained at one decision point before a physical action or wait must follow.
const MAX_CRAFT_RUN: u8 = 3;
/// Search (fast routing) requires queued items this many ticks before reach entry, so exact replay keeps them ready.
const SEARCH_READY_SLACK: i64 = 30;
const IRON_MINE_CAP: i64 = 200;
const COAL_MINE_CAP: i64 = 60;
const STONE_MINE_CAP: i64 = 160;
/// A macro candidate stops searching Split 1 this many ticks past the earliest Split-1 completion of any candidate:
/// the finishing tick tracks the Split-1 tick closely, so such laggards (or dead ends) never win.
const SPLIT1_CANDIDATE_SLACK: i64 = 6000;
/// Plate thresholds further out than this are not wait events.
const PLATE_EVENT_HORIZON: i64 = 12_000;
/// A macro candidate stops searching Split 2 this many ticks past the earliest finish of any candidate.
const SPLIT2_CANDIDATE_SLACK: i64 = 3000;
/// Red science packs `steel-processing` needs.
pub const RED_PACKS: i64 = 50;
/// Steel plates that trigger `steel-axe`.
pub const STEEL_PLATES: i64 = 50;
/// Stone-furnace ticks per steel plate (16 s at crafting speed 1).
pub const STEEL_PLATE_TICKS: i64 = 960;
/// Margin after the last modelled steel plate before the run counts as finished.
pub const STEEL_DONE_MARGIN: i64 = 180;
/// Fuel energy (kJ) one steel plate takes in a 90 kW stone furnace, and per coal.
const STEEL_PLATE_KJ: i64 = 1440;
const COAL_KJ: i64 = 4000;
/// Total coal ever put into the boiler stays below its 50-coal fuel stack (the model burns faster than the game).
const BOILER_COAL_CAP: i64 = 48;

/// Hand-crafts in canonical (urgency) order; crafts chained at one decision point never go backwards. Drills come
/// before furnaces: a drill never crafts through a still-queued furnace, so only this order chains the two.
pub const CRAFTS: [&str; 9] = [
    "burner-mining-drill",
    "stone-furnace",
    "wooden-chest",
    "boiler",
    "steam-engine",
    "offshore-pump",
    "small-electric-pole",
    "lab",
    "automation-science-pack",
];
const DRILL: usize = 0;
const FURNACE: usize = 1;
const CHEST: usize = 2;
const BOILER: usize = 3;
const ASP: usize = 8;
/// Trees farther than this from spawn are not worth a trip for chest wood.
const NEAR_TREE: f64 = 65.0;

/// Items whose held + queued counts take part in Pareto dominance.
const TRACKED: [&str; 20] = [
    "iron-plate",
    "copper-plate",
    "coal",
    "stone",
    "wood",
    "iron-ore",
    "iron-gear-wheel",
    "copper-cable",
    "electronic-circuit",
    "pipe",
    "stone-furnace",
    "burner-mining-drill",
    "wooden-chest",
    "iron-chest",
    "boiler",
    "steam-engine",
    "offshore-pump",
    "small-electric-pole",
    "lab",
    "automation-science-pack",
];

// ---------------------------------------------------------------------------------------------------------------
// Actions, state, key, dominance
// ---------------------------------------------------------------------------------------------------------------

/// Ore the character hand-mines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandOre {
    Iron,
    Coal,
    Stone,
}

impl HandOre {
    pub fn item(self) -> &'static str {
        match self {
            HandOre::Iron => "iron-ore",
            HandOre::Coal => "coal",
            HandOre::Stone => "stone",
        }
    }
}

/// Fuel put into a newly attached burner drill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrillFuel {
    Coal(i64),
    /// One starting wood, so drill 1 can run before any coal is mined.
    Wood,
}

/// What a [`SteelAxeMicroAction::WaitNextEvent`] waits for. Replays recompute the tick from the current sim, so a
/// wait stays tied to its event when exact routing shifts times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitTarget {
    /// A sim event (loss/deadline, coal batch, craft completion); never a single plate.
    Event(SimEventKind),
    /// Plates stored across `metal` smelters reach `stored` (the next affordable craft).
    Plates { metal: Metal, stored: i64 },
    /// Queued [`CRAFTS`]`[craft]` will be ready on arrival at the stand that uses it if the walk starts now.
    CraftLead { craft: u8 },
    /// A lab runs out of red science.
    LabIdle,
    /// `steel-processing` research finishes.
    Research,
    /// The 50th steel plate is smelted.
    SteelDone,
}

/// One non-blocking Steel Axe% micro action. Smelter slots fill in layout order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteelAxeMicroAction {
    LootWreck { idx: usize },
    MineHugeRock { idx: usize },
    MineBigRock { idx: usize },
    ChopTree,
    MineOre { ore: HandOre, count: i64 },
    /// Place an undrilled stone furnace on the next `metal` slot with `fuel` held coal.
    PlaceFurnace { metal: Metal, fuel: i64 },
    /// Attach a burner drill to `metal` smelter `idx`.
    AttachDrill { metal: Metal, idx: usize, fuel: DrillFuel },
    /// Put `count` held ore into `metal` furnace `idx`.
    FeedOre { metal: Metal, idx: usize, count: i64 },
    /// Take ready plates and refuel low smelters from held coal (`refuel` per drill).
    ServiceSmelters { metal: Metal, refuel: i64 },
    HarvestCoalLoop,
    HarvestStoneDrills { refuel: i64 },
    BuildCoalLoop,
    BuildStoneDrills,
    /// Offshore pump, boiler, steam engine, poles and every configured lab; fuels the boiler.
    BuildPowerAndLabs,
    /// Queue `count` runs of [`CRAFTS`]`[craft]`.
    Craft { craft: u8, count: i64 },
    /// Build the steel row's furnaces and fuel each with coal.
    BuildSteelRow,
    /// Load `count` red science (held or landing by reach) into the labs; the boiler must already cover the research.
    LoadLabs { count: i64 },
    /// Put `coal` held coal into the boiler.
    FuelBoiler { coal: i64 },
    /// Load held iron into the steel row, 5 plates per steel, each steel to the furnace that frees up first.
    LoadSteelRow,
    WaitNextEvent(WaitTarget),
}

/// Run progress beside the sim. Rock masks index `layout.huge_rocks` / `big_rocks`, wrecks `layout.iron_wrecks`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MicroProgress {
    pub wrecks: u64,
    pub huge_mined: u64,
    pub big_mined: u64,
    /// Indices into `sites.trees`, in chop order.
    pub used_trees: Vec<usize>,
    pub iron_mined: i64,
    pub coal_mined: i64,
    pub stone_mined: i64,
    /// Crafts queued since the last physical action or wait, and the last one's [`CRAFTS`] index.
    pub craft_run: u8,
    pub last_craft: u8,
    /// Red science loaded into labs.
    pub red_loaded: i64,
    /// Coal ever put into the boiler.
    pub boiler_coal: i64,
    pub steel_built: bool,
    /// Per steel furnace: tick its loaded steel finishes, and steel loaded so far.
    pub steel_busy: Vec<i64>,
    pub steel_loaded: Vec<i64>,
}

impl MicroProgress {
    pub fn steel_total(&self) -> i64 {
        self.steel_loaded.iter().sum()
    }

    /// Tick the 50th steel plate is smelted, once all 50 are loaded.
    pub fn steel_done_tick(&self) -> Option<i64> {
        (self.steel_total() >= STEEL_PLATES).then(|| self.steel_busy.iter().copied().max().unwrap_or(0) + STEEL_DONE_MARGIN)
    }
}

/// Structural key: smelter slot states, built blocks, consumed rock/wreck/tree sets, and the character position.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MicroKey {
    masks: [u64; 3],
    trees: Vec<usize>,
    /// (placed, drilled bitmask) per metal.
    smelters: [(u8, u16); 2],
    coal_built: bool,
    stone_drills: u8,
    power: bool,
    labs: u8,
    red_loaded: i64,
    steel_built: bool,
    steel_loaded: i64,
    pos: (i64, i64),
}

/// Trade-off profile: every entry is "higher is better" (ticks are negated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroDominance(Vec<i64>);

/// Geometry, routes, and recipe expansion for one seed + [`ScheduleConfig`].
pub struct MicroLayout<'p> {
    pub steel: Arc<SteelAxeLayout>,
    bom: BillOfMaterials<'p>,
    /// [`CRAFTS`] with the stone drills' output chest resolved.
    crafts: [&'static str; CRAFTS.len()],
    /// Ideal hand-craft ticks of one run of each of `crafts` from raw materials.
    unit_ticks: [i64; CRAFTS.len()],
    /// Huge and big rocks (bitmasks over `huge_rocks` / `big_rocks`) inside a tree's selection box: mining at the
    /// rock's position could select the tree instead, so search never mines them.
    covered_rocks: [u64; 2],
}

impl<'p> MicroLayout<'p> {
    pub fn new(steel: Arc<SteelAxeLayout>, prototypes: &'p Prototypes) -> Self {
        let bom = BillOfMaterials::new(prototypes);
        let mut crafts = CRAFTS;
        crafts[CHEST] = stone_chest(&steel);
        let unit_ticks = crafts.map(|c| bom.expand(&[(c, 1)], |_| 0).map_or(30, |d| d.craft_ticks.max(1)));
        let covered_rocks = [covered(&steel, &steel.huge_rocks, prototypes), covered(&steel, &steel.big_rocks, prototypes)];
        Self { steel, bom, crafts, unit_ticks, covered_rocks }
    }

    /// Huge rocks mined or never to be mined.
    fn huge_done(&self, st: &MicroProgress) -> u64 {
        st.huge_mined | self.covered_rocks[0]
    }

    /// Big rocks mined or never to be mined.
    fn big_done(&self, st: &MicroProgress) -> u64 {
        st.big_mined | self.covered_rocks[1]
    }

    /// The stone drills' output chest.
    pub fn chest(&self) -> &'static str {
        self.crafts[CHEST]
    }
}

/// Bitmask of `rocks` lying inside any tree's selection box.
fn covered(l: &SteelAxeLayout, rocks: &[Point], p: &Prototypes) -> u64 {
    let trees: Vec<_> = p.entities.values().filter(|e| e.kind == "tree").map(|e| e.selection_box).collect();
    let (Some(left), Some(top), Some(right), Some(bottom)) = (
        trees.iter().map(|b| b.left_top.x).reduce(f64::min),
        trees.iter().map(|b| b.left_top.y).reduce(f64::min),
        trees.iter().map(|b| b.right_bottom.x).reduce(f64::max),
        trees.iter().map(|b| b.right_bottom.y).reduce(f64::max),
    ) else {
        return 0;
    };
    let mut mask = 0;
    for (i, r) in rocks.iter().enumerate().take(64) {
        let inside = |t: &Point| (left..=right).contains(&(r.x - t.x)) && (top..=bottom).contains(&(r.y - t.y));
        if l.sites.trees.iter().any(inside) {
            mask |= 1 << i;
        }
    }
    mask
}

/// Stone drills output into wooden chests when a tree grows near spawn, else into iron chests (8 plates, no wood).
fn stone_chest(l: &SteelAxeLayout) -> &'static str {
    let spawn = l.sites.spawn;
    if l.sites.trees.iter().any(|&t| dist(t, spawn) <= NEAR_TREE) { "wooden-chest" } else { "iron-chest" }
}

impl std::ops::Deref for MicroLayout<'_> {
    type Target = SteelAxeLayout;
    fn deref(&self) -> &SteelAxeLayout {
        &self.steel
    }
}

/// Steel Axe% Split 1 (`Spawn -> power + labs placed and fuelled`) as a micro search domain.
pub struct SteelAxeSplit1<'p>(PhantomData<&'p Prototypes>);

/// Steel Axe% Split 2 (`Power online -> 50 steel plates smelted`) as a micro search domain.
pub struct SteelAxeSplit2<'p>(PhantomData<&'p Prototypes>);

// ---------------------------------------------------------------------------------------------------------------
// State queries
// ---------------------------------------------------------------------------------------------------------------

fn slots(layout: &SteelAxeLayout, metal: Metal) -> &[DrillFurnaceSlot] {
    match metal {
        Metal::Iron => &layout.iron_slots,
        Metal::Copper => &layout.copper_slots,
    }
}

fn drilled(sim: &SimState<'_>, metal: Metal) -> usize {
    sim.smelters(metal).iter().filter(|sm| sm.has_drill).count()
}

/// Held plus queued count of `item`.
fn stock(sim: &SimState<'_>, item: &str) -> i64 {
    sim.inv.get(item) + sim.pending.iter().filter(|e| e.1 == item).map(|e| e.2).sum::<i64>()
}

fn n_labs(layout: &SteelAxeLayout) -> i64 {
    layout.power_block.labs.len() as i64
}

fn boiler_coal(layout: &SteelAxeLayout) -> i64 {
    25.min(10 + 4 * n_labs(layout))
}

fn n_steel(layout: &SteelAxeLayout) -> i64 {
    layout.steel_row.furnaces.len() as i64
}

/// Coal fuelling each steel furnace: 2 coal smelt 5 steel, more than the 4 a furnace gets on a row of >= 13.
fn steel_furnace_coal(layout: &SteelAxeLayout) -> i64 {
    if n_steel(layout) >= 25 { 1 } else { 2 }
}

/// Steel one fuelled steel furnace can smelt.
fn steel_furnace_cap(layout: &SteelAxeLayout) -> i64 {
    steel_furnace_coal(layout) * COAL_KJ / STEEL_PLATE_KJ
}

/// Boiler burn ticks per coal under the labs' load.
fn boiler_rate(layout: &SteelAxeLayout) -> i64 {
    3600 / n_labs(layout).max(1)
}

/// Items still to be placed (held and queued items count as not yet placed), by [`CRAFTS`] index: Split-1 items
/// until power is online, then the remaining smelters, the steel row, and red science still to load.
fn wanted(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress) -> [i64; CRAFTS.len()] {
    let n_coal = layout.coal_loop.drills.len() as i64;
    let n_stone = layout.stone_slots.len() as i64;
    let rem = |metal| slots(layout, metal).len().saturating_sub(sim.smelters(metal).len()) as i64;
    let undrilled = |metal| slots(layout, metal).len().saturating_sub(drilled(sim, metal)) as i64;
    let stone_open = sim.stone_drills.is_empty();
    let power = !sim.power_built;
    let pb = &layout.power_block;
    let steel_row = if sim.power_built && !st.steel_built { n_steel(layout) } else { 0 };
    let red = if sim.power_built { RED_PACKS - st.red_loaded } else { 0 };
    [
        undrilled(Metal::Iron) + undrilled(Metal::Copper) + if sim.coal_state.is_none() { n_coal } else { 0 } + if stone_open { n_stone } else { 0 },
        rem(Metal::Iron) + rem(Metal::Copper) + steel_row,
        if stone_open { n_stone } else { 0 },
        i64::from(power),
        i64::from(power),
        i64::from(power),
        if power { pb.poles.len() as i64 } else { 0 },
        if power { n_labs(layout) } else { 0 },
        red,
    ]
}

fn recipe_yield(sim: &SimState<'_>, layout: &MicroLayout<'_>, craft: usize) -> i64 {
    sim.p.recipes.get(layout.crafts[craft]).map_or(1, |r| (r.products[0].1 as i64).max(1))
}

/// Recipe runs of each of [`CRAFTS`] still to queue.
fn craft_runs_needed(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress) -> [i64; CRAFTS.len()] {
    let wanted = wanted(sim, layout, st);
    let mut runs = [0; CRAFTS.len()];
    for (c, w) in wanted.into_iter().enumerate() {
        let net = w - stock(sim, layout.crafts[c]);
        if net > 0 {
            let y = recipe_yield(sim, layout, c);
            runs[c] = (net + y - 1) / y;
        }
    }
    runs
}

/// Raw `raw_item` short of crafting `runs` runs of `craft` from held inventory alone.
fn raw_deficit(sim: &SimState<'_>, layout: &MicroLayout<'_>, craft: usize, runs: i64, raw_item: &str) -> i64 {
    let n = runs * recipe_yield(sim, layout, craft);
    layout.bom.expand_raw(&[(layout.crafts[craft], n)], |i| sim.inv.get(i), [raw_item]).map_or(0, |(raw, _)| raw[0])
}

/// Most runs (<= `max`) of `craft` held inventory covers.
fn max_affordable(sim: &SimState<'_>, layout: &MicroLayout<'_>, craft: usize, max: i64) -> i64 {
    let y = recipe_yield(sim, layout, craft);
    let ok = |k: i64| layout.bom.expand_raw(&[(layout.crafts[craft], k * y)], |i| sim.inv.get(i), []).is_ok_and(|(_, any)| !any);
    if max <= 0 || !ok(1) {
        return 0;
    }
    let (mut lo, mut hi) = (1, max);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if ok(mid) { lo = mid } else { hi = mid - 1 }
    }
    lo
}

/// Plates stored in `metal` smelters at the current tick.
fn stored_total(sim: &SimState<'_>, metal: Metal) -> i64 {
    sim.smelters(metal).iter().map(|sm| sm.clone().available(sim.tick)).sum()
}

/// First tick plates stored across `metal` smelters reach `target` with nothing taken.
fn plates_tick(sim: &SimState<'_>, metal: Metal, target: i64) -> Option<i64> {
    let at = |t: i64| sim.smelters(metal).iter().map(|sm| sm.clone().available(t)).sum::<i64>();
    let (mut lo, mut hi) = (sim.tick, sim.tick + PLATE_EVENT_HORIZON);
    if at(lo) >= target || at(hi) < target {
        return None;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if at(mid) >= target { hi = mid } else { lo = mid }
    }
    Some(hi)
}

/// Walk ticks between two points: the exact POI route when both are layout POIs, else a straight-line estimate.
fn walk_est(sim: &SimState<'_>, from: Point, to: Point) -> i64 {
    if dist(from, to) <= 0.1 {
        return 0;
    }
    sim.route_cache.poi_route(from, to).map_or_else(|| walk_ticks(from, to, sim.speed), |r| r.1)
}

/// The stand where a crafted item is used next.
fn stand_for(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress, craft: usize) -> Option<Point> {
    let next_slot = |metal| slots(layout, metal).get(sim.smelters(metal).len()).map(|s| s.stand);
    let undrilled = |metal: Metal| sim.smelters(metal).iter().find(|sm| !sm.has_drill).map(|sm| sm.slot.stand);
    let steel_row = (sim.power_built && !st.steel_built).then_some(layout.steel_row.stand);
    match CRAFTS[craft] {
        "stone-furnace" => next_slot(Metal::Iron).or_else(|| next_slot(Metal::Copper)).or(steel_row),
        "automation-science-pack" => (sim.power_built && st.red_loaded < RED_PACKS).then_some(layout.power_block.stand),
        "burner-mining-drill" => undrilled(Metal::Iron)
            .or_else(|| undrilled(Metal::Copper))
            .or_else(|| sim.coal_state.is_none().then_some(layout.coal_loop.stand)),
        "wooden-chest" => layout.stone_slots.first().map(|s| s.stand),
        _ => (!sim.power_built).then_some(layout.power_block.stand),
    }
}

/// Whether `sim` is a search sim (fast routing, no steps) rather than an exact replay.
fn searching(sim: &SimState<'_>) -> bool {
    sim.fast_routing && !sim.record_steps
}

/// Last tick a queued item may land and still be held when a step aimed at `target` fires.
fn reach_deadline(sim: &SimState<'_>, target: Point) -> i64 {
    let slack = if searching(sim) { SEARCH_READY_SLACK } else { 0 };
    if sim.walk_end > sim.tick { sim.reach_tick(target).min(sim.walk_end - ARRIVAL_MARGIN) - slack } else { sim.tick }
}

/// `item` held or queued to land by the time a step aimed at `target` fires.
fn ready_count(sim: &SimState<'_>, item: &str, target: Point) -> i64 {
    let deadline = reach_deadline(sim, target);
    sim.inv.get(item) + sim.pending.iter().filter(|e| e.1 == item && e.0 <= deadline).map(|e| e.2).sum::<i64>()
}

/// Fail unless every `(item, count)` is held, or queued to land by the time a step aimed at `target` fires.
fn ready_by_reach(sim: &SimState<'_>, needs: &[(&str, i64)], target: Point) -> SimResult<()> {
    let deadline = reach_deadline(sim, target);
    for &(item, need) in needs {
        let have = sim.inv.get(item);
        let incoming: i64 = sim.pending.iter().filter(|e| e.1 == item && e.0 <= deadline).map(|e| e.2).sum();
        if have + incoming < need {
            sim_bail!("{need} {item} not ready by reach (have {have}, {incoming} queued in time)");
        }
    }
    Ok(())
}

/// Ticks to get the stone still needed: drill time once stone drills run, else character time, with remaining rocks
/// (~13 ticks per stone including the walk) before hand-mining ore at [`MINE_ORE_TICKS`] per stone.
fn stone_ticks(sim: &SimState<'_>, l: &MicroLayout<'_>, st: &MicroProgress) -> i64 {
    let need = stone_needed(sim, l, st).max(0);
    if !sim.stone_drills.is_empty() {
        return need * 240 / sim.stone_drills.len() as i64;
    }
    let unmined = |mask: u64, n: usize| (0..n.min(64)).filter(|&i| mask & (1 << i) == 0).count() as i64;
    let rocks = 24 * unmined(l.huge_done(st), l.huge_rocks.len()) + 19 * unmined(l.big_done(st), l.big_rocks.len());
    need.min(rocks) * 13 + (need - rocks).max(0) * MINE_ORE_TICKS
}

fn nearest_unset(mask: u64, points: &[Point], from: Point) -> Option<usize> {
    (0..points.len().min(64))
        .filter(|&i| mask & (1 << i) == 0)
        .min_by(|&a, &b| dist(points[a], from).total_cmp(&dist(points[b], from)))
}

/// Wood still needed for poles and stone-drill chests.
fn wood_needed(sim: &SimState<'_>, layout: &MicroLayout<'_>) -> i64 {
    let chests = if sim.stone_drills.is_empty() && layout.chest() == "wooden-chest" {
        2 * (layout.stone_slots.len() as i64 - stock(sim, "wooden-chest")).max(0)
    } else {
        0
    };
    let poles = if sim.power_built {
        0
    } else {
        ((layout.power_block.poles.len() as i64 - stock(sim, "small-electric-pole")).max(0) + 1) / 2
    };
    chests + poles
}

/// Stone still needed (furnaces + drills + boiler, then the steel row), net of held stone and furnaces.
fn stone_needed(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress) -> i64 {
    let runs = craft_runs_needed(sim, layout, st);
    let furnaces = runs[DRILL] + runs[FURNACE] + runs[BOILER];
    // Until power is online the steel row is not yet in `runs`.
    let steel_row = if sim.power_built { 0 } else { n_steel(layout) };
    5 * (furnaces + steel_row) - sim.inv.get("stone")
}

/// Coal the opening still needs before the coal loop runs: the loop's seed, the boiler, and refuels due soon.
fn coal_needed(sim: &SimState<'_>, layout: &SteelAxeLayout) -> i64 {
    if sim.coal_state.is_some() {
        return 0;
    }
    let low = [Metal::Iron, Metal::Copper]
        .into_iter()
        .flat_map(|m| sim.smelters(m).iter())
        .filter(|sm| sm.fuel_until - sim.tick < LOW_FUEL_TICKS)
        .count() as i64;
    layout.coal_loop.drills.len() as i64 + 2 * low + 4 - sim.inv.get("coal")
}

// ---------------------------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------------------------

/// Upcoming actionable events: sim deadlines and loss events (single plates excluded), plate thresholds that make
/// the next craft or steel load affordable, arrival-ready craft leads, labs running dry, research completion, and
/// the 50th steel plate.
fn events(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress) -> Vec<(i64, WaitTarget)> {
    let l = layout;
    let mut out: Vec<(i64, WaitTarget)> = sim
        .next_events_except_plates()
        .into_iter()
        .map(|e| (e.tick, WaitTarget::Event(e.kind)))
        .collect();
    let runs = craft_runs_needed(sim, l, st);
    let horizon = craft_horizon(sim);
    let steel_left = STEEL_PLATES - st.steel_total();
    for metal in [Metal::Iron, Metal::Copper] {
        if sim.smelters(metal).is_empty() {
            continue;
        }
        let stored = stored_total(sim, metal);
        let mut targets = BTreeSet::new();
        for (c, &r) in runs.iter().enumerate() {
            if r <= 0 {
                continue;
            }
            let fit = ((horizon / layout.unit_ticks[c]).max(1)).min(r);
            for k in [1, fit] {
                let d = raw_deficit(sim, layout, c, k, metal.plate());
                if d > 0 {
                    targets.insert(stored + d);
                }
            }
        }
        if metal == Metal::Iron && st.steel_built && st.red_loaded >= RED_PACKS && steel_left > 0 {
            let held = sim.inv.get("iron-plate");
            for k in [steel_left.min(n_steel(l)), steel_left] {
                if 5 * k > held {
                    targets.insert(stored + 5 * k - held);
                }
            }
        }
        for target in targets {
            if let Some(t) = plates_tick(sim, metal, target) {
                out.push((t, WaitTarget::Plates { metal, stored: target }));
            }
        }
    }
    for c in 0..CRAFTS.len() {
        if let Some(t) = craft_lead_tick(sim, l, st, c) {
            out.push((t, WaitTarget::CraftLead { craft: c as u8 }));
        }
    }
    for target in [WaitTarget::LabIdle, WaitTarget::Research, WaitTarget::SteelDone] {
        if let Some(t) = split2_event_tick(sim, st, target) {
            out.push((t, target));
        }
    }
    out
}

/// Tick of a Split-2 [`WaitTarget`] (labs running dry, research completion, the 50th steel plate), if ahead.
fn split2_event_tick(sim: &SimState<'_>, st: &MicroProgress, target: WaitTarget) -> Option<i64> {
    if !sim.power_built {
        return None;
    }
    let t = match target {
        WaitTarget::LabIdle if st.red_loaded < RED_PACKS => sim.lab_busy_until.iter().copied().filter(|&t| t > sim.tick).min(),
        WaitTarget::Research if st.red_loaded >= RED_PACKS => sim.tech_done_tick("steel-processing"),
        WaitTarget::SteelDone => st.steel_done_tick(),
        _ => None,
    };
    t.filter(|&t| t > sim.tick)
}

/// Earliest future tick at which a walk to the stand using queued `craft` items arrives just as they land.
fn craft_lead_tick(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress, craft: usize) -> Option<i64> {
    let stand = stand_for(sim, layout, st, craft)?;
    let walk = walk_est(sim, sim.pos, stand);
    sim.pending
        .iter()
        .filter(|e| e.1 == layout.crafts[craft])
        .map(|e| e.0 - walk - ARRIVAL_MARGIN - SEARCH_READY_SLACK)
        .filter(|&t| t > sim.tick)
        .min()
}

/// The tick `target` happens on the current sim, if still ahead.
fn target_tick(sim: &SimState<'_>, layout: &MicroLayout<'_>, st: &MicroProgress, target: WaitTarget) -> Option<i64> {
    let t = match target {
        WaitTarget::Event(kind) => sim.next_events_except_plates().into_iter().filter(|e| e.kind == kind).map(|e| e.tick).min(),
        WaitTarget::Plates { metal, stored } => plates_tick(sim, metal, stored),
        WaitTarget::CraftLead { craft } => craft_lead_tick(sim, layout, st, craft as usize),
        WaitTarget::LabIdle | WaitTarget::Research | WaitTarget::SteelDone => split2_event_tick(sim, st, target),
    };
    t.filter(|&t| t > sim.tick)
}

/// Hand-craft queue horizon for the current phase.
fn craft_horizon(sim: &SimState<'_>) -> i64 {
    if sim.power_built { SPLIT2_CRAFT_HORIZON } else { CRAFT_HORIZON }
}

// ---------------------------------------------------------------------------------------------------------------
// Action execution
// ---------------------------------------------------------------------------------------------------------------

fn metal_label(metal: Metal) -> &'static str {
    match metal {
        Metal::Iron => "iron",
        Metal::Copper => "copper",
    }
}

fn execute<'a>(
    sim: &mut SimState<'a>,
    st: &MicroProgress,
    action: &SteelAxeMicroAction,
    layout: &'a MicroLayout<'_>,
) -> SimResult<MicroProgress> {
    use SteelAxeMicroAction as A;
    let mut next = st.clone();
    if !matches!(action, A::Craft { .. }) {
        next.craft_run = 0;
        next.last_craft = 0;
    }
    let l: &'a SteelAxeLayout = &layout.steel;
    match *action {
        A::LootWreck { idx } => {
            let Some(w) = l.iron_wrecks.get(idx) else { sim_bail!("no wreck {idx}") };
            if st.wrecks & (1 << idx) != 0 {
                sim_bail!("wreck {idx} already looted");
            }
            // Loot from the opening's point unless something built since covers it.
            let toward = l.iron_slots[0].stand;
            let lp = match loot_point(&l.sites, w, toward, sim.p) {
                Ok(lp) if sim.clear(lp) => lp,
                _ => loot_point_after(&l.sites, &l.sites_after, w, toward, sim.p)?,
            };
            sim.walk_to(lp, &note!(sim, "Walk to {}", w.name))?;
            let plates = w.items["iron-plate"];
            sim.take(w.position, "iron-plate", plates, "chest", &note!(sim, "Loot {plates} iron plates"));
            next.wrecks |= 1 << idx;
        }
        A::MineHugeRock { idx } => {
            let Some(&rock) = l.huge_rocks.get(idx) else { sim_bail!("no huge rock {idx}") };
            if st.huge_mined & (1 << idx) != 0 {
                sim_bail!("huge rock {idx} already mined");
            }
            mine_huge_rock(sim, &l.sites, rock)?;
            next.huge_mined |= 1 << idx;
        }
        A::MineBigRock { idx } => {
            let Some(&rock) = l.big_rocks.get(idx) else { sim_bail!("no big rock {idx}") };
            if st.big_mined & (1 << idx) != 0 {
                sim_bail!("big rock {idx} already mined");
            }
            mine_big_rock(sim, &l.sites, rock)?;
            next.big_mined |= 1 << idx;
        }
        A::ChopTree => {
            // Prefer trees inside the factory's walk grid; a remote grove is the only wood on some seeds.
            let tree = match chop_tree(sim, &l.base, &st.used_trees, false) {
                Ok(tree) => tree,
                Err(_) => chop_tree(sim, &l.base, &st.used_trees, true)?,
            };
            next.used_trees.push(tree);
        }
        A::MineOre { ore, count } => {
            let target = match ore {
                HandOre::Iron => l.handmine_ore,
                HandOre::Coal => l.handmine_coal,
                HandOre::Stone => l.handmine_stone,
            };
            let Some((stand, tile)) = target else { sim_bail!("no hand-mining {} tile", ore.item()) };
            if count <= 0 {
                sim_bail!("mine at least 1 ore");
            }
            sim.walk_to(stand, &note!(sim, "Walk to {} for hand-mining", ore.item()))?;
            sim.try_mine_ore(tile, count, MINE_ORE_TICKS, ore.item(), &note!(sim, "Hand-mine {count} {}", ore.item()))?;
            match ore {
                HandOre::Iron => next.iron_mined += count,
                HandOre::Coal => next.coal_mined += count,
                HandOre::Stone => next.stone_mined += count,
            }
        }
        A::PlaceFurnace { metal, fuel } => {
            let idx = sim.smelters(metal).len();
            let Some(slot) = slots(l, metal).get(idx) else { sim_bail!("no free {} slot", metal_label(metal)) };
            if sim.inv.get("coal") < fuel {
                sim_bail!("need {fuel} coal to fuel the furnace");
            }
            sim.ensure_stand(slot.stand, slot.furnace, &note!(sim, "Walk to {} slot {}", metal_label(metal), idx + 1))?;
            ready_by_reach(sim, &[("stone-furnace", 1)], slot.furnace)?;
            sim.place_furnace_only(slot, metal, fuel, &note!(sim, "Place {} furnace {} (no drill yet)", metal_label(metal), idx + 1))?;
        }
        A::AttachDrill { metal, idx, fuel } => {
            let Some(sm) = sim.smelters(metal).get(idx) else { sim_bail!("no {} smelter {idx}", metal_label(metal)) };
            let slot = sm.slot.clone();
            sim.ensure_stand(slot.stand, slot.drill, &note!(sim, "Walk to {} drill {}", metal_label(metal), idx + 1))?;
            ready_by_reach(sim, &[("burner-mining-drill", 1)], slot.drill)?;
            let (amount, item) = match fuel {
                DrillFuel::Coal(n) => (n, "coal"),
                DrillFuel::Wood => (1, "wood"),
            };
            sim.attach_drill(metal, idx, amount, item, &note!(sim, "Place {} drill {}", metal_label(metal), idx + 1))?;
        }
        A::FeedOre { metal, idx, count } => {
            sim.feed_furnace_ore_checked(metal, idx, count, &note!(sim, "Feed {count} {} to furnace {}", metal.ore(), idx + 1))?;
        }
        A::ServiceSmelters { metal, refuel } => {
            // Search prunes visits with nothing to do; an exact replay, whose timing differs slightly, just moves on.
            let (plates, fuelled) = sim.service_smelters_now(metal, refuel, 0)?;
            if plates == 0 && fuelled == 0 && searching(sim) {
                sim_bail!("nothing to service at the {} smelters", metal_label(metal));
            }
        }
        A::HarvestCoalLoop => {
            if sim.harvest_coal_loop_now(0)? == 0 && searching(sim) {
                sim_bail!("no coal ready in the coal loop");
            }
        }
        A::HarvestStoneDrills { refuel } => {
            let coal = sim.inv.get("coal");
            if sim.harvest_stone_drills_now(refuel)? == 0 && sim.inv.get("coal") == coal && searching(sim) {
                sim_bail!("nothing to do at the stone drills");
            }
        }
        A::BuildCoalLoop => {
            if sim.coal_state.is_some() {
                sim_bail!("coal loop already built");
            }
            let coal_loop = &l.coal_loop;
            let n = coal_loop.drills.len() as i64;
            if n == 0 || sim.inv.get("coal") < n {
                sim_bail!("need {n} coal to seed the coal loop");
            }
            sim.walk_to(coal_loop.stand, "Walk to coal loop")?;
            ready_by_reach(sim, &[("burner-mining-drill", n)], coal_loop.drills[0].position)?;
            for (i, d) in coal_loop.drills.iter().enumerate() {
                sim.build(d, &note!(sim, "Place coal loop drill {}", i + 1))?;
                sim.put(d.position, "coal", 1, "fuel", &note!(sim, "Seed coal loop drill {}", i + 1))?;
            }
            sim.coal_state = Some(CoalLoopState { coal_loop, start_tick: sim.tick, taken: vec![0; n as usize] });
        }
        A::BuildStoneDrills => {
            let n = l.stone_slots.len() as i64;
            if n == 0 || !sim.stone_drills.is_empty() {
                sim_bail!("no stone drills to build");
            }
            if sim.inv.get("coal") < 4 * n {
                sim_bail!("need {} coal to fuel the stone drills", 4 * n);
            }
            for (i, s) in l.stone_slots.iter().enumerate() {
                let drill = EntityPlacement { item: "burner-mining-drill".into(), position: s.drill, direction: Some(s.direction) };
                let chest_pos = drill_output(&drill, sim.p).centre();
                sim.ensure_stand(s.stand, s.drill, &note!(sim, "Walk to stone drill {}", i + 1))?;
                if i == 0 {
                    ready_by_reach(sim, &[("burner-mining-drill", n), (layout.chest(), n)], s.drill)?;
                }
                sim.build(&drill, &note!(sim, "Place stone drill {}", i + 1))?;
                let chest = EntityPlacement { item: layout.chest().into(), position: chest_pos, direction: None };
                sim.build(&chest, &note!(sim, "Place stone chest {}", i + 1))?;
                sim.put(s.drill, "coal", 4, "fuel", &note!(sim, "Fuel stone drill {}", i + 1))?;
                let tick = sim.tick;
                sim.stone_drills.push(StoneDrillState::new(s.drill, chest_pos, s.stand, tick, tick + 4 * 1500));
            }
        }
        A::BuildPowerAndLabs => {
            if sim.power_built {
                sim_bail!("power already built");
            }
            let pb = &l.power_block;
            let labs = n_labs(l);
            let coal = boiler_coal(l);
            if labs == 0 || sim.inv.get("coal") < coal {
                sim_bail!("need {coal} coal for the boiler");
            }
            sim.walk_to(pb.stand, "Walk to shoreline power & lab block")?;
            let needs = [
                ("offshore-pump", 1),
                ("boiler", 1),
                ("steam-engine", 1),
                ("small-electric-pole", pb.poles.len() as i64),
                ("lab", labs),
            ];
            ready_by_reach(sim, &needs, pb.pump.position)?;
            sim.build(&pb.pump, "Place offshore pump")?;
            sim.build(&pb.boiler, "Place boiler")?;
            sim.put(pb.boiler.position, "coal", coal, "fuel", "Fuel boiler with coal")?;
            sim.boiler_fuel_until = sim.tick + coal * (3600 / labs);
            sim.build(&pb.engine, "Place steam engine")?;
            for (i, pole) in pb.poles.iter().enumerate() {
                sim.build(pole, &note!(sim, "Place small electric pole {}", i + 1))?;
            }
            for (i, lab) in pb.labs.iter().enumerate() {
                sim.build(lab, &note!(sim, "Place lab {}", i + 1))?;
            }
            sim.power_built = true;
            sim.labs_built = pb.labs.len();
            sim.set_tech("steel-processing", "Queue steel-processing research");
            next.boiler_coal = coal;
        }
        A::Craft { craft, count } => {
            let c = craft as usize;
            if c >= CRAFTS.len() {
                sim_bail!("unknown craft {craft}");
            }
            if st.craft_run > 0 && !follows_canonically(st.last_craft as usize, c) {
                sim_bail!("crafts at one decision point follow canonical order");
            }
            let item = layout.crafts[c];
            sim.craft_now(item, count, &note!(sim, "Craft {count} {item}"))?;
            next.craft_run = st.craft_run.saturating_add(1);
            next.last_craft = craft;
        }
        A::BuildSteelRow => {
            let row = &l.steel_row;
            let n = n_steel(l);
            if !sim.power_built || st.steel_built || n == 0 {
                sim_bail!("no steel row to build");
            }
            let coal = steel_furnace_coal(l);
            if sim.inv.get("coal") < coal * n {
                sim_bail!("need {} coal to fuel the steel row", coal * n);
            }
            sim.walk_to(row.stand, "Walk to steel smelting row")?;
            ready_by_reach(sim, &[("stone-furnace", n)], row.furnaces[0].position)?;
            for (i, f) in row.furnaces.iter().enumerate() {
                sim.build(f, &note!(sim, "Place steel furnace {}", i + 1))?;
                sim.put(f.position, "coal", coal, "fuel", &note!(sim, "Fuel steel furnace {}", i + 1))?;
            }
            next.steel_built = true;
            next.steel_busy = vec![0; n as usize];
            next.steel_loaded = vec![0; n as usize];
        }
        A::LoadLabs { count } => {
            let pb = &l.power_block;
            if !sim.power_built || count <= 0 || st.red_loaded + count > RED_PACKS {
                sim_bail!("cannot load {count} red science");
            }
            sim.walk_to(pb.stand, "Walk to labs to load red science")?;
            ready_by_reach(sim, &[("automation-science-pack", count)], pb.labs[0].position)?;
            let done = sim.load_labs(&pb.labs, count, RED_LAB_TICKS)?;
            // Labs only research while the boiler burns.
            if sim.boiler_fuel_until < done {
                sim_bail!("boiler fuel runs out at {} before the labs finish at {done}", sim.boiler_fuel_until);
            }
            next.red_loaded += count;
            if next.red_loaded >= RED_PACKS {
                sim.set_tech_done("steel-processing", done);
            }
        }
        A::FuelBoiler { coal } => {
            let pb = &l.power_block;
            if !sim.power_built || coal <= 0 || sim.inv.get("coal") < coal || st.boiler_coal + coal > BOILER_COAL_CAP {
                sim_bail!("cannot put {coal} coal into the boiler");
            }
            sim.walk_to(pb.stand, "Walk to boiler")?;
            sim.put(pb.boiler.position, "coal", coal, "fuel", "Top up boiler with coal")?;
            sim.boiler_fuel_until = sim.boiler_fuel_until.max(sim.tick) + coal * boiler_rate(l);
            next.boiler_coal += coal;
        }
        A::LoadSteelRow => {
            let row = &l.steel_row;
            let left = STEEL_PLATES - st.steel_total();
            if !st.steel_built || left <= 0 {
                sim_bail!("no steel left to load");
            }
            sim.walk_to(row.stand, "Walk to steel row to load iron")?;
            let reach = sim.reach_tick(row.furnaces[0].position);
            if sim.tech_done_tick("steel-processing").is_none_or(|t| t > reach) {
                sim_bail!("steel-processing not researched by reach");
            }
            let cap = steel_furnace_cap(l);
            let k = (sim.inv.get("iron-plate") / 5).min(left);
            if k <= 0 {
                sim_bail!("no iron to load into the steel row");
            }
            // Each steel goes to the furnace that would finish it first.
            let mut share = vec![0i64; row.furnaces.len()];
            for _ in 0..k {
                let best = (0..share.len())
                    .filter(|&i| next.steel_loaded[i] + share[i] < cap)
                    .min_by_key(|&i| (next.steel_busy[i].max(reach) + share[i] * STEEL_PLATE_TICKS, i));
                let Some(best) = best else { break };
                share[best] += 1;
            }
            for (i, f) in row.furnaces.iter().enumerate() {
                let k = share[i];
                if k > 0 {
                    sim.put(f.position, "iron-plate", 5 * k, "input", &note!(sim, "Load {} iron plates for {k} steel", 5 * k))?;
                    next.steel_busy[i] = next.steel_busy[i].max(sim.tick) + k * STEEL_PLATE_TICKS;
                    next.steel_loaded[i] += k;
                }
            }
        }
        A::WaitNextEvent(target) => {
            let mut t = target_tick(sim, layout, st, target);
            if !searching(sim) && matches!(target, WaitTarget::Event(kind) if kind.is_loss()) {
                // Search only waits for the earliest event. A loss deadline that exact timing has already dealt with
                // (say, a burner refuelled one visit earlier) moves far out; stop at whatever now comes first instead.
                let first = events(sim, layout, st).into_iter().map(|e| e.0).filter(|&e| e > sim.tick).min();
                t = t.into_iter().chain(first).min();
            }
            if let Some(t) = t {
                sim.wait_until(t, &note!(sim, "Wait for {target:?}"));
            }
        }
    }
    Ok(next)
}

// ---------------------------------------------------------------------------------------------------------------
// Legal actions
// ---------------------------------------------------------------------------------------------------------------

fn legal(sim: &mut SimState<'_>, st: &MicroProgress, layout: &MicroLayout<'_>, split: Split) -> Vec<SteelAxeMicroAction> {
    use SteelAxeMicroAction as A;
    let complete = match split {
        Split::One => is_split1_complete(sim),
        Split::Two => !sim.power_built || is_split2_complete(sim, st),
    };
    if complete {
        return Vec::new();
    }
    sim.sync_crafts();
    let l = layout;
    let mut out = Vec::new();
    let coal = sim.inv.get("coal");
    let wood = sim.inv.get("wood");

    // Crafts first (canonical craft-before-act), horizon-bounded and deduplicated.
    let queue = (sim.craft_end - sim.tick).max(0);
    let horizon = craft_horizon(sim);
    if st.craft_run < MAX_CRAFT_RUN && queue <= horizon {
        let runs = craft_runs_needed(sim, l, st);
        for c in 0..CRAFTS.len() {
            if st.craft_run > 0 && !follows_canonically(st.last_craft as usize, c) {
                continue;
            }
            if runs[c] <= 0 || !sim.recipe_unlocked_now(layout.crafts[c]) {
                continue;
            }
            let fit = ((horizon - queue) / layout.unit_ticks[c]).max(1);
            let afford = max_affordable(sim, layout, c, runs[c].min(fit));
            for count in BTreeSet::from([1.min(afford), afford]) {
                if count > 0 {
                    out.push(A::Craft { craft: c as u8, count });
                }
            }
        }
    }

    // Opening resources.
    let unlooted = (0..l.iron_wrecks.len().min(64)).filter(|&i| st.wrecks & (1 << i) == 0);
    let wreck_points: Vec<Point> = l.iron_wrecks.iter().map(|w| w.position).collect();
    if let Some(i) = unlooted.min_by(|&a, &b| dist(wreck_points[a], sim.pos).total_cmp(&dist(wreck_points[b], sim.pos)))
        && !sim.power_built
    {
        out.push(A::LootWreck { idx: i });
    }
    let stone_short = stone_needed(sim, l, st) > 0 && sim.stone_drills.is_empty();
    let coal_short = coal_needed(sim, l) > 0;
    if stone_short || coal_short {
        if let Some(i) = nearest_unset(l.huge_done(st), &l.huge_rocks, sim.pos) {
            out.push(A::MineHugeRock { idx: i });
        }
    }
    if stone_short {
        if let Some(i) = nearest_unset(l.big_done(st), &l.big_rocks, sim.pos) {
            out.push(A::MineBigRock { idx: i });
        }
        if l.handmine_stone.is_some() && st.stone_mined < STONE_MINE_CAP {
            out.push(A::MineOre { ore: HandOre::Stone, count: 10 });
        }
    }
    if coal_short && l.handmine_coal.is_some() && st.coal_mined < COAL_MINE_CAP {
        for count in [4, 12] {
            out.push(A::MineOre { ore: HandOre::Coal, count });
        }
    }
    if wood < wood_needed(sim, l) && st.used_trees.len() < l.sites.trees.len() {
        out.push(A::ChopTree);
    }

    // Iron hand-mining into furnaces (1 ore at a time, or a small batch).
    let iron_room: i64 = sim.iron_smelters.iter().map(|sm| sm.fuel_room_ore()).max().unwrap_or(0);
    if l.handmine_ore.is_some() && st.iron_mined < IRON_MINE_CAP && iron_room > sim.inv.get("iron-ore") {
        for count in [1, 5] {
            out.push(A::MineOre { ore: HandOre::Iron, count });
        }
    }
    let ore = sim.inv.get("iron-ore");
    if ore > 0 {
        // Prefer an undrilled furnace that is burning; else any furnace with room.
        let target = sim
            .iron_smelters
            .iter()
            .enumerate()
            .filter(|(_, sm)| sm.fuel_room_ore() >= ore)
            .min_by_key(|(_, sm)| (sm.has_drill, sm.furnace_fuel_until <= sim.tick, sm.buffered_ore));
        if let Some((idx, _)) = target {
            out.push(A::FeedOre { metal: Metal::Iron, idx, count: ore });
        }
    }

    // Smelters: place furnaces ahead of drills, attach drills, service.
    for metal in [Metal::Iron, Metal::Copper] {
        let placed = sim.smelters(metal).len();
        if metal == Metal::Copper && sim.iron_smelters.is_empty() {
            continue;
        }
        if placed < slots(l, metal).len() && stock(sim, "stone-furnace") >= 1 {
            let fuels: BTreeSet<i64> = if coal == 0 { BTreeSet::from([0]) } else { BTreeSet::from([1.min(coal), 3.min(coal)]) };
            for fuel in fuels {
                out.push(A::PlaceFurnace { metal, fuel });
            }
        }
        if let Some(idx) = sim.smelters(metal).iter().position(|sm| !sm.has_drill)
            && stock(sim, "burner-mining-drill") >= 1
        {
            if coal >= 1 {
                out.push(A::AttachDrill { metal, idx, fuel: DrillFuel::Coal(3.min(coal)) });
            }
            if wood >= 1 && coal < 3 {
                out.push(A::AttachDrill { metal, idx, fuel: DrillFuel::Wood });
            }
        }
        let tick = sim.tick;
        let ready = stored_total(sim, metal);
        let low = sim.smelters(metal).iter().any(|sm| sm.fuel_until - tick < LOW_FUEL_TICKS || sm.furnace_fuel_until - tick < LOW_FUEL_TICKS);
        if ready >= 1 {
            out.push(A::ServiceSmelters { metal, refuel: 0 });
        }
        if low && coal >= 2 {
            for refuel in [2, 4] {
                if coal >= refuel {
                    out.push(A::ServiceSmelters { metal, refuel });
                }
            }
        }
    }

    // Coal loop and stone drills.
    if sim.coal_state.is_some() {
        let batch_pending = sim.next_coal_events().iter().any(|e| matches!(e.kind, SimEventKind::CoalReady { loop_idx: 0 }));
        if !batch_pending {
            out.push(A::HarvestCoalLoop);
        }
    } else {
        let n = l.coal_loop.drills.len() as i64;
        if n > 0 && coal >= n && stock(sim, "burner-mining-drill") >= n {
            out.push(A::BuildCoalLoop);
        }
    }
    if !sim.stone_drills.is_empty() {
        let tick = sim.tick;
        let avail: i64 = sim.stone_drills.iter().map(|sd| sd.available(tick)).sum();
        let low = sim.stone_drills.iter().any(|sd| sd.fuel_until - tick < 2000);
        if low && coal >= 4 {
            out.push(A::HarvestStoneDrills { refuel: 4 });
        } else if avail >= 5 {
            out.push(A::HarvestStoneDrills { refuel: 0 });
        }
    } else {
        let n = l.stone_slots.len() as i64;
        if n > 0 && sim.coal_state.is_some() && coal >= 4 * n && stock(sim, "burner-mining-drill") >= n && stock(sim, layout.chest()) >= n {
            out.push(A::BuildStoneDrills);
        }
    }

    // Power block.
    let pb = &l.power_block;
    let power_items = [
        ("offshore-pump", 1),
        ("boiler", 1),
        ("steam-engine", 1),
        ("small-electric-pole", pb.poles.len() as i64),
        ("lab", n_labs(l)),
    ];
    if !sim.power_built && coal >= boiler_coal(l) && power_items.iter().all(|&(item, n)| stock(sim, item) >= n) {
        out.push(A::BuildPowerAndLabs);
    }

    if sim.power_built {
        legal_split2(sim, st, l, &mut out);
    }

    // Explicit wait for the earliest actionable event.
    if let Some(&(_, target)) = events(sim, layout, st).iter().filter(|e| e.0 > sim.tick).min_by_key(|e| e.0) {
        out.push(A::WaitNextEvent(target));
    }
    out
}

/// Split-2 actions: the steel row, lab loads (boiler fuel permitting), boiler top-ups, and steel loads.
fn legal_split2(sim: &SimState<'_>, st: &MicroProgress, l: &MicroLayout<'_>, out: &mut Vec<SteelAxeMicroAction>) {
    use SteelAxeMicroAction as A;
    let coal = sim.inv.get("coal");
    let n = n_steel(l);
    if !st.steel_built && n > 0 && coal >= steel_furnace_coal(l) * n && stock(sim, "stone-furnace") >= n {
        out.push(A::BuildSteelRow);
    }

    let pb = &l.power_block;
    let red_left = RED_PACKS - st.red_loaded;
    if red_left > 0 {
        if stock(sim, "automation-science-pack") > 0 {
            // Load what will be held on reaching the labs.
            let mut probe = sim.clone_with(Some(false));
            if probe.walk_to(pb.stand, "").is_ok() {
                let count = ready_count(&probe, "automation-science-pack", pb.labs[0].position).min(red_left);
                if count > 0 {
                    out.push(A::LoadLabs { count });
                }
            }
        }
        // Top up the boiler when it will not last until every remaining pack is researched.
        let labs = n_labs(l).max(1);
        let lab_free = sim.lab_busy_until.iter().copied().max().unwrap_or(0).max(sim.tick);
        let to_craft = (red_left - stock(sim, "automation-science-pack")).max(0);
        let end = lab_free.max(sim.craft_end.max(sim.tick) + to_craft * RED_CRAFT_TICKS)
            + (red_left + labs - 1) / labs * RED_LAB_TICKS
            + LAB_DONE_MARGIN;
        if sim.boiler_fuel_until < end {
            let want = (end - sim.boiler_fuel_until + boiler_rate(l) - 1) / boiler_rate(l) + 1;
            let put = want.min(coal).min(BOILER_COAL_CAP - st.boiler_coal);
            if put > 0 {
                out.push(A::FuelBoiler { coal: put });
            }
        }
    }

    if st.steel_built && red_left <= 0 && st.steel_total() < STEEL_PLATES && sim.inv.get("iron-plate") >= 5 {
        out.push(A::LoadSteelRow);
    }
}

/// Ore that can surely go into a furnace's input without overflowing it.
trait OreRoom {
    fn fuel_room_ore(&self) -> i64;
}

impl OreRoom for crate::sim::Smelter {
    fn fuel_room_ore(&self) -> i64 {
        (crate::sim::INPUT_CAP - self.buffered_ore).max(0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Heuristic
// ---------------------------------------------------------------------------------------------------------------

/// Smooth global lower-bound-style estimate of the remaining Steel Axe% run from a Split-1 state: an iron ramp in
/// closed form (each further drill comes online once its 9 plates are made), copper for power + science, the
/// hand-crafting queue (Split-1 items + 50 red science), plus fuel debt when smelters will run dry without coal.
pub fn h_global(sim: &SimState<'_>, st: &MicroProgress, layout: &MicroLayout<'_>) -> i64 {
    let l = layout;
    let tick = sim.tick;
    let runs = craft_runs_needed(sim, l, st);
    let have = |item: &str| stock(sim, item);

    // Iron and copper still to make.
    let drill_runs = runs[DRILL];
    let mut power_iron = 0;
    let mut power_copper = 0;
    if !sim.power_built {
        let pb = &l.power_block;
        let targets = [
            ("offshore-pump", 1),
            ("boiler", 1),
            ("steam-engine", 1),
            ("small-electric-pole", pb.poles.len() as i64),
            ("lab", n_labs(l)),
        ];
        if let Ok(([iron, copper], _)) = layout.bom.expand_raw(&targets, have, ["iron-plate", "copper-plate"]) {
            (power_iron, power_copper) = (iron, copper);
        }
    }
    let held = |metal: Metal| sim.inv.get(metal.plate()) + stored_total(sim, metal);
    let hand_fed: i64 = sim.iron_smelters.iter().map(|sm| sm.extra_ore).sum::<i64>() + sim.inv.get("iron-ore");
    let iron_need = (9 * drill_runs + power_iron + 100 + 250 - held(Metal::Iron) - hand_fed).max(0);
    let copper_need = (power_copper + 50 - held(Metal::Copper)).max(0);
    let (t_iron, t_copper) = metal_ticks(sim, l, iron_need, copper_need);

    // Hand-crafting: queue + Split-1 crafts + red science, then the last pack in a lab.
    let split1_craft: i64 = runs.iter().zip(&layout.unit_ticks).map(|(r, u)| r * u).sum();
    let t_craft = (sim.craft_end - tick).max(0) + split1_craft + 50 * RED_CRAFT_TICKS + RED_LAB_TICKS;

    // Character time for stone and opening coal; fuel debt for coal the opening still lacks.
    let rocks_left = nearest_unset(l.huge_done(st), &l.huge_rocks, sim.pos).is_some();
    let coal_rate = if rocks_left { 20 } else { MINE_ORE_TICKS };
    let fuel_debt = coal_needed(sim, l).max(0) * coal_rate;
    let stone_char = stone_ticks(sim, l, st);

    let n_steel = n_steel(l).max(1);
    let steel = (STEEL_PLATES + n_steel - 1) / n_steel * STEEL_PLATE_TICKS + STEEL_DONE_MARGIN;
    let bound = (t_iron.max(t_copper) as i64).max(t_craft).max(stone_char);
    bound + fuel_debt + steel
}

/// Ticks to make `iron` and `copper` more plates: iron ramps in closed form as each further drill comes online once
/// its 9 plates are made; copper runs at its current drills.
fn metal_ticks(sim: &SimState<'_>, l: &SteelAxeLayout, iron: i64, copper: i64) -> (f64, f64) {
    let tick = sim.tick;
    let coal_ok = sim.coal_state.is_some() || sim.inv.get("coal") >= 2;
    let active = |metal: Metal| {
        sim.smelters(metal).iter().filter(|sm| sm.has_drill && (sm.fuel_until > tick || coal_ok)).count() as f64
    };
    let floor = 1.0 / 600.0;
    let per_drill = 1.0 / SMELT_TICKS_DRILL as f64;
    let mut rate = (active(Metal::Iron) * per_drill).max(floor);
    let mut rem = iron as f64;
    let mut t_iron = 0.0;
    let mut to_add = l.iron_slots.len().saturating_sub(drilled(sim, Metal::Iron));
    while to_add > 0 && rem > 9.0 {
        t_iron += 9.0 / rate;
        rem -= 9.0;
        rate = if rate <= floor { per_drill } else { rate + per_drill };
        to_add -= 1;
    }
    t_iron += rem / rate;
    let copper_rate = (active(Metal::Copper).max(1.0)) * per_drill;
    (t_iron, copper as f64 / copper_rate)
}

/// Split-2 estimate of the remaining run: research ends after the last red science is crafted and worked through
/// the labs, then the remaining steel smelts across the row; iron for drills, science and steel ramps as in
/// [`h_global`], and the last steel follows the last iron by at least one plate.
pub fn h_split2(sim: &SimState<'_>, st: &MicroProgress, layout: &MicroLayout<'_>) -> i64 {
    let l = layout;
    let tick = sim.tick;
    if let Some(done) = st.steel_done_tick() {
        return (done - tick).max(0);
    }
    let runs = craft_runs_needed(sim, l, st);
    let held = |metal: Metal| sim.inv.get(metal.plate()) + stored_total(sim, metal);
    let hand_fed: i64 = sim.iron_smelters.iter().map(|sm| sm.extra_ore).sum::<i64>() + sim.inv.get("iron-ore");
    let red_craft = runs[ASP];
    let steel_left = STEEL_PLATES - st.steel_total();
    let iron_need = (9 * runs[DRILL] + 2 * red_craft + 5 * steel_left - held(Metal::Iron) - hand_fed).max(0);
    let copper_need = (red_craft - held(Metal::Copper)).max(0);
    let (t_iron, t_copper) = metal_ticks(sim, l, iron_need, copper_need);

    // Research.
    let red_left = RED_PACKS - st.red_loaded;
    let t_research = if red_left > 0 {
        let craft_rem: i64 = runs.iter().zip(&layout.unit_ticks).map(|(r, u)| r * u).sum();
        let t_craft = (sim.craft_end - tick).max(0) + craft_rem + RED_LAB_TICKS;
        let labs = n_labs(l).max(1);
        let busy: i64 = sim.lab_busy_until.iter().map(|&b| (b - tick).max(0)).sum();
        let t_labs = (busy + red_left * RED_LAB_TICKS + labs - 1) / labs;
        t_craft.max(t_labs).max(t_copper as i64) + LAB_DONE_MARGIN
    } else {
        sim.tech_done_tick("steel-processing").map_or(0, |t| (t - tick).max(0))
    };

    // Steel.
    let n = n_steel(l).max(1);
    let busy = st.steel_busy.iter().map(|&b| (b - tick).max(0)).max().unwrap_or(0);
    let stone_char = stone_ticks(sim, l, st);
    let smelt = (steel_left + n - 1) / n * STEEL_PLATE_TICKS;
    let last = (t_research + smelt).max(t_iron as i64 + STEEL_PLATE_TICKS).max(busy).max(stone_char);
    last + STEEL_DONE_MARGIN
}

fn is_split1_complete(sim: &SimState<'_>) -> bool {
    sim.power_built && sim.labs_built >= 1
}

/// Whether the 50th steel plate has been smelted.
pub fn is_split2_complete(sim: &SimState<'_>, st: &MicroProgress) -> bool {
    st.steel_done_tick().is_some_and(|done| sim.tick >= done)
}

/// Whether `next` may follow `last` among crafts queued at one decision point: canonical order, except a drill may
/// follow a furnace (it only uses furnaces already held, so the two orders queue different items).
fn follows_canonically(last: usize, next: usize) -> bool {
    next >= last || (last == FURNACE && next == DRILL)
}

/// Which split a legal-action query serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    One,
    Two,
}

// ---------------------------------------------------------------------------------------------------------------
// MicroDomain
// ---------------------------------------------------------------------------------------------------------------

fn micro_key(sim: &SimState<'_>, st: &MicroProgress) -> MicroKey {
    let smelter = |metal| {
        let list = sim.smelters(metal);
        let mask = list.iter().enumerate().filter(|(_, sm)| sm.has_drill).fold(0u16, |m, (i, _)| m | (1 << i.min(15)));
        (list.len() as u8, mask)
    };
    let mut trees = st.used_trees.clone();
    trees.sort_unstable();
    MicroKey {
        masks: [st.wrecks, st.huge_mined, st.big_mined],
        trees,
        smelters: [smelter(Metal::Iron), smelter(Metal::Copper)],
        coal_built: sim.coal_state.is_some(),
        stone_drills: sim.stone_drills.len() as u8,
        power: sim.power_built,
        labs: sim.labs_built as u8,
        red_loaded: st.red_loaded,
        steel_built: st.steel_built,
        steel_loaded: st.steel_total(),
        pos: ((sim.pos.x * 100.0).round() as i64, (sim.pos.y * 100.0).round() as i64),
    }
}

fn micro_dominance(sim: &SimState<'_>, st: &MicroProgress) -> MicroDominance {
    let tick = sim.tick;
    let mut v = vec![-tick, -sim.walk_end.max(tick), -sim.craft_end.max(tick)];
    v.extend(TRACKED.iter().map(|item| stock(sim, item)));
    for metal in [Metal::Iron, Metal::Copper] {
        for sm in sim.smelters(metal) {
            let mut c = sm.clone();
            c.advance(tick);
            v.extend([c.stored, c.extra_ore, sm.furnace_fuel_until, if sm.has_drill { sm.drill_fuel_until } else { 0 }]);
        }
    }
    if let Some(cs) = &sim.coal_state {
        let sat = sim.factory.as_ref().and_then(|f| f.loop_sat.first()).filter(|s| !s.is_empty());
        let stock: i64 = (0..cs.coal_loop.drills.len())
            .map(|i| match sat {
                Some(s) => (s[i].0 + (tick - s[i].1).max(0) / 300).min(46),
                None => cs.available(i, tick),
            })
            .sum();
        v.push(stock);
    }
    for sd in &sim.stone_drills {
        v.extend([sd.available(tick), sd.fuel_until]);
    }
    // Remaining hand-mining capacity (tiles are shared across the run).
    v.extend([-st.iron_mined, -st.coal_mined, -st.stone_mined]);
    if sim.power_built {
        // Earlier lab and steel-furnace finishes, a longer-lasting boiler, and coal left for it are better.
        v.extend(sim.lab_busy_until.iter().map(|&b| -b.max(tick)));
        v.push(-sim.tech_done_tick("steel-processing").unwrap_or(0));
        v.extend([sim.boiler_fuel_until, -st.boiler_coal]);
        v.extend(st.steel_busy.iter().map(|&b| -b.max(tick)));
        v.extend(st.steel_loaded.iter().map(|&k| -k));
    }
    MicroDominance(v)
}

fn micro_dominates(a: &MicroDominance, b: &MicroDominance) -> bool {
    a.0.len() == b.0.len() && a.0.iter().zip(&b.0).all(|(x, y)| x >= y)
}

impl<'p> MicroDomain for SteelAxeSplit1<'p> {
    type Config = ScheduleConfig;
    type Layout = MicroLayout<'p>;
    type Action = SteelAxeMicroAction;
    type State = MicroProgress;
    type Key = MicroKey;
    type Dominance = MicroDominance;

    fn legal_actions(sim: &mut SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> Vec<SteelAxeMicroAction> {
        legal(sim, state, layout, Split::One)
    }

    fn execute_action<'a>(
        sim: &mut SimState<'a>,
        state: &MicroProgress,
        action: &SteelAxeMicroAction,
        layout: &'a MicroLayout<'p>,
        _cfg: &ScheduleConfig,
    ) -> SimResult<MicroProgress> {
        execute(sim, state, action, layout)
    }

    fn heuristic(sim: &SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> i64 {
        if is_split1_complete(sim) { 0 } else { h_global(sim, state, layout) }
    }

    fn is_complete(sim: &SimState<'_>, _state: &MicroProgress, _layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> bool {
        is_split1_complete(sim)
    }

    fn key(sim: &SimState<'_>, st: &MicroProgress) -> MicroKey {
        micro_key(sim, st)
    }

    fn dominance_profile(sim: &SimState<'_>, st: &MicroProgress) -> MicroDominance {
        micro_dominance(sim, st)
    }

    fn dominates(a: &MicroDominance, b: &MicroDominance) -> bool {
        micro_dominates(a, b)
    }

    fn next_events(sim: &SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> Vec<i64> {
        events(sim, layout, state).into_iter().map(|e| e.0).collect()
    }
}

impl<'p> MicroDomain for SteelAxeSplit2<'p> {
    type Config = ScheduleConfig;
    type Layout = MicroLayout<'p>;
    type Action = SteelAxeMicroAction;
    type State = MicroProgress;
    type Key = MicroKey;
    type Dominance = MicroDominance;

    fn legal_actions(sim: &mut SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> Vec<SteelAxeMicroAction> {
        legal(sim, state, layout, Split::Two)
    }

    fn execute_action<'a>(
        sim: &mut SimState<'a>,
        state: &MicroProgress,
        action: &SteelAxeMicroAction,
        layout: &'a MicroLayout<'p>,
        _cfg: &ScheduleConfig,
    ) -> SimResult<MicroProgress> {
        execute(sim, state, action, layout)
    }

    fn heuristic(sim: &SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> i64 {
        if is_split2_complete(sim, state) { 0 } else { h_split2(sim, state, layout) }
    }

    fn is_complete(sim: &SimState<'_>, state: &MicroProgress, _layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> bool {
        is_split2_complete(sim, state)
    }

    fn key(sim: &SimState<'_>, st: &MicroProgress) -> MicroKey {
        micro_key(sim, st)
    }

    fn dominance_profile(sim: &SimState<'_>, st: &MicroProgress) -> MicroDominance {
        micro_dominance(sim, st)
    }

    fn dominates(a: &MicroDominance, b: &MicroDominance) -> bool {
        micro_dominates(a, b)
    }

    fn next_events(sim: &SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> Vec<i64> {
        events(sim, layout, state).into_iter().map(|e| e.0).collect()
    }
}

/// A fresh Split-1 sim at spawn: coal loops saturate so repeated visits never bank idle time, and smelters are bounded
/// by the runner's worst case (`SimConfig::runner_bounds`), since micro search lets drills run dry and hand-feeds
/// furnaces whose fuel clocks are conservative.
pub fn init_sim<'a>(layout: &'a MicroLayout<'_>, prototypes: &'a Prototypes, record_steps: bool, fast_routing: bool) -> SimState<'a> {
    let mut sim = SimState::new(&layout.steel.route_cache, prototypes, record_steps, fast_routing);
    sim.enable_coal_saturation();
    sim.cfg.runner_bounds = true;
    sim
}

/// Replay micro `actions` from a fresh sim, failing loudly on the first action whose precondition breaks.
pub fn replay_micro<'a>(
    layout: &'a MicroLayout<'_>,
    cfg: &ScheduleConfig,
    prototypes: &'a Prototypes,
    actions: &[SteelAxeMicroAction],
    record_steps: bool,
    fast_routing: bool,
) -> SimResult<(SimState<'a>, MicroProgress)> {
    let mut sim = init_sim(layout, prototypes, record_steps, fast_routing);
    let mut st = MicroProgress::default();
    for (i, a) in actions.iter().enumerate() {
        let failed = |e: SimError| SimError(format!("micro action {} {a:?}: {e}", i + 1));
        st = SteelAxeSplit1::execute_action(&mut sim, &st, a, layout, cfg).map_err(failed)?;
        sim.check_task_inventory().map_err(failed)?;
    }
    Ok((sim, st))
}

// ---------------------------------------------------------------------------------------------------------------
// Full-run planner
// ---------------------------------------------------------------------------------------------------------------

/// A full Steel Axe% schedule of micro actions (Split 1 then Split 2).
pub struct MicroSchedule<'p> {
    pub config: ScheduleConfig,
    pub layout: Arc<MicroLayout<'p>>,
    pub micro: Vec<SteelAxeMicroAction>,
    /// Search estimate, replaced by the exact-replay tick once replayed.
    pub est_ticks: i64,
    /// Split-1 completion tick in search.
    pub split1_ticks: i64,
}

/// [`optimize_steel_axe_micro`] parameters.
#[derive(Debug, Clone, Copy)]
pub struct HybridOptions {
    pub split1: TimeBeamOptions,
    pub split2: TimeBeamOptions,
    /// Split-1 frontier completions seeding Split 2 per config.
    pub frontier: usize,
    /// Schedules exact-replayed per batch.
    pub finalists: usize,
    pub verbose: bool,
}

impl HybridOptions {
    pub fn new(beam_width: usize) -> Self {
        let mut split1 = TimeBeamOptions::new(beam_width.max(4) * 3);
        split1.bucket_ticks = 300;
        split1.max_labels_per_key = 4;
        split1.completion_slack = 1200;
        split1.max_completions = 4;
        split1.max_tick = 60_000;
        split1.max_expansions = 400_000;
        let mut split2 = TimeBeamOptions::new(beam_width.max(4) * 2);
        split2.bucket_ticks = 300;
        split2.max_labels_per_key = 4;
        split2.completion_slack = 600;
        split2.max_completions = 4;
        split2.max_tick = 80_000;
        split2.max_expansions = 600_000;
        Self { split1, split2, frontier: 4, finalists: 8, verbose: false }
    }
}

/// Replay a full schedule from a fresh sim with exact routing (waits recomputed on the exact sim). Fails loudly if
/// any precondition breaks or the 50th steel plate is not smelted.
pub fn replay_schedule_sim<'a>(sched: &'a MicroSchedule<'_>, prototypes: &'a Prototypes, record_steps: bool) -> SimResult<SimState<'a>> {
    let (mut sim, st) = replay_micro(&sched.layout, &sched.config, prototypes, &sched.micro, record_steps, false)?;
    if !is_split2_complete(&sim, &st) {
        sim_bail!("replayed micro actions did not smelt {STEEL_PLATES} steel plates ({} loaded)", st.steel_total());
    }
    sim.pause(COMPLETE_PAUSE);
    Ok(sim)
}

/// One split's search statistics and wall-clock time.
#[derive(Debug, Clone, Copy, Default)]
pub struct SplitRun {
    pub stats: MicroSearchStats,
    pub secs: f64,
}

/// Search effort summed over a [`optimize_steel_axe_micro_profiled`] solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct MicroSolveProfile {
    /// Macro candidates searched.
    pub configs: usize,
    /// Candidates whose layout built and produced at least one full schedule.
    pub feasible: usize,
    /// Split-1 then Split-2 search time (summed over candidates, which run in parallel) and expansions.
    pub split_secs: [f64; 2],
    pub split_expanded: [usize; 2],
    /// Candidates whose split search hit `max_expansions`.
    pub split_truncated: [usize; 2],
    /// Wall-clock time of the parallel candidate search and of finalist exact replay.
    pub search_wall_secs: f64,
    pub replay_wall_secs: f64,
    /// Finalists exact-replayed before one survived.
    pub replayed: usize,
    /// Search estimate of the returned schedule (its `est_ticks` holds the exact-replay tick).
    pub winner_search_ticks: i64,
}

/// Split-1 then Split-2 micro search for one config: up to `opts.split2.max_completions` schedules, fastest first.
/// `shared` bound each split's search by the other candidates' completions.
pub fn search_config_micro<'p>(
    steel: &SteelAxe<'_>,
    prototypes: &'p Prototypes,
    cfg: &ScheduleConfig,
    opts: &HybridOptions,
    shared: Option<(&SharedCutoff, &SharedCutoff)>,
) -> Result<(Vec<MicroSchedule<'p>>, [SplitRun; 2])> {
    let layout = Arc::new(MicroLayout::new(Arc::new(steel.build_layout(cfg)?), prototypes));
    let seed = SeedState::new(init_sim(&layout, prototypes, false, true), MicroProgress::default());
    let started = std::time::Instant::now();
    let res1 = time_beam_search_shared::<SteelAxeSplit1<'p>>(vec![seed], &layout, cfg, &opts.split1, shared.map(|s| s.0));
    let run1 = SplitRun { stats: res1.stats, secs: started.elapsed().as_secs_f64() };
    let seeds: Vec<_> = res1.completions.into_iter().take(opts.frontier).collect();
    let split1: Vec<(i64, Vec<SteelAxeMicroAction>)> = seeds.iter().map(|c| (c.tick(), c.history.clone())).collect();
    let started = std::time::Instant::now();
    let res2 = time_beam_search_shared::<SteelAxeSplit2<'p>>(seeds, &layout, cfg, &opts.split2, shared.map(|s| s.1));
    let run2 = SplitRun { stats: res2.stats, secs: started.elapsed().as_secs_f64() };
    let out = res2
        .completions
        .into_iter()
        .map(|c| {
            // The Split-1 seed this completion grew from shares its history prefix.
            let split1_ticks = split1.iter().find(|(_, h)| c.history.starts_with(h)).map_or(0, |s| s.0);
            MicroSchedule { config: *cfg, layout: layout.clone(), est_ticks: c.tick(), split1_ticks, micro: c.history }
        })
        .collect();
    Ok((out, [run1, run2]))
}

/// Steel Axe% micro planner: Split 1 per macro candidate, Split 2 seeded with its frontier completions, then exact
/// replay of the best finalists. Returns the fastest exactly replayed schedule (`est_ticks` = exact ticks).
pub fn optimize_steel_axe_micro<'p>(seed_map: &SeedMap, prototypes: &'p Prototypes, opts: &HybridOptions) -> Result<MicroSchedule<'p>> {
    optimize_steel_axe_micro_profiled(seed_map, prototypes, opts).map(|(sched, _)| sched)
}

/// [`optimize_steel_axe_micro`], also reporting where the solve spent its effort.
pub fn optimize_steel_axe_micro_profiled<'p>(
    seed_map: &SeedMap,
    prototypes: &'p Prototypes,
    opts: &HybridOptions,
) -> Result<(MicroSchedule<'p>, MicroSolveProfile)> {
    let steel = SteelAxe::new(seed_map, prototypes);
    let candidates = steel.candidates();
    let n = candidates.len();
    let mut profile = MicroSolveProfile { configs: n, ..Default::default() };
    let shared = (SharedCutoff::new(SPLIT1_CANDIDATE_SLACK), SharedCutoff::new(SPLIT2_CANDIDATE_SLACK));
    let search_started = std::time::Instant::now();
    let searched: Vec<(Vec<MicroSchedule<'p>>, Option<[SplitRun; 2]>)> = candidates
        .par_iter()
        .enumerate()
        .map(|(i, cfg)| {
            let started = std::time::Instant::now();
            match search_config_micro(&steel, prototypes, cfg, opts, Some((&shared.0, &shared.1))) {
                Ok((schedules, runs)) => {
                    if opts.verbose {
                        let split1: Vec<i64> = schedules.iter().map(|s| s.split1_ticks).collect();
                        let ests: Vec<i64> = schedules.iter().map(|s| s.est_ticks).collect();
                        let trunc = |r: &SplitRun| if r.stats.truncated { ", truncated" } else { "" };
                        println!(
                            "  [{}/{n}] {} -> split1 {split1:?} full {ests:?} ({}{} + {}{} expanded, {:.1}s)",
                            i + 1,
                            steel.config_label(cfg),
                            runs[0].stats.expanded,
                            trunc(&runs[0]),
                            runs[1].stats.expanded,
                            trunc(&runs[1]),
                            started.elapsed().as_secs_f64()
                        );
                    }
                    (schedules, Some(runs))
                }
                Err(e) => {
                    if opts.verbose {
                        println!("  [{}/{n}] {} -> infeasible: {e}", i + 1, steel.config_label(cfg));
                    }
                    (Vec::new(), None)
                }
            }
        })
        .collect();
    profile.search_wall_secs = search_started.elapsed().as_secs_f64();
    let mut all: Vec<MicroSchedule<'p>> = Vec::new();
    for (schedules, runs) in searched {
        if let Some(runs) = runs {
            for (k, r) in runs.iter().enumerate() {
                profile.split_secs[k] += r.secs;
                profile.split_expanded[k] += r.stats.expanded;
                profile.split_truncated[k] += usize::from(r.stats.truncated);
            }
        }
        profile.feasible += usize::from(!schedules.is_empty());
        all.extend(schedules);
    }
    if all.is_empty() {
        bail!("No feasible Steel Axe% micro schedule found across all macro candidates");
    }
    all.sort_by_key(|s| s.est_ticks);

    let replay_started = std::time::Instant::now();
    let mut first_error = None;
    let mut ranked = all.into_iter();
    loop {
        let batch: Vec<MicroSchedule<'p>> = ranked.by_ref().take(opts.finalists.max(1)).collect();
        if batch.is_empty() {
            break;
        }
        profile.replayed += batch.len();
        let exact: Vec<SimResult<i64>> = batch.par_iter().map(|s| replay_schedule_sim(s, prototypes, false).map(|sim| sim.tick)).collect();
        let mut best: Option<(MicroSchedule<'p>, i64)> = None;
        for (sched, exact) in batch.into_iter().zip(exact) {
            match exact {
                Ok(t) => {
                    if opts.verbose {
                        println!(
                            "  exact replay: {} (split1 {}t) -> est {}t exact {t}t",
                            steel.config_label(&sched.config),
                            sched.split1_ticks,
                            sched.est_ticks
                        );
                    }
                    if best.as_ref().is_none_or(|b| t < b.0.est_ticks) {
                        let search_ticks = sched.est_ticks;
                        best = Some((MicroSchedule { est_ticks: t, ..sched }, search_ticks));
                    }
                }
                Err(e) => {
                    if opts.verbose {
                        println!("  exact replay: {} -> {e}", steel.config_label(&sched.config));
                    }
                    first_error.get_or_insert(e);
                }
            }
        }
        if let Some((best, search_ticks)) = best {
            profile.replay_wall_secs = replay_started.elapsed().as_secs_f64();
            profile.winner_search_ticks = search_ticks;
            return Ok((best, profile));
        }
    }
    match first_error {
        Some(e) => bail!("No micro finalist survived exact replay: {e}"),
        None => bail!("No micro finalist survived exact replay"),
    }
}

/// Replay `sched` with exact routing and recorded steps into a `Plan`.
pub fn schedule_plan(sched: &MicroSchedule<'_>, prototypes: &Prototypes, map_gen_settings: Option<Value>) -> Result<Plan> {
    let sim = replay_schedule_sim(sched, prototypes, true).map_err(|e| anyhow!("replay failed: {e}"))?;
    Ok(sim.to_plan(SPEC.goal, map_gen_settings))
}

/// Solve with the hybrid planner, validate, and (unless `config.skip_headless`) verify one corpus seed.
pub fn run_seed(seed: u64, config: &BenchConfig) -> SeedRun {
    let mut result = SeedResult::new(seed, "FAIL:inspect");
    let mut stage = "inspect";
    let outcome = (|| -> Result<Plan> {
        let settings = bench::load_map_settings()?;
        let seed_map = bench::cached_seed_map(seed, Some(&settings))?;

        stage = "optimize";
        let prototypes = Prototypes::shared()?;
        let opts = HybridOptions { verbose: true, ..HybridOptions::new(config.beam_width) };
        let sched = optimize_steel_axe_micro(&seed_map, prototypes, &opts)?;
        result.est_ticks = Some(sched.est_ticks);
        stage = "replay";
        let plan = schedule_plan(&sched, prototypes, Some(settings))?;
        result.steps = Some(plan.steps.len());

        bench::check_plan(&plan, &seed_map, prototypes, config, VERIFY_STALL_TICKS, &mut result, &mut stage)?;
        Ok(plan)
    })();
    if let Err(e) = &outcome {
        result.status = format!("FAIL:{stage}");
        result.reason = "RuntimeError".into();
        result.detail = format!("{e:#}");
    }
    SeedRun { result, plan: outcome.ok() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goals::steel_axe::{build_layout, generate_macro_candidates};
    use crate::micro::time_beam_search;
    use crate::sites::extract_sites;
    use crate::types::Severity;
    use crate::validator::validate_plan;

    fn corpus(seed: u64) -> Option<(&'static Prototypes, SeedMap, Arc<crate::types::Sites>)> {
        let p = Prototypes::shared().ok()?;
        let map = crate::sites::test_support::seed_map(seed)?;
        let sites = Arc::new(extract_sites(&map, p));
        Some((p, map, sites))
    }

    fn first_layout(p: &'static Prototypes, map: &SeedMap, sites: &Arc<crate::types::Sites>) -> (ScheduleConfig, MicroLayout<'static>) {
        let cfg = generate_macro_candidates(sites, map)[0];
        let steel = Arc::new(build_layout(sites, map, p, &cfg).unwrap());
        (cfg, MicroLayout::new(steel, p))
    }

    /// A Milestone-0-style opening: an undrilled furnace fed 1 hand-mined iron ore at a time while the starting drill
    /// and a crafted drill come online, with crafts queued ahead of the walks that use them.
    fn milestone_zero_opening() -> Vec<SteelAxeMicroAction> {
        use SteelAxeMicroAction as A;
        let stone_furnace = FURNACE as u8;
        let drill = DRILL as u8;
        vec![
            A::MineHugeRock { idx: 0 },
            A::Craft { craft: stone_furnace, count: 3 },
            A::PlaceFurnace { metal: Metal::Iron, fuel: 2 },
            A::AttachDrill { metal: Metal::Iron, idx: 0, fuel: DrillFuel::Coal(3) },
            A::MineOre { ore: HandOre::Iron, count: 1 },
            A::PlaceFurnace { metal: Metal::Iron, fuel: 2 },
            A::FeedOre { metal: Metal::Iron, idx: 1, count: 1 },
            A::MineOre { ore: HandOre::Iron, count: 1 },
            A::FeedOre { metal: Metal::Iron, idx: 1, count: 1 },
            A::MineOre { ore: HandOre::Iron, count: 1 },
            A::FeedOre { metal: Metal::Iron, idx: 1, count: 1 },
            A::LootWreck { idx: 0 },
            A::LootWreck { idx: 1 },
            A::WaitNextEvent(WaitTarget::Plates { metal: Metal::Iron, stored: 6 }),
            A::ServiceSmelters { metal: Metal::Iron, refuel: 0 },
            A::Craft { craft: drill, count: 1 },
            A::MineOre { ore: HandOre::Iron, count: 1 },
            A::AttachDrill { metal: Metal::Iron, idx: 1, fuel: DrillFuel::Coal(3) },
            A::FeedOre { metal: Metal::Iron, idx: 1, count: 1 },
            A::PlaceFurnace { metal: Metal::Iron, fuel: 2 },
            A::MineOre { ore: HandOre::Iron, count: 1 },
            A::FeedOre { metal: Metal::Iron, idx: 2, count: 1 },
        ]
    }

    #[test]
    fn milestone_zero_opening_replays_exactly_and_validates() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let actions = milestone_zero_opening();
        let (fast, fast_st) = replay_micro(&layout, &cfg, p, &actions, false, true).unwrap();
        let (exact, exact_st) = replay_micro(&layout, &cfg, p, &actions, true, false).unwrap();
        // Every walk target is a layout POI, so search timing is exact.
        assert_eq!(fast.tick, exact.tick);
        assert_eq!(fast_st, exact_st);
        assert_eq!(fast.inv.positive(), exact.inv.positive());
        assert_eq!(exact_st.iron_mined, 5);
        assert_eq!(exact.iron_smelters.len(), 3);
        assert!(exact.iron_smelters[..2].iter().all(|sm| sm.has_drill));
        assert!(!exact.iron_smelters[2].has_drill, "furnace 3 runs on hand-fed ore ahead of its drill");
        assert!(exact.iron_smelters[1].produced_total >= 3, "hand-fed ore smelted before the drill arrived");
        let waits = exact.steps.iter().filter(|s| s.kind == crate::types::StepKind::Wait).count();
        assert_eq!(waits, 1, "only the explicit WaitNextEvent waits");

        let plan = exact.to_plan(SPEC.goal, None);
        let diags = validate_plan(&plan, p, Some(&map));
        let errors = diags.iter().filter(|d| d.severity == Severity::Error).count();
        let warnings = diags.iter().filter(|d| d.severity == Severity::Warning).count();
        assert_eq!((errors, warnings), (0, 0), "{diags:#?}");
    }

    /// Split-1 search completions of the first macro candidate.
    fn split1_completions(
        p: &'static Prototypes,
        layout: &'static MicroLayout<'static>,
        cfg: &ScheduleConfig,
        n: usize,
    ) -> Vec<SeedState<'static, MicroProgress, SteelAxeMicroAction>> {
        let mut opts = HybridOptions::new(5).split1;
        opts.max_completions = n;
        let seed = SeedState::new(init_sim(layout, p, false, true), MicroProgress::default());
        time_beam_search::<SteelAxeSplit1>(vec![seed], layout, cfg, &opts).completions
    }

    /// `layout` leaked so search results can borrow it for `'static`.
    fn leak(layout: MicroLayout<'static>) -> &'static MicroLayout<'static> {
        Box::leak(Box::new(layout))
    }

    #[test]
    fn split1_search_completions_replay_exactly() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let layout = leak(layout);
        let completions = split1_completions(p, layout, &cfg, 2);
        assert!(!completions.is_empty());
        for c in &completions {
            assert!(is_split1_complete(&c.sim));
            // Waits are explicit and never target a single plate.
            assert!(!c.history.iter().any(|a| matches!(a, SteelAxeMicroAction::WaitNextEvent(WaitTarget::Event(SimEventKind::PlateReady { .. })))));
            let (exact, _) = replay_micro(&layout, &cfg, p, &c.history, false, false).unwrap();
            assert!(is_split1_complete(&exact));
            assert!((exact.tick - c.tick()).abs() * 100 <= c.tick(), "search {} vs exact {}", c.tick(), exact.tick);
        }
    }

    /// A sim with power online and the steel row built, holding `asp` red science and plenty of iron and coal.
    fn split2_start(layout: &'static MicroLayout<'static>, p: &'static Prototypes) -> (SimState<'static>, MicroProgress) {
        let mut sim = init_sim(layout, p, false, true);
        let pb = &layout.power_block;
        for (item, n) in [("offshore-pump", 1), ("boiler", 1), ("steam-engine", 1), ("lab", pb.labs.len() as i64)] {
            sim.inv.add(item, n);
        }
        sim.inv.add("small-electric-pole", pb.poles.len() as i64);
        sim.inv.add("coal", 200);
        let st = execute(&mut sim, &MicroProgress::default(), &SteelAxeMicroAction::BuildPowerAndLabs, layout).unwrap();
        sim.inv.add("stone-furnace", n_steel(layout));
        let st = execute(&mut sim, &st, &SteelAxeMicroAction::BuildSteelRow, layout).unwrap();
        (sim, st)
    }

    #[test]
    fn split2_partial_lab_and_steel_loads() {
        use SteelAxeMicroAction as A;
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let layout = leak(layout);
        let (mut sim, st) = split2_start(layout, p);
        assert!(st.steel_built && sim.power_built);
        let labs = layout.power_block.labs.len() as i64;

        // Partial lab loads: only packs held (or landing by reach) load, and only while the boiler covers them.
        sim.inv.add("automation-science-pack", 3);
        assert!(execute(&mut sim.clone_with(Some(false)), &st, &A::LoadLabs { count: 4 }, layout).is_err());
        let fuel = sim.boiler_fuel_until;
        sim.boiler_fuel_until = sim.tick + 100;
        assert!(execute(&mut sim.clone_with(Some(false)), &st, &A::LoadLabs { count: 3 }, layout).is_err());
        sim.boiler_fuel_until = fuel;
        let st = execute(&mut sim, &st, &A::LoadLabs { count: 3 }, layout).unwrap();
        assert_eq!(st.red_loaded, 3);
        assert!(sim.tech_done_tick("steel-processing").is_none());
        let busy = sim.lab_busy_until.iter().copied().max().unwrap();
        assert!(busy >= sim.tick + (3 + labs - 1) / labs * RED_LAB_TICKS - 2);
        assert_eq!(split2_event_tick(&sim, &st, WaitTarget::LabIdle), sim.lab_busy_until.iter().copied().filter(|&t| t > sim.tick).min());

        // Steel cannot load before steel-processing is researched.
        sim.inv.add("iron-plate", 300);
        assert!(execute(&mut sim.clone_with(Some(false)), &st, &A::LoadSteelRow, layout).is_err());
        sim.inv.add("automation-science-pack", RED_PACKS - 3);
        let st = execute(&mut sim, &st, &A::LoadLabs { count: RED_PACKS - 3 }, layout).unwrap();
        let research = sim.tech_done_tick("steel-processing").unwrap();
        assert!(research > sim.tick);
        let st = execute(&mut sim, &st, &A::WaitNextEvent(WaitTarget::Research), layout).unwrap();
        assert_eq!(sim.tick, research);

        // Partial steel loads: each steel goes to the furnace that finishes it first, tracked per furnace.
        sim.inv.set("iron-plate", 5 * 7);
        let st = execute(&mut sim, &st, &A::LoadSteelRow, layout).unwrap();
        assert_eq!(st.steel_total(), 7);
        assert_eq!(sim.inv.get("iron-plate"), 0);
        assert!(st.steel_loaded.iter().all(|&k| k <= 1), "{:?}", st.steel_loaded);
        assert!(st.steel_done_tick().is_none() && !is_split2_complete(&sim, &st));
        sim.inv.set("iron-plate", 5 * STEEL_PLATES);
        let st = execute(&mut sim, &st, &A::LoadSteelRow, layout).unwrap();
        assert_eq!(st.steel_total(), STEEL_PLATES);
        assert_eq!(sim.inv.get("iron-plate"), 5 * 7, "only the steel still needed loads");
        let cap = steel_furnace_cap(&layout);
        assert!(st.steel_loaded.iter().all(|&k| k <= cap));
        let per = (STEEL_PLATES + n_steel(&layout) - 1) / n_steel(&layout);
        let done = st.steel_done_tick().unwrap();
        assert!(done <= sim.tick + per * STEEL_PLATE_TICKS + STEEL_DONE_MARGIN, "50th steel at {done}");
        assert_eq!(SteelAxeSplit2::heuristic(&sim, &st, &layout, &cfg), done - sim.tick);
        let st = execute(&mut sim, &st, &A::WaitNextEvent(WaitTarget::SteelDone), layout).unwrap();
        assert!(is_split2_complete(&sim, &st));
        assert!(SteelAxeSplit2::legal_actions(&mut sim, &st, &layout, &cfg).is_empty());
    }

    #[test]
    fn full_run_search_replays_exactly_and_validates() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let layout = leak(layout);
        let seeds = split1_completions(p, layout, &cfg, 2);
        let mut opts = HybridOptions::new(5).split2;
        opts.max_completions = 1;
        let res = time_beam_search::<SteelAxeSplit2>(seeds, layout, &cfg, &opts);
        let Some(best) = res.completions.first() else { panic!("no Split-2 completion: {:?}", res.stats) };
        let actions = &best.history;
        // Split 2 uses partial lab loads and loads the steel row in steps as iron arrives.
        let lab_loads = actions.iter().filter(|a| matches!(a, SteelAxeMicroAction::LoadLabs { .. })).count();
        assert!(lab_loads > 1, "{lab_loads} lab loads");
        assert!(actions.iter().any(|a| matches!(a, SteelAxeMicroAction::LoadSteelRow)));

        let layout = Arc::new(MicroLayout::new(layout.steel.clone(), p));
        let sched = MicroSchedule { config: cfg, layout, micro: actions.clone(), est_ticks: best.tick(), split1_ticks: 0 };
        let exact = replay_schedule_sim(&sched, p, true).unwrap();
        assert!((exact.tick - best.tick()).abs() * 100 <= best.tick(), "search {} vs exact {}", best.tick(), exact.tick);
        let plan = exact.to_plan(SPEC.goal, None);
        let diags = validate_plan(&plan, p, Some(&map));
        let errors = diags.iter().filter(|d| d.severity == Severity::Error).count();
        let warnings = diags.iter().filter(|d| d.severity == Severity::Warning).count();
        assert_eq!((errors, warnings), (0, 0), "{diags:#?}");
    }

    /// The production per-config path (Split-1 search, Split-2 search from its frontier, exact replay into a plan)
    /// on the first macro candidate validates cleanly offline.
    #[test]
    fn search_config_plan_validates_with_no_errors_or_warnings() {
        let seed = 346705522;
        let Some((p, map, _)) = corpus(seed) else { return };
        let steel = SteelAxe::new(&map, p);
        let cfg = steel.candidates()[0];
        let mut opts = HybridOptions::new(5);
        opts.frontier = 2;
        opts.split2.max_completions = 1;
        let (schedules, runs) = search_config_micro(&steel, p, &cfg, &opts, None).unwrap();
        let sched = schedules.into_iter().next().unwrap_or_else(|| panic!("no full schedule: {runs:?}"));
        assert!(sched.split1_ticks > 0 && sched.split1_ticks < sched.est_ticks);
        let plan = schedule_plan(&sched, p, None).unwrap();
        assert_eq!(plan.steps.last().and_then(|s| s.comment.as_deref()), Some(COMPLETE_PAUSE));
        let diags = validate_plan(&plan, p, Some(&map));
        let errors = diags.iter().filter(|d| d.severity == Severity::Error).count();
        let warnings = diags.iter().filter(|d| d.severity == Severity::Warning).count();
        assert_eq!((errors, warnings), (0, 0), "{diags:#?}");
    }

    /// Offline sweep of the default corpus with the benchmark's settings: every seed validates with no warnings.
    /// Run with `cargo test --release -- --ignored default_corpus_validates_offline --nocapture`.
    #[test]
    #[ignore = "solves all 10 default-corpus seeds; about a minute in release"]
    fn default_corpus_validates_offline() {
        let Ok(settings) = bench::load_map_settings() else { return };
        let config = BenchConfig { goal: &SPEC, beam_width: 20, max_ticks: SPEC.default_max_ticks, skip_headless: true };
        let mut failures = Vec::new();
        for seed in bench::DEFAULT_SEEDS {
            if bench::cached_seed_map(seed, Some(&settings)).is_err() {
                return;
            }
            let r = run_seed(seed, &config).result;
            println!(
                "seed {seed}: {} est {:?} errors {} warnings {} {}",
                r.status, r.est_ticks, r.validation_errors, r.validation_warnings, r.detail
            );
            if r.status != "VALIDATED" || r.validation_errors > 0 || r.validation_warnings > 0 {
                failures.push((seed, r.status, r.validation_warnings, r.detail));
            }
        }
        assert!(failures.is_empty(), "{} of {} seeds failed: {failures:#?}", failures.len(), bench::DEFAULT_SEEDS.len());
    }

    #[test]
    fn crafting_through_a_queued_intermediate_is_ambiguous() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (_, layout) = first_layout(p, &map, &sites);
        let mut sim = init_sim(&layout, p, false, true);
        sim.inv.set("stone-furnace", 0);
        sim.inv.add("stone", 10);
        sim.inv.add("iron-plate", 20);
        sim.craft_now("stone-furnace", 1, "").unwrap();
        // Whether the runner (or the instant-crafting validator) takes the queued furnace depends on timing.
        assert!(sim.clone_with(Some(false)).craft_now("burner-mining-drill", 1, "").is_err());
        sim.wait(20, "");
        assert!(sim.clone_with(Some(false)).craft_now("burner-mining-drill", 1, "").is_err());
        // Once it has landed, the drill uses it.
        sim.wait(100, "");
        sim.craft_now("burner-mining-drill", 1, "").unwrap();
        assert_eq!(sim.inv.get("stone"), 5);
    }

    #[test]
    fn crafts_at_one_decision_point_follow_canonical_order() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let mut sim = init_sim(&layout, p, false, true);
        sim.inv.set("stone-furnace", 0);
        sim.inv.add("stone", 20);
        sim.inv.add("iron-plate", 20);
        sim.inv.add("wood", 4);
        let st = MicroProgress::default();
        let drill = SteelAxeMicroAction::Craft { craft: DRILL as u8, count: 1 };
        let furnace = SteelAxeMicroAction::Craft { craft: FURNACE as u8, count: 1 };
        let chest = SteelAxeMicroAction::Craft { craft: CHEST as u8, count: 1 };
        let after = SteelAxeSplit1::execute_action(&mut sim.clone_with(Some(false)), &st, &chest, &layout, &cfg).unwrap();
        assert!(SteelAxeSplit1::execute_action(&mut sim.clone_with(Some(false)), &after, &furnace, &layout, &cfg).is_err());
        let after = SteelAxeSplit1::execute_action(&mut sim, &st, &furnace, &layout, &cfg).unwrap();
        assert_eq!((after.craft_run, after.last_craft), (1, FURNACE as u8));
        // A drill may follow a furnace only through furnaces already held, never the one still queued.
        assert!(SteelAxeSplit1::execute_action(&mut sim.clone_with(Some(false)), &after, &drill, &layout, &cfg).is_err());
        let actions = SteelAxeSplit1::legal_actions(&mut sim, &after, &layout, &cfg);
        for a in actions.iter().filter(|a| matches!(a, SteelAxeMicroAction::Craft { craft, .. } if *craft as usize == DRILL)) {
            assert!(SteelAxeSplit1::execute_action(&mut sim.clone_with(Some(false)), &after, a, &layout, &cfg).is_err());
        }
        // Locked recipes are never offered (steam power needs 50 smelted iron).
        assert!(!actions.iter().any(|a| matches!(a, SteelAxeMicroAction::Craft { craft: 3..=7, .. })));
    }
}


