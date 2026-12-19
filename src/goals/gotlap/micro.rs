//! GOTLAP Split 1 on the micro-action engine (`src/micro.rs`).
//!
//! [`GotlapSplit1`] searches from spawn until steam power is online (offshore pump, boiler, two steam engines, the
//! boiler's fuel chest and feed inserter), machine cell 0 is wired, the starting labs are placed, ten red science
//! packs are crafted or queued, and the locomotive research is queued. Every action is built from non-blocking
//! [`SimState`] operations: it may walk, mine, or take a 1-tick dispatch, but items it builds or puts must be held or
//! queued to land by reach entry, and waiting goes through an explicit [`GotlapMicroAction::WaitNextEvent`].
//!
//! [`optimize`] runs Split 1 for every macro candidate under one [`SharedCutoff`], hands each candidate's frontier
//! to GOTLAP's post-power macro search ([`search::beam_search_from_indexed`] over [`Gotlap`]), and exact-replays
//! the finalists. Micro actions become [`Task::Micro`] tasks, so replay, plan export and `trace-diff` run the joined
//! schedule like any other.

use std::collections::BTreeSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;

use super::post_micro::{self, PostLayout};
use super::service::{RED, RESEARCH, pole_built, wire_cell_checked};
use super::{Gotlap, GotlapConfig, GotlapLayout, PadKind, Progress};
use crate::blocks::drill_output;
use crate::goals::opening::{chop_tree, loot_point_after, mine_big_rock, mine_huge_rock};
use crate::micro::{BillOfMaterials, MicroDomain, SeedState, SharedCutoff, TimeBeamOptions, time_beam_search_shared};
use crate::search::{self, ScheduleDomain, SearchOptions, SearchResult};
use crate::sim::{
    ARRIVAL_MARGIN, CoalLoopState, INPUT_CAP, LOW_FUEL_TICKS, MINE_ORE_TICKS, Metal, PowerState, SMELT_TICKS_DRILL,
    SimEventKind, SimResult, SimState, StoneDrillState, note, sim_bail,
};
use crate::sites::{dist, walk_ticks};
use crate::types::{DrillFurnaceSlot, EntityPlacement, Point, Prototypes};

/// Hand-crafts queue only while the committed queue is shorter than this, so urgent items can slip in.
pub const CRAFT_HORIZON: i64 = 900;
/// Crafts chained at one decision point before a physical action or wait must follow.
const MAX_CRAFT_RUN: u8 = 3;
/// Search (fast routing) requires queued items this many ticks before reach entry, so exact replay keeps them ready.
const SEARCH_READY_SLACK: i64 = 30;
const IRON_MINE_CAP: i64 = 200;
const COAL_MINE_CAP: i64 = 60;
const STONE_MINE_CAP: i64 = 160;
/// Plate thresholds further out than this are not wait events.
const PLATE_EVENT_HORIZON: i64 = 12_000;
/// A macro candidate stops searching Split 1 this many ticks past the earliest Split-1 completion of any candidate.
const SPLIT1_CANDIDATE_SLACK: i64 = 12_000;
/// A macro candidate stops searching Split 2 this many ticks past the earliest finish of any candidate.
const SPLIT2_CANDIDATE_SLACK: i64 = 6000;
/// Red science packs crafted for the automation research before the post-power search takes over.
pub const RED_PACKS: i64 = 10;
/// Coal fuelling the boiler and the feed inserter when steam power is placed.
const BOILER_COAL: i64 = 5;
const INSERTER_COAL: i64 = 1;
/// Least coal stocked in the boiler's fuel chest; post-power service tops it up as the factory grows.
pub const MIN_CHEST_COAL: i64 = 20;
const MAX_CHEST_COAL: i64 = 60;
/// Iron smelters the opening builds at most; larger fields finish in their later Iron expansions.
pub(super) const OPENING_IRON: usize = 6;
pub(super) const OPENING_COPPER: usize = 2;
/// Trigger technologies Split 1 meets; their unlock ticks gate the post-power search's scheduled crafting.
const TRIGGER_TECHS: [&str; 3] = ["steam-power", "electronics", RED];

/// Hand-crafts in canonical (urgency) order; crafts chained at one decision point never go backwards. Drills come
/// before furnaces: a drill never crafts through a still-queued furnace, so only this order chains the two.
pub const CRAFTS: [&str; 11] = [
    "burner-mining-drill",
    "stone-furnace",
    "wooden-chest",
    "offshore-pump",
    "boiler",
    "steam-engine",
    "iron-chest",
    "burner-inserter",
    "small-electric-pole",
    "lab",
    RED,
];
const DRILL: usize = 0;
const FURNACE: usize = 1;
const CHEST: usize = 2;
const POLE: usize = 8;
const LAB: usize = 9;
const ASP: usize = 10;

/// Items whose held + queued counts take part in Pareto dominance.
const TRACKED: [&str; 18] = [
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
    "transport-belt",
    "stone-furnace",
    "burner-mining-drill",
    "wooden-chest",
    "boiler",
    "steam-engine",
    "small-electric-pole",
    "lab",
];

// ---------------------------------------------------------------------------------------------------------------
// Actions and state
// ---------------------------------------------------------------------------------------------------------------

/// Ore the character hand-mines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrillFuel {
    Coal(i64),
    /// One starting wood, so a drill can run before any coal is mined.
    Wood,
}

/// What a [`GotlapMicroAction::WaitNextEvent`] waits for. Replays recompute the tick from the current sim, so a wait
/// stays tied to its event when exact routing shifts times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitTarget {
    /// A sim event (loss/deadline, coal batch, craft completion); never a single plate.
    Event(SimEventKind),
    /// Plates stored across `metal` smelters reach `stored` (the next affordable craft).
    Plates { metal: Metal, stored: i64 },
    /// Queued [`CRAFTS`]`[craft]` will be ready on arrival at the stand that uses it if the walk starts now.
    CraftLead { craft: u8 },
}

/// One non-blocking GOTLAP Split-1 micro action. Smelter slots fill in layout order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GotlapMicroAction {
    /// Build `goal` iron smelters before power instead of the opening's default (the first action of a variant).
    SetIronGoal { goal: usize },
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
    /// Offshore pump, boiler, two steam engines, the fuel chest stocked with `chest` coal, and the feed inserter.
    BuildPower { chest: i64 },
    /// Poles from the power block to machine cell 0.
    WireCell,
    /// The starting labs in cell 0.
    PlaceLabs,
    /// Queue `count` runs of [`CRAFTS`]`[craft]`.
    Craft { craft: u8, count: i64 },
    /// Queue the locomotive research once red science for automation is stocked; ends Split 1.
    QueueResearch,
    WaitNextEvent(WaitTarget),
}

impl fmt::Display for GotlapMicroAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Craft { craft, count } => write!(f, "Craft({}x{count})", CRAFTS.get(*craft as usize).unwrap_or(&"?")),
            _ => write!(f, "{self:?}"),
        }
    }
}

/// Split-1 progress beside the sim. Rock masks index `layout.huge_rocks` / `big_rocks`, wrecks `layout.iron_wrecks`.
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
    pub power_built: bool,
    pub wired: bool,
    pub labs_placed: bool,
    /// Iron smelters this Split-1 variant builds before power (0: the opening's default).
    pub iron_goal: usize,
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
    blocks: [bool; 4],
    pos: (i64, i64),
}

/// Trade-off profile: every entry is "higher is better" (ticks are negated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroDominance(Vec<i64>);

/// Recipe expansion and opening targets for one seed + [`GotlapConfig`].
pub struct MicroData<'p> {
    bom: BillOfMaterials<'p>,
    /// Ideal hand-craft ticks of one run of each of [`CRAFTS`] from raw materials.
    unit_ticks: [i64; CRAFTS.len()],
    /// Iron and copper smelters Split 1 builds, and the fewest iron smelters the post-power search accepts.
    iron_target: usize,
    copper_target: usize,
    iron_min: usize,
}

impl<'p> MicroData<'p> {
    pub fn new(l: &GotlapLayout, cfg: &GotlapConfig, prototypes: &'p Prototypes) -> Self {
        let bom = BillOfMaterials::new(prototypes);
        let unit_ticks = CRAFTS.map(|c| bom.expand(&[(c, 1)], |_| 0).map_or(30, |d| d.craft_ticks.max(1)));
        let iron_target = l.iron_slots.len().min(OPENING_IRON).min(cfg.iron);
        let copper_target = l.copper_slots.len().min(OPENING_COPPER).min(cfg.copper);
        // When the site is capped at six iron pairs the opening builds all of them; larger fields finish the
        // remaining pairs in their later Iron expansion.
        let iron_min = if cfg.iron <= OPENING_IRON { iron_target } else { 4.min(iron_target) };
        Self { bom, unit_ticks, iron_target, copper_target, iron_min }
    }

    /// Smelters of `metal` Split 1 builds: the opening's, or every iron pair of an iron-goal variant.
    fn target(&self, st: &Progress, metal: Metal) -> usize {
        match metal {
            Metal::Iron if st.micro.iron_goal > 0 => st.micro.iron_goal,
            Metal::Iron => self.iron_target,
            Metal::Copper => self.copper_target,
        }
    }

    /// Fewest iron smelters the post-power search accepts from `st`.
    fn iron_min(&self, st: &Progress) -> usize {
        if st.micro.iron_goal > 0 { st.micro.iron_goal } else { self.iron_min }
    }
}

/// A GOTLAP layout with its Split-1 [`MicroData`]: the [`GotlapSplit1`] search layout.
pub struct MicroLayout<'p> {
    pub base: Arc<GotlapLayout>,
    data: MicroData<'p>,
}

impl<'p> MicroLayout<'p> {
    pub fn new(base: Arc<GotlapLayout>, cfg: &GotlapConfig, prototypes: &'p Prototypes) -> Self {
        let data = MicroData::new(&base, cfg, prototypes);
        Self { base, data }
    }

    fn ctx(&self) -> Ctx<'_, 'p> {
        Ctx { l: &self.base, d: &self.data }
    }
}

/// A layout and its micro data, borrowed together.
#[derive(Clone, Copy)]
struct Ctx<'x, 'p> {
    l: &'x GotlapLayout,
    d: &'x MicroData<'p>,
}

impl std::ops::Deref for Ctx<'_, '_> {
    type Target = GotlapLayout;
    fn deref(&self) -> &GotlapLayout {
        self.l
    }
}

/// GOTLAP Split 1 (`Spawn -> steam power + starting labs online + automation queued`) as a micro search domain.
pub struct GotlapSplit1<'p>(PhantomData<&'p Prototypes>);

// ---------------------------------------------------------------------------------------------------------------
// State queries
// ---------------------------------------------------------------------------------------------------------------

fn slots(layout: &GotlapLayout, metal: Metal) -> &[DrillFurnaceSlot] {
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

/// Poles from the power block to cell 0 not yet built.
fn cell_poles_left(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    l.link_poles[0].iter().chain(&l.cells[0].poles).filter(|p| !pole_built(sim, p.position)).count() as i64
}

/// Poles of every cell not yet built.
fn all_poles_left(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    (0..l.cells.len()).flat_map(|i| l.link_poles[i].iter().chain(&l.cells[i].poles)).filter(|p| !pole_built(sim, p.position)).count()
        as i64
}

fn starting_labs<'l>(l: &'l GotlapLayout, cfg: &GotlapConfig) -> impl Iterator<Item = &'l EntityPlacement> {
    l.pads(PadKind::Lab).take(cfg.labs0).map(|m| &m.placement)
}

/// Items still to be placed or stocked (held and queued items count as not yet placed), by [`CRAFTS`] index.
fn wanted(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> [i64; CRAFTS.len()] {
    let m = &st.micro;
    let n_coal = l.coal_loops[0].drills.len() as i64;
    let n_stone = l.stone_slots.len() as i64;
    let rem = |metal| l.d.target(st, metal).saturating_sub(sim.smelters(metal).len()) as i64;
    let undrilled = |metal| l.d.target(st, metal).saturating_sub(drilled(sim, metal)) as i64;
    let stone_open = sim.stone_drills.is_empty();
    let power = i64::from(!m.power_built);
    [
        undrilled(Metal::Iron)
            + undrilled(Metal::Copper)
            + if sim.coal_state.is_none() { n_coal } else { 0 }
            + if stone_open { n_stone } else { 0 },
        rem(Metal::Iron) + rem(Metal::Copper),
        if stone_open { n_stone } else { 0 },
        power,
        power,
        2 * power,
        power,
        power,
        if m.wired { 0 } else { cell_poles_left(sim, &l) },
        if m.labs_placed { 0 } else { cfg.labs0 as i64 },
        if st.power { 0 } else { RED_PACKS },
    ]
}

fn recipe_yield(sim: &SimState<'_>, craft: usize) -> i64 {
    sim.p.recipes.get(CRAFTS[craft]).map_or(1, |r| (r.products[0].1 as i64).max(1))
}

/// Recipe runs of each of [`CRAFTS`] still to queue.
fn craft_runs_needed(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> [i64; CRAFTS.len()] {
    let wanted = wanted(sim, l, st, cfg);
    let mut runs = [0; CRAFTS.len()];
    for (c, w) in wanted.into_iter().enumerate() {
        let net = w - stock(sim, CRAFTS[c]);
        if net > 0 {
            let y = recipe_yield(sim, c);
            runs[c] = (net + y - 1) / y;
        }
    }
    runs
}

/// Raw `raw_item` short of crafting `runs` runs of `craft` from held inventory alone.
fn raw_deficit(sim: &SimState<'_>, l: Ctx<'_, '_>, craft: usize, runs: i64, raw_item: &str) -> i64 {
    let n = runs * recipe_yield(sim, craft);
    l.d.bom.expand_raw(&[(CRAFTS[craft], n)], |i| sim.inv.get(i), [raw_item]).map_or(0, |(raw, _)| raw[0])
}

/// Most runs (<= `max`) of `craft` held inventory covers.
fn max_affordable(sim: &SimState<'_>, l: Ctx<'_, '_>, craft: usize, max: i64) -> i64 {
    let y = recipe_yield(sim, craft);
    let ok = |k: i64| l.d.bom.expand_raw(&[(CRAFTS[craft], k * y)], |i| sim.inv.get(i), []).is_ok_and(|(_, any)| !any);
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
fn stand_for(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, craft: usize) -> Option<Point> {
    let m = &st.micro;
    let next_slot = |metal: Metal| {
        let placed = sim.smelters(metal).len();
        (placed < l.d.target(st, metal)).then(|| slots(&l, metal)[placed].stand)
    };
    let undrilled = |metal: Metal| sim.smelters(metal).iter().find(|sm| !sm.has_drill).map(|sm| sm.slot.stand);
    match craft {
        FURNACE => next_slot(Metal::Iron).or_else(|| next_slot(Metal::Copper)),
        DRILL => undrilled(Metal::Iron)
            .or_else(|| undrilled(Metal::Copper))
            .or_else(|| sim.coal_state.is_none().then_some(l.coal_loops[0].stand))
            .or_else(|| sim.stone_drills.is_empty().then(|| l.stone_slots.first().map(|s| s.stand)).flatten()),
        CHEST => sim.stone_drills.is_empty().then(|| l.stone_slots.first().map(|s| s.stand)).flatten(),
        POLE => (!m.wired).then_some(l.power.stand),
        LAB => (!m.labs_placed).then_some(l.cells[0].stand),
        ASP => None,
        _ => (!m.power_built).then_some(l.power.stand),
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

fn nearest_unset(mask: u64, points: &[Point], from: Point) -> Option<usize> {
    (0..points.len().min(64))
        .filter(|&i| mask & (1 << i) == 0)
        .min_by(|&a, &b| dist(points[a], from).total_cmp(&dist(points[b], from)))
}

/// Wood still needed: stone-drill chests, then every pole of the machine field (the post-power search crafts
/// poles from held wood).
fn wood_needed(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    let chests = if sim.stone_drills.is_empty() {
        2 * (l.stone_slots.len() as i64 - stock(sim, "wooden-chest")).max(0)
    } else {
        0
    };
    chests + ((all_poles_left(sim, l) - stock(sim, "small-electric-pole")).max(0) + 1) / 2
}

/// Stone the post-power search needs in hand when the layout has no stone drills (when stone drills are in the layout,
/// Split 1 builds them and Split 2 harvests them on demand): the remaining smelter pairs, the steel row and later coal
/// loops.
fn later_stone(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
    if !l.stone_slots.is_empty() {
        return 0;
    }
    6 + (10 * (cfg.iron.saturating_sub(sim.iron_smelters.len()) + cfg.copper.saturating_sub(sim.copper_smelters.len()))
        + 5 * (cfg.steel_furnaces + l.coal_loops[1..].iter().map(|c| c.drills.len()).sum::<usize>())) as i64
}

/// Stone still needed: Split-1 furnaces, drills and boiler, plus what the post-power search needs, net of held stone.
fn stone_needed(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> i64 {
    let runs = craft_runs_needed(sim, l, st, cfg);
    let furnaces = runs[DRILL] + runs[FURNACE] + runs[4];
    5 * furnaces + later_stone(sim, &l, cfg) - sim.inv.get("stone")
}

/// Ticks to get the stone still needed: drill time once stone drills run, else character time, with remaining rocks
/// (~13 ticks per stone including the walk) before hand-mining ore at [`MINE_ORE_TICKS`] per stone.
fn stone_ticks(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> i64 {
    let need = stone_needed(sim, l, st, cfg).max(0);
    if !sim.stone_drills.is_empty() {
        return need * 240 / sim.stone_drills.len() as i64;
    }
    let m = &st.micro;
    let unmined = |mask: u64, n: usize| (0..n.min(64)).filter(|&i| mask & (1 << i) == 0).count() as i64;
    let rocks = 24 * unmined(m.huge_mined, l.huge_rocks.len()) + 19 * unmined(m.big_mined, l.big_rocks.len());
    need.min(rocks) * 13 + (need - rocks).max(0) * MINE_ORE_TICKS
}

/// Coal the opening still needs before the coal loop runs: the loop's seed and refuels due soon.
fn coal_needed(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    if sim.coal_state.is_some() {
        return 0;
    }
    let low = [Metal::Iron, Metal::Copper]
        .into_iter()
        .flat_map(|m| sim.smelters(m).iter())
        .filter(|sm| sm.fuel_until - sim.tick < LOW_FUEL_TICKS)
        .count() as i64;
    l.coal_loops[0].drills.len() as i64 + 2 * low + 4 - sim.inv.get("coal")
}

/// Whether the post-power search can take over: the coal loop and every opening smelter run, held stone and wood
/// cover the remaining expansions, steam power, cell 0 and the starting labs are placed, and automation's red
/// science is stocked.
fn handoff_ready(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> bool {
    let m = &st.micro;
    m.power_built
        && m.wired
        && m.labs_placed
        && sim.coal_state.is_some()
        && sim.iron_smelters.len() >= l.d.iron_min(st)
        && sim.copper_smelters.len() >= l.d.copper_target
        && sim.iron_smelters.iter().chain(&sim.copper_smelters).all(|sm| sm.has_drill)
        && if l.stone_slots.is_empty() {
            sim.inv.get("stone") >= later_stone(sim, &l, cfg)
        } else {
            !sim.stone_drills.is_empty()
        }
        && sim.inv.get("wood") >= wood_needed(sim, &l)
        && stock(sim, RED) >= RED_PACKS
}

// ---------------------------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------------------------

/// Upcoming actionable events: sim deadlines and loss events (single plates excluded), plate thresholds that make
/// the next craft affordable, and arrival-ready craft leads.
fn events(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, cfg: &GotlapConfig) -> Vec<(i64, WaitTarget)> {
    let mut out: Vec<(i64, WaitTarget)> =
        sim.next_events_except_plates().into_iter().map(|e| (e.tick, WaitTarget::Event(e.kind))).collect();
    let runs = craft_runs_needed(sim, l, st, cfg);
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
            let fit = ((CRAFT_HORIZON / l.d.unit_ticks[c]).max(1)).min(r);
            for k in [1, fit] {
                let d = raw_deficit(sim, l, c, k, metal.plate());
                if d > 0 {
                    targets.insert(stored + d);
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
    out
}

/// Earliest future tick at which a walk to the stand using queued `craft` items arrives just as they land.
fn craft_lead_tick(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, craft: usize) -> Option<i64> {
    let stand = stand_for(sim, l, st, craft)?;
    let walk = walk_est(sim, sim.pos, stand);
    sim.pending
        .iter()
        .filter(|e| e.1 == CRAFTS[craft])
        .map(|e| e.0 - walk - ARRIVAL_MARGIN - SEARCH_READY_SLACK)
        .filter(|&t| t > sim.tick)
        .min()
}

/// The tick `target` happens on the current sim, if still ahead.
fn target_tick(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, target: WaitTarget) -> Option<i64> {
    let t = match target {
        WaitTarget::Event(kind) => sim.next_events_except_plates().into_iter().filter(|e| e.kind == kind).map(|e| e.tick).min(),
        WaitTarget::Plates { metal, stored } => plates_tick(sim, metal, stored),
        WaitTarget::CraftLead { craft } => craft_lead_tick(sim, l, st, craft as usize),
    };
    t.filter(|&t| t > sim.tick)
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

/// Record trigger technologies whose triggers Split 1 has met, so scheduled crafting after power sees them.
fn record_trigger_techs(sim: &mut SimState<'_>) {
    for tech in TRIGGER_TECHS {
        if sim.tech_done_tick(tech).is_none() && sim.tech_unlocked_now(tech, 0) {
            let tick = sim.tick;
            sim.set_tech_done(tech, tick);
        }
    }
}

/// Execute one Split-1 micro action on `sim` (the body of [`Task::Micro`]).
///
/// `data` is the layout's [`MicroData`] when the caller holds it; exact replay rebuilds it for the waits that need it.
pub(super) fn execute<'a>(
    sim: &mut SimState<'a>,
    st: &Progress,
    action: GotlapMicroAction,
    l: &'a GotlapLayout,
    cfg: &GotlapConfig,
    data: Option<&MicroData<'_>>,
) -> SimResult<Progress> {
    use GotlapMicroAction as A;
    if st.power {
        sim_bail!("Split 1 already complete");
    }
    if !sim.cfg.runner_bounds {
        if sim.tick > 0 {
            sim_bail!("a micro Split 1 starts at spawn");
        }
        // Micro Split 1 lets drills run dry and hand-feeds furnaces whose fuel clocks are conservative, so smelters
        // are also bounded by the runner's worst case, and its exact replay keeps to the walk times search planned.
        sim.cfg.runner_bounds = true;
        sim.cfg.pad_estimated_walks = true;
    }
    let mut next = st.clone();
    let m = &st.micro;
    if !matches!(action, A::Craft { .. }) {
        next.micro.craft_run = 0;
        next.micro.last_craft = 0;
    }
    let target = |metal| match metal {
        Metal::Iron if m.iron_goal > 0 => m.iron_goal.min(l.iron_slots.len()),
        Metal::Iron => l.iron_slots.len().min(OPENING_IRON).min(cfg.iron),
        Metal::Copper => l.copper_slots.len().min(OPENING_COPPER).min(cfg.copper),
    };
    match action {
        A::SetIronGoal { goal } => {
            if sim.tick > 0 || m.iron_goal > 0 || goal > l.iron_slots.len().min(cfg.iron) {
                sim_bail!("iron goal {goal} must be set once at spawn within the configured slots");
            }
            next.micro.iron_goal = goal;
        }
        A::LootWreck { idx } => {
            let Some(w) = l.iron_wrecks.get(idx) else { sim_bail!("no wreck {idx}") };
            if m.wrecks & (1 << idx) != 0 {
                sim_bail!("wreck {idx} already looted");
            }
            // Loot from a point clear of every planned building, so search walks there on exact routes.
            let lp = loot_point_after(&l.sites, &l.sites_after, w, l.iron_slots[0].stand, sim.p)?;
            sim.walk_to(lp, &note!(sim, "Walk to {}", w.name))?;
            let plates = w.items["iron-plate"];
            sim.try_take(w.position, "iron-plate", plates, "chest", &note!(sim, "Loot {plates} iron plates"))?;
            next.micro.wrecks |= 1 << idx;
        }
        A::MineHugeRock { idx } => {
            let Some(&rock) = l.huge_rocks.get(idx) else { sim_bail!("no huge rock {idx}") };
            if m.huge_mined & (1 << idx) != 0 {
                sim_bail!("huge rock {idx} already mined");
            }
            mine_huge_rock(sim, &l.sites, rock)?;
            next.micro.huge_mined |= 1 << idx;
        }
        A::MineBigRock { idx } => {
            let Some(&rock) = l.big_rocks.get(idx) else { sim_bail!("no big rock {idx}") };
            if m.big_mined & (1 << idx) != 0 {
                sim_bail!("big rock {idx} already mined");
            }
            mine_big_rock(sim, &l.sites, rock)?;
            next.micro.big_mined |= 1 << idx;
        }
        A::ChopTree => {
            // Prefer trees inside the factory's walk grid; a remote grove is the only wood on some seeds.
            let tree = match chop_tree(sim, &l.base, &m.used_trees, false) {
                Ok(tree) => tree,
                Err(_) => chop_tree(sim, &l.base, &m.used_trees, true)?,
            };
            next.micro.used_trees.push(tree);
        }
        A::MineOre { ore, count } => {
            let spot = match ore {
                HandOre::Iron => l.handmine_ore,
                HandOre::Coal => l.handmine_coal,
                HandOre::Stone => l.handmine_stone,
            };
            let Some((stand, tile)) = spot else { sim_bail!("no hand-mining {} tile", ore.item()) };
            if count <= 0 {
                sim_bail!("mine at least 1 ore");
            }
            sim.walk_to(stand, &note!(sim, "Walk to {} for hand-mining", ore.item()))?;
            sim.try_mine_ore(tile, count, MINE_ORE_TICKS, ore.item(), &note!(sim, "Hand-mine {count} {}", ore.item()))?;
            match ore {
                HandOre::Iron => next.micro.iron_mined += count,
                HandOre::Coal => next.micro.coal_mined += count,
                HandOre::Stone => next.micro.stone_mined += count,
            }
        }
        A::PlaceFurnace { metal, fuel } => {
            let idx = sim.smelters(metal).len();
            if idx >= target(metal) {
                sim_bail!("no free {} slot", metal_label(metal));
            }
            let slot = &slots(l, metal)[idx];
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
            let coal_loop = &l.coal_loops[0];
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
            next.open.coal_built = true;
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
                    ready_by_reach(sim, &[("burner-mining-drill", n), ("wooden-chest", n)], s.drill)?;
                }
                sim.build(&drill, &note!(sim, "Place stone drill {}", i + 1))?;
                let chest = EntityPlacement { item: "wooden-chest".into(), position: chest_pos, direction: None };
                sim.build(&chest, &note!(sim, "Place stone chest {}", i + 1))?;
                sim.put(s.drill, "coal", 4, "fuel", &note!(sim, "Fuel stone drill {}", i + 1))?;
                let tick = sim.tick;
                sim.stone_drills.push(StoneDrillState::new(s.drill, chest_pos, s.stand, tick, tick + 4 * 1500));
            }
            next.open.stone_built = n as usize;
        }
        A::BuildPower { chest } => {
            if m.power_built {
                sim_bail!("steam power already built");
            }
            if !(MIN_CHEST_COAL..=MAX_CHEST_COAL).contains(&chest) {
                sim_bail!("chest coal {chest} outside {MIN_CHEST_COAL}..={MAX_CHEST_COAL}");
            }
            let coal = BOILER_COAL + INSERTER_COAL + chest;
            if sim.inv.get("coal") < coal {
                sim_bail!("need {coal} coal for steam power");
            }
            let c = &l.power.chains[0];
            sim.walk_to(l.power.stand, "Walk to steam power")?;
            let needs =
                [("offshore-pump", 1), ("boiler", 1), ("steam-engine", 2), ("iron-chest", 1), ("burner-inserter", 1)];
            ready_by_reach(sim, &needs, c.pump.position)?;
            sim.build(&c.pump, "Place offshore pump")?;
            sim.build(&c.boiler, "Place boiler")?;
            sim.put(c.boiler.position, "coal", BOILER_COAL, "fuel", "Start boiler")?;
            for e in &c.engines {
                sim.build(e, "Place steam engine")?;
            }
            sim.build(&c.chest, "Place boiler fuel chest")?;
            sim.put(c.chest.position, "coal", chest, "chest", "Stock boiler fuel chest")?;
            sim.build(&c.inserter, "Place boiler feed inserter")?;
            sim.put(c.inserter.position, "coal", INSERTER_COAL, "fuel", "Start boiler feed inserter")?;
            sim.factory.as_mut().unwrap().power = Some(PowerState {
                capacity_kw: 1800.,
                load_kw: 0.,
                chest: c.chest.position,
                boiler: c.boiler.position,
                coal_in: BOILER_COAL + chest,
                chest_put: chest,
                committed_kj: 0.,
                drain_horizon: super::VERIFY_TICKS,
            });
            next.micro.power_built = true;
        }
        A::WireCell => {
            if m.wired {
                sim_bail!("cell 0 already wired");
            }
            let poles = cell_poles_left(sim, &l);
            let mut ready = |sim: &mut SimState<'_>, pos| ready_by_reach(sim, &[("small-electric-pole", poles)], pos);
            wire_cell_checked(sim, l, 0, &mut ready)?;
            next.micro.wired = true;
        }
        A::PlaceLabs => {
            if m.labs_placed || !m.power_built {
                sim_bail!("starting labs need steam power and are placed once");
            }
            let labs: Vec<&EntityPlacement> = starting_labs(l, cfg).collect();
            if labs.len() != cfg.labs0 {
                sim_bail!("missing starting lab placements");
            }
            sim.walk_to(l.cells[0].stand, "Walk to machine cell")?;
            ready_by_reach(sim, &[("lab", labs.len() as i64)], labs[0].position)?;
            for lab in labs {
                sim.place_lab(lab, "Place starting lab")?;
            }
            next.micro.labs_placed = true;
        }
        A::Craft { craft, count } => {
            let c = craft as usize;
            if c >= CRAFTS.len() {
                sim_bail!("unknown craft {craft}");
            }
            if m.craft_run > 0 && !follows_canonically(m.last_craft as usize, c) {
                sim_bail!("crafts at one decision point follow canonical order");
            }
            let item = CRAFTS[c];
            sim.craft_now(item, count, &note!(sim, "Craft {count} {item}"))?;
            next.micro.craft_run = m.craft_run.saturating_add(1);
            next.micro.last_craft = craft;
        }
        A::QueueResearch => {
            record_trigger_techs(sim);
            if !m.power_built || !m.wired || !m.labs_placed || stock(sim, RED) < RED_PACKS {
                sim_bail!("automation needs steam power, the starting labs and {RED_PACKS} red science");
            }
            sim.queue_research(&RESEARCH, "Queue locomotive research")?;
            next.power = true;
        }
        A::WaitNextEvent(wait) => {
            let rebuilt;
            let d = match data {
                Some(d) => d,
                None => {
                    rebuilt = MicroData::new(l, cfg, sim.p);
                    &rebuilt
                }
            };
            let ctx = Ctx { l, d };
            let mut t = target_tick(sim, ctx, st, wait);
            if !searching(sim) && matches!(wait, WaitTarget::Event(kind) if kind.is_loss()) {
                // Search only waits for the earliest event. A loss deadline that exact timing has already dealt with
                // (say, a burner refuelled one visit earlier) moves far out; stop at whatever now comes first instead.
                let first = events(sim, ctx, st, cfg).into_iter().map(|e| e.0).filter(|&e| e > sim.tick).min();
                t = t.into_iter().chain(first).min();
            }
            if let Some(t) = t {
                sim.wait_until(t, &note!(sim, "Wait for {wait:?}"));
            }
        }
    }
    record_trigger_techs(sim);
    Ok(next)
}

// ---------------------------------------------------------------------------------------------------------------
// Legal actions
// ---------------------------------------------------------------------------------------------------------------

fn legal(sim: &mut SimState<'_>, st: &Progress, l: Ctx<'_, '_>, cfg: &GotlapConfig) -> Vec<GotlapMicroAction> {
    use GotlapMicroAction as A;
    if st.power {
        return Vec::new();
    }
    sim.sync_crafts();
    let m = &st.micro;
    let mut out = Vec::new();
    let coal = sim.inv.get("coal");
    let wood = sim.inv.get("wood");

    // Crafts first (canonical craft-before-act), horizon-bounded and deduplicated.
    let queue = (sim.craft_end - sim.tick).max(0);
    if m.craft_run < MAX_CRAFT_RUN && queue <= CRAFT_HORIZON {
        let runs = craft_runs_needed(sim, l, st, cfg);
        for c in 0..CRAFTS.len() {
            if m.craft_run > 0 && !follows_canonically(m.last_craft as usize, c) {
                continue;
            }
            if runs[c] <= 0 || !sim.recipe_unlocked_now(CRAFTS[c]) {
                continue;
            }
            let fit = ((CRAFT_HORIZON - queue) / l.d.unit_ticks[c]).max(1);
            let afford_fit = max_affordable(sim, l, c, runs[c].min(fit));
            if afford_fit == 0 {
                continue;
            }
            let afford_all = if runs[c] > fit { max_affordable(sim, l, c, runs[c]) } else { afford_fit };
            for count in BTreeSet::from([1, afford_fit, afford_all]) {
                out.push(A::Craft { craft: c as u8, count });
            }
        }
    }

    // Opening resources.
    let unlooted = (0..l.iron_wrecks.len().min(64)).filter(|&i| m.wrecks & (1 << i) == 0);
    if let Some(i) = unlooted.min_by(|&a, &b| dist(l.iron_wrecks[a].position, sim.pos).total_cmp(&dist(l.iron_wrecks[b].position, sim.pos))) {
        out.push(A::LootWreck { idx: i });
    }
    let stone_short = stone_needed(sim, l, st, cfg) > 0;
    let coal_short = coal_needed(sim, &l) > 0;
    if stone_short || coal_short {
        if let Some(i) = nearest_unset(m.huge_mined, &l.huge_rocks, sim.pos) {
            out.push(A::MineHugeRock { idx: i });
        }
    }
    if stone_short {
        if let Some(i) = nearest_unset(m.big_mined, &l.big_rocks, sim.pos) {
            out.push(A::MineBigRock { idx: i });
        }
        if l.handmine_stone.is_some() && m.stone_mined < STONE_MINE_CAP {
            out.push(A::MineOre { ore: HandOre::Stone, count: 10 });
        }
    }
    if coal_short && l.handmine_coal.is_some() && m.coal_mined < COAL_MINE_CAP {
        for count in [4, 12] {
            out.push(A::MineOre { ore: HandOre::Coal, count });
        }
    }
    if wood < wood_needed(sim, &l) && m.used_trees.len() < l.sites.trees.len() {
        out.push(A::ChopTree);
    }

    // Iron hand-mining into furnaces (1 ore at a time, or a small batch).
    let iron_room: i64 = sim.iron_smelters.iter().map(|sm| (INPUT_CAP - sm.buffered_ore).max(0)).max().unwrap_or(0);
    if l.handmine_ore.is_some() && m.iron_mined < IRON_MINE_CAP && iron_room > sim.inv.get("iron-ore") {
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
            .filter(|(_, sm)| INPUT_CAP - sm.buffered_ore >= ore)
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
        if placed < l.d.target(st, metal) && stock(sim, "stone-furnace") >= 1 {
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
        let low = sim
            .smelters(metal)
            .iter()
            .any(|sm| sm.fuel_until - tick < LOW_FUEL_TICKS || sm.furnace_fuel_until - tick < LOW_FUEL_TICKS);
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
        let n = l.coal_loops[0].drills.len() as i64;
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
        if n > 0 && sim.coal_state.is_some() && coal >= 4 * n && stock(sim, "burner-mining-drill") >= n && stock(sim, "wooden-chest") >= n {
            out.push(A::BuildStoneDrills);
        }
    }

    // Steam power, cell 0 and the starting labs.
    let power_items = [("offshore-pump", 1), ("boiler", 1), ("steam-engine", 2), ("iron-chest", 1), ("burner-inserter", 1)];
    let spare = coal - BOILER_COAL - INSERTER_COAL;
    if !m.power_built && spare >= MIN_CHEST_COAL && power_items.iter().all(|&(item, n)| stock(sim, item) >= n) {
        for chest in BTreeSet::from([MIN_CHEST_COAL, spare.min(MAX_CHEST_COAL)]) {
            out.push(A::BuildPower { chest });
        }
    }
    if !m.wired && stock(sim, "small-electric-pole") >= cell_poles_left(sim, &l) {
        out.push(A::WireCell);
    }
    if m.power_built && !m.labs_placed && stock(sim, "lab") >= cfg.labs0 as i64 {
        out.push(A::PlaceLabs);
    }
    if handoff_ready(sim, l, st, cfg) {
        out.push(A::QueueResearch);
    }

    // Explicit wait for the earliest actionable event.
    if let Some(&(_, target)) = events(sim, l, st, cfg).iter().filter(|e| e.0 > sim.tick).min_by_key(|e| e.0) {
        out.push(A::WaitNextEvent(target));
    }
    out
}

/// Whether `next` may follow `last` among crafts queued at one decision point: canonical order, except a drill may
/// follow a furnace (it only uses furnaces already held, so the two orders queue different items).
fn follows_canonically(last: usize, next: usize) -> bool {
    next >= last || (last == FURNACE && next == DRILL)
}

// ---------------------------------------------------------------------------------------------------------------
// Heuristic
// ---------------------------------------------------------------------------------------------------------------

/// Smooth lower-bound-style estimate of the remaining Split-1 ticks: an iron ramp in closed form (each further drill
/// comes online once its 9 plates are made), copper for power, labs and science, the hand-crafting queue (Split-1
/// items, then the starting labs and their red science), stone character time, and fuel debt when the opening still
/// lacks coal.
fn h_split1(sim: &SimState<'_>, st: &Progress, l: Ctx<'_, '_>, cfg: &GotlapConfig) -> i64 {
    if st.power {
        return 0;
    }
    let tick = sim.tick;
    let runs = craft_runs_needed(sim, l, st, cfg);
    let wanted = wanted(sim, l, st, cfg);
    let targets: Vec<(&str, i64)> = CRAFTS.iter().zip(wanted).map(|(&c, w)| (c, w)).collect();
    let have = |item: &str| stock(sim, item);
    let [iron, copper] = l.d.bom.expand_raw(&targets, have, ["iron-plate", "copper-plate"]).map_or([0, 0], |(raw, _)| raw);
    let held = |metal: Metal| stored_total(sim, metal);
    let hand_fed: i64 = sim.iron_smelters.iter().map(|sm| sm.extra_ore).sum::<i64>() + sim.inv.get("iron-ore");
    let iron_need = (iron - held(Metal::Iron) - hand_fed).max(0);
    let copper_need = (copper - held(Metal::Copper)).max(0);
    let (t_iron, t_copper) = metal_ticks(sim, l, st, iron_need, copper_need);

    let crafts: i64 = runs.iter().zip(&l.d.unit_ticks).map(|(r, u)| r * u).sum();
    let t_craft = (sim.craft_end - tick).max(0) + crafts;

    let rocks_left = nearest_unset(st.micro.huge_mined, &l.huge_rocks, sim.pos).is_some();
    let coal_rate = if rocks_left { 20 } else { MINE_ORE_TICKS };
    let fuel_debt = coal_needed(sim, &l).max(0) * coal_rate;
    let power_coal = if st.micro.power_built { 0 } else { BOILER_COAL + INSERTER_COAL + MIN_CHEST_COAL };
    let stone_coal = if !l.stone_slots.is_empty() && sim.stone_drills.is_empty() { 4 * l.stone_slots.len() as i64 } else { 0 };
    let loop_drills = l.coal_loops[0].drills.len().max(1) as i64;
    let t_coal = (power_coal + stone_coal - sim.inv.get("coal")).max(0) * 300 / loop_drills;
    let stone_char = stone_ticks(sim, l, st, cfg)
        + if !l.stone_slots.is_empty() && sim.stone_drills.is_empty() { 400 } else { 0 };
    let wood_char = if sim.inv.get("wood") < wood_needed(sim, &l) { 300 } else { 0 };

    (t_iron.max(t_copper) as i64).max(t_craft).max(stone_char + wood_char).max(t_coal) + fuel_debt
}

/// Ticks to make `iron` and `copper` more plates: iron ramps in closed form as each further drill comes online once
/// its 9 plates are made; copper runs at its current drills.
fn metal_ticks(sim: &SimState<'_>, l: Ctx<'_, '_>, st: &Progress, iron: i64, copper: i64) -> (f64, f64) {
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
    let mut to_add = l.d.target(st, Metal::Iron).saturating_sub(drilled(sim, Metal::Iron));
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

// ---------------------------------------------------------------------------------------------------------------
// MicroDomain
// ---------------------------------------------------------------------------------------------------------------

fn micro_key(sim: &SimState<'_>, st: &Progress) -> MicroKey {
    let m = &st.micro;
    let smelter = |metal| {
        let list = sim.smelters(metal);
        let mask = list.iter().enumerate().filter(|(_, sm)| sm.has_drill).fold(0u16, |acc, (i, _)| acc | (1 << i.min(15)));
        (list.len() as u8, mask)
    };
    let mut trees = m.used_trees.clone();
    trees.sort_unstable();
    MicroKey {
        masks: [m.wrecks, m.huge_mined, m.big_mined],
        trees,
        smelters: [smelter(Metal::Iron), smelter(Metal::Copper)],
        coal_built: sim.coal_state.is_some(),
        stone_drills: sim.stone_drills.len() as u8,
        blocks: [m.power_built, m.wired, m.labs_placed, st.power],
        pos: ((sim.pos.x * 100.0).round() as i64, (sim.pos.y * 100.0).round() as i64),
    }
}

fn micro_dominance(sim: &SimState<'_>, st: &Progress) -> MicroDominance {
    let tick = sim.tick;
    let mut v = vec![-tick, -sim.walk_end.max(tick), -sim.craft_end.max(tick)];
    v.extend(TRACKED.iter().map(|item| stock(sim, item)));
    for c in &CRAFTS[3..] {
        if !TRACKED.contains(c) {
            v.push(stock(sim, c));
        }
    }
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
    let m = &st.micro;
    v.extend([-m.iron_mined, -m.coal_mined, -m.stone_mined]);
    if let Some(power) = sim.factory.as_ref().and_then(|f| f.power.as_ref()) {
        v.push(power.coal_in);
    }
    MicroDominance(v)
}

impl<'p> MicroDomain for GotlapSplit1<'p> {
    type Config = GotlapConfig;
    type Layout = MicroLayout<'p>;
    type Action = GotlapMicroAction;
    type State = Progress;
    type Key = MicroKey;
    type Dominance = MicroDominance;

    fn legal_actions(sim: &mut SimState<'_>, state: &Progress, layout: &MicroLayout<'p>, cfg: &GotlapConfig) -> Vec<GotlapMicroAction> {
        legal(sim, state, layout.ctx(), cfg)
    }

    fn execute_action<'a>(
        sim: &mut SimState<'a>,
        state: &Progress,
        action: &GotlapMicroAction,
        layout: &'a MicroLayout<'p>,
        cfg: &GotlapConfig,
    ) -> SimResult<Progress> {
        let mut next = execute(sim, state, *action, &layout.base, cfg, Some(&layout.data))?;
        super::finish_task(sim, &mut next);
        Ok(next)
    }

    fn heuristic(sim: &SimState<'_>, state: &Progress, layout: &MicroLayout<'p>, cfg: &GotlapConfig) -> i64 {
        h_split1(sim, state, layout.ctx(), cfg)
    }

    fn is_complete(_sim: &SimState<'_>, state: &Progress, _layout: &MicroLayout<'p>, _cfg: &GotlapConfig) -> bool {
        state.power
    }

    fn key(sim: &SimState<'_>, st: &Progress) -> MicroKey {
        micro_key(sim, st)
    }

    fn dominance_profile(sim: &SimState<'_>, st: &Progress) -> MicroDominance {
        micro_dominance(sim, st)
    }

    fn dominates(a: &MicroDominance, b: &MicroDominance) -> bool {
        a.0.len() == b.0.len() && a.0.iter().zip(&b.0).all(|(x, y)| x >= y)
    }

    fn next_events(sim: &SimState<'_>, state: &Progress, layout: &MicroLayout<'p>, cfg: &GotlapConfig) -> Vec<i64> {
        events(sim, layout.ctx(), state, cfg).into_iter().map(|e| e.0).collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hybrid planner
// ---------------------------------------------------------------------------------------------------------------

/// [`optimize`] parameters.
#[derive(Debug, Clone, Copy)]
pub struct HybridOptions {
    pub split1: TimeBeamOptions,
    /// Split 2 (post-power) on the micro engine.
    pub split2: TimeBeamOptions,
    /// The post-power macro search (and finalist count).
    pub post: SearchOptions,
    /// Split-1 frontier completions seeding the post-power search per config.
    pub frontier: usize,
}

impl HybridOptions {
    pub fn new(beam_width: usize, verbose: bool) -> Self {
        let mut split1 = TimeBeamOptions::new(beam_width.max(4) * 3);
        split1.bucket_ticks = 300;
        split1.max_labels_per_key = 4;
        split1.completion_slack = 1200;
        split1.max_completions = 4;
        split1.max_tick = 90_000;
        split1.max_expansions = 400_000;
        let post = SearchOptions { max_depth: 150, finalists: 8, log_layouts: true, verbose, ..SearchOptions::new(beam_width) };
        let split2 = super::post_micro::options(beam_width.max(4) * 3 / 5);
        Self { split1, split2, post, frontier: 4 }
    }
}

/// One config's hybrid search: joined schedules (an opening, then Split-2 micro actions as [`Task::PostMicro`] or
/// post-power macro tasks) from the power handoffs (the Split-1 frontier's, as [`Task::Micro`] actions, and the macro
/// opening's), plus the macro opening's own schedule, fastest first, each with its handoff tick (0 for the macro
/// opening's own schedule).
pub struct ConfigRun<'d> {
    pub schedules: Vec<(i64, SearchResult<Gotlap<'d>>)>,
    pub split1_expanded: usize,
    pub split2_expanded: usize,
    /// Wall-clock seconds of the Split-2 micro searches.
    pub split2_secs: f64,
}

/// Iron-goal variants of Split 1 (0: the opening's default iron), each searched with its own frontier: more iron
/// pairs before power delay Split 1 but speed up the iron-bound post-power factory.
pub const IRON_GOALS: [usize; 4] = [0, 8, 10, 12];

/// Split 1 for `cfg` in every iron-goal variant (each bounded by its [`IRON_GOALS`]-aligned `shared` cutoff across
/// candidates), then Split 2 on the micro engine from the union of their frontiers (bounded by `shared2`), and the
/// legacy post-power macro search from each frontier seed on its own.
pub fn search_config<'d>(
    domain: &Gotlap<'d>,
    prototypes: &Prototypes,
    cfg: &GotlapConfig,
    opts: &HybridOptions,
    shared: Option<&[SharedCutoff; IRON_GOALS.len()]>,
    shared2: Option<&SharedCutoff>,
) -> Result<ConfigRun<'d>> {
    let layout = Arc::new(domain.build_layout(cfg)?);
    let ml = MicroLayout::new(layout.clone(), cfg, prototypes);
    let goals: Vec<usize> = IRON_GOALS
        .iter()
        .enumerate()
        .filter(|&(_, &g)| g == 0 || (g > ml.data.iron_target && g <= cfg.iron.min(layout.iron_slots.len())))
        .map(|(i, _)| i)
        .collect();
    let runs: Vec<_> = goals
        .par_iter()
        .map(|&i| {
            let mut sim = SimState::new(&ml.base.route_cache, prototypes, false, true);
            Gotlap::init_sim(&mut sim, &ml.base, cfg);
            let mut seed = SeedState::new(sim, Progress::default());
            let goal = IRON_GOALS[i];
            if goal > 0 {
                let set = GotlapMicroAction::SetIronGoal { goal };
                seed.state = execute(&mut seed.sim, &seed.state, set, &ml.base, cfg, Some(&ml.data)).expect("iron goal within slots");
                seed.history.push(set);
            }
            time_beam_search_shared::<GotlapSplit1>(vec![seed], &ml, cfg, &opts.split1, shared.map(|s| &s[i]))
        })
        .collect();
    let expanded1: usize = runs.iter().map(|r| r.stats.expanded).sum();
    let mut seeds: Vec<_> = runs.into_iter().flat_map(|r| r.completions.into_iter().take(opts.frontier.max(1))).collect();
    seeds.sort_by_key(SeedState::tick);
    // Split 1's exact replay can drift far from its search estimate, so everything after the handoff is searched from
    // the exactly replayed handoff (seeds whose Split 1 does not replay are dropped): otherwise post-power plans are
    // made for a state the joined schedule never reaches.
    let handoffs: Vec<_> = seeds
        .par_iter()
        .enumerate()
        .filter_map(|(i, seed)| {
            let (sim, mut state) = exact_handoff(&ml.base, cfg, prototypes, &seed.history)?;
            if std::env::var_os("GOTLAP_DEBUG").is_some() {
                let held = |s: &SimState<'_>| ["iron-plate", "copper-plate", "coal", "stone"].map(|i| s.inv.get(i));
                println!("    handoff {cfg}: search {} {:?} exact {} {:?}", seed.tick(), held(&seed.sim), sim.tick, held(&sim));
            }
            state.post.seed = i as u8;
            Some(SeedState::new(sim, state))
        })
        .collect();
    // The legacy post-power search is cheap but chaotic: search it from every frontier seed on its own.
    let mut schedules: Vec<(i64, SearchResult<Gotlap<'d>>)> = handoffs
        .par_iter()
        .filter_map(|h| {
            let seed = &seeds[h.state.post.seed as usize];
            let mut state = h.state.clone();
            state.post = Default::default();
            let start = vec![(h.sim.clone_with(Some(false)), state)];
            let (_, tasks, est_ticks, expanded) = search::beam_search_from_indexed::<Gotlap>(start, &ml.base, cfg, &opts.post)?;
            let mut all: Vec<super::Task> = seed.history.iter().map(|&a| super::Task::Micro(a)).collect();
            all.extend(tasks);
            let result = SearchResult {
                config: *cfg,
                layout: layout.clone(),
                tasks: all,
                est_ticks,
                candidates_evaluated: 1,
                states_expanded: expanded,
            };
            Some((seed.tick(), result))
        })
        .collect();
    // Incumbent: the macro opening's schedule for the same config, so the hybrid planner never does worse.
    let incumbent = SearchOptions { verbose: false, ..opts.post };
    let macro_schedule = search::beam_search::<Gotlap>(&layout, prototypes, cfg, &incumbent);
    // Split 2 on the micro engine from the whole frontier, and from the macro opening's power handoff (its schedule up
    // to funding automation), which some maps reach well before Split 1 does; each completion remembers its seed.
    let pl = PostLayout::new(layout.clone(), prototypes);
    let mut post_seeds = handoffs;
    let macro_opening = macro_schedule.as_ref().and_then(|(tasks, ..)| macro_handoff(&ml.base, cfg, prototypes, tasks));
    if let Some((tasks, sim, mut state)) = macro_opening.as_ref().map(|(t, sim, st)| (t, sim.clone_with(Some(false)), st.clone())) {
        if std::env::var_os("GOTLAP_DEBUG").is_some() {
            println!("    handoff {cfg}: macro opening exact {} ({} tasks)", sim.tick, tasks.len());
        }
        state.post.seed = MACRO_OPENING;
        post_seeds.push(SeedState::new(sim, state));
    }
    // Seeds crowd each other out of a shared beam, so each gets its own.
    let started2 = std::time::Instant::now();
    let runs2: Vec<_> = post_seeds.into_par_iter().map(|seed| post_micro::search(vec![seed], &pl, cfg, &opts.split2, shared2)).collect();
    let split2_secs = started2.elapsed().as_secs_f64();
    let expanded2: usize = runs2.iter().map(|r| r.1).sum();
    for c in runs2.into_iter().flat_map(|r| r.0) {
        let (mut all, handoff): (Vec<super::Task>, i64) = match (c.state.post.seed, macro_opening.as_ref()) {
            (MACRO_OPENING, Some((tasks, sim, _))) => (tasks.clone(), sim.tick),
            (i, _) => {
                let seed = &seeds[i as usize];
                (seed.history.iter().map(|&a| super::Task::Micro(a)).collect(), seed.tick())
            }
        };
        all.extend(c.history.iter().map(|&a| super::Task::PostMicro(a)));
        let result = SearchResult {
            config: *cfg,
            layout: layout.clone(),
            tasks: all,
            est_ticks: c.tick(),
            candidates_evaluated: 1,
            states_expanded: expanded2,
        };
        schedules.push((handoff, result));
    }
    if let Some((tasks, est_ticks, states_expanded)) = macro_schedule {
        let result = SearchResult { config: *cfg, layout: layout.clone(), tasks, est_ticks, candidates_evaluated: 1, states_expanded };
        schedules.push((0, result));
    }
    if schedules.is_empty() {
        let frontier: Vec<i64> = seeds.iter().map(SeedState::tick).collect();
        anyhow::bail!("no schedule (Split-1 frontier {frontier:?}, {expanded1} expanded)");
    }
    schedules.sort_by_key(|s| s.1.est_ticks);
    Ok(ConfigRun { schedules, split1_expanded: expanded1, split2_expanded: expanded2, split2_secs })
}

/// [`PostProgress::seed`](post_micro::PostProgress) of a Split-2 search from the macro opening's handoff.
const MACRO_OPENING: u8 = u8::MAX;

/// The macro schedule `tasks` up to funding automation, and that prefix replayed with exact routing as a fast-routing
/// search sim (Split 2's bookkeeping reset), or None if the schedule never funds it or the prefix does not replay.
fn macro_handoff<'a>(
    layout: &'a GotlapLayout,
    cfg: &GotlapConfig,
    prototypes: &'a Prototypes,
    tasks: &[super::Task],
) -> Option<(Vec<super::Task>, SimState<'a>, Progress)> {
    let end = tasks.iter().position(|t| matches!(t, super::Task::LoadAutomation))?;
    let mut sim = SimState::new(&layout.route_cache, prototypes, false, false);
    Gotlap::init_sim(&mut sim, layout, cfg);
    let mut state = Progress::default();
    for &t in &tasks[..=end] {
        state = Gotlap::execute_task(&mut sim, &state, t, layout, cfg).ok()?;
        sim.check_task_inventory().ok()?;
    }
    if !state.power {
        return None;
    }
    state.post = Default::default();
    sim.fast_routing = true;
    Some((tasks[..=end].to_vec(), sim, state))
}

/// The Split-1 `history` replayed with exact routing, as a fast-routing search sim at the power handoff.
fn exact_handoff<'a>(
    layout: &'a GotlapLayout,
    cfg: &GotlapConfig,
    prototypes: &'a Prototypes,
    history: &[GotlapMicroAction],
) -> Option<(SimState<'a>, Progress)> {
    let mut sim = SimState::new(&layout.route_cache, prototypes, false, false);
    Gotlap::init_sim(&mut sim, layout, cfg);
    let mut state = Progress::default();
    for &a in history {
        state = Gotlap::execute_task(&mut sim, &state, super::Task::Micro(a), layout, cfg).ok()?;
        sim.check_task_inventory().ok()?;
    }
    if !state.power {
        return None;
    }
    sim.fast_routing = true;
    Some((sim, state))
}

/// GOTLAP hybrid planner: Split 1 per macro candidate in parallel, the post-power search from each frontier, then
/// exact replay of the finalists. Returns the fastest exactly replayed schedule (`est_ticks` = exact ticks).
pub fn optimize<'d>(domain: &Gotlap<'d>, prototypes: &Prototypes, opts: &HybridOptions) -> Result<SearchResult<Gotlap<'d>>> {
    let candidates = domain.candidates();
    let n = candidates.len();
    let shared = IRON_GOALS.map(|_| SharedCutoff::new(SPLIT1_CANDIDATE_SLACK));
    let shared2 = SharedCutoff::new(SPLIT2_CANDIDATE_SLACK);
    let searched: Vec<Vec<SearchResult<Gotlap<'d>>>> = candidates
        .par_iter()
        .enumerate()
        .map(|(i, cfg)| {
            let started = std::time::Instant::now();
            match search_config(domain, prototypes, cfg, opts, Some(&shared), Some(&shared2)) {
                Ok(run) => {
                    if opts.post.verbose {
                        let full: Vec<(i64, i64)> = run.schedules.iter().map(|(t, r)| (*t, r.est_ticks)).collect();
                        println!(
                            "  [{}/{n}] {} -> (handoff, full) {full:?} ({} split-1 states, split-2 {} states in {:.1}s, {:.1}s)",
                            i + 1,
                            domain.config_label(cfg),
                            run.split1_expanded,
                            run.split2_expanded,
                            run.split2_secs,
                            started.elapsed().as_secs_f64()
                        );
                    }
                    run.schedules.into_iter().map(|(_, r)| r).collect()
                }
                Err(e) => {
                    if opts.post.verbose {
                        println!("  [{}/{n}] {} -> infeasible: {e}", i + 1, domain.config_label(cfg));
                    }
                    Vec::new()
                }
            }
        })
        .collect();
    let best = search::replay_finalists(domain, searched.into_iter().flatten().collect(), n, prototypes, &opts.post)?;
    if opts.post.verbose {
        println!(
            "  winner: planner={} opening={} ({} ticks)",
            super::planner_kind(&best.tasks),
            super::opening_kind(&best.tasks),
            best.est_ticks
        );
    }
    Ok(best)
}

/// Fresh GOTLAP sim for `layout` (search: fast routing, no steps).
pub fn init_sim<'a>(layout: &'a GotlapLayout, cfg: &GotlapConfig, prototypes: &'a Prototypes, record_steps: bool, fast_routing: bool) -> SimState<'a> {
    let mut sim = SimState::new(&layout.route_cache, prototypes, record_steps, fast_routing);
    Gotlap::init_sim(&mut sim, layout, cfg);
    sim
}

#[cfg(test)]
#[path = "micro_tests.rs"]
mod tests;
