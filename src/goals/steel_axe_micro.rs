//! Steel Axe% on the micro-action engine (`docs/macro-micro-planner.md`, Sections 3-7).
//!
//! [`SteelAxeSplit1`] implements [`MicroDomain`] for Split 1 (spawn until the power block and labs are placed and
//! the boiler is fuelled) over [`SteelAxeMicroAction`]s built only from non-blocking [`SimState`] operations: every
//! action may walk, mine, or take a 1-tick dispatch, but items it builds or puts must be held or queued to land by
//! reach entry, and waiting goes through an explicit [`SteelAxeMicroAction::WaitNextEvent`].
//!
//! [`optimize_steel_axe_micro`] is the hybrid full-run planner: it runs [`crate::micro::time_beam_search`] on Split 1
//! for every Steel Axe% macro candidate, continues the diverse frontier completions with the macro-task search
//! ([`crate::search::beam_search_from`] over [`SteelAxe`]) from `power_built = true`, and exact-replays the top
//! finalists, recomputing event-relative waits on the exact sim.

use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde_json::Value;

use crate::bench::{self, BenchConfig, SeedRun};
use crate::blocks::drill_output;
use crate::goals::GoalSpec;
use crate::goals::opening::{OpeningProgress, chop_tree, loot_wrecks, mine_big_rock, mine_huge_rock};
use crate::goals::steel_axe::{
    self, Progress, RED_CRAFT_TICKS, RED_LAB_TICKS, ScheduleConfig, SteelAxe, SteelAxeLayout, Task, VERIFY_STALL_TICKS,
    VERIFY_TICKS,
};
use crate::micro::{
    BillOfMaterials, MicroDomain, MicroSearchStats, SeedState, SharedCutoff, TimeBeamOptions, time_beam_search_shared,
};
use crate::search::{self, ScheduleDomain, SearchOptions};
use crate::sim::{
    ARRIVAL_MARGIN, CoalLoopState, LOW_FUEL_TICKS, MINE_ORE_TICKS, Metal, SMELT_TICKS_DRILL, SimError, SimEventKind,
    SimResult, SimState, StoneDrillState, note, sim_bail,
};
use crate::sites::{dist, walk_ticks};
use crate::types::{DrillFurnaceSlot, EntityPlacement, Plan, Point, Prototypes, SeedMap, SeedResult};

/// The Steel Axe% benchmark goal planned by the hybrid micro/macro planner.
pub static SPEC: GoalSpec = GoalSpec {
    name: "steel-axe-micro",
    goal: "research steel-axe",
    default_max_ticks: VERIFY_TICKS,
    default_headless_workers: 4,
    target_ticks: 12 * 3600,
    run_seed,
};

/// Hand-crafts queue only while the committed queue is shorter than this, so urgent items can slip in.
pub const CRAFT_HORIZON: i64 = 900;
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

/// Split-1 hand-crafts in canonical (urgency) order; crafts chained at one decision point never go backwards.
pub const CRAFTS: [&str; 8] =
    ["stone-furnace", "burner-mining-drill", "wooden-chest", "boiler", "steam-engine", "offshore-pump", "small-electric-pole", "lab"];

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
    "stone-furnace",
    "burner-mining-drill",
    "wooden-chest",
    "boiler",
    "steam-engine",
    "offshore-pump",
    "small-electric-pole",
    "lab",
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
}

/// One non-blocking Split-1 micro action. Smelter slots fill in layout order.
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
    WaitNextEvent(WaitTarget),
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
    pos: (i64, i64),
}

/// Trade-off profile: every entry is "higher is better" (ticks are negated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroDominance(Vec<i64>);

/// Geometry, routes, and recipe expansion for one seed + [`ScheduleConfig`].
pub struct MicroLayout<'p> {
    pub steel: Arc<SteelAxeLayout>,
    bom: BillOfMaterials<'p>,
    /// Ideal hand-craft ticks of one run of each of [`CRAFTS`] from raw materials.
    unit_ticks: [i64; CRAFTS.len()],
}

impl<'p> MicroLayout<'p> {
    pub fn new(steel: Arc<SteelAxeLayout>, prototypes: &'p Prototypes) -> Self {
        let bom = BillOfMaterials::new(prototypes);
        let unit_ticks = CRAFTS.map(|c| bom.expand(&[(c, 1)], |_| 0).map_or(30, |d| d.craft_ticks.max(1)));
        Self { steel, bom, unit_ticks }
    }
}

impl std::ops::Deref for MicroLayout<'_> {
    type Target = SteelAxeLayout;
    fn deref(&self) -> &SteelAxeLayout {
        &self.steel
    }
}

/// Steel Axe% Split 1 (`Spawn -> power + labs placed and fuelled`) as a micro search domain.
pub struct SteelAxeSplit1<'p>(PhantomData<&'p Prototypes>);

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

/// Split-1 items still to be placed (held and queued items count as not yet placed), by [`CRAFTS`] index.
fn split1_wanted(sim: &SimState<'_>, layout: &SteelAxeLayout) -> [i64; CRAFTS.len()] {
    let n_coal = layout.coal_loop.drills.len() as i64;
    let n_stone = layout.stone_slots.len() as i64;
    let rem = |metal| slots(layout, metal).len().saturating_sub(sim.smelters(metal).len()) as i64;
    let undrilled = |metal| slots(layout, metal).len().saturating_sub(drilled(sim, metal)) as i64;
    let stone_open = sim.stone_drills.is_empty();
    let power = !sim.power_built;
    let pb = &layout.power_block;
    [
        rem(Metal::Iron) + rem(Metal::Copper),
        undrilled(Metal::Iron) + undrilled(Metal::Copper) + if sim.coal_state.is_none() { n_coal } else { 0 } + if stone_open { n_stone } else { 0 },
        if stone_open { n_stone } else { 0 },
        i64::from(power),
        i64::from(power),
        i64::from(power),
        if power { pb.poles.len() as i64 } else { 0 },
        if power { n_labs(layout) } else { 0 },
    ]
}

fn recipe_yield(sim: &SimState<'_>, craft: usize) -> i64 {
    sim.p.recipes.get(CRAFTS[craft]).map_or(1, |r| (r.products[0].1 as i64).max(1))
}

/// Recipe runs of each of [`CRAFTS`] still to queue for Split 1.
fn craft_runs_needed(sim: &SimState<'_>, layout: &SteelAxeLayout) -> [i64; CRAFTS.len()] {
    let wanted = split1_wanted(sim, layout);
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
fn raw_deficit(sim: &SimState<'_>, layout: &MicroLayout<'_>, craft: usize, runs: i64, raw_item: &str) -> i64 {
    let n = runs * recipe_yield(sim, craft);
    layout.bom.expand_raw(&[(CRAFTS[craft], n)], |i| sim.inv.get(i), [raw_item]).map_or(0, |(raw, _)| raw[0])
}

/// Most runs (<= `max`) of `craft` held inventory covers.
fn max_affordable(sim: &SimState<'_>, layout: &MicroLayout<'_>, craft: usize, max: i64) -> i64 {
    let y = recipe_yield(sim, craft);
    let ok = |k: i64| layout.bom.expand_raw(&[(CRAFTS[craft], k * y)], |i| sim.inv.get(i), []).is_ok_and(|(_, any)| !any);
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

/// The stand where a crafted Split-1 item is used next.
fn stand_for(sim: &SimState<'_>, layout: &SteelAxeLayout, craft: usize) -> Option<Point> {
    let next_slot = |metal| slots(layout, metal).get(sim.smelters(metal).len()).map(|s| s.stand);
    let undrilled = |metal: Metal| sim.smelters(metal).iter().find(|sm| !sm.has_drill).map(|sm| sm.slot.stand);
    match CRAFTS[craft] {
        "stone-furnace" => next_slot(Metal::Iron).or_else(|| next_slot(Metal::Copper)),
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

/// Fail unless every `(item, count)` is held, or queued to land by the time a step aimed at `target` fires.
fn ready_by_reach(sim: &SimState<'_>, needs: &[(&str, i64)], target: Point) -> SimResult<()> {
    let slack = if searching(sim) { SEARCH_READY_SLACK } else { 0 };
    let deadline =
        if sim.walk_end > sim.tick { sim.reach_tick(target).min(sim.walk_end - ARRIVAL_MARGIN) - slack } else { sim.tick };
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

/// Wood still needed for poles and stone-drill chests.
fn wood_needed(sim: &SimState<'_>, layout: &SteelAxeLayout) -> i64 {
    let chests = if sim.stone_drills.is_empty() { 2 * (layout.stone_slots.len() as i64 - stock(sim, "wooden-chest")).max(0) } else { 0 };
    let poles = if sim.power_built {
        0
    } else {
        ((layout.power_block.poles.len() as i64 - stock(sim, "small-electric-pole")).max(0) + 1) / 2
    };
    chests + poles
}

/// Stone still needed (Split-1 furnaces + drills + boiler, then the steel row), net of held stone and furnaces.
fn stone_needed(sim: &SimState<'_>, layout: &SteelAxeLayout, cfg: &ScheduleConfig) -> i64 {
    let runs = craft_runs_needed(sim, layout);
    let furnaces = runs[0] + runs[1] + runs[3];
    5 * (furnaces + cfg.n_steel_furnaces as i64) - sim.inv.get("stone")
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
/// the next Split-1 craft affordable, and arrival-ready craft leads.
fn events(sim: &SimState<'_>, layout: &MicroLayout<'_>) -> Vec<(i64, WaitTarget)> {
    let mut out: Vec<(i64, WaitTarget)> = sim
        .next_events_except_plates()
        .into_iter()
        .map(|e| (e.tick, WaitTarget::Event(e.kind)))
        .collect();
    let runs = craft_runs_needed(sim, layout);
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
            let fit = ((CRAFT_HORIZON / layout.unit_ticks[c]).max(1)).min(r);
            for k in [1, fit] {
                let d = raw_deficit(sim, layout, c, k, metal.plate());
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
        if let Some(t) = craft_lead_tick(sim, layout, c) {
            out.push((t, WaitTarget::CraftLead { craft: c as u8 }));
        }
    }
    out
}

/// Earliest future tick at which a walk to the stand using queued `craft` items arrives just as they land.
fn craft_lead_tick(sim: &SimState<'_>, layout: &SteelAxeLayout, craft: usize) -> Option<i64> {
    let stand = stand_for(sim, layout, craft)?;
    let walk = walk_est(sim, sim.pos, stand);
    sim.pending
        .iter()
        .filter(|e| e.1 == CRAFTS[craft])
        .map(|e| e.0 - walk - ARRIVAL_MARGIN - SEARCH_READY_SLACK)
        .filter(|&t| t > sim.tick)
        .min()
}

/// The tick `target` happens on the current sim, if still ahead.
fn target_tick(sim: &SimState<'_>, layout: &MicroLayout<'_>, target: WaitTarget) -> Option<i64> {
    let t = match target {
        WaitTarget::Event(kind) => sim.next_events_except_plates().into_iter().filter(|e| e.kind == kind).map(|e| e.tick).min(),
        WaitTarget::Plates { metal, stored } => plates_tick(sim, metal, stored),
        WaitTarget::CraftLead { craft } => craft_lead_tick(sim, layout, craft as usize),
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
            loot_wrecks(sim, &l.sites, std::slice::from_ref(w), l.iron_slots[0].stand)?;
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
            let tree = chop_tree(sim, &l.base, &st.used_trees, false)?;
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
                    ready_by_reach(sim, &[("burner-mining-drill", n), ("wooden-chest", n)], s.drill)?;
                }
                sim.build(&drill, &note!(sim, "Place stone drill {}", i + 1))?;
                let chest = EntityPlacement { item: "wooden-chest".into(), position: chest_pos, direction: None };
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
        }
        A::Craft { craft, count } => {
            let c = craft as usize;
            if c >= CRAFTS.len() {
                sim_bail!("unknown craft {craft}");
            }
            if st.craft_run > 0 && craft < st.last_craft {
                sim_bail!("crafts at one decision point follow canonical order");
            }
            sim.craft_now(CRAFTS[c], count, &note!(sim, "Craft {count} {}", CRAFTS[c]))?;
            next.craft_run = st.craft_run.saturating_add(1);
            next.last_craft = craft;
        }
        A::WaitNextEvent(target) => {
            let mut t = target_tick(sim, layout, target);
            if !searching(sim) && matches!(target, WaitTarget::Event(kind) if kind.is_loss()) {
                // Search only waits for the earliest event. A loss deadline that exact timing has already dealt with
                // (say, a burner refuelled one visit earlier) moves far out; stop at whatever now comes first instead.
                let first = events(sim, layout).into_iter().map(|e| e.0).filter(|&e| e > sim.tick).min();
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

fn legal(sim: &mut SimState<'_>, st: &MicroProgress, layout: &MicroLayout<'_>, cfg: &ScheduleConfig) -> Vec<SteelAxeMicroAction> {
    use SteelAxeMicroAction as A;
    if is_split1_complete(sim) {
        return Vec::new();
    }
    sim.sync_crafts();
    let l: &SteelAxeLayout = &layout.steel;
    let mut out = Vec::new();
    let coal = sim.inv.get("coal");
    let wood = sim.inv.get("wood");

    // Crafts first (canonical craft-before-act), horizon-bounded and deduplicated.
    let queue = (sim.craft_end - sim.tick).max(0);
    if st.craft_run < MAX_CRAFT_RUN && queue <= CRAFT_HORIZON {
        let runs = craft_runs_needed(sim, l);
        let from = if st.craft_run > 0 { st.last_craft as usize } else { 0 };
        for c in from..CRAFTS.len() {
            if runs[c] <= 0 || !sim.recipe_unlocked_now(CRAFTS[c]) {
                continue;
            }
            let fit = ((CRAFT_HORIZON - queue) / layout.unit_ticks[c]).max(1);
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
    if let Some(i) = unlooted.min_by(|&a, &b| dist(wreck_points[a], sim.pos).total_cmp(&dist(wreck_points[b], sim.pos))) {
        out.push(A::LootWreck { idx: i });
    }
    let stone_short = stone_needed(sim, l, cfg) > 0 && sim.stone_drills.is_empty();
    let coal_short = coal_needed(sim, l) > 0;
    if stone_short || coal_short {
        if let Some(i) = nearest_unset(st.huge_mined, &l.huge_rocks, sim.pos) {
            out.push(A::MineHugeRock { idx: i });
        }
    }
    if stone_short {
        if let Some(i) = nearest_unset(st.big_mined, &l.big_rocks, sim.pos) {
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
        if n > 0 && sim.coal_state.is_some() && coal >= 4 * n && stock(sim, "burner-mining-drill") >= n && stock(sim, "wooden-chest") >= n {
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
    if coal >= boiler_coal(l) && power_items.iter().all(|&(item, n)| stock(sim, item) >= n) {
        out.push(A::BuildPowerAndLabs);
    }

    // Explicit wait for the earliest actionable event.
    if let Some(&(_, target)) = events(sim, layout).iter().filter(|e| e.0 > sim.tick).min_by_key(|e| e.0) {
        out.push(A::WaitNextEvent(target));
    }
    out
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
pub fn h_global(sim: &SimState<'_>, st: &MicroProgress, layout: &MicroLayout<'_>, cfg: &ScheduleConfig) -> i64 {
    let l: &SteelAxeLayout = &layout.steel;
    let tick = sim.tick;
    let runs = craft_runs_needed(sim, l);
    let have = |item: &str| stock(sim, item);
    let coal_ok = sim.coal_state.is_some() || sim.inv.get("coal") >= 2;

    // Iron and copper still to make.
    let drill_runs = runs[1];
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

    let active = |metal: Metal| {
        sim.smelters(metal).iter().filter(|sm| sm.has_drill && (sm.fuel_until > tick || coal_ok)).count() as f64
    };
    let floor = 1.0 / 600.0;
    let per_drill = 1.0 / SMELT_TICKS_DRILL as f64;
    let mut rate = (active(Metal::Iron) * per_drill).max(floor);
    let mut rem = iron_need as f64;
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
    let t_copper = copper_need as f64 / copper_rate;

    // Hand-crafting: queue + Split-1 crafts + red science, then the last pack in a lab.
    let split1_craft: i64 = runs.iter().zip(&layout.unit_ticks).map(|(r, u)| r * u).sum();
    let t_craft = (sim.craft_end - tick).max(0) + split1_craft + 50 * RED_CRAFT_TICKS + RED_LAB_TICKS;

    // Character time for stone and opening coal; fuel debt for coal the opening still lacks.
    let rocks_left = nearest_unset(st.huge_mined, &l.huge_rocks, sim.pos).is_some();
    let coal_rate = if rocks_left { 20 } else { MINE_ORE_TICKS };
    let fuel_debt = coal_needed(sim, l).max(0) * coal_rate;
    let stone_char = if sim.stone_drills.is_empty() { stone_needed(sim, l, cfg).max(0) * 13 } else { 0 };

    let n_steel = (l.steel_row.furnaces.len() as i64).max(1);
    let steel = (50 + n_steel - 1) / n_steel * 960 + 180;
    let bound = (t_iron.max(t_copper) as i64).max(t_craft).max(stone_char);
    bound + fuel_debt + steel
}

fn is_split1_complete(sim: &SimState<'_>) -> bool {
    sim.power_built && sim.labs_built >= 1
}

// ---------------------------------------------------------------------------------------------------------------
// MicroDomain
// ---------------------------------------------------------------------------------------------------------------

impl<'p> MicroDomain for SteelAxeSplit1<'p> {
    type Config = ScheduleConfig;
    type Layout = MicroLayout<'p>;
    type Action = SteelAxeMicroAction;
    type State = MicroProgress;
    type Key = MicroKey;
    type Dominance = MicroDominance;

    fn legal_actions(sim: &mut SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, cfg: &ScheduleConfig) -> Vec<SteelAxeMicroAction> {
        legal(sim, state, layout, cfg)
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

    fn heuristic(sim: &SimState<'_>, state: &MicroProgress, layout: &MicroLayout<'p>, cfg: &ScheduleConfig) -> i64 {
        if is_split1_complete(sim) { 0 } else { h_global(sim, state, layout, cfg) }
    }

    fn is_complete(sim: &SimState<'_>, _state: &MicroProgress, _layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> bool {
        is_split1_complete(sim)
    }

    fn key(sim: &SimState<'_>, st: &MicroProgress) -> MicroKey {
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
            pos: ((sim.pos.x * 100.0).round() as i64, (sim.pos.y * 100.0).round() as i64),
        }
    }

    fn dominance_profile(sim: &SimState<'_>, st: &MicroProgress) -> MicroDominance {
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
        MicroDominance(v)
    }

    fn dominates(a: &MicroDominance, b: &MicroDominance) -> bool {
        a.0.len() == b.0.len() && a.0.iter().zip(&b.0).all(|(x, y)| x >= y)
    }

    fn next_events(sim: &SimState<'_>, _state: &MicroProgress, layout: &MicroLayout<'p>, _cfg: &ScheduleConfig) -> Vec<i64> {
        events(sim, layout).into_iter().map(|e| e.0).collect()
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

/// The macro-task [`Progress`] equivalent of a Split-1 state, for continuing with the [`SteelAxe`] search.
pub fn to_legacy_progress(sim: &SimState<'_>, st: &MicroProgress) -> Progress {
    Progress {
        open: OpeningProgress {
            wrecks_done: true,
            wrecks_looted: st.wrecks.count_ones() as usize,
            huge_mined: st.huge_mined,
            big_mined: st.big_mined,
            used_trees: st.used_trees.clone(),
            handmined: true,
            coal_mined: st.coal_mined,
            stone_mined: st.stone_mined,
            iron_built: sim.iron_smelters.len(),
            coal_built: sim.coal_state.is_some(),
            stone_built: sim.stone_drills.len(),
            copper_built: sim.copper_smelters.len(),
        },
        power_built: sim.power_built,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hybrid full-run planner
// ---------------------------------------------------------------------------------------------------------------

/// A full Steel Axe% schedule: Split-1 micro actions followed by macro tasks.
pub struct MicroSchedule<'p> {
    pub config: ScheduleConfig,
    pub layout: Arc<MicroLayout<'p>>,
    pub micro: Vec<SteelAxeMicroAction>,
    pub tasks: Vec<Task>,
    /// Search estimate, replaced by the exact-replay tick once replayed.
    pub est_ticks: i64,
    /// Split-1 completion tick in search.
    pub split1_ticks: i64,
}

/// [`optimize_steel_axe_micro`] parameters.
#[derive(Debug, Clone, Copy)]
pub struct HybridOptions {
    pub split1: TimeBeamOptions,
    /// Frontier completions continued per config.
    pub frontier: usize,
    /// Beam width of the macro continuation.
    pub continuation_beam: usize,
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
        split1.max_tick = 40_000;
        split1.max_expansions = 400_000;
        Self { split1, frontier: 4, continuation_beam: beam_width, finalists: 8, verbose: false }
    }
}

/// Replay a full schedule from a fresh sim with exact routing: micro actions (waits recomputed on the exact sim),
/// then macro tasks. Fails loudly if any precondition breaks or the run does not finish.
pub fn replay_schedule_sim<'a>(sched: &'a MicroSchedule<'_>, prototypes: &'a Prototypes, record_steps: bool) -> SimResult<SimState<'a>> {
    let layout = &*sched.layout;
    let (mut sim, st) = replay_micro(layout, &sched.config, prototypes, &sched.micro, record_steps, false)?;
    if !is_split1_complete(&sim) {
        sim_bail!("replayed micro actions did not complete Split 1");
    }
    let mut prog = to_legacy_progress(&sim, &st);
    for (i, &task) in sched.tasks.iter().enumerate() {
        let failed = |e: SimError| SimError(format!("task {} {task}: {e}", i + 1));
        prog = steel_axe::execute_task(&mut sim, &prog, task, &layout.steel, &sched.config).map_err(failed)?;
        sim.check_task_inventory().map_err(failed)?;
    }
    if !prog.done {
        sim_bail!("replayed schedule did not finish");
    }
    Ok(sim)
}

/// Split-1 micro search + macro continuation for one config: up to `opts.frontier` schedules, fastest first. `shared`
/// bounds the Split-1 search by the other candidates' completions.
pub fn search_config_micro<'p>(
    steel: &SteelAxe<'_>,
    prototypes: &'p Prototypes,
    cfg: &ScheduleConfig,
    opts: &HybridOptions,
    shared: Option<&SharedCutoff>,
) -> Result<(Vec<MicroSchedule<'p>>, MicroSearchStats)> {
    let layout = Arc::new(MicroLayout::new(Arc::new(steel.build_layout(cfg)?), prototypes));
    let seed = SeedState::new(init_sim(&layout, prototypes, false, true), MicroProgress::default());
    let res = time_beam_search_shared::<SteelAxeSplit1<'p>>(vec![seed], &layout, cfg, &opts.split1, shared);
    let stats = res.stats;
    let cont_opts = SearchOptions::new(opts.continuation_beam);
    let mut out = Vec::new();
    for c in res.completions.into_iter().take(opts.frontier) {
        let split1_ticks = c.sim.tick;
        let prog = to_legacy_progress(&c.sim, &c.state);
        let start = vec![(c.sim, prog)];
        let Some((tasks, est, _)) = search::beam_search_from::<SteelAxe<'static>>(start, &layout.steel, cfg, &cont_opts) else {
            continue;
        };
        out.push(MicroSchedule { config: *cfg, layout: layout.clone(), micro: c.history, tasks, est_ticks: est, split1_ticks });
    }
    out.sort_by_key(|s| s.est_ticks);
    Ok((out, stats))
}

/// Hybrid Steel Axe% planner: micro Split 1 per macro candidate, macro continuation of each frontier completion, then
/// exact replay of the best finalists. Returns the fastest exactly replayed schedule (`est_ticks` = exact ticks).
pub fn optimize_steel_axe_micro<'p>(seed_map: &SeedMap, prototypes: &'p Prototypes, opts: &HybridOptions) -> Result<MicroSchedule<'p>> {
    let steel = SteelAxe::new(seed_map, prototypes);
    let candidates = steel.candidates();
    let n = candidates.len();
    let shared = SharedCutoff::new(SPLIT1_CANDIDATE_SLACK);
    let searched: Vec<Vec<MicroSchedule<'p>>> = candidates
        .par_iter()
        .enumerate()
        .map(|(i, cfg)| {
            let started = std::time::Instant::now();
            match search_config_micro(&steel, prototypes, cfg, opts, Some(&shared)) {
                Ok((schedules, stats)) => {
                    if opts.verbose {
                        let split1: Vec<i64> = schedules.iter().map(|s| s.split1_ticks).collect();
                        let ests: Vec<i64> = schedules.iter().map(|s| s.est_ticks).collect();
                        println!(
                            "  [{}/{n}] {} -> split1 {split1:?} full {ests:?} ({} expanded{}, {:.1}s)",
                            i + 1,
                            steel.config_label(cfg),
                            stats.expanded,
                            if stats.truncated { ", truncated" } else { "" },
                            started.elapsed().as_secs_f64()
                        );
                    }
                    schedules
                }
                Err(e) => {
                    if opts.verbose {
                        println!("  [{}/{n}] {} -> infeasible: {e}", i + 1, steel.config_label(cfg));
                    }
                    Vec::new()
                }
            }
        })
        .collect();
    let mut all: Vec<MicroSchedule<'p>> = searched.into_iter().flatten().collect();
    if all.is_empty() {
        bail!("No feasible Steel Axe% micro schedule found across all macro candidates");
    }
    all.sort_by_key(|s| s.est_ticks);

    let mut first_error = None;
    let mut ranked = all.into_iter();
    loop {
        let batch: Vec<MicroSchedule<'p>> = ranked.by_ref().take(opts.finalists.max(1)).collect();
        if batch.is_empty() {
            break;
        }
        let exact: Vec<SimResult<i64>> = batch.par_iter().map(|s| replay_schedule_sim(s, prototypes, false).map(|sim| sim.tick)).collect();
        let mut best: Option<MicroSchedule<'p>> = None;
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
                    if best.as_ref().is_none_or(|b| t < b.est_ticks) {
                        best = Some(MicroSchedule { est_ticks: t, ..sched });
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
        if let Some(best) = best {
            return Ok(best);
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
        let stone_furnace = 0;
        let drill = 1;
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

    #[test]
    fn split1_search_completions_replay_exactly_and_hand_off() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let mut opts = HybridOptions::new(5).split1;
        opts.max_completions = 2;
        let seed = SeedState::new(init_sim(&layout, p, false, true), MicroProgress::default());
        let res = time_beam_search::<SteelAxeSplit1>(vec![seed], &layout, &cfg, &opts);
        assert!(!res.completions.is_empty(), "{:?}", res.stats);
        for c in &res.completions {
            assert!(is_split1_complete(&c.sim));
            // Waits are explicit and never target a single plate.
            assert!(!c.history.iter().any(|a| matches!(a, SteelAxeMicroAction::WaitNextEvent(WaitTarget::Event(SimEventKind::PlateReady { .. })))));
            let (exact, st) = replay_micro(&layout, &cfg, p, &c.history, false, false).unwrap();
            assert!(is_split1_complete(&exact));
            assert!((exact.tick - c.tick()).abs() * 100 <= c.tick(), "search {} vs exact {}", c.tick(), exact.tick);
            let prog = to_legacy_progress(&exact, &st);
            assert!(prog.power_built && prog.wrecks_done && prog.handmined);
            assert_eq!(prog.iron_built, exact.iron_smelters.len());
            assert!(steel_axe::legal_next_tasks(&mut exact.clone_with(Some(false)), &prog, &layout.steel, &cfg)
                .iter()
                .all(|t| !matches!(t, Task::BuildPowerAndLabs | Task::LootWrecks { .. })));
        }
    }

    #[test]
    fn crafting_through_an_intermediate_about_to_land_is_ambiguous() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (_, layout) = first_layout(p, &map, &sites);
        let mut sim = init_sim(&layout, p, false, true);
        sim.inv.set("stone-furnace", 0);
        sim.inv.add("stone", 10);
        sim.inv.add("iron-plate", 20);
        sim.craft_now("stone-furnace", 1, "").unwrap();
        // Queued straight after, the furnace has surely not landed, so the drill crafts its own.
        sim.clone_with(Some(false)).craft_now("burner-mining-drill", 1, "").unwrap();
        // Just before the sim lands it, the runner may already hold the furnace and the drill would use it instead.
        sim.wait(20, "");
        assert!(sim.craft_now("burner-mining-drill", 1, "").is_err());
    }

    #[test]
    fn crafts_at_one_decision_point_follow_canonical_order() {
        let Some((p, map, sites)) = corpus(346705522) else { return };
        let (cfg, layout) = first_layout(p, &map, &sites);
        let mut sim = init_sim(&layout, p, false, true);
        sim.inv.add("stone", 20);
        sim.inv.add("iron-plate", 20);
        let st = MicroProgress::default();
        let drill = SteelAxeMicroAction::Craft { craft: 1, count: 1 };
        let furnace = SteelAxeMicroAction::Craft { craft: 0, count: 1 };
        let after = SteelAxeSplit1::execute_action(&mut sim, &st, &drill, &layout, &cfg).unwrap();
        assert_eq!((after.craft_run, after.last_craft), (1, 1));
        assert!(SteelAxeSplit1::execute_action(&mut sim.clone_with(Some(false)), &after, &furnace, &layout, &cfg).is_err());
        let actions = SteelAxeSplit1::legal_actions(&mut sim, &after, &layout, &cfg);
        assert!(!actions.contains(&furnace));
        // Locked recipes are never offered (steam power needs 50 smelted iron).
        assert!(!actions.iter().any(|a| matches!(a, SteelAxeMicroAction::Craft { craft: 3..=7, .. })));
    }
}

