//! GOTLAP Split 2 (post-power) on the micro-action engine (`docs/macro-micro-planner.md`, Section 8).
//!
//! [`GotlapSplit2`] continues from a Split-1 handoff (steam power, cell 0, the starting labs and automation's red
//! science in place, research queued) until the locomotive stands on its rails. It expands the factory along
//! `layout.builds` and runs research, steel and the locomotive kit with non-blocking [`SimState`] operations only:
//! every action may walk or take a 1-tick dispatch, but items it builds, loads or puts must be held or queued to land
//! by reach entry, and waiting goes through an explicit [`GotlapPostAction::WaitNextEvent`]. Service visits go only
//! where there is work (ready output, an unlocked recipe, a load, a low burner), so the character never tours the
//! whole factory or camps at a producer.
//!
//! [`search`] runs Split 2 from a Split-1 frontier; its actions become [`super::Task::PostMicro`] tasks, so replay,
//! plan export and `trace-diff` run the joined schedule like any other.

use std::collections::BTreeSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use super::service::{GREEN, RED, pole_count, recipe, service_room, top_up_goal, wire_cell_checked};
use super::{Build, GotlapConfig, GotlapLayout, Progress, Role};
use crate::micro::{BillOfMaterials, MicroDomain, SeedState, SharedCutoff, TimeBeamOptions, time_beam_search_shared};
use crate::sim::{
    ARRIVAL_MARGIN, CoalLoopState, Crafter, Factory, LAB_DUR, LAB_PACK_LIMIT, LOW_FUEL_TICKS, Metal, ResearchModel,
    SimEventKind, SimResult, SimState, TAKE_MARGIN, note, sim_bail,
};
use crate::sites::{dist, walk_ticks};
use crate::types::{Point, Prototypes};

/// Hand-crafts queue only while the committed queue is shorter than this, so urgent builds can slip in.
pub const CRAFT_HORIZON: i64 = 1800;
/// Crafts chained at one decision point before a physical action or wait must follow.
const MAX_CRAFT_RUN: u8 = 3;
/// Search (fast routing) requires queued items this many ticks before reach entry, so exact replay keeps them ready.
const SEARCH_READY_SLACK: i64 = 30;
/// Plate thresholds further out than this are not wait events.
const PLATE_EVENT_HORIZON: i64 = 12_000;
/// Red and green science packs the locomotive research consumes.
const RED_TOTAL: i64 = 530;
const GREEN_TOTAL: i64 = 375;
/// Red packs the red-only technologies consume (automation through logistics).
const RED_ONLY: i64 = 155;
/// Steel for 20 engines, the locomotive's 30 plates and one rail craft.
const STEEL_TOTAL: i64 = 51;
const ENGINES: i64 = 20;
const LOCO_CIRCUITS: i64 = 10;
/// Gears crafted for the red assemblers beyond the room they have now.
const RED_GEAR_BUFFER: i64 = 15;
/// Coal per drill (and 3/5 per furnace) when a later smelter expansion is placed.
const BUILD_SMELTER_COAL: i64 = 8;
/// Coal per drill (and 3/5 per furnace) put by a refuelling service visit, and the fuel runway that triggers it.
const SMELTER_REFUEL: i64 = 10;
const REFUEL_WINDOW: i64 = 4000;
/// A refuelling visit tops up every burner with less than this much fuel left.
const REFUEL_TOPUP_TICKS: i64 = 9000;
/// Fewest plates worth a smelter's detour on a plate run, and plates across a metal worth the run.
const SMELTER_MIN_TAKE: i64 = 5;
const PLATE_RUN: i64 = 24;
/// Coal a loop must hold before a harvest trip.
const COAL_BATCH: i64 = 24;
/// Labs get packs this long before they would run dry.
const LAB_LEAD: i64 = 900;
/// Pack loads worth a lab trip on their own.
const LAB_TRIP_PACKS: i64 = 6;
/// Engine kit items (pipes, gears) are crafted once `engine-unit` unlocks within this many ticks.
const ENGINE_LEAD: i64 = 9000;
/// The locomotive's circuits are crafted once `railway` completes within this many ticks.
const LOCO_LEAD: i64 = 12_000;
/// Plates for the current build's crafts unlocking within this many ticks are kept from lower-priority crafts.
const RESERVE_LEAD: i64 = 3600;
/// Steel-furnace burn ticks per coal (the conservative crafter fuel model).
const STEEL_FUEL_TICKS: i64 = 2600;

/// Hand-crafts in canonical (urgency) order; crafts chained at one decision point never go backwards. [`KIT`] is a
/// green science kit pair: two inserters and one belt craft (two belts).
pub const CRAFTS: [&str; 12] = [
    "burner-mining-drill",
    "stone-furnace",
    "small-electric-pole",
    "assembling-machine-1",
    "lab",
    "pipe",
    "iron-gear-wheel",
    RED,
    "inserter",
    "electronic-circuit",
    "rail",
    "locomotive",
];
const DRILL: usize = 0;
const FURNACE: usize = 1;
const POLE: usize = 2;
const AM: usize = 3;
const LAB: usize = 4;
const PIPE: usize = 5;
const GEAR: usize = 6;
const HAND_RED: usize = 7;
const KIT: usize = 8;
const CIRCUIT: usize = 9;
const RAIL: usize = 10;
const LOCO: usize = 11;

/// GOTLAP for [`crate::flow`]: the locomotive and its two rails, plates and gathered items as raw supply, and the
/// entities the factory is built from.
pub const FLOW_GOAL: crate::flow::FlowGoal<'static> = crate::flow::FlowGoal {
    items: &[("locomotive", 1), ("rail", 2)],
    techs: &[],
    raw: &["iron-plate", "copper-plate", "stone", "coal", "wood"],
    machines: &["assembling-machine-1", "stone-furnace"],
    investments: &["assembling-machine-1", "lab", "stone-furnace", "burner-mining-drill", "small-electric-pole"],
};

/// Recipes whose research unlock is a decision point.
const UNLOCKS: [&str; 5] = ["assembling-machine-1", GREEN, "steel-plate", "engine-unit", "rail"];

/// Items whose held + queued counts take part in Pareto dominance.
const TRACKED: [&str; 20] = [
    "iron-plate",
    "copper-plate",
    "coal",
    "stone",
    "wood",
    "iron-gear-wheel",
    "electronic-circuit",
    "inserter",
    "transport-belt",
    "pipe",
    RED,
    GREEN,
    "steel-plate",
    "engine-unit",
    "burner-mining-drill",
    "stone-furnace",
    "small-electric-pole",
    "assembling-machine-1",
    "lab",
    "rail",
];

// ---------------------------------------------------------------------------------------------------------------
// Actions and state
// ---------------------------------------------------------------------------------------------------------------

/// What a [`GotlapPostAction::WaitNextEvent`] waits for. Replays recompute the tick from the current sim, so a wait
/// stays tied to its event when exact routing shifts times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostWaitTarget {
    /// A sim loss/deadline event (burner fuel, furnace output cap, coal saturation).
    Event(SimEventKind),
    /// Plates stored across `metal` smelters reach `stored` (the next affordable craft).
    Plates { metal: Metal, stored: i64 },
    /// Queued [`CRAFTS`]`[craft]` will be ready on arrival at the stand that uses it if the walk starts now.
    CraftLead { craft: u8 },
    /// The hand-crafting queue drops below [`CRAFT_HORIZON`].
    QueueRoom,
    /// Crafter `idx` finishes everything loaded into it.
    Output { idx: u16 },
    /// A lab is [`LAB_LEAD`] ticks from running dry.
    LabDry,
    /// [`UNLOCKS`]`[recipe]` unlocks.
    Unlock { recipe: u8 },
    /// Coal loop `idx` holds [`COAL_BATCH`] coal.
    Coal { idx: u8 },
}

/// One non-blocking GOTLAP Split-2 micro action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GotlapPostAction {
    /// Queue `count` runs of [`CRAFTS`]`[craft]` ([`KIT`]: `count` kit pairs).
    Craft { craft: u8, count: i64 },
    /// Take ready plates and refuel low smelters from held coal (`refuel` per drill).
    ServiceSmelters { metal: Metal, refuel: i64 },
    /// Take ready coal from coal loop `idx` (0 = the opening loop).
    HarvestCoalLoop { idx: usize },
    HarvestStoneDrills { refuel: i64 },
    /// Stock the boiler's fuel chest with `coal` held coal.
    RefuelPower { coal: i64 },
    /// Place `layout.builds[next_build]` from held (or arriving) items.
    PlaceNextBuild,
    /// Visit only assembler cells with output to take, a recipe to set or ingredients to load.
    ServiceCrafters,
    /// Visit only labs that take held research packs.
    LoadLabs,
    /// Fuel the steel furnaces and load them with held iron.
    FuelAndLoadSteel,
    /// Take finished steel.
    CollectSteel,
    /// Place the rails and the locomotive; ends the run.
    FinishLocomotive,
    WaitNextEvent(PostWaitTarget),
}

impl fmt::Display for GotlapPostAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Craft { craft, count } if *craft as usize == KIT => write!(f, "Craft(green kit x{count})"),
            Self::Craft { craft, count } => write!(f, "Craft({}x{count})", CRAFTS.get(*craft as usize).unwrap_or(&"?")),
            _ => write!(f, "{self:?}"),
        }
    }
}

/// Split-2 bookkeeping beside [`Progress`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PostProgress {
    /// Crafts queued since the last physical action or wait, and the last one's [`CRAFTS`] index.
    pub craft_run: u8,
    pub last_craft: u8,
    /// Index of the Split-1 frontier seed this state grew from.
    pub seed: u8,
}

/// Structural key: expansion progress, steel/engine/locomotive stages, coarse research progress, and position.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PostKey {
    build: u8,
    loops: u8,
    stages: [u8; 4],
    research: [i64; 3],
    pos: (i64, i64),
}

/// Trade-off profile: every entry is "higher is better" (ticks are negated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostDominance(Vec<i64>);

/// Recipe expansion for Split 2.
pub struct PostData<'p> {
    bom: BillOfMaterials<'p>,
    /// Ideal hand-craft ticks of one run of each of [`CRAFTS`] from raw materials.
    unit_ticks: [i64; CRAFTS.len()],
}

impl<'p> PostData<'p> {
    pub fn new(prototypes: &'p Prototypes) -> Self {
        let bom = BillOfMaterials::new(prototypes);
        let unit_ticks = std::array::from_fn(|c| {
            bom.expand(&craft_targets(prototypes, c, 1), |_| 0).map_or(30, |d| d.craft_ticks.max(1))
        });
        Self { bom, unit_ticks }
    }
}

/// A GOTLAP layout with its Split-2 [`PostData`]: the [`GotlapSplit2`] search layout.
pub struct PostLayout<'p> {
    pub base: Arc<GotlapLayout>,
    data: PostData<'p>,
}

impl<'p> PostLayout<'p> {
    pub fn new(base: Arc<GotlapLayout>, prototypes: &'p Prototypes) -> Self {
        Self { base, data: PostData::new(prototypes) }
    }
}

/// GOTLAP Split 2 (`steam power online -> locomotive placed`) as a micro search domain.
pub struct GotlapSplit2<'p>(PhantomData<&'p Prototypes>);

// ---------------------------------------------------------------------------------------------------------------
// State queries
// ---------------------------------------------------------------------------------------------------------------

fn factory<'s, 'a>(sim: &'s SimState<'a>) -> &'s Factory<'a> {
    sim.factory.as_deref().expect("GOTLAP initializes a factory")
}

fn research<'s>(sim: &'s SimState<'_>) -> Option<&'s ResearchModel> {
    factory(sim).research.as_ref()
}

/// Held plus queued count of `item`.
fn stock(sim: &SimState<'_>, item: &str) -> i64 {
    sim.inv.get(item) + sim.pending.iter().filter(|e| e.1 == item).map(|e| e.2).sum::<i64>()
}

fn role_of(name: &str) -> Option<Role> {
    [Role::Red, Role::Green, Role::Engine, Role::Gear, Role::Cable].into_iter().find(|r| r.name() == name)
}

fn crafters_of<'s, 'a>(sim: &'s SimState<'a>, role: &'s str) -> impl Iterator<Item = (usize, &'s Crafter<'a>)> + 's {
    factory(sim).crafters.iter().enumerate().filter(move |(_, c)| c.role == role)
}

/// Products loaded into `role` crafters and not yet taken.
fn in_machines(sim: &SimState<'_>, role: &str) -> i64 {
    crafters_of(sim, role).map(|(_, c)| c.loaded * c.product.1.max(1) - c.credited).sum()
}

fn labs(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.labs.len() as i64)
}

/// Red packs delivered, held, queued or inside red assemblers.
fn red_secured(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.delivered[0]) + stock(sim, RED) + in_machines(sim, Role::Red.name())
}

/// Green packs delivered, held, inside green assemblers, or held as kits.
fn green_secured(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.delivered[1])
        + stock(sim, GREEN)
        + in_machines(sim, Role::Green.name())
        + stock(sim, "inserter").min(stock(sim, "transport-belt"))
}

/// Red packs worth securing now: once green science unlocks, mixed research pairs each red pack with a green one,
/// so red runs at most [`RED_LEAD`] packs ahead of green and its copper goes to green kits.
fn red_room(sim: &SimState<'_>) -> i64 {
    if !unlocked_by(sim, GREEN, sim.tick) {
        return i64::MAX / 4;
    }
    (RED_ONLY + green_secured(sim) + RED_LEAD - red_secured(sim)).max(0)
}

fn red_left(sim: &SimState<'_>) -> i64 {
    (RED_TOTAL + labs(sim) - red_secured(sim)).max(0)
}

fn green_left(sim: &SimState<'_>) -> i64 {
    (GREEN_TOTAL + labs(sim) + 1 - green_secured(sim)).max(0)
}

fn unlocked_by(sim: &SimState<'_>, recipe: &str, tick: i64) -> bool {
    sim.unlock_tick(recipe).is_some_and(|t| t <= tick)
}

fn engine_crafter<'s, 'a>(sim: &'s SimState<'a>) -> Option<(usize, &'s Crafter<'a>)> {
    crafters_of(sim, Role::Engine.name()).next()
}

/// Whether the engine assembler is (or is about to be) waiting for its 20-engine kit.
fn engine_kit_phase(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress) -> bool {
    let pending_build = l.builds[st.next_build.min(l.builds.len())..].iter().any(|b| matches!(b, Build::Engine(_)));
    let placed = engine_crafter(sim).is_some();
    (placed || pending_build)
        && engine_crafter(sim).is_none_or(|(_, c)| c.loaded == 0)
        && unlocked_by(sim, "engine-unit", sim.tick + ENGINE_LEAD)
}

/// Held items assembler loads leave alone: the engine kit's gears, and the plates the current build's crafts need.
#[derive(Clone, Copy)]
struct LoadReserve {
    gears: i64,
    plates: [i64; 2],
}

fn load_reserve(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress, d: &PostData<'_>) -> LoadReserve {
    let runs = craft_runs_needed(sim, l, cfg, st);
    LoadReserve { gears: gear_reserve(sim, l, st), plates: build_reserve(sim, d, &runs) }
}

/// Gears held back for the engine kit.
fn gear_reserve(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress) -> i64 {
    if engine_kit_phase(sim, l, st) { ENGINES } else { 0 }
}

fn steel_crafters<'s, 'a>(sim: &'s SimState<'a>) -> impl Iterator<Item = (usize, &'s Crafter<'a>)> + 's {
    crafters_of(sim, "steel")
}

fn steel_loaded(sim: &SimState<'_>) -> i64 {
    steel_crafters(sim).map(|(_, c)| c.loaded).sum()
}

fn steel_credited(sim: &SimState<'_>) -> i64 {
    steel_crafters(sim).map(|(_, c)| c.credited).sum()
}

/// Steel each furnace smelts: [`STEEL_TOTAL`] spread over the row.
fn steel_target(n: usize, i: usize) -> i64 {
    let n = n.max(1) as i64;
    STEEL_TOTAL / n + i64::from((i as i64) < STEEL_TOTAL % n)
}

/// Whether search runs on `sim` (fast routing, no steps) rather than an exact replay.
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

/// Walk ticks between two points: the exact POI route when both are layout POIs, else a straight-line estimate.
fn walk_est(sim: &SimState<'_>, from: Point, to: Point) -> i64 {
    if dist(from, to) <= 0.1 {
        return 0;
    }
    sim.route_cache.poi_route(from, to).map_or_else(|| walk_ticks(from, to, sim.speed), |r| r.1)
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

/// Earliest burner fuel deadline across `metal` smelters.
fn min_fuel_until(sim: &SimState<'_>, metal: Metal) -> Option<i64> {
    sim.smelters(metal)
        .iter()
        .map(|sm| if sm.has_drill { sm.drill_fuel_until.min(sm.furnace_fuel_until) } else { sm.furnace_fuel_until })
        .min()
}

// ---------------------------------------------------------------------------------------------------------------
// Expansion builds
// ---------------------------------------------------------------------------------------------------------------

fn build_metal(b: Build) -> Option<Metal> {
    match b {
        Build::Iron(_) => Some(Metal::Iron),
        Build::Copper(_) => Some(Metal::Copper),
        _ => None,
    }
}

fn build_role(b: Build) -> Option<(Role, usize)> {
    match b {
        Build::Labs(n) => Some((Role::Lab, n as usize)),
        Build::Red(n) => Some((Role::Red, n as usize)),
        Build::Green(n) => Some((Role::Green, n as usize)),
        Build::Engine(n) => Some((Role::Engine, n as usize)),
        Build::Gear(n) => Some((Role::Gear, n as usize)),
        Build::Cable(n) => Some((Role::Cable, n as usize)),
        _ => None,
    }
}

/// Smelter pairs `l.builds[idx]` places: its count, or every remaining slot when no later build adds that metal.
fn smelter_count(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, idx: usize, metal: Metal, n: u8) -> usize {
    let total = match metal {
        Metal::Iron => cfg.iron.min(l.iron_slots.len()),
        Metal::Copper => cfg.copper.min(l.copper_slots.len()),
    };
    let start = sim.smelters(metal).len();
    let another = l.builds[idx + 1..].iter().any(|&b| build_metal(b) == Some(metal));
    let left = total.saturating_sub(start);
    if another { (n as usize).min(left) } else { left }
}

/// Machine placements `l.builds[idx]` installs (the next uninstalled ones of its role).
fn machine_targets<'l>(sim: &SimState<'_>, l: &'l GotlapLayout, role: Role, n: usize) -> Vec<&'l super::FieldMachine> {
    let installed = if role == Role::Lab { labs(sim) as usize } else { crafters_of(sim, role.name()).count() };
    l.machines.iter().filter(|m| m.role == role).skip(installed).take(n).collect()
}

fn target_cells(targets: &[&super::FieldMachine]) -> Vec<usize> {
    let mut cells: Vec<usize> = targets.iter().map(|m| m.cell).collect();
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// Items `l.builds[idx]` places (with poles for its cells) and the coal it fuels them with.
fn build_items(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, idx: usize) -> (Vec<(&'static str, i64)>, Vec<usize>, i64) {
    let Some(&b) = l.builds.get(idx) else { return (Vec::new(), Vec::new(), 0) };
    match b {
        Build::Iron(n) | Build::Copper(n) => {
            let k = smelter_count(sim, l, cfg, idx, build_metal(b).unwrap(), n) as i64;
            let coal = (BUILD_SMELTER_COAL + sim.initial_furnace_fuel(BUILD_SMELTER_COAL)) * k;
            (vec![("burner-mining-drill", k), ("stone-furnace", k)], Vec::new(), coal)
        }
        Build::Loop => {
            let i = 1 + factory(sim).extra_coal_loops.len();
            let n = l.coal_loops.get(i).map_or(0, |c| c.drills.len() as i64);
            (vec![("burner-mining-drill", n)], Vec::new(), n)
        }
        Build::SteelRow => (vec![("stone-furnace", l.steel_row.furnaces.len() as i64)], Vec::new(), 0),
        _ => {
            let (role, n) = build_role(b).unwrap();
            let targets = machine_targets(sim, l, role, n);
            let cells = target_cells(&targets);
            let item = if role == Role::Lab { "lab" } else { "assembling-machine-1" };
            (vec![(item, targets.len() as i64)], cells, 0)
        }
    }
}

/// The stand where the current build is placed first.
fn build_stand(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress) -> Option<Point> {
    let b = *l.builds.get(st.next_build)?;
    match b {
        Build::Iron(_) | Build::Copper(_) => {
            let metal = build_metal(b).unwrap();
            let slots = if metal == Metal::Iron { &l.iron_slots } else { &l.copper_slots };
            slots.get(sim.smelters(metal).len()).map(|s| s.stand)
        }
        Build::Loop => l.coal_loops.get(1 + factory(sim).extra_coal_loops.len()).map(|c| c.stand),
        Build::SteelRow => Some(l.steel_row.stand),
        _ => {
            let (role, n) = build_role(b).unwrap();
            let targets = machine_targets(sim, l, role, n);
            let cell = *target_cells(&targets).first()?;
            Some(if l.link_poles[cell].iter().any(|p| !super::service::pole_built(sim, p.position)) {
                l.power.stand
            } else {
                l.cells[cell].stand
            })
        }
    }
}

/// Items, poles and coal the current build still lacks in stock (held + queued), and whether it needs nothing more.
fn build_ready(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress) -> bool {
    if st.next_build >= l.builds.len() {
        return false;
    }
    let (items, cells, coal) = build_items(sim, l, cfg, st.next_build);
    let poles = pole_count(sim, l, &cells);
    items.iter().all(|&(item, n)| stock(sim, item) >= n)
        && stock(sim, "small-electric-pole") >= poles
        && sim.inv.get("coal") >= coal
}

// ---------------------------------------------------------------------------------------------------------------
// Crafting demand
// ---------------------------------------------------------------------------------------------------------------

/// Items one run of [`CRAFTS`]`[craft]` makes.
fn craft_targets(p: &Prototypes, craft: usize, runs: i64) -> Vec<(&'static str, i64)> {
    if craft == KIT {
        return vec![("inserter", 2 * runs), ("transport-belt", 2 * runs)];
    }
    let y = p.recipes.get(CRAFTS[craft]).map_or(1, |r| (r.products[0].1 as i64).max(1));
    vec![(CRAFTS[craft], runs * y)]
}

fn recipe_yield(sim: &SimState<'_>, craft: usize) -> i64 {
    if craft == KIT {
        return 1;
    }
    sim.p.recipes.get(CRAFTS[craft]).map_or(1, |r| (r.products[0].1 as i64).max(1))
}

fn craft_unlocked(sim: &mut SimState<'_>, craft: usize) -> bool {
    if craft == KIT {
        return sim.recipe_unlocked_now("inserter") && sim.recipe_unlocked_now("transport-belt");
    }
    sim.recipe_unlocked_now(CRAFTS[craft])
}

/// Whether [`CRAFTS`]`[craft]` is unlocked by `tick` by research recorded or scheduled on `sim`.
fn craft_unlocked_by(sim: &SimState<'_>, craft: usize, tick: i64) -> bool {
    if craft == KIT {
        return unlocked_by(sim, "inserter", tick) && unlocked_by(sim, "transport-belt", tick);
    }
    unlocked_by(sim, CRAFTS[craft], tick)
}

/// Units of each of [`CRAFTS`] wanted in stock now (before netting stock), for the next builds and the factory.
fn wanted(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress) -> [i64; CRAFTS.len()] {
    let mut want = [0i64; CRAFTS.len()];
    let tick = sim.tick;
    // The current build, plus the next one once the current build is stocked (a different kind only, so their
    // placements cannot overlap).
    let mut cells = Vec::new();
    let add_build = |idx: usize, want: &mut [i64; CRAFTS.len()], cells: &mut Vec<usize>| {
        let (items, c, _) = build_items(sim, l, cfg, idx);
        for (item, n) in items {
            if let Some(i) = CRAFTS.iter().position(|&x| x == item) {
                want[i] += n;
            }
        }
        cells.extend(c);
    };
    if st.next_build < l.builds.len() {
        add_build(st.next_build, &mut want, &mut cells);
        let next = st.next_build + 1;
        if build_ready(sim, l, cfg, st)
            && let Some(&b) = l.builds.get(next)
            && std::mem::discriminant(&b) != std::mem::discriminant(&l.builds[st.next_build])
        {
            add_build(next, &mut want, &mut cells);
        }
    }
    cells.sort_unstable();
    cells.dedup();
    want[POLE] = pole_count(sim, l, &cells);

    // Red science: gears for the red assemblers' room, or hand-crafted packs before any red assembler runs.
    let reds: Vec<&Crafter> = crafters_of(sim, Role::Red.name()).map(|(_, c)| c).collect();
    let left = red_left(sim);
    let reserve = gear_reserve(sim, l, st);
    if !reds.is_empty() {
        let room: i64 = reds.iter().map(|c| if c.recipe.is_some() { service_room(c, tick) } else { 10 }).sum();
        want[GEAR] = left.min(room + RED_GEAR_BUFFER).min(red_room(sim) + RED_GEAR_BUFFER);
    } else if let Some(Build::Red(n)) = l.builds.get(st.next_build) {
        want[GEAR] = left.min(10 * *n as i64);
    }
    want[GEAR] += reserve;
    if !reds.iter().any(|c| c.loaded > 0) {
        want[HAND_RED] = (RED_ONLY - red_secured(sim)).max(0).min(left) + stock(sim, RED);
    }

    // Green science kits (pairs), the engine kit, the locomotive's circuits, rails and the locomotive.
    let kits_left = green_left(sim);
    want[KIT] = (kits_left + 1) / 2 + stock(sim, "inserter").min(stock(sim, "transport-belt")) / 2;
    if engine_kit_phase(sim, l, st) {
        want[PIPE] = 2 * ENGINES;
    }
    let railway_soon = research(sim).and_then(|r| r.predict_done("railway")).is_some_and(|t| t <= tick + LOCO_LEAD);
    if kits_left == 0 && railway_soon && stock(sim, "locomotive") == 0 {
        want[CIRCUIT] = LOCO_CIRCUITS;
    }
    if !st.done {
        want[RAIL] = 2;
        want[LOCO] = 1;
    }
    want
}

/// Recipe runs of each of [`CRAFTS`] still to queue.
fn craft_runs_needed(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress) -> [i64; CRAFTS.len()] {
    let want = wanted(sim, l, cfg, st);
    std::array::from_fn(|c| {
        let have = if c == KIT { stock(sim, "inserter").min(stock(sim, "transport-belt")) / 2 } else { stock(sim, CRAFTS[c]) };
        let net = want[c] - have;
        if net <= 0 {
            0
        } else {
            let y = recipe_yield(sim, c);
            (net + y - 1) / y
        }
    })
}

/// Iron and copper plates the current build's unlocked, still-unqueued crafts need: crafts after the build items
/// leave them alone.
fn build_reserve(sim: &SimState<'_>, d: &PostData<'_>, runs: &[i64; CRAFTS.len()]) -> [i64; 2] {
    let soon = sim.tick + RESERVE_LEAD;
    let targets: Vec<(&str, i64)> = (DRILL..=LAB)
        .filter(|&c| runs[c] > 0 && craft_unlocked_by(sim, c, soon))
        .flat_map(|c| craft_targets(sim.p, c, runs[c]))
        .collect();
    if targets.is_empty() {
        return [0, 0];
    }
    let stock = |i: &str| if targets.iter().any(|t| t.0 == i) { 0 } else { sim.inv.get(i) };
    let [iron, copper] = d.bom.expand_raw(&targets, stock, ["iron-plate", "copper-plate"]).map_or([0, 0], |(raw, _)| raw);
    // `expand_raw` reports the shortfall; the reserve is what the crafts take from held plates.
    let gross = d.bom.expand_raw(&targets, |i| if i == "iron-plate" || i == "copper-plate" { 0 } else { stock(i) }, ["iron-plate", "copper-plate"]);
    let [gi, gc] = gross.map_or([0, 0], |(raw, _)| raw);
    [(gi - iron).max(0), (gc - copper).max(0)]
}

/// Held inventory less `reserve` plates, as a stock function.
fn held_less<'s>(sim: &'s SimState<'_>, reserve: [i64; 2]) -> impl Fn(&str) -> i64 + 's {
    move |i: &str| match i {
        "iron-plate" => (sim.inv.get(i) - reserve[0]).max(0),
        "copper-plate" => (sim.inv.get(i) - reserve[1]).max(0),
        _ => sim.inv.get(i),
    }
}

/// Raw `raw_item` short of crafting `runs` runs of `craft` from held inventory less `reserve` plates.
fn raw_deficit(sim: &SimState<'_>, d: &PostData<'_>, craft: usize, runs: i64, raw_item: &str, reserve: [i64; 2]) -> i64 {
    let targets = craft_targets(sim.p, craft, runs);
    let held = held_less(sim, reserve);
    let stock = |i: &str| if targets.iter().any(|t| t.0 == i) { 0 } else { held(i) };
    d.bom.expand_raw(&targets, stock, [raw_item]).map_or(0, |(raw, _)| raw[0])
}

/// Most runs (<= `max`) of `craft` held inventory less `reserve` plates covers.
fn max_affordable(sim: &SimState<'_>, d: &PostData<'_>, craft: usize, max: i64, reserve: [i64; 2]) -> i64 {
    let held = held_less(sim, reserve);
    let ok = |k: i64| {
        let targets = craft_targets(sim.p, craft, k);
        let stock = |i: &str| if targets.iter().any(|t| t.0 == i) { 0 } else { held(i) };
        d.bom.expand_raw(&targets, stock, []).is_ok_and(|(_, any)| !any)
    };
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

/// Whether `next` may follow `last` among crafts queued at one decision point.
fn follows_canonically(last: usize, next: usize) -> bool {
    next >= last
}

// ---------------------------------------------------------------------------------------------------------------
// Assemblers, labs and steel
// ---------------------------------------------------------------------------------------------------------------

/// Ingredients to load into assembler `i` of `role`, spreading held ingredients over `remaining` assemblers.
fn assembler_load(sim: &SimState<'_>, i: usize, role: Role, remaining: i64, reserve: LoadReserve) -> i64 {
    let c = &factory(sim).crafters[i];
    if c.recipe.is_none() {
        return 0;
    }
    let inv = |name| sim.inv.get(name);
    let remaining = remaining.max(1);
    let distribute = |n: i64| (n.max(0) + remaining - 1) / remaining;
    let amount = match role {
        Role::Red => distribute((inv("copper-plate") - reserve.plates[1]).min(inv("iron-gear-wheel") - reserve.gears)).min(red_room(sim)),
        Role::Green => distribute(inv("inserter").min(inv("transport-belt"))),
        Role::Engine if c.loaded == 0 && inv("steel-plate") >= ENGINES && inv("iron-gear-wheel") >= ENGINES && inv("pipe") >= 2 * ENGINES => {
            ENGINES
        }
        Role::Gear => distribute((inv("iron-plate") - 60 - reserve.plates[0]) / 2),
        Role::Cable => distribute(inv("copper-plate") - 30 - reserve.plates[1]),
        _ => 0,
    };
    let affordable = (sim.power_margin_kj() * 60. / (77.5 * c.craft_ticks as f64)).floor() as i64;
    let amount = amount.min(service_room(c, sim.tick)).min(affordable);
    if role == Role::Engine && amount < ENGINES { 0 } else { amount.max(0) }
}

/// Assemblers per role (red, green, engine, gear, cable) that can still take a load.
fn load_slots(sim: &SimState<'_>) -> [i64; 5] {
    let tick = sim.tick;
    let mut out = [0; 5];
    for c in &factory(sim).crafters {
        if let Some(role) = role_of(c.role)
            && (c.recipe.is_none() || service_room(c, tick) > 0)
        {
            out[role_index(role)] += 1;
        }
    }
    out
}

fn role_index(role: Role) -> usize {
    match role {
        Role::Red => 0,
        Role::Green => 1,
        Role::Engine => 2,
        Role::Gear => 3,
        Role::Cable => 4,
        Role::Lab => unreachable!(),
    }
}

/// Whether assembler `i` has finished everything loaded into it (a take-all collects it all).
fn output_full(c: &Crafter<'_>, tick: i64) -> bool {
    let full = c.loaded * c.product.1 - c.credited;
    full > 0 && c.credit(tick) >= full
}

/// Work assembler `i` offers a visit now: (take, set recipe, load).
fn assembler_work(sim: &SimState<'_>, i: usize, remaining: &[i64; 5], reserve: LoadReserve) -> (bool, bool, i64) {
    let c = &factory(sim).crafters[i];
    let Some(role) = role_of(c.role) else { return (false, false, 0) };
    let set = c.recipe.is_none() && unlocked_by(sim, recipe(role), sim.tick);
    let load = assembler_load(sim, i, role, remaining[role_index(role)], reserve);
    let take = output_full(c, sim.tick) || (load > 0 && role != Role::Engine && c.credit(sim.tick) > 0);
    (take, set, load)
}

/// Assemblers in cell `cell`, by crafter index.
fn cell_assemblers(sim: &SimState<'_>, l: &GotlapLayout, cell: usize) -> Vec<(usize, Role)> {
    l.machines
        .iter()
        .filter(|m| m.cell == cell && m.role != Role::Lab)
        .filter_map(|m| factory(sim).crafters.iter().position(|c| c.pos == m.placement.position).map(|i| (i, m.role)))
        .collect()
}

/// Labs in cell `cell`, by research-model index.
fn cell_labs(sim: &SimState<'_>, l: &GotlapLayout, cell: usize) -> Vec<usize> {
    let Some(r) = research(sim) else { return Vec::new() };
    l.machines
        .iter()
        .filter(|m| m.cell == cell && m.role == Role::Lab)
        .filter_map(|m| r.labs.iter().position(|&p| p == m.placement.position))
        .collect()
}

/// Red and green packs lab `i` takes now, spreading held packs evenly over every lab (red only until the red-only
/// technologies are funded).
fn lab_load(sim: &SimState<'_>, i: usize) -> [i64; 2] {
    let Some(model) = research(sim) else { return [0, 0] };
    if model.techs.is_empty() || i >= model.labs.len() {
        return [0, 0];
    }
    let mixed = model.head >= 4 || model.delivered[0] >= RED_ONLY;
    let packs: Vec<[i64; 2]> = model.stock.iter().map(|s| s.map(|x| (x + LAB_DUR - 1) / LAB_DUR)).collect();
    if !mixed {
        let n = packs.len() as i64;
        let held = sim.inv.get(RED).min((RED_ONLY - model.delivered[0]).max(0));
        let stock = packs.iter().map(|s| s[0]).sum::<i64>();
        let target = ((held + stock + n - 1) / n).min(LAB_PACK_LIMIT);
        return [(target - packs[i][0]).clamp(0, held), 0];
    }
    // Mixed techs consume a red and a green pack in the same lab, so each pack goes one at a time to the lab where
    // it is scarcest against the other pack (then where it is scarcest outright), never stranding a lab's surplus.
    let mut level = packs.clone();
    let mut loads = vec![[0i64; 2]; packs.len()];
    for k in [1, 0] {
        let item = if k == 0 { RED } else { GREEN };
        for _ in 0..sim.inv.get(item) {
            let Some(j) = (0..level.len()).filter(|&j| level[j][k] < LAB_PACK_LIMIT).min_by_key(|&j| (level[j][k] - level[j][1 - k], level[j][k], j))
            else {
                break;
            };
            level[j][k] += 1;
            loads[j][k] += 1;
        }
    }
    loads[i]
}

/// Earliest tick a lab with packs for the current technology runs dry.
fn lab_dry_tick(sim: &SimState<'_>) -> Option<i64> {
    let r = research(sim)?;
    let tech = r.techs.get(r.head)?;
    r.stock
        .iter()
        .filter_map(|s| {
            let rem = if tech.green { s[0].min(s[1]) } else { s[0] };
            (rem > 0).then(|| r.last_tick + (rem + tech.rate - 1) / tech.rate)
        })
        .min()
}

/// Steel worth smelting by now: iron goes to green science kits until the engines are near, and the locomotive's
/// steel waits for the last kit.
fn steel_wanted(sim: &SimState<'_>) -> i64 {
    if green_left(sim) == 0 {
        STEEL_TOTAL
    } else if unlocked_by(sim, "engine-unit", sim.tick + ENGINE_LEAD) {
        ENGINES
    } else {
        0
    }
}

/// Steel furnace loads now: (crafter, crafts, coal) from held iron and coal.
fn steel_loads(sim: &SimState<'_>) -> Vec<(usize, i64, i64)> {
    let tick = sim.tick;
    let row: Vec<(usize, &Crafter)> = steel_crafters(sim).collect();
    let n = row.len();
    let mut iron = sim.inv.get("iron-plate");
    let mut coal = sim.inv.get("coal");
    let mut room = steel_wanted(sim) - steel_loaded(sim);
    let mut out = Vec::new();
    for (k, &(i, c)) in row.iter().enumerate() {
        let want = (steel_target(n, k) - c.loaded).min(c.max_load(tick)).min(iron / 5).min(room);
        if want <= 0 {
            continue;
        }
        let end = c.run_end.max(tick + 10) + want * c.craft_ticks + 30;
        let fuel_until = c.fuel_until.unwrap_or(0).max(tick);
        let fuel = if end > fuel_until { (end - fuel_until + STEEL_FUEL_TICKS - 1) / STEEL_FUEL_TICKS } else { 0 };
        if fuel > coal {
            continue;
        }
        iron -= 5 * want;
        coal -= fuel;
        room -= want;
        out.push((i, want, fuel));
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------------------------

/// Upcoming actionable events: loss/deadline sim events, plate thresholds for the next craft, craft leads, the craft
/// queue's room, crafter completions, labs running dry, research unlocks and coal batches.
fn events(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress, d: Option<&PostData<'_>>) -> Vec<(i64, PostWaitTarget)> {
    let tick = sim.tick;
    let mut out: Vec<(i64, PostWaitTarget)> = sim
        .next_events_except_plates()
        .into_iter()
        .filter(|e| !matches!(e.kind, SimEventKind::CraftDone | SimEventKind::CoalReady { .. }))
        .map(|e| (e.tick, PostWaitTarget::Event(e.kind)))
        .collect();
    if let Some(d) = d {
        let runs = craft_runs_needed(sim, l, cfg, st);
        let reserve = build_reserve(sim, d, &runs);
        let queue = (sim.craft_end - tick).max(0);
        for metal in [Metal::Iron, Metal::Copper] {
            let stored = stored_total(sim, metal);
            let mut targets = BTreeSet::new();
            for (c, &r) in runs.iter().enumerate() {
                if r <= 0 || !craft_unlocked_by(sim, c, tick + PLATE_EVENT_HORIZON) {
                    continue;
                }
                let fit = ((CRAFT_HORIZON - queue).max(0) / d.unit_ticks[c]).clamp(1, r);
                // Bulk crafts wait for a queue's worth of plates, not for each single plate.
                let first = if c > LAB { fit.min(BULK_MIN) } else { 1 };
                for k in BTreeSet::from([first, fit]) {
                    let deficit = raw_deficit(sim, d, c, k, metal.plate(), if c > LAB { reserve } else { [0, 0] });
                    if deficit > 0 {
                        targets.insert(stored + deficit);
                    }
                }
            }
            for target in targets {
                if let Some(t) = plates_tick(sim, metal, target) {
                    out.push((t, PostWaitTarget::Plates { metal, stored: target }));
                }
            }
        }
    }
    for c in 0..CRAFTS.len() {
        if let Some(t) = craft_lead_tick(sim, l, st, c) {
            out.push((t, PostWaitTarget::CraftLead { craft: c as u8 }));
        }
    }
    if sim.craft_end - CRAFT_HORIZON > tick && d.is_some_and(|d| craft_waiting(sim, l, cfg, st, d)) {
        out.push((sim.craft_end - CRAFT_HORIZON, PostWaitTarget::QueueRoom));
    }
    for (i, c) in factory(sim).crafters.iter().enumerate() {
        let t = c.run_end + TAKE_MARGIN;
        if c.loaded * c.product.1 > c.credited && t > tick {
            out.push((t, PostWaitTarget::Output { idx: i as u16 }));
        }
    }
    if let Some(t) = lab_dry_tick(sim).map(|t| t - LAB_LEAD).filter(|&t| t > tick) {
        out.push((t, PostWaitTarget::LabDry));
    }
    for (k, recipe) in UNLOCKS.iter().enumerate() {
        if let Some(t) = sim.unlock_tick(recipe).filter(|&t| t > tick) {
            out.push((t, PostWaitTarget::Unlock { recipe: k as u8 }));
        }
    }
    for idx in (0..sim.coal_loops_built()).filter(|_| sim.inv.get("coal") < COAL_HOLD_CAP) {
        if let Some(t) = coal_batch_tick(sim, idx) {
            out.push((t, PostWaitTarget::Coal { idx: idx as u8 }));
        }
    }
    out
}

/// Whether some wanted, unlocked craft is affordable now (and only waits for room in the queue).
fn craft_waiting(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress, d: &PostData<'_>) -> bool {
    let runs = craft_runs_needed(sim, l, cfg, st);
    let reserve = build_reserve(sim, d, &runs);
    (0..CRAFTS.len()).any(|c| {
        runs[c] > 0 && craft_unlocked_by(sim, c, sim.tick) && max_affordable(sim, d, c, 1, if c > LAB { reserve } else { [0, 0] }) > 0
    })
}

/// First tick coal loop `idx` holds [`COAL_BATCH`] coal, if still ahead.
fn coal_batch_tick(sim: &SimState<'_>, idx: usize) -> Option<i64> {
    let (mut lo, mut hi) = (sim.tick, sim.tick + 300 * (COAL_BATCH + 1));
    if sim.coal_loop_stock_at(idx, lo) >= COAL_BATCH || sim.coal_loop_stock_at(idx, hi) < COAL_BATCH {
        return None;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if sim.coal_loop_stock_at(idx, mid) >= COAL_BATCH { hi = mid } else { lo = mid }
    }
    Some(hi)
}

/// The stand where queued `craft` items are used next.
fn stand_for(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress, craft: usize) -> Option<Point> {
    match craft {
        DRILL | FURNACE | POLE | AM | LAB => build_stand(sim, l, st),
        RAIL | LOCO => Some(l.rail.stand),
        _ => None,
    }
}

/// Earliest future tick at which a walk to the stand using queued `craft` items arrives just as they land.
fn craft_lead_tick(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress, craft: usize) -> Option<i64> {
    let stand = stand_for(sim, l, st, craft)?;
    let walk = walk_est(sim, sim.pos, stand);
    sim.pending
        .iter()
        .filter(|e| e.1 == CRAFTS[craft])
        .map(|e| e.0 - walk - ARRIVAL_MARGIN - SEARCH_READY_SLACK)
        .filter(|&t| t > sim.tick)
        .max()
}

/// The tick `target` happens on the current sim, if still ahead.
fn target_tick(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress, target: PostWaitTarget) -> Option<i64> {
    let tick = sim.tick;
    let t = match target {
        PostWaitTarget::Event(kind) => sim.next_events_except_plates().into_iter().filter(|e| e.kind == kind).map(|e| e.tick).min(),
        PostWaitTarget::Plates { metal, stored } => plates_tick(sim, metal, stored),
        PostWaitTarget::CraftLead { craft } => craft_lead_tick(sim, l, st, craft as usize),
        PostWaitTarget::QueueRoom => Some(sim.craft_end - CRAFT_HORIZON),
        PostWaitTarget::Output { idx } => factory(sim).crafters.get(idx as usize).map(|c| c.run_end + TAKE_MARGIN),
        PostWaitTarget::LabDry => lab_dry_tick(sim).map(|t| t - LAB_LEAD),
        PostWaitTarget::Unlock { recipe } => UNLOCKS.get(recipe as usize).and_then(|r| sim.unlock_tick(r)),
        PostWaitTarget::Coal { idx } => coal_batch_tick(sim, idx as usize),
    };
    t.filter(|&t| t > tick)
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

/// Bookkeeping the post-power heuristic reads: steel, engine and locomotive-kit stages.
fn update_stages(sim: &SimState<'_>, next: &mut Progress) {
    let loaded = steel_loaded(sim);
    if loaded > 0 && next.steel == 0 {
        next.steel = 1;
    }
    if steel_credited(sim) >= STEEL_TOTAL || (loaded >= STEEL_TOTAL && steel_crafters(sim).all(|(_, c)| c.loaded == 0 || c.credited >= c.loaded)) {
        next.steel = 2;
    }
    if let Some((_, c)) = engine_crafter(sim) {
        if c.loaded > 0 {
            next.engines = next.engines.max(2);
        }
        if c.credited >= ENGINES {
            next.engines = 3;
        }
    }
    if next.engines == 0 && stock(sim, "pipe") >= 2 * ENGINES {
        next.engines = 1;
    }
    if stock(sim, "electronic-circuit") >= LOCO_CIRCUITS && green_left(sim) == 0 {
        next.loco_kit = true;
    }
}

/// Execute one Split-2 micro action on `sim` (the body of [`super::Task::PostMicro`]).
pub(super) fn execute<'a>(
    sim: &mut SimState<'a>,
    st: &Progress,
    action: GotlapPostAction,
    l: &'a GotlapLayout,
    cfg: &GotlapConfig,
    data: Option<&PostData<'_>>,
) -> SimResult<Progress> {
    use GotlapPostAction as A;
    if !st.power || st.done {
        sim_bail!("Split 2 runs from the post-power handoff until the locomotive is placed");
    }
    sim.sync_crafts();
    let mut next = st.clone();
    let p = &st.post;
    if !matches!(action, A::Craft { .. }) {
        next.post.craft_run = 0;
        next.post.last_craft = 0;
    }
    match action {
        A::Craft { craft, count } => {
            let c = craft as usize;
            if c >= CRAFTS.len() || count <= 0 {
                sim_bail!("bad craft {craft} x{count}");
            }
            if p.craft_run > 0 && !follows_canonically(p.last_craft as usize, c) {
                sim_bail!("crafts at one decision point follow canonical order");
            }
            let exact = data.is_none();
            if c == KIT {
                craft_aligned(sim, "inserter", 2 * count, &note!(sim, "Craft {} inserters for green science", 2 * count), exact)?;
                craft_aligned(sim, "transport-belt", count, &note!(sim, "Craft {} belts for green science", 2 * count), exact)?;
                next.kits_queued += 2 * count;
            } else {
                let item = CRAFTS[c];
                craft_aligned(sim, item, count, &note!(sim, "Craft {count} {item}"), exact)?;
                match c {
                    GEAR => next.red_gears_queued += count,
                    HAND_RED => next.red_hand += count,
                    _ => {}
                }
            }
            next.post.craft_run = p.craft_run.saturating_add(1);
            next.post.last_craft = craft;
        }
        A::ServiceSmelters { metal, refuel } => {
            let low = if refuel > 0 { REFUEL_TOPUP_TICKS } else { LOW_FUEL_TICKS };
            let (plates, fuelled) = sim.service_smelters_within(metal, refuel, 0, low, SMELTER_MIN_TAKE)?;
            // Search prunes visits with nothing to do; an exact replay, whose timing differs slightly, just moves on.
            if plates == 0 && fuelled == 0 && searching(sim) {
                sim_bail!("nothing to service at the {} smelters", metal_label(metal));
            }
        }
        A::HarvestCoalLoop { idx } => {
            if sim.harvest_coal_loop_now(idx)? == 0 && searching(sim) {
                sim_bail!("no coal ready in coal loop {idx}");
            }
        }
        A::HarvestStoneDrills { refuel } => {
            let coal = sim.inv.get("coal");
            if sim.harvest_stone_drills_now(refuel)? == 0 && sim.inv.get("coal") == coal && searching(sim) {
                sim_bail!("nothing to do at the stone drills");
            }
        }
        A::RefuelPower { coal } => {
            // An exact replay may hold a little less coal than search did; the boiler's lead absorbs the difference.
            let coal = if data.is_none() { coal.min(sim.inv.get("coal")) } else { coal };
            if coal <= 0 || sim.inv.get("coal") < coal {
                sim_bail!("need {coal} held coal to refuel steam power");
            }
            sim.walk_to(l.power.stand, "Walk to boiler fuel chest")?;
            sim.refuel_power(coal, "Refuel steam power")?;
        }
        A::PlaceNextBuild => place_next_build(sim, &mut next, l, cfg)?,
        A::ServiceCrafters => {
            let owned;
            let d = match data {
                Some(d) => d,
                None => {
                    owned = PostData::new(sim.p);
                    &owned
                }
            };
            if service_crafters(sim, st, l, cfg, d)? == 0 && searching(sim) {
                sim_bail!("no assembler work");
            }
        }
        A::LoadLabs => {
            if load_labs(sim, l)? == 0 && searching(sim) {
                sim_bail!("no lab takes held packs");
            }
        }
        A::FuelAndLoadSteel => {
            if steel_crafters(sim).next().is_none() {
                sim_bail!("no steel furnaces");
            }
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            sim.sync_crafts();
            if !unlocked_by(sim, "steel-plate", sim.tick) {
                sim_bail!("steel-plate still locked on arrival");
            }
            let loads = steel_loads(sim);
            if loads.is_empty() && searching(sim) {
                sim_bail!("no steel load");
            }
            for (i, n, coal) in loads {
                sim.fuel_crafter(i, coal, "Fuel steel furnace")?;
                sim.load_crafter(i, n, "Smelt steel")?;
            }
        }
        A::CollectSteel => {
            if steel_crafters(sim).next().is_none() {
                sim_bail!("no steel furnaces");
            }
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            let mut gained = 0;
            let row: Vec<usize> = steel_crafters(sim).map(|(i, _)| i).collect();
            for i in row {
                let c = &factory(sim).crafters[i];
                if output_full(c, sim.reach_tick(c.pos)) {
                    gained += sim.take_crafter(i, "Take finished steel")?;
                }
            }
            if gained == 0 && searching(sim) {
                sim_bail!("no finished steel");
            }
        }
        A::FinishLocomotive => {
            sim.walk_to(l.rail.stand, "Walk to locomotive site")?;
            ready_by_reach(sim, &[("rail", 2), ("locomotive", 1)], l.rail.rails[0].position)?;
            sim.arrive();
            for rail in &l.rail.rails {
                sim.build(rail, "Place straight rail")?;
            }
            sim.build(&l.rail.loco, "Place locomotive")?;
            sim.pause("GOTLAP complete");
            next.done = true;
        }
        A::WaitNextEvent(wait) => {
            let mut t = target_tick(sim, l, st, wait);
            let deadline = matches!(wait, PostWaitTarget::Event(kind) if kind.is_loss()) || wait == PostWaitTarget::LabDry;
            if deadline && !searching(sim) {
                // Search only waits for the earliest event. A loss deadline that exact timing has already dealt with
                // (say, a burner refuelled one visit earlier) moves far out; stop at whatever now comes first instead.
                let first = events(sim, l, cfg, st, data).into_iter().map(|e| e.0).filter(|&e| e > sim.tick).min();
                t = t.into_iter().chain(first).min();
            }
            if let Some(t) = t {
                sim.wait_until(t, &note!(sim, "Wait for {wait:?}"));
            } else if searching(sim) {
                sim_bail!("{wait:?} is no longer ahead");
            }
        }
    }
    update_stages(sim, &mut next);
    Ok(next)
}

fn place_next_build<'a>(sim: &mut SimState<'a>, next: &mut Progress, l: &'a GotlapLayout, cfg: &GotlapConfig) -> SimResult<()> {
    let Some(&b) = l.builds.get(next.next_build) else { sim_bail!("every expansion is built") };
    let (items, cells, coal) = build_items(sim, l, cfg, next.next_build);
    if sim.inv.get("coal") < coal {
        sim_bail!("need {coal} coal to fuel the expansion");
    }
    match b {
        Build::Iron(n) | Build::Copper(n) => {
            let metal = build_metal(b).unwrap();
            let slots = if metal == Metal::Iron { &l.iron_slots } else { &l.copper_slots };
            let start = sim.smelters(metal).len();
            let k = smelter_count(sim, l, cfg, next.next_build, metal, n);
            for idx in start..start + k {
                let slot = &slots[idx];
                if idx == start {
                    sim.ensure_stand(slot.stand, slot.drill, &note!(sim, "Walk to {} slot {}", metal_label(metal), idx + 1))?;
                    ready_by_reach(sim, &items, slot.drill)?;
                }
                sim.place_smelter(slot, metal, BUILD_SMELTER_COAL, &note!(sim, "{} {}", metal_label(metal), idx + 1), "coal")?;
            }
        }
        Build::Loop => {
            let i = 1 + factory(sim).extra_coal_loops.len();
            let Some(coal_loop) = l.coal_loops.get(i) else { sim_bail!("no coal loop {i} in the layout") };
            sim.walk_to(coal_loop.stand, "Walk to coal loop")?;
            ready_by_reach(sim, &items, coal_loop.drills[0].position)?;
            for (k, d) in coal_loop.drills.iter().enumerate() {
                sim.build(d, &note!(sim, "Place coal loop {} drill {}", i + 1, k + 1))?;
                sim.put(d.position, "coal", 1, "fuel", &note!(sim, "Seed coal loop {} drill {}", i + 1, k + 1))?;
            }
            let state = CoalLoopState { coal_loop, start_tick: sim.tick, taken: vec![0; coal_loop.drills.len()] };
            sim.factory.as_mut().unwrap().extra_coal_loops.push(state);
        }
        Build::SteelRow => {
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            ready_by_reach(sim, &items, l.steel_row.furnaces[0].position)?;
            for f in &l.steel_row.furnaces {
                sim.place_crafter(f, "steel", false)?;
            }
        }
        _ => {
            let (role, n) = build_role(b).unwrap();
            let targets = machine_targets(sim, l, role, n);
            if targets.len() != n {
                sim_bail!("missing {role:?} placements");
            }
            let mut needs = items.clone();
            needs.push(("small-electric-pole", pole_count(sim, l, &cells)));
            let mut checked = false;
            for cell in cells {
                let mut check = |sim: &SimState<'_>, pos: Point| {
                    if std::mem::replace(&mut checked, true) { Ok(()) } else { ready_by_reach(sim, &needs, pos) }
                };
                wire_cell_checked(sim, l, cell, &mut check)?;
                for m in targets.iter().filter(|m| m.cell == cell) {
                    if !std::mem::replace(&mut checked, true) {
                        ready_by_reach(sim, &needs, m.placement.position)?;
                    }
                    if role == Role::Lab {
                        sim.place_lab(&m.placement, "Place lab")?;
                    } else {
                        let idx = sim.place_crafter(&m.placement, role.name(), true)?;
                        if unlocked_by(sim, recipe(role), sim.tick) {
                            sim.set_crafter_recipe(idx, recipe(role), "Set assembler recipe")?;
                        }
                    }
                }
            }
        }
    }
    next.next_build += 1;
    Ok(())
}

/// Cells with assembler work, and that work's size, given held items.
fn cell_work(sim: &SimState<'_>, l: &GotlapLayout, cell: usize, remaining: &[i64; 5], reserve: LoadReserve) -> i64 {
    cell_assemblers(sim, l, cell)
        .into_iter()
        .map(|(i, _)| {
            let (take, set, load) = assembler_work(sim, i, remaining, reserve);
            i64::from(take) + i64::from(set) + load
        })
        .sum()
}

/// Visit assembler cells nearest-first while any has work; also load labs in the cells visited. Returns work done.
fn service_crafters(sim: &mut SimState<'_>, st: &Progress, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>) -> SimResult<i64> {
    let reserve = load_reserve(sim, l, cfg, st, d);
    let mut remaining = load_slots(sim);
    let mut visited = vec![false; l.cells.len()];
    let mut work = 0;
    loop {
        sim.sync_crafts();
        let pos = sim.pos;
        let Some(cell) = (0..l.cells.len())
            .filter(|&c| !visited[c] && cell_work(sim, l, c, &remaining, reserve) > 0)
            .min_by_key(|&c| (walk_est(sim, pos, l.cells[c].stand), c))
        else {
            break;
        };
        visited[cell] = true;
        sim.walk_to(l.cells[cell].stand, "Service machine cell")?;
        sim.sync_crafts();
        for (i, role) in cell_assemblers(sim, l, cell) {
            let j = role_index(role);
            let had_room = {
                let c = &factory(sim).crafters[i];
                c.recipe.is_none() || service_room(c, sim.tick) > 0
            };
            let (take, set, _) = assembler_work(sim, i, &remaining, reserve);
            let c = &factory(sim).crafters[i];
            let full = output_full(c, sim.reach_tick(c.pos));
            if take || full {
                work += sim.take_crafter(i, "Take assembler output")?;
            }
            if set {
                sim.set_crafter_recipe(i, recipe(role), "Set unlocked assembler recipe")?;
                work += 1;
            }
            let load = assembler_load(sim, i, role, remaining[j], reserve);
            if load > 0 && sim.load_crafter(i, load, "Load assembler ingredients").is_ok() {
                work += load;
            }
            if had_room {
                remaining[j] = (remaining[j] - 1).max(0);
            }
        }
        work += load_cell_labs(sim, l, cell)?;
    }
    Ok(work)
}

/// Load held packs into the labs of `cell` (the character stands there). Returns packs loaded.
fn load_cell_labs(sim: &mut SimState<'_>, l: &GotlapLayout, cell: usize) -> SimResult<i64> {
    let mut loaded = 0;
    for i in cell_labs(sim, l, cell) {
        let [red, green] = lab_load(sim, i);
        if red + green > 0 && sim.load_lab(i, red, green, "Load research packs").is_ok() {
            loaded += red + green;
        }
    }
    Ok(loaded)
}

/// Labs the held packs would go to, and the packs they take.
fn lab_trip(sim: &SimState<'_>) -> (i64, bool) {
    let n = labs(sim) as usize;
    let loads: Vec<[i64; 2]> = (0..n).map(|i| lab_load(sim, i)).collect();
    let total = loads.iter().map(|l| l[0] + l[1]).sum();
    let urgent = lab_dry_tick(sim).is_none_or(|t| t - LAB_LEAD <= sim.tick) && total > 0;
    (total, urgent)
}

/// Visit lab cells nearest-first while any lab takes held packs. Returns packs loaded.
fn load_labs(sim: &mut SimState<'_>, l: &GotlapLayout) -> SimResult<i64> {
    let mut visited = vec![false; l.cells.len()];
    let mut loaded = 0;
    loop {
        sim.sync_crafts();
        let pos = sim.pos;
        let Some(cell) = (0..l.cells.len())
            .filter(|&c| !visited[c] && cell_labs(sim, l, c).into_iter().any(|i| lab_load(sim, i) != [0, 0]))
            .min_by_key(|&c| (walk_est(sim, pos, l.cells[c].stand), c))
        else {
            break;
        };
        visited[cell] = true;
        sim.walk_to(l.cells[cell].stand, "Service research labs")?;
        sim.sync_crafts();
        loaded += load_cell_labs(sim, l, cell)?;
    }
    Ok(loaded)
}

// ---------------------------------------------------------------------------------------------------------------
// Legal actions
// ---------------------------------------------------------------------------------------------------------------

fn legal(sim: &mut SimState<'_>, st: &Progress, l: &GotlapLayout, d: &PostData<'_>, cfg: &GotlapConfig) -> Vec<GotlapPostAction> {
    use GotlapPostAction as A;
    if st.done || !st.power {
        return Vec::new();
    }
    sim.sync_crafts();
    let p = &st.post;
    let tick = sim.tick;
    let coal = sim.inv.get("coal");
    let mut out = Vec::new();

    // Crafts first (canonical craft-before-act), horizon-bounded and deduplicated.
    let queue = (sim.craft_end - tick).max(0);
    if p.craft_run < MAX_CRAFT_RUN && queue <= CRAFT_HORIZON {
        let runs = craft_runs_needed(sim, l, cfg, st);
        let reserve = build_reserve(sim, d, &runs);
        for c in 0..CRAFTS.len() {
            if p.craft_run > 0 && !follows_canonically(p.last_craft as usize, c) {
                continue;
            }
            if runs[c] <= 0 || !craft_unlocked(sim, c) {
                continue;
            }
            let reserve = if c > LAB { reserve } else { [0, 0] };
            let fit = ((CRAFT_HORIZON - queue) / d.unit_ticks[c]).max(1);
            let afford_fit = max_affordable(sim, d, c, runs[c].min(fit), reserve);
            if afford_fit == 0 {
                continue;
            }
            let afford_all = if runs[c] > fit { max_affordable(sim, d, c, runs[c].min(2 * fit), reserve) } else { afford_fit };
            for count in BTreeSet::from([afford_fit, afford_all]) {
                out.push(A::Craft { craft: c as u8, count });
            }
        }
    }

    // Smelters: plate runs and refuelling runs.
    for metal in [Metal::Iron, Metal::Copper] {
        let n = sim.smelters(metal).len() as i64;
        if n == 0 {
            continue;
        }
        if stored_total(sim, metal) >= PLATE_RUN.max(2 * n) && sim.inv.get(metal.plate()) < PLATE_HOLD_CAP {
            out.push(A::ServiceSmelters { metal, refuel: 0 });
        }
        if coal >= SMELTER_REFUEL && min_fuel_until(sim, metal).is_some_and(|t| t - tick < REFUEL_WINDOW) {
            out.push(A::ServiceSmelters { metal, refuel: SMELTER_REFUEL });
        }
    }

    // Coal loops and stone drills.
    for idx in 0..sim.coal_loops_built() {
        if sim.coal_loop_stock(idx) >= COAL_BATCH && coal < COAL_HOLD_CAP {
            out.push(A::HarvestCoalLoop { idx });
        }
    }
    if !sim.stone_drills.is_empty() && stone_short(sim, l, cfg, st) {
        let avail: i64 = sim.stone_drills.iter().map(|sd| sd.available(tick)).sum();
        let low = sim.stone_drills.iter().any(|sd| sd.fuel_until - tick < 2000);
        if low && coal >= 4 {
            out.push(A::HarvestStoneDrills { refuel: 4 });
        } else if avail >= 5 {
            out.push(A::HarvestStoneDrills { refuel: 0 });
        }
    }

    // Steam power.
    if let Some(power) = factory(sim).power.as_ref() {
        let goal = top_up_goal(sim, 5400);
        let room = 1500 - power.chest_put;
        if goal > 0 && room > 0 && coal >= 20 {
            for amount in BTreeSet::from([goal.max(50).min(coal).min(room), coal.min(300).min(room)]) {
                out.push(A::RefuelPower { coal: amount });
            }
        }
    }

    // The next expansion.
    if build_ready(sim, l, cfg, st) {
        out.push(A::PlaceNextBuild);
    }

    // Assemblers, labs and steel.
    let reserve = load_reserve(sim, l, cfg, st, d);
    let remaining = load_slots(sim);
    let mut crafter_work = 0;
    let mut urgent = false;
    for (i, c) in factory(sim).crafters.iter().enumerate() {
        if role_of(c.role).is_none() {
            continue;
        }
        let (take, set, load) = assembler_work(sim, i, &remaining, reserve);
        crafter_work += 5 * i64::from(take) + 5 * i64::from(set) + load;
        urgent |= load > 0 && c.run_end <= tick + 600;
    }
    if crafter_work >= 5 || urgent {
        out.push(A::ServiceCrafters);
    }
    let (packs, dry) = lab_trip(sim);
    if packs >= LAB_TRIP_PACKS || dry {
        out.push(A::LoadLabs);
    }
    if steel_crafters(sim).next().is_some() && steel_loaded(sim) < steel_wanted(sim) {
        let walk = walk_est(sim, sim.pos, l.steel_row.stand);
        if unlocked_by(sim, "steel-plate", tick + walk) && !steel_loads(sim).is_empty() {
            out.push(A::FuelAndLoadSteel);
        }
    }
    if steel_crafters(sim).any(|(_, c)| output_full(c, tick)) {
        out.push(A::CollectSteel);
    }
    if stock(sim, "rail") >= 2 && stock(sim, "locomotive") >= 1 {
        out.push(A::FinishLocomotive);
    }

    // Explicit wait for the earliest actionable event.
    if let Some(&(at, target)) = events(sim, l, cfg, st, Some(d)).iter().filter(|e| e.0 > tick).min_by_key(|e| e.0) {
        // Never idle past a smelter running dry while it can be refuelled.
        let starves = [Metal::Iron, Metal::Copper].into_iter().any(|metal| {
            min_fuel_until(sim, metal).is_some_and(|t| t <= at) && out.contains(&A::ServiceSmelters { metal, refuel: SMELTER_REFUEL })
        });
        if !starves {
            out.push(A::WaitNextEvent(target));
        }
    }
    out
}

/// Whether held stone falls short of the remaining expansions and the rails.
fn stone_short(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress) -> bool {
    let furnaces: i64 = (st.next_build..l.builds.len())
        .map(|idx| build_items(sim, l, cfg, idx).0.iter().filter(|e| e.0 == "stone-furnace").map(|e| e.1).sum::<i64>())
        .sum::<i64>();
    let drills: i64 = (st.next_build..l.builds.len())
        .map(|idx| build_items(sim, l, cfg, idx).0.iter().filter(|e| e.0 == "burner-mining-drill").map(|e| e.1).sum::<i64>())
        .sum::<i64>();
    let need = 5 * (furnaces - stock(sim, "stone-furnace")).max(0) + 5 * (drills - stock(sim, "burner-mining-drill")).max(0) + 1;
    sim.inv.get("stone") < need
}

// ---------------------------------------------------------------------------------------------------------------
// Heuristic
// ---------------------------------------------------------------------------------------------------------------

/// Ticks per red / green pack and per engine in an assembling machine 1 (with the conservative crafter slowdown).
const RED_PACK_TICKS: i64 = 607;
const GREEN_PACK_TICKS: i64 = 728;
const ENGINE_TICKS: i64 = 1213;
/// Longest an exact replay waits for a queued intermediate that search saw land before a craft.
const REPLAY_ALIGN: i64 = 600;

/// [`SimState::craft_now`]; an exact replay running slightly ahead of search first lets a queued intermediate land
/// rather than crafting through it ambiguously.
fn craft_aligned(sim: &mut SimState<'_>, item: &str, count: i64, comment: &str, exact: bool) -> SimResult<()> {
    loop {
        match sim.craft_now(item, count, comment) {
            Err(e) if exact && e.to_string().contains("ambiguous") => {
                let tick = sim.tick;
                let Some(t) = sim.pending.iter().map(|e| e.0).filter(|&t| t > tick && t <= tick + REPLAY_ALIGN).min() else {
                    return Err(e);
                };
                sim.wait_until(t, &format!("Wait for queued intermediates before crafting {item}"));
            }
            r => return r,
        }
    }
}

/// Red packs secured ahead of green ones once green science unlocks.
const RED_LEAD: i64 = 40;
/// Inventory slots search keeps free.
const SLOT_MARGIN: i64 = 8;
/// Held plates (per metal) and coal above which harvesting waits for demand.
const PLATE_HOLD_CAP: i64 = 400;
const COAL_HOLD_CAP: i64 = 300;
/// Fewest runs of a bulk craft (gears, red science, kits, ...) a plate threshold waits for.
const BULK_MIN: i64 = 5;
/// Walking and placement per expansion still to build.
const BUILD_SETUP: i64 = 300;
/// Lab work (pack units times ticks per unit) of the locomotive research, in queue order: (count, ticks, mixed).
const LAB_WORK: [(i64, i64, bool); 7] =
    [(10, 606, false), (75, 303, false), (50, 303, false), (20, 909, false), (100, 909, true), (200, 1818, true), (75, 1818, true)];

/// Expansion items every remaining build still places, net of nothing: (drills, furnaces, poles, assemblers, labs).
fn remaining_build_items(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> [i64; 5] {
    let f = factory(sim);
    let smelters = cfg.iron.saturating_sub(sim.iron_smelters.len()) + cfg.copper.saturating_sub(sim.copper_smelters.len());
    let loops: usize = l.coal_loops.iter().skip(1 + f.extra_coal_loops.len()).map(|c| c.drills.len()).sum();
    let steel = if steel_crafters(sim).next().is_none() { l.steel_row.furnaces.len() } else { 0 };
    let ams = (cfg.red + cfg.green + cfg.engine + cfg.gear + cfg.cable).saturating_sub(f.crafters.iter().filter(|c| c.electric).count());
    let labs_left = cfg.labs.saturating_sub(labs(sim) as usize);
    let poles = (0..l.cells.len())
        .flat_map(|i| l.link_poles[i].iter().chain(&l.cells[i].poles))
        .filter(|p| !super::service::pole_built(sim, p.position))
        .count();
    [(smelters + loops) as i64, (smelters + steel) as i64, poles as i64, ams as i64, labs_left as i64]
}

/// Remaining-ticks estimate for Split 2: the slowest of the research, red and green science, hand-crafting, plate,
/// and engine pipelines (each counted from held, queued and in-machine stock), plus the locomotive tail.
fn h_split2(sim: &SimState<'_>, st: &Progress, l: &GotlapLayout, d: &PostData<'_>, cfg: &GotlapConfig) -> i64 {
    if st.done {
        return 0;
    }
    let tick = sim.tick;
    let f = factory(sim);
    let count = |role: &str| f.crafters.iter().filter(|c| c.role == role).count() as i64;
    let n_labs = labs(sim);

    // Research: funded work runs out at `last`; unfunded work then runs on the eventual labs.
    let r = f.research.as_ref();
    let (mut red, mut green) = r.map_or((0, 0), |r| (r.delivered[0], r.delivered[1]));
    let mut unfunded = 0;
    for (n, dur, mixed) in LAB_WORK {
        let funded = n.min(if mixed { red.min(green) } else { red });
        unfunded += (n - funded) * dur;
        red -= funded;
        if mixed {
            green -= funded;
        }
    }
    let last = r.and_then(|r| r.techs.iter().rev().find_map(|t| r.predict_done(t.name))).unwrap_or(tick);
    let t_research = (last - tick).max(0) + unfunded / (cfg.labs as i64).max(n_labs).max(1) + unfunded / (8 * n_labs.max(1));

    // Science assemblers.
    let reds = count(Role::Red.name());
    let greens = count(Role::Green.name());
    let red_left = red_left(sim);
    let t_red = red_left * RED_PACK_TICKS / reds.max(1).max(if reds == 0 { cfg.red as i64 } else { 1 }) + if reds == 0 { 3000 } else { 0 };
    let green_unlock = sim.unlock_tick(GREEN).map_or(0, |t| (t - tick).max(0));
    // Held kits still need assembler time: only delivered, held and in-machine packs are produced.
    let green_made = r.map_or(0, |r| r.delivered[1]) + stock(sim, GREEN) + in_machines(sim, Role::Green.name());
    let green_to_make = (GREEN_TOTAL + n_labs + 1 - green_made).max(0);
    let t_green = green_unlock + green_to_make * GREEN_PACK_TICKS / if greens == 0 { cfg.green as i64 } else { greens } + if greens == 0 { 3000 } else { 0 };

    // Hand-crafting and plates for everything still to craft, net of held intermediates.
    let [drills, furnaces, poles, ams, nlabs] = remaining_build_items(sim, l, cfg);
    let engine_loaded = engine_crafter(sim).is_some_and(|(_, c)| c.loaded > 0) || st.engines >= 2;
    let loco_done = stock(sim, "locomotive") > 0;
    // `red_left` and `green_to_make` net packs already made; the bill of materials nets held gears and kits.
    let gears = red_left + if engine_loaded { 0 } else { ENGINES };
    let pairs = (green_to_make + 1) / 2;
    let targets = [
        ("burner-mining-drill", drills),
        ("stone-furnace", furnaces),
        ("small-electric-pole", poles),
        ("assembling-machine-1", ams),
        ("lab", nlabs),
        ("iron-gear-wheel", gears),
        ("inserter", 2 * pairs),
        ("transport-belt", 2 * pairs),
        ("pipe", if engine_loaded { 0 } else { 2 * ENGINES }),
        ("electronic-circuit", if loco_done { 0 } else { LOCO_CIRCUITS }),
        ("rail", if st.done { 0 } else { 2 }),
    ];
    let have = |i: &str| stock(sim, i);
    let (craft_ticks, iron, copper) = d.bom.expand(&targets, have).map_or((0, 0, 0), |dm| {
        (dm.craft_ticks, dm.raw.get("iron-plate").copied().unwrap_or(0), dm.raw.get("copper-plate").copied().unwrap_or(0))
    });
    let red_copper = red_left;
    let steel_iron = 5 * (STEEL_TOTAL - steel_loaded(sim)).max(0);
    let t_hand = (sim.craft_end - tick).max(0) + craft_ticks + if loco_done { 0 } else { 240 };
    let plates = |metal: Metal, need: i64| {
        let n = sim.smelters(metal).len().max(1) as i64;
        (need - stored_total(sim, metal)).max(0) * crate::sim::SMELT_TICKS_DRILL / n
    };
    let t_iron = plates(Metal::Iron, iron + steel_iron);
    let t_copper = plates(Metal::Copper, copper + red_copper);

    // Engines take 20 assembler crafts once the engine research unlocks them.
    let t_engine = match engine_crafter(sim) {
        Some((_, c)) if c.loaded > 0 => (c.run_end + TAKE_MARGIN - tick).max(0),
        _ => sim.unlock_tick("engine-unit").map_or(0, |t| (t - tick).max(0)) + ENGINES * ENGINE_TICKS,
    };

    // Every expansion still to place delays the pipelines it feeds by at least its own hand-crafting.
    let setup: i64 = l.builds[st.next_build.min(l.builds.len())..].iter().map(|&b| super::build_cost(b, l).2 + BUILD_SETUP).sum();

    let terms = [t_research, t_red, t_green, t_hand, t_iron, t_copper, t_engine];
    let worst = terms.iter().copied().max().unwrap_or(0);
    let spread: i64 = terms.iter().sum::<i64>() - worst;
    worst + setup + spread / 16 + crate::sim::RESEARCH_GATE_MARGIN + 600
}

// ---------------------------------------------------------------------------------------------------------------
// MicroDomain
// ---------------------------------------------------------------------------------------------------------------

fn post_key(sim: &SimState<'_>, st: &Progress) -> PostKey {
    let delivered = research(sim).map_or([0, 0], |r| r.delivered);
    PostKey {
        build: st.next_build as u8,
        loops: sim.coal_loops_built() as u8,
        stages: [st.steel, st.engines, u8::from(st.loco_kit), u8::from(st.done)],
        research: [delivered[0] / 20, delivered[1] / 20, st.kits_queued / 30],
        pos: ((sim.pos.x * 100.0).round() as i64, (sim.pos.y * 100.0).round() as i64),
    }
}

fn post_dominance(sim: &SimState<'_>, st: &Progress) -> PostDominance {
    let tick = sim.tick;
    let mut v = vec![-tick, -sim.walk_end.max(tick), -sim.craft_end.max(tick)];
    v.extend(TRACKED.iter().map(|item| stock(sim, item)));
    let f = factory(sim);
    if let Some(r) = f.research.as_ref() {
        v.extend([r.delivered[0], r.delivered[1], r.head as i64, r.progress]);
    }
    for c in &f.crafters {
        v.extend([c.loaded, -c.run_end.max(tick), c.fuel_until.unwrap_or(0)]);
    }
    for metal in [Metal::Iron, Metal::Copper] {
        for sm in sim.smelters(metal) {
            let mut c = sm.clone();
            c.advance(tick);
            v.extend([c.stored, sm.furnace_fuel_until, if sm.has_drill { sm.drill_fuel_until } else { 0 }]);
        }
    }
    for idx in 0..sim.coal_loops_built() {
        v.push(sim.coal_loop_stock(idx));
    }
    for sd in &sim.stone_drills {
        v.extend([sd.available(tick), sd.fuel_until]);
    }
    if let Some(power) = f.power.as_ref() {
        v.push(power.power_margin_kj() as i64);
    }
    v.extend([st.kits_queued, st.red_gears_queued, st.red_hand]);
    PostDominance(v)
}

impl<'p> MicroDomain for GotlapSplit2<'p> {
    type Config = GotlapConfig;
    type Layout = PostLayout<'p>;
    type Action = GotlapPostAction;
    type State = Progress;
    type Key = PostKey;
    type Dominance = PostDominance;

    fn legal_actions(sim: &mut SimState<'_>, state: &Progress, layout: &PostLayout<'p>, cfg: &GotlapConfig) -> Vec<GotlapPostAction> {
        legal(sim, state, &layout.base, &layout.data, cfg)
    }

    fn execute_action<'a>(
        sim: &mut SimState<'a>,
        state: &Progress,
        action: &GotlapPostAction,
        layout: &'a PostLayout<'p>,
        cfg: &GotlapConfig,
    ) -> SimResult<Progress> {
        let mut next = match execute(sim, state, *action, &layout.base, cfg, Some(&layout.data)) {
            Ok(n) => n,
            Err(e) => {
                if std::env::var_os("GOTLAP_TRACE_FAIL").is_some() && matches!(action, GotlapPostAction::ServiceSmelters { .. }) {
                    println!("FAIL {action} at {}: {e}", sim.tick);
                }
                return Err(e);
            }
        };
        super::finish_task(sim, &mut next);
        // Exact routing shifts timings slightly, so keep inventory slots spare for the replay.
        if let Some(limit) = sim.cfg.slot_limit
            && sim.slots_with_pending() > limit - SLOT_MARGIN
        {
            crate::sim::sim_bail!("Split 2 keeps {SLOT_MARGIN} inventory slots spare");
        }
        Ok(next)
    }

    fn heuristic(sim: &SimState<'_>, state: &Progress, layout: &PostLayout<'p>, cfg: &GotlapConfig) -> i64 {
        h_split2(sim, state, &layout.base, &layout.data, cfg)
    }

    fn is_complete(_sim: &SimState<'_>, state: &Progress, _layout: &PostLayout<'p>, _cfg: &GotlapConfig) -> bool {
        state.done
    }

    fn key(sim: &SimState<'_>, st: &Progress) -> PostKey {
        post_key(sim, st)
    }

    fn dominance_profile(sim: &SimState<'_>, st: &Progress) -> PostDominance {
        post_dominance(sim, st)
    }

    fn dominates(a: &PostDominance, b: &PostDominance) -> bool {
        a.0.len() == b.0.len() && a.0.iter().zip(&b.0).all(|(x, y)| x >= y)
    }

    fn next_events(sim: &SimState<'_>, state: &Progress, layout: &PostLayout<'p>, cfg: &GotlapConfig) -> Vec<i64> {
        events(sim, &layout.base, cfg, state, Some(&layout.data)).into_iter().map(|e| e.0).collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------------------------------------------

/// Split-2 beam parameters.
pub fn options(beam_width: usize) -> TimeBeamOptions {
    let mut o = TimeBeamOptions::new(beam_width.max(2));
    o.bucket_ticks = 600;
    o.max_labels_per_key = 3;
    o.completion_slack = 1200;
    o.max_completions = 4;
    o.max_tick = super::VERIFY_TICKS;
    o.max_expansions = 120_000;
    o
}

/// Split 2 from Split-1 frontier `seeds` (each tagged with its index in [`PostProgress::seed`]): completions fastest
/// first, each with its seed index.
pub fn search<'a, 'p>(
    seeds: Vec<SeedState<'a, Progress, GotlapPostAction>>,
    layout: &'a PostLayout<'p>,
    cfg: &GotlapConfig,
    opts: &TimeBeamOptions,
    shared: Option<&SharedCutoff>,
) -> (Vec<SeedState<'a, Progress, GotlapPostAction>>, usize) {
    let started = std::time::Instant::now();
    if std::env::var_os("GOTLAP_DEBUG").is_some() {
        println!("    split2 {cfg}: seeds at {:?}", seeds.iter().map(SeedState::tick).collect::<Vec<_>>());
    }
    let res = time_beam_search_shared::<GotlapSplit2>(seeds, layout, cfg, opts, shared);
    if std::env::var_os("GOTLAP_DEBUG").is_some() {
        let ticks: Vec<i64> = res.completions.iter().map(SeedState::tick).collect();
        println!("    split2 {cfg}: {ticks:?} {:?} ({:.1}s)", res.stats, started.elapsed().as_secs_f64());
    }
    (res.completions, res.stats.expanded)
}

#[cfg(test)]
#[path = "post_micro_tests.rs"]
mod tests;
