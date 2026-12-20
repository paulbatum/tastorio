//! GOTLAP Split 2 (post-power) on the micro-action engine (`src/micro.rs`, `docs/generic-factory-planner.md`).
//!
//! [`GotlapSplit2`] continues from a Split-1 power handoff (steam power, cell 0, the starting labs and automation's
//! red science in place, research queued) until the locomotive stands on its rails. It expands the factory on demand
//! ([`GotlapPostAction::Invest`] plans the next [`Machine`] within the layout's capacity, guided by the flow model, and
//! [`GotlapPostAction::PlaceMachine`] places it), picks (and re-picks) each anonymous assembler's recipe with
//! [`GotlapPostAction::SetRecipe`], and runs research, steel and the locomotive kit with non-blocking [`SimState`]
//! operations only: every action may walk or take a 1-tick dispatch, but items it builds, loads or puts must be held
//! or queued to land by reach entry, and waiting goes through an explicit [`GotlapPostAction::WaitNextEvent`]. Service
//! visits go only where there is work (ready output, an unlocked recipe, a load, a low burner), so the character never
//! tours the whole factory or camps at a producer.
//!
//! [`search`] runs Split 2 from power handoffs; its actions become [`super::Task::PostMicro`] tasks, so replay,
//! plan export and `trace-diff` run the joined schedule like any other.

use std::collections::BTreeSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

use super::{GREEN, GotlapConfig, GotlapLayout, PadKind, Progress, RED, pole_built, pole_count, wire_cell_checked};
use crate::flow::{FlowEstimate, FlowGraph, FlowParams, FlowState, RecipeId, h_flow};
use crate::micro::{BillOfMaterials, MicroDomain, SeedState, SharedCutoff, TimeBeamOptions, time_beam_search_shared};
use crate::sim::{
    ARRIVAL_MARGIN, COAL_KJ_LO, CoalLoopState, Crafter, Factory, LAB_DUR, LAB_PACK_LIMIT, LOW_FUEL_TICKS, Metal,
    ResearchModel, SimEventKind, SimResult, SimState, TAKE_MARGIN, note, sim_bail,
};
use crate::sites::{dist, walk_ticks};
use crate::types::{Point, Prototypes};

/// Hand-crafts queue only while the committed queue is shorter than this, so urgent builds can slip in.
pub const CRAFT_HORIZON: i64 = 1800;
/// Crafts chained at one decision point before a physical action or wait must follow.
const MAX_CRAFT_RUN: u8 = 2;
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
const ENGINE: &str = "engine-unit";
/// Crafter tag of an anonymous field assembler (its recipe says what it makes).
const ASSEMBLER: &str = "assembler";
/// Held iron and copper plates a generic assembler load leaves for hand-crafting.
const PLATE_FLOOR: [i64; 2] = [60, 30];
/// Fewest machine ticks of remaining demand worth setting an assembler to a recipe.
const MIN_MACHINE_WORK: i64 = 1800;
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
    source: &["burner-mining-drill", "stone-furnace"],
};

/// Recipes whose research unlock is a decision point.
const UNLOCKS: [&str; 5] = ["assembling-machine-1", GREEN, "steel-plate", "engine-unit", "rail"];

/// Items whose held + queued counts take part in Pareto dominance.
const TRACKED: [&str; 22] = [
    "iron-plate",
    "copper-plate",
    "coal",
    "stone",
    "wood",
    "iron-gear-wheel",
    "copper-cable",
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
    "locomotive",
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
    /// Plan the next investment: crafting then works towards one placement of `kind`.
    Invest { kind: Machine },
    /// Place the planned `kind` (its next free pads, ore slots, coal loop or the steel row) from held (or arriving)
    /// items.
    PlaceMachine { kind: Machine },
    /// Visit only assembler cells with output to take or ingredients to load.
    ServiceCrafters,
    /// Set crafter `machine` to [`PostData`]'s assembler recipe `recipe` (taking its finished output first), then
    /// service its cell.
    SetRecipe { machine: u8, recipe: u8 },
    /// Visit only labs that take held research packs.
    LoadLabs,
    /// Fuel the steel furnaces and load them with held iron: the engines' steel, and the locomotive's once green science
    /// is secured or, with `all`, once research is near its end (see [`steel_release_due`]).
    FuelAndLoadSteel { all: bool },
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
            Self::SetRecipe { machine, recipe } => match shared_recipe_name(*recipe) {
                Some(name) => write!(f, "SetRecipe({name} on #{machine})"),
                None => write!(f, "SetRecipe(#{recipe} on #{machine})"),
            },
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
    /// The planned investment: 1 + its [`Machine::ALL`] index (0: none).
    pub target: u8,
    /// Green science kit pairs queued in Split 2.
    pub kits_queued: i64,
}

/// Structural key: expansion progress, steel/engine/locomotive stages, coarse research progress, position, and the
/// assemblers as a sorted multiset of (recipe hash, count), so permuted recipe assignments share a key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PostKey {
    /// Placed machines per [`Machine`] kind, and the planned investment.
    build: [u8; 7],
    assemblers: Vec<(u64, u8)>,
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
    /// The goal's flow graph ([`FLOW_GOAL`]), the source of assembler recipes and their remaining demand.
    flow: Option<FlowGraph<'p>>,
    /// Recipes an assembling machine may be set to: [`GotlapPostAction::SetRecipe`]'s `recipe` indexes this.
    assembler_recipes: Vec<RecipeId>,
}

impl<'p> PostData<'p> {
    pub fn new(prototypes: &'p Prototypes) -> Self {
        let bom = BillOfMaterials::new(prototypes);
        let unit_ticks = std::array::from_fn(|c| {
            bom.expand(&craft_targets(prototypes, c, 1), |_| 0).map_or(30, |d| d.craft_ticks.max(1))
        });
        let flow = FlowGraph::new(prototypes, &FLOW_GOAL).ok();
        let assembler_recipes = flow.as_ref().map_or_else(Vec::new, assembler_recipes);
        Self { bom, unit_ticks, flow, assembler_recipes }
    }

    /// Name of assembler recipe `k`.
    pub fn assembler_recipe(&self, k: u8) -> Option<&'p str> {
        let g = self.flow.as_ref()?;
        self.assembler_recipes.get(k as usize).map(|&r| g.recipes[r as usize].name)
    }

    /// Assembler recipe names, in [`GotlapPostAction::SetRecipe`] index order.
    pub fn assembler_recipe_names(&self) -> Vec<&'p str> {
        (0..self.assembler_recipes.len() as u8).filter_map(|k| self.assembler_recipe(k)).collect()
    }
}

/// Recipes of the flow graph an assembling machine 1 can craft, in the graph's (name) order.
fn assembler_recipes(g: &FlowGraph<'_>) -> Vec<RecipeId> {
    g.kind("assembling-machine-1").map_or_else(Vec::new, |k| g.machine_recipes(k).collect())
}

/// Assembler recipe `k`'s name under the shared prototypes (for display only).
fn shared_recipe_name(k: u8) -> Option<&'static str> {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| Prototypes::shared().map(|p| PostData::new(p).assembler_recipe_names()).unwrap_or_default()).get(k as usize).copied()
}

/// Remaining runs of each assembler recipe (indexed like [`PostData::assembler_recipes`]), from the flow model.
struct MachineDemand<'p> {
    names: Vec<&'p str>,
    runs: Vec<i64>,
    /// Machine ticks of the remaining runs.
    work: Vec<i64>,
}

impl<'p> MachineDemand<'p> {
    fn new(sim: &SimState<'_>, d: &PostData<'p>) -> Self {
        let Some(g) = d.flow.as_ref() else { return Self { names: Vec::new(), runs: Vec::new(), work: Vec::new() } };
        let all = crate::flow::remaining_runs(g, &FlowState::from_sim(g, sim));
        let speed = g.kind("assembling-machine-1").map_or(0.5, |k| g.kinds[k as usize].speed);
        let mut out = Self { names: Vec::new(), runs: Vec::new(), work: Vec::new() };
        for &r in &d.assembler_recipes {
            let rec = &g.recipes[r as usize];
            let runs = all[r as usize].ceil() as i64;
            out.names.push(rec.name);
            out.runs.push(runs);
            out.work.push((runs as f64 * rec.hand_ticks / speed).ceil() as i64);
        }
        out
    }

    /// Remaining runs of `recipe` (unbounded for recipes outside the flow graph).
    fn runs(&self, recipe: &str) -> i64 {
        self.names.iter().position(|&n| n == recipe).map_or(i64::MAX / 4, |k| self.runs[k])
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

fn crafters_of<'s, 'a>(sim: &'s SimState<'a>, role: &'s str) -> impl Iterator<Item = (usize, &'s Crafter<'a>)> + 's {
    factory(sim).crafters.iter().enumerate().filter(move |(_, c)| c.role == role)
}

/// Field assemblers currently set to `recipe`.
fn crafters_making<'s, 'a>(sim: &'s SimState<'a>, recipe: &'s str) -> impl Iterator<Item = (usize, &'s Crafter<'a>)> + 's {
    factory(sim).crafters.iter().enumerate().filter(move |(_, c)| c.electric && c.recipe == Some(recipe))
}

/// `item` loaded into field assemblers as work and not yet taken.
fn in_machines(sim: &SimState<'_>, item: &str) -> i64 {
    factory(sim).crafters.iter().filter(|c| c.electric && c.recipe.is_some() && c.product.0 == item).map(|c| c.loaded * c.product.1 - c.credited).sum()
}

/// Held, queued and in-assembler count of `item`.
fn stock_all(sim: &SimState<'_>, item: &str) -> i64 {
    stock(sim, item) + in_machines(sim, item)
}

/// Whether a crafter has handed over everything loaded into it (so its recipe may change).
fn emptied(c: &Crafter<'_>) -> bool {
    c.loaded * c.product.1 == c.credited
}

fn labs(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.labs.len() as i64)
}

/// Red packs delivered, held, queued or inside red assemblers.
fn red_secured(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.delivered[0]) + stock(sim, RED) + in_machines(sim, RED)
}

/// Green packs delivered, held, inside green assemblers, or held as kits.
fn green_secured(sim: &SimState<'_>) -> i64 {
    research(sim).map_or(0, |r| r.delivered[1])
        + stock(sim, GREEN)
        + in_machines(sim, GREEN)
        + stock_all(sim, "inserter").min(stock_all(sim, "transport-belt"))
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
    crafters_making(sim, ENGINE).find(|(_, c)| c.loaded > 0).or_else(|| crafters_making(sim, ENGINE).next())
}

/// Engines still to load into an engine assembler.
fn engines_left(sim: &SimState<'_>) -> i64 {
    (ENGINES - stock_all(sim, ENGINE)).max(0)
}

/// Whether the locomotive's engines still wait for their assembler kit.
fn engine_kit_phase(sim: &SimState<'_>, st: &Progress) -> bool {
    !st.done
        && stock(sim, "locomotive") == 0
        && engines_left(sim) > 0
        && unlocked_by(sim, ENGINE, sim.tick + ENGINE_LEAD)
}

/// Held items assembler loads leave alone: the engine kit's gears, and the plates the current build's crafts need.
#[derive(Clone, Copy)]
struct LoadReserve {
    gears: i64,
    plates: [i64; 2],
}

fn load_reserve(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress, d: &PostData<'_>) -> LoadReserve {
    load_reserve_for(sim, st, d, &craft_runs_needed(sim, l, cfg, st))
}

/// [`load_reserve`] given the [`craft_runs_needed`] already computed.
fn load_reserve_for(sim: &SimState<'_>, st: &Progress, d: &PostData<'_>, runs: &[i64; CRAFTS.len()]) -> LoadReserve {
    LoadReserve { gears: gear_reserve(sim, st), plates: build_reserve(sim, d, runs) }
}

/// Gears held back for the engine kit.
fn gear_reserve(sim: &SimState<'_>, st: &Progress) -> i64 {
    if engine_kit_phase(sim, st) { engines_left(sim) } else { 0 }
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

/// Fail unless every `(item, count)` is held (settled past queue lag), or queued to land by the time a step aimed
/// at `target` fires. An exact replay, whose hand queue can run behind search's, first finishes the walk and waits for
/// queued or recently landed items to settle.
fn ready_by_reach(sim: &mut SimState<'_>, needs: &[(&str, i64)], target: Point) -> SimResult<()> {
    let lag = sim.queue_lag();
    let unsettled_wait = |sim: &SimState<'_>, deadline: i64| -> Option<i64> {
        let mut wait = None;
        for &(item, need) in needs {
            let mut spare = sim.inv.get(item) - need;
            let mut recent: Vec<_> = sim.landed.iter().filter(|e| e.1 == item && e.0 + lag > deadline).collect();
            recent.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
            for e in recent {
                if spare >= e.2 {
                    spare -= e.2;
                    continue;
                }
                wait = Some(wait.map_or(e.0 + lag, |w: i64| w.max(e.0 + lag)));
                break;
            }
        }
        wait
    };
    if !searching(sim) {
        let deadline = reach_deadline(sim, target);
        let pending_t = needs.iter().filter_map(|&(item, need)| {
            let mut short = need - sim.inv.get(item);
            let mut queued: Vec<(i64, i64)> = sim.pending.iter().filter(|e| e.1 == item).map(|e| (e.0, e.2)).collect();
            queued.sort_unstable();
            (short > 0).then(|| queued.into_iter().find(|&(_, n)| { short -= n; short <= 0 }).map(|e| e.0 + lag)).flatten()
        }).max();
        let wait_t = pending_t.into_iter().chain(unsettled_wait(sim, deadline)).max();
        if let Some(t) = wait_t.filter(|&t| t > deadline) {
            sim.arrive();
            sim.wait_until(t, &note!(sim, "Wait for queued items"));
        }
    }
    let deadline = reach_deadline(sim, target);
    for &(item, need) in needs {
        let unsettled: i64 = sim.landed.iter().filter(|e| e.1 == item && e.0 + lag > deadline).map(|e| e.2).sum();
        let have = (sim.inv.get(item) - unsettled).max(0);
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

/// A kind of machine [`GotlapPostAction::PlaceMachine`] places on demand, up to the layout's capacity for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Machine {
    Assembler,
    Lab,
    Iron,
    Copper,
    CoalLoop,
    SteelRow,
}

impl Machine {
    pub const ALL: [Machine; 6] = [Machine::Assembler, Machine::Lab, Machine::Iron, Machine::Copper, Machine::CoalLoop, Machine::SteelRow];

    fn metal(self) -> Option<Metal> {
        match self {
            Machine::Iron => Some(Metal::Iron),
            Machine::Copper => Some(Metal::Copper),
            _ => None,
        }
    }

    fn pad(self) -> Option<PadKind> {
        match self {
            Machine::Assembler => Some(PadKind::Assembler),
            Machine::Lab => Some(PadKind::Lab),
            _ => None,
        }
    }

    fn tie_rank(self) -> usize {
        match self {
            Machine::Lab => 0,
            Machine::Assembler => 1,
            Machine::Iron => 2,
            Machine::CoalLoop => 3,
            Machine::Copper => 4,
            Machine::SteelRow => 5,
        }
    }
}

/// Smelter pairs one [`Machine::Iron`] or [`Machine::Copper`] placement adds.
const SMELTER_BATCH: usize = 2;
/// Most pads one assembler or lab placement fills (all in one cell).
const PAD_BATCH: usize = 4;

/// How many `kind` the layout and config allow in all: their pads, ore slots, coal loops, or the one steel row.
fn capacity(l: &GotlapLayout, cfg: &GotlapConfig, kind: Machine) -> usize {
    match kind {
        Machine::Assembler | Machine::Lab => l.pads(kind.pad().unwrap()).count(),
        Machine::Iron => cfg.iron.min(l.iron_slots.len()),
        Machine::Copper => cfg.copper.min(l.copper_slots.len()),
        Machine::CoalLoop => l.coal_loops.len(),
        Machine::SteelRow => 1,
    }
}

/// How many `kind` are placed.
fn placed(sim: &SimState<'_>, kind: Machine) -> usize {
    match kind {
        Machine::Assembler => factory(sim).crafters.iter().filter(|c| c.electric).count(),
        Machine::Lab => labs(sim) as usize,
        Machine::Iron | Machine::Copper => sim.smelters(kind.metal().unwrap()).len(),
        Machine::CoalLoop => 1 + factory(sim).extra_coal_loops.len(),
        Machine::SteelRow => usize::from(steel_crafters(sim).next().is_some()),
    }
}

/// Free pads one `kind` placement fills: the free pads of the first cell that has any, in layout order.
fn pad_targets<'l>(sim: &SimState<'_>, l: &'l GotlapLayout, kind: Machine) -> Vec<&'l super::FieldMachine> {
    let Some(pad) = kind.pad() else { return Vec::new() };
    let mut free = l.pads(pad).skip(placed(sim, kind));
    let Some(first) = free.next() else { return Vec::new() };
    std::iter::once(first).chain(free.filter(|m| m.cell == first.cell)).take(PAD_BATCH).collect()
}

/// Units one `kind` placement adds now (0 once its capacity is reached).
fn batch(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, kind: Machine) -> usize {
    let left = capacity(l, cfg, kind).saturating_sub(placed(sim, kind));
    match kind {
        Machine::Assembler | Machine::Lab => pad_targets(sim, l, kind).len(),
        Machine::Iron | Machine::Copper => left.min(SMELTER_BATCH),
        Machine::CoalLoop | Machine::SteelRow => left.min(1),
    }
}

fn target_cells(targets: &[&super::FieldMachine]) -> Vec<usize> {
    let mut cells: Vec<usize> = targets.iter().map(|m| m.cell).collect();
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// Items one `kind` placement places (with poles for its cells) and the coal it fuels them with.
fn machine_items(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, kind: Machine) -> (Vec<(&'static str, i64)>, Vec<usize>, i64) {
    let n = batch(sim, l, cfg, kind) as i64;
    if n == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    match kind {
        Machine::Iron | Machine::Copper => {
            let coal = (BUILD_SMELTER_COAL + sim.initial_furnace_fuel(BUILD_SMELTER_COAL)) * n;
            (vec![("burner-mining-drill", n), ("stone-furnace", n)], Vec::new(), coal)
        }
        Machine::CoalLoop => {
            let drills = l.coal_loops.get(placed(sim, kind)).map_or(0, |c| c.drills.len() as i64);
            (vec![("burner-mining-drill", drills)], Vec::new(), drills)
        }
        Machine::SteelRow => (vec![("stone-furnace", l.steel_row.furnaces.len() as i64)], Vec::new(), 0),
        Machine::Assembler | Machine::Lab => {
            let targets = pad_targets(sim, l, kind);
            let item = if kind == Machine::Lab { "lab" } else { "assembling-machine-1" };
            (vec![(item, targets.len() as i64)], target_cells(&targets), 0)
        }
    }
}

/// The planned investment ([`GotlapPostAction::Invest`]), if any.
fn target(st: &Progress) -> Option<Machine> {
    st.post.target.checked_sub(1).and_then(|k| Machine::ALL.get(k as usize).copied())
}

/// The stand where the planned investment is placed first.
fn build_stand(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress) -> Option<Point> {
    let kind = target(st)?;
    match kind {
        Machine::Iron | Machine::Copper => {
            let slots = if kind == Machine::Iron { &l.iron_slots } else { &l.copper_slots };
            slots.get(placed(sim, kind)).map(|s| s.stand)
        }
        Machine::CoalLoop => l.coal_loops.get(placed(sim, kind)).map(|c| c.stand),
        Machine::SteelRow => Some(l.steel_row.stand),
        Machine::Assembler | Machine::Lab => {
            let cell = *target_cells(&pad_targets(sim, l, kind)).first()?;
            Some(if l.link_poles[cell].iter().any(|p| !pole_built(sim, p.position)) {
                l.power.stand
            } else {
                l.cells[cell].stand
            })
        }
    }
}

/// Whether held and queued stock covers the planned investment's items, poles and coal.
fn build_ready(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, st: &Progress) -> bool {
    let Some(kind) = target(st) else { return false };
    let (items, cells, coal) = machine_items(sim, l, cfg, kind);
    let poles = pole_count(sim, l, &cells);
    !items.is_empty()
        && items.iter().all(|&(item, n)| stock(sim, item) >= n)
        && stock(sim, "small-electric-pole") >= poles
        && sim.inv.get("coal") >= coal
}

/// Investments [`GotlapPostAction::Invest`] offers when nothing is planned: kinds with capacity left whose batch
/// placement the flow estimate (with full optional builds enabled, so coupled machines such as labs, assemblers and
/// smelters do not starve each other) does not rate a loss, best first (ties: [`Machine::tie_rank`]). The steel row
/// waits until steel-processing is underway or near unless nothing else is open. The two best are offered, and any
/// further one the estimate rates a gain, up to [`INVEST_CHOICES`].
fn invest_options(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>) -> Vec<Machine> {
    let mut open: Vec<Machine> = Machine::ALL.into_iter().filter(|&k| batch(sim, l, cfg, k) > 0).collect();
    if open.len() <= 1 {
        return open;
    }
    let steel_due = unlocked_by(sim, "steel-plate", sim.tick + 12_000) || research(sim).is_some_and(|r| r.head >= 2);
    if !steel_due && open.len() > 1 {
        open.retain(|&k| k != Machine::SteelRow);
    }
    let mut scored: Vec<(i64, usize, Machine)> = match d.flow.as_ref() {
        Some(g) => {
            let s = flow_state(sim, l, cfg, g);
            let params = crate::flow::FlowParams { max_optional: 16, ..Default::default() };
            let before = crate::flow::h_flow(g, &s, &params);
            open.iter()
                .map(|&k| {
                    let delta = invest_delta(sim, l, cfg, g, &s, &params, &before, k);
                    (delta, k.tie_rank(), k)
                })
                .filter(|e| e.0 <= 0)
                .collect()
        }
        None => open.iter().map(|&k| (0, k.tie_rank(), k)).collect(),
    };
    if scored.is_empty() {
        scored = open.iter().map(|&k| (0, k.tie_rank(), k)).collect();
    }
    scored.sort_unstable_by_key(|e| (e.0, e.1));
    scored.iter().enumerate().filter(|&(i, e)| i < 2 || e.0 < 0).take(INVEST_CHOICES).map(|(_, e)| e.2).collect()
}

/// Combined flow score for comparing investments: bottleneck total plus a quarter of the individual terms, so an
/// investment that relieves a near-binding bottleneck (e.g. iron smelters or labs) is not rejected for its small
/// craft cost on another term.
fn invest_flow_score(e: &FlowEstimate) -> i64 {
    let terms = e.research + e.crafting + e.critical + e.supply.iter().sum::<i64>();
    e.total + terms / 4
}

/// Flow-estimate change from placing one batch of `kind` now (0 for coal loops, which the flow model omits).
fn invest_delta(
    sim: &SimState<'_>,
    l: &GotlapLayout,
    cfg: &GotlapConfig,
    g: &FlowGraph<'_>,
    s: &FlowState,
    params: &FlowParams,
    before: &FlowEstimate,
    kind: Machine,
) -> i64 {
    let Some(inv) = investment(g, kind) else { return 0 };
    let count = match kind {
        Machine::SteelRow => l.steel_row.furnaces.len(),
        _ => batch(sim, l, cfg, kind),
    };
    if count == 0 {
        return 0;
    }
    let mut next = s.clone();
    let am_ready = if kind == Machine::Assembler && !unlocked_by(sim, "assembling-machine-1", sim.tick) {
        Some(sim.tick + assembler_unlock(sim, l))
    } else {
        None
    };
    let mut applied = 0;
    for _ in 0..count {
        if !next.apply(g, inv) {
            break;
        }
        if let Some(unlock) = am_ready
            && let Some(m) = next.machines.last_mut()
        {
            m.free = m.free.max(unlock);
        }
        applied += 1;
    }
    if applied == 0 {
        return 0;
    }
    invest_flow_score(&crate::flow::h_flow(g, &next, params)) - invest_flow_score(before)
}

/// Investments offered at one decision point.
const INVEST_CHOICES: usize = 3;

/// The flow model's what-if for placing one `kind` (None for coal loops, which it does not model).
fn investment(g: &FlowGraph<'_>, kind: Machine) -> Option<crate::flow::Investment> {
    use crate::flow::Investment;
    let (drill, furnace) = (g.item("burner-mining-drill"), g.item("stone-furnace"));
    match kind {
        Machine::Assembler => Some(Investment::Machine { kind: g.kind("assembling-machine-1")?, recipe: None }),
        Machine::Lab => Some(Investment::Lab),
        Machine::Iron | Machine::Copper => Some(Investment::Smelter { item: g.item(kind.metal()?.plate())?, drill, furnace }),
        Machine::SteelRow => Some(Investment::Machine { kind: g.kind("stone-furnace")?, recipe: None }),
        Machine::CoalLoop => None,
    }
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
    // The planned investment's items.
    let mut cells = Vec::new();
    if let Some(kind) = target(st) {
        let (items, c, _) = machine_items(sim, l, cfg, kind);
        for (item, n) in items {
            if let Some(i) = CRAFTS.iter().position(|&x| x == item) {
                want[i] += n;
            }
        }
        cells.extend(c);
    }
    cells.sort_unstable();
    cells.dedup();
    want[POLE] = pole_count(sim, l, &cells);

    // Red science: gears for the red assemblers' room, or hand-crafted packs before any red assembler runs.
    let reds: Vec<&Crafter> = crafters_making(sim, RED).map(|(_, c)| c).collect();
    let left = red_left(sim);
    let reserve = gear_reserve(sim, st);
    if !reds.is_empty() {
        let room: i64 = reds.iter().map(|c| load_room(c, tick)).sum();
        want[GEAR] = left.min(room + RED_GEAR_BUFFER).min(red_room(sim) + RED_GEAR_BUFFER);
    } else if target(st) == Some(Machine::Assembler) {
        want[GEAR] = left.min(10 * batch(sim, l, cfg, Machine::Assembler) as i64);
    }
    want[GEAR] += reserve;
    if !reds.iter().any(|c| c.loaded > 0) {
        want[HAND_RED] = (RED_ONLY - red_secured(sim)).max(0).min(left) + stock(sim, RED);
    }

    // Green science kits (pairs), the engine kit, the locomotive's circuits, rails and the locomotive.
    let kits_left = green_left(sim);
    want[KIT] = (kits_left + 1) / 2 + stock_all(sim, "inserter").min(stock_all(sim, "transport-belt")) / 2;
    if engine_kit_phase(sim, st) {
        want[PIPE] = 2 * engines_left(sim);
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
        // Assemblers' unfinished output counts: it is collected before it is needed.
        let have = if c == KIT { stock_all(sim, "inserter").min(stock_all(sim, "transport-belt")) / 2 } else { stock_all(sim, CRAFTS[c]) };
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

/// Iron and copper plates search leaves unspent by hand-crafts: an exact replay's assembler loads can take a run more
/// than search's did, and it still affords every craft search queued.
const REPLAY_PLATES: [i64; 2] = [10, 5];

/// Held inventory less `reserve` plates (and, in search, [`REPLAY_PLATES`]) as a stock function for hand-crafts.
fn held_less<'s>(sim: &'s SimState<'_>, reserve: [i64; 2]) -> impl Fn(&str) -> i64 + 's {
    let spare = if searching(sim) { REPLAY_PLATES } else { [0, 0] };
    move |i: &str| match i {
        "iron-plate" => (sim.inv.get(i) - reserve[0] - spare[0]).max(0),
        "copper-plate" => (sim.inv.get(i) - reserve[1] - spare[1]).max(0),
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

/// Assemblers with room for a load, per recipe: held ingredients are spread over them.
type LoadSlots<'a> = Vec<(&'a str, i64)>;

/// Crafts to load into assembler `i`, spreading held ingredients over the `remaining` assemblers of its recipe.
/// Science packs and engines follow the research and locomotive plan; any other recipe takes what held ingredients
/// allow (leaving [`PLATE_FLOOR`] plates and the reserves to hand-crafting), up to its remaining flow demand.
fn assembler_load(
    sim: &SimState<'_>, i: usize, remaining: i64, reserve: LoadReserve, demand: &MachineDemand<'_>,
) -> i64 {
    let c = &factory(sim).crafters[i];
    let Some(recipe) = c.recipe else { return 0 };
    let inv = |name: &str| sim.inv.get(name);
    let remaining = remaining.max(1);
    let distribute = |n: i64| (n.max(0) + remaining - 1) / remaining;
    let amount = match recipe {
        RED => distribute((inv("copper-plate") - reserve.plates[1]).min(inv("iron-gear-wheel") - reserve.gears))
            .min(red_room(sim))
            .min(red_left(sim)),
        GREEN => distribute(inv("inserter").min(inv("transport-belt"))),
        ENGINE => engines_left(sim).min(inv("steel-plate")).min(inv("iron-gear-wheel")).min(inv("pipe") / 2),
        _ => {
            let avail = |item: &str| match item {
                "iron-plate" => inv(item) - reserve.plates[0] - PLATE_FLOOR[0],
                "copper-plate" => inv(item) - reserve.plates[1] - PLATE_FLOOR[1],
                "iron-gear-wheel" => inv(item) - reserve.gears,
                _ => inv(item),
            };
            let runs = c.ingredients.iter().map(|&(item, per)| avail(item) / per).min().unwrap_or(0);
            distribute(runs.min(demand.runs(recipe)))
        }
    };
    let affordable = (sim.power_margin_kj() * 60. / (77.5 * c.craft_ticks as f64)).floor() as i64;
    amount.min(load_room(c, sim.tick)).min(affordable).max(0)
}

/// Most ticks of loaded work a science-pack assembler holds, so it finishes soon after an unlock that calls for
/// another recipe (and red stays near the labs' pace).
const PACK_LOAD_HORIZON: i64 = 5400;

/// Coal to add to the boiler chest so steam power covers `h + 7200` ticks at its current load.
fn top_up_goal(sim: &SimState<'_>, h: i64) -> i64 {
    let power = factory(sim).power.as_ref().unwrap();
    (((h + 7200) as f64 * power.load_kw / 60. - power.power_margin_kj()) / COAL_KJ_LO).ceil().max(0.) as i64
}

/// Crafts assembler `c` can still take: its input room, and for non-engine assemblers at most [`PACK_LOAD_HORIZON`]
/// of unfinished work so they finish soon after an unlock that calls for another recipe.
fn load_room(c: &Crafter<'_>, tick: i64) -> i64 {
    let room = c.max_load(tick);
    if c.recipe.is_some_and(|r| r != ENGINE) && c.craft_ticks > 0 {
        room.min((PACK_LOAD_HORIZON / c.craft_ticks + 1 - (c.loaded - c.done(tick))).max(0))
    } else {
        room
    }
}

/// Hand-crafts still queued when a service trip starts, or landed within the queue's lag before it
/// ([`SimState::queue_lag`]): a lagging runner queue may not have delivered them yet.
struct InFlight<'a> {
    lag: i64,
    crafts: Vec<(i64, &'a str, i64)>,
}

impl<'a> InFlight<'a> {
    fn new(sim: &SimState<'a>) -> Self {
        let lag = sim.queue_lag();
        let since = sim.tick - lag;
        Self { lag, crafts: sim.landed.iter().chain(&sim.pending).filter(|e| e.0 > since).copied().collect() }
    }

    /// Wait until `needs` depend on no recent craft that landed within the queue's lag.
    fn settle_needs(&self, sim: &mut SimState<'_>, needs: &[(&str, i64)]) {
        let tick = sim.tick;
        let mut until = tick;
        for &(item, need) in needs {
            if need <= 0 {
                continue;
            }
            let mut spare = sim.inv.get(item) - need;
            let landed = |e: &&(i64, &str, i64)| e.1 == item && e.0 <= tick && e.0 > tick - self.lag;
            let mut recent: Vec<_> = self.crafts.iter().filter(landed).collect();
            recent.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
            // The latest arrivals are the ones a late queue may not have delivered yet.
            for e in recent {
                if spare >= e.2 {
                    spare -= e.2;
                    continue;
                }
                until = until.max(e.0 + self.lag);
                break;
            }
        }
        if until > tick {
            sim.wait_until(until, "Wait for queued crafts to settle");
        }
    }

    /// Wait until `crafts` loads of assembler `idx` need none of these that landed within the queue's lag.
    fn settle(&self, sim: &mut SimState<'_>, idx: usize, crafts: i64) {
        let needs: Vec<(&str, i64)> = factory(sim).crafters[idx].ingredients.iter().map(|&(item, per)| (item, crafts * per)).collect();
        self.settle_needs(sim, &needs);
    }
}

/// Assemblers per recipe that can still take a load.
fn load_slots<'a>(sim: &SimState<'a>) -> LoadSlots<'a> {
    let tick = sim.tick;
    let mut out: LoadSlots<'a> = Vec::new();
    for c in factory(sim).crafters.iter().filter(|c| c.electric) {
        if let Some(recipe) = c.recipe
            && load_room(c, tick) > 0
        {
            match out.iter_mut().find(|e| e.0 == recipe) {
                Some(e) => e.1 += 1,
                None => out.push((recipe, 1)),
            }
        }
    }
    out
}

fn slots_left(slots: &LoadSlots<'_>, recipe: Option<&str>) -> i64 {
    recipe.and_then(|r| slots.iter().find(|e| e.0 == r)).map_or(0, |e| e.1)
}

/// Whether assembler `i` has finished everything loaded into it (a take-all collects it all).
fn output_full(c: &Crafter<'_>, tick: i64) -> bool {
    let full = c.loaded * c.product.1 - c.credited;
    full > 0 && c.credit(tick) >= full
}

/// Work assembler `i` offers a visit now: (take, load).
fn assembler_work(sim: &SimState<'_>, i: usize, slots: &LoadSlots<'_>, reserve: LoadReserve, demand: &MachineDemand<'_>) -> (bool, i64) {
    let c = &factory(sim).crafters[i];
    if !c.electric || c.recipe.is_none() {
        return (false, 0);
    }
    let load = assembler_load(sim, i, slots_left(slots, c.recipe), reserve, demand);
    let take = output_full(c, sim.tick) || (load > 0 && c.recipe != Some(ENGINE) && c.credit(sim.tick) > 0);
    (take, load)
}

/// Assemblers in cell `cell`, by crafter index, in pad order.
fn cell_assemblers(sim: &SimState<'_>, l: &GotlapLayout, cell: usize) -> Vec<usize> {
    l.pads(PadKind::Assembler)
        .filter(|m| m.cell == cell)
        .filter_map(|m| factory(sim).crafters.iter().position(|c| c.pos == m.placement.position))
        .collect()
}

/// The idle assembler a forced [`GotlapPostAction::SetRecipe`] sets in cell `cell`: its first one without a recipe,
/// else its first emptied one whose recipe has no demand left.
fn recipe_target(sim: &SimState<'_>, l: &GotlapLayout, cell: usize, demand: &MachineDemand<'_>) -> Option<usize> {
    let ams = cell_assemblers(sim, l, cell);
    let crafters = &factory(sim).crafters;
    ams.iter().copied().find(|&i| crafters[i].recipe.is_none()).or_else(|| {
        ams.iter().copied().find(|&i| {
            let c = &crafters[i];
            c.recipe.is_some_and(|r| demand.runs(r) <= 0) && emptied(c) && c.run_end <= sim.tick
        })
    })
}

/// Labs in cell `cell`, by research-model index.
fn cell_labs(sim: &SimState<'_>, l: &GotlapLayout, cell: usize) -> Vec<usize> {
    let Some(r) = research(sim) else { return Vec::new() };
    l.pads(PadKind::Lab)
        .filter(|m| m.cell == cell)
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
/// steel waits for the last kit unless `all` releases it.
fn steel_wanted(sim: &SimState<'_>, all: bool) -> i64 {
    if all || green_left(sim) == 0 {
        STEEL_TOTAL
    } else if unlocked_by(sim, "engine-unit", sim.tick + ENGINE_LEAD) {
        ENGINES
    } else {
        0
    }
}

/// Ticks per steel plate in a stone furnace (with the conservative crafter slowdown).
const STEEL_TICKS: i64 = 970;
/// The locomotive's steel may be released once research's remaining lab work is within the row's smelting plus this.
const STEEL_RELEASE_LEAD: i64 = 9000;

/// Ticks from now until the steel row has smelted all [`STEEL_TOTAL`] steel if the rest were loaded at once (no
/// earlier than the steel unlock, and on a row still to place only after [`BUILD_DELAY`]).
fn steel_finish(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    let tick = sim.tick;
    let unlock = sim.unlock_tick("steel-plate").map_or(0, |t| (t - tick).max(0));
    let mut starts: Vec<i64> = steel_crafters(sim).map(|(_, c)| (c.run_end - tick).max(unlock)).collect();
    if starts.is_empty() {
        starts = vec![unlock.max(BUILD_DELAY); l.steel_row.furnaces.len()];
    }
    let busy = starts.iter().copied().max().unwrap_or(0);
    pool_finish((STEEL_TOTAL - steel_loaded(sim)).max(0) * STEEL_TICKS, starts).max(busy)
}

/// Whether the locomotive's steel may be loaded before green science is secured: research's remaining lab work
/// ([`research_left`]) is within the row's smelting ([`steel_finish`]) plus [`STEEL_RELEASE_LEAD`].
fn steel_release_due(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> bool {
    steel_crafters(sim).next().is_some() && research_left(sim, l, cfg) <= steel_finish(sim, l) + STEEL_RELEASE_LEAD
}

/// Steel furnace loads now: (crafter, crafts, coal) from held iron and coal, spreading the current steel target
/// evenly across the row so the engine and locomotive batches both finish in parallel.
fn steel_loads(sim: &SimState<'_>, all: bool) -> Vec<(usize, i64, i64)> {
    let tick = sim.tick;
    let row: Vec<(usize, &Crafter)> = steel_crafters(sim).collect();
    let n = row.len();
    if n == 0 {
        return Vec::new();
    }
    let mut iron = sim.inv.get("iron-plate");
    let mut coal = sim.inv.get("coal");
    let goal = steel_wanted(sim, all);
    let mut room = goal - steel_loaded(sim);
    let mut out = Vec::new();
    for (k, &(i, c)) in row.iter().enumerate() {
        let at = sim.reach_tick(c.pos).max(tick);
        let per = (goal / n as i64 + i64::from((k as i64) < goal % n as i64)).min(steel_target(n, k));
        let want = (per - c.loaded).min(c.max_load(at)).min(iron / 5).min(room);
        if want <= 0 {
            continue;
        }
        let end = c.run_end.max(at + 10) + want * c.craft_ticks + 30;
        let fuel_until = c.fuel_until.unwrap_or(0).max(at);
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
    let runs = d.map(|_| craft_runs_needed(sim, l, cfg, st));
    events_for(sim, l, st, d.zip(runs.as_ref()))
}

/// [`events`] given the [`craft_runs_needed`] already computed (with the data that needs them).
fn events_for(sim: &SimState<'_>, l: &GotlapLayout, st: &Progress, d: Option<(&PostData<'_>, &[i64; CRAFTS.len()])>) -> Vec<(i64, PostWaitTarget)> {
    let tick = sim.tick;
    let mut out: Vec<(i64, PostWaitTarget)> = sim
        .next_events_except_plates()
        .into_iter()
        .filter(|e| !matches!(e.kind, SimEventKind::CraftDone | SimEventKind::CoalReady { .. }))
        .map(|e| (e.tick, PostWaitTarget::Event(e.kind)))
        .collect();
    if let Some((d, runs)) = d {
        let reserve = build_reserve(sim, d, runs);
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
    if sim.craft_end - CRAFT_HORIZON > tick && d.is_some_and(|(d, runs)| craft_waiting(sim, d, runs)) {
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
fn craft_waiting(sim: &SimState<'_>, d: &PostData<'_>, runs: &[i64; CRAFTS.len()]) -> bool {
    let reserve = build_reserve(sim, d, runs);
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

/// Stage bookkeeping recorded in [`PostKey`]: steel, engine and locomotive-kit stages.
fn update_stages(sim: &SimState<'_>, next: &mut Progress) {
    let loaded = steel_loaded(sim);
    if loaded > 0 && next.steel == 0 {
        next.steel = 1;
    }
    if steel_credited(sim) >= STEEL_TOTAL || (loaded >= STEEL_TOTAL && steel_crafters(sim).all(|(_, c)| c.loaded == 0 || c.credited >= c.loaded)) {
        next.steel = 2;
    }
    if let Some((_, c)) = engine_crafter(sim) {
        if c.loaded >= ENGINES || stock_all(sim, ENGINE) >= ENGINES {
            next.engines = next.engines.max(2);
        }
        if stock(sim, ENGINE) >= ENGINES {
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
    if !sim.cfg.runner_bounds {
        // Split 2 lets drills run dry and plans walks on estimates; ensure runner bounds are active in search and exact replay.
        sim.cfg.runner_bounds = true;
        sim.cfg.pad_estimated_walks = true;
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
                next.post.kits_queued += 2 * count;
            } else {
                let item = CRAFTS[c];
                craft_aligned(sim, item, count, &note!(sim, "Craft {count} {item}"), exact)?;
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
        A::Invest { kind } => {
            if target(st).is_some() || batch(sim, l, cfg, kind) == 0 {
                sim_bail!("cannot plan {kind:?}");
            }
            next.post.target = 1 + Machine::ALL.iter().position(|&k| k == kind).unwrap() as u8;
        }
        A::PlaceMachine { kind } => {
            if target(st) != Some(kind) {
                sim_bail!("{kind:?} is not the planned investment");
            }
            place_machine(sim, l, cfg, kind)?;
            next.post.target = 0;
        }
        A::ServiceCrafters | A::SetRecipe { .. } => {
            let owned;
            let d = match data {
                Some(d) => d,
                None => {
                    owned = PostData::new(sim.p);
                    &owned
                }
            };
            if let A::SetRecipe { machine, recipe } = action {
                let Some(name) = d.assembler_recipe(recipe) else { sim_bail!("unknown assembler recipe {recipe}") };
                set_recipe(sim, st, l, cfg, d, machine as usize, name)?;
            } else if service_crafters(sim, st, l, cfg, d)? == 0 && searching(sim) {
                sim_bail!("no assembler work");
            }
        }
        A::LoadLabs => {
            if load_labs(sim, l)? == 0 && searching(sim) {
                sim_bail!("no lab takes held packs");
            }
        }
        A::FuelAndLoadSteel { all } => {
            let Some((_, first_furnace)) = steel_crafters(sim).next() else {
                sim_bail!("no steel furnaces");
            };
            let first_pos = first_furnace.pos;
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            sim.sync_crafts();
            let at = sim.reach_tick(first_pos);
            if !unlocked_by(sim, "steel-plate", at) {
                if searching(sim) {
                    sim_bail!("steel-plate still locked on arrival");
                }
                let Some(u) = sim.unlock_tick("steel-plate") else {
                    sim_bail!("steel-plate still locked on arrival");
                };
                sim.arrive();
                sim.wait_until(u, "Wait for steel-processing unlock");
            }
            let loads = steel_loads(sim, all);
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

/// Place one batch of `kind` (see [`machine_items`]).
fn place_machine<'a>(sim: &mut SimState<'a>, l: &'a GotlapLayout, cfg: &GotlapConfig, kind: Machine) -> SimResult<()> {
    let (items, cells, coal) = machine_items(sim, l, cfg, kind);
    if items.is_empty() {
        sim_bail!("no {kind:?} left to place");
    }
    if sim.inv.get("coal") < coal {
        sim_bail!("need {coal} coal to fuel the expansion");
    }
    match kind {
        Machine::Iron | Machine::Copper => {
            let metal = kind.metal().unwrap();
            let slots = if metal == Metal::Iron { &l.iron_slots } else { &l.copper_slots };
            let start = sim.smelters(metal).len();
            for idx in start..start + batch(sim, l, cfg, kind) {
                let slot = &slots[idx];
                if idx == start {
                    sim.ensure_stand(slot.stand, slot.drill, &note!(sim, "Walk to {} slot {}", metal_label(metal), idx + 1))?;
                    ready_by_reach(sim, &items, slot.drill)?;
                }
                sim.place_smelter(slot, metal, BUILD_SMELTER_COAL, &note!(sim, "{} {}", metal_label(metal), idx + 1), "coal")?;
            }
        }
        Machine::CoalLoop => {
            let i = placed(sim, kind);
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
        Machine::SteelRow => {
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            ready_by_reach(sim, &items, l.steel_row.furnaces[0].position)?;
            for f in &l.steel_row.furnaces {
                sim.place_crafter(f, "steel", false)?;
            }
        }
        Machine::Assembler | Machine::Lab => {
            let targets = pad_targets(sim, l, kind);
            let mut needs = items.clone();
            needs.push(("small-electric-pole", pole_count(sim, l, &cells)));
            let mut checked = false;
            for cell in cells {
                let mut check = |sim: &mut SimState<'_>, pos: Point| {
                    if std::mem::replace(&mut checked, true) { Ok(()) } else { ready_by_reach(sim, &needs, pos) }
                };
                wire_cell_checked(sim, l, cell, &mut check)?;
                for m in targets.iter().filter(|m| m.cell == cell) {
                    if !std::mem::replace(&mut checked, true) {
                        ready_by_reach(sim, &needs, m.placement.position)?;
                    }
                    if kind == Machine::Lab {
                        sim.place_lab(&m.placement, "Place lab")?;
                    } else {
                        sim.place_crafter(&m.placement, ASSEMBLER, true)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Assembler work in cell `cell` given held items.
fn cell_work(sim: &SimState<'_>, l: &GotlapLayout, cell: usize, slots: &LoadSlots<'_>, reserve: LoadReserve, demand: &MachineDemand<'_>) -> i64 {
    cell_assemblers(sim, l, cell)
        .into_iter()
        .map(|i| {
            let (take, load) = assembler_work(sim, i, slots, reserve, demand);
            i64::from(take) + load
        })
        .sum()
}

/// Take ready output from and load the assemblers of `cell`, then its labs (the character stands there).
fn service_cell(
    sim: &mut SimState<'_>,
    l: &GotlapLayout,
    cell: usize,
    slots: &mut LoadSlots<'_>,
    reserve: LoadReserve,
    demand: &MachineDemand<'_>,
    fresh: &InFlight<'_>,
) -> SimResult<i64> {
    let mut work = 0;
    for i in cell_assemblers(sim, l, cell) {
        let (recipe, had_room) = {
            let c = &factory(sim).crafters[i];
            (c.recipe, c.recipe.is_some() && load_room(c, sim.tick) > 0)
        };
        if recipe.is_none() {
            continue;
        }
        let (take, _) = assembler_work(sim, i, slots, reserve, demand);
        let c = &factory(sim).crafters[i];
        let full = output_full(c, sim.reach_tick(c.pos));
        if take || full {
            work += sim.take_crafter(i, "Take assembler output")?;
        }
        let load = assembler_load(sim, i, slots_left(slots, recipe), reserve, demand);
        if load > 0 {
            fresh.settle(sim, i, load);
        }
        if load > 0 && sim.load_crafter(i, load, "Load assembler ingredients").is_ok() {
            work += load;
        }
        if had_room && let Some(e) = slots.iter_mut().find(|e| Some(e.0) == recipe) {
            e.1 = (e.1 - 1).max(0);
        }
    }
    Ok(work + load_cell_labs(sim, l, cell, fresh)?)
}

/// Visit assembler cells nearest-first while any has work; also load labs in the cells visited. Returns work done.
fn service_crafters(sim: &mut SimState<'_>, st: &Progress, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>) -> SimResult<i64> {
    let reserve = load_reserve(sim, l, cfg, st, d);
    let demand = MachineDemand::new(sim, d);
    let mut slots = load_slots(sim);
    let fresh = InFlight::new(sim);
    let mut visited = vec![false; l.cells.len()];
    let mut work = 0;
    loop {
        sim.sync_crafts();
        let pos = sim.pos;
        let Some(cell) = (0..l.cells.len())
            .filter(|&c| !visited[c] && cell_work(sim, l, c, &slots, reserve, &demand) > 0)
            .min_by_key(|&c| (walk_est(sim, pos, l.cells[c].stand), c))
        else {
            break;
        };
        visited[cell] = true;
        sim.walk_to(l.cells[cell].stand, "Service machine cell")?;
        sim.sync_crafts();
        work += service_cell(sim, l, cell, &mut slots, reserve, &demand, &fresh)?;
    }
    Ok(work)
}

/// Set assembler `idx` to `recipe` at its cell, then service the cell.
fn set_recipe(sim: &mut SimState<'_>, st: &Progress, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>, idx: usize, recipe: &str) -> SimResult<()> {
    let Some(c) = factory(sim).crafters.get(idx).filter(|c| c.electric) else { sim_bail!("no assembler {idx}") };
    if c.recipe == Some(recipe) {
        sim_bail!("assembler {idx} already makes {recipe}");
    }
    let Some(cell) = l.pad_at(c.pos).filter(|m| m.kind == PadKind::Assembler).map(|m| m.cell) else { sim_bail!("assembler {idx} is off the field") };
    let fresh = InFlight::new(sim);
    sim.walk_to(l.cells[cell].stand, "Walk to set an assembler recipe")?;
    sim.sync_crafts();
    let c = &factory(sim).crafters[idx];
    if !emptied(c) {
        // A finished assembler's output is taken first; search never waits for one still crafting, but an exact replay
        // may arrive before the last output is ready.
        if !output_full(c, sim.reach_tick(c.pos)) {
            if searching(sim) {
                sim_bail!("assembler {idx} is still crafting");
            }
            let left = c.loaded * c.product.1 - c.credited;
            sim.wait_crafter(idx, left, "Wait to empty an assembler before changing its recipe")?;
        }
        sim.take_crafter(idx, "Take assembler output")?;
    }
    if !unlocked_by(sim, recipe, sim.reach_tick(factory(sim).crafters[idx].pos)) {
        if searching(sim) {
            sim_bail!("machine recipe {recipe} is locked");
        }
        let Some(u) = sim.unlock_tick(recipe) else {
            sim_bail!("machine recipe {recipe} is locked");
        };
        sim.arrive();
        sim.wait_until(u, "Wait for recipe unlock");
    }
    sim.set_crafter_recipe(idx, recipe, "Set assembler recipe")?;
    let reserve = load_reserve(sim, l, cfg, st, d);
    let demand = MachineDemand::new(sim, d);
    let mut slots = load_slots(sim);
    service_cell(sim, l, cell, &mut slots, reserve, &demand, &fresh)?;
    Ok(())
}

/// Load held packs into the labs of `cell` (the character stands there). Returns packs loaded.
fn load_cell_labs(sim: &mut SimState<'_>, l: &GotlapLayout, cell: usize, fresh: &InFlight<'_>) -> SimResult<i64> {
    let mut loaded = 0;
    for i in cell_labs(sim, l, cell) {
        let [red, green] = lab_load(sim, i);
        if red + green > 0 {
            fresh.settle_needs(sim, &[(RED, red), (GREEN, green)]);
            if sim.load_lab(i, red, green, "Load research packs").is_ok() {
                loaded += red + green;
            }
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
    let fresh = InFlight::new(sim);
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
        loaded += load_cell_labs(sim, l, cell, &fresh)?;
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
    let runs = craft_runs_needed(sim, l, cfg, st);
    if p.craft_run < MAX_CRAFT_RUN && queue <= CRAFT_HORIZON {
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
    if !sim.stone_drills.is_empty() && stone_short(sim, l, cfg) {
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

    // The planned investment.
    if build_ready(sim, l, cfg, st)
        && let Some(kind) = target(st)
    {
        out.push(A::PlaceMachine { kind });
    }

    // Assemblers, labs and steel.
    let reserve = load_reserve_for(sim, st, d, &runs);
    let demand = MachineDemand::new(sim, d);
    let slots = load_slots(sim);
    let mut crafter_work = 0;
    let mut urgent = false;
    for (i, c) in factory(sim).crafters.iter().enumerate() {
        let (take, load) = assembler_work(sim, i, &slots, reserve, &demand);
        crafter_work += 5 * i64::from(take) + load;
        urgent |= load > 0 && c.run_end <= tick + 600;
    }
    if crafter_work >= 5 || urgent {
        out.push(A::ServiceCrafters);
    }
    let fresh = fresh_recipe_actions(sim, l, cfg, d, &demand);
    if !fresh.is_empty() {
        // An idle assembler gets its recipe immediately on placement.
        return fresh;
    }
    // With nothing planned, plan the next investment before anything else.
    if target(st).is_none() {
        let options = invest_options(sim, l, cfg, d);
        if !options.is_empty() {
            return options.into_iter().map(|kind| A::Invest { kind }).collect();
        }
    }
    out.extend(switch_actions(sim, l, cfg, d, &demand));
    let (packs, dry) = lab_trip(sim);
    if packs >= LAB_TRIP_PACKS || dry {
        out.push(A::LoadLabs);
    }
    if steel_crafters(sim).next().is_some() && unlocked_by(sim, "steel-plate", tick) {
        let loads = steel_loads(sim, false);
        if steel_loaded(sim) < steel_wanted(sim, false) && !loads.is_empty() {
            out.push(A::FuelAndLoadSteel { all: false });
        }
        // Releasing the locomotive's steel early takes iron from the last kits; the beam weighs that against a steel
        // tail after the research.
        if steel_wanted(sim, false) < STEEL_TOTAL && steel_release_due(sim, l, cfg) {
            let all = steel_loads(sim, true);
            if !all.is_empty() && all != loads {
                out.push(A::FuelAndLoadSteel { all: true });
            }
        }
    }
    if steel_crafters(sim).any(|(_, c)| output_full(c, tick)) {
        out.push(A::CollectSteel);
    }
    if stock(sim, "rail") >= 2 && stock(sim, "locomotive") >= 1 {
        out.push(A::FinishLocomotive);
    }

    // Explicit wait for the earliest actionable event.
    if let Some(&(at, target)) = events_for(sim, l, st, Some((d, &runs))).iter().filter(|e| e.0 > tick).min_by_key(|e| e.0) {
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

/// The flow model's view of `sim`: [`FlowState::from_sim`] plus the layout's unbuilt assembler pads, lab pads, steel
/// furnaces and smelter slots.
fn flow_state(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, g: &FlowGraph<'_>) -> FlowState {
    let mut s = FlowState::from_sim(g, sim);
    let f = factory(sim);
    if let Some(am) = g.kind("assembling-machine-1") {
        let placed = f.crafters.iter().filter(|c| c.electric).count();
        s.free_slots[am as usize] = l.pads(PadKind::Assembler).count().saturating_sub(placed) as u16;
    }
    if let Some(furnace) = g.kind("stone-furnace") {
        let placed = f.crafters.iter().filter(|c| !c.electric).count();
        s.free_slots[furnace as usize] = l.steel_row.furnaces.len().saturating_sub(placed) as u16;
    }
    s.lab_slots = l.pads(PadKind::Lab).count().saturating_sub(labs(sim) as usize) as u16;
    for (metal, total) in [(Metal::Iron, cfg.iron.min(l.iron_slots.len())), (Metal::Copper, cfg.copper.min(l.copper_slots.len()))] {
        if let Some(item) = g.item(metal.plate()) {
            s.set_supply_slots(item, total.saturating_sub(sim.smelters(metal).len()) as u16);
        }
    }
    s
}

/// Recipes [`GotlapPostAction::SetRecipe`] offers for one assembler.
const SET_RECIPE_CHOICES: usize = 2;
/// A finished assembler is offered a switch only if it lowers the flow estimate's total by this much (or, for a
/// machine-only recipe, its critical path by this much with the total no worse): hysteresis against churn.
const SWITCH_GAIN: i64 = 900;
/// Switch targets are evaluated only while a term they relieve is within this of the total: research or crafting for
/// science packs (packs no machine makes cost the hand dearly), the critical path or machine-only work for
/// machine-only recipes (engines), crafting for the rest.
const SWITCH_NEAR: i64 = 3000;
/// Most switch sources at one decision point: the first finished assembler per recipe in the nearest cell with one.
const SWITCH_SOURCES: usize = 2;
/// Most flow evaluations of switch targets at one decision point (science packs first, then machine-only recipes).
const SWITCH_EVALS: usize = 6;
/// Ingredients the hand crafts in bulk, which any assembler may take: gears (for red science and the engines).
const HAND_FED: [&str; 1] = ["iron-gear-wheel"];

/// Flow parameters for recipe choices: the factory as it stands, so each assembler is judged by what it adds (machines
/// the estimate builds on its own would be flexible pool machines, which always look at least as good). Investments
/// are [`GotlapPostAction::Invest`]'s call.
fn rank_params() -> FlowParams {
    FlowParams { max_optional: 0, ..FlowParams::default() }
}

/// A flow estimate as a ranking key: the bottleneck, then the crafting, critical-path and research terms and the
/// machine-only work, so a recipe that relieves the next bottleneck ranks ahead while another term binds.
type FlowScore = [i64; 5];

fn flow_score(e: &FlowEstimate) -> FlowScore {
    [e.total, e.crafting, e.critical, e.research, e.machine_only.iter().sum()]
}

/// Whether field assembler `c` is idle in the flow model: no recipe, or one without demand left.
fn idle_assembler(c: &Crafter<'_>, demand: &MachineDemand<'_>) -> bool {
    c.electric && c.recipe.is_none_or(|r| demand.runs(r) <= 0)
}

/// Whether assemblers set to recipe `k` ([`PostData::assembler_recipes`]) get their ingredients. Assemblers load from
/// held items only, so each ingredient must be raw or crafted by hand in bulk ([`HAND_FED`]). Another assembler's
/// product does not count: it is taken into the inventory, where the hand's own crafts (circuits from cables, kits
/// from circuits) use it up first. Science packs and engines load from the kits the hand crafts for them.
fn feedable(d: &PostData<'_>, k: usize) -> bool {
    let Some(g) = d.flow.as_ref() else { return true };
    let rec = &g.recipes[d.assembler_recipes[k] as usize];
    [RED, GREEN, ENGINE].contains(&rec.name)
        || rec.ingredients.iter().all(|&(item, _)| g.raw.contains(&item) || HAND_FED.contains(&g.items[item as usize]))
}

/// Recipes (indices into [`PostData::assembler_recipes`]) an assembler set on arrival at `arrive` may take instead of
/// `current`: unlocked by then, with [`MIN_MACHINE_WORK`] of demand left, and [`feedable`]. Engines load as one kit
/// into a single assembler, so a second engine assembler is never offered.
fn recipe_candidates(sim: &SimState<'_>, d: &PostData<'_>, demand: &MachineDemand<'_>, current: Option<&str>, arrive: i64) -> Vec<usize> {
    let engines = crafters_making(sim, ENGINE).next().is_some();
    (0..demand.names.len())
        .filter(|&k| {
            let name = demand.names[k];
            Some(name) != current
                && demand.work[k] / (assigned(sim, name) + 1) >= MIN_MACHINE_WORK
                && unlocked_by(sim, name, arrive)
                && !(name == ENGINE && engines)
                && feedable(d, k)
        })
        .collect()
}

/// `candidates` for assembler `idx` ranked by the flow score with it set to each, best first (ties: most machine work
/// left per assembler, then recipe index). The other idle assemblers are left out of the model, so the assemblers of
/// a freshly placed batch are set one by one, each by what it adds on its own rather than leaning on the rest as a
/// flexible pool.
fn rank_fresh(
    sim: &SimState<'_>,
    l: &GotlapLayout,
    cfg: &GotlapConfig,
    d: &PostData<'_>,
    demand: &MachineDemand<'_>,
    idx: usize,
    candidates: &[usize],
) -> Vec<(FlowScore, usize)> {
    let Some(g) = d.flow.as_ref() else { return candidates.iter().map(|&k| ([0; 5], k)).collect() };
    let mut base = flow_state(sim, l, cfg, g);
    // Judge assembler recipes against the layout's target lab capacity, not just the 2 opening labs, so science
    // packs are not under-assigned before lab pads are built.
    base.labs = base.labs.saturating_add(base.lab_slots);
    base.lab_slots = 0;
    let crafters = &factory(sim).crafters;
    if idx >= crafters.len() || base.machines.len() != crafters.len() {
        return Vec::new();
    }
    let keep: Vec<bool> = crafters.iter().enumerate().map(|(j, c)| j == idx || !idle_assembler(c, demand)).collect();
    let at = keep[..idx].iter().filter(|&&k| k).count();
    let mut kept = keep.iter();
    base.machines.retain(|_| *kept.next().unwrap());
    let params = FlowParams { pin_machine: Some(at), ..rank_params() };
    let mut scored: Vec<(FlowScore, i64, usize)> = candidates
        .iter()
        .map(|&k| {
            let mut s = base.clone();
            s.machines[at].recipe = Some(d.assembler_recipes[k]);
            (flow_score(&h_flow(g, &s, &params)), -demand.work[k] / (assigned(sim, demand.names[k]) + 1), k)
        })
        .collect();
    scored.sort_unstable();
    scored.into_iter().map(|e| (e.0, e.2)).collect()
}

/// Field assemblers set to `recipe`.
fn assigned(sim: &SimState<'_>, recipe: &str) -> i64 {
    crafters_making(sim, recipe).count() as i64
}

/// Forced [`GotlapPostAction::SetRecipe`] choices for the nearest cell's [`recipe_target`] (an assembler without a
/// recipe, or an emptied one whose recipe has no demand left): the [`SET_RECIPE_CHOICES`] best [`recipe_candidates`]
/// by [`rank_fresh`]. An idle assembler never waits, since the model would always rate it at least as well idle.
fn fresh_recipe_actions(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>, demand: &MachineDemand<'_>) -> Vec<GotlapPostAction> {
    let pos = sim.pos;
    let Some((_, idx)) = (0..l.cells.len())
        .filter_map(|c| recipe_target(sim, l, c, demand).map(|i| (c, i)))
        .min_by_key(|&(c, _)| (walk_est(sim, pos, l.cells[c].stand), c))
    else {
        return Vec::new();
    };
    let Ok(machine) = u8::try_from(idx) else { return Vec::new() };
    let candidates = recipe_candidates(sim, d, demand, factory(sim).crafters[idx].recipe, sim.tick);
    rank_fresh(sim, l, cfg, d, demand, idx, &candidates)
        .into_iter()
        .take(SET_RECIPE_CHOICES)
        .filter_map(|(_, k)| u8::try_from(k).ok())
        .map(|recipe| GotlapPostAction::SetRecipe { machine, recipe })
        .collect()
}

/// Whether assembler `c` has finished everything loaded into it by `tick` (its output, if any, all ready to take).
fn finished_by(c: &Crafter<'_>, tick: i64) -> bool {
    if emptied(c) { c.run_end <= tick } else { output_full(c, tick) }
}

/// Optional [`GotlapPostAction::SetRecipe`] switches of finished assemblers whose recipe still has demand (the first
/// such assembler per recipe, up to [`SWITCH_SOURCES`], in the nearest cell that has one): each to a
/// [`recipe_candidates`] recipe whose term is near binding ([`SWITCH_NEAR`]) and that beats the assembler as it is by
/// [`SWITCH_GAIN`] (both dedicated, so the model's idle-pool bias plays no part), best first. Search takes the finished
/// output and switches on arrival. These carry assemblers across an unlock (green science, engines): the model counts
/// busy machines as free for a recipe that unlocks ahead, but not once it has unlocked.
fn switch_actions(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig, d: &PostData<'_>, demand: &MachineDemand<'_>) -> Vec<GotlapPostAction> {
    let Some(g) = d.flow.as_ref() else { return Vec::new() };
    let (pos, tick) = (sim.pos, sim.tick);
    let crafters = &factory(sim).crafters;
    let sources = |cell: usize, arrive: i64| -> Vec<usize> {
        let mut seen: Vec<&str> = Vec::new();
        let mut out = Vec::new();
        for i in cell_assemblers(sim, l, cell) {
            let c = &crafters[i];
            let Some(r) = c.recipe else { continue };
            let sole_machine_only = g.recipe(r).is_some_and(|rid| !g.recipes[rid as usize].hand) && assigned(sim, r) <= 1;
            if !sole_machine_only && demand.runs(r) > 0 && !seen.contains(&r) && finished_by(c, arrive) {
                seen.push(r);
                out.push(i);
            }
        }
        out.truncate(SWITCH_SOURCES);
        out
    };
    let Some((_, arrive, srcs)) = (0..l.cells.len())
        .filter_map(|c| {
            let walk = walk_est(sim, pos, l.cells[c].stand);
            let s = sources(c, tick + walk);
            (!s.is_empty()).then_some(((walk, c), tick + walk, s))
        })
        .min_by_key(|e| e.0)
    else {
        return Vec::new();
    };
    let mut base = flow_state(sim, l, cfg, g);
    base.labs = base.labs.saturating_add(base.lab_slots);
    base.lab_slots = 0;
    if base.machines.len() != crafters.len() {
        return Vec::new();
    }
    let params = rank_params();
    let before = h_flow(g, &base, &params);
    let near = |term: i64| term >= before.total - SWITCH_NEAR;
    let am = g.kind("assembling-machine-1").map_or(0, |k| k as usize);
    // Relieving targets by class (science packs, machine-only recipes, then intermediates), so the evaluation budget
    // goes to the unlock transitions first.
    let mut targets: Vec<(u8, usize, usize, bool)> = Vec::new();
    for &i in &srcs {
        for k in recipe_candidates(sim, d, demand, crafters[i].recipe, tick) {
            let r = d.assembler_recipes[k];
            let unassigned_only = !g.recipes[r as usize].hand && assigned(sim, demand.names[k]) == 0;
            let (class, relieves) = if unassigned_only {
                (0, true)
            } else if g.is_pack(r) {
                (0, near(before.research) || near(before.crafting))
            } else if !g.recipes[r as usize].hand {
                (1, near(before.critical) || before.machine_only.get(am).is_some_and(|&t| near(t)))
            } else {
                (2, near(before.crafting))
            };
            if relieves {
                targets.push((class, i, k, unassigned_only));
            }
        }
    }
    targets.sort_by_key(|e| e.0);
    let mut offers: Vec<(FlowScore, usize, usize)> = Vec::new();
    for &(class, i, k, unassigned_only) in targets.iter().take(SWITCH_EVALS) {
        let mut s = base.clone();
        let r = d.assembler_recipes[k];
        let m = &mut s.machines[i];
        m.recipe = Some(r);
        m.free = m.free.max(arrive);
        m.loaded = 0;
        let pin = (!g.is_pack(r) && g.recipes[r as usize].hand).then_some(i);
        let after = h_flow(g, &s, &FlowParams { pin_machine: pin, ..params });
        let gain = before.total - after.total;
        if gain >= SWITCH_GAIN
            || (class == 1 && gain >= 0 && before.critical - after.critical >= SWITCH_GAIN)
            || (unassigned_only && after.total <= before.total + SWITCH_GAIN)
        {
            offers.push((flow_score(&after), i, k));
        }
    }
    offers.sort_unstable();
    offers
        .into_iter()
        .filter_map(|(_, i, k)| Some(GotlapPostAction::SetRecipe { machine: u8::try_from(i).ok()?, recipe: u8::try_from(k).ok()? }))
        .take(SET_RECIPE_CHOICES)
        .collect()
}

/// Whether held stone falls short of the remaining expansions and the rails.
fn stone_short(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> bool {
    let left = |k: Machine| capacity(l, cfg, k).saturating_sub(placed(sim, k)) as i64;
    let smelters = left(Machine::Iron) + left(Machine::Copper);
    let loops: i64 = l.coal_loops.iter().skip(placed(sim, Machine::CoalLoop)).map(|c| c.drills.len() as i64).sum();
    let furnaces = smelters + left(Machine::SteelRow) * l.steel_row.furnaces.len() as i64;
    let drills = smelters + loops;
    let need = 5 * (furnaces - stock(sim, "stone-furnace")).max(0) + 5 * (drills - stock(sim, "burner-mining-drill")).max(0) + 1;
    sim.inv.get("stone") < need
}

// ---------------------------------------------------------------------------------------------------------------
// Heuristic
// ---------------------------------------------------------------------------------------------------------------

/// Hand-crafting ticks of the locomotive.
const LOCO_TICKS: i64 = 240;
/// Ticks per red / green pack and per engine in an assembling machine 1 (with the conservative crafter slowdown).
const RED_PACK_TICKS: i64 = 607;
const GREEN_PACK_TICKS: i64 = 728;
const ENGINE_TICKS: i64 = 1213;
/// Longest an exact replay waits for a queued intermediate that search saw land before a craft.
const REPLAY_ALIGN: i64 = 600;

/// [`SimState::craft_now`]; an exact replay running slightly ahead of search first lets a queued intermediate land
/// rather than crafting through it ambiguously.
fn craft_aligned(sim: &mut SimState<'_>, item: &str, count: i64, comment: &str, exact: bool) -> SimResult<()> {
    let mut fetched = Vec::new();
    loop {
        match sim.craft_now(item, count, comment) {
            Err(e) if exact && e.to_string().contains("ambiguous") => {
                let tick = sim.tick;
                let Some(t) = sim.pending.iter().map(|e| e.0).filter(|&t| t > tick && t <= tick + REPLAY_ALIGN).min() else {
                    return Err(e);
                };
                sim.wait_until(t, &format!("Wait for queued intermediates before crafting {item}"));
            }
            // Loads that differ slightly from search's can leave an exact replay a few plates short: it fetches them
            // from the smelters first.
            Err(e) if exact => {
                let short = sim.craft_shortfall(item, count);
                let Some(metal) =
                    [Metal::Iron, Metal::Copper].into_iter().find(|m| short.iter().any(|s| s.0 == m.plate()) && !fetched.contains(m))
                else {
                    return Err(e);
                };
                fetched.push(metal);
                sim.service_smelters_within(metal, 0, 0, LOW_FUEL_TICKS, 1)?;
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
    let ams = l.pads(PadKind::Assembler).count().saturating_sub(f.crafters.iter().filter(|c| c.electric).count());
    let labs_left = cfg.labs.saturating_sub(labs(sim) as usize);
    let poles = (0..l.cells.len())
        .flat_map(|i| l.link_poles[i].iter().chain(&l.cells[i].poles))
        .filter(|p| !pole_built(sim, p.position))
        .count();
    [(smelters + loops) as i64, (smelters + steel) as i64, poles as i64, ams as i64, labs_left as i64]
}

/// Hand-crafting ticks of every machine still to place, plus [`BUILD_SETUP`] per placement.
fn setup_ticks(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
    Machine::ALL
        .into_iter()
        .map(|k| {
            let left = capacity(l, cfg, k).saturating_sub(placed(sim, k)) as i64;
            let (unit, per) = match k {
                Machine::Lab => (1330, PAD_BATCH),
                Machine::Assembler => (419, PAD_BATCH),
                Machine::Iron | Machine::Copper => (276, SMELTER_BATCH),
                Machine::CoalLoop => (245 * 4, 1),
                Machine::SteelRow => (31 * l.steel_row.furnaces.len() as i64, 1),
            };
            left * unit + (left + per as i64 - 1) / per as i64 * BUILD_SETUP
        })
        .sum()
}

/// Share of the time (percent) a hand-fed assembler works between service visits.
const MACHINE_UTIL_PCT: i64 = 90;
/// Ticks before an unassigned assembler starts working (a visit to set its recipe) and before an unbuilt pad does.
const ASSIGN_DELAY: i64 = 900;
const BUILD_DELAY: i64 = 3000;
/// Extra ticks before an assembler set to another recipe could make science once its loaded work ends (a visit to
/// take its output and switch it).
const SWITCH_DELAY: i64 = 1800;

/// Field assemblers as science capacity for [`h_split2`].
struct ScienceCapacity<'a> {
    /// Placed assemblers without a recipe or whose recipe has no demand left, and unbuilt assembler pads, each less
    /// the one kept for the engines while no assembler makes them (taken from the unbuilt pads first).
    free: i64,
    unbuilt: i64,
    /// Whether that one was left for the engines.
    engine_pad: bool,
    /// Assemblers set to recipes with demand left: (recipe, ticks from now until a switch could make them start).
    busy: Vec<(&'a str, i64)>,
}

fn science_capacity<'a>(sim: &SimState<'a>, l: &GotlapLayout, d: &PostData<'_>) -> ScienceCapacity<'a> {
    let f = factory(sim);
    let tick = sim.tick;
    let placed = f.crafters.iter().filter(|c| c.electric).count();
    let mut unbuilt = l.pads(PadKind::Assembler).count().saturating_sub(placed) as i64;
    let science = |r: &str| r == RED || r == GREEN || r == ENGINE;
    // Only assemblers on intermediates need the flow model's demand.
    let demand = f.crafters.iter().any(|c| c.electric && c.recipe.is_some_and(|r| !science(r))).then(|| MachineDemand::new(sim, d));
    let mut free = 0;
    let mut busy = Vec::new();
    for c in f.crafters.iter().filter(|c| c.electric) {
        match c.recipe {
            Some(r) if science(r) || demand.as_ref().is_none_or(|m| m.runs(r) > 0) => {
                busy.push((r, (c.run_end - tick).max(0) + ASSIGN_DELAY + SWITCH_DELAY));
            }
            _ => free += 1,
        }
    }
    let mut engine_pad = true;
    if crafters_making(sim, ENGINE).next().is_none() && stock_all(sim, ENGINE) < ENGINES {
        if unbuilt > 0 {
            unbuilt -= 1;
        } else if free > 0 {
            free -= 1;
        } else {
            engine_pad = false;
        }
    }
    ScienceCapacity { free, unbuilt, engine_pad, busy }
}

/// Ticks from now until machines starting at `starts` (ticks from now) finish `work` machine ticks between them.
fn pool_finish(work: i64, mut starts: Vec<i64>) -> i64 {
    if work <= 0 {
        return 0;
    }
    if starts.is_empty() {
        return crate::flow::INFEASIBLE;
    }
    starts.sort_unstable();
    let mut sum = 0;
    for k in 0..starts.len() {
        sum += starts[k];
        let n = k as i64 + 1;
        let t = (work + sum + n - 1) / n;
        if starts.get(k + 1).is_none_or(|&next| t <= next) {
            return t;
        }
    }
    unreachable!()
}

/// Ticks from now until assembling machines unlock: automation's predicted completion, or, while its packs are not
/// all in the labs, a lab visit plus its lab work on the placed labs.
fn assembler_unlock(sim: &SimState<'_>, l: &GotlapLayout) -> i64 {
    let tick = sim.tick;
    if let Some(t) = sim.unlock_tick("assembling-machine-1") {
        return (t - tick).max(0);
    }
    let (units, dur, _) = LAB_WORK[0];
    let left = (units - research(sim).map_or(0, |r| r.delivered[0])).max(0);
    let packs = if sim.inv.get(RED) >= left { 0 } else { (sim.craft_end - tick).max(0) };
    let visit = (0..l.cells.len())
        .filter(|&c| !cell_labs(sim, l, c).is_empty())
        .map(|c| walk_est(sim, sim.pos, l.cells[c].stand))
        .min()
        .unwrap_or(0);
    packs.max(visit) + pool_finish(left * dur, vec![0; labs(sim).max(1) as usize]) + crate::sim::RESEARCH_GATE_MARGIN
}

/// Start ticks (from now) of every lab pad: placed labs at 0, held/queued labs soon, and unbuilt batches staggered
/// by their craft time.
fn lab_starts(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> (Vec<i64>, i64) {
    let n_labs = labs(sim);
    let cap_left = capacity(l, cfg, Machine::Lab).saturating_sub(n_labs as usize);
    let held = stock(sim, "lab").max(0).min(cap_left as i64) as usize;
    let mut starts = vec![0; n_labs as usize];
    starts.extend(std::iter::repeat_n(BUILD_DELAY / 2, held));
    for k in 0..cap_left.saturating_sub(held) {
        starts.push((1 + (k / PAD_BATCH) as i64) * 6000);
    }
    (starts, held as i64)
}

/// Remaining lab-ticks across all technologies (or before `up_to`), and whether any lab is currently researching.
fn remaining_lab_work(sim: &SimState<'_>, up_to: Option<usize>) -> (i64, bool) {
    let Some(r) = research(sim) else { return (0, false) };
    let mut m = r.clone();
    m.advance(sim.tick);
    let end = up_to.unwrap_or(m.techs.len()).min(m.techs.len());
    let mut work = 0;
    for i in m.head..end {
        let t = m.techs[i];
        let rem_dur = if i == m.head { (t.count * LAB_DUR - m.progress).max(0) } else { t.count * LAB_DUR };
        work += (rem_dur + t.rate - 1) / t.rate;
    }
    let active = m.head < end
        && m.stock.iter().any(|s| if m.techs[m.head].green { s[0] > 0 && s[1] > 0 } else { s[0] > 0 });
    (work, active)
}

/// Ticks from now until the research's lab work runs out on the placed, queued and unbuilt labs.
fn research_left(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
    let tick = sim.tick;
    let r = research(sim);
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
    if unfunded <= 0
        && let Some(last) = r.and_then(|r| r.techs.last().and_then(|t| r.predict_done(t.name)))
    {
        return (last - tick).max(0);
    }
    let (work, active) = remaining_lab_work(sim, None);
    if work <= 0 {
        return 0;
    }
    let n_labs = labs(sim);
    let (mut starts, held) = lab_starts(sim, l, cfg);
    if !active {
        for s in &mut starts[..n_labs as usize] {
            *s = 600;
        }
    }
    let eff_2x = (2 * n_labs + held).max(2);
    pool_finish(work, starts) + work / (4 * eff_2x)
}

/// Ticks from now until green science unlocks: its predicted unlock if funded, else remaining lab work through
/// `logistic-science-pack` on the lab schedule plus the research gate margin.
fn green_unlock_left(sim: &SimState<'_>, l: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
    if let Some(t) = sim.unlock_tick(GREEN) {
        return (t - sim.tick).max(0);
    }
    let (work, active) = remaining_lab_work(sim, Some(2));
    if work <= 0 {
        return 0;
    }
    let n_labs = labs(sim);
    let (mut starts, _) = lab_starts(sim, l, cfg);
    if !active {
        for s in &mut starts[..n_labs as usize] {
            *s = 600;
        }
    }
    pool_finish(work, starts) + crate::sim::RESEARCH_GATE_MARGIN
}

/// Remaining-ticks estimate for Split 2: the slowest of the research, red and green science, hand-crafting, plate,
/// engine and steel pipelines (each counted from held, queued and in-machine stock), plus the locomotive tail.
fn h_split2(sim: &SimState<'_>, st: &Progress, l: &GotlapLayout, d: &PostData<'_>, cfg: &GotlapConfig) -> i64 {
    if st.done {
        return 0;
    }
    let (terms, setup) = h_split2_terms(sim, st, l, d, cfg);
    let worst = terms.iter().copied().max().unwrap_or(0);
    let spread: i64 = terms.iter().sum::<i64>() - worst;
    worst + setup + spread / 16 + crate::sim::RESEARCH_GATE_MARGIN + 600
}

/// Names of [`h_split2_terms`]' pipelines.
const H_TERMS: [&str; 9] = ["research", "red", "green", "science", "hand", "iron", "copper", "engine", "steel"];

/// [`h_split2`]'s pipelines (see [`H_TERMS`]) and the expansion setup.
fn h_split2_terms(sim: &SimState<'_>, st: &Progress, l: &GotlapLayout, d: &PostData<'_>, cfg: &GotlapConfig) -> ([i64; 9], i64) {
    let tick = sim.tick;
    let f = factory(sim);
    let count = |recipe: &str| crafters_making(sim, recipe).count() as i64;
    let n_labs = labs(sim);

    let r = f.research.as_ref();
    let t_research = research_left(sim, l, cfg);

    // Science assemblers as a pool: assemblers set to the pack work from now (green ones once green unlocks), free
    // ones (unassigned or out of demand) once a visit sets their recipe, unbuilt pads once built, and assemblers on
    // other recipes once their loaded work ends and a visit switches them.
    let reds = count(RED);
    let greens = count(GREEN);
    let ScienceCapacity { free, unbuilt, engine_pad, busy } = science_capacity(sim, l, d);
    let red_left = red_left(sim);
    let green_unlock = green_unlock_left(sim, l, cfg);
    // Held kits still need assembler time: only delivered, held and in-machine packs are produced.
    let green_made = r.map_or(0, |r| r.delivered[1]) + stock(sim, GREEN) + in_machines(sim, GREEN);
    let green_to_make = (GREEN_TOTAL + n_labs + 1 - green_made).max(0);
    // Assembling machines are crafted only once automation unlocks them.
    let build_at = assembler_unlock(sim, l) + BUILD_DELAY;
    let pool = |own: i64, own_start: i64, floor: i64, recipes: &[&str]| -> Vec<i64> {
        let mut v = vec![own_start.max(floor); own as usize];
        v.extend(std::iter::repeat_n(ASSIGN_DELAY.max(floor), free as usize));
        v.extend(std::iter::repeat_n(build_at.max(floor), unbuilt as usize));
        v.extend(busy.iter().filter(|e| !recipes.contains(&e.0)).map(|e| e.1.max(floor)));
        v
    };
    let t_red = pool_finish(red_left * RED_PACK_TICKS, pool(reds, 0, 0, &[RED]));
    let t_green = pool_finish(green_to_make * GREEN_PACK_TICKS, pool(greens, green_unlock, green_unlock, &[GREEN]));
    let mut shared = pool(reds, 0, 0, &[RED, GREEN]);
    shared.extend(std::iter::repeat_n(green_unlock, greens as usize));
    let t_science = pool_finish(red_left * RED_PACK_TICKS + green_to_make * GREEN_PACK_TICKS, shared);

    // Hand-crafting and plates for everything still to craft, net of held intermediates.
    let [drills, furnaces, poles, ams, nlabs] = remaining_build_items(sim, l, cfg);
    let loco_done = stock(sim, "locomotive") > 0;
    let engines_to_load = if loco_done || st.done { 0 } else { engines_left(sim) };
    // `red_left` and `green_to_make` net packs already made; the bill of materials nets held gears and kits.
    let gears = red_left + engines_to_load;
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
        ("pipe", 2 * engines_to_load),
        ("electronic-circuit", if loco_done { 0 } else { LOCO_CIRCUITS }),
        ("rail", if st.done { 0 } else { 2 }),
    ];
    let have = |i: &str| stock_all(sim, i);
    let (mut craft_ticks, iron, copper) = d.bom.expand(&targets, have).map_or((0, 0, 0), |dm| {
        (dm.craft_ticks, dm.raw.get("iron-plate").copied().unwrap_or(0), dm.raw.get("copper-plate").copied().unwrap_or(0))
    });
    // Assemblers on intermediates take crafts off the hand: over the hand's remaining work each makes its product
    // once its loaded work ends (plates are counted either way). Unbuilt assemblers get delayed credit for feedable
    // intermediates so `t_hand` does not drown out early lab and smelter builds before assemblers are placed.
    let mut makers: Vec<(&str, i64, i64, i64)> = f
        .crafters
        .iter()
        .filter(|c| c.electric && c.craft_ticks > 0 && c.recipe.is_some_and(|r| ![RED, GREEN, ENGINE].contains(&r)))
        .map(|c| (c.product.0, c.product.1, c.craft_ticks, (c.run_end - tick).max(0)))
        .collect();
    if unbuilt > 0 {
        let delay = build_at + 6000;
        let am_speed = sim.p.entities.get("assembling-machine-1").and_then(|e| e.crafting_speed).unwrap_or(0.5);
        for k in 0..unbuilt.min(2) {
            let name = if k == 0 { "iron-gear-wheel" } else { "copper-cable" };
            if let Some(rec) = sim.p.recipes.get(name) {
                // Half-rate delayed credit so real placed intermediate makers always strictly improve `t_hand`.
                let ct = (rec.energy * 60.0 / am_speed * 2.02).ceil() as i64;
                let yield_n = (rec.products[0].1 as i64).max(1);
                makers.push((name, yield_n, ct.max(1), delay));
            }
        }
    }
    if !makers.is_empty() {
        let queue = (sim.craft_end - tick).max(0);
        let full = craft_ticks;
        // The hand's horizon shrinks with the credit: one step from each side of the fixed point.
        let mut horizon = queue + full;
        for _ in 0..2 {
            let made = |i: &str| -> i64 {
                makers.iter().filter(|m| m.0 == i).map(|m| (horizon - m.3).max(0) * MACHINE_UTIL_PCT / 100 / m.2 * m.1).sum()
            };
            craft_ticks = d.bom.expand(&targets, |i| have(i) + made(i)).map_or(full, |dm| dm.craft_ticks);
            horizon = queue + craft_ticks;
        }
    }
    let red_copper = red_left;
    let steel_iron = 5 * (STEEL_TOTAL - steel_loaded(sim)).max(0);
    let t_hand = (sim.craft_end - tick).max(0) + craft_ticks + if loco_done { 0 } else { LOCO_TICKS };
    let plates = |metal: Metal, need: i64| {
        let kind = match metal {
            Metal::Iron => Machine::Iron,
            Metal::Copper => Machine::Copper,
        };
        let n = sim.smelters(metal).len();
        let cap = capacity(l, cfg, kind);
        let work = (need - stored_total(sim, metal)).max(0) * crate::sim::SMELT_TICKS_DRILL;
        let mut starts = vec![0; n];
        for k in 0..cap.saturating_sub(n) {
            starts.push(BUILD_DELAY + (k / SMELTER_BATCH) as i64 * 1800);
        }
        pool_finish(work, starts) + work / (16 * n.max(1) as i64)
    };
    let t_iron = plates(Metal::Iron, iron + steel_iron);
    let t_copper = plates(Metal::Copper, copper + red_copper);

    // Engines take 20 assembler crafts once the engine research unlocks them, on a free pad or else the first
    // assembler a switch could take.
    let t_engine = match engine_crafter(sim) {
        Some((_, c)) if engines_to_load == 0 => (c.run_end + TAKE_MARGIN - tick).max(0),
        Some((_, c)) => {
            let unlock = sim.unlock_tick(ENGINE).map_or(0, |t| (t - tick).max(0));
            (c.run_end - tick).max(unlock) + engines_to_load * ENGINE_TICKS + TAKE_MARGIN
        }
        None => {
            let unlock = sim.unlock_tick(ENGINE).map_or(0, |t| (t - tick).max(0));
            let pad = if engine_pad { unlock } else { unlock.max(busy.iter().map(|e| e.1).min().unwrap_or(t_red.min(t_green))) };
            if engines_to_load == 0 { 0 } else { pad + engines_to_load * ENGINE_TICKS + TAKE_MARGIN }
        }
    };

    // The locomotive is crafted once the row has smelted all its steel.
    let t_steel = if loco_done { 0 } else { steel_finish(sim, l) + LOCO_TICKS };

    // Every expansion still to place delays the pipelines it feeds by at least its own hand-crafting.
    let setup = setup_ticks(sim, l, cfg);

    ([t_research, t_red, t_green, t_science, t_hand, t_iron, t_copper, t_engine, t_steel], setup)
}

// ---------------------------------------------------------------------------------------------------------------
// MicroDomain
// ---------------------------------------------------------------------------------------------------------------

/// Stable hash of an assembler's recipe (0 for none).
fn recipe_hash(recipe: Option<&str>) -> u64 {
    recipe.map_or(0, |r| {
        let mut h = FxHasher::default();
        r.hash(&mut h);
        h.finish() | 1
    })
}

/// Field assemblers as a sorted multiset of (recipe hash, count).
fn assembler_multiset(sim: &SimState<'_>) -> Vec<(u64, u8)> {
    let mut hashes: Vec<u64> = factory(sim).crafters.iter().filter(|c| c.electric).map(|c| recipe_hash(c.recipe)).collect();
    hashes.sort_unstable();
    let mut out: Vec<(u64, u8)> = Vec::new();
    for h in hashes {
        match out.last_mut() {
            Some(e) if e.0 == h => e.1 = e.1.saturating_add(1),
            _ => out.push((h, 1)),
        }
    }
    out
}

fn post_key(sim: &SimState<'_>, st: &Progress) -> PostKey {
    let delivered = research(sim).map_or([0, 0], |r| r.delivered);
    PostKey {
        build: std::array::from_fn(|k| if k < Machine::ALL.len() { placed(sim, Machine::ALL[k]) as u8 } else { st.post.target }),
        assemblers: assembler_multiset(sim),
        stages: [st.steel, st.engines, u8::from(st.loco_kit), u8::from(st.done)],
        research: [delivered[0] / 20, delivered[1] / 20, st.post.kits_queued / 30],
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
    // Same-key states hold the same recipe multiset; align crafters by recipe so permutations compare like for like.
    let mut crafters: Vec<&Crafter> = f.crafters.iter().collect();
    crafters.sort_by_key(|c| (c.electric, c.recipe));
    for c in crafters {
        let uncollected = (c.loaded * c.product.1 - c.credited).max(0);
        v.extend([c.loaded, uncollected, -c.run_end.max(tick), c.fuel_until.unwrap_or(0)]);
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
    v.push(st.post.kits_queued);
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
        let next = execute(sim, state, *action, &layout.base, cfg, Some(&layout.data))?;
        super::finish_task(sim);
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

/// Split 2 from power-handoff `seeds` (each tagged in [`PostProgress::seed`]): completions fastest first, each with its
/// seed tag.
pub fn search<'a, 'p>(
    seeds: Vec<SeedState<'a, Progress, GotlapPostAction>>,
    layout: &'a PostLayout<'p>,
    cfg: &GotlapConfig,
    opts: &TimeBeamOptions,
    shared: Option<&SharedCutoff>,
) -> (Vec<SeedState<'a, Progress, GotlapPostAction>>, usize) {
    let started = std::time::Instant::now();
    let debug = std::env::var_os("GOTLAP_DEBUG").is_some();
    let starts: Vec<(SimState<'a>, Progress)> = if debug { seeds.iter().map(|s| (s.sim.clone_with(Some(false)), s.state.clone())).collect() } else { Vec::new() };
    if debug {
        println!("    split2 {cfg}: seeds at {:?}", seeds.iter().map(SeedState::tick).collect::<Vec<_>>());
    }
    let from: Vec<i64> = seeds.iter().map(SeedState::tick).collect();
    let res = time_beam_search_shared::<GotlapSplit2>(seeds, layout, cfg, opts, shared);
    if debug {
        let ticks: Vec<i64> = res.completions.iter().map(SeedState::tick).collect();
        println!("    split2 {cfg} from {from:?}: {ticks:?} {:?} ({:.1}s)", res.stats, started.elapsed().as_secs_f64());
        if let (Some(best), [(sim, st)]) = (res.completions.first(), starts.as_slice()) {
            println!("    split2 {cfg} from {from:?} timeline {}: {}", best.tick(), timeline(sim.clone_with(Some(false)), st.clone(), &best.history, layout, cfg));
        }
    }
    (res.completions, res.stats.expanded)
}

/// Debug output for Split-2 `history` replayed from `sim`: the tick of each placement and assembler recipe, then the
/// research gates (completion plus the gate margin).
fn timeline<'a>(mut sim: SimState<'a>, mut st: Progress, history: &[GotlapPostAction], layout: &'a PostLayout<'_>, cfg: &GotlapConfig) -> String {
    let mut out = String::from("builds and recipes");
    let terms = std::env::var("GOTLAP_DEBUG").is_ok_and(|v| v == "2");
    for a in history {
        let Ok(next) = GotlapSplit2::execute_action(&mut sim, &st, a, layout, cfg) else {
            out.push_str(" (replay failed)");
            break;
        };
        st = next;
        match *a {
            GotlapPostAction::SetRecipe { machine, recipe } => {
                out.push_str(&format!(" {}:{}#{machine}", sim.tick, layout.data.assembler_recipe(recipe).unwrap_or("?")));
            }
            GotlapPostAction::PlaceMachine { kind } => out.push_str(&format!(" {}:+{kind:?}", sim.tick)),
            GotlapPostAction::LoadLabs if terms => out.push_str(&format!(" {}:labs", sim.tick)),
            _ => {}
        }
        if terms && matches!(a, GotlapPostAction::SetRecipe { .. } | GotlapPostAction::PlaceMachine { .. } | GotlapPostAction::Invest { .. }) {
            let (t, setup) = h_split2_terms(&sim, &st, &layout.base, &layout.data, cfg);
            let named: Vec<String> = H_TERMS.iter().zip(t).map(|(n, v)| format!("{n} {v}")).collect();
            out.push_str(&format!(" [h {}: {}, setup {setup}]", h_split2(&sim, &st, &layout.base, &layout.data, cfg), named.join(", ")));
        }
        if terms && let GotlapPostAction::Invest { kind } = *a {
            out.push_str(&format!(" {}:?{kind:?}", sim.tick));
        }
    }
    out.push_str(" | gates");
    if let Some(r) = research(&sim) {
        for (t, done) in r.techs.iter().zip(&r.done) {
            out.push_str(&format!(" {}:{}", t.name, done.map_or(-1, |d| d + crate::sim::RESEARCH_GATE_MARGIN)));
        }
    }
    out
}

#[cfg(test)]
#[path = "post_micro_tests.rs"]
mod tests;
