//! Cloneable TAS simulation engine for schedule search.
//!
//! [`SimState`] tracks the character (tick, position, inventory, hand-crafting queue) and conservative models of
//! the machines it builds (drill-fed furnaces, the self-feeding coal loop, stone drills, labs). Every action
//! advances the state exactly as the runner would; with `record_steps` it also emits the matching `Step`s. As in
//! the runner, steps after a walk run while its final leg is under way: reach-limited steps (build, put, take,
//! recipe) fire once the target comes into reach, and only `mine` and `walk` wait for arrival. Search code clones
//! states cheaply with `record_steps = false`, then replays the winning schedule with `record_steps = true`.

use std::fmt;
use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::blocks::placement_tiles;
use crate::sites::{PoiRouter, WalkMap, at, dist, walk_path, walk_ticks};
use crate::trace_diff::StepRecorder;
use crate::types::{CoalLoop, DrillFurnaceSlot, EntityPlacement, Plan, Point, Prototypes, Sites, Step, StepKind, Tile};

mod factory;
pub use factory::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimConfig {
    pub trickle_all: bool,
    pub strict_crafting: bool,
    pub slot_limit: Option<i64>,
    pub split_smelter_fuel: bool,
    pub coal_saturation: bool,
    /// Bound smelters by the runner's worst case: refuelling a drill that may have run dry restarts its first-plate
    /// latency ([`Smelter::restart_drill_if_dry`]), and taking every plate keeps only hand-fed ore that is surely
    /// still unsmelted ([`Smelter::drain`]).
    pub runner_bounds: bool,
    /// Exact replays wait so that walks search estimated (neither end a route POI nor clear of planned buildings)
    /// arrive no earlier than search planned: takes then find at least the output search credited. They also treat
    /// drills as possibly dry as early as search does.
    pub pad_estimated_walks: bool,
    pub non_blocking_items: &'static [&'static str],
}

impl SimConfig {
    pub const GOTLAP: Self = Self {
        trickle_all: true,
        strict_crafting: true,
        slot_limit: Some(70),
        split_smelter_fuel: true,
        coal_saturation: true,
        runner_bounds: false,
        pad_estimated_walks: false,
        non_blocking_items: &["rail"],
    };
}

pub const PENDING_GUARD: i64 = 300;

/// Ticks a hand-craft may reach the character after the sim lands it, beyond [`SAFETY`], early in a queue run
/// (see [`SimState::queue_lag`]).
pub const QUEUE_LAG: i64 = 45;
/// Ticks of a queue run per tick the run may catch up on the sim (see [`SimState::queue_lag`]).
pub const QUEUE_CATCH_UP: i64 = 200;
/// Most ticks [`SimState::queue_lag`] allows.
pub const QUEUE_LAG_MAX: i64 = 150;
/// How long [`SimState::landed`] remembers a landed hand-craft: as long as the queue may lag.
pub const LANDED_KEEP: i64 = QUEUE_LAG_MAX;
pub const SAFETY: i64 = 24; // tick buffer for plate/craft readiness
/// Conservative burn ticks per fuel item (real drill: 1600t, furnace: 2667t).
pub const FUEL_TICKS_COAL: i64 = 1520;
pub const FUEL_TICKS_WOOD: i64 = 760;
pub const SMELT_TICKS_DRILL: i64 = 252; // conservative ticks per plate when drill-limited (real 240)
pub const SMELT_TICKS_ORE: i64 = 204; // conservative ticks per plate while hand-fed ore remains (real 192)
/// Ticks per hand-mined ore (120 mining + 1 per operation, measured). Character activity durations must not exceed
/// the runner's: when the sim runs behind, a later `wait` for crafts queued earlier ends before the items exist.
pub const MINE_ORE_TICKS: i64 = 121;
pub const OUTPUT_CAP: i64 = 90; // furnace output stack is 100; stop counting at 90
pub const STONE_DRILL_FUEL_TICKS: i64 = 1450; // conservative burn ticks per coal in a stone drill
pub const LAB_DONE_MARGIN: i64 = 60;
/// The runner fires build/put/take as soon as the target centre is within ~10.8-11.5 tiles (reach 10 plus the
/// entity's half-size); model reach entry slightly late so the sim never credits a take too early.
pub const REACH_ENTRY_MARGIN: f64 = 0.7;
/// Ticks an exact replay may run behind a fast-routing search sim (estimated walks between non-POI points).
pub const FAST_ROUTING_LAG: i64 = 90;
pub const ARRIVAL_MARGIN: i64 = 2; // items must be ready this many ticks before arrival to skip an explicit `wait`

/// Burn ticks per item of `fuel`.
pub fn fuel_ticks(fuel: &str) -> i64 {
    if fuel == "wood" { FUEL_TICKS_WOOD } else { FUEL_TICKS_COAL }
}

/// A simulation failure inside the sim or a goal's task execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimError(pub String);

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SimError {}

pub type SimResult<T> = Result<T, SimError>;

macro_rules! sim_bail {
    ($($arg:tt)*) => { return Err($crate::sim::SimError(format!($($arg)*))) };
}
pub(crate) use sim_bail;

/// A step comment formatted only when steps are recorded.
macro_rules! note {
    ($sim:expr, $($arg:tt)*) => {
        if $sim.record_steps { format!($($arg)*) } else { String::new() }
    };
}
pub(crate) use note;

/// `v` in hundredths, rounded, for cache keys.
fn round2(v: f64) -> i64 {
    (v * 100.0).round() as i64
}

/// Distance along the polyline `path` at which it first comes within `radius` of `target`, or None if never.
pub fn reach_entry_distance(path: &[Point], target: Point, radius: f64) -> Option<f64> {
    let mut run = 0.0;
    for w in path.windows(2) {
        let (p, q) = (w[0], w[1]);
        let (fx, fy) = (p.x - target.x, p.y - target.y);
        let c = fx * fx + fy * fy - radius * radius;
        if c <= 0.0 {
            return Some(run);
        }
        let length = dist(p, q);
        if length > 0.0 {
            // Smallest u in [0, length] with |p + u * (q - p) / length - target| = radius.
            let b = (fx * (q.x - p.x) + fy * (q.y - p.y)) / length;
            let disc = b * b - c;
            if disc >= 0.0 {
                let u = -b - disc.sqrt();
                if (0.0..=length).contains(&u) {
                    return Some(run + u);
                }
            }
        }
        run += length;
    }
    None
}

mod character;
mod craft;
mod events;
mod route;
mod service;
mod smelter;
#[cfg(test)]
mod tests;

pub use events::*;
pub use route::*;
pub use service::*;
pub use smelter::*;

// ---------------------------------------------------------------------------------------------------------------
// SimState
// ---------------------------------------------------------------------------------------------------------------

/// Which smelter list an operation works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metal {
    Iron,
    Copper,
}

impl Metal {
    pub fn plate(self) -> &'static str {
        match self {
            Metal::Iron => "iron-plate",
            Metal::Copper => "copper-plate",
        }
    }

    pub fn ore(self) -> &'static str {
        match self {
            Metal::Iron => "iron-ore",
            Metal::Copper => "copper-ore",
        }
    }
}

/// Something [`SimState`] can wait for: production thresholds and the loss/deadline events a wait must not skip.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Inventory<'a>(Vec<(&'a str, i64)>);

impl<'a> Inventory<'a> {
    pub fn get(&self, item: &str) -> i64 {
        self.0.iter().find(|(k, _)| *k == item).map_or(0, |e| e.1)
    }

    pub fn add(&mut self, item: &'a str, amount: i64) {
        match self.0.iter_mut().find(|(k, _)| *k == item) {
            Some(e) => e.1 += amount,
            None => self.0.push((item, amount)),
        }
    }

    pub fn set(&mut self, item: &'a str, amount: i64) {
        match self.0.iter_mut().find(|(k, _)| *k == item) {
            Some(e) => e.1 = amount,
            None => self.0.push((item, amount)),
        }
    }

    pub fn slots(&self, p: &Prototypes) -> i64 {
        self.0.iter().filter(|(_, count)| *count > 0).map(|&(item, count)| {
            let stack = p.items.get(item).map_or(1, |i| i.stack_size.max(1));
            1 + (count - 1) / stack
        }).sum()
    }

    /// Positive counts, sorted by item.
    pub fn positive(&self) -> Vec<(&'a str, i64)> {
        let mut v: Vec<_> = self.0.iter().copied().filter(|e| e.1 > 0).collect();
        v.sort();
        v
    }
}

/// Stateful TAS compiler tracking simulated tick, inventory, crafts, and machine production.
#[derive(Debug, Clone)]
pub struct SimState<'a> {
    pub cfg: SimConfig,
    pub factory: Option<Box<Factory<'a>>>,
    pub sites: &'a Sites,
    pub p: &'a Prototypes,
    pub route_cache: &'a RouteCache,
    pub reach: f64,
    pub reach_entry: f64,
    pub speed: f64,
    pub record_steps: bool,
    pub fast_routing: bool,
    pub tick: i64,
    /// Tick the current walk arrives; later steps overlap its final leg.
    pub walk_end: i64,
    /// (start tick, from, to, ticks) of the final walk leg.
    pub leg: Option<(i64, Point, Point, i64)>,
    pub pos: Point,
    /// Tiles built so far (sorted, distinct): walk-blocked on top of `sites.walk_blocked`.
    pub built: Arc<[Tile]>,
    pub steps: Vec<Step>,
    pub inv: Inventory<'a>,
    pub craft_end: i64,
    /// Tick the hand-crafting queue's current run started (see [`SimState::queue_lag`]).
    pub queue_since: i64,
    /// (ready_tick, item, count)
    pub pending: Vec<(i64, &'a str, i64)>,
    /// Hand-crafts that landed within the last [`LANDED_KEEP`] ticks, as `pending` held them.
    pub landed: Vec<(i64, &'a str, i64)>,
    pub iron_smelters: Vec<Smelter>,
    pub copper_smelters: Vec<Smelter>,
    pub coal_state: Option<CoalLoopState<'a>>,
    pub stone_drills: Vec<StoneDrillState>,
    pub power_built: bool,
    pub boiler_fuel_until: i64,
    pub labs_built: usize,
    pub lab_busy_until: Vec<i64>,
    pub active_tech: Option<&'static str>,
    /// (tech, tick its research is modelled to finish), in the order first scheduled.
    research: Arc<[(&'static str, i64)]>,
    /// Diagnostics hook: records each emitted step's predicted completion tick (`trace_diff`). `None` in search.
    pub tracer: Option<Box<StepRecorder>>,
    /// Test hook: walk via these waypoints instead of routing.
    #[cfg(test)]
    pub fixed_route: Option<Vec<Point>>,
}

impl<'a> SimState<'a> {
    /// A fresh state at spawn on `route_cache.sites`.
    pub fn new(route_cache: &'a RouteCache, prototypes: &'a Prototypes, record_steps: bool, fast_routing: bool) -> Self {
        let sites: &'a Sites = &route_cache.sites;
        let mut inv = Inventory::default();
        for (item, n) in [("wood", 1), ("pistol", 1), ("firearm-magazine", 2), ("burner-mining-drill", 1), ("stone-furnace", 1)] {
            inv.add(item, n);
        }
        Self {
            cfg: SimConfig::default(),
            factory: None,
            sites,
            p: prototypes,
            route_cache,
            reach: prototypes.character.reach_distance - 0.8,
            reach_entry: prototypes.character.reach_distance + REACH_ENTRY_MARGIN,
            speed: prototypes.character.running_speed,
            record_steps,
            fast_routing,
            tick: 0,
            walk_end: 0,
            leg: None,
            pos: sites.spawn,
            built: Arc::from(Vec::new()),
            steps: Vec::new(),
            inv,
            craft_end: 0,
            queue_since: 0,
            pending: Vec::new(),
            landed: Vec::new(),
            iron_smelters: Vec::new(),
            copper_smelters: Vec::new(),
            coal_state: None,
            stone_drills: Vec::new(),
            power_built: false,
            boiler_fuel_until: 0,
            labs_built: 0,
            lab_busy_until: Vec::new(),
            active_tech: None,
            research: Arc::from(Vec::new()),
            tracer: None,
            #[cfg(test)]
            fixed_route: None,
        }
    }

    /// Independent copy sharing immutable map data and the route cache.
    pub fn clone_with(&self, record_steps: Option<bool>) -> Self {
        let record = record_steps.unwrap_or(self.record_steps);
        let mut new = Self { steps: Vec::new(), ..self.clone_shallow() };
        new.record_steps = record;
        if record {
            new.steps = self.steps.clone();
        }
        new
    }

    fn clone_shallow(&self) -> Self {
        Self {
            cfg: self.cfg,
            factory: self.factory.clone(),
            sites: self.sites,
            p: self.p,
            route_cache: self.route_cache,
            reach: self.reach,
            reach_entry: self.reach_entry,
            speed: self.speed,
            record_steps: self.record_steps,
            fast_routing: self.fast_routing,
            tick: self.tick,
            walk_end: self.walk_end,
            leg: self.leg,
            pos: self.pos,
            built: self.built.clone(),
            steps: Vec::new(),
            inv: self.inv.clone(),
            craft_end: self.craft_end,
            queue_since: self.queue_since,
            pending: self.pending.clone(),
            landed: self.landed.clone(),
            iron_smelters: self.iron_smelters.clone(),
            copper_smelters: self.copper_smelters.clone(),
            coal_state: self.coal_state.clone(),
            stone_drills: self.stone_drills.clone(),
            power_built: self.power_built,
            boiler_fuel_until: self.boiler_fuel_until,
            labs_built: self.labs_built,
            lab_busy_until: self.lab_busy_until.clone(),
            active_tech: self.active_tech,
            research: self.research.clone(),
            tracer: self.tracer.clone(),
            #[cfg(test)]
            fixed_route: self.fixed_route.clone(),
        }
    }

    pub fn smelters(&self, metal: Metal) -> &Vec<Smelter> {
        match metal {
            Metal::Iron => &self.iron_smelters,
            Metal::Copper => &self.copper_smelters,
        }
    }

    pub fn smelters_mut(&mut self, metal: Metal) -> &mut Vec<Smelter> {
        match metal {
            Metal::Iron => &mut self.iron_smelters,
            Metal::Copper => &mut self.copper_smelters,
        }
    }

    /// Tick research of `tech` is modelled to finish, if scheduled.
    pub fn tech_done_tick(&self, tech: &str) -> Option<i64> {
        self.research.iter().find(|(t, _)| *t == tech).map(|&(_, tick)| tick)
    }

    /// Record that research of `tech` is modelled to finish at `tick` (replacing any earlier estimate).
    pub fn set_tech_done(&mut self, tech: &'static str, tick: i64) {
        let mut research = self.research.to_vec();
        match research.iter_mut().find(|(t, _)| *t == tech) {
            Some(e) => e.1 = tick,
            None => research.push((tech, tick)),
        }
        self.research = Arc::from(research);
    }

    /// Every scheduled research as (tech, modelled finish tick).
    pub fn research_done(&self) -> impl Iterator<Item = (&'static str, i64)> + '_ {
        self.research.iter().copied()
    }

    /// Whether a character fits at `point` with the tiles built so far.
    pub fn clear(&self, point: Point) -> bool {
        let extra = &self.built;
        crate::sites::point_clear(point, |t| self.sites.walk_blocked.contains(&t) || extra.binary_search(&t).is_ok())
    }

    fn push(&mut self, step: Step) {
        if let Some(t) = self.tracer.as_deref_mut() {
            t.on_step(&step, self.steps.len(), self.tick, self.walk_end);
        }
        self.steps.push(step);
    }

    fn step(kind: StepKind, comment: &str) -> Step {
        let mut s = Step::new(kind);
        if !comment.is_empty() {
            s.comment = Some(comment.to_string());
        }
        s
    }

    fn step_at(kind: StepKind, pos: Point, comment: &str) -> Step {
        let mut s = Self::step(kind, comment);
        s.x = Some(pos.x);
        s.y = Some(pos.y);
        s
    }

}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_support {
    use serde_json::{Value, json};

    use crate::types::SeedMap;

    fn patch(name: &str, xs: std::ops::Range<i32>, ys: std::ops::Range<i32>) -> Vec<Value> {
        xs.flat_map(|x| ys.clone().map(move |y| json!({"name": name, "x": x as f64 + 0.5, "y": y as f64 + 0.5, "amount": 500})))
            .collect()
    }

    /// A small synthetic seed map as raw JSON.
    pub fn mini_map_value() -> Value {
        let mut resources = patch("iron-ore", -40..-32, 10..16);
        resources.extend(patch("copper-ore", 30..36, -30..-24));
        resources.extend(patch("stone", -10..-6, -40..-36));
        resources.extend(patch("coal", -30..-25, -30..-25));
        json!({
            "seed": 1, "spawn": {"x": 0, "y": 0}, "map_exchange_string": ">>>test<<<",
            "resources": resources,
            "rocks": [{"name": "huge-rock", "x": -20.0, "y": 20.0}, {"name": "big-rock", "x": 3.0, "y": 3.0}],
            "trees": [{"name": "tree-01", "x": -4.5, "y": -5.5}, {"name": "tree-01", "x": -36.5, "y": 12.5},
                      {"name": "tree-01", "x": -25.5, "y": 5.5}],
            "cliffs": [],
            "water_tiles": (-34..-30).map(|x| json!({"name": "water", "x": x, "y": 12})).collect::<Vec<_>>(),
        })
    }

    pub fn mini_map() -> SeedMap {
        serde_json::from_value(mini_map_value()).unwrap()
    }
}
