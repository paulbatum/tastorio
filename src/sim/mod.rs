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
    pub non_blocking_items: &'static [&'static str],
}

impl SimConfig {
    pub const GOTLAP: Self = Self {
        trickle_all: true,
        strict_crafting: true,
        slot_limit: Some(70),
        split_smelter_fuel: true,
        coal_saturation: true,
        non_blocking_items: &["rail"],
    };
}

pub const PENDING_GUARD: i64 = 300;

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

// ---------------------------------------------------------------------------------------------------------------
// Machines
// ---------------------------------------------------------------------------------------------------------------

/// Cumulative fuel inserts minus the minimum burn implied by observed production.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuelBounds {
    pub put: i64,
    pub per_unit_milli: i64,
}

impl FuelBounds {
    pub fn content_hi(&self, produced_lo: i64) -> i64 {
        (self.put - produced_lo * self.per_unit_milli / 1000).max(0)
    }

    fn room(&self, produced_lo: i64) -> i64 {
        (45 - self.content_hi(produced_lo)).max(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuelBounds2 {
    pub drill: FuelBounds,
    pub furnace: FuelBounds,
}

impl FuelBounds2 {
    pub fn new(put: i64) -> Self {
        Self { drill: FuelBounds { put, per_unit_milli: 150 }, furnace: FuelBounds { put, per_unit_milli: 72 } }
    }

    fn top_up(&self, sm: &Smelter, requested: i64) -> (i64, i64) {
        let drill = requested.min(self.drill.room(sm.drill_produced));
        let furnace = ((3 * requested + 4) / 5).min(self.furnace.room(sm.produced_total));
        (drill, furnace)
    }
}

/// A burner drill feeding a stone furnace, optionally topped up with hand-mined ore.
#[derive(Debug, Clone, PartialEq)]
pub struct Smelter {
    pub slot: DrillFurnaceSlot,
    /// "iron-plate" or "copper-plate".
    pub item: &'static str,
    pub last_tick: i64,
    pub fuel_until: i64,
    pub stored: i64,
    /// Ticks of progress toward the next plate.
    pub acc: i64,
    /// Hand-fed ore not yet smelted.
    pub extra_ore: i64,
    pub produced_total: i64,
    /// Plates made without hand-fed ore establish a lower bound on drill work.
    drill_produced: i64,
    /// Enables backfilling the fuel bounds even when no plan steps were recorded.
    drill_fuel_put: i64,
}

impl Smelter {
    pub fn new(slot: DrillFurnaceSlot, item: &'static str, last_tick: i64, fuel_until: i64) -> Self {
        Self { slot, item, last_tick, fuel_until, stored: 0, acc: 0, extra_ore: 0, produced_total: 0, drill_produced: 0, drill_fuel_put: 0 }
    }

    pub fn advance(&mut self, now: i64) {
        if now <= self.last_tick {
            return;
        }
        let (mut t, end) = (self.last_tick, now.min(self.fuel_until));
        while t < end && self.stored < OUTPUT_CAP {
            let made;
            if self.extra_ore > 0 {
                let need = (SMELT_TICKS_ORE - self.acc).max(0);
                if end - t < need {
                    self.acc += end - t;
                    break;
                }
                t += need;
                self.acc = 0;
                self.extra_ore -= 1;
                made = 1;
            } else {
                let total = self.acc + end - t;
                self.acc = total.rem_euclid(SMELT_TICKS_DRILL);
                t = end;
                made = total.div_euclid(SMELT_TICKS_DRILL).min(OUTPUT_CAP - self.stored);
                self.drill_produced += made;
            }
            self.stored += made;
            self.produced_total += made;
        }
        if self.stored >= OUTPUT_CAP {
            self.stored = OUTPUT_CAP;
            self.acc = 0;
        }
        self.last_tick = now;
    }

    pub fn available(&mut self, now: i64) -> i64 {
        self.advance(now);
        self.stored
    }

    pub fn take_plates(&mut self, now: i64, count: i64) {
        self.advance(now);
        self.stored = (self.stored - count).max(0);
    }

    pub fn next_plate_tick(&self) -> i64 {
        let rate = if self.extra_ore > 0 { SMELT_TICKS_ORE } else { SMELT_TICKS_DRILL };
        self.last_tick + (rate - self.acc).max(1) + SAFETY
    }

    pub fn refuel(&mut self, now: i64, amount: i64, fuel_item: &str) {
        self.advance(now);
        self.fuel_until = self.fuel_until.max(now) + amount * fuel_ticks(fuel_item);
        self.drill_fuel_put += amount;
    }

    pub fn put_ore(&mut self, now: i64, count: i64) {
        self.advance(now);
        self.extra_ore += count;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoalLoopState<'a> {
    pub coal_loop: &'a CoalLoop,
    pub start_tick: i64,
    pub taken: Vec<i64>,
}

impl CoalLoopState<'_> {
    /// Each drill nets >= 1 coal per 300 ticks, capped at 46 so >= 4 coal always stays in the loop.
    pub fn available(&self, idx: usize, now: i64) -> i64 {
        let elapsed = (now - self.start_tick - 300).max(0);
        46.min((elapsed.div_euclid(300) - self.taken[idx]).max(0))
    }

    pub fn total_available(&self, now: i64) -> i64 {
        (0..self.coal_loop.drills.len()).map(|i| self.available(i, now)).sum()
    }
}

/// Stock re-accrues only from the preceding take (time spent at the cap is lost).
fn saturated_stock((stock, tick): (i64, i64), now: i64) -> i64 {
    (stock + (now - tick).max(0) / 300).min(46)
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoneDrillState {
    /// Drill position.
    pub drill: Point,
    pub chest: Point,
    pub stand: Point,
    pub start_tick: i64,
    pub fuel_until: i64,
    pub taken: i64,
}

impl StoneDrillState {
    pub fn new(drill: Point, chest: Point, stand: Point, start_tick: i64, fuel_until: i64) -> Self {
        Self { drill, chest, stand, start_tick, fuel_until, taken: 0 }
    }

    pub fn available(&self, now: i64) -> i64 {
        let elapsed = now.min(self.fuel_until) - self.start_tick - 240;
        if elapsed < 250 {
            return 0;
        }
        (elapsed.div_euclid(250) - self.taken).max(0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------------------------------------------

/// Waypoints (excluding the start) and total walk ticks.
pub type Route = (Arc<[Point]>, i64);
type RouteKey = (i64, i64, i64, i64);

#[derive(Default)]
struct RouteCaches {
    statics: FxHashMap<RouteKey, Option<Route>>,
    dynamic: FxHashMap<(RouteKey, Arc<[Tile]>), Route>,
}

/// Memoised walk routes. Routes clear of `sites_after` (every planned building) stay valid all run and are
/// shared; other routes are keyed by the tiles built so far (on top of `sites.walk_blocked`).
///
/// With a [`PoiRouter`] over `sites_after` (see `with_poi_router`), walks between two of its POIs use its
/// precomputed grid-shortest smoothed paths: an O(1) lock-free lookup, identical in search and replay.
pub struct RouteCache {
    pub sites: Arc<Sites>,
    pub sites_after: Option<Arc<Sites>>,
    /// Exact routes between the layout's static points of interest, over `sites_after`.
    pub poi: Option<Arc<PoiRouter>>,
    pub speed: f64,
    caches: Mutex<RouteCaches>,
}

impl fmt::Debug for RouteCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouteCache").field("speed", &self.speed).finish_non_exhaustive()
    }
}

impl RouteCache {
    pub fn new(sites: Arc<Sites>, sites_after: Option<Arc<Sites>>, speed: f64) -> Self {
        Self { sites, sites_after, poi: None, speed, caches: Mutex::new(RouteCaches::default()) }
    }

    /// Route walks between `router`'s POIs through it. Its grid must be `sites_after`'s walk-blocked tiles and
    /// its POIs clear there, so its paths stay valid whatever has been built.
    pub fn with_poi_router(mut self, router: Arc<PoiRouter>) -> Self {
        assert!(self.sites_after.is_some(), "a PoiRouter routes over sites_after");
        assert!((router.speed() - self.speed).abs() < 1e-12, "PoiRouter speed {} != {}", router.speed(), self.speed);
        self.poi = Some(router);
        self
    }

    /// The precomputed route from `start` to `end` if both are POIs of the router and a walk exists.
    #[inline]
    pub fn poi_route(&self, start: Point, end: Point) -> Option<Route> {
        let poi = self.poi.as_deref()?;
        let (a, b) = (poi.poi_index(start)?, poi.poi_index(end)?);
        poi.route(a, b).cloned()
    }

    /// Obstacle-aware grid distance (tiles) between `start` and `end` when either is a POI, else None.
    pub fn poi_distance(&self, start: Point, end: Point) -> Option<f64> {
        let poi = self.poi.as_deref()?;
        if let Some(b) = poi.poi_index(end) {
            return poi.grid_distance(start, b);
        }
        poi.grid_distance(end, poi.poi_index(start)?)
    }

    fn ticks(&self, start: Point, waypoints: &[Point]) -> i64 {
        let mut prev = start;
        waypoints
            .iter()
            .map(|&p| {
                let t = walk_ticks(prev, p, self.speed);
                prev = p;
                t
            })
            .sum()
    }

    /// Waypoints from `start` to `end` and the total walk ticks, with `built` (sorted) tiles blocked on top of
    /// `sites.walk_blocked`.
    pub fn route(&self, start: Point, end: Point, built: &Arc<[Tile]>) -> SimResult<Route> {
        if dist(start, end) <= 0.1 {
            return Ok((Arc::from(Vec::new()), 0));
        }
        if let Some(found) = self.poi_route(start, end) {
            return Ok(found);
        }
        let key = (round2(start.x), round2(start.y), round2(end.x), round2(end.y));
        if let Some(after) = &self.sites_after
            && after.clear(start)
            && after.clear(end)
        {
            let cached = self.caches.lock().unwrap().statics.get(&key).cloned();
            let found = match cached {
                Some(found) => found,
                None => {
                    let found = after.route(start, end).ok().map(|w| {
                        let ticks = self.ticks(start, &w);
                        (Arc::from(w), ticks)
                    });
                    self.caches.lock().unwrap().statics.insert(key, found.clone());
                    found
                }
            };
            if let Some(found) = found {
                return Ok(found);
            }
        }
        let dkey = (key, built.clone());
        if let Some(found) = self.caches.lock().unwrap().dynamic.get(&dkey) {
            return Ok(found.clone());
        }
        let extra: FxHashSet<Tile> = built.iter().copied().collect();
        let map = WalkMap::new(vec![&self.sites.walk_blocked, &extra]);
        let waypoints = map.route(start, end).map_err(|e| SimError(e.to_string()))?;
        let ticks = self.ticks(start, &waypoints);
        let found: Route = (Arc::from(waypoints), ticks);
        self.caches.lock().unwrap().dynamic.insert(dkey, found.clone());
        Ok(found)
    }

    pub fn walk_time(&self, start: Point, end: Point) -> SimResult<i64> {
        Ok(self.route(start, end, &Arc::from(Vec::new()))?.1)
    }

    pub fn static_len(&self) -> usize {
        self.caches.lock().unwrap().statics.len()
    }
}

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

/// Item counts: missing items count 0, and counts may go negative.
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
    /// (ready_tick, item, count)
    pub pending: Vec<(i64, &'a str, i64)>,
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
            pending: Vec::new(),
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
            pending: self.pending.clone(),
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

    // --- Character -------------------------------------------------------------------------------------------

    pub fn sync_crafts(&mut self) {
        if self.factory.as_ref().is_some_and(|f| f.research.is_some()) {
            self.advance_research(self.tick);
        }
        if let Some(t) = self.tracer.as_deref_mut() {
            t.close_open(self.tick);
        }
        if self.pending.is_empty() {
            return;
        }
        let tick = self.tick;
        let mut i = 0;
        while i < self.pending.len() {
            let (ready, item, count) = self.pending[i];
            if ready <= tick {
                self.inv.add(item, count);
                self.pending.remove(i);
            } else {
                i += 1;
            }
        }
    }

    pub fn wait_until(&mut self, tick: i64, comment: &str) {
        if tick > self.tick {
            self.wait(tick - self.tick, comment);
        }
    }

    pub fn wait(&mut self, ticks: i64, comment: &str) {
        if ticks <= 0 {
            return;
        }
        if self.record_steps {
            let mut s = Self::step(StepKind::Wait, comment);
            s.ticks = Some(ticks);
            self.push(s);
        }
        self.tick += ticks;
        self.sync_crafts();
    }

    fn route_waypoints(&self, target: Point) -> SimResult<Arc<[Point]>> {
        #[cfg(test)]
        if let Some(w) = &self.fixed_route {
            let mut w = w.clone();
            w.push(target);
            return Ok(Arc::from(w));
        }
        Ok(self.route_cache.route(self.pos, target, &self.built)?.0)
    }

    /// Walk to `target`. The runner issues one `walk` step per waypoint, each waiting for the previous walk to
    /// arrive, and runs the steps after the last one while it walks: `tick` moves to the start of the final leg.
    pub fn walk_to(&mut self, target: Point, comment: &str) -> SimResult<()> {
        if dist(self.pos, target) <= 0.1 {
            return Ok(());
        }
        let (before, last): (i64, (Point, Point, i64));
        let fast = self.fast_routing && !self.record_steps;
        // Search walks between layout POIs take the exact precomputed route; other fast walks are estimated.
        let exact = if fast { self.route_cache.poi_route(self.pos, target).map(|r| r.0) } else { None };
        if fast && exact.is_none() {
            let euclid = walk_ticks(self.pos, target, self.speed);
            let ticks = match self.route_cache.poi_distance(self.pos, target) {
                // Grid distance already includes detours (in the runner's octile metric).
                Some(d) => euclid.max((d / self.speed).ceil() as i64),
                None => {
                    let factor = if dist(self.pos, target) > 25.0 { 1.15 } else { 1.05 };
                    (euclid as f64 * factor).ceil() as i64
                }
            };
            before = 0;
            last = (self.pos, target, ticks);
        } else {
            let waypoints = match exact {
                Some(w) => w,
                None => self.route_waypoints(target)?,
            };
            if self.record_steps {
                let first = self.steps.len();
                for &w in waypoints.iter() {
                    let c = if w == target { comment } else { "Walk around obstacles" };
                    let mut s = Self::step_at(StepKind::Walk, w, "");
                    s.comment = Some(c.to_string());
                    self.push(s);
                }
                if let Some(t) = self.tracer.as_deref_mut() {
                    t.walk_legs(first, self.pos, &waypoints, self.route_cache.speed);
                }
            }
            let mut prev = self.pos;
            let mut sum = 0;
            let mut leg = (prev, prev, 0);
            for (i, &w) in waypoints.iter().enumerate() {
                let t = walk_ticks(prev, w, self.speed);
                if i + 1 < waypoints.len() {
                    sum += t;
                } else {
                    leg = (prev, w, t);
                }
                prev = w;
            }
            before = sum;
            last = leg;
        }
        let start = self.tick.max(self.walk_end) + before;
        let (a, b, ticks) = last;
        self.leg = Some((start, a, b, ticks));
        self.walk_end = start + ticks;
        self.tick = start;
        self.pos = target;
        self.sync_crafts();
        Ok(())
    }

    pub fn arrive(&mut self) {
        if self.walk_end > self.tick {
            self.tick = self.walk_end;
            self.sync_crafts();
        }
    }

    /// First tick a reach-limited step (build, put, take, recipe) aimed at `target` can run. The runner retries
    /// such steps every tick, so they fire as soon as the final walk leg brings `target` into reach.
    pub fn reach_tick(&self, target: Point) -> i64 {
        let Some((start, a, b, ticks)) = self.leg else { return self.tick };
        if self.walk_end <= self.tick {
            return self.tick;
        }
        let path = walk_path(a, b);
        let entry = reach_entry_distance(&path, target, self.reach_entry);
        let length = dist(path[0], path[1]) + dist(path[1], path[2]);
        match entry {
            Some(entry) if length > 0.0 => {
                self.walk_end.min(self.tick.max(start + (ticks as f64 * entry / length).ceil() as i64))
            }
            _ => self.walk_end,
        }
    }

    /// Advance to the tick a reach-limited step aimed at `target` runs (no earlier than `not_before`).
    pub fn reach_at(&mut self, target: Point, not_before: i64) {
        let tick = self.reach_tick(target).max(not_before);
        if tick > self.tick {
            self.tick = tick;
            self.sync_crafts();
        }
    }

    pub fn ensure_stand(&mut self, stand: Point, target: Point, comment: &str) -> SimResult<()> {
        if dist(self.pos, target) > self.reach {
            self.walk_to(stand, comment)?;
        }
        Ok(())
    }

    pub fn craft(&mut self, recipe: &str, count: i64, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        self.sync_crafts();
        if self.cfg.strict_crafting {
            self.check_handcraft(recipe)?;
            self.wait_for_pending_ingredients(recipe);
        }
        let mut leftovers = Vec::new();
        let original_inv = (self.cfg.strict_crafting || self.cfg.slot_limit.is_some()).then(|| self.inv.clone());
        let dur_ticks = match self.consume_for_craft(recipe, count, &mut leftovers) {
            Ok(ticks) => ticks,
            Err(err) => {
                if let Some(inv) = original_inv { self.inv = inv; }
                return Err(err);
            }
        };
        let p = self.p;
        let r = &p.recipes[recipe];
        let (prod_item, prod_amt) = (r.products[0].0.as_str(), r.products[0].1 as i64);
        if self.cfg.slot_limit.is_some() {
            leftovers.push((prod_item, prod_amt * count));
            let room = self.check_inventory_additions(&leftovers);
            leftovers.pop();
            if let Err(err) = room {
                self.inv = original_inv.unwrap();
                return Err(err);
            }
        }
        if self.record_steps {
            let mut s = Self::step(StepKind::Craft, comment);
            s.recipe = Some(r.name.clone());
            s.amount = Some(count);
            self.push(s);
        }
        self.tick += 1;
        let start = self.craft_end.max(self.tick);
        self.craft_end = start + dur_ticks;
        if count > 1 && (self.cfg.trickle_all || recipe == "automation-science-pack") {
            // The queue crafts all intermediates before the final products.
            let unit_ticks = (r.energy * 60.0).ceil() as i64 + 1;
            let sub_ticks = dur_ticks - unit_ticks * count;
            for i in 1..=count {
                self.pending.push((start + sub_ticks + unit_ticks * i + SAFETY, prod_item, prod_amt));
            }
        } else {
            self.pending.push((self.craft_end + SAFETY, prod_item, prod_amt * count));
        }
        self.pending.extend(leftovers.into_iter().map(|(item, n)| (self.craft_end + SAFETY, item, n)));
        Ok(())
    }

    fn check_handcraft(&self, recipe: &str) -> SimResult<()> {
        if !self.p.handcraftable(recipe) {
            sim_bail!("{recipe} is not hand-craftable");
        }
        if self.unlock_tick(recipe).is_none_or(|t| t > self.tick) {
            sim_bail!("{recipe} is locked at tick {}", self.tick);
        }
        Ok(())
    }

    fn wait_for_pending_ingredients(&mut self, recipe: &str) {
        if self.pending.is_empty() {
            return;
        }
        fn collect<'a>(p: &'a Prototypes, recipe: &str, items: &mut FxHashSet<&'a str>) {
            if let Some(r) = p.recipes.get(recipe) {
                for (ingredient, _) in &r.ingredients {
                    if items.insert(ingredient) && p.handcraftable(ingredient) {
                        collect(p, ingredient, items);
                    }
                }
            }
        }

        // Branches share immutable recipe trees and copy the cache only on first use of a recipe.
        let cache = &mut self.factory.get_or_insert_with(Box::default).ingredients;
        if !cache.contains_key(recipe) {
            let mut items = FxHashSet::default();
            collect(self.p, recipe, &mut items);
            Arc::make_mut(cache).insert(self.p.recipes[recipe].name.as_str(), Arc::new(items));
        }
        let ingredients = cache[recipe].clone();
        while let Some((ready, item, _)) = self.pending.iter().copied().find(|&(t, item, _)| {
            t > self.tick && t - self.tick <= PENDING_GUARD && ingredients.contains(item)
        }) {
            self.wait_until(ready, &note!(self, "Wait for queued {item} before crafting {recipe}"));
        }
    }

    /// Deduct ingredients (hand-crafting intermediates as Factorio does) and return total crafting ticks.
    fn consume_for_craft(&mut self, recipe: &str, count: i64, leftovers: &mut Vec<(&'a str, i64)>) -> SimResult<i64> {
        let p = self.p;
        let Some(r) = p.recipes.get(recipe) else { sim_bail!("unknown recipe {recipe}") };
        let mut total_ticks = ((r.energy * 60.0).ceil() as i64 + 1) * count; // +1 tick per craft in 2.1's queue
        for (ing, amt) in &r.ingredients {
            let ing: &'a str = ing.as_str();
            let (need, have) = (*amt as i64 * count, self.inv.get(ing));
            if have >= need {
                self.inv.add(ing, -need);
                continue;
            }
            self.inv.set(ing, 0);
            let short = need - have;
            let Some(sub) = p.recipes.get(ing) else {
                sim_bail!("missing {short} raw ingredient {ing} to craft {count}x {recipe}")
            };
            let sub_prod = sub.products[0].1 as i64;
            let sub_times = (short + sub_prod - 1) / sub_prod;
            if self.cfg.strict_crafting {
                self.check_handcraft(ing)?;
            }
            total_ticks += self.consume_for_craft(ing, sub_times, leftovers)?;
            let leftover = sub_times * sub_prod - short;
            if leftover > 0 {
                if self.cfg.strict_crafting {
                    leftovers.push((ing, leftover));
                } else {
                    self.inv.add(ing, leftover);
                }
            }
        }
        Ok(total_ticks)
    }

    /// Return the tick `need` `item` are in inventory. A step missing items retries silently while the character
    /// walks, so a `wait` is only added when the items would not be ready on arrival.
    pub fn wait_for_item(&mut self, item: &str, need: i64) -> SimResult<i64> {
        self.sync_crafts();
        let mut available = self.inv.get(item);
        if available >= need {
            return Ok(self.tick);
        }
        // The hand-crafting queue finishes in order. Use the batch that completes the requested quantity.
        let mut found = None;
        for &(ready, product, count) in &self.pending {
            if product != item {
                continue;
            }
            available += count;
            if available >= need {
                found = Some(ready);
                break;
            }
        }
        let Some(ready) = found else { sim_bail!("missing {need} {item} (have {})", self.inv.get(item)) };
        if ready > self.walk_end - ARRIVAL_MARGIN {
            self.wait(ready - self.tick, "");
        }
        Ok(ready)
    }

    pub fn build(&mut self, placement: &EntityPlacement, comment: &str) -> SimResult<()> {
        let tiles = placement_tiles(placement, self.p);
        let here = Tile::containing(self.pos);
        if tiles.contains(&here) {
            // Step off the footprint so we never trap ourselves.
            let mut best: Option<(f64, Point)> = None;
            for dx in -3..4 {
                for dy in -3..4 {
                    let t = Tile::new(here.x + dx, here.y + dy);
                    let pt = t.centre();
                    if tiles.contains(&t) || !self.clear(pt) {
                        continue;
                    }
                    let d = dist(pt, self.pos);
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, pt));
                    }
                }
            }
            if let Some((_, pt)) = best {
                self.walk_to(pt, "Step clear of build footprint")?;
            }
        }
        let item = self.intern(&placement.item);
        let ready = self.wait_for_item(item, 1)?;
        self.reach_at(placement.position, ready);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Build, placement.position, comment);
            s.item = Some(placement.item.clone());
            s.direction = placement.direction.map(|d| d.as_str().to_string());
            self.push(s);
        }
        self.inv.add(item, -1);
        self.tick += 1;
        if !self.cfg.non_blocking_items.contains(&item) {
            let mut all: Vec<Tile> = self.built.iter().copied().chain(tiles).collect();
            all.sort();
            all.dedup();
            self.built = Arc::from(all);
        }
        self.sync_crafts();
        Ok(())
    }

    /// An item name with the prototypes' lifetime.
    fn intern(&self, item: &str) -> &'a str {
        let p = self.p;
        if let Some(i) = p.items.get(item) {
            return i.name.as_str();
        }
        if let Some(r) = p.recipes.get(item) {
            return r.name.as_str();
        }
        Box::leak(item.to_string().into_boxed_str())
    }

    pub fn put(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) -> SimResult<()> {
        if amount <= 0 {
            return Ok(());
        }
        let ready = self.wait_for_item(item, amount)?;
        self.reach_at(pos, ready);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Put, pos, comment);
            s.item = Some(item.to_string());
            s.amount = Some(amount);
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, -amount);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }


    fn inventory_with_pending(&self) -> Inventory<'a> {
        let mut inv = self.inv.clone();
        for &(_, item, count) in &self.pending {
            inv.add(item, count);
        }
        inv
    }

    pub fn slots_with_pending(&self) -> i64 {
        self.inventory_with_pending().slots(self.p)
    }

    fn check_inventory_additions(&self, additions: &[(&str, i64)]) -> SimResult<()> {
        if let Some(limit) = self.cfg.slot_limit {
            let mut inv = self.inventory_with_pending();
            for &(item, count) in additions {
                inv.add(self.intern(item), count);
            }
            let slots = inv.slots(self.p);
            if slots > limit {
                sim_bail!("inventory would use {slots} slots (limit {limit})");
            }
        }
        Ok(())
    }

    // Legacy opening tasks call take/mine as infallible actions. Preserve a failure until
    // the search checks the task, even if a later put in that same task frees a slot.
    fn remember_inventory_result(&mut self, result: SimResult<()>) {
        if let Err(error) = result {
            self.factory.get_or_insert_with(Box::default).inventory_error.get_or_insert(error);
        }
    }

    pub(crate) fn check_task_inventory(&self) -> SimResult<()> {
        match self.factory.as_ref().and_then(|f| f.inventory_error.as_ref()) {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    pub fn take(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) {
        let result = self.try_take(pos, item, amount, inventory, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_take(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) -> SimResult<()> {
        if amount <= 0 {
            return Ok(());
        }
        self.check_inventory_additions(&[(item, amount)])?;
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Take, pos, comment);
            s.item = Some(item.to_string());
            s.amount = Some(amount);
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, amount);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }

    /// Take every `item` (no amount) so the real inventory is always >= the simulated `conservative_amt`.
    pub fn take_all(&mut self, pos: Point, item: &str, conservative_amt: i64, inventory: &str, comment: &str) -> SimResult<()> {
        self.check_inventory_additions(&[(item, conservative_amt)])?;
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Take, pos, comment);
            s.item = Some(item.to_string());
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, conservative_amt);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }

    pub fn mine_entity(&mut self, pos: Point, ticks: i64, yields: &[(&str, i64)], comment: &str) {
        let result = self.try_mine_entity(pos, ticks, yields, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_mine_entity(&mut self, pos: Point, ticks: i64, yields: &[(&str, i64)], comment: &str) -> SimResult<()> {
        self.check_inventory_additions(yields)?;
        self.arrive();
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Mine, pos, comment);
            s.amount = Some(1);
            self.push(s);
        }
        self.tick += ticks;
        for &(item, amt) in yields {
            let item = self.intern(item);
            self.inv.add(item, amt);
        }
        self.sync_crafts();
        Ok(())
    }

    pub fn mine_ore(&mut self, pos: Point, count: i64, ticks_per_ore: i64, item: &str, comment: &str) {
        let result = self.try_mine_ore(pos, count, ticks_per_ore, item, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_mine_ore(&mut self, pos: Point, count: i64, ticks_per_ore: i64, item: &str, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        self.check_inventory_additions(&[(item, count)])?;
        self.arrive();
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Mine, pos, comment);
            s.amount = Some(count);
            self.push(s);
        }
        self.tick += count * ticks_per_ore;
        let item = self.intern(item);
        self.inv.add(item, count);
        self.sync_crafts();
        Ok(())
    }

    pub fn set_tech(&mut self, tech: &'static str, comment: &str) {
        if self.record_steps {
            let mut s = Self::step(StepKind::Tech, comment);
            s.tech = Some(tech.to_string());
            self.push(s);
        }
        self.active_tech = Some(tech);
    }

    pub fn set_recipe(&mut self, pos: Point, recipe: &str, comment: &str) {
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Recipe, pos, comment);
            s.recipe = Some(recipe.to_string());
            self.push(s);
        }
        self.tick += 1;
        self.sync_crafts();
    }

    pub fn pause(&mut self, comment: &str) {
        if self.record_steps {
            self.push(Self::step(StepKind::Pause, comment));
        }
    }

    // --- Machines --------------------------------------------------------------------------------------------

    /// Activate split refuelling, including smelters placed by a shared opening.
    pub fn enable_fuel_bounds(&mut self) {
        self.cfg.split_smelter_fuel = true;
        let factory = self.factory.get_or_insert_with(Box::default);
        for (bounds, smelters) in factory.smelter_fuel.iter_mut().zip([&self.iron_smelters, &self.copper_smelters]) {
            for sm in &smelters[bounds.len()..] {
                bounds.push(FuelBounds2::new(sm.drill_fuel_put));
            }
        }
    }

    /// The shared burner opening seeds both slots equally. Powered expansions can
    /// start with the same furnace-to-drill ratio as their subsequent top-ups.
    pub(crate) fn initial_furnace_fuel(&self, drill_fuel: i64) -> i64 {
        if self.cfg.split_smelter_fuel && self.factory.as_ref().is_some_and(|f| f.power.is_some()) {
            (3 * drill_fuel + 4) / 5
        } else {
            drill_fuel
        }
    }

    pub fn place_smelter(
        &mut self,
        slot: &DrillFurnaceSlot,
        metal: Metal,
        fuel_amount: i64,
        label: &str,
        fuel_item: &str,
    ) -> SimResult<()> {
        if self.cfg.split_smelter_fuel && !(0..=45).contains(&fuel_amount) {
            sim_bail!("initial smelter fuel must fit the 45-item limit");
        }
        self.ensure_stand(slot.stand, slot.drill, &note!(self, "Walk to {label}"))?;
        let drill = EntityPlacement { item: "burner-mining-drill".into(), position: slot.drill, direction: Some(slot.direction) };
        self.build(&drill, &note!(self, "Place {label} drill"))?;
        let furnace = EntityPlacement { item: "stone-furnace".into(), position: slot.furnace, direction: None };
        self.build(&furnace, &note!(self, "Place {label} furnace"))?;
        self.put(slot.drill, fuel_item, fuel_amount, "fuel", &note!(self, "Fuel {label} drill"))?;
        let furnace_fuel = self.initial_furnace_fuel(fuel_amount);
        self.put(slot.furnace, fuel_item, furnace_fuel, "fuel", &note!(self, "Fuel {label} furnace"))?;
        // First ore takes 240 ticks + 192 ticks to smelt: count plates from tick + 192 + SAFETY.
        let mut sm = Smelter::new(slot.clone(), metal.plate(), self.tick + 192 + SAFETY, self.tick + fuel_amount * fuel_ticks(fuel_item));
        sm.drill_fuel_put = fuel_amount;
        if self.cfg.split_smelter_fuel {
            self.enable_fuel_bounds();
            let mut bounds = FuelBounds2::new(fuel_amount);
            bounds.furnace.put = furnace_fuel;
            self.factory.as_mut().unwrap().smelter_fuel[metal as usize].push(bounds);
        }
        self.smelters_mut(metal).push(sm);
        Ok(())
    }

    pub fn feed_smelter_ore(&mut self, metal: Metal, idx: usize, count: i64, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        let slot = self.smelters(metal)[idx].slot.clone();
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {} cluster", metal.plate()))?;
        self.put(slot.furnace, metal.ore(), count, "input", comment)?;
        let tick = self.tick;
        self.smelters_mut(metal)[idx].put_ore(tick, count);
        Ok(())
    }

    /// Walk as needed and harvest ready plates from `metal` smelters; optionally top up fuel, keeping
    /// `reserve_coal`.
    pub fn harvest_smelters(
        &mut self,
        metal: Metal,
        refuel_coal: i64,
        stop_at: Option<i64>,
        reserve_coal: i64,
    ) -> SimResult<i64> {
        let item = metal.plate();
        let mut total = 0;
        if self.cfg.split_smelter_fuel {
            self.enable_fuel_bounds();
        }
        for i in 0..self.smelters(metal).len() {
            if stop_at.is_some_and(|stop| self.inv.get(item) >= stop) && refuel_coal <= 0 {
                break;
            }
            let (taken, fuelled) = self.harvest_smelter(metal, i, refuel_coal, stop_at, reserve_coal)?;
            total += taken;
            if stop_at.is_some_and(|stop| self.inv.get(item) >= stop) && !fuelled {
                break;
            }
        }
        Ok(total)
    }

    pub(crate) fn harvest_smelter(
        &mut self, metal: Metal, i: usize, refuel_coal: i64, stop_at: Option<i64>, reserve_coal: i64,
    ) -> SimResult<(i64, bool)> {
        let item = metal.plate();
        let mut total = 0;
        let tick = self.tick;
        let avail = self.smelters_mut(metal)[i].available(tick);
        let fuel_until = self.smelters(metal)[i].fuel_until;
        let (drill_coal, furnace_coal, threshold) = if self.cfg.split_smelter_fuel {
            let bounds = self.factory.as_ref().unwrap().smelter_fuel[metal as usize][i];
            let (d, f) = bounds.top_up(&self.smelters(metal)[i], refuel_coal.max(0));
            (d, f, 4000)
        } else {
            (refuel_coal, refuel_coal, 2500)
        };
        let need_fuel = drill_coal + furnace_coal > 0
            && fuel_until - self.tick < threshold
            && self.inv.get("coal") - reserve_coal >= drill_coal + furnace_coal;
        let min_take = if refuel_coal > 0 { 3 } else { 1 };
        if avail < min_take && !need_fuel {
            return Ok((0, false));
        }
        let slot = self.smelters(metal)[i].slot.clone();
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {item} cluster"))?;
        if self.cfg.split_smelter_fuel && need_fuel && drill_coal > 0 {
            let drill = &self.p.entities["burner-mining-drill"];
            let drill_box = at(drill.collision_box, slot.drill);
            let reach = self.p.character.reach_distance - 0.15;
            if crate::validator::distance(self.pos, drill_box) > reach {
                self.walk_to(slot.stand, "Walk to refuel drill")?;
            }
        }
        self.reach_at(slot.furnace, 0);
        let tick = self.tick;
        let mut avail = self.smelters_mut(metal)[i].available(tick);
        if let Some(stop) = stop_at {
            avail = avail.min((stop - self.inv.get(item)).max(0));
        }
        if avail >= min_take {
            let comment = note!(self, "Take {item} (~{avail}+)");
            self.take_all(slot.furnace, item, avail, "output", &comment)?;
            let tick = self.tick;
            let sm = &mut self.smelters_mut(metal)[i];
            let stored = sm.stored;
            sm.take_plates(tick, stored);
            total = avail;
        }
        if need_fuel {
            self.put(slot.drill, "coal", drill_coal, "fuel", "Refuel drill")?;
            self.put(slot.furnace, "coal", furnace_coal, "fuel", "Refuel furnace")?;
            let tick = self.tick;
            if drill_coal > 0 {
                self.smelters_mut(metal)[i].refuel(tick, drill_coal, "coal");
            }
            if self.cfg.split_smelter_fuel {
                let bounds = &mut self.factory.as_mut().unwrap().smelter_fuel[metal as usize][i];
                bounds.drill.put += drill_coal;
                bounds.furnace.put += furnace_coal;
            }
        }
        Ok((total, need_fuel))
    }

    fn extra_loop_count(&self) -> usize {
        self.factory.as_ref().map_or(0, |factory| factory.extra_coal_loops.len())
    }

    fn coal_loop_state(&self, l: usize) -> Option<&CoalLoopState<'a>> {
        if l == 0 { self.coal_state.as_ref() } else { self.factory.as_ref()?.extra_coal_loops.get(l - 1) }
    }

    fn loop_stock(&self, l: usize, i: usize) -> i64 {
        if self.cfg.coal_saturation {
            saturated_stock(self.factory.as_ref().unwrap().loop_sat[l][i], self.tick)
        } else {
            self.coal_loop_state(l).unwrap().available(i, self.tick)
        }
    }

    pub fn harvest_coal_loop(&mut self) -> SimResult<i64> {
        let mut gained = 0;
        for l in 0..=self.extra_loop_count() {
            gained += self.harvest_loop_at(l)?;
        }
        Ok(gained)
    }

    pub(crate) fn harvest_loop_at(&mut self, l: usize) -> SimResult<i64> {
        let mut gained = 0;
        let Some(cs) = self.coal_loop_state(l) else { return Ok(0) };
        let coal_loop = cs.coal_loop;
        if self.cfg.coal_saturation && self.factory.as_ref().and_then(|f| f.loop_sat.get(l)).is_none_or(Vec::is_empty) {
            let stock = cs.taken.iter().map(|&taken| (0, if taken == 0 { cs.start_tick + 300 } else { self.tick })).collect();
            let sat = &mut self.factory.get_or_insert_with(Box::default).loop_sat;
            if sat.len() <= l {
                sat.resize_with(l + 1, Vec::new);
            }
            sat[l] = stock;
        }
        let total: i64 = (0..coal_loop.drills.len()).map(|i| self.loop_stock(l, i)).sum();
        if total < if l == 0 { 1 } else { 8 } {
            return Ok(0);
        }
        self.walk_to(coal_loop.stand, "Walk to coal loop")?;
        for (i, d) in coal_loop.drills.iter().enumerate() {
            self.reach_at(d.position, 0);
            let avail = self.loop_stock(l, i);
            if avail == 0 {
                continue;
            }
            let comment = note!(self, "Take {avail} coal from coal loop");
            let take_tick = self.tick;
            self.try_take(d.position, "coal", avail, "fuel", &comment)?;
            if self.cfg.coal_saturation {
                self.factory.as_mut().unwrap().loop_sat[l][i] = (0, take_tick);
            }
            let cs = if l == 0 { self.coal_state.as_mut().unwrap() } else { &mut self.factory.as_mut().unwrap().extra_coal_loops[l - 1] };
            cs.taken[i] += avail;
            gained += avail;
        }
        Ok(gained)
    }

    pub fn harvest_stone_drills(&mut self, refuel_coal: i64) -> SimResult<i64> {
        let mut gained = 0;
        for i in 0..self.stone_drills.len() {
            gained += self.harvest_stone_at(i, refuel_coal)?;
        }
        Ok(gained)
    }

    pub(crate) fn harvest_stone_at(&mut self, i: usize, refuel_coal: i64) -> SimResult<i64> {
        let mut gained = 0;
        let sd = &self.stone_drills[i];
        let avail = sd.available(self.tick);
        let need_fuel = refuel_coal > 0 && sd.fuel_until - self.tick < 2000 && self.inv.get("coal") >= refuel_coal;
        if avail <= 0 && !need_fuel {
            return Ok(0);
        }
        let (stand, chest, drill) = (sd.stand, sd.chest, sd.drill);
        self.ensure_stand(stand, chest, "Walk to stone drills")?;
        self.reach_at(chest, 0);
        let avail = self.stone_drills[i].available(self.tick);
        if avail > 0 {
            let comment = note!(self, "Take {avail} stone");
            self.try_take(chest, "stone", avail, "chest", &comment)?;
            self.stone_drills[i].taken += avail;
            gained += avail;
        }
        if need_fuel {
            self.put(drill, "coal", refuel_coal, "fuel", "Refuel stone drill")?;
            let tick = self.tick;
            let sd = &mut self.stone_drills[i];
            if tick > sd.fuel_until {
                sd.start_tick += tick - sd.fuel_until;
                sd.fuel_until = tick + refuel_coal * STONE_DRILL_FUEL_TICKS;
            } else {
                sd.fuel_until += refuel_coal * STONE_DRILL_FUEL_TICKS;
            }
        }
        Ok(gained)
    }

    pub fn ensure_coal(&mut self, need: i64) -> SimResult<()> {
        for _ in 0..200 {
            self.harvest_coal_loop()?;
            if self.inv.get("coal") >= need {
                return Ok(());
            }
            if self.coal_state.is_none() && self.extra_loop_count() == 0 {
                sim_bail!("need {need} coal before coal loop is built (have {})", self.inv.get("coal"));
            }
            self.wait(320, "Wait for coal loop");
        }
        sim_bail!("timed out waiting for {need} coal (have {})", self.inv.get("coal"))
    }

    pub fn ensure_stone(&mut self, need: i64) -> SimResult<()> {
        for _ in 0..200 {
            if self.stone_drills.iter().any(|sd| sd.fuel_until - self.tick < 2000) && self.inv.get("coal") < 8 {
                self.harvest_coal_loop()?;
            }
            self.harvest_stone_drills(4)?;
            if self.inv.get("stone") >= need {
                return Ok(());
            }
            if self.stone_drills.is_empty() {
                sim_bail!("need {need} stone before stone drills are built (have {})", self.inv.get("stone"));
            }
            self.wait(240, "Wait for stone drills");
        }
        sim_bail!("timed out waiting for {need} stone (have {})", self.inv.get("stone"))
    }

    /// Harvest plates from `metal` smelters until `inv[plate] >= target_inv`, refuelling from coal beyond
    /// `reserve_coal`.
    pub fn wait_and_harvest_plates(&mut self, metal: Metal, target_inv: i64, refuel_coal: i64, reserve_coal: i64) -> SimResult<()> {
        let item = metal.plate();
        for _ in 0..200 {
            if self.inv.get(item) >= target_inv {
                return Ok(());
            }
            let has_coal_loop = self.coal_state.is_some() || self.extra_loop_count() > 0;
            if refuel_coal > 0 && has_coal_loop {
                let threshold = if self.cfg.split_smelter_fuel { 4000 } else { 2500 };
                let low = self.smelters(metal).iter().filter(|sm| sm.fuel_until - self.tick < threshold).count() as i64;
                if low > 0 && self.inv.get("coal") < 2 * refuel_coal * low {
                    self.ensure_coal(60.min(2 * refuel_coal * low))?;
                }
            }
            let stop_at = if refuel_coal == 0 { Some(target_inv) } else { None };
            self.harvest_smelters(metal, refuel_coal, stop_at, reserve_coal)?;
            if self.inv.get(item) >= target_inv {
                return Ok(());
            }
            let short = target_inv - self.inv.get(item);
            let tick = self.tick;
            let active: Vec<&Smelter> = self.smelters(metal).iter().filter(|sm| sm.fuel_until > tick + 400).collect();
            if active.is_empty() {
                if has_coal_loop {
                    self.ensure_coal(8.max(2 * 4.max(refuel_coal)))?;
                    self.harvest_smelters(metal, 4.max(refuel_coal), None, 0)?;
                    continue;
                }
                sim_bail!("all {item} smelters out of fuel while needing {target_inv}");
            }
            let next_t = active.iter().map(|sm| sm.next_plate_tick()).min().unwrap();
            let n = active.len() as i64;
            let wait_t = (next_t - self.tick).max((short + n - 1).div_euclid(n) * 240);
            let comment = note!(self, "Wait for {item} production");
            self.wait(wait_t.min(1200), &comment);
        }
        sim_bail!("timed out waiting for {target_inv} {item} (have {})", self.inv.get(item))
    }

    /// Spread `count` red science across `labs`, each pack to the lab that frees up first, one `put` per lab.
    /// Returns the tick by which every lab has finished its queue.
    pub fn load_labs(&mut self, labs: &[EntityPlacement], count: i64, pack_ticks: i64) -> SimResult<i64> {
        if self.lab_busy_until.len() < labs.len() {
            self.lab_busy_until.resize(labs.len(), 0);
        }
        if count > 0 {
            let ready = self.wait_for_item("automation-science-pack", count)?;
            self.reach_at(labs[0].position, ready);
            let mut shares = vec![0i64; labs.len()];
            for _ in 0..count {
                let mut best = 0;
                let mut best_v = i64::MAX;
                for j in 0..labs.len() {
                    let v = self.lab_busy_until[j].max(self.tick) + shares[j] * pack_ticks;
                    if v < best_v {
                        best_v = v;
                        best = j;
                    }
                }
                shares[best] += 1;
            }
            for (i, (lab, &amt)) in labs.iter().zip(&shares).enumerate() {
                if amt > 0 {
                    let comment = note!(self, "Load {amt} red science into lab {}", i + 1);
                    self.put(lab.position, "automation-science-pack", amt, "input", &comment)?;
                    self.lab_busy_until[i] = self.lab_busy_until[i].max(self.tick) + amt * pack_ticks;
                }
            }
        }
        Ok(self.lab_busy_until[..labs.len()].iter().copied().max().unwrap_or(self.tick) + LAB_DONE_MARGIN)
    }

    fn smelted_total(&mut self, metal: Metal) -> i64 {
        let tick = self.tick;
        self.smelters_mut(metal).iter_mut().map(|sm| {
            sm.advance(tick);
            sm.produced_total
        }).sum()
    }

    pub fn iron_smelted_total(&mut self) -> i64 {
        self.smelted_total(Metal::Iron)
    }

    pub fn copper_smelted_total(&mut self) -> i64 {
        self.smelted_total(Metal::Copper)
    }

    pub fn to_plan(&self, goal: &str, map_gen_settings: Option<serde_json::Value>) -> Plan {
        Plan { goal: goal.to_string(), seed: self.sites.seed, map_gen_settings, steps: self.steps.clone() }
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

#[cfg(test)]
mod tests {
    use super::test_support::mini_map;
    use super::*;
    use crate::sites::extract_sites;
    use crate::types::Direction;

    const PACK: &str = "automation-science-pack";

    fn pt(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    fn slot() -> DrillFurnaceSlot {
        DrillFurnaceSlot { drill: pt(1.0, 1.0), furnace: pt(1.0, 3.0), direction: Direction::South, stand: pt(3.5, 2.5), distance: 0.0 }
    }

    fn smelter(fuel_until: i64) -> Smelter {
        Smelter::new(slot(), "iron-plate", 0, fuel_until)
    }

    fn wt(a: Point, b: Point) -> i64 {
        walk_ticks(a, b, 0.15)
    }

    #[test]
    fn fuel_bounds_cap_puts() {
        let mut sm = smelter(100_000);
        let b = FuelBounds2::new(45);
        assert_eq!(b.top_up(&sm, 8), (0, 0));
        sm.put_ore(0, 30);
        sm.advance(30 * SMELT_TICKS_ORE);
        assert_eq!(b.top_up(&sm, 8), (0, 2), "hand-fed plates only establish furnace burn");
        sm.advance(30 * SMELT_TICKS_ORE + 20 * SMELT_TICKS_DRILL);
        assert_eq!(b.top_up(&sm, 8), (3, 3));
        assert_eq!(FuelBounds2::new(1).top_up(&sm, 8), (8, 5));
    }

    #[test]
    fn split_fuel_backfills_opening_and_preserves_reserve() {
        let Some(f) = fixture() else { return };
        for record in [false, true] {
            let mut s = f.state(record);
            s.place_smelter(&f.sites().iron_slots[0], Metal::Iron, 2, "iron", "coal").unwrap();
            s.enable_fuel_bounds();
            let fuel_until = s.iron_smelters[0].fuel_until;
            s.inv.set("coal", 17);
            s.harvest_smelters(Metal::Iron, 8, None, 5).unwrap();
            assert_eq!(s.iron_smelters[0].fuel_until, fuel_until);
            s.harvest_smelters(Metal::Iron, 8, None, 4).unwrap();
            let b = s.factory.as_ref().unwrap().smelter_fuel[0][0];
            assert_eq!((b.drill.put, b.furnace.put), (10, 7));
            assert_eq!(s.iron_smelters[0].fuel_until, fuel_until + 8 * FUEL_TICKS_COAL);
            assert_eq!(s.inv.get("coal"), 4);
        }
    }

    fn test_loop(position: Point) -> CoalLoop {
        let drill = EntityPlacement { item: "burner-mining-drill".into(), position, direction: None };
        CoalLoop { stand: pt(0.0, 0.0), drills: vec![drill], distance: 0.0 }
    }

    #[test]
    fn coal_loop_saturation_after_take() {
        let Some(f) = fixture() else { return };
        let coal_loop = test_loop(pt(1.0, 1.0));
        let mut s = f.state(true);
        s.cfg.coal_saturation = true;
        s.coal_state = Some(CoalLoopState { coal_loop: &coal_loop, start_tick: 0, taken: vec![0] });
        s.tick = 599;
        assert_eq!(s.harvest_coal_loop().unwrap(), 0);
        s.tick = 80_000;
        assert_eq!(s.harvest_coal_loop().unwrap(), 46);
        assert_eq!(s.harvest_coal_loop().unwrap(), 0);
        s.tick = 80_300;
        assert_eq!(s.harvest_coal_loop().unwrap(), 1);
    }

    #[test]
    fn extra_coal_loops_harvested() {
        let Some(f) = fixture() else { return };
        let primary = test_loop(pt(1.0, 1.0));
        let extra = test_loop(pt(2.0, 1.0));
        let mut s = f.state(true);
        s.cfg.coal_saturation = true;
        s.tick = 2700;
        s.coal_state = Some(CoalLoopState { coal_loop: &primary, start_tick: s.tick, taken: vec![0] });
        s.factory.get_or_insert_with(Box::default).extra_coal_loops.push(CoalLoopState {
            coal_loop: &extra, start_tick: 0, taken: vec![0],
        });
        assert_eq!(s.harvest_coal_loop().unwrap(), 8);
        s.coal_state = None;
        s.tick = 4800;
        assert_eq!(s.harvest_coal_loop().unwrap(), 0, "extra loop below the eight-coal threshold");
        let before = s.inv.get("coal");
        s.ensure_coal(before + 8).unwrap();
        assert_eq!(s.inv.get("coal"), before + 8);
    }

    #[test]
    fn smelter_drill_rate_and_partial_progress() {
        let mut sm = smelter(100_000);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 3 - 1), 2);
        assert_eq!(sm.acc, SMELT_TICKS_DRILL - 1);
        assert_eq!(sm.next_plate_tick(), SMELT_TICKS_DRILL * 3 - 1 + 1 + SAFETY);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 3), 3);
        assert_eq!(sm.produced_total, 3);
        sm.take_plates(SMELT_TICKS_DRILL * 3, 2);
        assert_eq!((sm.stored, sm.produced_total), (1, 3));
    }

    #[test]
    fn smelter_output_caps_at_90() {
        let mut sm = smelter(100_000);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 120), 90);
        assert_eq!((sm.produced_total, sm.acc), (90, 0));
        sm.take_plates(SMELT_TICKS_DRILL * 120, 90);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 121), 1);
        assert_eq!(sm.produced_total, 91);
    }

    #[test]
    fn smelter_hand_fed_ore_smelts_faster_then_falls_back() {
        let mut sm = smelter(100_000);
        sm.put_ore(0, 3);
        assert_eq!(sm.next_plate_tick(), SMELT_TICKS_ORE + SAFETY);
        assert_eq!(sm.available(SMELT_TICKS_ORE * 3 - 1), 2);
        assert_eq!(sm.extra_ore, 1);
        assert_eq!(sm.available(SMELT_TICKS_ORE * 3), 3);
        assert_eq!(sm.extra_ore, 0);
        assert_eq!(sm.available(SMELT_TICKS_ORE * 3 + SMELT_TICKS_DRILL), 4);
        assert_eq!(sm.produced_total, 4);
        let mut plain = smelter(100_000);
        assert!(plain.available(SMELT_TICKS_ORE * 3) < 3);
    }

    #[test]
    fn smelter_fuel_limits_production_and_refuel_extends() {
        let mut sm = smelter(SMELT_TICKS_DRILL * 2);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 10), 2);
        sm.refuel(SMELT_TICKS_DRILL * 10, 1, "coal");
        assert_eq!(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS_COAL);
        sm.refuel(SMELT_TICKS_DRILL * 10, 2, "wood");
        assert_eq!(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS_COAL + 2 * FUEL_TICKS_WOOD);
        assert_eq!(sm.available(SMELT_TICKS_DRILL * 15), 7);
    }

    #[test]
    fn smelter_clone_is_independent() {
        let mut sm = smelter(100_000);
        sm.put_ore(0, 2);
        let mut copy = sm.clone();
        copy.available(5000);
        copy.put_ore(5000, 4);
        assert_eq!((sm.stored, sm.extra_ore, sm.produced_total, sm.last_tick), (0, 2, 0, 0));
        assert_eq!(copy.extra_ore, 4);
    }

    #[test]
    fn reach_entry_distance_geometry() {
        let straight = [pt(0.0, 0.0), pt(0.0, 0.0), pt(40.0, 0.0)];
        assert!((reach_entry_distance(&straight, pt(40.0, 0.0), 10.0).unwrap() - 30.0).abs() < 1e-9);
        assert!((reach_entry_distance(&straight, pt(20.0, 6.0), 10.0).unwrap() - 12.0).abs() < 1e-9);
        assert_eq!(reach_entry_distance(&straight, pt(5.0, 0.0), 10.0), Some(0.0));
        assert_eq!(reach_entry_distance(&straight, pt(20.0, 20.0), 10.0), None);
        let corner = [pt(0.0, 0.0), pt(10.0, 10.0), pt(30.0, 10.0)];
        let expect = 10f64.hypot(10.0) + 10.0;
        assert!((reach_entry_distance(&corner, pt(30.0, 10.0), 10.0).unwrap() - expect).abs() < 1e-9);
    }

    pub(super) struct Fixture {
        p: &'static Prototypes,
        cache: RouteCache,
    }

    pub(super) fn fixture() -> Option<Fixture> {
        let p = Prototypes::shared().ok()?;
        let sites = Arc::new(extract_sites(&mini_map(), p));
        Some(Fixture { p, cache: RouteCache::new(sites, None, p.character.running_speed) })
    }

    impl Fixture {
        fn sites(&self) -> &Sites {
            &self.cache.sites
        }

        pub(super) fn state(&self, record_steps: bool) -> SimState<'_> {
            let mut s = SimState::new(&self.cache, self.p, record_steps, false);
            s.inv.add("coal", 40);
            s.inv.add("iron-plate", 30);
            s.inv.add("stone", 20);
            s
        }

        fn labs(&self, n: usize) -> Vec<EntityPlacement> {
            let stand = self.sites().iron_slots[0].stand;
            (0..n)
                .map(|i| EntityPlacement {
                    item: "lab".into(),
                    position: pt(stand.x + 3.5 * (i as f64 - n as f64 / 2.0), stand.y - 4.5),
                    direction: None,
                })
                .collect()
        }

        fn script(&self, s: &mut SimState<'_>) -> (i64, i64) {
            let slot = self.sites().iron_slots[0].clone();
            s.walk_to(slot.stand, "Walk to iron").unwrap();
            s.mine_ore(slot.drill, 5, MINE_ORE_TICKS, "iron-ore", "Hand-mine ore");
            s.craft("iron-gear-wheel", 3, "Gears").unwrap();
            s.place_smelter(&slot, Metal::Iron, 5, "iron 1", "coal").unwrap();
            s.feed_smelter_ore(Metal::Iron, 0, 5, "Feed ore").unwrap();
            s.wait(2000, "");
            s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
            s.craft("burner-mining-drill", 1, "Drill").unwrap();
            let s1 = &self.sites().iron_slots[1];
            s.build(
                &EntityPlacement { item: "burner-mining-drill".into(), position: s1.drill, direction: Some(s1.direction) },
                "",
            )
            .unwrap();
            s.inv.add(PACK, 10);
            s.set_tech("automation", "");
            let done = s.load_labs(&self.labs(2), 10, 600).unwrap();
            (done, s.iron_smelted_total())
        }

        /// A recorded state at (0.5, 0.5) that walks via `waypoints`.
        fn reach_state(&self, waypoints: &[Point]) -> SimState<'_> {
            let mut s = SimState::new(&self.cache, self.p, true, false);
            s.pos = pt(0.5, 0.5);
            s.fixed_route = Some(waypoints.to_vec());
            s.inv.add("coal", 40);
            s.inv.add("iron-plate", 30);
            s
        }
    }

    fn kinds(s: &SimState<'_>) -> Vec<StepKind> {
        s.steps.iter().map(|st| st.kind).collect()
    }

    #[test]
    fn default_config_is_steel_axe_model() {
        let Some(f) = fixture() else { return };
        let s = f.state(false);
        assert_eq!(s.cfg, SimConfig {
            trickle_all: false, strict_crafting: false, slot_limit: None,
            split_smelter_fuel: false, coal_saturation: false, non_blocking_items: &[],
        });
        assert!(s.factory.is_none());
    }

    #[test]
    fn trickle_all_inserter_timings() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(false);
        s.cfg = SimConfig::GOTLAP;
        s.set_tech_done("electronics", 0);
        s.inv.add("copper-plate", 10);
        s.craft("inserter", 2, "").unwrap();
        // 3 cable, 2 circuit and 2 gear crafts before the final 2 inserters.
        let first = 1 + 8 * 31 + SAFETY;
        assert_eq!(s.pending, [(first, "inserter", 1), (first + 31, "inserter", 1)]);
        s.wait_until(first, "");
        assert_eq!(s.inv.get("inserter"), 1);
        s.craft("transport-belt", 2, "").unwrap();
        assert_eq!(s.pending.iter().filter(|(_, item, n)| *item == "transport-belt" && *n == 2).count(), 2);
    }

    #[test]
    fn strict_rejects_engine_unit_and_locked_rail() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.cfg = SimConfig::GOTLAP;
        assert!(s.craft("engine-unit", 1, "").unwrap_err().0.contains("not hand-craftable"));
        assert!(s.craft("rail", 1, "").unwrap_err().0.contains("locked"));
        s.inv.set("iron-plate", 0);
        s.inv.add("iron-ore", 20);
        assert!(s.craft("iron-gear-wheel", 1, "").unwrap_err().0.contains("iron-plate is not hand-craftable"));
        s.inv.set("iron-plate", 100);
        s.set_tech_done("electronics", 5);
        assert!(s.craft("inserter", 1, "").is_err());
        s.wait_until(5, "");
        s.inv.add("copper-plate", 2);
        s.craft("inserter", 1, "").unwrap();
    }

    #[test]
    fn pending_guard_waits_for_near_ready_gears() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.cfg = SimConfig::GOTLAP;
        s.set_tech_done("electronics", 0);
        s.craft("iron-gear-wheel", 4, "").unwrap();
        s.wait(100, "");
        s.inv.add("electronic-circuit", 1);
        let before = s.steps.len();
        s.craft("inserter", 1, "").unwrap();
        let steps = &s.steps[before..];
        assert!(steps[..steps.len()-1].iter().all(|step| step.kind == StepKind::Wait &&
            step.comment.as_deref() == Some("Wait for queued iron-gear-wheel before crafting inserter")));
        assert!(steps.len() > 1);
        assert_eq!(steps.last().unwrap().kind, StepKind::Craft);
        assert_eq!(s.inv.get("iron-gear-wheel"), 3);
        assert_eq!(s.inv.get("iron-plate"), 21);
        s.pending.push((s.tick + PENDING_GUARD + 1, "iron-gear-wheel", 20));
        let before = s.steps.len();
        s.craft("transport-belt", 1, "").unwrap();
        assert_eq!(s.steps.len(), before + 1);
    }

    #[test]
    fn deferred_leftover_cable_lands_late() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(false);
        s.cfg = SimConfig::GOTLAP;
        s.set_tech_done("electronics", 0);
        s.inv.add("copper-plate", 2);
        s.craft("electronic-circuit", 1, "").unwrap();
        let end = s.craft_end + SAFETY;
        s.wait_until(end - 1, "");
        assert_eq!(s.inv.get("copper-cable"), 0);
        s.wait(1, "");
        assert_eq!((s.inv.get("copper-cable"), s.inv.get("electronic-circuit")), (1, 1));
    }

    #[test]
    fn rails_do_not_block_walks() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.cfg = SimConfig::GOTLAP;
        let pos = s.pos;
        s.inv.add("rail", 1);
        s.build(&EntityPlacement { position: pos, item: "rail".into(), direction: None }, "").unwrap();
        assert!(s.built.is_empty() && s.clear(pos));
        assert_ne!(s.pos, pos);
        s.inv.add("locomotive", 1);
        s.build(&EntityPlacement { position: pos, item: "locomotive".into(), direction: None }, "").unwrap();
        assert!(!s.clear(pos));
    }

    #[test]
    fn slot_limit_bails() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.cfg.slot_limit = Some(2);
        s.inv = Inventory::default();
        s.inv.add("iron-plate", 100);
        s.pending.push((100, "iron-plate", 1));
        assert_eq!(s.slots_with_pending(), 2);
        for result in [
            s.try_take(s.pos, "copper-plate", 1, "output", ""),
            s.take_all(s.pos, "stone", 2, "chest", ""),
            s.try_mine_entity(s.pos, 60, &[("stone", 12), ("coal", 2)], ""),
            s.try_mine_ore(s.pos, 1, 120, "iron-ore", ""),
        ] {
            assert!(result.unwrap_err().0.contains("slots"));
        }
        s.cfg.slot_limit = Some(1);
        assert!(s.craft("iron-gear-wheel", 1, "").is_err());
        assert_eq!(s.inv.get("iron-plate"), 100);
        assert!(s.steps.is_empty());
        // A legacy opening task also fails if its inventory would overflow.
        s.mine_ore(s.pos, 1, 120, "iron-ore", "");
        assert!(s.check_task_inventory().is_err());
    }

    #[test]
    fn record_steps_off_matches_recorded_run() {
        let Some(f) = fixture() else { return };
        let (mut on, mut off) = (f.state(true), f.state(false));
        let results = (f.script(&mut on), f.script(&mut off));
        assert_eq!(results.0, results.1);
        for s in [&mut on, &mut off] {
            s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
        }
        assert_eq!((on.tick, on.walk_end, on.pos, on.craft_end), (off.tick, off.walk_end, off.pos, off.craft_end));
        assert_eq!(on.inv.positive(), off.inv.positive());
        assert_eq!(on.built, off.built);
        assert_eq!(on.iron_smelted_total(), off.iron_smelted_total());
        assert!(on.iron_smelted_total() > 5);
        assert!(off.steps.is_empty());
        let k = kinds(&on);
        for want in [StepKind::Walk, StepKind::Mine, StepKind::Craft, StepKind::Build, StepKind::Put, StepKind::Take, StepKind::Wait, StepKind::Tech] {
            assert!(k.contains(&want), "{want:?}");
        }
        let plan = on.to_plan("research automation", None);
        assert_eq!((plan.seed, plan.steps.len()), (f.sites().seed, on.steps.len()));
        let mine = on.steps.iter().find(|s| s.kind == StepKind::Mine).unwrap();
        assert_eq!(mine.amount, Some(5));
        let take = on.steps.iter().find(|s| s.kind == StepKind::Take).unwrap();
        assert_eq!(take.amount, None);
        for s in [&mut on, &mut off] {
            s.cfg = SimConfig::GOTLAP;
            s.factory = Some(Box::default());
            s.inv.add("stone-furnace", 1);
            let placement = EntityPlacement { item: "stone-furnace".into(), position: pt(6.5, 6.5), direction: None };
            let steel = s.place_crafter(&placement, "steel", false).unwrap();
            s.fuel_crafter(steel, 2, "").unwrap();
        }
        assert_eq!(on.factory.as_ref().unwrap().crafters, off.factory.as_ref().unwrap().crafters);
        assert_eq!((on.tick, on.inv), (off.tick, off.inv));
        assert!(off.steps.is_empty());
    }

    #[test]
    fn clone_is_independent() {
        let Some(f) = fixture() else { return };
        let extra_loop = CoalLoop {
            drills: vec![EntityPlacement { item: "burner-mining-drill".into(), position: pt(8., 8.), direction: None }],
            stand: pt(8., 6.), distance: 0.,
        };
        let mut s = f.state(true);
        f.script(&mut s);
        fn snapshot<'a>(s: &SimState<'a>) -> (i64, Point, Inventory<'a>, usize, i64, Vec<i64>, Arc<[Tile]>, usize) {
            (s.tick, s.pos, s.inv.clone(), s.steps.len(), s.iron_smelters[0].stored, s.lab_busy_until.clone(), s.built.clone(), s.pending.len())
        }
        let before = snapshot(&s);
        let mut c = s.clone_with(None);
        c.walk_to(f.sites().copper_slots[0].stand, "Walk to copper").unwrap();
        c.wait(5000, "");
        c.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
        c.inv.add("coal", 100);
        c.lab_busy_until[0] = 1_000_000_000;
        c.craft("stone-furnace", 1, "").unwrap();
        c.build(&EntityPlacement { item: "stone-furnace".into(), position: f.sites().copper_slots[0].furnace, direction: None }, "")
            .unwrap();
        assert_eq!(before, snapshot(&s));
        assert_ne!(c.iron_smelters[0], s.iron_smelters[0]);

        s.cfg = SimConfig::GOTLAP;
        s.enable_fuel_bounds();
        s.factory.as_mut().unwrap().loop_sat.push(vec![(12, s.tick)]);
        s.inv.add("stone-furnace", 1);
        let furnace = EntityPlacement { item: "stone-furnace".into(), position: pt(5.5, 7.5), direction: None };
        let idx = s.place_crafter(&furnace, "steel", false).unwrap();
        let factory = s.factory.as_mut().unwrap();
        factory.extra_coal_loops.push(CoalLoopState { coal_loop: &extra_loop, start_tick: s.tick, taken: vec![4] });
        factory.research = Some(ResearchModel { labs: vec![pt(4., 5.)], stock: vec![[LAB_DUR, 0]], ..Default::default() });
        factory.power = Some(PowerState {
            capacity_kw: 1800., load_kw: 60., chest: pt(1., 3.), boiler: pt(3., 3.),
            coal_in: 2, chest_put: 2, committed_kj: 0., drain_horizon: s.tick + 100,
        });
        let mut child = s.clone_with(Some(false));
        assert_eq!(child.cfg, s.cfg);
        child.cfg = SimConfig::default();
        child.fuel_crafter(idx, 1, "").unwrap();
        let f = child.factory.as_mut().unwrap();
        f.loop_sat[0][0].0 = 0;
        f.smelter_fuel[0][0].drill.put += 7;
        f.extra_coal_loops[0].taken[0] += 1;
        f.research.as_mut().unwrap().stock[0][0] = 0;
        f.power.as_mut().unwrap().commit_power(123.).unwrap();
        let original = s.factory.as_ref().unwrap();
        assert_eq!(original.loop_sat[0][0].0, 12);
        assert_ne!(original.smelter_fuel, f.smelter_fuel);
        assert_ne!(original.crafters, f.crafters);
        assert_ne!(original.extra_coal_loops, f.extra_coal_loops);
        assert_eq!(original.research.as_ref().unwrap().stock[0][0], LAB_DUR);
        assert_eq!(original.power.as_ref().unwrap().committed_kj, 0.);
        assert_eq!(s.cfg, SimConfig::GOTLAP);
    }

    #[test]
    fn clone_without_steps_continues_identically() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        f.script(&mut s);
        let (mut fast, mut slow) = (s.clone_with(Some(false)), s.clone_with(None));
        assert!(fast.steps.is_empty());
        assert_eq!(slow.steps.len(), s.steps.len());
        for c in [&mut fast, &mut slow] {
            c.wait_and_harvest_plates(Metal::Iron, 40, 3, 0).unwrap();
        }
        assert_eq!((fast.tick, fast.pos, fast.inv.positive()), (slow.tick, slow.pos, slow.inv.positive()));
        assert!(fast.steps.is_empty());
    }

    #[test]
    fn wait_for_item_during_walk_uses_full_quantity() {
        let Some(f) = fixture() else { return };
        for lead in [ARRIVAL_MARGIN, ARRIVAL_MARGIN - 1] {
            for record_steps in [false, true] {
                let mut s = f.state(record_steps);
                s.craft("iron-gear-wheel", 1, "").unwrap();
                s.craft("iron-gear-wheel", 1, "").unwrap();
                let ready = s.pending.last().unwrap().0;
                let start = s.tick;
                s.walk_end = ready + lead;
                assert_eq!(s.wait_for_item("iron-gear-wheel", 2).unwrap(), ready);
                let waits: Vec<i64> = s.steps.iter().filter(|st| st.kind == StepKind::Wait).map(|st| st.ticks.unwrap()).collect();
                let ready_on_arrival = lead >= ARRIVAL_MARGIN;
                let expect = if ready_on_arrival || !record_steps { vec![] } else { vec![ready - start] };
                assert_eq!(waits, expect);
                assert_eq!(s.tick, if ready_on_arrival { start } else { ready });
            }
        }
    }

    #[test]
    fn refuel_keeps_reserved_coal() {
        let Some(f) = fixture() else { return };
        for (coal, refuelled) in [(7, false), (8, true)] {
            let mut s = f.state(true);
            let slot = f.sites().iron_slots[0].clone();
            s.walk_to(slot.stand, "").unwrap();
            s.iron_smelters.push(Smelter::new(slot, "iron-plate", 0, 1000));
            s.inv.set("coal", coal);
            s.wait(900, "");
            s.harvest_smelters(Metal::Iron, 2, None, 4).unwrap();
            assert_eq!(s.inv.get("coal"), if refuelled { coal - 4 } else { coal });
        }
    }

    #[test]
    fn mine_ore_ticks() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.mine_ore(pt(0.5, 0.5), 4, MINE_ORE_TICKS, "copper-ore", "");
        assert_eq!((s.tick, s.inv.get("copper-ore")), (4 * MINE_ORE_TICKS, 4));
    }

    #[test]
    fn load_labs_batches_and_overlaps() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        let labs = f.labs(3);
        s.walk_to(f.sites().iron_slots[0].stand, "").unwrap();
        s.arrive();
        s.inv.set(PACK, 20);
        let first = s.steps.len();
        let t0 = s.tick;
        let done1 = s.load_labs(&labs, 7, 300).unwrap();
        let puts: Vec<&Step> = s.steps[first..].iter().filter(|st| st.kind == StepKind::Put).collect();
        assert_eq!(puts.iter().map(|p| p.amount.unwrap()).collect::<Vec<_>>(), vec![3, 2, 2]);
        assert!(done1 <= t0 + 3 + 3 * 300 + 60);

        s.wait(400, ""); // lab 0 still busy, labs 1 and 2 nearly done
        let first = s.steps.len();
        let done2 = s.load_labs(&labs, 5, 300).unwrap();
        let puts: Vec<&Step> = s.steps[first..].iter().filter(|st| st.kind == StepKind::Put).collect();
        assert_eq!(puts.len(), 3);
        let by_lab: Vec<(usize, i64)> = puts
            .iter()
            .map(|p| (labs.iter().position(|l| Some(l.position) == p.position()).unwrap(), p.amount.unwrap()))
            .collect();
        assert_eq!(by_lab, vec![(0, 1), (1, 2), (2, 2)]);
        let spread = s.lab_busy_until.iter().max().unwrap() - s.lab_busy_until.iter().min().unwrap();
        assert!(spread <= 300 + 3);
        assert_eq!(done2, s.lab_busy_until.iter().max().unwrap() + 60);
        assert_eq!(s.inv.get(PACK), 8);
    }

    #[test]
    fn set_recipe_and_pause() {
        let Some(f) = fixture() else { return };
        let mut s = f.state(true);
        s.set_recipe(pt(5.5, 5.5), "iron-gear-wheel", "");
        s.pause("done");
        assert_eq!(s.tick, 1);
        assert_eq!(kinds(&s), vec![StepKind::Recipe, StepKind::Pause]);
    }

    #[test]
    fn steps_after_a_multi_leg_walk_start_with_the_final_leg() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[pt(20.5, 0.5)]);
        s.walk_to(pt(20.5, 20.5), "Walk").unwrap();
        let first = wt(pt(0.5, 0.5), pt(20.5, 0.5));
        assert_eq!((s.tick, s.walk_end), (first, first + wt(pt(20.5, 0.5), pt(20.5, 20.5))));
        s.wait(10, "");
        s.fixed_route = Some(vec![]);
        s.walk_to(pt(30.5, 20.5), "Walk on").unwrap(); // a walk waits for the previous one to arrive
        assert_eq!(s.walk_end, first + wt(pt(20.5, 0.5), pt(20.5, 20.5)) + wt(pt(20.5, 20.5), pt(30.5, 20.5)));
        assert_eq!(kinds(&s), vec![StepKind::Walk, StepKind::Walk, StepKind::Wait, StepKind::Walk]);
    }

    #[test]
    fn put_and_take_fire_at_reach_entry() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[]);
        let target = pt(40.5, 0.5);
        s.walk_to(target, "Walk").unwrap();
        let total = wt(pt(0.5, 0.5), target);
        let entry = (total as f64 * (40.0 - s.reach_entry) / 40.0).ceil() as i64;
        assert_eq!(s.reach_tick(target), entry);
        assert_eq!(s.reach_tick(pt(0.5, 0.5)), 0);
        assert_eq!(s.reach_tick(pt(40.5, 30.5)), total); // never in reach: wait for arrival
        s.put(target, "coal", 5, "fuel", "").unwrap();
        assert_eq!(s.tick, entry + 1);
        s.take(target, "iron-plate", 2, "chest", "");
        assert_eq!(s.tick, entry + 2);
        s.mine_ore(target, 1, MINE_ORE_TICKS, "iron-ore", ""); // mining waits for arrival
        assert_eq!(s.tick, total + MINE_ORE_TICKS);
    }

    #[test]
    fn items_ready_before_arrival_need_no_wait() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[]);
        let target = pt(40.5, 0.5);
        s.craft("iron-gear-wheel", 7, "").unwrap();
        let ready = s.pending.last().unwrap().0;
        s.walk_to(target, "Walk").unwrap();
        let entry = s.reach_tick(target);
        assert!(entry < ready);
        assert!(ready < s.walk_end - ARRIVAL_MARGIN);
        s.put(target, "iron-gear-wheel", 7, "input", "").unwrap();
        assert_eq!(s.tick, ready + 1);
        assert!(!kinds(&s).contains(&StepKind::Wait));
    }

    #[test]
    fn items_ready_after_arrival_wait_from_the_final_leg() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[pt(20.5, 0.5)]);
        s.walk_to(pt(20.5, 2.5), "Walk").unwrap();
        let leg_start = s.tick;
        s.craft("iron-gear-wheel", 10, "").unwrap();
        let ready = s.pending.last().unwrap().0;
        assert!(ready > s.walk_end);
        s.put(pt(20.5, 2.5), "iron-gear-wheel", 10, "input", "").unwrap();
        let n = s.steps.len();
        assert_eq!(s.steps[n - 2].kind, StepKind::Wait);
        assert_eq!(s.steps[n - 2].ticks, Some(ready - leg_start - 1));
        assert_eq!(s.tick, ready + 1);
    }

    #[test]
    fn harvest_counts_plates_at_reach_entry() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[]);
        let slot = DrillFurnaceSlot { drill: pt(40.5, -1.5), furnace: pt(40.5, 0.5), direction: Direction::South, stand: pt(40.5, 2.5), distance: 0.0 };
        s.iron_smelters.push(Smelter::new(slot.clone(), "iron-plate", 0, 100_000));
        s.wait(2000, "");
        s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
        let entry = s.reach_tick(slot.furnace);
        assert!(entry < s.walk_end);
        assert_eq!(s.inv.get("iron-plate"), 30 + entry / SMELT_TICKS_DRILL);
    }

    #[test]
    fn split_refuel_walks_when_only_the_furnace_is_in_reach() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[]);
        s.cfg = SimConfig::GOTLAP;
        let slot = DrillFurnaceSlot {
            drill: pt(s.pos.x + s.reach + 1.75, s.pos.y),
            furnace: pt(s.pos.x + s.reach - 0.25, s.pos.y),
            direction: Direction::West,
            stand: pt(s.pos.x + s.reach, s.pos.y + 2.0),
            distance: 0.0,
        };
        s.iron_smelters.push(Smelter::new(slot.clone(), "iron-plate", 0, 0));
        s.enable_fuel_bounds();
        assert!(s.harvest_smelter(Metal::Iron, 0, 8, None, 0).unwrap().1);
        assert_eq!(s.pos, slot.stand);
        assert_eq!(s.steps[0].kind, StepKind::Walk);
        assert!(s.steps.iter().any(|step| step.kind == StepKind::Put && step.x == Some(slot.drill.x)));
    }

    #[test]
    fn red_science_batch_ready_ticks() {
        let Some(f) = fixture() else { return };
        let mut s = f.reach_state(&[]);
        s.inv.set("copper-plate", 10);
        s.craft(PACK, 10, "").unwrap();
        let gears = 10 * (30 + 1);
        let ready: Vec<i64> = s.pending.iter().map(|e| e.0).collect();
        assert_eq!(ready, (1..=10).map(|i| 1 + gears + 301 * i + SAFETY).collect::<Vec<_>>());
    }

    #[test]
    fn routes_are_cached_and_stable() {
        let Some(f) = fixture() else { return };
        let sites = f.cache.sites.clone();
        let cache = RouteCache::new(sites.clone(), Some(sites.clone()), 0.15);
        let (start, end) = (sites.spawn, sites.iron_slots[0].stand);
        let empty: Arc<[Tile]> = Arc::from(Vec::new());
        let first = cache.route(start, end, &empty).unwrap();
        assert!(first.1 > 0);
        let again = cache.route(start, end, &empty).unwrap();
        assert!(Arc::ptr_eq(&again.0, &first.0));
        assert_eq!(cache.walk_time(start, end).unwrap(), first.1);
        assert_eq!(cache.static_len(), 1);
        let same = cache.route(start, start, &empty).unwrap();
        assert_eq!((same.0.len(), same.1), (0, 0));
    }

    #[test]
    fn dynamic_routes_avoid_static_cache() {
        let Some(f) = fixture() else { return };
        let sites = f.cache.sites.clone();
        let cache = RouteCache::new(sites.clone(), None, 0.15);
        let (start, end) = (sites.spawn, sites.copper_slots[0].stand);
        let empty: Arc<[Tile]> = Arc::from(Vec::new());
        let first = cache.route(start, end, &empty).unwrap();
        assert!(Arc::ptr_eq(&cache.route(start, end, &empty).unwrap().0, &first.0));
        assert_eq!(cache.static_len(), 0);
        assert_eq!(*first.0.last().unwrap(), end);
    }

    /// A RouteCache over `sites` with a wall at x = 10 (y in -20..=20) and a PoiRouter for `pois` on it.
    fn walled_cache(f: &Fixture, pois: &[Point]) -> RouteCache {
        let mut walled = (*f.cache.sites).clone();
        walled.walk_blocked.extend((-20..=20).map(|y| Tile::new(10, y)));
        let walled = Arc::new(walled);
        let speed = f.p.character.running_speed;
        let router = PoiRouter::new(|t| walled.walk_blocked.contains(&t), pois, 24, speed);
        RouteCache::new(walled.clone(), Some(walled), speed).with_poi_router(Arc::new(router))
    }

    #[test]
    fn poi_walks_are_identical_in_search_and_replay() {
        let Some(f) = fixture() else { return };
        let pois = [f.sites().spawn, pt(20.5, 0.5), pt(20.5, 25.5), pt(-10.5, 8.5)];
        let cache = walled_cache(&f, &pois);
        let mut fast = SimState::new(&cache, f.p, false, true);
        let mut exact = SimState::new(&cache, f.p, false, false);
        let mut rec = SimState::new(&cache, f.p, true, false);
        for target in [pois[1], pois[2], pois[3], pois[0], pois[1]] {
            for s in [&mut fast, &mut exact, &mut rec] {
                s.walk_to(target, "Walk").unwrap();
            }
            assert_eq!((fast.tick, fast.walk_end, fast.leg), (exact.tick, exact.walk_end, exact.leg));
            assert_eq!((rec.tick, rec.walk_end), (exact.tick, exact.walk_end));
            // Reach entry along the final leg agrees too.
            assert_eq!(fast.reach_tick(target), exact.reach_tick(target));
            for s in [&mut fast, &mut exact, &mut rec] {
                s.arrive();
            }
        }
        // The recorded steps of the first walk are the router's path, which detours around the wall.
        let poi = cache.poi.as_deref().unwrap();
        let expected = poi.path(0, 1).unwrap();
        assert!(expected.len() > 1);
        assert_eq!(rec.steps[..expected.len()].iter().map(|s| pt(s.x.unwrap(), s.y.unwrap())).collect::<Vec<_>>(), expected);
        assert_eq!(exact.tick, fast.tick);
        // POI lookups never touch the A* caches.
        assert_eq!(cache.static_len(), 0);
    }

    #[test]
    fn fast_walks_to_other_points_use_obstacle_aware_distance() {
        let Some(f) = fixture() else { return };
        let pois = [f.sites().spawn, pt(20.5, 0.5)];
        let cache = walled_cache(&f, &pois);
        let off = pt(20.5, 3.5); // not a POI
        assert!(cache.poi_route(pois[0], off).is_none());
        let d = cache.poi_distance(pois[0], off).unwrap();
        assert!(d > dist(pois[0], off) + 20.0, "grid distance {d} ignores the wall");
        assert_eq!(cache.poi_distance(off, pois[0]), Some(d));
        assert!(cache.poi_distance(off, pt(-3.5, 3.5)).is_none()); // neither end is a POI
        let mut fast = SimState::new(&cache, f.p, false, true);
        let mut exact = SimState::new(&cache, f.p, false, false);
        fast.walk_to(off, "").unwrap();
        exact.walk_to(off, "").unwrap();
        let (est, real) = (fast.walk_end, exact.walk_end);
        assert!(est > walk_ticks(pois[0], off, fast.speed));
        assert!((est - real).abs() * 10 <= real, "estimate {est} vs exact {real}");
    }

    #[test]
    fn static_cache_skips_points_blocked_after_build() {
        let Some(f) = fixture() else { return };
        let sites = f.cache.sites.clone();
        let end = sites.iron_slots[0].stand;
        let mut after = (*sites).clone();
        after.walk_blocked.insert(Tile::containing(end));
        let cache = RouteCache::new(sites.clone(), Some(Arc::new(after)), 0.15);
        let (_, ticks) = cache.route(sites.spawn, end, &Arc::from(Vec::new())).unwrap();
        assert_eq!(cache.static_len(), 0);
        assert!(ticks > 0);
    }
}
