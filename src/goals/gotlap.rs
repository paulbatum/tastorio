//! Getting on Track Like a Pro: bootstrap steam power, research railway and place a locomotive.
use super::GoalSpec;
use crate::{
    bench::{self, BenchConfig, SeedRun},
    headless,
    search::{self, ScheduleDomain, SearchResult},
    sim::*,
    sites::{dist, extract_sites_with},
    types::*,
};
use anyhow::{Result, anyhow};
use serde_json::Value;
use std::{fmt, sync::Arc};
mod layout;
pub use layout::{FieldMachine, GotlapLayout, PadKind, build_layout};
pub mod micro;
pub mod post_micro;
mod sizing;

pub const VERIFY_TICKS: i64 = 216_000;
pub const VERIFY_STALL_TICKS: i64 = 1200;
pub static SPEC: GoalSpec = GoalSpec {
    name: "gotlap",
    goal: "place locomotive",
    default_max_ticks: VERIFY_TICKS,
    default_headless_workers: 2,
    target_ticks: 144000,
    run_seed,
};

pub(super) const RED: &str = "automation-science-pack";
pub(super) const GREEN: &str = "logistic-science-pack";
/// The lab queue GOTLAP schedules research in (the flow model's research order matches it).
pub(crate) const RESEARCH: [&str; 7] =
    ["automation", GREEN, "steel-processing", "logistics", "engine", "logistics-2", "railway"];

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct GotlapConfig {
    pub iron: usize,
    pub copper: usize,
    pub loops: usize,
    pub stone_drills: usize,
    pub labs: usize,
    pub labs0: usize,
    /// Anonymous assembler pads; Split 2 picks and switches each assembler's recipe on demand.
    pub assemblers: usize,
    pub steel_furnaces: usize,
}
impl fmt::Display for GotlapConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "labs={} ams={} iron={} cu={} loops={} stone={}",
            self.labs, self.assemblers, self.iron, self.copper, self.loops, self.stone_drills
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// A Split-1 micro action (`micro::GotlapSplit1`).
    Micro(micro::GotlapMicroAction),
    /// A Split-2 (post-power) micro action (`post_micro::GotlapSplit2`).
    PostMicro(post_micro::GotlapPostAction),
}
impl fmt::Display for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Micro(a) => write!(f, "{a}"),
            Self::PostMicro(a) => write!(f, "{a}"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Progress {
    pub micro: micro::MicroProgress,
    pub post: post_micro::PostProgress,
    pub power: bool,
    pub steel: u8,
    pub engines: u8,
    pub loco_kit: bool,
    pub done: bool,
}

pub(super) fn pole_built(sim: &SimState, pos: Point) -> bool {
    sim.built.binary_search(&Tile::containing(pos)).is_ok()
}

pub(super) fn pole_count(sim: &SimState, l: &GotlapLayout, cells: &[usize]) -> i64 {
    cells
        .iter()
        .flat_map(|&i| l.link_poles[i].iter().chain(&l.cells[i].poles))
        .filter(|p| !pole_built(sim, p.position))
        .count() as i64
}

/// Wire machine cell `i` to the power network, calling `before_first` once the first unbuilt pole is in reach.
pub(super) fn wire_cell_checked(
    sim: &mut SimState,
    l: &GotlapLayout,
    i: usize,
    before_first: &mut dyn FnMut(&mut SimState, Point) -> SimResult<()>,
) -> SimResult<()> {
    let mut first = true;
    let mut check = |sim: &mut SimState, pos| {
        if std::mem::take(&mut first) { before_first(sim, pos) } else { Ok(()) }
    };
    for pole in &l.link_poles[i] {
        if pole_built(sim, pole.position) {
            continue;
        }
        // A long shore-to-field link can cross several service stands.
        if dist(sim.pos, pole.position) > sim.reach {
            let poi = l.route_cache.poi.as_ref().unwrap();
            let stand = poi
                .pois()
                .iter()
                .copied()
                .filter(|&pt| dist(pt, pole.position) <= sim.reach && sim.clear(pt))
                .min_by(|&a, &b| dist(a, sim.pos).total_cmp(&dist(b, sim.pos)))
                .or_else(|| {
                    l.spawn_reach
                        .iter()
                        .map(|t| t.centre())
                        .filter(|&pt| dist(pt, pole.position) <= sim.reach)
                        .min_by(|&a, &b| {
                            dist(a, sim.pos)
                                .total_cmp(&dist(b, sim.pos))
                                .then_with(|| a.x.total_cmp(&b.x))
                                .then_with(|| a.y.total_cmp(&b.y))
                        })
                })
                .ok_or_else(|| SimError("no reachable stand for power line".into()))?;
            sim.walk_to(stand, "Walk along power line")?;
        }
        check(sim, pole.position)?;
        sim.build(pole, "Connect steam power to machine field")?;
    }
    sim.walk_to(l.cells[i].stand, "Walk to machine cell")?;
    for pole in &l.cells[i].poles {
        if !pole_built(sim, pole.position) {
            check(sim, pole.position)?;
            sim.build(pole, "Wire machine cell")?;
        }
    }
    Ok(())
}

fn execute_task<'a>(
    sim: &mut SimState<'a>,
    p: &Progress,
    task: Task,
    layout: &'a GotlapLayout,
    cfg: &GotlapConfig,
) -> SimResult<Progress> {
    let next = match task {
        Task::Micro(a) => micro::execute(sim, p, a, layout, cfg, None)?,
        Task::PostMicro(a) => post_micro::execute(sim, p, a, layout, cfg, None)?,
    };
    finish_task(sim);
    Ok(next)
}

/// Bookkeeping after every task: advance research to the current tick.
fn finish_task(sim: &mut SimState) {
    sim.advance_research(sim.tick);
}

pub type ScheduleSearchResult = SearchResult<Gotlap<'static>>;
pub struct Gotlap<'a> {
    pub seed_map: &'a SeedMap,
    pub prototypes: &'a Prototypes,
    pub sites: Arc<Sites>,
}

impl<'a> Gotlap<'a> {
    pub fn new(seed_map: &'a SeedMap, prototypes: &'a Prototypes) -> Self {
        Self {
            seed_map,
            prototypes,
            sites: Arc::new(extract_sites_with(seed_map, prototypes, 24)),
        }
    }
}

impl ScheduleDomain for Gotlap<'_> {
    type Config = GotlapConfig;
    type Layout = GotlapLayout;
    type Task = Task;
    type State = Progress;
    type Key = ();

    fn name(&self) -> &str {
        "GOTLAP"
    }

    fn candidates(&self) -> Vec<GotlapConfig> {
        sizing::candidates(&self.sites, self.seed_map, self.prototypes)
    }

    fn build_layout(&self, cfg: &GotlapConfig) -> Result<GotlapLayout> {
        build_layout(&self.sites, self.seed_map, self.prototypes, cfg)
    }

    fn config_label(&self, cfg: &GotlapConfig) -> String {
        cfg.to_string()
    }

    fn init_sim<'a>(sim: &mut SimState<'a>, _: &'a GotlapLayout, _: &GotlapConfig) {
        sim.cfg = SimConfig::GOTLAP;
        sim.factory = Some(Box::default());
    }
    fn route_cache(layout: &GotlapLayout) -> &RouteCache {
        &layout.route_cache
    }

    fn legal_next_tasks(_sim: &mut SimState<'_>, _prog: &Progress, _layout: &GotlapLayout, _cfg: &GotlapConfig) -> Vec<Task> {
        Vec::new()
    }

    fn execute_task<'s>(
        sim: &mut SimState<'s>,
        prog: &Progress,
        task: Task,
        layout: &'s GotlapLayout,
        cfg: &GotlapConfig,
    ) -> SimResult<Progress> {
        execute_task(sim, prog, task, layout, cfg)
    }

    fn estimate_remaining_ticks(_sim: &SimState<'_>, _prog: &Progress, _layout: &GotlapLayout, _cfg: &GotlapConfig) -> i64 {
        0
    }

    fn is_done(prog: &Progress) -> bool {
        prog.done
    }

    fn key(_prog: &Progress) {}
}

/// Search the fastest GOTLAP schedule: Split 1 (spawn to steam power) and Split 2 (post-power to locomotive) on the
/// micro-action engine across flow-derived capacity candidates, keeping the fastest exactly replayed finalist.
pub fn optimize_gotlap_schedule(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    verbose: bool,
) -> Result<ScheduleSearchResult> {
    let domain = Gotlap::new(seed_map, prototypes);
    let r = micro::optimize(&domain, prototypes, &micro::HybridOptions::new(beam_width, verbose))?;
    // The result's config, layout and task types do not borrow, so it can be retyped free of the domain's lifetime.
    Ok(SearchResult {
        config: r.config,
        layout: r.layout,
        tasks: r.tasks,
        est_ticks: r.est_ticks,
        candidates_evaluated: r.candidates_evaluated,
        states_expanded: r.states_expanded,
    })
}

/// Replay the winning task sequence with exact routing and recorded steps to emit the `Plan`.
pub fn replay_schedule(
    result: &ScheduleSearchResult,
    prototypes: &Prototypes,
    map_gen_settings: Option<Value>,
) -> Result<Plan> {
    let (sim, _) = search::replay(result, prototypes, true).map_err(|e| anyhow!("replay failed: {e}"))?;
    Ok(sim.to_plan(SPEC.goal, map_gen_settings))
}

/// Replay `result.tasks` with exact routing (no steps) to get the true simulated ticks.
pub fn exact_replay_ticks(result: &ScheduleSearchResult, prototypes: &Prototypes) -> Option<i64> {
    search::exact_replay_ticks(result, prototypes)
}

// ---------------------------------------------------------------------------------------------------------------
// Plans and the benchmark runner
// ---------------------------------------------------------------------------------------------------------------

/// Search the fastest GOTLAP schedule for `seed_map` and replay it into a plan.
pub fn build_gotlap_plan(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    map_gen_settings: Option<Value>,
    verbose: bool,
) -> Result<(ScheduleSearchResult, Plan)> {
    let search = optimize_gotlap_schedule(seed_map, prototypes, beam_width, verbose)?;
    let plan = replay_schedule(&search, prototypes, map_gen_settings)?;
    Ok((search, plan))
}

/// Solve, validate, and (unless `config.skip_headless`) verify one corpus seed for the benchmark.
pub fn run_seed(seed: u64, config: &BenchConfig) -> SeedRun {
    let mut result = SeedResult::new(seed, "FAIL:inspect");
    let mut stage = "inspect";
    let outcome = (|| -> Result<Plan> {
        let settings = bench::load_map_settings()?;
        let seed_map = inspect_if_treeless(seed, bench::cached_seed_map(seed, Some(&settings))?, Some(&settings))?;

        stage = "optimize";
        let prototypes = Prototypes::shared()?;
        let search = optimize_gotlap_schedule(&seed_map, prototypes, config.beam_width, false)?;
        result.est_ticks = Some(search.est_ticks);
        stage = "replay";
        let plan = replay_schedule(&search, prototypes, Some(settings))?;
        result.steps = Some(plan.steps.len());

        let capped = BenchConfig {
            max_ticks: config.max_ticks.min(search.est_ticks + search.est_ticks / 10 + 3600),
            ..*config
        };
        bench::check_plan(
            &plan,
            &seed_map,
            prototypes,
            &capped,
            VERIFY_STALL_TICKS,
            &mut result,
            &mut stage,
        )?;
        Ok(plan)
    })();
    if let Err(e) = &outcome {
        result.status = format!("FAIL:{stage}");
        result.reason = "RuntimeError".into();
        result.detail = format!("{e:#}");
    }
    SeedRun { result, plan: outcome.ok() }
}

/// Search farther for wood when automatic inspection found no trees in the starting area.
pub fn inspect_if_treeless(seed: u64, seed_map: SeedMap, settings: Option<&Value>) -> Result<SeedMap> {
    if seed_map.trees.is_empty() {
        headless::inspect_seed(seed, 256, settings, None)
    } else {
        Ok(seed_map)
    }
}

#[cfg(test)]
mod tests;
