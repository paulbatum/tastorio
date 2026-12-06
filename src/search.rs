//! Goal-agnostic two-level schedule search.
//!
//! A goal implements [`ScheduleDomain`]. Level 1 asks the domain for a small set of macro configurations and builds a
//! layout for each. Level 2 runs, for each candidate in parallel, a beam search over the domain's atomic macro-tasks
//! executed on the fast cloneable [`SimState`] (no recorded steps, fast routing). The top finalists are then replayed
//! with exact routing and the fastest wins; [`replay`] with `record_steps` turns the winner into plan steps.

use std::fmt;
use std::hash::Hash;
use std::sync::Arc;

use anyhow::{Result, bail};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::sim::{RouteCache, SimError, SimResult, SimState, sim_bail};
use crate::types::Prototypes;

/// A goal's schedule search problem.
///
/// Level-1 hooks take `&self` (the domain value holds the seed's inputs). Per-state hooks are associated functions,
/// so a [`SearchResult`] alone is enough to replay a schedule.
pub trait ScheduleDomain: Sync {
    /// Macro configuration evaluated by one Level-2 search.
    type Config: Clone + Send + Sync + fmt::Display;
    /// Precomputed geometry and routes for a seed + config.
    type Layout: Send + Sync;
    /// Atomic macro-task.
    type Task: Copy + Send + Sync + fmt::Display;
    /// Goal progress carried beside the [`SimState`].
    type State: Clone + Default + Send;
    /// Beam deduplication key.
    type Key: Eq + Hash;

    /// Goal name for messages.
    fn name(&self) -> &str;
    /// Level-1 macro candidates, in evaluation order.
    fn candidates(&self) -> Vec<Self::Config>;
    /// Layout for `cfg` (an error makes the candidate infeasible).
    fn build_layout(&self, cfg: &Self::Config) -> Result<Self::Layout>;
    /// Short label for `cfg` in verbose progress lines.
    fn config_label(&self, cfg: &Self::Config) -> String;

    /// Routes the sim walks on for `layout`.
    fn route_cache(layout: &Self::Layout) -> &RouteCache;
    /// Configure a fresh search or replay state before the first task.
    fn init_sim<'a>(_sim: &mut SimState<'a>, _layout: &'a Self::Layout, _cfg: &Self::Config) {}

    /// The feasible, non-dominated next tasks from `(sim, state)`.
    fn legal_next_tasks(sim: &mut SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> Vec<Self::Task>;
    /// Execute `task` on `sim` in place and return the updated state.
    fn execute_task<'a>(
        sim: &mut SimState<'a>,
        state: &Self::State,
        task: Self::Task,
        layout: &'a Self::Layout,
        cfg: &Self::Config,
    ) -> SimResult<Self::State>;
    /// Heuristic remaining ticks from `(sim, state)` to the goal (0 when done).
    fn estimate_remaining_ticks(sim: &SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> i64;
    /// Whether `state` has reached the goal.
    fn is_done(state: &Self::State) -> bool;
    /// Beam deduplication key of `state`.
    fn key(state: &Self::State) -> Self::Key;
}

/// Search parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchOptions {
    /// States kept per beam depth.
    pub beam_width: usize,
    /// Maximum tasks per schedule.
    pub max_depth: usize,
    /// Candidates re-evaluated with exact routing.
    pub finalists: usize,
    /// Print a line per candidate and finalist.
    pub verbose: bool,
    /// Include layout starts and failure reasons in verbose progress.
    pub log_layouts: bool,
}

impl SearchOptions {
    pub fn new(beam_width: usize) -> Self {
        Self { beam_width, max_depth: 40, finalists: 8, verbose: false, log_layouts: false }
    }
}

/// The best schedule found for one macro configuration (or overall, from [`optimize`]).
pub struct SearchResult<D: ScheduleDomain> {
    pub config: D::Config,
    pub layout: Arc<D::Layout>,
    pub tasks: Vec<D::Task>,
    pub est_ticks: i64,
    pub candidates_evaluated: usize,
    pub states_expanded: usize,
}

impl<D: ScheduleDomain> Clone for SearchResult<D> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            layout: self.layout.clone(),
            tasks: self.tasks.clone(),
            est_ticks: self.est_ticks,
            candidates_evaluated: self.candidates_evaluated,
            states_expanded: self.states_expanded,
        }
    }
}

impl<D: ScheduleDomain> fmt::Debug for SearchResult<D>
where
    D::Config: fmt::Debug,
    D::Layout: fmt::Debug,
    D::Task: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearchResult")
            .field("config", &self.config)
            .field("layout", &self.layout)
            .field("tasks", &self.tasks)
            .field("est_ticks", &self.est_ticks)
            .field("candidates_evaluated", &self.candidates_evaluated)
            .field("states_expanded", &self.states_expanded)
            .finish()
    }
}

type BeamEntry<'a, D> = (i64, SimState<'a>, <D as ScheduleDomain>::State, (usize, Vec<<D as ScheduleDomain>::Task>));

/// Beam search over task sequences for one `cfg`: the fastest finished schedule as (tasks, ticks, states expanded),
/// or None if none finishes within `opts.max_depth` tasks.
pub fn beam_search<D: ScheduleDomain>(
    layout: &D::Layout,
    prototypes: &Prototypes,
    cfg: &D::Config,
    opts: &SearchOptions,
) -> Option<(Vec<D::Task>, i64, usize)> {
    let mut init = SimState::new(D::route_cache(layout), prototypes, false, true);
    D::init_sim(&mut init, layout, cfg);
    beam_search_from::<D>(vec![(init, D::State::default())], layout, cfg, opts)
}

/// [`beam_search`] from given start states (e.g. a frontier handed over by an earlier split). The returned tasks
/// continue from the start state they grew out of; every start must already be configured for `layout`.
pub fn beam_search_from<'a, D: ScheduleDomain>(
    starts: Vec<(SimState<'a>, D::State)>,
    layout: &'a D::Layout,
    cfg: &D::Config,
    opts: &SearchOptions,
) -> Option<(Vec<D::Task>, i64, usize)> {
    beam_search_from_indexed::<D>(starts, layout, cfg, opts).map(|(_, tasks, ticks, expanded)| (tasks, ticks, expanded))
}

/// [`beam_search_from`], also returning the index of the start state the fastest schedule grew out of.
pub fn beam_search_from_indexed<'a, D: ScheduleDomain>(
    starts: Vec<(SimState<'a>, D::State)>,
    layout: &'a D::Layout,
    cfg: &D::Config,
    opts: &SearchOptions,
) -> Option<(usize, Vec<D::Task>, i64, usize)> {
    let mut beam: Vec<BeamEntry<'a, D>> =
        starts.into_iter().enumerate().map(|(i, (sim, state))| (0, sim, state, (i, Vec::new()))).collect();
    let mut best_done: Option<(i64, (usize, Vec<D::Task>))> = None;
    let mut states_expanded = 0;

    for _ in 0..opts.max_depth {
        if beam.is_empty() {
            break;
        }
        // Insertion-ordered map: a better state for a key replaces the old one in place.
        let mut next: Vec<BeamEntry<'a, D>> = Vec::new();
        let mut index: FxHashMap<D::Key, usize> = FxHashMap::default();
        for (_, mut sim, state, tasks) in beam {
            if best_done.as_ref().is_some_and(|b| sim.tick >= b.0) {
                continue;
            }
            for task in D::legal_next_tasks(&mut sim, &state, layout, cfg) {
                states_expanded += 1;
                let mut child = sim.clone_with(Some(false));
                let Ok(cstate) = D::execute_task(&mut child, &state, task, layout, cfg) else { continue };
                if child.check_task_inventory().is_err() {
                    continue;
                }
                let mut ctasks = tasks.clone();
                ctasks.1.push(task);
                if D::is_done(&cstate) {
                    if best_done.as_ref().is_none_or(|b| child.tick < b.0) {
                        best_done = Some((child.tick, ctasks));
                    }
                    continue;
                }
                if best_done.as_ref().is_some_and(|b| child.tick >= b.0) {
                    continue;
                }
                let score = child.tick + D::estimate_remaining_ticks(&child, &cstate, layout, cfg);
                let key = D::key(&cstate);
                match index.get(&key) {
                    None => {
                        index.insert(key, next.len());
                        next.push((score, child, cstate, ctasks));
                    }
                    Some(&i) => {
                        if child.tick < next[i].1.tick {
                            next[i] = (score, child, cstate, ctasks);
                        }
                    }
                }
            }
        }
        next.sort_by_key(|e| (e.0, e.1.tick));
        next.truncate(opts.beam_width);
        beam = next;
    }
    let (ticks, (start, tasks)) = best_done?;
    Some((start, tasks, ticks, states_expanded))
}

/// Build the layout for one `cfg` and beam-search it. None if the layout or every schedule is infeasible.
pub fn search_config<D: ScheduleDomain>(
    domain: &D,
    prototypes: &Prototypes,
    cfg: &D::Config,
    opts: &SearchOptions,
) -> Option<SearchResult<D>> {
    let layout = match domain.build_layout(cfg) {
        Ok(layout) => Arc::new(layout),
        Err(e) => {
            if opts.verbose && opts.log_layouts {
                println!("  {cfg}: layout infeasible: {e}");
            }
            return None;
        }
    };
    let (tasks, est_ticks, states_expanded) = beam_search::<D>(&layout, prototypes, cfg, opts)?;
    Some(SearchResult { config: cfg.clone(), layout, tasks, est_ticks, candidates_evaluated: 1, states_expanded })
}

/// Replay `result.tasks` from a fresh state with exact routing, returning the final sim and goal state. Fails if a
/// task fails or the schedule does not reach the goal.
pub fn replay<'a, D: ScheduleDomain>(
    result: &'a SearchResult<D>,
    prototypes: &'a Prototypes,
    record_steps: bool,
) -> SimResult<(SimState<'a>, D::State)> {
    let layout = &*result.layout;
    let mut sim = SimState::new(D::route_cache(layout), prototypes, record_steps, false);
    D::init_sim(&mut sim, layout, &result.config);
    let mut state = D::State::default();
    for (index, &task) in result.tasks.iter().enumerate() {
        let task_failed = |e| SimError(format!("task {} {task}: {e}", index + 1));
        state = D::execute_task(&mut sim, &state, task, layout, &result.config).map_err(task_failed)?;
        sim.check_task_inventory().map_err(task_failed)?;
    }
    if !D::is_done(&state) {
        sim_bail!("replayed schedule did not finish");
    }
    Ok((sim, state))
}

/// Replay `result.tasks` with exact routing (no steps) to get the true simulated ticks.
pub fn exact_replay_ticks<D: ScheduleDomain>(result: &SearchResult<D>, prototypes: &Prototypes) -> Option<i64> {
    replay(result, prototypes, false).ok().map(|(sim, _)| sim.tick)
}

/// Level-1 candidates + parallel Level-2 beam search, then exact-route the top finalists and keep the fastest.
pub fn optimize<D: ScheduleDomain>(domain: &D, prototypes: &Prototypes, opts: &SearchOptions) -> Result<SearchResult<D>> {
    let candidates = domain.candidates();
    let n = candidates.len();
    let searched: Vec<Option<SearchResult<D>>> = candidates
        .par_iter()
        .enumerate()
        .map(|(idx, cfg)| {
            if opts.verbose && opts.log_layouts {
                println!("  [{}/{n}] starting {}", idx + 1, domain.config_label(cfg));
            }
            let res = search_config(domain, prototypes, cfg, opts);
            if opts.verbose {
                match &res {
                    Some(r) => println!(
                        "  [{}/{n}] {} -> fast_est={}t ({:.1}s, {} states)",
                        idx + 1,
                        domain.config_label(cfg),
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
    replay_finalists(domain, searched.into_iter().flatten().collect(), evaluated, prototypes, opts)
}

/// Exact-replay the fastest searched `results` in batches of `opts.finalists` and keep the fastest survivor
/// (`est_ticks` = exact ticks). Lower-ranked batches are only tried when no schedule in a batch survives.
pub fn replay_finalists<D: ScheduleDomain>(
    domain: &D,
    mut results: Vec<SearchResult<D>>,
    evaluated: usize,
    prototypes: &Prototypes,
    opts: &SearchOptions,
) -> Result<SearchResult<D>> {
    let total_expanded: usize = results.iter().map(|r| r.states_expanded).sum();
    if results.is_empty() {
        bail!("No feasible {} schedule found across all macro candidates", domain.name());
    }
    results.sort_by_key(|r| r.est_ticks);
    let mut first_error = None;
    let mut ranked = results.into_iter();
    loop {
        let batch: Vec<_> = ranked.by_ref().take(opts.finalists.max(1)).collect();
        if batch.is_empty() {
            break;
        }
        let exact: Vec<_> = batch.par_iter().map(|r| replay(r, prototypes, false).map(|(sim, _)| sim.tick)).collect();
        let mut best: Option<SearchResult<D>> = None;
        for (finalist, exact_t) in batch.into_iter().zip(exact) {
            let exact_t = match exact_t {
                Ok(ticks) => ticks,
                Err(error) => {
                    if opts.verbose {
                        println!("  exact replay: {} -> {error}", domain.config_label(&finalist.config));
                    }
                    first_error.get_or_insert(error);
                    continue;
                }
            };
            if opts.verbose {
                println!(
                    "  exact replay: {} -> {exact_t}t ({:.1}s)",
                    domain.config_label(&finalist.config),
                    exact_t as f64 / 60.0
                );
            }
            if best.as_ref().is_none_or(|b| exact_t < b.est_ticks) {
                best = Some(SearchResult { est_ticks: exact_t, ..finalist });
            }
        }
        if let Some(best) = best {
            return Ok(SearchResult { candidates_evaluated: evaluated, states_expanded: total_expanded, ..best });
        }
    }
    if let Some(error) = first_error {
        bail!("No finalist survived exact replay: {error}");
    }
    bail!("No finalist survived exact replay")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::SimConfig;
    use crate::types::Sites;

    struct ConfiguredDomain;

    impl ScheduleDomain for ConfiguredDomain {
        type Config = i64;
        type Layout = RouteCache;
        type Task = u8;
        type State = bool;
        type Key = bool;

        fn name(&self) -> &str { "configured test domain" }
        fn candidates(&self) -> Vec<i64> { vec![5] }
        fn build_layout(&self, _: &i64) -> Result<RouteCache> {
            Ok(RouteCache::new(Arc::new(Sites::default()), None, 1.))
        }
        fn config_label(&self, cfg: &i64) -> String { cfg.to_string() }
        fn route_cache(layout: &RouteCache) -> &RouteCache { layout }
        fn init_sim<'a>(sim: &mut SimState<'a>, _: &'a RouteCache, cfg: &i64) {
            sim.cfg = SimConfig { slot_limit: Some(*cfg), ..Default::default() };
        }
        fn legal_next_tasks(sim: &mut SimState<'_>, _: &bool, _: &RouteCache, cfg: &i64) -> Vec<u8> {
            assert_eq!(sim.cfg.slot_limit, Some(*cfg));
            vec![1]
        }
        fn execute_task<'a>(sim: &mut SimState<'a>, _: &bool, _: u8, _: &'a RouteCache, cfg: &i64) -> SimResult<bool> {
            assert_eq!(sim.cfg.slot_limit, Some(*cfg));
            sim.take(sim.pos, "wood", 1, "chest", "");
            Ok(true)
        }
        fn estimate_remaining_ticks(_: &SimState<'_>, _: &bool, _: &RouteCache, _: &i64) -> i64 { 0 }
        fn is_done(done: &bool) -> bool { *done }
        fn key(done: &bool) -> bool { *done }
    }

    #[test]
    fn domain_initializes_search_and_replay_before_first_task() {
        let Ok(p) = Prototypes::shared() else { return };
        let opts = SearchOptions::new(1);
        let domain = ConfiguredDomain;
        let mut winner = search_config(&domain, p, &5, &opts).unwrap();
        assert_eq!(winner.est_ticks, 1);
        for record in [true, false] {
            let (sim, done) = replay(&winner, p, record).unwrap();
            assert!(done);
            assert_eq!(sim.steps.len(), usize::from(record));
            assert_eq!(sim.tick, winner.est_ticks);
        }
        let (predictions, _, _) = crate::trace_diff::replay_predictions(&winner, p).unwrap();
        assert_eq!(predictions.last().unwrap().sim_done, winner.est_ticks);
        // Legacy opening calls without a Result still reject the entire branch on overflow.
        assert!(search_config(&domain, p, &4, &opts).is_none());
        winner.config = 4;
        assert!(replay(&winner, p, true).unwrap_err().0.contains("slots"));
    }
}
