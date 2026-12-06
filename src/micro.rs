//! Goal-agnostic time-bucketed Pareto micro-action search engine.
//!
//! A goal implements [`MicroDomain`] over non-blocking micro actions executed directly on a cloneable [`SimState`]
//! (see `docs/macro-micro-planner.md`). The engine owns the search machinery shared by every goal:
//!
//! - [`time_beam_search`]: a beam whose layers are game-time buckets rather than action depths, so a 1-tick craft
//!   and a 1,450-tick mine compete fairly and states reached at different depths merge. Each structural key keeps a
//!   bounded Pareto set of labels; seeds may be several `(SimState, State, history)` frontier states, and every
//!   distinct-key completion within `best_done + completion_slack` is returned for handoff to the next split.
//! - [`best_first_reference`]: a budgeted best-first search for validating the beam on small openings.
//! - [`HistoryArena`]: parent-indexed action history so children never clone their action lists.
//! - [`BillOfMaterials`]: prototype-driven recursive expansion of remaining demand into raw items and crafts.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::hash::Hash;
use std::sync::atomic::{AtomicI64, Ordering};

use anyhow::{Result, bail};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::sim::{SimResult, SimState};
use crate::types::{Prototypes, Recipe};

/// A goal's micro search problem. All hooks are associated functions so a result can be replayed from actions alone.
///
/// Every action except an explicit wait must be non-blocking: it may spend character time (walking, mining, 1-tick
/// dispatch) but must never silently wait for materials, crafts, or fuel. Waiting goes through a domain action that
/// advances to one of [`MicroDomain::next_events`].
pub trait MicroDomain {
    /// Macro configuration (factory sizing) the search runs under.
    type Config;
    /// Precomputed geometry and routes for a seed + config.
    type Layout;
    /// One non-blocking micro action (primitive or domain option).
    type Action: Clone;
    /// Goal progress carried beside the [`SimState`].
    type State: Clone;
    /// Structural key: states with equal keys compete in one Pareto set.
    type Key: Eq + Hash + Clone;
    /// Trade-off profile compared between labels sharing a key (should include the tick).
    type Dominance;

    /// The feasible next actions from `(sim, state)`.
    fn legal_actions(sim: &mut SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> Vec<Self::Action>;
    /// Execute `action` on `sim` in place and return the updated state. Must not move `sim.tick` backwards.
    fn execute_action<'a>(
        sim: &mut SimState<'a>,
        state: &Self::State,
        action: &Self::Action,
        layout: &'a Self::Layout,
        cfg: &Self::Config,
    ) -> SimResult<Self::State>;
    /// Estimated remaining ticks from `(sim, state)` to completion (0 when complete).
    fn heuristic(sim: &SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> i64;
    /// Whether `(sim, state)` satisfies the split's completion predicate.
    fn is_complete(sim: &SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> bool;
    /// Structural key of `(sim, state)`.
    fn key(sim: &SimState<'_>, state: &Self::State) -> Self::Key;
    /// Trade-off profile of `(sim, state)` for Pareto comparison within a key.
    fn dominance_profile(sim: &SimState<'_>, state: &Self::State) -> Self::Dominance;
    /// Whether `a` is at least as good as `b` in every dimension (weak dominance: equal profiles dominate each other,
    /// so duplicates merge). Only claim dominance when `a` can reproduce every continuation of `b`.
    fn dominates(a: &Self::Dominance, b: &Self::Dominance) -> bool;
    /// Ticks of upcoming actionable events (deadlines, loss events, production thresholds), in any order.
    fn next_events(sim: &SimState<'_>, state: &Self::State, layout: &Self::Layout, cfg: &Self::Config) -> Vec<i64>;
}

/// The earliest event from [`MicroDomain::next_events`] strictly after `sim.tick`, if any.
pub fn next_event_tick<D: MicroDomain>(sim: &SimState<'_>, state: &D::State, layout: &D::Layout, cfg: &D::Config) -> Option<i64> {
    D::next_events(sim, state, layout, cfg).into_iter().filter(|&t| t > sim.tick).min()
}

// ---------------------------------------------------------------------------------------------------------------
// History arena
// ---------------------------------------------------------------------------------------------------------------

/// Index of an action node in a [`HistoryArena`].
pub type HistoryId = usize;

/// Append-only tree of actions where each node points at its parent, so a search child records one action instead
/// of cloning its whole history.
#[derive(Debug, Clone)]
pub struct HistoryArena<A> {
    nodes: Vec<(Option<HistoryId>, A)>,
}

impl<A> Default for HistoryArena<A> {
    fn default() -> Self {
        Self { nodes: Vec::new() }
    }
}

impl<A: Clone> HistoryArena<A> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `action` after `parent` (None for the first action) and return the new node.
    pub fn push(&mut self, parent: Option<HistoryId>, action: A) -> HistoryId {
        self.nodes.push((parent, action));
        self.nodes.len() - 1
    }

    /// Append every action of `actions` as a chain after `parent`, returning the last node.
    pub fn extend(&mut self, parent: Option<HistoryId>, actions: impl IntoIterator<Item = A>) -> Option<HistoryId> {
        actions.into_iter().fold(parent, |p, a| Some(self.push(p, a)))
    }

    /// Actions from the root to `node`, in execution order.
    pub fn path(&self, node: Option<HistoryId>) -> Vec<A> {
        let mut out = Vec::new();
        let mut cur = node;
        while let Some(i) = cur {
            let (parent, action) = &self.nodes[i];
            out.push(action.clone());
            cur = *parent;
        }
        out.reverse();
        out
    }

    /// Number of actions from the root to `node`.
    pub fn depth(&self, node: Option<HistoryId>) -> usize {
        let mut depth = 0;
        let mut cur = node;
        while let Some(i) = cur {
            depth += 1;
            cur = self.nodes[i].0;
        }
        depth
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Search inputs and outputs
// ---------------------------------------------------------------------------------------------------------------

/// A search start or result: the sim, goal state, and full action history that reached it.
#[derive(Debug, Clone)]
pub struct SeedState<'a, S, A> {
    pub sim: SimState<'a>,
    pub state: S,
    pub history: Vec<A>,
}

impl<'a, S, A> SeedState<'a, S, A> {
    pub fn new(sim: SimState<'a>, state: S) -> Self {
        Self { sim, state, history: Vec::new() }
    }

    pub fn tick(&self) -> i64 {
        self.sim.tick
    }
}

/// [`time_beam_search`] parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeBeamOptions {
    /// Width of one game-time bucket in ticks.
    pub bucket_ticks: i64,
    /// Labels expanded per bucket round (lowest `tick + heuristic` first).
    pub beam_width: usize,
    /// Pareto labels kept per structural key; eviction beyond this is lossy pruning.
    pub max_labels_per_key: usize,
    /// States past this tick are discarded.
    pub max_tick: i64,
    /// Keep collecting distinct-key completions up to `best_done + completion_slack`.
    pub completion_slack: i64,
    /// Completions returned (and kept while searching).
    pub max_completions: usize,
    /// Label expansions before the search stops early.
    pub max_expansions: usize,
}

impl TimeBeamOptions {
    pub fn new(beam_width: usize) -> Self {
        Self {
            bucket_ticks: 450,
            beam_width,
            max_labels_per_key: 4,
            max_tick: i64::MAX,
            completion_slack: 1200,
            max_completions: beam_width.max(1),
            max_expansions: usize::MAX,
        }
    }
}

/// Counters describing one search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MicroSearchStats {
    /// Candidate actions enumerated.
    pub generated: usize,
    /// Actions that executed successfully.
    pub executed: usize,
    /// Actions that failed (execution error, inventory error, tick regression, or past `max_tick`).
    pub failed: usize,
    /// Labels dropped or replaced because another label with the same key dominated them.
    pub merged_dominated: usize,
    /// Non-dominated labels evicted by the per-key cap.
    pub pruned_cap: usize,
    /// Labels cut by the beam width within a bucket round.
    pub pruned_beam: usize,
    /// Labels discarded because they fell outside the completion window.
    pub pruned_window: usize,
    /// Complete states reached (including duplicates by key).
    pub completed: usize,
    /// Labels expanded.
    pub expanded: usize,
    /// Bucket rounds processed.
    pub buckets: usize,
    /// Whether `max_expansions` stopped the search early.
    pub truncated: bool,
}

/// Completions (sorted by tick, distinct keys) and statistics from a micro search.
#[derive(Debug, Clone)]
pub struct MicroSearchResult<'a, S, A> {
    pub completions: Vec<SeedState<'a, S, A>>,
    pub stats: MicroSearchStats,
}

impl<'a, S, A> MicroSearchResult<'a, S, A> {
    pub fn best(&self) -> Option<&SeedState<'a, S, A>> {
        self.completions.first()
    }

    pub fn best_tick(&self) -> Option<i64> {
        self.best().map(SeedState::tick)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Time-bucketed Pareto beam
// ---------------------------------------------------------------------------------------------------------------

struct Label<'a, D: MicroDomain> {
    sim: SimState<'a>,
    state: D::State,
    node: Option<HistoryId>,
    key: D::Key,
    score: i64,
}

/// A Pareto-set member: pending labels own a slab slot; expanded ones only remember their profile.
struct FrontierEntry<D: MicroDomain> {
    dom: D::Dominance,
    rank: (i64, i64),
    slot: Option<usize>,
}

/// Outcome of offering a label to its key's Pareto set.
enum Offer {
    Accepted { evicted_pending: Vec<usize> },
    Rejected,
}

struct Completions<'a, D: MicroDomain> {
    by_key: FxHashMap<D::Key, (SimState<'a>, D::State, Option<HistoryId>)>,
}

impl<'a, D: MicroDomain> Completions<'a, D> {
    fn new() -> Self {
        Self { by_key: FxHashMap::default() }
    }

    fn insert(&mut self, key: D::Key, sim: SimState<'a>, state: D::State, node: Option<HistoryId>) {
        match self.by_key.get(&key) {
            Some((old, _, _)) if old.tick <= sim.tick => {}
            _ => {
                self.by_key.insert(key, (sim, state, node));
            }
        }
    }

    fn best(&self) -> Option<i64> {
        self.by_key.values().map(|c| c.0.tick).min()
    }

    /// Latest tick still worth reaching: the slack window, tightened once `max` completions sit inside it.
    fn cutoff(&self, opts: &TimeBeamOptions) -> i64 {
        let Some(best) = self.best() else { return opts.max_tick };
        let window = best.saturating_add(opts.completion_slack).min(opts.max_tick);
        let mut ticks: Vec<i64> = self.by_key.values().map(|c| c.0.tick).filter(|&t| t <= window).collect();
        if opts.max_completions > 0 && ticks.len() >= opts.max_completions {
            ticks.sort_unstable();
            window.min(ticks[opts.max_completions - 1])
        } else {
            window
        }
    }

    fn finish(self, arena: &HistoryArena<D::Action>, opts: &TimeBeamOptions) -> Vec<SeedState<'a, D::State, D::Action>> {
        let cutoff = self.cutoff(opts);
        let mut out: Vec<_> = self
            .by_key
            .into_values()
            .filter(|c| c.0.tick <= cutoff)
            .map(|(sim, state, node)| SeedState { sim, state, history: arena.path(node) })
            .collect();
        out.sort_by_key(|c| (c.sim.tick, c.history.len()));
        out.truncate(opts.max_completions);
        out
    }
}

struct Beam<'a, D: MicroDomain> {
    slab: Vec<Option<Label<'a, D>>>,
    frontier: FxHashMap<D::Key, Vec<FrontierEntry<D>>>,
    buckets: BTreeMap<i64, Vec<usize>>,
    max_labels_per_key: usize,
    bucket_ticks: i64,
}

impl<'a, D: MicroDomain> Beam<'a, D> {
    fn offer(&mut self, key: &D::Key, dom: &D::Dominance, rank: (i64, i64), stats: &mut MicroSearchStats) -> Offer {
        let set = self.frontier.entry(key.clone()).or_default();
        if set.iter().any(|e| D::dominates(&e.dom, dom)) {
            stats.merged_dominated += 1;
            return Offer::Rejected;
        }
        let mut evicted_pending = Vec::new();
        set.retain(|e| {
            if D::dominates(dom, &e.dom) {
                stats.merged_dominated += 1;
                evicted_pending.extend(e.slot);
                false
            } else {
                true
            }
        });
        if set.len() >= self.max_labels_per_key.max(1) {
            // Evict the worst-ranked member, preferring to forget an expanded profile over a pending label.
            let worst = (0..set.len()).max_by_key(|&i| (set[i].slot.is_none(), set[i].rank)).unwrap();
            if set[worst].slot.is_some() && set[worst].rank <= rank {
                stats.pruned_cap += 1;
                return Offer::Rejected;
            }
            let gone = set.swap_remove(worst);
            if let Some(slot) = gone.slot {
                stats.pruned_cap += 1;
                evicted_pending.push(slot);
            }
        }
        Offer::Accepted { evicted_pending }
    }

    fn insert(&mut self, label: Label<'a, D>, stats: &mut MicroSearchStats) {
        let dom = D::dominance_profile(&label.sim, &label.state);
        let rank = (label.score, label.sim.tick);
        let Offer::Accepted { evicted_pending } = self.offer(&label.key, &dom, rank, stats) else { return };
        for slot in evicted_pending {
            self.slab[slot] = None;
        }
        let slot = self.slab.len();
        let bucket = label.sim.tick.div_euclid(self.bucket_ticks);
        self.frontier.get_mut(&label.key).unwrap().push(FrontierEntry { dom, rank, slot: Some(slot) });
        self.slab.push(Some(label));
        self.buckets.entry(bucket).or_default().push(slot);
    }

    /// Take a pending label out of the slab, marking its Pareto entry as expanded (or dropping it when `forget`).
    fn take(&mut self, slot: usize, forget: bool) -> Option<Label<'a, D>> {
        let label = self.slab[slot].take()?;
        if let Some(set) = self.frontier.get_mut(&label.key)
            && let Some(i) = set.iter().position(|e| e.slot == Some(slot))
        {
            if forget {
                set.swap_remove(i);
            } else {
                set[i].slot = None;
            }
        }
        Some(label)
    }
}

/// A completion bound shared by concurrent searches of the same goal: each search publishes its completion ticks and
/// stops expanding labels later than the earliest completion of any search plus `slack`.
#[derive(Debug)]
pub struct SharedCutoff {
    best: AtomicI64,
    slack: i64,
}

impl SharedCutoff {
    pub fn new(slack: i64) -> Self {
        Self { best: AtomicI64::new(i64::MAX), slack }
    }

    fn publish(&self, tick: i64) {
        self.best.fetch_min(tick, Ordering::Relaxed);
    }

    fn limit(&self) -> i64 {
        self.best.load(Ordering::Relaxed).saturating_add(self.slack)
    }
}

/// Time-bucketed Pareto beam search from `seeds` until the completion window closes.
///
/// Buckets are expanded in chronological order; a child landing in the bucket being expanded is expanded in a later
/// round of the same bucket. Children of complete states are never generated; complete states are kept per key
/// (earliest tick) and returned sorted by tick with their full histories (seed history + searched actions).
pub fn time_beam_search<'a, D: MicroDomain>(
    seeds: Vec<SeedState<'a, D::State, D::Action>>,
    layout: &'a D::Layout,
    cfg: &D::Config,
    opts: &TimeBeamOptions,
) -> MicroSearchResult<'a, D::State, D::Action> {
    time_beam_search_shared::<D>(seeds, layout, cfg, opts, None)
}

/// [`time_beam_search`] that also respects (and feeds) a [`SharedCutoff`] across concurrent searches.
pub fn time_beam_search_shared<'a, D: MicroDomain>(
    seeds: Vec<SeedState<'a, D::State, D::Action>>,
    layout: &'a D::Layout,
    cfg: &D::Config,
    opts: &TimeBeamOptions,
    shared: Option<&SharedCutoff>,
) -> MicroSearchResult<'a, D::State, D::Action> {
    let shared_limit = || shared.map_or(i64::MAX, SharedCutoff::limit);
    let mut stats = MicroSearchStats::default();
    let mut arena = HistoryArena::new();
    let mut done = Completions::<D>::new();
    let mut beam = Beam::<D> {
        slab: Vec::new(),
        frontier: FxHashMap::default(),
        buckets: BTreeMap::new(),
        max_labels_per_key: opts.max_labels_per_key,
        bucket_ticks: opts.bucket_ticks.max(1),
    };

    for seed in seeds {
        let node = arena.extend(None, seed.history);
        let key = D::key(&seed.sim, &seed.state);
        if D::is_complete(&seed.sim, &seed.state, layout, cfg) {
            stats.completed += 1;
            done.insert(key, seed.sim, seed.state, node);
            continue;
        }
        let score = seed.sim.tick.saturating_add(D::heuristic(&seed.sim, &seed.state, layout, cfg));
        beam.insert(Label { sim: seed.sim, state: seed.state, node, key, score }, &mut stats);
    }

    let mut cutoff = done.cutoff(opts);
    while let Some((bucket, slots)) = beam.buckets.pop_first() {
        cutoff = cutoff.min(shared_limit());
        if bucket.saturating_mul(beam.bucket_ticks) > cutoff {
            // Every remaining label is past the window.
            stats.pruned_window += beam.slab.iter().filter(|l| l.is_some()).count();
            break;
        }
        stats.buckets += 1;
        let mut live: Vec<usize> = slots.into_iter().filter(|&s| beam.slab[s].is_some()).collect();
        live.sort_by_key(|&s| {
            let l = beam.slab[s].as_ref().unwrap();
            (l.score, l.sim.tick, s)
        });
        for &slot in live.iter().skip(opts.beam_width) {
            if beam.take(slot, true).is_some() {
                stats.pruned_beam += 1;
            }
        }
        live.truncate(opts.beam_width);

        for slot in live {
            if stats.expanded >= opts.max_expansions {
                stats.truncated = true;
                break;
            }
            let Some(Label { mut sim, state, node, .. }) = beam.take(slot, false) else { continue };
            if sim.tick > cutoff {
                stats.pruned_window += 1;
                continue;
            }
            stats.expanded += 1;
            let actions = D::legal_actions(&mut sim, &state, layout, cfg);
            stats.generated += actions.len();
            for action in actions {
                let mut child = sim.clone_with(Some(false));
                let cstate = match D::execute_action(&mut child, &state, &action, layout, cfg) {
                    Ok(cstate) if child.check_task_inventory().is_ok() && child.tick >= sim.tick && child.tick <= opts.max_tick => {
                        cstate
                    }
                    _ => {
                        stats.failed += 1;
                        continue;
                    }
                };
                stats.executed += 1;
                if child.tick > cutoff {
                    stats.pruned_window += 1;
                    continue;
                }
                let cnode = Some(arena.push(node, action));
                let key = D::key(&child, &cstate);
                if D::is_complete(&child, &cstate, layout, cfg) {
                    stats.completed += 1;
                    if let Some(shared) = shared {
                        shared.publish(child.tick);
                    }
                    done.insert(key, child, cstate, cnode);
                    cutoff = done.cutoff(opts).min(shared_limit());
                    continue;
                }
                let score = child.tick.saturating_add(D::heuristic(&child, &cstate, layout, cfg));
                beam.insert(Label { sim: child, state: cstate, node: cnode, key, score }, &mut stats);
            }
        }
        if stats.truncated {
            break;
        }
    }

    MicroSearchResult { completions: done.finish(&arena, opts), stats }
}

// ---------------------------------------------------------------------------------------------------------------
// Best-first reference
// ---------------------------------------------------------------------------------------------------------------

/// [`best_first_reference`] parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BestFirstOptions {
    /// Label expansions before giving up.
    pub max_expansions: usize,
    /// States past this tick are discarded.
    pub max_tick: i64,
}

impl Default for BestFirstOptions {
    fn default() -> Self {
        Self { max_expansions: 100_000, max_tick: i64::MAX }
    }
}

/// Budgeted best-first search ordered by `tick + heuristic`, with unbounded per-key Pareto pruning. Returns at most
/// one completion: the first complete state popped, which is optimal when the heuristic never overestimates and the
/// domain's dominance is sound. Intended for validating [`time_beam_search`] on small openings.
pub fn best_first_reference<'a, D: MicroDomain>(
    seeds: Vec<SeedState<'a, D::State, D::Action>>,
    layout: &'a D::Layout,
    cfg: &D::Config,
    opts: &BestFirstOptions,
) -> MicroSearchResult<'a, D::State, D::Action> {
    let mut stats = MicroSearchStats::default();
    let mut arena = HistoryArena::new();
    let mut slab: Vec<Option<(SimState<'a>, D::State, Option<HistoryId>)>> = Vec::new();
    let mut heap: BinaryHeap<Reverse<(i64, i64, usize)>> = BinaryHeap::new();
    let mut closed: FxHashMap<D::Key, Vec<D::Dominance>> = FxHashMap::default();

    type Slab<'a, D> = Vec<Option<(SimState<'a>, <D as MicroDomain>::State, Option<HistoryId>)>>;
    let push = |sim: SimState<'a>,
                state: D::State,
                node: Option<HistoryId>,
                slab: &mut Slab<'a, D>,
                heap: &mut BinaryHeap<Reverse<(i64, i64, usize)>>,
                closed: &mut FxHashMap<D::Key, Vec<D::Dominance>>,
                stats: &mut MicroSearchStats| {
        let dom = D::dominance_profile(&sim, &state);
        let set = closed.entry(D::key(&sim, &state)).or_default();
        if set.iter().any(|d| D::dominates(d, &dom)) {
            stats.merged_dominated += 1;
            return;
        }
        let before = set.len();
        set.retain(|d| !D::dominates(&dom, d));
        stats.merged_dominated += before - set.len();
        set.push(dom);
        let score = sim.tick.saturating_add(D::heuristic(&sim, &state, layout, cfg));
        heap.push(Reverse((score, sim.tick, slab.len())));
        slab.push(Some((sim, state, node)));
    };

    for seed in seeds {
        let node = arena.extend(None, seed.history);
        push(seed.sim, seed.state, node, &mut slab, &mut heap, &mut closed, &mut stats);
    }

    let mut best = None;
    while let Some(Reverse((_, _, slot))) = heap.pop() {
        let Some((mut sim, state, node)) = slab[slot].take() else { continue };
        if D::is_complete(&sim, &state, layout, cfg) {
            stats.completed += 1;
            best = Some(SeedState { sim, state, history: arena.path(node) });
            break;
        }
        if stats.expanded >= opts.max_expansions {
            stats.truncated = true;
            break;
        }
        stats.expanded += 1;
        let actions = D::legal_actions(&mut sim, &state, layout, cfg);
        stats.generated += actions.len();
        for action in actions {
            let mut child = sim.clone_with(Some(false));
            match D::execute_action(&mut child, &state, &action, layout, cfg) {
                Ok(cstate) if child.check_task_inventory().is_ok() && child.tick >= sim.tick && child.tick <= opts.max_tick => {
                    stats.executed += 1;
                    let cnode = Some(arena.push(node, action));
                    push(child, cstate, cnode, &mut slab, &mut heap, &mut closed, &mut stats);
                }
                _ => stats.failed += 1,
            }
        }
    }
    MicroSearchResult { completions: best.into_iter().collect(), stats }
}

// ---------------------------------------------------------------------------------------------------------------
// Bill of materials
// ---------------------------------------------------------------------------------------------------------------

/// Remaining demand after netting existing stock against a target list.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BomDemand {
    /// Items with no hand recipe (or marked raw) still to be gathered or smelted.
    pub raw: BTreeMap<String, i64>,
    /// Hand-craft runs still to queue, by recipe.
    pub crafts: BTreeMap<String, i64>,
    /// Units each crafted item still needs to produce (net of stock, before rounding up to recipe yield).
    pub intermediates: BTreeMap<String, i64>,
    /// Ideal hand-crafting ticks for all queued runs (recipe energy at crafting speed 1).
    pub craft_ticks: i64,
}

/// Recursive bill-of-materials over hand-craftable prototype recipes.
pub struct BillOfMaterials<'p> {
    recipe_for: FxHashMap<&'p str, &'p Recipe>,
    raw: FxHashSet<String>,
    /// Every item in one topological order (None if the recipes have a cycle), for [`Self::expand_raw`].
    compiled: Option<CompiledBom<'p>>,
}

/// Items with every consumer before its ingredients, and each expanded item's yield and ingredient indices.
struct CompiledBom<'p> {
    items: Vec<&'p str>,
    index: FxHashMap<&'p str, usize>,
    recipes: Vec<Option<(f64, Vec<(usize, f64)>)>>,
}

impl<'p> BillOfMaterials<'p> {
    /// Map every item to the hand recipe that makes it: the same-named recipe if it produces the item, else the
    /// alphabetically first single-product hand recipe.
    pub fn new(p: &'p Prototypes) -> Self {
        let mut recipes: Vec<&Recipe> = p.recipes.values().filter(|r| p.handcraftable(&r.name)).collect();
        recipes.sort_by(|a, b| a.name.cmp(&b.name));
        let mut recipe_for: FxHashMap<&str, &Recipe> = FxHashMap::default();
        for r in &recipes {
            if r.products.iter().any(|(item, n)| *item == r.name && *n > 0.0) {
                recipe_for.insert(r.name.as_str(), r);
            }
        }
        for r in recipes {
            if let [(item, n)] = r.products.as_slice()
                && *n > 0.0
            {
                recipe_for.entry(item.as_str()).or_insert(r);
            }
        }
        let mut bom = Self { recipe_for, raw: FxHashSet::default(), compiled: None };
        bom.compile();
        bom
    }

    /// Treat `item` as a leaf even if it has a hand recipe.
    pub fn treat_as_raw(mut self, item: &str) -> Self {
        self.raw.insert(item.to_owned());
        self.compile();
        self
    }

    fn compile(&mut self) {
        self.compiled = self.topological_order().map(|items| {
            let index: FxHashMap<&'p str, usize> = items.iter().enumerate().map(|(i, &item)| (item, i)).collect();
            let recipes = items
                .iter()
                .map(|&item| {
                    let recipe = self.recipe(item)?;
                    let per_run = recipe.products.iter().filter(|(p, _)| p == item).map(|(_, n)| *n).sum::<f64>();
                    Some((per_run, recipe.ingredients.iter().map(|(ing, amount)| (index[ing.as_str()], *amount)).collect()))
                })
                .collect();
            CompiledBom { items, index, recipes }
        });
    }

    /// Every item a hand recipe makes or uses, each consumer before its ingredients; None on a recipe cycle.
    fn topological_order(&self) -> Option<Vec<&'p str>> {
        fn visit<'p>(bom: &BillOfMaterials<'p>, item: &'p str, state: &mut FxHashMap<&'p str, bool>, order: &mut Vec<&'p str>) -> Option<()> {
            match state.get(item) {
                Some(true) => return Some(()),
                Some(false) => return None,
                None => {}
            }
            state.insert(item, false);
            if let Some(recipe) = bom.recipe(item) {
                for (ingredient, _) in &recipe.ingredients {
                    visit(bom, ingredient.as_str(), state, order)?;
                }
            }
            state.insert(item, true);
            order.push(item);
            Some(())
        }
        let mut names: Vec<&'p str> = self.recipe_for.keys().copied().collect();
        names.sort_unstable();
        let (mut state, mut order) = (FxHashMap::default(), Vec::new());
        for item in names {
            visit(self, item, &mut state, &mut order)?;
        }
        order.reverse();
        Some(order)
    }

    /// The hand recipe used for `item`, if it is expanded.
    pub fn recipe(&self, item: &str) -> Option<&'p Recipe> {
        if self.raw.contains(item) {
            return None;
        }
        self.recipe_for.get(item).copied()
    }

    /// Expand `targets` into remaining demand, netting `stock(item)` (held + already-queued) at every level.
    /// Shared intermediates are aggregated before rounding to recipe yields. Fails on a recipe cycle.
    pub fn expand(&self, targets: &[(&str, i64)], stock: impl Fn(&str) -> i64) -> Result<BomDemand> {
        // Topological order with every consumer before its ingredients.
        let mut order: Vec<&str> = Vec::new();
        let mut state: FxHashMap<&str, bool> = FxHashMap::default(); // false = on stack, true = finished
        for &(item, _) in targets {
            self.visit(item, &mut state, &mut order)?;
        }
        order.reverse();

        let mut gross: FxHashMap<&str, i64> = FxHashMap::default();
        for &(item, n) in targets {
            *gross.entry(item).or_default() += n.max(0);
        }
        let mut out = BomDemand::default();
        for item in order {
            let need = gross.get(item).copied().unwrap_or(0) - stock(item).max(0);
            if need <= 0 {
                continue;
            }
            let Some(recipe) = self.recipe(item) else {
                *out.raw.entry(item.to_owned()).or_default() += need;
                continue;
            };
            let per_run = recipe.products.iter().filter(|(p, _)| p == item).map(|(_, n)| *n).sum::<f64>();
            let runs = (need as f64 / per_run).ceil() as i64;
            out.intermediates.insert(item.to_owned(), need);
            *out.crafts.entry(recipe.name.clone()).or_default() += runs;
            out.craft_ticks += (recipe.energy * 60.0 * runs as f64).ceil() as i64;
            for (ingredient, amount) in &recipe.ingredients {
                *gross.entry(ingredient.as_str()).or_default() += (amount * runs as f64).ceil() as i64;
            }
        }
        Ok(out)
    }

    /// The raw demand of [`Self::expand`] for each of `raw_items`, and whether any raw demand remains at all, without
    /// building the full [`BomDemand`].
    pub fn expand_raw<const N: usize>(
        &self,
        targets: &[(&str, i64)],
        stock: impl Fn(&str) -> i64,
        raw_items: [&str; N],
    ) -> Result<([i64; N], bool)> {
        let mut out = [0; N];
        let mut any = false;
        let mut add_raw = |item: &str, need: i64| {
            any = true;
            if let Some(k) = raw_items.iter().position(|&r| r == item) {
                out[k] += need;
            }
        };
        let Some(c) = &self.compiled else {
            let d = self.expand(targets, stock)?;
            for (item, &need) in &d.raw {
                add_raw(item, need);
            }
            return Ok((out, any));
        };
        let mut gross = vec![0i64; c.items.len()];
        for &(item, n) in targets {
            match c.index.get(item) {
                Some(&i) => gross[i] += n.max(0),
                None => {
                    // An item no hand recipe mentions is raw.
                    let need = n.max(0) - stock(item).max(0);
                    if need > 0 {
                        add_raw(item, need);
                    }
                }
            }
        }
        for (i, &item) in c.items.iter().enumerate() {
            if gross[i] <= 0 {
                continue;
            }
            let need = gross[i] - stock(item).max(0);
            if need <= 0 {
                continue;
            }
            let Some((per_run, ingredients)) = &c.recipes[i] else {
                add_raw(item, need);
                continue;
            };
            let runs = (need as f64 / per_run).ceil();
            for &(j, amount) in ingredients {
                gross[j] += (amount * runs).ceil() as i64;
            }
        }
        Ok((out, any))
    }

    /// [`Self::expand`] with stock = `sim` inventory + pending crafts.
    pub fn expand_for_sim(&self, sim: &SimState<'_>, targets: &[(&str, i64)]) -> Result<BomDemand> {
        self.expand(targets, |item| {
            sim.inv.get(item) + sim.pending.iter().filter(|(_, i, _)| *i == item).map(|(_, _, n)| n).sum::<i64>()
        })
    }

    fn visit<'s>(&'s self, item: &'s str, state: &mut FxHashMap<&'s str, bool>, order: &mut Vec<&'s str>) -> Result<()> {
        match state.get(item) {
            Some(true) => return Ok(()),
            Some(false) => bail!("recipe cycle through {item}"),
            None => {}
        }
        state.insert(item, false);
        if let Some(recipe) = self.recipe(item) {
            for (ingredient, _) in &recipe.ingredients {
                self.visit(ingredient.as_str(), state, order)?;
            }
        }
        state.insert(item, true);
        order.push(item);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::Arc;

    use crate::sim::{RouteCache, sim_bail};
    use crate::types::{CharacterProto, Sites};

    fn recipe(name: &str, energy: f64, ingredients: &[(&str, f64)], products: &[(&str, f64)]) -> (String, Recipe) {
        let pairs = |list: &[(&str, f64)]| list.iter().map(|(i, n)| (i.to_string(), *n)).collect();
        let r = Recipe {
            name: name.to_owned(),
            categories: vec!["crafting".to_owned()],
            energy,
            ingredients: pairs(ingredients),
            products: pairs(products),
            enabled: true,
        };
        (name.to_owned(), r)
    }

    fn synthetic_prototypes(recipes: Vec<(String, Recipe)>) -> Prototypes {
        Prototypes {
            raw: serde_json::Value::Null,
            recipes: recipes.into_iter().collect(),
            items: FxHashMap::default(),
            entities: FxHashMap::default(),
            technologies: FxHashMap::default(),
            character: CharacterProto {
                reach_distance: 10.0,
                reach_resource_distance: 2.7,
                build_distance: 10.0,
                drop_item_distance: 10.0,
                item_pickup_distance: 1.0,
                running_speed: 0.15,
                mining_speed: 0.5,
                crafting_categories: vec!["crafting".to_owned()],
                inventory_size: 80,
            },
        }
    }

    fn fixture() -> (Prototypes, RouteCache) {
        (synthetic_prototypes(Vec::new()), RouteCache::new(Arc::new(Sites::default()), None, 1.))
    }

    fn seed<'a, S: Default, A>(rc: &'a RouteCache, p: &'a Prototypes) -> SeedState<'a, S, A> {
        SeedState::new(SimState::new(rc, p, false, true), S::default())
    }

    // --- Race domain: reach `cfg` progress via cheap steps or one long leap -------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Race {
        Step,
        Leap,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct RaceState {
        progress: i64,
        leapt: bool,
    }

    thread_local! {
        static EXPANDED_TICKS: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
    }

    struct RaceDomain;

    impl MicroDomain for RaceDomain {
        type Config = i64;
        type Layout = RouteCache;
        type Action = Race;
        type State = RaceState;
        type Key = RaceState;
        type Dominance = i64;

        fn legal_actions(sim: &mut SimState<'_>, _: &RaceState, _: &RouteCache, _: &i64) -> Vec<Race> {
            EXPANDED_TICKS.with(|t| t.borrow_mut().push(sim.tick));
            vec![Race::Step, Race::Leap]
        }
        fn execute_action<'a>(sim: &mut SimState<'a>, s: &RaceState, a: &Race, _: &'a RouteCache, goal: &i64) -> SimResult<RaceState> {
            match a {
                Race::Step => {
                    sim.tick += 10;
                    Ok(RaceState { progress: s.progress + 1, ..*s })
                }
                Race::Leap if s.progress == 0 => {
                    sim.tick += 500;
                    Ok(RaceState { progress: *goal, leapt: true })
                }
                Race::Leap => sim_bail!("leap only from the start"),
            }
        }
        fn heuristic(_: &SimState<'_>, s: &RaceState, _: &RouteCache, goal: &i64) -> i64 {
            (goal - s.progress) * 10
        }
        fn is_complete(_: &SimState<'_>, s: &RaceState, _: &RouteCache, goal: &i64) -> bool {
            s.progress >= *goal
        }
        fn key(_: &SimState<'_>, s: &RaceState) -> RaceState {
            *s
        }
        fn dominance_profile(sim: &SimState<'_>, _: &RaceState) -> i64 {
            sim.tick
        }
        fn dominates(a: &i64, b: &i64) -> bool {
            a <= b
        }
        fn next_events(sim: &SimState<'_>, _: &RaceState, _: &RouteCache, _: &i64) -> Vec<i64> {
            vec![sim.tick, sim.tick + 10, sim.tick + 500]
        }
    }

    #[test]
    fn time_buckets_expand_chronologically_and_mix_depths_in_completions() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(4);
        opts.bucket_ticks = 50;
        opts.completion_slack = 400;
        EXPANDED_TICKS.with(|t| t.borrow_mut().clear());
        let res = time_beam_search::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &opts);
        let ticks = EXPANDED_TICKS.with(|t| t.borrow().clone());
        assert!(ticks.windows(2).all(|w| w[0].div_euclid(50) <= w[1].div_euclid(50)), "{ticks:?}");

        // The deep 10-step path (100t) and the shallow 1-leap path (500t) both land inside the slack window.
        let got: Vec<(i64, usize)> = res.completions.iter().map(|c| (c.tick(), c.history.len())).collect();
        assert_eq!(got, vec![(100, 10), (500, 1)]);
        assert_eq!(res.completions[1].history, vec![Race::Leap]);
        assert_eq!(res.stats.completed, 2);
        assert!(res.stats.failed > 0, "leap is illegal after the first step");

        // With no slack the long leap is outside the window.
        opts.completion_slack = 0;
        let res = time_beam_search::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &opts);
        assert_eq!(res.completions.len(), 1);
        assert_eq!(res.best_tick(), Some(100));

        assert_eq!(next_event_tick::<RaceDomain>(&res.completions[0].sim, &RaceState::default(), &rc, &10), Some(110));
    }

    #[test]
    fn max_expansions_truncates() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(4);
        opts.max_expansions = 3;
        let res = time_beam_search::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &opts);
        assert!(res.stats.truncated);
        assert_eq!(res.stats.expanded, 3);
        // The leap completes from the first expansion even though the step chain was cut off.
        assert_eq!(res.best_tick(), Some(500));
    }

    // --- Merge domain: progress 2 is reachable at different depths and ticks ------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Merge {
        Fast,
        Slow,
        Finish,
    }

    struct MergeDomain;

    impl MicroDomain for MergeDomain {
        type Config = ();
        type Layout = RouteCache;
        type Action = Merge;
        type State = i64;
        type Key = i64;
        type Dominance = i64;

        fn legal_actions(_: &mut SimState<'_>, s: &i64, _: &RouteCache, _: &()) -> Vec<Merge> {
            match s {
                0 => vec![Merge::Slow, Merge::Fast],
                1 => vec![Merge::Fast],
                _ => vec![Merge::Finish],
            }
        }
        fn execute_action<'a>(sim: &mut SimState<'a>, s: &i64, a: &Merge, _: &'a RouteCache, _: &()) -> SimResult<i64> {
            let (ticks, next) = match a {
                Merge::Fast => (50, s + 1),
                Merge::Slow => (200, 2),
                Merge::Finish => (1, 3),
            };
            sim.tick += ticks;
            Ok(next)
        }
        fn heuristic(_: &SimState<'_>, _: &i64, _: &RouteCache, _: &()) -> i64 {
            0
        }
        fn is_complete(_: &SimState<'_>, s: &i64, _: &RouteCache, _: &()) -> bool {
            *s == 3
        }
        fn key(_: &SimState<'_>, s: &i64) -> i64 {
            *s
        }
        fn dominance_profile(sim: &SimState<'_>, _: &i64) -> i64 {
            sim.tick
        }
        fn dominates(a: &i64, b: &i64) -> bool {
            a <= b
        }
        fn next_events(_: &SimState<'_>, _: &i64, _: &RouteCache, _: &()) -> Vec<i64> {
            Vec::new()
        }
    }

    #[test]
    fn states_merge_across_action_depths() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(8);
        opts.bucket_ticks = 1000;
        let res = time_beam_search::<MergeDomain>(vec![seed(&rc, &p)], &rc, &(), &opts);
        // Slow reaches progress 2 at depth 1 (200t); Fast+Fast reaches it at depth 2 (100t) and replaces it.
        assert_eq!(res.stats.merged_dominated, 1);
        assert_eq!(res.completions.len(), 1);
        assert_eq!(res.completions[0].history, vec![Merge::Fast, Merge::Fast, Merge::Finish]);
        assert_eq!(res.best_tick(), Some(101));
    }

    // --- Coal domain: a fast poor state and a slow rich state share a key ----------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Coal {
        Rush,
        Gather,
        Finish,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct CoalState {
        moved: bool,
        coal: i64,
        done: bool,
    }

    struct CoalDomain;

    impl MicroDomain for CoalDomain {
        type Config = ();
        type Layout = RouteCache;
        type Action = Coal;
        type State = CoalState;
        type Key = (bool, bool);
        type Dominance = (i64, i64);

        fn legal_actions(_: &mut SimState<'_>, s: &CoalState, _: &RouteCache, _: &()) -> Vec<Coal> {
            if s.moved { vec![Coal::Finish] } else { vec![Coal::Rush, Coal::Gather] }
        }
        fn execute_action<'a>(sim: &mut SimState<'a>, s: &CoalState, a: &Coal, _: &'a RouteCache, _: &()) -> SimResult<CoalState> {
            match a {
                Coal::Rush => {
                    sim.tick += 100;
                    Ok(CoalState { moved: true, coal: 0, done: false })
                }
                Coal::Gather => {
                    sim.tick += 300;
                    Ok(CoalState { moved: true, coal: 5, done: false })
                }
                Coal::Finish if s.coal >= 5 => {
                    sim.tick += 10;
                    Ok(CoalState { done: true, ..*s })
                }
                Coal::Finish => sim_bail!("not enough coal"),
            }
        }
        fn heuristic(_: &SimState<'_>, _: &CoalState, _: &RouteCache, _: &()) -> i64 {
            0
        }
        fn is_complete(_: &SimState<'_>, s: &CoalState, _: &RouteCache, _: &()) -> bool {
            s.done
        }
        fn key(_: &SimState<'_>, s: &CoalState) -> (bool, bool) {
            (s.moved, s.done)
        }
        fn dominance_profile(sim: &SimState<'_>, s: &CoalState) -> (i64, i64) {
            (sim.tick, s.coal)
        }
        fn dominates(a: &(i64, i64), b: &(i64, i64)) -> bool {
            a.0 <= b.0 && a.1 >= b.1
        }
        fn next_events(_: &SimState<'_>, _: &CoalState, _: &RouteCache, _: &()) -> Vec<i64> {
            Vec::new()
        }
    }

    #[test]
    fn pareto_set_keeps_non_dominated_tradeoffs() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(8);
        opts.bucket_ticks = 1000;
        opts.max_labels_per_key = 2;
        let res = time_beam_search::<CoalDomain>(vec![seed(&rc, &p)], &rc, &(), &opts);
        assert_eq!(res.stats.merged_dominated, 0);
        assert_eq!(res.stats.pruned_cap, 0);
        assert_eq!(res.completions[0].history, vec![Coal::Gather, Coal::Finish]);
        assert_eq!(res.best_tick(), Some(310));

        // An earliest-tick-only key set (cap 1) evicts the coal-rich label and never finishes.
        opts.max_labels_per_key = 1;
        let res = time_beam_search::<CoalDomain>(vec![seed(&rc, &p)], &rc, &(), &opts);
        assert!(res.completions.is_empty());
        assert_eq!(res.stats.pruned_cap, 1);
    }

    // --- Two splits: split 1 frontier handed to split 2 ------------------------------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Split {
        /// Split 1: reach the checkpoint quickly with little stock, or slowly with a lot.
        Open(i64),
        /// Split 2: spend stock; each missing unit costs 100 ticks.
        Close,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct SplitState {
        stock: i64,
        checkpoint: bool,
        done: bool,
    }

    /// Config: 1 = split 1 (complete at checkpoint), 2 = split 2 (complete when done).
    struct SplitDomain;

    impl MicroDomain for SplitDomain {
        type Config = u8;
        type Layout = RouteCache;
        type Action = Split;
        type State = SplitState;
        type Key = SplitState;
        type Dominance = i64;

        fn legal_actions(_: &mut SimState<'_>, s: &SplitState, _: &RouteCache, _: &u8) -> Vec<Split> {
            if s.checkpoint { vec![Split::Close] } else { (0..=3).map(Split::Open).collect() }
        }
        fn execute_action<'a>(sim: &mut SimState<'a>, s: &SplitState, a: &Split, _: &'a RouteCache, _: &u8) -> SimResult<SplitState> {
            match *a {
                Split::Open(stock) => {
                    sim.tick += 100 + 40 * stock;
                    Ok(SplitState { stock, checkpoint: true, done: false })
                }
                Split::Close => {
                    sim.tick += 100 * (3 - s.stock);
                    Ok(SplitState { done: true, ..*s })
                }
            }
        }
        fn heuristic(_: &SimState<'_>, _: &SplitState, _: &RouteCache, _: &u8) -> i64 {
            0
        }
        fn is_complete(_: &SimState<'_>, s: &SplitState, _: &RouteCache, split: &u8) -> bool {
            if *split == 1 { s.checkpoint } else { s.done }
        }
        fn key(_: &SimState<'_>, s: &SplitState) -> SplitState {
            *s
        }
        fn dominance_profile(sim: &SimState<'_>, _: &SplitState) -> i64 {
            sim.tick
        }
        fn dominates(a: &i64, b: &i64) -> bool {
            a <= b
        }
        fn next_events(_: &SimState<'_>, _: &SplitState, _: &RouteCache, _: &u8) -> Vec<i64> {
            Vec::new()
        }
    }

    #[test]
    fn multi_seed_frontier_handoff_keeps_slower_split_one_states() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(8);
        opts.bucket_ticks = 100;
        opts.completion_slack = 200;
        opts.max_completions = 3;
        let split1 = time_beam_search::<SplitDomain>(vec![seed(&rc, &p)], &rc, &1, &opts);
        // Stock 0..=3 finish at 100/140/180/220; the cap of 3 keeps the earliest three.
        let ticks: Vec<i64> = split1.completions.iter().map(SeedState::tick).collect();
        assert_eq!(ticks, vec![100, 140, 180]);

        let split2 = time_beam_search::<SplitDomain>(split1.completions, &rc, &2, &opts);
        // The slowest split-1 state (stock 2) finishes split 2 first: 180 + 100.
        let best = split2.best().unwrap();
        assert_eq!(best.tick(), 280);
        assert_eq!(best.history, vec![Split::Open(2), Split::Close]);
        assert_eq!(split2.completions.len(), 3);
        assert!(split2.completions.iter().all(|c| c.history.len() == 2 && matches!(c.history[0], Split::Open(_))));
    }

    #[test]
    fn complete_seeds_are_returned_without_expansion() {
        let (p, rc) = fixture();
        let mut done = seed::<SplitState, Split>(&rc, &p);
        done.state.checkpoint = true;
        done.history = vec![Split::Open(0)];
        let res = time_beam_search::<SplitDomain>(vec![done], &rc, &1, &TimeBeamOptions::new(4));
        assert_eq!(res.stats.expanded, 0);
        assert_eq!(res.completions[0].history, vec![Split::Open(0)]);
    }

    // --- History arena -------------------------------------------------------------------------------------------

    #[test]
    fn history_arena_reconstructs_branching_paths() {
        let mut arena = HistoryArena::new();
        let prefix = arena.extend(None, ["a", "b"]);
        let left = arena.push(prefix, "c");
        let right = arena.push(prefix, "d");
        let deeper = arena.push(Some(right), "e");
        assert_eq!(arena.path(Some(left)), vec!["a", "b", "c"]);
        assert_eq!(arena.path(Some(deeper)), vec!["a", "b", "d", "e"]);
        assert_eq!(arena.depth(Some(deeper)), 4);
        assert_eq!(arena.path(None), Vec::<&str>::new());
        assert_eq!(arena.len(), 5);
        assert_eq!(arena.extend(None, Vec::<&str>::new()), None);
    }

    #[test]
    fn completion_histories_replay_to_the_same_tick() {
        let (p, rc) = fixture();
        let mut opts = TimeBeamOptions::new(4);
        opts.bucket_ticks = 50;
        opts.completion_slack = 400;
        let res = time_beam_search::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &opts);
        for c in &res.completions {
            let mut sim = SimState::new(&rc, &p, false, true);
            let mut state = RaceState::default();
            for a in &c.history {
                state = RaceDomain::execute_action(&mut sim, &state, a, &rc, &10).unwrap();
            }
            assert_eq!((sim.tick, state), (c.tick(), c.state));
        }
    }

    // --- Best-first reference ------------------------------------------------------------------------------------

    #[test]
    fn best_first_reference_matches_beam_optimum() {
        let (p, rc) = fixture();
        let opts = BestFirstOptions::default();
        let race = best_first_reference::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &opts);
        assert_eq!(race.best_tick(), Some(100));
        assert_eq!(race.best().unwrap().history, vec![Race::Step; 10]);

        let coal = best_first_reference::<CoalDomain>(vec![seed(&rc, &p)], &rc, &(), &opts);
        assert_eq!(coal.best().unwrap().history, vec![Coal::Gather, Coal::Finish]);
        let beam = time_beam_search::<CoalDomain>(vec![seed(&rc, &p)], &rc, &(), &TimeBeamOptions::new(8));
        assert_eq!(coal.best_tick(), beam.best_tick());

        let merge = best_first_reference::<MergeDomain>(vec![seed(&rc, &p)], &rc, &(), &opts);
        assert_eq!(merge.best_tick(), Some(101));
        assert!(merge.stats.merged_dominated >= 1);

        let tight = best_first_reference::<RaceDomain>(vec![seed(&rc, &p)], &rc, &10, &BestFirstOptions { max_expansions: 2, ..opts });
        assert!(tight.completions.is_empty());
        assert!(tight.stats.truncated);
    }

    // --- Bill of materials ---------------------------------------------------------------------------------------

    fn bom_prototypes() -> Prototypes {
        let mut recipes = vec![
            recipe("iron-gear-wheel", 0.5, &[("iron-plate", 2.0)], &[("iron-gear-wheel", 1.0)]),
            recipe("copper-cable", 0.5, &[("copper-plate", 1.0)], &[("copper-cable", 2.0)]),
            recipe("electronic-circuit", 0.5, &[("iron-plate", 1.0), ("copper-cable", 3.0)], &[("electronic-circuit", 1.0)]),
            recipe(
                "burner-inserter",
                0.5,
                &[("iron-plate", 1.0), ("iron-gear-wheel", 1.0)],
                &[("burner-inserter", 1.0)],
            ),
            recipe(
                "inserter",
                0.5,
                &[("electronic-circuit", 1.0), ("iron-gear-wheel", 1.0), ("iron-plate", 1.0)],
                &[("inserter", 1.0)],
            ),
            recipe("stone-furnace", 0.5, &[("stone", 5.0)], &[("stone-furnace", 1.0)]),
            recipe("iron-plate", 3.2, &[("iron-ore", 1.0)], &[("iron-plate", 1.0)]),
        ];
        recipes.last_mut().unwrap().1.categories = vec!["smelting".to_owned()];
        synthetic_prototypes(recipes)
    }

    #[test]
    fn bill_of_materials_expands_recursively_with_yields_and_stock() {
        let p = bom_prototypes();
        let bom = BillOfMaterials::new(&p);
        assert!(bom.recipe("iron-plate").is_none(), "smelting is not hand-craftable");

        let d = bom.expand(&[("inserter", 2), ("burner-inserter", 1)], |_| 0).unwrap();
        // 3 gears (6 plates), 2 circuits (2 plates + 6 cable = 3 cable runs = 3 copper), 3 inserter plates.
        assert_eq!(d.raw, BTreeMap::from([("copper-plate".to_owned(), 3), ("iron-plate".to_owned(), 11)]));
        assert_eq!(d.crafts["iron-gear-wheel"], 3);
        assert_eq!(d.crafts["copper-cable"], 3);
        assert_eq!(d.crafts["electronic-circuit"], 2);
        assert_eq!(d.intermediates["copper-cable"], 6);
        assert_eq!(d.craft_ticks, (3 + 3 + 2 + 2 + 1) * 30);

        // Odd cable demand rounds up to whole runs; held cable and queued gears are netted first.
        let stock = |item: &str| match item {
            "copper-cable" => 2,
            "iron-gear-wheel" => 2,
            "stone-furnace" => 1,
            _ => 0,
        };
        let d = bom.expand(&[("electronic-circuit", 1), ("burner-inserter", 3), ("stone-furnace", 2)], stock).unwrap();
        assert_eq!(d.crafts["copper-cable"], 1);
        assert_eq!(d.crafts["iron-gear-wheel"], 1);
        assert_eq!(d.crafts["stone-furnace"], 1);
        assert_eq!(d.raw["copper-plate"], 1);
        assert_eq!(d.raw["iron-plate"], 1 + 3 + 2);
        assert_eq!(d.raw["stone"], 5);

        // Intermediates can be cut off as leaves.
        let d = BillOfMaterials::new(&p).treat_as_raw("iron-gear-wheel").expand(&[("burner-inserter", 2)], |_| 0).unwrap();
        assert_eq!(d.raw["iron-gear-wheel"], 2);
        assert!(!d.crafts.contains_key("iron-gear-wheel"));

        // Fully stocked targets need nothing.
        assert_eq!(bom.expand(&[("inserter", 1)], |_| 5).unwrap(), BomDemand::default());
    }

    #[test]
    fn bill_of_materials_counts_sim_inventory_and_pending_crafts() {
        let p = bom_prototypes();
        let rc = RouteCache::new(Arc::new(Sites::default()), None, 1.);
        let mut sim = SimState::new(&rc, &p, false, true);
        sim.inv.add("iron-plate", 4);
        sim.pending.push((90, "iron-gear-wheel", 1));
        let d = BillOfMaterials::new(&p).expand_for_sim(&sim, &[("burner-inserter", 2), ("stone-furnace", 1)]).unwrap();
        // The starting stone furnace covers the furnace; 1 gear is queued; 1 gear + 2 plates need 4 plates (held).
        assert_eq!(d.crafts, BTreeMap::from([("burner-inserter".to_owned(), 2), ("iron-gear-wheel".to_owned(), 1)]));
        assert!(d.raw.is_empty());
    }

    #[test]
    fn bill_of_materials_rejects_cycles() {
        let p = synthetic_prototypes(vec![recipe("a", 1.0, &[("b", 1.0)], &[("a", 1.0)]), recipe("b", 1.0, &[("a", 1.0)], &[("b", 1.0)])]);
        assert!(BillOfMaterials::new(&p).expand(&[("a", 1)], |_| 0).is_err());
        assert!(BillOfMaterials::new(&p).expand_raw(&[("a", 1)], |_| 0, []).is_err());
    }

    #[test]
    fn expand_raw_matches_expand() {
        let p = bom_prototypes();
        let stocks: [fn(&str) -> i64; 3] = [
            |_| 0,
            |item| match item {
                "copper-cable" => 2,
                "iron-gear-wheel" => 2,
                "stone-furnace" => 1,
                _ => 0,
            },
            |item| if item == "iron-plate" { 7 } else { 1 },
        ];
        let targets: [&[(&str, i64)]; 4] = [
            &[("inserter", 2), ("burner-inserter", 1)],
            &[("electronic-circuit", 1), ("burner-inserter", 3), ("stone-furnace", 2)],
            &[("stone-furnace", 1), ("stone", 3)],
            &[("inserter", 1)],
        ];
        for bom in [BillOfMaterials::new(&p), BillOfMaterials::new(&p).treat_as_raw("iron-gear-wheel")] {
            for targets in targets {
                for stock in stocks {
                    let d = bom.expand(targets, stock).unwrap();
                    let (raw, any) = bom.expand_raw(targets, stock, ["iron-plate", "copper-plate", "iron-gear-wheel"]).unwrap();
                    let want = |item: &str| d.raw.get(item).copied().unwrap_or(0);
                    assert_eq!(raw, [want("iron-plate"), want("copper-plate"), want("iron-gear-wheel")], "{targets:?}");
                    assert_eq!(any, !d.raw.is_empty(), "{targets:?}");
                }
            }
        }
    }

    #[test]
    fn bill_of_materials_on_real_prototypes() {
        let Ok(p) = Prototypes::shared() else { return };
        let d = BillOfMaterials::new(p).expand(&[("burner-mining-drill", 1)], |_| 0).unwrap();
        assert_eq!(d.raw.get("iron-plate"), Some(&9));
        assert_eq!(d.raw.get("stone"), Some(&5));
        assert_eq!(d.crafts.get("iron-gear-wheel"), Some(&3));
    }
}
