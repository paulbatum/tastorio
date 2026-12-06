//! Comparing simulated timings against headless runner traces.
//!
//! `analyze` aligns per-step predicted completion ticks (`PredictedStep`, produced
//! by replaying a schedule on the sim) with the runner's `step` events (`step_index` -> `tick`) and returns a
//! `TraceReport`: a per-task time table, a time-by-category breakdown, signed drift (`real - sim`) by step kind, the
//! biggest single-step drifts, and the point where a stalled or warning run diverged. `format_report` renders it.
//!
//! Each step's duration is measured from the previous step's completion. For non-walk steps, the part of that
//! duration the sim spent arriving from an earlier walk is booked as walking; for one-tick steps (build, put, take,
//! craft, ...) any real overrun is also assumed to be walking or reach time.
//!
//! `Headroom` bounds what a finer-grained planner could win: wait time by reason, hand-craft queue idle time (and
//! the part of it while the character held plates), and producers stalled on fuel or a full output during replay.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::goals::steel_axe_micro::{self, MicroProgress, MicroSchedule, SteelAxeSplit1};
use crate::micro::MicroDomain;
use crate::search::{ScheduleDomain, SearchResult};
use crate::sim::{OUTPUT_CAP, RESEARCH_GATE_MARGIN, SimState, Smelter};
use crate::sites::walk_ticks;
use crate::types::{Plan, Point, Prototypes, RunResult, Step, StepKind};

pub const ONE_TICK_KINDS: [StepKind; 7] =
    [StepKind::Build, StepKind::Put, StepKind::Take, StepKind::Recipe, StepKind::Craft, StepKind::Tech, StepKind::Pause];
pub const TOP_DRIFTS: usize = 10;
pub const TOP_IDLE_TASKS: usize = 5;

/// The snake_case name of a step kind, as written in plans and traces.
pub fn kind_name(kind: StepKind) -> String {
    match serde_json::to_value(kind) {
        Ok(Value::String(s)) => s,
        _ => format!("{kind:?}"),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Trace parsing
// ---------------------------------------------------------------------------------------------------------------

fn event_name(e: &Value) -> &str {
    e.get("event").and_then(Value::as_str).unwrap_or_default()
}

fn event_tick(e: &Value) -> Option<i64> {
    e.get("tick").and_then(Value::as_i64)
}

/// Parse the lines of a runner `trace.jsonl` (blank lines skipped).
pub fn parse_trace_lines(text: &str) -> Result<Vec<Value>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| serde_json::from_str(line).with_context(|| format!("trace line {}", n + 1)))
        .collect()
}

/// Read and parse a runner `trace.jsonl` into a `RunResult`.
pub fn read_trace(path: &Path) -> Result<RunResult> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(parse_trace(parse_trace_lines(&text)?))
}

/// Summarise runner trace events into a `RunResult`.
pub fn parse_trace(events: Vec<Value>) -> RunResult {
    let complete = events.iter().find(|e| event_name(e) == "complete");
    let of = |kind: &str| events.iter().filter(|e| event_name(e) == kind).cloned().collect::<Vec<_>>();
    // table_to_json writes {} as [], so anything but an object is empty.
    let final_inventory = complete
        .and_then(|c| c.get("inventory"))
        .and_then(Value::as_object)
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect())
        .unwrap_or_default();
    RunResult {
        completed: complete.is_some(),
        reason: complete.and_then(|c| c.get("reason")).and_then(Value::as_str).map(str::to_string),
        final_tick: match complete {
            Some(c) => event_tick(c),
            None => events.last().and_then(event_tick),
        },
        steps_executed: events.iter().filter(|e| event_name(e) == "step").count(),
        warnings: of("warning"),
        errors: of("error"),
        final_position: complete.and_then(|c| c.get("position")).cloned(),
        final_inventory,
        events,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Sim replay with per-step predicted ticks
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct StepRecord {
    kind: StepKind,
    comment: Option<String>,
    task_index: usize,
    done: Option<i64>,
    walk: i64,
}

/// `SimState::tracer` hook: records when each emitted step should complete in the runner.
#[derive(Debug, Clone, Default)]
pub struct StepRecorder {
    /// Task the steps being emitted belong to.
    pub task_index: usize,
    records: Vec<StepRecord>,
    /// Record of a step that completes at the next `sync_crafts` (or task end).
    open: Option<usize>,
}

impl StepRecorder {
    fn prev_done(&self) -> i64 {
        self.records.last().and_then(|r| r.done).unwrap_or(0)
    }

    /// Called as step `index` is emitted, with the sim's tick and walk arrival at that moment.
    pub fn on_step(&mut self, step: &Step, index: usize, tick: i64, walk_end: i64) {
        self.close_open(tick);
        debug_assert_eq!(index, self.records.len(), "tracer must be attached before any step is emitted");
        let prev = self.prev_done();
        let (done, walk) = match step.kind {
            // The runner's walk step completes once the previous walk has arrived.
            StepKind::Walk => {
                let done = tick.max(walk_end);
                (Some(done), (done - prev).max(0))
            }
            StepKind::Craft => (Some(tick + 1), (tick - prev).max(0)),
            StepKind::Tech | StepKind::Pause => (Some(tick), (tick - prev).max(0)),
            // wait, mine, build, put, take, recipe: tick advances, then `sync_crafts` runs.
            _ => {
                self.open = Some(index);
                (None, (tick - prev).max(0))
            }
        };
        self.records.push(StepRecord {
            kind: step.kind,
            comment: step.comment.clone(),
            task_index: self.task_index,
            done,
            walk,
        });
    }

    /// One `walk_to` emits a walk step per waypoint (records `first..`). Each completes, i.e. starts walking, once the
    /// previous leg has arrived: the step for waypoint `k` completes on arrival at waypoint `k - 1`.
    pub fn walk_legs(&mut self, first: usize, start: Point, waypoints: &[Point], speed: f64) {
        let mut from = start;
        for (k, &to) in waypoints.iter().enumerate().take(waypoints.len().saturating_sub(1)) {
            let prev_done = self.records[first + k].done.unwrap_or(0);
            let rec = &mut self.records[first + k + 1];
            let leg = walk_ticks(from, to, speed);
            rec.done = Some(prev_done + leg);
            rec.walk = leg;
            from = to;
        }
    }

    /// Complete the open step at `tick`.
    pub fn close_open(&mut self, tick: i64) {
        if let Some(i) = self.open.take() {
            self.records[i].done = Some(tick);
        }
    }

    fn into_predictions(self) -> Vec<PredictedStep> {
        self.records
            .into_iter()
            .enumerate()
            .map(|(index, r)| PredictedStep {
                index,
                kind: r.kind,
                comment: r.comment,
                task_index: r.task_index,
                sim_done: r.done.unwrap_or(0),
                sim_walk: r.walk,
            })
            .collect()
    }
}

/// Replay `result.tasks` exactly as `search::replay` does with recorded steps (exact routing), returning predicted
/// steps, task spans, and the sim's research completion ticks.
pub fn replay_predictions<D: ScheduleDomain>(
    result: &SearchResult<D>,
    prototypes: &Prototypes,
) -> Result<(Vec<PredictedStep>, Vec<TaskSpan>, BTreeMap<String, i64>)> {
    let Replay { steps, spans, research, .. } = replay_with_gates(result, prototypes)?;
    Ok((steps, spans, research))
}

struct Replay {
    steps: Vec<PredictedStep>,
    spans: Vec<TaskSpan>,
    research: BTreeMap<String, i64>,
    /// In the order in which the factory model scheduled the lab technologies.
    lab_techs: Vec<&'static str>,
    crafts: Vec<CraftEnqueue>,
    windows: Vec<TaskWindow>,
    stalls: Vec<ProducerStall>,
}

fn held_plates(sim: &SimState) -> i64 {
    sim.inv.get("iron-plate") + sim.inv.get("copper-plate")
}

/// Add the stalls each producer shows over `[t0, t1]`, judged from its state at the end of the task.
fn record_stalls(sim: &SimState, t0: i64, t1: i64, stalls: &mut Vec<ProducerStall>) {
    let mut add = |producer: String, fuel_out: i64, output_cap: i64, first: Option<i64>| {
        if fuel_out == 0 && output_cap == 0 {
            return;
        }
        let entry = match stalls.iter_mut().position(|s| s.producer == producer) {
            Some(i) => &mut stalls[i],
            None => {
                stalls.push(ProducerStall { producer, ..Default::default() });
                stalls.last_mut().unwrap()
            }
        };
        entry.fuel_out_ticks += fuel_out;
        entry.output_cap_ticks += output_cap;
        entry.first_stall_tick = entry.first_stall_tick.or(first);
    };
    for (metal, smelters) in [("iron", &sim.iron_smelters), ("copper", &sim.copper_smelters)] {
        for (i, s) in smelters.iter().enumerate() {
            let st = smelter_stall(s, t0, t1);
            add(format!("{metal} smelter #{i}"), st.fuel_out, st.output_cap, st.first);
        }
    }
    for (i, d) in sim.stone_drills.iter().enumerate() {
        let from = d.fuel_until.max(d.start_tick).max(t0);
        let dry = (t1 - from).max(0);
        add(format!("stone drill #{i}"), dry, 0, (dry > 0).then_some(from));
    }
    if let Some(coal) = &sim.coal_state {
        for (i, &taken) in coal.taken.iter().enumerate() {
            let from = coal_cap_tick(coal.start_tick, taken).max(t0);
            let capped = (t1 - from).max(0);
            add(format!("coal drill #{i}"), 0, capped, (capped > 0).then_some(from));
        }
    }
}

/// Per-task bookkeeping shared by every replay: spans, crafts, craft-queue windows, and producer stalls.
#[derive(Default)]
struct TaskLog {
    spans: Vec<TaskSpan>,
    crafts: Vec<CraftEnqueue>,
    windows: Vec<TaskWindow>,
    stalls: Vec<ProducerStall>,
}

/// Sim state when a task began.
struct TaskStart {
    index: usize,
    first_step: usize,
    tick: i64,
    plates: i64,
}

impl TaskLog {
    fn begin(&self, sim: &mut SimState, index: usize) -> TaskStart {
        if let Some(t) = sim.tracer.as_deref_mut() {
            t.task_index = index;
        }
        TaskStart { index, first_step: sim.steps.len(), tick: sim.tick, plates: held_plates(sim) }
    }

    fn end(&mut self, sim: &mut SimState, prototypes: &Prototypes, start: TaskStart, name: String) {
        let TaskStart { index: i, first_step: first, tick: t0, plates: plates0 } = start;
        let tick = sim.tick;
        if let Some(t) = sim.tracer.as_deref_mut() {
            t.close_open(tick);
        }
        if let Some(t) = sim.tracer.as_deref() {
            for (idx, step) in sim.steps.iter().enumerate().skip(first).filter(|(_, s)| s.kind == StepKind::Craft) {
                let recipe = step.recipe.as_deref().and_then(|r| prototypes.recipes.get(r));
                let base_ticks = recipe.map_or(0, |r| ((r.energy * 60.0).ceil() as i64 + 1) * step.amount.unwrap_or(1));
                let tick = t.records.get(idx).and_then(|r| r.done).unwrap_or(t0);
                self.crafts.push(CraftEnqueue { task_index: i, tick, base_ticks });
            }
        }
        self.windows.push(TaskWindow {
            index: i,
            name: name.clone(),
            start: t0,
            end: tick,
            craft_end: sim.craft_end,
            holds_plates: plates0.min(held_plates(sim)) > 0,
        });
        record_stalls(sim, t0, tick, &mut self.stalls);
        self.spans.push(TaskSpan { index: i, name, first_step: first, end_step: sim.steps.len() });
    }

    /// Collect predictions and research ticks once the last task has run. Lab technologies come from the factory
    /// model when the sim has one, else from the techs the sim researched, in completion order.
    fn finish(self, sim: &mut SimState) -> Replay {
        let mut research: BTreeMap<_, _> = sim.research_done().map(|(tech, tick)| (tech.to_string(), tick)).collect();
        let mut lab_techs = Vec::new();
        if let Some(model) = sim.factory.as_ref().and_then(|f| f.research.as_ref()) {
            for tech in model.techs.iter() {
                lab_techs.push(tech.name);
                if let Some(tick) = model.predict_done(tech.name) {
                    // unlock_tick applies RESEARCH_GATE_MARGIN to the unpadded model completion.
                    research.insert(tech.name.to_owned(), tick);
                }
            }
        } else {
            let mut done: Vec<(i64, &'static str)> = sim.research_done().map(|(tech, tick)| (tick, tech)).collect();
            done.sort();
            lab_techs = done.into_iter().map(|(_, tech)| tech).collect();
        }
        let steps = sim.tracer.take().map(|t| t.into_predictions()).unwrap_or_default();
        let TaskLog { spans, crafts, windows, stalls } = self;
        Replay { steps, spans, research, lab_techs, crafts, windows, stalls }
    }
}

fn replay_with_gates<D: ScheduleDomain>(result: &SearchResult<D>, prototypes: &Prototypes) -> Result<Replay> {
    let layout = &*result.layout;
    let mut sim = SimState::new(D::route_cache(layout), prototypes, true, false);
    D::init_sim(&mut sim, layout, &result.config);
    sim.tracer = Some(Box::default());
    let mut state = D::State::default();
    let mut log = TaskLog::default();
    for (i, &task) in result.tasks.iter().enumerate() {
        let start = log.begin(&mut sim, i);
        state = D::execute_task(&mut sim, &state, task, layout, &result.config)
            .map_err(|e| anyhow!("replay failed at task {i} ({task}): {e}"))?;
        sim.check_task_inventory().with_context(|| format!("inventory after task {i} ({task})"))?;
        log.end(&mut sim, prototypes, start, task.to_string());
    }
    anyhow::ensure!(D::is_done(&state), "replayed schedule did not finish");
    Ok(log.finish(&mut sim))
}

/// Replay a Steel Axe% micro schedule exactly as [`steel_axe_micro::replay_schedule_sim`] does with recorded steps,
/// one task per micro action. The closing pause joins the last action's span.
fn replay_micro_with_gates(sched: &MicroSchedule<'_>, prototypes: &Prototypes) -> Result<Replay> {
    let mut sim = steel_axe_micro::init_sim(&sched.layout, prototypes, true, false);
    sim.tracer = Some(Box::default());
    let mut state = MicroProgress::default();
    let mut log = TaskLog::default();
    let n = sched.micro.len();
    for (i, action) in sched.micro.iter().enumerate() {
        let start = log.begin(&mut sim, i);
        state = SteelAxeSplit1::execute_action(&mut sim, &state, action, &sched.layout, &sched.config)
            .map_err(|e| anyhow!("replay failed at micro action {i} ({action:?}): {e}"))?;
        sim.check_task_inventory().with_context(|| format!("inventory after micro action {i} ({action:?})"))?;
        if i + 1 == n {
            anyhow::ensure!(steel_axe_micro::is_split2_complete(&sim, &state), "replayed micro schedule did not finish");
            sim.pause(steel_axe_micro::COMPLETE_PAUSE);
        }
        log.end(&mut sim, prototypes, start, format!("{action:?}"));
    }
    anyhow::ensure!(n > 0, "empty micro schedule");
    Ok(log.finish(&mut sim))
}

/// [`replay_predictions`] for a Steel Axe% micro schedule: one task span per micro action.
pub fn replay_micro_predictions(
    sched: &MicroSchedule<'_>,
    prototypes: &Prototypes,
) -> Result<(Vec<PredictedStep>, Vec<TaskSpan>, BTreeMap<String, i64>)> {
    let Replay { steps, spans, research, .. } = replay_micro_with_gates(sched, prototypes)?;
    Ok((steps, spans, research))
}

/// Replay `result` on the sim and align it with the runner trace `run`.
pub fn analyze_run<D: ScheduleDomain>(result: &SearchResult<D>, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport> {
    Ok(report_from_replay(replay_with_gates(result, prototypes)?, run))
}

/// [`analyze_run`] for a Steel Axe% micro schedule (one task per micro action).
pub fn analyze_micro_run(sched: &MicroSchedule<'_>, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport> {
    Ok(report_from_replay(replay_micro_with_gates(sched, prototypes)?, run))
}

/// A searched schedule `trace-diff` can export and replay: macro task schedules and Steel Axe% micro schedules.
pub trait TraceSchedule {
    /// The plan the headless runner executes.
    fn plan(&self, prototypes: &Prototypes, goal: &str, map_gen_settings: Option<Value>) -> Result<Plan>;
    /// Replay on the sim and align with the runner trace `run`.
    fn analyze(&self, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport>;
}

impl<D: ScheduleDomain> TraceSchedule for SearchResult<D> {
    fn plan(&self, prototypes: &Prototypes, goal: &str, map_gen_settings: Option<Value>) -> Result<Plan> {
        Ok(crate::search::replay(self, prototypes, true)?.0.to_plan(goal, map_gen_settings))
    }

    fn analyze(&self, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport> {
        analyze_run(self, prototypes, run)
    }
}

impl TraceSchedule for MicroSchedule<'_> {
    fn plan(&self, prototypes: &Prototypes, goal: &str, map_gen_settings: Option<Value>) -> Result<Plan> {
        let plan = steel_axe_micro::schedule_plan(self, prototypes, map_gen_settings)?;
        Ok(Plan { goal: goal.to_string(), ..plan })
    }

    fn analyze(&self, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport> {
        analyze_micro_run(self, prototypes, run)
    }
}

fn report_from_replay(replay: Replay, run: &RunResult) -> TraceReport {
    let mut report = analyze(&replay.steps, &replay.spans, run, Some(&replay.research));
    report.research_gates = replay.lab_techs.iter().map(|name| {
        let sim_done = replay.research.get(*name).copied();
        let real_tick = report.research.iter().find(|(n, _, _)| n == *name).and_then(|(_, _, t)| *t);
        ResearchGate::new(name, sim_done, real_tick)
    }).collect();
    report.headroom.craft_queue = Some(craft_queue_usage(&replay.crafts, &replay.windows));
    report.headroom.producer_stalls = replay.stalls;
    report.headroom.producer_stalls.sort_by_key(|s| -(s.fuel_out_ticks + s.output_cap_ticks));
    report
}

// ---------------------------------------------------------------------------------------------------------------
// Report types
// ---------------------------------------------------------------------------------------------------------------

/// A step the sim emitted, with the tick it predicts the runner reports it complete.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PredictedStep {
    pub index: usize,
    pub kind: StepKind,
    pub comment: Option<String>,
    pub task_index: usize,
    pub sim_done: i64,
    /// Ticks of the step's duration the sim spends arriving from an earlier walk.
    pub sim_walk: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskSpan {
    pub index: usize,
    pub name: String,
    pub first_step: usize,
    /// Exclusive.
    pub end_step: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepTiming {
    pub index: usize,
    pub kind: StepKind,
    pub comment: Option<String>,
    pub task_index: usize,
    pub category: String,
    pub sim_done: i64,
    pub real_done: Option<i64>,
    pub sim_dur: i64,
    pub real_dur: Option<i64>,
    /// The run ended (goal or stall) while this step was still running.
    pub partial: bool,
}

impl StepTiming {
    /// Cumulative drift at this step's completion.
    pub fn drift(&self) -> Option<i64> {
        self.real_done.map(|r| r - self.sim_done)
    }

    /// Drift this step added on its own.
    pub fn step_drift(&self) -> Option<i64> {
        self.real_dur.map(|r| r - self.sim_dur)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskTiming {
    pub index: usize,
    pub name: String,
    pub first_step: usize,
    pub end_step: usize,
    pub sim_ticks: i64,
    /// None if no step of the task ran.
    pub real_ticks: Option<i64>,
    /// Every step of the task completed in the run.
    pub complete: bool,
    pub real_end: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KindDrift {
    pub kind: StepKind,
    pub count: usize,
    pub total: i64,
    pub mean: f64,
    pub max_abs: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Divergence {
    /// "stall", "warning", "error", or "incomplete".
    pub reason: String,
    pub step_index: usize,
    pub task_index: usize,
    pub task: String,
    pub kind: StepKind,
    pub comment: Option<String>,
    pub message: Option<String>,
    pub sim_tick: i64,
    pub real_tick: Option<i64>,
    /// Cumulative drift at the last completed step before it.
    pub drift_before: Option<i64>,
}

fn serialize_indices<S: Serializer>(steps: &[StepTiming], s: S) -> std::result::Result<S::Ok, S::Error> {
    s.collect_seq(steps.iter().map(|step| step.index))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResearchGate {
    pub name: String,
    pub sim_done: Option<i64>,
    pub real_tick: Option<i64>,
    /// Ticks between the real completion and the earliest gated step.
    pub slack: Option<i64>,
}

impl ResearchGate {
    fn new(name: &str, sim_done: Option<i64>, real_tick: Option<i64>) -> Self {
        let slack = sim_done.zip(real_tick).map(|(sim, real)| sim + RESEARCH_GATE_MARGIN - real);
        Self { name: name.into(), sim_done, real_tick, slack }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TraceReport {
    pub reason: Option<String>,
    pub sim_final_tick: i64,
    pub real_final_tick: Option<i64>,
    pub steps: Vec<StepTiming>,
    pub tasks: Vec<TaskTiming>,
    /// category -> (sim ticks, real ticks), over steps that ran.
    pub categories: BTreeMap<String, (i64, i64)>,
    pub drift_by_kind: Vec<KindDrift>,
    /// Serialised as step indices.
    #[serde(serialize_with = "serialize_indices")]
    pub top_drifts: Vec<StepTiming>,
    pub divergence: Option<Divergence>,
    /// (tech, sim tick, real tick).
    pub research: Vec<(String, Option<i64>, Option<i64>)>,
    pub research_gates: Vec<ResearchGate>,
    pub headroom: Headroom,
    pub warnings: Vec<Value>,
    pub errors: Vec<Value>,
}

/// Time a finer-grained plan could reclaim.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Headroom {
    pub waits: WaitBreakdown,
    /// From the sim replay (`analyze_run` only).
    pub craft_queue: Option<CraftQueueUsage>,
    /// From the sim replay (`analyze_run` only), most stalled first.
    pub producer_stalls: Vec<ProducerStall>,
}

/// Wait steps' own time (walking before them excluded), by reason.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct WaitBreakdown {
    pub sim_ticks: i64,
    /// Over wait steps that ran.
    pub real_ticks: i64,
    /// Of the sim run time.
    pub sim_fraction: f64,
    /// Of the real time covered by steps that ran.
    pub real_fraction: f64,
    /// Most sim time first.
    pub reasons: Vec<WaitReason>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct WaitReason {
    pub reason: String,
    pub count: usize,
    pub sim_ticks: i64,
    pub real_ticks: i64,
}

/// A hand-craft enqueued during replay: queued at `tick`, lasting at least `base_ticks` (the recipe itself, without
/// intermediates crafted for it).
#[derive(Debug, Clone, PartialEq)]
pub struct CraftEnqueue {
    pub task_index: usize,
    pub tick: i64,
    pub base_ticks: i64,
}

/// A task's sim tick range and the craft queue's end once it finishes.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskWindow {
    pub index: usize,
    pub name: String,
    pub start: i64,
    pub end: i64,
    pub craft_end: i64,
    /// The character held iron or copper plates at both the start and the end of the task.
    pub holds_plates: bool,
}

/// Hand-craft queue utilisation over the sim run. The queue end after each task is exact; within a task each craft
/// but the last is assumed to take its recipe's own time.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CraftQueueUsage {
    pub crafts: usize,
    pub run_ticks: i64,
    pub busy_ticks: i64,
    pub idle_ticks: i64,
    /// Idle ticks during tasks in which the character held plates throughout (see `TaskWindow::holds_plates`).
    pub idle_with_plates_ticks: i64,
    /// Tasks with the most idle-with-plates time.
    pub top_idle_tasks: Vec<TaskIdle>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskIdle {
    pub task_index: usize,
    pub task: String,
    pub idle_ticks: i64,
    pub idle_with_plates_ticks: i64,
}

/// Ticks a drill or smelter stood still during the sim replay. Lower bounds: a stall ended by an interaction within
/// the same task (refuel, take) is not seen.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProducerStall {
    pub producer: String,
    pub fuel_out_ticks: i64,
    pub output_cap_ticks: i64,
    pub first_stall_tick: Option<i64>,
}

impl TraceReport {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).expect("trace report serialises")
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Categories
// ---------------------------------------------------------------------------------------------------------------

fn wait_category(comment: Option<&str>) -> &'static str {
    let c = comment.unwrap_or_default().to_lowercase();
    if c.contains("research") {
        "lab research"
    } else if c.contains("wait for queued") {
        "wait: queued intermediate"
    } else if c.contains("power") {
        "wait: power"
    } else if c.contains("service") {
        "wait: service"
    } else if c.contains("iron-plate") {
        "wait: iron"
    } else if c.contains("copper-plate") {
        "wait: copper"
    } else if c.contains("coal") {
        "wait: coal"
    } else if c.contains("stone") {
        "wait: stone"
    } else if c.contains("steel") && c.contains("smelt") {
        "steel smelting"
    } else if c.contains("assembler") {
        "wait: assembler"
    } else {
        "hand-crafting" // untagged waits come from `wait_for_item` on queued crafts
    }
}

/// Category for the time a step spends on its own work (walking before it is booked separately).
pub fn step_category(kind: StepKind, comment: Option<&str>) -> &'static str {
    let c = comment.unwrap_or_default().to_lowercase();
    match kind {
        StepKind::Walk => "walking",
        StepKind::Mine if c.contains("rock") => "mining rocks",
        StepKind::Mine if c.contains("tree") => "mining trees",
        StepKind::Mine => "mining ore",
        StepKind::Wait => wait_category(comment),
        StepKind::Craft => "hand-crafting",
        _ => "build & logistics",
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------------------------------------------

/// Align predicted step ticks with the runner trace in `run`. `sim_research` maps tech -> sim completion tick.
pub fn analyze(
    preds: &[PredictedStep],
    spans: &[TaskSpan],
    run: &RunResult,
    sim_research: Option<&BTreeMap<String, i64>>,
) -> TraceReport {
    let mut real_at: HashMap<usize, i64> = HashMap::new();
    for e in run.events.iter().filter(|e| event_name(e) == "step") {
        if let (Some(idx), Some(tick)) = (e.get("step_index").and_then(Value::as_u64), event_tick(e)) {
            real_at.insert(idx as usize, tick);
        }
    }
    let start_tick = run.events.iter().find(|e| event_name(e) == "start").and_then(event_tick).unwrap_or(0);
    let complete = run.events.iter().find(|e| event_name(e) == "complete");
    let first_missing = preds.iter().find(|p| !real_at.contains_key(&p.index)).map(|p| p.index);

    let mut steps = Vec::with_capacity(preds.len());
    let mut cats_sim: BTreeMap<String, i64> = BTreeMap::new();
    let mut cats_real: BTreeMap<String, i64> = BTreeMap::new();
    let (mut prev_sim, mut prev_real) = (0i64, Some(start_tick));
    let mut waits: Vec<WaitReason> = Vec::new();
    for p in preds {
        let mut real_done = real_at.get(&p.index).copied();
        let mut partial = false;
        if real_done.is_none() && Some(p.index) == first_missing && run.final_tick.is_some() && prev_real.is_some() {
            real_done = run.final_tick;
            partial = true;
        }
        let category = step_category(p.kind, p.comment.as_deref());
        let sim_dur = p.sim_done - prev_sim;
        let real_dur = match (real_done, prev_real) {
            (Some(done), Some(prev)) => Some(done - prev),
            _ => None,
        };
        let stalled = partial && run.reason.as_deref() == Some("stall");
        steps.push(StepTiming {
            index: p.index,
            kind: p.kind,
            comment: p.comment.clone(),
            task_index: p.task_index,
            category: if stalled { "stalled" } else { category }.to_string(),
            sim_done: p.sim_done,
            real_done,
            sim_dur,
            real_dur,
            partial,
        });
        // Category accounting: split off the walking portion the sim attributes to this step.
        let sim_walk = if p.kind != StepKind::Walk { p.sim_walk.min(sim_dur.max(0)) } else { sim_dur };
        *cats_sim.entry("walking".into()).or_default() += sim_walk;
        *cats_sim.entry(category.into()).or_default() += sim_dur - sim_walk;
        if p.kind == StepKind::Wait {
            let reason = wait_reason(p.comment.as_deref());
            let i = waits.iter().position(|w| w.reason == reason).unwrap_or_else(|| {
                waits.push(WaitReason { reason: reason.into(), ..Default::default() });
                waits.len() - 1
            });
            waits[i].count += 1;
            waits[i].sim_ticks += sim_dur - sim_walk;
            if let Some(real_dur) = real_dur.filter(|_| !stalled) {
                waits[i].real_ticks += real_dur - real_dur.min(sim_walk);
            }
        }
        if let Some(real_dur) = real_dur {
            if stalled {
                *cats_real.entry("stalled".into()).or_default() += real_dur;
            } else if p.kind == StepKind::Walk {
                *cats_real.entry("walking".into()).or_default() += real_dur;
            } else {
                let (walk, own) = if ONE_TICK_KINDS.contains(&p.kind) {
                    let own = real_dur.min((sim_dur - sim_walk).max(0));
                    (real_dur - own, own)
                } else {
                    let walk = real_dur.min(sim_walk);
                    (walk, real_dur - walk)
                };
                *cats_real.entry("walking".into()).or_default() += walk;
                *cats_real.entry(category.into()).or_default() += own;
            }
        }
        prev_sim = p.sim_done;
        prev_real = real_done;
    }

    let tasks = spans
        .iter()
        .map(|span| {
            let ts = slice(&steps, span.first_step, span.end_step);
            let ran: Vec<&StepTiming> = ts.iter().filter(|s| s.real_dur.is_some()).collect();
            TaskTiming {
                index: span.index,
                name: span.name.clone(),
                first_step: span.first_step,
                end_step: span.end_step,
                sim_ticks: ts.iter().map(|s| s.sim_dur).sum(),
                real_ticks: (!ran.is_empty()).then(|| ran.iter().filter_map(|s| s.real_dur).sum()),
                complete: !ts.is_empty() && ts.iter().all(|s| s.real_done.is_some() && !s.partial),
                real_end: ran.last().and_then(|s| s.real_done),
            }
        })
        .collect();

    let mut by_kind: Vec<(StepKind, Vec<i64>)> = Vec::new();
    for s in &steps {
        let Some(d) = s.step_drift().filter(|_| !s.partial) else { continue };
        match by_kind.iter_mut().find(|(k, _)| *k == s.kind) {
            Some((_, v)) => v.push(d),
            None => by_kind.push((s.kind, vec![d])),
        }
    }
    let mut drift_by_kind: Vec<KindDrift> = by_kind
        .into_iter()
        .map(|(kind, v)| {
            let total: i64 = v.iter().sum();
            KindDrift {
                kind,
                count: v.len(),
                total,
                mean: total as f64 / v.len() as f64,
                max_abs: v.iter().map(|d| d.abs()).max().unwrap_or(0),
            }
        })
        .collect();
    drift_by_kind.sort_by_key(|d| -d.total.abs());
    let mut top: Vec<StepTiming> = steps.iter().filter(|s| s.step_drift().is_some() && !s.partial).cloned().collect();
    top.sort_by_key(|s| -s.step_drift().unwrap_or(0).abs());
    top.truncate(TOP_DRIFTS);

    let divergence = divergence(&steps, spans, run, first_missing);
    let empty = BTreeMap::new();
    let sim_research = sim_research.unwrap_or(&empty);
    let mut real_research: BTreeMap<String, i64> = BTreeMap::new();
    for e in run.events.iter().filter(|e| event_name(e) == "research") {
        if let (Some(name), Some(tick)) = (e.get("name").and_then(Value::as_str), event_tick(e)) {
            real_research.insert(name.to_string(), tick);
        }
    }
    let mut names: Vec<&String> = sim_research.keys().chain(real_research.keys()).collect();
    names.sort();
    names.dedup();
    names.sort_by_key(|n| real_research.get(*n).or_else(|| sim_research.get(*n)).copied().unwrap_or(0));
    let research =
        names.into_iter().map(|n| (n.clone(), sim_research.get(n).copied(), real_research.get(n).copied())).collect();

    let total_sim: i64 = cats_sim.values().sum();
    let total_real: i64 = cats_real.values().sum();
    let fraction = |part: i64, total: i64| if total > 0 { part as f64 / total as f64 } else { 0.0 };
    waits.sort_by_key(|w| -w.sim_ticks);
    let wait_sim = waits.iter().map(|w| w.sim_ticks).sum();
    let wait_real = waits.iter().map(|w| w.real_ticks).sum();
    let headroom = Headroom {
        waits: WaitBreakdown {
            sim_ticks: wait_sim,
            real_ticks: wait_real,
            sim_fraction: fraction(wait_sim, total_sim),
            real_fraction: fraction(wait_real, total_real),
            reasons: waits,
        },
        ..Default::default()
    };
    let categories = cats_sim
        .keys()
        .chain(cats_real.keys())
        .map(|k| (k.clone(), (cats_sim.get(k).copied().unwrap_or(0), cats_real.get(k).copied().unwrap_or(0))))
        .collect();
    TraceReport {
        reason: run.reason.clone(),
        sim_final_tick: preds.last().map_or(0, |p| p.sim_done),
        real_final_tick: match complete {
            Some(c) => event_tick(c),
            None => run.final_tick,
        },
        steps,
        tasks,
        categories,
        drift_by_kind,
        top_drifts: top,
        divergence,
        research,
        research_gates: vec![],
        headroom,
        warnings: run.warnings.clone(),
        errors: run.errors.clone(),
    }
}

/// Bucket for a wait step's comment.
pub fn wait_reason(comment: Option<&str>) -> &'static str {
    let c = comment.unwrap_or_default().to_lowercase();
    if c.is_empty() || c.contains("queued") {
        "craft queue" // untagged waits come from `wait_for_item` on queued crafts
    } else if c.contains("research") || c.contains("unlock") {
        "research/unlock"
    } else if c.contains("coal loop") {
        "coal loop"
    } else if c.contains("iron-plate") {
        "iron plates"
    } else if c.contains("copper-plate") {
        "copper plates"
    } else if c.contains("stone") {
        "stone drills"
    } else if c.contains("steel") && c.contains("smelt") {
        "steel smelting"
    } else if c.contains("assembler") {
        "assemblers"
    } else {
        "other"
    }
}

/// Tick from which coal-loop drill stock sits at its cap, given its takes so far.
fn coal_cap_tick(start_tick: i64, taken: i64) -> i64 {
    start_tick + 300 + 300 * (46 + taken)
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SmelterStall {
    pub fuel_out: i64,
    pub output_cap: i64,
    pub first: Option<i64>,
}

/// Ticks of `[t0, t1]` a smelter (in its state at `t1`, before advancing) stood out of fuel or with a full output.
pub fn smelter_stall(s: &Smelter, t0: i64, t1: i64) -> SmelterStall {
    let dry_from = s.fuel_until.max(t0);
    let fuel_out = (t1 - dry_from).max(0);
    // No interaction after `last_tick`, so the output only grows until the fuel runs out.
    let (lo, hi) = (t0.max(s.last_tick), t1.min(s.fuel_until));
    let capped_at = |t: i64| {
        let mut c = s.clone();
        c.advance(t);
        c.stored >= OUTPUT_CAP
    };
    let cap_from = if lo < hi && capped_at(hi) {
        let (mut a, mut b) = (lo, hi);
        if capped_at(a) {
            b = a;
        }
        while b - a > 1 {
            let m = (a + b) / 2;
            if capped_at(m) { b = m } else { a = m }
        }
        Some(b)
    } else {
        None
    };
    let output_cap = cap_from.map_or(0, |from| hi - from);
    let first = cap_from.filter(|_| output_cap > 0).or((fuel_out > 0).then_some(dry_from));
    SmelterStall { fuel_out, output_cap, first }
}

/// Craft queue busy and idle time over the task windows, with crafts in queue order.
pub fn craft_queue_usage(crafts: &[CraftEnqueue], windows: &[TaskWindow]) -> CraftQueueUsage {
    let mut busy: Vec<(i64, i64)> = Vec::new();
    let mut queue_end = 0i64;
    for w in windows {
        let task_crafts: Vec<&CraftEnqueue> = crafts.iter().filter(|c| c.task_index == w.index).collect();
        for (k, c) in task_crafts.iter().enumerate() {
            let start = queue_end.max(c.tick);
            let end = if k + 1 == task_crafts.len() { w.craft_end.max(start) } else { start + c.base_ticks };
            busy.push((start, end));
            queue_end = end;
        }
    }
    let overlap = |a: i64, b: i64| busy.iter().map(|&(s, e)| (e.min(b) - s.max(a)).max(0)).sum::<i64>();
    let mut usage = CraftQueueUsage { crafts: crafts.len(), ..Default::default() };
    let mut idle_tasks = Vec::new();
    for w in windows {
        let len = (w.end - w.start).max(0);
        let busy_ticks = overlap(w.start, w.end);
        let idle = len - busy_ticks;
        let with_plates = if w.holds_plates { idle } else { 0 };
        usage.run_ticks += len;
        usage.busy_ticks += busy_ticks;
        usage.idle_ticks += idle;
        usage.idle_with_plates_ticks += with_plates;
        if with_plates > 0 {
            idle_tasks.push(TaskIdle {
                task_index: w.index,
                task: w.name.clone(),
                idle_ticks: idle,
                idle_with_plates_ticks: with_plates,
            });
        }
    }
    idle_tasks.sort_by_key(|t| -t.idle_with_plates_ticks);
    idle_tasks.truncate(TOP_IDLE_TASKS);
    usage.top_idle_tasks = idle_tasks;
    usage
}

/// `items[start..end]`, with both bounds clamped to the slice.
fn slice<T>(items: &[T], start: usize, end: usize) -> &[T] {
    let end = end.min(items.len());
    &items[start.min(end)..end]
}

fn divergence(steps: &[StepTiming], spans: &[TaskSpan], run: &RunResult, first_missing: Option<usize>) -> Option<Divergence> {
    let mut issues: Vec<&Value> = run.errors.iter().chain(&run.warnings).collect();
    let step_index = |e: &Value| e.get("step_index").and_then(Value::as_i64).unwrap_or(-1);
    issues.sort_by_key(|e| (event_tick(e).unwrap_or(0), step_index(e)));
    let (idx, reason, message, real_tick) = if let Some(issue) = issues.first() {
        let message = issue.get("message").and_then(|m| match m {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            other => Some(other.to_string()),
        });
        (step_index(issue), event_name(issue).to_string(), message, event_tick(issue))
    } else if run.reason.as_deref() == Some("stall")
        || (first_missing.is_some() && !matches!(run.reason.as_deref(), Some("goal" | "done")))
    {
        let idx = first_missing?;
        (idx as i64, run.reason.clone().unwrap_or_else(|| "incomplete".into()), None, run.final_tick)
    } else {
        return None;
    };
    let idx = usize::try_from(idx).ok().filter(|&i| i < steps.len())?;
    let s = &steps[idx];
    let task = spans.iter().find(|t| t.first_step <= idx && idx < t.end_step);
    let drift_before = steps[..idx].iter().rev().find_map(StepTiming::drift);
    Some(Divergence {
        reason,
        step_index: idx,
        task_index: s.task_index,
        task: task.map_or_else(|| "?".to_string(), |t| t.name.clone()),
        kind: s.kind,
        comment: s.comment.clone(),
        message,
        sim_tick: s.sim_done,
        real_tick,
        drift_before,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------------------------

/// `m:ss.s` game clock (60 ticks per second).
pub fn clock(ticks: Option<i64>) -> String {
    let Some(ticks) = ticks else { return "-".into() };
    let sign = if ticks < 0 { "-" } else { "" };
    let t = ticks.abs();
    format!("{sign}{}:{:04.1}", t / 3600, (t % 3600) as f64 / 60.0)
}

/// Seconds with one decimal, optionally signed.
pub fn sec(ticks: Option<i64>, signed: bool) -> String {
    match ticks {
        None => "-".into(),
        Some(t) if signed => format!("{:+.1}s", t as f64 / 60.0),
        Some(t) => format!("{:.1}s", t as f64 / 60.0),
    }
}

fn opt(v: Option<i64>) -> String {
    v.map_or_else(|| "None".into(), |v| v.to_string())
}

fn truncate(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

pub fn format_report(r: &TraceReport) -> String {
    let mut out = vec![
        format!(
            "Run: reason={}  real={} ({}t)  sim={} ({}t)  drift={}  warnings={} errors={}",
            r.reason.as_deref().unwrap_or("None"),
            clock(r.real_final_tick),
            opt(r.real_final_tick),
            clock(Some(r.sim_final_tick)),
            r.sim_final_tick,
            sec(r.real_final_tick.map(|t| t - r.sim_final_tick), true),
            r.warnings.len(),
            r.errors.len()
        ),
        String::new(),
    ];

    out.push("Tasks                                         steps      sim     real    drift   real end".into());
    for t in &r.tasks {
        let drift = t.real_ticks.map(|real| real - t.sim_ticks);
        let mark = if t.complete { "" } else { "  *" };
        out.push(format!(
            "  {:>2} {:<40} {:>5} {:>8} {:>8} {:>8} {:>10}{mark}",
            t.index,
            truncate(&t.name, 40),
            t.end_step as i64 - t.first_step as i64,
            sec(Some(t.sim_ticks), false),
            sec(t.real_ticks, false),
            sec(drift, true),
            clock(t.real_end)
        ));
    }
    if r.tasks.iter().any(|t| !t.complete) {
        out.push("  * task did not fully complete in the run".into());
    }
    out.push(String::new());

    let total: i64 = r.categories.values().map(|(_, real)| real).sum();
    let total_real = if total == 0 { 1 } else { total };
    out.push("Time by category                    sim     real   share".into());
    let mut cats: Vec<(&String, &(i64, i64))> = r.categories.iter().collect();
    cats.sort_by_key(|(_, (_, real))| -real);
    for (name, (sim, real)) in cats {
        let share = format!("{:.1}%", *real as f64 / total_real as f64 * 100.0);
        out.push(format!("  {name:<28} {:>8} {:>8} {share:>6}", sec(Some(*sim), false), sec(Some(*real), false)));
    }
    out.push(String::new());

    out.push("Drift by step kind (real - sim)  count     total      mean   max|step|".into());
    for d in &r.drift_by_kind {
        out.push(format!(
            "  {:<28} {:>7} {:>8}t {:>8.1}t {:>8}t",
            kind_name(d.kind),
            d.count,
            d.total,
            d.mean,
            d.max_abs
        ));
    }
    out.push(String::new());

    out.push(format!("Top {} single-step drifts", r.top_drifts.len()));
    for s in &r.top_drifts {
        out.push(format!(
            "  step {:>4} task {:>2} {:<6} {:>+6}t (sim {}t, real {}t) at {}  {}",
            s.index,
            s.task_index,
            kind_name(s.kind),
            s.step_drift().unwrap_or(0),
            s.sim_dur,
            opt(s.real_dur),
            clock(s.real_done),
            s.comment.as_deref().unwrap_or("")
        ));
    }
    out.push(String::new());

    if !r.research.is_empty() {
        out.push("Research          sim        real      drift".into());
        for (name, sim, real) in &r.research {
            let drift = sim.zip(*real).map(|(s, r)| r - s);
            out.push(format!("  {name:<16} {:>8} {:>10} {:>10}", clock(*sim), clock(*real), sec(drift, true)));
        }
        out.push(String::new());
    }

    if !r.research_gates.is_empty() {
        out.push("Research gates                    real_tick    sim_done   slack (ticks)".into());
        for gate in &r.research_gates {
            out.push(format!("  {:<30} {:>9} {:>11} {:>15}", gate.name, opt(gate.real_tick), opt(gate.sim_done), opt(gate.slack)));
        }
        out.push(String::new());
    }

    format_headroom(&r.headroom, &mut out);

    if let Some(d) = &r.divergence {
        out.push(format!(
            "Divergence ({}) at step {} [{}] in task {} {}",
            d.reason,
            d.step_index,
            kind_name(d.kind),
            d.task_index,
            d.task
        ));
        out.push(format!("  comment: {}", d.comment.as_deref().filter(|c| !c.is_empty()).unwrap_or("-")));
        if let Some(m) = d.message.as_deref().filter(|m| !m.is_empty()) {
            out.push(format!("  message: {m}"));
        }
        out.push(format!(
            "  sim tick {}, real tick {}, drift before it {}",
            d.sim_tick,
            opt(d.real_tick),
            sec(d.drift_before, true)
        ));
    }
    out.join("\n")
}

fn pct(fraction: f64) -> String {
    format!("{:.1}%", fraction * 100.0)
}

fn format_headroom(h: &Headroom, out: &mut Vec<String>) {
    let w = &h.waits;
    if !w.reasons.is_empty() {
        out.push(format!(
            "Waits: sim {} ({} of run), real {} ({} of run)",
            sec(Some(w.sim_ticks), false),
            pct(w.sim_fraction),
            sec(Some(w.real_ticks), false),
            pct(w.real_fraction)
        ));
        out.push("  Wait reason             count      sim     real   share".into());
        for reason in &w.reasons {
            let share = if w.sim_ticks > 0 { reason.sim_ticks as f64 / w.sim_ticks as f64 } else { 0.0 };
            out.push(format!(
                "  {:<22} {:>6} {:>8} {:>8} {:>7}",
                reason.reason,
                reason.count,
                sec(Some(reason.sim_ticks), false),
                sec(Some(reason.real_ticks), false),
                pct(share)
            ));
        }
        out.push(String::new());
    }
    if let Some(q) = &h.craft_queue {
        let of_run = |t: i64| pct(if q.run_ticks > 0 { t as f64 / q.run_ticks as f64 } else { 0.0 });
        out.push(format!(
            "Craft queue (sim, {} crafts): busy {} ({}), idle {} ({}), idle while holding plates {} ({})",
            q.crafts,
            sec(Some(q.busy_ticks), false),
            of_run(q.busy_ticks),
            sec(Some(q.idle_ticks), false),
            of_run(q.idle_ticks),
            sec(Some(q.idle_with_plates_ticks), false),
            of_run(q.idle_with_plates_ticks)
        ));
        for t in &q.top_idle_tasks {
            out.push(format!("  {:>2} {:<40} idle with plates {:>8}", t.task_index, truncate(&t.task, 40), sec(Some(t.idle_with_plates_ticks), false)));
        }
        out.push(String::new());
    }
    if !h.producer_stalls.is_empty() {
        out.push("Producer stalls (sim, lower bounds)  fuel-out  output-cap   first".into());
        for s in &h.producer_stalls {
            out.push(format!(
                "  {:<32} {:>9} {:>11} {:>8}",
                s.producer,
                sec(Some(s.fuel_out_ticks), false),
                sec(Some(s.output_cap_ticks), false),
                clock(s.first_stall_tick)
            ));
        }
        out.push(String::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DrillFurnaceSlot;
    use serde_json::json;

    use StepKind::*;

    /// rows: (kind, comment, task, sim_done, sim_walk)
    const ROWS: [(StepKind, &str, usize, i64, i64); 6] = [
        (Walk, "Walk to huge rock", 0, 0, 0),
        (Mine, "Mine huge rock", 0, 475, 100), // 100 ticks arriving, 375 mining
        (Craft, "Craft drills", 1, 476, 0),
        (Wait, "Wait for iron-plate production", 1, 1476, 0),
        (Put, "Fuel drill", 1, 1477, 0),
        (Wait, "Wait for 50 steel plates to smelt", 2, 3477, 0),
    ];

    fn preds() -> Vec<PredictedStep> {
        ROWS.iter()
            .enumerate()
            .map(|(i, &(kind, comment, task_index, sim_done, sim_walk))| PredictedStep {
                index: i,
                kind,
                comment: Some(comment.into()),
                task_index,
                sim_done,
                sim_walk,
            })
            .collect()
    }

    fn spans() -> Vec<TaskSpan> {
        let span = |index, name: &str, first_step, end_step| TaskSpan { index, name: name.into(), first_step, end_step };
        vec![
            span(0, "MineHugeRock(idx=0)", 0, 2),
            span(1, "PlaceIronSmelters(count=1)", 2, 5),
            span(2, "SmeltSteelAndFinish()", 5, 6),
        ]
    }

    fn trace(step_ticks: &[(usize, i64)], complete: Option<(&str, i64)>, extra: Vec<Value>) -> RunResult {
        let mut events = vec![json!({"event": "start", "tick": 0})];
        events.extend(step_ticks.iter().map(|(i, t)| json!({"event": "step", "step_index": i, "tick": t})));
        events.extend(extra);
        if let Some((reason, tick)) = complete {
            events.push(json!({"event": "complete", "reason": reason, "tick": tick, "position": {}, "inventory": {}}));
        }
        events.sort_by_key(|e| e["tick"].as_i64().unwrap());
        parse_trace(events)
    }

    fn perfect() -> Vec<(usize, i64)> {
        preds().iter().map(|p| (p.index, p.sim_done)).collect()
    }

    fn real_sum(r: &TraceReport) -> i64 {
        r.categories.values().map(|(_, real)| real).sum()
    }

    #[test]
    fn parse_trace_summarises_events() {
        let text = "{\"event\":\"start\",\"tick\":0}\n\n{\"event\":\"step\",\"step_index\":0,\"tick\":3}\n\
            {\"event\":\"warning\",\"step_index\":0,\"tick\":4,\"message\":\"x\"}\n\
            {\"event\":\"complete\",\"reason\":\"done\",\"tick\":9,\"position\":{\"x\":1,\"y\":2},\"inventory\":{\"wood\":3}}\n";
        let run = parse_trace(parse_trace_lines(text).unwrap());
        assert!(run.completed);
        assert_eq!(run.reason.as_deref(), Some("done"));
        assert_eq!(run.final_tick, Some(9));
        assert_eq!(run.steps_executed, 1);
        assert_eq!(run.warnings.len(), 1);
        assert!(run.errors.is_empty());
        assert_eq!(run.final_position, Some(json!({"x": 1, "y": 2})));
        assert_eq!(run.final_inventory.get("wood"), Some(&3));
        assert_eq!(run.events.len(), 4);
    }

    #[test]
    fn parse_trace_incomplete_and_empty_inventory() {
        let run = parse_trace(vec![json!({"event": "start", "tick": 0}), json!({"event": "step", "step_index": 0, "tick": 7})]);
        assert!(!run.completed);
        assert_eq!(run.reason, None);
        assert_eq!(run.final_tick, Some(7));
        let run = parse_trace(vec![json!({"event": "complete", "reason": "goal", "tick": 1, "position": {}, "inventory": []})]);
        assert!(run.final_inventory.is_empty());
        assert_eq!(parse_trace(vec![]).final_tick, None);
        assert!(parse_trace_lines("{bad").is_err());
    }

    #[test]
    fn perfect_trace_has_zero_drift() {
        let report = analyze(&preds(), &spans(), &trace(&perfect(), Some(("done", 3477)), vec![]), None);
        assert!(report.steps.iter().all(|s| s.drift() == Some(0) && s.step_drift() == Some(0)));
        assert!(report.drift_by_kind.iter().all(|d| d.total == 0));
        assert!(report.divergence.is_none());
        assert_eq!(report.tasks.iter().map(|t| t.real_ticks).collect::<Vec<_>>(), [Some(475), Some(1002), Some(2000)]);
        assert_eq!(real_sum(&report), 3477);
        assert_eq!(report.categories["walking"], (100, 100));
        assert_eq!(report.categories["mining rocks"], (375, 375));
        assert_eq!(report.categories["wait: iron"], (1000, 1000));
        assert_eq!(report.real_final_tick, Some(3477));
        assert_eq!(report.sim_final_tick, 3477);
    }

    #[test]
    fn drift_by_kind_top_drifts_and_walk_overrun() {
        // mine arrival +100, wait +300, put +100
        let real = [(0, 0), (1, 575), (2, 576), (3, 1876), (4, 1977), (5, 3977)];
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("done", 3977)), vec![]), None);
        let totals: BTreeMap<String, i64> = report.drift_by_kind.iter().map(|d| (kind_name(d.kind), d.total)).collect();
        let expected: BTreeMap<String, i64> =
            [("mine", 100), ("wait", 300), ("put", 100), ("craft", 0), ("walk", 0)].map(|(k, v)| (k.into(), v)).into();
        assert_eq!(totals, expected);
        assert_eq!(report.drift_by_kind[0].kind, Wait);
        assert_eq!(report.top_drifts[0].index, 3);
        assert_eq!(report.top_drifts[0].step_drift(), Some(300));
        // Mine overrun goes to mining (sim walk part fixed); put overrun is assumed walking.
        assert_eq!(report.categories["mining rocks"].1, 475);
        assert_eq!(report.categories["walking"].1, 100 + 100);
        assert_eq!(real_sum(&report), 3977);
        assert_eq!(report.tasks[1].real_ticks.unwrap() - report.tasks[1].sim_ticks, 400);
        let wait = report.drift_by_kind.iter().find(|d| d.kind == Wait).unwrap();
        assert_eq!((wait.count, wait.max_abs, wait.mean), (2, 300, 150.0));
    }

    #[test]
    fn goal_mid_step_counts_partial_tail() {
        let real: Vec<(usize, i64)> = perfect().into_iter().take(5).collect();
        let research = json!({"event": "research", "name": "steel-axe", "tick": 3000});
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("goal", 3000)), vec![research]), None);
        let last = report.steps.last().unwrap();
        assert!(last.partial);
        assert_eq!(last.real_dur, Some(3000 - 1477));
        assert!(report.divergence.is_none());
        assert!(!report.tasks[2].complete);
        assert_eq!(report.categories["steel smelting"].1, 3000 - 1477);
        assert_eq!(report.research, vec![("steel-axe".to_string(), None, Some(3000))]);
        assert!(!report.drift_by_kind.iter().any(|k| k.kind == Mine && k.total != 0));
    }

    #[test]
    fn stall_pinpoints_task_and_step() {
        let real = [(0, 0), (1, 475), (2, 476)];
        let warning = json!({"event": "warning", "step_index": 3, "tick": 500, "message": "not enough ingredients"});
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("stall", 1700)), vec![warning]), None);
        let d = report.divergence.as_ref().unwrap();
        assert_eq!((d.reason.as_str(), d.step_index, d.task_index, d.kind), ("warning", 3, 1, Wait));
        assert_eq!(d.task, "PlaceIronSmelters(count=1)");
        assert_eq!(d.drift_before, Some(0));
        assert_eq!(d.message.as_deref(), Some("not enough ingredients"));
        assert_eq!(report.categories["stalled"].1, 1700 - 476);
        assert_eq!(report.steps[3].category, "stalled");
        assert_eq!(report.tasks[2].real_ticks, None);
        let text = format_report(&report);
        for header in ["Tasks", "Time by category", "Drift by step kind", "single-step drifts", "Divergence (warning)"] {
            assert!(text.contains(header), "missing {header} in\n{text}");
        }
        assert!(text.contains("  message: not enough ingredients"));
        assert!(text.contains("  * task did not fully complete in the run"));
    }

    #[test]
    fn stall_without_warning_uses_first_missing_step() {
        let report = analyze(&preds(), &spans(), &trace(&[(0, 0), (1, 475)], Some(("stall", 2000)), vec![]), None);
        let d = report.divergence.unwrap();
        assert_eq!((d.reason.as_str(), d.step_index), ("stall", 2));
        assert_eq!(d.real_tick, Some(2000));
    }

    #[test]
    fn unfinished_run_reports_incomplete() {
        // No complete event: the run was cut off by the tick cap.
        let report = analyze(&preds(), &spans(), &trace(&[(0, 0), (1, 480)], None, vec![]), None);
        let d = report.divergence.as_ref().unwrap();
        assert_eq!((d.reason.as_str(), d.step_index), ("incomplete", 2));
        assert_eq!(report.real_final_tick, Some(480));
        assert_eq!(d.drift_before, Some(5));
        // The first missing step starts at the last step event's tick, so it is partial with zero real duration.
        assert!(report.steps[2].partial);
        assert_eq!(report.steps[3].real_dur, None);
    }

    #[test]
    fn research_merges_sim_and_real() {
        let sim: BTreeMap<String, i64> = [("automation".to_string(), 900), ("steel-axe".to_string(), 3000)].into();
        let ev = json!({"event": "research", "name": "steel-axe", "tick": 3100});
        let report = analyze(&preds(), &spans(), &trace(&perfect(), Some(("done", 3477)), vec![ev]), Some(&sim));
        assert_eq!(
            report.research,
            vec![("automation".to_string(), Some(900), None), ("steel-axe".to_string(), Some(3000), Some(3100))]
        );
        let text = format_report(&report);
        assert!(text.contains("Research"));
        assert!(text.contains("+1.7s"), "{text}");
    }

    #[test]
    fn research_gate_slack_uses_raw_completion_in_ticks() {
        let gate = ResearchGate::new("engine", Some(3000), Some(3010));
        assert_eq!(gate.slack, Some(RESEARCH_GATE_MARGIN - 10));
        assert_eq!(ResearchGate::new("railway", Some(9000), None).slack, None);
        let mut r = analyze(&[], &[], &trace(&[], None, vec![]), None);
        r.research_gates.push(gate);
        assert!(format_report(&r).contains("Research gates"));
        assert_eq!(r.to_json()["research_gates"][0]["slack"], RESEARCH_GATE_MARGIN - 10);
    }

    #[test]
    fn categories() {
        assert_eq!(step_category(Mine, Some("Chop tree for 4 wood")), "mining trees");
        assert_eq!(step_category(Mine, Some("Hand-mine 8 iron ore")), "mining ore");
        assert_eq!(step_category(Wait, Some("Wait for coal loop")), "wait: coal");
        assert_eq!(step_category(Wait, Some("Wait for stone drills")), "wait: stone");
        assert_eq!(step_category(Wait, Some("Wait for steel-processing research to finish")), "lab research");
        assert_eq!(step_category(Wait, Some("Wait for copper-plate")), "wait: copper");
        assert_eq!(step_category(Wait, Some("Wait for assembler output")), "wait: assembler");
        assert_eq!(step_category(Wait, Some("Wait for service")), "wait: service");
        assert_eq!(step_category(Wait, Some("Wait for power coal")), "wait: power");
        assert_eq!(step_category(Wait, Some("Wait for queued iron-plate")), "wait: queued intermediate");
        assert_eq!(step_category(Wait, None), "hand-crafting");
        assert_eq!(step_category(Take, Some("Take iron")), "build & logistics");
        assert_eq!(step_category(Walk, None), "walking");
        assert_eq!(step_category(Craft, None), "hand-crafting");
    }

    #[test]
    fn clock_and_sec_formatting() {
        assert_eq!(clock(None), "-");
        assert_eq!(clock(Some(0)), "0:00.0");
        assert_eq!(clock(Some(3477)), "0:58.0");
        assert_eq!(clock(Some(3600 * 12 + 90)), "12:01.5");
        assert_eq!(clock(Some(-90)), "-0:01.5");
        assert_eq!(sec(Some(90), false), "1.5s");
        assert_eq!(sec(Some(-90), true), "-1.5s");
        assert_eq!(sec(Some(0), true), "+0.0s");
        assert_eq!(sec(None, true), "-");
    }

    #[test]
    fn format_report_rows() {
        let real = [(0, 0), (1, 575), (2, 576), (3, 1876), (4, 1977), (5, 3977)];
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("done", 3977)), vec![]), None);
        let text = format_report(&report);
        let first = text.lines().next().unwrap();
        assert_eq!(first, "Run: reason=done  real=1:06.3 (3977t)  sim=0:58.0 (3477t)  drift=+8.3s  warnings=0 errors=0");
        assert!(text.contains(&format!("   0 {:<40}     2     7.9s     9.6s    +1.7s     0:09.6", "MineHugeRock(idx=0)")), "{text}");
        assert!(text.contains("  wait                               2      300t    150.0t      300t"), "{text}");
        assert!(text.contains("  step    3 task  1 wait     +300t (sim 1000t, real 1300t) at 0:31.3  Wait for iron-plate production"), "{text}");
        assert!(text.contains("Top 6 single-step drifts"));
        assert!(!text.contains("Divergence"));
        // shares are percentages of total real time
        assert!(text.lines().any(|l| l.starts_with("  walking") && l.ends_with("  5.0%")), "{text}");
    }

    #[test]
    fn to_json_uses_top_drift_indices() {
        let real = [(0, 0), (1, 575), (2, 576), (3, 1876), (4, 1977), (5, 3977)];
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("done", 3977)), vec![]), None);
        let v = report.to_json();
        assert_eq!(v["top_drifts"][0], json!(3));
        assert_eq!(v["categories"]["walking"], json!([100, 200]));
        assert_eq!(v["steps"][1]["kind"], json!("mine"));
        assert_eq!(v["divergence"], Value::Null);
    }

    #[test]
    fn empty_predictions() {
        let report = analyze(&[], &[], &trace(&[], Some(("done", 10)), vec![]), None);
        assert_eq!(report.sim_final_tick, 0);
        assert!(report.categories.is_empty() && report.steps.is_empty());
        let _ = format_report(&report);
    }

    #[test]
    fn wait_reasons() {
        assert_eq!(wait_reason(None), "craft queue");
        assert_eq!(wait_reason(Some("")), "craft queue");
        assert_eq!(wait_reason(Some("Wait for queued iron-plate before crafting iron-gear-wheel")), "craft queue");
        assert_eq!(wait_reason(Some("Wait for coal loop")), "coal loop");
        assert_eq!(wait_reason(Some("Wait for iron-plate production")), "iron plates");
        assert_eq!(wait_reason(Some("Wait for copper-plate production")), "copper plates");
        assert_eq!(wait_reason(Some("Wait for stone drills")), "stone drills");
        assert_eq!(wait_reason(Some("Wait for research unlock")), "research/unlock");
        assert_eq!(wait_reason(Some("Unlock")), "research/unlock");
        assert_eq!(wait_reason(Some("Wait for automation research to finish")), "research/unlock");
        assert_eq!(wait_reason(Some("Wait for 50 steel plates to smelt (triggers steel-axe!)")), "steel smelting");
        assert_eq!(wait_reason(Some("Wait for assemblers to finish 50 red science")), "assemblers");
        assert_eq!(wait_reason(Some("Wait for service")), "other");
    }

    #[test]
    fn wait_breakdown_by_reason() {
        let report = analyze(&preds(), &spans(), &trace(&perfect(), Some(("done", 3477)), vec![]), None);
        let w = &report.headroom.waits;
        assert_eq!((w.sim_ticks, w.real_ticks), (3000, 3000));
        assert!((w.sim_fraction - 3000.0 / 3477.0).abs() < 1e-9);
        assert!((w.real_fraction - 3000.0 / 3477.0).abs() < 1e-9);
        let reasons: Vec<(&str, usize, i64, i64)> =
            w.reasons.iter().map(|r| (r.reason.as_str(), r.count, r.sim_ticks, r.real_ticks)).collect();
        assert_eq!(reasons, [("steel smelting", 1, 2000, 2000), ("iron plates", 1, 1000, 1000)]);
        assert!(report.headroom.craft_queue.is_none() && report.headroom.producer_stalls.is_empty());

        // Overruns land on the real side; a stalled wait's time is not counted.
        let real = [(0, 0), (1, 575), (2, 576), (3, 1876), (4, 1977), (5, 3977)];
        let report = analyze(&preds(), &spans(), &trace(&real, Some(("done", 3977)), vec![]), None);
        assert_eq!(report.headroom.waits.real_ticks, 1300 + 2000);
        let stalled = analyze(&preds(), &spans(), &trace(&real[..3], Some(("stall", 1700)), vec![]), None);
        assert_eq!(stalled.headroom.waits.real_ticks, 0);
        assert_eq!(stalled.headroom.waits.sim_ticks, 3000);

        let text = format_report(&report);
        assert!(text.contains("Waits: sim 50.0s (86.3% of run), real 55.0s (83.0% of run)"), "{text}");
        assert!(text.contains("  iron plates                 1    16.7s    21.7s   33.3%"), "{text}");
        let v = report.to_json();
        assert_eq!(v["headroom"]["waits"]["reasons"][0]["reason"], json!("steel smelting"));
        assert_eq!(v["headroom"]["craft_queue"], Value::Null);
    }

    fn window(index: usize, start: i64, end: i64, craft_end: i64, holds_plates: bool) -> TaskWindow {
        TaskWindow { index, name: format!("Task{index}"), start, end, craft_end, holds_plates }
    }

    #[test]
    fn craft_queue_busy_idle_and_holding_plates() {
        let crafts = [
            CraftEnqueue { task_index: 0, tick: 10, base_ticks: 100 },
            CraftEnqueue { task_index: 0, tick: 20, base_ticks: 100 }, // last in task: ends at the exact queue end
            CraftEnqueue { task_index: 1, tick: 1200, base_ticks: 50 },
        ];
        let windows =
            [window(0, 0, 1000, 300, false), window(1, 1000, 2000, 1500, true), window(2, 2000, 2500, 1500, true)];
        let q = craft_queue_usage(&crafts, &windows);
        assert_eq!((q.crafts, q.run_ticks, q.busy_ticks, q.idle_ticks), (3, 2500, 290 + 300, 710 + 700 + 500));
        assert_eq!(q.idle_with_plates_ticks, 700 + 500);
        let top: Vec<(usize, i64, i64)> =
            q.top_idle_tasks.iter().map(|t| (t.task_index, t.idle_ticks, t.idle_with_plates_ticks)).collect();
        assert_eq!(top, [(1, 700, 700), (2, 500, 500)]);

        // A queue running past its task keeps the next task busy.
        let crafts = [CraftEnqueue { task_index: 0, tick: 900, base_ticks: 10 }];
        let q = craft_queue_usage(&crafts, &[window(0, 0, 1000, 1400, true), window(1, 1000, 2000, 1400, true)]);
        assert_eq!((q.busy_ticks, q.idle_ticks, q.idle_with_plates_ticks), (500, 1500, 1500));
        assert_eq!(craft_queue_usage(&[], &[]), CraftQueueUsage::default());
    }

    fn smelter(fuel_until: i64) -> Smelter {
        let at = Point::new(0.0, 0.0);
        let slot = DrillFurnaceSlot { drill: at, furnace: at, direction: Default::default(), stand: at, distance: 0.0 };
        Smelter::new(slot, "iron-plate", 0, fuel_until)
    }

    #[test]
    fn smelter_fuel_out_and_output_cap() {
        use crate::sim::SMELT_TICKS_DRILL;
        let full = OUTPUT_CAP * SMELT_TICKS_DRILL; // drill-fed output fills at this tick
        let stall = |fuel_until, t0, t1| smelter_stall(&smelter(fuel_until), t0, t1);
        assert_eq!(stall(1_000_000, 0, full - 1), SmelterStall::default());
        assert_eq!(stall(1_000_000, 0, full + 100), SmelterStall { fuel_out: 0, output_cap: 100, first: Some(full) });
        assert_eq!(stall(1_000_000, full + 50, full + 80), SmelterStall { fuel_out: 0, output_cap: 30, first: Some(full + 50) });
        assert_eq!(stall(1000, 0, 2000), SmelterStall { fuel_out: 1000, output_cap: 0, first: Some(1000) });
        assert_eq!(stall(1000, 3000, 4000), SmelterStall { fuel_out: 1000, output_cap: 0, first: Some(3000) });
        // Fills, then runs dry: the two never overlap.
        assert_eq!(
            stall(full + 500, 0, full + 2000),
            SmelterStall { fuel_out: 1500, output_cap: 500, first: Some(full) }
        );
        // Plates taken at the last interaction push the cap out.
        let mut s = smelter(1_000_000);
        s.take_plates(full + 10, 90);
        assert_eq!(smelter_stall(&s, 0, full + 20).output_cap, 0);
        assert_eq!(coal_cap_tick(100, 2), 100 + 300 + 300 * 48);
    }

    #[test]
    fn format_headroom_sections() {
        let mut r = analyze(&[], &[], &trace(&[], None, vec![]), None);
        assert!(!format_report(&r).contains("Craft queue"));
        r.headroom.craft_queue = Some(craft_queue_usage(
            &[CraftEnqueue { task_index: 0, tick: 0, base_ticks: 60 }],
            &[window(0, 0, 600, 300, true)],
        ));
        r.headroom.producer_stalls.push(ProducerStall {
            producer: "iron smelter #0".into(),
            fuel_out_ticks: 120,
            output_cap_ticks: 60,
            first_stall_tick: Some(3600),
        });
        let text = format_report(&r);
        assert!(
            text.contains("Craft queue (sim, 1 crafts): busy 5.0s (50.0%), idle 5.0s (50.0%), idle while holding plates 5.0s (50.0%)"),
            "{text}"
        );
        assert!(text.contains("   0 Task0"), "{text}");
        assert!(text.contains("Producer stalls"), "{text}");
        assert!(text.contains("  iron smelter #0                       2.0s        1.0s   1:00.0"), "{text}");
        let v = r.to_json();
        assert_eq!(v["headroom"]["craft_queue"]["idle_with_plates_ticks"], json!(300));
        assert_eq!(v["headroom"]["producer_stalls"][0]["output_cap_ticks"], json!(60));
    }

    /// Replays a searched schedule on a corpus seed and checks it against golden values.
    #[test]
    fn replay_predictions_on_corpus_seed() {
        let seed = 346705522;
        let path = crate::bench::corpus_dir().join(format!("seed-{seed}.json"));
        let (Ok(p), true) = (Prototypes::shared(), path.exists()) else { return };
        let seed_map = crate::bench::cached_seed_map(seed, None).unwrap();
        let result = crate::goals::steel_axe::optimize_steel_axe_schedule(&seed_map, p, 4, false).unwrap();
        let plan = crate::goals::steel_axe::replay_schedule(&result, p, None).unwrap();
        let (preds, spans, research) = replay_predictions(&result, p).unwrap();

        assert_eq!(preds.len(), plan.steps.len());
        for (i, (pred, step)) in preds.iter().zip(&plan.steps).enumerate() {
            assert_eq!((pred.index, pred.kind, &pred.comment), (i, step.kind, &step.comment));
            assert!(pred.sim_walk >= 0);
        }
        assert!(preds.windows(2).all(|w| w[0].sim_done <= w[1].sim_done), "sim_done is non-decreasing");
        assert_eq!(spans.len(), result.tasks.len());
        let mut next = 0;
        for (i, span) in spans.iter().enumerate() {
            assert_eq!((span.index, span.first_step), (i, next));
            assert_eq!(span.name, result.tasks[i].to_string());
            assert!(preds[span.first_step..span.end_step].iter().all(|p| p.task_index == i));
            next = span.end_step;
        }
        assert_eq!(next, preds.len());
        assert_eq!(preds.last().map(|p| p.sim_done), crate::goals::steel_axe::exact_replay_ticks(&result, p));

        assert!(!result.tasks.is_empty());
        let final_tick = preds.last().unwrap().sim_done;
        assert!(final_tick > 0);
        assert!(research.get("steel-processing").is_some_and(|&t| t > 0 && t < final_tick));
        assert!(preds.iter().any(|p| p.kind == Walk && p.sim_walk > 0));

        let report = analyze_run(&result, p, &parse_trace(vec![json!({"event": "start", "tick": 0})])).unwrap();
        assert_eq!(report.sim_final_tick, final_tick);
        assert_eq!(report.tasks.len(), result.tasks.len());
        let q = report.headroom.craft_queue.as_ref().unwrap();
        assert_eq!(q.crafts, preds.iter().filter(|p| p.kind == Craft).count());
        assert_eq!(q.busy_ticks + q.idle_ticks, q.run_ticks);
        assert!(q.busy_ticks > 0 && q.idle_with_plates_ticks <= q.idle_ticks);
        assert!(report.headroom.waits.sim_ticks > 0 && report.headroom.waits.sim_fraction < 1.0);
    }

    /// Replays a Steel Axe% micro schedule (Split 1 + Split 2) on a corpus seed: one span per micro action, predictions
    /// aligned with the exported plan, and a report from an empty trace.
    #[test]
    fn replay_micro_predictions_on_corpus_seed() {
        use crate::goals::steel_axe::{SPEC, SteelAxe};
        use crate::goals::steel_axe_micro::{HybridOptions, replay_schedule_sim, search_config_micro};
        let seed = 346705522;
        let path = crate::bench::corpus_dir().join(format!("seed-{seed}.json"));
        let (Ok(p), true) = (Prototypes::shared(), path.exists()) else { return };
        let seed_map = crate::bench::cached_seed_map(seed, None).unwrap();
        let steel = SteelAxe::new(&seed_map, p);
        let mut opts = HybridOptions::new(5);
        opts.frontier = 2;
        opts.split2.max_completions = 1;
        let (schedules, _) = search_config_micro(&steel, p, &steel.candidates()[0], &opts, None).unwrap();
        let sched = schedules.into_iter().next().expect("a full micro schedule");
        let plan = sched.plan(p, SPEC.goal, None).unwrap();
        let (preds, spans, research) = replay_micro_predictions(&sched, p).unwrap();

        assert_eq!(plan.goal, SPEC.goal);
        assert_eq!(preds.len(), plan.steps.len());
        for (i, (pred, step)) in preds.iter().zip(&plan.steps).enumerate() {
            assert_eq!((pred.index, pred.kind, &pred.comment), (i, step.kind, &step.comment));
            assert!(pred.sim_walk >= 0);
        }
        assert!(preds.windows(2).all(|w| w[0].sim_done <= w[1].sim_done), "sim_done is non-decreasing");
        assert_eq!(spans.len(), sched.micro.len());
        let mut next = 0;
        for (i, span) in spans.iter().enumerate() {
            assert_eq!((span.index, span.first_step), (i, next));
            assert_eq!(span.name, format!("{:?}", sched.micro[i]));
            assert!(preds[span.first_step..span.end_step].iter().all(|p| p.task_index == i));
            next = span.end_step;
        }
        assert_eq!(next, preds.len());
        let last = preds.last().unwrap();
        assert_eq!(last.kind, Pause);
        assert_eq!(last.sim_done, replay_schedule_sim(&sched, p, false).unwrap().tick);
        let final_tick = last.sim_done;
        assert!(research.get("steel-processing").is_some_and(|&t| t > 0 && t < final_tick));
        assert!(preds.iter().any(|p| p.kind == Walk && p.sim_walk > 0));

        let report = analyze_micro_run(&sched, p, &parse_trace(vec![json!({"event": "start", "tick": 0})])).unwrap();
        assert_eq!(report.sim_final_tick, final_tick);
        assert_eq!(report.tasks.len(), sched.micro.len());
        assert!(report.research_gates.iter().any(|g| g.name == "steel-processing"));
        let q = report.headroom.craft_queue.as_ref().unwrap();
        assert_eq!(q.crafts, preds.iter().filter(|p| p.kind == Craft).count());
        assert_eq!(q.busy_ticks + q.idle_ticks, q.run_ticks);
        assert!(report.headroom.waits.sim_ticks > 0);
    }
}
