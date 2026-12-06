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

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::search::{ScheduleDomain, SearchResult};
use crate::sim::{RESEARCH_GATE_MARGIN, SimState};
use crate::sites::walk_ticks;
use crate::types::{Point, Prototypes, RunResult, Step, StepKind};

pub const ONE_TICK_KINDS: [StepKind; 7] =
    [StepKind::Build, StepKind::Put, StepKind::Take, StepKind::Recipe, StepKind::Craft, StepKind::Tech, StepKind::Pause];
pub const TOP_DRIFTS: usize = 10;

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
}

fn replay_with_gates<D: ScheduleDomain>(result: &SearchResult<D>, prototypes: &Prototypes) -> Result<Replay> {
    let layout = &*result.layout;
    let mut sim = SimState::new(D::route_cache(layout), prototypes, true, false);
    D::init_sim(&mut sim, layout, &result.config);
    sim.tracer = Some(Box::default());
    let mut state = D::State::default();
    let mut spans = Vec::with_capacity(result.tasks.len());
    for (i, &task) in result.tasks.iter().enumerate() {
        if let Some(t) = sim.tracer.as_deref_mut() {
            t.task_index = i;
        }
        let first = sim.steps.len();
        state = D::execute_task(&mut sim, &state, task, layout, &result.config)
            .map_err(|e| anyhow!("replay failed at task {i} ({task}): {e}"))?;
        sim.check_task_inventory().with_context(|| format!("inventory after task {i} ({task})"))?;
        let tick = sim.tick;
        if let Some(t) = sim.tracer.as_deref_mut() {
            t.close_open(tick);
        }
        spans.push(TaskSpan { index: i, name: task.to_string(), first_step: first, end_step: sim.steps.len() });
    }
    anyhow::ensure!(D::is_done(&state), "replayed schedule did not finish");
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
    }
    let steps = sim.tracer.take().map(|t| t.into_predictions()).unwrap_or_default();
    Ok(Replay { steps, spans, research, lab_techs })
}

/// Replay `result` on the sim and align it with the runner trace `run`.
pub fn analyze_run<D: ScheduleDomain>(result: &SearchResult<D>, prototypes: &Prototypes, run: &RunResult) -> Result<TraceReport> {
    let replay = replay_with_gates(result, prototypes)?;
    let mut report = analyze(&replay.steps, &replay.spans, run, Some(&replay.research));
    report.research_gates = replay.lab_techs.iter().map(|name| {
        let sim_done = replay.research.get(*name).copied();
        let real_tick = report.research.iter().find(|(n, _, _)| n == *name).and_then(|(_, _, t)| *t);
        ResearchGate::new(name, sim_done, real_tick)
    }).collect();
    Ok(report)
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
    pub warnings: Vec<Value>,
    pub errors: Vec<Value>,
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
        warnings: run.warnings.clone(),
        errors: run.errors.clone(),
    }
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

#[cfg(test)]
mod tests {
    use super::*;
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
    }
}
