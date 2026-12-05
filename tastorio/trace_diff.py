"""Sim-vs-trace diagnostics: where a Steel Axe% run spends its time, and where the sim's tick model drifts.

`analyze_run(result, prototypes, run_result)` replays `result.tasks` on a `SimState` that records each step's
predicted completion tick, aligns those against the runner's `step` events (`step_index` -> `tick`), and returns a
`TraceReport` with a per-task time table, a time-by-category breakdown, signed drift (`real - sim`) by step kind,
the biggest single-step drifts, and the point where a stalled or warning run diverged. `format_report` renders it.

Each step's duration is measured from the previous step's completion. For non-walk steps, the part of that duration
the sim spent arriving from an earlier walk is booked as walking; for one-tick steps (build, put, take, craft, ...)
any real overrun is also assumed to be walking or reach time.

CLI: `uv run python -u -m tastorio.trace_diff --seed N --map-gen-settings plans/any-percent-map-gen.json
[--seed-map FILE] [--trace trace.jsonl] [--save-trace FILE] [--json FILE]`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from tastorio.exporter import RunResult, parse_trace
from tastorio.burner import walk_ticks
from tastorio.prototypes import Prototypes
from tastorio.scheduler import ScheduleSearchResult, _Progress, execute_task
from tastorio.sim import SimState
from tastorio.steps import Step

ONE_TICK_KINDS = frozenset({"build", "put", "take", "recipe", "craft", "tech", "pause"})
TOP_DRIFTS = 10


# --- Sim replay with per-step predicted ticks --------------------------------------------------------------------

@dataclass(frozen=True)
class PredictedStep:
    index: int
    kind: str
    comment: str | None
    task_index: int
    sim_done: int  # predicted tick the runner reports the step complete
    sim_walk: int  # ticks of the step's duration the sim spends arriving from an earlier walk


@dataclass(frozen=True)
class TaskSpan:
    index: int
    name: str
    first_step: int
    end_step: int  # exclusive


class _StepLog(list):
    def __init__(self, sim: _TracingSim):
        super().__init__()
        self.sim = sim

    def append(self, step: Step):
        self.sim._on_step(step, len(self))
        super().append(step)


class _TracingSim(SimState):
    """`SimState` that records when each emitted step should complete in the runner."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = _StepLog(self)
        self.task_index = -1
        self.records: list[dict] = []
        self._open: dict | None = None

    def _prev_done(self) -> int:
        return self.records[-1]["done"] if self.records else 0

    def _on_step(self, step: Step, index: int):
        self.close_open()
        prev = self._prev_done()
        rec = {"index": index, "kind": step.kind, "comment": step.comment, "task": self.task_index, "walk": 0}
        if step.kind == "walk":
            # The runner's walk step completes once the previous walk has arrived.
            rec["done"] = max(self.tick, self.walk_end)
            rec["walk"] = max(0, rec["done"] - prev)
        else:
            rec["walk"] = max(0, self.tick - prev)
            if step.kind == "craft":
                rec["done"] = self.tick + 1
            elif step.kind in ("tech", "pause"):
                rec["done"] = self.tick
            else:  # wait, mine, build, put, take, recipe: tick advances, then `sync_crafts` runs
                rec["done"] = None
                self._open = rec
        self.records.append(rec)

    def walk_to(self, target, comment: str = ""):
        # One `walk_to` emits a step per waypoint; each waits for the previous leg to arrive.
        start_pos, first = self.pos, len(self.records)
        super().walk_to(target, comment)
        pts = [start_pos] + [(s.x, s.y) for s in self.steps[first:]]
        for k, rec in enumerate(self.records[first:]):
            if k:
                rec["done"] = self.records[first + k - 1]["done"] + walk_ticks(pts[k - 1], pts[k], self.route_cache.speed)
                rec["walk"] = rec["done"] - self.records[first + k - 1]["done"]

    def close_open(self):
        if self._open is not None:
            self._open["done"] = self.tick
            self._open = None

    def sync_crafts(self):
        self.close_open()
        super().sync_crafts()


def replay_predictions(result: ScheduleSearchResult, prototypes: Prototypes
                       ) -> tuple[list[PredictedStep], list[TaskSpan], dict[str, int]]:
    """Replay `result.tasks` exactly as `replay_schedule` does, returning predicted steps, task spans, and the sim's
    research completion ticks."""
    layout = result.layout
    sim = _TracingSim(layout.sites, prototypes, sites_after=layout.sites_after, route_cache=layout.route_cache,
                      record_steps=True, fast_routing=False)
    prog = _Progress()
    spans = []
    for i, task in enumerate(result.tasks):
        sim.task_index = i
        first = len(sim.steps)
        prog = execute_task(sim, prog, task, layout, result.config)
        sim.close_open()
        spans.append(TaskSpan(i, repr(task), first, len(sim.steps)))
    preds = [PredictedStep(r["index"], r["kind"], r["comment"], r["task"], r["done"], r["walk"]) for r in sim.records]
    return preds, spans, dict(sim.tech_done_tick)


# --- Report ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StepTiming:
    index: int
    kind: str
    comment: str | None
    task_index: int
    category: str
    sim_done: int
    real_done: int | None
    sim_dur: int
    real_dur: int | None
    partial: bool = False  # the run ended (goal or stall) while this step was still running

    @property
    def drift(self) -> int | None:
        """Cumulative drift at this step's completion."""
        return None if self.real_done is None else self.real_done - self.sim_done

    @property
    def step_drift(self) -> int | None:
        """Drift this step added on its own."""
        return None if self.real_dur is None else self.real_dur - self.sim_dur


@dataclass(frozen=True)
class TaskTiming:
    index: int
    name: str
    first_step: int
    end_step: int
    sim_ticks: int
    real_ticks: int | None  # None if no step of the task ran
    complete: bool  # every step of the task completed in the run
    real_end: int | None


@dataclass(frozen=True)
class KindDrift:
    kind: str
    count: int
    total: int
    mean: float
    max_abs: int


@dataclass(frozen=True)
class Divergence:
    reason: str  # "stall", "warning", "error", or "incomplete"
    step_index: int
    task_index: int
    task: str
    kind: str
    comment: str | None
    message: str | None
    sim_tick: int
    real_tick: int | None
    drift_before: int | None  # cumulative drift at the last completed step before it


@dataclass(frozen=True)
class TraceReport:
    reason: str | None
    sim_final_tick: int
    real_final_tick: int | None
    steps: list[StepTiming]
    tasks: list[TaskTiming]
    categories: dict[str, tuple[int, int]]  # category -> (sim ticks, real ticks), over steps that ran
    drift_by_kind: list[KindDrift]
    top_drifts: list[StepTiming]
    divergence: Divergence | None
    research: list[tuple[str, int | None, int | None]]  # (tech, sim tick, real tick)
    warnings: list[dict]
    errors: list[dict]

    def to_json(self) -> dict:
        out = dataclasses.asdict(self)
        out["top_drifts"] = [s.index for s in self.top_drifts]
        return out


def _wait_category(comment: str | None) -> str:
    c = (comment or "").lower()
    if "iron-plate" in c:
        return "wait: iron"
    if "copper-plate" in c:
        return "wait: copper"
    if "coal" in c:
        return "wait: coal"
    if "stone" in c:
        return "wait: stone"
    if "steel" in c and "smelt" in c:
        return "steel smelting"
    if "research" in c:
        return "lab research"
    if "assembler" in c:
        return "assembler red science"
    return "hand-crafting"  # untagged waits come from `wait_for_item` on queued crafts


def step_category(kind: str, comment: str | None) -> str:
    """Category for the time a step spends on its own work (walking before it is booked separately)."""
    c = (comment or "").lower()
    if kind == "walk":
        return "walking"
    if kind == "mine":
        if "rock" in c:
            return "mining rocks"
        if "tree" in c:
            return "mining trees"
        return "mining ore"
    if kind == "wait":
        return _wait_category(comment)
    if kind == "craft":
        return "hand-crafting"
    return "build & logistics"


def analyze(preds: list[PredictedStep], spans: list[TaskSpan], run: RunResult,
            sim_research: dict[str, int] | None = None) -> TraceReport:
    """Align predicted step ticks with the runner trace in `run`."""
    real_at = {e["step_index"]: e["tick"] for e in run.events if e["event"] == "step"}
    start_tick = next((e["tick"] for e in run.events if e["event"] == "start"), 0)
    complete = next((e for e in run.events if e["event"] == "complete"), None)
    first_missing = next((p.index for p in preds if p.index not in real_at), None)

    steps: list[StepTiming] = []
    cats_sim: dict[str, int] = defaultdict(int)
    cats_real: dict[str, int] = defaultdict(int)
    prev_sim, prev_real = 0, start_tick
    for p in preds:
        real_done, partial = real_at.get(p.index), False
        if real_done is None and p.index == first_missing and run.final_tick is not None and prev_real is not None:
            real_done, partial = run.final_tick, True
        category = step_category(p.kind, p.comment)
        sim_dur = p.sim_done - prev_sim
        real_dur = None if real_done is None or prev_real is None else real_done - prev_real
        stalled = partial and run.reason == "stall"
        steps.append(StepTiming(p.index, p.kind, p.comment, p.task_index, "stalled" if stalled else category,
                                p.sim_done, real_done, sim_dur, real_dur, partial))
        # Category accounting: split off the walking portion the sim attributes to this step.
        sim_walk = min(p.sim_walk, max(0, sim_dur)) if p.kind != "walk" else sim_dur
        cats_sim["walking"] += sim_walk
        cats_sim[category] += sim_dur - sim_walk
        if real_dur is not None:
            if stalled:
                cats_real["stalled"] += real_dur
            elif p.kind == "walk":
                cats_real["walking"] += real_dur
            else:
                if p.kind in ONE_TICK_KINDS:
                    own = min(real_dur, max(0, sim_dur - sim_walk))
                    walk = real_dur - own
                else:
                    walk = min(real_dur, sim_walk)
                    own = real_dur - walk
                cats_real["walking"] += walk
                cats_real[category] += own
        prev_sim, prev_real = p.sim_done, real_done

    tasks = []
    for span in spans:
        ts = steps[span.first_step:span.end_step]
        ran = [s for s in ts if s.real_dur is not None]
        tasks.append(TaskTiming(
            span.index, span.name, span.first_step, span.end_step,
            sim_ticks=sum(s.sim_dur for s in ts),
            real_ticks=sum(s.real_dur for s in ran) if ran else None,
            complete=bool(ts) and all(s.real_done is not None and not s.partial for s in ts),
            real_end=ran[-1].real_done if ran else None,
        ))

    by_kind: dict[str, list[int]] = defaultdict(list)
    for s in steps:
        if s.step_drift is not None and not s.partial:
            by_kind[s.kind].append(s.step_drift)
    drift_by_kind = sorted(
        (KindDrift(k, len(v), sum(v), sum(v) / len(v), max(abs(d) for d in v)) for k, v in by_kind.items()),
        key=lambda d: -abs(d.total))
    top = sorted((s for s in steps if s.step_drift is not None and not s.partial),
                 key=lambda s: -abs(s.step_drift))[:TOP_DRIFTS]

    divergence = _divergence(steps, spans, run, first_missing, real_at)
    sim_research = sim_research or {}
    real_research = {e["name"]: e["tick"] for e in run.events if e["event"] == "research"}
    research = [(name, sim_research.get(name), real_research.get(name))
                for name in sorted(set(sim_research) | set(real_research),
                                   key=lambda n: real_research.get(n, sim_research.get(n, 0)))]
    return TraceReport(
        reason=run.reason,
        sim_final_tick=preds[-1].sim_done if preds else 0,
        real_final_tick=complete["tick"] if complete else run.final_tick,
        steps=steps, tasks=tasks,
        categories={k: (cats_sim.get(k, 0), cats_real.get(k, 0)) for k in sorted(set(cats_sim) | set(cats_real))},
        drift_by_kind=drift_by_kind, top_drifts=top, divergence=divergence, research=research,
        warnings=run.warnings, errors=run.errors,
    )


def _divergence(steps: list[StepTiming], spans: list[TaskSpan], run: RunResult, first_missing: int | None,
                real_at: dict[int, int]) -> Divergence | None:
    issues = sorted(run.errors + run.warnings, key=lambda e: (e["tick"], e["step_index"]))
    if issues:
        issue = issues[0]
        idx, reason, message, real_tick = issue["step_index"], issue["event"], issue.get("message"), issue["tick"]
    elif run.reason == "stall" or (first_missing is not None and run.reason not in ("goal", "done")):
        if first_missing is None:
            return None
        idx, reason, message, real_tick = first_missing, run.reason or "incomplete", None, run.final_tick
    else:
        return None
    if not 0 <= idx < len(steps):
        return None
    s = steps[idx]
    task = next((t for t in spans if t.first_step <= idx < t.end_step), None)
    before = next((p.drift for p in reversed(steps[:idx]) if p.drift is not None), None)
    return Divergence(reason, idx, s.task_index, task.name if task else "?", s.kind, s.comment, message,
                      s.sim_done, real_tick, before)


def analyze_run(result: ScheduleSearchResult, prototypes: Prototypes, run_result: RunResult) -> TraceReport:
    preds, spans, research = replay_predictions(result, prototypes)
    return analyze(preds, spans, run_result, research)


# --- Formatting --------------------------------------------------------------------------------------------------

def _clock(ticks: int | None) -> str:
    if ticks is None:
        return "-"
    sign, ticks = ("-" if ticks < 0 else ""), abs(ticks)
    return f"{sign}{ticks // 3600}:{ticks % 3600 / 60:04.1f}"


def _sec(ticks: int | None, signed: bool = False) -> str:
    if ticks is None:
        return "-"
    return f"{ticks / 60:+.1f}s" if signed else f"{ticks / 60:.1f}s"


def format_report(report: TraceReport) -> str:
    r = report
    out = [f"Run: reason={r.reason}  real={_clock(r.real_final_tick)} ({r.real_final_tick}t)  "
           f"sim={_clock(r.sim_final_tick)} ({r.sim_final_tick}t)  "
           f"drift={_sec(None if r.real_final_tick is None else r.real_final_tick - r.sim_final_tick, True)}  "
           f"warnings={len(r.warnings)} errors={len(r.errors)}", ""]

    out.append("Tasks                                         steps      sim     real    drift   real end")
    for t in r.tasks:
        drift = None if t.real_ticks is None else t.real_ticks - t.sim_ticks
        mark = "" if t.complete else "  *"
        out.append(f"  {t.index:>2} {t.name[:40]:<40} {t.end_step - t.first_step:>5} {_sec(t.sim_ticks):>8} "
                   f"{_sec(t.real_ticks):>8} {_sec(drift, True):>8} {_clock(t.real_end):>10}{mark}")
    if any(not t.complete for t in r.tasks):
        out.append("  * task did not fully complete in the run")
    out.append("")

    total_real = sum(real for _, real in r.categories.values()) or 1
    out.append("Time by category                    sim     real   share")
    for name, (sim, real) in sorted(r.categories.items(), key=lambda kv: -kv[1][1]):
        out.append(f"  {name:<28} {_sec(sim):>8} {_sec(real):>8} {real / total_real:>6.1%}")
    out.append("")

    out.append("Drift by step kind (real - sim)  count     total      mean   max|step|")
    for d in r.drift_by_kind:
        out.append(f"  {d.kind:<28} {d.count:>7} {d.total:>8}t {d.mean:>8.1f}t {d.max_abs:>8}t")
    out.append("")

    out.append(f"Top {len(r.top_drifts)} single-step drifts")
    for s in r.top_drifts:
        out.append(f"  step {s.index:>4} task {s.task_index:>2} {s.kind:<6} {s.step_drift:>+6}t "
                   f"(sim {s.sim_dur}t, real {s.real_dur}t) at {_clock(s.real_done)}  {s.comment or ''}")
    out.append("")

    if r.research:
        out.append("Research          sim        real      drift")
        for name, sim, real in r.research:
            drift = None if sim is None or real is None else real - sim
            out.append(f"  {name:<16} {_clock(sim):>8} {_clock(real):>10} {_sec(drift, True):>10}")
        out.append("")

    if (d := r.divergence) is not None:
        out.append(f"Divergence ({d.reason}) at step {d.step_index} [{d.kind}] in task {d.task_index} {d.task}")
        out.append(f"  comment: {d.comment or '-'}")
        if d.message:
            out.append(f"  message: {d.message}")
        out.append(f"  sim tick {d.sim_tick}, real tick {d.real_tick}, drift before it {_sec(d.drift_before, True)}")
    return "\n".join(out)


# --- CLI ---------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.trace_diff", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    parser.add_argument("--seed-map", type=Path, help="reuse an existing seed-map JSON")
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--ticks", type=int, help="headless tick cap (default: steel_axe.VERIFY_TICKS)")
    parser.add_argument("--stall-ticks", type=int, default=1200)
    parser.add_argument("--trace", type=Path, help="analyze this trace.jsonl instead of running headless")
    parser.add_argument("--save-trace", type=Path, help="write the headless run's trace.jsonl here")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)

    from tools import common

    def command():
        from tastorio.exporter import run_plan_headless
        from tastorio.scheduler import optimize_steel_axe_schedule, replay_schedule
        from tastorio.sites import extract_sites
        from tastorio.steel_axe import VERIFY_TICKS, solve_steel_axe_macro
        from tools.headless import inspect_seed

        settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8")) if args.map_gen_settings else None
        prototypes = Prototypes.load()
        print("Loading seed map...", flush=True)
        seed_map = (json.loads(args.seed_map.read_text(encoding="utf-8")) if args.seed_map
                    else inspect_seed(args.seed, radius=128, map_gen_settings=settings))
        macro = solve_steel_axe_macro(extract_sites(seed_map, prototypes), prototypes)
        print(f"Searching schedules (macro {macro})...", flush=True)
        result = optimize_steel_axe_schedule(
            seed_map, prototypes, macro_iron=macro.n_iron_drills, macro_copper=macro.n_copper_drills,
            macro_labs=macro.n_labs, macro_asms=macro.n_assemblers if macro.use_automation else 0,
            macro_steel=macro.n_steel_furnaces, beam_width=args.beam_width, verbose=True)
        if args.trace:
            events = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines() if line.strip()]
            run = parse_trace(events)
        else:
            plan = replay_schedule(result, prototypes, map_gen_settings=settings)
            print(f"Running {len(plan.steps)} steps headless...", flush=True)
            run = run_plan_headless(plan, args.ticks or VERIFY_TICKS, prototypes, stall_ticks=args.stall_ticks)
            if args.save_trace:
                common.write_atomic(args.save_trace, "".join(json.dumps(e) + "\n" for e in run.events))
        report = analyze_run(result, prototypes, run)
        print(format_report(report), flush=True)
        if args.json:
            common.write_atomic(args.json, json.dumps(report.to_json(), indent=1) + "\n")

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
