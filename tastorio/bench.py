"""Benchmark the Steel Axe% solver on the Any% development corpus."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

from tastorio.exporter import run_plan_headless
from tastorio.prototypes import Prototypes
from tastorio.scheduler import optimize_steel_axe_schedule, replay_schedule
from tastorio.sites import extract_sites
from tastorio.steel_axe import VERIFY_TICKS, solve_steel_axe_macro
from tastorio.validator import validate_plan
from tools import common
from tools.headless import inspect_seed

CORPUS = common.ROOT / "runs/corpus"
MAP_SETTINGS = common.ROOT / "plans/any-percent-map-gen.json"
DEFAULT_SEEDS = (346705522, 3210708451, 97138427, 785026941, 1284916307,
                 1897342061, 2260384597, 2789613842, 3681950274, 4206831593)


def parse_seeds(value: str) -> tuple[int, ...]:
    if value == "default":
        return DEFAULT_SEEDS
    try:
        seeds = tuple(int(part) for part in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected default or comma-separated integer seeds") from None
    if len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
        raise argparse.ArgumentTypeError("seeds must be distinct unsigned 32-bit integers")
    return seeds


@dataclass
class SeedResult:
    seed: int
    status: str
    reason: str = ""
    detail: str = ""
    est_ticks: int | None = None
    real_ticks: int | None = None
    steps: int | None = None
    validation_warnings: int = 0
    validation_errors: int = 0
    headless_warnings: int = 0
    headless_errors: int = 0
    wall_seconds: float = 0


def run_seed(seed: int, beam_width: int, max_ticks: int, skip_headless: bool) -> SeedResult:
    start = time.monotonic()
    result = SeedResult(seed, "FAIL:inspect")
    stage = "inspect"
    try:
        settings = json.loads(MAP_SETTINGS.read_text())
        cache = CORPUS / f"seed-{seed}.json"
        if cache.exists():
            seed_map = json.loads(cache.read_text())
        else:
            seed_map = inspect_seed(seed, radius=128, map_gen_settings=settings, out_path=cache)

        stage = "optimize"
        prototypes = Prototypes.load()
        cfg = solve_steel_axe_macro(extract_sites(seed_map, prototypes), prototypes)
        search = optimize_steel_axe_schedule(
            seed_map, prototypes, macro_iron=cfg.n_iron_drills, macro_copper=cfg.n_copper_drills,
            macro_labs=cfg.n_labs, macro_asms=cfg.n_assemblers if cfg.use_automation else 0,
            macro_steel=cfg.n_steel_furnaces, beam_width=beam_width,
        )
        result.est_ticks = search.est_ticks
        stage = "replay"
        plan = replay_schedule(search, prototypes, map_gen_settings=settings)
        result.steps = len(plan.steps)

        stage = "validate"
        diagnostics = validate_plan(plan, prototypes, seed_map)
        errors = [d for d in diagnostics if d.severity == "error"]
        result.validation_errors = len(errors)
        result.validation_warnings = sum(d.severity == "warning" for d in diagnostics)
        if errors:
            result.status = "FAIL:validate"
            result.reason = errors[0].code
            result.detail = errors[0].message
        elif skip_headless:
            result.status = "VALIDATED"
        else:
            stage = "headless"
            run = run_plan_headless(plan, max_ticks, prototypes, stall_ticks=1200)
            result.real_ticks = run.final_tick if run.completed else None
            result.headless_warnings = len(run.warnings)
            result.headless_errors = len(run.errors)
            if run.reason == "goal" and not run.warnings and not run.errors:
                result.status = "PASS"
            else:
                result.status = "FAIL:headless"
                result.reason = run.reason or "tick limit"
                if run.reason == "goal":
                    result.reason = "errors" if run.errors else "warnings"
                if run.errors or run.warnings:
                    result.detail = json.dumps((run.errors or run.warnings)[0])
    except Exception as exc:
        result.status = f"FAIL:{stage}"
        result.reason = type(exc).__name__
        result.detail = str(exc)
    result.wall_seconds = round(time.monotonic() - start, 3)
    return result


def summarize(results: list[SeedResult]) -> dict:
    ticks = [r.real_ticks for r in results if r.status == "PASS"]
    failures = Counter(f"{r.status.removeprefix('FAIL:')}/{r.reason}"
                       for r in results if r.status.startswith("FAIL:"))
    return {
        "total": len(results), "passed": len(ticks),
        "validated_only": sum(r.status == "VALIDATED" for r in results),
        "median_ticks": statistics.median(ticks) if ticks else None,
        "min_ticks": min(ticks, default=None), "max_ticks": max(ticks, default=None),
        "under_12m": sum(t < 12 * 3600 for t in ticks), "failures": dict(sorted(failures.items())),
    }


def duration(ticks: int | float | None) -> str:
    if ticks is None:
        return "-"
    minutes, seconds = divmod(int(ticks) // 60, 60)
    return f"{minutes:02}:{seconds:02} ({ticks:g} ticks)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default="default", help="default or comma-separated seeds")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=VERIFY_TICKS)
    parser.add_argument("--skip-headless", action="store_true", help="validate plans without verifying a goal")
    parser.add_argument("--out", type=Path, default=CORPUS / "latest.json")
    args = parser.parse_args(argv)
    if min(args.workers, args.beam_width, args.max_ticks) < 1:
        parser.error("--workers, --beam-width and --max-ticks must be positive")

    by_seed = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as pool:
        futures = {pool.submit(run_seed, seed, args.beam_width, args.max_ticks, args.skip_headless): seed
                   for seed in args.seeds}
        for future in as_completed(futures):
            try:
                r = future.result()
            except Exception as exc:
                r = SeedResult(futures[future], "FAIL:worker", type(exc).__name__, str(exc))
            by_seed[r.seed] = r
            print(f"{r.seed:10} {r.status} {r.reason}  est={duration(r.est_ticks)}  real={duration(r.real_ticks)}"
                  f"  steps={r.steps if r.steps is not None else '-'}  warnings={r.validation_warnings + r.headless_warnings}"
                  f"  errors={r.validation_errors + r.headless_errors}  wall={r.wall_seconds:.1f}s", flush=True)

    results = [by_seed[s] for s in args.seeds]
    summary = summarize(results)
    report = {"beam_width": args.beam_width, "max_ticks": args.max_ticks, "skip_headless": args.skip_headless,
              "summary": summary, "results": [asdict(r) for r in results]}
    common.write_atomic(args.out, json.dumps(report, indent=2) + "\n")
    print(f"\nVerified passes   {summary['passed']}/{summary['total']}")
    if args.skip_headless:
        print(f"Validated only    {summary['validated_only']}/{summary['total']}")
    for stat in ("median", "min", "max"):
        print(f"{stat.capitalize() + ' finish':17} {duration(summary[stat + '_ticks'])}")
    print(f"Under 12m         {summary['under_12m']}")
    for failure, count in summary["failures"].items():
        print(f"  {failure}  {count}")
    print(f"Report            {args.out}")
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
