import argparse
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tastorio import bench
from tastorio.exporter import parse_trace
from tastorio.validator import Diagnostic


class BenchTests(unittest.TestCase):
    def test_seed_selection(self):
        seeds = bench.parse_seeds("default")
        self.assertEqual(len(set(seeds)), 10)
        self.assertEqual(seeds[:2], (346705522, 3210708451))
        self.assertTrue(all(0 <= s < 2**32 for s in seeds))
        self.assertEqual(bench.parse_seeds("0, 4294967295"), (0, 2**32 - 1))
        for bad in ("", "1,", "1,1", "-1", "4294967296"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_seeds(bad)

    def test_summary_uses_verified_times_only(self):
        rows = [bench.SeedResult(i, "PASS", real_ticks=t) for i, t in enumerate((43200, 40001))]
        rows.extend([bench.SeedResult(2, "VALIDATED", est_ticks=10),
                     bench.SeedResult(3, "FAIL:headless", "stall", real_ticks=1)])
        self.assertEqual(bench.summarize(rows), {
            "total": 4, "passed": 2, "validated_only": 1, "median_ticks": 41600.5,
            "min_ticks": 40001, "max_ticks": 43200, "under_12m": 1,
            "failures": {"headless/stall": 1},
        })
        self.assertIsNone(bench.summarize(rows[2:])["median_ticks"])
        self.assertEqual(bench.duration(43200), "12:00 (43200 ticks)")

    def test_cli_collects_seed_failures_and_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested/report.json"
            # Use threads so the patched inspector is shared on every platform.
            with (patch.object(bench, "ProcessPoolExecutor", ThreadPoolExecutor),
                  patch.object(bench, "CORPUS", Path(tmp)),
                  patch.object(bench, "inspect_seed", side_effect=RuntimeError("inspection failed")),
                  redirect_stdout(StringIO()) as log):
                code = bench.main(["--seeds", "5,2", "--workers", "2", "--out", str(out)])
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertEqual([r["seed"] for r in report["results"]], [5, 2])
            self.assertEqual(report["summary"]["failures"], {"inspect/RuntimeError": 2})
            self.assertEqual(log.getvalue().count("FAIL:inspect"), 2)


class SeedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bench, "CORPUS", self.tmp))
        self.inspect = self.mock("inspect_seed", side_effect=self.inspect_map)
        self.enterContext(patch.object(bench.Prototypes, "load"))
        self.mock("extract_sites")
        self.mock("solve_steel_axe_macro")
        self.search = self.mock("optimize_steel_axe_schedule", return_value=SimpleNamespace(est_ticks=40123))
        self.mock("replay_schedule", return_value=SimpleNamespace(steps=[1, 2]))
        self.validate = self.mock("validate_plan", return_value=[Diagnostic(1, "warning", "approx", "inventory")])
        self.headless = self.mock("run_plan_headless")

    def mock(self, name, **kwargs):
        return self.enterContext(patch.object(bench, name, **kwargs))

    def inspect_map(self, seed, radius, map_gen_settings, out_path):
        self.assertEqual(radius, 128)
        self.assertEqual(map_gen_settings, json.loads(bench.MAP_SETTINGS.read_text()))
        self.assertEqual(out_path, self.tmp / f"seed-{seed}.json")
        out_path.write_text(json.dumps({"seed": seed}))
        return {"seed": seed}

    def test_cache_skip_and_clean_goal(self):
        result = bench.run_seed(123, 7, 50000, True)
        self.assertEqual(result.status, "VALIDATED")
        self.headless.assert_not_called()
        self.headless.return_value = parse_trace([{"event": "complete", "position": {}, "tick": 40180, "reason": "goal"}])
        result = bench.run_seed(123, 7, 50000, False)
        self.assertEqual(result.status, "PASS")
        self.assertEqual((result.est_ticks, result.real_ticks, result.steps), (40123, 40180, 2))
        self.assertEqual(result.validation_warnings, 1)
        self.inspect.assert_called_once()
        self.assertEqual(self.search.call_args.kwargs["beam_width"], 7)
        self.assertEqual(self.headless.call_args.args[1], 50000)

    def test_validation_blocks_headless(self):
        self.validate.return_value = [Diagnostic(2, "error", "blocked", "blocked build site")]
        result = bench.run_seed(123, 20, 70000, False)
        self.assertEqual((result.status, result.reason, result.validation_errors), ("FAIL:validate", "blocked", 1))
        self.headless.assert_not_called()

    def test_headless_requires_clean_goal(self):
        for reason, diagnostic, failure in [
            ("goal", "warning", "warnings"), ("goal", "error", "errors"),
            ("done", None, "done"), ("stall", None, "stall"), (None, None, "tick limit"),
        ]:
            with self.subTest(reason=reason, diagnostic=diagnostic):
                events = [{"event": "step", "tick": 3}]
                if diagnostic:
                    events.append({"event": diagnostic, "tick": 4})
                if reason:
                    events.append({"event": "complete", "position": {}, "reason": reason, "tick": 5})
                self.headless.return_value = parse_trace(events)
                result = bench.run_seed(123, 20, 70000, False)
                self.assertEqual((result.status, result.reason), ("FAIL:headless", failure))
                self.assertEqual(result.real_ticks, 5 if reason else None)


if __name__ == "__main__":
    unittest.main()
