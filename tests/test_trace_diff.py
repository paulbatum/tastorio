import unittest

from tastorio.exporter import parse_trace
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.sites import extract_sites
from tastorio.sim import MINE_ORE_TICKS
from tastorio.trace_diff import (PredictedStep, TaskSpan, _TracingSim, analyze, format_report, step_category)
from tests.test_sites import mini_map


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


def preds_from(rows):
    """rows: (kind, comment, task, sim_done, sim_walk)"""
    return [PredictedStep(i, k, c, t, d, w) for i, (k, c, t, d, w) in enumerate(rows)]


def trace(step_ticks: dict[int, int], complete: tuple[str, int] | None = None, extra=()) -> list[dict]:
    events = [{"event": "start", "tick": 0}]
    events += [{"event": "step", "step_index": i, "tick": t} for i, t in sorted(step_ticks.items())]
    events += list(extra)
    if complete:
        events.append({"event": "complete", "reason": complete[0], "tick": complete[1], "position": {}, "inventory": {}})
    return sorted(events, key=lambda e: e["tick"])


ROWS = [
    ("walk", "Walk to huge rock", 0, 0, 0),
    ("mine", "Mine huge rock", 0, 475, 100),  # 100 ticks arriving, 375 mining
    ("craft", "Craft drills", 1, 476, 0),
    ("wait", "Wait for iron-plate production", 1, 1476, 0),
    ("put", "Fuel drill", 1, 1477, 0),
    ("wait", "Wait for 50 steel plates to smelt", 2, 3477, 0),
]
SPANS = [TaskSpan(0, "MineHugeRock(idx=0)", 0, 2), TaskSpan(1, "PlaceIronSmelters(count=1)", 2, 5),
         TaskSpan(2, "SmeltSteelAndFinish()", 5, 6)]


class AnalyzeTest(unittest.TestCase):
    def test_perfect_trace_has_zero_drift(self):
        preds = preds_from(ROWS)
        run = parse_trace(trace({p.index: p.sim_done for p in preds}, ("done", 3477)))
        report = analyze(preds, SPANS, run)
        self.assertTrue(all(s.drift == 0 and s.step_drift == 0 for s in report.steps))
        self.assertTrue(all(d.total == 0 for d in report.drift_by_kind))
        self.assertIsNone(report.divergence)
        self.assertEqual([t.real_ticks for t in report.tasks], [475, 1002, 2000])
        self.assertEqual(sum(real for _, real in report.categories.values()), 3477)
        self.assertEqual(report.categories["walking"], (100, 100))
        self.assertEqual(report.categories["mining rocks"], (375, 375))
        self.assertEqual(report.categories["wait: iron"], (1000, 1000))

    def test_drift_by_kind_top_drifts_and_walk_overrun(self):
        preds = preds_from(ROWS)
        real = {0: 0, 1: 575, 2: 576, 3: 1876, 4: 1977, 5: 3977}  # mine arrival +100, wait +300, put +100
        report = analyze(preds, SPANS, parse_trace(trace(real, ("done", 3977))))
        totals = {d.kind: d.total for d in report.drift_by_kind}
        self.assertEqual(totals, {"mine": 100, "wait": 300, "put": 100, "craft": 0, "walk": 0})
        self.assertEqual(report.top_drifts[0].index, 3)
        self.assertEqual(report.top_drifts[0].step_drift, 300)
        # Mine overrun goes to mining (sim walk part fixed); put overrun is assumed walking.
        self.assertEqual(report.categories["mining rocks"][1], 475)
        self.assertEqual(report.categories["walking"][1], 100 + 100)
        self.assertEqual(sum(real for _, real in report.categories.values()), 3977)
        self.assertEqual(report.tasks[1].real_ticks - report.tasks[1].sim_ticks, 400)

    def test_goal_mid_step_counts_partial_tail(self):
        preds = preds_from(ROWS)
        real = {i: p.sim_done for i, p in enumerate(preds[:5])}
        report = analyze(preds, SPANS, parse_trace(trace(real, ("goal", 3000), [{"event": "research", "name": "steel-axe", "tick": 3000}])))
        last = report.steps[-1]
        self.assertTrue(last.partial)
        self.assertEqual(last.real_dur, 3000 - 1477)
        self.assertIsNone(report.divergence)
        self.assertFalse(report.tasks[2].complete)
        self.assertEqual(report.categories["steel smelting"][1], 3000 - 1477)
        self.assertEqual(report.research, [("steel-axe", None, 3000)])
        self.assertNotIn("mine", [k.kind for k in report.drift_by_kind if k.total])

    def test_stall_pinpoints_task_and_step(self):
        preds = preds_from(ROWS)
        real = {0: 0, 1: 475, 2: 476}
        warning = {"event": "warning", "step_index": 3, "tick": 500, "message": "not enough ingredients"}
        report = analyze(preds, SPANS, parse_trace(trace(real, ("stall", 1700), [warning])))
        d = report.divergence
        self.assertEqual((d.reason, d.step_index, d.task_index, d.kind), ("warning", 3, 1, "wait"))
        self.assertEqual(d.task, "PlaceIronSmelters(count=1)")
        self.assertEqual(d.drift_before, 0)
        self.assertEqual(report.categories["stalled"][1], 1700 - 476)
        self.assertIsNone(report.tasks[2].real_ticks)
        text = format_report(report)
        for header in ("Tasks", "Time by category", "Drift by step kind", "single-step drifts", "Divergence (warning)"):
            self.assertIn(header, text)

    def test_stall_without_warning_uses_first_missing_step(self):
        preds = preds_from(ROWS)
        report = analyze(preds, SPANS, parse_trace(trace({0: 0, 1: 475}, ("stall", 2000))))
        self.assertEqual((report.divergence.reason, report.divergence.step_index), ("stall", 2))

    def test_categories(self):
        self.assertEqual(step_category("mine", "Chop tree for 4 wood"), "mining trees")
        self.assertEqual(step_category("mine", "Hand-mine 8 iron ore"), "mining ore")
        self.assertEqual(step_category("wait", "Wait for coal loop"), "wait: coal")
        self.assertEqual(step_category("wait", "Wait for stone drills"), "wait: stone")
        self.assertEqual(step_category("wait", "Wait for steel-processing research to finish"), "lab research")
        self.assertEqual(step_category("wait", None), "hand-crafting")
        self.assertEqual(step_category("take", "Take iron"), "build & logistics")


class TracingSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.sites = extract_sites(mini_map(), cls.p)

    def test_records_every_step_with_runner_completion_ticks(self):
        s = _TracingSim(self.sites, self.p)
        s.inv.update({"coal": 40, "iron-plate": 30, "stone": 20})
        slot = self.sites.iron_slots[0]
        s.walk_to(slot.stand, "Walk to iron")
        walk_end = s.walk_end
        s.mine_ore(slot.drill, 5, comment="Hand-mine ore")
        s.craft("iron-gear-wheel", 3, "Gears")
        s.wait(100)
        s.put(slot.stand, "coal", 5, "fuel")
        s.close_open()
        recs = s.records
        self.assertEqual(len(recs), len(s.steps))
        self.assertEqual([r["index"] for r in recs], list(range(len(s.steps))))
        mine = next(r for r in recs if r["kind"] == "mine")
        self.assertEqual(mine["done"], walk_end + 5 * MINE_ORE_TICKS)
        self.assertEqual(mine["walk"], walk_end - recs[recs.index(mine) - 1]["done"])
        walks = [r for r in recs if r["kind"] == "walk"]
        self.assertEqual(walks[0]["done"], 0)
        self.assertTrue(all(a["done"] <= b["done"] for a, b in zip(walks, walks[1:])))
        craft, wait, put = recs[-3:]
        self.assertEqual(craft["done"], mine["done"] + 1)
        self.assertEqual(wait["done"], craft["done"] + 100)
        self.assertEqual(put["done"], wait["done"] + 1)
        self.assertEqual(put["done"], s.tick)


if __name__ == "__main__":
    unittest.main()
