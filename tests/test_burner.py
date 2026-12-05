"""Tests for the Milestone 0 CP-SAT burner-opening optimizer and compiled plan."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from tastorio.burner import find_iron_cluster, walk_ticks
from tastorio.exporter import run_plan_headless
from tastorio.prototypes import Prototypes
from tastorio.sites import extract_sites
from tastorio.steps import Plan
from tastorio.validator import validate_plan
from tools import common
from tools.headless import inspect_seed

ANY_PERCENT = common.ROOT / "plans" / "any-percent-map-gen.json"
MILESTONE0_PLAN = common.ROOT / "plans" / "milestone0-burner.json"


class BurnerUnitTests(unittest.TestCase):
    def test_walk_ticks_diagonal_then_straight(self):
        self.assertEqual(walk_ticks((0, 0), (0, 0)), 0)
        self.assertEqual(walk_ticks((0, 0), (15, 0)), 100)
        self.assertEqual(walk_ticks((0, 0), (10, 10)), 95)


class BurnerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prototypes = Prototypes.load()
        cls.settings = json.loads(ANY_PERCENT.read_text(encoding="utf-8"))
        cls.seed_map = inspect_seed(346705522, radius=96, map_gen_settings=cls.settings)

    def test_crash_site_dumped_and_cluster_found(self):
        sites = extract_sites(self.seed_map, self.prototypes)
        iron_plates = sum(w.items.get("iron-plate", 0) for w in sites.wrecks)
        self.assertEqual(iron_plates, 8)
        cluster = find_iron_cluster(sites, self.seed_map, self.prototypes, target_drills=4)
        self.assertEqual(len(cluster.slots), 4)
        self.assertTrue(cluster.rock_from_base)
        self.assertIsNotNone(cluster.extra_rock)

    def test_milestone0_plan_validates_and_runs_cleanly(self):
        plan = Plan.load(MILESTONE0_PLAN)
        diagnostics = validate_plan(plan, self.prototypes, self.seed_map)
        self.assertEqual(diagnostics, [], f"unexpected diagnostics: {diagnostics}")
        builds = [s.item for s in plan.steps if s.kind == "build"]
        self.assertEqual(builds.count("burner-mining-drill"), 4)
        self.assertEqual(builds.count("stone-furnace"), 4)
        result = run_plan_headless(plan, 4000, self.prototypes)
        self.assertTrue(result.completed)
        self.assertEqual(result.reason, "done")
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.errors, [])


if __name__ == "__main__":
    unittest.main()
