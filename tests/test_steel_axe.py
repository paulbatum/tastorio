"""Tests for the Milestone 1 Steel Axe% macro optimizer and verified plans."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from tastorio.exporter import ftg_goal, run_plan_headless
from tastorio.prototypes import Prototypes
from tastorio.sites import extract_sites
from tastorio.steel_axe import solve_steel_axe_macro
from tastorio.steps import Plan
from tastorio.validator import validate_plan
from tests.test_headless import factorio_available
from tools import common
from tools.headless import inspect_seed

ANY_PERCENT = common.ROOT / "plans" / "any-percent-map-gen.json"
STEEL_AXE_PLANS = (
    (346705522, common.ROOT / "plans" / "milestone1-steel-axe.json"),
    (3210708451, common.ROOT / "plans" / "milestone1-steel-axe-3210708451.json"),
)


class SteelAxeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prototypes = Prototypes.load()
        cls.settings = json.loads(ANY_PERCENT.read_text(encoding="utf-8"))

    def test_ftg_goal_maps_steel_axe(self):
        plan = Plan.load(STEEL_AXE_PLANS[0][1])
        self.assertEqual(ftg_goal(plan), "Steel Axe")

    @unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
    def test_macro_and_saved_plans_validate(self):
        for seed, path in STEEL_AXE_PLANS:
            seed_map = inspect_seed(seed, radius=128, map_gen_settings=self.settings)
            sites = extract_sites(seed_map, self.prototypes)
            cfg = solve_steel_axe_macro(sites, self.prototypes)
            self.assertGreaterEqual(cfg.n_iron_drills, 6)
            self.assertGreaterEqual(cfg.n_labs, 2)
            plan = Plan.load(path)
            diagnostics = validate_plan(plan, self.prototypes, seed_map)
            self.assertEqual(diagnostics, [], f"seed {seed} diagnostics: {diagnostics}")

    @unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
    def test_steel_axe_reaches_goal_headless(self):
        plan = Plan.load(STEEL_AXE_PLANS[0][1])
        result = run_plan_headless(plan, 75000, self.prototypes, stall_ticks=1200)
        self.assertTrue(result.completed)
        self.assertEqual(result.reason, "goal")
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.errors, [])


if __name__ == "__main__":
    unittest.main()
