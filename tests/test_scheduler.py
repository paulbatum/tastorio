import dataclasses
import math
import unittest
from types import SimpleNamespace

from tastorio.blocks import EntityPlacement
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.scheduler import (HANDMINE_MIN_ORE, ScheduleConfig, SmeltSteelAndFinish, _find_handmine_ore, _Progress,
                                _reachable, execute_task)
from tastorio.sim import SimState
from tastorio.sites import extract_sites
from tests.test_sites import mini_map


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


class LayoutTargetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.sites = extract_sites(mini_map(), cls.p)

    def test_enclosed_rocks_are_unreachable(self):
        rock = (-20.0, 20.0)
        self.assertTrue(_reachable(self.sites, rock))
        ring = {(x, y) for x in range(-26, -14) for y in range(14, 26)
                if max(abs(x + 20), abs(y - 20)) == 5}
        walled = dataclasses.replace(self.sites, walk_blocked=self.sites.walk_blocked | ring)
        self.assertFalse(_reachable(walled, rock))

    def test_handmine_skips_nearly_empty_tiles(self):
        seed_map = mini_map()
        near = (-38.5, 14.5)
        _, ore = _find_handmine_ore(self.sites, seed_map, "iron-ore", near, set(), self.p)
        tile = (math.floor(ore[0]), math.floor(ore[1]))
        for r in seed_map["resources"]:
            if (math.floor(r["x"]), math.floor(r["y"])) == tile:
                r["amount"] = HANDMINE_MIN_ORE - 1
        _, other = _find_handmine_ore(self.sites, seed_map, "iron-ore", near, set(), self.p)
        self.assertNotEqual(other, ore)
        for r in seed_map["resources"]:
            r["amount"] = 61
        self.assertIsNone(_find_handmine_ore(self.sites, seed_map, "iron-ore", near, set(), self.p))


class SmeltSteelTest(unittest.TestCase):
    def test_loads_red_science_left_over_from_partial_loads(self):
        p = Prototypes.load()
        sites = extract_sites(mini_map(), p)
        layout = SimpleNamespace(
            power_block=SimpleNamespace(stand=(5.5, 5.5), labs=[EntityPlacement("lab", (5.5, 8.5))]),
            steel_row=SimpleNamespace(stand=(12.5, 5.5), furnaces=[EntityPlacement("stone-furnace", (12, 8))]),
        )
        cfg = ScheduleConfig(2, 1, 2, 0, 1, 0, False, 1)
        sim = SimState(sites, p)
        sim.inv.update({"automation-science-pack": 5, "iron-plate": 250})
        prog = _Progress(power_built=True, red_queued=50, red_loaded=45, steel_row_built=True)
        prog = execute_task(sim, prog, SmeltSteelAndFinish(), layout, cfg)
        self.assertTrue(prog.done)
        self.assertEqual(prog.red_loaded, 50)
        self.assertEqual(sim.inv["automation-science-pack"], 0)
        loads = [step for step in sim.steps if step.kind == "put" and step.item == "automation-science-pack"]
        self.assertEqual([step.amount for step in loads], [5])
        self.assertIn("steel-processing", sim.tech_done_tick)


if __name__ == "__main__":
    unittest.main()
