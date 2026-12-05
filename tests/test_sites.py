import json
import math
import time
import unittest

from tastorio.baseline import build_baseline_plan
from tastorio.exporter import run_plan_headless
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.sites import FURNACE_OFFSETS, extract_sites, footprint, in_crash_site
from tastorio.validator import validate_plan
from tests.test_headless import factorio_available
from tools import common
from tools.headless import inspect_seed

SEEDS = (346705522, 3210708451)


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


def patch(name: str, xs: range, ys: range) -> list[dict]:
    return [{"name": name, "x": x + 0.5, "y": y + 0.5, "amount": 500} for x in xs for y in ys]


def mini_map(rock=(-20.0, 20.0)) -> dict:
    return {
        "seed": 1, "spawn": {"x": 0, "y": 0}, "map_exchange_string": ">>>test<<<",
        "resources": patch("iron-ore", range(-40, -32), range(10, 16)) + patch("copper-ore", range(30, 36), range(-30, -24))
                     + patch("stone", range(-10, -6), range(-40, -36)) + patch("coal", range(-30, -25), range(-30, -25)),
        "rocks": [{"name": "huge-rock", "x": rock[0], "y": rock[1]}, {"name": "big-rock", "x": 3.0, "y": 3.0}],
        "trees": [{"name": "tree-01", "x": -4.5, "y": -5.5}, {"name": "tree-01", "x": -36.5, "y": 12.5},
                  {"name": "tree-01", "x": -25.5, "y": 5.5}],
        "cliffs": [],
        "water_tiles": [{"name": "water", "x": x, "y": 12} for x in range(-34, -30)],
    }


class ExtractSitesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.sites = extract_sites(mini_map(), cls.p)

    def test_fuel_sources_skip_the_crash_site(self):
        self.assertEqual(self.sites.huge_rocks, [(-20.0, 20.0)])
        self.assertEqual(self.sites.trees, [(-25.5, 5.5), (-36.5, 12.5)])
        self.assertTrue(in_crash_site((-4.5, -5.5)))
        self.assertEqual((self.sites.seed, self.sites.spawn, self.sites.map_exchange_string), (1, (0.0, 0.0), ">>>test<<<"))
        self.assertEqual(self.sites.nearest_water, (-30.5, 12.5))

    def test_slots_are_clear_sorted_and_disjoint(self):
        seed_map = mini_map()
        resources = {(math.floor(r["x"]), math.floor(r["y"])): r["name"] for r in seed_map["resources"]}
        obstacles = {(-37, 12)} | {(x, 12) for x in range(-34, -30)}  # the tree in the iron patch, and water
        for name, slots in (("iron-ore", self.sites.iron_slots), ("copper-ore", self.sites.copper_slots),
                            ("stone", self.sites.stone_slots), ("coal", self.sites.coal_slots)):
            with self.subTest(name):
                self.assertTrue(slots)
                self.assertEqual([s.distance for s in slots], sorted(s.distance for s in slots))
                taken = set()
                for slot in slots:
                    drill = footprint(slot.drill)
                    self.assertTrue(any(resources.get(t) == name for t in drill))
                    self.assertTrue(all(resources.get(t, name) == name for t in drill))
                    tiles = drill
                    if hasattr(slot, "furnace"):
                        offset = FURNACE_OFFSETS[slot.direction]
                        self.assertEqual(slot.furnace, (slot.drill[0] + offset[0], slot.drill[1] + offset[1]))
                        tiles = drill + footprint(slot.furnace)
                    self.assertFalse(set(tiles) & obstacles)
                    self.assertFalse(set(tiles) & taken)
                    taken.update(tiles)
                    stand = (math.floor(slot.stand[0]), math.floor(slot.stand[1]))
                    self.assertNotIn(stand, obstacles | set(tiles))
                    self.assertLessEqual(max(math.dist(slot.stand, t) for t in tiles), self.p.character.build_distance)

    def test_route_detours_around_water(self):
        start, end = (-32.5, 8.5), (-32.5, 16.5)
        self.assertFalse(self.sites.walkable(start, end))
        waypoint, last = self.sites.route(start, end)
        self.assertEqual(last, end)
        self.assertTrue(self.sites.walkable(start, waypoint) and self.sites.walkable(waypoint, end))

    def test_extract_is_fast_on_a_large_map(self):
        seed_map = mini_map()
        seed_map["resources"] = [{"name": ("iron-ore", "copper-ore", "stone", "coal")[(x // 30 + y // 30) % 4],
                                  "x": x + 0.5, "y": y + 0.5, "amount": 500}
                                 for x in range(-200, 200, 3) for y in range(-200, 200) if (x + y) % 3][:18000]
        self.assertEqual(len(seed_map["resources"]), 18000)
        extract_sites(seed_map, self.p)
        best = min(self._time(seed_map) for _ in range(3))
        self.assertLess(best, 0.05)

    def _time(self, seed_map) -> float:
        start = time.perf_counter()
        extract_sites(seed_map, self.p)
        return time.perf_counter() - start


class BaselinePlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()

    def test_mines_a_near_huge_rock_for_coal(self):
        seed_map = mini_map()
        plan = build_baseline_plan(seed_map, self.p)
        self.assertEqual(validate_plan(plan, self.p, seed_map), [])
        mine = next(s for s in plan.steps if s.kind == "mine")
        self.assertEqual(mine.position, (-20.0, 20.0))
        self.assertEqual({s.item for s in plan.steps if s.kind == "put"}, {"coal"})
        slot = extract_sites(seed_map, self.p).iron_slots[0]
        drill = next(s for s in plan.steps if s.kind == "build")
        self.assertEqual((drill.position, drill.direction), (slot.drill, slot.direction))
        self.assertEqual([s.kind for s in plan.steps][-9:],
                         ["build", "build", "put", "put", "wait", "take", "craft", "wait", "pause"])

    def test_falls_back_to_a_tree_for_wood(self):
        seed_map = mini_map(rock=(-90.0, 90.0))
        plan = build_baseline_plan(seed_map, self.p)
        self.assertEqual(validate_plan(plan, self.p, seed_map), [])
        mine = next(s for s in plan.steps if s.kind == "mine")
        self.assertEqual(mine.position, (-25.5, 5.5))
        self.assertEqual({s.item for s in plan.steps if s.kind == "put"}, {"wood"})


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class BaselineHeadlessTest(unittest.TestCase):
    def test_baseline_runs_on_several_seeds(self):
        p = Prototypes.load()
        settings = json.loads((common.ROOT / "plans/any-percent-map-gen.json").read_text(encoding="utf-8"))
        for seed in SEEDS:
            with self.subTest(seed=seed):
                seed_map = inspect_seed(seed, radius=96, map_gen_settings=settings)
                plan = build_baseline_plan(seed_map, p, settings)
                self.assertEqual(validate_plan(plan, p, seed_map), [])
                result = run_plan_headless(plan, 6000, p)
                self.assertEqual((result.completed, result.reason, result.errors, result.warnings), (True, "done", [], []))
                self.assertEqual(result.final_inventory.get("iron-gear-wheel"), 1)


if __name__ == "__main__":
    unittest.main()
