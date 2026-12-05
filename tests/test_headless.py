import json
import tempfile
import unittest
from pathlib import Path

from tools import common, headless, resources

PROBE = Path(__file__).parent / "mods" / "character-probe"
SPAWN = {"x": 0, "y": 0}


def tiles(name, cells, amount=100):
    return [{"name": name, "x": x + 0.5, "y": y + 0.5, "amount": amount} for x, y in cells]


def factorio_available() -> bool:
    try:
        return resources.executable(common.load_lock()).is_file()
    except common.ToolError:
        return False


class PatchTests(unittest.TestCase):
    def test_adjacent_tiles_of_one_resource_form_a_patch(self):
        square = [(x, y) for x in range(10, 13) for y in range(0, 3)]
        far = [(40, 40), (41, 40)]
        patches = headless.cluster_patches(tiles("iron-ore", square + far) + tiles("coal", [(13, 0)]), SPAWN)
        self.assertEqual([(p["name"], p["tile_count"]) for p in patches], [("iron-ore", 9), ("coal", 1), ("iron-ore", 2)])
        iron = patches[0]
        self.assertEqual(iron["total_amount"], 900)
        self.assertEqual(iron["centroid"], {"x": 11.5, "y": 1.5})
        self.assertEqual(iron["bbox"], {"min_x": 10.5, "min_y": 0.5, "max_x": 12.5, "max_y": 2.5})
        self.assertEqual((iron["nearest_to_spawn"]["x"], iron["nearest_to_spawn"]["y"]), (10.5, 0.5))

    def test_small_gaps_merge_and_large_gaps_split(self):
        self.assertEqual(len(headless.cluster_patches(tiles("stone", [(0, 0), (2, 0)]), SPAWN)), 1)
        self.assertEqual(len(headless.cluster_patches(tiles("stone", [(0, 0), (4, 0)]), SPAWN)), 2)
        self.assertEqual(len(headless.cluster_patches(tiles("crude-oil", [(0, 0), (8, 5)]), SPAWN)), 1)

    def test_nearest_water_measures_to_tile_centre(self):
        water = [{"name": "water", "x": 10, "y": 0}, {"name": "deepwater", "x": -4, "y": -1}, {"name": "water", "x": 0, "y": 30}]
        self.assertEqual(headless.nearest_water(water, SPAWN), {"x": -4, "y": -1, "distance": (3.5**2 + 0.5**2) ** 0.5})
        self.assertIsNone(headless.nearest_water([], SPAWN))

    def test_summarize_turns_empty_lua_tables_into_lists(self):
        summary = headless.summarize({"seed": 1, "radius": 32, "spawn": SPAWN, "resources": {}, "rocks": {}, "trees": [], "cliffs": {}, "water_tiles": {}})
        self.assertEqual((summary["cliffs"], summary["resource_patches"], summary["nearest_water"]), ([], [], None))


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class HeadlessIntegrationTests(unittest.TestCase):
    def test_inspect_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "seed.json"
            seed_map = headless.inspect_seed(seed=12345, radius=64, out_path=out)
            self.assertEqual(json.loads(out.read_text()), seed_map)
        self.assertEqual((seed_map["seed"], seed_map["radius"]), (12345, 64))
        self.assertEqual(set(seed_map["spawn"]), {"x", "y"})
        self.assertTrue(seed_map["resources"] and seed_map["resource_patches"] and seed_map["trees"])
        self.assertTrue(all(abs(r["x"]) <= 64 and abs(r["y"]) <= 64 for r in seed_map["resources"]))
        self.assertEqual(sum(p["tile_count"] for p in seed_map["resource_patches"]), len(seed_map["resources"]))
        self.assertTrue(all("rock" in rock["name"] for rock in seed_map["rocks"]))
        self.assertIsNotNone(seed_map["nearest_water"])

    def test_script_created_character_walks_crafts_and_mines(self):
        with tempfile.TemporaryDirectory() as directory:
            save = headless.create_save(directory, "probe", seed=12345)
            result = headless.run_benchmark(directory, save, ticks=401, mods=[PROBE])
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])
            probe = json.loads((result.script_output_dir / "character-probe.json").read_text())
        self.assertEqual(probe["players"], 0)
        self.assertGreater(probe["inventory_size"], 0)
        self.assertEqual(probe["crafts_queued"], 2)
        self.assertGreater(probe["walked_x"], 5)
        self.assertEqual(probe["walked_y"], 0)
        self.assertTrue(probe["can_reach_ore"])
        self.assertEqual(probe["selected"], "iron-ore")
        self.assertEqual(probe["gears"], 2)
        self.assertGreater(probe["iron_ore"], 0)
        self.assertTrue(probe["still_mining"])


if __name__ == "__main__":
    unittest.main()
