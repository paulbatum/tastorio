import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

from tastorio.exporter import (
    Raw, emit_steps_lua, export_mod, export_multi_seed_mod, install_mod, lua, parse_trace, run_plan_headless, zip_mod,
)
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.steps import Plan, Step
from tastorio.validator import validate_plan
from tests.test_headless import factorio_available
from tools import common, headless
from tools.headless import inspect_seed


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


def lines(plan: Plan, prototypes: Prototypes, runner: str = "tastorio") -> list[str]:
    return [line for line in emit_steps_lua(plan, prototypes, runner).splitlines() if line.startswith("step[") and not line.endswith('{"break"}')]


class LuaValueTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual([lua(v) for v in (None, True, 3, 2.0, 0.5, math.inf, (1, -2.5))],
                         ["nil", "true", "3", "2", "0.5", "math.huge", "{1, -2.5}"])
        self.assertEqual(lua('say "hi"\\\n'), r'"say \"hi\"\\\n"')
        self.assertEqual(lua(Raw("defines.direction.east")), "defines.direction.east")


class EmitStepsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()

    def emit(self, *steps):
        return lines(Plan("test", 1, list(steps)), self.p)

    def test_layout_and_break(self):
        text = emit_steps_lua(Plan("test", 1, [Step("walk", x=1, y=2)]), self.p)
        self.assertTrue(text.startswith("local step = {}\n"))
        self.assertIn('step[1] = {1, "walk", {1, 2}}\nstep[2] = {"break"}\n', text)
        self.assertTrue(text.endswith("return step\n"))

    def test_core_steps(self):
        self.assertEqual(self.emit(
            Step("walk", x=5.5, y=-3, walk_towards=True),
            Step("mine", x=1.5, y=2.5),
            Step("mine", x=1.5, y=2.5, amount=4),
            Step("mine", x=1.5, y=2.5, ticks=90),
            Step("craft", recipe="iron-gear-wheel", amount=5, wait_for=True),
            Step("craft", recipe="iron-gear-wheel", cancel=True),
            Step("cancel_craft", recipe="iron-gear-wheel", amount=2),
            Step("rotate", x=3, y=3, reverse=True),
            Step("recipe", x=3, y=3, recipe="iron-gear-wheel"),
            Step("tech", tech="automation"),
            Step("priority", x=3, y=3, input_priority="left"),
            Step("drop", x=3, y=3, item="wood"),
            Step("pick", ticks=10),
            Step("wait", ticks=60),
            Step("drive", ticks=60, acceleration="accelerating", steering="left"),
            Step("equip", item="firearm-magazine", amount=10),
            Step("equip", item="pistol", slot=2),
            Step("shoot", x=1, y=1, ticks=20),
            Step("throw", x=1, y=1, item="grenade"),
            Step("enter"),
            Step("never_idle"),
            Step("pause"),
            Step("save", name="checkpoint"),
            Step("speed", speed=0.5),
        ), [
            'step[1] = {1, "walk", {5.5, -3}, walk_towards = true}',
            'step[2] = {2, "mine", {1.5, 2.5}, math.huge, amount = 1}',
            'step[3] = {3, "mine", {1.5, 2.5}, math.huge, amount = 4}',
            'step[4] = {4, "mine", {1.5, 2.5}, 90}',
            'step[5] = {5, "craft", 5, "iron-gear-wheel", wait_for = true}',
            'step[6] = {6, "craft", -1, "iron-gear-wheel", cancel = true}',
            'step[7] = {7, "cancel crafting", 2, "iron-gear-wheel"}',
            'step[8] = {8, "rotate", {3, 3}, true}',
            'step[9] = {9, "recipe", {3, 3}, "iron-gear-wheel"}',
            'step[10] = {10, "tech", "automation"}',
            'step[11] = {11, "priority", {3, 3}, "left", "none"}',
            'step[12] = {12, "drop", {3, 3}, "wood"}',
            'step[13] = {13, "pick", 10}',
            'step[14] = {14, "wait", 60}',
            'step[15] = {15, "drive", 60, defines.riding.acceleration.accelerating, defines.riding.direction.left}',
            'step[16] = {16, "equip", 10, "firearm-magazine", "Ammo 1"}',
            'step[17] = {17, "equip", -1, "pistol", "Weapon 2"}',
            'step[18] = {18, "shoot", {1, 1}, 20}',
            'step[19] = {19, "throw", {1, 1}, "grenade"}',
            'step[20] = {20, "enter"}',
            'step[21] = {21, "never idle"}',
            'step[22] = {22, "pause"}',
            'step[23] = {23, "save", "checkpoint"}',
            'step[24] = {24, "speed", 0.5}',
        ])

    def test_build_direction_and_modifiers(self):
        self.assertEqual(self.emit(
            Step("build", x=1, y=2, item="stone-furnace", direction="east", no_order=True, comment='a "b"'),
            Step("build", x=4, y=4, item="wooden-chest", split=True),
        ), [
            'step[1] = {1, "build", {1, 2}, "stone-furnace", defines.direction.east, comment = "a \\"b\\"", no_order = true}',
            'step[2] = {2, "build", {4, 4}, "wooden-chest", defines.direction.north}',
        ])

    def test_inventory_slots_follow_built_entities(self):
        self.assertEqual(self.emit(
            Step("build", x=1, y=2, item="stone-furnace"),
            Step("build", x=5, y=5, item="burner-mining-drill", direction="south"),
            Step("build", x=8.5, y=8.5, item="wooden-chest"),
            Step("put", x=1, y=2, item="iron-ore", amount=5),  # default role: input
            Step("put", x=1.4, y=2.4, item="coal"),  # inside the furnace's selection box; fuel item -> fuel
            Step("put", x=5, y=5, item="wood", amount=2, inventory="fuel"),
            Step("take", x=1, y=2, item="iron-plate", all=True),  # default role: output
            Step("put", x=8.5, y=8.5, item="coal", amount=3),  # chest
            Step("take", x=-5, y=-6, item="iron-plate", inventory="wreck"),  # untracked: chest
            Step("limit", x=8.5, y=8.5, amount=2),
            Step("mine", x=1, y=2),
            Step("put", x=1, y=2, item="iron-ore", amount=1),  # furnace picked up: chest
        ), [
            'step[1] = {1, "build", {1, 2}, "stone-furnace", defines.direction.north}',
            'step[2] = {2, "build", {5, 5}, "burner-mining-drill", defines.direction.south}',
            'step[3] = {3, "build", {8.5, 8.5}, "wooden-chest", defines.direction.north}',
            'step[4] = {4, "put", {1, 2}, "iron-ore", 5, defines.inventory.crafter_input}',
            'step[5] = {5, "put", {1.4, 2.4}, "coal", -1, defines.inventory.fuel}',
            'step[6] = {6, "put", {5, 5}, "wood", 2, defines.inventory.fuel}',
            'step[7] = {7, "take", {1, 2}, "iron-plate", -1, defines.inventory.crafter_output, all = true}',
            'step[8] = {8, "put", {8.5, 8.5}, "coal", 3, defines.inventory.chest}',
            'step[9] = {9, "take", {-5, -6}, "iron-plate", -1, defines.inventory.chest}',
            'step[10] = {10, "limit", {8.5, 8.5}, 2, defines.inventory.chest}',
            'step[11] = {11, "mine", {1, 2}, math.huge, amount = 1}',
            'step[12] = {12, "put", {1, 2}, "iron-ore", 1, defines.inventory.chest}',
        ])


class FtgStepsTest(unittest.TestCase):
    def test_mine_durations_are_ticks(self):
        p = Prototypes.load()
        emitted = lines(Plan("test", 1, [
            Step("mine", x=-4.375, y=42.3125, amount=1),  # a tree: FTG "All"
            Step("mine", x=-4.375, y=42.3125),
            Step("mine", x=1.5, y=2.5),  # one ore on a tile centre: 1 / 0.5 mining speed * 60
            Step("mine", x=1.5, y=2.5, amount=4),
            Step("mine", x=1.5, y=2.5, ticks=90, amount=4),
            Step("build", x=3, y=3, item="wooden-chest"),
            Step("mine", x=3, y=3),
        ]), p, runner="ftg")
        self.assertEqual(emitted, [
            'step[1] = {1, "mine", {-4.375, 42.3125}, 1000}',
            'step[2] = {2, "mine", {-4.375, 42.3125}, 1000}',
            'step[3] = {3, "mine", {1.5, 2.5}, 122}',
            'step[4] = {4, "mine", {1.5, 2.5}, 482}',
            'step[5] = {5, "mine", {1.5, 2.5}, 90}',
            'step[6] = {6, "build", {3, 3}, "wooden-chest", defines.direction.north}',
            'step[7] = {7, "mine", {3, 3}, 1000}',
        ])
        demo = emit_steps_lua(Plan.load(common.ROOT / "plans/demo-hello.json"), p)
        self.assertIn('step[2] = {2, "mine", {8.0625, 22.125}, 1000, comment = "Mine huge rock for coal and stone"}', demo)
        self.assertNotIn("math.huge", demo)
        self.assertNotIn("amount =", demo)


class ModFilesTest(unittest.TestCase):
    def test_export_mod_writes_a_runner_mod(self):
        plan = Plan("research automation", 7, [Step("walk", x=1, y=1)])
        with tempfile.TemporaryDirectory() as directory:
            mod = export_mod(plan, Path(directory), Prototypes.load(), mod_name="my-run", stall_ticks=120, runner="tastorio")
            self.assertEqual(mod, Path(directory) / "my-run")
            self.assertEqual(sorted(p.name for p in mod.iterdir()), ["control.lua", "info.json", "steps.lua", "variables.lua"])
            info = json.loads((mod / "info.json").read_text())
            self.assertEqual((info["name"], info["factorio_version"]), ("my-run", "2.1"))
            variables = (mod / "variables.lua").read_text()
            for line in ('GOAL = "research automation"', 'GOAL_TECH = "automation"', "STALL_TICKS = 120", "CREATE_CRASH_SITE = true"):
                self.assertIn(line, variables)
            self.assertIn('step[1] = {1, "walk", {1, 1}}', (mod / "steps.lua").read_text())

    def test_ftg_mod_files_and_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            mod = export_mod(Plan("demo-hello", 1, [Step("walk", x=1, y=1)]), Path(directory), Prototypes.load(), mod_name="my-run")
            self.assertEqual(sorted(p.relative_to(mod).as_posix() for p in mod.rglob("*") if p.is_file()),
                             ["control.lua", "goals.lua", "info.json", "locale/en/locale.cfg", "settings.lua", "steps.lua", "variables.lua"])
            self.assertEqual((mod / "control.lua").read_bytes(), (common.ROOT / "mods/ftg-runner/control.lua").read_bytes())
            variables = (mod / "variables.lua").read_text()
            for line in ('GOAL = "Any%"', "LOGLEVEL = 1", "PRINT_SAVEGAME = true", "PRINT_TECH = true", "PRINT_COMMENT = true",
                         "local tas_generator = {", '\tname = "Tastorio",', '\tversion = "0.1.0",', '\t\tname = "my-run",',
                         "\t\ttimestamp = ", "return tas_generator"):
                self.assertIn(line, variables)
            export_mod(Plan("steel axe", 1, []), Path(directory), Prototypes.load(), mod_name="my-run")
            self.assertIn('GOAL = "Steel Axe"', (mod / "variables.lua").read_text())

    def test_zip_mod_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            mod = export_mod(Plan("g", 1, []), Path(directory), Prototypes.load(), mod_name="my-run")
            archive = zip_mod(mod)
            self.assertEqual(archive, Path(directory) / "my-run_0.1.0.zip")
            names = zipfile.ZipFile(archive).namelist()
            self.assertIn("my-run_0.1.0/info.json", names)
            self.assertIn("my-run_0.1.0/locale/en/locale.cfg", names)
            self.assertTrue(all(name.startswith("my-run_0.1.0/") for name in names))
            self.assertEqual(zip_mod(mod, Path(directory) / "x.zip"), Path(directory) / "x.zip")

    def test_install_mod_enables_it_and_keeps_other_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mod = export_mod(Plan("g", 1, []), root / "out", Prototypes.load())
            mods = root / "mods"
            mods.mkdir()
            (mods / "mod-list.json").write_text(json.dumps({"mods": [{"name": "base", "enabled": True},
                                                                     {"name": "tastorio-run", "enabled": False},
                                                                     {"name": "other", "enabled": False}]}))
            target = install_mod(mod, mods)
            self.assertTrue((target / "control.lua").is_file())
            listing = json.loads((mods / "mod-list.json").read_text())["mods"]
            self.assertEqual(listing, [{"name": "base", "enabled": True}, {"name": "tastorio-run", "enabled": True},
                                       {"name": "other", "enabled": False}])

    def test_parse_trace(self):
        result = parse_trace([
            {"event": "start", "tick": 0, "mode": "headless", "position": {"x": 0, "y": 0}},
            {"event": "step", "tick": 0, "step_index": 0, "task_id": 1, "action": "walk", "position": {"x": 0, "y": 0}},
            {"event": "warning", "tick": 5, "step_index": 1, "task_id": 2, "action": "put", "message": "m"},
            {"event": "complete", "tick": 9, "reason": "done", "position": {"x": 1, "y": 1}, "inventory": []},
        ])
        self.assertEqual((result.completed, result.reason, result.final_tick, result.steps_executed),
                         (True, "done", 9, 1))
        self.assertEqual((len(result.warnings), result.errors, result.final_inventory), (1, [], {}))
        unfinished = parse_trace([{"event": "start", "tick": 0, "mode": "headless", "position": {"x": 0, "y": 0}}])
        self.assertEqual((unfinished.completed, unfinished.reason, unfinished.final_tick), (False, None, 0))


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class HeadlessRunTest(unittest.TestCase):
    def test_plan_runs_to_completion(self):
        p = Prototypes.load()
        seed_map = inspect_seed(seed=12345, radius=64)
        spawn = (seed_map["spawn"]["x"], seed_map["spawn"]["y"])
        near = lambda row: math.dist((row["x"], row["y"]), spawn)
        tree = min(seed_map["trees"], key=near)
        wood = dict(p.entities[tree["name"]].minable_results)["wood"]
        iron = {(math.floor(r["x"]), math.floor(r["y"])) for r in seed_map["resources"] if r["name"] == "iron-ore"}
        # A 2x2 block of ore for the drill, with an ore tile to its west to mine by hand.
        x, y = min(((x, y) for x, y in iron if {(x - 1, y), (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)} <= iron),
                   key=lambda t: math.dist(t, spawn))
        away = math.atan2(spawn[1] - tree["y"], spawn[0] - tree["x"])
        plan = Plan("wooden chest and a fuelled drill", 12345, [
            Step("walk", x=round(tree["x"] + 2 * math.cos(away), 2), y=round(tree["y"] + 2 * math.sin(away), 2)),
            Step("mine", x=tree["x"], y=tree["y"]),
            Step("craft", recipe="wooden-chest", amount=1),
            Step("walk", x=x - 2, y=y + 0.5),
            Step("mine", x=x - 0.5, y=y + 0.5, amount=3),
            Step("build", x=x + 1, y=y + 1, item="burner-mining-drill", direction="south"),
            Step("build", x=x + 1, y=y + 3, item="stone-furnace"),
            Step("put", x=x + 1, y=y + 1, item="wood", amount=2, inventory="fuel"),
        ])
        errors = [d for d in validate_plan(plan, p, seed_map) if d.severity == "error"]
        self.assertEqual(errors, [])

        result = run_plan_headless(plan, 3000, p)
        self.assertEqual((result.completed, result.reason, result.errors, result.warnings), (True, "done", [], []))
        self.assertEqual(result.steps_executed, len(plan.steps))
        self.assertEqual(result.events[0], {"event": "start", "tick": 0, "mode": "headless", "position": seed_map["spawn"]})
        self.assertEqual(result.final_inventory, {"wood": 1 + wood - 2 - 2, "wooden-chest": 1, "iron-ore": 3})
        self.assertLess(math.dist((result.final_position["x"], result.final_position["y"]), (x - 2, y + 0.5)), 0.1)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class FtgLoadTest(unittest.TestCase):
    def test_factorio_loads_the_ftg_mod(self):
        plan = Plan.load(common.ROOT / "plans/demo-hello.json")
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            mod = export_mod(plan, work / "src", Prototypes.load())
            # Creating the map runs settings.lua, then control.lua (with goals, variables, steps) and on_init.
            save = headless.create_save(work, "ftg", seed=plan.seed, mods=[mod])
            loaded = headless.run_benchmark(work, save, 0, mods=[mod])
            self.assertEqual(loaded.returncode, 0, loaded.stdout[-2000:])
            self.assertNotIn("Error", loaded.stdout)
            # FTG drives game.players[1], which --benchmark does not have, so its first tick fails there.
            ticked = headless.run_benchmark(work, save, 5, mods=[mod])
            self.assertNotEqual(ticked.returncode, 0)
            self.assertIn("attempt to index field 'player' (a nil value)", ticked.stdout)


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class MultiSeedExportTest(unittest.TestCase):
    def test_single_mod_dispatches_by_seed(self):
        plans = [
            Plan.load(common.ROOT / "plans/milestone0-burner.json"),
            Plan.load(common.ROOT / "plans/milestone0-burner-3210708451.json"),
        ]
        prototypes = Prototypes.load()
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            # 1. Headless tastorio-runner executes the right seed's plan from one shared mod.
            mod = export_multi_seed_mod(plans, work / "tastorio-src", prototypes, mod_name="multi-test", runner="tastorio")
            for plan in plans:
                save = headless.create_save(work, f"s{plan.seed}", seed=plan.seed, map_gen_settings=plan.map_gen_settings)
                run = headless.run_benchmark(work, save, 4500, mods=[mod])
                self.assertEqual(run.returncode, 0, run.stdout[-2000:])
                events = [json.loads(line) for line in (run.script_output_dir / "trace.jsonl").read_text().splitlines() if line.strip()]
                result = parse_trace(events)
                self.assertEqual((result.completed, result.reason, result.warnings, result.errors), (True, "done", [], []))
            # 2. FTG runner loads the multi-seed mod with zero Lua errors.
            ftg_mod = export_multi_seed_mod(plans, work / "ftg-src", prototypes, mod_name="multi-ftg", runner="ftg")
            save = headless.create_save(work, "ftg-multi", seed=plans[1].seed, map_gen_settings=plans[1].map_gen_settings, mods=[ftg_mod])
            loaded = headless.run_benchmark(work, save, 0, mods=[ftg_mod])
            self.assertEqual(loaded.returncode, 0, loaded.stdout[-2000:])
            self.assertNotIn("Error", loaded.stdout)
