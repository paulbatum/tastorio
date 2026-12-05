import tempfile
import unittest
from pathlib import Path

from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.steps import Plan, Step
from tastorio.validator import validate_plan


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


def codes(diagnostics, severity=None):
    return [d.code for d in diagnostics if severity is None or d.severity == severity]


class PrototypesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()

    def test_load_is_cached(self):
        self.assertIs(Prototypes.load(), self.p)

    def test_recipes(self):
        drill = self.p.recipes["burner-mining-drill"]
        self.assertEqual(drill.energy, 2)
        self.assertEqual(sorted(drill.ingredients), [("iron-gear-wheel", 3), ("iron-plate", 3), ("stone-furnace", 1)])
        self.assertEqual(drill.products, [("burner-mining-drill", 1)])
        self.assertTrue(drill.enabled)
        gear = self.p.recipes["iron-gear-wheel"]
        self.assertEqual((gear.categories, gear.energy, gear.ingredients), (("crafting",), 0.5, [("iron-plate", 2)]))
        science = self.p.recipes["automation-science-pack"]
        self.assertFalse(science.enabled)
        self.assertEqual(science.energy, 5)
        self.assertEqual(self.p.recipes["iron-plate"].categories, ("smelting",))
        self.assertTrue(self.p.handcraftable("iron-gear-wheel"))
        self.assertFalse(self.p.handcraftable("iron-plate"))

    def test_items(self):
        self.assertEqual(self.p.items["wood"].fuel_value_mj, 2)
        self.assertEqual(self.p.items["coal"].fuel_categories, ("chemical",))
        self.assertEqual(self.p.items["stone-furnace"].place_result, "stone-furnace")
        self.assertEqual(self.p.items["rail"].place_result, "straight-rail")
        self.assertEqual(self.p.items["pistol"].type, "gun")
        self.assertEqual(self.p.items["automation-science-pack"].stack_size, 200)

    def test_entities(self):
        furnace = self.p.entities["stone-furnace"]
        self.assertEqual(furnace.collision_box, ((-0.7, -0.7), (0.7, 0.7)))
        self.assertEqual((furnace.type, furnace.crafting_speed, furnace.fuel_categories), ("furnace", 1, ("chemical",)))
        drill = self.p.entities["burner-mining-drill"]
        self.assertEqual((drill.mining_speed, drill.minable_time), (0.25, 0.3))
        self.assertEqual(self.p.entities["wooden-chest"].inventory_size, 16)
        self.assertEqual(self.p.entities["iron-ore"].minable_results, [("iron-ore", 1)])
        self.assertEqual(self.p.entities["huge-rock"].minable_results, [("stone", 37), ("coal", 37)])

    def test_technologies(self):
        axe = self.p.technologies["steel-axe"]
        self.assertEqual(axe.prerequisites, ("steel-processing",))
        self.assertEqual(axe.research_trigger, {"type": "craft-item", "item": "steel-plate", "count": 50})
        automation = self.p.technologies["automation"]
        self.assertEqual((automation.count, automation.time), (10, 10))
        self.assertEqual(automation.ingredients, [("automation-science-pack", 1)])
        self.assertIn("assembling-machine-1", automation.unlocks_recipes)

    def test_character(self):
        c = self.p.character
        self.assertEqual((c.reach_distance, c.build_distance, c.drop_item_distance), (10, 10, 10))
        self.assertEqual(c.running_speed, 0.15)
        self.assertIn("crafting", c.crafting_categories)

    def test_inventory_slots(self):
        slot = self.p.inventory_slot_for
        self.assertEqual(slot("stone-furnace", "input"), "defines.inventory.crafter_input")
        self.assertEqual(slot("stone-furnace", "output"), "defines.inventory.crafter_output")
        self.assertEqual(slot("stone-furnace", "fuel"), "defines.inventory.fuel")
        self.assertEqual(slot("burner-mining-drill", "fuel"), "defines.inventory.fuel")
        self.assertIsNone(slot("burner-mining-drill", "output"))
        self.assertEqual(slot("wooden-chest", "chest"), "defines.inventory.chest")
        self.assertEqual(slot("crash-site-spaceship-wreck-big-1", "wreck"), "defines.inventory.chest")
        self.assertEqual(slot("lab", "input"), "defines.inventory.lab_input")
        self.assertEqual(slot("assembling-machine-1", "modules"), "defines.inventory.crafter_modules")
        self.assertEqual(slot("gun-turret", "ammo"), "defines.inventory.turret_ammo")
        self.assertIsNone(slot("wooden-chest", "fuel"))
        with self.assertRaises(ValueError):
            slot("wooden-chest", "bogus")


class StepsTest(unittest.TestCase):
    def plan(self):
        return Plan("research automation", 123, [
            Step("walk", x=5.5, y=-3, walk_towards=True),
            Step("build", x=1, y=2, item="stone-furnace", direction="east", comment="first furnace"),
            Step("put", x=1, y=2, item="wood", amount=1, inventory="fuel"),
            Step("take", x=1, y=2, item="iron-plate", inventory="output", all=True),
            Step("craft", recipe="iron-gear-wheel", amount=5),
            Step("priority", x=3, y=3, input_priority="left", output_priority="none"),
            Step("drive", ticks=60, acceleration="accelerating", steering="left"),
            Step("speed", speed=0.5),
        ], map_gen_settings={"water": 0.5})

    def test_json_round_trip(self):
        plan = self.plan()
        self.assertEqual(Plan.from_json(plan.to_json()), plan)
        self.assertNotIn("reverse", plan.steps[0].to_dict())

    def test_file_round_trip(self):
        plan = self.plan()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            plan.save(path)
            self.assertEqual(Plan.load(path), plan)

    def test_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            Step("teleport")
        with self.assertRaises(ValueError):
            Step("build", x=0, y=0, item="stone-furnace", direction="up")


class ValidatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()

    def validate(self, *steps, seed_map=None, inventory=None):
        return validate_plan(Plan("test", None, list(steps)), self.p, seed_map, inventory)

    def test_valid_sequence(self):
        seed_map = {
            "spawn": {"x": 0, "y": 0},
            "trees": [{"name": "tree-01", "x": 3.5, "y": 0.5}],
            "rocks": [{"name": "huge-rock", "x": 0, "y": -4}],
            "cliffs": [], "water_tiles": [{"name": "water", "x": 20, "y": 20}],
            "resources": [{"name": "iron-ore", "x": x + 0.5, "y": y + 0.5, "amount": 500} for x in range(4, 8) for y in range(2, 8)],
        }
        diagnostics = self.validate(
            Step("mine", x=3.5, y=0.5),  # tree -> wood
            Step("mine", x=0, y=-4),  # rock -> stone and coal
            Step("walk", x=4, y=2),
            Step("build", x=5, y=5, item="burner-mining-drill", direction="south"),
            Step("put", x=5, y=5, item="wood", amount=2, inventory="fuel"),
            Step("build", x=5, y=7, item="stone-furnace"),
            Step("mine", x=4.5, y=2.5, amount=5),
            Step("put", x=5, y=7, item="iron-ore", amount=5, inventory="input"),
            Step("take", x=5, y=7, item="iron-plate", amount=20, inventory="output"),
            Step("craft", recipe="burner-mining-drill", amount=1),  # gears and furnace are crafted on the way
            Step("put", x=5, y=7, item="coal", amount=5, inventory="fuel"),
            seed_map=seed_map,
        )
        self.assertEqual(diagnostics, [])

    def test_unknown_prototypes(self):
        diagnostics = self.validate(
            Step("build", x=1, y=1, item="flux-capacitor"),
            Step("craft", recipe="nope", amount=1),
            Step("tech", tech="time-travel"),
        )
        self.assertEqual(codes(diagnostics), ["unknown-item", "unknown-recipe", "unknown-tech"])

    def test_out_of_reach_build(self):
        diagnostics = self.validate(Step("build", x=30, y=0, item="stone-furnace"))
        self.assertEqual(codes(diagnostics), ["out-of-reach"])

    def test_reach_follows_walk(self):
        self.assertEqual(self.validate(Step("walk", x=25, y=0), Step("build", x=30, y=0, item="stone-furnace")), [])
        # Mid-segment of the walk is close enough; walk_towards skips the check.
        self.assertEqual(self.validate(Step("walk", x=60, y=0), Step("build", x=30, y=3, item="stone-furnace")), [])
        self.assertEqual(self.validate(Step("build", x=30, y=0, item="stone-furnace", walk_towards=True)), [])

    def test_overlapping_placement(self):
        diagnostics = self.validate(
            Step("build", x=0, y=0, item="stone-furnace"),
            Step("build", x=1, y=0, item="burner-mining-drill"),
        )
        self.assertEqual(codes(diagnostics), ["overlap"])
        self.assertEqual(diagnostics[0].step_index, 1)

    def test_rotated_collision(self):
        # The boiler is 3x2 facing north and 2x3 facing east.
        inventory = {"wooden-chest": 1, "stone-furnace": 1, "boiler": 1}
        steps = [Step("build", x=0, y=0, item="wooden-chest"), Step("build", x=1, y=4, item="stone-furnace")]
        self.assertEqual(self.validate(*steps, Step("build", x=1.5, y=2, item="boiler"), inventory=inventory), [])
        diagnostics = self.validate(*steps, Step("build", x=1, y=1.5, item="boiler", direction="east"), inventory=inventory)
        self.assertEqual(codes(diagnostics), ["overlap"])

    def test_water_and_obstacles(self):
        seed_map = {"spawn": {"x": 0, "y": 0}, "water_tiles": [{"name": "water", "x": 2, "y": 2}],
                    "rocks": [{"name": "huge-rock", "x": -4, "y": 0}], "trees": [], "cliffs": [], "resources": []}
        self.assertEqual(codes(self.validate(Step("build", x=2, y=2, item="stone-furnace"), seed_map=seed_map)), ["water"])
        self.assertEqual(codes(self.validate(Step("build", x=-4, y=1, item="stone-furnace"), seed_map=seed_map)), ["obstructed"])
        self.assertEqual(self.validate(Step("mine", x=-4, y=0), Step("build", x=-4, y=1, item="stone-furnace"),
                                       seed_map=seed_map), [])

    def test_locked_recipe(self):
        diagnostics = self.validate(Step("craft", recipe="assembling-machine-1", amount=1))
        self.assertEqual((diagnostics[0].code, diagnostics[0].severity), ("locked-recipe", "error"))
        diagnostics = self.validate(Step("tech", tech="automation"), Step("craft", recipe="assembling-machine-1", amount=1))
        self.assertNotIn("locked-recipe", codes(diagnostics))

    def test_trigger_technology(self):
        diagnostics = self.validate(Step("craft", recipe="copper-cable", amount=1))
        self.assertEqual([(d.code, d.severity) for d in diagnostics][0], ("locked-recipe", "warning"))
        diagnostics = self.validate(Step("take", x=1, y=1, item="copper-plate", amount=10),
                                    Step("craft", recipe="copper-cable", amount=1))
        self.assertNotIn("locked-recipe", codes(diagnostics))

    def test_inventory(self):
        self.assertEqual(codes(self.validate(Step("build", x=1, y=1, item="wooden-chest"))), ["missing-item"])
        self.assertEqual(codes(self.validate(Step("build", x=1, y=1, item="stone-furnace"),
                                             Step("build", x=4, y=1, item="stone-furnace"))), ["short-item"])

    def test_inventory_role(self):
        diagnostics = self.validate(Step("build", x=1, y=1, item="stone-furnace"),
                                    Step("put", x=1, y=1, item="wood", amount=1, inventory="ammo"))
        self.assertEqual(codes(diagnostics), ["no-inventory"])


if __name__ == "__main__":
    unittest.main()
