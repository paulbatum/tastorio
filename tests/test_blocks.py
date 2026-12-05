import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tastorio.blocks import (EntityPlacement, collision, drill_output, find_coal_loop, find_furnace_row,
                             find_power_lab_block, occupied, placement_tiles, turn)
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.sites import extract_sites, footprint
from tastorio.validator import overlaps
from tests.test_headless import factorio_available
from tests.test_sites import SEEDS, mini_map, patch
from tools import common
from tools.headless import create_save, inspect_seed, run_benchmark

# 16-way fluidbox directions -> unit offsets
FLUID_DIRECTIONS = {0: (0, -1), 4: (1, 0), 8: (0, 1), 12: (-1, 0)}
PROBE_INFO = {"name": "block-probe", "version": "0.1.0", "title": "Block Probe", "author": "tastorio",
              "factorio_version": "2.1", "dependencies": ["base"]}
# Builds config.entities on the first tick with the runner's checks, fuels them, and samples them every few ticks.
PROBE_CONTROL = """
local crash_site = require("crash-site")
local config = require("config")

local function sample()
  local rows = {}
  for i, e in ipairs(storage.entities) do
    local row = {created = e ~= false}
    if e and e.valid then
      row.energy = e.energy
      row.network = e.electric_network_id or -1
      local fuel = e.get_fuel_inventory()
      if fuel then row.fuel = fuel.get_item_count() end
      if e.burner then row.burning = e.burner.currently_burning ~= nil end
      if e.type == "electric-pole" then
        row.wires = e.get_wire_connector(defines.wire_connector_id.pole_copper, true).connection_count
      end
      if e.type == "generator" then row.generated = e.energy_generated_last_tick end
    end
    rows[i] = row
  end
  return rows
end

local function build()
  local surface = game.surfaces.nauvis
  local spawn = game.forces.player.get_spawn_position(surface)
  surface.request_to_generate_chunks(spawn, 4)
  surface.force_generate_chunk_requests()
  surface.create_entity{name = "character", force = "player",
    position = surface.find_non_colliding_position("character", spawn, 10, 0.5)}
  crash_site.create_crash_site(surface, {-5, -6}, {["firearm-magazine"] = 8}, {["iron-plate"] = 8})
  storage.entities, storage.placeable = {}, {}
  for i, spec in ipairs(config.entities) do
    local args = {name = spec.name, position = {spec.x, spec.y}, direction = defines.direction[spec.direction],
                  force = "player", build_check_type = defines.build_check_type.manual}
    storage.placeable[i] = surface.can_place_entity(args)
    args.raise_built = true
    storage.entities[i] = storage.placeable[i] and surface.create_entity(args) or false
  end
  storage.stand_clear = surface.can_place_entity{name = "character", position = config.stand}
  for _, fuel in ipairs(config.fuel) do
    if storage.entities[fuel.index] then storage.entities[fuel.index].insert{name = fuel.item, count = fuel.count} end
  end
  storage.samples = {}
end

script.on_event(defines.events.on_tick, function()
  if not storage.start then
    storage.start = game.tick
    build()
  end
  local tick = game.tick - storage.start
  if tick % config.every == 0 then
    storage.samples[#storage.samples + 1] = {tick = tick, entities = sample()}
    helpers.write_file("probe.json", helpers.table_to_json{placeable = storage.placeable, stand_clear = storage.stand_clear,
      samples = storage.samples}, false)
  end
end)
"""


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


def water_map() -> dict:
    """mini_map plus a lake east of spawn and a coal patch big enough for a 4-drill loop."""
    seed_map = mini_map()
    seed_map["water_tiles"] += [{"name": "water", "x": x, "y": y} for x in range(24, 40) for y in range(-6, 6)]
    seed_map["resources"] += patch("coal", range(14, 20), range(14, 20))
    return seed_map


def fluid_neighbours(placement: EntityPlacement, connections: list[dict]) -> set[tuple[int, int]]:
    """Tiles a fluidbox's pipe connections lead into."""
    tiles = set()
    for connection in connections:
        x, y = turn(tuple(connection["position"]), placement.direction)
        dx, dy = turn(FLUID_DIRECTIONS[connection["direction"]], placement.direction)
        tiles.add((math.floor(placement.position[0] + x + dx), math.floor(placement.position[1] + y + dy)))
    return tiles


class BlockChecks:
    """Invariants every block must satisfy, shared by the synthetic and real-seed tests."""

    def check_clear(self, placements, sites, stand, water=frozenset(), avoid=frozenset()):
        tiles = [placement_tiles(e, self.p) for e in placements]
        flat = [t for group in tiles for t in group]
        self.assertEqual(len(flat), len(set(flat)), "placements overlap")
        for placement, group in zip(placements, tiles):
            blocked = sites.blocked - water if placement.item == "offshore-pump" else sites.blocked
            self.assertFalse(set(group) & (blocked | avoid), placement)
        self.assertTrue(sites.clear(stand))
        self.assertNotIn((math.floor(stand[0]), math.floor(stand[1])), set(flat) | avoid)
        limit = self.p.character.reach_distance - 0.6
        self.assertLessEqual(max(math.dist(stand, e.position) for e in placements), limit)

    def check_power(self, block, sites, seed_map, labs, assemblers):
        raw = self.p.raw
        water = frozenset((math.floor(t["x"]), math.floor(t["y"])) for t in seed_map["water_tiles"])
        self.check_clear(block.entities, sites, block.stand, water)
        self.assertEqual(([e.item for e in block.labs], [e.item for e in block.assemblers]),
                         (["lab"] * labs, ["assembling-machine-1"] * assemblers))
        self.assertAlmostEqual(block.distance, math.dist(block.stand, sites.spawn))
        pump_tile = (math.floor(block.pump.position[0]), math.floor(block.pump.position[1]))
        source = turn(tuple(raw["offshore-pump"]["offshore-pump"]["fluid_source_offset"]), block.pump.direction)
        self.assertNotIn(pump_tile, water)
        self.assertIn((pump_tile[0] + source[0], pump_tile[1] + source[1]), water)
        # pump -> boiler water input, boiler steam output -> engine
        pump_out = fluid_neighbours(block.pump, raw["offshore-pump"]["offshore-pump"]["fluid_box"]["pipe_connections"])
        boiler = raw["boiler"]["boiler"]
        self.assertLessEqual(pump_out, set(placement_tiles(block.boiler, self.p)))
        self.assertIn(pump_tile, fluid_neighbours(block.boiler, boiler["fluid_box"]["pipe_connections"]))
        steam = fluid_neighbours(block.boiler, boiler["output_fluid_box"]["pipe_connections"])
        self.assertLessEqual(steam, set(placement_tiles(block.engine, self.p)))
        # every pole wired to the first, every powered entity in some pole's supply area
        pole = raw["electric-pole"]["small-electric-pole"]
        r, wire = pole["supply_area_distance"], pole["maximum_wire_distance"]
        reached, frontier = {0}, [0]
        while frontier:
            i = frontier.pop()
            for j, other in enumerate(block.poles):
                if j not in reached and math.dist(block.poles[i].position, other.position) <= wire:
                    reached.add(j)
                    frontier.append(j)
        self.assertEqual(len(reached), len(block.poles))
        supplies = [((x - r, y - r), (x + r, y + r)) for x, y in (e.position for e in block.poles)]
        for entity in [block.engine, *block.labs, *block.assemblers]:
            self.assertTrue(any(overlaps(s, collision(entity, self.p)) for s in supplies), entity)

    def check_coal_loop(self, loop, sites, seed_map, size):
        coal = {(math.floor(r["x"]), math.floor(r["y"])) for r in seed_map["resources"] if r["name"] == "coal"}
        self.assertEqual(len(loop.drills), size)
        self.check_clear(loop.drills, sites, loop.stand)
        for drill, following in zip(loop.drills, loop.drills[1:] + loop.drills[:1]):
            self.assertLessEqual(set(footprint(drill.position)), coal)
            self.assertIn(drill_output(drill, self.p), footprint(following.position))
        self.assertAlmostEqual(loop.distance, math.dist(loop.stand, sites.spawn))

    def check_furnaces(self, row, sites, count, avoid=frozenset()):
        self.assertEqual([e.item for e in row.furnaces], ["stone-furnace"] * count)
        self.check_clear(row.furnaces, sites, row.stand, avoid=avoid)


class BlocksTest(BlockChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.map = water_map()
        cls.sites = extract_sites(cls.map, cls.p)

    def test_power_block_pumps_from_the_nearest_shore(self):
        block = find_power_lab_block(self.sites, self.map, self.p, num_labs=5, num_assemblers=4)
        self.check_power(block, self.sites, self.map, 5, 4)
        self.assertEqual((block.pump.position, block.pump.direction), ((23.5, -0.5), "east"))

    def test_power_block_without_room_fails(self):
        seed_map = water_map()
        seed_map["water_tiles"] = [{"name": "water", "x": 30, "y": 0}]
        with self.assertRaises(ValueError):
            find_power_lab_block(extract_sites(seed_map, self.p), seed_map, self.p)

    def test_coal_loops_feed_each_other(self):
        for size in (2, 4):
            with self.subTest(size=size):
                self.check_coal_loop(find_coal_loop(self.sites, self.map, self.p, size), self.sites, self.map, size)
        with self.assertRaises(ValueError):
            find_coal_loop(self.sites, self.map, self.p, 3)

    def test_drill_outputs_follow_direction(self):
        outputs = {d: drill_output(EntityPlacement("burner-mining-drill", (0.0, 0.0), d), self.p)
                   for d in ("north", "east", "south", "west")}
        self.assertEqual(outputs, {"north": (-1, -2), "east": (1, -1), "south": (0, 1), "west": (-2, 0)})

    def test_furnace_row_avoids_tiles(self):
        row = find_furnace_row(self.sites, self.p, (20.0, -20.0), count=10)
        self.check_furnaces(row, self.sites, 10)
        avoid = occupied(row.furnaces[:3], self.p)
        moved = find_furnace_row(self.sites, self.p, (20.0, -20.0), count=10, avoid=avoid)
        self.check_furnaces(moved, self.sites, 10, avoid)

    def test_compact_furnace_row_keeps_aisle_connected(self):
        sites = replace(self.sites, spawn=(-12.5, 0.5), blocked=frozenset(), walk_blocked=frozenset())
        near = (0.5, 0.5)
        # Building on both sides of the preferred horizontal aisle would seal its stand between these obstacles.
        avoid = {(-1, 0), (1, 0)}
        row = find_furnace_row(sites, self.p, near, count=17, avoid=avoid)
        self.check_furnaces(row, sites, 17, avoid)
        after = replace(sites, walk_blocked=sites.walk_blocked | avoid | occupied(row.furnaces, self.p))
        path = [sites.spawn, *after.route(sites.spawn, row.stand)]
        self.assertEqual(path[-1], row.stand)
        self.assertTrue(all(after.walkable(a, b) for a, b in zip(path, path[1:])))


@unittest.skipUnless(factorio_available(), "locked headless Factorio is not synced")
class BlocksHeadlessTest(BlockChecks, unittest.TestCase):
    """Builds each block in real Factorio on fresh maps of SEEDS and checks it places and runs."""

    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.settings = json.loads((common.ROOT / "plans/any-percent-map-gen.json").read_text(encoding="utf-8"))
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.work = Path(directory.name)
        cls.maps, cls.saves = {}, {}
        for seed in SEEDS:
            cls.maps[seed] = inspect_seed(seed, radius=96, map_gen_settings=cls.settings)
            cls.saves[seed] = create_save(cls.work / str(seed), "probe", seed=seed, map_gen_settings=cls.settings)

    def probe(self, seed, placements, stand, fuel, ticks, every=60) -> dict:
        mod = self.work / str(seed) / "mod-src" / "block-probe"
        mod.mkdir(parents=True, exist_ok=True)
        (mod / "info.json").write_text(json.dumps(PROBE_INFO))
        (mod / "control.lua").write_text(PROBE_CONTROL)
        config = {"entities": [{"name": self.p.placed_entity(e.item).name, "x": e.position[0], "y": e.position[1],
                                "direction": e.direction or "north"} for e in placements],
                  "stand": list(stand), "fuel": [{"index": i + 1, "item": item, "count": n} for i, item, n in fuel],
                  "every": every}
        (mod / "config.lua").write_text(f"return helpers.json_to_table([==[{json.dumps(config)}]==])\n")
        result = run_benchmark(self.work / str(seed), self.saves[seed], ticks + 1, mods=[mod])
        output = result.script_output_dir / "probe.json"
        self.assertTrue(output.is_file(), (result.stdout + result.stderr)[-2000:])
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["placeable"], [True] * len(placements))
        self.assertTrue(report["stand_clear"])
        return report

    def test_power_lab_block_powers_every_machine(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                seed_map, sites = self.maps[seed], extract_sites(self.maps[seed], self.p)
                block = find_power_lab_block(sites, seed_map, self.p, num_labs=5, num_assemblers=4)
                self.check_power(block, sites, seed_map, 5, 4)
                report = self.probe(seed, block.entities, block.stand, [(1, "coal", 5)], ticks=600)
                rows = report["samples"][-1]["entities"]
                pump, boiler, engine, poles = rows[0], rows[1], rows[2], rows[3:3 + len(block.poles)]
                machines = rows[3 + len(block.poles):]
                self.assertTrue(boiler["burning"])
                self.assertGreater(engine["energy"], 0)
                self.assertTrue(any(s["entities"][2]["generated"] > 0 for s in report["samples"]))
                self.assertTrue(all(p["wires"] > 0 for p in poles) or len(poles) == 1)
                self.assertEqual({m["network"] for m in machines + poles}, {engine["network"]})
                self.assertGreater(engine["network"], 0)
                self.assertTrue(all(m["energy"] > 0 for m in machines), machines)

    def test_coal_loops_feed_each_other(self):
        for seed in SEEDS:
            for size in (2, 4):
                with self.subTest(seed=seed, size=size):
                    seed_map, sites = self.maps[seed], extract_sites(self.maps[seed], self.p)
                    loop = find_coal_loop(sites, seed_map, self.p, size)
                    self.check_coal_loop(loop, sites, seed_map, size)
                    report = self.probe(seed, loop.drills, loop.stand, [(0, "coal", 1)], ticks=300 * size, every=10)
                    started = [next((s["tick"] for s in report["samples"] if s["entities"][i]["burning"]), None)
                               for i in range(size)]
                    first = report["samples"][0]["entities"]
                    self.assertEqual([d["fuel"] for d in first], [1] + [0] * (size - 1))
                    # each drill only starts once the one before it has mined coal into it
                    self.assertTrue(all(a is not None and b is not None and a < b for a, b in zip(started, started[1:])),
                                    started)
                    # and the last closes the loop, refuelling the first
                    self.assertTrue(any(s["entities"][0]["fuel"] for s in report["samples"] if s["tick"] > started[-1]))
                    last = report["samples"][-1]["entities"]
                    self.assertTrue(all(d["burning"] or d["fuel"] for d in last), last)

    def test_furnace_row_places(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                sites = extract_sites(self.maps[seed], self.p)
                row = find_furnace_row(sites, self.p, sites.spawn, count=10)
                self.check_furnaces(row, sites, 10)
                self.probe(seed, row.furnaces, row.stand, [], ticks=1)


if __name__ == "__main__":
    unittest.main()
