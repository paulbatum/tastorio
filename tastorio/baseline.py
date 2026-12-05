"""Compile the demo-hello baseline plan for any seed: get fuel, build a drill and furnace on iron, craft a gear.

CLI: `uv run python -m tastorio.baseline --seed N [--map-gen-settings FILE] [--out plan.json] [--verify]`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tastorio.prototypes import Prototypes
from tastorio.sites import Point, Sites, extract_sites
from tastorio.steps import Plan, Step
from tastorio.validator import validate_plan
from tools import common
from tools.common import fail

ROCK_RANGE = 45.0  # mine a huge rock for coal if one is this close to spawn (or closer than the nearest tree)
VERIFY_TICKS = 6000


def approach(sites: Sites, target: Point) -> Point:
    """A clear spot about 2 tiles from `target`, preferring the side facing spawn."""
    toward = math.atan2(sites.spawn[1] - target[1], sites.spawn[0] - target[0])
    for radius in (2.0, 2.5, 3.0, 3.5):
        for k in range(16):
            angle = toward + (-1) ** k * ((k + 1) // 2) * math.pi / 8
            point = (round(target[0] + radius * math.cos(angle), 2), round(target[1] + radius * math.sin(angle), 2))
            if sites.clear(point):
                return point
    raise ValueError(f"no clear spot next to {target}")


def build_baseline_plan(seed_map: dict, prototypes: Prototypes, map_gen_settings: dict | None = None) -> Plan:
    sites = extract_sites(seed_map, prototypes)
    if not sites.iron_slots:
        raise ValueError("no clear drill and furnace slot on iron ore")
    near = lambda p: math.dist(p, sites.spawn)
    rock = sites.huge_rocks[0] if sites.huge_rocks else None
    if rock and (near(rock) <= ROCK_RANGE or not sites.trees or near(rock) < near(sites.trees[0])):
        source, fuel, what = rock, "coal", "huge rock for coal"
    elif sites.trees:
        source, fuel, what = sites.trees[0], "wood", "tree for wood"
    else:
        raise ValueError("no huge rock or tree to get fuel from")
    slot = sites.iron_slots[0]
    near_source = approach(sites, source)
    walk = lambda start, end, comment: [Step("walk", x=x, y=y, comment=comment if (x, y) == end else "Walk around obstacles")
                                        for x, y in sites.route(start, end)]
    return Plan("demo-hello", sites.seed, map_gen_settings=map_gen_settings, steps=[
        *walk(sites.spawn, near_source, f"Walk to the nearest {what.split(' for ')[0]}"),
        Step("mine", x=source[0], y=source[1], amount=1, comment=f"Mine {what}"),
        *walk(near_source, slot.stand, "Walk to the iron patch"),
        Step("build", x=slot.drill[0], y=slot.drill[1], item="burner-mining-drill", direction=slot.direction,
             comment=f"Place drill on iron facing {slot.direction}"),
        Step("build", x=slot.furnace[0], y=slot.furnace[1], item="stone-furnace", comment="Place furnace at the drill output"),
        Step("put", x=slot.drill[0], y=slot.drill[1], item=fuel, amount=2, inventory="fuel", comment="Fuel the drill"),
        Step("put", x=slot.furnace[0], y=slot.furnace[1], item=fuel, amount=2, inventory="fuel", comment="Fuel the furnace"),
        Step("wait", ticks=680, comment="Wait for the drill and furnace to smelt 2 iron plates"),
        Step("take", x=slot.furnace[0], y=slot.furnace[1], item="iron-plate", amount=2, inventory="output",
             comment="Take the iron plates"),
        Step("craft", recipe="iron-gear-wheel", amount=1, comment="Hand-craft the first iron gear"),
        Step("wait", ticks=40, comment="Wait for the gear craft to finish"),
        Step("pause", comment="Pause so you can inspect the result"),
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.baseline", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    parser.add_argument("--out", type=Path, help="write the plan here")
    parser.add_argument("--verify", action="store_true", help="run the plan in headless Factorio and print a summary")
    args = parser.parse_args(argv)

    def command():
        from tastorio.exporter import run_plan_headless
        from tools.headless import inspect_seed
        settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8")) if args.map_gen_settings else None
        prototypes = Prototypes.load()
        seed_map = inspect_seed(args.seed, radius=96, map_gen_settings=settings)
        plan = build_baseline_plan(seed_map, prototypes, settings)
        diagnostics = validate_plan(plan, prototypes, seed_map)
        for d in diagnostics:
            print(f"step {d.step_index} {d.severity} {d.code}: {d.message}")
        if any(d.severity == "error" for d in diagnostics):
            fail("plan failed validation")
        if args.out:
            plan.save(args.out)
            print(args.out)
        else:
            print(plan.to_json(), end="")
        if args.verify:
            print(json.dumps(run_plan_headless(plan, VERIFY_TICKS, prototypes).summary(), indent=1))

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
