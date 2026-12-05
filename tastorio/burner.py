"""Milestone 0: CP-SAT burner-opening optimizer.

Given any seed map, extracts an iron drill+furnace cluster reachable from a single standing spot,
evaluates crash-site wreck looting routes, solves an exact OR-Tools CP-SAT schedule for hand-mining,
hand-crafting, smelting, and drill ramp-up, and compiles the result into a verified TAS Plan.

CLI: `uv run python -m tastorio.burner --seed N [--map-gen-settings FILE] [--drills 4] [--out plan.json] [--verify]`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

from ortools.sat.python import cp_model

from tastorio.baseline import approach
from tastorio.prototypes import Prototypes
from tastorio.sites import DrillFurnaceSlot, Point, Sites, Wreck, extract_sites, footprint, walk_path
from tastorio.steps import Plan, Step
from tastorio.validator import at, distance, validate_plan
from tools import common
from tools.common import fail

DT = 12  # ticks per CP-SAT step (0.2s); exact divisor of 120, 192, 240, 360 (30t crafts round up to 3 steps = 36t)
D_GEAR = math.ceil(30 / DT)       # 3 steps (36t conservative; 30t real)
D_FURNACE = math.ceil(30 / DT)    # 3 steps (36t conservative; 30t real)
D_DRILL = 120 // DT               # 10 steps (2.0s)
D_HAND_MINE = 120 // DT           # 10 steps (2.0s per iron-ore)
D_SMELT = 192 // DT               # 16 steps (3.2s per iron-plate)
D_DRILL_ORE = 240 // DT           # 20 steps (4.0s per iron-ore from burner-mining-drill)
ROCK_TICKS = 360           # 6.0s for huge-rock (yields 37 stone + 37 coal)
ROCK_STONE = 37
ROCK_COAL = 37
REACH_MARGIN = 0.6         # safety margin inside reach_distance / build_distance
RESOURCE_MARGIN = 0.2      # safety margin inside reach_resource_distance
VERIFY_TICKS = 10000


@dataclass(frozen=True)
class IronCluster:
    base: Point
    slots: list[DrillFurnaceSlot]
    ore_tile: Point  # centre of a clear iron-ore tile within resource reach of `base`
    rock: Point | None  # huge-rock position
    rock_from_base: bool  # True if `rock` is within reach_resource_distance of `base`
    extra_rock: Point | None = None  # secondary rock when 10*(target_drills-1) > 24 guaranteed stone


@dataclass(frozen=True)
class RouteChoice:
    wrecks: list[Wreck]
    loot_points: list[Point]
    rock_stop: Point | None  # None when rock is mined from `base`
    walk_ticks_total: int
    loot_plates: int


@dataclass
class ScheduleResult:
    route: RouteChoice
    cluster: IronCluster
    makespan_steps: int  # steps after rock finishes until all target_drills are placed & fueled
    total_ticks_est: int
    pre_gears: int
    pre_furnaces: int
    drill_steps: list[int]          # step when drill d (d=1..N-1) is placed
    furnace_steps: list[int]        # step when furnace f (f=1..N-1) is placed
    mine_steps: list[int]           # steps when hand-mining 1 iron-ore starts
    smelt_events: list[tuple[int, int]]  # (step, furnace_idx) when 1 hand-mined ore is put into furnace_idx
    gear_steps: list[int]           # steps when 1 iron-gear-wheel craft starts (after rock)
    furnace_craft_steps: list[int]  # steps when 1 stone-furnace craft starts (after rock)
    drill_craft_steps: list[int]    # steps when 1 burner-mining-drill craft starts (after rock)


def walk_ticks(start: Point, end: Point, speed: float = 0.15) -> int:
    """Exact ticks for the runner's diagonal-then-straight walk from `start` to `end`."""
    dx, dy = abs(end[0] - start[0]), abs(end[1] - start[1])
    dist = min(dx, dy) * math.sqrt(2.0) + abs(dx - dy)
    return math.ceil(dist / speed)


def route_ticks(sites: Sites, start: Point, end: Point, speed: float = 0.15) -> int:
    pts = [start, *sites.route(start, end)]
    return sum(walk_ticks(a, b, speed) for a, b in zip(pts, pts[1:]))


def find_iron_cluster(sites: Sites, seed_map: dict, prototypes: Prototypes, target_drills: int = 4) -> IronCluster:
    """Find `target_drills` iron drill+furnace slots reachable from one clear standing spot that can also hand-mine iron."""
    if len(sites.iron_slots) < target_drills:
        raise ValueError(f"need {target_drills} iron slots, only found {len(sites.iron_slots)}")
    reach = prototypes.character.reach_distance - REACH_MARGIN
    res_reach = prototypes.character.reach_resource_distance - RESOURCE_MARGIN
    drill_sel = prototypes.entities["burner-mining-drill"].selection_box
    furnace_sel = prototypes.entities["stone-furnace"].selection_box
    rock = sites.huge_rocks[0] if sites.huge_rocks else None
    rock_col = prototypes.entities["huge-rock"].collision_box if rock else None

    iron_tiles = [(math.floor(r["x"]), math.floor(r["y"])) for r in seed_map.get("resources", []) if r["name"] == "iron-ore"]
    iron_set = set(iron_tiles)

    # Candidate standing points: clear tile centres near the closest iron slots.
    candidates: set[Point] = set()
    for slot in sites.iron_slots[: min(len(sites.iron_slots), 10)]:
        cx, cy = math.floor(slot.stand[0]), math.floor(slot.stand[1])
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                pt = (cx + dx + 0.5, cy + dy + 0.5)
                if sites.clear(pt):
                    candidates.add(pt)

    best: tuple[tuple[int, float], IronCluster] | None = None
    for base in candidates:
        # Slots reachable from `base` (both drill and furnace boxes within reach).
        reachable = [
            s for s in sites.iron_slots
            if distance(base, at(drill_sel, s.drill)) <= reach
            and distance(base, at(furnace_sel, s.furnace)) <= reach
        ]
        if len(reachable) < target_drills:
            continue
        chosen = reachable[:target_drills]
        occupied = {t for s in chosen for t in (*footprint(s.drill), *footprint(s.furnace))}
        # Also make sure `base` itself isn't on an occupied tile.
        if (math.floor(base[0]), math.floor(base[1])) in occupied:
            continue
        # Find a clear iron-ore tile within resource reach of `base` (not covered by drills/furnaces).
        ore_candidates = [
            (tx + 0.5, ty + 0.5)
            for tx in range(math.floor(base[0]) - 3, math.floor(base[0]) + 4)
            for ty in range(math.floor(base[1]) - 3, math.floor(base[1]) + 4)
            if (tx, ty) in iron_set and (tx, ty) not in occupied
            and math.dist(base, (tx + 0.5, ty + 0.5)) <= res_reach
        ]
        if not ore_candidates:
            continue
        ore_tile = min(ore_candidates, key=lambda p: math.dist(base, p))
        rock_from_base = rock is not None and distance(base, at(rock_col, rock)) <= res_reach - 0.2
        # Prefer rock reachable from base (saves a whole walk leg + lets drill 0 run during rock mining!), then closest to spawn.
        score = (0 if rock_from_base else 1, math.dist(base, sites.spawn))
        if best is None or score < best[0]:
            best = (score, IronCluster(base=base, slots=chosen, ore_tile=ore_tile, rock=rock, rock_from_base=rock_from_base))

    if best is None:
        raise ValueError(f"could not find a single standing spot reaching {target_drills} iron slots and an iron-ore tile")
    cluster = best[1]
    # A huge-rock guarantees only 24 stone (amount_min=24); if we need more than 24 stone, grab the nearest
    # big-rock / big-sand-rock / second huge-rock (each guarantees >= 19 stone).
    if 10 * (target_drills - 1) > 24:
        stone_rocks = [
            (float(r["x"]), float(r["y"]))
            for r in seed_map.get("rocks", [])
            if r["name"] in ("big-rock", "big-sand-rock", "huge-rock")
            and (float(r["x"]), float(r["y"])) != cluster.rock
        ]
        if stone_rocks:
            extra = min(stone_rocks, key=lambda p: math.dist(p, cluster.base))
            cluster = IronCluster(
                base=cluster.base, slots=cluster.slots, ore_tile=cluster.ore_tile,
                rock=cluster.rock, rock_from_base=cluster.rock_from_base, extra_rock=extra,
            )
    return cluster


def loot_point(sites: Sites, wreck: Wreck, toward: Point, prototypes: Prototypes) -> Point:
    """A clear point within reach_distance of `wreck` on the side facing `toward`."""
    reach = prototypes.character.reach_distance - 1.0
    sel = prototypes.entities[wreck.name].selection_box
    box = at(sel, wreck.position)
    # Walk along the ray from wreck toward `toward` as far as reach allows.
    angle = math.atan2(toward[1] - wreck.position[1], toward[0] - wreck.position[0])
    for r in (reach, reach - 0.5, reach - 1.0, reach - 2.0, 5.0, 3.5):
        for k in range(16):
            a = angle + (-1) ** k * ((k + 1) // 2) * math.pi / 16
            pt = (round(wreck.position[0] + r * math.cos(a), 2), round(wreck.position[1] + r * math.sin(a), 2))
            if sites.clear(pt) and distance(pt, box) <= reach:
                return pt
    return approach(sites, wreck.position)


def enumerate_routes(sites: Sites, cluster: IronCluster, prototypes: Prototypes) -> list[RouteChoice]:
    """Enumerate optimal TSP routes for every subset of iron-bearing crash-site wrecks."""
    iron_wrecks = [w for w in sites.wrecks if w.items.get("iron-plate", 0) > 0]
    rock_stop = None if (cluster.rock is None or cluster.rock_from_base) else approach(sites, cluster.rock)
    dest = rock_stop or cluster.base
    speed = prototypes.character.running_speed

    # Precompute loot points biased toward midpoint of spawn and dest.
    mid = ((sites.spawn[0] + dest[0]) / 2, (sites.spawn[1] + dest[1]) / 2)
    lpts = {w.name: loot_point(sites, w, mid, prototypes) for w in iron_wrecks}

    # For each subset, keep the fastest permutation.
    best_by_plates: dict[int, RouteChoice] = {}
    for mask in range(1 << len(iron_wrecks)):
        subset = [iron_wrecks[i] for i in range(len(iron_wrecks)) if mask & (1 << i)]
        plates = sum(w.items["iron-plate"] for w in subset)
        best_order: RouteChoice | None = None
        for perm in itertools.permutations(subset):
            pts = [sites.spawn, *[lpts[w.name] for w in perm]]
            if rock_stop is not None:
                pts.append(rock_stop)
            pts.append(cluster.base)
            try:
                ticks = sum(route_ticks(sites, a, b, speed) for a, b in zip(pts, pts[1:]))
            except ValueError:
                continue
            ticks += len(perm)  # 1 tick per take
            choice = RouteChoice(
                wrecks=list(perm),
                loot_points=[lpts[w.name] for w in perm],
                rock_stop=rock_stop,
                walk_ticks_total=ticks,
                loot_plates=plates,
            )
            if best_order is None or choice.walk_ticks_total < best_order.walk_ticks_total:
                best_order = choice
        if best_order is not None:
            prev = best_by_plates.get(plates)
            if prev is None or best_order.walk_ticks_total < prev.walk_ticks_total:
                best_by_plates[plates] = best_order
    # Keep only Pareto-optimal routes (strictly more plates must cost strictly more walk ticks;
    # if a higher-plate route is faster or equal in walk time, drop the dominated lower-plate route).
    ordered = sorted(best_by_plates.values(), key=lambda r: -r.loot_plates)
    pareto: list[RouteChoice] = []
    min_walk = math.inf
    for r in ordered:
        if r.walk_ticks_total < min_walk:
            pareto.append(r)
            min_walk = r.walk_ticks_total
    return list(reversed(pareto))


def solve_schedule(
    route: RouteChoice,
    cluster: IronCluster,
    target_drills: int = 4,
    horizon: int = 200,
) -> ScheduleResult:
    """Solve the exact post-rock burner ramp-up schedule with OR-Tools CP-SAT."""
    n_new = target_drills - 1
    assert n_new >= 1

    # While mining the huge rock (360 ticks = 60 steps), we can pre-craft gears from looted plates!
    # Also if rock_stop is None (rock mined at base), drill 0 runs on our starting 1 wood during the 360-tick rock mine!
    pre_gears = min(route.loot_plates // 2, 3 * n_new)
    start_plates = route.loot_plates - 2 * pre_gears
    # If rock was mined BEFORE arriving at base (rock_stop is not None), we also have stone during the walk from rock to base,
    # so we could pre-craft furnaces; for simplicity and exactness, craft furnaces once stone is in hand (at t=0 after rock).
    pre_furnaces = 0

    # Drill 0 automatic plate arrivals at step t >= 0 (after rock finishes):
    # - If rock_from_base: drill 0 + furnace 0 placed before rock mine; 1 wood in drill 0 runs for 360 ticks:
    #   ore 1 enters furnace 0 at -120 ticks -> furnace 0 fuelled at t=0 -> plate 1 ready at t = 32!
    #   ore 2 enters furnace 0 at +120 ticks (t = 20), waits for ore 1 -> starts at t = 32 -> plate 2 ready at t = 64!
    #   ore k (k >= 3) enters at t = 20 + 40*(k-2) -> plate k ready at t = 20 + 40*(k-2) + 32!
    # - Else (rock mined elsewhere): drill 0 + furnace 0 placed & fuelled at t = 0:
    #   ore k (k >= 1) enters at t = 40*k -> plate k ready at t = 40*k + 32!
    drill0_plates = [0] * horizon
    if cluster.rock_from_base:
        if D_SMELT < horizon:
            drill0_plates[D_SMELT] += 1
        if 2 * D_SMELT < horizon:
            drill0_plates[2 * D_SMELT] += 1
        k = 3
        while True:
            t_arr = (120 // DT) + D_DRILL_ORE * (k - 2) + D_SMELT
            if t_arr >= horizon:
                break
            drill0_plates[t_arr] += 1
            k += 1
    else:
        k = 1
        while True:
            t_arr = D_DRILL_ORE * k + D_SMELT
            if t_arr >= horizon:
                break
            drill0_plates[t_arr] += 1
            k += 1

    model = cp_model.CpModel()

    # Crafting queue variables (at most 1 item crafting at any step t).
    start_gear = [model.new_bool_var(f"gear_{t}") for t in range(horizon)]
    start_furnace = [model.new_bool_var(f"furn_{t}") for t in range(horizon)]
    start_drill = [model.new_bool_var(f"drill_{t}") for t in range(horizon)]

    # Hand-mining iron ore (at most 1 ore being hand-mined at any step t).
    start_mine = [model.new_bool_var(f"mine_{t}") for t in range(horizon)]

    # Placement of furnaces f = 1..n_new (for slots 1..n_new) and drills d = 1..n_new.
    place_furnace = [[model.new_bool_var(f"pf_{f}_{t}") for t in range(horizon)] for f in range(n_new)]
    place_drill = [[model.new_bool_var(f"pd_{d}_{t}") for t in range(horizon)] for d in range(n_new)]

    # Hand-fed smelting in furnaces f = 1..n_new (only before drill f is placed on furnace f!).
    start_smelt = [[model.new_bool_var(f"smelt_{f}_{t}") for t in range(horizon)] for f in range(n_new)]

    # Each new furnace and drill is placed exactly once.
    for f in range(n_new):
        model.add(sum(place_furnace[f]) == 1)
    for d in range(n_new):
        model.add(sum(place_drill[d]) == 1)

    # Symmetry breaking on furnace and drill placement times.
    t_furnace = [sum(t * place_furnace[f][t] for t in range(horizon)) for f in range(n_new)]
    t_drill = [sum(t * place_drill[d][t] for t in range(horizon)) for d in range(n_new)]
    for i in range(n_new - 1):
        model.add(t_furnace[i] <= t_furnace[i + 1])
        model.add(t_drill[i] <= t_drill[i + 1])
    for d in range(n_new):
        model.add(t_furnace[d] <= t_drill[d])

    # Single hand-crafting queue non-overlap.
    for t in range(horizon):
        active_craft = (
            [start_gear[s] for s in range(max(0, t - D_GEAR + 1), t + 1)]
            + [start_furnace[s] for s in range(max(0, t - D_FURNACE + 1), t + 1)]
            + [start_drill[s] for s in range(max(0, t - D_DRILL + 1), t + 1)]
        )
        model.add(sum(active_craft) <= 1)

    # Single hand-mining non-overlap.
    for t in range(horizon):
        model.add(sum(start_mine[s] for s in range(max(0, t - D_HAND_MINE + 1), t + 1)) <= 1)

    # Furnace non-overlap & validity (furnace f must be built, and drill f must not be placed before smelt finishes).
    for f in range(n_new):
        built_prefix = [model.new_bool_var(f"bf_{f}_{t}") for t in range(horizon)]
        drill_prefix = [model.new_bool_var(f"dp_{f}_{t}") for t in range(horizon)]
        model.add(built_prefix[0] == place_furnace[f][0])
        model.add(drill_prefix[0] == place_drill[f][0])
        for t in range(1, horizon):
            model.add(built_prefix[t] == built_prefix[t - 1] + place_furnace[f][t])
            model.add(drill_prefix[t] == drill_prefix[t - 1] + place_drill[f][t])
        for t in range(horizon):
            model.add(sum(start_smelt[f][s] for s in range(max(0, t - D_SMELT + 1), t + 1)) <= 1)
            model.add(start_smelt[f][t] <= built_prefix[t])
            # Do not hand-smelt in furnace f if drill f is placed at or before smelt finishes (t + D_SMELT - 1).
            end_t = min(horizon - 1, t + D_SMELT - 1)
            model.add(start_smelt[f][t] + drill_prefix[end_t] <= 1)

    # Exact total craft counts: we need `3 * n_new - pre_gears` gears, `2 * n_new - pre_furnaces` furnaces
    # (1 per new slot + 1 consumed per new drill), and `n_new` drills.
    model.add(sum(start_gear) == 3 * n_new - pre_gears)
    model.add(sum(start_furnace) == 2 * n_new - pre_furnaces)
    model.add(sum(start_drill) == n_new)

    # O(H) inventory state variables (each transition constraint has O(1) terms!).
    max_plates = 9 * n_new + 30
    ore_inv = [model.new_int_var(0, 30, f"ore_{t}") for t in range(horizon)]
    plate_inv = [model.new_int_var(0, max_plates, f"plate_{t}") for t in range(horizon)]
    gear_inv = [model.new_int_var(0, 3 * n_new + 2, f"gear_inv_{t}") for t in range(horizon)]
    furnace_inv = [model.new_int_var(0, 2 * n_new + 2, f"furn_inv_{t}") for t in range(horizon)]
    drill_inv = [model.new_int_var(0, n_new + 1, f"drill_inv_{t}") for t in range(horizon)]

    for t in range(horizon):
        prev_ore = 0 if t == 0 else ore_inv[t - 1]
        prev_plate = start_plates if t == 0 else plate_inv[t - 1]
        prev_gear = pre_gears if t == 0 else gear_inv[t - 1]
        prev_furn = pre_furnaces if t == 0 else furnace_inv[t - 1]
        prev_drill = 0 if t == 0 else drill_inv[t - 1]

        ore_gain = start_mine[t - D_HAND_MINE] if t >= D_HAND_MINE else 0
        gear_gain = start_gear[t - D_GEAR] if t >= D_GEAR else 0
        furn_gain = start_furnace[t - D_FURNACE] if t >= D_FURNACE else 0
        drill_gain = start_drill[t - D_DRILL] if t >= D_DRILL else 0

        # Plates arriving at step t: drill 0 + hand-fed furnaces + newly placed drills
        plate_terms: list = []
        if drill0_plates[t]:
            plate_terms.append(drill0_plates[t])
        if t >= D_SMELT:
            plate_terms.extend(start_smelt[f][t - D_SMELT] for f in range(n_new))
        k = 1
        while t - D_DRILL_ORE * k - D_SMELT >= 0:
            src_t = t - D_DRILL_ORE * k - D_SMELT
            plate_terms.extend(place_drill[d][src_t] for d in range(n_new))
            k += 1

        model.add(ore_inv[t] == prev_ore + ore_gain - sum(start_smelt[f][t] for f in range(n_new)))
        model.add(plate_inv[t] == prev_plate + sum(plate_terms) - 2 * start_gear[t] - 3 * start_drill[t])
        model.add(gear_inv[t] == prev_gear + gear_gain - 3 * start_drill[t])
        model.add(furnace_inv[t] == prev_furn + furn_gain - start_drill[t] - sum(place_furnace[f][t] for f in range(n_new)))
        model.add(drill_inv[t] == prev_drill + drill_gain - sum(place_drill[d][t] for d in range(n_new)))

    makespan = model.new_int_var(0, horizon - 1, "makespan")
    model.add(makespan == t_drill[n_new - 1])
    # Primary: minimize makespan; tiny secondary tie-breakers: earlier drills, fewer hand-mines.
    model.minimize(makespan * 10000 + sum(t_drill) * 10 + sum(start_mine))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 3.0
    solver.parameters.num_workers = 8
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT could not find a burner schedule (status={solver.status_name(status)})")

    ms = int(solver.value(makespan))
    total_ticks_est = route.walk_ticks_total + ROCK_TICKS + ms * DT
    return ScheduleResult(
        route=route,
        cluster=cluster,
        makespan_steps=ms,
        total_ticks_est=total_ticks_est,
        pre_gears=pre_gears,
        pre_furnaces=pre_furnaces,
        drill_steps=[int(solver.value(t_drill[d])) for d in range(n_new)],
        furnace_steps=[int(solver.value(t_furnace[f])) for f in range(n_new)],
        mine_steps=[t for t in range(horizon) if solver.value(start_mine[t])],
        smelt_events=[(t, f) for t in range(horizon) for f in range(n_new) if solver.value(start_smelt[f][t])],
        gear_steps=[t for t in range(horizon) if solver.value(start_gear[t])],
        furnace_craft_steps=[t for t in range(horizon) if solver.value(start_furnace[t])],
        drill_craft_steps=[t for t in range(horizon) if solver.value(start_drill[t])],
    )


def optimize_burner_opening(
    seed_map: dict,
    prototypes: Prototypes,
    target_drills: int = 4,
) -> tuple[Sites, ScheduleResult]:
    """Find the globally fastest (route, schedule) pair for `target_drills` iron drills + furnaces."""
    sites = extract_sites(seed_map, prototypes)
    cluster = find_iron_cluster(sites, seed_map, prototypes, target_drills)
    routes = enumerate_routes(sites, cluster, prototypes)
    best: ScheduleResult | None = None
    # Iterate highest-plate routes first so their tight total_ticks_est shrinks the horizon for lower-plate routes.
    for route in reversed(routes):
        horizon = 160
        if best is not None:
            budget = (best.total_ticks_est - route.walk_ticks_total - ROCK_TICKS) // DT
            if budget <= 10:
                continue
            horizon = min(horizon, budget + 2)
        try:
            res = solve_schedule(route, cluster, target_drills, horizon=horizon)
        except RuntimeError:
            continue
        if best is None or res.total_ticks_est < best.total_ticks_est:
            best = res
    if best is None:
        raise RuntimeError("CP-SAT could not find a burner schedule for any route")
    return sites, best


def compile_burner_plan(
    sites: Sites,
    sched: ScheduleResult,
    map_gen_settings: dict | None = None,
    target_drills: int = 4,
) -> Plan:
    """Compile a solved CP-SAT ScheduleResult into an exact, warning-free TAS Plan."""
    cluster = sched.cluster
    route = sched.route
    slots = cluster.slots
    steps: list[Step] = []

    def walk(start: Point, end: Point, comment: str) -> Point:
        for x, y in sites.route(start, end):
            steps.append(Step("walk", x=x, y=y, comment=comment if (x, y) == end else "Walk around obstacles"))
        return end

    # 1. Opening route: loot selected crash-site wrecks.
    pos = sites.spawn
    for wreck, pt in zip(route.wrecks, route.loot_points):
        pos = walk(pos, pt, f"Walk to {wreck.name} ({wreck.items['iron-plate']} iron plates)")
        steps.append(Step("take", x=wreck.position[0], y=wreck.position[1], item="iron-plate",
                          amount=wreck.items["iron-plate"], inventory="chest",
                          comment=f"Loot {wreck.items['iron-plate']} iron plates from crash site"))

    # Pre-craft gears from looted plates while walking/mining the huge rock!
    if sched.pre_gears > 0:
        steps.append(Step("craft", recipe="iron-gear-wheel", amount=sched.pre_gears,
                          comment=f"Pre-craft {sched.pre_gears} gears while moving/mining"))

    # 2. Secondary stone rock (if needed for guaranteed stone >= 10*(target_drills-1)) + huge rock & arrival at base.
    coal_each = max(1, 24 // (2 * target_drills))  # <= 24 coal total (100% guaranteed from huge-rock)
    if cluster.extra_rock is not None:
        extra_stop = approach(sites, cluster.extra_rock)
        pos = walk(pos, extra_stop, "Walk to nearby stone rock for guaranteed stone")
        steps.append(Step("mine", x=cluster.extra_rock[0], y=cluster.extra_rock[1], amount=1,
                          comment="Mine stone rock (+20 guaranteed stone)"))

    assert cluster.rock is not None, "burner opening expects a huge rock"
    if cluster.rock_from_base:
        pos = walk(pos, cluster.base, "Walk to iron base (reaches all drills, furnaces & huge rock)")
        # Start drill 0 on 1 wood BEFORE mining the huge rock so it mines ore #1 in parallel!
        steps.append(Step("build", x=slots[0].drill[0], y=slots[0].drill[1], item="burner-mining-drill",
                          direction=slots[0].direction, comment="Place drill 1 on iron"))
        steps.append(Step("build", x=slots[0].furnace[0], y=slots[0].furnace[1], item="stone-furnace",
                          comment="Place furnace 1 at drill 1 output"))
        steps.append(Step("put", x=slots[0].drill[0], y=slots[0].drill[1], item="wood", amount=1,
                          inventory="fuel", comment="Fuel drill 1 with starting wood during rock mine"))
        steps.append(Step("mine", x=cluster.rock[0], y=cluster.rock[1], amount=1,
                          comment="Mine huge rock (24-50 stone + 24-50 coal) while drill 1 runs"))
        # Immediately fuel furnace 0 + top up drill 0 with coal.
        steps.append(Step("put", x=slots[0].furnace[0], y=slots[0].furnace[1], item="coal", amount=coal_each,
                          inventory="fuel", comment="Fuel furnace 1 with coal"))
        steps.append(Step("put", x=slots[0].drill[0], y=slots[0].drill[1], item="coal", amount=coal_each,
                          inventory="fuel", comment="Top up drill 1 with coal"))
    else:
        assert route.rock_stop is not None
        pos = walk(pos, route.rock_stop, "Walk to huge rock")
        steps.append(Step("mine", x=cluster.rock[0], y=cluster.rock[1], amount=1,
                          comment="Mine huge rock (24-50 stone + 24-50 coal)"))
        pos = walk(pos, cluster.base, "Walk to iron base")
        steps.append(Step("build", x=slots[0].drill[0], y=slots[0].drill[1], item="burner-mining-drill",
                          direction=slots[0].direction, comment="Place drill 1 on iron"))
        steps.append(Step("build", x=slots[0].furnace[0], y=slots[0].furnace[1], item="stone-furnace",
                          comment="Place furnace 1 at drill 1 output"))
        steps.append(Step("put", x=slots[0].drill[0], y=slots[0].drill[1], item="coal", amount=coal_each,
                          inventory="fuel", comment="Fuel drill 1 with coal"))
        steps.append(Step("put", x=slots[0].furnace[0], y=slots[0].furnace[1], item="coal", amount=coal_each,
                          inventory="fuel", comment="Fuel furnace 1 with coal"))

    # 3. Post-rock event-driven compilation from the CP-SAT schedule.
    # Track exact ticks (with a small safety margin for 1-tick step overhead) so every take/craft/build succeeds cleanly.
    n_new = target_drills - 1
    # Map each step t -> list of actions scheduled at t.
    # Remember: CP-SAT steps are in units of DT = 6 ticks.
    # When we hand-mine at step t, `mine` takes 120 ticks (= 20 steps) and blocks the runner for those 120 ticks!
    # So any non-mining actions scheduled during (t, t+20) are simply shifted to right before or right after the mine!
    # Even cleaner: we simulate real tick `now` and furnace plate availability directly while executing CP-SAT's event order.

    # Build chronological event list (tick, priority, kind, payload)
    # Priority order at same tick: take_plates (0) < put_ore (1) < build_furnace (2) < build_drill (3) < craft (4) < mine (5)
    events: list[tuple[int, int, str, object]] = []

    # Plate production events (from drill 0, hand-fed smelts, and new drills)
    if cluster.rock_from_base:
        events.append((D_SMELT * DT, 0, "plate_ready", 0))
        events.append((2 * D_SMELT * DT, 0, "plate_ready", 0))
        k = 3
        while True:
            t_arr = ((120 // DT) + D_DRILL_ORE * (k - 2) + D_SMELT) * DT
            if t_arr > (sched.makespan_steps + 2) * DT:
                break
            events.append((t_arr, 0, "plate_ready", 0))
            k += 1
    else:
        k = 1
        while True:
            t_arr = (D_DRILL_ORE * k + D_SMELT) * DT
            if t_arr > (sched.makespan_steps + 2) * DT:
                break
            events.append((t_arr, 0, "plate_ready", 0))
            k += 1

    for d_idx, t_d in enumerate(sched.drill_steps):
        k = 1
        while True:
            t_arr = (t_d + D_DRILL_ORE * k + D_SMELT) * DT
            if t_arr > (sched.makespan_steps + 2) * DT:
                break
            events.append((t_arr, 0, "plate_ready", d_idx + 1))
            k += 1

    for t_s, f_idx in sched.smelt_events:
        events.append((t_s * DT, 1, "put_ore", f_idx + 1))
        events.append(((t_s + D_SMELT) * DT, 0, "plate_ready", f_idx + 1))

    for f_idx, t_f in enumerate(sched.furnace_steps):
        events.append((t_f * DT, 2, "build_furnace", f_idx + 1))

    for d_idx, t_d in enumerate(sched.drill_steps):
        events.append((t_d * DT, 3, "build_drill", d_idx + 1))

    for t_c in sched.furnace_craft_steps:
        events.append((t_c * DT, 4, "craft", "stone-furnace"))
    for t_c in sched.gear_steps:
        events.append((t_c * DT, 4, "craft", "iron-gear-wheel"))
    for t_c in sched.drill_craft_steps:
        events.append((t_c * DT, 4, "craft", "burner-mining-drill"))
    for t_m in sched.mine_steps:
        events.append((t_m * DT, 5, "mine_ore", None))

    events.sort(key=lambda e: (e[0], e[1]))

    # Track real tick `now` and pending plates in each furnace; only take plates when needed or ready,
    # and never issue `take` before the plate has actually finished smelting (with +6 tick safety buffer).
    now = 0
    SAFETY = 12  # ticks of buffer on furnace plate readiness and craft finishes
    furnace_ready: dict[int, list[int]] = {i: [] for i in range(target_drills)}
    craft_queue_end = 0  # approximate tick when hand-crafting queue finishes
    furnaces_built_set = {0}
    drills_built_count = 1

    # Actually, let's track when each furnace's plates become ready from the real ticks we build/feed them!
    def advance_to(target_tick: int):
        nonlocal now
        if target_tick > now:
            steps.append(Step("wait", ticks=target_tick - now))
            now = target_tick

    def harvest_ready_plates():
        nonlocal now
        for f_idx in range(target_drills):
            ready = [t for t in furnace_ready[f_idx] if t <= now]
            if ready:
                furnace_ready[f_idx] = [t for t in furnace_ready[f_idx] if t > now]
                fpos = slots[f_idx].furnace
                steps.append(Step("take", x=fpos[0], y=fpos[1], item="iron-plate", amount=len(ready),
                                  inventory="output", comment=f"Take {len(ready)} iron plate(s) from furnace {f_idx + 1}"))
                now += 1

    # Seed drill 0's real plate arrival ticks.
    if cluster.rock_from_base:
        furnace_ready[0].append(D_SMELT * DT + SAFETY)
        furnace_ready[0].append(2 * D_SMELT * DT + SAFETY)
        for k in range(3, 20):
            furnace_ready[0].append(((120 // DT) + D_DRILL_ORE * (k - 2) + D_SMELT) * DT + SAFETY)
    else:
        for k in range(1, 20):
            furnace_ready[0].append((D_DRILL_ORE * k + D_SMELT) * DT + SAFETY)

    # Track our simulated inventory so we wait for plates/crafts cleanly before spending them.
    inv_plates = route.loot_plates - 2 * sched.pre_gears
    inv_gears = sched.pre_gears
    inv_furnaces = 0
    inv_drills = 0
    inv_ore = 0
    # Track completion ticks of in-flight crafts
    pending_gears: list[int] = []
    pending_furnaces: list[int] = []
    pending_drills: list[int] = []

    def sync_crafts():
        nonlocal inv_gears, inv_furnaces, inv_drills
        while pending_gears and pending_gears[0] <= now:
            pending_gears.pop(0)
            inv_gears += 1
        while pending_furnaces and pending_furnaces[0] <= now:
            pending_furnaces.pop(0)
            inv_furnaces += 1
        while pending_drills and pending_drills[0] <= now:
            pending_drills.pop(0)
            inv_drills += 1

    def ensure_plates(need: int):
        nonlocal now, inv_plates
        while inv_plates < need:
            # First harvest anything already ready
            before = inv_plates
            for f_idx in range(target_drills):
                ready = [t for t in furnace_ready[f_idx] if t <= now]
                if ready:
                    furnace_ready[f_idx] = [t for t in furnace_ready[f_idx] if t > now]
                    fpos = slots[f_idx].furnace
                    steps.append(Step("take", x=fpos[0], y=fpos[1], item="iron-plate", amount=len(ready),
                                      inventory="output", comment=f"Take {len(ready)} iron plate(s) from furnace {f_idx + 1}"))
                    inv_plates += len(ready)
                    now += 1
            if inv_plates >= need:
                return
            # Otherwise wait for the earliest upcoming plate across all furnaces
            upcoming = [t for ts in furnace_ready.values() for t in ts]
            if not upcoming:
                raise RuntimeError(f"starved for iron-plate (need {need}, have {inv_plates})")
            advance_to(min(upcoming))

    def ensure_item(pending: list[int], have_attr: str, need: int = 1):
        while True:
            sync_crafts()
            have = {"gears": inv_gears, "furnaces": inv_furnaces, "drills": inv_drills}[have_attr]
            if have >= need:
                return
            if not pending:
                raise RuntimeError(f"no pending {have_attr} to wait for (need {need}, have {have})")
            advance_to(pending[0])

    # Execute only the action events (plate_ready is tracked dynamically via furnace_ready!)
    action_events = [e for e in events if e[2] != "plate_ready"]
    for ev_tick, _, kind, payload in action_events:
        sync_crafts()
        if kind == "mine_ore":
            # Only hand-mine if we still have drills left to craft!
            if drills_built_count >= target_drills:
                continue
            steps.append(Step("mine", x=cluster.ore_tile[0], y=cluster.ore_tile[1], amount=1,
                              comment="Hand-mine 1 iron ore"))
            now += D_HAND_MINE * DT
            inv_ore += 1
            sync_crafts()

        elif kind == "put_ore":
            f_idx = int(payload)
            if f_idx not in furnaces_built_set or inv_ore < 1:
                continue
            fpos = slots[f_idx].furnace
            steps.append(Step("put", x=fpos[0], y=fpos[1], item="iron-ore", amount=1,
                              inventory="input", comment=f"Feed 1 iron ore into furnace {f_idx + 1}"))
            inv_ore -= 1
            now += 1
            # Schedule when this hand-fed ore finishes smelting (non-overlapping on furnace f_idx)
            prev_finish = max(furnace_ready[f_idx], default=now)
            smelt_start = max(now, prev_finish - SAFETY)
            furnace_ready[f_idx].append(smelt_start + D_SMELT * DT + SAFETY)

        elif kind == "craft":
            recipe = str(payload)
            if recipe == "stone-furnace":
                steps.append(Step("craft", recipe="stone-furnace", amount=1, comment="Craft stone furnace"))
                now += 1
                craft_queue_end = max(craft_queue_end, now) + D_FURNACE * DT
                pending_furnaces.append(craft_queue_end + SAFETY)
            elif recipe == "iron-gear-wheel":
                ensure_plates(2)
                steps.append(Step("craft", recipe="iron-gear-wheel", amount=1, comment="Craft iron gear"))
                inv_plates -= 2
                now += 1
                craft_queue_end = max(craft_queue_end, now) + D_GEAR * DT
                pending_gears.append(craft_queue_end + SAFETY)
            elif recipe == "burner-mining-drill":
                ensure_plates(3)
                ensure_item(pending_gears, "gears", 3)
                ensure_item(pending_furnaces, "furnaces", 1)
                steps.append(Step("craft", recipe="burner-mining-drill", amount=1, comment="Craft burner mining drill"))
                inv_plates -= 3
                inv_gears -= 3
                inv_furnaces -= 1
                now += 1
                craft_queue_end = max(craft_queue_end, now) + D_DRILL * DT
                pending_drills.append(craft_queue_end + SAFETY)

        elif kind == "build_furnace":
            f_idx = int(payload)
            if inv_furnaces < 1:
                ensure_item(pending_furnaces, "furnaces")
            fpos = slots[f_idx].furnace
            steps.append(Step("build", x=fpos[0], y=fpos[1], item="stone-furnace",
                              comment=f"Place furnace {f_idx + 1}"))
            inv_furnaces -= 1
            now += 1
            steps.append(Step("put", x=fpos[0], y=fpos[1], item="coal", amount=coal_each, inventory="fuel",
                              comment=f"Fuel furnace {f_idx + 1} with coal"))
            now += 1
            furnaces_built_set.add(f_idx)

        elif kind == "build_drill":
            d_idx = int(payload)
            if inv_drills < 1:
                ensure_item(pending_drills, "drills")
            slot = slots[d_idx]
            steps.append(Step("build", x=slot.drill[0], y=slot.drill[1], item="burner-mining-drill",
                              direction=slot.direction, comment=f"Place drill {d_idx + 1} on iron"))
            inv_drills -= 1
            now += 1
            steps.append(Step("put", x=slot.drill[0], y=slot.drill[1], item="coal", amount=coal_each, inventory="fuel",
                              comment=f"Fuel drill {d_idx + 1} with coal"))
            now += 1
            drills_built_count += 1
            # Schedule this drill's automatic plate outputs!
            for k in range(1, 20):
                furnace_ready[d_idx].append(now + (D_DRILL_ORE * k + D_SMELT) * DT + SAFETY)

    steps.append(Step("pause", comment=f"Milestone 0 complete: {target_drills} iron drills & furnaces running"))
    return Plan(
        goal=f"milestone0-{target_drills}-drills",
        seed=sites.seed,
        map_gen_settings=map_gen_settings,
        steps=steps,
    )


def build_burner_plan(
    seed_map: dict,
    prototypes: Prototypes,
    map_gen_settings: dict | None = None,
    target_drills: int = 4,
) -> tuple[Plan, ScheduleResult]:
    sites, sched = optimize_burner_opening(seed_map, prototypes, target_drills)
    plan = compile_burner_plan(sites, sched, map_gen_settings, target_drills)
    return plan, sched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.burner", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    parser.add_argument("--seed-map", type=Path, help="reuse an existing seed-map JSON instead of running seed-inspector")
    parser.add_argument("--drills", type=int, default=4, help="target number of iron burner mining drills (default: 4)")
    parser.add_argument("--out", type=Path, help="write the plan JSON here")
    parser.add_argument("--verify", action="store_true", help="run the plan in headless Factorio and print a summary")
    args = parser.parse_args(argv)

    def command():
        from tastorio.exporter import run_plan_headless
        from tools.headless import inspect_seed
        settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8")) if args.map_gen_settings else None
        prototypes = Prototypes.load()
        if args.seed_map:
            seed_map = json.loads(args.seed_map.read_text(encoding="utf-8"))
        else:
            seed_map = inspect_seed(args.seed, radius=96, map_gen_settings=settings)
        plan, sched = build_burner_plan(seed_map, prototypes, settings, target_drills=args.drills)
        diagnostics = validate_plan(plan, prototypes, seed_map)
        for d in diagnostics:
            print(f"step {d.step_index} {d.severity} {d.code}: {d.message}")
        if any(d.severity == "error" for d in diagnostics):
            fail("plan failed validation")
        print(
            f"Solved {args.drills}-drill opening: {len(sched.route.wrecks)} wrecks ({sched.route.loot_plates} plates), "
            f"{len(sched.mine_steps)} hand-mined ore, est {sched.total_ticks_est} ticks "
            f"({sched.total_ticks_est / 60:.1f}s), {len(plan.steps)} steps"
        )
        if args.out:
            plan.save(args.out)
            print(args.out)
        if args.verify:
            res = run_plan_headless(plan, VERIFY_TICKS, prototypes)
            print(json.dumps(res.summary(), indent=1))

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
