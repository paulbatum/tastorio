"""Option C two-level hybrid schedule optimizer for Milestone 1 (Steel Axe%).

Level 1: Generates a small candidate set of macro configurations (iron/copper/lab/steel-furnace counts, rocks-only vs
stone drills) from the seed's sites.

Level 2: For each macro candidate, runs beam search over atomic macro-tasks executed on the fast,
cloneable `SimState(record_steps=False)` simulator with cached routing, then replays the winning
task sequence once with `record_steps=True` to emit the verified `Plan`.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass

from tastorio.baseline import approach
from tastorio.blocks import (
    CoalLoop,
    EntityPlacement,
    FurnaceRow,
    PowerLabBlock,
    drill_output,
    find_coal_loop,
    find_furnace_row,
    find_power_lab_block,
    occupied,
)
from tastorio.burner import loot_point
from tastorio.prototypes import Prototypes
from tastorio.sim import RouteCache, SimState, StoneDrillState
from tastorio.sites import DrillFurnaceSlot, Point, Sites, Tile, Wreck, extract_sites, footprint
from tastorio.steps import Plan
from tastorio.validator import at, distance

BOILER_COAL_TICKS = 600  # conservative boiler burn ticks per coal under lab+assembler load
RED_CRAFT_TICKS = 333  # hand-craft ticks per red science including its gear (301 + 32)
RED_LAB_TICKS = 300  # steel-processing lab ticks per red science
NEAR_ROCK = 65  # rocks farther than this from spawn are not worth an opening detour
# Entity mining ticks: minable time / character mining speed (the runner's `mine` ends when the entity is gone).
HUGE_ROCK_TICKS = 360
BIG_ROCK_TICKS = 240
TREE_TICKS = 60
HANDMINE_MIN_ORE = 250  # hand-mining tiles must hold more ore than any schedule mines from one (stone: <= 180)


@dataclass(frozen=True)
class ScheduleConfig:
    """Macro buildout configuration evaluated by the Level-2 schedule search."""
    n_iron_drills: int
    n_copper_drills: int
    n_coal_drills: int
    n_stone_drills: int
    n_labs: int
    n_assemblers: int
    use_automation: bool
    n_steel_furnaces: int


@dataclass(frozen=True)
class SteelAxeLayout:
    """Precomputed non-overlapping geometric blocks and resource targets for a seed + ScheduleConfig."""
    sites: Sites
    sites_after: Sites
    route_cache: RouteCache
    iron_slots: tuple[DrillFurnaceSlot, ...]
    copper_slots: tuple[DrillFurnaceSlot, ...]
    stone_slots: tuple[DrillFurnaceSlot, ...]
    coal_loop: CoalLoop
    power_block: PowerLabBlock
    steel_row: FurnaceRow
    iron_wrecks: tuple[Wreck, ...]
    huge_rocks: tuple[Point, ...]
    big_rocks: tuple[Point, ...]
    handmine_ore: tuple[Point, Point] | None  # (stand, ore_tile) for early iron hand-mining
    handmine_coal: tuple[Point, Point] | None  # (stand, ore_tile) for opening coal without huge rocks
    handmine_stone: tuple[Point, Point] | None  # (stand, ore_tile) for stone without rocks
    poles_crafts: int
    need_wood: int


# ---------------------------------------------------------------------------
# Atomic Macro-Tasks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LootWrecks:
    count: int

@dataclass(frozen=True)
class MineHugeRock:
    idx: int

@dataclass(frozen=True)
class MineBigRock:
    idx: int

@dataclass(frozen=True)
class ChopTree:
    pass

@dataclass(frozen=True)
class PlaceIronSmelters:
    count: int
    initial_coal: int = 5

@dataclass(frozen=True)
class HandmineIron:
    count: int

@dataclass(frozen=True)
class MineOre:
    """Hand-mine `count` coal or stone ore (no-huge-rock openings)."""
    item: str
    count: int

@dataclass(frozen=True)
class BuildCoalLoop:
    pass

@dataclass(frozen=True)
class BuildStoneDrills:
    count: int

@dataclass(frozen=True)
class PlaceCopperSmelters:
    count: int
    initial_coal: int = 6

@dataclass(frozen=True)
class BuildPowerAndLabs:
    pass

@dataclass(frozen=True)
class RunAutomationAndAssemblers:
    pass

@dataclass(frozen=True)
class CollectAssemblersAndLoadLabs:
    pass

@dataclass(frozen=True)
class QueueRedScience:
    """Harvest plates and queue `batch` hand-crafted red science; crafting overlaps whatever comes next."""
    batch: int

@dataclass(frozen=True)
class LoadRedScience:
    """Walk to the labs and load queued red science: all of it (`wait_all`) or only what is crafted on arrival."""
    wait_all: bool

@dataclass(frozen=True)
class StockpileSteelIron:
    """Harvest the 250 iron plates for steel ahead of the final lab load."""

@dataclass(frozen=True)
class BuildSteelRow:
    pass

@dataclass(frozen=True)
class SmeltSteelAndFinish:
    pass


Task = (
    LootWrecks
    | MineHugeRock
    | MineBigRock
    | ChopTree
    | PlaceIronSmelters
    | HandmineIron
    | MineOre
    | BuildCoalLoop
    | BuildStoneDrills
    | PlaceCopperSmelters
    | BuildPowerAndLabs
    | RunAutomationAndAssemblers
    | CollectAssemblersAndLoadLabs
    | QueueRedScience
    | LoadRedScience
    | StockpileSteelIron
    | BuildSteelRow
    | SmeltSteelAndFinish
)


@dataclass(frozen=True)
class _Progress:
    wrecks_done: bool = False
    wrecks_looted: int = 0
    huge_mined: frozenset[int] = frozenset()
    big_mined: frozenset[int] = frozenset()
    used_trees: frozenset[Point] = frozenset()
    handmined: bool = False
    coal_mined: int = 0
    stone_mined: int = 0
    iron_built: int = 0
    coal_built: bool = False
    stone_built: int = 0
    copper_built: int = 0
    power_built: bool = False
    auto_started: bool = False
    red_queued: int = 0
    red_loaded: int = 0
    steel_iron: bool = False
    steel_row_built: bool = False
    done: bool = False

    def key(self) -> tuple:
        return (
            self.wrecks_done,
            self.wrecks_looted,
            len(self.huge_mined),
            len(self.big_mined),
            len(self.used_trees),
            self.handmined,
            self.coal_mined,
            self.stone_mined,
            self.iron_built,
            self.coal_built,
            self.stone_built,
            self.copper_built,
            self.power_built,
            self.auto_started,
            self.red_queued,
            self.red_loaded,
            self.steel_iron,
            self.steel_row_built,
            self.done,
        )


@dataclass(frozen=True)
class ScheduleSearchResult:
    config: ScheduleConfig
    layout: SteelAxeLayout
    tasks: tuple[Task, ...]
    est_ticks: int
    candidates_evaluated: int
    states_expanded: int


# ---------------------------------------------------------------------------
# Layout extraction
# ---------------------------------------------------------------------------

def _safe_stand(sites_after: Sites, slot: DrillFurnaceSlot, prototypes: Prototypes) -> Point:
    """Return `slot.stand` if it stays connected to spawn after all buildings are placed, else a nearby connected stand."""
    limit = prototypes.character.reach_distance - 0.8

    def connected(pt: Point) -> bool:
        if not sites_after.clear(pt):
            return False
        if math.dist(pt, slot.drill) > limit or math.dist(pt, slot.furnace) > limit:
            return False
        try:
            sites_after.route(pt, sites_after.spawn)
            return True
        except ValueError:
            return False

    if connected(slot.stand):
        return slot.stand
    cx, cy = math.floor(slot.drill[0]), math.floor(slot.drill[1])
    cands = sorted(
        ((cx + dx + 0.5, cy + dy + 0.5) for dx in range(-9, 10) for dy in range(-9, 10)),
        key=lambda p: math.dist(p, sites_after.spawn),
    )
    for pt in cands:
        if connected(pt):
            return pt
    return slot.stand


_REACHABLE: dict[tuple[frozenset[Tile], Point, Point], bool] = {}


def _reachable(sites: Sites, target: Point) -> bool:
    """Whether terrain lets the character walk between spawn and `approach(sites, target)`. Routing from the target
    end fails fast when it sits in an enclosed pocket. Memoised per terrain, since every macro candidate asks."""
    key = (sites.walk_blocked, sites.spawn, target)
    if (found := _REACHABLE.get(key)) is None:
        try:
            sites.route(approach(sites, target), sites.spawn)
            found = True
        except ValueError:
            found = False
        _REACHABLE[key] = found
    return found


def _find_handmine_ore(
    sites_after: Sites,
    seed_map: dict,
    ore: str,
    near: Point,
    occupied_tiles: set[Tile],
    prototypes: Prototypes,
) -> tuple[Point, Point] | None:
    """Find a clear (stand, `ore` tile) pair nearest `near` within resource reach (2.7 - margin), on a tile holding at
    least `HANDMINE_MIN_ORE` so repeated hand-mining never exhausts it."""
    res_reach = prototypes.character.reach_resource_distance - 0.25
    ore_tiles = {
        (math.floor(r["x"]), math.floor(r["y"]))
        for r in seed_map.get("resources", [])
        if r["name"] == ore and r.get("amount", HANDMINE_MIN_ORE) >= HANDMINE_MIN_ORE
    } - occupied_tiles
    if not ore_tiles:
        return None
    cx, cy = math.floor(near[0]), math.floor(near[1])
    stands_to_try = [near] + sorted(
        (
            (cx + dx + 0.5, cy + dy + 0.5)
            for dx in range(-4, 5)
            for dy in range(-4, 5)
            if (dx != 0 or dy != 0)
        ),
        key=lambda p: math.dist(p, near),
    )
    for st in stands_to_try:
        if not sites_after.clear(st):
            continue
        sx, sy = math.floor(st[0]), math.floor(st[1])
        ores = [
            (tx + 0.5, ty + 0.5)
            for tx in range(sx - 3, sx + 4)
            for ty in range(sy - 3, sy + 4)
            if (tx, ty) in ore_tiles and math.dist(st, (tx + 0.5, ty + 0.5)) <= res_reach
        ]
        if ores:
            return st, min(ores, key=lambda p: math.dist(st, p))
    return None


def _nearest_ore(seed_map: dict, ore: str, origin: Point, occupied_tiles: set[Tile]) -> Point | None:
    tiles = [
        (math.floor(r["x"]) + 0.5, math.floor(r["y"]) + 0.5)
        for r in seed_map.get("resources", [])
        if r["name"] == ore and r.get("amount", HANDMINE_MIN_ORE) >= HANDMINE_MIN_ORE
        and (math.floor(r["x"]), math.floor(r["y"])) not in occupied_tiles
    ]
    return min(tiles, key=lambda p: math.dist(p, origin), default=None)


def build_layout(
    sites: Sites,
    seed_map: dict,
    prototypes: Prototypes,
    cfg: ScheduleConfig,
) -> SteelAxeLayout:
    """Extract all non-overlapping geometric blocks and resource targets for `cfg`."""
    n_iron = min(cfg.n_iron_drills, len(sites.iron_slots))
    n_copper = min(cfg.n_copper_drills, len(sites.copper_slots))
    n_stone = min(cfg.n_stone_drills, len(sites.stone_slots))
    n_asms = cfg.n_assemblers if cfg.use_automation else 0

    try:
        coal_loop = find_coal_loop(sites, seed_map, prototypes, size=cfg.n_coal_drills)
    except ValueError:
        coal_loop = find_coal_loop(sites, seed_map, prototypes, size=2)
    power_block = find_power_lab_block(sites, seed_map, prototypes, num_labs=cfg.n_labs, num_assemblers=n_asms)
    iron_slots = sites.iron_slots[:n_iron]
    copper_slots = sites.copper_slots[:n_copper]
    stone_slots = sites.stone_slots[:n_stone]

    avoid: set[Tile] = set()
    for s in (*iron_slots, *copper_slots, *stone_slots):
        avoid.update(footprint(s.drill))
        avoid.update(footprint(s.furnace))
    avoid.update(occupied(coal_loop.drills, prototypes))
    avoid.update(occupied(power_block.entities, prototypes))
    steel_row = find_furnace_row(sites, prototypes, near=iron_slots[0].stand, count=cfg.n_steel_furnaces, avoid=avoid)
    avoid.update(occupied(steel_row.furnaces, prototypes))

    sites_after = dataclasses.replace(sites, walk_blocked=frozenset(sites.walk_blocked | avoid))
    iron_slots = [
        DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
        for s in iron_slots
    ]
    copper_slots = [
        DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
        for s in copper_slots
    ]
    stone_slots = [
        DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
        for s in stone_slots
    ]

    route_cache = RouteCache(sites, sites_after, prototypes.character.running_speed)
    iron_wrecks = tuple(w for w in sites.wrecks if w.items.get("iron-plate", 0) > 0)
    # Fast-routing search ignores obstacles, so drop rocks the exact router cannot reach.
    huge_rocks = (tuple(r for r in sites.huge_rocks[:4] if math.dist(r, sites.spawn) <= 85 and _reachable(sites, r))
                  or tuple(itertools.islice((r for r in sites.huge_rocks[:4] if _reachable(sites, r)), 1)))
    big_near = sorted(
        (
            (float(r["x"]), float(r["y"]))
            for r in seed_map.get("rocks", [])
            if r["name"] in ("big-rock", "big-sand-rock")
            and math.dist((float(r["x"]), float(r["y"])), sites.spawn) <= 85
        ),
        key=lambda p: math.dist(p, sites.spawn),
    )
    big_rocks = tuple(itertools.islice((r for r in big_near if _reachable(sites, r)), 10))
    handmine_ore = _find_handmine_ore(sites_after, seed_map, "iron-ore", iron_slots[0].stand, avoid, prototypes)
    handmine_coal = _find_handmine_ore(sites_after, seed_map, "coal", coal_loop.stand, avoid, prototypes)
    stone_near = _nearest_ore(seed_map, "stone", sites.spawn, avoid)
    handmine_stone = (
        _find_handmine_ore(sites_after, seed_map, "stone", stone_near, avoid, prototypes) if stone_near else None
    )
    poles_crafts = math.ceil(len(power_block.poles) / 2)
    need_wood = 2 * n_stone + poles_crafts

    return SteelAxeLayout(
        sites=sites,
        sites_after=sites_after,
        route_cache=route_cache,
        iron_slots=tuple(iron_slots),
        copper_slots=tuple(copper_slots),
        stone_slots=tuple(stone_slots),
        coal_loop=coal_loop,
        power_block=power_block,
        steel_row=steel_row,
        iron_wrecks=iron_wrecks,
        huge_rocks=huge_rocks,
        big_rocks=big_rocks,
        handmine_ore=handmine_ore,
        handmine_coal=handmine_coal,
        handmine_stone=handmine_stone,
        poles_crafts=poles_crafts,
        need_wood=need_wood,
    )


# ---------------------------------------------------------------------------
# Task Execution on SimState
# ---------------------------------------------------------------------------

def _ensure_stone_for(sim: SimState, need: int, cfg: ScheduleConfig):
    if sim.inv["stone"] >= need:
        return
    if sim.stone_drills:
        sim.ensure_stone(need)
    else:
        raise RuntimeError(f"insufficient stone ({sim.inv['stone']} < {need}) with no stone drills")


def _ensure_coal_for(sim: SimState, need: int):
    if sim.inv["coal"] >= need:
        return
    if sim.coal_state is not None:
        sim.ensure_coal(need)
    else:
        raise RuntimeError(f"insufficient coal ({sim.inv['coal']} < {need}) before coal loop")


def _top_up_boiler(sim: SimState, layout: SteelAxeLayout, min_remaining: int = 8000):
    if not sim.power_built:
        return
    if sim.boiler_fuel_until - sim.tick < min_remaining and sim.inv["coal"] >= 10:
        sim.put(layout.power_block.boiler.position, "coal", 10, "fuel", "Top up boiler with coal")
        sim.boiler_fuel_until = max(sim.boiler_fuel_until, sim.tick) + 10 * BOILER_COAL_TICKS


def execute_task(
    sim: SimState,
    prog: _Progress,
    task: Task,
    layout: SteelAxeLayout,
    cfg: ScheduleConfig,
) -> _Progress:
    """Execute one atomic `Task` on `sim` in-place and return the updated `_Progress`."""
    if isinstance(task, LootWrecks):
        wrecks = layout.iron_wrecks[: task.count]
        for w in wrecks:
            lp = loot_point(layout.sites, w, layout.iron_slots[0].stand, sim.p)
            sim.walk_to(lp, f"Walk to {w.name}")
            sim.take(w.position, "iron-plate", w.items["iron-plate"], "chest",
                     f"Loot {w.items['iron-plate']} iron plates")
        return dataclasses.replace(prog, wrecks_done=True, wrecks_looted=len(wrecks))

    if isinstance(task, MineHugeRock):
        rock = layout.huge_rocks[task.idx]
        sim.walk_to(approach(layout.sites, rock), "Walk to huge rock")
        sim.mine_entity(rock, HUGE_ROCK_TICKS, {"stone": 24, "coal": 24},
                        "Mine huge rock (guaranteed >=24 stone, >=24 coal)")
        return dataclasses.replace(prog, huge_mined=prog.huge_mined | {task.idx})

    if isinstance(task, MineBigRock):
        rock = layout.big_rocks[task.idx]
        sim.walk_to(approach(layout.sites, rock), "Walk to big rock for guaranteed stone")
        sim.mine_entity(rock, BIG_ROCK_TICKS, {"stone": 19}, "Mine big rock (+19..20 guaranteed stone)")
        return dataclasses.replace(prog, big_mined=prog.big_mined | {task.idx})

    if isinstance(task, ChopTree):
        candidates = sorted((t for t in layout.sites.trees if t not in prog.used_trees), key=lambda t: math.dist(t, sim.pos))
        chosen: tuple[Point, Point] | None = None
        for t in candidates[:30]:
            try:
                ap = approach(layout.sites_after, t)
            except ValueError:
                continue
            if layout.sites_after.clear(ap):
                chosen = (t, ap)
                break
        if chosen is None:
            raise RuntimeError("no reachable tree to chop")
        tree, ap = chosen
        sim.walk_to(ap, "Walk to tree for wood")
        sim.mine_entity(tree, TREE_TICKS, {"wood": 4}, "Chop tree for 4 wood")
        return dataclasses.replace(prog, used_trees=prog.used_trees | {tree})

    if isinstance(task, PlaceIronSmelters):
        start_idx = prog.iron_built
        count = task.count
        # Slot 0 uses the starting drill + furnace in inventory.
        craft_count = count - (1 if start_idx == 0 else 0)
        if craft_count > 0:
            refuel = 2 if sim.coal_state is not None else 0
            sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 9 * craft_count, refuel_coal=refuel)
            _ensure_stone_for(sim, 10 * craft_count, cfg)
            _ensure_coal_for(sim, 2 * task.initial_coal * count)
            sim.craft("burner-mining-drill", craft_count, f"Craft {craft_count} iron drills")
            sim.craft("stone-furnace", craft_count, f"Craft {craft_count} iron furnaces")
        else:
            _ensure_coal_for(sim, 2 * task.initial_coal * count)
        for i in range(count):
            idx = start_idx + i
            sim.place_smelter(layout.iron_slots[idx], "iron-plate", task.initial_coal,
                              f"iron {idx + 1}", sim.iron_smelters)
        return dataclasses.replace(prog, iron_built=start_idx + count)

    if isinstance(task, HandmineIron):
        assert layout.handmine_ore is not None
        stand, ore_tile = layout.handmine_ore
        sim.walk_to(stand, "Walk to iron ore for early hand-mining")
        sim.mine_ore(ore_tile, task.count, comment=f"Hand-mine {task.count} iron ore")
        sim.feed_smelter_ore(sim.iron_smelters[0], task.count, f"Feed {task.count} hand-mined iron ore to furnace 1")
        return dataclasses.replace(prog, handmined=True)

    if isinstance(task, MineOre):
        target = layout.handmine_coal if task.item == "coal" else layout.handmine_stone
        assert target is not None
        stand, ore_tile = target
        sim.walk_to(stand, f"Walk to {task.item} ore for hand-mining")
        sim.mine_ore(ore_tile, task.count, item=task.item, comment=f"Hand-mine {task.count} {task.item}")
        if task.item == "coal":
            return dataclasses.replace(prog, coal_mined=prog.coal_mined + task.count)
        return dataclasses.replace(prog, stone_mined=prog.stone_mined + task.count)

    if isinstance(task, BuildCoalLoop):
        n_coal = len(layout.coal_loop.drills)
        # Spare coal beyond the loop's seed keeps the iron smelters burning until the loop exists.
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 9 * n_coal, refuel_coal=2, reserve_coal=n_coal)
        _ensure_stone_for(sim, 5 * n_coal, cfg)
        _ensure_coal_for(sim, n_coal)
        sim.craft("burner-mining-drill", n_coal, f"Craft {n_coal} drills for coal loop")
        sim.walk_to(layout.coal_loop.stand, "Walk to coal loop")
        for idx, d in enumerate(layout.coal_loop.drills):
            sim.build(d, f"Place coal loop drill {idx + 1}")
            sim.put(d.position, "coal", 1, "fuel", f"Seed coal loop drill {idx + 1}")
        from tastorio.sim import CoalLoopState
        sim.coal_state = CoalLoopState(loop=layout.coal_loop, start_tick=sim.tick, taken=[0] * n_coal)
        return dataclasses.replace(prog, coal_built=True)

    if isinstance(task, BuildStoneDrills):
        count = task.count
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 9 * count, refuel_coal=4)
        _ensure_stone_for(sim, 5 * count, cfg)
        _ensure_coal_for(sim, 4 * count)
        sim.craft("burner-mining-drill", count, f"Craft {count} stone drills")
        sim.craft("wooden-chest", count, f"Craft {count} wooden chests for stone")
        for idx in range(count):
            s = layout.stone_slots[idx]
            drill_pl = EntityPlacement("burner-mining-drill", s.drill, s.direction)
            ox, oy = drill_output(drill_pl, sim.p)
            chest_pos = (ox + 0.5, oy + 0.5)
            sim.ensure_stand(s.stand, s.drill, f"Walk to stone drill {idx + 1}")
            sim.build(drill_pl, f"Place stone drill {idx + 1}")
            sim.build(EntityPlacement("wooden-chest", chest_pos), f"Place stone chest {idx + 1}")
            sim.put(s.drill, "coal", 4, "fuel", f"Fuel stone drill {idx + 1}")
            sim.stone_drills.append(StoneDrillState(drill_pl, chest_pos, s.stand, sim.tick, sim.tick + 4 * 1500))
        return dataclasses.replace(prog, stone_built=count)

    if isinstance(task, PlaceCopperSmelters):
        start_idx = prog.copper_built
        count = task.count
        refuel = 2 if sim.coal_state is not None else 0
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 9 * count, refuel_coal=refuel)
        _ensure_stone_for(sim, 10 * count, cfg)
        _ensure_coal_for(sim, 2 * task.initial_coal * count)
        sim.craft("burner-mining-drill", count, f"Craft {count} copper drills")
        sim.craft("stone-furnace", count, f"Craft {count} copper furnaces")
        for i in range(count):
            idx = start_idx + i
            sim.place_smelter(layout.copper_slots[idx], "copper-plate", task.initial_coal,
                              f"copper {idx + 1}", sim.copper_smelters)
        return dataclasses.replace(prog, copper_built=start_idx + count)

    if isinstance(task, BuildPowerAndLabs):
        n_labs = cfg.n_labs
        need_iron = 42 + 36 * n_labs + (20 if cfg.use_automation else 0)
        need_cop = layout.poles_crafts + 15 * n_labs + (10 if cfg.use_automation else 0)
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", need_iron, refuel_coal=4)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", need_cop, refuel_coal=4)
        # Ensure tech triggers (`steam-power` at 50 iron, `electronics` at 10 copper) have fired.
        if sim.iron_smelted_total() < 50:
            sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", need_iron + (50 - sim.iron_smelted_total()), refuel_coal=4)
        if sim.copper_smelted_total() < 10:
            sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", need_cop + (10 - sim.copper_smelted_total()), refuel_coal=4)
        _ensure_stone_for(sim, 5, cfg)
        boiler_coal = 25 if cfg.use_automation else min(25, 10 + 4 * n_labs)
        _ensure_coal_for(sim, boiler_coal)

        # Queue crafts before walking so walking to the shoreline overlaps with hand-crafting!
        sim.craft("offshore-pump", 1, "Craft offshore pump")
        sim.craft("boiler", 1, "Craft boiler")
        sim.craft("steam-engine", 1, "Craft steam engine")
        sim.craft("small-electric-pole", layout.poles_crafts, "Craft power poles")
        sim.craft("lab", n_labs, f"Craft {n_labs} labs (triggers automation-science-pack)")

        pb = layout.power_block
        sim.walk_to(pb.stand, "Walk to shoreline power & lab block")
        sim.build(pb.pump, "Place offshore pump")
        sim.build(pb.boiler, "Place boiler")
        sim.put(pb.boiler.position, "coal", boiler_coal, "fuel", "Fuel boiler with coal")
        boiler_rate = BOILER_COAL_TICKS if cfg.use_automation else (3600 // max(1, n_labs))
        sim.boiler_fuel_until = sim.tick + boiler_coal * boiler_rate
        sim.build(pb.engine, "Place steam engine")
        for idx, pole in enumerate(pb.poles):
            sim.build(pole, f"Place small electric pole {idx + 1}")
        for idx, lab in enumerate(pb.labs):
            sim.build(lab, f"Place lab {idx + 1}")
        sim.power_built = True
        sim.labs_built = n_labs
        if not cfg.use_automation:
            sim.set_tech("steel-processing", "Queue steel-processing research")
        return dataclasses.replace(prog, power_built=True)

    if isinstance(task, RunAutomationAndAssemblers):
        pb = layout.power_block
        n_asms = cfg.n_assemblers
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 20, refuel_coal=8)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", 10, refuel_coal=6)
        sim.craft("automation-science-pack", 10, "Hand-craft 10 red science for automation")
        sim.walk_to(pb.stand, "Walk to power block for automation")
        sim.set_tech("automation", "Queue automation research")
        t_auto_done = sim.load_labs(pb.labs, 10, pack_ticks=600)
        sim.tech_done_tick["automation"] = t_auto_done

        need_iron = 22 * n_asms + 100
        need_cop = math.ceil(4.5 * n_asms) + 50
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", need_iron, refuel_coal=8)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", need_cop, refuel_coal=6)
        sim.harvest_coal_loop()
        if sim.tick < t_auto_done:
            sim.wait(t_auto_done - sim.tick, "Wait for automation research to finish")

        sim.craft("assembling-machine-1", n_asms, f"Craft {n_asms} assembling-machine-1")
        sim.craft("iron-gear-wheel", 50, "Craft 50 gears for steel-processing red science")
        sim.walk_to(pb.stand, "Return to power block to place assemblers")
        _top_up_boiler(sim, layout, min_remaining=18000)
        sim.set_tech("steel-processing", "Queue steel-processing research")
        per_asm = [50 // n_asms + (1 if i < 50 % n_asms else 0) for i in range(n_asms)]
        sim.wait_for_item("iron-gear-wheel", 50)
        for idx, asm in enumerate(pb.assemblers):
            sim.build(asm, f"Place red science assembler {idx + 1}")
            sim.set_recipe(asm.position, "automation-science-pack", f"Set assembler {idx + 1} to red science")
            sim.put(asm.position, "copper-plate", per_asm[idx], "input", "Load copper into assembler")
            sim.put(asm.position, "iron-gear-wheel", per_asm[idx], "input", "Load gears into assembler")
        sim.asm_packs = per_asm
        sim.asm_done_tick = sim.tick + max(per_asm) * 600 + 60
        return dataclasses.replace(prog, auto_started=True)

    if isinstance(task, CollectAssemblersAndLoadLabs):
        pb = layout.power_block
        sim.walk_to(pb.stand, "Return to assemblers to load labs")
        _top_up_boiler(sim, layout, min_remaining=12000)
        if sim.tick < sim.asm_done_tick:
            sim.wait(sim.asm_done_tick - sim.tick, "Wait for assemblers to finish 50 red science")
        for idx, asm in enumerate(pb.assemblers):
            sim.take(asm.position, "automation-science-pack", sim.asm_packs[idx], "output",
                     f"Take {sim.asm_packs[idx]} red science from assembler {idx + 1}")
        sim.lab_busy_until = [0] * len(pb.labs)
        t_sp_done = sim.load_labs(pb.labs, 50, pack_ticks=300)
        sim.tech_done_tick["steel-processing"] = t_sp_done
        return dataclasses.replace(prog, red_loaded=50)

    if isinstance(task, QueueRedScience):
        batch = task.batch
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 2 * batch, refuel_coal=4)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", batch, refuel_coal=4)
        if sim.boiler_fuel_until - sim.tick < 8000 and sim.inv["coal"] < 10:
            sim.harvest_coal_loop()
        sim.craft("automation-science-pack", batch, f"Hand-craft {batch} red science")
        return dataclasses.replace(prog, red_queued=prog.red_queued + batch)

    if isinstance(task, LoadRedScience):
        pb = layout.power_block
        sim.walk_to(pb.stand, "Walk to labs to load red science")
        _top_up_boiler(sim, layout, min_remaining=8000)
        count = prog.red_queued - prog.red_loaded
        if not task.wait_all:
            # Count only packs already crafted when the walk's final leg starts.
            sim.sync_crafts()
            count = min(count, sim.inv["automation-science-pack"])
            if count <= 0:
                raise RuntimeError("no red science crafted yet")
        t_done = sim.load_labs(pb.labs, count, pack_ticks=RED_LAB_TICKS)
        new_loaded = prog.red_loaded + count
        if new_loaded >= 50:
            sim.tech_done_tick["steel-processing"] = t_done
        return dataclasses.replace(prog, red_loaded=new_loaded)

    if isinstance(task, StockpileSteelIron):
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 250, refuel_coal=4)
        return dataclasses.replace(prog, steel_iron=True)

    if isinstance(task, BuildSteelRow):
        n_steel = len(layout.steel_row.furnaces)
        _ensure_stone_for(sim, 5 * n_steel, cfg)
        # 1 coal = 4 MJ = 44.4s = 2.77 steel plates; 2 coal handles up to 5 steel plates (> max 4 per furnace on >=13 furnaces).
        per_sf_coal = 1 if n_steel >= 25 else 2
        _ensure_coal_for(sim, per_sf_coal * n_steel)
        sim.craft("stone-furnace", n_steel, f"Craft {n_steel} steel furnaces")
        sim.walk_to(layout.steel_row.stand, "Walk to steel smelting row")
        for idx, f_pl in enumerate(layout.steel_row.furnaces):
            sim.build(f_pl, f"Place steel furnace {idx + 1}")
            sim.put(f_pl.position, "coal", per_sf_coal, "fuel", f"Fuel steel furnace {idx + 1}")
        sim.steel_row_built = True
        return dataclasses.replace(prog, steel_row_built=True)

    if isinstance(task, SmeltSteelAndFinish):
        if prog.red_loaded < prog.red_queued:
            # Partial loads count the packs crafted on arrival, so an exact-routing replay can leave some behind.
            prog = execute_task(sim, prog, LoadRedScience(wait_all=True), layout, cfg)
        n_steel = len(layout.steel_row.furnaces)
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 250, refuel_coal=4)
        sim.walk_to(layout.steel_row.stand, "Walk to steel row to load 250 iron plates")
        sp_done = sim.tech_done_tick.get("steel-processing", sim.tick)
        if sim.tick < sp_done:
            sim.wait(sp_done - sim.tick, "Wait for steel-processing research to finish")
        per_sf = [50 // n_steel + (1 if i < 50 % n_steel else 0) for i in range(n_steel)]
        for idx, f_pl in enumerate(layout.steel_row.furnaces):
            if per_sf[idx] > 0:
                sim.put(f_pl.position, "iron-plate", per_sf[idx] * 5, "input",
                        f"Load {per_sf[idx] * 5} iron plates for {per_sf[idx]} steel")
        sim.wait(max(per_sf) * 960 + 180, "Wait for 50 steel plates to smelt (triggers steel-axe!)")
        sim.pause("Steel Axe% complete!")
        return dataclasses.replace(prog, done=True)

    raise ValueError(f"unknown task: {task}")


# ---------------------------------------------------------------------------
# Beam Search over Task Sequences
# ---------------------------------------------------------------------------

def _total_stone_remaining(prog: _Progress, cfg: ScheduleConfig, layout: SteelAxeLayout) -> int:
    rem_iron = max(0, len(layout.iron_slots) - max(1, prog.iron_built))
    rem_cop = max(0, len(layout.copper_slots) - prog.copper_built)
    rem_coal = 0 if prog.coal_built else len(layout.coal_loop.drills)
    rem_stone_d = max(0, len(layout.stone_slots) - prog.stone_built)
    rem_boiler = 0 if prog.power_built else 1
    rem_steel = 0 if prog.steel_row_built else cfg.n_steel_furnaces
    return 10 * rem_iron + 10 * rem_cop + 5 * rem_coal + 5 * rem_stone_d + 5 * rem_boiler + 5 * rem_steel


def _next_unmined_big_rock(prog: _Progress, layout: SteelAxeLayout) -> int | None:
    for i in range(len(layout.big_rocks)):
        if i not in prog.big_mined:
            return i
    return None


def _next_unmined_huge_rock(prog: _Progress, layout: SteelAxeLayout) -> int | None:
    for i in range(len(layout.huge_rocks)):
        if i not in prog.huge_mined:
            return i
    return None


def _legal_next_tasks(
    sim: SimState,
    prog: _Progress,
    layout: SteelAxeLayout,
    cfg: ScheduleConfig,
) -> list[Task]:
    """Generate the feasible, non-dominated next macro-tasks from `(sim, prog)`."""
    if prog.done:
        return []
    tasks: list[Task] = []
    n_iron = len(layout.iron_slots)
    n_copper = len(layout.copper_slots)
    n_stone = len(layout.stone_slots)
    n_coal = len(layout.coal_loop.drills)

    # 1. Opening wreck choice (once, before placing iron 1).
    if not prog.wrecks_done and prog.iron_built == 0 and not prog.huge_mined:
        max_w = min(3, len(layout.iron_wrecks))
        for k in sorted({0, min(2, max_w), max_w}):
            tasks.append(LootWrecks(k))
        return tasks

    # 2. Opening coal/stone before iron 1: prefer nearby huge-rock, else hand-mine coal ore.
    near_huge = len(layout.huge_rocks) > 0 and math.dist(layout.huge_rocks[0], layout.sites.spawn) <= NEAR_ROCK
    if prog.iron_built == 0:
        if near_huge and 0 not in prog.huge_mined:
            tasks.append(MineHugeRock(0))
            return tasks
        if sim.inv["coal"] < 10:
            if layout.handmine_coal is not None:
                tasks.append(MineOre("coal", 24))
                return tasks
            if len(layout.huge_rocks) > 0 and 0 not in prog.huge_mined:
                tasks.append(MineHugeRock(0))
                return tasks
        tasks.append(PlaceIronSmelters(1, initial_coal=3))
        return tasks

    # 4. Optional early hand-mining into iron smelter 1.
    if prog.iron_built == 1 and not prog.handmined and layout.handmine_ore is not None:
        tasks.append(HandmineIron(6))

    # Helper: do we have enough stone (or passive stone drills) for `need` stone?
    def can_afford_stone(need: int) -> bool:
        return sim.inv["stone"] >= need or prog.stone_built > 0

    # 5. Mine extra rocks / ore only when actually short on coal or stone.
    need_pre_coal = (6 + n_coal) if prog.iron_built < 2 else n_coal
    if not prog.coal_built and sim.inv["coal"] < need_pre_coal and layout.handmine_coal is not None and prog.coal_mined < 48:
        tasks.append(MineOre("coal", 12))
    stone_rem = _total_stone_remaining(prog, cfg, layout)
    if prog.stone_built == 0 and sim.inv["stone"] < stone_rem:
        if (hr := _next_unmined_huge_rock(prog, layout)) is not None:
            tasks.append(MineHugeRock(hr))
        if (br := _next_unmined_big_rock(prog, layout)) is not None:
            tasks.append(MineBigRock(br))
        elif layout.handmine_stone is not None and prog.stone_mined < 160:
            tasks.append(MineOre("stone", 20))

    # 6. Chop tree if we still need wood for stone chests or power poles.
    wood_needed_still = (
        (2 * n_stone if prog.stone_built == 0 else 0)
        + (layout.poles_crafts if not prog.power_built else 0)
    )
    if sim.inv["wood"] < wood_needed_still and len(prog.used_trees) < len(layout.sites.trees):
        tasks.append(ChopTree())

    # 7. Coal loop (once iron >= 2 so 2 drills easily produce 36 plates before fuel runs out).
    if not prog.coal_built and prog.iron_built >= 2 and can_afford_stone(5 * n_coal) and sim.inv["coal"] >= n_coal:
        tasks.append(BuildCoalLoop())

    # 8. Stone drills (if configured).
    if (
        n_stone > 0
        and prog.stone_built == 0
        and prog.coal_built
        and sim.inv["wood"] >= 2 * n_stone
        and can_afford_stone(5 * n_stone)
    ):
        tasks.append(BuildStoneDrills(n_stone))

    # 9. Expand iron smelters (allow ramping up to 4 drills BEFORE coal loop if we have rock coal!).
    if prog.iron_built < n_iron and (prog.red_queued == 0 or prog.red_loaded >= 50):
        rem = n_iron - prog.iron_built
        if not prog.coal_built:
            max_pre = min(rem, max(0, 4 - prog.iron_built))
            for b in sorted({1, min(2, max_pre)}):
                if b > 0 and can_afford_stone(10 * b) and sim.inv["coal"] >= 6 * b + n_coal:
                    tasks.append(PlaceIronSmelters(b, initial_coal=3))
        else:
            # With coal loop running, offer smooth ramp batches (2, 4, or all remaining).
            batches = sorted({min(2, rem), min(4, rem), rem})
            for b in batches:
                if can_afford_stone(10 * b):
                    tasks.append(PlaceIronSmelters(b, initial_coal=3))

    # 10. Copper smelters (allow even before coal loop if we have rock coal, so copper starts smelting early!).
    if prog.copper_built == 0 and prog.iron_built >= 2 and can_afford_stone(10 * n_copper):
        if prog.coal_built or sim.inv["coal"] >= 6 * n_copper + n_coal:
            tasks.append(PlaceCopperSmelters(n_copper, initial_coal=3))

    # 11. Power + Labs (once copper is running and wood + stone are available).
    if (
        not prog.power_built
        and prog.coal_built
        and prog.copper_built > 0
        and prog.iron_built >= 2
        and sim.inv["wood"] >= layout.poles_crafts
        and can_afford_stone(5)
    ):
        tasks.append(BuildPowerAndLabs())

    # 12. Science (automation vs decoupled hand-crafted queue + lab delivery).
    if prog.power_built:
        if cfg.use_automation:
            if not prog.auto_started:
                tasks.append(RunAutomationAndAssemblers())
            elif prog.red_loaded < 50:
                tasks.append(CollectAssemblersAndLoadLabs())
        else:
            if prog.red_queued < 50:
                rem_q = 50 - prog.red_queued
                # Small initial kick (10) starts the crafting queue immediately; larger follow-up batches keep it full.
                if prog.red_queued == 0:
                    batches = sorted({min(10, rem_q), min(25, rem_q), rem_q})
                else:
                    batches = sorted({min(20, rem_q), rem_q})
                for b in batches:
                    tasks.append(QueueRedScience(b))
            if prog.red_queued > prog.red_loaded:
                sim.sync_crafts()
                if sim.inv["automation-science-pack"] >= 5:
                    tasks.append(LoadRedScience(wait_all=False))
                if prog.red_queued >= 50 or prog.red_queued - prog.red_loaded >= 25:
                    tasks.append(LoadRedScience(wait_all=True))
            if prog.red_queued >= 50 and not prog.steel_iron and prog.iron_built >= 4:
                tasks.append(StockpileSteelIron())

    # 13. Steel furnace row: build BEFORE queuing red science so 17 stone furnaces never block behind a 138s FIFO craft queue!
    if (
        not prog.steel_row_built
        and prog.coal_built
        and prog.iron_built >= min(4, n_iron)
        and (prog.red_queued == 0 or prog.red_loaded >= 50)
        and can_afford_stone(5 * len(layout.steel_row.furnaces))
    ):
        tasks.append(BuildSteelRow())

    # 14. Final steel smelt!
    if prog.power_built and prog.red_loaded >= 50 and prog.steel_row_built:
        tasks.append(SmeltSteelAndFinish())

    return tasks


def _estimate_remaining_ticks(sim: SimState, prog: _Progress, layout: SteelAxeLayout, cfg: ScheduleConfig) -> int:
    """Admissible-ish lower bound on remaining ticks from `(sim, prog)` to Steel Axe% completion."""
    if prog.done:
        return 0
    rem_iron_drills = max(0, len(layout.iron_slots) - max(1, prog.iron_built))
    rem_cop_drills = max(0, len(layout.copper_slots) - prog.copper_built)
    rem_coal = 0 if prog.coal_built else len(layout.coal_loop.drills)
    rem_red = max(0, 50 - prog.red_loaded)

    iron_needed = (
        9 * (rem_iron_drills + rem_cop_drills + rem_coal)
        + (0 if prog.power_built else 42 + 36 * cfg.n_labs)
        + (20 + 22 * cfg.n_assemblers if cfg.use_automation and not prog.auto_started else 0)
        + (2 * max(0, 50 - prog.red_queued) if not cfg.use_automation else 0)
        + (0 if prog.steel_iron else 250)
        - sim.inv["iron-plate"]
    )
    # Credit actual built iron drills so the beam rewards scaling iron capacity early.
    iron_rate = max(1, len(sim.iron_smelters)) / 260.0
    iron_ticks = max(0, int(iron_needed / iron_rate))

    # Steel smelting time after steel-processing finishes.
    n_steel = len(layout.steel_row.furnaces)
    steel_smelt_ticks = math.ceil(50 / max(1, n_steel)) * 960 + 180
    if prog.red_loaded >= 50:
        sp_rem = max(0, sim.tech_done_tick.get("steel-processing", sim.tick) - sim.tick)
        craft_rem = 0
    else:
        sp_rem = math.ceil(rem_red / max(1, cfg.n_labs)) * RED_LAB_TICKS
        craft_rem = (
            max(0, 50 - prog.red_queued) * RED_CRAFT_TICKS + max(0, sim.craft_end - sim.tick)
            if not cfg.use_automation
            else 0
        )
        if cfg.use_automation and not prog.auto_started:
            sp_rem += math.ceil(10 / max(1, cfg.n_labs)) * 600 + math.ceil(50 / max(1, cfg.n_assemblers)) * 600
        elif cfg.use_automation and prog.auto_started:
            sp_rem += max(0, sim.asm_done_tick - sim.tick)

    return max(iron_ticks, sp_rem, craft_rem) + steel_smelt_ticks


def search_schedule_for_config(
    sites: Sites,
    seed_map: dict,
    prototypes: Prototypes,
    cfg: ScheduleConfig,
    beam_width: int = 20,
    max_depth: int = 40,
) -> ScheduleSearchResult | None:
    """Run beam search over macro-task sequences for one `ScheduleConfig`."""
    try:
        layout = build_layout(sites, seed_map, prototypes, cfg)
    except ValueError:
        return None

    init_sim = SimState(sites, prototypes, sites_after=layout.sites_after,
                        route_cache=layout.route_cache, record_steps=False, fast_routing=True)
    beam: list[tuple[int, SimState, _Progress, tuple[Task, ...]]] = [(0, init_sim, _Progress(), ())]
    best_done: tuple[int, tuple[Task, ...]] | None = None
    states_expanded = 0

    for _depth in range(max_depth):
        if not beam:
            break
        next_by_key: dict[tuple, tuple[int, SimState, _Progress, tuple[Task, ...]]] = {}
        for _, sim, prog, tasks in beam:
            if best_done is not None and sim.tick >= best_done[0]:
                continue
            legal = _legal_next_tasks(sim, prog, layout, cfg)
            for task in legal:
                states_expanded += 1
                child = sim.clone(record_steps=False)
                try:
                    cprog = execute_task(child, prog, task, layout, cfg)
                except (RuntimeError, ValueError):
                    continue
                ctasks = (*tasks, task)
                if cprog.done:
                    if best_done is None or child.tick < best_done[0]:
                        best_done = (child.tick, ctasks)
                    continue
                if best_done is not None and child.tick >= best_done[0]:
                    continue
                score = child.tick + _estimate_remaining_ticks(child, cprog, layout, cfg)
                key = cprog.key()
                prev = next_by_key.get(key)
                if prev is None or child.tick < prev[1].tick:
                    next_by_key[key] = (score, child, cprog, ctasks)
        beam = sorted(next_by_key.values(), key=lambda x: (x[0], x[1].tick))[:beam_width]

    if best_done is None:
        return None
    return ScheduleSearchResult(
        config=cfg,
        layout=layout,
        tasks=best_done[1],
        est_ticks=best_done[0],
        candidates_evaluated=1,
        states_expanded=states_expanded,
    )


def generate_macro_candidates(
    sites: Sites,
    seed_map: dict,
    prototypes: Prototypes,
) -> list[ScheduleConfig]:
    """Build a compact set of macro candidates for Level-2 schedule search."""
    # Estimate guaranteed stone from nearby rocks (within 65 tiles of spawn).
    nearby_huge = sum(1 for r in sites.huge_rocks[:3] if math.dist(r, sites.spawn) <= 65)
    nearby_big = sum(
        1 for r in seed_map.get("rocks", [])
        if r["name"] in ("big-rock", "big-sand-rock")
        and math.dist((float(r["x"]), float(r["y"])), sites.spawn) <= 65
    )
    rock_stone = nearby_huge * 24 + min(10, nearby_big) * 19

    max_iron = len(sites.iron_slots)
    max_cop = len(sites.copper_slots)
    iron_opts = sorted({min(n, max_iron) for n in (6, 8) if n <= max_iron}) or [max_iron]
    cop_opts = sorted({min(n, max_cop) for n in (2, 3) if n <= max_cop}) or [max_cop]
    lab_opts = (1, 2)
    steel_opts = (13, 17)

    candidates: list[ScheduleConfig] = []
    seen: set[ScheduleConfig] = set()

    def add(c: ScheduleConfig):
        if c not in seen:
            seen.add(c)
            candidates.append(c)

    for n_iron in iron_opts:
        for n_cop in cop_opts:
            for n_steel in steel_opts:
                total_stone_need = 10 * (n_iron - 1) + 10 * n_cop + 20 + 5 + 5 * n_steel
                n_stone = 0 if rock_stone >= total_stone_need - 60 else 2
                for n_labs in lab_opts:
                    add(ScheduleConfig(
                        n_iron_drills=n_iron,
                        n_copper_drills=n_cop,
                        n_coal_drills=4,
                        n_stone_drills=n_stone,
                        n_labs=n_labs,
                        n_assemblers=0,
                        use_automation=False,
                        n_steel_furnaces=n_steel,
                    ))
    return candidates


def replay_schedule(
    result: ScheduleSearchResult,
    prototypes: Prototypes,
    map_gen_settings: dict | None = None,
) -> Plan:
    """Replay the winning task sequence with exact A* routing and `record_steps=True` to emit the `Plan`."""
    sim = SimState(
        result.layout.sites,
        prototypes,
        sites_after=result.layout.sites_after,
        route_cache=result.layout.route_cache,
        record_steps=True,
        fast_routing=False,
    )
    prog = _Progress()
    for task in result.tasks:
        prog = execute_task(sim, prog, task, result.layout, result.config)
    assert prog.done, "replayed schedule did not finish"
    return sim.to_plan("research steel-axe", map_gen_settings=map_gen_settings)


def _exact_replay_ticks(result: ScheduleSearchResult, prototypes: Prototypes) -> int | None:
    """Replay `result.tasks` with exact A* routing (`record_steps=False`) to get true simulated ticks."""
    sim = SimState(
        result.layout.sites,
        prototypes,
        sites_after=result.layout.sites_after,
        route_cache=result.layout.route_cache,
        record_steps=False,
        fast_routing=False,
    )
    prog = _Progress()
    try:
        for task in result.tasks:
            prog = execute_task(sim, prog, task, result.layout, result.config)
    except (RuntimeError, ValueError):
        return None
    return sim.tick if prog.done else None


def optimize_steel_axe_schedule(
    seed_map: dict,
    prototypes: Prototypes,
    beam_width: int = 20,
    verbose: bool = False,
) -> ScheduleSearchResult:
    """Run Level-1 candidate generation + Level-2 beam search, then exact-route the top finalists."""
    sites = extract_sites(seed_map, prototypes)
    candidates = generate_macro_candidates(sites, seed_map, prototypes)
    results: list[ScheduleSearchResult] = []
    total_expanded = 0
    evaluated = 0
    for idx, cfg in enumerate(candidates, 1):
        res = search_schedule_for_config(sites, seed_map, prototypes, cfg, beam_width=beam_width)
        evaluated += 1
        if res is not None:
            total_expanded += res.states_expanded
            results.append(res)
            if verbose:
                print(
                    f"  [{idx}/{len(candidates)}] iron={cfg.n_iron_drills} cop={cfg.n_copper_drills} "
                    f"stone={cfg.n_stone_drills} auto={cfg.use_automation} -> "
                    f"fast_est={res.est_ticks}t ({res.est_ticks / 60:.1f}s, {res.states_expanded} states)",
                    flush=True,
                )
        elif verbose:
            print(f"  [{idx}/{len(candidates)}] {cfg} -> infeasible", flush=True)
    if not results:
        raise RuntimeError("No feasible Steel Axe% schedule found across all macro candidates")

    # Re-evaluate the top 8 finalists with exact A* routing so obstacle detours are accounted for accurately.
    results.sort(key=lambda r: r.est_ticks)
    best: ScheduleSearchResult | None = None
    for finalist in results[:8]:
        exact_t = _exact_replay_ticks(finalist, prototypes)
        if exact_t is None:
            continue
        if verbose:
            c = finalist.config
            print(
                f"  exact replay: iron={c.n_iron_drills} cop={c.n_copper_drills} "
                f"stone={c.n_stone_drills} auto={c.use_automation} -> {exact_t}t ({exact_t / 60:.1f}s)",
                flush=True,
            )
        if best is None or exact_t < best.est_ticks:
            best = dataclasses.replace(finalist, est_ticks=exact_t)
    if best is None:
        raise RuntimeError("No finalist survived exact A* replay")
    return dataclasses.replace(best, candidates_evaluated=evaluated, states_expanded=total_expanded)
