"""Option C two-level hybrid schedule optimizer for Milestone 1 (Steel Axe%).

Level 1: Uses `solve_steel_axe_macro` (CP-SAT) to anchor machine counts, then generates a small
Pareto candidate set of macro configurations (e.g., hand-craft vs automation assemblers, rocks-only
vs stone drills, iron/copper/lab counts).

Level 2: For each macro candidate, runs beam search over atomic macro-tasks executed on the fast,
cloneable `SimState(record_steps=False)` simulator with cached routing, then replays the winning
task sequence once with `record_steps=True` to emit the verified `Plan`.
"""
from __future__ import annotations

import dataclasses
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
class CraftAndLoadRedScience:
    batch: int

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
    | BuildCoalLoop
    | BuildStoneDrills
    | PlaceCopperSmelters
    | BuildPowerAndLabs
    | RunAutomationAndAssemblers
    | CollectAssemblersAndLoadLabs
    | CraftAndLoadRedScience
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
    iron_built: int = 0
    coal_built: bool = False
    stone_built: int = 0
    copper_built: int = 0
    power_built: bool = False
    auto_started: bool = False
    red_loaded: int = 0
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
            self.iron_built,
            self.coal_built,
            self.stone_built,
            self.copper_built,
            self.power_built,
            self.auto_started,
            self.red_loaded,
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


def _find_handmine_ore(
    sites_after: Sites,
    seed_map: dict,
    iron_stand: Point,
    occupied_tiles: set[Tile],
    prototypes: Prototypes,
) -> tuple[Point, Point] | None:
    """Find a clear (stand, iron_ore_tile) pair near `iron_stand` within resource reach (2.7 - margin)."""
    res_reach = prototypes.character.reach_resource_distance - 0.25
    iron_tiles = {
        (math.floor(r["x"]), math.floor(r["y"]))
        for r in seed_map.get("resources", [])
        if r["name"] == "iron-ore"
    }
    # First try standing right at `iron_stand`.
    cx, cy = math.floor(iron_stand[0]), math.floor(iron_stand[1])
    stands_to_try = [iron_stand] + sorted(
        (
            (cx + dx + 0.5, cy + dy + 0.5)
            for dx in range(-4, 5)
            for dy in range(-4, 5)
            if (dx != 0 or dy != 0)
        ),
        key=lambda p: math.dist(p, iron_stand),
    )
    for st in stands_to_try:
        if not sites_after.clear(st):
            continue
        sx, sy = math.floor(st[0]), math.floor(st[1])
        ores = [
            (tx + 0.5, ty + 0.5)
            for tx in range(sx - 3, sx + 4)
            for ty in range(sy - 3, sy + 4)
            if (tx, ty) in iron_tiles
            and (tx, ty) not in occupied_tiles
            and math.dist(st, (tx + 0.5, ty + 0.5)) <= res_reach
        ]
        if ores:
            return st, min(ores, key=lambda p: math.dist(st, p))
    return None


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

    coal_loop = find_coal_loop(sites, seed_map, prototypes, size=cfg.n_coal_drills)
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
    huge_rocks = tuple(sites.huge_rocks[:3])
    big_rocks = tuple(
        sorted(
            (
                (float(r["x"]), float(r["y"]))
                for r in seed_map.get("rocks", [])
                if r["name"] in ("big-rock", "big-sand-rock")
            ),
            key=lambda p: math.dist(p, iron_slots[0].stand),
        )[:10]
    )
    handmine_ore = _find_handmine_ore(sites_after, seed_map, iron_slots[0].stand, avoid, prototypes)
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
        sim.mine_entity(rock, 375, {"stone": 24, "coal": 24},
                        "Mine huge rock (guaranteed >=24 stone, >=24 coal)")
        return dataclasses.replace(prog, huge_mined=prog.huge_mined | {task.idx})

    if isinstance(task, MineBigRock):
        rock = layout.big_rocks[task.idx]
        sim.walk_to(approach(layout.sites, rock), "Walk to big rock for guaranteed stone")
        sim.mine_entity(rock, 250, {"stone": 19}, "Mine big rock (+19..20 guaranteed stone)")
        return dataclasses.replace(prog, big_mined=prog.big_mined | {task.idx})

    if isinstance(task, ChopTree):
        tree = min((t for t in layout.sites.trees if t not in prog.used_trees), key=lambda t: math.dist(t, sim.pos))
        sim.walk_to(approach(layout.sites, tree), "Walk to tree for wood")
        sim.mine_entity(tree, 125, {"wood": 4}, "Chop tree for 4 wood")
        return dataclasses.replace(prog, used_trees=prog.used_trees | {tree})

    if isinstance(task, PlaceIronSmelters):
        start_idx = prog.iron_built
        count = task.count
        # Slot 0 uses the starting drill + furnace in inventory.
        craft_count = count - (1 if start_idx == 0 else 0)
        if craft_count > 0:
            refuel = 8 if sim.coal_state is not None else 0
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

    if isinstance(task, BuildCoalLoop):
        n_coal = len(layout.coal_loop.drills)
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 9 * n_coal, refuel_coal=0)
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
        refuel = 6 if sim.coal_state is not None else 0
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
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", need_iron, refuel_coal=8)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", need_cop, refuel_coal=6)
        # Ensure tech triggers (`steam-power` at 50 iron, `electronics` at 10 copper) have fired.
        if sim.iron_smelted_total() < 50:
            sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", need_iron + (50 - sim.iron_smelted_total()), refuel_coal=8)
        if sim.copper_smelted_total() < 10:
            sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", need_cop + (10 - sim.copper_smelted_total()), refuel_coal=6)
        _ensure_stone_for(sim, 5, cfg)
        _ensure_coal_for(sim, 30)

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
        sim.put(pb.boiler.position, "coal", 30, "fuel", "Fuel boiler with coal")
        boiler_rate = BOILER_COAL_TICKS if cfg.use_automation else 1100
        sim.boiler_fuel_until = sim.tick + 30 * boiler_rate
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

    if isinstance(task, CraftAndLoadRedScience):
        batch = task.batch
        pb = layout.power_block
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 2 * batch, refuel_coal=8)
        sim.wait_and_harvest_plates(sim.copper_smelters, "copper-plate", batch, refuel_coal=6)
        if sim.boiler_fuel_until - sim.tick < 8000 and sim.inv["coal"] < 10:
            sim.harvest_coal_loop()
        # Start hand-crafting BEFORE walking to labs so walk time overlaps crafting!
        sim.craft("automation-science-pack", batch, f"Hand-craft {batch} red science")
        sim.walk_to(pb.stand, "Walk to labs to load red science")
        _top_up_boiler(sim, layout, min_remaining=8000)
        t_done = sim.load_labs(pb.labs, batch, pack_ticks=300)
        new_loaded = prog.red_loaded + batch
        if new_loaded >= 50:
            sim.tech_done_tick["steel-processing"] = t_done
        return dataclasses.replace(prog, red_loaded=new_loaded)

    if isinstance(task, BuildSteelRow):
        n_steel = cfg.n_steel_furnaces
        _ensure_stone_for(sim, 5 * n_steel, cfg)
        _ensure_coal_for(sim, 2 * n_steel)
        sim.craft("stone-furnace", n_steel, f"Craft {n_steel} steel furnaces")
        sim.walk_to(layout.steel_row.stand, "Walk to steel smelting row")
        for idx, f_pl in enumerate(layout.steel_row.furnaces):
            sim.build(f_pl, f"Place steel furnace {idx + 1}")
            sim.put(f_pl.position, "coal", 2, "fuel", f"Fuel steel furnace {idx + 1}")
        sim.steel_row_built = True
        return dataclasses.replace(prog, steel_row_built=True)

    if isinstance(task, SmeltSteelAndFinish):
        n_steel = cfg.n_steel_furnaces
        sim.wait_and_harvest_plates(sim.iron_smelters, "iron-plate", 250, refuel_coal=6)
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

    # 2. First huge rock (needed for starting coal + stone).
    if 0 not in prog.huge_mined and len(layout.huge_rocks) > 0:
        tasks.append(MineHugeRock(0))
        return tasks

    # 3. Iron smelter 1 (free from starting drill+furnace, fueled with 5 coal).
    if prog.iron_built == 0:
        tasks.append(PlaceIronSmelters(1, initial_coal=5))
        return tasks

    # 4. Optional early hand-mining into iron smelter 1.
    if prog.iron_built == 1 and not prog.handmined and layout.handmine_ore is not None:
        tasks.append(HandmineIron(6))

    # Helper: do we have enough stone (or passive stone drills) for `need` stone?
    def can_afford_stone(need: int) -> bool:
        return sim.inv["stone"] >= need or prog.stone_built > 0

    def can_afford_coal(need: int) -> bool:
        return sim.inv["coal"] >= need or prog.coal_built

    # 5. Mine extra rocks if we need more stone (especially when n_stone == 0 or before stone drills).
    stone_rem = _total_stone_remaining(prog, cfg, layout)
    if prog.stone_built == 0 and sim.inv["stone"] < stone_rem:
        if (hr := _next_unmined_huge_rock(prog, layout)) is not None:
            tasks.append(MineHugeRock(hr))
        if (br := _next_unmined_big_rock(prog, layout)) is not None:
            tasks.append(MineBigRock(br))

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

    # 9. Expand iron smelters.
    if prog.iron_built < n_iron:
        rem = n_iron - prog.iron_built
        if not prog.coal_built:
            # Before coal loop, only allow adding iron 2 if we still have enough coal for iron 2 + coal loop seed.
            if prog.iron_built == 1 and can_afford_stone(10) and sim.inv["coal"] >= 10 + n_coal:
                tasks.append(PlaceIronSmelters(1, initial_coal=5))
        else:
            # With coal loop running, offer small fast-ramp batch (2) and larger batch (4 or all remaining).
            batches = sorted({min(2, rem), min(4, rem), rem})
            for b in batches:
                if can_afford_stone(10 * b):
                    tasks.append(PlaceIronSmelters(b, initial_coal=6))

    # 10. Copper smelters (once coal loop is running and at least 2 iron drills exist).
    if prog.copper_built == 0 and prog.coal_built and prog.iron_built >= 2 and can_afford_stone(10 * n_copper):
        tasks.append(PlaceCopperSmelters(n_copper, initial_coal=6))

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

    # 12. Science (automation vs direct hand-crafted batches).
    if prog.power_built:
        if cfg.use_automation:
            if not prog.auto_started:
                tasks.append(RunAutomationAndAssemblers())
            elif prog.red_loaded < 50:
                tasks.append(CollectAssemblersAndLoadLabs())
        else:
            if prog.red_loaded < 50:
                rem_red = 50 - prog.red_loaded
                batches = sorted({min(20, rem_red), rem_red}) if rem_red > 20 else [rem_red]
                for b in batches:
                    tasks.append(CraftAndLoadRedScience(b))

    # 13. Steel furnace row (can be built any time once coal loop + >= 4 iron exist and stone is ready).
    if (
        not prog.steel_row_built
        and prog.coal_built
        and prog.iron_built >= min(4, n_iron)
        and can_afford_stone(5 * cfg.n_steel_furnaces)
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
        + (2 * rem_red if not (cfg.use_automation and prog.auto_started) else 0)
        + 250
        - sim.inv["iron-plate"]
    )
    iron_rate = max(1, len(layout.iron_slots)) / 260.0  # plates/tick at full buildout
    iron_ticks = max(0, int(iron_needed / iron_rate))

    # Steel smelting time after steel-processing finishes.
    steel_smelt_ticks = math.ceil(50 / cfg.n_steel_furnaces) * 960 + 180
    if prog.red_loaded >= 50:
        sp_rem = max(0, sim.tech_done_tick.get("steel-processing", sim.tick) - sim.tick)
    else:
        sp_rem = math.ceil(rem_red / max(1, cfg.n_labs)) * 300
        if cfg.use_automation and not prog.auto_started:
            sp_rem += math.ceil(10 / max(1, cfg.n_labs)) * 600 + math.ceil(50 / max(1, cfg.n_assemblers)) * 600
        elif cfg.use_automation and prog.auto_started:
            sp_rem += max(0, sim.asm_done_tick - sim.tick)

    return max(iron_ticks, sp_rem) + steel_smelt_ticks


def search_schedule_for_config(
    sites: Sites,
    seed_map: dict,
    prototypes: Prototypes,
    cfg: ScheduleConfig,
    beam_width: int = 20,
    max_depth: int = 28,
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
    macro_iron: int,
    macro_copper: int,
    macro_labs: int,
    macro_asms: int,
    macro_steel: int,
) -> list[ScheduleConfig]:
    """Build a compact set of macro candidates anchored by CP-SAT for Level-2 schedule search."""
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
    iron_opts = sorted({min(n, max_iron) for n in (6, 8, macro_iron) if n <= max_iron}) or [max_iron]
    cop_opts = sorted({min(n, max_cop) for n in (2, macro_copper) if n <= max_cop}) or [max_cop]
    lab_opts = sorted({3, 4})

    candidates: list[ScheduleConfig] = []
    seen: set[ScheduleConfig] = set()

    def add(c: ScheduleConfig):
        if c not in seen:
            seen.add(c)
            candidates.append(c)

    for n_iron in iron_opts:
        for n_cop in cop_opts:
            total_stone_need = 10 * (n_iron - 1) + 10 * n_cop + 20 + 5 + 5 * macro_steel
            stone_opts = [0, 1] if rock_stone >= total_stone_need else [1, 2]
            for n_stone in stone_opts:
                for n_labs in lab_opts:
                    # Hand-crafted red science (no automation research/assemblers overhead)
                    add(ScheduleConfig(
                        n_iron_drills=n_iron,
                        n_copper_drills=n_cop,
                        n_coal_drills=4,
                        n_stone_drills=n_stone,
                        n_labs=n_labs,
                        n_assemblers=0,
                        use_automation=False,
                        n_steel_furnaces=macro_steel,
                    ))
    # Also test CP-SAT's automation=True buildout directly (with 0, 1, and 2 stone drills if rocks allow).
    if macro_asms > 0:
        total_stone_need = 10 * (min(macro_iron, max_iron) - 1) + 10 * min(macro_copper, max_cop) + 20 + 5 + 5 * macro_steel
        for n_stone in ([0, 1, 2] if rock_stone >= total_stone_need else [1, 2]):
            add(ScheduleConfig(
                n_iron_drills=min(macro_iron, max_iron),
                n_copper_drills=min(macro_copper, max_cop),
                n_coal_drills=4,
                n_stone_drills=n_stone,
                n_labs=macro_labs,
                n_assemblers=macro_asms,
                use_automation=True,
                n_steel_furnaces=macro_steel,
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
    macro_iron: int,
    macro_copper: int,
    macro_labs: int,
    macro_asms: int,
    macro_steel: int,
    beam_width: int = 20,
    verbose: bool = False,
) -> ScheduleSearchResult:
    """Run Level-1 candidate generation + Level-2 beam search, then exact-route the top finalists."""
    sites = extract_sites(seed_map, prototypes)
    candidates = generate_macro_candidates(
        sites, seed_map, prototypes,
        macro_iron=macro_iron,
        macro_copper=macro_copper,
        macro_labs=macro_labs,
        macro_asms=macro_asms,
        macro_steel=macro_steel,
    )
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

    # Re-evaluate the top 4 finalists with exact A* routing so obstacle detours are accounted for accurately.
    results.sort(key=lambda r: r.est_ticks)
    best: ScheduleSearchResult | None = None
    for finalist in results[:4]:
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
