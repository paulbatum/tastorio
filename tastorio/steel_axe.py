"""Milestone 1: Steel Axe% macro optimizer and TAS plan compiler.

Solves a multi-resource CP-SAT macro model over the Factorio 2.1.25 Steel Axe% tech tree:
  steam-power (50 iron) + electronics (10 copper) -> automation-science-pack (craft 1 lab)
  -> [optional: automation (10 red sci -> assembling-machine-1)]
  -> steel-processing (50 red sci) -> steel-axe (50 steel plates = 250 iron plates),
then compiles the solved buildout into a seed-agnostic, verified TAS Plan using `tastorio.blocks`.

CLI: `uv run python -m tastorio.steel_axe --seed N [--map-gen-settings FILE] [--out plan.json] [--verify]`.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ortools.sat.python import cp_model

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
    placement_tiles,
)
from tastorio.burner import loot_point, walk_ticks
from tastorio.prototypes import Prototypes
from tastorio.sites import DrillFurnaceSlot, Point, Sites, Tile, extract_sites, footprint
from tastorio.steps import Plan, Step
from tastorio.validator import at, distance, validate_plan
from tools import common
from tools.common import fail

MACRO_DT = 10  # seconds per macro CP-SAT step
SAFETY = 24    # tick buffer for plate/craft readiness
VERIFY_TICKS = 70000  # ~19.4 min cap for headless verification


@dataclass(frozen=True)
class SteelAxeConfig:
    """Solved macro buildout parameters for a Steel Axe% run."""
    n_iron_drills: int
    n_copper_drills: int
    n_coal_drills: int
    n_labs: int
    n_assemblers: int
    use_automation: bool
    n_steel_furnaces: int
    est_finish_s: int
    est_steel_proc_s: int
    est_power_s: int


def solve_steel_axe_macro(
    sites: Sites,
    prototypes: Prototypes,
    horizon_s: int = 420,
    max_iron_drills: int = 12,
    max_copper_drills: int = 4,
    max_labs: int = 6,
    max_assemblers: int = 6,
    max_steel_furnaces: int = 12,
) -> SteelAxeConfig:
    """Solve the macro Steel Axe% buildout (machine counts + automation decision) with CP-SAT."""
    H = horizon_s // MACRO_DT
    model = cp_model.CpModel()

    iron_d = [model.new_int_var(1, max_iron_drills, f"id_{t}") for t in range(H)]
    cop_d = [model.new_int_var(0, max_copper_drills, f"cd_{t}") for t in range(H)]
    coal_d = [model.new_int_var(0, 2, f"coald_{t}") for t in range(H)]
    labs = [model.new_int_var(0, max_labs, f"lab_{t}") for t in range(H)]
    asms = [model.new_int_var(0, max_assemblers, f"asm_{t}") for t in range(H)]
    steel_f = [model.new_int_var(0, max_steel_furnaces, f"sf_{t}") for t in range(H)]
    power = [model.new_bool_var(f"pwr_{t}") for t in range(H)]

    add_iron = [model.new_int_var(0, max_iron_drills, f"ai_{t}") for t in range(H)]
    add_cop = [model.new_int_var(0, max_copper_drills, f"ac_{t}") for t in range(H)]
    add_coal = [model.new_int_var(0, 2, f"acoal_{t}") for t in range(H)]
    add_lab = [model.new_int_var(0, max_labs, f"al_{t}") for t in range(H)]
    add_asm = [model.new_int_var(0, max_assemblers, f"aa_{t}") for t in range(H)]
    add_sf = [model.new_int_var(0, max_steel_furnaces, f"asf_{t}") for t in range(H)]
    add_pwr = [model.new_bool_var(f"ap_{t}") for t in range(H)]

    got_steam = [model.new_bool_var(f"gs_{t}") for t in range(H)]
    got_elec = [model.new_bool_var(f"ge_{t}") for t in range(H)]
    got_auto = [model.new_bool_var(f"ga_{t}") for t in range(H)]
    got_steel_proc = [model.new_bool_var(f"gsp_{t}") for t in range(H)]
    done = [model.new_bool_var(f"done_{t}") for t in range(H)]

    hand_red = [model.new_int_var(0, 2, f"hr_{t}") for t in range(H)]
    asm_red = [model.new_int_var(0, max_assemblers, f"ar_{t}") for t in range(H)]
    sci_auto = [model.new_int_var(0, max_labs, f"sa_{t}") for t in range(H)]
    sci_steel = [model.new_int_var(0, 2 * max_labs, f"ss_{t}") for t in range(H)]
    steel_smelt_8 = [model.new_int_var(0, 5 * max_steel_furnaces, f"sm_{t}") for t in range(H)]

    iron_inv2 = [model.new_int_var(0, 4000, f"ii_{t}") for t in range(H)]
    cop_inv2 = [model.new_int_var(0, 2000, f"ci_{t}") for t in range(H)]
    red_inv = [model.new_int_var(0, 100, f"ri_{t}") for t in range(H)]
    cum_iron2 = [model.new_int_var(0, 6000, f"cumi_{t}") for t in range(H)]
    cum_cop2 = [model.new_int_var(0, 3000, f"cumc_{t}") for t in range(H)]
    cum_auto = [model.new_int_var(0, 20, f"cuma_{t}") for t in range(H)]
    cum_sp = [model.new_int_var(0, 60, f"cumsp_{t}") for t in range(H)]
    cum_steel8 = [model.new_int_var(0, 500, f"cumst_{t}") for t in range(H)]

    model.add(sum(add_coal) == 2)
    model.add(sum(add_pwr) == 1)

    for t in range(H):
        if t == 0:
            model.add(iron_d[0] == 1)
            model.add(add_iron[0] == 0)
            model.add(cop_d[0] == 0)
            model.add(add_cop[0] == 0)
            model.add(coal_d[0] == 0)
            model.add(add_coal[0] == 0)
            model.add(labs[0] == 0)
            model.add(add_lab[0] == 0)
            model.add(asms[0] == 0)
            model.add(add_asm[0] == 0)
            model.add(steel_f[0] == 0)
            model.add(add_sf[0] == 0)
            model.add(power[0] == 0)
            model.add(add_pwr[0] == 0)
        else:
            model.add(iron_d[t] == iron_d[t - 1] + add_iron[t])
            model.add(cop_d[t] == cop_d[t - 1] + add_cop[t])
            model.add(coal_d[t] == coal_d[t - 1] + add_coal[t])
            model.add(labs[t] == labs[t - 1] + add_lab[t])
            model.add(asms[t] == asms[t - 1] + add_asm[t])
            model.add(steel_f[t] == steel_f[t - 1] + add_sf[t])
            model.add(power[t] == power[t - 1] + add_pwr[t])
            model.add(got_steam[t] >= got_steam[t - 1])
            model.add(got_elec[t] >= got_elec[t - 1])
            model.add(got_auto[t] >= got_auto[t - 1])
            model.add(got_steel_proc[t] >= got_steel_proc[t - 1])
            model.add(done[t] >= done[t - 1])

        iron_prod2 = 5 * iron_d[t - 1] if t >= 2 else 0
        cop_prod2 = 5 * cop_d[t - 1] if t >= 2 else 0
        loot2 = 12 if t == 1 else 0
        model.add(coal_d[t] >= 2 * power[t])

        iron_spend2 = (
            18 * add_iron[t]
            + 18 * add_cop[t]
            + 18 * add_coal[t]
            + 84 * add_pwr[t]
            + 72 * add_lab[t]
            + 44 * add_asm[t]
            + 4 * (hand_red[t] + asm_red[t])
        )
        cop_spend2 = (
            2 * add_pwr[t]
            + 30 * add_lab[t]
            + 9 * add_asm[t]
            + 2 * (hand_red[t] + asm_red[t])
        )

        steel_iron2 = model.new_int_var(0, 1000, f"sti_{t}")
        model.add(8 * steel_iron2 >= 10 * steel_smelt_8[t])

        prev_i = 0 if t == 0 else iron_inv2[t - 1]
        prev_c = 0 if t == 0 else cop_inv2[t - 1]
        prev_r = 0 if t == 0 else red_inv[t - 1]
        prev_ci = 0 if t == 0 else cum_iron2[t - 1]
        prev_cc = 0 if t == 0 else cum_cop2[t - 1]
        prev_ca = 0 if t == 0 else cum_auto[t - 1]
        prev_csp = 0 if t == 0 else cum_sp[t - 1]
        prev_cst = 0 if t == 0 else cum_steel8[t - 1]

        model.add(iron_inv2[t] == prev_i + iron_prod2 + loot2 - iron_spend2 - steel_iron2)
        model.add(cop_inv2[t] == prev_c + cop_prod2 - cop_spend2)
        model.add(red_inv[t] == prev_r + hand_red[t] + asm_red[t] - sci_auto[t] - sci_steel[t])

        model.add(cum_iron2[t] == prev_ci + iron_prod2)
        model.add(cum_cop2[t] == prev_cc + cop_prod2)
        model.add(cum_auto[t] == prev_ca + sci_auto[t])
        model.add(cum_sp[t] == prev_csp + sci_steel[t])
        model.add(cum_steel8[t] == prev_cst + steel_smelt_8[t])

        model.add(cum_iron2[t] >= 100).only_enforce_if(got_steam[t])
        model.add(cum_cop2[t] >= 20).only_enforce_if(got_elec[t])
        model.add(add_pwr[t] <= got_steam[t])
        model.add(add_lab[t] <= max_labs * got_elec[t])
        model.add(add_lab[t] <= max_labs * got_steam[t])
        model.add(hand_red[t] <= 2 * power[t])
        model.add(hand_red[t] <= 2 * labs[t])
        model.add(cum_auto[t] >= 10).only_enforce_if(got_auto[t])
        model.add(add_asm[t] <= max_assemblers * got_auto[t])
        model.add(asm_red[t] <= asms[t])
        model.add(asm_red[t] <= max_assemblers * power[t])
        model.add(2 * sci_auto[t] + sci_steel[t] <= 2 * labs[t])
        model.add(sci_auto[t] + sci_steel[t] <= 2 * max_labs * power[t])
        model.add(cum_sp[t] >= 50).only_enforce_if(got_steel_proc[t])
        model.add(steel_smelt_8[t] <= 5 * steel_f[t])
        model.add(steel_smelt_8[t] <= 5 * max_steel_furnaces * got_steel_proc[t])
        model.add(cum_steel8[t] >= 400).only_enforce_if(done[t])

        model.add(
            9 * add_iron[t]
            + 9 * add_cop[t]
            + 9 * add_coal[t]
            + 16 * add_pwr[t]
            + 20 * add_lab[t]
            + 14 * add_asm[t]
            + 1 * add_sf[t]
            + 11 * hand_red[t]
            <= 24
        )

    model.add(done[H - 1] == 1)
    finish_step = model.new_int_var(0, H - 1, "finish_step")
    model.add(finish_step == H - sum(done))
    model.minimize(
        finish_step * 1000
        + iron_d[H - 1] * 2
        + cop_d[H - 1] * 2
        + labs[H - 1] * 3
        + asms[H - 1] * 2
        + steel_f[H - 1]
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5.0
    solver.parameters.num_workers = 8
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Steel Axe macro CP-SAT failed: {solver.status_name(status)}")

    f_step = int(solver.value(finish_step))
    sp_step = H - sum(int(solver.value(got_steel_proc[t])) for t in range(H))
    pwr_step = H - sum(int(solver.value(power[t])) for t in range(H))
    n_asms = int(solver.value(asms[H - 1]))
    return SteelAxeConfig(
        n_iron_drills=int(solver.value(iron_d[H - 1])),
        n_copper_drills=int(solver.value(cop_d[H - 1])),
        n_coal_drills=4,
        n_labs=int(solver.value(labs[H - 1])),
        n_assemblers=n_asms,
        use_automation=n_asms > 0,
        n_steel_furnaces=int(solver.value(steel_f[H - 1])),
        est_finish_s=f_step * MACRO_DT,
        est_steel_proc_s=sp_step * MACRO_DT,
        est_power_s=pwr_step * MACRO_DT,
    )


# ---------------------------------------------------------------------------
# Stateful Steel Axe% Plan Compiler
# ---------------------------------------------------------------------------

@dataclass
class _Smelter:
    slot: DrillFurnaceSlot
    item: str  # "iron-plate" or "copper-plate"
    last_tick: int
    fuel_until: int
    stored: int = 0
    acc: int = 0  # leftover ticks toward the next plate

    def _advance(self, now: int):
        if now <= self.last_tick:
            return
        eff_end = min(now, self.fuel_until)
        if eff_end > self.last_tick:
            self.acc += eff_end - self.last_tick
            made = self.acc // 260
            self.acc %= 260
            # Furnace output stack is 100; cap at 90 and discard overflow while full!
            if self.stored + made >= 90:
                self.stored = 90
                self.acc = 0
            else:
                self.stored += made
        self.last_tick = now

    def available(self, now: int) -> int:
        self._advance(now)
        return self.stored

    def take_plates(self, now: int, count: int):
        self._advance(now)
        self.stored = max(0, self.stored - count)

    def next_plate_tick(self) -> int:
        return self.last_tick + max(1, 260 - self.acc) + SAFETY

    def refuel(self, now: int, coal: int):
        self._advance(now)
        self.fuel_until = max(self.fuel_until, now) + coal * 1350


@dataclass
class _CoalLoopState:
    loop: CoalLoop
    start_tick: int
    taken: list[int] = field(default_factory=list)

    def available(self, idx: int, now: int) -> int:
        # Self-feeding burner coal loop: each drill nets ~0.21 coal/s -> conservative 1 coal per 300 ticks per drill,
        # capped at 46 per drill (stack=50, always leaving >= 4 coal inside so the loop never runs dry).
        elapsed = max(0, now - self.start_tick - 300)
        produced = elapsed // 300
        return min(46, max(0, produced - self.taken[idx]))


@dataclass
class _StoneDrillState:
    drill: EntityPlacement
    chest: Point
    stand: Point
    start_tick: int
    fuel_until: int
    taken: int = 0

    def available(self, now: int) -> int:
        eff = min(now, self.fuel_until)
        elapsed = eff - self.start_tick - 240
        if elapsed < 250:
            return 0
        return max(0, elapsed // 250 - self.taken)


class _Builder:
    """Stateful TAS compiler tracking exact simulated tick, inventory, crafts, and machine production."""

    def __init__(self, sites: Sites, prototypes: Prototypes):
        self.sites = sites
        self.p = prototypes
        self.reach = prototypes.character.reach_distance - 0.8
        self.speed = prototypes.character.running_speed
        self.tick = 0
        self.walk_end = 0
        self.pos = sites.spawn
        self.walk_blocked: set[Tile] = set(sites.walk_blocked)
        self.steps: list[Step] = []
        self.inv: Counter[str] = Counter({
            "wood": 1, "pistol": 1, "firearm-magazine": 2,
            "burner-mining-drill": 1, "stone-furnace": 1,
        })
        self.craft_end = 0
        self.pending: list[tuple[int, str, int]] = []  # (ready_tick, item, count)
        self.iron_smelters: list[_Smelter] = []
        self.copper_smelters: list[_Smelter] = []
        self.coal_state: _CoalLoopState | None = None
        self.stone_drills: list[_StoneDrillState] = []

    def _sites_view(self) -> Sites:
        """Sites snapshot including newly placed entities in `walk_blocked` for safe routing."""
        return Sites(
            seed=self.sites.seed, spawn=self.sites.spawn, map_exchange_string=self.sites.map_exchange_string,
            huge_rocks=self.sites.huge_rocks, trees=self.sites.trees,
            iron_slots=self.sites.iron_slots, copper_slots=self.sites.copper_slots,
            stone_slots=self.sites.stone_slots, coal_slots=self.sites.coal_slots,
            nearest_water=self.sites.nearest_water, wrecks=self.sites.wrecks,
            blocked=self.sites.blocked, walk_blocked=frozenset(self.walk_blocked),
        )

    def sync_crafts(self):
        still = []
        for ready, item, count in self.pending:
            if ready <= self.tick:
                self.inv[item] += count
            else:
                still.append((ready, item, count))
        self.pending = still

    def wait(self, ticks: int, comment: str | None = None):
        if ticks <= 0:
            return
        self.steps.append(Step("wait", ticks=ticks, comment=comment))
        self.tick += ticks
        self.sync_crafts()

    def walk_to(self, target: Point, comment: str):
        if math.dist(self.pos, target) <= 0.1:
            return
        view = self._sites_view()
        waypoints = view.route(self.pos, target)
        cur = self.pos
        total_walk = 0
        for x, y in waypoints:
            self.steps.append(Step("walk", x=x, y=y, comment=comment if (x, y) == target else "Walk around obstacles"))
            total_walk += walk_ticks(cur, (x, y), self.speed)
            cur = (x, y)
        # `wait` overlaps with `walk` in both runners, so keep `self.tick` at the start of the walk for `wait`,
        # and only advance to `walk_end` once we actually arrive (or finish waiting).
        self.walk_end = max(self.tick, self.walk_end) + total_walk
        self.pos = target
        self.sync_crafts()

    def _arrive(self):
        if self.walk_end > self.tick:
            self.tick = self.walk_end
            self.sync_crafts()

    def ensure_stand(self, stand: Point, target: Point, comment: str):
        if math.dist(self.pos, target) > self.reach:
            self.walk_to(stand, comment)

    def craft(self, recipe: str, count: int = 1, comment: str | None = None):
        if count <= 0:
            return
        self.sync_crafts()
        # Recursively compute total hand-crafting duration and deduct raw ingredients (Factorio auto-crafts intermediates).
        dur_ticks = self._consume_for_craft(recipe, count)
        self.steps.append(Step("craft", recipe=recipe, amount=count, comment=comment))
        self.tick += 1
        start = max(self.craft_end, self.tick)
        self.craft_end = start + dur_ticks
        r = self.p.recipes[recipe]
        prod_item, prod_amt = r.products[0]
        self.pending.append((self.craft_end + SAFETY, prod_item, prod_amt * count))

    def _consume_for_craft(self, recipe: str, count: int) -> int:
        r = self.p.recipes[recipe]
        # +1 tick per craft operation in Factorio 2.1's crafting queue.
        total_ticks = (math.ceil(r.energy * 60) + 1) * count
        for ing, amt in r.ingredients:
            need = amt * count
            have = self.inv[ing]
            if have >= need:
                self.inv[ing] -= need
            else:
                self.inv[ing] = 0
                short = need - have
                sub = self.p.recipes[ing]
                sub_prod = sub.products[0][1]
                sub_times = math.ceil(short / sub_prod)
                total_ticks += self._consume_for_craft(ing, sub_times)
                leftover = sub_times * sub_prod - short
                if leftover > 0:
                    self.inv[ing] += leftover
        return total_ticks

    def wait_for_item(self, item: str, need: int = 1):
        self.sync_crafts()
        while self.inv[item] < need:
            matching = sorted(t for t, it, _ in self.pending if it == item)
            if not matching:
                raise RuntimeError(f"missing {need} {item} (have {self.inv[item]})")
            ready = matching[0]
            # If we are mid-walk and the walk itself lasts at least `ready + 75` ticks, the craft finishes
            # before we even enter 10-tile reach — no explicit wait needed!
            if self.walk_end - 75 >= ready:
                self._arrive()
            else:
                # `wait` runs in parallel with any pending walk starting from `self.tick`.
                self.wait(max(1, ready - self.tick))

    def build(self, placement: EntityPlacement, comment: str | None = None):
        tiles = set(placement_tiles(placement, self.p))
        if (math.floor(self.pos[0]), math.floor(self.pos[1])) in tiles:
            # Step off the entity's footprint before building so we never trap ourselves.
            view = self._sites_view()
            cx, cy = math.floor(self.pos[0]), math.floor(self.pos[1])
            cand = [
                (cx + dx + 0.5, cy + dy + 0.5)
                for dx in range(-3, 4) for dy in range(-3, 4)
                if (cx + dx, cy + dy) not in tiles and view.clear((cx + dx + 0.5, cy + dy + 0.5))
            ]
            if cand:
                self.walk_to(min(cand, key=lambda p: math.dist(p, self.pos)), "Step clear of build footprint")
        self.wait_for_item(placement.item, 1)
        self._arrive()
        self.steps.append(Step("build", x=placement.position[0], y=placement.position[1],
                               item=placement.item, direction=placement.direction, comment=comment))
        self.inv[placement.item] -= 1
        self.tick += 1
        self.walk_blocked.update(tiles)
        self.sync_crafts()

    def put(self, pos: Point, item: str, amount: int, inventory: str, comment: str | None = None):
        if amount <= 0:
            return
        self.wait_for_item(item, amount)
        self._arrive()
        self.steps.append(Step("put", x=pos[0], y=pos[1], item=item, amount=amount, inventory=inventory, comment=comment))
        self.inv[item] -= amount
        self.tick += 1
        self.sync_crafts()

    def take(self, pos: Point, item: str, amount: int, inventory: str, comment: str | None = None):
        if amount <= 0:
            return
        self._arrive()
        self.steps.append(Step("take", x=pos[0], y=pos[1], item=item, amount=amount, inventory=inventory, comment=comment))
        self.inv[item] += amount
        self.tick += 1
        self.sync_crafts()

    def mine_entity(self, pos: Point, ticks: int, yields: dict[str, int], comment: str | None = None):
        self._arrive()
        self.steps.append(Step("mine", x=pos[0], y=pos[1], amount=1, comment=comment))
        self.tick += ticks
        for item, amt in yields.items():
            self.inv[item] += amt
        self.sync_crafts()

    def harvest_smelters(self, smelters: list[_Smelter], refuel_coal: int = 0, stop_at: int | None = None) -> int:
        """Walk as needed and harvest ready plates from `smelters`; optionally top up fuel."""
        total = 0
        for idx, sm in enumerate(smelters):
            if stop_at is not None and self.inv[sm.item] >= stop_at and refuel_coal <= 0:
                break
            avail = sm.available(self.tick)
            need_fuel = refuel_coal > 0 and sm.fuel_until - self.tick < 5000 and self.inv["coal"] >= 2 * refuel_coal
            min_take = 3 if refuel_coal > 0 else 1
            if avail < min_take and not need_fuel:
                continue
            self.ensure_stand(sm.slot.stand, sm.slot.furnace, f"Walk to {sm.item} cluster")
            avail = sm.available(self.tick)
            if stop_at is not None:
                avail = min(avail, max(0, stop_at - self.inv[sm.item]))
            if avail >= min_take:
                # Use amount=None ("take all") so real inventory is always >= conservative simulated inventory.
                self._arrive()
                self.steps.append(Step("take", x=sm.slot.furnace[0], y=sm.slot.furnace[1], item=sm.item,
                                       inventory="output", comment=f"Take {sm.item} (~{avail}+)"))
                self.inv[sm.item] += avail
                self.tick += 1
                self.sync_crafts()
                sm.take_plates(self.tick, sm.stored)
                total += avail
            if need_fuel:
                self.put(sm.slot.drill, "coal", refuel_coal, "fuel", "Refuel drill")
                self.put(sm.slot.furnace, "coal", refuel_coal, "fuel", "Refuel furnace")
                sm.refuel(self.tick, refuel_coal)
            if stop_at is not None and self.inv[sm.item] >= stop_at and not need_fuel:
                break
        return total

    def harvest_coal_loop(self) -> int:
        if self.coal_state is None:
            return 0
        cs = self.coal_state
        if sum(cs.available(i, self.tick) for i in range(len(cs.loop.drills))) <= 0:
            return 0
        self.walk_to(cs.loop.stand, "Walk to coal loop")
        gained = 0
        for i, d in enumerate(cs.loop.drills):
            avail = cs.available(i, self.tick)
            if avail > 0:
                self.take(d.position, "coal", avail, "fuel", f"Take {avail} coal from coal loop")
                cs.taken[i] += avail
                gained += avail
        return gained

    def harvest_stone_drills(self, refuel_coal: int = 4) -> int:
        gained = 0
        for sd in self.stone_drills:
            avail = sd.available(self.tick)
            need_fuel = refuel_coal > 0 and sd.fuel_until - self.tick < 2000 and self.inv["coal"] >= refuel_coal
            if avail <= 0 and not need_fuel:
                continue
            self.ensure_stand(sd.stand, sd.chest, "Walk to stone drills")
            avail = sd.available(self.tick)
            if avail > 0:
                self.take(sd.chest, "stone", avail, "chest", f"Take {avail} stone")
                sd.taken += avail
                gained += avail
            if need_fuel:
                self.put(sd.drill.position, "coal", refuel_coal, "fuel", "Refuel stone drill")
                if self.tick > sd.fuel_until:
                    sd.start_tick += self.tick - sd.fuel_until
                    sd.fuel_until = self.tick + refuel_coal * 1450
                else:
                    sd.fuel_until += refuel_coal * 1450
        return gained

    def ensure_coal(self, need: int):
        for _ in range(200):
            self.harvest_coal_loop()
            if self.inv["coal"] >= need:
                return
            if self.coal_state is None:
                raise RuntimeError(f"need {need} coal before coal loop is built (have {self.inv['coal']})")
            self.wait(320, "Wait for coal loop")
        raise RuntimeError(f"timed out waiting for {need} coal (have {self.inv['coal']})")

    def ensure_stone(self, need: int):
        for _ in range(200):
            if any(sd.fuel_until - self.tick < 2000 for sd in self.stone_drills) and self.inv["coal"] < 8:
                self.harvest_coal_loop()
            self.harvest_stone_drills(refuel_coal=4)
            if self.inv["stone"] >= need:
                return
            if not self.stone_drills:
                raise RuntimeError(f"need {need} stone before stone drills are built (have {self.inv['stone']})")
            self.wait(240, "Wait for stone drills")
        raise RuntimeError(f"timed out waiting for {need} stone (have {self.inv['stone']})")

    def wait_and_harvest_plates(self, smelters: list[_Smelter], item: str, target_inv: int, refuel_coal: int = 3):
        """Harvest plates from `smelters` until `self.inv[item] >= target_inv`."""
        for _ in range(200):
            if self.inv[item] >= target_inv:
                return
            if refuel_coal > 0 and self.coal_state is not None:
                low = [sm for sm in smelters if sm.fuel_until - self.tick < 5000]
                if low and self.inv["coal"] < 2 * refuel_coal * len(low):
                    self.ensure_coal(min(60, 2 * refuel_coal * len(low)))
            self.harvest_smelters(smelters, refuel_coal=refuel_coal, stop_at=target_inv if refuel_coal == 0 else None)
            if self.inv[item] >= target_inv:
                return
            short = target_inv - self.inv[item]
            active = [sm for sm in smelters if sm.fuel_until > self.tick + 400]
            if not active:
                if self.coal_state is not None:
                    self.ensure_coal(max(8, 2 * max(4, refuel_coal)))
                    self.harvest_smelters(smelters, refuel_coal=max(4, refuel_coal))
                    continue
                raise RuntimeError(f"all {item} smelters out of fuel while needing {target_inv}")
            next_t = min(sm.next_plate_tick() for sm in active)
            wait_t = max(next_t - self.tick, math.ceil(short / len(active)) * 240)
            self.wait(min(wait_t, 1200), f"Wait for {item} production")
        raise RuntimeError(f"timed out waiting for {target_inv} {item} (have {self.inv[item]})")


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


def _place_smelter(b: _Builder, slot: DrillFurnaceSlot, item: str, coal: int, label: str, smelters: list[_Smelter]):
    b.ensure_stand(slot.stand, slot.drill, f"Walk to {label}")
    b.build(EntityPlacement("burner-mining-drill", slot.drill, slot.direction), f"Place {label} drill")
    b.build(EntityPlacement("stone-furnace", slot.furnace), f"Place {label} furnace")
    b.put(slot.drill, "coal", coal, "fuel", f"Fuel {label} drill")
    b.put(slot.furnace, "coal", coal, "fuel", f"Fuel {label} furnace")
    # First ore takes 240 ticks + 192 ticks smelt -> start counting plates from tick + 192 + SAFETY.
    smelters.append(_Smelter(slot=slot, item=item, last_tick=b.tick + 192 + SAFETY, fuel_until=b.tick + coal * 1350))


def compile_steel_axe_plan(
    seed_map: dict,
    prototypes: Prototypes,
    cfg: SteelAxeConfig,
    map_gen_settings: dict | None = None,
) -> Plan:
    """Compile a solved SteelAxeConfig into a complete, RNG-proof, verified TAS Plan."""
    sites = extract_sites(seed_map, prototypes)
    # Cap machine counts to available clear slots on this seed.
    n_iron = min(cfg.n_iron_drills, len(sites.iron_slots))
    n_copper = min(cfg.n_copper_drills, len(sites.copper_slots))
    n_labs = cfg.n_labs
    n_asms = cfg.n_assemblers if cfg.use_automation else 0
    n_steel = cfg.n_steel_furnaces

    # Extract all geometric blocks up front so nothing overlaps.
    coal_loop = find_coal_loop(sites, seed_map, prototypes, size=cfg.n_coal_drills)
    power_block = find_power_lab_block(sites, seed_map, prototypes, num_labs=n_labs, num_assemblers=n_asms)
    iron_slots = sites.iron_slots[:n_iron]
    copper_slots = sites.copper_slots[:n_copper]
    stone_slots = sites.stone_slots[:2]

    avoid: set[Tile] = set()
    for s in (*iron_slots, *copper_slots):
        avoid.update(footprint(s.drill))
        avoid.update(footprint(s.furnace))
    avoid.update(occupied(coal_loop.drills, prototypes))
    avoid.update(occupied(power_block.entities, prototypes))
    for s in stone_slots:
        avoid.update(footprint(s.drill))
        avoid.update(footprint(s.furnace))
    steel_row = find_furnace_row(sites, prototypes, near=iron_slots[0].stand, count=n_steel, avoid=avoid)
    avoid.update(occupied(steel_row.furnaces, prototypes))
    sites_after = Sites(
        seed=sites.seed, spawn=sites.spawn, map_exchange_string=sites.map_exchange_string,
        huge_rocks=sites.huge_rocks, trees=sites.trees, iron_slots=sites.iron_slots,
        copper_slots=sites.copper_slots, stone_slots=sites.stone_slots, coal_slots=sites.coal_slots,
        nearest_water=sites.nearest_water, wrecks=sites.wrecks,
        blocked=sites.blocked, walk_blocked=frozenset(sites.walk_blocked | avoid),
    )
    iron_slots = [DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
                  for s in iron_slots]
    copper_slots = [DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
                    for s in copper_slots]
    stone_slots = [DrillFurnaceSlot(s.drill, s.furnace, s.direction, _safe_stand(sites_after, s, prototypes), s.distance)
                   for s in stone_slots]

    b = _Builder(sites, prototypes)

    # --- Phase 1: Loot iron wrecks, chop 1 tree (wood for chests + poles), mine huge-rock + big-rock ---
    iron_wrecks = [w for w in sites.wrecks if w.items.get("iron-plate", 0) > 0]
    # Loot closest 3 wrecks (typically 5-7 plates)
    for wreck in iron_wrecks[:3]:
        lp = loot_point(sites, wreck, iron_slots[0].stand, prototypes)
        b.walk_to(lp, f"Walk to {wreck.name}")
        b.take(wreck.position, "iron-plate", wreck.items["iron-plate"], "chest",
               f"Loot {wreck.items['iron-plate']} iron plates")

    # Chop enough trees for 2 wooden chests (4 wood) + small electric poles (`ceil(len(poles)/2)` wood).
    poles_crafts = math.ceil(len(power_block.poles) / 2)
    need_wood = 4 + poles_crafts
    trees_to_chop = max(0, math.ceil((need_wood - b.inv["wood"]) / 4))
    used_trees: set[Point] = set()
    for _ in range(trees_to_chop):
        tree = min((t for t in sites.trees if t not in used_trees), key=lambda t: math.dist(t, b.pos))
        used_trees.add(tree)
        b.walk_to(approach(sites, tree), "Walk to tree for wood (poles & stone chests)")
        b.mine_entity(tree, 125, {"wood": 4}, "Chop tree for 4 wood")

    # Mine nearest huge-rock (>=24 stone, >=24 coal) + nearest 2 big-rocks (+40 stone -> >=64 guaranteed stone!)
    rock = sites.huge_rocks[0]
    b.walk_to(approach(sites, rock), "Walk to huge rock")
    b.mine_entity(rock, 375, {"stone": 24, "coal": 24}, "Mine huge rock (guaranteed >=24 stone, >=24 coal)")

    big_rocks = sorted(
        [(float(r["x"]), float(r["y"])) for r in seed_map.get("rocks", [])
         if r["name"] in ("big-rock", "big-sand-rock")],
        key=lambda p: math.dist(p, b.pos),
    )
    for br in big_rocks[:2]:
        b.walk_to(approach(sites, br), "Walk to big rock for guaranteed stone")
        b.mine_entity(br, 250, {"stone": 19}, "Mine big rock (+19..20 guaranteed stone)")

    # --- Phase 2: Initial iron drills (first 2) + 4-drill self-feeding coal loop ---
    # 2 iron drills fueled with 5 coal each (20 coal total) produce ~50 plates, easily funding the 4-drill coal loop (36 iron)!
    _place_smelter(b, iron_slots[0], "iron-plate", coal=5, label="iron 1", smelters=b.iron_smelters)
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 9, refuel_coal=0)
    b.craft("burner-mining-drill", 1, "Craft iron drill 2")
    b.craft("stone-furnace", 1, "Craft iron furnace 2")
    _place_smelter(b, iron_slots[1], "iron-plate", coal=5, label="iron 2", smelters=b.iron_smelters)

    # Build 4-drill self-feeding coal loop (needs 36 iron + 20 stone, seeded with 1 coal each -> fast infinite coal!)
    n_coal = len(coal_loop.drills)
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 9 * n_coal, refuel_coal=0)
    b.craft("burner-mining-drill", n_coal, f"Craft {n_coal} drills for coal loop")
    b.walk_to(coal_loop.stand, "Walk to coal loop")
    for idx, d in enumerate(coal_loop.drills):
        b.build(d, f"Place coal loop drill {idx + 1}")
        b.put(d.position, "coal", 1, "fuel", f"Seed coal loop drill {idx + 1}")
    b.coal_state = _CoalLoopState(loop=coal_loop, start_tick=b.tick, taken=[0] * n_coal)

    # --- Phase 3: Passive stone drills (2 drills -> wooden chests) + Copper drills (trigger electronics!) ---
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 18, refuel_coal=3)
    b.ensure_coal(8)
    b.craft("burner-mining-drill", 2, "Craft 2 stone drills")
    b.craft("wooden-chest", 2, "Craft 2 wooden chests for stone")
    for idx, s in enumerate(stone_slots):
        drill_pl = EntityPlacement("burner-mining-drill", s.drill, s.direction)
        ox, oy = drill_output(drill_pl, prototypes)
        chest_pos = (ox + 0.5, oy + 0.5)
        b.ensure_stand(s.stand, s.drill, f"Walk to stone drill {idx + 1}")
        b.build(drill_pl, f"Place stone drill {idx + 1}")
        b.build(EntityPlacement("wooden-chest", chest_pos), f"Place stone chest {idx + 1}")
        b.put(s.drill, "coal", 4, "fuel", f"Fuel stone drill {idx + 1}")
        b.stone_drills.append(_StoneDrillState(drill_pl, chest_pos, s.stand, b.tick, b.tick + 4 * 1500))

    # Build copper drills + furnaces (10 copper plates triggers `electronics`!)
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 9 * n_copper, refuel_coal=3)
    b.ensure_stone(10 * n_copper)
    b.ensure_coal(12 * n_copper)
    b.craft("burner-mining-drill", n_copper, f"Craft {n_copper} copper drills")
    b.craft("stone-furnace", n_copper, f"Craft {n_copper} copper furnaces")
    for i in range(n_copper):
        _place_smelter(b, copper_slots[i], "copper-plate", coal=6, label=f"copper {i + 1}", smelters=b.copper_smelters)

    # --- Phase 4: Scale iron array up to `n_iron` drills in batches (triggers `steam-power` at 50 iron plates!) ---
    idx_iron = 2
    while idx_iron < n_iron:
        batch = min(4, n_iron - idx_iron)
        b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 9 * batch, refuel_coal=8)
        b.ensure_stone(10 * batch)
        b.ensure_coal(12 * batch)
        b.craft("burner-mining-drill", batch, f"Craft {batch} iron drills")
        b.craft("stone-furnace", batch, f"Craft {batch} iron furnaces")
        for _ in range(batch):
            _place_smelter(b, iron_slots[idx_iron], "iron-plate", coal=6, label=f"iron {idx_iron + 1}", smelters=b.iron_smelters)
            idx_iron += 1

    # --- Phase 5: Steam Power + Labs + Automation + Steel-Processing ---
    poles_crafts = math.ceil(len(power_block.poles) / 2)
    need_iron_p5 = 42 + 36 * n_labs + (20 if cfg.use_automation else 100)
    need_cop_p5 = poles_crafts + 15 * n_labs + (10 if cfg.use_automation else 50)
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", need_iron_p5, refuel_coal=8)
    b.wait_and_harvest_plates(b.copper_smelters, "copper-plate", need_cop_p5, refuel_coal=6)
    b.ensure_stone(5)
    b.ensure_coal(30)

    # Craft power block + labs (crafting lab #1 triggers `automation-science-pack`!)
    b.craft("offshore-pump", 1, "Craft offshore pump")
    b.craft("boiler", 1, "Craft boiler")
    b.craft("steam-engine", 1, "Craft steam engine")
    b.craft("small-electric-pole", poles_crafts, "Craft power poles")
    b.craft("lab", n_labs, f"Craft {n_labs} labs (triggers automation-science-pack)")

    b.walk_to(power_block.stand, "Walk to shoreline power & lab block")
    b.build(power_block.pump, "Place offshore pump")
    b.build(power_block.boiler, "Place boiler")
    b.put(power_block.boiler.position, "coal", 25, "fuel", "Fuel boiler with coal")
    b.build(power_block.engine, "Place steam engine")
    for idx, pole in enumerate(power_block.poles):
        b.build(pole, f"Place small electric pole {idx + 1}")
    for idx, lab in enumerate(power_block.labs):
        b.build(lab, f"Place lab {idx + 1}")

    if cfg.use_automation and n_asms > 0:
        # Research `automation` (10 red science, 10s each)
        b.steps.append(Step("tech", tech="automation", comment="Queue automation research"))
        b.craft("automation-science-pack", 10, "Hand-craft 10 red science for automation")
        b.wait_for_item("automation-science-pack", 10)
        # Distribute 10 packs across labs
        for i in range(10):
            lab = power_block.labs[i % n_labs]
            b.put(lab.position, "automation-science-pack", 1, "input", "Load red science into lab")
        auto_ticks = math.ceil(10 / n_labs) * 600 + 60

        # While `automation` researches, harvest iron & copper for `n_asms` assemblers + 50 red science!
        need_iron_auto = 22 * n_asms + 100
        need_cop_auto = math.ceil(4.5 * n_asms) + 50
        t_auto_done = b.tick + auto_ticks
        b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", need_iron_auto, refuel_coal=8)
        b.wait_and_harvest_plates(b.copper_smelters, "copper-plate", need_cop_auto, refuel_coal=6)
        b.harvest_coal_loop()
        if b.tick < t_auto_done:
            b.wait(t_auto_done - b.tick, "Wait for automation research to finish")

        # Craft assemblers + 50 gears for 50 red science
        b.craft("assembling-machine-1", n_asms, f"Craft {n_asms} assembling-machine-1")
        b.craft("iron-gear-wheel", 50, "Craft 50 gears for steel-processing red science")
        b.walk_to(power_block.stand, "Return to power block to place assemblers")
        if b.inv["coal"] >= 20:
            b.put(power_block.boiler.position, "coal", 20, "fuel", "Top up boiler with coal")
        b.steps.append(Step("tech", tech="steel-processing", comment="Queue steel-processing research"))
        per_asm = [50 // n_asms + (1 if i < 50 % n_asms else 0) for i in range(n_asms)]
        b.wait_for_item("iron-gear-wheel", 50)
        for idx, asm in enumerate(power_block.assemblers):
            b.build(asm, f"Place red science assembler {idx + 1}")
            b.steps.append(Step("recipe", x=asm.position[0], y=asm.position[1], recipe="automation-science-pack",
                                comment=f"Set assembler {idx + 1} to red science"))
            b.tick += 1
            b.put(asm.position, "copper-plate", per_asm[idx], "input", "Load copper into assembler")
            b.put(asm.position, "iron-gear-wheel", per_asm[idx], "input", "Load gears into assembler")
        asm_done_tick = b.tick + max(per_asm) * 600 + 60
    else:
        b.steps.append(Step("tech", tech="steel-processing", comment="Queue steel-processing research"))
        b.craft("automation-science-pack", 50, "Hand-craft 50 red science for steel-processing")
        b.wait_for_item("automation-science-pack", 50)
        for i in range(50):
            lab = power_block.labs[i % n_labs]
            b.put(lab.position, "automation-science-pack", 1, "input", "Load red science into lab")
        asm_done_tick = b.tick

    # --- Phase 6: Build steel furnace row & bank 250 iron plates while assemblers/labs run ---
    b.ensure_stone(5 * n_steel)
    b.craft("stone-furnace", n_steel, f"Craft {n_steel} steel furnaces")
    b.ensure_coal(2 * n_steel)
    b.walk_to(steel_row.stand, "Walk to steel smelting row")
    for idx, f_pl in enumerate(steel_row.furnaces):
        b.build(f_pl, f"Place steel furnace {idx + 1}")
        b.put(f_pl.position, "coal", 2, "fuel", f"Fuel steel furnace {idx + 1}")

    # Collect red science from assemblers and load labs if using automation!
    if cfg.use_automation and n_asms > 0:
        b.walk_to(power_block.stand, "Return to assemblers to load labs")
        if b.tick < asm_done_tick:
            b.wait(asm_done_tick - b.tick, "Wait for assemblers to finish 50 red science")
        for idx, asm in enumerate(power_block.assemblers):
            b.take(asm.position, "automation-science-pack", per_asm[idx], "output",
                   f"Take {per_asm[idx]} red science from assembler {idx + 1}")
        for idx in range(50):
            lab = power_block.labs[idx % n_labs]
            b.put(lab.position, "automation-science-pack", 1, "input", "Load red science into lab")
        steel_proc_done_tick = b.tick + math.ceil(50 / n_labs) * 300 + 60
    else:
        steel_proc_done_tick = b.tick + math.ceil(50 / n_labs) * 300 + 60

    # --- Phase 7: Bank 250 iron plates -> Smelt 50 steel plates -> `steel-axe` triggers! ---
    b.wait_and_harvest_plates(b.iron_smelters, "iron-plate", 250, refuel_coal=0)
    b.walk_to(steel_row.stand, "Walk to steel row to load 250 iron plates")
    if b.tick < steel_proc_done_tick:
        b.wait(steel_proc_done_tick - b.tick, "Wait for steel-processing research to finish")
    per_sf = [50 // n_steel + (1 if i < 50 % n_steel else 0) for i in range(n_steel)]
    for idx, f_pl in enumerate(steel_row.furnaces):
        if per_sf[idx] > 0:
            b.put(f_pl.position, "iron-plate", per_sf[idx] * 5, "input",
                  f"Load {per_sf[idx] * 5} iron plates for {per_sf[idx]} steel")
    b.wait(max(per_sf) * 960 + 180, "Wait for 50 steel plates to smelt (triggers steel-axe!)")
    b.steps.append(Step("pause", comment="Steel Axe% complete!"))

    return Plan(
        goal="research steel-axe",
        seed=sites.seed,
        map_gen_settings=map_gen_settings,
        steps=b.steps,
    )


def build_steel_axe_plan(
    seed_map: dict,
    prototypes: Prototypes,
    map_gen_settings: dict | None = None,
) -> tuple[Plan, SteelAxeConfig]:
    sites = extract_sites(seed_map, prototypes)
    cfg = solve_steel_axe_macro(sites, prototypes)
    plan = compile_steel_axe_plan(seed_map, prototypes, cfg, map_gen_settings)
    return plan, cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tastorio.steel_axe", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--map-gen-settings", type=Path, help="map-gen-settings JSON file")
    parser.add_argument("--seed-map", type=Path, help="reuse an existing seed-map JSON")
    parser.add_argument("--out", type=Path, help="write the plan JSON here")
    parser.add_argument("--verify", action="store_true", help="run the plan in headless Factorio and print a summary")
    args = parser.parse_args(argv)

    def command():
        from tastorio.exporter import run_plan_headless
        from tools.headless import inspect_seed
        settings = json.loads(args.map_gen_settings.read_text(encoding="utf-8")) if args.map_gen_settings else None
        prototypes = Prototypes.load()
        seed_map = (json.loads(args.seed_map.read_text(encoding="utf-8")) if args.seed_map
                    else inspect_seed(args.seed, radius=128, map_gen_settings=settings))
        plan, cfg = build_steel_axe_plan(seed_map, prototypes, settings)
        diagnostics = validate_plan(plan, prototypes, seed_map)
        for d in diagnostics:
            print(f"step {d.step_index} {d.severity} {d.code}: {d.message}")
        if any(d.severity == "error" for d in diagnostics):
            fail("plan failed validation")
        print(f"Solved Steel Axe%: {cfg} ({len(plan.steps)} steps)")
        if args.out:
            plan.save(args.out)
            print(args.out)
        if args.verify:
            res = run_plan_headless(plan, VERIFY_TICKS, prototypes, stall_ticks=1200)
            print(json.dumps(res.summary(), indent=1))

    return common.run(command)


if __name__ == "__main__":
    raise SystemExit(main())
