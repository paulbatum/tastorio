"""Cloneable TAS simulation engine for schedule search.

`SimState` tracks the character (tick, position, inventory, hand-crafting queue) and conservative models of the
machines it builds (drill-fed furnaces, the self-feeding coal loop, stone drills, labs). Every action advances the
state exactly as the runner would; with `record_steps=True` it also emits the matching `Step`s. As in the runner, steps
after a walk run while its final leg is under way: reach-limited steps (build, put, take, recipe) fire once the target
comes into reach, and only `mine` and `walk` wait for arrival. Search code clones
states cheaply with `record_steps=False`, then replays the winning schedule with `record_steps=True` to get the `Plan`.
"""
from __future__ import annotations

import dataclasses
import math
from collections import Counter
from dataclasses import dataclass, field

from tastorio.blocks import CoalLoop, EntityPlacement, placement_tiles
from tastorio.burner import walk_ticks
from tastorio.prototypes import Prototypes
from tastorio.sites import DrillFurnaceSlot, Point, Sites, Tile, walk_path
from tastorio.steps import Plan, Step

SAFETY = 24  # tick buffer for plate/craft readiness
FUEL_TICKS = {"coal": 1520, "wood": 760}  # conservative burn ticks per fuel item (real drill: 1600t, furnace: 2667t)
SMELT_TICKS_DRILL = 252  # conservative ticks per plate when drill-limited (real 240)
SMELT_TICKS_ORE = 204  # conservative ticks per plate while hand-fed ore remains (real 192)
# Character activity durations must not exceed the runner's: when the sim runs behind, a later `wait` for crafts
# queued earlier ends before the items exist. Production models are the conservative side instead.
MINE_ORE_TICKS = 121  # ticks per hand-mined ore (120 mining + 1 per operation, measured)
OUTPUT_CAP = 90  # furnace output stack is 100; stop counting at 90
STONE_DRILL_FUEL_TICKS = 1450  # conservative burn ticks per coal in a stone drill
LAB_DONE_MARGIN = 60
# The runner fires build/put/take as soon as the target centre is within ~10.8-11.5 tiles (reach 10 plus the entity's
# half-size, measured from traces); model reach entry slightly late so the sim never credits a take too early.
REACH_ENTRY_MARGIN = 0.7
ARRIVAL_MARGIN = 2  # items must be ready this many ticks before arrival to skip an explicit `wait`

Route = tuple[tuple[Point, ...], int]


def reach_entry_distance(path: list[Point], target: Point, radius: float) -> float | None:
    """Distance along the polyline `path` at which it first comes within `radius` of `target`, or None if never."""
    run = 0.0
    for p, q in zip(path, path[1:]):
        fx, fy = p[0] - target[0], p[1] - target[1]
        c = fx * fx + fy * fy - radius * radius
        if c <= 0:
            return run
        length = math.dist(p, q)
        if length > 0:
            # Smallest u in [0, length] with |p + u * (q - p) / length - target| = radius.
            b = (fx * (q[0] - p[0]) + fy * (q[1] - p[1])) / length
            if (disc := b * b - c) >= 0 and 0 <= (u := -b - math.sqrt(disc)) <= length:
                return run + u
        run += length
    return None


@dataclass(slots=True)
class Smelter:
    """A burner drill feeding a stone furnace, optionally topped up with hand-mined ore."""
    slot: DrillFurnaceSlot
    item: str  # "iron-plate" or "copper-plate"
    last_tick: int
    fuel_until: int
    stored: int = 0
    acc: int = 0  # ticks of progress toward the next plate
    extra_ore: int = 0  # hand-fed ore not yet smelted
    produced_total: int = 0

    def _advance(self, now: int):
        if now <= self.last_tick:
            return
        t, end = self.last_tick, min(now, self.fuel_until)
        while t < end and self.stored < OUTPUT_CAP:
            if self.extra_ore > 0:
                need = max(0, SMELT_TICKS_ORE - self.acc)
                if end - t < need:
                    self.acc += end - t
                    break
                t += need
                self.acc = 0
                self.extra_ore -= 1
                made = 1
            else:
                made, self.acc = divmod(self.acc + end - t, SMELT_TICKS_DRILL)
                t = end
                made = min(made, OUTPUT_CAP - self.stored)
            self.stored += made
            self.produced_total += made
        if self.stored >= OUTPUT_CAP:
            self.stored = OUTPUT_CAP
            self.acc = 0
        self.last_tick = now

    def available(self, now: int) -> int:
        self._advance(now)
        return self.stored

    def take_plates(self, now: int, count: int):
        self._advance(now)
        self.stored = max(0, self.stored - count)

    def next_plate_tick(self) -> int:
        rate = SMELT_TICKS_ORE if self.extra_ore > 0 else SMELT_TICKS_DRILL
        return self.last_tick + max(1, rate - self.acc) + SAFETY

    def refuel(self, now: int, amount: int, fuel_item: str = "coal"):
        self._advance(now)
        self.fuel_until = max(self.fuel_until, now) + amount * FUEL_TICKS[fuel_item]

    def put_ore(self, now: int, count: int):
        self._advance(now)
        self.extra_ore += count

    def clone(self) -> Smelter:
        return Smelter(self.slot, self.item, self.last_tick, self.fuel_until, self.stored, self.acc,
                       self.extra_ore, self.produced_total)


@dataclass(slots=True)
class CoalLoopState:
    loop: CoalLoop
    start_tick: int
    taken: list[int] = field(default_factory=list)

    def available(self, idx: int, now: int) -> int:
        # Each drill nets >= 1 coal per 300 ticks, capped at 46 so >= 4 coal always stays in the loop.
        elapsed = max(0, now - self.start_tick - 300)
        return min(46, max(0, elapsed // 300 - self.taken[idx]))

    def total_available(self, now: int) -> int:
        return sum(self.available(i, now) for i in range(len(self.loop.drills)))

    def clone(self) -> CoalLoopState:
        return CoalLoopState(self.loop, self.start_tick, list(self.taken))


@dataclass(slots=True)
class StoneDrillState:
    drill: EntityPlacement
    chest: Point
    stand: Point
    start_tick: int
    fuel_until: int
    taken: int = 0

    def available(self, now: int) -> int:
        elapsed = min(now, self.fuel_until) - self.start_tick - 240
        if elapsed < 250:
            return 0
        return max(0, elapsed // 250 - self.taken)

    def clone(self) -> StoneDrillState:
        return StoneDrillState(self.drill, self.chest, self.stand, self.start_tick, self.fuel_until, self.taken)


class RouteCache:
    """Memoised walk routes. Routes clear of `sites_after` (every planned building) stay valid all run and are shared;
    other routes are keyed by the current `walk_blocked` set."""

    def __init__(self, sites: Sites, sites_after: Sites | None = None, speed: float = 0.15):
        self.sites = sites
        self.sites_after = sites_after
        self.speed = speed
        self._static: dict[tuple[float, float, float, float], Route | None] = {}
        self._dynamic: dict[tuple[tuple[float, float, float, float], frozenset[Tile]], Route] = {}
        self._views: dict[frozenset[Tile], Sites] = {}

    def view(self, walk_blocked: set[Tile] | frozenset[Tile] | None = None) -> Sites:
        """`sites` with `walk_blocked` replacing its walk-blocked tiles."""
        if walk_blocked is None:
            return self.sites
        blocked = frozenset(walk_blocked)
        if (view := self._views.get(blocked)) is None:
            view = self._views[blocked] = dataclasses.replace(self.sites, walk_blocked=blocked)
        return view

    def _ticks(self, start: Point, waypoints: tuple[Point, ...]) -> int:
        pts = (start, *waypoints)
        return sum(walk_ticks(a, b, self.speed) for a, b in zip(pts, pts[1:]))

    def route(self, start: Point, end: Point, walk_blocked: set[Tile] | frozenset[Tile] | None = None) -> Route:
        """Waypoints from `start` to `end` and the total walk ticks."""
        if math.dist(start, end) <= 0.1:
            return (), 0
        key = (round(start[0], 2), round(start[1], 2), round(end[0], 2), round(end[1], 2))
        after = self.sites_after
        if after is not None and after.clear(start) and after.clear(end):
            if key not in self._static:
                try:
                    waypoints = tuple(after.route(start, end))
                    self._static[key] = waypoints, self._ticks(start, waypoints)
                except ValueError:
                    self._static[key] = None
            if (found := self._static[key]) is not None:
                return found
        view = self.view(walk_blocked)
        dkey = (key, view.walk_blocked)
        if (found := self._dynamic.get(dkey)) is None:
            waypoints = tuple(view.route(start, end))
            found = self._dynamic[dkey] = waypoints, self._ticks(start, waypoints)
        return found

    def walk_time(self, start: Point, end: Point) -> int:
        return self.route(start, end)[1]


class SimState:
    """Stateful TAS compiler tracking simulated tick, inventory, crafts, and machine production."""

    def __init__(self, sites: Sites, prototypes: Prototypes, sites_after: Sites | None = None,
                 route_cache: RouteCache | None = None, record_steps: bool = True, fast_routing: bool = False):
        self.sites = sites
        self.sites_after = sites_after
        self.p = prototypes
        self.reach = prototypes.character.reach_distance - 0.8
        self.reach_entry = prototypes.character.reach_distance + REACH_ENTRY_MARGIN
        self.speed = prototypes.character.running_speed
        self.route_cache = route_cache or RouteCache(sites, sites_after, self.speed)
        self.record_steps = record_steps
        self.fast_routing = fast_routing
        self.tick = 0
        self.walk_end = 0  # tick the current walk arrives; later steps overlap its final leg
        self.leg: tuple[int, Point, Point, int] | None = None  # (start tick, from, to, ticks) of the final walk leg
        self.pos: Point = sites.spawn
        self.walk_blocked: frozenset[Tile] = frozenset(sites.walk_blocked)
        self.steps: list[Step] = []
        self.inv: Counter[str] = Counter({
            "wood": 1, "pistol": 1, "firearm-magazine": 2,
            "burner-mining-drill": 1, "stone-furnace": 1,
        })
        self.craft_end = 0
        self.pending: list[tuple[int, str, int]] = []  # (ready_tick, item, count)
        self.iron_smelters: list[Smelter] = []
        self.copper_smelters: list[Smelter] = []
        self.coal_state: CoalLoopState | None = None
        self.stone_drills: list[StoneDrillState] = []
        self.power_built = False
        self.boiler_fuel_until = 0
        self.labs_built = 0
        self.lab_busy_until: list[int] = []
        self.active_tech: str | None = None
        self.tech_done_tick: dict[str, int] = {}
        self.asm_done_tick = 0
        self.asm_packs: list[int] = []
        self.steel_row_built = False

    def clone(self, record_steps: bool | None = None) -> SimState:
        """Independent copy sharing immutable map data and the route cache."""
        new = object.__new__(SimState)
        new.__dict__.update(self.__dict__)
        if record_steps is not None:
            new.record_steps = record_steps
        new.steps = list(self.steps) if new.record_steps else []
        new.inv = self.inv.copy()
        new.pending = list(self.pending)
        new.iron_smelters = [sm.clone() for sm in self.iron_smelters]
        new.copper_smelters = [sm.clone() for sm in self.copper_smelters]
        new.coal_state = self.coal_state.clone() if self.coal_state else None
        new.stone_drills = [sd.clone() for sd in self.stone_drills]
        new.lab_busy_until = list(self.lab_busy_until)
        new.tech_done_tick = dict(self.tech_done_tick)
        new.asm_packs = list(self.asm_packs)
        return new

    # --- Character -----------------------------------------------------------------------------------------------

    def sync_crafts(self):
        if not self.pending:
            return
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
        if self.record_steps:
            self.steps.append(Step("wait", ticks=ticks, comment=comment))
        self.tick += ticks
        self.sync_crafts()

    def walk_to(self, target: Point, comment: str = ""):
        """Walk to `target`. The runner issues one `walk` step per waypoint, each waiting for the previous walk to
        arrive, and runs the steps after the last one while it walks: `tick` moves to the start of the final leg."""
        if math.dist(self.pos, target) <= 0.1:
            return
        if self.fast_routing and not self.record_steps:
            dist = math.dist(self.pos, target)
            factor = 1.15 if dist > 25 else 1.05
            legs = [(self.pos, target, math.ceil(walk_ticks(self.pos, target, self.speed) * factor))]
        else:
            waypoints, _ = self.route_cache.route(self.pos, target, self.walk_blocked)
            pts = (self.pos, *waypoints)
            legs = [(a, b, walk_ticks(a, b, self.speed)) for a, b in zip(pts, pts[1:])]
            if self.record_steps:
                for x, y in waypoints:
                    self.steps.append(Step("walk", x=x, y=y, comment=comment if (x, y) == target else "Walk around obstacles"))
        start = max(self.tick, self.walk_end) + sum(ticks for _, _, ticks in legs[:-1])
        a, b, ticks = legs[-1]
        self.leg = (start, a, b, ticks)
        self.walk_end = start + ticks
        self.tick = start
        self.pos = target
        self.sync_crafts()

    def _arrive(self):
        if self.walk_end > self.tick:
            self.tick = self.walk_end
            self.sync_crafts()

    def reach_tick(self, target: Point) -> int:
        """First tick a reach-limited step (build, put, take, recipe) aimed at `target` can run. The runner retries
        such steps every tick, so they fire as soon as the final walk leg brings `target` into reach."""
        if self.walk_end <= self.tick or self.leg is None:
            return self.tick
        start, a, b, ticks = self.leg
        path = walk_path(a, b)
        entry = reach_entry_distance(path, target, self.reach_entry)
        length = math.dist(path[0], path[1]) + math.dist(path[1], path[2])
        if entry is None or length <= 0:
            return self.walk_end
        return min(self.walk_end, max(self.tick, start + math.ceil(ticks * entry / length)))

    def _reach(self, target: Point, not_before: int = 0):
        """Advance to the tick a reach-limited step aimed at `target` runs (no earlier than `not_before`)."""
        tick = max(self.reach_tick(target), not_before)
        if tick > self.tick:
            self.tick = tick
            self.sync_crafts()

    def ensure_stand(self, stand: Point, target: Point, comment: str = ""):
        if math.dist(self.pos, target) > self.reach:
            self.walk_to(stand, comment)

    def craft(self, recipe: str, count: int = 1, comment: str | None = None):
        if count <= 0:
            return
        self.sync_crafts()
        dur_ticks = self._consume_for_craft(recipe, count)
        if self.record_steps:
            self.steps.append(Step("craft", recipe=recipe, amount=count, comment=comment))
        self.tick += 1
        start = max(self.craft_end, self.tick)
        self.craft_end = start + dur_ticks
        r = self.p.recipes[recipe]
        prod_item, prod_amt = r.products[0]
        if count > 1 and recipe == "automation-science-pack":
            # Factorio crafts all intermediate gears first, then finishes 1 pack every `unit_ticks`.
            unit_ticks = math.ceil(r.energy * 60) + 1
            sub_ticks = dur_ticks - unit_ticks * count
            for i in range(1, count + 1):
                self.pending.append((start + sub_ticks + unit_ticks * i + SAFETY, prod_item, prod_amt))
        else:
            self.pending.append((self.craft_end + SAFETY, prod_item, prod_amt * count))

    def _consume_for_craft(self, recipe: str, count: int) -> int:
        """Deduct ingredients (hand-crafting intermediates as Factorio does) and return total crafting ticks."""
        r = self.p.recipes[recipe]
        total_ticks = (math.ceil(r.energy * 60) + 1) * count  # +1 tick per craft in Factorio 2.1's queue
        for ing, amt in r.ingredients:
            need, have = amt * count, self.inv[ing]
            if have >= need:
                self.inv[ing] -= need
                continue
            self.inv[ing] = 0
            short = need - have
            if ing not in self.p.recipes:
                raise RuntimeError(f"missing {short} raw ingredient {ing} to craft {count}x {recipe}")
            sub_prod = self.p.recipes[ing].products[0][1]
            sub_times = math.ceil(short / sub_prod)
            total_ticks += self._consume_for_craft(ing, sub_times)
            if (leftover := sub_times * sub_prod - short) > 0:
                self.inv[ing] += leftover
        return total_ticks

    def wait_for_item(self, item: str, need: int = 1) -> int:
        """Return the tick `need` `item` are in inventory. A step missing items retries silently while the character
        walks, so a `wait` is only added when the items would not be ready on arrival."""
        self.sync_crafts()
        available = self.inv[item]
        if available >= need:
            return self.tick
        # The hand-crafting queue finishes in order. Use the batch that completes the requested quantity.
        for ready, product, count in self.pending:
            if product != item:
                continue
            available += count
            if available >= need:
                if ready > self.walk_end - ARRIVAL_MARGIN:
                    self.wait(ready - self.tick)
                return ready
        raise RuntimeError(f"missing {need} {item} (have {self.inv[item]})")

    def build(self, placement: EntityPlacement, comment: str | None = None):
        tiles = set(placement_tiles(placement, self.p))
        cx, cy = math.floor(self.pos[0]), math.floor(self.pos[1])
        if (cx, cy) in tiles:
            # Step off the footprint so we never trap ourselves.
            view = self.route_cache.view(self.walk_blocked)
            cand = [(cx + dx + 0.5, cy + dy + 0.5) for dx in range(-3, 4) for dy in range(-3, 4)
                    if (cx + dx, cy + dy) not in tiles and view.clear((cx + dx + 0.5, cy + dy + 0.5))]
            if cand:
                self.walk_to(min(cand, key=lambda p: math.dist(p, self.pos)), "Step clear of build footprint")
        self._reach(placement.position, self.wait_for_item(placement.item, 1))
        if self.record_steps:
            self.steps.append(Step("build", x=placement.position[0], y=placement.position[1],
                                   item=placement.item, direction=placement.direction, comment=comment))
        self.inv[placement.item] -= 1
        self.tick += 1
        self.walk_blocked = self.walk_blocked | tiles
        self.sync_crafts()

    def put(self, pos: Point, item: str, amount: int, inventory: str, comment: str | None = None):
        if amount <= 0:
            return
        self._reach(pos, self.wait_for_item(item, amount))
        if self.record_steps:
            self.steps.append(Step("put", x=pos[0], y=pos[1], item=item, amount=amount, inventory=inventory,
                                   comment=comment))
        self.inv[item] -= amount
        self.tick += 1
        self.sync_crafts()

    def take(self, pos: Point, item: str, amount: int, inventory: str, comment: str | None = None):
        if amount <= 0:
            return
        self._reach(pos)
        if self.record_steps:
            self.steps.append(Step("take", x=pos[0], y=pos[1], item=item, amount=amount, inventory=inventory,
                                   comment=comment))
        self.inv[item] += amount
        self.tick += 1
        self.sync_crafts()

    def take_all(self, pos: Point, item: str, conservative_amt: int, inventory: str, comment: str | None = None):
        """Take every `item` (amount=None) so the real inventory is always >= the simulated `conservative_amt`."""
        self._reach(pos)
        if self.record_steps:
            self.steps.append(Step("take", x=pos[0], y=pos[1], item=item, inventory=inventory, comment=comment))
        self.inv[item] += conservative_amt
        self.tick += 1
        self.sync_crafts()

    def mine_entity(self, pos: Point, ticks: int, yields: dict[str, int], comment: str | None = None):
        self._arrive()
        if self.record_steps:
            self.steps.append(Step("mine", x=pos[0], y=pos[1], amount=1, comment=comment))
        self.tick += ticks
        for item, amt in yields.items():
            self.inv[item] += amt
        self.sync_crafts()

    def mine_ore(self, pos: Point, count: int, ticks_per_ore: int = MINE_ORE_TICKS, item: str = "iron-ore",
                 comment: str | None = None):
        if count <= 0:
            return
        self._arrive()
        if self.record_steps:
            self.steps.append(Step("mine", x=pos[0], y=pos[1], amount=count, comment=comment))
        self.tick += count * ticks_per_ore
        self.inv[item] += count
        self.sync_crafts()

    def set_tech(self, tech: str, comment: str | None = None):
        if self.record_steps:
            self.steps.append(Step("tech", tech=tech, comment=comment))
        self.active_tech = tech

    def set_recipe(self, pos: Point, recipe: str, comment: str | None = None):
        self._reach(pos)
        if self.record_steps:
            self.steps.append(Step("recipe", x=pos[0], y=pos[1], recipe=recipe, comment=comment))
        self.tick += 1
        self.sync_crafts()

    def pause(self, comment: str | None = None):
        if self.record_steps:
            self.steps.append(Step("pause", comment=comment))

    # --- Machines ------------------------------------------------------------------------------------------------

    def place_smelter(self, slot: DrillFurnaceSlot, item: str, fuel_amount: int, label: str,
                      smelters: list[Smelter], fuel_item: str = "coal"):
        self.ensure_stand(slot.stand, slot.drill, f"Walk to {label}")
        self.build(EntityPlacement("burner-mining-drill", slot.drill, slot.direction), f"Place {label} drill")
        self.build(EntityPlacement("stone-furnace", slot.furnace), f"Place {label} furnace")
        self.put(slot.drill, fuel_item, fuel_amount, "fuel", f"Fuel {label} drill")
        self.put(slot.furnace, fuel_item, fuel_amount, "fuel", f"Fuel {label} furnace")
        # First ore takes 240 ticks + 192 ticks to smelt: count plates from tick + 192 + SAFETY.
        smelters.append(Smelter(slot=slot, item=item, last_tick=self.tick + 192 + SAFETY,
                                fuel_until=self.tick + fuel_amount * FUEL_TICKS[fuel_item]))

    def feed_smelter_ore(self, smelter: Smelter, count: int, comment: str | None = None):
        if count <= 0:
            return
        ore = smelter.item.replace("-plate", "-ore")
        self.ensure_stand(smelter.slot.stand, smelter.slot.furnace, f"Walk to {smelter.item} cluster")
        self.put(smelter.slot.furnace, ore, count, "input", comment)
        smelter.put_ore(self.tick, count)

    def harvest_smelters(self, smelters: list[Smelter], refuel_coal: int = 0, stop_at: int | None = None,
                         reserve_coal: int = 0) -> int:
        """Walk as needed and harvest ready plates from `smelters`; optionally top up fuel, keeping `reserve_coal`."""
        total = 0
        for sm in smelters:
            if stop_at is not None and self.inv[sm.item] >= stop_at and refuel_coal <= 0:
                break
            avail = sm.available(self.tick)
            need_fuel = (refuel_coal > 0 and sm.fuel_until - self.tick < 2500
                         and self.inv["coal"] - reserve_coal >= 2 * refuel_coal)
            min_take = 3 if refuel_coal > 0 else 1
            if avail < min_take and not need_fuel:
                continue
            self.ensure_stand(sm.slot.stand, sm.slot.furnace, f"Walk to {sm.item} cluster")
            self._reach(sm.slot.furnace)
            avail = sm.available(self.tick)
            if stop_at is not None:
                avail = min(avail, max(0, stop_at - self.inv[sm.item]))
            if avail >= min_take:
                comment = f"Take {sm.item} (~{avail}+)" if self.record_steps else None
                self.take_all(sm.slot.furnace, sm.item, avail, "output", comment)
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
        cs = self.coal_state
        if cs is None or cs.total_available(self.tick) <= 0:
            return 0
        self.walk_to(cs.loop.stand, "Walk to coal loop")
        gained = 0
        for i, d in enumerate(cs.loop.drills):
            self._reach(d.position)
            if (avail := cs.available(i, self.tick)) > 0:
                self.take(d.position, "coal", avail, "fuel",
                          f"Take {avail} coal from coal loop" if self.record_steps else None)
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
            self._reach(sd.chest)
            if (avail := sd.available(self.tick)) > 0:
                self.take(sd.chest, "stone", avail, "chest", f"Take {avail} stone" if self.record_steps else None)
                sd.taken += avail
                gained += avail
            if need_fuel:
                self.put(sd.drill.position, "coal", refuel_coal, "fuel", "Refuel stone drill")
                if self.tick > sd.fuel_until:
                    sd.start_tick += self.tick - sd.fuel_until
                    sd.fuel_until = self.tick + refuel_coal * STONE_DRILL_FUEL_TICKS
                else:
                    sd.fuel_until += refuel_coal * STONE_DRILL_FUEL_TICKS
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

    def wait_and_harvest_plates(self, smelters: list[Smelter], item: str, target_inv: int, refuel_coal: int = 3,
                                reserve_coal: int = 0):
        """Harvest plates from `smelters` until `self.inv[item] >= target_inv`, refuelling from coal beyond
        `reserve_coal`."""
        for _ in range(200):
            if self.inv[item] >= target_inv:
                return
            if refuel_coal > 0 and self.coal_state is not None:
                low = [sm for sm in smelters if sm.fuel_until - self.tick < 2500]
                if low and self.inv["coal"] < 2 * refuel_coal * len(low):
                    self.ensure_coal(min(60, 2 * refuel_coal * len(low)))
            self.harvest_smelters(smelters, refuel_coal=refuel_coal, stop_at=target_inv if refuel_coal == 0 else None,
                                  reserve_coal=reserve_coal)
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

    def load_labs(self, labs: list[EntityPlacement], count: int, pack_ticks: int) -> int:
        """Spread `count` red science across `labs`, each pack to the lab that frees up first, one `put` per lab.
        Returns the tick by which every lab has finished its queue."""
        busy = self.lab_busy_until
        busy.extend([0] * (len(labs) - len(busy)))
        if count > 0:
            self._reach(labs[0].position, self.wait_for_item("automation-science-pack", count))
            shares = [0] * len(labs)
            for _ in range(count):
                i = min(range(len(labs)), key=lambda j: max(busy[j], self.tick) + shares[j] * pack_ticks)
                shares[i] += 1
            for i, (lab, amt) in enumerate(zip(labs, shares)):
                if amt > 0:
                    self.put(lab.position, "automation-science-pack", amt, "input",
                             f"Load {amt} red science into lab {i + 1}" if self.record_steps else None)
                    busy[i] = max(busy[i], self.tick) + amt * pack_ticks
        return max(busy[:len(labs)], default=self.tick) + LAB_DONE_MARGIN

    def _smelted_total(self, smelters: list[Smelter]) -> int:
        for sm in smelters:
            sm._advance(self.tick)
        return sum(sm.produced_total for sm in smelters)

    def iron_smelted_total(self) -> int:
        return self._smelted_total(self.iron_smelters)

    def copper_smelted_total(self) -> int:
        return self._smelted_total(self.copper_smelters)

    def to_plan(self, goal: str, map_gen_settings: dict | None = None) -> Plan:
        return Plan(goal=goal, seed=self.sites.seed, steps=list(self.steps), map_gen_settings=map_gen_settings)
