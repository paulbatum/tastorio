import unittest

from tastorio.blocks import EntityPlacement
from tastorio.prototypes import Prototypes, default_dump_path
from tastorio.sim import (FUEL_TICKS, MINE_ORE_TICKS, SAFETY, SMELT_TICKS_DRILL, SMELT_TICKS_ORE,
                          WALK_REACH_MARGIN_TICKS, RouteCache, SimState, Smelter)
from tastorio.sites import DrillFurnaceSlot, extract_sites
from tests.test_sites import mini_map

SLOT = DrillFurnaceSlot(drill=(1.0, 1.0), furnace=(1.0, 3.0), direction="south", stand=(3.5, 2.5), distance=0.0)
PACK = "automation-science-pack"


def setUpModule():
    if not default_dump_path().is_file():
        raise unittest.SkipTest("prototype dump missing; run the resources dump first")


class SmelterTest(unittest.TestCase):
    def smelter(self, fuel_until: int = 100_000) -> Smelter:
        return Smelter(SLOT, "iron-plate", last_tick=0, fuel_until=fuel_until)

    def test_drill_rate_and_partial_progress(self):
        sm = self.smelter()
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 3 - 1), 2)
        self.assertEqual(sm.acc, SMELT_TICKS_DRILL - 1)
        self.assertEqual(sm.next_plate_tick(), SMELT_TICKS_DRILL * 3 - 1 + 1 + SAFETY)
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 3), 3)
        self.assertEqual(sm.produced_total, 3)
        sm.take_plates(SMELT_TICKS_DRILL * 3, 2)
        self.assertEqual((sm.stored, sm.produced_total), (1, 3))

    def test_output_caps_at_90(self):
        sm = self.smelter()
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 120), 90)
        self.assertEqual((sm.produced_total, sm.acc), (90, 0))
        sm.take_plates(SMELT_TICKS_DRILL * 120, 90)
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 121), 1)
        self.assertEqual(sm.produced_total, 91)

    def test_hand_fed_ore_smelts_faster_then_falls_back(self):
        sm = self.smelter()
        sm.put_ore(0, 3)
        self.assertEqual(sm.next_plate_tick(), SMELT_TICKS_ORE + SAFETY)
        self.assertEqual(sm.available(SMELT_TICKS_ORE * 3 - 1), 2)
        self.assertEqual(sm.extra_ore, 1)
        self.assertEqual(sm.available(SMELT_TICKS_ORE * 3), 3)
        self.assertEqual(sm.extra_ore, 0)
        self.assertEqual(sm.available(SMELT_TICKS_ORE * 3 + SMELT_TICKS_DRILL), 4)
        self.assertEqual(sm.produced_total, 4)
        plain = self.smelter()
        self.assertLess(plain.available(SMELT_TICKS_ORE * 3), 3)

    def test_fuel_limits_production_and_refuel_extends(self):
        sm = self.smelter(fuel_until=SMELT_TICKS_DRILL * 2)
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 10), 2)
        sm.refuel(SMELT_TICKS_DRILL * 10, 1)
        self.assertEqual(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS["coal"])
        sm.refuel(SMELT_TICKS_DRILL * 10, 2, "wood")
        self.assertEqual(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS["coal"] + 2 * FUEL_TICKS["wood"])
        self.assertEqual(sm.available(SMELT_TICKS_DRILL * 15), 7)

    def test_clone_is_independent(self):
        sm = self.smelter()
        sm.put_ore(0, 2)
        copy = sm.clone()
        copy.available(5000)
        copy.put_ore(5000, 4)
        self.assertEqual((sm.stored, sm.extra_ore, sm.produced_total, sm.last_tick), (0, 2, 0, 0))
        self.assertEqual(copy.extra_ore, 4)


class SimStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.sites = extract_sites(mini_map(), cls.p)

    def state(self, record_steps: bool = True) -> SimState:
        s = SimState(self.sites, self.p, record_steps=record_steps)
        s.inv.update({"coal": 40, "iron-plate": 30, "stone": 20})
        return s

    def labs(self, n: int) -> list[EntityPlacement]:
        stand = self.sites.iron_slots[0].stand
        return [EntityPlacement("lab", (stand[0] + 3.5 * (i - n / 2), stand[1] - 4.5)) for i in range(n)]

    def script(self, s: SimState) -> list[int]:
        slot = self.sites.iron_slots[0]
        s.walk_to(slot.stand, "Walk to iron")
        s.mine_ore(slot.drill, 5, comment="Hand-mine ore")
        s.craft("iron-gear-wheel", 3, "Gears")
        s.place_smelter(slot, "iron-plate", 5, "iron 1", s.iron_smelters)
        s.feed_smelter_ore(s.iron_smelters[0], 5, "Feed ore")
        s.wait(2000)
        s.harvest_smelters(s.iron_smelters)
        s.craft("burner-mining-drill", 1, "Drill")
        s.build(EntityPlacement("burner-mining-drill", self.sites.iron_slots[1].drill, self.sites.iron_slots[1].direction))
        s.inv[PACK] += 10
        s.set_tech("automation")
        done = s.load_labs(self.labs(2), 10, 600)
        return [done, s.iron_smelted_total()]

    def test_record_steps_off_matches_recorded_run(self):
        on, off = self.state(True), self.state(False)
        results = self.script(on), self.script(off)
        self.assertEqual(results[0], results[1])
        for s in (on, off):
            s.harvest_smelters(s.iron_smelters)
        self.assertEqual((on.tick, on.walk_end, on.pos, on.craft_end), (off.tick, off.walk_end, off.pos, off.craft_end))
        self.assertEqual(+on.inv, +off.inv)
        self.assertEqual(on.walk_blocked, off.walk_blocked)
        self.assertEqual(on.iron_smelted_total(), off.iron_smelted_total())
        self.assertGreater(on.iron_smelted_total(), 5)
        self.assertEqual(off.steps, [])
        kinds = {step.kind for step in on.steps}
        self.assertTrue({"walk", "mine", "craft", "build", "put", "take", "wait", "tech"} <= kinds)
        plan = on.to_plan("research automation")
        self.assertEqual((plan.seed, len(plan.steps)), (self.sites.seed, len(on.steps)))
        mine = next(step for step in on.steps if step.kind == "mine")
        self.assertEqual(mine.amount, 5)
        take = next(step for step in on.steps if step.kind == "take")
        self.assertIsNone(take.amount)

    def test_clone_is_independent(self):
        s = self.state()
        self.script(s)
        snapshot = (s.tick, s.pos, s.inv.copy(), len(s.steps), s.iron_smelters[0].stored, list(s.lab_busy_until),
                    s.walk_blocked, len(s.pending))
        c = s.clone()
        c.walk_to(self.sites.copper_slots[0].stand, "Walk to copper")
        c.wait(5000)
        c.harvest_smelters(c.iron_smelters)
        c.inv["coal"] += 100
        c.lab_busy_until[0] = 10**9
        c.craft("stone-furnace", 1)
        c.build(EntityPlacement("stone-furnace", self.sites.copper_slots[0].furnace))
        self.assertEqual(snapshot, (s.tick, s.pos, s.inv, len(s.steps), s.iron_smelters[0].stored,
                                    s.lab_busy_until, s.walk_blocked, len(s.pending)))
        self.assertIsNot(c.iron_smelters[0], s.iron_smelters[0])

    def test_clone_without_steps_continues_identically(self):
        s = self.state()
        self.script(s)
        fast, slow = s.clone(record_steps=False), s.clone()
        self.assertEqual(fast.steps, [])
        self.assertEqual(len(slow.steps), len(s.steps))
        for c in (fast, slow):
            c.wait_and_harvest_plates(c.iron_smelters, "iron-plate", 40, refuel_coal=3)
        self.assertEqual((fast.tick, fast.pos, +fast.inv), (slow.tick, slow.pos, +slow.inv))
        self.assertEqual(fast.steps, [])

    def test_wait_for_item_during_walk_uses_full_quantity_and_reach_margin(self):
        margin = WALK_REACH_MARGIN_TICKS
        for lead in (margin - 1, margin):
            for record_steps in (False, True):
                with self.subTest(lead=lead, record_steps=record_steps):
                    s = self.state(record_steps)
                    s.craft("iron-gear-wheel")
                    s.craft("iron-gear-wheel")
                    ready = s.pending[-1][0]
                    start = s.tick
                    s.walk_end = ready + lead
                    s.wait_for_item("iron-gear-wheel", 2)
                    waits = [step.ticks for step in s.steps if step.kind == "wait"]
                    self.assertEqual(waits, [ready - start] if record_steps and lead < margin else [])
                    self.assertEqual(s.tick, ready if lead < margin else s.walk_end)
                    self.assertEqual(s.inv["iron-gear-wheel"], 2)

    def test_mine_ore_ticks(self):
        s = self.state()
        s.mine_ore((0.5, 0.5), 4, item="copper-ore")
        self.assertEqual((s.tick, s.inv["copper-ore"]), (4 * MINE_ORE_TICKS, 4))

    def test_load_labs_batches_and_overlaps(self):
        s = self.state()
        labs = self.labs(3)
        s.walk_to(self.sites.iron_slots[0].stand)
        s._arrive()
        s.inv[PACK] = 20
        first = len(s.steps)
        t0 = s.tick
        done1 = s.load_labs(labs, 7, 300)
        puts = [step for step in s.steps[first:] if step.kind == "put"]
        self.assertEqual([p.amount for p in puts], [3, 2, 2])
        self.assertEqual(len({p.position for p in puts}), 3)
        self.assertLessEqual(done1, t0 + 3 + 3 * 300 + 60)

        s.wait(400)  # lab 0 still busy, labs 1 and 2 nearly done
        first = len(s.steps)
        done2 = s.load_labs(labs, 5, 300)
        puts = [step for step in s.steps[first:] if step.kind == "put"]
        self.assertEqual(len(puts), 3)
        by_lab = {labs.index(next(l for l in labs if l.position == p.position)): p.amount for p in puts}
        self.assertEqual(by_lab, {0: 1, 1: 2, 2: 2})
        spread = max(s.lab_busy_until) - min(s.lab_busy_until)
        self.assertLessEqual(spread, 300 + 3)
        self.assertEqual(done2, max(s.lab_busy_until) + 60)
        self.assertEqual(s.inv[PACK], 8)

    def test_set_recipe_and_pause(self):
        s = self.state()
        s.set_recipe((5.5, 5.5), "iron-gear-wheel")
        s.pause("done")
        self.assertEqual(s.tick, 1)
        self.assertEqual([step.kind for step in s.steps], ["recipe", "pause"])


class RouteCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Prototypes.load()
        cls.sites = extract_sites(mini_map(), cls.p)

    def test_routes_are_cached_and_stable(self):
        cache = RouteCache(self.sites, self.sites, speed=0.15)
        start, end = self.sites.spawn, self.sites.iron_slots[0].stand
        first = cache.route(start, end)
        self.assertGreater(first[1], 0)
        self.assertIs(cache.route(start, end), first)
        self.assertEqual(cache.walk_time(start, end), first[1])
        self.assertEqual(len(cache._static), 1)
        self.assertEqual(cache.route(start, start), ((), 0))

    def test_dynamic_routes_avoid_static_cache(self):
        cache = RouteCache(self.sites)
        start, end = self.sites.spawn, self.sites.copper_slots[0].stand
        blocked = frozenset(self.sites.walk_blocked)
        first = cache.route(start, end, blocked)
        self.assertIs(cache.route(start, end, blocked), first)
        self.assertEqual(cache._static, {})
        self.assertEqual(first[0][-1], end)

    def test_static_cache_skips_points_blocked_after_build(self):
        end = self.sites.iron_slots[0].stand
        tile = (int(end[0] // 1), int(end[1] // 1))
        after = type(self.sites)(**{**self.sites.__dict__, "walk_blocked": self.sites.walk_blocked | {tile}})
        cache = RouteCache(self.sites, after)
        waypoints, ticks = cache.route(self.sites.spawn, end)
        self.assertEqual(cache._static, {})
        self.assertGreater(ticks, 0)


if __name__ == "__main__":
    unittest.main()
