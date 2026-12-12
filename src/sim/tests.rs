use super::test_support::mini_map;
use super::*;
use crate::sites::extract_sites;
use crate::types::Direction;

const PACK: &str = "automation-science-pack";

fn pt(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

fn slot() -> DrillFurnaceSlot {
    DrillFurnaceSlot { drill: pt(1.0, 1.0), furnace: pt(1.0, 3.0), direction: Direction::South, stand: pt(3.5, 2.5), distance: 0.0 }
}

fn smelter(fuel_until: i64) -> Smelter {
    Smelter::new(slot(), "iron-plate", 0, fuel_until)
}

fn wt(a: Point, b: Point) -> i64 {
    walk_ticks(a, b, 0.15)
}

#[test]
fn fuel_bounds_cap_puts() {
    let mut sm = smelter(100_000);
    let b = FuelBounds2::new(45);
    assert_eq!(b.top_up(&sm, 8), (0, 0));
    sm.put_ore(0, 30);
    sm.advance(30 * SMELT_TICKS_ORE);
    assert_eq!(b.top_up(&sm, 8), (0, 2), "hand-fed plates only establish furnace burn");
    sm.advance(30 * SMELT_TICKS_ORE + 20 * SMELT_TICKS_DRILL);
    assert_eq!(b.top_up(&sm, 8), (3, 3));
    assert_eq!(FuelBounds2::new(1).top_up(&sm, 8), (8, 5));
}

#[test]
fn split_fuel_backfills_opening_and_preserves_reserve() {
    let Some(f) = fixture() else { return };
    for record in [false, true] {
        let mut s = f.state(record);
        s.place_smelter(&f.sites().iron_slots[0], Metal::Iron, 2, "iron", "coal").unwrap();
        s.enable_fuel_bounds();
        let fuel_until = s.iron_smelters[0].fuel_until;
        s.inv.set("coal", 17);
        s.harvest_smelters(Metal::Iron, 8, None, 5).unwrap();
        assert_eq!(s.iron_smelters[0].fuel_until, fuel_until);
        s.harvest_smelters(Metal::Iron, 8, None, 4).unwrap();
        let b = s.factory.as_ref().unwrap().smelter_fuel[0][0];
        assert_eq!((b.drill.put, b.furnace.put), (10, 7));
        assert_eq!(s.iron_smelters[0].fuel_until, fuel_until + 8 * FUEL_TICKS_COAL);
        assert_eq!(s.inv.get("coal"), 4);
    }
}

fn test_loop(position: Point) -> CoalLoop {
    let drill = EntityPlacement { item: "burner-mining-drill".into(), position, direction: None };
    CoalLoop { stand: pt(0.0, 0.0), drills: vec![drill], distance: 0.0 }
}

#[test]
fn coal_loop_saturation_after_take() {
    let Some(f) = fixture() else { return };
    let coal_loop = test_loop(pt(1.0, 1.0));
    let mut s = f.state(true);
    s.cfg.coal_saturation = true;
    s.coal_state = Some(CoalLoopState { coal_loop: &coal_loop, start_tick: 0, taken: vec![0] });
    s.tick = 599;
    assert_eq!(s.harvest_coal_loop().unwrap(), 0);
    s.tick = 80_000;
    assert_eq!(s.harvest_coal_loop().unwrap(), 46);
    assert_eq!(s.harvest_coal_loop().unwrap(), 0);
    s.tick = 80_300;
    assert_eq!(s.harvest_coal_loop().unwrap(), 1);
}

#[test]
fn extra_coal_loops_harvested() {
    let Some(f) = fixture() else { return };
    let primary = test_loop(pt(1.0, 1.0));
    let extra = test_loop(pt(2.0, 1.0));
    let mut s = f.state(true);
    s.cfg.coal_saturation = true;
    s.tick = 2700;
    s.coal_state = Some(CoalLoopState { coal_loop: &primary, start_tick: s.tick, taken: vec![0] });
    s.factory.get_or_insert_with(Box::default).extra_coal_loops.push(CoalLoopState {
        coal_loop: &extra, start_tick: 0, taken: vec![0],
    });
    assert_eq!(s.harvest_coal_loop().unwrap(), 8);
    s.coal_state = None;
    s.tick = 4800;
    assert_eq!(s.harvest_coal_loop().unwrap(), 0, "extra loop below the eight-coal threshold");
    let before = s.inv.get("coal");
    s.ensure_coal(before + 8).unwrap();
    assert_eq!(s.inv.get("coal"), before + 8);
}

#[test]
fn smelter_drill_rate_and_partial_progress() {
    let mut sm = smelter(100_000);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 3 - 1), 2);
    assert_eq!(sm.acc, SMELT_TICKS_DRILL - 1);
    assert_eq!(sm.next_plate_tick(), SMELT_TICKS_DRILL * 3 - 1 + 1 + SAFETY);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 3), 3);
    assert_eq!(sm.produced_total, 3);
    sm.take_plates(SMELT_TICKS_DRILL * 3, 2);
    assert_eq!((sm.stored, sm.produced_total), (1, 3));
}

#[test]
fn smelter_output_caps_at_90() {
    let mut sm = smelter(100_000);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 120), 90);
    assert_eq!((sm.produced_total, sm.acc), (90, 0));
    sm.take_plates(SMELT_TICKS_DRILL * 120, 90);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 121), 1);
    assert_eq!(sm.produced_total, 91);
}

#[test]
fn smelter_hand_fed_ore_smelts_faster_then_falls_back() {
    let mut sm = smelter(100_000);
    sm.put_ore(0, 3);
    assert_eq!(sm.next_plate_tick(), SMELT_TICKS_ORE + SAFETY);
    assert_eq!(sm.available(SMELT_TICKS_ORE * 3 - 1), 2);
    assert_eq!(sm.extra_ore, 1);
    assert_eq!(sm.available(SMELT_TICKS_ORE * 3), 3);
    assert_eq!(sm.extra_ore, 0);
    assert_eq!(sm.available(SMELT_TICKS_ORE * 3 + SMELT_TICKS_DRILL), 4);
    assert_eq!(sm.produced_total, 4);
    let mut plain = smelter(100_000);
    assert!(plain.available(SMELT_TICKS_ORE * 3) < 3);
}

#[test]
fn hand_fed_ore_does_not_inherit_drill_progress() {
    // Drill-limited progress is not ore in the furnace: the next plate comes after a full smelt of the hand-fed ore
    // or at the drill-limited plate, whichever is first.
    for put in [30, 100] {
        let mut sm = smelter(100_000);
        assert_eq!(sm.available(put), 0);
        sm.put_ore(put, 1);
        let first = put + SMELT_TICKS_ORE.min(SMELT_TICKS_DRILL - put);
        assert_eq!(sm.available(first - 1), 0, "put at {put}");
        assert_eq!(sm.available(first), 1, "put at {put}");
    }
}

#[test]
fn drain_keeps_only_hand_ore_that_is_surely_unsmelted() {
    // The conservative fuel clock says this furnace ran dry before the ore went in, but a real furnace burns only
    // while working and may have smelted it: taking every plate drops ore that could already be plates.
    let mut sm = Smelter::furnace_only(slot(), "iron-plate", 0, 1, "coal");
    sm.put_ore(5000, 2);
    assert_eq!((sm.available(5600), sm.extra_ore), (0, 2));
    sm.drain(5600);
    assert_eq!(sm.extra_ore, 0);
    // Ore put moments ago cannot have been smelted yet.
    sm.put_ore(6000, 2);
    sm.drain(6100);
    assert_eq!(sm.extra_ore, 2);
}

#[test]
fn refuelling_a_dry_drill_restarts_its_first_plate_latency() {
    let mut sm = smelter(SMELT_TICKS_DRILL * 2);
    assert_eq!(sm.available(5000), 2);
    let mut steady = sm.clone();
    steady.refuel(5000, 1, "coal");
    assert_eq!(steady.available(5000 + SMELT_TICKS_DRILL), 3);
    // The furnace drained while the drill was dry: the next plate needs a fresh mining cycle first.
    sm.restart_drill_if_dry(5000, SAFETY);
    sm.refuel(5000, 1, "coal");
    assert_eq!(sm.available(5000 + SMELT_TICKS_DRILL), 2);
    assert_eq!(sm.available(5000 + DRILL_FIRST_PLATE_TICKS + SMELT_TICKS_DRILL), 3);
    // Before the real drill can have burnt its fuel (it outlasts the conservative clock), nothing restarts.
    let mut early = smelter(2000);
    early.restart_drill_if_dry(2050, SAFETY);
    assert_eq!(early.drill_start, i64::MIN);
}

#[test]
fn smelter_fuel_limits_production_and_refuel_extends() {
    let mut sm = smelter(SMELT_TICKS_DRILL * 2);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 10), 2);
    sm.refuel(SMELT_TICKS_DRILL * 10, 1, "coal");
    assert_eq!(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS_COAL);
    sm.refuel(SMELT_TICKS_DRILL * 10, 2, "wood");
    assert_eq!(sm.fuel_until, SMELT_TICKS_DRILL * 10 + FUEL_TICKS_COAL + 2 * FUEL_TICKS_WOOD);
    assert_eq!(sm.available(SMELT_TICKS_DRILL * 15), 7);
}

#[test]
fn smelter_clone_is_independent() {
    let mut sm = smelter(100_000);
    sm.put_ore(0, 2);
    let mut copy = sm.clone();
    copy.available(5000);
    copy.put_ore(5000, 4);
    assert_eq!((sm.stored, sm.extra_ore, sm.produced_total, sm.last_tick), (0, 2, 0, 0));
    assert_eq!(copy.extra_ore, 4);
}

#[test]
fn reach_entry_distance_geometry() {
    let straight = [pt(0.0, 0.0), pt(0.0, 0.0), pt(40.0, 0.0)];
    assert!((reach_entry_distance(&straight, pt(40.0, 0.0), 10.0).unwrap() - 30.0).abs() < 1e-9);
    assert!((reach_entry_distance(&straight, pt(20.0, 6.0), 10.0).unwrap() - 12.0).abs() < 1e-9);
    assert_eq!(reach_entry_distance(&straight, pt(5.0, 0.0), 10.0), Some(0.0));
    assert_eq!(reach_entry_distance(&straight, pt(20.0, 20.0), 10.0), None);
    let corner = [pt(0.0, 0.0), pt(10.0, 10.0), pt(30.0, 10.0)];
    let expect = 10f64.hypot(10.0) + 10.0;
    assert!((reach_entry_distance(&corner, pt(30.0, 10.0), 10.0).unwrap() - expect).abs() < 1e-9);
}

pub(super) struct Fixture {
    p: &'static Prototypes,
    cache: RouteCache,
}

pub(super) fn fixture() -> Option<Fixture> {
    let p = Prototypes::shared().ok()?;
    let sites = Arc::new(extract_sites(&mini_map(), p));
    Some(Fixture { p, cache: RouteCache::new(sites, None, p.character.running_speed) })
}

impl Fixture {
    fn sites(&self) -> &Sites {
        &self.cache.sites
    }

    pub(super) fn state(&self, record_steps: bool) -> SimState<'_> {
        let mut s = SimState::new(&self.cache, self.p, record_steps, false);
        s.inv.add("coal", 40);
        s.inv.add("iron-plate", 30);
        s.inv.add("stone", 20);
        s
    }

    fn labs(&self, n: usize) -> Vec<EntityPlacement> {
        let stand = self.sites().iron_slots[0].stand;
        (0..n)
            .map(|i| EntityPlacement {
                item: "lab".into(),
                position: pt(stand.x + 3.5 * (i as f64 - n as f64 / 2.0), stand.y - 4.5),
                direction: None,
            })
            .collect()
    }

    fn script(&self, s: &mut SimState<'_>) -> (i64, i64) {
        let slot = self.sites().iron_slots[0].clone();
        s.walk_to(slot.stand, "Walk to iron").unwrap();
        s.mine_ore(slot.drill, 5, MINE_ORE_TICKS, "iron-ore", "Hand-mine ore");
        s.craft("iron-gear-wheel", 3, "Gears").unwrap();
        s.place_smelter(&slot, Metal::Iron, 5, "iron 1", "coal").unwrap();
        s.feed_smelter_ore(Metal::Iron, 0, 5, "Feed ore").unwrap();
        s.wait(2000, "");
        s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
        s.craft("burner-mining-drill", 1, "Drill").unwrap();
        let s1 = &self.sites().iron_slots[1];
        s.build(
            &EntityPlacement { item: "burner-mining-drill".into(), position: s1.drill, direction: Some(s1.direction) },
            "",
        )
        .unwrap();
        s.inv.add(PACK, 10);
        s.set_tech("automation", "");
        let done = s.load_labs(&self.labs(2), 10, 600).unwrap();
        (done, s.iron_smelted_total())
    }

    /// A recorded state at (0.5, 0.5) that walks via `waypoints`.
    fn reach_state(&self, waypoints: &[Point]) -> SimState<'_> {
        let mut s = SimState::new(&self.cache, self.p, true, false);
        s.pos = pt(0.5, 0.5);
        s.fixed_route = Some(waypoints.to_vec());
        s.inv.add("coal", 40);
        s.inv.add("iron-plate", 30);
        s
    }
}

fn kinds(s: &SimState<'_>) -> Vec<StepKind> {
    s.steps.iter().map(|st| st.kind).collect()
}

#[test]
fn default_config_is_steel_axe_model() {
    let Some(f) = fixture() else { return };
    let s = f.state(false);
    assert_eq!(s.cfg, SimConfig {
        trickle_all: false, strict_crafting: false, slot_limit: None,
        split_smelter_fuel: false, coal_saturation: false, runner_bounds: false, pad_estimated_walks: false, non_blocking_items: &[],
    });
    assert!(s.factory.is_none());
}

#[test]
fn trickle_all_inserter_timings() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(false);
    s.cfg = SimConfig::GOTLAP;
    s.set_tech_done("electronics", 0);
    s.inv.add("copper-plate", 10);
    s.craft("inserter", 2, "").unwrap();
    // 3 cable, 2 circuit and 2 gear crafts before the final 2 inserters.
    let first = 1 + 8 * 31 + SAFETY;
    assert_eq!(s.pending, [(first, "inserter", 1), (first + 31, "inserter", 1)]);
    s.wait_until(first, "");
    assert_eq!(s.inv.get("inserter"), 1);
    s.craft("transport-belt", 2, "").unwrap();
    assert_eq!(s.pending.iter().filter(|(_, item, n)| *item == "transport-belt" && *n == 2).count(), 2);
}

#[test]
fn strict_rejects_engine_unit_and_locked_rail() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.cfg = SimConfig::GOTLAP;
    assert!(s.craft("engine-unit", 1, "").unwrap_err().0.contains("not hand-craftable"));
    assert!(s.craft("rail", 1, "").unwrap_err().0.contains("locked"));
    s.inv.set("iron-plate", 0);
    s.inv.add("iron-ore", 20);
    assert!(s.craft("iron-gear-wheel", 1, "").unwrap_err().0.contains("iron-plate is not hand-craftable"));
    s.inv.set("iron-plate", 100);
    s.set_tech_done("electronics", 5);
    assert!(s.craft("inserter", 1, "").is_err());
    s.wait_until(5, "");
    s.inv.add("copper-plate", 2);
    s.craft("inserter", 1, "").unwrap();
}

#[test]
fn pending_guard_waits_for_near_ready_gears() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.cfg = SimConfig::GOTLAP;
    s.set_tech_done("electronics", 0);
    s.craft("iron-gear-wheel", 4, "").unwrap();
    s.wait(100, "");
    s.inv.add("electronic-circuit", 1);
    let before = s.steps.len();
    s.craft("inserter", 1, "").unwrap();
    let steps = &s.steps[before..];
    assert!(steps[..steps.len()-1].iter().all(|step| step.kind == StepKind::Wait &&
        step.comment.as_deref() == Some("Wait for queued iron-gear-wheel before crafting inserter")));
    assert!(steps.len() > 1);
    assert_eq!(steps.last().unwrap().kind, StepKind::Craft);
    assert_eq!(s.inv.get("iron-gear-wheel"), 3);
    assert_eq!(s.inv.get("iron-plate"), 21);
    s.pending.push((s.tick + PENDING_GUARD + 1, "iron-gear-wheel", 20));
    let before = s.steps.len();
    s.craft("transport-belt", 1, "").unwrap();
    assert_eq!(s.steps.len(), before + 1);
}

#[test]
fn queue_lag_grows_over_a_queue_run() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(false);
    s.cfg = SimConfig::GOTLAP;
    s.inv.set("iron-plate", 1000);
    s.wait(100, "");
    s.craft("iron-gear-wheel", 1, "").unwrap();
    let start = s.tick;
    assert_eq!((s.queue_since, s.queue_lag()), (start, QUEUE_LAG));
    // Topping the queue up before it runs dry keeps the run going, and the run may catch up on the sim as it ages.
    for _ in 0..200 {
        s.wait_until(s.craft_end - 5, "");
        s.craft("iron-gear-wheel", 1, "").unwrap();
    }
    assert_eq!(s.queue_since, start);
    assert_eq!(s.queue_lag(), QUEUE_LAG + (s.tick - start) / QUEUE_CATCH_UP);
    assert!(s.queue_lag() > QUEUE_LAG);
    // A pause shorter than the lag may not have emptied the runner's queue: the run goes on.
    s.wait_until(s.craft_end + QUEUE_LAG, "");
    s.craft("iron-gear-wheel", 1, "").unwrap();
    assert_eq!(s.queue_since, start);
    // One longer than the lag surely did: the next craft starts a new run.
    s.wait_until(s.craft_end + QUEUE_LAG_MAX + 1, "");
    s.craft("iron-gear-wheel", 1, "").unwrap();
    assert_eq!((s.queue_since, s.queue_lag()), (s.tick, QUEUE_LAG));
}

#[test]
fn deferred_leftover_cable_lands_late() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(false);
    s.cfg = SimConfig::GOTLAP;
    s.set_tech_done("electronics", 0);
    s.inv.add("copper-plate", 2);
    s.craft("electronic-circuit", 1, "").unwrap();
    let end = s.craft_end + SAFETY;
    s.wait_until(end - 1, "");
    assert_eq!(s.inv.get("copper-cable"), 0);
    s.wait(1, "");
    assert_eq!((s.inv.get("copper-cable"), s.inv.get("electronic-circuit")), (1, 1));
}

#[test]
fn rails_do_not_block_walks() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.cfg = SimConfig::GOTLAP;
    let pos = s.pos;
    s.inv.add("rail", 1);
    s.build(&EntityPlacement { position: pos, item: "rail".into(), direction: None }, "").unwrap();
    assert!(s.built.is_empty() && s.clear(pos));
    assert_ne!(s.pos, pos);
    s.inv.add("locomotive", 1);
    s.build(&EntityPlacement { position: pos, item: "locomotive".into(), direction: None }, "").unwrap();
    assert!(!s.clear(pos));
}

#[test]
fn slot_limit_bails() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.cfg.slot_limit = Some(2);
    s.inv = Inventory::default();
    s.inv.add("iron-plate", 100);
    s.pending.push((100, "iron-plate", 1));
    assert_eq!(s.slots_with_pending(), 2);
    for result in [
        s.try_take(s.pos, "copper-plate", 1, "output", ""),
        s.take_all(s.pos, "stone", 2, "chest", ""),
        s.try_mine_entity(s.pos, 60, &[("stone", 12), ("coal", 2)], ""),
        s.try_mine_ore(s.pos, 1, 120, "iron-ore", ""),
    ] {
        assert!(result.unwrap_err().0.contains("slots"));
    }
    s.cfg.slot_limit = Some(1);
    assert!(s.craft("iron-gear-wheel", 1, "").is_err());
    assert_eq!(s.inv.get("iron-plate"), 100);
    assert!(s.steps.is_empty());
    // A legacy opening task also fails if its inventory would overflow.
    s.mine_ore(s.pos, 1, 120, "iron-ore", "");
    assert!(s.check_task_inventory().is_err());
}

#[test]
fn record_steps_off_matches_recorded_run() {
    let Some(f) = fixture() else { return };
    let (mut on, mut off) = (f.state(true), f.state(false));
    let results = (f.script(&mut on), f.script(&mut off));
    assert_eq!(results.0, results.1);
    for s in [&mut on, &mut off] {
        s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
    }
    assert_eq!((on.tick, on.walk_end, on.pos, on.craft_end), (off.tick, off.walk_end, off.pos, off.craft_end));
    assert_eq!(on.inv.positive(), off.inv.positive());
    assert_eq!(on.built, off.built);
    assert_eq!(on.iron_smelted_total(), off.iron_smelted_total());
    assert!(on.iron_smelted_total() > 5);
    assert!(off.steps.is_empty());
    let k = kinds(&on);
    for want in [StepKind::Walk, StepKind::Mine, StepKind::Craft, StepKind::Build, StepKind::Put, StepKind::Take, StepKind::Wait, StepKind::Tech] {
        assert!(k.contains(&want), "{want:?}");
    }
    let plan = on.to_plan("research automation", None);
    assert_eq!((plan.seed, plan.steps.len()), (f.sites().seed, on.steps.len()));
    let mine = on.steps.iter().find(|s| s.kind == StepKind::Mine).unwrap();
    assert_eq!(mine.amount, Some(5));
    let take = on.steps.iter().find(|s| s.kind == StepKind::Take).unwrap();
    assert_eq!(take.amount, None);
    for s in [&mut on, &mut off] {
        s.cfg = SimConfig::GOTLAP;
        s.factory = Some(Box::default());
        s.inv.add("stone-furnace", 1);
        let placement = EntityPlacement { item: "stone-furnace".into(), position: pt(6.5, 6.5), direction: None };
        let steel = s.place_crafter(&placement, "steel", false).unwrap();
        s.fuel_crafter(steel, 2, "").unwrap();
    }
    assert_eq!(on.factory.as_ref().unwrap().crafters, off.factory.as_ref().unwrap().crafters);
    assert_eq!((on.tick, on.inv), (off.tick, off.inv));
    assert!(off.steps.is_empty());
}

#[test]
fn clone_is_independent() {
    let Some(f) = fixture() else { return };
    let extra_loop = CoalLoop {
        drills: vec![EntityPlacement { item: "burner-mining-drill".into(), position: pt(8., 8.), direction: None }],
        stand: pt(8., 6.), distance: 0.,
    };
    let mut s = f.state(true);
    f.script(&mut s);
    fn snapshot<'a>(s: &SimState<'a>) -> (i64, Point, Inventory<'a>, usize, i64, Vec<i64>, Arc<[Tile]>, usize) {
        (s.tick, s.pos, s.inv.clone(), s.steps.len(), s.iron_smelters[0].stored, s.lab_busy_until.clone(), s.built.clone(), s.pending.len())
    }
    let before = snapshot(&s);
    let mut c = s.clone_with(None);
    c.walk_to(f.sites().copper_slots[0].stand, "Walk to copper").unwrap();
    c.wait(5000, "");
    c.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
    c.inv.add("coal", 100);
    c.lab_busy_until[0] = 1_000_000_000;
    c.craft("stone-furnace", 1, "").unwrap();
    c.build(&EntityPlacement { item: "stone-furnace".into(), position: f.sites().copper_slots[0].furnace, direction: None }, "")
        .unwrap();
    assert_eq!(before, snapshot(&s));
    assert_ne!(c.iron_smelters[0], s.iron_smelters[0]);

    s.cfg = SimConfig::GOTLAP;
    s.enable_fuel_bounds();
    s.factory.as_mut().unwrap().loop_sat.push(vec![(12, s.tick)]);
    s.inv.add("stone-furnace", 1);
    let furnace = EntityPlacement { item: "stone-furnace".into(), position: pt(5.5, 7.5), direction: None };
    let idx = s.place_crafter(&furnace, "steel", false).unwrap();
    let factory = s.factory.as_mut().unwrap();
    factory.extra_coal_loops.push(CoalLoopState { coal_loop: &extra_loop, start_tick: s.tick, taken: vec![4] });
    factory.research = Some(ResearchModel { labs: vec![pt(4., 5.)], stock: vec![[LAB_DUR, 0]], ..Default::default() });
    factory.power = Some(PowerState {
        capacity_kw: 1800., load_kw: 60., chest: pt(1., 3.), boiler: pt(3., 3.),
        coal_in: 2, chest_put: 2, committed_kj: 0., drain_horizon: s.tick + 100,
    });
    let mut child = s.clone_with(Some(false));
    assert_eq!(child.cfg, s.cfg);
    child.cfg = SimConfig::default();
    child.fuel_crafter(idx, 1, "").unwrap();
    let f = child.factory.as_mut().unwrap();
    f.loop_sat[0][0].0 = 0;
    f.smelter_fuel[0][0].drill.put += 7;
    f.extra_coal_loops[0].taken[0] += 1;
    f.research.as_mut().unwrap().stock[0][0] = 0;
    f.power.as_mut().unwrap().commit_power(123.).unwrap();
    let original = s.factory.as_ref().unwrap();
    assert_eq!(original.loop_sat[0][0].0, 12);
    assert_ne!(original.smelter_fuel, f.smelter_fuel);
    assert_ne!(original.crafters, f.crafters);
    assert_ne!(original.extra_coal_loops, f.extra_coal_loops);
    assert_eq!(original.research.as_ref().unwrap().stock[0][0], LAB_DUR);
    assert_eq!(original.power.as_ref().unwrap().committed_kj, 0.);
    assert_eq!(s.cfg, SimConfig::GOTLAP);
}

#[test]
fn clone_without_steps_continues_identically() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    f.script(&mut s);
    let (mut fast, mut slow) = (s.clone_with(Some(false)), s.clone_with(None));
    assert!(fast.steps.is_empty());
    assert_eq!(slow.steps.len(), s.steps.len());
    for c in [&mut fast, &mut slow] {
        c.wait_and_harvest_plates(Metal::Iron, 40, 3, 0).unwrap();
    }
    assert_eq!((fast.tick, fast.pos, fast.inv.positive()), (slow.tick, slow.pos, slow.inv.positive()));
    assert!(fast.steps.is_empty());
}

#[test]
fn wait_for_item_during_walk_uses_full_quantity() {
    let Some(f) = fixture() else { return };
    for lead in [ARRIVAL_MARGIN, ARRIVAL_MARGIN - 1] {
        for record_steps in [false, true] {
            let mut s = f.state(record_steps);
            s.craft("iron-gear-wheel", 1, "").unwrap();
            s.craft("iron-gear-wheel", 1, "").unwrap();
            let ready = s.pending.last().unwrap().0;
            let start = s.tick;
            s.walk_end = ready + lead;
            assert_eq!(s.wait_for_item("iron-gear-wheel", 2).unwrap(), ready);
            let waits: Vec<i64> = s.steps.iter().filter(|st| st.kind == StepKind::Wait).map(|st| st.ticks.unwrap()).collect();
            let ready_on_arrival = lead >= ARRIVAL_MARGIN;
            let expect = if ready_on_arrival || !record_steps { vec![] } else { vec![ready - start] };
            assert_eq!(waits, expect);
            assert_eq!(s.tick, if ready_on_arrival { start } else { ready });
        }
    }
}

#[test]
fn refuel_keeps_reserved_coal() {
    let Some(f) = fixture() else { return };
    for (coal, refuelled) in [(7, false), (8, true)] {
        let mut s = f.state(true);
        let slot = f.sites().iron_slots[0].clone();
        s.walk_to(slot.stand, "").unwrap();
        s.iron_smelters.push(Smelter::new(slot, "iron-plate", 0, 1000));
        s.inv.set("coal", coal);
        s.wait(900, "");
        s.harvest_smelters(Metal::Iron, 2, None, 4).unwrap();
        assert_eq!(s.inv.get("coal"), if refuelled { coal - 4 } else { coal });
    }
}

#[test]
fn mine_ore_ticks() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.mine_ore(pt(0.5, 0.5), 4, MINE_ORE_TICKS, "copper-ore", "");
    assert_eq!((s.tick, s.inv.get("copper-ore")), (4 * MINE_ORE_TICKS, 4));
}

#[test]
fn load_labs_batches_and_overlaps() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    let labs = f.labs(3);
    s.walk_to(f.sites().iron_slots[0].stand, "").unwrap();
    s.arrive();
    s.inv.set(PACK, 20);
    let first = s.steps.len();
    let t0 = s.tick;
    let done1 = s.load_labs(&labs, 7, 300).unwrap();
    let puts: Vec<&Step> = s.steps[first..].iter().filter(|st| st.kind == StepKind::Put).collect();
    assert_eq!(puts.iter().map(|p| p.amount.unwrap()).collect::<Vec<_>>(), vec![3, 2, 2]);
    assert!(done1 <= t0 + 3 + 3 * 300 + 60);

    s.wait(400, ""); // lab 0 still busy, labs 1 and 2 nearly done
    let first = s.steps.len();
    let done2 = s.load_labs(&labs, 5, 300).unwrap();
    let puts: Vec<&Step> = s.steps[first..].iter().filter(|st| st.kind == StepKind::Put).collect();
    assert_eq!(puts.len(), 3);
    let by_lab: Vec<(usize, i64)> = puts
        .iter()
        .map(|p| (labs.iter().position(|l| Some(l.position) == p.position()).unwrap(), p.amount.unwrap()))
        .collect();
    assert_eq!(by_lab, vec![(0, 1), (1, 2), (2, 2)]);
    let spread = s.lab_busy_until.iter().max().unwrap() - s.lab_busy_until.iter().min().unwrap();
    assert!(spread <= 300 + 3);
    assert_eq!(done2, s.lab_busy_until.iter().max().unwrap() + 60);
    assert_eq!(s.inv.get(PACK), 8);
}

#[test]
fn set_recipe_and_pause() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.set_recipe(pt(5.5, 5.5), "iron-gear-wheel", "");
    s.pause("done");
    assert_eq!(s.tick, 1);
    assert_eq!(kinds(&s), vec![StepKind::Recipe, StepKind::Pause]);
}

#[test]
fn steps_after_a_multi_leg_walk_start_with_the_final_leg() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[pt(20.5, 0.5)]);
    s.walk_to(pt(20.5, 20.5), "Walk").unwrap();
    let first = wt(pt(0.5, 0.5), pt(20.5, 0.5));
    assert_eq!((s.tick, s.walk_end), (first, first + wt(pt(20.5, 0.5), pt(20.5, 20.5))));
    s.wait(10, "");
    s.fixed_route = Some(vec![]);
    s.walk_to(pt(30.5, 20.5), "Walk on").unwrap(); // a walk waits for the previous one to arrive
    assert_eq!(s.walk_end, first + wt(pt(20.5, 0.5), pt(20.5, 20.5)) + wt(pt(20.5, 20.5), pt(30.5, 20.5)));
    assert_eq!(kinds(&s), vec![StepKind::Walk, StepKind::Walk, StepKind::Wait, StepKind::Walk]);
}

#[test]
fn put_and_take_fire_at_reach_entry() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    let target = pt(40.5, 0.5);
    s.walk_to(target, "Walk").unwrap();
    let total = wt(pt(0.5, 0.5), target);
    let entry = (total as f64 * (40.0 - s.reach_entry) / 40.0).ceil() as i64;
    assert_eq!(s.reach_tick(target), entry);
    assert_eq!(s.reach_tick(pt(0.5, 0.5)), 0);
    assert_eq!(s.reach_tick(pt(40.5, 30.5)), total); // never in reach: wait for arrival
    s.put(target, "coal", 5, "fuel", "").unwrap();
    assert_eq!(s.tick, entry + 1);
    s.take(target, "iron-plate", 2, "chest", "");
    assert_eq!(s.tick, entry + 2);
    s.mine_ore(target, 1, MINE_ORE_TICKS, "iron-ore", ""); // mining waits for arrival
    assert_eq!(s.tick, total + MINE_ORE_TICKS);
}

#[test]
fn items_ready_before_arrival_need_no_wait() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    let target = pt(40.5, 0.5);
    s.craft("iron-gear-wheel", 7, "").unwrap();
    let ready = s.pending.last().unwrap().0;
    s.walk_to(target, "Walk").unwrap();
    let entry = s.reach_tick(target);
    assert!(entry < ready);
    assert!(ready < s.walk_end - ARRIVAL_MARGIN);
    s.put(target, "iron-gear-wheel", 7, "input", "").unwrap();
    assert_eq!(s.tick, ready + 1);
    assert!(!kinds(&s).contains(&StepKind::Wait));
}

#[test]
fn items_ready_after_arrival_wait_from_the_final_leg() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[pt(20.5, 0.5)]);
    s.walk_to(pt(20.5, 2.5), "Walk").unwrap();
    let leg_start = s.tick;
    s.craft("iron-gear-wheel", 10, "").unwrap();
    let ready = s.pending.last().unwrap().0;
    assert!(ready > s.walk_end);
    s.put(pt(20.5, 2.5), "iron-gear-wheel", 10, "input", "").unwrap();
    let n = s.steps.len();
    assert_eq!(s.steps[n - 2].kind, StepKind::Wait);
    assert_eq!(s.steps[n - 2].ticks, Some(ready - leg_start - 1));
    assert_eq!(s.tick, ready + 1);
}

#[test]
fn harvest_counts_plates_at_reach_entry() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    let slot = DrillFurnaceSlot { drill: pt(40.5, -1.5), furnace: pt(40.5, 0.5), direction: Direction::South, stand: pt(40.5, 2.5), distance: 0.0 };
    s.iron_smelters.push(Smelter::new(slot.clone(), "iron-plate", 0, 100_000));
    s.wait(2000, "");
    s.harvest_smelters(Metal::Iron, 0, None, 0).unwrap();
    let entry = s.reach_tick(slot.furnace);
    assert!(entry < s.walk_end);
    assert_eq!(s.inv.get("iron-plate"), 30 + entry / SMELT_TICKS_DRILL);
}

#[test]
fn split_refuel_walks_when_only_the_furnace_is_in_reach() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    s.cfg = SimConfig::GOTLAP;
    let slot = DrillFurnaceSlot {
        drill: pt(s.pos.x + s.reach + 1.75, s.pos.y),
        furnace: pt(s.pos.x + s.reach - 0.25, s.pos.y),
        direction: Direction::West,
        stand: pt(s.pos.x + s.reach, s.pos.y + 2.0),
        distance: 0.0,
    };
    s.iron_smelters.push(Smelter::new(slot.clone(), "iron-plate", 0, 0));
    s.enable_fuel_bounds();
    assert!(s.harvest_smelter(Metal::Iron, 0, 8, None, 0).unwrap().1);
    assert_eq!(s.pos, slot.stand);
    assert_eq!(s.steps[0].kind, StepKind::Walk);
    assert!(s.steps.iter().any(|step| step.kind == StepKind::Put && step.x == Some(slot.drill.x)));
}

#[test]
fn service_refuel_does_not_credit_drill_coal_to_a_mirrored_furnace() {
    // A paired smelter's furnace mirrors the drill's fuel clock until a service visit fuels the two burners apart.
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    s.cfg = SimConfig::GOTLAP;
    let slot = DrillFurnaceSlot { drill: pt(40.5, -1.5), furnace: pt(40.5, 0.5), direction: Direction::South, stand: pt(40.5, 2.5), distance: 0.0 };
    s.iron_smelters.push(Smelter::new(slot, "iron-plate", 0, 3000));
    s.wait(1000, "");
    s.inv.set("coal", 20);
    assert_eq!(s.service_smelters_within(Metal::Iron, 10, 0, LOW_FUEL_TICKS, 1).unwrap().1, 1);
    let sm = &s.iron_smelters[0];
    assert!(sm.furnace_tracked);
    assert_eq!(sm.drill_fuel_until, 3000 + 10 * FUEL_TICKS_COAL);
    assert_eq!(sm.furnace_fuel_until, 3000 + 6 * FUEL_TICKS_FURNACE_COAL);
    assert_eq!(sm.fuel_until, sm.furnace_fuel_until);
}

#[test]
fn red_science_batch_ready_ticks() {
    let Some(f) = fixture() else { return };
    let mut s = f.reach_state(&[]);
    s.inv.set("copper-plate", 10);
    s.craft(PACK, 10, "").unwrap();
    let gears = 10 * (30 + 1);
    let ready: Vec<i64> = s.pending.iter().map(|e| e.0).collect();
    assert_eq!(ready, (1..=10).map(|i| 1 + gears + 301 * i + SAFETY).collect::<Vec<_>>());
}

#[test]
fn routes_are_cached_and_stable() {
    let Some(f) = fixture() else { return };
    let sites = f.cache.sites.clone();
    let cache = RouteCache::new(sites.clone(), Some(sites.clone()), 0.15);
    let (start, end) = (sites.spawn, sites.iron_slots[0].stand);
    let empty: Arc<[Tile]> = Arc::from(Vec::new());
    let first = cache.route(start, end, &empty).unwrap();
    assert!(first.1 > 0);
    let again = cache.route(start, end, &empty).unwrap();
    assert!(Arc::ptr_eq(&again.0, &first.0));
    assert_eq!(cache.walk_time(start, end).unwrap(), first.1);
    assert_eq!(cache.static_len(), 1);
    let same = cache.route(start, start, &empty).unwrap();
    assert_eq!((same.0.len(), same.1), (0, 0));
}

#[test]
fn dynamic_routes_avoid_static_cache() {
    let Some(f) = fixture() else { return };
    let sites = f.cache.sites.clone();
    let cache = RouteCache::new(sites.clone(), None, 0.15);
    let (start, end) = (sites.spawn, sites.copper_slots[0].stand);
    let empty: Arc<[Tile]> = Arc::from(Vec::new());
    let first = cache.route(start, end, &empty).unwrap();
    assert!(Arc::ptr_eq(&cache.route(start, end, &empty).unwrap().0, &first.0));
    assert_eq!(cache.static_len(), 0);
    assert_eq!(*first.0.last().unwrap(), end);
}

/// A RouteCache over `sites` with a wall at x = 10 (y in -20..=20) and a PoiRouter for `pois` on it.
fn walled_cache(f: &Fixture, pois: &[Point]) -> RouteCache {
    let mut walled = (*f.cache.sites).clone();
    walled.walk_blocked.extend((-20..=20).map(|y| Tile::new(10, y)));
    let walled = Arc::new(walled);
    let speed = f.p.character.running_speed;
    let router = PoiRouter::new(|t| walled.walk_blocked.contains(&t), pois, 24, speed);
    RouteCache::new(walled.clone(), Some(walled), speed).with_poi_router(Arc::new(router))
}

#[test]
fn poi_walks_are_identical_in_search_and_replay() {
    let Some(f) = fixture() else { return };
    let pois = [f.sites().spawn, pt(20.5, 0.5), pt(20.5, 25.5), pt(-10.5, 8.5)];
    let cache = walled_cache(&f, &pois);
    let mut fast = SimState::new(&cache, f.p, false, true);
    let mut exact = SimState::new(&cache, f.p, false, false);
    let mut rec = SimState::new(&cache, f.p, true, false);
    for target in [pois[1], pois[2], pois[3], pois[0], pois[1]] {
        for s in [&mut fast, &mut exact, &mut rec] {
            s.walk_to(target, "Walk").unwrap();
        }
        assert_eq!((fast.tick, fast.walk_end, fast.leg), (exact.tick, exact.walk_end, exact.leg));
        assert_eq!((rec.tick, rec.walk_end), (exact.tick, exact.walk_end));
        // Reach entry along the final leg agrees too.
        assert_eq!(fast.reach_tick(target), exact.reach_tick(target));
        for s in [&mut fast, &mut exact, &mut rec] {
            s.arrive();
        }
    }
    // The recorded steps of the first walk are the router's path, which detours around the wall.
    let poi = cache.poi.as_deref().unwrap();
    let expected = poi.path(0, 1).unwrap();
    assert!(expected.len() > 1);
    assert_eq!(rec.steps[..expected.len()].iter().map(|s| pt(s.x.unwrap(), s.y.unwrap())).collect::<Vec<_>>(), expected);
    assert_eq!(exact.tick, fast.tick);
    // POI lookups never touch the A* caches.
    assert_eq!(cache.static_len(), 0);
}

#[test]
fn fast_walks_to_other_points_use_obstacle_aware_distance() {
    let Some(f) = fixture() else { return };
    let pois = [f.sites().spawn, pt(20.5, 0.5)];
    let cache = walled_cache(&f, &pois);
    let off = pt(20.5, 3.5); // not a POI
    assert!(cache.poi_route(pois[0], off).is_none());
    let d = cache.poi_distance(pois[0], off).unwrap();
    assert!(d > dist(pois[0], off) + 20.0, "grid distance {d} ignores the wall");
    assert_eq!(cache.poi_distance(off, pois[0]), Some(d));
    assert!(cache.poi_distance(off, pt(-3.5, 3.5)).is_none()); // neither end is a POI
    let mut fast = SimState::new(&cache, f.p, false, true);
    let mut exact = SimState::new(&cache, f.p, false, false);
    fast.walk_to(off, "").unwrap();
    exact.walk_to(off, "").unwrap();
    let (est, real) = (fast.walk_end, exact.walk_end);
    assert!(est > walk_ticks(pois[0], off, fast.speed));
    assert!((est - real).abs() * 10 <= real, "estimate {est} vs exact {real}");
}

#[test]
fn static_cache_skips_points_blocked_after_build() {
    let Some(f) = fixture() else { return };
    let sites = f.cache.sites.clone();
    let end = sites.iron_slots[0].stand;
    let mut after = (*sites).clone();
    after.walk_blocked.insert(Tile::containing(end));
    let cache = RouteCache::new(sites.clone(), Some(Arc::new(after)), 0.15);
    let (_, ticks) = cache.route(sites.spawn, end, &Arc::from(Vec::new())).unwrap();
    assert_eq!(cache.static_len(), 0);
    assert!(ticks > 0);
}

// --- Two-stage smelters, non-blocking micro actions, and events ----------------------------------------------

fn furnace(fuel_coal: i64) -> Smelter {
    Smelter::furnace_only(slot(), "iron-plate", 0, fuel_coal, "coal")
}

#[test]
fn wood_drill_with_unfuelled_furnace_makes_nothing_until_fuelled() {
    let mut sm = furnace(0);
    assert!(!sm.has_drill && sm.furnace_tracked);
    sm.attach_drill(0, 1, "wood");
    assert_eq!((sm.drill_fuel_until, sm.furnace_fuel_until, sm.fuel_until), (FUEL_TICKS_WOOD, 0, 0));
    assert_eq!(sm.available(300), 0);
    sm.refuel_furnace(300, 1, "coal");
    assert_eq!(sm.furnace_fuel_until, 300 + FUEL_TICKS_FURNACE_COAL);
    assert_eq!(sm.fuel_until, FUEL_TICKS_WOOD, "the drill now limits");
    // Drill-fed plates count from max(fuelled furnace, first-ore latency) until the wood runs out.
    let window = FUEL_TICKS_WOOD - 300.max(DRILL_FIRST_PLATE_TICKS);
    assert_eq!(sm.available(5000), window / SMELT_TICKS_DRILL);
    let made = sm.produced_total;
    sm.refuel_drill(5000, 2, "coal");
    assert_eq!(sm.available(6000), made, "the furnace ran out at 2830");
    sm.refuel_furnace(6000, 1, "coal");
    let acc = window % SMELT_TICKS_DRILL;
    assert_eq!(sm.available(20_000), made + (acc + 5000 + 2 * FUEL_TICKS_COAL - 6000) / SMELT_TICKS_DRILL);
}

#[test]
fn undrilled_furnace_smelts_hand_fed_ore_then_stops() {
    let mut sm = furnace(1);
    assert_eq!(sm.fuel_until, FUEL_TICKS_FURNACE_COAL);
    sm.put_ore(0, 3);
    assert_eq!(sm.buffered_ore, 3);
    assert_eq!(sm.available(3 * SMELT_TICKS_ORE - 1), 2);
    assert_eq!(sm.available(3 * SMELT_TICKS_ORE), 3);
    assert_eq!((sm.available(10_000), sm.buffered_ore), (3, 0), "no drill: no more ore");
    sm.put_ore(10_000, 5);
    assert_eq!(sm.available(20_000), 3, "out of furnace fuel");
    assert_eq!(sm.buffered_ore, 5);
    sm.refuel_furnace(20_000, 1, "coal");
    assert_eq!(sm.available(20_000 + 5 * SMELT_TICKS_ORE), 8);
}

#[test]
fn attaching_a_drill_later_transitions_to_drill_rate() {
    let mut sm = furnace(2);
    sm.put_ore(0, 2);
    let t = 2 * SMELT_TICKS_ORE;
    assert_eq!(sm.available(t), 2);
    sm.attach_drill(t, 4, "coal");
    assert_eq!(sm.fuel_until, 2 * FUEL_TICKS_FURNACE_COAL);
    assert_eq!(sm.drill_fuel_until, t + 4 * FUEL_TICKS_COAL);
    let start = t + DRILL_FIRST_PLATE_TICKS;
    assert_eq!(sm.available(start + SMELT_TICKS_DRILL - 1), 2);
    assert_eq!(sm.available(start + SMELT_TICKS_DRILL), 3);
    assert_eq!(sm.available(start + 3 * SMELT_TICKS_DRILL), 5);
    // A legacy paired smelter keeps one clock.
    let mut legacy = smelter(1000);
    legacy.refuel(0, 1, "coal");
    assert_eq!((legacy.furnace_fuel_until, legacy.fuel_until), (1000 + FUEL_TICKS_COAL, 1000 + FUEL_TICKS_COAL));
}

#[test]
fn fuel_slot_guard_keeps_wood_and_coal_apart() {
    let mut sm = furnace(0);
    assert!(sm.check_fuel_put(Burner::Drill, 0, "coal", 1).is_err(), "no drill yet");
    assert!(sm.check_fuel_put(Burner::Furnace, 0, "wood", 1).is_err(), "idle furnace would keep the wood");
    sm.put_ore(0, 1);
    assert!(sm.check_fuel_put(Burner::Furnace, 0, "wood", 2).is_err());
    sm.check_fuel_put(Burner::Furnace, 0, "wood", 1).unwrap();
    sm.refuel_furnace(0, 1, "wood");
    assert!(sm.check_fuel_put(Burner::Furnace, 0, "coal", 2).is_err(), "wood still in the slot");
    sm.check_fuel_put(Burner::Furnace, 1, "coal", 2).unwrap();
    sm.refuel_furnace(1, 2, "coal");
    assert!(sm.check_fuel_put(Burner::Furnace, 5000, "wood", 1).is_err(), "wood after coal");
    assert!(sm.check_fuel_put(Burner::Furnace, 5000, "coal", FUEL_SLOT_LIMIT).is_err(), "slot room");
    assert!(sm.check_fuel_put(Burner::Furnace, 5000, "iron-ore", 1).is_err());
}

#[test]
fn place_attach_and_feed_through_sim_state() {
    let Some(f) = fixture() else { return };
    for record in [false, true] {
        let mut s = f.state(record);
        let slot = f.sites().iron_slots[0].clone();
        s.inv.add("iron-ore", 60);
        let idx = s.place_furnace_only(&slot, Metal::Iron, 0, "Place furnace").unwrap();
        assert!(s.place_furnace_only(&slot, Metal::Iron, 0, "").is_err(), "slot taken");
        assert_eq!((idx, s.inv.get("stone-furnace"), s.inv.get("coal")), (0, 0, 40));
        assert!(s.feed_furnace_ore_checked(Metal::Iron, 0, INPUT_CAP + 1, "").is_err());
        s.feed_furnace_ore_checked(Metal::Iron, 0, INPUT_CAP, "Feed").unwrap();
        assert!(s.feed_furnace_ore_checked(Metal::Iron, 0, 1, "").unwrap_err().0.contains("overflow"));
        assert!(s.attach_drill(Metal::Iron, 0, 2, "wood", "").is_err(), "wood 1 at a time");
        s.attach_drill(Metal::Iron, 0, 1, "wood", "Drill").unwrap();
        assert!(s.attach_drill(Metal::Iron, 0, 1, "coal", "").is_err(), "already drilled");
        assert_eq!((s.inv.get("wood"), s.inv.get("burner-mining-drill")), (0, 0));
        let sm = &s.iron_smelters[0];
        assert!(sm.has_drill && sm.furnace_fuel_until <= s.tick && sm.drill_fuel_until > s.tick);
        assert!(!s.steps.iter().any(|st| st.kind == StepKind::Wait));
        if record {
            let puts: Vec<_> = s.steps.iter().filter(|st| st.kind == StepKind::Put).map(|st| st.item.clone().unwrap()).collect();
            assert_eq!(puts, ["iron-ore", "wood"]);
        }
    }
}

#[test]
fn craft_now_gates_on_smelted_plates_not_wreck_plates() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.inv.add("iron-plate", 100); // looted, not smelted
    s.inv.add("stone-furnace", 1);
    assert!(s.craft_now("boiler", 1, "").unwrap_err().0.contains("locked"));
    assert!(s.craft_now("pipe", 1, "").is_err());
    s.craft_now("iron-gear-wheel", 1, "").unwrap(); // enabled from the start
    let mut sm = Smelter::furnace_only(slot(), "iron-plate", 0, 10, "coal");
    sm.put_ore(0, 50);
    s.iron_smelters.push(sm);
    s.tick = 50 * SMELT_TICKS_ORE - 1;
    assert!(s.craft_now("boiler", 1, "").is_err(), "49 smelted");
    s.tick += 1;
    let (tick, steps) = (s.tick, s.steps.len());
    s.craft_now("boiler", 1, "Boiler").unwrap(); // hand-crafts its pipes too
    assert_eq!((s.tick, s.steps.len()), (tick + 1, steps + 1));
    // Electronics needs 10 smelted copper; red science needs a crafted lab.
    s.inv.add("copper-plate", 20);
    assert!(s.craft_now("copper-cable", 1, "").is_err());
    let mut cu = Smelter::furnace_only(slot(), "copper-plate", s.tick, 5, "coal");
    cu.put_ore(s.tick, 10);
    s.copper_smelters.push(cu);
    s.tick += 10 * SMELT_TICKS_ORE;
    s.craft_now("copper-cable", 1, "").unwrap();
    assert!(s.craft_now(PACK, 1, "").is_err());
    s.inv.add("lab", 1);
    s.craft_now(PACK, 1, "").unwrap();
    assert!(!s.steps.iter().any(|st| st.kind == StepKind::Wait));
}

#[test]
fn craft_now_never_waits_for_queued_ingredients() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    s.inv.set("iron-plate", 2);
    s.craft_now("iron-gear-wheel", 1, "").unwrap();
    let snapshot = (s.tick, s.steps.len(), s.inv.clone(), s.pending.clone());
    assert!(s.craft_now("iron-gear-wheel", 1, "").is_err());
    assert!(s.craft_now("burner-mining-drill", 1, "").is_err());
    assert_eq!((s.tick, s.steps.len(), s.inv.clone(), s.pending.clone()), snapshot);
    // Explicitly researched techs unlock too.
    s.inv.set("iron-plate", 10);
    s.inv.add("copper-plate", 10);
    s.set_tech_done("electronics", s.tick);
    s.craft_now("electronic-circuit", 1, "").unwrap();
}

#[test]
fn service_smelters_now_never_fetches_coal_or_waits() {
    let Some(f) = fixture() else { return };
    let mut s = f.state(true);
    let slot = f.sites().iron_slots[0].clone();
    s.inv.add("iron-ore", 5);
    s.place_furnace_only(&slot, Metal::Iron, 1, "").unwrap();
    s.feed_furnace_ore_checked(Metal::Iron, 0, 5, "").unwrap();
    assert_eq!(s.service_smelters_now(Metal::Iron, 0, 0).unwrap(), (0, 0), "nothing ready: no visit");
    s.wait(5 * SMELT_TICKS_ORE + 10, "Test wait");
    let waits = s.steps.iter().filter(|st| st.kind == StepKind::Wait).count();
    let plates = s.inv.get("iron-plate");
    // Low furnace fuel, but only 2 coal beyond the reserve: harvest without refuelling (and no coal fetch).
    s.inv.set("coal", 4);
    assert_eq!(s.service_smelters_now(Metal::Iron, 4, 2).unwrap(), (5, 0));
    assert_eq!((s.inv.get("iron-plate"), s.inv.get("coal")), (plates + 5, 4));
    s.inv.set("coal", 10);
    let clock = s.iron_smelters[0].furnace_fuel_until;
    assert_eq!(s.service_smelters_now(Metal::Iron, 4, 2).unwrap(), (0, 1));
    assert_eq!(s.inv.get("coal"), 10 - 3);
    assert_eq!(s.iron_smelters[0].furnace_fuel_until, clock.max(s.tick - 1) + 3 * FUEL_TICKS_FURNACE_COAL);
    assert_eq!(s.steps.iter().filter(|st| st.kind == StepKind::Wait).count(), waits);
    assert!(!s.steps.iter().any(|st| st.kind == StepKind::Put && st.x == Some(slot.drill.x) && st.y == Some(slot.drill.y)));
    // Stone drills and coal loops: nothing built.
    assert_eq!(s.harvest_stone_drills_now(4).unwrap(), 0);
    assert!(s.harvest_coal_loop_now(0).is_err());
}

#[test]
fn coal_loop_now_with_saturation() {
    let Some(f) = fixture() else { return };
    let coal_loop = test_loop(pt(1.0, 1.0));
    let mut s = f.state(true);
    s.coal_state = Some(CoalLoopState { coal_loop: &coal_loop, start_tick: 0, taken: vec![0] });
    s.tick = 3000;
    s.enable_coal_saturation();
    assert!(s.cfg.coal_saturation);
    assert_eq!(s.factory.as_ref().unwrap().loop_sat[0], [(9, 3000)]);
    s.tick = 80_000;
    assert_eq!(s.harvest_coal_loop_now(0).unwrap(), 46);
    assert_eq!(s.harvest_coal_loop_now(0).unwrap(), 0);
    assert!(s.harvest_coal_loop_now(1).is_err());
    assert!(!s.steps.iter().any(|st| st.kind == StepKind::Wait));
    let events = s.next_coal_events();
    let take = s.factory.as_ref().unwrap().loop_sat[0][0].1;
    assert!(events.contains(&SimEvent { tick: take + 300, kind: SimEventKind::CoalReady { loop_idx: 0 } }));
    assert!(events.contains(&SimEvent { tick: take + 300 * 46, kind: SimEventKind::CoalSaturated { loop_idx: 0, drill: 0 } }));
}

#[test]
fn event_clock() {
    let Some(f) = fixture() else { return };
    let coal_loop = test_loop(pt(1.0, 1.0));
    let mut s = f.state(false);
    let mut hand = Smelter::furnace_only(slot(), "iron-plate", 0, 1, "coal");
    hand.put_ore(0, 3);
    s.iron_smelters.push(hand);
    s.copper_smelters.push(Smelter::new(slot(), "copper-plate", 0, 100_000));
    let ev = s.next_smelter_events();
    let iron = |kind| ev.iter().find(|e| e.kind == kind).map(|e| e.tick);
    assert_eq!(iron(SimEventKind::PlateReady { metal: Metal::Iron, idx: 0 }), Some(SMELT_TICKS_ORE));
    assert_eq!(iron(SimEventKind::OutputCap { metal: Metal::Iron, idx: 0 }), None);
    let (metal, idx, burner) = (Metal::Iron, 0, Burner::Furnace);
    assert_eq!(iron(SimEventKind::FuelOut { metal, idx, burner }), Some(FUEL_TICKS_FURNACE_COAL));
    assert_eq!(iron(SimEventKind::FuelLow { metal, idx, burner }), Some(FUEL_TICKS_FURNACE_COAL - LOW_FUEL_TICKS));
    assert_eq!(iron(SimEventKind::FuelOut { metal, idx, burner: Burner::Drill }), None);
    let metal = Metal::Copper;
    assert_eq!(iron(SimEventKind::PlateReady { metal, idx }), Some(SMELT_TICKS_DRILL));
    assert_eq!(iron(SimEventKind::OutputCap { metal, idx }), Some(OUTPUT_CAP * SMELT_TICKS_DRILL));
    assert_eq!(iron(SimEventKind::FuelOut { metal, idx, burner: Burner::Drill }), Some(100_000));
    assert!(s.next_craft_event().is_none() && s.next_boiler_event().is_none());
    s.craft("iron-gear-wheel", 1, "").unwrap();
    assert_eq!(s.next_craft_event(), Some(SimEvent { tick: s.pending[0].0, kind: SimEventKind::CraftDone }));
    s.power_built = true;
    s.boiler_fuel_until = 10_000;
    assert_eq!(s.next_boiler_event().unwrap(), SimEvent { tick: 10_000 - LOW_FUEL_TICKS, kind: SimEventKind::BoilerLow });
    s.coal_state = Some(CoalLoopState { coal_loop: &coal_loop, start_tick: 0, taken: vec![0] });
    let coal = s.next_coal_events();
    assert_eq!(coal, [
        SimEvent { tick: 600, kind: SimEventKind::CoalReady { loop_idx: 0 } },
        SimEvent { tick: 300 + 300 * 46, kind: SimEventKind::CoalSaturated { loop_idx: 0, drill: 0 } },
    ]);
    let all = s.next_events();
    assert!(all.windows(2).all(|w| w[0].tick <= w[1].tick));
    assert_eq!(all[0], SimEvent { tick: FUEL_TICKS_FURNACE_COAL - LOW_FUEL_TICKS, kind: SimEventKind::FuelLow { metal: Metal::Iron, idx, burner } });
    assert!(SimEventKind::OutputCap { metal, idx }.is_loss() && !SimEventKind::CraftDone.is_loss());
}
