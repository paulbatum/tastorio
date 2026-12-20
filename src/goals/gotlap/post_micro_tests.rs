use super::*;
use crate::goals::gotlap::micro::GotlapMicroAction;
use crate::goals::gotlap::{Gotlap, Progress, Task};
use crate::search::ScheduleDomain;
use crate::sim::{QUEUE_CATCH_UP, QUEUE_LAG};
use crate::types::SeedMap;

const SEED: u64 = 346705522;

fn map() -> Option<(&'static Prototypes, &'static SeedMap)> {
    let p = Prototypes::shared().ok()?;
    let map = crate::sites::test_support::seed_map(SEED)?;
    Some((p, Box::leak(Box::new(map))))
}

/// A powered GOTLAP factory (steam power, cell 0, starting labs, research queued, automation's red packs held).
fn powered_unloaded() -> Option<(SimState<'static>, Progress, &'static GotlapLayout, GotlapConfig, &'static Prototypes)> {
    let (p, map) = map()?;
    let domain = Gotlap::new(map, p);
    let cfg = domain.candidates()[0];
    let layout: &'static GotlapLayout = Box::leak(Box::new(domain.build_layout(&cfg).ok()?));
    let mut sim = SimState::new(&layout.route_cache, p, true, false);
    Gotlap::init_sim(&mut sim, layout, &cfg);
    for (item, amount) in [
        ("iron-plate", 500),
        ("copper-plate", 300),
        ("stone", 80),
        ("coal", 400),
        ("wood", 80),
        ("offshore-pump", 1),
        ("boiler", 1),
        ("steam-engine", 2),
        ("iron-chest", 1),
        ("burner-inserter", 1),
        ("small-electric-pole", 40),
        ("lab", 2),
        (RED, 10),
    ] {
        sim.inv.set(item, amount);
    }
    sim.set_tech_done("steam-power", 0);
    sim.set_tech_done("electronics", 0);
    sim.set_tech_done(RED, 0);
    let mut st = Progress::default();
    for a in [
        GotlapMicroAction::BuildPower { chest: 60 },
        GotlapMicroAction::WireCell,
        GotlapMicroAction::PlaceLabs,
        GotlapMicroAction::QueueResearch,
    ] {
        st = Gotlap::execute_task(&mut sim, &st, Task::Micro(a), layout, &cfg).ok()?;
    }
    Some((sim, st, layout, cfg, p))
}

/// A powered GOTLAP factory (steam power, cell 0, starting labs, automation loaded) with plenty of held items.
fn powered() -> Option<(SimState<'static>, Progress, &'static GotlapLayout, GotlapConfig, &'static Prototypes)> {
    let (mut sim, st, layout, cfg, p) = powered_unloaded()?;
    let st = Gotlap::execute_task(&mut sim, &st, Task::PostMicro(GotlapPostAction::LoadLabs), layout, &cfg).ok()?;
    for (item, amount) in [("assembling-machine-1", 20), ("small-electric-pole", 40), ("iron-gear-wheel", 40)] {
        sim.inv.set(item, amount);
    }
    Some((sim, st, layout, cfg, p))
}

/// Plan and place assembler batches until at least three assemblers stand (anonymous, no recipes).
fn place_assemblers(sim: &mut SimState<'static>, st: &Progress, l: &'static GotlapLayout, cfg: &GotlapConfig) -> Progress {
    let mut st = st.clone();
    while placed(sim, Machine::Assembler) < 3 {
        st = execute(sim, &st, GotlapPostAction::Invest { kind: Machine::Assembler }, l, cfg, None).unwrap();
        st = execute(sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Assembler }, l, cfg, None).unwrap();
    }
    st
}

fn set_recipes(actions: &[GotlapPostAction]) -> Vec<(u8, u8)> {
    actions
        .iter()
        .filter_map(|a| match *a {
            GotlapPostAction::SetRecipe { machine, recipe } => Some((machine, recipe)),
            _ => None,
        })
        .collect()
}

#[test]
fn layout_assembler_pads_are_anonymous() {
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    for cfg in domain.candidates() {
        let l = domain.build_layout(&cfg).unwrap();
        assert_eq!(l.pads(PadKind::Lab).count(), cfg.labs);
        assert_eq!(l.pads(PadKind::Assembler).count(), cfg.assemblers);
        let first_assembler = l.machines.iter().position(|m| m.kind == PadKind::Assembler).unwrap();
        assert!(l.machines[first_assembler..].iter().all(|m| m.kind == PadKind::Assembler), "labs fill the field first");
        for m in &l.machines {
            assert_eq!(l.pad_at(m.placement.position).map(|x| x.cell), Some(m.cell));
        }
    }
}

#[test]
fn assembler_recipes_come_from_the_flow_graph() {
    let Some((p, _)) = map() else { return };
    let names = PostData::new(p).assembler_recipe_names();
    for r in [RED, GREEN, ENGINE, "iron-gear-wheel", "copper-cable", "electronic-circuit", "inserter", "transport-belt", "pipe"] {
        assert!(names.contains(&r), "{r} missing from {names:?}");
    }
    assert!(!names.contains(&"steel-plate"), "steel smelts in furnaces");
    assert_eq!(shared_recipe_name(names.iter().position(|&n| n == RED).unwrap() as u8), Some(RED));
}

fn electric(sim: &SimState<'_>) -> Vec<usize> {
    (0..factory(sim).crafters.len()).filter(|&i| factory(sim).crafters[i].electric).collect()
}

fn recipe_index(d: &PostData<'_>, name: &str) -> u8 {
    d.assembler_recipe_names().iter().position(|&n| n == name).unwrap() as u8
}

/// `sim` with red science loaded into the labs for the red-only technologies up to logistic-science-pack, waited out
/// until green science unlocks.
fn green_unlocked(sim: &mut SimState<'static>, st: &Progress, l: &'static GotlapLayout, cfg: &GotlapConfig) -> Progress {
    sim.inv.set(RED, 80);
    let st = execute(sim, st, GotlapPostAction::LoadLabs, l, cfg, None).unwrap();
    let unlock = sim.unlock_tick(GREEN).unwrap();
    sim.wait_until(unlock, "test");
    assert!(sim.recipe_unlocked_now(GREEN));
    st
}

#[test]
fn placed_assemblers_take_the_flow_best_recipe_at_once() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let electric = electric(&sim);
    assert!(electric.len() >= 2);
    assert!(electric.iter().all(|&i| factory(&sim).crafters[i].recipe.is_none() && factory(&sim).crafters[i].role == ASSEMBLER));

    // An idle assembler gets the recipe the flow estimate rates best before anything else: red science, while the
    // labs wait for packs before green unlocks.
    let legal_now = legal(&mut sim, &st, l, &d, &cfg);
    let offered = set_recipes(&legal_now);
    assert_eq!(offered.len(), legal_now.len(), "the choice is forced: {legal_now:?}");
    let names: Vec<&str> = offered.iter().map(|&(_, r)| d.assembler_recipe(r).unwrap()).collect();
    let machine = offered[0].0;
    assert!(offered.iter().all(|&(m, _)| m == machine), "only one canonical target: {offered:?}");
    assert_eq!(names[0], RED, "starving labs get red science: {names:?}");
    assert!(names.len() <= SET_RECIPE_CHOICES);
    assert!(!names.contains(&GREEN) && !names.contains(&ENGINE), "locked recipes are not offered: {names:?}");

    let st = execute(&mut sim, &st, GotlapPostAction::SetRecipe { machine, recipe: offered[0].1 }, l, &cfg, Some(&d)).unwrap();
    assert_eq!(factory(&sim).crafters[machine as usize].recipe, Some(RED));
    assert!(sim.steps.iter().any(|s| s.kind == crate::types::StepKind::Recipe && s.recipe.as_deref() == Some(RED)));
    let next = set_recipes(&legal(&mut sim, &st, l, &d, &cfg));
    assert!(!next.is_empty() && next.iter().all(|&(m, _)| m != machine), "the next unassigned assembler is offered: {next:?}");
}

#[test]
fn unassigned_pads_never_wait_for_locked_recipes() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    place_assemblers(&mut sim, &st, l, &cfg);
    let (last, rest) = electric(&sim).split_last().map(|(a, b)| (*a, b.to_vec())).unwrap();
    for &i in &rest {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    // Green science is still locked: the remaining pad is set at once to an unlocked recipe with demand.
    let demand = MachineDemand::new(&sim, &d);
    let set = fresh_recipe_actions(&sim, l, &cfg, &d, &demand);
    assert!(!set.is_empty() && set.len() <= SET_RECIPE_CHOICES, "{set:?}");
    for (m, r) in set_recipes(&set) {
        assert_eq!(m as usize, last);
        let name = d.assembler_recipe(r).unwrap();
        assert!(sim.recipe_unlocked_now(name) && demand.runs(name) > 0, "{name}");
    }
}

#[test]
fn unfed_intermediates_are_not_offered() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    place_assemblers(&mut sim, &st, l, &cfg);
    let k = |name: &str| recipe_index(&d, name) as usize;
    // Assemblers load held raw plates and the gears the hand crafts in bulk.
    for r in ["copper-cable", "iron-gear-wheel", "transport-belt", "pipe", RED, GREEN, ENGINE] {
        assert!(feedable(&d, k(r)), "{r}");
    }
    assert!(!feedable(&d, k("electronic-circuit")) && !feedable(&d, k("inserter")));
    // Nor does a cable assembler feed circuits: its cables go into the inventory, where the hand's circuit crafts use
    // them first.
    let first = electric(&sim)[0];
    sim.set_crafter_recipe(first, "copper-cable", "test").unwrap();
    let demand = MachineDemand::new(&sim, &d);
    let offered = recipe_candidates(&sim, &d, &demand, None, sim.tick);
    assert!(!offered.contains(&k("electronic-circuit")) && !offered.contains(&k("inserter")), "{offered:?}");
    assert!(offered.contains(&k(RED)), "{offered:?}");
}

#[test]
fn finished_red_assemblers_switch_to_green_after_its_unlock() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let electric = electric(&sim);
    for &i in &electric {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    let mut st = green_unlocked(&mut sim, &st, l, &cfg);
    // Every lab stands and most red science is in hand, so the labs will wait for green.
    sim.inv.set("lab", 20);
    while batch(&sim, l, &cfg, Machine::Lab) > 0 {
        st = execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::Lab }, l, &cfg, None).unwrap();
        st = execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Lab }, l, &cfg, None).unwrap();
    }
    sim.inv.set(RED, 300);
    let first = electric[0];
    let cell = l.pad_at(factory(&sim).crafters[first].pos).unwrap().cell;
    sim.walk_to(l.cells[cell].stand, "test").unwrap();
    sim.arrive();
    sim.load_crafter(first, 2, "test").unwrap();
    let demand = MachineDemand::new(&sim, &d);
    assert!(demand.runs(RED) > 0);
    assert!(fresh_recipe_actions(&sim, l, &cfg, &d, &demand).is_empty());
    let running = set_recipes(&switch_actions(&sim, l, &cfg, &d, &demand));
    assert!(running.iter().all(|&(m, _)| m as usize != first), "a running assembler is not switched: {running:?}");

    // Once its crafts are done, the labs' wait for green science makes a switch worth offering.
    let done = factory(&sim).crafters[first].run_end + TAKE_MARGIN;
    sim.wait_until(done, "test");
    let switches = set_recipes(&switch_actions(&sim, l, &cfg, &d, &demand));
    let green = recipe_index(&d, GREEN);
    assert!(switches.contains(&(first as u8, green)), "{switches:?}");
    assert!(switches.len() <= SET_RECIPE_CHOICES);

    // Search takes the finished output (a loaded crafter's recipe never changes) and switches on arrival, without
    // waiting.
    let mut search = sim.clone_with(Some(false));
    search.fast_routing = true;
    let secured = red_secured(&search);
    let at = search.tick;
    execute(&mut search, &st, GotlapPostAction::SetRecipe { machine: first as u8, recipe: green }, l, &cfg, Some(&d)).unwrap();
    assert_eq!(factory(&search).crafters[first].recipe, Some(GREEN));
    assert_eq!(red_secured(&search), secured, "the red packs made are kept");
    assert!(search.tick <= at + 120, "no hidden wait: {at} -> {}", search.tick);
}

#[test]
fn h_split2_stays_finite_with_every_pad_on_red() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let mut st = st.clone();
    while batch(&sim, l, &cfg, Machine::Assembler) > 0 {
        st = execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::Assembler }, l, &cfg, None).unwrap();
        st = execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Assembler }, l, &cfg, None).unwrap();
    }
    for i in electric(&sim) {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    // No pad is left for green science before it unlocks; the red assemblers can switch once their work is done.
    let h = h_split2(&sim, &st, l, &d, &cfg);
    assert!(h < crate::flow::INFEASIBLE / 2, "{h}");
}

#[test]
fn science_assemblers_hold_a_bounded_load() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    place_assemblers(&mut sim, &st, l, &cfg);
    let e = electric(&sim);
    let (red, gear) = (e[0], e[1]);
    sim.set_crafter_recipe(red, RED, "test").unwrap();
    sim.set_crafter_recipe(gear, "iron-gear-wheel", "test").unwrap();
    let f = factory(&sim);
    let cap = PACK_LOAD_HORIZON / f.crafters[red].craft_ticks + 1;
    assert!(cap < f.crafters[red].max_load(sim.tick));
    assert_eq!(load_room(&f.crafters[red], sim.tick), cap);
    assert_eq!(load_room(&f.crafters[gear], sim.tick), f.crafters[gear].max_load(sim.tick));
    let cell = l.pad_at(f.crafters[red].pos).unwrap().cell;
    // Loaded work counts against the cap until it is done.
    sim.inv.set("copper-plate", 100);
    sim.inv.set("iron-gear-wheel", 100);
    sim.walk_to(l.cells[cell].stand, "test").unwrap();
    sim.arrive();
    sim.load_crafter(red, cap, "test").unwrap();
    assert_eq!(load_room(&factory(&sim).crafters[red], sim.tick), 0);
    let done = factory(&sim).crafters[red].run_end;
    sim.wait_until(done, "test");
    assert_eq!(load_room(&factory(&sim).crafters[red], sim.tick), cap.min(factory(&sim).crafters[red].max_load(sim.tick)));
}

#[test]
fn loads_wait_for_freshly_landed_queue_crafts_to_settle() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    place_assemblers(&mut sim, &st, l, &cfg);
    let idx = (0..factory(&sim).crafters.len()).find(|&i| factory(&sim).crafters[i].electric).unwrap();
    sim.set_crafter_recipe(idx, RED, "").unwrap();
    let t = sim.tick;
    let crafts = vec![(t - 5, "iron-gear-wheel", 1), (t - 30, "iron-gear-wheel", 1)];
    let fresh = InFlight { lag: QUEUE_LAG, crafts };
    // Spare stock covers the newest arrival, so nothing waits.
    sim.inv.set("iron-gear-wheel", 3);
    fresh.settle(&mut sim, idx, 1);
    assert_eq!(sim.tick, t);
    // Both arrivals are needed: wait until the newest has settled.
    sim.inv.set("iron-gear-wheel", 2);
    fresh.settle(&mut sim, idx, 2);
    assert_eq!(sim.tick, t - 5 + QUEUE_LAG);
}

#[test]
fn loads_after_a_long_queue_run_wait_for_the_run_to_catch_up() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    place_assemblers(&mut sim, &st, l, &cfg);
    let idx = (0..factory(&sim).crafters.len()).find(|&i| factory(&sim).crafters[i].electric).unwrap();
    sim.set_crafter_recipe(idx, RED, "").unwrap();
    // The hand-crafting queue has run without a break for 15000 ticks, and a gear the load needs landed 60 ticks ago.
    let t = sim.tick;
    sim.queue_since = t - 15_000;
    let gear = (t - 60, "iron-gear-wheel", 1);
    sim.landed.push(gear);
    sim.inv.set("iron-gear-wheel", 1);
    // Sixty ticks clear a fresh run's QUEUE_LAG, but the run may have caught up on the sim's queue since, so the
    // load waits.
    let fresh = InFlight::new(&sim);
    fresh.settle(&mut sim, idx, 1);
    assert_eq!(sim.tick, gear.0 + QUEUE_LAG + 15_000 / QUEUE_CATCH_UP);
}

#[test]
fn crafts_landed_just_before_a_trip_count_as_in_flight() {
    let Some((mut sim, _, _, _, _)) = powered() else { return };
    let gears = (sim.tick + 10, "iron-gear-wheel", 2);
    sim.pending.push(gears);
    sim.wait(20, "test");
    sim.sync_crafts();
    assert!(sim.landed.contains(&gears) && !sim.pending.contains(&gears));
    // The run may still lag the sim's landing, so a trip starting now treats the gears as in flight.
    assert!(InFlight::new(&sim).crafts.contains(&gears));
    let lag = sim.queue_lag();
    sim.wait(lag, "test");
    assert!(!InFlight::new(&sim).crafts.contains(&gears));
    sim.wait(crate::sim::LANDED_KEEP, "test");
    sim.sync_crafts();
    assert!(!sim.landed.contains(&gears));
}

#[test]
fn pool_finish_spreads_work_over_staggered_machines() {
    assert_eq!(pool_finish(0, vec![]), 0);
    assert_eq!(pool_finish(10, vec![]), crate::flow::INFEASIBLE);
    assert_eq!(pool_finish(100, vec![0]), 100);
    assert_eq!(pool_finish(100, vec![0, 0]), 50);
    // The late machine joins only once it starts: 0..60 alone covers 60, then both share the remaining 40.
    assert_eq!(pool_finish(100, vec![60, 0]), 80);
    assert_eq!(pool_finish(50, vec![0, 60]), 50, "work done before the late machine starts");
}

#[test]
fn assembler_key_is_a_recipe_multiset() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let electric: Vec<usize> = (0..factory(&sim).crafters.len()).filter(|&i| factory(&sim).crafters[i].electric).collect();
    let (a, b) = (electric[0], electric[1]);
    let mut x = sim.clone_with(Some(false));
    let mut y = sim.clone_with(Some(false));
    x.set_crafter_recipe(a, RED, "x").unwrap();
    x.set_crafter_recipe(b, "iron-gear-wheel", "x").unwrap();
    y.set_crafter_recipe(a, "iron-gear-wheel", "y").unwrap();
    y.set_crafter_recipe(b, RED, "y").unwrap();
    assert_eq!(post_key(&x, &st), post_key(&y, &st));
    assert_ne!(post_key(&x, &st), post_key(&sim, &st));
    let counts: Vec<u8> = assembler_multiset(&x).iter().map(|e| e.1).collect();
    assert_eq!(counts.iter().map(|&n| n as usize).sum::<usize>(), electric.len());
}

#[test]
fn only_emptied_assemblers_without_demand_are_rerecipe_targets() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let electric: Vec<usize> = (0..factory(&sim).crafters.len()).filter(|&i| factory(&sim).crafters[i].electric).collect();
    for &i in &electric {
        sim.set_crafter_recipe(i, "iron-gear-wheel", "test").unwrap();
    }
    let cell = l.pad_at(factory(&sim).crafters[electric[0]].pos).unwrap().cell;
    let demand = |runs: i64| MachineDemand { names: vec!["iron-gear-wheel"], runs: vec![runs], work: vec![runs * 60] };
    assert_eq!(recipe_target(&sim, l, cell, &demand(100)), None, "gears are still wanted");
    assert_eq!(recipe_target(&sim, l, cell, &demand(0)), Some(electric[0]), "idle and empty: the first may switch");

    // Loaded work keeps a crafter's recipe until its output is collected.
    let first = electric[0];
    sim.walk_to(l.cells[cell].stand, "test").unwrap();
    sim.load_crafter(first, 2, "test").unwrap();
    let target = recipe_target(&sim, l, cell, &demand(0));
    assert_ne!(target, Some(first));
    let mut search = sim.clone_with(Some(false));
    search.fast_routing = true;
    let red = recipe_index(&d, RED);
    let action = GotlapPostAction::SetRecipe { machine: first as u8, recipe: red };
    assert!(execute(&mut search, &st, action, l, &cfg, Some(&d)).is_err(), "search never waits for a running assembler");
    // An exact replay collects the finished output first, then switches.
    execute(&mut sim, &st, action, l, &cfg, None).unwrap();
    assert_eq!(factory(&sim).crafters[first].recipe, Some(RED));
    let at = factory(&sim).crafters[first].pos;
    let recipes: Vec<_> = sim.steps.iter().filter(|s| s.kind == crate::types::StepKind::Recipe && s.x == Some(at.x) && s.y == Some(at.y)).collect();
    assert_eq!(recipes.len(), 2, "the plan sets, then changes, the recipe");
}

#[test]
fn machines_are_planned_then_placed_within_capacity() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    // Nothing planned: the only choices are investments with capacity left, and at most INVEST_CHOICES of them.
    let options = legal(&mut sim, &st, l, &d, &cfg);
    assert!(!options.is_empty() && options.len() <= INVEST_CHOICES, "{options:?}");
    assert!(options.iter().all(|a| matches!(a, GotlapPostAction::Invest { .. })), "{options:?}");
    let (expected, _, _) = machine_items(&sim, l, &cfg, Machine::Assembler);
    assert!(expected.iter().all(|e| e.0 == "assembling-machine-1"));

    // Placing fills the next free pads in layout order, clears the plan, and never exceeds capacity.
    let mut st = st.clone();
    let pads: Vec<Point> = l.pads(PadKind::Assembler).map(|m| m.placement.position).collect();
    while batch(&sim, l, &cfg, Machine::Assembler) > 0 {
        let n = batch(&sim, l, &cfg, Machine::Assembler);
        assert!(n <= PAD_BATCH);
        let before = placed(&sim, Machine::Assembler);
        assert!(execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Assembler }, l, &cfg, None).is_err(), "only a planned kind is placed");
        st = execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::Assembler }, l, &cfg, None).unwrap();
        assert_eq!(target(&st), Some(Machine::Assembler));
        st = execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Assembler }, l, &cfg, None).unwrap();
        assert_eq!(target(&st), None);
        let electric: Vec<Point> = factory(&sim).crafters.iter().filter(|c| c.electric).map(|c| c.pos).collect();
        assert_eq!(electric.len(), before + n);
        assert_eq!(electric, pads[..before + n], "pads fill in layout order");
    }
    assert_eq!(placed(&sim, Machine::Assembler), capacity(l, &cfg, Machine::Assembler));
    assert!(execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::Assembler }, l, &cfg, None).is_err(), "capacity bound");
    assert!(!invest_options(&sim, l, &cfg, &d).contains(&Machine::Assembler));
}

#[test]
fn investments_follow_the_flow_estimate_then_the_build_order() {
    let Some((sim, _, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let options = invest_options(&sim, l, &cfg, &d);
    // Every kind offered has capacity left.
    assert!(options.iter().all(|&k| batch(&sim, l, &cfg, k) > 0));
    assert!(options.len() >= 2, "{options:?}");
    // A kind at capacity is never offered.
    let full = GotlapConfig { iron: sim.iron_smelters.len(), copper: sim.copper_smelters.len(), ..cfg };
    let options = invest_options(&sim, l, &full, &d);
    assert!(!options.contains(&Machine::Iron) && !options.contains(&Machine::Copper), "{options:?}");
}

#[test]
fn unbuilt_assemblers_wait_for_automation() {
    let Some((mut sim, st, l, cfg, p)) = powered_unloaded() else { return };
    let d = PostData::new(p);
    // Automation's packs are held, not in the labs: the unlock is a lab visit plus its lab work away.
    let (units, dur, _) = LAB_WORK[0];
    let held = assembler_unlock(&sim, l);
    assert!(held >= units * dur / labs(&sim), "{held}");
    // The red pipeline's finish (on assemblers still to build) moves with every tick the visit waits...
    let red = |sim: &SimState<'_>, st: &Progress| sim.tick + h_split2_terms(sim, st, l, &d, &cfg).0[1];
    let r0 = red(&sim, &st);
    let mut idle = sim.clone_with(None);
    idle.wait_until(sim.tick + 6000, "test");
    assert_eq!(assembler_unlock(&idle, l), held);
    assert_eq!(red(&idle, &st), r0 + 6000);
    // ...but not with a visit at once, after which the unlock is research's prediction.
    let st = Gotlap::execute_task(&mut sim, &st, Task::PostMicro(GotlapPostAction::LoadLabs), l, &cfg).unwrap();
    assert_eq!(sim.tick + assembler_unlock(&sim, l), sim.unlock_tick("assembling-machine-1").unwrap());
    assert!(red(&sim, &st) <= r0 + 300, "{} {r0}", red(&sim, &st));
}

#[test]
fn intermediate_assemblers_take_work_off_the_hand() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let hand = |sim: &SimState<'_>| h_split2_terms(sim, &st, l, &d, &cfg).0[4];
    let idle = hand(&sim);
    let e = electric(&sim);
    let mut gears = sim.clone_with(None);
    gears.set_crafter_recipe(e[0], "iron-gear-wheel", "test").unwrap();
    let mut cables = gears.clone_with(None);
    cables.set_crafter_recipe(e[1], "copper-cable", "test").unwrap();
    // Each assembler on an intermediate makes some of what the hand would craft; science packs do not.
    let mut red = sim.clone_with(None);
    red.set_crafter_recipe(e[0], RED, "test").unwrap();
    assert_eq!(hand(&red), idle);
    assert!(hand(&gears) < idle, "{} {idle}", hand(&gears));
    assert!(hand(&cables) < hand(&gears), "{} {}", hand(&cables), hand(&gears));
}



/// Every lab placed, green science unlocked and 300 red packs held, with the placed assemblers still unassigned.
fn labs_built(sim: &mut SimState<'static>, st: &Progress, l: &'static GotlapLayout, cfg: &GotlapConfig) -> Progress {
    let st = place_assemblers(sim, st, l, cfg);
    let mut st = green_unlocked(sim, &st, l, cfg);
    sim.inv.set("lab", 20);
    while batch(sim, l, cfg, Machine::Lab) > 0 {
        st = execute(sim, &st, GotlapPostAction::Invest { kind: Machine::Lab }, l, cfg, None).unwrap();
        st = execute(sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::Lab }, l, cfg, None).unwrap();
    }
    sim.inv.set(RED, 300);
    st
}

#[test]
fn fresh_pads_are_ranked_without_the_other_idle_pads() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    labs_built(&mut sim, &st, l, &cfg);
    let g = d.flow.as_ref().unwrap();
    let e = electric(&sim);
    assert!(e.len() >= 3 && e.iter().all(|&i| factory(&sim).crafters[i].recipe.is_none()));
    let demand = MachineDemand::new(&sim, &d);
    let candidates = recipe_candidates(&sim, &d, &demand, None, sim.tick);
    let ranked = rank_fresh(&sim, l, &cfg, &d, &demand, e[0], &candidates);
    // Each candidate is scored on the factory without the other idle pads, which the model would otherwise count as a
    // flexible pool covering whatever this pad does not.
    let score = |keep_idle: bool, k: usize| {
        let mut s = flow_state(&sim, l, &cfg, g);
        s.machines[e[0]].recipe = Some(d.assembler_recipes[k]);
        let crafters = &factory(&sim).crafters;
        let mut j = 0;
        let mut at = 0;
        s.machines.retain(|_| {
            let keep = keep_idle || j == e[0] || !idle_assembler(&crafters[j], &demand);
            if keep && j < e[0] {
                at += 1;
            }
            j += 1;
            keep
        });
        let params = FlowParams { pin_machine: Some(at), ..rank_params() };
        flow_score(&h_flow(g, &s, &params))
    };
    assert_eq!(ranked.len(), candidates.len());
    for &(got, k) in &ranked {
        assert_eq!(got, score(false, k), "{}", d.assembler_recipe(k as u8).unwrap());
        assert!(got[0] > score(true, k)[0], "the idle pool would lower the estimate");
    }
    assert!(ranked.windows(2).all(|w| w[0].0 <= w[1].0));
}

#[test]
fn switches_below_the_gain_margin_are_not_offered() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    labs_built(&mut sim, &st, l, &cfg);
    let g = d.flow.as_ref().unwrap();
    let e = electric(&sim);
    sim.set_crafter_recipe(e[0], GREEN, "test").unwrap();
    for &i in &e[1..] {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    // Every assembler is finished (nothing loaded) and its recipe still has demand, so each may be switched. Turning a
    // red one green helps the estimate, but by less than the margin.
    let demand = MachineDemand::new(&sim, &d);
    let base = flow_state(&sim, l, &cfg, g);
    let before = h_flow(g, &base, &rank_params());
    let mut green = base.clone();
    green.machines[e[1]].recipe = Some(d.assembler_recipes[recipe_index(&d, GREEN) as usize]);
    let gain = before.total - h_flow(g, &green, &rank_params()).total;
    assert!((0..SWITCH_GAIN).contains(&gain), "{gain}");
    assert!(before.crafting >= before.total - SWITCH_NEAR, "green would be evaluated");
    assert_eq!(set_recipes(&switch_actions(&sim, l, &cfg, &d, &demand)), vec![]);
}

#[test]
fn split2_turns_on_the_runner_bounds() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    assert!(sim.cfg.runner_bounds && sim.cfg.pad_estimated_walks);
    sim.cfg.runner_bounds = false;
    sim.cfg.pad_estimated_walks = false;
    execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::Assembler }, l, &cfg, None).unwrap();
    assert!(sim.cfg.runner_bounds && sim.cfg.pad_estimated_walks);
}

#[test]
fn exact_crafts_fetch_missing_plates_from_the_smelters() {
    let Some((mut sim, _, l, _, _)) = powered() else { return };
    sim.inv.set("iron-plate", 3);
    sim.inv.set("copper-plate", 0);
    sim.inv.set("copper-cable", 6);
    // Circuits need an iron plate and three cables each; the cables short are crafted from copper.
    let mut short = sim.craft_shortfall("electronic-circuit", 5);
    short.sort_unstable();
    assert_eq!(short, vec![("copper-plate", 5), ("iron-plate", 2)]);
    assert!(sim.craft_shortfall("electronic-circuit", 1).is_empty());

    for (item, n) in [("burner-mining-drill", 1), ("stone-furnace", 1), ("coal", 50)] {
        sim.inv.add(item, n);
    }
    let slot = l.iron_slots.iter().find(|s| !sim.iron_smelters.iter().any(|sm| sm.slot.drill == s.drill)).unwrap().clone();
    sim.place_smelter(&slot, Metal::Iron, 10, "test", "coal").unwrap();
    sim.wait(7200, "test");
    assert!(stored_total(&sim, Metal::Iron) >= 20, "{}", stored_total(&sim, Metal::Iron));
    sim.inv.set("iron-plate", 2);
    let gears = sim.inv.get("iron-gear-wheel");
    // Search fails such a craft; an exact replay fetches the plates and crafts it.
    assert!(craft_aligned(&mut sim.clone_with(Some(false)), "iron-gear-wheel", 10, "test", false).is_err());
    craft_aligned(&mut sim, "iron-gear-wheel", 10, "test", true).unwrap();
    sim.wait(1000, "test");
    sim.sync_crafts();
    assert_eq!(sim.inv.get("iron-gear-wheel"), gears + 10);
}

#[test]
fn exact_placements_wait_for_queued_build_items() {
    let Some((mut sim, _, _, _, _)) = powered() else { return };
    let pos = sim.pos;
    let late = (sim.tick + 300, "small-electric-pole", 2);
    sim.pending.push(late);
    let needs = [("small-electric-pole", sim.inv.get("small-electric-pole") + 2)];
    // Search fails a step whose items land after it fires; an exact replay, whose queue can run behind search's, waits.
    let mut search = sim.clone_with(Some(false));
    search.fast_routing = true;
    assert!(ready_by_reach(&mut search, &needs, pos).is_err());
    let expected = late.0 + sim.queue_lag();
    ready_by_reach(&mut sim, &needs, pos).unwrap();
    assert_eq!(sim.tick, expected);
}

#[test]
fn locomotive_steel_is_released_near_the_end_of_research() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let mut st = st.clone();
    sim.inv.set("stone-furnace", 20);
    st = execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::SteelRow }, l, &cfg, None).unwrap();
    st = execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::SteelRow }, l, &cfg, None).unwrap();
    assert!(green_left(&sim) > 0);
    assert_eq!(steel_wanted(&sim, false), 0);
    assert_eq!(steel_wanted(&sim, true), STEEL_TOTAL);
    // The steel's smelting is part of the estimate.
    let steel = |sim: &SimState<'_>| h_split2_terms(sim, &st, l, &d, &cfg).0[8];
    let rows = l.steel_row.furnaces.len() as i64;
    assert!(steel(&sim) >= STEEL_TOTAL * STEEL_TICKS / rows, "{}", steel(&sim));
    // With the whole research still ahead, the release is not due; it is once railway is funded and near completion.
    assert!(!steel_release_due(&sim, l, &cfg));
    assert!(research_left(&sim, l, &cfg) > steel_finish(&sim, l) + STEEL_RELEASE_LEAD);
    let tick = sim.tick;
    let r = sim.factory.as_mut().unwrap().research.as_mut().unwrap();
    r.delivered = [RED_TOTAL, GREEN_TOTAL];
    // Unfunded railway (predict_done == None) must not collapse research_left to 0.
    assert!(research_left(&sim, l, &cfg) > 0);
    let r = sim.factory.as_mut().unwrap().research.as_mut().unwrap();
    if let Some(last) = r.done.last_mut() {
        *last = Some(tick + 1000);
    }
    assert!(steel_release_due(&sim, l, &cfg), "{} {}", research_left(&sim, l, &cfg), steel_finish(&sim, l));
}

#[test]
fn steel_loads_spread_initial_goal_across_all_furnaces() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    sim.inv.set("stone-furnace", 20);
    sim.inv.set("iron-plate", 200);
    sim.inv.set("coal", 40);
    let st = execute(&mut sim, &st, GotlapPostAction::Invest { kind: Machine::SteelRow }, l, &cfg, None).unwrap();
    let _ = execute(&mut sim, &st, GotlapPostAction::PlaceMachine { kind: Machine::SteelRow }, l, &cfg, None).unwrap();
    let tick = sim.tick;
    let r = sim.factory.as_mut().unwrap().research.as_mut().unwrap();
    for (i, t) in r.techs.iter().enumerate() {
        if t.name == "steel-processing" || t.name == "engine" {
            r.done[i] = Some(tick);
        }
    }
    let loads = steel_loads(&sim, false);
    let n = l.steel_row.furnaces.len();
    assert_eq!(loads.len(), n, "initial 20 steel should use every furnace in parallel: {loads:?}");
    let total: i64 = loads.iter().map(|e| e.1).sum();
    assert_eq!(total, ENGINES);
    let max = loads.iter().map(|e| e.1).max().unwrap();
    let min = loads.iter().map(|e| e.1).min().unwrap();
    assert!(max - min <= 1, "initial steel should be balanced across furnaces: {loads:?}");
}

#[test]
fn loading_labs_does_not_increase_research_left() {
    let Some((mut sim, _, l, cfg, _)) = powered() else { return };
    sim.inv.add(RED, 20);
    let before = research_left(&sim, l, &cfg);
    load_labs(&mut sim, l).unwrap();
    let after = research_left(&sim, l, &cfg);
    assert!(after <= before, "loading labs should not penalize research_left: before={before} after={after}");
}

#[test]
fn steel_row_invest_delta_works_before_steel_unlocks() {
    let Some((sim, _, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let g = d.flow.as_ref().unwrap();
    assert!(!unlocked_by(&sim, "steel-plate", sim.tick));
    let mut s = flow_state(&sim, l, &cfg, g);
    // Once enough labs and assemblers exist that single-furnace steel would bottleneck the critical path,
    // building the 6-furnace steel row before steel-processing unlocks must lower h_flow (not silently return 0).
    let am = g.kind("assembling-machine-1").unwrap();
    s.labs = 10;
    s.lab_slots = 0;
    for _ in 0..10 {
        s.machines.push(crate::flow::FlowMachine { kind: am, recipe: None, free: s.tick, loaded: 0 });
    }
    s.free_slots[am as usize] = 0;
    for tech in ["automation", GREEN, "logistics", "logistics-2"] {
        if let Some(t) = g.tech(tech) {
            s.tech_units[t as usize] = 0.0;
        }
    }
    for pack in [RED, GREEN] {
        if let Some(i) = g.item(pack) {
            s.stock[i as usize] = 1000;
        }
    }
    for sup in &mut s.supply {
        sup.stored += 20_000;
    }
    let params = FlowParams { max_optional: 0, ..Default::default() };
    let before = h_flow(g, &s, &params);
    let delta = invest_delta(&sim, l, &cfg, g, &s, &params, &before, Machine::SteelRow);
    assert!(delta < -5000, "building the 6-furnace steel row before unlock should strongly lower h_flow, got {delta}");
}

#[test]
fn post_dominance_protects_cables_locomotive_and_uncollected_output() {
    let Some((mut a, st, l, cfg, _)) = powered() else { return };
    place_assemblers(&mut a, &st, l, &cfg);
    let e = electric(&a)[0];
    a.set_crafter_recipe(e, RED, "test").unwrap();
    let mut b = a.clone();
    // Holding a locomotive or copper cables cannot be dominated by holding 0.
    b.inv.set("locomotive", 1);
    assert!(!GotlapSplit2::dominates(&post_dominance(&a, &st), &post_dominance(&b, &st)));
    let mut c = a.clone();
    c.inv.set("copper-cable", 20);
    assert!(!GotlapSplit2::dominates(&post_dominance(&a, &st), &post_dominance(&c, &st)));
    // More lifetime loads with 0 uncollected output cannot dominate fewer loads with uncollected output waiting.
    a.factory.as_mut().unwrap().crafters[e].loaded = 15;
    a.factory.as_mut().unwrap().crafters[e].credited = 15;
    let mut d_sim = a.clone();
    d_sim.factory.as_mut().unwrap().crafters[e].loaded = 10;
    d_sim.factory.as_mut().unwrap().crafters[e].credited = 0;
    assert!(!GotlapSplit2::dominates(&post_dominance(&a, &st), &post_dominance(&d_sim, &st)));
}
