use super::*;
use crate::goals::gotlap::Progress;
use crate::goals::gotlap::Gotlap;
use crate::search::ScheduleDomain;
use crate::types::SeedMap;

const SEED: u64 = 346705522;

fn map() -> Option<(&'static Prototypes, &'static SeedMap)> {
    let p = Prototypes::shared().ok()?;
    let map = crate::sites::test_support::seed_map(SEED)?;
    Some((p, Box::leak(Box::new(map))))
}

/// A powered GOTLAP factory (steam power, cell 0, starting labs, automation loaded) with plenty of held items.
fn powered() -> Option<(SimState<'static>, Progress, &'static GotlapLayout, GotlapConfig, &'static Prototypes)> {
    let (p, map) = map()?;
    let domain = Gotlap::new(map, p);
    let cfg = domain.candidates()[0];
    let layout: &'static GotlapLayout = Box::leak(Box::new(domain.build_layout(&cfg).ok()?));
    let mut sim = SimState::new(&layout.route_cache, p, true, false);
    Gotlap::init_sim(&mut sim, layout, &cfg);
    for (item, amount) in [("iron-plate", 500), ("copper-plate", 300), ("stone", 80), ("coal", 400), ("wood", 80)] {
        sim.inv.set(item, amount);
    }
    let st = Gotlap::execute_task(&mut sim, &Progress::default(), crate::goals::gotlap::Task::BuildPower, layout, &cfg).ok()?;
    let st = Gotlap::execute_task(&mut sim, &st, crate::goals::gotlap::Task::LoadAutomation, layout, &cfg).ok()?;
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
    for i in rest {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    // Green science is still locked: the last pad is set at once to an unlocked recipe with demand.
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
fn set_recipe_ignores_the_legacy_roles() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let roles = [
        GotlapConfig { red: 1, green: 1, engine: 1, gear: 0, cable: 0, ..cfg },
        GotlapConfig { red: 6, green: 6, engine: 0, gear: 2, cable: 1, ..cfg },
    ];
    let fresh: Vec<_> = roles.iter().map(|c| legal(&mut sim.clone_with(Some(false)), &st, l, &d, c)).collect();
    assert!(!set_recipes(&fresh[0]).is_empty());
    assert_eq!(fresh[0], fresh[1]);
    for i in electric(&sim) {
        sim.set_crafter_recipe(i, "iron-gear-wheel", "test").unwrap();
    }
    let st = green_unlocked(&mut sim, &st, l, &cfg);
    let later: Vec<_> = roles.iter().map(|c| legal(&mut sim.clone_with(Some(false)), &st, l, &d, c)).collect();
    assert_eq!(later[0], later[1]);
}

#[test]
fn unfed_intermediates_are_not_offered() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    place_assemblers(&mut sim, &st, l, &cfg);
    let k = |name: &str| recipe_index(&d, name) as usize;
    // Circuits need cables and inserters need circuits: the hand crafts neither in bulk.
    assert!(feedable(&sim, &d, k("copper-cable")) && feedable(&sim, &d, k("iron-gear-wheel")) && feedable(&sim, &d, k(RED)));
    assert!(!feedable(&sim, &d, k("electronic-circuit")) && !feedable(&sim, &d, k("inserter")));
    let first = electric(&sim)[0];
    sim.set_crafter_recipe(first, "copper-cable", "test").unwrap();
    assert!(feedable(&sim, &d, k("electronic-circuit")), "a cable assembler feeds circuits");
    assert!(!feedable(&sim, &d, k("inserter")));
    let demand = MachineDemand::new(&sim, &d);
    let offered = recipe_candidates(&sim, &d, &demand, None, sim.tick);
    assert!(offered.contains(&k("electronic-circuit")) && !offered.contains(&k("inserter")), "{offered:?}");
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
    assert!(cap < service_room(&f.crafters[red], sim.tick));
    assert_eq!(load_room(&f.crafters[red], sim.tick), cap);
    assert_eq!(load_room(&f.crafters[gear], sim.tick), service_room(&f.crafters[gear], sim.tick));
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
    assert_eq!(load_room(&factory(&sim).crafters[red], sim.tick), cap.min(service_room(&factory(&sim).crafters[red], sim.tick)));
}

#[test]
fn loads_wait_for_freshly_landed_queue_crafts_to_settle() {
    let Some((mut sim, st, l, cfg, _)) = powered() else { return };
    place_assemblers(&mut sim, &st, l, &cfg);
    let idx = (0..factory(&sim).crafters.len()).find(|&i| factory(&sim).crafters[i].electric).unwrap();
    sim.set_crafter_recipe(idx, RED, "").unwrap();
    let t = sim.tick;
    let fresh = InFlight(vec![(t - 5, "iron-gear-wheel", 1), (t - 30, "iron-gear-wheel", 1)]);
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
fn crafts_landed_just_before_a_trip_count_as_in_flight() {
    let Some((mut sim, _, _, _, _)) = powered() else { return };
    let gears = (sim.tick + 10, "iron-gear-wheel", 2);
    sim.pending.push(gears);
    sim.wait(20, "test");
    sim.sync_crafts();
    assert!(sim.landed.contains(&gears) && !sim.pending.contains(&gears));
    // The run may still lag the sim's landing, so a trip starting now treats the gears as in flight.
    assert!(InFlight::new(&sim).0.contains(&gears));
    sim.wait(QUEUE_LAG, "test");
    assert!(!InFlight::new(&sim).0.contains(&gears));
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
    // Every kind offered has capacity left, and ranks follow the build order among kinds the estimate rates alike.
    assert!(options.iter().all(|&k| batch(&sim, l, &cfg, k) > 0));
    let first = Machine::of_build(l.builds[0]).0;
    assert!(options.contains(&first) || options.iter().any(|&k| build_order_rank(&sim, l, &cfg, k) < build_order_rank(&sim, l, &cfg, first)) || options.len() >= 2, "{options:?}");
    assert_eq!(build_order_rank(&sim, l, &cfg, first), 0);
    // A kind at capacity is never offered.
    let full = GotlapConfig { iron: sim.iron_smelters.len(), copper: sim.copper_smelters.len(), ..cfg };
    let options = invest_options(&sim, l, &full, &d);
    assert!(!options.contains(&Machine::Iron) && !options.contains(&Machine::Copper), "{options:?}");
}

#[test]
fn unbuilt_assemblers_wait_for_automation() {
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    let cfg = domain.candidates()[0];
    let l: &'static GotlapLayout = Box::leak(Box::new(domain.build_layout(&cfg).unwrap()));
    let mut sim = SimState::new(&l.route_cache, p, true, false);
    Gotlap::init_sim(&mut sim, l, &cfg);
    for (item, amount) in [("iron-plate", 500), ("copper-plate", 300), ("stone", 80), ("coal", 400), ("wood", 80)] {
        sim.inv.set(item, amount);
    }
    let st = Gotlap::execute_task(&mut sim, &Progress::default(), crate::goals::gotlap::Task::BuildPower, l, &cfg).unwrap();
    sim.inv.set(RED, 10);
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
    let st = Gotlap::execute_task(&mut sim, &st, crate::goals::gotlap::Task::LoadAutomation, l, &cfg).unwrap();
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
