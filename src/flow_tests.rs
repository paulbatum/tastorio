use std::sync::Arc;

use super::*;
use crate::goals::gotlap::post_micro::FLOW_GOAL;
use crate::sim::{RouteCache, Smelter};

fn graph() -> Option<(&'static Prototypes, FlowGraph<'static>)> {
    let p = Prototypes::shared().ok()?;
    Some((p, FlowGraph::new(p, &FLOW_GOAL).unwrap()))
}

fn id(g: &FlowGraph<'_>, item: &str) -> ItemId {
    g.item(item).unwrap_or_else(|| panic!("{item} not in graph"))
}

fn rid(g: &FlowGraph<'_>, recipe: &str) -> RecipeId {
    g.recipe(recipe).unwrap_or_else(|| panic!("{recipe} not in graph"))
}

/// Every technology researched, nothing demanded except `demand`.
fn crafting_state(g: &FlowGraph<'_>, demand: &[(&str, i64)]) -> FlowState {
    let mut s = FlowState::new(g, 1000);
    s.demand.iter_mut().for_each(|d| *d = 0);
    s.tech_units.iter_mut().for_each(|u| *u = 0.0);
    for &(item, n) in demand {
        s.demand[id(g, item) as usize] = n;
    }
    s
}

#[test]
fn gotlap_closure_matches_the_locomotive_bill() {
    let Some((_, g)) = graph() else { return };
    let am = g.kind("assembling-machine-1").unwrap();
    let furnace = g.kind("stone-furnace").unwrap();
    let r = |name: &str| &g.recipes[rid(&g, name) as usize];
    assert!(!r("engine-unit").hand && r("engine-unit").machine == Some(am));
    assert!(!r("steel-plate").hand && r("steel-plate").machine == Some(furnace));
    for dual in ["iron-gear-wheel", "electronic-circuit", "inserter", "transport-belt", "automation-science-pack", "logistic-science-pack"] {
        assert!(r(dual).hand && r(dual).machine == Some(am), "{dual}");
    }
    assert!(g.recipe("iron-plate").is_none(), "plates are raw supply");
    assert_eq!(g.techs[r("locomotive").unlock.unwrap() as usize].name, "railway");
    assert_eq!(g.techs[r("engine-unit").unlock.unwrap() as usize].name, "engine");
    assert_eq!(g.techs[r("assembling-machine-1").unlock.unwrap() as usize].name, "automation");

    // Pack bills agree with post_micro's hand-counted totals (RED_TOTAL, GREEN_TOTAL).
    let pack = |name: &str| -> i64 {
        let item = id(&g, name);
        g.techs.iter().flat_map(|t| t.packs.iter().filter(|p| p.0 == item).map(|p| p.1 * t.units)).sum()
    };
    assert_eq!(pack("automation-science-pack"), 530);
    assert_eq!(pack("logistic-science-pack"), 375);

    // Research order respects prerequisites and finishes red-only technologies before mixed ones.
    for (t, tech) in g.techs.iter().enumerate() {
        assert!(tech.prereqs.iter().all(|&p| (p as usize) < t), "{}", tech.name);
    }

    let am_item = id(&g, "assembling-machine-1");
    let cost = g.build_cost(am_item).unwrap();
    let raw = |item: &str| cost.raw.iter().find(|r| r.0 == id(&g, item)).map_or(0, |r| r.1);
    assert_eq!((raw("iron-plate"), raw("copper-plate")), (22, 5));
    assert!(cost.hand_ticks > 300 && cost.hand_ticks < 600, "{}", cost.hand_ticks);
    assert!(g.machine_recipes(am).any(|r| g.recipes[r as usize].name == "iron-gear-wheel"));
    assert!(g.machine_recipes(furnace).all(|r| g.recipes[r as usize].name == "steel-plate"));
}

#[test]
fn research_order_matches_the_sim_queue() {
    let Some((_, g)) = graph() else { return };
    // The pack-unlocking technology comes first among the red-only ones, so its pack makers can start early.
    let lab: Vec<&str> = g.techs.iter().filter(|t| t.units > 0).map(|t| t.name).collect();
    assert_eq!(lab, crate::goals::gotlap::RESEARCH);
}

#[test]
fn research_term_matches_lab_work() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    for labs in [1u16, 5] {
        let mut s = FlowState::new(&g, 0);
        s.demand.iter_mut().for_each(|d| *d = 0);
        s.labs = labs;
        // Packs on hand: only the labs limit research (the green-pack unlock gate hides behind steel-processing and
        // logistics).
        s.stock[id(&g, "automation-science-pack") as usize] = 1000;
        s.stock[id(&g, "logistic-science-pack") as usize] = 1000;
        for (t, tech) in g.techs.iter().enumerate() {
            if tech.units == 0 {
                s.tech_units[t] = 0.0;
            }
        }
        // post_micro's LAB_WORK: (units, ticks per unit) in research order.
        let work: i64 = [(10, 606), (75, 303), (50, 303), (20, 909), (100, 909), (200, 1818), (75, 1818)]
            .iter()
            .map(|&(n, dur): &(i64, i64)| (n * dur + labs as i64 - 1) / labs as i64)
            .sum();
        let e = h_flow(&g, &s, &p);
        assert!((e.research - work).abs() <= 7, "{labs} labs: {} vs {work}", e.research);
        assert_eq!(e.total, e.research.max(e.critical));
    }
}

#[test]
fn crafting_splits_dual_recipes_between_hand_and_machines() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let am = g.kind("assembling-machine-1").unwrap();
    let gear = rid(&g, "iron-gear-wheel");
    let s = crafting_state(&g, &[("iron-gear-wheel", 60)]);
    assert_eq!(h_flow(&g, &s, &p).crafting, 1800, "hand alone: 60 gears at 30 ticks");

    // One assembler on gears: hand 1/30 runs per tick plus 0.9 / 60.6.
    let mut with = s.clone();
    with.machines.push(FlowMachine { kind: am, recipe: Some(gear), free: s.tick });
    let expect = 60.0 / (1.0 / 30.0 + 0.9 / 60.6);
    let e = h_flow(&g, &with, &p);
    assert!((e.crafting as f64 - expect).abs() <= 2.0, "{} vs {expect}", e.crafting);
    assert!((e.critical as f64 - expect).abs() <= 2.0, "{} vs {expect}", e.critical);

    // An idle assembler helps after a re-recipe visit, less than a dedicated one.
    let mut idle = s.clone();
    idle.machines.push(FlowMachine { kind: am, recipe: None, free: s.tick });
    let idle_e = h_flow(&g, &idle, &p).crafting;
    assert!(idle_e < 1800 && idle_e > e.crafting, "{idle_e}");

    // Machine-only work with no machine and no slot can never finish.
    let engines = crafting_state(&g, &[("engine-unit", 1)]);
    assert!(h_flow(&g, &engines, &p).total >= INFEASIBLE);
    // A free slot counts as a machine built at once, and building it there and then still helps.
    let mut slot = engines.clone();
    slot.free_slots[am as usize] = 1;
    slot.free_slots[g.kind("stone-furnace").unwrap() as usize] = 1;
    let none = FlowParams { max_optional: 0, ..p };
    let before = h_flow(&g, &slot, &none);
    assert!(before.total < INFEASIBLE && before.crafting < INFEASIBLE, "{before:?}");
    let built = h_flow_after(&g, &slot, &none, Investment::Machine { kind: am, recipe: Some(rid(&g, "engine-unit")) }).unwrap();
    assert!(built.total < before.total, "{built:?} vs {before:?}");
}

#[test]
fn supply_counts_fuel_debt() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let iron = id(&g, "iron-plate");
    let mut s = crafting_state(&g, &[("iron-plate", 100)]);
    s.supply.push(FlowSupply { item: iron, stored: 0, sources: vec![(s.tick, i64::MAX / 4); 2], free_slots: 0 });
    assert_eq!(h_flow(&g, &s, &p).supply[0], 50 * 252);

    // A smelter that runs dry halfway pays the refuel overhead.
    let mut dry = s.clone();
    dry.supply[0].sources[1].1 = s.tick + 25 * 252;
    assert_eq!(h_flow(&g, &dry, &p).supply[0], 12_948, "25 + 24 plates from the refuelled smelter");

    // Stored plates count; free slots ramp in more smelters.
    let mut stored = s.clone();
    stored.supply[0].stored = 40;
    assert_eq!(h_flow(&g, &stored, &p).supply[0], 30 * 252);
    let mut slots = s.clone();
    slots.supply[0].free_slots = 4;
    assert!(h_flow(&g, &slots, &p).supply[0] < 50 * 252);
}

/// A saturated hand queue: 150 green packs (and their kits) to craft, plates on hand, nothing installed.
fn saturated(g: &FlowGraph<'_>) -> FlowState {
    let mut s = crafting_state(g, &[("logistic-science-pack", 150)]);
    s.free_slots[g.kind("assembling-machine-1").unwrap() as usize] = 4;
    s
}

#[test]
fn investing_lowers_h_flow_by_more_than_its_cost() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let am = g.kind("assembling-machine-1").unwrap();
    let cost = g.build_cost(id(&g, "assembling-machine-1")).unwrap().hand_ticks;
    let s = saturated(&g);
    let base = h_flow(&g, &s, &p);
    assert!(base.optional_machines[am as usize] > 0, "the estimate prices optional assemblers: {base:?}");

    // Building an assembler for the green science the hand can barely spare time for pays for itself at once, even
    // against the flexible assemblers the estimate would build on its own.
    let green = rid(&g, "logistic-science-pack");
    let after = h_flow_after(&g, &s, &p, Investment::Machine { kind: am, recipe: Some(green) }).unwrap();
    assert!(base.total - after.total > cost, "{} -> {} (cost {cost})", base.total, after.total);
    assert_eq!(best_recipe(&g, &s, &p, am, None), Some((green, after.total)));

    // Without optional builds the estimate is worse still, and any assembler that relieves the hand is worth more.
    let none = FlowParams { max_optional: 0, ..p };
    let before = h_flow(&g, &s, &none).total;
    assert!(before > base.total);
    for recipe in ["logistic-science-pack", "iron-gear-wheel", "inserter"] {
        let after = h_flow_after(&g, &s, &none, Investment::Machine { kind: am, recipe: Some(rid(&g, recipe)) }).unwrap();
        assert!(before - after.total > cost, "{recipe}: {before} -> {} (cost {cost})", after.total);
    }

    // Re-reciping an idle red-science assembler lowers the estimate too (and costs no items).
    let mut idle = s.clone();
    idle.free_slots[am as usize] = 0;
    idle.machines.push(FlowMachine { kind: am, recipe: Some(rid(&g, "automation-science-pack")), free: s.tick });
    let before = h_flow(&g, &idle, &p).total;
    let (r, after) = best_recipe(&g, &idle, &p, am, Some(0)).unwrap();
    assert!(after < before, "{before} -> {after} via {}", g.recipes[r as usize].name);
    assert!(h_flow_after(&g, &idle, &p, Investment::SetRecipe { machine: 0, recipe: rid(&g, "engine-unit") }).unwrap().total >= before);

    // Investments that are impossible are refused.
    let mut full = idle.clone();
    assert!(!full.apply(&g, Investment::Machine { kind: am, recipe: None }));
    assert!(!full.apply(&g, Investment::Lab));
}

/// A mid-run GOTLAP-like state: research partly done, a few machines and smelters, slots left to build.
fn mid_run(g: &FlowGraph<'_>) -> FlowState {
    let am = g.kind("assembling-machine-1").unwrap();
    let furnace = g.kind("stone-furnace").unwrap();
    let mut s = FlowState::new(g, 40_000);
    for (t, tech) in g.techs.iter().enumerate() {
        if tech.units == 0 || ["automation", "steel-processing", "logistics"].contains(&tech.name) {
            s.tech_units[t] = 0.0;
        }
        if tech.name == "logistic-science-pack" {
            s.tech_units[t] = 30.0;
        }
    }
    s.labs = 4;
    s.lab_slots = 2;
    s.hand_free = 41_200;
    for (item, n) in [("iron-plate", 60), ("copper-plate", 25), ("iron-gear-wheel", 12), ("automation-science-pack", 40), ("stone", 30)] {
        s.stock[id(g, item) as usize] = n;
    }
    s.machines = vec![
        FlowMachine { kind: am, recipe: Some(rid(g, "automation-science-pack")), free: 41_000 },
        FlowMachine { kind: am, recipe: Some(rid(g, "automation-science-pack")), free: 40_500 },
        FlowMachine { kind: am, recipe: None, free: 40_000 },
        FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: 40_000 },
        FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: 40_000 },
    ];
    s.free_slots[am as usize] = 3;
    s.supply = vec![
        FlowSupply { item: id(g, "iron-plate"), stored: 30, sources: vec![(0, 45_000), (0, 50_000), (0, 39_000), (0, 60_000)], free_slots: 3 },
        FlowSupply { item: id(g, "copper-plate"), stored: 10, sources: vec![(0, 47_000), (0, 52_000)], free_slots: 2 },
    ];
    s
}

/// Microseconds per [`h_flow`] of `s` (best of several batches, so a busy test machine does not fail a bound).
fn time_h_flow(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams) -> f64 {
    let e = h_flow(g, s, p);
    assert!(e.total > 0 && e.total < INFEASIBLE, "{e:?}");
    let mut us = f64::INFINITY;
    let mut sum = 0;
    for _ in 0..5 {
        let n = 400;
        let started = std::time::Instant::now();
        for i in 0..n {
            let mut st = s.clone();
            st.tick += i % 7;
            sum += h_flow(g, &st, p).total;
        }
        us = us.min(started.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    println!("h_flow: {us:.2} us/eval ({e:?}, {sum})");
    us
}

#[test]
fn h_flow_is_fast() {
    let Some((_, g)) = graph() else { return };
    let us = time_h_flow(&g, &mid_run(&g), &FlowParams::default());
    let limit = if cfg!(debug_assertions) { 2000.0 } else { 50.0 };
    assert!(us < limit, "{us:.2} us per h_flow");
}

#[test]
fn h_flow_without_optional_builds_is_cheap() {
    let Some((_, g)) = graph() else { return };
    let us = time_h_flow(&g, &mid_run(&g), &FlowParams { max_optional: 0, ..FlowParams::default() });
    let limit = if cfg!(debug_assertions) { 500.0 } else { 12.0 };
    assert!(us < limit, "{us:.2} us per h_flow");
}

#[test]
fn from_sim_snapshots_stock_research_and_smelters() {
    let Some((p, g)) = graph() else { return };
    let sites = Arc::new(crate::sites::extract_sites(&crate::sim::test_support::mini_map(), p));
    let cache = RouteCache::new(sites.clone(), None, p.character.running_speed);
    let mut sim = SimState::new(&cache, p, false, true);
    sim.tick = 500;
    sim.inv.add("iron-plate", 30);
    sim.inv.add("iron-gear-wheel", 4);
    sim.inv.add("wooden-chest", 2);
    sim.pending.push((900, "iron-gear-wheel", 3));
    sim.craft_end = 900;
    sim.iron_smelters.push(Smelter::new(sites.iron_slots[0].clone(), "iron-plate", 0, 2000));
    sim.set_tech_done("automation-science-pack", 100);
    let s = FlowState::from_sim(&g, &sim);
    assert_eq!(s.tick, 500);
    assert_eq!(s.hand_free, 900);
    assert_eq!(s.stock[id(&g, "iron-gear-wheel") as usize], 7);
    assert_eq!(s.stock[id(&g, "iron-plate") as usize], 30);
    assert_eq!(s.tech_units[g.tech("automation-science-pack").unwrap() as usize], 0.0);
    assert_eq!(s.tech_units[g.tech("railway").unwrap() as usize], 75.0);
    let iron = s.supply.iter().find(|x| x.item == id(&g, "iron-plate")).unwrap();
    assert_eq!(iron.sources, vec![(500, 2000)]);
    assert!(iron.stored > 0);
    // No labs and no lab slots: the goal's research can never finish.
    assert!(h_flow(&g, &s, &FlowParams::default()).research >= INFEASIBLE);
}



/// Research only (no goal items), technologies in `done` researched, `labs` labs, no packs in stock.
fn research_state(g: &FlowGraph<'_>, done: &[&str], labs: u16) -> FlowState {
    let mut s = FlowState::new(g, 30_000);
    s.demand.iter_mut().for_each(|d| *d = 0);
    for (t, tech) in g.techs.iter().enumerate() {
        if done.contains(&tech.name) {
            s.tech_units[t] = 0.0;
        }
    }
    s.labs = labs;
    s
}

fn machine(g: &FlowGraph<'_>, s: &FlowState, recipe: Option<&str>) -> FlowMachine {
    FlowMachine { kind: g.kind("assembling-machine-1").unwrap(), recipe: recipe.map(|r| rid(g, r)), free: s.tick }
}

#[test]
fn research_waits_for_pack_makers() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let base = research_state(&g, &["automation"], 10);
    let mut stocked = base.clone();
    stocked.stock[id(&g, "automation-science-pack") as usize] = 1000;
    stocked.stock[id(&g, "logistic-science-pack") as usize] = 1000;
    let lab_only = h_flow(&g, &stocked, &p).research;
    // With no pack maker the hand's pack share alone feeds the labs: slow, but finite.
    let mut last = h_flow(&g, &base, &p).research;
    assert!(last > 3 * lab_only && last < INFEASIBLE, "{last} vs lab-only {lab_only}");
    for n in 1..=3 {
        let mut s = base.clone();
        for _ in 0..n {
            s.machines.push(machine(&g, &s, Some("automation-science-pack")));
        }
        let research = h_flow(&g, &s, &p).research;
        println!("{n} red: {research} (lab-only {lab_only})");
        assert!(research < last && research > lab_only, "{n} red assemblers: {research} after {last}");
        last = research;
    }
}

#[test]
fn locked_packs_use_only_capacity_after_their_unlock() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let mut s = research_state(&g, &["automation"], 10);
    s.stock[id(&g, "automation-science-pack") as usize] = 1000;
    for _ in 0..4 {
        s.machines.push(machine(&g, &s, None));
    }
    let done = tech_done(&g, &s, &p);
    let tech = |name: &str| done[g.tech(name).unwrap() as usize];
    // Engine's 100 green packs can only start once logistic-science-pack unlocks them.
    let rate = 4.0 * p.machine_utilization * 0.5 / p.machine_slow + p.hand_pack_share;
    let green_ticks = 100.0 * g.recipes[rid(&g, "logistic-science-pack") as usize].hand_ticks / rate;
    let packs_done = tech("logistic-science-pack") + p.gate_margin + green_ticks as i64;
    assert!(tech("engine") >= packs_done, "{done:?}");
    // Its last unit starts once the last pack exists: one unit of lab time, not the whole technology's.
    let unit = g.techs[g.tech("engine").unwrap() as usize].unit_ticks;
    assert!(tech("engine") <= packs_done + unit as i64 + 10, "{done:?}");
}

/// The locomotive still to build, technologies in `done` researched, `labs` labs, a steel row, and `machines`
/// assemblers set to these recipes (None: idle), no free slots.
fn gotlap_state(g: &FlowGraph<'_>, done: &[&str], labs: u16, machines: &[Option<&str>]) -> FlowState {
    let mut s = FlowState::new(g, 40_000);
    for (t, tech) in g.techs.iter().enumerate() {
        if done.contains(&tech.name) {
            s.tech_units[t] = 0.0;
        }
    }
    s.labs = labs;
    for &r in machines {
        let m = machine(g, &s, r);
        s.machines.push(m);
    }
    let furnace = g.kind("stone-furnace").unwrap();
    for _ in 0..6 {
        s.machines.push(FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: s.tick });
    }
    s
}

fn best_name(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, machine: usize) -> &'static str {
    let am = g.kind("assembling-machine-1").unwrap();
    let (r, _) = best_recipe(g, s, p, am, Some(machine)).unwrap();
    let runs = remaining_runs(g, s);
    let names: Vec<(&str, i64, i64)> = g
        .machine_recipes(am)
        .filter(|&r| runs[r as usize] > 0.0)
        .filter_map(|r| {
            let e = h_flow_after(g, s, p, Investment::SetRecipe { machine, recipe: r })?;
            Some((g.recipes[r as usize].name, e.total, e.crafting))
        })
        .collect();
    println!("{names:?}");
    // The shared prototypes outlive the test.
    Box::leak(g.recipes[r as usize].name.to_string().into_boxed_str())
}

#[test]
fn best_recipe_feeds_starving_labs_with_red() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let s = gotlap_state(&g, &["automation"], 10, &[Some("iron-gear-wheel"), Some("iron-gear-wheel"), None]);
    assert_eq!(best_name(&g, &s, &p, 2), "automation-science-pack");
}

#[test]
fn best_recipe_takes_green_once_unlocked() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let red = Some("automation-science-pack");
    let mut s = gotlap_state(&g, &["automation", "logistic-science-pack", "steel-processing", "logistics"], 10, &[red, red, red, red, None]);
    s.stock[id(&g, "automation-science-pack") as usize] = 500;
    assert_eq!(best_name(&g, &s, &p, 4), "logistic-science-pack");
    // Before its unlock green is not an option.
    let mut locked = s.clone();
    locked.tech_units[g.tech("logistic-science-pack").unwrap() as usize] = 75.0;
    assert_ne!(best_name(&g, &locked, &p, 4), "logistic-science-pack");
}

#[test]
fn best_recipe_sets_engines_on_the_critical_path() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let all: Vec<&str> = g.techs.iter().map(|t| t.name).collect();
    let gear = Some("iron-gear-wheel");
    let mut s = gotlap_state(&g, &all, 10, &[gear, gear, None]);
    s.stock[id(&g, "steel-plate") as usize] = 51;
    s.demand[id(&g, "iron-gear-wheel") as usize] = 600;
    assert_eq!(best_name(&g, &s, &p, 2), "engine-unit");
    // With every assembler busy on gears the engines still finish (after one is released), and switching one to
    // engines helps at once.
    s.machines.pop();
    let busy = h_flow(&g, &s, &p);
    assert!(busy.total < INFEASIBLE && busy.critical < INFEASIBLE, "{busy:?}");
    let switched = h_flow_after(&g, &s, &p, Investment::SetRecipe { machine: 0, recipe: rid(&g, "engine-unit") }).unwrap();
    println!("busy {busy:?}\nswitched {switched:?}");
    assert!(switched.critical < busy.critical, "{switched:?} vs {busy:?}");
}

#[test]
fn best_recipe_pivots_to_intermediates_when_labs_saturate() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let (red, green) = (Some("automation-science-pack"), Some("logistic-science-pack"));
    // Two labs set the pace and five machines per pack keep up with them: more packs are wasted until the last
    // technology consuming them starts, while an intermediate relieves the hand.
    let mut machines = vec![red; 5];
    machines.extend([green; 5]);
    machines.push(None);
    let s = gotlap_state(&g, &["automation", "logistic-science-pack", "steel-processing", "logistics"], 2, &machines);
    let best = best_name(&g, &s, &p, 10);
    assert!(["iron-gear-wheel", "copper-cable", "electronic-circuit", "inserter", "transport-belt", "pipe"].contains(&best), "{best}");
}

#[test]
fn busy_machines_join_after_their_own_work() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let mut s = crafting_state(&g, &[("iron-gear-wheel", 1), ("electronic-circuit", 300)]);
    s.machines.push(machine(&g, &s, Some("iron-gear-wheel")));
    let busy = h_flow(&g, &s, &p);
    s.machines[0].recipe = None;
    let idle = h_flow(&g, &s, &p);
    println!("busy {busy:?}\nidle {idle:?}");
    assert!((busy.total - idle.total).abs() <= 100, "{busy:?} vs {idle:?}");
}



#[test]
fn secant_search_finds_the_first_nonnegative_tick() {
    // Non-decreasing piecewise-linear slacks (sums of ramps, some flat stretches, a hard floor) against a plain scan.
    let mut seed = 12345u64;
    let mut rand = move |n: i64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as i64).rem_euclid(n)
    };
    for case in 0..300 {
        let ramps: Vec<(i64, f64)> = (0..1 + rand(6)).map(|_| (rand(50_000), (1 + rand(100)) as f64 / 37.0)).collect();
        let need = rand(80_000) as f64 + 0.5;
        let cap = rand(3) == 0;
        let f = |t: i64| {
            let made: f64 = ramps.iter().map(|&(s, r)| (t - s).max(0) as f64 * r).sum();
            let made = if cap { made.min(need * 1.5) } else { made };
            made - need
        };
        let lo = rand(20_000);
        let hi = lo + 400_000;
        let expect = first_ok(lo, hi, |t| f(t) >= 0.0);
        assert_eq!(first_nonneg(lo, hi, f), expect, "case {case}: {ramps:?} need {need}");
    }
}
