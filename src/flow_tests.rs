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
    // Technologies that unlock production (assemblers, then the green pack) come first among the red-only ones, so
    // their makers can start early.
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
    with.machines.push(FlowMachine { kind: am, recipe: Some(gear), free: s.tick, loaded: 0 });
    let expect = 60.0 / (1.0 / 30.0 + 0.9 / 60.6);
    let e = h_flow(&g, &with, &p);
    assert!((e.crafting as f64 - expect).abs() <= 2.0, "{} vs {expect}", e.crafting);
    assert!((e.critical as f64 - expect).abs() <= 2.0, "{} vs {expect}", e.critical);

    // An idle assembler helps after a re-recipe visit, less than a dedicated one.
    let mut idle = s.clone();
    idle.machines.push(FlowMachine { kind: am, recipe: None, free: s.tick, loaded: 0 });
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
    idle.machines.push(FlowMachine { kind: am, recipe: Some(rid(&g, "automation-science-pack")), free: s.tick, loaded: 0 });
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
        FlowMachine { kind: am, recipe: Some(rid(g, "automation-science-pack")), free: 41_000, loaded: 0 },
        FlowMachine { kind: am, recipe: Some(rid(g, "automation-science-pack")), free: 40_500, loaded: 0 },
        FlowMachine { kind: am, recipe: None, free: 40_000, loaded: 0 },
        FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: 40_000, loaded: 0 },
        FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: 40_000, loaded: 0 },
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

/// The Split-2 handoff: two labs, empty lab and assembler pads, a steel row to build, the opening smelters and free
/// smelter slots. Optional builds help here, so the estimate's descent runs longest.
fn handoff(g: &FlowGraph<'_>) -> FlowState {
    let mut s = FlowState::new(g, 12_000);
    for (t, tech) in g.techs.iter().enumerate() {
        if tech.units == 0 {
            s.tech_units[t] = 0.0;
        }
    }
    s.labs = 2;
    s.lab_slots = 8;
    s.hand_free = 12_300;
    s.free_slots[g.kind("assembling-machine-1").unwrap() as usize] = 10;
    s.free_slots[g.kind("stone-furnace").unwrap() as usize] = 6;
    for (item, n) in [("iron-plate", 100), ("copper-plate", 50), ("automation-science-pack", 10), ("stone", 50)] {
        s.stock[id(g, item) as usize] = n;
    }
    s.supply = vec![
        FlowSupply { item: id(g, "iron-plate"), stored: 10, sources: vec![(0, 20_000); 4], free_slots: 10 },
        FlowSupply { item: id(g, "copper-plate"), stored: 5, sources: vec![(0, 20_000); 2], free_slots: 3 },
    ];
    s
}

#[test]
fn h_flow_is_fast_at_the_handoff() {
    let Some((_, g)) = graph() else { return };
    let us = time_h_flow(&g, &handoff(&g), &FlowParams::default());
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
    FlowMachine { kind: g.kind("assembling-machine-1").unwrap(), recipe: recipe.map(|r| rid(g, r)), free: s.tick, loaded: 0 }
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
        s.machines.push(FlowMachine { kind: furnace, recipe: Some(rid(g, "steel-plate")), free: s.tick, loaded: 0 });
    }
    s
}

fn best_name<'p>(g: &FlowGraph<'p>, s: &FlowState, p: &FlowParams, machine: usize) -> &'p str {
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
    g.recipes[r as usize].name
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

    // In a group, a machine still busy with its own load joins once that ends, even when the others finish the
    // group's last run sooner: finishing that run never raises the estimate.
    let none = FlowParams { max_optional: 0, ..p };
    let mut two = crafting_state(&g, &[("iron-gear-wheel", 1), ("electronic-circuit", 300)]);
    two.machines.push(machine(&g, &two, Some("iron-gear-wheel")));
    let mut deep = machine(&g, &two, Some("iron-gear-wheel"));
    deep.free += 20_000;
    two.machines.push(deep);
    let one_left = h_flow(&g, &two, &none);
    two.stock[id(&g, "iron-gear-wheel") as usize] += 1;
    let none_left = h_flow(&g, &two, &none);
    assert!(none_left.total <= one_left.total && one_left.total - none_left.total <= 100, "{one_left:?} vs {none_left:?}");
}

/// Packs each remaining technology consumes in total.
fn packs_left(g: &FlowGraph<'_>, s: &FlowState, pack: &str) -> i64 {
    let item = id(g, pack);
    g.techs.iter().enumerate().flat_map(|(t, tech)| tech.packs.iter().filter(move |q| q.0 == item).map(move |q| (s.tech_units[t] * q.1 as f64).ceil() as i64)).sum()
}

#[test]
fn pack_machines_are_held_less_as_their_runs_run_out() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams { max_optional: 0, ..FlowParams::default() };
    let am = g.kind("assembling-machine-1").unwrap();
    let run = (g.machine_ticks(rid(&g, "automation-science-pack"), am, &p) / p.machine_utilization).ceil() as i64;
    let (red, green, gear) = (Some("automation-science-pack"), Some("logistic-science-pack"), Some("iron-gear-wheel"));
    let all_but = |late: &[&str]| -> Vec<&str> { g.techs.iter().map(|t| t.name).filter(|n| !late.contains(n)).collect() };
    let mut late = gotlap_state(&g, &all_but(&["logistics-2", "railway"]), 10, &[red, green, green, gear, None]);
    late.stock[id(&g, "logistic-science-pack") as usize] = packs_left(&g, &late, "logistic-science-pack") / 2;
    let mut early = gotlap_state(&g, &["automation", "logistic-science-pack"], 10, &[red, red]);
    early.stock[id(&g, "logistic-science-pack") as usize] = 0;
    // One red machine is still busy with its own load long after the other could make the last run.
    let mut loaded = research_state(&g, &["automation", "logistic-science-pack", "steel-processing", "logistics"], 10);
    for free in [loaded.tick, loaded.tick + 20_000] {
        let m = FlowMachine { free, ..machine(&g, &loaded, red) };
        loaded.machines.push(m);
    }
    for s in [late, early, loaded] {
        // One red run left, then none: the machines' hold fades out instead of dropping at once.
        let total = packs_left(&g, &s, "automation-science-pack");
        let mut one = s.clone();
        one.stock[id(&g, "automation-science-pack") as usize] = total - 1;
        let mut zero = s.clone();
        zero.stock[id(&g, "automation-science-pack") as usize] = total;
        let (a, b) = (h_flow(&g, &one, &p), h_flow(&g, &zero, &p));
        println!("one red run left {a:?}\nnone left {b:?}");
        for (x, y) in [(a.total, b.total), (a.crafting, b.crafting), (a.research, b.research)] {
            assert!(x >= y && x - y <= run, "{x} vs {y} (one run: {run})");
        }
    }
}

#[test]
fn pack_machines_wait_for_the_labs() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams { max_optional: 0, ..FlowParams::default() };
    // Two labs set the pace: three red machines could make the last 375 red packs long before the labs use them,
    // but they stay on red (their surplus is wasted) until the last technology consuming red starts.
    let mut s = research_state(&g, &["automation", "logistic-science-pack", "steel-processing", "logistics"], 2);
    s.stock[id(&g, "logistic-science-pack") as usize] = 1000;
    s.demand[id(&g, "iron-gear-wheel") as usize] = 6000;
    for _ in 0..3 {
        let m = machine(&g, &s, Some("automation-science-pack"));
        s.machines.push(m);
    }
    let gears = 6000.0 * g.recipes[rid(&g, "iron-gear-wheel") as usize].hand_ticks;
    let held = h_flow(&g, &s, &p);
    assert!(held.crafting as f64 >= gears, "the hand makes every gear: {held:?}");
    // With the red made, they turn to gears.
    let mut done = s.clone();
    done.stock[id(&g, "automation-science-pack") as usize] = 1000;
    let free = h_flow(&g, &done, &p);
    assert!((free.crafting as f64) < 0.5 * gears, "{free:?}");
}

#[test]
fn the_hand_gives_packs_only_its_share() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let mut s = crafting_state(&g, &[("logistic-science-pack", 10)]);
    s.stock[id(&g, "inserter") as usize] = 10;
    s.stock[id(&g, "transport-belt") as usize] = 10;
    let green = g.recipes[rid(&g, "logistic-science-pack") as usize].hand_ticks;
    assert_eq!(h_flow(&g, &s, &p).crafting, (10.0 * green / p.hand_pack_share).round() as i64);
}

#[test]
fn machines_cover_packs_before_other_work() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let mut s = crafting_state(&g, &[("logistic-science-pack", 20), ("iron-gear-wheel", 400)]);
    s.stock[id(&g, "inserter") as usize] = 20;
    s.stock[id(&g, "transport-belt") as usize] = 20;
    s.machines.push(machine(&g, &s, None));
    // The idle machine (after a re-recipe visit) makes green packs, the hand the gears and the packs it has left.
    let packs = 20.0 * g.recipes[rid(&g, "logistic-science-pack") as usize].hand_ticks;
    let gears = 400.0 * g.recipes[rid(&g, "iron-gear-wheel") as usize].hand_ticks;
    let m = p.machine_utilization * 0.5 / p.machine_slow;
    let k = m / p.hand_pack_share;
    let expect = (gears + packs / p.hand_pack_share + k * p.recipe_setup as f64) / (1.0 + k);
    let e = h_flow(&g, &s, &FlowParams { max_optional: 0, ..p });
    assert!((e.crafting as f64 - expect).abs() <= 2.0, "{} vs {expect}", e.crafting);
}

#[test]
fn optional_labs_match_built_ones() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let mut s = research_state(&g, &["automation"], 2);
    s.stock[id(&g, "automation-science-pack") as usize] = 1000;
    s.stock[id(&g, "logistic-science-pack") as usize] = 1000;
    s.lab_slots = 4;
    let none = FlowParams { max_optional: 0, ..p };
    let e = h_flow(&g, &s, &p);
    assert!(e.optional_labs > 0 && e.research < h_flow(&g, &s, &none).research, "{e:?}");
    // The estimate's own labs come online after their crafts and a build visit.
    let mut built = s.clone();
    for _ in 0..e.optional_labs {
        assert!(built.apply(&g, Investment::Lab));
    }
    let lab_ticks = g.build_cost(id(&g, "lab")).unwrap().hand_ticks;
    let delay = lab_ticks * e.optional_labs as i64 + p.build_setup;
    let real = h_flow(&g, &built, &none).research;
    assert!(e.research >= real && e.research <= real + delay, "{} vs built {real} (delay {delay})", e.research);
}

#[test]
fn unlocks_release_busy_machines() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    // Research: assemblers deep in gear work still make green packs once green unlocks (the planner re-recipes them
    // there), long before their gears are done.
    let mut s = research_state(&g, &["automation"], 10);
    s.stock[id(&g, "automation-science-pack") as usize] = 1000;
    s.demand[id(&g, "iron-gear-wheel") as usize] = 5000;
    let mut idle = s.clone();
    for _ in 0..4 {
        let m = machine(&g, &s, Some("iron-gear-wheel"));
        s.machines.push(m);
        idle.machines.push(FlowMachine { recipe: None, ..m });
    }
    let engine = g.tech("engine").unwrap() as usize;
    let (busy_done, idle_done) = (tech_done(&g, &s, &p)[engine], tech_done(&g, &idle, &p)[engine]);
    let rate = 4.0 * p.machine_utilization / g.machine_ticks(rid(&g, "iron-gear-wheel"), s.machines[0].kind, &p);
    let gears_done = s.tick + (5000.0 / rate) as i64;
    assert!(busy_done >= idle_done && busy_done <= idle_done + p.recipe_setup, "{busy_done} vs idle {idle_done}");
    assert!(busy_done < gears_done, "{busy_done} vs gears {gears_done}");

    // The estimate: engines start on one of them once engine unlocks.
    let am = g.kind("assembling-machine-1").unwrap() as usize;
    let gear = Some("iron-gear-wheel");
    let mut s = gotlap_state(&g, &["automation", "logistic-science-pack", "steel-processing", "logistics"], 10, &[gear; 4]);
    s.stock[id(&g, "automation-science-pack") as usize] = 1000;
    s.stock[id(&g, "logistic-science-pack") as usize] = 1000;
    s.demand[id(&g, "iron-gear-wheel") as usize] = 5000;
    let mut idle = s.clone();
    idle.machines.iter_mut().filter(|m| m.kind as usize == am).for_each(|m| m.recipe = None);
    let (busy, idle) = (h_flow(&g, &s, &p), h_flow(&g, &idle, &p));
    println!("busy {busy:?}\nidle {idle:?}");
    assert!(busy.machine_only[am] <= idle.machine_only[am] + p.recipe_setup, "{busy:?} vs {idle:?}");
}

#[test]
fn loaded_packs_count_as_they_come_out() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let late: Vec<&str> = g.techs.iter().map(|t| t.name).filter(|&n| n != "steel-processing").collect();
    let mut s = research_state(&g, &late, 10);
    s.hand_free = s.tick + 200_000;
    // steel-processing's 50 red packs are all loaded into one machine, and come out over its work.
    s.stock[id(&g, "automation-science-pack") as usize] = 50;
    let mut m = machine(&g, &s, Some("automation-science-pack"));
    m.free = s.tick + 33_650;
    m.loaded = 50;
    s.machines.push(m);
    let unit = g.techs[g.tech("steel-processing").unwrap() as usize].unit_ticks.ceil() as i64;
    let e = h_flow(&g, &s, &p);
    assert!((e.research - (33_650 + unit)).abs() <= 5, "{e:?}");
    // Already made, they only wait for the labs.
    s.machines[0].loaded = 0;
    let made = h_flow(&g, &s, &p);
    assert!(made.research < 2_000, "{made:?}");
}

#[test]
fn machine_only_recipes_take_their_host_off_packs() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let am = g.kind("assembling-machine-1").unwrap();
    let all_but = |late: &[&str]| -> Vec<&str> { g.techs.iter().map(|t| t.name).filter(|n| !late.contains(n)).collect() };
    let (red, green, gear) = (Some("automation-science-pack"), Some("logistic-science-pack"), Some("iron-gear-wheel"));
    let busy = |machines: &[Option<&str>]| {
        let mut s = gotlap_state(&g, &all_but(&["logistics-2", "railway"]), 10, machines);
        for m in s.machines.iter_mut().filter(|m| m.kind == am) {
            m.free = s.tick + 2000;
        }
        s
    };
    // The engines run on the first machine the gears release, which then makes no packs (against the same work
    // with the engines made, but not their ingredients).
    let s = busy(&[red, red, red, green, green, green, gear, gear]);
    let mut stocked = s.clone();
    let engines = 20;
    stocked.stock[id(&g, "engine-unit") as usize] = engines;
    for &(item, n) in &g.recipes[rid(&g, "engine-unit") as usize].ingredients {
        stocked.demand[item as usize] += (n * engines as f64) as i64;
    }
    assert_eq!(remaining_runs(&g, &stocked)[rid(&g, "iron-gear-wheel") as usize], remaining_runs(&g, &s)[rid(&g, "iron-gear-wheel") as usize]);
    let (with, without) = (h_flow(&g, &s, &p), h_flow(&g, &stocked, &p));
    assert!(with.research > without.research, "{with:?} vs {without:?}");
    // With every assembler on packs, the engines are the critical path, and a pack machine goes to them.
    let s = busy(&[red, red, red, red, green, green, green, green]);
    assert_eq!(best_name(&g, &s, &p, 0), "engine-unit");
}

#[test]
fn free_supply_slots_are_paid_for() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams { max_optional: 0, ..FlowParams::default() };
    let iron = id(&g, "iron-plate");
    let smelter = Investment::Smelter { item: iron, drill: g.item("burner-mining-drill"), furnace: g.item("stone-furnace") };
    let mut s = crafting_state(&g, &[("iron-gear-wheel", 2000)]);
    s.supply.push(FlowSupply { item: iron, stored: 2000, sources: vec![(s.tick, i64::MAX / 4); 4], free_slots: 10 });
    // The plates need the slots built: building one now is never a loss (its crafts replace the estimate's own).
    let before = h_flow(&g, &s, &p);
    let after = h_flow_after(&g, &s, &p, smelter).unwrap();
    assert!(after.total <= before.total && after.supply[0] <= before.supply[0], "{after:?} vs {before:?}");
    // Nor while the hand makes the science packs: the estimate's own smelters keep it from them as long.
    let mut packs = research_state(&g, &["automation"], 10);
    packs.supply.push(FlowSupply { item: iron, stored: 0, sources: vec![(packs.tick, i64::MAX / 4); 2], free_slots: 6 });
    let before = h_flow(&g, &packs, &p);
    let after = h_flow_after(&g, &packs, &p, smelter).unwrap();
    assert!(after.research <= before.research && after.total <= before.total, "{after:?} vs {before:?}");
    // Plates on hand: the slots stay empty, and a smelter only costs its crafts.
    s.supply[0].stored = 4000;
    let before = h_flow(&g, &s, &p);
    let after = h_flow_after(&g, &s, &p, smelter).unwrap();
    assert!(after.crafting > before.crafting, "{after:?} vs {before:?}");
}

#[test]
fn free_supply_slots_charge_raw_materials_with_optional_builds() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams { max_optional: 16, ..FlowParams::default() };
    let iron = id(&g, "iron-plate");
    let smelter = Investment::Smelter { item: iron, drill: g.item("burner-mining-drill"), furnace: g.item("stone-furnace") };
    let mut s = crafting_state(&g, &[("iron-gear-wheel", 2000)]);
    s.supply.push(FlowSupply { item: iron, stored: 0, sources: vec![(s.tick, i64::MAX / 4); 6], free_slots: 8 });
    let before = h_flow(&g, &s, &p);
    let after = h_flow_after(&g, &s, &p, smelter).unwrap();
    // Auto-built smelters in `before` pay their iron-plate build cost too, so building a real smelter lowers supply.
    assert!(after.supply[0] < before.supply[0], "{after:?} vs {before:?}");
}

#[test]
fn pin_machine_keeps_short_recipe_from_outscoring_science_packs() {
    let Some((_, g)) = graph() else { return };
    let am = g.kind("assembling-machine-1").unwrap();
    let mut s = FlowState::new(&g, 35_000);
    s.labs = 12;
    s.machines.push(FlowMachine { kind: am, recipe: None, free: 35_000, loaded: 0 });
    let pipe = g.recipe("pipe").unwrap();
    let red = g.recipe("automation-science-pack").unwrap();
    let p = FlowParams { max_optional: 0, pin_machine: Some(0), ..FlowParams::default() };
    let e_pipe = h_flow_after(&g, &s, &p, Investment::SetRecipe { machine: 0, recipe: pipe }).unwrap();
    let e_red = h_flow_after(&g, &s, &p, Investment::SetRecipe { machine: 0, recipe: red }).unwrap();
    assert!(e_red.research < e_pipe.research, "pinned pipe should not release into science pool: red={e_red:?} pipe={e_pipe:?}");
}

#[test]
fn h_flow_coordinate_descent_couples_optional_machines_and_labs() {
    let Some((_, g)) = graph() else { return };
    let am = g.kind("assembling-machine-1").unwrap();
    let furnace = g.kind("stone-furnace").unwrap();
    let mut s = FlowState::new(&g, 35_000);
    s.labs = 2;
    s.lab_slots = 10;
    s.free_slots[am as usize] = 12;
    s.free_slots[furnace as usize] = 6;
    let coupled = h_flow(&g, &s, &FlowParams { max_optional: 16, ..FlowParams::default() });
    assert!(
        coupled.optional_machines[am as usize] >= 4
            && coupled.optional_machines[furnace as usize] >= 2
            && coupled.optional_labs >= 4,
        "descent should couple assemblers, steel furnaces, and labs: {coupled:?}"
    );
}

#[test]
fn from_sim_floors_partial_lab_packs() {
    let Some((p, g)) = graph() else { return };
    let sites = Arc::new(crate::sites::extract_sites(&crate::sim::test_support::mini_map(), p));
    let cache = RouteCache::new(sites, None, p.character.running_speed);
    let mut sim = SimState::new(&cache, p, false, true);
    let model = crate::sim::ResearchModel {
        techs: Arc::from([crate::sim::LabTech { name: "automation", count: 10, rate: 10, green: false }]),
        labs: vec![crate::types::Point::new(0.0, 0.0); 4],
        stock: vec![[crate::sim::LAB_DUR / 10, 0]; 4],
        done: vec![None],
        ..Default::default()
    };
    sim.factory.get_or_insert_with(Box::default).research = Some(model);
    let red = id(&g, "automation-science-pack") as usize;
    let s = FlowState::from_sim(&g, &sim);
    assert_eq!(s.stock[red], 0, "4 labs at 10% durability each should credit 0 whole packs, got {}", s.stock[red]);
    sim.factory.as_mut().unwrap().research.as_mut().unwrap().stock = vec![[crate::sim::LAB_DUR * 6 / 10, 0]; 4];
    let s2 = FlowState::from_sim(&g, &sim);
    assert_eq!(s2.stock[red], 2, "4 labs at 60% durability each (2.4 total) should credit 2 whole packs, got {}", s2.stock[red]);
}

/// Smallest `t` in `[lo, hi]` with monotone `ok(t)`, or None: a galloping bisection, as a reference.
fn first_ok(lo: i64, hi: i64, mut ok: impl FnMut(i64) -> bool) -> Option<i64> {
    if ok(lo) {
        return Some(lo);
    }
    let (mut a, mut step) = (lo, 512);
    let mut b = loop {
        let probe = (lo + step).min(hi);
        if ok(probe) {
            break probe;
        }
        if probe == hi {
            return None;
        }
        a = probe;
        step *= 2;
    };
    while b - a > 1 {
        let mid = a + (b - a) / 2;
        if ok(mid) { b = mid } else { a = mid }
    }
    Some(b)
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
        // Some slacks are staircases (whole plates of each source), like supply's.
        let stairs = rand(3) == 0;
        let f = |t: i64| {
            let made: f64 = ramps.iter().map(|&(s, r)| (t - s).max(0) as f64 * r).map(|m| if stairs { m.floor() } else { m }).sum();
            let made = if cap { made.min(need * 1.5) } else { made };
            made - need
        };
        let lo = rand(20_000);
        let hi = lo + 400_000;
        let expect = first_ok(lo, hi, |t| f(t) >= 0.0);
        assert_eq!(first_nonneg(lo, hi, f), expect, "case {case}: {ramps:?} need {need}");
        // From any guess (a near one, as from a similar slack, or a poor one).
        let hint = match (rand(3), expect) {
            (0, Some(x)) => x + rand(2000) - 1000,
            _ => lo + rand(400_000),
        };
        assert_eq!(first_nonneg_near(lo, hi, hint, f), expect, "case {case} from {hint}: {ramps:?} need {need}");
    }
}

