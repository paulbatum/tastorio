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

#[test]
fn h_flow_is_fast() {
    let Some((_, g)) = graph() else { return };
    let p = FlowParams::default();
    let s = mid_run(&g);
    let e = h_flow(&g, &s, &p);
    assert!(e.total > 0 && e.total < INFEASIBLE, "{e:?}");
    // Best of several batches, so a busy test machine does not fail the bound.
    let mut us = f64::INFINITY;
    let mut sum = 0;
    for _ in 0..5 {
        let n = 400;
        let started = std::time::Instant::now();
        for i in 0..n {
            let mut st = s.clone();
            st.tick += i % 7;
            sum += h_flow(&g, &st, &p).total;
        }
        us = us.min(started.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    println!("h_flow: {us:.2} us/eval ({e:?}, {sum})");
    let limit = if cfg!(debug_assertions) { 2000.0 } else { 50.0 };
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


