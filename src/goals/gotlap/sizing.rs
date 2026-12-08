//! Flow-derived factory sizing (`docs/generic-factory-planner.md`, Section 5): GOTLAP's macro candidates.
//!
//! [`candidates`] evaluates the [`crate::flow`] model of the post-power factory for every capacity mix the seed's
//! [`Sites`] and the steam engine allow (labs, red / green / engine assembler quotas, a free assembler pool for
//! intermediates, iron and copper smelters), each machine installed at the handoff and charged its build cost, then
//! keeps its optimum and its best trade-offs along every capacity axis. Coal loops follow from the burners' fuel draw.
use super::{
    BuildOrder, GotlapConfig,
    micro::{OPENING_COPPER, OPENING_IRON},
    post_micro::FLOW_GOAL,
};
use crate::{
    blocks::find_coal_loops,
    flow::{FlowGraph, FlowMachine, FlowParams, FlowState, Investment, h_flow, tech_done},
    sim::LOAD_LIMIT,
    sites::footprint,
    types::*,
};
use rustc_hash::FxHashSet;

/// Tick the modelled post-power factory starts from (a typical Split-1 handoff).
const HANDOFF_TICK: i64 = 28_000;
/// Labs Split 1 places and furnaces in the steel row.
const STARTING_LABS: usize = 2;
const STEEL_FURNACES: usize = 6;
/// Steam power of the one boiler chain, and the electric draw of a lab and of an assembling machine 1 (with drain).
const POWER_KW: f64 = 1800.0;
const LAB_KW: f64 = 60.0;
const ASSEMBLER_KW: f64 = 77.5;
/// Fuel draw of a burner mining drill and a stone furnace, and the energy of one coal.
const DRILL_KW: f64 = 150.0;
const FURNACE_KW: f64 = 90.0;
const COAL_KJ: f64 = 4000.0;
/// Average fraction of the installed electric load the boiler burns coal for (machines idle between service visits).
const LOAD_DUTY: f64 = 0.75;
/// Coal per second one drill of a burner coal loop nets after fuelling itself.
const LOOP_DRILL_COAL: f64 = 0.25 - DRILL_KW / COAL_KJ;
const LOOP_DRILLS: usize = 4;
const MAX_LOOPS: usize = 3;
/// Capacity grid: labs, red and green science assemblers, free-pool assemblers, iron and copper smelters.
const LABS: [usize; 4] = [8, 10, 12, 14];
const SCIENCE: [usize; 4] = [3, 4, 5, 6];
const POOL: [usize; 4] = [0, 1, 2, 3];
const IRON: [usize; 3] = [12, 14, 16];
const COPPER: [usize; 3] = [4, 5, 6];
/// Most configurations searched per seed (each mix with the labs-first build order; the best also assemblers-first).
const MAX_CANDIDATES: usize = 10;

/// One capacity mix and its flow estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Mix {
    labs: usize,
    red: usize,
    green: usize,
    pool: usize,
    iron: usize,
    copper: usize,
    est: i64,
    cost: i64,
}

/// The model's post-power factory before any expansion: opening smelters, the starting labs and the goal's research.
fn handoff(g: &FlowGraph<'_>, iron: usize, copper: usize) -> FlowState {
    let mut s = FlowState::new(g, HANDOFF_TICK);
    s.labs = STARTING_LABS as u16;
    for (plate, n) in [("iron-plate", iron), ("copper-plate", copper)] {
        if let Some(item) = g.item(plate) {
            s.set_supply_slots(item, 0);
            let sup = s.supply.iter_mut().find(|e| e.item == item).unwrap();
            sup.sources = vec![(HANDOFF_TICK, i64::MAX / 4); n];
        }
    }
    s
}

/// `s` with `mix` installed: every machine built at the handoff in turn (paying its items and hand-crafting), and each
/// science or engine assembler starting once its recipe unlocks.
fn install(g: &FlowGraph<'_>, s: &FlowState, mix: &Mix, opening: (usize, usize), p: &FlowParams) -> Option<FlowState> {
    let mut s = s.clone();
    let am = g.kind("assembling-machine-1")?;
    let furnace = g.kind("stone-furnace")?;
    let (drill, stone_furnace) = (g.item("burner-mining-drill"), g.item("stone-furnace"));
    for (plate, n) in [("iron-plate", mix.iron - opening.0), ("copper-plate", mix.copper - opening.1)] {
        let item = g.item(plate)?;
        s.set_supply_slots(item, n as u16);
        for _ in 0..n {
            s.apply(g, Investment::Smelter { item, drill, furnace: stone_furnace });
        }
    }
    s.lab_slots = (mix.labs - STARTING_LABS) as u16;
    for _ in STARTING_LABS..mix.labs {
        s.apply(g, Investment::Lab);
    }
    let quotas = [("automation-science-pack", mix.red), ("logistic-science-pack", mix.green), ("engine-unit", 1)];
    let assemblers = mix.red + mix.green + 1 + mix.pool;
    s.free_slots[am as usize] = assemblers as u16;
    s.free_slots[furnace as usize] = STEEL_FURNACES as u16;
    let place = |s: &mut FlowState, kind, recipe: Option<(u16, i64)>| {
        s.apply(g, Investment::Machine { kind, recipe: None });
        let m: &mut FlowMachine = s.machines.last_mut().unwrap();
        if let Some((r, at)) = recipe {
            m.recipe = Some(r);
            m.free = m.free.max(at);
        }
    };
    // Machines are placed in quota order, so each recipe's unlock sees the pack makers placed before it.
    for (recipe, n) in quotas {
        let r = g.recipe(recipe)?;
        let at = g.recipes[r as usize].unlock.map_or(HANDOFF_TICK, |t| unlock_tick(g, &s, p, t));
        for _ in 0..n {
            place(&mut s, am, Some((r, at)));
        }
    }
    for _ in 0..mix.pool {
        place(&mut s, am, None);
    }
    let steel = g.recipe("steel-plate")?;
    let at = g.recipes[steel as usize].unlock.map_or(HANDOFF_TICK, |t| unlock_tick(g, &s, p, t));
    for _ in 0..STEEL_FURNACES {
        place(&mut s, furnace, Some((steel, at)));
    }
    Some(s)
}

/// When technology `tech` and its predecessors complete: on the labs, and no earlier than the machines set to each
/// science pack can make the packs they consume (plus the lab time of `tech` itself), plus the gate margin.
fn unlock_tick(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, tech: u16) -> i64 {
    let labs_done = tech_done(g, s, p)[tech as usize];
    let mut need = vec![0i64; g.items.len()];
    for (t, tc) in g.techs.iter().enumerate().take(tech as usize + 1) {
        for &(pack, n) in &tc.packs {
            need[pack as usize] += (s.tech_units[t] * n as f64).ceil() as i64;
        }
    }
    let mut packs_done = s.tick;
    for (item, &n) in need.iter().enumerate() {
        let n = n - s.stock[item];
        let Some(r) = g.recipe_for(item as u16).filter(|_| n > 0) else { continue };
        let makers: Vec<&FlowMachine> = s.machines.iter().filter(|m| m.recipe == Some(r)).collect();
        if makers.is_empty() {
            continue;
        }
        let per = g.machine_ticks(r, makers[0].kind, p) / p.machine_utilization;
        let starts: i64 = makers.iter().map(|m| m.free).sum();
        packs_done = packs_done.max(((n as f64 * per + starts as f64) / makers.len() as f64).ceil() as i64);
    }
    let own = g.techs[tech as usize].units as f64 * g.techs[tech as usize].unit_ticks / s.labs.max(1) as f64;
    labs_done.max(packs_done + own.ceil() as i64) + p.gate_margin
}

/// Coal loops the burners of `iron + copper` smelters, the steel row and the boiler under `load_kw` installed load need.
fn loops_needed(iron: usize, copper: usize, load_kw: f64) -> usize {
    let burner_kw = (iron + copper) as f64 * (DRILL_KW + FURNACE_KW) + STEEL_FURNACES as f64 * FURNACE_KW + LOAD_DUTY * load_kw;
    let coal = burner_kw / COAL_KJ;
    ((coal / (LOOP_DRILLS as f64 * LOOP_DRILL_COAL)).ceil() as usize).clamp(1, MAX_LOOPS)
}

/// Capacity mixes the seed and the steam engine allow, with their flow estimates.
fn mixes(g: &FlowGraph<'_>, iron_slots: usize, copper_slots: usize) -> Vec<Mix> {
    let p = FlowParams { max_optional: 0, ..FlowParams::default() };
    let opening = (iron_slots.min(OPENING_IRON), copper_slots.min(OPENING_COPPER));
    let base = handoff(g, opening.0, opening.1);
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    for labs in LABS {
        for red in SCIENCE {
            for green in SCIENCE {
                for pool in POOL {
                    let load = LAB_KW * labs as f64 + ASSEMBLER_KW * (red + green + 1 + pool) as f64;
                    if load > LOAD_LIMIT * POWER_KW {
                        continue;
                    }
                    for iron in IRON.map(|n| n.min(iron_slots)) {
                        for copper in COPPER.map(|n| n.min(copper_slots)) {
                            if iron < opening.0 || copper < opening.1 || !seen.insert((labs, red, green, pool, iron, copper)) {
                                continue;
                            }
                            let mut mix = Mix { labs, red, green, pool, iron, copper, est: 0, cost: 0 };
                            let Some(s) = install(g, &base, &mix, opening, &p) else { continue };
                            mix.est = h_flow(g, &s, &p).total;
                            mix.cost = s.hand_free - HANDOFF_TICK;
                            out.push(mix);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The flow model's best mix, then the best mix for every other value of each capacity axis (labs, red, green, pool,
/// iron, copper): the optimum and its best trade-offs along every axis. Each axis's best alternative comes first, then
/// the rest by estimate.
fn front(mut mixes: Vec<Mix>) -> Vec<Mix> {
    mixes.sort_by_key(|m| (m.est, m.cost));
    let Some(&best) = mixes.first() else { return Vec::new() };
    let axes: [fn(&Mix) -> usize; 6] = [|m| m.labs, |m| m.red, |m| m.green, |m| m.pool, |m| m.iron, |m| m.copper];
    let mut alternatives: Vec<Vec<Mix>> = Vec::new();
    for axis in axes {
        let mut seen = vec![axis(&best)];
        let mut per_value = Vec::new();
        for m in &mixes {
            if !seen.contains(&axis(m)) {
                seen.push(axis(m));
                per_value.push(*m);
            }
        }
        alternatives.push(per_value);
    }
    let mut out = vec![best];
    let mut rest: Vec<Mix> = Vec::new();
    for per_value in alternatives {
        for (i, m) in per_value.into_iter().enumerate() {
            if out.contains(&m) || rest.contains(&m) {
                continue;
            }
            if i == 0 { out.push(m) } else { rest.push(m) }
        }
    }
    rest.sort_by_key(|m| (m.est, m.cost));
    out.extend(rest);
    out
}

/// GOTLAP's macro candidates for a seed: the flow model's near-best capacity mixes that fit its ore slots and coal.
pub(super) fn candidates(sites: &Sites, map: &SeedMap, p: &Prototypes) -> Vec<GotlapConfig> {
    let stone = sites.huge_rocks.iter().take(3).filter(|r| r.dist(sites.spawn) <= 65.).count() * 24
        + map
            .rocks
            .iter()
            .filter(|r| {
                matches!(r.name.as_str(), "big-rock" | "big-sand-rock") && Point::new(r.x, r.y).dist(sites.spawn) <= 65.
            })
            .count()
            .min(10)
            * 19;
    let stone_drills = if stone >= 220 { 0 } else { 2.min(sites.stone_slots.len()) };
    if sites.iron_slots.len() < 4 || sites.copper_slots.len() < 2 {
        return Vec::new();
    }
    let Ok(g) = FlowGraph::new(p, &FLOW_GOAL) else { return Vec::new() };
    let mut result = Vec::new();
    for (k, mix) in front(mixes(&g, sites.iron_slots.len(), sites.copper_slots.len())).into_iter().enumerate() {
        let load = LAB_KW * mix.labs as f64 + ASSEMBLER_KW * (mix.red + mix.green + 1 + mix.pool) as f64;
        let mut reserved = FxHashSet::default();
        for s in sites.iron_slots[..mix.iron]
            .iter()
            .chain(&sites.copper_slots[..mix.copper])
            .chain(&sites.stone_slots[..stone_drills])
        {
            reserved.extend(footprint(s.drill));
            reserved.extend(footprint(s.furnace));
        }
        let loops = find_coal_loops(sites, map, p, LOOP_DRILLS, loops_needed(mix.iron, mix.copper, load), &reserved).len();
        if loops == 0 {
            continue;
        }
        let orders: &[BuildOrder] = if k == 0 { &[BuildOrder::LabsFirst, BuildOrder::AmsFirst] } else { &[BuildOrder::LabsFirst] };
        for &order in orders {
            let cfg = GotlapConfig {
                iron: mix.iron,
                copper: mix.copper,
                loops,
                stone_drills,
                labs: mix.labs,
                labs0: STARTING_LABS,
                red: mix.red,
                green: mix.green,
                engine: 1,
                gear: 0,
                cable: 0,
                assemblers: mix.red + mix.green + 1 + mix.pool,
                steel_furnaces: STEEL_FURNACES,
                order,
            };
            if !result.contains(&cfg) && result.len() < MAX_CANDIDATES {
                result.push(cfg);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_respect_power_and_rank_by_the_flow_estimate() {
        let Ok(p) = Prototypes::shared() else { return };
        let g = FlowGraph::new(p, &FLOW_GOAL).unwrap();
        let all = mixes(&g, 20, 8);
        assert!(!all.is_empty());
        for m in &all {
            let load = LAB_KW * m.labs as f64 + ASSEMBLER_KW * (m.red + m.green + 1 + m.pool) as f64;
            assert!(load <= LOAD_LIMIT * POWER_KW, "{m:?}");
            assert!(m.est > 0 && m.est < crate::flow::INFEASIBLE, "{m:?}");
        }
        let f = front(all.clone());
        assert!(!f.is_empty());
        let best = all.iter().map(|m| m.est).min().unwrap();
        assert_eq!(f[0].est, best);
        // Every value of every axis is represented by its best mix.
        for v in LABS {
            assert!(f.iter().any(|m| m.labs == v), "labs={v}: {f:?}");
        }
        for v in POOL {
            assert!(f.iter().any(|m| m.pool == v), "pool={v}: {f:?}");
        }
        if std::env::var_os("SIZING_DEBUG").is_some() {
            let mut sorted = all;
            sorted.sort_by_key(|m| m.est);
            for m in sorted.iter().take(40) {
                println!("{m:?}");
            }
            println!("front {f:?}");
            let pp = FlowParams { max_optional: 0, ..FlowParams::default() };
            for m in sorted.iter().take(3).chain(sorted.iter().filter(|m| m.labs == 12).take(2)) {
                let s = install(&g, &handoff(&g, 6, 2), m, (6, 2), &pp).unwrap();
                println!("{m:?} -> {:?} done {:?}", h_flow(&g, &s, &pp), tech_done(&g, &s, &pp));
            }
        }
    }

    #[test]
    fn more_burners_need_more_coal_loops() {
        assert!(loops_needed(6, 2, 300.0) <= loops_needed(12, 4, 1500.0));
        assert!(loops_needed(12, 4, 1500.0) <= loops_needed(16, 6, 1690.0));
        assert!(loops_needed(40, 20, 1690.0) == MAX_LOOPS);
    }
}
