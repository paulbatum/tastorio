//! Flow-derived factory sizing (`docs/generic-factory-planner.md`, Section 5): GOTLAP's capacity candidates.
//!
//! [`candidates`] evaluates the [`crate::flow`] model of the post-power factory for every capacity mix the seed's
//! [`Sites`] and the steam engine allow (labs, anonymous assemblers, iron and copper smelters), each machine installed
//! at the handoff and charged its build cost, then keeps its optimum and its best trade-offs along every capacity
//! axis. The model's unlock gating times the science and engine work, so the assemblers carry no recipes. Coal loops
//! follow from the burners' fuel draw.
use super::{
    GotlapConfig,
    micro::{OPENING_COPPER, OPENING_IRON},
    post_micro::FLOW_GOAL,
};
use crate::{
    blocks::find_coal_loops,
    flow::{FlowGraph, FlowParams, FlowState, Investment, h_flow},
    sim::LOAD_LIMIT,
    sites::footprint,
    types::*,
};
use rustc_hash::FxHashSet;

/// Tick the modelled post-power factory starts from (a typical Split-1 handoff).
const HANDOFF_TICK: i64 = 28_000;
/// Labs Split 1 places (loaded with the first technology's packs) and furnaces in the steel row.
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
/// Capacity grid: labs, anonymous assemblers, iron and copper smelters.
const LABS: [usize; 4] = [8, 10, 12, 14];
const ASSEMBLERS: std::ops::RangeInclusive<usize> = 6..=16;
const IRON: [usize; 3] = [12, 14, 16];
const COPPER: [usize; 3] = [4, 5, 6];
/// Most configurations searched per seed.
const MAX_CANDIDATES: usize = 9;

/// One capacity mix and its flow estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Mix {
    labs: usize,
    assemblers: usize,
    iron: usize,
    copper: usize,
    est: i64,
    cost: i64,
}

/// Electric load of `labs` labs and `assemblers` assemblers, in kW.
fn load_kw(labs: usize, assemblers: usize) -> f64 {
    LAB_KW * labs as f64 + ASSEMBLER_KW * assemblers as f64
}

/// The model's post-power factory before any expansion: opening smelters, the starting labs loaded with the first
/// technology's packs, and the goal's research.
fn handoff(g: &FlowGraph<'_>, iron: usize, copper: usize) -> FlowState {
    let mut s = FlowState::new(g, HANDOFF_TICK);
    s.labs = STARTING_LABS as u16;
    if let Some(first) = g.techs.first() {
        for &(pack, n) in &first.packs {
            s.stock[pack as usize] += first.units * n;
        }
    }
    for (plate, n) in [("iron-plate", iron), ("copper-plate", copper)] {
        if let Some(item) = g.item(plate) {
            s.set_supply_slots(item, 0);
            let sup = s.supply.iter_mut().find(|e| e.item == item).unwrap();
            sup.sources = vec![(HANDOFF_TICK, i64::MAX / 4); n];
        }
    }
    s
}

/// `s` with `mix` installed: every machine built at the handoff in turn (paying its items and hand-crafting), the
/// assemblers without a recipe (the model assigns them) and the steel row set to steel (its unlock gates it).
fn install(g: &FlowGraph<'_>, s: &FlowState, mix: &Mix, opening: (usize, usize)) -> Option<FlowState> {
    let mut s = s.clone();
    let am = g.kind("assembling-machine-1")?;
    let furnace = g.kind("stone-furnace")?;
    let steel = g.recipe("steel-plate")?;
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
    s.free_slots[am as usize] = mix.assemblers as u16;
    for _ in 0..mix.assemblers {
        s.apply(g, Investment::Machine { kind: am, recipe: None });
    }
    s.free_slots[furnace as usize] = STEEL_FURNACES as u16;
    for _ in 0..STEEL_FURNACES {
        s.apply(g, Investment::Machine { kind: furnace, recipe: None });
        s.machines.last_mut()?.recipe = Some(steel);
    }
    Some(s)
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
        for assemblers in ASSEMBLERS.filter(|&n| load_kw(labs, n) <= LOAD_LIMIT * POWER_KW) {
            for iron in IRON.map(|n| n.min(iron_slots)) {
                for copper in COPPER.map(|n| n.min(copper_slots)) {
                    if iron < opening.0 || copper < opening.1 || !seen.insert((labs, assemblers, iron, copper)) {
                        continue;
                    }
                    let mut mix = Mix { labs, assemblers, iron, copper, est: 0, cost: 0 };
                    let Some(s) = install(g, &base, &mix, opening) else { continue };
                    mix.est = h_flow(g, &s, &p).total;
                    mix.cost = s.hand_free - HANDOFF_TICK;
                    out.push(mix);
                }
            }
        }
    }
    out
}

/// The flow model's best mix, then the best mix for every other value of each capacity axis (labs, assemblers, iron,
/// copper): the optimum and its best trade-offs along every axis. Each axis's best alternative comes first, then the
/// rest by estimate.
fn front(mut mixes: Vec<Mix>) -> Vec<Mix> {
    mixes.sort_by_key(|m| (m.est, m.cost));
    let Some(&best) = mixes.first() else { return Vec::new() };
    let axes: [fn(&Mix) -> usize; 4] = [|m| m.labs, |m| m.assemblers, |m| m.iron, |m| m.copper];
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
    for mix in front(mixes(&g, sites.iron_slots.len(), sites.copper_slots.len())) {
        let mut reserved = FxHashSet::default();
        for s in sites.iron_slots[..mix.iron]
            .iter()
            .chain(&sites.copper_slots[..mix.copper])
            .chain(&sites.stone_slots[..stone_drills])
        {
            reserved.extend(footprint(s.drill));
            reserved.extend(footprint(s.furnace));
        }
        let loops = loops_needed(mix.iron, mix.copper, load_kw(mix.labs, mix.assemblers));
        let loops = find_coal_loops(sites, map, p, LOOP_DRILLS, loops, &reserved).len();
        if loops == 0 {
            continue;
        }
        let cfg = GotlapConfig {
            iron: mix.iron,
            copper: mix.copper,
            loops,
            stone_drills,
            labs: mix.labs,
            labs0: STARTING_LABS,
            assemblers: mix.assemblers,
            steel_furnaces: STEEL_FURNACES,
        };
        if !result.contains(&cfg) && result.len() < MAX_CANDIDATES {
            result.push(cfg);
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
            assert!(load_kw(m.labs, m.assemblers) <= LOAD_LIMIT * POWER_KW, "{m:?}");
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
        for v in ASSEMBLERS.filter(|&n| all.iter().any(|m| m.assemblers == n)) {
            assert!(f.iter().any(|m| m.assemblers == v), "assemblers={v}: {f:?}");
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
                let s = install(&g, &handoff(&g, 6, 2), m, (6, 2)).unwrap();
                println!("{m:?} -> {:?} done {:?}", h_flow(&g, &s, &pp), crate::flow::tech_done(&g, &s, &pp));
            }
        }
    }

    #[test]
    fn every_candidate_builds_a_layout() {
        let Ok(p) = Prototypes::shared() else { return };
        let Some(map) = crate::sites::test_support::seed_map(346705522) else { return };
        let domain = super::super::Gotlap::new(Box::leak(Box::new(map)), p);
        use crate::search::ScheduleDomain;
        let candidates = domain.candidates();
        assert!(!candidates.is_empty());
        for cfg in candidates {
            assert!(cfg.assemblers >= 2 && cfg.labs >= cfg.labs0, "{cfg}");
            let l = domain.build_layout(&cfg).unwrap();
            assert_eq!(l.pads(super::super::PadKind::Assembler).count(), cfg.assemblers, "{cfg}");
        }
    }

    #[test]
    fn more_burners_need_more_coal_loops() {
        assert!(loops_needed(6, 2, 300.0) <= loops_needed(12, 4, 1500.0));
        assert!(loops_needed(12, 4, 1500.0) <= loops_needed(16, 6, 1690.0));
        assert!(loops_needed(40, 20, 1690.0) == MAX_LOOPS);
    }
}
