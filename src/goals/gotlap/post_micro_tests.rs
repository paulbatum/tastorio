use super::*;
use crate::goals::gotlap::Progress;
use crate::goals::gotlap::micro::{HybridOptions, search_config};
use crate::goals::gotlap::Gotlap;
use crate::search::ScheduleDomain;
use crate::types::SeedMap;

const SEED: u64 = 346705522;

fn map() -> Option<(&'static Prototypes, &'static SeedMap)> {
    let p = Prototypes::shared().ok()?;
    let map = crate::sites::test_support::seed_map(SEED)?;
    Some((p, Box::leak(Box::new(map))))
}

/// Development probe: one config's hybrid search with Split-2 statistics (`GOTLAP_DEBUG=1`).
#[test]
#[ignore]
fn probe_split2() {
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    let idx: usize = std::env::var("GOTLAP_CFG").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let cfg = domain.candidates()[idx];
    let started = std::time::Instant::now();
    let mut opts = HybridOptions::new(20, true);
    if let Some(w) = std::env::var("GOTLAP_BEAM").ok().and_then(|s| s.parse().ok()) {
        opts.split2.beam_width = w;
    }
    if let Some(w) = std::env::var("GOTLAP_LABELS").ok().and_then(|s| s.parse().ok()) {
        opts.split2.max_labels_per_key = w;
    }
    if let Some(w) = std::env::var("GOTLAP_EXPANSIONS").ok().and_then(|s| s.parse().ok()) {
        opts.split2.max_expansions = w;
    }
    let run = search_config(&domain, p, &cfg, &opts, None, None).unwrap();
    for (t, r) in &run.schedules {
        let micro = r.tasks.iter().any(|t| matches!(t, crate::goals::gotlap::Task::PostMicro(_)));
        let exact = crate::search::exact_replay_ticks(r, p);
        if micro && exact.is_none() {
            match crate::search::replay(r, p, false) {
                Err(e) => println!("   replay error: {e:#}"),
                Ok((sim, _)) => println!("   replay ok {}", sim.tick),
            }
        }
        println!("split1 {t} -> est {} exact {exact:?} micro2={micro}", r.est_ticks);
    }
    println!("{:.1}s", started.elapsed().as_secs_f64());
}

/// Development probe: greedy (lowest `tick + heuristic`) rollout of Split 2 from the best Split-1 completion.
#[test]
#[ignore]
fn probe_greedy() {
    use crate::goals::gotlap::micro::{GotlapSplit1, MicroLayout, init_sim};
    use crate::micro::time_beam_search;
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    let idx: usize = std::env::var("GOTLAP_CFG").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let cfg = domain.candidates()[idx];
    let base = Arc::new(domain.build_layout(&cfg).unwrap());
    let ml = MicroLayout::new(base.clone(), &cfg, p);
    let mut opts = HybridOptions::new(20, false).split1;
    opts.max_completions = 1;
    let seed = SeedState::new(init_sim(&base, &cfg, p, false, true), Progress::default());
    let res = time_beam_search::<GotlapSplit1>(vec![seed], &ml, &cfg, &opts);
    let c = res.completions.into_iter().next().unwrap();
    let pl = PostLayout::new(base.clone(), p);
    let (mut sim, mut st) = (c.sim, c.state);
    let steps: usize = std::env::var("GOTLAP_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(3000);
    for step in 0..steps {
        let actions = GotlapSplit2::legal_actions(&mut sim, &st, &pl, &cfg);
        let mut best: Option<(i64, SimState, Progress, GotlapPostAction)> = None;
        for a in actions {
            let mut child = sim.clone_with(Some(false));
            let Ok(cst) = GotlapSplit2::execute_action(&mut child, &st, &a, &pl, &cfg) else { continue };
            if child.check_task_inventory().is_err() {
                continue;
            }
            let score = child.tick + GotlapSplit2::heuristic(&child, &cst, &pl, &cfg);
            if best.as_ref().is_none_or(|b| score < b.0) {
                best = Some((score, child, cst, a));
            }
        }
        let Some((score, child, cst, a)) = best else {
            println!("dead end at {}", sim.tick);
            break;
        };
        let r = child.factory.as_ref().unwrap().research.as_ref().unwrap();
        println!(
            "{step} t={} h={} {a} | build={} red={} green={} fe={} cu={} coal={} gear={} q={} head={} kits={}",
            child.tick,
            score - child.tick,
            cst.next_build,
            r.delivered[0],
            r.delivered[1],
            child.inv.get("iron-plate"),
            child.inv.get("copper-plate"),
            child.inv.get("coal"),
            child.inv.get("iron-gear-wheel"),
            (child.craft_end - child.tick).max(0),
            r.head,
            cst.kits_queued
        );
        sim = child;
        st = cst;
        if st.done {
            break;
        }
    }
}

/// [`GotlapSplit2`] that also completes at `GOTLAP_STOP` ticks, to inspect the beam's best partial states.
struct Probe;
static STOP: std::sync::OnceLock<i64> = std::sync::OnceLock::new();

impl MicroDomain for Probe {
    type Config = GotlapConfig;
    type Layout = PostLayout<'static>;
    type Action = GotlapPostAction;
    type State = Progress;
    type Key = PostKey;
    type Dominance = PostDominance;
    fn legal_actions(sim: &mut SimState<'_>, s: &Progress, l: &PostLayout<'static>, c: &GotlapConfig) -> Vec<GotlapPostAction> {
        GotlapSplit2::legal_actions(sim, s, l, c)
    }
    fn execute_action<'a>(sim: &mut SimState<'a>, s: &Progress, a: &GotlapPostAction, l: &'a PostLayout<'static>, c: &GotlapConfig) -> SimResult<Progress> {
        GotlapSplit2::execute_action(sim, s, a, l, c)
    }
    fn heuristic(sim: &SimState<'_>, s: &Progress, l: &PostLayout<'static>, c: &GotlapConfig) -> i64 {
        GotlapSplit2::heuristic(sim, s, l, c)
    }
    fn is_complete(sim: &SimState<'_>, s: &Progress, _: &PostLayout<'static>, _: &GotlapConfig) -> bool {
        s.done || sim.tick >= *STOP.get().unwrap()
    }
    fn key(sim: &SimState<'_>, s: &Progress) -> PostKey {
        GotlapSplit2::key(sim, s)
    }
    fn dominance_profile(sim: &SimState<'_>, s: &Progress) -> PostDominance {
        GotlapSplit2::dominance_profile(sim, s)
    }
    fn dominates(a: &PostDominance, b: &PostDominance) -> bool {
        GotlapSplit2::dominates(a, b)
    }
    fn next_events(sim: &SimState<'_>, s: &Progress, l: &PostLayout<'static>, c: &GotlapConfig) -> Vec<i64> {
        GotlapSplit2::next_events(sim, s, l, c)
    }
}

fn summary(sim: &SimState<'_>, st: &Progress) -> String {
    let f = sim.factory.as_ref().unwrap();
    let r = f.research.as_ref().unwrap();
    let roles: Vec<String> = ["red", "green", "engine", "steel"]
        .iter()
        .map(|role| format!("{role}:{}/{}", f.crafters.iter().filter(|c| c.role == *role).count(), f.crafters.iter().filter(|c| c.role == *role).map(|c| c.loaded).sum::<i64>()))
        .collect();
    format!(
        "t={} build={} labs={} delivered={:?} head={} {roles:?} fe={} cu={} coal={} gear={} ins={} belt={} red={} green={} steel={} q={} kits={} margin={:.0} smelters={}/{}",
        sim.tick,
        st.next_build,
        r.labs.len(),
        r.delivered,
        r.head,
        sim.inv.get("iron-plate"),
        sim.inv.get("copper-plate"),
        sim.inv.get("coal"),
        sim.inv.get("iron-gear-wheel"),
        sim.inv.get("inserter"),
        sim.inv.get("transport-belt"),
        sim.inv.get(RED),
        sim.inv.get(GREEN),
        sim.inv.get("steel-plate"),
        (sim.craft_end - sim.tick).max(0),
        st.kits_queued,
        sim.power_margin_kj(),
        sim.iron_smelters.len(),
        sim.copper_smelters.len(),
    )
}

/// Development probe: the beam's best states at `GOTLAP_STOP` ticks, with the tail of their histories.
#[test]
#[ignore]
fn probe_beam() {
    use crate::goals::gotlap::micro::{GotlapSplit1, MicroLayout, init_sim};
    use crate::micro::time_beam_search;
    let Some((p, map)) = map() else { return };
    STOP.get_or_init(|| std::env::var("GOTLAP_STOP").ok().and_then(|s| s.parse().ok()).unwrap_or(80_000));
    let domain = Gotlap::new(map, p);
    let idx: usize = std::env::var("GOTLAP_CFG").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let cfg = domain.candidates()[idx];
    let base = Arc::new(domain.build_layout(&cfg).unwrap());
    let ml = MicroLayout::new(base.clone(), &cfg, p);
    let mut opts = HybridOptions::new(20, false).split1;
    opts.max_completions = 1;
    let seed = SeedState::new(init_sim(&base, &cfg, p, false, true), Progress::default());
    let c = time_beam_search::<GotlapSplit1>(vec![seed], &ml, &cfg, &opts).completions.into_iter().next().unwrap();
    println!("split1 {}", c.tick());
    let pl: &'static PostLayout<'static> = Box::leak(Box::new(PostLayout::new(base.clone(), p)));
    let mut o = HybridOptions::new(20, false).split2;
    o.max_completions = 3;
    if let Some(w) = std::env::var("GOTLAP_BEAM").ok().and_then(|s| s.parse().ok()) {
        o.beam_width = w;
    }
    if let Some(w) = std::env::var("GOTLAP_LABELS").ok().and_then(|s| s.parse().ok()) {
        o.max_labels_per_key = w;
    }
    o.max_expansions = 2_000_000;
    let started = std::time::Instant::now();
    let (seed_sim, seed_state) = (c.sim.clone_with(Some(false)), c.state.clone());
    if std::env::var_os("GOTLAP_SEED_LEGAL").is_some() {
        let mut sim = seed_sim.clone_with(Some(false));
        for a in GotlapSplit2::legal_actions(&mut sim, &seed_state, pl, &cfg) {
            let mut child = seed_sim.clone_with(Some(false));
            println!("seed legal {a}: {:?}", GotlapSplit2::execute_action(&mut child, &seed_state, &a, pl, &cfg).map(|_| child.tick));
        }
    }
    let res = time_beam_search::<Probe>(vec![SeedState::new(c.sim, c.state)], pl, &cfg, &o);
    println!("{:?} {:.1}s", res.stats, started.elapsed().as_secs_f64());
    if let Some(best) = res.completions.first() {
        let (mut sim, mut st) = (seed_sim, seed_state);
        let mut mark = 0;
        let mut idle = 0;
        let mut stall = [0i64; 2];
        let mut am_idle: std::collections::BTreeMap<String, i64> = Default::default();
        let mut crafted: std::collections::BTreeMap<String, i64> = Default::default();
        let mut waits: std::collections::BTreeMap<String, (i64, i64, i64)> = Default::default();
        for a in &best.history {
            let (t0, q0) = (sim.tick, sim.craft_end.max(sim.tick));
            let crafter_before: Vec<(&str, i64)> = sim.factory.as_ref().unwrap().crafters.iter().filter(|c| c.role == "green" || c.role == "red").map(|c| (c.role, c.run_end)).collect();
            let fuel_before: Vec<(usize, i64)> = [Metal::Iron, Metal::Copper]
                .iter()
                .enumerate()
                .flat_map(|(k, &m)| sim.smelters(m).iter().map(move |sm| (k, if sm.has_drill { sm.drill_fuel_until.min(sm.furnace_fuel_until) } else { sm.furnace_fuel_until })).collect::<Vec<_>>())
                .collect();
            st = GotlapSplit2::execute_action(&mut sim, &st, a, pl, &cfg).unwrap();
            for (c, re) in &crafter_before {
                if sim.unlock_tick(if *c == "green" { GREEN } else { RED }).is_some_and(|u| u < t0) {
                    *am_idle.entry(c.to_string()).or_default() += (sim.tick - t0.max(*re)).max(0);
                }
            }
            for &(k, fu) in &fuel_before {
                stall[k] += (sim.tick - t0.max(fu)).max(0);
            }
            let gap = if sim.tick > std::env::var("GOTLAP_IDLE_FROM").ok().and_then(|s| s.parse().ok()).unwrap_or(40_000) { (sim.tick - q0.max(t0)).max(0) } else { 0 };
            idle += gap;
            let name = format!("{a}");
            let key = match a {
                GotlapPostAction::WaitNextEvent(w) => format!("Wait {}", format!("{w:?}").split([' ', '(']).next().unwrap()),
                _ => name.split([' ', '(', '{']).next().unwrap().to_string(),
            };
            if let GotlapPostAction::Craft { craft, count } = a {
                *crafted.entry(CRAFTS[*craft as usize].to_string()).or_default() += *count;
            }
            let e = waits.entry(key).or_default();
            e.0 += 1;
            e.2 += gap;
            e.1 += sim.tick - t0;
            if matches!(a, GotlapPostAction::PlaceNextBuild) {
                println!("   {} placed build {}", sim.tick, st.next_build);
            }
            if sim.tick >= mark {
                println!("   {}", summary(&sim, &st));
                mark = sim.tick / 10_000 * 10_000 + 10_000;
            }
        }
        println!("   assembler idle after unlock {am_idle:?} (until {})", sim.tick);
        println!("   smelter fuel stall ticks iron {} copper {}", stall[0], stall[1]);
        println!("   hand idle after 40k (approx) {idle}\n   crafted {crafted:?}");
        for (k, v) in &waits {
            println!("   action {k}: n={} ticks={} hand idle={}", v.0, v.1, v.2);
        }
        if let Some(r) = research(&sim) {
            println!("   research {:?}", r.techs.iter().zip(&r.done).map(|(t, d)| (t.name, *d)).collect::<Vec<_>>());
        }
    }
    let tail: usize = std::env::var("GOTLAP_TAIL").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    for c in &res.completions {
        println!("{}", summary(&c.sim, &c.state));
        let l = &pl.base;
        let (items, cells, coal) = build_items(&c.sim, l, &cfg, c.state.next_build);
        let runs = craft_runs_needed(&c.sim, l, &cfg, &c.state);
        println!(
            "   build {:?}: items {items:?} cells {cells:?} coal {coal} poles {} pole stock {} wood {} lab stock {} runs {runs:?} reserve {:?} ready {}",
            l.builds.get(c.state.next_build),
            pole_count(&c.sim, l, &cells),
            stock(&c.sim, "small-electric-pole"),
            c.sim.inv.get("wood"),
            stock(&c.sim, "lab"),
            build_reserve(&c.sim, &pl.data, &runs),
            build_ready(&c.sim, l, &cfg, &c.state)
        );
        let mut sim = c.sim.clone_with(Some(false));
        let legal = GotlapSplit2::legal_actions(&mut sim, &c.state, pl, &cfg);
        println!("   legal {legal:?}");
        let mut probe = sim.clone_with(Some(false));
        for c in [RAIL, LOCO] {
            println!(
                "   craft {}: unlocked {} afford {} stone {} steel {} circuits {} engines {} unlock {:?}",
                CRAFTS[c],
                craft_unlocked(&mut sim, c),
                max_affordable(&sim, &pl.data, c, 1, [0, 0]),
                sim.inv.get("stone"),
                sim.inv.get("steel-plate"),
                sim.inv.get("electronic-circuit"),
                sim.inv.get("engine-unit"),
                UNLOCKS.iter().map(|r| sim.unlock_tick(r)).collect::<Vec<_>>()
            );
        }
        println!("   lab craft: {:?}", execute(&mut probe, &c.state, GotlapPostAction::Craft { craft: LAB as u8, count: 1 }, l, &cfg, None).map(|_| ()));
        let h = &c.history;
        for a in &h[h.len().saturating_sub(tail)..] {
            println!("   {a}");
        }
    }
}

/// Development probe: replay the best Split-2 schedule with exact and fast routing side by side and report where
/// their ticks and holdings drift apart.
#[test]
#[ignore]
fn probe_drift() {
    use crate::search::ScheduleDomain;
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    let idx: usize = std::env::var("GOTLAP_CFG").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let cfg = domain.candidates()[idx];
    let run = search_config(&domain, p, &cfg, &HybridOptions::new(20, true), None, None).unwrap();
    let Some((_, r)) = run.schedules.iter().find(|(_, r)| r.tasks.iter().any(|t| matches!(t, crate::goals::gotlap::Task::PostMicro(_)))) else {
        println!("no split-2 schedule");
        return;
    };
    let layout = &*r.layout;
    let mut sims: Vec<SimState> = [false, true]
        .map(|fast| {
            let mut sim = SimState::new(Gotlap::route_cache(layout), p, false, fast);
            Gotlap::init_sim(&mut sim, layout, &r.config);
            sim
        })
        .into();
    let mut states = [Progress::default(), Progress::default()];
    let mut last = (0, 0, 0);
    let pl = PostLayout::new(r.layout.clone(), p);
    let mut forked = false;
    for (i, &task) in r.tasks.iter().enumerate() {
        if !forked && let crate::goals::gotlap::Task::PostMicro(_) = task {
            forked = true;
            sims[1] = sims[0].clone_with(Some(false));
            sims[1].fast_routing = true;
            states[1] = states[0].clone();
            println!("fork at task {i} t={}", sims[0].tick);
        }
        for k in 0..2 {
            let res = match task {
                crate::goals::gotlap::Task::PostMicro(a) if k == 1 => GotlapSplit2::execute_action(&mut sims[k], &states[k], &a, &pl, &r.config),
                _ => Gotlap::execute_task(&mut sims[k], &states[k], task, layout, &r.config),
            };
            match res {
                Ok(s) => states[k] = s,
                Err(e) => {
                    println!("task {i} {task}: {} fails: {e}", ["exact", "fast"][k]);
                    return;
                }
            }
        }
        let d = (
            sims[0].tick - sims[1].tick,
            sims[0].inv.get("copper-plate") - sims[1].inv.get("copper-plate"),
            sims[0].inv.get("iron-plate") - sims[1].inv.get("iron-plate"),
        );
        if d != last {
            println!("task {i} {task} t={} dtick={} dcu={} dfe={}", sims[0].tick, d.0, d.1, d.2);
            last = d;
        }
    }
    println!("done exact {} fast {}", sims[0].tick, sims[1].tick);
}
