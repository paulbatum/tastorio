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
    println!("split-2 {} states in {:.1}s; config {:.1}s", run.split2_expanded, run.split2_secs, started.elapsed().as_secs_f64());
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
            if let GotlapPostAction::PlaceMachine { kind } = a {
                println!("   {} placed {kind:?}", sim.tick);
            }
            if matches!(a, GotlapPostAction::SetRecipe { .. }) {
                let r = research(&sim).unwrap();
                println!("   {} {a} (delivered {:?} head {})", sim.tick, r.delivered, r.head);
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
            println!("   research {:?} stock {:?} progress {} last {}", r.techs.iter().zip(&r.done).map(|(t, d)| (t.name, *d)).collect::<Vec<_>>(), r.stock, r.progress, r.last_tick);
        }
    }
    let tail: usize = std::env::var("GOTLAP_TAIL").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    for c in &res.completions {
        println!("{}", summary(&c.sim, &c.state));
        let l = &pl.base;
        let (items, cells, coal) = target(&c.state).map_or_else(Default::default, |k| machine_items(&c.sim, l, &cfg, k));
        let runs = craft_runs_needed(&c.sim, l, &cfg, &c.state);
        println!(
            "   build {:?}: items {items:?} cells {cells:?} coal {coal} poles {} pole stock {} wood {} lab stock {} runs {runs:?} reserve {:?} ready {}",
            target(&c.state),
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
    for (item, amount) in [("assembling-machine-1", 10), ("small-electric-pole", 30), ("iron-gear-wheel", 40)] {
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
        assert_eq!(l.pads(PadKind::Assembler).count(), cfg.red + cfg.green + cfg.engine + cfg.gear + cfg.cable);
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

#[test]
fn placed_assemblers_get_their_quota_recipe_first() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    let st = place_assemblers(&mut sim, &st, l, &cfg);
    let electric: Vec<usize> = (0..factory(&sim).crafters.len()).filter(|&i| factory(&sim).crafters[i].electric).collect();
    assert!(electric.len() >= 2);
    assert!(electric.iter().all(|&i| factory(&sim).crafters[i].recipe.is_none() && factory(&sim).crafters[i].role == ASSEMBLER));

    // An idle assembler with an unlocked quota recipe gets it before anything else.
    let legal_now = legal(&mut sim, &st, l, &d, &cfg);
    let offered = set_recipes(&legal_now);
    assert_eq!(offered.len(), legal_now.len(), "a quota recipe is forced: {legal_now:?}");
    let names: Vec<&str> = offered.iter().map(|&(_, r)| d.assembler_recipe(r).unwrap()).collect();
    let machine = offered[0].0;
    assert!(offered.iter().all(|&(m, _)| m == machine), "only one canonical target: {offered:?}");
    assert_eq!(names[0], RED, "red science is the default: {names:?}");
    assert!(names.len() <= SET_RECIPE_CHOICES);
    assert!(!names.contains(&GREEN) && !names.contains(&ENGINE), "locked recipes are not offered: {names:?}");

    let st = execute(&mut sim, &st, GotlapPostAction::SetRecipe { machine, recipe: offered[0].1 }, l, &cfg, Some(&d)).unwrap();
    assert_eq!(factory(&sim).crafters[machine as usize].recipe, Some(RED));
    assert!(sim.steps.iter().any(|s| s.kind == crate::types::StepKind::Recipe && s.recipe.as_deref() == Some(RED)));
    let next = set_recipes(&legal(&mut sim, &st, l, &d, &cfg));
    assert!(!next.is_empty() && next.iter().all(|&(m, _)| m != machine), "the next unassigned assembler is offered: {next:?}");
}

#[test]
fn pads_wait_for_a_locked_quota_recipe() {
    let Some((mut sim, st, l, cfg, p)) = powered() else { return };
    let d = PostData::new(p);
    place_assemblers(&mut sim, &st, l, &cfg);
    let electric: Vec<usize> = (0..factory(&sim).crafters.len()).filter(|&i| factory(&sim).crafters[i].electric).collect();
    // Red's quota is filled; green (still locked) has assemblers to come.
    let (last, filled) = electric.split_last().unwrap();
    for &i in filled {
        sim.set_crafter_recipe(i, RED, "test").unwrap();
    }
    let reds = filled.len();
    let cfg = GotlapConfig { red: reds, ..cfg };
    assert!(factory(&sim).crafters[*last].recipe.is_none());
    let demand = MachineDemand::new(&sim, &d);
    let (set, forced) = set_recipe_actions(&sim, l, &cfg, &d, &demand);
    assert!(set.is_empty() && !forced, "the pad is kept for green science: {set:?}");

    // With no quota left to wait for, only recipes that lower the flow estimate are offered, and none is forced.
    let free = GotlapConfig { red: reds, green: 0, engine: 0, ..cfg };
    let (set, forced) = set_recipe_actions(&sim, l, &free, &d, &demand);
    assert!(!forced, "{set:?}");
    assert!(set.len() <= SET_RECIPE_CHOICES);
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
    let red = d.assembler_recipe_names().iter().position(|&n| n == RED).unwrap() as u8;
    let action = GotlapPostAction::SetRecipe { machine: first as u8, recipe: red };
    assert!(execute(&mut search, &st, action, l, &cfg, Some(&d)).is_err(), "search never re-recipes a loaded assembler");
    // An exact replay collects the finished output first, then switches.
    execute(&mut sim, &st, action, l, &cfg, None).unwrap();
    assert_eq!(factory(&sim).crafters[first].recipe, Some(RED));
    let at = factory(&sim).crafters[first].pos;
    let recipes: Vec<_> = sim.steps.iter().filter(|s| s.kind == crate::types::StepKind::Recipe && s.x == Some(at.x) && s.y == Some(at.y)).collect();
    assert_eq!(recipes.len(), 2, "the plan sets, then changes, the recipe");
}

/// Development probe: h_flow investment what-ifs along the best Split-2 path.
#[test]
#[ignore]
fn probe_invest() {
    use crate::flow::{FlowParams, Investment, h_flow, h_flow_after};
    use crate::goals::gotlap::micro::{GotlapSplit1, MicroLayout, init_sim};
    use crate::micro::time_beam_search;
    let Some((p, map)) = map() else { return };
    let domain = Gotlap::new(map, p);
    let cfg = domain.candidates()[3];
    let base = Arc::new(domain.build_layout(&cfg).unwrap());
    let ml = MicroLayout::new(base.clone(), &cfg, p);
    let mut opts = HybridOptions::new(20, false).split1;
    opts.max_completions = 1;
    let seed = SeedState::new(init_sim(&base, &cfg, p, false, true), Progress::default());
    let c = time_beam_search::<GotlapSplit1>(vec![seed], &ml, &cfg, &opts).completions.into_iter().next().unwrap();
    let pl: &'static PostLayout<'static> = Box::leak(Box::new(PostLayout::new(base.clone(), p)));
    let o = HybridOptions::new(20, false).split2;
    let (mut sim, mut st) = (c.sim.clone_with(Some(false)), c.state.clone());
    let res = time_beam_search::<GotlapSplit2>(vec![SeedState::new(c.sim, c.state)], pl, &cfg, &o);
    let best = res.completions.first().unwrap();
    let g = pl.data.flow.as_ref().unwrap();
    let fp = FlowParams::default();
    let am = g.kind("assembling-machine-1").unwrap();
    let furnace = g.kind("stone-furnace").unwrap();
    let iron = g.item("iron-plate").unwrap();
    let copper = g.item("copper-plate").unwrap();
    let drill = g.item("burner-mining-drill");
    let sf = g.item("stone-furnace");
    let mut mark = 0;
    for a in &best.history {
        if sim.tick >= mark || matches!(a, GotlapPostAction::PlaceMachine { .. }) {
            let s = flow_state(&sim, &pl.base, &cfg, g);
            let e = h_flow(g, &s, &fp);
            let after = |inv| h_flow_after(g, &s, &fp, inv).map(|x| x.total - e.total);
            println!(
                "t={} next={:?} h={} (res {} craft {} crit {} sup {:?} mo {:?}) am {:?} am+red {:?} lab {:?} fe {:?} cu {:?} steel {:?}",
                sim.tick,
                target(&st),
                e.total, e.research, e.crafting, e.critical, e.supply, e.machine_only,
                after(Investment::Machine { kind: am, recipe: None }),
                after(Investment::Machine { kind: am, recipe: g.recipe(RED) }),
                after(Investment::Lab),
                after(Investment::Smelter { item: iron, drill, furnace: sf }),
                after(Investment::Smelter { item: copper, drill, furnace: sf }),
                after(Investment::Machine { kind: furnace, recipe: g.recipe("steel-plate") }),
            );
            mark = sim.tick + 10_000;
        }
        st = GotlapSplit2::execute_action(&mut sim, &st, a, pl, &cfg).unwrap();
    }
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
