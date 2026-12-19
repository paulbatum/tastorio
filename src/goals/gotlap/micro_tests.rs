use super::*;
use crate::goals::gotlap::{Task, execute_task};
use crate::micro::time_beam_search;
use crate::types::{SeedMap, Severity};
use crate::validator::validate_plan;

const SEED: u64 = 346705522;

struct Fixture {
    p: &'static Prototypes,
    map: SeedMap,
    cfg: GotlapConfig,
    layout: MicroLayout<'static>,
}

/// The first macro candidate of the showcase seed, with its layout leaked so search results can borrow it.
fn fixture() -> Option<&'static Fixture> {
    static FIXTURE: std::sync::OnceLock<Option<&'static Fixture>> = std::sync::OnceLock::new();
    *FIXTURE.get_or_init(|| {
        let p = Prototypes::shared().ok()?;
        let map = crate::sites::test_support::seed_map(SEED)?;
        let domain = Gotlap::new(&map, p);
        let cfg = domain.candidates()[0];
        let layout = MicroLayout::new(Arc::new(domain.build_layout(&cfg).ok()?), &cfg, p);
        Some(&*Box::leak(Box::new(Fixture { p, map, cfg, layout })))
    })
}

/// Split-1 completions from spawn with a small beam.
fn split1(f: &'static Fixture, n: usize) -> Vec<SeedState<'static, Progress, GotlapMicroAction>> {
    let mut opts = HybridOptions::new(4, false).split1;
    opts.max_completions = n;
    let seed = SeedState::new(init_sim(&f.layout.base, &f.cfg, f.p, false, true), Progress::default());
    let res = time_beam_search::<GotlapSplit1>(vec![seed], &f.layout, &f.cfg, &opts);
    assert!(!res.completions.is_empty(), "no Split-1 completion: {:?}", res.stats);
    res.completions
}

/// Replay `actions` as GOTLAP tasks from a fresh sim.
fn replay(f: &'static Fixture, actions: &[GotlapMicroAction], fast: bool) -> (SimState<'static>, Progress) {
    let mut sim = init_sim(&f.layout.base, &f.cfg, f.p, false, fast);
    let mut st = Progress::default();
    for (i, &a) in actions.iter().enumerate() {
        st = execute_task(&mut sim, &st, Task::Micro(a), &f.layout.base, &f.cfg).unwrap_or_else(|e| panic!("action {i} {a}: {e}"));
        sim.check_task_inventory().unwrap();
    }
    (sim, st)
}

#[test]
fn split1_completions_replay_exactly_and_are_ready_for_post_power() {
    let Some(f) = fixture() else { return };
    for c in split1(f, 2) {
        assert!(c.state.power && handoff_ready(&c.sim, f.layout.ctx(), &c.state, &f.cfg));
        // Waits are explicit and never target a single plate.
        assert!(!c.history.iter().any(|a| matches!(a, GotlapMicroAction::WaitNextEvent(WaitTarget::Event(SimEventKind::PlateReady { .. })))));
        let (exact, st) = replay(f, &c.history, false);
        assert!(st.power);
        assert_eq!(exact.tick, c.tick(), "search and exact replay agree on the Split-1 tick");
        assert_eq!(exact.inv.positive(), c.sim.inv.positive());
        // Steam power, cell 0, the starting labs and automation's red science are in place, and research is queued.
        let factory = exact.factory.as_ref().unwrap();
        let power = factory.power.as_ref().unwrap();
        assert!(power.chest_put >= MIN_CHEST_COAL && power.chest_put <= MAX_CHEST_COAL);
        let research = factory.research.as_ref().unwrap();
        assert_eq!(research.labs.len(), f.cfg.labs0);
        assert_eq!(research.techs.len(), RESEARCH.len());
        assert!(stock(&exact, RED) >= RED_PACKS);
        assert!(f.layout.base.link_poles[0].iter().chain(&f.layout.base.cells[0].poles).all(|p| pole_built(&exact, p.position)));
        for tech in TRIGGER_TECHS {
            assert!(exact.tech_done_tick(tech).is_some_and(|t| t <= exact.tick), "{tech} recorded for the post-power search");
        }
        assert!(exact.cfg.runner_bounds && exact.cfg.strict_crafting && exact.cfg.trickle_all && exact.cfg.split_smelter_fuel);
        assert!(exact.cfg.coal_saturation && exact.cfg.slot_limit == Some(70));
    }
}

/// The production handoff on one config: Split 2 runs from each Split-1 frontier seed, and the first joined schedule
/// that exact replay finishes validates with no diagnostics.
#[test]
fn split1_hands_off_to_split2_and_validates_cleanly() {
    let Some(f) = fixture() else { return };
    let split2_opts = post_micro::options(8);
    let pl = PostLayout::new(f.layout.base.clone(), f.p);
    let mut failures = Vec::new();
    for seed in split1(f, 4) {
        let Some((sim, state)) = exact_handoff(&f.layout.base, &f.cfg, f.p, &seed.history) else {
            failures.push(format!("split1 {}: exact handoff failed", seed.tick()));
            continue;
        };
        let (completions, _) = post_micro::search(vec![SeedState::new(sim, state)], &pl, &f.cfg, &split2_opts, None);
        let Some(done) = completions.into_iter().next() else {
            failures.push(format!("split1 {}: no Split-2 schedule", seed.tick()));
            continue;
        };
        let est_ticks = done.tick();
        assert!(est_ticks > seed.tick());
        let mut all: Vec<Task> = seed.history.iter().map(|&a| Task::Micro(a)).collect();
        let split1_len = all.len();
        all.extend(done.history.iter().map(|&a| Task::PostMicro(a)));
        let result: SearchResult<Gotlap<'static>> = SearchResult {
            config: f.cfg,
            layout: f.layout.base.clone(),
            tasks: all,
            est_ticks,
            candidates_evaluated: 1,
            states_expanded: 0,
        };
        let (exact, st) = match search::replay(&result, f.p, true) {
            Ok(done) => done,
            Err(e) => {
                failures.push(format!("split1 {}: {e}", seed.tick()));
                continue;
            }
        };
        assert!(st.done && st.power);
        assert!(result.tasks[split1_len..].iter().all(|t| matches!(t, Task::PostMicro(_))));
        assert!((exact.tick - est_ticks).abs() * 100 <= 2 * est_ticks, "search {est_ticks} vs exact {}", exact.tick);
        let plan = exact.to_plan(super::super::SPEC.goal, None);
        let diags = validate_plan(&plan, f.p, Some(&f.map));
        let errors = diags.iter().filter(|d| d.severity == Severity::Error).count();
        let warnings = diags.iter().filter(|d| d.severity == Severity::Warning).count();
        assert_eq!((errors, warnings), (0, 0), "{diags:#?}");
        return;
    }
    panic!("no joined schedule replayed: {failures:#?}");
}

#[test]
fn steam_power_needs_only_a_partly_stocked_fuel_chest() {
    let Some(f) = fixture() else { return };
    let mut sim = init_sim(&f.layout.base, &f.cfg, f.p, false, false);
    for item in ["offshore-pump", "boiler", "iron-chest", "burner-inserter"] {
        sim.inv.add(item, 1);
    }
    sim.inv.add("steam-engine", 2);
    let need = BOILER_COAL + INSERTER_COAL + MIN_CHEST_COAL;
    sim.inv.add("coal", need - 1);
    let st = Progress::default();
    let build = GotlapMicroAction::BuildPower { chest: MIN_CHEST_COAL };
    assert!(execute(&mut sim.clone_with(Some(false)), &st, build, &f.layout.base, &f.cfg, None).is_err());
    sim.inv.add("coal", 1);
    let st = execute(&mut sim, &st, build, &f.layout.base, &f.cfg, None).unwrap();
    assert!(st.micro.power_built);
    let power = sim.factory.as_ref().unwrap().power.as_ref().unwrap();
    assert_eq!((power.coal_in, power.chest_put), (BOILER_COAL + MIN_CHEST_COAL, MIN_CHEST_COAL));
    assert_eq!(sim.inv.get("coal"), 0);
}

#[test]
fn power_crafts_unlock_as_plates_are_smelted() {
    let Some(f) = fixture() else { return };
    let mut sim = init_sim(&f.layout.base, &f.cfg, f.p, false, true);
    sim.inv.add("iron-plate", 200);
    sim.inv.add("copper-plate", 100);
    sim.inv.add("stone", 50);
    let st = Progress::default();
    let crafts = |sim: &mut SimState<'static>| -> Vec<usize> {
        legal(sim, &st, f.layout.ctx(), &f.cfg)
            .into_iter()
            .filter_map(|a| match a {
                GotlapMicroAction::Craft { craft, .. } => Some(craft as usize),
                _ => None,
            })
            .collect()
    };
    // Steam power waits for 50 smelted iron (wreck plates do not count) and labs for 10 smelted copper.
    let locked = crafts(&mut sim);
    assert!(locked.contains(&DRILL) && locked.contains(&6) && locked.contains(&7));
    assert!(!locked.iter().any(|&c| matches!(c, 3..=5) || c == POLE || c == LAB || c == ASP));
    sim.set_tech_done("steam-power", 0);
    sim.set_tech_done("electronics", 0);
    let open = crafts(&mut sim);
    for c in [3, 4, 5, POLE, LAB] {
        assert!(open.contains(&c), "{} offered once unlocked", CRAFTS[c]);
    }
    assert!(!open.contains(&ASP), "red science needs a crafted lab");
}

#[test]
fn iron_goal_is_set_once_at_spawn() {
    let Some(f) = fixture() else { return };
    let mut sim = init_sim(&f.layout.base, &f.cfg, f.p, false, true);
    let set = GotlapMicroAction::SetIronGoal { goal: f.cfg.iron };
    let st = execute(&mut sim, &Progress::default(), set, &f.layout.base, &f.cfg, None).unwrap();
    assert_eq!(st.micro.iron_goal, f.cfg.iron);
    assert_eq!(f.layout.data.target(&st, Metal::Iron), f.cfg.iron);
    assert!(execute(&mut sim, &st, set, &f.layout.base, &f.cfg, None).is_err());
    let too_many = GotlapMicroAction::SetIronGoal { goal: f.cfg.iron + 1 };
    assert!(execute(&mut init_sim(&f.layout.base, &f.cfg, f.p, false, true), &Progress::default(), too_many, &f.layout.base, &f.cfg, None).is_err());
}

#[test]
fn handoff_ready_accepts_running_stone_drills_without_hoarding_later_stone() {
    let Some(f) = fixture() else { return };
    if f.layout.base.stone_slots.is_empty() {
        return;
    }
    let mut sim = init_sim(&f.layout.base, &f.cfg, f.p, false, true);
    let l = &f.layout.base;
    sim.inv.add("coal", 200);
    sim.inv.add("wood", 200);
    sim.inv.add("stone", 0);
    sim.inv.add(RED, RED_PACKS);
    sim.coal_state = Some(CoalLoopState { coal_loop: &l.coal_loops[0], start_tick: 0, taken: vec![0; l.coal_loops[0].drills.len()] });
    sim.inv.add("burner-mining-drill", 20);
    sim.inv.add("stone-furnace", 20);
    for i in 0..f.layout.data.iron_target {
        sim.place_smelter(&l.iron_slots[i], Metal::Iron, 3, "iron", "coal").unwrap();
    }
    for i in 0..f.layout.data.copper_target {
        sim.place_smelter(&l.copper_slots[i], Metal::Copper, 3, "copper", "coal").unwrap();
    }
    let mut st = Progress::default();
    st.micro.power_built = true;
    st.micro.wired = true;
    st.micro.labs_placed = true;
    // Without stone drills built, handoff is not ready when stone_slots is non-empty.
    assert!(!handoff_ready(&sim, f.layout.ctx(), &st, &f.cfg));
    // Once stone drills are built, handoff is ready even with 0 stone in hand (Split 2 harvests them on demand).
    for s in &l.stone_slots {
        sim.stone_drills.push(StoneDrillState::new(s.drill, s.furnace, s.stand, 0, 6000));
    }
    assert_eq!(later_stone(&sim, l, &f.cfg), 0);
    assert!(handoff_ready(&sim, f.layout.ctx(), &st, &f.cfg));
}
