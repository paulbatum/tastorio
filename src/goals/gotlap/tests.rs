use super::*;
use crate::search::SearchOptions;
use crate::blocks::occupied;
use crate::types::{Severity, StepKind};
use std::sync::OnceLock;

struct Fixture {
    p: &'static Prototypes,
    map: SeedMap,
    cfg: GotlapConfig,
    layout: GotlapLayout,
}

fn fixture() -> Option<&'static Fixture> {
    static FIXTURE: OnceLock<Option<Fixture>> = OnceLock::new();
    FIXTURE
        .get_or_init(|| {
            let p = Prototypes::shared().ok()?;
            let map = crate::sites::test_support::seed_map(346705522)?;
            let domain = Gotlap::new(&map, p);
            let cfg = preset_c(domain.candidates()[0]);
            let layout = domain.build_layout(&cfg).expect("preset C layout");
            Some(Fixture { p, map, cfg, layout })
        })
        .as_ref()
}

/// A fixed mid-size factory ("preset C"): 10 labs, 6 red, 5 green and 1 engine assembler, 14 iron and 4 copper
/// smelters, 3 coal loops, assemblers first.
fn preset_c(base: GotlapConfig) -> GotlapConfig {
    GotlapConfig { labs: 10, red: 6, green: 5, engine: 1, gear: 0, cable: 0, assemblers: 12, iron: 14, copper: 4, loops: 3, order: BuildOrder::AmsFirst, ..base }
}

/// The smallest factory of the same family: 8 labs, 5 red, 4 green, 12 iron, 4 copper, 2 loops, assemblers first.
fn preset_a(base: GotlapConfig) -> GotlapConfig {
    GotlapConfig { labs: 8, red: 5, green: 4, engine: 1, gear: 0, cable: 0, assemblers: 10, iron: 12, copper: 4, loops: 2, order: BuildOrder::AmsFirst, ..base }
}

impl Fixture {
    /// Begin at BuildPower with the burner opening's material bill already on hand.
    fn supplied(&self) -> SimState<'_> {
        let mut sim = SimState::new(&self.layout.route_cache, self.p, true, false);
        Gotlap::init_sim(&mut sim, &self.layout, &self.cfg);
        for (item, amount) in [("iron-plate", 500), ("copper-plate", 300), ("stone", 80), ("coal", 400), ("wood", 80)] {
            sim.inv.set(item, amount);
        }
        sim
    }

    fn run<'a>(&'a self, s: &mut SimState<'a>, p: &Progress, task: Task) -> Progress {
        execute_task(s, p, task, &self.layout, &self.cfg).unwrap_or_else(|e| panic!("{task}: {e}"))
    }

    fn automated(&self) -> (SimState<'_>, Progress) {
        let mut s = self.supplied();
        let p = self.run(&mut s, &Progress::default(), Task::BuildPower);
        let p = self.run(&mut s, &p, Task::LoadAutomation);
        (s, p)
    }
}

#[test]
fn task_display_golden() {
    assert_eq!(Task::Open(OpeningTask::MineOre { item: Ore::Coal, count: 24 }).to_string(), "MineOre(item='coal', count=24)");
    assert_eq!(Task::BuildPower.to_string(), "BuildPower()");
    assert_eq!(Task::LoadAutomation.to_string(), "LoadAutomation()");
    assert_eq!(Task::HandRed { batch: 20 }.to_string(), "HandRed(batch=20)");
    assert_eq!(Task::BuildNext.to_string(), "BuildNext()");
    assert_eq!(Task::Cycle { h: Horizon::Long }.to_string(), "Cycle(h=Long)");
    assert_eq!(Task::SmeltSteel.to_string(), "SmeltSteel()");
    assert_eq!(Task::Finish.to_string(), "Finish()");
}

#[test]
fn candidates_and_build_orders() {
    let Some(f) = fixture() else { return };
    let domain = Gotlap::new(&f.map, f.p);
    let candidates = domain.candidates();
    assert!((2..=10).contains(&candidates.len()), "{}", candidates.len());
    // The flow model's best mix is searched with both build orders.
    assert_eq!((candidates[0].order, candidates[1].order), (BuildOrder::LabsFirst, BuildOrder::AmsFirst));
    assert_eq!(GotlapConfig { order: BuildOrder::LabsFirst, ..candidates[1] }, candidates[0]);
    for c in &candidates {
        assert!(domain.build_layout(c).is_ok(), "{c}");
        assert!(c.assemblers >= c.red + c.green + c.engine, "{c}");
        assert!(60. * c.labs as f64 + 77.5 * c.assemblers as f64 <= LOAD_LIMIT * 1800., "{c}");
        assert!(c.iron <= f.layout.sites.iron_slots.len() && c.copper <= f.layout.sites.copper_slots.len());
        let first = build_list(c)[0];
        assert_eq!(first, if c.order == BuildOrder::AmsFirst { Build::Red(c.red as u8) } else { Build::Labs(4) });
        let mut counts = [c.labs0, 0, 0, 0, 6, 2, 1, 0];
        for item in build_list(c) {
            let (i, n) = match item {
                Build::Labs(n) => (0, n),
                Build::Red(n) => (1, n),
                Build::Green(n) => (2, n),
                Build::Engine(n) => (3, n),
                Build::Iron(n) => (4, n),
                Build::Copper(n) => (5, n),
                Build::Loop => (6, 1),
                Build::SteelRow => (7, 1),
                _ => panic!("unexpected expansion {item:?}"),
            };
            assert_ne!(n, 0);
            counts[i] += n as usize;
        }
        assert_eq!(counts, [c.labs, c.red, c.green, c.engine, c.iron, c.copper, c.loops, 1]);
    }
}

#[test]
fn opening_skips_tree_obscured_by_another_canopy() {
    let Some(f) = fixture() else { return };
    let tree_wood = |centre| {
        let i = f.layout.sites.trees.iter().position(|&t| t == centre).unwrap();
        f.layout.tree_wood[i]
    };
    // The runner selects the tree at (17.25, 78.5) when clicking the first trunk.
    assert_eq!(tree_wood(Point::new(16.625, 77.125)), 0);
    assert!(tree_wood(Point::new(21.5, 65.5)) > 0);
}

#[test]
fn opening_skips_rock_obscured_by_tree_canopy() {
    let Ok(p) = Prototypes::shared() else { return };
    let Some(map) = crate::sites::test_support::seed_map(97138427) else { return };
    let domain = Gotlap::new(&map, p);
    let cfg = domain.candidates()[0];
    let layout = domain.build_layout(&cfg).unwrap();
    let shadowed_rock = Point::new(14.6875, 65.9375);
    assert!(map.rocks.iter().any(|rock| Point::new(rock.x, rock.y) == shadowed_rock));
    assert!(!layout.big_rocks.contains(&shadowed_rock));
    assert!(layout.big_rocks.contains(&Point::new(15.75, 63.0)));
}

#[test]
fn opening_chops_remote_dead_trees_outside_poi_grid() {
    let Ok(p) = Prototypes::shared() else { return };
    let Some(map) = crate::sites::test_support::seed_map(1897342061) else { return };
    let domain = Gotlap::new(&map, p);
    let cfg = preset_a(domain.candidates()[0]);
    let layout = domain.build_layout(&cfg).unwrap();
    let mut sim = SimState::new(&layout.route_cache, p, true, false);
    Gotlap::init_sim(&mut sim, &layout, &cfg);
    let mut used_trees = Vec::new();
    for wood in (sim.inv.get("wood")..layout.need_wood).step_by(2) {
        let tree = opening::chop_tree(&mut sim, &layout.base, &used_trees, true).unwrap();
        assert!(!used_trees.contains(&tree));
        assert_eq!(sim.inv.get("wood"), wood + 2);
        assert!(!layout.route_cache.poi.as_ref().unwrap().on_grid(sim.pos));
        used_trees.push(tree);
    }
    let plan = sim.to_plan(SPEC.goal, None);
    assert!(crate::validator::validate_plan(&plan, p, Some(&map)).is_empty());
}

#[test]
fn build_layout_rejects_invalid_lab_and_science_counts() {
    let Some(f) = fixture() else { return };
    for cfg in [
        GotlapConfig { labs0: 0, ..f.cfg },
        GotlapConfig { labs0: 3, ..f.cfg },
        GotlapConfig { labs: 1, ..f.cfg },
        GotlapConfig { red: 0, ..f.cfg },
        GotlapConfig { green: 0, ..f.cfg },
        GotlapConfig { labs: 256, ..f.cfg },
    ] {
        assert!(build_layout(&f.layout.sites, &f.map, f.p, &cfg).is_err(), "{cfg}");
    }
}

#[test]
fn capped_iron_field_finishes_before_power_when_there_is_no_later_expansion() {
    let Some(f) = fixture() else { return };
    let mut sim = f.supplied();
    let mut progress = Progress::default();
    progress.open.wrecks_done = true;
    progress.open.coal_built = true;
    progress.open.stone_built = 2;
    progress.open.copper_built = 2;
    for iron in [5, 6] {
        let cfg = GotlapConfig { iron, ..f.cfg };
        assert!(!build_list(&cfg).iter().any(|build| matches!(build, Build::Iron(_))));
        progress.open.iron_built = iron - 1;
        assert!(!legal_next_tasks(&mut sim, &progress, &f.layout, &cfg).contains(&Task::BuildPower));
        progress.open.iron_built = iron;
        assert!(legal_next_tasks(&mut sim, &progress, &f.layout, &cfg).contains(&Task::BuildPower));
    }
}

#[test]
fn layout_poi_router_covers_static_walk_targets() {
    let Some(f) = fixture() else { return };
    let l = &f.layout;
    let router = l.route_cache.poi.as_deref().expect("layout builds exact routes");
    for stand in [l.power.stand, l.rail.stand, l.steel_row.stand]
        .into_iter()
        .chain(l.cells.iter().map(|c| c.stand))
        .chain(l.coal_loops.iter().map(|c| c.stand))
        .chain(l.iron_slots.iter().chain(&l.copper_slots).chain(&l.stone_slots).map(|s| s.stand))
    {
        assert!(router.poi_index(stand).is_some(), "no POI for {stand:?}");
        let (route, _) = l.route_cache.poi_route(l.sites.spawn, stand).unwrap();
        let mut prev = l.sites.spawn;
        for &pt in route.iter() {
            assert!(l.sites_after.walkable(prev, pt), "blocked walk {prev:?} to {pt:?}");
            prev = pt;
        }
        assert_eq!(prev, stand);
    }
}

#[test]
fn build_power_queues_lab_first_and_seven_techs_after_labs() {
    let Some(f) = fixture() else { return };
    let mut s = f.supplied();
    let p = f.run(&mut s, &Progress::default(), Task::BuildPower);
    assert!(p.power);
    let crafts: Vec<_> = s.steps.iter().filter(|s| s.kind == StepKind::Craft).collect();
    assert_eq!(crafts[0].recipe.as_deref(), Some("lab"));
    assert_eq!(crafts[0].amount, Some(1));
    let first_tech = s.steps.iter().position(|s| s.kind == StepKind::Tech).unwrap();
    assert_eq!(s.steps[..first_tech].iter().filter(|s| s.kind == StepKind::Build && s.item.as_deref() == Some("lab")).count(), 2);
    let techs: Vec<_> = s.steps[first_tech..].iter().map(|s| s.tech.as_deref().unwrap()).collect();
    assert_eq!(techs, ["automation", "logistic-science-pack", "steel-processing", "logistics", "engine", "logistics-2", "railway"]);
    assert_eq!(legal_next_tasks(&mut s, &p, &f.layout, &f.cfg), [Task::LoadAutomation]);
}

#[test]
fn expanded_pair_starts_with_split_fuel() {
    let Some(f) = fixture() else { return };
    let (mut sim, _) = f.automated();
    let coal = sim.inv.get("coal");
    opening::place_smelters(&mut sim, Metal::Iron, &f.layout.iron_slots, 0, 1, 8, false).unwrap();
    let bounds = sim.factory.as_ref().unwrap().smelter_fuel[Metal::Iron as usize][0];
    assert_eq!((bounds.drill.put, bounds.furnace.put), (8, 5));
    assert_eq!(sim.inv.get("coal"), coal - 13);
}

#[test]
fn build_next_am1_no_recipe_before_unlock() {
    let Some(f) = fixture() else { return };
    let (mut s, mut p) = f.automated();
    assert!(s.unlock_tick("assembling-machine-1").is_some());
    assert!(s.unlock_tick("logistic-science-pack").is_none());
    p.next_build = f.layout.builds.iter().position(|b| matches!(b, Build::Green(_))).unwrap();
    let start = s.steps.len();
    f.run(&mut s, &p, Task::BuildNext);
    let crafters = &s.factory.as_ref().unwrap().crafters;
    assert_eq!(crafters.len(), f.cfg.green);
    assert!(crafters.iter().all(|c| c.role == "green" && c.recipe.is_none()));
    assert!(!s.steps[start..].iter().any(|s| s.kind == StepKind::Recipe));
}

#[test]
fn cycle_puts_within_caps_takes_without_amount() {
    let Some(f) = fixture() else { return };
    let (mut s, p) = f.automated();
    let mut p = f.run(&mut s, &p, Task::BuildNext);
    s.inv.set("iron-gear-wheel", 150);
    let start = s.steps.len();
    p = f.run(&mut s, &p, Task::Cycle { h: Horizon::Short });
    let last = s.factory.as_ref().unwrap().crafters.iter().map(|c| c.run_end).max().unwrap();
    s.wait_until(last + TAKE_MARGIN, "Wait for science");
    f.run(&mut s, &p, Task::Cycle { h: Horizon::Short });
    let steps = &s.steps[start..];
    let takes: Vec<_> = steps.iter().filter(|s| s.kind == StepKind::Take && s.item.as_deref() == Some("automation-science-pack")).collect();
    assert!(!takes.is_empty());
    assert!(takes.iter().all(|s| s.amount.is_none()));
    let inputs: Vec<_> = steps.iter().filter(|s| s.kind == StepKind::Put && s.inventory.as_deref() == Some("input")).collect();
    assert!(!inputs.is_empty());
    for step in inputs {
        let stack = f.p.items[step.item.as_deref().unwrap()].stack_size;
        assert!((1..=stack).contains(&step.amount.unwrap()));
    }
}

#[test]
fn finish_rails_odd_loco_at_joint_stand_off_footprint() {
    let Some(f) = fixture() else { return };
    let (mut s, mut p) = f.automated();
    // All lab research is complete. Install just the engine AM1 and supply the finished tail bill.
    let research = s.factory.as_mut().unwrap().research.as_mut().unwrap();
    research.done.fill(Some(s.tick));
    research.head = research.techs.len();
    p.next_build = f.layout.builds.iter().position(|b| matches!(b, Build::Engine(_))).unwrap();
    let p = f.run(&mut s, &p, Task::BuildNext);
    for (item, n) in [("engine-unit", 20), ("steel-plate", 31), ("electronic-circuit", 10)] {
        s.inv.set(item, n);
    }
    let start = s.steps.len();
    let p = f.run(&mut s, &p, Task::Finish);
    assert!(p.done);
    let placements: Vec<_> = s.steps[start..].iter().filter(|s| s.kind == StepKind::Build).collect();
    assert_eq!(placements.len(), 3);
    let pos = |step: &Step| Point::new(step.x.unwrap(), step.y.unwrap());
    let a = pos(placements[0]);
    let b = pos(placements[1]);
    for (r, planned) in placements[..2].iter().zip(&f.layout.rail.rails) {
        assert_eq!(pos(r), planned.position);
        for coord in [r.x.unwrap(), r.y.unwrap()] {
            assert_eq!(coord.rem_euclid(2.), 1.);
        }
    }
    assert_eq!(placements[2].item.as_deref(), Some("locomotive"));
    assert_eq!(pos(placements[2]), Point::new((a.x + b.x) / 2., (a.y + b.y) / 2.));
    assert_eq!(s.pos, f.layout.rail.stand);
    assert!(!occupied([&f.layout.rail.loco], f.p).contains(&Tile::containing(s.pos)));
}

#[test]
fn search_estimate_matches_exact_replay() {
    let Some(f) = fixture() else { return };
    let domain = Gotlap::new(&f.map, f.p);
    let opts = SearchOptions { max_depth: 150, ..SearchOptions::new(4) };
    let result = search::search_config(&domain, f.p, &preset_a(f.cfg), &opts).expect("feasible schedule");
    let exact = search::exact_replay_ticks(&result, f.p).expect("exact replay");
    assert!((exact - result.est_ticks).abs() * 100 <= 2 * exact, "est {} vs exact {exact}", result.est_ticks);
}

#[test]
#[ignore = "full candidate search over a cached corpus map"]
fn end_to_end_346705522_validates() {
    let Some(f) = fixture() else { return };
    let (_, plan) = build_gotlap_plan(&f.map, f.p, 4, None, false).unwrap();
    let errors: Vec<_> =
        crate::validator::validate_plan(&plan, f.p, Some(&f.map)).into_iter().filter(|d| d.severity == Severity::Error).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

/// Includes the final restanding and POI connectivity checks after all blocks have been reserved.
#[test]
#[ignore = "release-mode sweep over cached seed maps"]
fn preset_c_service_layout_sweep() {
    use crate::bench::{EDGE_CASE_SEEDS, STRESS_SEEDS};
    let Ok(p) = Prototypes::shared() else { return };
    for seed in STRESS_SEEDS.into_iter().chain(EDGE_CASE_SEEDS.iter().copied()) {
        let Some(map) = crate::sites::test_support::seed_map(seed) else {
            continue;
        };
        let domain = Gotlap::new(&map, p);
        let cfg = preset_c(domain.candidates()[0]);
        let layout = domain.build_layout(&cfg);
        println!("{seed}: {:?}", layout.as_ref().map(|_| ()));
        assert!(layout.is_ok(), "seed {seed}: {:?}", layout.err());
    }
}

#[test]
fn planner_kind_names_the_winning_search() {
    let micro = Task::Micro(micro::GotlapMicroAction::ChopTree);
    let post = Task::PostMicro(post_micro::GotlapPostAction::HarvestCoalLoop { idx: 0 });
    assert_eq!(planner_kind(&[micro, post, Task::Finish]), "split2");
    assert_eq!(planner_kind(&[micro, Task::BuildNext, Task::Finish]), "legacy-post");
    assert_eq!(planner_kind(&[Task::BuildPower, Task::Finish]), "macro");
    assert_eq!(opening_kind(&[micro, post, Task::Finish]), "split1");
    assert_eq!(opening_kind(&[Task::BuildPower, Task::LoadAutomation, post]), "macro");
    assert_eq!(planner_kind(&[Task::BuildPower, Task::LoadAutomation, post]), "split2");
}
