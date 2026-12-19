use super::*;
use crate::goals::opening;
use crate::types::Severity;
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

/// A fixed mid-size factory: 10 labs, 12 assemblers, 14 iron and 4 copper smelters, 3 coal loops.
fn preset_c(base: GotlapConfig) -> GotlapConfig {
    GotlapConfig { labs: 10, assemblers: 12, iron: 14, copper: 4, loops: 3, ..base }
}

/// A smaller factory: 8 labs, 10 assemblers, 12 iron and 4 copper smelters, 2 coal loops.
fn preset_a(base: GotlapConfig) -> GotlapConfig {
    GotlapConfig { labs: 8, assemblers: 10, iron: 12, copper: 4, loops: 2, ..base }
}

#[test]
fn candidates_are_unique_and_respect_power_and_slots() {
    let Some(f) = fixture() else { return };
    let domain = Gotlap::new(&f.map, f.p);
    let candidates = domain.candidates();
    assert!((2..=9).contains(&candidates.len()), "{}", candidates.len());
    for (i, c) in candidates.iter().enumerate() {
        assert!(!candidates[..i].contains(c), "duplicate candidate {c}");
        assert!(domain.build_layout(c).is_ok(), "{c}");
        assert!(c.assemblers >= 2 && c.labs >= c.labs0, "{c}");
        assert!(60. * c.labs as f64 + 77.5 * c.assemblers as f64 <= LOAD_LIMIT * 1800., "{c}");
        assert!(c.iron <= f.layout.sites.iron_slots.len() && c.copper <= f.layout.sites.copper_slots.len());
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
fn build_layout_rejects_invalid_lab_and_assembler_counts() {
    let Some(f) = fixture() else { return };
    for cfg in [
        GotlapConfig { labs0: 0, ..f.cfg },
        GotlapConfig { labs0: 3, ..f.cfg },
        GotlapConfig { labs: 1, ..f.cfg },
        GotlapConfig { assemblers: 1, ..f.cfg },
        GotlapConfig { labs: 256, ..f.cfg },
    ] {
        assert!(build_layout(&f.layout.sites, &f.map, f.p, &cfg).is_err(), "{cfg}");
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
fn expanded_pair_starts_with_split_fuel() {
    let Some(f) = fixture() else { return };
    let mut sim = SimState::new(&f.layout.route_cache, f.p, true, false);
    Gotlap::init_sim(&mut sim, &f.layout, &f.cfg);
    sim.factory.as_mut().unwrap().power = Some(crate::sim::PowerState {
        capacity_kw: 1800.,
        load_kw: 0.,
        chest: f.layout.power.chains[0].chest.position,
        boiler: f.layout.power.chains[0].boiler.position,
        coal_in: 100,
        chest_put: 90,
        committed_kj: 0.,
        drain_horizon: VERIFY_TICKS,
    });
    for (item, amount) in [("iron-plate", 200), ("stone", 40), ("coal", 100)] {
        sim.inv.set(item, amount);
    }
    let coal = sim.inv.get("coal");
    opening::place_smelters(&mut sim, Metal::Iron, &f.layout.iron_slots, 0, 1, 8, false).unwrap();
    let bounds = sim.factory.as_ref().unwrap().smelter_fuel[Metal::Iron as usize][0];
    assert_eq!((bounds.drill.put, bounds.furnace.put), (8, 5));
    assert_eq!(sim.inv.get("coal"), coal - 13);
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
