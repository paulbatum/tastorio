//! Resource targets, reachable stands and exact routes shared by the schedule domains.
use std::sync::Arc;

use crate::goals::opening::{approach, find_handmine_ore, loot_point, ore_ok, reachable_with, safe_stand, tiles_fingerprint};
use crate::sim::RouteCache;
use crate::sites::{PoiRouter, dist};
use crate::types::{DrillFurnaceSlot, Point, Prototypes, SeedMap, Sites, Tile, Wreck};
use rustc_hash::{FxHashMap, FxHashSet};

/// Grid margin (tiles) around the layout's points of interest for its [`PoiRouter`].
pub const POI_MARGIN: i32 = 24;

#[derive(Debug)]
pub struct BaseLayout {
    pub sites: Arc<Sites>,
    pub sites_after: Arc<Sites>,
    /// Routes over `sites`, with `sites_after` as the static (all-buildings) map.
    pub route_cache: RouteCache,
    pub iron_slots: Vec<DrillFurnaceSlot>,
    pub copper_slots: Vec<DrillFurnaceSlot>,
    pub stone_slots: Vec<DrillFurnaceSlot>,
    pub iron_wrecks: Vec<Wreck>,
    pub huge_rocks: Vec<Point>,
    pub big_rocks: Vec<Point>,
    /// (stand, ore_tile) for early iron hand-mining.
    pub handmine_ore: Option<(Point, Point)>,
    /// (stand, ore_tile) for opening coal without huge rocks.
    pub handmine_coal: Option<(Point, Point)>,
    /// (stand, ore_tile) for stone without rocks.
    pub handmine_stone: Option<(Point, Point)>,
    /// Wood each of `sites.trees` yields when chopped (0 if unknown).
    pub tree_wood: Vec<i64>,
    /// Tiles connected to spawn on foot once every planned building stands (empty: unknown, skip the check).
    pub spawn_reach: FxHashSet<Tile>,
}

fn nearest_ore(seed_map: &SeedMap, ore: &str, origin: Point, occupied_tiles: &FxHashSet<Tile>) -> Option<Point> {
    let mut best: Option<(f64, Point)> = None;
    for r in &seed_map.resources {
        if r.name != ore || !ore_ok(r.amount) {
            continue;
        }
        let t = Tile::containing(Point::new(r.x, r.y));
        if occupied_tiles.contains(&t) {
            continue;
        }
        let c = t.centre();
        let d = dist(c, origin);
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c)
}

pub(crate) fn is_big_rock(name: &str) -> bool {
    name == "big-rock" || name == "big-sand-rock"
}

/// Build the shared opening layout. The first stand belongs to the initial coal loop.
pub fn build_base_layout(
    sites: &Arc<Sites>,
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    avoid: &FxHashSet<Tile>,
    stands: &[Point],
    slot_sets: [&[DrillFurnaceSlot]; 3],
    extra_bounds: &[Point],
) -> BaseLayout {
    let [iron_slots, copper_slots, stone_slots] = slot_sets;
    let mut after = (**sites).clone();
    after.walk_blocked.extend(avoid.iter().copied());
    let sites_after = Arc::new(after);
    let speed = prototypes.character.running_speed;
    let stone_near = nearest_ore(seed_map, "stone", sites.spawn, avoid);

    let iron_wrecks: Vec<Wreck> = sites.wrecks.iter().filter(|w| w.items.get("iron-plate").copied().unwrap_or(0) > 0).cloned().collect();
    // Search walks to rocks are timed on the exact router, but still drop rocks terrain makes unreachable.
    let fp = tiles_fingerprint(&sites.walk_blocked);
    let first4 = &sites.huge_rocks[..sites.huge_rocks.len().min(4)];
    let mut huge_rocks: Vec<Point> =
        first4.iter().copied().filter(|&r| dist(r, sites.spawn) <= 85.0 && reachable_with(sites, fp, r)).collect();
    if huge_rocks.is_empty() {
        huge_rocks = first4.iter().copied().filter(|&r| reachable_with(sites, fp, r)).take(1).collect();
    }
    let mut big_near: Vec<Point> = seed_map
        .rocks
        .iter()
        .filter(|r| is_big_rock(&r.name))
        .map(|r| Point::new(r.x, r.y))
        .filter(|&p| dist(p, sites.spawn) <= 85.0)
        .collect();
    big_near.sort_by(|a, b| dist(*a, sites.spawn).total_cmp(&dist(*b, sites.spawn)));
    let big_rocks: Vec<Point> = big_near.into_iter().filter(|&r| reachable_with(sites, fp, r)).take(10).collect();

    // One walk grid over sites_after covering every static point of interest (restanded stands stay within
    // reach of their drills, so well inside the margin).
    let mut bounds = vec![sites.spawn];
    bounds.extend_from_slice(stands);
    for s in iron_slots.iter().chain(copper_slots).chain(stone_slots) {
        bounds.extend([s.stand, s.drill, s.furnace]);
    }
    bounds.extend(iron_wrecks.iter().map(|w| w.position));
    bounds.extend(huge_rocks.iter().chain(&big_rocks).copied());
    bounds.extend(stone_near);
    bounds.extend_from_slice(extra_bounds);
    let grid = PoiRouter::grid(|t| sites_after.walk_blocked.contains(&t), &bounds, POI_MARGIN, speed);
    let reach = grid.connected_walkable_from(sites.spawn);
    // A blocked spawn leaves `reach` empty; then skip connectivity filtering rather than reject every stand.
    let reach_filter = (!reach.is_empty()).then_some(&reach);

    let restand = |slots: &[DrillFurnaceSlot]| -> Vec<DrillFurnaceSlot> {
        slots
            .iter()
            .map(|s| match reach_filter {
                Some(r) => DrillFurnaceSlot { stand: safe_stand(&sites_after, r, s, prototypes), ..s.clone() },
                None => s.clone(),
            })
            .collect()
    };
    let iron_slots = restand(iron_slots);
    let copper_slots = restand(copper_slots);
    let stone_slots = restand(stone_slots);
    let handmine = |ore: &str, near: Point| find_handmine_ore(&sites_after, seed_map, ore, near, avoid, reach_filter, prototypes);
    let handmine_ore = handmine("iron-ore", iron_slots[0].stand);
    let handmine_coal = handmine("coal", stands[0]);
    let handmine_stone = stone_near.and_then(|near| handmine("stone", near));

    // Exact routes between the static walk targets `execute_task` uses.
    let mut pois = vec![sites.spawn];
    pois.extend_from_slice(stands);
    pois.extend(iron_slots.iter().chain(&copper_slots).chain(&stone_slots).map(|s| s.stand));
    pois.extend(iron_wrecks.iter().filter_map(|w| loot_point(sites, w, iron_slots[0].stand, prototypes).ok()));
    pois.extend(huge_rocks.iter().chain(&big_rocks).filter_map(|&r| approach(sites, r).ok()));
    pois.extend([handmine_ore, handmine_coal, handmine_stone].into_iter().flatten().map(|(stand, _)| stand));
    let mut seen = FxHashSet::default();
    pois.retain(|&p| {
        grid.on_grid(p)
            && sites_after.clear(p)
            && reach_filter.is_none_or(|r| r.contains(&Tile::containing(p)))
            && seen.insert((p.x.to_bits(), p.y.to_bits()))
    });
    let router = Arc::new(grid.with_pois(&pois));
    let route_cache = RouteCache::new(sites.clone(), Some(sites_after.clone()), speed).with_poi_router(router);
    let tree_names: FxHashMap<(u64, u64), &str> =
        seed_map.trees.iter().map(|t| ((t.x.to_bits(), t.y.to_bits()), t.name.as_str())).collect();
    let tree_wood = sites
        .trees
        .iter()
        .map(|t| {
            let Some(e) = tree_names.get(&(t.x.to_bits(), t.y.to_bits())).and_then(|n| prototypes.entities.get(*n)) else {
                return 0;
            };
            e.minable_results.iter().filter(|(item, _)| item == "wood").map(|(_, n)| n.floor() as i64).sum()
        })
        .collect();

    BaseLayout {
        sites: sites.clone(),
        sites_after,
        route_cache,
        iron_slots,
        copper_slots,
        stone_slots,
        iron_wrecks,
        huge_rocks,
        big_rocks,
        handmine_ore,
        handmine_coal,
        handmine_stone,
        tree_wood,
        spawn_reach: reach,
    }
}
