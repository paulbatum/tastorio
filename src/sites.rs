//! Extracting `Sites` (slots, obstacles, routing) from a `SeedMap`.
//!
//! Obstacles (water, trees, rocks, cliffs, and the freeplay crash site) are rasterised
//! into sets of blocked tiles, so every placement check is a handful of set lookups. Drill positions are tile
//! corners: a 2x2 entity at `(dx, dy)` covers tiles `dx-1..dx` by `dy-1..dy`.
//!
//! Orderings (sorts, heaps, `min`) are fully deterministic, ties included, so the same seed map always yields the same
//! sites.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::f64::consts::PI;
use std::fmt;
use std::sync::{Arc, OnceLock};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::types::{Box2D, DrillFurnaceSlot, DrillSlot, Point, Prototypes, SeedMap, Sites, Tile, Wreck};

/// Freeplay and the runner create the crash site here; its debris flies out WSW along `DEBRIS_ANGLE`.
pub const CRASH_SITE: Point = Point::new(-5.0, -6.0);
pub const CRASH_SITE_RADIUS: f64 = 10.0;
/// Factorio orientation 0.70 -> `(0.70 - 0.25) * 2pi` radians.
pub const DEBRIS_ANGLE: f64 = (0.70 - 0.25) * 2.0 * PI;
pub const DEBRIS_RANGE: (f64, f64) = (8.0, 50.0);
pub const SLOTS_PER_RESOURCE: usize = 16;
/// Half-width of the box a standing or walking character needs clear.
pub const CHARACTER_HALF: f64 = 0.25;
/// Collision box of every cliff.
pub const CLIFF_BOX: Box2D = Box2D::new(-1.0, -1.0, 1.0, 1.0);
/// Default runner walking speed in tiles per tick.
pub const WALK_SPEED: f64 = 0.15;
const UNIT_BOX: Box2D = Box2D::new(-0.5, -0.5, 0.5, 0.5);
/// Direction name -> offset from drill to the furnace that receives its output (in tie-breaking order for the stable sort by distance).
const FURNACE_OFFSETS: [(crate::types::Direction, (f64, f64)); 4] = [
    (crate::types::Direction::South, (0.0, 2.0)),
    (crate::types::Direction::East, (2.0, 0.0)),
    (crate::types::Direction::North, (0.0, -2.0)),
    (crate::types::Direction::West, (-2.0, 0.0)),
];

// ---------------------------------------------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------------------------------------------

/// `math.dist` for points.
#[inline]
pub fn dist(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

/// Lexicographic total order on `(f64, Point)` keys: the float, then `x`, then `y`.
#[inline]
pub(crate) fn cmp_key(a: (f64, Point), b: (f64, Point)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.x.total_cmp(&b.1.x)).then(a.1.y.total_cmp(&b.1.y))
}

#[inline]
pub(crate) fn cmp_point(a: Point, b: Point) -> Ordering {
    a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y))
}

/// `b` translated to `p`.
#[inline]
pub fn at(b: Box2D, p: Point) -> Box2D {
    Box2D::new(b.left_top.x + p.x, b.left_top.y + p.y, b.right_bottom.x + p.x, b.right_bottom.y + p.y)
}

/// Tiles overlapped by `b`, x-major (outer loop over x).
pub fn box_tiles(b: Box2D) -> Vec<Tile> {
    let (x0, x1) = (b.left_top.x.floor() as i32, b.right_bottom.x.ceil() as i32);
    let (y0, y1) = (b.left_top.y.floor() as i32, b.right_bottom.y.ceil() as i32);
    let mut tiles = Vec::with_capacity(((x1 - x0).max(0) * (y1 - y0).max(0)) as usize);
    for x in x0..x1 {
        for y in y0..y1 {
            tiles.push(Tile::new(x, y));
        }
    }
    tiles
}

/// The four tiles of a 2x2 entity at the tile corner `position` (coordinates truncated toward zero).
pub fn footprint(position: Point) -> [Tile; 4] {
    let (x, y) = (position.x as i32, position.y as i32);
    [Tile::new(x - 1, y - 1), Tile::new(x, y - 1), Tile::new(x - 1, y), Tile::new(x, y)]
}

/// The runner's walk: diagonally until one axis lines up with `end`, then straight.
pub fn walk_path(start: Point, end: Point) -> [Point; 3] {
    let (dx, dy) = (end.x - start.x, end.y - start.y);
    let m = dx.abs().min(dy.abs());
    [start, Point::new(start.x + m.copysign(dx), start.y + m.copysign(dy)), end]
}

/// Exact ticks for the runner's diagonal-then-straight walk from `start` to `end`.
pub fn walk_ticks(start: Point, end: Point, speed: f64) -> i64 {
    let (dx, dy) = ((end.x - start.x).abs(), (end.y - start.y).abs());
    let d = dx.min(dy) * 2f64.sqrt() + (dx - dy).abs();
    (d / speed).ceil() as i64
}

/// Total ticks to walk `start` then each waypoint of `path` in turn.
pub fn path_ticks(start: Point, path: &[Point], speed: f64) -> i64 {
    let mut prev = start;
    path.iter()
        .map(|&p| {
            let t = walk_ticks(prev, p, speed);
            prev = p;
            t
        })
        .sum()
}

pub fn in_crash_site(point: Point) -> bool {
    let (dx, dy) = (point.x - CRASH_SITE.x, point.y - CRASH_SITE.y);
    let along = dx * DEBRIS_ANGLE.cos() + dy * DEBRIS_ANGLE.sin();
    let across = (dy * DEBRIS_ANGLE.cos() - dx * DEBRIS_ANGLE.sin()).abs();
    dx.hypot(dy) <= CRASH_SITE_RADIUS
        || (DEBRIS_RANGE.0 <= along && along <= DEBRIS_RANGE.1 && across <= 2.0 + 0.1 * along)
}

// ---------------------------------------------------------------------------------------------------------------
// Walking: clear / walkable / route over one or more layers of blocked tiles
// ---------------------------------------------------------------------------------------------------------------

/// No clear walk exists between two points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoRoute {
    pub start: Point,
    pub end: Point,
}

impl fmt::Display for NoRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no clear walk from ({}, {}) to ({}, {})", self.start.x, self.start.y, self.end.x, self.end.y)
    }
}

impl std::error::Error for NoRoute {}

/// A walk-blocked tile set made of borrowed layers (their union), so callers can add temporary obstacles
/// without cloning `Sites::walk_blocked`.
#[derive(Debug, Clone)]
pub struct WalkMap<'a> {
    layers: Vec<&'a FxHashSet<Tile>>,
}

impl<'a> WalkMap<'a> {
    pub fn new(layers: Vec<&'a FxHashSet<Tile>>) -> Self {
        Self { layers }
    }

    #[inline]
    pub fn blocked(&self, tile: Tile) -> bool {
        self.layers.iter().any(|layer| layer.contains(&tile))
    }

    /// Whether a character fits at `point`.
    pub fn clear(&self, point: Point) -> bool {
        point_clear(point, |t| self.blocked(t))
    }

    /// Whether the runner's walk from `start` to `end` (see `walk_path`) stays clear.
    pub fn walkable(&self, start: Point, end: Point) -> bool {
        path_walkable(start, end, |t| self.blocked(t))
    }

    /// Walk targets from `start` to `end`: direct if clear, else a 1-waypoint detour, else smoothed A*.
    pub fn route(&self, start: Point, end: Point) -> Result<Vec<Point>, NoRoute> {
        if self.walkable(start, end) {
            return Ok(vec![end]);
        }
        let xs = ((start.x.min(end.x)).floor() as i32 - 24..(start.x.max(end.x)).ceil() as i32 + 25).step_by(2);
        let ys: Vec<i32> = ((start.y.min(end.y)).floor() as i32 - 24..(start.y.max(end.y)).ceil() as i32 + 25)
            .step_by(2)
            .collect();
        let mut detours: Vec<(f64, Point)> = xs
            .flat_map(|x| ys.iter().map(move |&y| Point::new(x as f64 + 0.5, y as f64 + 0.5)))
            .map(|w| (dist(start, w) + dist(w, end), w))
            .collect();
        detours.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable
        for &(_, w) in &detours {
            if self.clear(w) && self.walkable(start, w) && self.walkable(w, end) {
                return Ok(vec![w, end]);
            }
        }
        self.astar_route(start, end, 2).or_else(|_| self.astar_route(start, end, 1))
    }

    /// Multi-waypoint A* on a coarse grid, smoothed with `walkable` line-of-sight.
    fn astar_route(&self, start: Point, end: Point, step: i32) -> Result<Vec<Point>, NoRoute> {
        let s = step as f64;
        let snap = |p: Point| {
            Point::new((p.x / s).round_ties_even() * s + 0.5, (p.y / s).round_ties_even() * s + 0.5)
        };
        let nearest_clear = |pt: Point, origin: Point| -> Point {
            if self.clear(pt) && self.walkable(origin, pt) {
                return pt;
            }
            for r in 1..6 {
                for dx in -r..=r {
                    for dy in -r..=r {
                        let cand = Point::new(pt.x + (dx * step) as f64, pt.y + (dy * step) as f64);
                        if self.clear(cand) && self.walkable(origin, cand) {
                            return cand;
                        }
                    }
                }
            }
            pt
        };
        let s_node = nearest_clear(snap(start), start);
        let g_node = nearest_clear(snap(end), end);
        let (min_x, max_x) = (start.x.min(end.x) - 48.0, start.x.max(end.x) + 48.0);
        let (min_y, max_y) = (start.y.min(end.y) - 48.0, start.y.max(end.y) + 48.0);

        // Nodes are keyed by their integer offset from s_node in units of `step` (exact; avoids float keys).
        let key = |p: Point| (((p.x - s_node.x) / s).round() as i32, ((p.y - s_node.y) / s).round() as i32);
        let mut heap = BinaryHeap::new();
        heap.push(HeapEntry { f: dist(s_node, g_node), g: 0.0, p: s_node });
        let mut came: FxHashMap<(i32, i32), Option<Point>> = FxHashMap::default();
        let mut g_cost: FxHashMap<(i32, i32), f64> = FxHashMap::default();
        came.insert(key(s_node), None);
        g_cost.insert(key(s_node), 0.0);
        while let Some(HeapEntry { g: cost, p: cur, .. }) = heap.pop() {
            if cur == g_node || self.walkable(cur, end) {
                let mut raw = vec![end];
                let mut node = Some(cur);
                while let Some(n) = node {
                    raw.push(n);
                    node = came[&key(n)];
                }
                raw.push(start);
                raw.reverse();
                return Ok(self.smooth(&raw));
            }
            if cost > *g_cost.get(&key(cur)).unwrap_or(&f64::INFINITY) {
                continue;
            }
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (ox, oy) = ((dx * step) as f64, (dy * step) as f64);
                    let nxt = Point::new(cur.x + ox, cur.y + oy);
                    if !(min_x <= nxt.x && nxt.x <= max_x && min_y <= nxt.y && nxt.y <= max_y) {
                        continue;
                    }
                    let nc = cost + ox.hypot(oy);
                    let k = key(nxt);
                    if nc < *g_cost.get(&k).unwrap_or(&f64::INFINITY) && self.clear(nxt) && self.walkable(cur, nxt) {
                        g_cost.insert(k, nc);
                        came.insert(k, Some(cur));
                        heap.push(HeapEntry { f: nc + dist(nxt, g_node), g: nc, p: nxt });
                    }
                }
            }
        }
        Err(NoRoute { start, end })
    }

    /// Greedy line-of-sight smoothing of `raw` (which starts at the walker's position); returns targets after it.
    fn smooth(&self, raw: &[Point]) -> Vec<Point> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < raw.len() {
            let mut j = raw.len() - 1;
            while j > i + 1 && !self.walkable(raw[i], raw[j]) {
                j -= 1;
            }
            out.push(raw[j]);
            i = j;
        }
        out
    }
}

/// Min-heap entry ordered lexicographically by `(f, g, x, y)`.
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    f: f64,
    g: f64,
    p: Point,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for a min-heap.
        other.f.total_cmp(&self.f).then(other.g.total_cmp(&self.g)).then(cmp_point(other.p, self.p))
    }
}

#[inline]
pub(crate) fn point_clear(point: Point, blocked: impl Fn(Tile) -> bool) -> bool {
    for dx in [-CHARACTER_HALF, CHARACTER_HALF] {
        for dy in [-CHARACTER_HALF, CHARACTER_HALF] {
            if blocked(Tile::new((point.x + dx).floor() as i32, (point.y + dy).floor() as i32)) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn path_walkable(start: Point, end: Point, blocked: impl Fn(Tile) -> bool) -> bool {
    let path = walk_path(start, end);
    for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        let samples = ((dist(a, b) / 0.25).ceil() as i64).max(1);
        for i in 0..=samples {
            let (fi, fs) = (i as f64, samples as f64);
            let p = Point::new(a.x + (b.x - a.x) * fi / fs, a.y + (b.y - a.y) * fi / fs);
            if !point_clear(p, &blocked) {
                return false;
            }
        }
    }
    true
}

impl Sites {
    /// The walk map of this site's own obstacles.
    pub fn walk_map(&self) -> WalkMap<'_> {
        WalkMap::new(vec![&self.walk_blocked])
    }

    /// Whether a character fits at `point`.
    pub fn clear(&self, point: Point) -> bool {
        point_clear(point, |t| self.walk_blocked.contains(&t))
    }

    /// Whether the runner's walk from `start` to `end` (see `walk_path`) stays clear.
    pub fn walkable(&self, start: Point, end: Point) -> bool {
        path_walkable(start, end, |t| self.walk_blocked.contains(&t))
    }

    /// Walk targets from `start` to `end`: direct if clear, else a 1-waypoint detour, else smoothed A*.
    pub fn route(&self, start: Point, end: Point) -> Result<Vec<Point>, NoRoute> {
        self.walk_map().route(start, end)
    }

    /// Ticks to walk the route from `start` to `end` along [`Sites::route`].
    pub fn route_ticks(&self, start: Point, end: Point, speed: f64) -> Result<i64, NoRoute> {
        Ok(path_ticks(start, &self.route(start, end)?, speed))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// extract_sites
// ---------------------------------------------------------------------------------------------------------------

/// `(build_blocked, walk_blocked)` from water, trees, rocks, and cliffs. Trees also block their selection box
/// for building so a tree canopy never shadows a built machine.
fn terrain(seed_map: &SeedMap, prototypes: &Prototypes) -> (FxHashSet<Tile>, FxHashSet<Tile>) {
    let mut walk: FxHashSet<Tile> = seed_map.water_tiles.iter().map(|t| Tile::new(t.x, t.y)).collect();
    let mut build = walk.clone();
    for row in &seed_map.trees {
        let pos = Point::new(row.x, row.y);
        let entity = prototypes.entities.get(&row.name);
        let col = entity.map_or(UNIT_BOX, |e| e.collision_box);
        let sel = entity.map_or(col, |e| e.selection_box);
        let tiles = box_tiles(at(col, pos));
        walk.extend(tiles.iter().copied());
        build.extend(tiles);
        build.extend(box_tiles(at(sel, pos)));
    }
    for row in &seed_map.rocks {
        let col = prototypes.entities.get(&row.name).map_or(UNIT_BOX, |e| e.collision_box);
        let tiles = box_tiles(at(col, Point::new(row.x, row.y)));
        walk.extend(tiles.iter().copied());
        build.extend(tiles);
    }
    for row in &seed_map.cliffs {
        let tiles = box_tiles(at(CLIFF_BOX, Point::new(row.x, row.y)));
        walk.extend(tiles.iter().copied());
        build.extend(tiles);
    }
    (build, walk)
}

/// Tiles of the whole crash site (radius and debris corridor), and those a character cannot cross.
pub fn crash_site_tiles(prototypes: &Prototypes) -> (FxHashSet<Tile>, FxHashSet<Tile>) {
    let reach = DEBRIS_RANGE.1 + 2.0 + 0.1 * DEBRIS_RANGE.1;
    let mut zone = FxHashSet::default();
    for x in (CRASH_SITE.x - reach).floor() as i32..(CRASH_SITE.x + reach).ceil() as i32 + 1 {
        for y in (CRASH_SITE.y - reach).floor() as i32..(CRASH_SITE.y + reach).ceil() as i32 + 1 {
            if in_crash_site(Tile::new(x, y).centre()) {
                zone.insert(Tile::new(x, y));
            }
        }
    }
    let ship_box = prototypes.entities.get("crash-site-spaceship").map_or(Box2D::EMPTY, |e| e.collision_box);
    let mut walk: FxHashSet<Tile> = box_tiles(at(ship_box, CRASH_SITE)).into_iter().collect();
    walk.extend(zone.iter().copied().filter(|t| dist(t.centre(), CRASH_SITE) > CRASH_SITE_RADIUS));
    (zone, walk)
}

/// The clear tile centre bordering `tiles` that is closest to spawn.
fn stand_for(tiles: &[Tile], blocked: &FxHashSet<Tile>, spawn: Point) -> Option<Point> {
    let min_x = tiles.iter().map(|t| t.x).min()?;
    let max_x = tiles.iter().map(|t| t.x).max()?;
    let min_y = tiles.iter().map(|t| t.y).min()?;
    let max_y = tiles.iter().map(|t| t.y).max()?;
    let mut best: Option<(f64, Point)> = None;
    for x in min_x - 1..max_x + 2 {
        for y in min_y - 1..max_y + 2 {
            let t = Tile::new(x, y);
            if blocked.contains(&t) || tiles.contains(&t) {
                continue;
            }
            let d = dist(t.centre(), spawn);
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, t.centre()));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Drill corner positions covering any of `tiles`, roughly nearest to spawn first.
fn drills_nearest_first(tiles: &[Tile], spawn: Point) -> impl Iterator<Item = Tile> {
    #[derive(PartialEq)]
    struct Entry(f64, i32, i32);
    impl Eq for Entry {}
    impl PartialOrd for Entry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Entry {
        fn cmp(&self, o: &Self) -> Ordering {
            o.0.total_cmp(&self.0).then(o.1.cmp(&self.1)).then(o.2.cmp(&self.2))
        }
    }
    let mut heap: BinaryHeap<Entry> = tiles
        .iter()
        .map(|t| {
            let (dx, dy) = (t.x as f64 + 0.5 - spawn.x, t.y as f64 + 0.5 - spawn.y);
            Entry(dx.powi(2) + dy.powi(2), t.x, t.y)
        })
        .collect();
    let mut seen: FxHashSet<Tile> = FxHashSet::default();
    let mut pending: VecDeque<Tile> = VecDeque::new();
    std::iter::from_fn(move || {
        loop {
            if let Some(t) = pending.pop_front() {
                return Some(t);
            }
            let Entry(_, x, y) = heap.pop()?;
            let mut corners: Vec<Tile> = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                .into_iter()
                .map(|(x, y)| Tile::new(x, y))
                .filter(|c| seen.insert(*c))
                .collect();
            corners.sort_by(|a, b| {
                let pa = Point::new(a.x as f64, a.y as f64);
                let pb = Point::new(b.x as f64, b.y as f64);
                dist(pa, spawn).total_cmp(&dist(pb, spawn)).then(a.cmp(b))
            });
            pending.extend(corners);
        }
    })
}

enum SlotFound {
    Drill(DrillSlot),
    Furnace(DrillFurnaceSlot),
}

struct OreIndex<'a> {
    resources: &'a FxHashMap<Tile, &'a str>,
    amounts: &'a FxHashMap<Tile, i64>,
}

/// The slot for a drill at `drill` with the furnace (if any) nearest spawn, and the tiles it covers.
fn slot_at(
    drill: Tile,
    name: &str,
    ore: &OreIndex,
    min_ore: i64,
    blocked: &FxHashSet<Tile>,
    spawn: Point,
    with_furnace: bool,
) -> Option<(SlotFound, Vec<Tile>)> {
    let point = Point::new(drill.x as f64, drill.y as f64);
    let drill_tiles = footprint(point);
    if drill_tiles.iter().any(|t| blocked.contains(t) || ore.resources.get(t).is_some_and(|n| *n != name)) {
        return None;
    }
    let total: i64 = drill_tiles
        .iter()
        .filter(|t| ore.resources.get(t).is_some_and(|n| *n == name))
        .map(|t| ore.amounts.get(t).copied().unwrap_or(0))
        .sum();
    if total < min_ore {
        return None;
    }
    if !with_furnace {
        let stand = stand_for(&drill_tiles, blocked, spawn)?;
        return Some((SlotFound::Drill(DrillSlot { drill: point, stand, distance: dist(point, spawn) }), drill_tiles.to_vec()));
    }
    let mut offsets = FURNACE_OFFSETS;
    offsets.sort_by(|a, b| {
        let fa = Point::new(point.x + a.1.0, point.y + a.1.1);
        let fb = Point::new(point.x + b.1.0, point.y + b.1.1);
        dist(fa, spawn).total_cmp(&dist(fb, spawn))
    });
    for (direction, (ox, oy)) in offsets {
        let furnace = Point::new(point.x + ox, point.y + oy);
        let mut tiles = drill_tiles.to_vec();
        tiles.extend(footprint(furnace));
        if tiles.iter().any(|t| blocked.contains(t)) {
            continue;
        }
        if let Some(stand) = stand_for(&tiles, blocked, spawn) {
            let slot = DrillFurnaceSlot { drill: point, furnace, direction, stand, distance: dist(point, spawn) };
            return Some((SlotFound::Furnace(slot), tiles));
        }
    }
    None
}

/// Up to `cap` non-overlapping slots on `name`, nearest spawn first.
fn slots_for(
    name: &str,
    ore: &OreIndex,
    tiles: &[Tile],
    blocked: &FxHashSet<Tile>,
    spawn: Point,
    with_furnace: bool,
    cap: usize,
) -> Vec<SlotFound> {
    if cap == 0 {
        return Vec::new();
    }
    // Prefer >= 1000 ore so drills don't mine an edge tile dry mid-run; fall back on tiny synthetic maps.
    let min_ore = if tiles.iter().any(|t| ore.amounts.get(t).copied().unwrap_or(0) >= 1000) { 1000 } else { 1 };
    let mut blocked = blocked.clone(); // grows as slots claim tiles
    let mut slots = Vec::new();
    for drill in drills_nearest_first(tiles, spawn) {
        if let Some((slot, claimed)) = slot_at(drill, name, ore, min_ore, &blocked, spawn, with_furnace) {
            slots.push(slot);
            blocked.extend(claimed);
            if slots.len() == cap {
                break;
            }
        }
    }
    let distance = |s: &SlotFound| match s {
        SlotFound::Drill(d) => d.distance,
        SlotFound::Furnace(f) => f.distance,
    };
    slots.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    slots
}

pub fn extract_sites(seed_map: &SeedMap, prototypes: &Prototypes) -> Sites {
    extract_sites_with(seed_map, prototypes, SLOTS_PER_RESOURCE)
}

/// Limit each resource independently, before sorting the accepted slots by distance.
pub fn extract_sites_with(seed_map: &SeedMap, prototypes: &Prototypes, slots_per_resource: usize) -> Sites {
    let spawn = seed_map.spawn;
    let (terrain_build, terrain_walk) = terrain(seed_map, prototypes);
    let (zone, mut crash_walk) = crash_site_tiles(prototypes);
    let mut wrecks = Vec::new();
    for row in &seed_map.crash_site {
        let position = Point::new(row.x, row.y);
        wrecks.push(Wreck { name: row.name.clone(), position, items: row.items.clone() });
        if let Some(entity) = prototypes.entities.get(&row.name) {
            crash_walk.extend(box_tiles(at(entity.collision_box, position)));
        }
    }
    for row in &seed_map.crash_site_debris {
        if let Some(entity) = prototypes.entities.get(&row.name) {
            crash_walk.extend(box_tiles(at(entity.collision_box, Point::new(row.x, row.y))));
        }
    }
    wrecks.sort_by(|a, b| dist(a.position, spawn).total_cmp(&dist(b.position, spawn)));

    let mut blocked = terrain_build;
    blocked.extend(zone.iter().copied());
    blocked.extend(crash_walk.iter().copied());

    let mut resources: FxHashMap<Tile, &str> = FxHashMap::default();
    let mut amounts: FxHashMap<Tile, i64> = FxHashMap::default();
    let mut by_name: Vec<(&str, Vec<Tile>)> = Vec::new();
    for r in &seed_map.resources {
        let tile = Tile::containing(Point::new(r.x, r.y));
        resources.insert(tile, &r.name);
        amounts.insert(tile, r.amount);
    }
    // The iteration order only seeds a heap with unique keys, so any order works.
    for (tile, name) in &resources {
        match by_name.iter_mut().find(|(n, _)| n == name) {
            Some((_, tiles)) => tiles.push(*tile),
            None => by_name.push((name, vec![*tile])),
        }
    }
    let ore = OreIndex { resources: &resources, amounts: &amounts };
    let tiles_of = |name: &str| by_name.iter().find(|(n, _)| *n == name).map_or(&[][..], |(_, t)| &t[..]);
    let furnace_slots = |name: &str| -> Vec<DrillFurnaceSlot> {
        slots_for(name, &ore, tiles_of(name), &blocked, spawn, true, slots_per_resource)
            .into_iter()
            .filter_map(|s| match s {
                SlotFound::Furnace(f) => Some(f),
                SlotFound::Drill(_) => None,
            })
            .collect()
    };
    let coal_slots: Vec<DrillSlot> = slots_for("coal", &ore, tiles_of("coal"), &blocked, spawn, false, slots_per_resource)
        .into_iter()
        .filter_map(|s| match s {
            SlotFound::Drill(d) => Some(d),
            SlotFound::Furnace(_) => None,
        })
        .collect();

    let nearby = |points: Vec<Point>| -> Vec<Point> {
        let mut points: Vec<Point> = points.into_iter().filter(|p| !in_crash_site(*p)).collect();
        points.sort_by(|a, b| dist(*a, spawn).total_cmp(&dist(*b, spawn)));
        points
    };
    let huge_rocks =
        nearby(seed_map.rocks.iter().filter(|r| r.name == "huge-rock").map(|r| Point::new(r.x, r.y)).collect());
    let trees = nearby(seed_map.trees.iter().map(|r| Point::new(r.x, r.y)).collect());

    let mut nearest_water: Option<(f64, Point)> = None;
    for t in &seed_map.water_tiles {
        let p = Point::new(t.x as f64 + 0.5, t.y as f64 + 0.5);
        let d = dist(p, spawn);
        if nearest_water.is_none_or(|(bd, _)| d < bd) {
            nearest_water = Some((d, p));
        }
    }

    let iron_slots = furnace_slots("iron-ore");
    let copper_slots = furnace_slots("copper-ore");
    let stone_slots = furnace_slots("stone");
    let mut walk_blocked = terrain_walk;
    walk_blocked.extend(crash_walk);
    Sites {
        seed: seed_map.seed,
        spawn,
        map_exchange_string: seed_map.map_exchange_string.clone(),
        huge_rocks,
        trees,
        iron_slots,
        copper_slots,
        stone_slots,
        coal_slots,
        nearest_water: nearest_water.map(|(_, p)| p),
        wrecks,
        blocked,
        walk_blocked,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PoiRouter: precomputed obstacle-aware walks between points of interest
// ---------------------------------------------------------------------------------------------------------------

/// Grid move costs in 1/10000 tiles (integer Dijkstra keeps fields exact and fast).
const COST_SCALE: f64 = 10_000.0;
const ORTHO: u32 = 10_000;
const DIAG: u32 = 14_142;
const UNREACHED: u32 = u32::MAX;
const NEIGHBOURS: [(i32, i32, u32); 8] =
    [(1, 0, ORTHO), (-1, 0, ORTHO), (0, 1, ORTHO), (0, -1, ORTHO), (1, 1, DIAG), (1, -1, DIAG), (-1, 1, DIAG), (-1, -1, DIAG)];

/// A dense walk-blocked grid over the bounding box of a set of points (plus margin), with Dijkstra distance fields
/// from POIs and smoothed walks between ordered POI pairs, so repeated lookups are O(1).
///
/// Grid moves go between clear tile centres, 8-connected, with diagonals only when all four tiles around the
/// shared corner are clear; such moves are exactly `walkable`. Paths are then smoothed with `walkable` line of
/// sight and timed with `walk_ticks`, so ticks match what `Sites::route` + `route_ticks` would give for a
/// comparable route. Tiles outside the grid count as blocked. Fields and paths are computed on first use, so
/// unused POIs and pairs cost nothing.
#[derive(Debug, Clone)]
pub struct PoiRouter {
    origin: Tile,
    width: i32,
    height: i32,
    blocked: Vec<bool>,
    /// Per cell: bit k set if `NEIGHBOURS[k]` is a legal grid move out of it.
    moves: Vec<u8>,
    pois: Vec<Point>,
    /// POI index by centi-tile coordinates (first wins on duplicates).
    index_of: FxHashMap<(i64, i64), usize>,
    /// Per POI: grid distance (1/10000 tiles) from every cell to that POI's tile; `UNREACHED` if unreachable.
    fields: Vec<OnceLock<Vec<u32>>>,
    /// Row-major `[from * n + to]`: walk targets after `from` (ending at `to`) and their ticks, or None.
    paths: Vec<OnceLock<Option<(Arc<[Point]>, i64)>>>,
    speed: f64,
}

fn poi_key(p: Point) -> (i64, i64) {
    ((p.x * 100.0).round() as i64, (p.y * 100.0).round() as i64)
}

impl PoiRouter {
    /// Build a router for `pois` over the walk-blocked predicate `blocked` (e.g. `|t| walk_map.blocked(t)`),
    /// with `margin` tiles of grid around the POIs' bounding box.
    pub fn new(blocked: impl Fn(Tile) -> bool, pois: &[Point], margin: i32, speed: f64) -> Self {
        Self::grid(blocked, pois, margin, speed).with_pois(pois)
    }

    /// Just the grid (no POIs yet) over the bounding box of `bounds` plus `margin`: enough for
    /// `connected_walkable_from`, `clear`, and `walkable`. Add POIs with `with_pois`.
    pub fn grid(blocked: impl Fn(Tile) -> bool, bounds: &[Point], margin: i32, speed: f64) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for p in bounds {
            let t = Tile::containing(*p);
            (x0, y0, x1, y1) = (x0.min(t.x), y0.min(t.y), x1.max(t.x), y1.max(t.y));
        }
        if bounds.is_empty() {
            (x0, y0, x1, y1) = (0, 0, 0, 0);
        }
        let origin = Tile::new(x0 - margin, y0 - margin);
        let (width, height) = (x1 - x0 + 2 * margin + 1, y1 - y0 + 2 * margin + 1);
        let mut grid = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                grid.push(blocked(Tile::new(origin.x + x, origin.y + y)));
            }
        }
        let free = |x: i32, y: i32| x >= 0 && y >= 0 && x < width && y < height && !grid[(y * width + x) as usize];
        let mut moves = vec![0u8; grid.len()];
        for y in 0..height {
            for x in 0..width {
                if grid[(y * width + x) as usize] {
                    continue;
                }
                let mut m = 0u8;
                for (k, (dx, dy, _)) in NEIGHBOURS.into_iter().enumerate() {
                    if free(x + dx, y + dy) && (dx == 0 || dy == 0 || (free(x + dx, y) && free(x, y + dy))) {
                        m |= 1 << k;
                    }
                }
                moves[(y * width + x) as usize] = m;
            }
        }
        Self {
            origin,
            width,
            height,
            blocked: grid,
            moves,
            pois: Vec::new(),
            index_of: FxHashMap::default(),
            fields: Vec::new(),
            paths: Vec::new(),
            speed,
        }
    }

    /// This grid with `pois` as its POIs (replacing any previous ones).
    pub fn with_pois(mut self, pois: &[Point]) -> Self {
        let n = pois.len();
        self.pois = pois.to_vec();
        self.index_of = FxHashMap::default();
        for (i, p) in pois.iter().enumerate() {
            self.index_of.entry(poi_key(*p)).or_insert(i);
        }
        self.fields = (0..n).map(|_| OnceLock::new()).collect();
        self.paths = (0..n * n).map(|_| OnceLock::new()).collect();
        self
    }

    /// A router over `sites.walk_blocked`.
    pub fn for_sites(sites: &Sites, pois: &[Point], margin: i32) -> Self {
        Self::new(|t| sites.walk_blocked.contains(&t), pois, margin, WALK_SPEED)
    }

    pub fn pois(&self) -> &[Point] {
        &self.pois
    }

    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// The index of the POI at `point` (to 0.01 tiles), if any.
    #[inline]
    pub fn poi_index(&self, point: Point) -> Option<usize> {
        self.index_of.get(&poi_key(point)).copied()
    }

    /// Grid width and height in tiles.
    pub fn grid_size(&self) -> (i32, i32) {
        (self.width, self.height)
    }

    /// Whether the tile containing `point` lies on the grid.
    pub fn on_grid(&self, point: Point) -> bool {
        self.index(Tile::containing(point)).is_some()
    }

    fn field(&self, poi: usize) -> &[u32] {
        self.fields[poi].get_or_init(|| self.dijkstra(Tile::containing(self.pois[poi])))
    }

    /// Shared walk targets and ticks from POI `from` to POI `to` (see `path`, `ticks`).
    pub fn route(&self, from: usize, to: usize) -> Option<&(Arc<[Point]>, i64)> {
        self.paths[from * self.pois.len() + to]
            .get_or_init(|| {
                let path = self.compute_path(from, to)?;
                let ticks = path_ticks(self.pois[from], &path, self.speed);
                Some((Arc::from(path), ticks))
            })
            .as_ref()
    }

    /// Ticks to walk from POI `from` to POI `to`, or None if no walk exists inside the grid.
    #[inline]
    pub fn ticks(&self, from: usize, to: usize) -> Option<i64> {
        self.route(from, to).map(|p| p.1)
    }

    /// Walk targets from POI `from` to POI `to` (like `Sites::route`: excludes the start, ends at `to`).
    #[inline]
    pub fn path(&self, from: usize, to: usize) -> Option<&[Point]> {
        self.route(from, to).map(|p| &*p.0)
    }

    /// Grid distance in tiles from the tile containing `point` to POI `poi` (None if unreachable or off-grid).
    pub fn grid_distance(&self, point: Point, poi: usize) -> Option<f64> {
        let i = self.index(Tile::containing(point))?;
        let d = self.field(poi)[i];
        (d != UNREACHED).then(|| d as f64 / COST_SCALE)
    }

    #[inline]
    fn index(&self, t: Tile) -> Option<usize> {
        let (x, y) = (t.x - self.origin.x, t.y - self.origin.y);
        (x >= 0 && y >= 0 && x < self.width && y < self.height).then(|| (y * self.width + x) as usize)
    }

    /// Whether `tile` is walk-blocked (tiles off the grid are).
    #[inline]
    pub fn is_blocked(&self, t: Tile) -> bool {
        self.index(t).is_none_or(|i| self.blocked[i])
    }

    /// Whether a character fits at `point`.
    pub fn clear(&self, point: Point) -> bool {
        point_clear(point, |t| self.is_blocked(t))
    }

    /// Whether the runner's walk from `start` to `end` stays clear.
    pub fn walkable(&self, start: Point, end: Point) -> bool {
        path_walkable(start, end, |t| self.is_blocked(t))
    }

    /// Grid moves out of cell index `i`: (neighbour index, cost).
    #[inline]
    fn steps(&self, i: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        let w = self.width as isize;
        let mut m = self.moves[i];
        std::iter::from_fn(move || {
            if m == 0 {
                return None;
            }
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            let (dx, dy, cost) = NEIGHBOURS[k];
            Some(((i as isize + dy as isize * w + dx as isize) as usize, cost))
        })
    }

    fn dijkstra(&self, source: Tile) -> Vec<u32> {
        let mut d = vec![UNREACHED; self.blocked.len()];
        let Some(si) = self.index(source) else { return d };
        if self.blocked[si] {
            return d;
        }
        d[si] = 0;
        let mut heap = BinaryHeap::new();
        heap.push(std::cmp::Reverse(si as u64));
        while let Some(std::cmp::Reverse(key)) = heap.pop() {
            let (c, i) = ((key >> 32) as u32, (key & 0xFFFF_FFFF) as usize);
            if c > d[i] {
                continue;
            }
            for (n, cost) in self.steps(i) {
                let nc = c + cost;
                if nc < d[n] {
                    d[n] = nc;
                    heap.push(std::cmp::Reverse(((nc as u64) << 32) | n as u64));
                }
            }
        }
        d
    }

    fn compute_path(&self, from: usize, to: usize) -> Option<Vec<Point>> {
        let (a, b) = (self.pois[from], self.pois[to]);
        if from == to || self.walkable(a, b) {
            return Some(vec![b]);
        }
        let field = self.field(to);
        let mut i = self.index(Tile::containing(a))?;
        let mut cur = field[i];
        if cur == UNREACHED {
            return None;
        }
        let goal = self.index(Tile::containing(b))?;
        let w = self.width as usize;
        let mut raw = vec![a];
        while i != goal {
            // Strictly downhill along a shortest-path edge (ties: first in NEIGHBOURS order).
            let (n, _) = self
                .steps(i)
                .filter(|&(n, cost)| field[n] != UNREACHED && field[n] + cost == cur)
                .min_by_key(|&(n, _)| field[n])?;
            cur = field[n];
            i = n;
            raw.push(Tile::new(self.origin.x + (i % w) as i32, self.origin.y + (i / w) as i32).centre());
        }
        raw.pop(); // the goal tile centre; end exactly at `b` instead
        raw.push(b);
        Some(self.smooth(&raw))
    }

    /// Forward greedy line-of-sight smoothing; returns targets after `raw[0]`.
    fn smooth(&self, raw: &[Point]) -> Vec<Point> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < raw.len() {
            let mut j = i + 1;
            while j + 1 < raw.len() && self.walkable(raw[i], raw[j + 1]) {
                j += 1;
            }
            out.push(raw[j]);
            i = j;
        }
        out
    }

    /// Clear tiles reachable from `spawn`'s tile by the router's grid moves (empty if spawn is blocked/off-grid).
    pub fn connected_walkable_from(&self, spawn: Point) -> FxHashSet<Tile> {
        let Some(start) = self.index(Tile::containing(spawn)).filter(|&i| !self.blocked[i]) else {
            return FxHashSet::default();
        };
        let w = self.width as usize;
        let mut seen = vec![false; self.blocked.len()];
        seen[start] = true;
        let mut queue = VecDeque::from([start]);
        let mut out = FxHashSet::default();
        while let Some(i) = queue.pop_front() {
            out.insert(Tile::new(self.origin.x + (i % w) as i32, self.origin.y + (i / w) as i32));
            for (n, _) in self.steps(i) {
                if !seen[n] {
                    seen[n] = true;
                    queue.push_back(n);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

/// Test support shared with `blocks.rs`: a minimal prototype loader and corpus fixtures.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    use serde_json::Value;

    use crate::types::*;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn dump_path() -> Option<PathBuf> {
        let dir = std::fs::read_dir(root().join("resources")).ok()?;
        dir.filter_map(|e| e.ok())
            .map(|e| e.path().join("derived/base/write-data/script-output/data-raw-dump.json"))
            .find(|p| p.exists())
    }

    fn parse_box(v: Option<&Value>) -> Box2D {
        let Some(Value::Array(a)) = v else { return Box2D::EMPTY };
        let f = |c: &Value, i: usize| c.as_array().and_then(|c| c.get(i)).and_then(Value::as_f64).unwrap_or(0.0);
        Box2D::new(f(&a[0], 0), f(&a[0], 1), f(&a[1], 0), f(&a[1], 1))
    }

    /// Just the fields sites/blocks use: entity boxes, item place results, and the character.
    fn load(raw: Value) -> Prototypes {
        let mut items = rustc_hash::FxHashMap::default();
        for kind in ["item", "item-with-entity-data", "ammo", "gun", "capsule", "rail-planner"] {
            for (name, p) in raw.get(kind).and_then(Value::as_object).into_iter().flatten() {
                items.insert(name.clone(), ItemProto {
                    name: name.clone(),
                    kind: kind.into(),
                    stack_size: p["stack_size"].as_i64().unwrap_or(0),
                    place_result: p.get("place_result").and_then(Value::as_str).map(String::from),
                    fuel_value_mj: 0.0,
                    fuel_categories: vec![],
                });
            }
        }
        let mut entities = rustc_hash::FxHashMap::default();
        for (kind, group) in raw.as_object().unwrap() {
            if kind == "tile" || kind == "optimized-decorative" {
                continue;
            }
            let Some(group) = group.as_object() else { continue };
            for (name, p) in group {
                let Some(p) = p.as_object() else { continue };
                if !["collision_box", "selection_box", "minable"].iter().any(|k| p.contains_key(*k)) {
                    continue;
                }
                entities.insert(name.clone(), EntityProto {
                    name: name.clone(),
                    kind: kind.clone(),
                    collision_box: parse_box(p.get("collision_box")),
                    selection_box: parse_box(p.get("selection_box")),
                    crafting_speed: None,
                    mining_speed: None,
                    inventory_size: None,
                    fuel_categories: vec![],
                    minable_time: None,
                    minable_results: vec![],
                });
            }
        }
        let c = &raw["character"]["character"];
        let num = |k: &str| c[k].as_f64().unwrap();
        let character = CharacterProto {
            reach_distance: num("reach_distance"),
            reach_resource_distance: num("reach_resource_distance"),
            build_distance: num("build_distance"),
            drop_item_distance: num("drop_item_distance"),
            item_pickup_distance: num("item_pickup_distance"),
            running_speed: num("running_speed"),
            mining_speed: num("mining_speed"),
            crafting_categories: vec![],
            inventory_size: c["inventory_size"].as_i64().unwrap(),
        };
        Prototypes {
            raw,
            recipes: Default::default(),
            items,
            entities,
            technologies: Default::default(),
            character,
        }
    }

    /// The locked prototype dump, or None when the game resources are not installed.
    pub fn prototypes() -> Option<&'static Prototypes> {
        static P: OnceLock<Option<Prototypes>> = OnceLock::new();
        P.get_or_init(|| {
            let text = std::fs::read_to_string(dump_path()?).ok()?;
            Some(load(serde_json::from_str(&text).ok()?))
        })
        .as_ref()
    }

    pub fn seed_map(seed: u64) -> Option<SeedMap> {
        let text = std::fs::read_to_string(root().join(format!("runs/corpus/seed-{seed}.json"))).ok()?;
        Some(serde_json::from_str(&text).unwrap())
    }

    /// Prototypes, seed map, and extracted sites for a corpus seed (None when fixtures are missing).
    pub fn corpus(seed: u64) -> Option<(&'static Prototypes, SeedMap, Sites)> {
        let p = prototypes()?;
        let map = seed_map(seed)?;
        let sites = super::extract_sites(&map, p);
        Some((p, map, sites))
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::corpus;
    use super::*;
    use crate::types::Direction;

    fn pt(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    fn set(tiles: &[(i32, i32)]) -> FxHashSet<Tile> {
        tiles.iter().map(|&(x, y)| Tile::new(x, y)).collect()
    }

    fn sites_with(walk: FxHashSet<Tile>) -> Sites {
        Sites { walk_blocked: walk, ..Default::default() }
    }

    #[test]
    fn footprint_and_box_tiles() {
        assert_eq!(footprint(pt(3.0, -2.0)), [Tile::new(2, -3), Tile::new(3, -3), Tile::new(2, -2), Tile::new(3, -2)]);
        assert_eq!(box_tiles(Box2D::new(-0.7, -0.7, 0.7, 0.7)), vec![
            Tile::new(-1, -1),
            Tile::new(-1, 0),
            Tile::new(0, -1),
            Tile::new(0, 0)
        ]);
        assert!(box_tiles(Box2D::EMPTY).is_empty());
    }

    #[test]
    fn walk_path_and_ticks() {
        assert_eq!(walk_path(pt(0.0, 0.0), pt(3.0, -5.0)), [pt(0.0, 0.0), pt(3.0, -3.0), pt(3.0, -5.0)]);
        assert_eq!(walk_ticks(pt(0.0, 0.0), pt(3.0, 0.0), 0.15), 20);
        // 3*sqrt2 + 2 = 6.2426 -> 41.6 -> 42
        assert_eq!(walk_ticks(pt(0.0, 0.0), pt(3.0, -5.0), 0.15), 42);
        assert_eq!(path_ticks(pt(0.0, 0.0), &[pt(3.0, 0.0), pt(3.0, 3.0)], 0.15), 40);
    }

    #[test]
    fn crash_site_shape() {
        assert!(in_crash_site(CRASH_SITE));
        assert!(in_crash_site(pt(-5.0, 3.5)));
        assert!(!in_crash_site(pt(30.0, 30.0)));
        // The debris corridor runs WSW: angle 0.9pi -> cos<0, sin>0.
        let far = pt(CRASH_SITE.x + 30.0 * DEBRIS_ANGLE.cos(), CRASH_SITE.y + 30.0 * DEBRIS_ANGLE.sin());
        assert!(in_crash_site(far));
        assert!(!in_crash_site(pt(CRASH_SITE.x - 30.0 * DEBRIS_ANGLE.cos(), CRASH_SITE.y)));
    }

    #[test]
    fn clear_walkable_route_around_wall() {
        // A vertical wall at x=5 from y=-10..=10.
        let wall: Vec<(i32, i32)> = (-10..=10).map(|y| (5, y)).collect();
        let sites = sites_with(set(&wall));
        assert!(!sites.clear(pt(5.5, 0.5)));
        assert!(!sites.clear(pt(4.8, 0.5))); // box reaches into the wall
        assert!(sites.clear(pt(4.7, 0.5)));
        assert!(sites.walkable(pt(0.5, 0.5), pt(4.5, 0.5)));
        assert!(!sites.walkable(pt(0.5, 0.5), pt(9.5, 0.5)));
        let route = sites.route(pt(0.5, 0.5), pt(9.5, 0.5)).unwrap();
        assert_eq!(*route.last().unwrap(), pt(9.5, 0.5));
        let mut prev = pt(0.5, 0.5);
        for &p in &route {
            assert!(sites.walkable(prev, p), "{prev:?} -> {p:?}");
            prev = p;
        }
    }

    #[test]
    fn astar_handles_a_cup() {
        // A U-shaped cup around the start forces a multi-waypoint route (no single-waypoint detour works).
        let mut tiles = vec![];
        for i in -30..=30 {
            tiles.push((i, 30));
            tiles.push((-30, i));
            tiles.push((30, i));
        }
        let sites = sites_with(set(&tiles));
        let (start, end) = (pt(0.5, 0.5), pt(0.5, 40.5));
        let route = sites.route(start, end).unwrap();
        let mut prev = start;
        for &p in &route {
            assert!(sites.walkable(prev, p));
            prev = p;
        }
        assert_eq!(prev, end);
        assert!(route.len() >= 2);
    }

    #[test]
    fn route_fails_when_enclosed() {
        let mut tiles = vec![];
        for i in -3..=3 {
            tiles.extend([(i, -3), (i, 3), (-3, i), (3, i)]);
        }
        let sites = sites_with(set(&tiles));
        assert!(sites.route(pt(0.5, 0.5), pt(10.5, 0.5)).is_err());
    }

    #[test]
    fn poi_router_matches_walkability() {
        let wall: Vec<(i32, i32)> = (-10..=10).map(|y| (5, y)).collect();
        let sites = sites_with(set(&wall));
        let pois = [pt(0.5, 0.5), pt(9.5, 0.5), pt(2.5, 2.5)];
        let router = PoiRouter::for_sites(&sites, &pois, 16);
        assert_eq!(router.ticks(0, 0), Some(0));
        assert_eq!(router.ticks(0, 2), Some(walk_ticks(pois[0], pois[2], WALK_SPEED)));
        let path = router.path(0, 1).unwrap();
        let mut prev = pois[0];
        for &p in path {
            assert!(sites.walkable(prev, p));
            prev = p;
        }
        assert_eq!(prev, pois[1]);
        let t = router.ticks(0, 1).unwrap();
        // Around the wall end (y = 11): longer than straight, no worse than a generous bound.
        assert!(t > walk_ticks(pois[0], pois[1], WALK_SPEED) && t < 200, "{t}");
        assert!(router.grid_distance(pt(9.5, 0.5), 0).unwrap() > 9.0);
        // Fully enclosed POI is unreachable.
        let mut tiles = vec![];
        for i in -3..=3 {
            tiles.extend([(i + 20, -3), (i + 20, 3), (17, i), (23, i)]);
        }
        let sites = sites_with(set(&tiles));
        let pois = [pt(0.5, 0.5), pt(20.5, 0.5)];
        let router = PoiRouter::for_sites(&sites, &pois, 8);
        assert_eq!(router.ticks(0, 1), None);
        assert!(router.path(1, 0).is_none());
        let reach = router.connected_walkable_from(pois[1]);
        assert_eq!(reach.len(), 25); // 5x5 interior
        assert!(!router.connected_walkable_from(pois[0]).contains(&Tile::new(20, 0)));
    }

    #[test]
    fn extract_sites_with_16_matches_extract_sites() {
        for seed in [346705522, 785026941] {
            let Some((p, map, default)) = corpus(seed) else { return };
            let same = extract_sites_with(&map, p, 16);
            assert_eq!(same.iron_slots, default.iron_slots);
            assert_eq!(same.copper_slots, default.copper_slots);
            assert_eq!(same.stone_slots, default.stone_slots);
            assert_eq!(same.coal_slots, default.coal_slots);
            for cap in [0, 1, 24] {
                let s = extract_sites_with(&map, p, cap);
                assert_eq!([s.iron_slots.len(), s.copper_slots.len(), s.stone_slots.len(), s.coal_slots.len()], [cap; 4]);
                assert_eq!(s.blocked, default.blocked);
                assert_eq!(s.walk_blocked, default.walk_blocked);
            }
        }
    }

    #[test]
    fn corpus_346705522_golden() {
        let Some((_, _, s)) = corpus(346705522) else { return };
        assert_eq!((s.blocked.len(), s.walk_blocked.len()), (14044, 8143));
        assert_eq!((s.huge_rocks.len(), s.trees.len(), s.wrecks.len()), (13, 1718, 6));
        assert_eq!(s.nearest_water, Some(pt(-39.5, 4.5)));
        assert_eq!(s.huge_rocks[0], pt(8.0625, 22.125));
        assert_eq!(s.wrecks[0].name, "crash-site-spaceship");
        let iron: Vec<_> = s.iron_slots[..3].iter().map(|x| (x.drill, x.direction, x.stand)).collect();
        assert_eq!(iron, vec![
            (pt(10.0, 17.0), Direction::North, pt(8.5, 13.5)),
            (pt(12.0, 16.0), Direction::North, pt(10.5, 12.5)),
            (pt(8.0, 19.0), Direction::North, pt(6.5, 15.5)),
        ]);
        assert_eq!((s.iron_slots.len(), s.copper_slots.len(), s.stone_slots.len(), s.coal_slots.len()), (16, 16, 16, 16));
        assert_eq!(s.copper_slots[0].drill, pt(56.0, -13.0));
        assert_eq!(s.stone_slots[0].drill, pt(-26.0, 54.0));
        assert_eq!((s.coal_slots[0].drill, s.coal_slots[0].stand), (pt(-5.0, 26.0), pt(-3.5, 24.5)));
        assert_eq!((s.coal_slots[1].drill, s.coal_slots[1].stand), (pt(-7.0, 26.0), pt(-5.5, 24.5)));
        // Routes.
        assert_eq!(s.route(s.spawn, s.coal_slots[0].stand).unwrap(), vec![pt(-3.5, 24.5)]);
        assert_eq!(s.route(s.spawn, s.copper_slots[0].stand).unwrap(), vec![
            pt(6.5, 0.5),
            pt(54.5, -27.5),
            pt(58.5, -15.5),
            pt(55.5, -14.5)
        ]);
    }

    #[test]
    fn corpus_785026941_golden() {
        let Some((_, _, s)) = corpus(785026941) else { return };
        assert_eq!((s.blocked.len(), s.walk_blocked.len()), (7160, 4851));
        assert_eq!((s.huge_rocks.len(), s.trees.len(), s.wrecks.len()), (8, 624, 6));
        assert_eq!(s.nearest_water, Some(pt(-28.5, 36.5)));
        let iron: Vec<_> = s.iron_slots[..3].iter().map(|x| (x.drill, x.direction, x.stand)).collect();
        assert_eq!(iron, vec![
            (pt(31.0, -2.0), Direction::West, pt(27.5, -0.5)),
            (pt(32.0, -4.0), Direction::West, pt(28.5, -3.5)),
            (pt(31.0, -11.0), Direction::West, pt(27.5, -9.5)),
        ]);
        assert_eq!(s.copper_slots[0].drill, pt(-15.0, -10.0));
        assert_eq!(s.stone_slots[0].drill, pt(49.0, -38.0));
        assert_eq!((s.coal_slots[0].drill, s.coal_slots[0].stand), (pt(8.0, -46.0), pt(6.5, -44.5)));
        assert_eq!(s.route(s.spawn, s.coal_slots[0].stand).unwrap(), vec![pt(2.5, -0.5), pt(6.5, -44.5)]);
        assert_eq!(s.route(s.spawn, s.copper_slots[0].stand).unwrap(), vec![
            pt(2.5, 0.5),
            pt(2.5, -11.5),
            pt(-13.5, -11.5),
            pt(-15.5, -8.5)
        ]);
    }

    #[test]
    fn corpus_poi_router_connectivity_and_speed() {
        for seed in [346705522, 785026941] {
            let Some((_, _, s)) = corpus(seed) else { return };
            let mut pois = vec![s.spawn];
            pois.extend(s.iron_slots.iter().map(|x| x.stand));
            pois.extend(s.copper_slots.iter().take(4).map(|x| x.stand));
            pois.extend(s.stone_slots.iter().take(4).map(|x| x.stand));
            pois.extend(s.coal_slots.iter().map(|x| x.stand));
            let started = std::time::Instant::now();
            let router = PoiRouter::for_sites(&s, &pois, 24);
            let built = started.elapsed();
            let reach = router.connected_walkable_from(s.spawn);
            // Fields and paths are lazy: the first pass computes them, the second is pure lookups.
            let started = std::time::Instant::now();
            for i in 0..pois.len() {
                for j in 0..pois.len() {
                    router.ticks(i, j);
                }
            }
            let built = built + started.elapsed();
            let started = std::time::Instant::now();
            let mut total = 0i64;
            for i in 0..pois.len() {
                for j in 0..pois.len() {
                    if let Some(t) = router.ticks(i, j) {
                        total += t;
                    }
                }
            }
            let lookups = started.elapsed();
            assert!(total > 0);
            for (j, &p) in pois.iter().enumerate() {
                let connected = reach.contains(&Tile::containing(p));
                assert_eq!(router.ticks(0, j).is_some(), connected, "seed {seed} poi {j} {p:?}");
                if let Some(path) = router.path(0, j) {
                    let mut prev = s.spawn;
                    for &w in path {
                        assert!(s.walkable(prev, w), "seed {seed} poi {j}: {prev:?} -> {w:?}");
                        prev = w;
                    }
                    assert_eq!(prev, p);
                    // Never much slower than `route` when the latter succeeds.
                    if let Ok(t) = s.route_ticks(s.spawn, p, WALK_SPEED) {
                        let ours = router.ticks(0, j).unwrap();
                        assert!(ours <= t + t / 5 + 10, "seed {seed} poi {j}: router {ours} vs route {t}");
                    }
                }
            }
            // Most stands should be reachable from spawn.
            let reachable = (0..pois.len()).filter(|&j| router.ticks(0, j).is_some()).count();
            assert!(reachable * 10 >= pois.len() * 8, "seed {seed}: {reachable}/{}", pois.len());
            assert!(lookups.as_millis() < 50, "lookups {lookups:?}");
            eprintln!("seed {seed}: {} pois, router built in {built:?}, lookups {lookups:?}", pois.len());
        }
    }
}
