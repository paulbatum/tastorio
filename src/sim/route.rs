//! Walk routing cache shared across cloned states.

use super::*;

/// Waypoints (excluding the start) and total walk ticks.
pub type Route = (Arc<[Point]>, i64);
pub(super) type RouteKey = (i64, i64, i64, i64);

pub(super) fn route_key(start: Point, end: Point) -> RouteKey {
    (round2(start.x), round2(start.y), round2(end.x), round2(end.y))
}

#[derive(Default)]
pub(super) struct RouteCaches {
    statics: FxHashMap<RouteKey, Option<Route>>,
    dynamic: FxHashMap<(RouteKey, Arc<[Tile]>), Route>,
}

/// Memoised walk routes. Routes clear of `sites_after` (every planned building) stay valid all run and are
/// shared; other routes are keyed by the tiles built so far (on top of `sites.walk_blocked`).
///
/// With a [`PoiRouter`] over `sites_after` (see `with_poi_router`), walks between two of its POIs use its
/// precomputed grid-shortest smoothed paths: an O(1) lock-free lookup, identical in search and replay.
pub struct RouteCache {
    pub sites: Arc<Sites>,
    pub sites_after: Option<Arc<Sites>>,
    /// Exact routes between the layout's static points of interest, over `sites_after`.
    pub poi: Option<Arc<PoiRouter>>,
    pub speed: f64,
    caches: Mutex<RouteCaches>,
}

impl fmt::Debug for RouteCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouteCache").field("speed", &self.speed).finish_non_exhaustive()
    }
}

impl RouteCache {
    pub fn new(sites: Arc<Sites>, sites_after: Option<Arc<Sites>>, speed: f64) -> Self {
        Self { sites, sites_after, poi: None, speed, caches: Mutex::new(RouteCaches::default()) }
    }

    /// Route walks between `router`'s POIs through it. Its grid must be `sites_after`'s walk-blocked tiles and
    /// its POIs clear there, so its paths stay valid whatever has been built.
    pub fn with_poi_router(mut self, router: Arc<PoiRouter>) -> Self {
        assert!(self.sites_after.is_some(), "a PoiRouter routes over sites_after");
        assert!((router.speed() - self.speed).abs() < 1e-12, "PoiRouter speed {} != {}", router.speed(), self.speed);
        self.poi = Some(router);
        self
    }

    /// The precomputed route from `start` to `end` if both are POIs of the router and a walk exists.
    #[inline]
    pub fn poi_route(&self, start: Point, end: Point) -> Option<Route> {
        let poi = self.poi.as_deref()?;
        let (a, b) = (poi.poi_index(start)?, poi.poi_index(end)?);
        poi.route(a, b).cloned()
    }

    /// The memoised route from `start` to `end` clear of every planned building (`sites_after`), valid whatever has
    /// been built; None if either end is blocked there or no such route exists.
    pub fn static_route(&self, start: Point, end: Point) -> Option<Route> {
        let after = self.sites_after.as_ref()?;
        if !after.clear(start) || !after.clear(end) {
            return None;
        }
        let key = route_key(start, end);
        if let Some(found) = self.caches.lock().unwrap().statics.get(&key) {
            return found.clone();
        }
        let found = after.route(start, end).ok().map(|w| {
            let ticks = self.ticks(start, &w);
            (Arc::from(w), ticks)
        });
        self.caches.lock().unwrap().statics.insert(key, found.clone());
        found
    }

    /// Obstacle-aware grid distance (tiles) between `start` and `end` when either is a POI, else None.
    pub fn poi_distance(&self, start: Point, end: Point) -> Option<f64> {
        let poi = self.poi.as_deref()?;
        if let Some(b) = poi.poi_index(end) {
            return poi.grid_distance(start, b);
        }
        poi.grid_distance(end, poi.poi_index(start)?)
    }

    pub(super) fn ticks(&self, start: Point, waypoints: &[Point]) -> i64 {
        let mut prev = start;
        waypoints
            .iter()
            .map(|&p| {
                let t = walk_ticks(prev, p, self.speed);
                prev = p;
                t
            })
            .sum()
    }

    /// Waypoints from `start` to `end` and the total walk ticks, with `built` (sorted) tiles blocked on top of
    /// `sites.walk_blocked`.
    pub fn route(&self, start: Point, end: Point, built: &Arc<[Tile]>) -> SimResult<Route> {
        if dist(start, end) <= 0.1 {
            return Ok((Arc::from(Vec::new()), 0));
        }
        if let Some(found) = self.poi_route(start, end).or_else(|| self.static_route(start, end)) {
            return Ok(found);
        }
        let key = route_key(start, end);
        let dkey = (key, built.clone());
        if let Some(found) = self.caches.lock().unwrap().dynamic.get(&dkey) {
            return Ok(found.clone());
        }
        let extra: FxHashSet<Tile> = built.iter().copied().collect();
        let map = WalkMap::new(vec![&self.sites.walk_blocked, &extra]);
        let waypoints = map.route(start, end).map_err(|e| SimError(e.to_string()))?;
        let ticks = self.ticks(start, &waypoints);
        let found: Route = (Arc::from(waypoints), ticks);
        self.caches.lock().unwrap().dynamic.insert(dkey, found.clone());
        Ok(found)
    }

    pub fn walk_time(&self, start: Point, end: Point) -> SimResult<i64> {
        Ok(self.route(start, end, &Arc::from(Vec::new()))?.1)
    }

    pub fn static_len(&self) -> usize {
        self.caches.lock().unwrap().statics.len()
    }
}
