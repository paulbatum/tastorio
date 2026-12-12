//! Character actions: walking, waiting, reach, building, inventory transfers, and mining.

use super::*;

impl<'a> SimState<'a> {
    pub fn sync_crafts(&mut self) {
        if self.factory.as_ref().is_some_and(|f| f.research.is_some()) {
            self.advance_research(self.tick);
        }
        if let Some(t) = self.tracer.as_deref_mut() {
            t.close_open(self.tick);
        }
        let tick = self.tick;
        self.landed.retain(|e| e.0 > tick - LANDED_KEEP);
        if self.pending.is_empty() {
            return;
        }
        let mut i = 0;
        while i < self.pending.len() {
            let (ready, item, count) = self.pending[i];
            if ready <= tick {
                self.inv.add(item, count);
                self.landed.push(self.pending.remove(i));
            } else {
                i += 1;
            }
        }
    }

    pub fn wait_until(&mut self, tick: i64, comment: &str) {
        if tick > self.tick {
            self.wait(tick - self.tick, comment);
        }
    }

    pub fn wait(&mut self, ticks: i64, comment: &str) {
        if ticks <= 0 {
            return;
        }
        if self.record_steps {
            let mut s = Self::step(StepKind::Wait, comment);
            s.ticks = Some(ticks);
            self.push(s);
        }
        self.tick += ticks;
        self.sync_crafts();
    }

    pub(super) fn route_waypoints(&self, target: Point) -> SimResult<Arc<[Point]>> {
        #[cfg(test)]
        if let Some(w) = &self.fixed_route {
            let mut w = w.clone();
            w.push(target);
            return Ok(Arc::from(w));
        }
        Ok(self.route_cache.route(self.pos, target, &self.built)?.0)
    }

    /// Walk to `target`. The runner issues one `walk` step per waypoint, each waiting for the previous walk to
    /// arrive, and runs the steps after the last one while it walks: `tick` moves to the start of the final leg.
    pub fn walk_to(&mut self, target: Point, comment: &str) -> SimResult<()> {
        if dist(self.pos, target) <= 0.1 {
            return Ok(());
        }
        let (before, last): (i64, (Point, Point, i64));
        let fast = self.fast_routing && !self.record_steps;
        // Search walks take the exact route when it does not depend on what has been built (between layout POIs, or
        // clear of every planned building); other fast walks are estimated.
        let exact = if fast {
            self.route_cache.poi_route(self.pos, target).or_else(|| self.route_cache.static_route(self.pos, target)).map(|r| r.0)
        } else {
            None
        };
        if fast && exact.is_none() {
            before = 0;
            last = (self.pos, target, self.estimated_walk_ticks(target));
        } else {
            let waypoints = match exact {
                Some(w) => w,
                None => self.route_waypoints(target)?,
            };
            if self.record_steps {
                let first = self.steps.len();
                for &w in waypoints.iter() {
                    let c = if w == target { comment } else { "Walk around obstacles" };
                    let mut s = Self::step_at(StepKind::Walk, w, "");
                    s.comment = Some(c.to_string());
                    self.push(s);
                }
                if let Some(t) = self.tracer.as_deref_mut() {
                    t.walk_legs(first, self.pos, &waypoints, self.route_cache.speed);
                }
            }
            let mut prev = self.pos;
            let mut sum = 0;
            let mut leg = (prev, prev, 0);
            for (i, &w) in waypoints.iter().enumerate() {
                let t = walk_ticks(prev, w, self.speed);
                if i + 1 < waypoints.len() {
                    sum += t;
                } else {
                    leg = (prev, w, t);
                }
                prev = w;
            }
            before = sum;
            last = leg;
            if !fast && self.cfg.pad_estimated_walks && self.route_cache.poi_route(self.pos, target).is_none() && self.route_cache.static_route(self.pos, target).is_none() {
                // Search estimated this walk. Arrive no earlier than it planned, so takes find what it credited.
                let pad = self.estimated_walk_ticks(target) - (before + last.2);
                if pad > 0 {
                    self.wait(pad, &note!(self, "Match planned walk timing"));
                }
            }
        }
        let start = self.tick.max(self.walk_end) + before;
        let (a, b, ticks) = last;
        self.leg = Some((start, a, b, ticks));
        self.walk_end = start + ticks;
        self.tick = start;
        self.pos = target;
        self.sync_crafts();
        Ok(())
    }

    /// Search's walk estimate from here to `target` when no exact route is precomputed.
    pub(super) fn estimated_walk_ticks(&self, target: Point) -> i64 {
        let euclid = walk_ticks(self.pos, target, self.speed);
        match self.route_cache.poi_distance(self.pos, target) {
            // Grid distance already includes detours (in the runner's octile metric).
            Some(d) => euclid.max((d / self.speed).ceil() as i64),
            None => {
                let factor = if dist(self.pos, target) > 25.0 { 1.15 } else { 1.05 };
                (euclid as f64 * factor).ceil() as i64
            }
        }
    }

    pub fn arrive(&mut self) {
        if self.walk_end > self.tick {
            self.tick = self.walk_end;
            self.sync_crafts();
        }
    }

    /// First tick a reach-limited step (build, put, take, recipe) aimed at `target` can run. The runner retries
    /// such steps every tick, so they fire as soon as the final walk leg brings `target` into reach.
    pub fn reach_tick(&self, target: Point) -> i64 {
        let Some((start, a, b, ticks)) = self.leg else { return self.tick };
        if self.walk_end <= self.tick {
            return self.tick;
        }
        let path = walk_path(a, b);
        let entry = reach_entry_distance(&path, target, self.reach_entry);
        let length = dist(path[0], path[1]) + dist(path[1], path[2]);
        match entry {
            Some(entry) if length > 0.0 => {
                self.walk_end.min(self.tick.max(start + (ticks as f64 * entry / length).ceil() as i64))
            }
            _ => self.walk_end,
        }
    }

    /// Advance to the tick a reach-limited step aimed at `target` runs (no earlier than `not_before`).
    pub fn reach_at(&mut self, target: Point, not_before: i64) {
        let tick = self.reach_tick(target).max(not_before);
        if tick > self.tick {
            self.tick = tick;
            self.sync_crafts();
        }
    }

    pub fn ensure_stand(&mut self, stand: Point, target: Point, comment: &str) -> SimResult<()> {
        if dist(self.pos, target) > self.reach {
            self.walk_to(stand, comment)?;
        }
        Ok(())
    }

    pub fn build(&mut self, placement: &EntityPlacement, comment: &str) -> SimResult<()> {
        let tiles = placement_tiles(placement, self.p);
        let here = Tile::containing(self.pos);
        if tiles.contains(&here) {
            // Step off the footprint so we never trap ourselves.
            let mut best: Option<(f64, Point)> = None;
            for dx in -3..4 {
                for dy in -3..4 {
                    let t = Tile::new(here.x + dx, here.y + dy);
                    let pt = t.centre();
                    if tiles.contains(&t) || !self.clear(pt) {
                        continue;
                    }
                    let d = dist(pt, self.pos);
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, pt));
                    }
                }
            }
            if let Some((_, pt)) = best {
                self.walk_to(pt, "Step clear of build footprint")?;
            }
        }
        let item = self.intern(&placement.item);
        let ready = self.wait_for_item(item, 1)?;
        self.reach_at(placement.position, ready);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Build, placement.position, comment);
            s.item = Some(placement.item.clone());
            s.direction = placement.direction.map(|d| d.as_str().to_string());
            self.push(s);
        }
        self.inv.add(item, -1);
        self.tick += 1;
        if !self.cfg.non_blocking_items.contains(&item) {
            let mut all: Vec<Tile> = self.built.iter().copied().chain(tiles).collect();
            all.sort();
            all.dedup();
            self.built = Arc::from(all);
        }
        self.sync_crafts();
        Ok(())
    }

    /// An item name with the prototypes' lifetime.
    pub(super) fn intern(&self, item: &str) -> &'a str {
        let p = self.p;
        if let Some(i) = p.items.get(item) {
            return i.name.as_str();
        }
        if let Some(r) = p.recipes.get(item) {
            return r.name.as_str();
        }
        Box::leak(item.to_string().into_boxed_str())
    }

    pub fn put(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) -> SimResult<()> {
        if amount <= 0 {
            return Ok(());
        }
        let ready = self.wait_for_item(item, amount)?;
        self.reach_at(pos, ready);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Put, pos, comment);
            s.item = Some(item.to_string());
            s.amount = Some(amount);
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, -amount);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }

    pub(super) fn inventory_with_pending(&self) -> Inventory<'a> {
        let mut inv = self.inv.clone();
        for &(_, item, count) in &self.pending {
            inv.add(item, count);
        }
        inv
    }

    pub fn slots_with_pending(&self) -> i64 {
        self.inventory_with_pending().slots(self.p)
    }

    pub(super) fn check_inventory_additions(&self, additions: &[(&str, i64)]) -> SimResult<()> {
        if let Some(limit) = self.cfg.slot_limit {
            let mut inv = self.inventory_with_pending();
            for &(item, count) in additions {
                inv.add(self.intern(item), count);
            }
            let slots = inv.slots(self.p);
            if slots > limit {
                sim_bail!("inventory would use {slots} slots (limit {limit})");
            }
        }
        Ok(())
    }

    // Legacy opening tasks call take/mine as infallible actions. Preserve a failure until
    // the search checks the task, even if a later put in that same task frees a slot.
    pub(super) fn remember_inventory_result(&mut self, result: SimResult<()>) {
        if let Err(error) = result {
            self.factory.get_or_insert_with(Box::default).inventory_error.get_or_insert(error);
        }
    }

    pub(crate) fn check_task_inventory(&self) -> SimResult<()> {
        match self.factory.as_ref().and_then(|f| f.inventory_error.as_ref()) {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    pub fn take(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) {
        let result = self.try_take(pos, item, amount, inventory, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_take(&mut self, pos: Point, item: &str, amount: i64, inventory: &str, comment: &str) -> SimResult<()> {
        if amount <= 0 {
            return Ok(());
        }
        self.check_inventory_additions(&[(item, amount)])?;
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Take, pos, comment);
            s.item = Some(item.to_string());
            s.amount = Some(amount);
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, amount);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }

    /// Take every `item` (no amount) so the real inventory is always >= the simulated `conservative_amt`.
    pub fn take_all(&mut self, pos: Point, item: &str, conservative_amt: i64, inventory: &str, comment: &str) -> SimResult<()> {
        self.check_inventory_additions(&[(item, conservative_amt)])?;
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Take, pos, comment);
            s.item = Some(item.to_string());
            s.inventory = Some(inventory.to_string());
            self.push(s);
        }
        let item = self.intern(item);
        self.inv.add(item, conservative_amt);
        self.tick += 1;
        self.sync_crafts();
        Ok(())
    }

    pub fn mine_entity(&mut self, pos: Point, ticks: i64, yields: &[(&str, i64)], comment: &str) {
        let result = self.try_mine_entity(pos, ticks, yields, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_mine_entity(&mut self, pos: Point, ticks: i64, yields: &[(&str, i64)], comment: &str) -> SimResult<()> {
        self.check_inventory_additions(yields)?;
        self.arrive();
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Mine, pos, comment);
            s.amount = Some(1);
            self.push(s);
        }
        self.tick += ticks;
        for &(item, amt) in yields {
            let item = self.intern(item);
            self.inv.add(item, amt);
        }
        self.sync_crafts();
        Ok(())
    }

    pub fn mine_ore(&mut self, pos: Point, count: i64, ticks_per_ore: i64, item: &str, comment: &str) {
        let result = self.try_mine_ore(pos, count, ticks_per_ore, item, comment);
        self.remember_inventory_result(result);
    }

    pub fn try_mine_ore(&mut self, pos: Point, count: i64, ticks_per_ore: i64, item: &str, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        self.check_inventory_additions(&[(item, count)])?;
        self.arrive();
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Mine, pos, comment);
            s.amount = Some(count);
            self.push(s);
        }
        self.tick += count * ticks_per_ore;
        let item = self.intern(item);
        self.inv.add(item, count);
        self.sync_crafts();
        Ok(())
    }

    pub fn set_tech(&mut self, tech: &'static str, comment: &str) {
        if self.record_steps {
            let mut s = Self::step(StepKind::Tech, comment);
            s.tech = Some(tech.to_string());
            self.push(s);
        }
        self.active_tech = Some(tech);
    }

    pub fn set_recipe(&mut self, pos: Point, recipe: &str, comment: &str) {
        self.reach_at(pos, 0);
        if self.record_steps {
            let mut s = Self::step_at(StepKind::Recipe, pos, comment);
            s.recipe = Some(recipe.to_string());
            self.push(s);
        }
        self.tick += 1;
        self.sync_crafts();
    }

    pub fn pause(&mut self, comment: &str) {
        if self.record_steps {
            self.push(Self::step(StepKind::Pause, comment));
        }
    }
}
