//! Hand-crafting queue, recipe and tech unlock checks, and waiting for items.

use super::*;

/// How a hand-craft checks recipe unlocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnlockCheck {
    /// No checks (Steel Axe% macro model).
    Off,
    /// Strict crafting: scheduled unlocks, waiting for near-ready queued ingredients.
    Scheduled,
    /// Micro actions: unlocked at the current tick, no waits.
    Now,
}

/// Item counts: missing items count 0, and counts may go negative.

impl<'a> SimState<'a> {
    pub fn craft(&mut self, recipe: &str, count: i64, comment: &str) -> SimResult<()> {
        let unlock = if self.cfg.strict_crafting { UnlockCheck::Scheduled } else { UnlockCheck::Off };
        self.craft_with(recipe, count, comment, unlock)
    }

    /// Queue a hand-craft without any hidden wait: the recipe and every intermediate it hand-crafts must be unlocked
    /// now (trigger techs from smelted plates and crafted labs, see [`SimState::recipe_unlocked_now`]) and the raw
    /// ingredients already in inventory. Fails, leaving the state unchanged, otherwise. Leftover intermediates land
    /// when the queue finishes, as in strict crafting.
    pub fn craft_now(&mut self, recipe: &str, count: i64, comment: &str) -> SimResult<()> {
        self.craft_with(recipe, count, comment, UnlockCheck::Now)
    }

    pub(super) fn craft_with(&mut self, recipe: &str, count: i64, comment: &str, unlock: UnlockCheck) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        self.sync_crafts();
        match unlock {
            UnlockCheck::Scheduled => {
                self.check_handcraft(recipe)?;
                self.wait_for_pending_ingredients(recipe);
            }
            UnlockCheck::Now => self.check_handcraft_now(recipe)?,
            UnlockCheck::Off => {}
        }
        let mut leftovers = Vec::new();
        let original_inv = (unlock != UnlockCheck::Off || self.cfg.slot_limit.is_some()).then(|| self.inv.clone());
        let dur_ticks = match self.consume_for_craft(recipe, count, &mut leftovers, unlock) {
            Ok(ticks) => ticks,
            Err(err) => {
                if let Some(inv) = original_inv { self.inv = inv; }
                return Err(err);
            }
        };
        let p = self.p;
        let r = &p.recipes[recipe];
        let (prod_item, prod_amt) = (r.products[0].0.as_str(), r.products[0].1 as i64);
        if self.cfg.slot_limit.is_some() {
            leftovers.push((prod_item, prod_amt * count));
            let room = self.check_inventory_additions(&leftovers);
            leftovers.pop();
            if let Err(err) = room {
                self.inv = original_inv.unwrap();
                return Err(err);
            }
        }
        if self.record_steps {
            let mut s = Self::step(StepKind::Craft, comment);
            s.recipe = Some(r.name.clone());
            s.amount = Some(count);
            self.push(s);
        }
        self.tick += 1;
        // Only a sim queue idle for longer than the runner's may lag it surely ran dry there too, so this craft starts
        // a new run.
        if self.tick - self.craft_end > self.queue_lag() {
            self.queue_since = self.tick;
        }
        let start = self.craft_end.max(self.tick);
        self.craft_end = start + dur_ticks;
        if count > 1 && (self.cfg.trickle_all || recipe == "automation-science-pack") {
            // The queue crafts all intermediates before the final products.
            let unit_ticks = (r.energy * 60.0).ceil() as i64 + 1;
            let sub_ticks = dur_ticks - unit_ticks * count;
            for i in 1..=count {
                self.pending.push((start + sub_ticks + unit_ticks * i + SAFETY, prod_item, prod_amt));
            }
        } else {
            self.pending.push((self.craft_end + SAFETY, prod_item, prod_amt * count));
        }
        self.pending.extend(leftovers.into_iter().map(|(item, n)| (self.craft_end + SAFETY, item, n)));
        Ok(())
    }

    /// Ticks after a hand-craft lands (its `pending` tick, which includes [`SAFETY`]) before the character surely
    /// holds it. The runner's queue keeps the drift it had when its current run started, while the character can
    /// catch up on the sim (reach-limited steps fire before the sim's reach entry, and the waits after them end
    /// early). So the lag grows with the run's age, by a tick per [`QUEUE_CATCH_UP`].
    pub fn queue_lag(&self) -> i64 {
        (QUEUE_LAG + (self.tick - self.queue_since).max(0) / QUEUE_CATCH_UP).min(QUEUE_LAG_MAX)
    }

    /// Raw items (those the character cannot hand-craft) held inventory falls short of for `count` `recipe`, crafting
    /// intermediates through as the queue would.
    pub fn craft_shortfall(&self, recipe: &str, count: i64) -> Vec<(&'a str, i64)> {
        fn walk<'a>(p: &'a Prototypes, inv: &mut Inventory<'a>, recipe: &str, count: i64, out: &mut Vec<(&'a str, i64)>) {
            let Some(r) = p.recipes.get(recipe) else { return };
            for (ing, amt) in &r.ingredients {
                let ing: &'a str = ing.as_str();
                let (need, have) = (*amt as i64 * count, inv.get(ing));
                if have >= need {
                    inv.add(ing, -need);
                    continue;
                }
                inv.set(ing, 0);
                let short = need - have;
                match p.recipes.get(ing).filter(|_| p.handcraftable(ing)) {
                    Some(sub) => {
                        let per = (sub.products[0].1 as i64).max(1);
                        let runs = (short + per - 1) / per;
                        walk(p, inv, ing, runs, out);
                        inv.add(ing, runs * per - short);
                    }
                    None => match out.iter_mut().find(|e| e.0 == ing) {
                        Some(e) => e.1 += short,
                        None => out.push((ing, short)),
                    },
                }
            }
        }
        let mut out = Vec::new();
        walk(self.p, &mut self.inv.clone(), recipe, count, &mut out);
        out
    }

    pub(super) fn check_handcraft(&self, recipe: &str) -> SimResult<()> {
        if !self.p.handcraftable(recipe) {
            sim_bail!("{recipe} is not hand-craftable");
        }
        if self.unlock_tick(recipe).is_none_or(|t| t > self.tick) {
            sim_bail!("{recipe} is locked at tick {}", self.tick);
        }
        Ok(())
    }

    pub(super) fn check_handcraft_now(&mut self, recipe: &str) -> SimResult<()> {
        if !self.p.handcraftable(recipe) {
            sim_bail!("{recipe} is not hand-craftable");
        }
        if !self.recipe_unlocked_now(recipe) {
            sim_bail!("{recipe} is locked at tick {}", self.tick);
        }
        Ok(())
    }

    /// Whether `recipe` is unlocked at the current tick: enabled from the start, scheduled research
    /// ([`SimState::unlock_tick`]), or a trigger technology whose trigger the sim has met (`craft-item` of smelted
    /// iron or copper plates, which wreck plates do not count toward, or of a crafted lab).
    pub fn recipe_unlocked_now(&mut self, recipe: &str) -> bool {
        let p = self.p;
        let Some(r) = p.recipes.get(recipe) else { return false };
        if r.enabled || self.unlock_tick(recipe).is_some_and(|t| t <= self.tick) {
            return true;
        }
        p.technologies
            .values()
            .filter(|t| t.unlocks_recipes.iter().any(|u| u == recipe))
            .any(|t| self.tech_unlocked_now(&t.name, 0))
    }

    /// Whether `tech` is researched at the current tick (see [`SimState::recipe_unlocked_now`]).
    pub fn tech_unlocked_now(&mut self, tech: &str, depth: usize) -> bool {
        let p = self.p;
        let Some(t) = p.technologies.get(tech) else { return false };
        if self.tech_done_tick(tech).is_some_and(|done| done <= self.tick) {
            return true;
        }
        if depth > 8 || !t.prerequisites.iter().all(|pre| self.tech_unlocked_now(pre, depth + 1)) {
            return false;
        }
        let Some(trigger) = &t.research_trigger else {
            let model = self.factory.as_ref().and_then(|f| f.research.as_ref());
            return model
                .and_then(|m| m.predict_done(tech))
                .is_some_and(|done| done + RESEARCH_GATE_MARGIN <= self.tick);
        };
        if trigger.get("type").and_then(serde_json::Value::as_str) != Some("craft-item") {
            return false;
        }
        let count = trigger.get("count").and_then(serde_json::Value::as_i64).unwrap_or(1);
        match trigger.get("item").and_then(serde_json::Value::as_str) {
            Some("iron-plate") => self.iron_smelted_total() >= count,
            Some("copper-plate") => self.copper_smelted_total() >= count,
            Some("lab") => count <= 1 && self.lab_crafted(),
            _ => false,
        }
    }

    /// Whether a lab has finished hand-crafting (held, placed, or in a research model).
    pub(super) fn lab_crafted(&self) -> bool {
        self.inv.get("lab") > 0
            || self.labs_built > 0
            || self.factory.as_ref().and_then(|f| f.research.as_ref()).is_some_and(|m| !m.labs.is_empty())
    }

    pub(super) fn wait_for_pending_ingredients(&mut self, recipe: &str) {
        if self.pending.is_empty() {
            return;
        }
        pub(super) fn collect<'a>(p: &'a Prototypes, recipe: &str, items: &mut FxHashSet<&'a str>) {
            if let Some(r) = p.recipes.get(recipe) {
                for (ingredient, _) in &r.ingredients {
                    if items.insert(ingredient) && p.handcraftable(ingredient) {
                        collect(p, ingredient, items);
                    }
                }
            }
        }

        // Branches share immutable recipe trees and copy the cache only on first use of a recipe.
        let cache = &mut self.factory.get_or_insert_with(Box::default).ingredients;
        if !cache.contains_key(recipe) {
            let mut items = FxHashSet::default();
            collect(self.p, recipe, &mut items);
            Arc::make_mut(cache).insert(self.p.recipes[recipe].name.as_str(), Arc::new(items));
        }
        let ingredients = cache[recipe].clone();
        while let Some((ready, item, _)) = self.pending.iter().copied().find(|&(t, item, _)| {
            t > self.tick && t - self.tick <= PENDING_GUARD && ingredients.contains(item)
        }) {
            self.wait_until(ready, &note!(self, "Wait for queued {item} before crafting {recipe}"));
        }
    }

    /// Deduct ingredients (hand-crafting intermediates as Factorio does) and return total crafting ticks.
    pub(super) fn consume_for_craft(
        &mut self, recipe: &str, count: i64, leftovers: &mut Vec<(&'a str, i64)>, unlock: UnlockCheck,
    ) -> SimResult<i64> {
        let p = self.p;
        let Some(r) = p.recipes.get(recipe) else { sim_bail!("unknown recipe {recipe}") };
        let mut total_ticks = ((r.energy * 60.0).ceil() as i64 + 1) * count; // +1 tick per craft in 2.1's queue
        for (ing, amt) in &r.ingredients {
            let ing: &'a str = ing.as_str();
            let (need, have) = (*amt as i64 * count, self.inv.get(ing));
            if have >= need {
                self.inv.add(ing, -need);
                continue;
            }
            // Whether a queued batch of the intermediate has landed when the runner queues this craft depends on
            // drift, and the offline validator crafts instantly (so it always takes the queued batch): only craft
            // through an intermediate when none of it is still queued.
            if unlock == UnlockCheck::Now
                && let Some(&(ready, _, _)) = self.pending.iter().find(|e| e.1 == ing && e.0 > self.tick)
            {
                sim_bail!("{ing} queued to land at {ready} makes crafting {count}x {recipe} ambiguous");
            }
            self.inv.set(ing, 0);
            let short = need - have;
            let Some(sub) = p.recipes.get(ing) else {
                sim_bail!("missing {short} raw ingredient {ing} to craft {count}x {recipe}")
            };
            let sub_prod = sub.products[0].1 as i64;
            let sub_times = (short + sub_prod - 1) / sub_prod;
            match unlock {
                UnlockCheck::Scheduled => self.check_handcraft(ing)?,
                UnlockCheck::Now => self.check_handcraft_now(ing)?,
                UnlockCheck::Off => {}
            }
            total_ticks += self.consume_for_craft(ing, sub_times, leftovers, unlock)?;
            let leftover = sub_times * sub_prod - short;
            if leftover > 0 {
                if unlock != UnlockCheck::Off {
                    leftovers.push((ing, leftover));
                } else {
                    self.inv.add(ing, leftover);
                }
            }
        }
        Ok(total_ticks)
    }

    /// Return the tick `need` `item` are in inventory. A step missing items retries silently while the character
    /// walks, so a `wait` is only added when the items would not be ready on arrival.
    pub fn wait_for_item(&mut self, item: &str, need: i64) -> SimResult<i64> {
        self.sync_crafts();
        let mut available = self.inv.get(item);
        if available >= need {
            return Ok(self.tick);
        }
        // The hand-crafting queue finishes in order. Use the batch that completes the requested quantity.
        let mut found = None;
        for &(ready, product, count) in &self.pending {
            if product != item {
                continue;
            }
            available += count;
            if available >= need {
                found = Some(ready);
                break;
            }
        }
        let Some(ready) = found else { sim_bail!("missing {need} {item} (have {})", self.inv.get(item)) };
        if ready > self.walk_end - ARRIVAL_MARGIN {
            self.wait(ready - self.tick, "");
        }
        Ok(ready)
    }
}
