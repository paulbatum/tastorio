//! Machine placement and servicing: smelters, the coal loop, stone drills, and labs.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct CoalLoopState<'a> {
    pub coal_loop: &'a CoalLoop,
    pub start_tick: i64,
    pub taken: Vec<i64>,
}

impl CoalLoopState<'_> {
    /// Each drill nets >= 1 coal per 300 ticks, capped at 46 so >= 4 coal always stays in the loop.
    pub fn available(&self, idx: usize, now: i64) -> i64 {
        let elapsed = (now - self.start_tick - 300).max(0);
        46.min((elapsed.div_euclid(300) - self.taken[idx]).max(0))
    }

    pub fn total_available(&self, now: i64) -> i64 {
        (0..self.coal_loop.drills.len()).map(|i| self.available(i, now)).sum()
    }
}

/// Stock re-accrues only from the preceding take (time spent at the cap is lost).
pub(super) fn saturated_stock((stock, tick): (i64, i64), now: i64) -> i64 {
    (stock + (now - tick).max(0) / 300).min(46)
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoneDrillState {
    /// Drill position.
    pub drill: Point,
    pub chest: Point,
    pub stand: Point,
    pub start_tick: i64,
    pub fuel_until: i64,
    pub taken: i64,
}

impl StoneDrillState {
    pub fn new(drill: Point, chest: Point, stand: Point, start_tick: i64, fuel_until: i64) -> Self {
        Self { drill, chest, stand, start_tick, fuel_until, taken: 0 }
    }

    pub fn available(&self, now: i64) -> i64 {
        let elapsed = now.min(self.fuel_until) - self.start_tick - 240;
        if elapsed < 250 {
            return 0;
        }
        (elapsed.div_euclid(250) - self.taken).max(0)
    }
}

impl<'a> SimState<'a> {
    /// Activate split refuelling, including smelters placed by a shared opening.
    pub fn enable_fuel_bounds(&mut self) {
        self.cfg.split_smelter_fuel = true;
        let factory = self.factory.get_or_insert_with(Box::default);
        for (bounds, smelters) in factory.smelter_fuel.iter_mut().zip([&self.iron_smelters, &self.copper_smelters]) {
            for sm in &smelters[bounds.len()..] {
                bounds.push(FuelBounds2::new(sm.drill_fuel_put));
            }
        }
    }

    /// The shared burner opening seeds both slots equally. Powered expansions can
    /// start with the same furnace-to-drill ratio as their subsequent top-ups.
    pub(crate) fn initial_furnace_fuel(&self, drill_fuel: i64) -> i64 {
        if self.cfg.split_smelter_fuel && self.factory.as_ref().is_some_and(|f| f.power.is_some()) {
            (3 * drill_fuel + 4) / 5
        } else {
            drill_fuel
        }
    }

    pub fn place_smelter(
        &mut self,
        slot: &DrillFurnaceSlot,
        metal: Metal,
        fuel_amount: i64,
        label: &str,
        fuel_item: &str,
    ) -> SimResult<()> {
        if self.cfg.split_smelter_fuel && !(0..=45).contains(&fuel_amount) {
            sim_bail!("initial smelter fuel must fit the 45-item limit");
        }
        self.ensure_stand(slot.stand, slot.drill, &note!(self, "Walk to {label}"))?;
        let drill = EntityPlacement { item: "burner-mining-drill".into(), position: slot.drill, direction: Some(slot.direction) };
        self.build(&drill, &note!(self, "Place {label} drill"))?;
        let furnace = EntityPlacement { item: "stone-furnace".into(), position: slot.furnace, direction: None };
        self.build(&furnace, &note!(self, "Place {label} furnace"))?;
        self.put(slot.drill, fuel_item, fuel_amount, "fuel", &note!(self, "Fuel {label} drill"))?;
        let furnace_fuel = self.initial_furnace_fuel(fuel_amount);
        self.put(slot.furnace, fuel_item, furnace_fuel, "fuel", &note!(self, "Fuel {label} furnace"))?;
        // First ore takes 240 ticks + 192 ticks to smelt: count plates from tick + 192 + SAFETY.
        let mut sm = Smelter::new(slot.clone(), metal.plate(), self.tick + 192 + SAFETY, self.tick + fuel_amount * fuel_ticks(fuel_item));
        sm.drill_fuel_put = fuel_amount;
        sm.furnace_fuel_put = furnace_fuel;
        sm.drill_attach = self.tick;
        sm.drill_energy_kj = fuel_amount * fuel_kj(fuel_item);
        sm.drill_burner.last_item = fuel_name(fuel_item);
        sm.furnace_burner.last_item = fuel_name(fuel_item);
        sm.refresh_buffer();
        if self.cfg.split_smelter_fuel {
            self.enable_fuel_bounds();
            let mut bounds = FuelBounds2::new(fuel_amount);
            bounds.furnace.put = furnace_fuel;
            self.factory.as_mut().unwrap().smelter_fuel[metal as usize].push(bounds);
        }
        self.smelters_mut(metal).push(sm);
        Ok(())
    }

    pub fn feed_smelter_ore(&mut self, metal: Metal, idx: usize, count: i64, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        let slot = self.smelters(metal)[idx].slot.clone();
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {} cluster", metal.plate()))?;
        self.put(slot.furnace, metal.ore(), count, "input", comment)?;
        let tick = self.tick;
        self.smelters_mut(metal)[idx].put_ore(tick, count);
        Ok(())
    }

    /// Walk as needed and harvest ready plates from `metal` smelters; optionally top up fuel, keeping
    /// `reserve_coal`.
    pub fn harvest_smelters(
        &mut self,
        metal: Metal,
        refuel_coal: i64,
        stop_at: Option<i64>,
        reserve_coal: i64,
    ) -> SimResult<i64> {
        let item = metal.plate();
        let mut total = 0;
        if self.cfg.split_smelter_fuel {
            self.enable_fuel_bounds();
        }
        for i in 0..self.smelters(metal).len() {
            if stop_at.is_some_and(|stop| self.inv.get(item) >= stop) && refuel_coal <= 0 {
                break;
            }
            let (taken, fuelled) = self.harvest_smelter(metal, i, refuel_coal, stop_at, reserve_coal)?;
            total += taken;
            if stop_at.is_some_and(|stop| self.inv.get(item) >= stop) && !fuelled {
                break;
            }
        }
        Ok(total)
    }

    pub(crate) fn harvest_smelter(
        &mut self, metal: Metal, i: usize, refuel_coal: i64, stop_at: Option<i64>, reserve_coal: i64,
    ) -> SimResult<(i64, bool)> {
        let item = metal.plate();
        let mut total = 0;
        let tick = self.tick;
        let avail = self.smelters_mut(metal)[i].available(tick);
        let fuel_until = self.smelters(metal)[i].fuel_until;
        let (has_drill, furnace_tracked) = (self.smelters(metal)[i].has_drill, self.smelters(metal)[i].furnace_tracked);
        let (drill_coal, furnace_coal, threshold) = if self.cfg.split_smelter_fuel {
            let bounds = self.factory.as_ref().unwrap().smelter_fuel[metal as usize][i];
            let (d, f) = bounds.top_up(&self.smelters(metal)[i], refuel_coal.max(0));
            (d, f, 4000)
        } else {
            (refuel_coal, refuel_coal, 2500)
        };
        let drill_coal = if has_drill { drill_coal } else { 0 };
        let need_fuel = drill_coal + furnace_coal > 0
            && fuel_until - self.tick < threshold
            && self.inv.get("coal") - reserve_coal >= drill_coal + furnace_coal;
        let min_take = if refuel_coal > 0 { 3 } else { 1 };
        if avail < min_take && !need_fuel {
            return Ok((0, false));
        }
        let slot = self.smelters(metal)[i].slot.clone();
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {item} cluster"))?;
        if self.cfg.split_smelter_fuel && need_fuel && drill_coal > 0 {
            let drill = &self.p.entities["burner-mining-drill"];
            let drill_box = at(drill.collision_box, slot.drill);
            let reach = self.p.character.reach_distance - 0.15;
            if crate::validator::distance(self.pos, drill_box) > reach {
                self.walk_to(slot.stand, "Walk to refuel drill")?;
            }
        }
        self.reach_at(slot.furnace, 0);
        let tick = self.tick;
        let mut avail = self.smelters_mut(metal)[i].available(tick);
        if let Some(stop) = stop_at {
            avail = avail.min((stop - self.inv.get(item)).max(0));
        }
        if avail >= min_take {
            let comment = note!(self, "Take {item} (~{avail}+)");
            self.take_all(slot.furnace, item, avail, "output", &comment)?;
            self.drain_smelter(metal, i);
            total = avail;
        }
        if need_fuel {
            self.put(slot.drill, "coal", drill_coal, "fuel", "Refuel drill")?;
            self.put(slot.furnace, "coal", furnace_coal, "fuel", "Refuel furnace")?;
            let (tick, restart, margin) = (self.tick, self.cfg.runner_bounds, self.restart_margin());
            let sm = &mut self.smelters_mut(metal)[i];
            if drill_coal > 0 {
                if restart {
                    sm.restart_drill_if_dry(tick, margin);
                }
                sm.refuel(tick, drill_coal, "coal");
            }
            if furnace_tracked && furnace_coal > 0 {
                sm.refuel_furnace(tick, furnace_coal, "coal");
            } else {
                sm.furnace_fuel_put += furnace_coal;
                sm.furnace_burner.last_item = Some("coal");
            }
            if self.cfg.split_smelter_fuel {
                let bounds = &mut self.factory.as_mut().unwrap().smelter_fuel[metal as usize][i];
                bounds.drill.put += drill_coal;
                bounds.furnace.put += furnace_coal;
            }
        }
        Ok((total, need_fuel))
    }

    pub(super) fn extra_loop_count(&self) -> usize {
        self.factory.as_ref().map_or(0, |factory| factory.extra_coal_loops.len())
    }

    pub(super) fn coal_loop_state(&self, l: usize) -> Option<&CoalLoopState<'a>> {
        if l == 0 { self.coal_state.as_ref() } else { self.factory.as_ref()?.extra_coal_loops.get(l - 1) }
    }

    pub(super) fn loop_stock(&self, l: usize, i: usize) -> i64 {
        if self.cfg.coal_saturation {
            saturated_stock(self.factory.as_ref().unwrap().loop_sat[l][i], self.tick)
        } else {
            self.coal_loop_state(l).unwrap().available(i, self.tick)
        }
    }

    pub fn harvest_coal_loop(&mut self) -> SimResult<i64> {
        let mut gained = 0;
        for l in 0..=self.extra_loop_count() {
            gained += self.harvest_loop_at(l)?;
        }
        Ok(gained)
    }

    pub(crate) fn harvest_loop_at(&mut self, l: usize) -> SimResult<i64> {
        let mut gained = 0;
        let Some(cs) = self.coal_loop_state(l) else { return Ok(0) };
        let coal_loop = cs.coal_loop;
        if self.cfg.coal_saturation && self.factory.as_ref().and_then(|f| f.loop_sat.get(l)).is_none_or(Vec::is_empty) {
            let stock = cs.taken.iter().map(|&taken| (0, if taken == 0 { cs.start_tick + 300 } else { self.tick })).collect();
            let sat = &mut self.factory.get_or_insert_with(Box::default).loop_sat;
            if sat.len() <= l {
                sat.resize_with(l + 1, Vec::new);
            }
            sat[l] = stock;
        }
        let total: i64 = (0..coal_loop.drills.len()).map(|i| self.loop_stock(l, i)).sum();
        if total < if l == 0 { 1 } else { 8 } {
            return Ok(0);
        }
        self.walk_to(coal_loop.stand, "Walk to coal loop")?;
        for (i, d) in coal_loop.drills.iter().enumerate() {
            self.reach_at(d.position, 0);
            let avail = self.loop_stock(l, i);
            if avail == 0 {
                continue;
            }
            let comment = note!(self, "Take {avail} coal from coal loop");
            let take_tick = self.tick;
            self.try_take(d.position, "coal", avail, "fuel", &comment)?;
            if self.cfg.coal_saturation {
                self.factory.as_mut().unwrap().loop_sat[l][i] = (0, take_tick);
            }
            let cs = if l == 0 { self.coal_state.as_mut().unwrap() } else { &mut self.factory.as_mut().unwrap().extra_coal_loops[l - 1] };
            cs.taken[i] += avail;
            gained += avail;
        }
        Ok(gained)
    }

    pub fn harvest_stone_drills(&mut self, refuel_coal: i64) -> SimResult<i64> {
        let mut gained = 0;
        for i in 0..self.stone_drills.len() {
            gained += self.harvest_stone_at(i, refuel_coal)?;
        }
        Ok(gained)
    }

    pub(crate) fn harvest_stone_at(&mut self, i: usize, refuel_coal: i64) -> SimResult<i64> {
        let mut gained = 0;
        let sd = &self.stone_drills[i];
        let avail = sd.available(self.tick);
        let need_fuel = refuel_coal > 0 && sd.fuel_until - self.tick < 2000 && self.inv.get("coal") >= refuel_coal;
        if avail <= 0 && !need_fuel {
            return Ok(0);
        }
        let (stand, chest, drill) = (sd.stand, sd.chest, sd.drill);
        self.ensure_stand(stand, chest, "Walk to stone drills")?;
        self.reach_at(chest, 0);
        let avail = self.stone_drills[i].available(self.tick);
        if avail > 0 {
            let comment = note!(self, "Take {avail} stone");
            self.try_take(chest, "stone", avail, "chest", &comment)?;
            self.stone_drills[i].taken += avail;
            gained += avail;
        }
        if need_fuel {
            self.put(drill, "coal", refuel_coal, "fuel", "Refuel stone drill")?;
            let tick = self.tick;
            let sd = &mut self.stone_drills[i];
            if tick > sd.fuel_until {
                sd.start_tick += tick - sd.fuel_until;
                sd.fuel_until = tick + refuel_coal * STONE_DRILL_FUEL_TICKS;
            } else {
                sd.fuel_until += refuel_coal * STONE_DRILL_FUEL_TICKS;
            }
        }
        Ok(gained)
    }

    pub fn ensure_coal(&mut self, need: i64) -> SimResult<()> {
        for _ in 0..200 {
            self.harvest_coal_loop()?;
            if self.inv.get("coal") >= need {
                return Ok(());
            }
            if self.coal_state.is_none() && self.extra_loop_count() == 0 {
                sim_bail!("need {need} coal before coal loop is built (have {})", self.inv.get("coal"));
            }
            self.wait(320, "Wait for coal loop");
        }
        sim_bail!("timed out waiting for {need} coal (have {})", self.inv.get("coal"))
    }

    pub fn ensure_stone(&mut self, need: i64) -> SimResult<()> {
        for _ in 0..200 {
            if self.stone_drills.iter().any(|sd| sd.fuel_until - self.tick < 2000) && self.inv.get("coal") < 8 {
                self.harvest_coal_loop()?;
            }
            self.harvest_stone_drills(4)?;
            if self.inv.get("stone") >= need {
                return Ok(());
            }
            if self.stone_drills.is_empty() {
                sim_bail!("need {need} stone before stone drills are built (have {})", self.inv.get("stone"));
            }
            self.wait(240, "Wait for stone drills");
        }
        sim_bail!("timed out waiting for {need} stone (have {})", self.inv.get("stone"))
    }

    /// Harvest plates from `metal` smelters until `inv[plate] >= target_inv`, refuelling from coal beyond
    /// `reserve_coal`.
    pub fn wait_and_harvest_plates(&mut self, metal: Metal, target_inv: i64, refuel_coal: i64, reserve_coal: i64) -> SimResult<()> {
        let item = metal.plate();
        for _ in 0..200 {
            if self.inv.get(item) >= target_inv {
                return Ok(());
            }
            let has_coal_loop = self.coal_state.is_some() || self.extra_loop_count() > 0;
            if refuel_coal > 0 && has_coal_loop {
                let threshold = if self.cfg.split_smelter_fuel { 4000 } else { 2500 };
                let low = self.smelters(metal).iter().filter(|sm| sm.fuel_until - self.tick < threshold).count() as i64;
                if low > 0 && self.inv.get("coal") < 2 * refuel_coal * low {
                    self.ensure_coal(60.min(2 * refuel_coal * low))?;
                }
            }
            let stop_at = if refuel_coal == 0 { Some(target_inv) } else { None };
            self.harvest_smelters(metal, refuel_coal, stop_at, reserve_coal)?;
            if self.inv.get(item) >= target_inv {
                return Ok(());
            }
            let short = target_inv - self.inv.get(item);
            let tick = self.tick;
            let active: Vec<&Smelter> = self.smelters(metal).iter().filter(|sm| sm.fuel_until > tick + 400).collect();
            if active.is_empty() {
                if has_coal_loop {
                    self.ensure_coal(8.max(2 * 4.max(refuel_coal)))?;
                    self.harvest_smelters(metal, 4.max(refuel_coal), None, 0)?;
                    continue;
                }
                sim_bail!("all {item} smelters out of fuel while needing {target_inv}");
            }
            let next_t = active.iter().map(|sm| sm.next_plate_tick()).min().unwrap();
            let n = active.len() as i64;
            let wait_t = (next_t - self.tick).max((short + n - 1).div_euclid(n) * 240);
            let comment = note!(self, "Wait for {item} production");
            self.wait(wait_t.min(1200), &comment);
        }
        sim_bail!("timed out waiting for {target_inv} {item} (have {})", self.inv.get(item))
    }

    /// Spread `count` red science across `labs`, each pack to the lab that frees up first, one `put` per lab.
    /// Returns the tick by which every lab has finished its queue.
    pub fn load_labs(&mut self, labs: &[EntityPlacement], count: i64, pack_ticks: i64) -> SimResult<i64> {
        if self.lab_busy_until.len() < labs.len() {
            self.lab_busy_until.resize(labs.len(), 0);
        }
        if count > 0 {
            let ready = self.wait_for_item("automation-science-pack", count)?;
            self.reach_at(labs[0].position, ready);
            let mut shares = vec![0i64; labs.len()];
            for _ in 0..count {
                let mut best = 0;
                let mut best_v = i64::MAX;
                for j in 0..labs.len() {
                    let v = self.lab_busy_until[j].max(self.tick) + shares[j] * pack_ticks;
                    if v < best_v {
                        best_v = v;
                        best = j;
                    }
                }
                shares[best] += 1;
            }
            for (i, (lab, &amt)) in labs.iter().zip(&shares).enumerate() {
                if amt > 0 {
                    let comment = note!(self, "Load {amt} red science into lab {}", i + 1);
                    self.put(lab.position, "automation-science-pack", amt, "input", &comment)?;
                    self.lab_busy_until[i] = self.lab_busy_until[i].max(self.tick) + amt * pack_ticks;
                }
            }
        }
        Ok(self.lab_busy_until[..labs.len()].iter().copied().max().unwrap_or(self.tick) + LAB_DONE_MARGIN)
    }

    pub(super) fn smelted_total(&mut self, metal: Metal) -> i64 {
        let tick = self.tick;
        self.smelters_mut(metal).iter_mut().map(|sm| {
            sm.advance(tick);
            sm.produced_total
        }).sum()
    }

    pub fn iron_smelted_total(&mut self) -> i64 {
        self.smelted_total(Metal::Iron)
    }

    pub fn copper_smelted_total(&mut self) -> i64 {
        self.smelted_total(Metal::Copper)
    }

    pub fn to_plan(&self, goal: &str, map_gen_settings: Option<serde_json::Value>) -> Plan {
        Plan { goal: goal.to_string(), seed: self.sites.seed, map_gen_settings, steps: self.steps.clone() }
    }

    // --- Non-blocking micro actions --------------------------------------------------------------------------
    //
    // These may walk, wait for reach entry, mine, or take a 1-tick dispatch, but never wait for materials, crafts,
    // or fuel: an action whose inputs are not ready fails instead.

    /// Fail unless `need` `item` are held, or queued to be ready by the time a step aimed at `target` fires.
    pub(super) fn require_ready(&self, item: &str, need: i64, target: Point) -> SimResult<()> {
        let have = self.inv.get(item);
        if have >= need {
            return Ok(());
        }
        let deadline = if self.walk_end > self.tick {
            self.reach_tick(target).min(self.walk_end - ARRIVAL_MARGIN)
        } else {
            self.tick
        };
        let incoming: i64 =
            self.pending.iter().filter(|&&(ready, it, _)| it == item && ready <= deadline).map(|e| e.2).sum();
        if have + incoming < need {
            sim_bail!("{need} {item} not ready by reach (have {have}, {incoming} queued in time)");
        }
        Ok(())
    }

    pub(super) fn slot_in_use(&self, slot: &DrillFurnaceSlot) -> bool {
        self.iron_smelters.iter().chain(&self.copper_smelters).any(|sm| sm.slot.furnace == slot.furnace)
    }

    /// Place an undrilled stone furnace on `slot`, fuelled with `fuel_coal` held coal. Returns its smelter index.
    pub fn place_furnace_only(&mut self, slot: &DrillFurnaceSlot, metal: Metal, fuel_coal: i64, comment: &str) -> SimResult<usize> {
        if !(0..=FUEL_SLOT_LIMIT).contains(&fuel_coal) {
            sim_bail!("furnace fuel {fuel_coal} outside 0..={FUEL_SLOT_LIMIT}");
        }
        if self.slot_in_use(slot) {
            sim_bail!("a smelter already occupies {:?}", slot.furnace);
        }
        if self.inv.get("coal") < fuel_coal {
            sim_bail!("need {fuel_coal} coal to fuel the furnace (have {})", self.inv.get("coal"));
        }
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {} furnace", metal.plate()))?;
        self.require_ready("stone-furnace", 1, slot.furnace)?;
        let furnace = EntityPlacement { item: "stone-furnace".into(), position: slot.furnace, direction: None };
        self.build(&furnace, comment)?;
        self.put(slot.furnace, "coal", fuel_coal, "fuel", &note!(self, "Fuel {} furnace", metal.plate()))?;
        let sm = Smelter::furnace_only(slot.clone(), metal.plate(), self.tick, fuel_coal, "coal");
        self.smelters_mut(metal).push(sm);
        if self.cfg.split_smelter_fuel {
            self.enable_fuel_bounds();
            let bounds = self.factory.as_mut().unwrap().smelter_fuel[metal as usize].last_mut().unwrap();
            bounds.furnace.put = fuel_coal;
        }
        Ok(self.smelters(metal).len() - 1)
    }

    /// Attach a burner drill to the undrilled furnace `idx`, fuelled with `fuel_amount` held `fuel_item` (wood only
    /// 1 at a time).
    pub fn attach_drill(&mut self, metal: Metal, idx: usize, fuel_amount: i64, fuel_item: &str, comment: &str) -> SimResult<()> {
        let Some(sm) = self.smelters(metal).get(idx) else { sim_bail!("no {} smelter {idx}", metal.plate()) };
        if sm.has_drill {
            sim_bail!("{} smelter {idx} already has a drill", metal.plate());
        }
        if fuel_amount < 0 || fuel_amount > FUEL_SLOT_LIMIT {
            sim_bail!("drill fuel {fuel_amount} outside 0..={FUEL_SLOT_LIMIT}");
        }
        if fuel_amount > 0 {
            if fuel_name(fuel_item).is_none() {
                sim_bail!("{fuel_item} is not drill fuel");
            }
            if fuel_item == "wood" && fuel_amount != 1 {
                sim_bail!("wood goes into a burner 1 item at a time (asked for {fuel_amount})");
            }
            if self.inv.get(fuel_item) < fuel_amount {
                sim_bail!("need {fuel_amount} {fuel_item} to fuel the drill (have {})", self.inv.get(fuel_item));
            }
        }
        let slot = sm.slot.clone();
        self.ensure_stand(slot.stand, slot.drill, &note!(self, "Walk to {} drill", metal.plate()))?;
        self.require_ready("burner-mining-drill", 1, slot.drill)?;
        let drill = EntityPlacement { item: "burner-mining-drill".into(), position: slot.drill, direction: Some(slot.direction) };
        self.build(&drill, comment)?;
        self.put(slot.drill, fuel_item, fuel_amount, "fuel", &note!(self, "Fuel {} drill", metal.plate()))?;
        let tick = self.tick;
        self.smelters_mut(metal)[idx].attach_drill(tick, fuel_amount, fuel_item);
        if let Some(bounds) = self.factory.as_mut().and_then(|f| f.smelter_fuel[metal as usize].get_mut(idx)) {
            bounds.drill.put += fuel_amount;
        }
        Ok(())
    }

    /// Put `count` held ore into furnace `idx`, failing if the input could then exceed [`INPUT_CAP`].
    pub fn feed_furnace_ore_checked(&mut self, metal: Metal, idx: usize, count: i64, comment: &str) -> SimResult<()> {
        if count <= 0 {
            return Ok(());
        }
        let Some(sm) = self.smelters(metal).get(idx) else { sim_bail!("no {} smelter {idx}", metal.plate()) };
        let slot = sm.slot.clone();
        if self.inv.get(metal.ore()) < count {
            sim_bail!("need {count} {} (have {})", metal.ore(), self.inv.get(metal.ore()));
        }
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {} furnace", metal.plate()))?;
        let mut forecast = self.smelters(metal)[idx].clone();
        forecast.advance(self.reach_tick(slot.furnace));
        if forecast.buffered_ore + count > INPUT_CAP {
            sim_bail!("{count} ore could overflow the furnace input (up to {} already)", forecast.buffered_ore);
        }
        self.put(slot.furnace, metal.ore(), count, "input", comment)?;
        let tick = self.tick;
        self.smelters_mut(metal)[idx].put_ore(tick, count);
        Ok(())
    }

    /// Visit `metal` smelters with plates ready now, or low on fuel when held coal beyond `reserve_coal` can top
    /// them up (`refuel_coal` per drill, 3/5 of it per furnace). Takes plates at reach entry. Never fetches coal or
    /// waits. Returns (plates taken, smelters refuelled).
    pub fn service_smelters_now(&mut self, metal: Metal, refuel_coal: i64, reserve_coal: i64) -> SimResult<(i64, usize)> {
        self.service_smelters_within(metal, refuel_coal, reserve_coal, LOW_FUEL_TICKS, 1)
    }

    /// [`Self::service_smelters_now`] that tops up burners with less than `low_ticks` of fuel left and visits a smelter
    /// for plates only once at least `min_take` are ready. Never fetches coal or waits.
    pub fn service_smelters_within(
        &mut self, metal: Metal, refuel_coal: i64, reserve_coal: i64, low_ticks: i64, min_take: i64,
    ) -> SimResult<(i64, usize)> {
        let (mut plates, mut refuelled) = (0, 0);
        for i in 0..self.smelters(metal).len() {
            let (taken, fuelled) = self.service_smelter_now(metal, i, refuel_coal, reserve_coal, low_ticks, min_take)?;
            plates += taken;
            refuelled += fuelled as usize;
        }
        Ok((plates, refuelled))
    }

    /// How far past the drill's earliest real dry tick a refuel must be to pay the restart latency. Search sims
    /// estimate some walks short of the exact route, so they treat a wider window as possibly dry; exact replays that
    /// keep to search's walk times (`SimConfig::pad_estimated_walks`) keep to its window too, so they credit the plates
    /// search planned with.
    pub(super) fn restart_margin(&self) -> i64 {
        if (self.fast_routing && !self.record_steps) || self.cfg.pad_estimated_walks { SAFETY + FAST_ROUTING_LAG } else { SAFETY }
    }

    /// Account for the runner taking every plate from smelter `i` now.
    pub(super) fn drain_smelter(&mut self, metal: Metal, i: usize) {
        let (tick, bounded) = (self.tick, self.cfg.runner_bounds);
        let sm = &mut self.smelters_mut(metal)[i];
        if bounded {
            sm.drain(tick);
        } else {
            let stored = sm.stored;
            sm.take_plates(tick, stored);
        }
    }

    /// Coal (drill, furnace) a service visit would put into smelter `i` now.
    pub(super) fn service_refuel_plan(&self, metal: Metal, i: usize, refuel_coal: i64, reserve_coal: i64, low_ticks: i64) -> (i64, i64) {
        if refuel_coal <= 0 {
            return (0, 0);
        }
        let (sm, tick) = (&self.smelters(metal)[i], self.tick);
        let mut drill = 0;
        if sm.has_drill && sm.drill_fuel_until - tick < low_ticks {
            drill = refuel_coal.min(sm.fuel_room(Burner::Drill));
            if sm.check_fuel_put(Burner::Drill, tick, "coal", drill).is_err() {
                drill = 0;
            }
        }
        let mut furnace = 0;
        if sm.furnace_fuel_until - tick < low_ticks {
            furnace = ((3 * refuel_coal + 4) / 5).min(sm.fuel_room(Burner::Furnace));
            if sm.check_fuel_put(Burner::Furnace, tick, "coal", furnace).is_err() {
                furnace = 0;
            }
        }
        if self.inv.get("coal") - reserve_coal < drill + furnace { (0, 0) } else { (drill, furnace) }
    }

    pub(super) fn service_smelter_now(
        &mut self, metal: Metal, i: usize, refuel_coal: i64, reserve_coal: i64, low_ticks: i64, min_take: i64,
    ) -> SimResult<(i64, bool)> {
        let item = metal.plate();
        let tick = self.tick;
        let ready = self.smelters_mut(metal)[i].available(tick);
        let (drill_coal, furnace_coal) = self.service_refuel_plan(metal, i, refuel_coal, reserve_coal, low_ticks);
        if ready < min_take.max(1) && drill_coal + furnace_coal == 0 {
            return Ok((0, false));
        }
        let slot = self.smelters(metal)[i].slot.clone();
        self.ensure_stand(slot.stand, slot.furnace, &note!(self, "Walk to {item} cluster"))?;
        if drill_coal > 0 {
            let drill = &self.p.entities["burner-mining-drill"];
            let drill_box = at(drill.collision_box, slot.drill);
            if crate::validator::distance(self.pos, drill_box) > self.p.character.reach_distance - 0.15 {
                self.walk_to(slot.stand, "Walk to refuel drill")?;
            }
        }
        self.reach_at(slot.furnace, 0);
        let tick = self.tick;
        let avail = self.smelters_mut(metal)[i].available(tick);
        let mut taken = 0;
        if avail >= 1 {
            self.take_all(slot.furnace, item, avail, "output", &note!(self, "Take {item} (~{avail}+)"))?;
            self.drain_smelter(metal, i);
            // The runner may also take a plate the conservative model has not credited yet, so restart the plate cycle
            // rather than credit lagging progress moments later.
            self.smelters_mut(metal)[i].acc = 0;
            taken = avail;
        }
        self.put(slot.drill, "coal", drill_coal, "fuel", "Refuel drill")?;
        self.put(slot.furnace, "coal", furnace_coal, "fuel", "Refuel furnace")?;
        let (tick, restart, margin) = (self.tick, self.cfg.runner_bounds, self.restart_margin());
        let sm = &mut self.smelters_mut(metal)[i];
        if drill_coal + furnace_coal > 0 {
            // Each burner gets its own coal here, so a furnace that mirrored the drill's clock keeps its own from now
            // on: otherwise the drill's refuel would also extend the furnace's clock.
            sm.furnace_tracked = true;
        }
        if drill_coal > 0 {
            if restart {
                sm.restart_drill_if_dry(tick, margin);
            }
            sm.refuel_drill(tick, drill_coal, "coal");
        }
        if furnace_coal > 0 {
            sm.refuel_furnace(tick, furnace_coal, "coal");
        }
        if let Some(bounds) = self.factory.as_mut().and_then(|f| f.smelter_fuel[metal as usize].get_mut(i)) {
            bounds.drill.put += drill_coal;
            bounds.furnace.put += furnace_coal;
        }
        Ok((taken, drill_coal + furnace_coal > 0))
    }

    /// Model coal loops as saturating (time a drill spends at the 46-coal cap is lost), carrying each drill's
    /// current stock over. Micro search enables this so repeated visits never bank idle saturation time.
    pub fn enable_coal_saturation(&mut self) {
        if self.cfg.coal_saturation {
            return;
        }
        self.cfg.coal_saturation = true;
        let tick = self.tick;
        for l in 0..=self.extra_loop_count() {
            let Some(cs) = self.coal_loop_state(l) else { continue };
            let stock: Vec<(i64, i64)> = (0..cs.coal_loop.drills.len())
                .map(|i| (cs.available(i, tick), tick.max(cs.start_tick + 300)))
                .collect();
            let sat = &mut self.factory.get_or_insert_with(Box::default).loop_sat;
            if sat.len() <= l {
                sat.resize_with(l + 1, Vec::new);
            }
            sat[l] = stock;
        }
    }

    /// Coal loops built so far (the primary loop and any extra ones).
    pub fn coal_loops_built(&self) -> usize {
        if self.coal_state.is_none() { 0 } else { 1 + self.extra_loop_count() }
    }

    /// Coal ready to take from coal loop `loop_idx` (0 = the primary loop) now.
    pub fn coal_loop_stock(&self, loop_idx: usize) -> i64 {
        self.coal_loop_stock_at(loop_idx, self.tick)
    }

    /// Coal coal loop `loop_idx` (0 = the primary loop) will hold at tick `t` if nothing is taken before then.
    pub fn coal_loop_stock_at(&self, loop_idx: usize, t: i64) -> i64 {
        let Some(cs) = self.coal_loop_state(loop_idx) else { return 0 };
        (0..cs.coal_loop.drills.len()).map(|i| self.loop_stock_at(loop_idx, i, t)).sum()
    }

    /// Take ready coal from coal loop `loop_idx` (0 = the primary loop) if it holds a batch; never waits.
    pub fn harvest_coal_loop_now(&mut self, loop_idx: usize) -> SimResult<i64> {
        if loop_idx > self.extra_loop_count() || self.coal_loop_state(loop_idx).is_none() {
            sim_bail!("no coal loop {loop_idx}");
        }
        self.harvest_loop_at(loop_idx)
    }

    /// Take ready stone from every stone drill and top up those low on fuel from held coal; never waits.
    pub fn harvest_stone_drills_now(&mut self, refuel_coal: i64) -> SimResult<i64> {
        self.harvest_stone_drills(refuel_coal)
    }
}
