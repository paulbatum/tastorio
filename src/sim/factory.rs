//! Hand-fed factory production and its pre-paid steam power budget.

use super::*;

#[derive(Debug, Clone, Default)]
pub struct Factory<'a> {
    pub crafters: Vec<Crafter<'a>>,
    pub research: Option<ResearchModel>,
    pub power: Option<PowerState>,
    pub smelter_fuel: [Vec<FuelBounds2>; 2],
    pub extra_coal_loops: Vec<CoalLoopState<'a>>,
    pub loop_sat: Vec<Vec<(i64, i64)>>,
    pub(super) ingredients: Arc<FxHashMap<&'a str, Arc<FxHashSet<&'a str>>>>,
    pub(super) inventory_error: Option<SimError>,
}

pub const CRAFT_SLOW_PCT: i64 = 1;
pub const CRAFT_START_DELAY: i64 = 1;
pub const TAKE_MARGIN: i64 = 60;
pub const LOAD_LIMIT: f64 = 0.94;
pub const COAL_KJ_LO: f64 = 3600.0;

const AM1_KW: f64 = 77.5;
const STEEL_FUEL_TICKS: i64 = 2600;

#[derive(Debug, Clone, PartialEq)]
pub struct PowerState {
    pub capacity_kw: f64,
    pub load_kw: f64,
    pub chest: Point,
    pub boiler: Point,
    pub coal_in: i64,
    pub chest_put: i64,
    pub committed_kj: f64,
    pub drain_horizon: i64,
}

impl PowerState {
    pub fn power_margin_kj(&self) -> f64 {
        self.coal_in as f64 * COAL_KJ_LO - self.committed_kj
    }

    pub fn commit_power(&mut self, kj: f64) -> SimResult<()> {
        if !kj.is_finite() || kj < 0.0 || kj > self.power_margin_kj() {
            sim_bail!("cannot fund {kj} kJ from {} kJ of steam power", self.power_margin_kj());
        }
        self.committed_kj += kj;
        Ok(())
    }

    pub fn add_consumer(&mut self, kw: f64, is_am1: bool, now: i64) -> SimResult<()> {
        if !kw.is_finite() || kw < 0.0 || self.load_kw + kw > LOAD_LIMIT * self.capacity_kw {
            sim_bail!("adding {kw} kW exceeds the steam power load limit");
        }
        if is_am1 {
            self.commit_power(2.5 * (self.drain_horizon - now).max(0) as f64 / 60.0)?;
        }
        self.load_kw += kw;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Crafter<'a> {
    pub pos: Point,
    pub role: &'static str,
    pub electric: bool,
    pub recipe: Option<&'a str>,
    pub craft_ticks: i64,
    pub ingredients: Vec<(&'a str, i64)>,
    pub product: (&'a str, i64),
    pub in_cap: Vec<i64>,
    pub out_cap_crafts: i64,
    /// Batches in chronological order, each with a start tick and a craft count.
    pub runs: Vec<(i64, i64)>,
    pub run_end: i64,
    pub loaded: i64,
    pub credited: i64,
    pub fuel_until: Option<i64>,
    /// Idle burners consume no coal. Bound slot room from actual work, never wall time.
    fuel_put: i64,
    /// Real output may run ahead of our credit. A take-all could have emptied every unit
    /// that was loaded at that point. Only a later load can guarantee fresh output.
    loaded_at_take: i64,
    nominal_ticks: i64,
    /// Whether takes collect exactly the credited output. A hand-crafted ingredient a take-all collects early would
    /// stand in for one the hand would otherwise craft through, leaving a later take short.
    exact_take: bool,
}

impl<'a> Crafter<'a> {
    fn empty(pos: Point, role: &'static str, electric: bool) -> Self {
        Self {
            pos,
            role,
            electric,
            recipe: None,
            craft_ticks: 0,
            ingredients: Vec::new(),
            product: ("", 0),
            in_cap: Vec::new(),
            out_cap_crafts: 0,
            runs: Vec::new(),
            run_end: 0,
            loaded: 0,
            credited: 0,
            fuel_until: (!electric).then_some(0),
            fuel_put: 0,
            loaded_at_take: 0,
            nominal_ticks: 0,
            exact_take: false,
        }
    }

    fn configure(&mut self, p: &'a Prototypes, recipe: &str) -> SimResult<()> {
        let r = p.recipes.get(recipe).ok_or_else(|| SimError(format!("unknown machine recipe {recipe}")))?;
        let [(product, amount)] = r.products.as_slice() else { sim_bail!("{recipe} needs a single product") };
        let stack = |item: &str| p.items.get(item).map(|i| i.stack_size).ok_or_else(|| SimError(format!("unknown machine item {item}")));
        let units = |amount: f64| -> SimResult<i64> {
            if amount <= 0.0 || amount.fract() != 0.0 {
                sim_bail!("expected positive whole item quantities in {recipe}");
            }
            Ok(amount as i64)
        };
        let per = units(*amount)?;
        let out_cap = stack(product)? / per - 1;
        let entity = if self.electric { "assembling-machine-1" } else { "stone-furnace" };
        let speed =
            p.entities.get(entity).and_then(|e| e.crafting_speed).ok_or_else(|| SimError(format!("no crafting speed for {entity}")))?;
        let nominal = r.energy * 60.0 / speed;
        let mut ingredients = Vec::new();
        let mut caps = Vec::new();
        for (item, amount) in &r.ingredients {
            ingredients.push((item.as_str(), units(*amount)?));
            caps.push(stack(item)?);
        }
        self.nominal_ticks = nominal.floor() as i64;
        self.craft_ticks = (nominal * (100 + CRAFT_SLOW_PCT) as f64 / 100.0).ceil() as i64 + 1;
        self.recipe = Some(&r.name);
        self.exact_take = p.handcraftable(product)
            && p.recipes.values().any(|h| p.handcraftable(&h.name) && h.ingredients.iter().any(|(i, _)| i == product));
        self.product = (product, per);
        self.ingredients = ingredients;
        self.in_cap = caps;
        self.out_cap_crafts = out_cap;
        Ok(())
    }

    pub fn done(&self, t: i64) -> i64 {
        self.runs.iter().map(|&(start, n)| ((t - start) / self.craft_ticks).clamp(0, n)).sum()
    }

    pub fn started(&self, t: i64) -> i64 {
        self.runs.iter().map(|&(start, n)| if t < start { 0 } else { (1 + (t - start) / self.craft_ticks).min(n) }).sum()
    }

    pub fn credit(&self, t: i64) -> i64 {
        let done = self.done(t - TAKE_MARGIN);
        if done <= self.loaded_at_take {
            return 0;
        }
        done * self.product.1 - self.credited
    }

    pub fn inside_hi(&self, i: usize, t: i64) -> i64 {
        self.ingredients[i].1 * (self.loaded - self.started(t - TAKE_MARGIN))
    }

    pub fn max_load(&self, t: i64) -> i64 {
        if self.recipe.is_none() {
            return 0;
        }
        let output_room = self.out_cap_crafts - (self.loaded - self.credited / self.product.1);
        let unstarted = self.loaded - self.started(t - TAKE_MARGIN);
        self.ingredients.iter().zip(&self.in_cap).fold(output_room, |room, ((_, per), cap)| room.min(cap / per - unstarted)).max(0)
    }

    fn ready_for_credit(&self, n: i64) -> Option<i64> {
        let required = (self.credited + n + self.product.1 - 1).checked_div(self.product.1)?;
        let mut crafts = required.max(self.loaded_at_take + 1);
        for &(start, count) in &self.runs {
            if crafts <= count {
                return Some(start + self.craft_ticks * crafts + TAKE_MARGIN);
            }
            crafts -= count;
        }
        None
    }
}

impl<'a> SimState<'a> {
    fn steam_power(&self) -> SimResult<&PowerState> {
        self.factory.as_deref().and_then(|f| f.power.as_ref()).ok_or_else(|| SimError("no steam power".into()))
    }

    fn steam_power_mut(&mut self) -> SimResult<&mut PowerState> {
        self.factory.as_deref_mut().and_then(|f| f.power.as_mut()).ok_or_else(|| SimError("no steam power".into()))
    }

    pub fn commit_power(&mut self, kj: f64) -> SimResult<()> {
        self.steam_power_mut()?.commit_power(kj)
    }

    pub fn add_consumer(&mut self, kw: f64, is_am1: bool) -> SimResult<()> {
        let tick = self.tick;
        self.steam_power_mut()?.add_consumer(kw, is_am1, tick)
    }

    pub fn power_margin_kj(&self) -> f64 {
        self.steam_power().map_or(0.0, PowerState::power_margin_kj)
    }

    pub fn refuel_power(&mut self, coal: i64, comment: &str) -> SimResult<()> {
        let power = self.steam_power()?;
        if coal < 0 || coal > 1500 - power.chest_put {
            sim_bail!("no room for {coal} coal in the power chest");
        }
        self.put(power.chest, "coal", coal, "chest", comment)?;
        let power = self.steam_power_mut()?;
        power.coal_in += coal;
        power.chest_put += coal;
        Ok(())
    }

    fn crafter(&self, idx: usize) -> SimResult<&Crafter<'a>> {
        self.factory.as_deref().and_then(|f| f.crafters.get(idx)).ok_or_else(|| SimError(format!("unknown crafter {idx}")))
    }

    fn crafter_mut(&mut self, idx: usize) -> &mut Crafter<'a> {
        &mut self.factory.as_deref_mut().expect("checked factory").crafters[idx]
    }

    pub fn place_crafter(&mut self, placement: &EntityPlacement, role: &'static str, electric: bool) -> SimResult<usize> {
        if self.factory.is_none() {
            sim_bail!("no factory for {role}");
        }
        let expected = if electric { "assembling-machine-1" } else { "stone-furnace" };
        if placement.item != expected {
            sim_bail!("expected {expected} for {role}");
        }
        let mut machine = Crafter::empty(placement.position, role, electric);
        let mut power = None;
        if electric {
            let mut funded = self.steam_power()?.clone();
            funded.add_consumer(AM1_KW, true, self.tick)?;
            power = Some(funded);
        } else {
            machine.configure(self.p, "steel-plate")?;
        }
        self.build(placement, &note!(self, "Place {role} {expected}"))?;
        let factory = self.factory.as_deref_mut().expect("checked factory");
        if power.is_some() {
            factory.power = power;
        }
        let idx = factory.crafters.len();
        factory.crafters.push(machine);
        Ok(idx)
    }

    pub fn set_crafter_recipe(&mut self, idx: usize, recipe: &str, comment: &str) -> SimResult<()> {
        let machine = self.crafter(idx)?;
        if !machine.electric {
            sim_bail!("cannot set a furnace recipe");
        }
        if self.unlock_tick(recipe).is_none_or(|t| t > self.reach_tick(machine.pos)) {
            sim_bail!("machine recipe {recipe} is locked");
        }
        if machine.recipe == Some(recipe) {
            return Ok(());
        }
        if machine.loaded * machine.product.1 != machine.credited {
            sim_bail!("cannot change a loaded crafter's recipe");
        }
        let mut next = Crafter::empty(machine.pos, machine.role, true);
        next.configure(self.p, recipe)?;
        self.set_recipe(next.pos, recipe, comment);
        *self.crafter_mut(idx) = next;
        Ok(())
    }

    pub fn load_crafter(&mut self, idx: usize, crafts: i64, comment: &str) -> SimResult<()> {
        let machine = self.crafter(idx)?;
        let Some(recipe) = machine.recipe else { sim_bail!("crafter {idx} has no recipe") };
        if !machine.electric && self.unlock_tick(recipe).is_none_or(|t| t > self.reach_tick(machine.pos)) {
            sim_bail!("{recipe} is locked");
        }
        if crafts < 0 || crafts > machine.max_load(self.tick) {
            sim_bail!("no room for {crafts} crafts of {recipe}");
        }
        if crafts == 0 {
            return Ok(());
        }

        // Preflight all puts so a missing ingredient, fuel, or steam budget cannot leave half a batch loaded.
        let pos = machine.pos;
        let mut end_of_puts = self.reach_tick(pos);
        let ingredients = machine.ingredients.clone();
        for &(item, per) in &ingredients {
            let mut need = crafts * per - self.inv.get(item);
            for &(ready, pending_item, n) in &self.pending {
                if need > 0 && pending_item == item {
                    end_of_puts = end_of_puts.max(ready);
                    need -= n;
                }
            }
            if need > 0 {
                sim_bail!("missing {need} {item} to load {recipe}");
            }
            end_of_puts += 1;
        }
        let start = (end_of_puts + CRAFT_START_DELAY).max(machine.run_end);
        let work_ticks = crafts * machine.craft_ticks;
        let end = start + work_ticks;
        if machine.electric {
            self.commit_power(work_ticks as f64 * AM1_KW / 60.0)?;
        } else if machine.fuel_until.is_none_or(|tick| tick < end) {
            sim_bail!("insufficient furnace fuel for {crafts} crafts of {recipe}");
        }
        for (item, per) in ingredients {
            self.put(pos, item, per * crafts, "input", comment)?;
        }
        debug_assert_eq!(self.tick, end_of_puts);
        let machine = self.crafter_mut(idx);
        machine.runs.push((start, crafts));
        machine.run_end = end;
        machine.loaded += crafts;
        Ok(())
    }

    pub fn fuel_crafter(&mut self, idx: usize, coal: i64, comment: &str) -> SimResult<()> {
        let machine = self.crafter(idx)?;
        let Some(horizon) = machine.fuel_until else { sim_bail!("cannot fuel an electric crafter") };
        if coal < 0 {
            sim_bail!("negative crafter fuel");
        }
        // Real coal supplies 4 MJ. A stone furnace consumes 90 kW only while working.
        let burned = machine.done(self.tick - TAKE_MARGIN) * machine.nominal_ticks * 90 / (60 * 4000);
        let coal = coal.min((45 - machine.fuel_put + burned).max(0));
        self.put(machine.pos, "coal", coal, "fuel", comment)?;
        if coal > 0 {
            let now = self.tick;
            let machine = self.crafter_mut(idx);
            machine.fuel_put += coal;
            machine.fuel_until = Some(horizon.max(now) + coal * STEEL_FUEL_TICKS);
        }
        Ok(())
    }

    pub fn take_crafter(&mut self, idx: usize, comment: &str) -> SimResult<i64> {
        let machine = self.crafter(idx)?;
        let n = machine.credit(self.reach_tick(machine.pos));
        if n <= 0 {
            return Ok(0);
        }
        let (pos, product, exact) = (machine.pos, machine.product.0, machine.exact_take);
        if exact {
            self.try_take(pos, product, n, "output", comment)?;
        } else {
            self.take_all(pos, product, n, "output", comment)?;
        }
        let machine = self.crafter_mut(idx);
        machine.credited += n;
        if !exact {
            machine.loaded_at_take = machine.loaded;
        }
        Ok(n)
    }

    pub fn wait_crafter(&mut self, idx: usize, n: i64, comment: &str) -> SimResult<()> {
        let machine = self.crafter(idx)?;
        if n <= 0 || machine.credit(self.tick) >= n {
            return Ok(());
        }
        let Some(ready) = machine.ready_for_credit(n) else { sim_bail!("no loaded run can supply {n} products in crafter {idx}") };
        self.wait_until(ready, &note!(self, "{comment} (assembler {})", machine.role));
        Ok(())
    }
}

pub const LAB_DUR: i64 = 1818;
pub const LAB_PACK_LIMIT: i64 = 190;
pub const RESEARCH_GATE_MARGIN: i64 = 720;
const LAB_PACKS: [&str; 2] = ["automation-science-pack", "logistic-science-pack"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabTech {
    pub name: &'static str,
    pub count: i64,
    pub rate: i64,
    pub green: bool,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ResearchModel {
    pub techs: Arc<[LabTech]>,
    pub head: usize,
    pub progress: i64,
    pub labs: Vec<Point>,
    /// Red and green pack durability in each lab.
    pub stock: Vec<[i64; 2]>,
    pub last_tick: i64,
    pub done: Vec<Option<i64>>,
    pub delivered: [i64; 2],
}

impl ResearchModel {
    pub fn advance(&mut self, now: i64) {
        self.advance_with_durability(now, LAB_DUR);
    }

    fn advance_with_durability(&mut self, now: i64, durability: i64) {
        while self.last_tick < now && self.head < self.techs.len() {
            let tech = self.techs[self.head];
            let needed_stock = |stock: &[i64; 2]| if tech.green { stock[0].min(stock[1]) } else { stock[0] };
            let mut dt = now - self.last_tick;
            let mut active = 0;
            for stock in &self.stock {
                let remaining = needed_stock(stock);
                if remaining > 0 {
                    active += 1;
                    dt = dt.min((remaining - 1) / tech.rate + 1);
                }
            }
            if active == 0 {
                break;
            }
            let target = tech.count * durability;
            let rate = active * tech.rate;
            dt = dt.min((target - self.progress - 1) / rate + 1);
            for stock in &mut self.stock {
                if needed_stock(stock) > 0 {
                    stock[0] = (stock[0] - dt * tech.rate).max(0);
                    if tech.green {
                        stock[1] = (stock[1] - dt * tech.rate).max(0);
                    }
                }
            }
            self.last_tick += dt;
            self.progress += dt * rate;
            if self.progress >= target {
                self.done[self.head] = Some(self.last_tick);
                self.head += 1;
                self.progress = 0;
            }
        }
        self.last_tick = self.last_tick.max(now);
    }

    pub fn predict_done(&self, tech: &str) -> Option<i64> {
        let i = self.techs.iter().position(|t| t.name == tech)?;
        self.done[i].or_else(|| {
            let mut prediction = self.clone();
            prediction.advance(i64::MAX);
            prediction.done[i]
        })
    }

    /// Work funded by cumulative deliveries. Each unit needs red and, for mixed techs, green as well.
    /// A 60 kW lab uses 1 kJ per active tick.
    fn funded_kj(&self, mut packs: [i64; 2]) -> f64 {
        let mut kj = 0.;
        for tech in self.techs.iter() {
            let available = if tech.green { packs[0].min(packs[1]) } else { packs[0] };
            let units = available.min(tech.count);
            kj += (units * LAB_DUR) as f64 / tech.rate as f64;
            packs[0] -= units;
            if tech.green {
                packs[1] -= units;
            }
            if units < tech.count {
                break;
            }
        }
        kj
    }
}

impl SimState<'_> {
    /// Synchronize research completion timestamps for trace-diff as the character's clock advances.
    pub fn advance_research(&mut self, now: i64) {
        let Some(model) = self.factory.as_mut().and_then(|f| f.research.as_mut()) else { return };
        let old = model.head;
        model.advance(now);
        if old != model.head {
            let completed: Vec<_> = (old..model.head).map(|i| (model.techs[i].name, model.done[i].unwrap())).collect();
            for (name, tick) in completed {
                self.set_tech_done(name, tick + LAB_DONE_MARGIN);
            }
        }
    }

    pub fn queue_research(&mut self, names: &[&'static str], comment: &str) -> SimResult<()> {
        if names.len() > 7 {
            sim_bail!("research queue holds at most 7 technologies");
        }
        let mut techs = Vec::with_capacity(names.len());
        for (i, &name) in names.iter().enumerate() {
            let Some(tech) = self.p.technologies.get(name) else { sim_bail!("unknown technology {name}") };
            if names[..i].contains(&name) {
                sim_bail!("duplicate technology {name}");
            }
            for prereq in &tech.prerequisites {
                if !names[..i].contains(&prereq.as_str()) && self.tech_done_tick(prereq).is_none_or(|t| t > self.tick) {
                    sim_bail!("missing prerequisite {prereq} for {name}");
                }
            }
            let (Some(count), Some(seconds)) = (tech.count, tech.time) else { sim_bail!("{name} has no unit cost") };
            let rate = 30. / seconds;
            if count <= 0 || !rate.is_finite() || rate < 1. || rate.fract() != 0. {
                sim_bail!("unsupported research cost for {name}");
            }
            let green = tech.ingredients.iter().any(|(item, _)| item == LAB_PACKS[1]);
            if !tech.ingredients.iter().any(|(item, _)| item == LAB_PACKS[0])
                || tech.ingredients.iter().any(|(item, n)| *n != 1 || !LAB_PACKS.contains(&item.as_str()))
            {
                sim_bail!("unsupported pack requirements for {name}");
            }
            techs.push(LabTech { name, count, rate: rate as i64, green });
        }
        let Some(factory) = self.factory.as_mut() else { sim_bail!("research requires a factory") };
        let model = factory.research.get_or_insert_with(ResearchModel::default);
        if !model.techs.is_empty() {
            sim_bail!("research queue already installed");
        }
        model.done = vec![None; techs.len()];
        model.techs = Arc::from(techs);
        model.last_tick = self.tick;
        for &name in names {
            self.set_tech(name, comment);
        }
        Ok(())
    }

    pub fn place_lab(&mut self, placement: &EntityPlacement, comment: &str) -> SimResult<()> {
        if placement.item != "lab" {
            sim_bail!("expected lab placement");
        }
        let Some(mut power) = self.factory.as_ref().and_then(|f| f.power.clone()) else { sim_bail!("lab requires power") };
        power.add_consumer(60., false, self.tick)?;
        self.build(placement, comment)?;
        let factory = self.factory.as_mut().unwrap();
        factory.power = Some(power);
        let model = factory.research.get_or_insert_with(ResearchModel::default);
        model.labs.push(placement.position);
        model.stock.push([0; 2]);
        Ok(())
    }

    pub fn load_lab(&mut self, i: usize, red: i64, green: i64, comment: &str) -> SimResult<()> {
        if red < 0 || green < 0 {
            sim_bail!("negative research pack load");
        }
        let Some(model) = self.factory.as_ref().and_then(|f| f.research.as_ref()) else { sim_bail!("no research model") };
        let Some(&pos) = model.labs.get(i) else { sim_bail!("unknown lab {i}") };
        if model.techs.is_empty() {
            sim_bail!("queue research before loading a lab");
        }
        // Preview reach-time stock without moving either clock if this load fails.
        let mut preview = model.clone();
        preview.advance(self.reach_tick(pos));
        let factory = self.factory.as_ref().unwrap();
        let mut loads = [red, green];
        let mut delivered = model.delivered;
        for (k, load) in loads.iter_mut().enumerate() {
            let occupied = (preview.stock[i][k] + LAB_DUR - 1) / LAB_DUR;
            *load = (*load).min((LAB_PACK_LIMIT - occupied).max(0));
            let item = LAB_PACKS[k];
            let incoming: i64 = self.pending.iter().filter(|(_, p, _)| *p == item).map(|(_, _, n)| n).sum();
            if self.inv.get(item) + incoming < *load {
                sim_bail!("missing {load} {item} for lab {i}");
            }
            delivered[k] += *load;
        }
        let Some(mut power) = factory.power.clone() else { sim_bail!("lab requires power") };
        power.commit_power(model.funded_kj(delivered) - model.funded_kj(model.delivered))?;
        for (k, load) in loads.into_iter().enumerate().filter(|(_, n)| *n > 0) {
            self.put(pos, LAB_PACKS[k], load, "input", comment)?;
            let model = self.factory.as_mut().unwrap().research.as_mut().unwrap();
            model.stock[i][k] += load * LAB_DUR;
            model.delivered[k] += load;
        }
        self.factory.as_mut().unwrap().power = Some(power);
        Ok(())
    }

    pub fn unlock_tick(&self, recipe: &str) -> Option<i64> {
        if self.p.recipes.get(recipe)?.enabled {
            return Some(0);
        }
        let model = self.factory.as_ref().and_then(|f| f.research.as_ref());
        self.p
            .technologies
            .values()
            .filter(|t| t.unlocks_recipes.iter().any(|r| r == recipe))
            .filter_map(|tech| {
                if tech.research_trigger.is_some() {
                    self.tech_done_tick(&tech.name)
                } else {
                    model?.predict_done(&tech.name).map(|t| t + RESEARCH_GATE_MARGIN)
                }
            })
            .min()
    }
}

#[cfg(test)]
mod research_tests {
    use super::*;

    fn tech(name: &'static str, count: i64, rate: i64, green: bool) -> LabTech {
        LabTech { name, count, rate, green }
    }

    fn model(techs: Vec<LabTech>, stocks: &[[i64; 2]], durability: i64) -> ResearchModel {
        ResearchModel {
            done: vec![None; techs.len()],
            techs: techs.into(),
            labs: vec![Point::default(); stocks.len()],
            stock: stocks.iter().map(|&[r, g]| [r * durability, g * durability]).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn research_pooled_counterexample() {
        for dur in [1800, LAB_DUR] {
            let mut m = model(vec![tech("short", 10, 6, false), tech("long", 10, 1, false)], &[[10, 0], [0, 0]], dur);
            m.advance_with_durability(600, dur);
            m.stock[1][0] = 10 * dur;
            m.advance_with_durability(10 * dur, dur);
            let expected = if dur == 1800 { [1800, 12600] } else { [1815, 12705] };
            assert_eq!(m.done, expected.map(Some));
        }
    }

    #[test]
    fn research_measured_3lab_logistics() {
        let m = model(vec![tech("logistics", 20, 2, false)], &[[7, 0]; 3], LAB_DUR);
        assert_eq!(m.predict_done("logistics"), Some(6060));
        assert_eq!(m.last_tick, 0);
    }

    #[test]
    fn research_measured_seven_tech_transition() {
        // P3c measured in-game completions, relative to the start of research.
        let observed = [599, 3599, 6599, 10199, 20099, 56099, 69599];
        for dur in [1800, LAB_DUR] {
            let stocks: Vec<_> = (1..=10).rev().map(|n| [n * 2, 0]).collect();
            let mut m = model(
                vec![
                    tech("automation", 10, 3, false),
                    tech("logistic-science-pack", 75, 6, false),
                    tech("steel-processing", 50, 6, false),
                    tech("logistics", 20, 2, false),
                    tech("engine", 100, 2, true),
                    tech("logistics-2", 200, 1, true),
                    tech("railway", 75, 1, true),
                ],
                &stocks,
                dur,
            );
            m.advance_with_durability(3000, dur);
            for stock in &mut m.stock[..5] {
                stock[0] += 20 * dur;
                stock[1] += 20 * dur;
            }
            m.advance_with_durability(12000, dur);
            for stock in &mut m.stock {
                stock[0] += 40 * dur;
                stock[1] += 40 * dur;
            }
            m.advance_with_durability(100000, dur);
            if dur == 1800 {
                for (tick, real) in m.done.iter().zip(observed) {
                    assert!((tick.unwrap() - real).abs() <= 2, "actual {tick:?}, measured {real}");
                }
            } else {
                // Deliveries stay on the probe's wall clock while the labs work 1% slower.
                assert_eq!(m.done, [606, 3636, 6666, 10302, 20241, 56601, 70236].map(Some));
            }
        }
    }

    #[test]
    fn research_mixed_pack_head_idles() {
        let mut m = model(vec![tech("mixed", 1, 1, true)], &[[1, 0], [0, 1]], LAB_DUR);
        m.advance(12345);
        assert_eq!(m.progress, 0);
        assert_eq!(m.predict_done("mixed"), None);
        m.stock[0][1] += LAB_DUR;
        assert_eq!(m.predict_done("mixed"), Some(12345 + LAB_DUR));
    }

    #[test]
    fn research_predict_monotone_under_loads() {
        let mut m = model(vec![tech("slow", 10, 1, false)], &[[10, 0], [0, 0]], LAB_DUR);
        let first = m.predict_done("slow").unwrap();
        m.advance(LAB_DUR * 2);
        m.stock[1][0] = 5 * LAB_DUR;
        assert_eq!(m.predict_done("slow"), Some(6 * LAB_DUR));
        assert!(m.predict_done("slow").unwrap() < first);
    }

    #[test]
    fn research_funds_only_new_work_with_matching_packs() {
        let m = model(vec![tech("red", 2, 6, false), tech("mixed", 5, 1, true)], &[[0; 2]], LAB_DUR);
        let red = 2. * LAB_DUR as f64 / 6.;
        assert_eq!(m.funded_kj([7, 0]), red);
        assert_eq!(m.funded_kj([4, 3]), red + 2. * LAB_DUR as f64);
        assert_eq!(m.funded_kj([9, 8]), red + 5. * LAB_DUR as f64);
    }
}

#[cfg(test)]
mod lab_api_tests {
    use super::*;

    #[test]
    fn place_queue_load_and_gate_a_lab() {
        let Ok(p) = Prototypes::shared() else { return };
        let sites = Arc::new(crate::sites::extract_sites(&crate::sim::test_support::mini_map(), p));
        let cache = RouteCache::new(sites, None, p.character.running_speed);
        let mut sim = SimState::new(&cache, p, true, false);
        sim.cfg = SimConfig::GOTLAP;
        let pos = Point::new(sim.pos.x + 4., sim.pos.y);
        sim.factory = Some(Box::new(Factory {
            power: Some(PowerState {
                capacity_kw: 1800.,
                load_kw: 0.,
                chest: pos,
                boiler: pos,
                coal_in: 0,
                chest_put: 0,
                committed_kj: 0.,
                drain_horizon: 120000,
            }),
            ..Default::default()
        }));
        sim.inv.add("lab", 1);
        sim.place_lab(&EntityPlacement { item: "lab".to_owned(), position: pos, direction: None }, "Lab").unwrap();
        assert_eq!(sim.factory.as_ref().unwrap().power.as_ref().unwrap().load_kw, 60.);
        assert!(sim.queue_research(&["automation"], "").is_err());
        sim.set_tech_done("automation-science-pack", sim.tick);
        assert_eq!(sim.unlock_tick("automation-science-pack"), Some(sim.tick));
        assert!(sim.queue_research(&["automation"; 8], "").is_err());
        assert!(sim.queue_research(&["automation"; 2], "").is_err());
        assert!(sim.queue_research(&["steam-power"], "").is_err());
        assert!(sim.queue_research(&["engine", "steel-processing", "logistic-science-pack"], "").is_err());
        let before_queue = sim.tick;
        sim.queue_research(&["automation", "logistic-science-pack"], "Queue").unwrap();
        assert_eq!(sim.tick, before_queue);
        assert_eq!(sim.steps.iter().filter(|s| s.kind == StepKind::Tech).count(), 2);
        assert_eq!(sim.unlock_tick("assembling-machine-1"), None);
        sim.inv.add("automation-science-pack", 200);
        sim.inv.add("logistic-science-pack", 200);
        let before_load = sim.steps.len();
        assert!(sim.load_lab(0, 200, 200, "").is_err());
        assert_eq!(sim.steps.len(), before_load);
        sim.factory.as_mut().unwrap().power.as_mut().unwrap().coal_in = 20;
        sim.load_lab(0, 200, 200, "Load").unwrap();
        let m = sim.factory.as_ref().unwrap().research.as_ref().unwrap();
        assert_eq!(m.delivered, [LAB_PACK_LIMIT; 2]);
        assert_eq!(sim.inv.get("automation-science-pack"), 10);
        assert_eq!(sim.inv.get("logistic-science-pack"), 10);
        assert_eq!(
            sim.steps[before_load..].iter().filter(|s| s.kind == StepKind::Put && s.inventory.as_deref() == Some("input")).count(),
            2
        );
        let gate = sim.unlock_tick("assembling-machine-1").unwrap();
        sim.wait_until(gate, "Unlock");
        assert_eq!(sim.tech_done_tick("automation"), Some(gate - RESEARCH_GATE_MARGIN + LAB_DONE_MARGIN));
    }
}

#[cfg(test)]
mod machine_tests {
    use super::*;
    use crate::sim::tests::fixture;

    fn power() -> PowerState {
        let pos = Point { x: 2.0, y: 2.0 };
        PowerState {
            capacity_kw: 1800.0,
            load_kw: 0.0,
            chest: pos,
            boiler: pos,
            coal_in: 1,
            chest_put: 0,
            committed_kj: 0.0,
            drain_horizon: 9600,
        }
    }

    fn setup<'a>(sim: &mut SimState<'a>) {
        sim.cfg = SimConfig::GOTLAP;
        sim.factory = Some(Box::new(Factory { power: Some(power()), ..Default::default() }));
    }

    fn place(sim: &mut SimState<'_>, electric: bool) -> usize {
        let item = if electric { "assembling-machine-1" } else { "stone-furnace" };
        sim.inv.add(item, 1);
        let p = EntityPlacement { item: item.to_owned(), position: Point { x: 5.5, y: 0.5 }, direction: None };
        sim.place_crafter(&p, if electric { "gear" } else { "steel" }, electric).unwrap()
    }

    #[test]
    fn power_load_cap_rejects() {
        let mut p = power();
        p.add_consumer(77.5, true, 3600).unwrap();
        assert_eq!(p.committed_kj, 250.0);
        p.add_consumer(1614.5, false, 3600).unwrap();
        assert_eq!(p.load_kw, LOAD_LIMIT * p.capacity_kw);
        let before = p.clone();
        assert!(p.add_consumer(0.1, false, 3600).is_err());
        assert_eq!(p, before);
    }

    #[test]
    fn power_prepaid_rejects_unfunded_load() {
        let mut p = power();
        p.commit_power(COAL_KJ_LO).unwrap();
        assert_eq!(p.power_margin_kj(), 0.0);
        assert!(p.commit_power(0.1).is_err());
        assert!(p.add_consumer(77.5, true, 0).is_err());
        assert_eq!(p.load_kw, 0.0);
        assert_eq!(p.committed_kj, COAL_KJ_LO);
    }

    #[test]
    fn power_chest_put_and_cap() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        sim.steam_power_mut().unwrap().chest_put = 1498;
        sim.refuel_power(2, "power").unwrap();
        assert_eq!(sim.power_margin_kj(), 3.0 * COAL_KJ_LO);
        assert!(sim.refuel_power(1, "power").is_err());
        assert_eq!(sim.steps.len(), 1);
        assert_eq!(sim.steps[0].inventory.as_deref(), Some("chest"));
        assert_eq!(sim.inv.get("coal"), 38);
    }

    #[test]
    fn crafter_p2_p4_recipe_timings() {
        let Ok(p) = Prototypes::shared() else { return };
        for (recipe, nominal, expected) in [
            ("automation-science-pack", 600, 607),
            ("logistic-science-pack", 720, 729),
            ("engine-unit", 1200, 1213),
            ("iron-gear-wheel", 60, 62),
            ("copper-cable", 60, 62),
            ("steel-plate", 960, 971),
        ] {
            let mut c = Crafter::empty(Point { x: 0.0, y: 0.0 }, "test", recipe != "steel-plate");
            c.configure(p, recipe).unwrap();
            assert_eq!((c.nominal_ticks, c.craft_ticks), (nominal, expected), "{recipe}");
        }
    }

    #[test]
    fn crafter_runs_credit_inside_and_max_load() {
        let Ok(p) = Prototypes::shared() else { return };
        let mut c = Crafter::empty(Point { x: 0.0, y: 0.0 }, "cable", true);
        c.configure(p, "copper-cable").unwrap();
        assert_eq!(c.product, ("copper-cable", 2));
        assert_eq!(c.max_load(0), 99);
        c.runs = vec![(10, 2), (134, 3), (1000, 2)];
        c.loaded = 7;
        assert_eq!((c.done(133), c.started(133)), (1, 2));
        assert_eq!((c.done(134), c.started(134)), (2, 3));
        assert_eq!((c.done(999), c.started(999)), (5, 5));
        assert_eq!((c.done(1000), c.started(1000)), (5, 6));
        assert_eq!(c.inside_hi(0, 69), 7);
        assert_eq!(c.inside_hi(0, 70), 6);
        assert_eq!(c.credit(131), 0);
        assert_eq!(c.credit(132), 2);
        assert_eq!(c.max_load(999), 92);
        c.credited = 6;
        assert_eq!(c.max_load(999), 95);
        assert_eq!(c.ready_for_credit(5), Some(1122));
        assert_eq!(c.credit(1122), 6);
        assert_eq!(c.ready_for_credit(9), None);
    }

    #[test]
    fn crafter_take_none_below_one() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        let idx = place(&mut sim, true);
        assert!(sim.load_crafter(idx, 1, "before recipe").is_err());
        assert!(sim.set_crafter_recipe(idx, "engine-unit", "locked").is_err());
        sim.set_crafter_recipe(idx, "iron-gear-wheel", "configure").unwrap();
        sim.inv.set("iron-plate", 2);
        sim.pending.push((100, "iron-plate", 2));
        sim.load_crafter(idx, 2, "feed gears").unwrap();
        assert_eq!(sim.tick, 101);
        assert_eq!(sim.crafter(idx).unwrap().runs, &[(102, 2)]);
        let steps = sim.steps.len();
        assert_eq!(sim.take_crafter(idx, "take").unwrap(), 0);
        assert_eq!(sim.steps.len(), steps);
        assert!(sim.wait_crafter(idx, 3, "wait").is_err());
        sim.wait_crafter(idx, 2, "wait").unwrap();
        assert_eq!(sim.tick, 102 + 2 * 62 + TAKE_MARGIN);
        assert!(sim.steps.last().unwrap().comment.as_ref().unwrap().contains("assembler gear"));
        assert_eq!(sim.take_crafter(idx, "take").unwrap(), 2);
        // Gears are a hand-craft ingredient, so the take collects exactly the credited output.
        assert_eq!(sim.steps.last().unwrap().amount, Some(2));
        assert_eq!(sim.inv.get("iron-gear-wheel"), 2);
        assert_eq!(sim.take_crafter(idx, "take again").unwrap(), 0);
    }

    #[test]
    fn mid_run_take_all_cannot_claim_the_same_output_twice() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        let i = place(&mut sim, true);
        // Iron chests go into no hand-craft, so their takes collect all output.
        sim.set_crafter_recipe(i, "iron-chest", "").unwrap();
        sim.inv.set("iron-plate", 24);
        sim.load_crafter(i, 2, "").unwrap();
        sim.wait_crafter(i, 1, "").unwrap();
        assert_eq!(sim.take_crafter(i, "").unwrap(), 1);
        assert_eq!(sim.steps.last().unwrap().amount, None);
        // Both nominal 60-tick chests could already have been removed in the first take.
        sim.wait(100, "");
        let steps = sim.steps.len();
        assert_eq!(sim.take_crafter(i, "").unwrap(), 0);
        assert_eq!(sim.steps.len(), steps);
        sim.load_crafter(i, 1, "").unwrap();
        sim.wait_crafter(i, 1, "").unwrap();
        assert_eq!(sim.take_crafter(i, "").unwrap(), 2);
        assert_eq!(sim.inv.get("iron-chest"), 3);
    }

    #[test]
    fn exact_takes_leave_early_output_for_later_takes() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        let i = place(&mut sim, true);
        sim.set_crafter_recipe(i, "iron-gear-wheel", "").unwrap();
        sim.inv.set("iron-plate", 4);
        sim.load_crafter(i, 2, "").unwrap();
        sim.wait_crafter(i, 1, "").unwrap();
        assert_eq!(sim.take_crafter(i, "").unwrap(), 1);
        assert_eq!(sim.steps.last().unwrap().amount, Some(1));
        // The take left any gear made early in the machine, so the second is credited once it is surely done.
        sim.wait(100, "");
        assert_eq!(sim.take_crafter(i, "").unwrap(), 1);
        assert_eq!(sim.steps.last().unwrap().amount, Some(1));
        assert_eq!(sim.inv.get("iron-gear-wheel"), 2);
    }

    #[test]
    fn crafter_steel_load_requires_unlock() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        let idx = place(&mut sim, false);
        sim.inv.set("iron-plate", 45);
        assert!(sim.load_crafter(idx, 9, "steel").is_err());
        // Install a completed lab technology with the gate margin elapsed.
        sim.factory.as_deref_mut().unwrap().research = Some(ResearchModel {
            techs: Arc::from([LabTech { name: "steel-processing", count: 50, rate: 6, green: false }]),
            head: 1,
            progress: 0,
            labs: Vec::new(),
            stock: Vec::new(),
            last_tick: 1,
            done: vec![Some(1)],
            delivered: [50, 0],
        });
        sim.wait_until(1 + RESEARCH_GATE_MARGIN, "");
        assert!(sim.load_crafter(idx, 9, "unfuelled steel").is_err());
        assert_eq!(sim.inv.get("iron-plate"), 45);
        sim.fuel_crafter(idx, 5, "fuel").unwrap();
        sim.load_crafter(idx, 9, "45 iron for 9 steel").unwrap();
        let c = sim.crafter(idx).unwrap();
        assert_eq!(c.run_end - c.runs[0].0, 8739);
        assert_eq!(c.loaded, 9);
        sim.wait_crafter(idx, 9, "").unwrap();
        assert_eq!(sim.take_crafter(idx, "").unwrap(), 9);
        assert_eq!(sim.inv.get("steel-plate"), 9);
    }

    #[test]
    fn fuel_crafter_never_frees_slots_while_idle() {
        let Some(f) = fixture() else { return };
        let mut sim = f.state(true);
        setup(&mut sim);
        sim.inv.set("coal", 100);
        let idx = place(&mut sim, false);
        sim.fuel_crafter(idx, 60, "fill").unwrap();
        sim.wait_until(200_000, "");
        sim.fuel_crafter(idx, 15, "still full").unwrap();
        assert_eq!(sim.crafter(idx).unwrap().fuel_put, 45);
        assert_eq!(sim.inv.get("coal"), 55);
    }
}
