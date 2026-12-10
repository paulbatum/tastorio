//! Prototype-driven flow model of a goal (`docs/generic-factory-planner.md`, Section 5).
//!
//! - [`FlowGraph`]: the goal's closed item/recipe bill of materials and technology DAG, derived from [`Prototypes`]
//!   alone: which recipes each machine kind (and the character) may craft, which technology unlocks each recipe, the
//!   science-pack bill of each technology and the build cost of every investment entity.
//! - [`FlowState`]: a dense snapshot of a factory (stock, hand queue, machines, labs, research, plate sources), built
//!   from a [`SimState`] by [`FlowState::from_sim`] or by hand.
//! - [`h_flow`]: a fast bottleneck makespan estimate of the ticks left: the largest of the research chain, crafting
//!   throughput (hand and machines sharing dual-eligible recipes), plate supply with fuel debt, and the unlock-gated
//!   critical path to the goal items.
//! - [`FlowState::apply`] / [`h_flow_after`] / [`best_recipe`]: what-if queries for investments (a new machine, a
//!   re-recipe, a lab, a smelter), so planners can rank expansion actions by their effect on [`h_flow`].
//!
//! Installed capacity counts fully; capacity the planner could still add (free slots, idle machines to re-recipe) is
//! priced with its build cost plus a setup delay, so actually investing lowers [`h_flow`] by more than it costs.

use anyhow::{Result, anyhow, bail};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::sim::{LAB_DUR, Metal, RESEARCH_GATE_MARGIN, SMELT_TICKS_DRILL, SimState};
use crate::types::Prototypes;

pub type ItemId = u16;
pub type RecipeId = u16;
pub type TechId = u16;
pub type KindId = u8;

/// Estimates past this many ticks mean "no capacity can ever finish this work".
pub const INFEASIBLE: i64 = 10_000_000;
/// Science packs the simulator's labs hold, in `ResearchModel::stock` order.
const LAB_PACKS: [&str; 2] = ["automation-science-pack", "logistic-science-pack"];

/// A goal's terminal requirements and the vocabulary its factory is built from.
#[derive(Debug, Clone, Copy)]
pub struct FlowGoal<'a> {
    /// Items the goal crafts (and places or keeps).
    pub items: &'a [(&'a str, i64)],
    /// Technologies the goal researches beyond those its recipes need.
    pub techs: &'a [&'a str],
    /// Leaf items supplied outside the crafting graph (plates, stone, coal, wood).
    pub raw: &'a [&'a str],
    /// Crafting machine entities, e.g. `assembling-machine-1`, `stone-furnace`.
    pub machines: &'a [&'a str],
    /// Entity items whose build cost is priced for investments (machines, labs, smelters, poles).
    pub investments: &'a [&'a str],
}

/// One recipe of the goal's closure, producing exactly one item.
#[derive(Debug, Clone)]
pub struct FlowRecipe<'p> {
    pub name: &'p str,
    pub product: ItemId,
    pub per_run: f64,
    pub ingredients: Vec<(ItemId, f64)>,
    /// Hand-craft ticks per run (`energy * 60`).
    pub hand_ticks: f64,
    /// The character can craft it.
    pub hand: bool,
    /// The machine kind that can craft it, if any.
    pub machine: Option<KindId>,
    /// The technology that unlocks it (None if enabled from the start).
    pub unlock: Option<TechId>,
}

/// One technology of the goal's closure.
#[derive(Debug, Clone)]
pub struct FlowTech<'p> {
    pub name: &'p str,
    pub prereqs: Vec<TechId>,
    /// Lab units (0 for trigger technologies).
    pub units: i64,
    /// Ticks one lab spends per unit.
    pub unit_ticks: f64,
    /// Science packs per unit.
    pub packs: Vec<(ItemId, i64)>,
    pub unlocks: Vec<RecipeId>,
}

/// A crafting machine entity and the item that places it.
#[derive(Debug, Clone)]
pub struct MachineKind<'p> {
    pub entity: &'p str,
    pub item: Option<ItemId>,
    pub speed: f64,
}

/// Raw items and hand-craft ticks to make one unit of an item from raw materials.
#[derive(Debug, Clone, Default)]
pub struct BuildCost {
    pub hand_ticks: i64,
    pub raw: Vec<(ItemId, i64)>,
}

/// The goal's closed bill of materials and technology DAG over dense ids.
#[derive(Debug, Clone)]
pub struct FlowGraph<'p> {
    pub items: Vec<&'p str>,
    item_index: FxHashMap<&'p str, ItemId>,
    pub recipes: Vec<FlowRecipe<'p>>,
    recipe_index: FxHashMap<&'p str, RecipeId>,
    recipe_of: Vec<Option<RecipeId>>,
    /// Every item, each consumer before its ingredients.
    order: Vec<ItemId>,
    /// In research order: prerequisites first, single-pack technologies before mixed ones.
    pub techs: Vec<FlowTech<'p>>,
    tech_index: FxHashMap<&'p str, TechId>,
    pub kinds: Vec<MachineKind<'p>>,
    pub goal: Vec<(ItemId, i64)>,
    pub raw: Vec<ItemId>,
    build_cost: Vec<Option<BuildCost>>,
    lab: Option<ItemId>,
}

fn entity_categories(p: &Prototypes, entity: &str) -> Vec<String> {
    p.raw_entity(entity)
        .and_then(|e| e.get("crafting_categories"))
        .and_then(|c| c.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

impl<'p> FlowGraph<'p> {
    /// Close `goal` over recipes (one per item: the same-named recipe, else the alphabetically first single-product
    /// recipe the character or a machine can craft) and technologies (goal techs, recipe unlocks, prerequisites).
    pub fn new(p: &'p Prototypes, goal: &FlowGoal<'_>) -> Result<Self> {
        let raw_names: FxHashSet<&str> = goal.raw.iter().copied().collect();
        let mut kinds = Vec::new();
        let mut kind_categories = Vec::new();
        for &m in goal.machines {
            let (name, e) = p.entities.get_key_value(m).ok_or_else(|| anyhow!("unknown machine {m}"))?;
            kinds.push((name.as_str(), e.crafting_speed.ok_or_else(|| anyhow!("{m} has no crafting speed"))?));
            kind_categories.push(entity_categories(p, m));
        }
        let eligible = |r: &crate::types::Recipe| -> (bool, Option<KindId>) {
            let hand = p.handcraftable(&r.name);
            let kind = kind_categories.iter().position(|cats| r.categories.iter().any(|c| cats.contains(c))).map(|k| k as KindId);
            (hand, kind)
        };
        // Single-product craftable recipes per item, and unlocking technologies per recipe.
        let mut makers: FxHashMap<&str, Vec<&crate::types::Recipe>> = FxHashMap::default();
        for r in p.recipes.values() {
            if let [(item, n)] = r.products.as_slice()
                && *n > 0.0
                && eligible(r) != (false, None)
            {
                makers.entry(item.as_str()).or_default().push(r);
            }
        }
        let mut unlockers: FxHashMap<&str, Vec<&crate::types::TechProto>> = FxHashMap::default();
        for t in p.technologies.values() {
            for r in &t.unlocks_recipes {
                unlockers.entry(r.as_str()).or_default().push(t);
            }
        }
        let place_item = |entity: &str| -> Option<&'p str> {
            let mut names: Vec<&'p str> =
                p.items.values().filter(|i| i.place_result.as_deref() == Some(entity)).map(|i| i.name.as_str()).collect();
            names.sort_unstable();
            names.first().copied()
        };

        // Closure.
        let mut item_set: FxHashSet<&'p str> = FxHashSet::default();
        let mut chosen: FxHashMap<&'p str, &'p crate::types::Recipe> = FxHashMap::default();
        let mut tech_set: FxHashSet<&'p str> = FxHashSet::default();
        let mut item_work: Vec<&'p str> = Vec::new();
        let mut tech_work: Vec<&'p str> = Vec::new();
        let intern_item = |name: &str| -> Result<&'p str> {
            p.items.get_key_value(name).map(|(k, _)| k.as_str()).ok_or_else(|| anyhow!("unknown item {name}"))
        };
        for &(item, _) in goal.items {
            item_work.push(intern_item(item)?);
        }
        for &item in goal.investments.iter().chain(goal.raw) {
            item_work.push(intern_item(item)?);
        }
        for &(entity, _) in &kinds {
            if let Some(item) = place_item(entity) {
                item_work.push(item);
            }
        }
        for &t in goal.techs {
            tech_work.push(p.technologies.get_key_value(t).map(|(k, _)| k.as_str()).ok_or_else(|| anyhow!("unknown technology {t}"))?);
        }
        let mut unlock_of: FxHashMap<&'p str, &'p str> = FxHashMap::default();
        // Recipes several technologies unlock wait until the rest of the closure is known.
        let mut contested: Vec<&'p str> = Vec::new();
        loop {
            if item_work.is_empty() && tech_work.is_empty() {
                // Prefer an unlocker already in the closure, else the one with the least lab work.
                let Some(recipe) = contested.pop() else { break };
                let techs = &unlockers[recipe];
                let tech = techs
                    .iter()
                    .min_by_key(|t| (!tech_set.contains(t.name.as_str()), t.count.unwrap_or(0) * t.time.unwrap_or(0.0) as i64, t.name.as_str()))
                    .unwrap();
                unlock_of.insert(recipe, tech.name.as_str());
                tech_work.push(tech.name.as_str());
            }
            while let Some(item) = item_work.pop() {
                if !item_set.insert(item) || raw_names.contains(item) {
                    continue;
                }
                let Some(cands) = makers.get(item) else { continue };
                let recipe = cands.iter().find(|r| r.name == item).or_else(|| cands.iter().min_by(|a, b| a.name.cmp(&b.name))).copied();
                let Some(recipe) = recipe else { continue };
                chosen.insert(item, recipe);
                for (ing, _) in &recipe.ingredients {
                    item_work.push(intern_item(ing)?);
                }
                if !recipe.enabled {
                    let techs = unlockers.get(recipe.name.as_str()).ok_or_else(|| anyhow!("nothing unlocks {}", recipe.name))?;
                    if let [tech] = techs.as_slice() {
                        unlock_of.insert(recipe.name.as_str(), tech.name.as_str());
                        tech_work.push(tech.name.as_str());
                    } else {
                        contested.push(recipe.name.as_str());
                    }
                }
            }
            while let Some(tech) = tech_work.pop() {
                if !tech_set.insert(tech) {
                    continue;
                }
                let t = &p.technologies[tech];
                for pre in &t.prerequisites {
                    tech_work.push(p.technologies.get_key_value(pre.as_str()).map(|(k, _)| k.as_str()).ok_or_else(|| anyhow!("unknown {pre}"))?);
                }
                for (pack, _) in &t.ingredients {
                    item_work.push(intern_item(pack)?);
                }
            }
        }

        // Dense ids (sorted for determinism).
        let mut items: Vec<&'p str> = item_set.into_iter().collect();
        items.sort_unstable();
        let item_index: FxHashMap<&'p str, ItemId> = items.iter().enumerate().map(|(i, &n)| (n, i as ItemId)).collect();
        let mut tech_names: Vec<&'p str> = tech_set.into_iter().collect();
        tech_names.sort_unstable();

        // Research order: Kahn's algorithm, preferring fewer pack kinds, then technologies that unlock production (a
        // science pack the closure's research consumes, or a crafting machine or lab) so it can start early, then less
        // work, then name.
        let mut producers: FxHashSet<&str> =
            tech_names.iter().flat_map(|t| p.technologies[*t].ingredients.iter().map(|(i, _)| i.as_str())).collect();
        producers.extend(kinds.iter().filter_map(|&(entity, _)| place_item(entity)));
        producers.extend(place_item("lab"));
        let unlocks_production = |t: &str| {
            chosen.values().any(|r| unlock_of.get(r.name.as_str()) == Some(&t) && r.products.iter().any(|(i, _)| producers.contains(i.as_str())))
        };
        let mut order_techs: Vec<&'p str> = Vec::new();
        let mut placed: FxHashSet<&str> = FxHashSet::default();
        while order_techs.len() < tech_names.len() {
            let next = tech_names
                .iter()
                .filter(|t| !placed.contains(**t))
                .filter(|t| p.technologies[**t].prerequisites.iter().all(|pre| placed.contains(pre.as_str())))
                .min_by_key(|t| {
                    let tp = &p.technologies[**t];
                    (tp.ingredients.len(), !unlocks_production(t), tp.count.unwrap_or(0) * tp.time.unwrap_or(0.0) as i64, **t)
                })
                .copied()
                .ok_or_else(|| anyhow!("technology prerequisites form a cycle"))?;
            placed.insert(next);
            order_techs.push(next);
        }
        let tech_index: FxHashMap<&'p str, TechId> = order_techs.iter().enumerate().map(|(i, &n)| (n, i as TechId)).collect();
        let lab_factor = LAB_DUR as f64 / 1800.0;
        let mut techs: Vec<FlowTech<'p>> = order_techs
            .iter()
            .map(|&name| {
                let t = &p.technologies[name];
                let units = if t.research_trigger.is_some() { 0 } else { t.count.unwrap_or(0) };
                FlowTech {
                    name,
                    prereqs: t.prerequisites.iter().map(|pre| tech_index[pre.as_str()]).collect(),
                    units,
                    unit_ticks: t.time.unwrap_or(0.0) * 60.0 * lab_factor,
                    packs: t.ingredients.iter().map(|(pack, n)| (item_index[pack.as_str()], *n)).collect(),
                    unlocks: Vec::new(),
                }
            })
            .collect();

        let mut recipe_names: Vec<&'p str> = chosen.keys().copied().collect();
        recipe_names.sort_unstable();
        let mut recipes = Vec::new();
        let mut recipe_of = vec![None; items.len()];
        for item in recipe_names {
            let r = chosen[item];
            let (hand, machine) = eligible(r);
            let id = recipes.len() as RecipeId;
            let unlock = unlock_of.get(r.name.as_str()).map(|t| tech_index[t]);
            if let Some(t) = unlock {
                techs[t as usize].unlocks.push(id);
            }
            recipe_of[item_index[item] as usize] = Some(id);
            recipes.push(FlowRecipe {
                name: r.name.as_str(),
                product: item_index[item],
                per_run: r.products[0].1,
                ingredients: r.ingredients.iter().map(|(i, n)| (item_index[i.as_str()], *n)).collect(),
                hand_ticks: r.energy * 60.0,
                hand,
                machine,
                unlock,
            });
        }
        let recipe_index = recipes.iter().enumerate().map(|(i, r)| (r.name, i as RecipeId)).collect();

        // Consumers before ingredients.
        fn visit(i: usize, recipes: &[FlowRecipe<'_>], recipe_of: &[Option<RecipeId>], state: &mut [u8], out: &mut Vec<ItemId>) -> Result<()> {
            match state[i] {
                2 => return Ok(()),
                1 => bail!("recipe cycle"),
                _ => {}
            }
            state[i] = 1;
            if let Some(r) = recipe_of[i] {
                for &(ing, _) in &recipes[r as usize].ingredients {
                    visit(ing as usize, recipes, recipe_of, state, out)?;
                }
            }
            state[i] = 2;
            out.push(i as ItemId);
            Ok(())
        }
        let mut state = vec![0u8; items.len()];
        let mut order = Vec::with_capacity(items.len());
        for i in 0..items.len() {
            visit(i, &recipes, &recipe_of, &mut state, &mut order)?;
        }
        order.reverse();

        let raw = (0..items.len() as ItemId).filter(|&i| recipe_of[i as usize].is_none()).collect();
        let kinds = kinds
            .into_iter()
            .map(|(entity, speed)| MachineKind { entity, item: place_item(entity).and_then(|i| item_index.get(i).copied()), speed })
            .collect();
        let mut graph = Self {
            goal: goal.items.iter().map(|&(i, n)| (item_index[i], n)).collect(),
            lab: item_index.get("lab").copied(),
            items,
            item_index,
            recipes,
            recipe_index,
            recipe_of,
            order,
            techs,
            tech_index,
            kinds,
            raw,
            build_cost: Vec::new(),
        };
        let mut costs = vec![None; graph.items.len()];
        let investments = goal.investments.iter().map(|&i| graph.item_index[i]).chain(graph.kinds.iter().filter_map(|k| k.item));
        for id in investments.collect::<Vec<_>>() {
            costs[id as usize] = Some(graph.unit_cost(id));
        }
        graph.build_cost = costs;
        Ok(graph)
    }

    fn unit_cost(&self, item: ItemId) -> BuildCost {
        let mut gross = vec![0i64; self.items.len()];
        gross[item as usize] = 1;
        let mut hand = 0.0;
        for &i in &self.order {
            let need = gross[i as usize];
            let Some(r) = self.recipe_of[i as usize] else { continue };
            if need <= 0 {
                continue;
            }
            gross[i as usize] = 0;
            let r = &self.recipes[r as usize];
            let runs = (need as f64 / r.per_run).ceil();
            hand += runs * r.hand_ticks;
            for &(ing, n) in &r.ingredients {
                gross[ing as usize] += (n * runs).ceil() as i64;
            }
        }
        BuildCost { hand_ticks: hand.ceil() as i64, raw: self.raw.iter().filter(|&&i| gross[i as usize] > 0).map(|&i| (i, gross[i as usize])).collect() }
    }

    pub fn item(&self, name: &str) -> Option<ItemId> {
        self.item_index.get(name).copied()
    }

    pub fn recipe(&self, name: &str) -> Option<RecipeId> {
        self.recipe_index.get(name).copied()
    }

    pub fn tech(&self, name: &str) -> Option<TechId> {
        self.tech_index.get(name).copied()
    }

    pub fn kind(&self, entity: &str) -> Option<KindId> {
        self.kinds.iter().position(|k| k.entity == entity).map(|k| k as KindId)
    }

    /// The recipe that makes `item`, if it is crafted rather than raw.
    pub fn recipe_for(&self, item: ItemId) -> Option<RecipeId> {
        self.recipe_of[item as usize]
    }

    /// Recipes machines of `kind` can craft, in name order.
    pub fn machine_recipes(&self, kind: KindId) -> impl Iterator<Item = RecipeId> + '_ {
        (0..self.recipes.len() as RecipeId).filter(move |&r| self.recipes[r as usize].machine == Some(kind))
    }

    /// Raw items and hand ticks to make one `item` from raw materials (investment entities and machine items only).
    pub fn build_cost(&self, item: ItemId) -> Option<&BuildCost> {
        self.build_cost.get(item as usize).and_then(Option::as_ref)
    }

    /// Ticks one run of `recipe` takes on a machine of `kind` (before the service tax).
    pub fn machine_ticks(&self, recipe: RecipeId, kind: KindId, p: &FlowParams) -> f64 {
        self.recipes[recipe as usize].hand_ticks / self.kinds[kind as usize].speed * p.machine_slow
    }

    /// Whether `recipe` is usable at `state.tick` (its technology is researched).
    pub fn unlocked(&self, state: &FlowState, recipe: RecipeId) -> bool {
        self.recipes[recipe as usize].unlock.is_none_or(|t| state.tech_units[t as usize] <= 0.0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------------------------

/// An installed crafting machine: its kind, recipe and the tick its loaded work ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowMachine {
    pub kind: KindId,
    pub recipe: Option<RecipeId>,
    pub free: i64,
}

/// Plate sources of one raw item: plates stored in them, each source's `(online, fuel_until)` ticks, and slots left
/// to build.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowSupply {
    pub item: ItemId,
    pub stored: i64,
    pub sources: Vec<(i64, i64)>,
    pub free_slots: u16,
}

/// A dense factory snapshot over a [`FlowGraph`]'s ids.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowState {
    pub tick: i64,
    /// Held, queued, in-machine and in-lab units per item (may go negative after a what-if spend).
    pub stock: Vec<i64>,
    /// Units per item still to make (the goal, plus any committed builds the caller adds).
    pub demand: Vec<i64>,
    /// Tick the hand-craft queue empties.
    pub hand_free: i64,
    pub machines: Vec<FlowMachine>,
    /// Unbuilt machine slots per kind.
    pub free_slots: Vec<u16>,
    /// Lab units left per technology (0 = done).
    pub tech_units: Vec<f64>,
    pub labs: u16,
    pub lab_slots: u16,
    pub supply: Vec<FlowSupply>,
}

impl FlowState {
    /// An empty factory at `tick` with the goal still to make and every technology still to research.
    pub fn new(g: &FlowGraph<'_>, tick: i64) -> Self {
        let mut demand = vec![0; g.items.len()];
        for &(i, n) in &g.goal {
            demand[i as usize] += n;
        }
        Self {
            tick,
            stock: vec![0; g.items.len()],
            demand,
            hand_free: tick,
            machines: Vec::new(),
            free_slots: vec![0; g.kinds.len()],
            tech_units: g.techs.iter().map(|t| t.units as f64).collect(),
            labs: 0,
            lab_slots: 0,
            supply: Vec::new(),
        }
    }

    /// Snapshot `sim`: inventory, queued crafts, crafter contents and recipes, labs and their packs, research
    /// progress, and iron/copper smelters (stored plates advanced to `sim.tick`). Free slots are left at zero for the
    /// caller's layout to fill in.
    pub fn from_sim(g: &FlowGraph<'_>, sim: &SimState<'_>) -> Self {
        let now = sim.tick;
        let mut s = Self::new(g, now);
        s.hand_free = sim.craft_end.max(now);
        for (item, n) in sim.inv.positive() {
            if let Some(i) = g.item(item) {
                s.stock[i as usize] += n;
            }
        }
        for &(_, item, n) in &sim.pending {
            if let Some(i) = g.item(item) {
                s.stock[i as usize] += n;
            }
        }
        // Techs finished outside the lab model (triggers) or before it.
        for (t, tech) in g.techs.iter().enumerate() {
            if sim.tech_done_tick(tech.name).is_some_and(|d| d <= now) {
                s.tech_units[t] = 0.0;
            }
        }
        let electric = g.kind("assembling-machine-1");
        let furnace = g.kind("stone-furnace");
        if let Some(f) = sim.factory.as_deref() {
            for c in &f.crafters {
                let Some(kind) = (if c.electric { electric } else { furnace }) else { continue };
                let recipe = c.recipe.and_then(|r| g.recipe(r));
                if let Some(i) = g.item(c.product.0) {
                    s.stock[i as usize] += (c.loaded * c.product.1 - c.credited).max(0);
                }
                s.machines.push(FlowMachine { kind, recipe, free: c.run_end.max(now) });
            }
            if let Some(r) = f.research.as_ref() {
                let mut model = r.clone();
                model.advance(now);
                s.labs = model.labs.len() as u16;
                for (k, pack) in LAB_PACKS.iter().enumerate() {
                    if let Some(i) = g.item(pack) {
                        s.stock[i as usize] += model.stock.iter().map(|st| (st[k] + LAB_DUR - 1) / LAB_DUR).sum::<i64>();
                    }
                }
                for (q, tech) in model.techs.iter().enumerate() {
                    let Some(t) = g.tech(tech.name) else { continue };
                    s.tech_units[t as usize] = if q < model.head {
                        0.0
                    } else if q == model.head {
                        (tech.count as f64 - model.progress as f64 / LAB_DUR as f64).max(0.0)
                    } else {
                        tech.count as f64
                    };
                }
            }
        }
        for metal in [Metal::Iron, Metal::Copper] {
            let Some(item) = g.item(metal.plate()) else { continue };
            let mut sup = FlowSupply { item, stored: 0, sources: Vec::new(), free_slots: 0 };
            for sm in sim.smelters(metal) {
                let mut c = sm.clone();
                c.advance(now);
                sup.stored += c.stored;
                sup.sources.push((now, sm.fuel_until));
            }
            s.supply.push(sup);
        }
        s
    }

    fn supply_mut(&mut self, item: ItemId) -> &mut FlowSupply {
        if let Some(k) = self.supply.iter().position(|s| s.item == item) {
            return &mut self.supply[k];
        }
        self.supply.push(FlowSupply { item, stored: 0, sources: Vec::new(), free_slots: 0 });
        self.supply.last_mut().unwrap()
    }

    /// Set the unbuilt smelter slots of raw `item`.
    pub fn set_supply_slots(&mut self, item: ItemId, slots: u16) {
        self.supply_mut(item).free_slots = slots;
    }

    /// Pay for one `item`: from stock if held, else its raw cost now and its crafts on the hand queue.
    fn pay(&mut self, g: &FlowGraph<'_>, item: Option<ItemId>) {
        let Some(item) = item else { return };
        if self.stock[item as usize] > 0 {
            self.stock[item as usize] -= 1;
            return;
        }
        if let Some(cost) = g.build_cost(item) {
            self.hand_free = self.hand_free.max(self.tick) + cost.hand_ticks;
            for &(raw, n) in &cost.raw {
                self.stock[raw as usize] -= n;
            }
        }
    }

    /// Model `inv` as done now: pay its build cost, take its slot, and add its capacity (online once its crafts
    /// finish). Returns false if it is not possible (no slot, bad index, locked recipe).
    pub fn apply(&mut self, g: &FlowGraph<'_>, inv: Investment) -> bool {
        match inv {
            Investment::Machine { kind, recipe } => {
                let k = kind as usize;
                if self.free_slots.get(k).is_none_or(|&n| n == 0) || recipe.is_some_and(|r| !g.unlocked(self, r)) {
                    return false;
                }
                self.free_slots[k] -= 1;
                self.pay(g, g.kinds[k].item);
                self.machines.push(FlowMachine { kind, recipe, free: self.hand_free.max(self.tick) });
            }
            Investment::SetRecipe { machine, recipe } => {
                let Some(m) = self.machines.get(machine) else { return false };
                if g.recipes[recipe as usize].machine != Some(m.kind) || !g.unlocked(self, recipe) {
                    return false;
                }
                self.machines[machine].recipe = Some(recipe);
            }
            Investment::Lab => {
                if self.lab_slots == 0 {
                    return false;
                }
                self.lab_slots -= 1;
                self.labs += 1;
                self.pay(g, g.lab);
            }
            Investment::Smelter { item, drill, furnace } => {
                let sup = self.supply.iter().position(|s| s.item == item);
                let Some(k) = sup.filter(|&k| self.supply[k].free_slots > 0) else { return false };
                self.supply[k].free_slots -= 1;
                self.pay(g, drill);
                self.pay(g, furnace);
                let online = self.hand_free.max(self.tick);
                self.supply[k].sources.push((online, i64::MAX / 4));
            }
        }
        true
    }
}

/// A what-if expansion for [`FlowState::apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Investment {
    /// Build a machine of `kind` in a free slot, optionally setting its recipe.
    Machine { kind: KindId, recipe: Option<RecipeId> },
    /// Set (or switch) installed machine `machine` to `recipe`.
    SetRecipe { machine: usize, recipe: RecipeId },
    Lab,
    /// Build a smelter for raw `item` from a drill and a furnace item.
    Smelter { item: ItemId, drill: Option<ItemId>, furnace: Option<ItemId> },
}

// ---------------------------------------------------------------------------------------------------------------
// Estimate
// ---------------------------------------------------------------------------------------------------------------

/// Calibration of [`h_flow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowParams {
    /// Ticks after a technology completes before its recipes may be used.
    pub gate_margin: i64,
    /// Machine craft-time slowdown (the simulator's conservative craft clock).
    pub machine_slow: f64,
    /// Fraction of time an installed machine works (the service tax of loading and emptying it).
    pub machine_utilization: f64,
    /// Ticks to site, place and first load a machine or lab the estimate builds on its own.
    pub build_setup: i64,
    /// Ticks to visit and re-recipe an idle machine the estimate repurposes on its own.
    pub recipe_setup: i64,
    /// Most machines (per kind) and labs the estimate builds on its own.
    pub max_optional: u16,
    /// Ticks per plate of one drill-fed smelter.
    pub supply_ticks: i64,
    /// Ticks a dry smelter loses before a refuel visit restarts it.
    pub refuel_overhead: i64,
    /// Ticks between successive smelters the estimate builds into free slots.
    pub smelter_setup: i64,
}

impl Default for FlowParams {
    fn default() -> Self {
        Self {
            gate_margin: RESEARCH_GATE_MARGIN,
            machine_slow: 1.01,
            machine_utilization: 0.9,
            build_setup: 1800,
            recipe_setup: 900,
            max_optional: 4,
            supply_ticks: SMELT_TICKS_DRILL,
            refuel_overhead: 600,
            smelter_setup: 1800,
        }
    }
}

/// [`h_flow`]'s answer: the remaining-ticks estimate and its terms (each in ticks from `state.tick`).
#[derive(Debug, Clone, PartialEq)]
pub struct FlowEstimate {
    pub total: i64,
    pub research: i64,
    /// Hand plus machine crafting throughput.
    pub crafting: i64,
    /// Per machine kind: its machine-only work (e.g. steel in furnaces, engines in assemblers).
    pub machine_only: Vec<i64>,
    /// Per [`FlowState::supply`] entry.
    pub supply: Vec<i64>,
    /// Unlock-gated critical path to the goal items.
    pub critical: i64,
    /// Machines (per kind) and labs the estimate chose to build on its own.
    pub optional_machines: Vec<u16>,
    pub optional_labs: u16,
}

/// Per-call demand: recipe runs, raw needs and pack-gate data, independent of optional investments.
struct Demand {
    runs: Vec<f64>,
    raw: Vec<i64>,
}

fn expand(g: &FlowGraph<'_>, s: &FlowState) -> Demand {
    let mut gross = s.demand.clone();
    for (t, tech) in g.techs.iter().enumerate() {
        let left = s.tech_units[t];
        if left > 0.0 {
            for &(pack, n) in &tech.packs {
                gross[pack as usize] += (left * n as f64).ceil() as i64;
            }
        }
    }
    let mut runs = vec![0.0; g.recipes.len()];
    for &i in &g.order {
        let need = gross[i as usize] - s.stock[i as usize];
        gross[i as usize] = need.max(0);
        let Some(r) = g.recipe_of[i as usize] else { continue };
        if need <= 0 {
            continue;
        }
        let rec = &g.recipes[r as usize];
        let n = (need as f64 / rec.per_run).ceil();
        runs[r as usize] = n;
        for &(ing, amount) in &rec.ingredients {
            gross[ing as usize] += (amount * n).ceil() as i64;
        }
    }
    Demand { runs, raw: gross }
}

/// Runs of each recipe still needed to reach `s`'s goal and finish its research, net of its stock.
pub fn remaining_runs(g: &FlowGraph<'_>, s: &FlowState) -> Vec<f64> {
    expand(g, s).runs
}

/// Smallest `t` in `[lo, hi]` with monotone `ok(t)`, or None: a galloping search, so near answers cost few probes.
fn first_ok(lo: i64, hi: i64, mut ok: impl FnMut(i64) -> bool) -> Option<i64> {
    if ok(lo) {
        return Some(lo);
    }
    let (mut a, mut step) = (lo, 512);
    let mut b = loop {
        let probe = (lo + step).min(hi);
        if ok(probe) {
            break probe;
        }
        if probe == hi {
            return None;
        }
        a = probe;
        step *= 2;
    };
    // ok(b) holds and ok(a) does not.
    while b - a > 1 {
        let mid = a + (b - a) / 2;
        if ok(mid) { b = mid } else { a = mid }
    }
    Some(b)
}

/// Lab completion of each technology with `labs` labs from `now` and `extra` more online at `extra_at`.
fn research_done(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, labs: u16, extra: u16, extra_at: i64) -> Vec<i64> {
    let now = s.tick;
    let mut done = vec![now; g.techs.len()];
    let mut cur = now;
    for (t, tech) in g.techs.iter().enumerate() {
        let left = s.tech_units[t];
        if left <= 0.0 {
            continue;
        }
        let mut start = cur;
        for &pre in &tech.prereqs {
            start = start.max(done[pre as usize]);
        }
        // Mixed-pack gate: each pack's recipe must be unlocked and one run crafted.
        for &(pack, _) in &tech.packs {
            if let Some(r) = g.recipe_of[pack as usize] {
                let rec = &g.recipes[r as usize];
                if let Some(u) = rec.unlock
                    && s.tech_units[u as usize] > 0.0
                {
                    start = start.max(done[u as usize] + p.gate_margin + rec.hand_ticks as i64);
                }
            }
        }
        let work = left * tech.unit_ticks;
        let end = if labs == 0 && extra == 0 {
            INFEASIBLE + now
        } else if extra == 0 || start >= extra_at {
            start + (work / (labs + extra) as f64).ceil() as i64
        } else {
            let before = (extra_at - start) as f64 * labs as f64;
            if before >= work && labs > 0 {
                start + (work / labs as f64).ceil() as i64
            } else {
                extra_at + ((work - before) / (labs + extra) as f64).ceil() as i64
            }
        };
        done[t] = end.min(now + INFEASIBLE);
        cur = done[t];
    }
    done
}

/// Predicted completion tick of each technology (in [`FlowGraph::techs`] order) on `s`'s labs, with no labs added.
pub fn tech_done(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams) -> Vec<i64> {
    research_done(g, s, p, s.labs, 0, 0)
}

struct CraftCtx<'a> {
    /// (recipe, free tick, runs/tick) of machines set to a recipe with work left.
    dedicated: &'a [(RecipeId, i64, f64)],
    /// Per recipe: its dedicated machines' runs per tick each, and how many there are.
    dedicated_rate: &'a [(f64, u16)],
    /// Per kind: start ticks of machines free for any recipe (idle installed and optional).
    pool: Vec<Vec<i64>>,
    hand_free: i64,
    extra_hand: f64,
    runs: &'a [f64],
}

/// Whether all remaining crafts fit by tick `t`. Dedicated machines that finish their own recipe early join the
/// pool after a re-recipe visit.
fn craft_fits(g: &FlowGraph<'_>, p: &FlowParams, c: &CraftCtx<'_>, t: i64, residual: &mut [f64]) -> bool {
    residual.copy_from_slice(c.runs);
    for &(r, free, rate) in c.dedicated {
        residual[r as usize] -= (t - free).max(0) as f64 * rate;
    }
    let nk = g.kinds.len();
    let mut dual = [0.0f64; 4];
    let mut only = [0.0f64; 4];
    let mut spare = [0.0f64; 4];
    let mut hand = c.extra_hand;
    for (r, &left) in residual.iter().enumerate() {
        let rec = &g.recipes[r];
        if left <= 0.0 {
            let (rate, n) = c.dedicated_rate[r];
            if let Some(k) = rec.machine
                && n > 0
                && (k as usize) < 4
            {
                spare[k as usize] += (-left / rate - (n as i64 * p.recipe_setup) as f64).max(0.0);
            }
            continue;
        }
        match (rec.hand, rec.machine) {
            (true, Some(k)) if (k as usize) < 4 => dual[k as usize] += left * rec.hand_ticks,
            (true, _) => hand += left * rec.hand_ticks,
            (false, Some(k)) if (k as usize) < 4 => only[k as usize] += left * g.machine_ticks(r as RecipeId, k, p),
            _ => {}
        }
    }
    for k in 0..nk.min(4) {
        let cap = (c.pool[k].iter().map(|&s| (t - s).max(0) as f64).sum::<f64>() + spare[k]) * p.machine_utilization;
        if only[k] > cap + 1e-6 {
            return false;
        }
        let spare_hand_ticks = (cap - only[k]) * g.kinds[k].speed / p.machine_slow;
        hand += (dual[k] - spare_hand_ticks).max(0.0);
    }
    hand <= (t - c.hand_free).max(0) as f64 + 1e-6
}

/// Earliest tick machine-only work of `kind` fits its dedicated machines and pool.
fn machine_only_done(g: &FlowGraph<'_>, p: &FlowParams, c: &CraftCtx<'_>, kind: KindId, now: i64) -> i64 {
    let only: Vec<RecipeId> = (0..g.recipes.len() as RecipeId)
        .filter(|&r| !g.recipes[r as usize].hand && g.recipes[r as usize].machine == Some(kind) && c.runs[r as usize] > 0.0)
        .collect();
    if only.is_empty() {
        return now;
    }
    let ok = |t: i64| {
        let mut left = 0.0;
        for &r in &only {
            let mut runs = c.runs[r as usize];
            for &(dr, free, rate) in c.dedicated {
                if dr == r {
                    runs -= (t - free).max(0) as f64 * rate;
                }
            }
            left += runs.max(0.0) * g.machine_ticks(r, kind, p);
        }
        let cap: f64 = c.pool[kind as usize].iter().map(|&s| (t - s).max(0) as f64).sum::<f64>() * p.machine_utilization;
        left <= cap + 1e-6
    };
    first_ok(now, now + INFEASIBLE, ok).unwrap_or(now + INFEASIBLE)
}

/// Earliest tick `need` more plates of `sup` exist, counting sources it may still build into `free_slots`.
fn supply_done(p: &FlowParams, sup: &FlowSupply, need: i64, now: i64) -> i64 {
    let need = need - sup.stored;
    if need <= 0 {
        return now;
    }
    let ticks = p.supply_ticks.max(1);
    let made = |t: i64| -> i64 {
        let mut n = 0;
        for &(online, f) in &sup.sources {
            let start = online.max(now);
            n += (t.min(f) - start).max(0) / ticks;
            n += (t - f.max(start) - p.refuel_overhead).max(0) / ticks;
        }
        for j in 1..=sup.free_slots as i64 {
            n += (t - now - j * p.smelter_setup).max(0) / ticks;
        }
        n
    };
    first_ok(now, now + INFEASIBLE, |t| made(t) >= need).unwrap_or(now + INFEASIBLE)
}

/// Remaining-ticks estimate of `state` reaching its goal: the bottleneck of research, crafting, supply and the
/// unlock-gated critical path, minimised over the machines and labs the estimate may build on its own.
pub fn h_flow(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams) -> FlowEstimate {
    let now = s.tick;
    let d = expand(g, s);
    let nk = g.kinds.len();

    // Installed machines: dedicated to a recipe with work left, else idle and re-recipable after a visit.
    let mut dedicated = Vec::new();
    let mut dedicated_rate = vec![(0.0, 0u16); g.recipes.len()];
    let mut base_pool: Vec<Vec<i64>> = vec![Vec::new(); nk];
    for m in &s.machines {
        match m.recipe {
            Some(r) if d.runs[r as usize] > 0.0 => {
                let rate = p.machine_utilization / g.machine_ticks(r, m.kind, p);
                dedicated.push((r, m.free.max(now), rate));
                dedicated_rate[r as usize] = (rate, dedicated_rate[r as usize].1 + 1);
            }
            _ => base_pool[m.kind as usize].push(m.free.max(now) + p.recipe_setup),
        }
    }

    let hand_start = s.hand_free.max(now);
    let lab_cost = g.lab.and_then(|l| g.build_cost(l)).map_or(0, |c| c.hand_ticks);
    let max_k: Vec<u16> = (0..nk).map(|k| s.free_slots[k].min(p.max_optional)).collect();
    let max_l = s.lab_slots.min(p.max_optional);

    let base_done = research_done(g, s, p, s.labs, 0, 0);
    let eval = |opt: &[u16], labs: u16| -> FlowEstimate {
        let mut extra_hand = 0.0;
        let mut raw_extra: Vec<(ItemId, i64)> = Vec::new();
        let mut pool = base_pool.clone();
        let mut hand_cursor = hand_start;
        let mut placed = now;
        for (k, &n) in opt.iter().enumerate() {
            let Some(cost) = g.kinds[k].item.and_then(|i| g.build_cost(i)) else { continue };
            // The character sites optional machines one after another, each once its crafts are done.
            for _ in 0..n {
                hand_cursor += cost.hand_ticks;
                placed = placed.max(hand_cursor) + p.build_setup;
                pool[k].push(placed);
            }
            extra_hand += (cost.hand_ticks * n as i64) as f64;
            raw_extra.extend(cost.raw.iter().map(|&(i, a)| (i, a * n as i64)));
        }
        if labs > 0 {
            extra_hand += (lab_cost * labs as i64) as f64;
            if let Some(c) = g.lab.and_then(|l| g.build_cost(l)) {
                raw_extra.extend(c.raw.iter().map(|&(i, a)| (i, a * labs as i64)));
            }
        }
        let lab_at = placed.max(hand_cursor + lab_cost * labs as i64) + p.build_setup;
        let lab_done;
        let done: &[i64] = if labs == 0 {
            &base_done
        } else {
            lab_done = research_done(g, s, p, s.labs, labs, lab_at);
            &lab_done
        };
        let research = done.iter().copied().max().unwrap_or(now);

        let ctx = CraftCtx { dedicated: &dedicated, dedicated_rate: &dedicated_rate, pool, hand_free: hand_start, extra_hand, runs: &d.runs };
        let mut scratch = vec![0.0; g.recipes.len()];
        let crafting =
            first_ok(now, now + INFEASIBLE, |t| craft_fits(g, p, &ctx, t, &mut scratch)).unwrap_or(now + INFEASIBLE);
        let machine_only: Vec<i64> = (0..nk).map(|k| machine_only_done(g, p, &ctx, k as KindId, now) - now).collect();

        let supply: Vec<i64> = s
            .supply
            .iter()
            .map(|sup| {
                let need = d.raw[sup.item as usize] + raw_extra.iter().filter(|e| e.0 == sup.item).map(|e| e.1).sum::<i64>();
                supply_done(p, sup, need, now) - now
            })
            .collect();

        // Critical path: a recipe finishes no earlier than its unlock plus its runs at full rate, nor before its
        // last ingredient plus one run.
        let mut finish = vec![now; g.items.len()];
        for &i in g.order.iter().rev() {
            let Some(r) = g.recipe_of[i as usize] else { continue };
            let n = d.runs[r as usize];
            if n <= 0.0 {
                continue;
            }
            let rec = &g.recipes[r as usize];
            let ready = rec.unlock.map_or(now, |t| if s.tech_units[t as usize] > 0.0 { done[t as usize] + p.gate_margin } else { now });
            let mut rate = if rec.hand { 1.0 / rec.hand_ticks.max(1.0) } else { 0.0 };
            let mut one = if rec.hand { rec.hand_ticks } else { f64::INFINITY };
            if let Some(k) = rec.machine {
                let machines = s.machines.iter().filter(|m| m.kind == k).count() + opt[k as usize] as usize;
                let mt = g.machine_ticks(r, k, p);
                rate += machines as f64 * p.machine_utilization / mt;
                if machines > 0 {
                    one = one.min(mt);
                }
            }
            if rate <= 0.0 {
                finish[i as usize] = now + INFEASIBLE;
                continue;
            }
            let mut f = ready + (n / rate).ceil() as i64;
            for &(ing, _) in &rec.ingredients {
                f = f.max(finish[ing as usize] + one.ceil() as i64);
            }
            finish[i as usize] = f.min(now + INFEASIBLE);
        }
        let critical = (0..g.items.len()).filter(|&i| s.demand[i] > 0).map(|i| finish[i]).max().unwrap_or(now);

        let research = research - now;
        let crafting = crafting - now;
        let critical = critical - now;
        let total = [research, crafting, critical].into_iter().chain(machine_only.iter().copied()).chain(supply.iter().copied()).max().unwrap_or(0);
        FlowEstimate {
            total: total.clamp(0, INFEASIBLE),
            research,
            crafting,
            machine_only,
            supply,
            critical,
            optional_machines: opt.to_vec(),
            optional_labs: labs,
        }
    };

    // Coordinate descent over optional machines per kind, then labs.
    let mut opt = vec![0u16; nk];
    let mut best = eval(&opt, 0);
    for k in 0..nk {
        for n in 1..=max_k[k] {
            opt[k] = n;
            let e = eval(&opt, 0);
            if e.total < best.total {
                best = e;
            } else {
                opt[k] = best.optional_machines[k];
                break;
            }
        }
    }
    let opt = best.optional_machines.clone();
    for l in 1..=max_l {
        let e = eval(&opt, l);
        if e.total < best.total {
            best = e;
        } else {
            break;
        }
    }
    best
}

/// [`h_flow`] after modelling `inv` as done now, or None if it is not possible.
pub fn h_flow_after(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, inv: Investment) -> Option<FlowEstimate> {
    let mut next = s.clone();
    next.apply(g, inv).then(|| h_flow(g, &next, p))
}

/// The unlocked recipe for a new (or re-recipable) machine of `kind` that lowers [`h_flow`] the most, with the
/// resulting estimate's total. `machine` re-recipes that installed machine; None builds a new one.
pub fn best_recipe(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, kind: KindId, machine: Option<usize>) -> Option<(RecipeId, i64)> {
    g.machine_recipes(kind)
        .filter_map(|r| {
            let inv = match machine {
                Some(m) => Investment::SetRecipe { machine: m, recipe: r },
                None => Investment::Machine { kind, recipe: Some(r) },
            };
            h_flow_after(g, s, p, inv).map(|e| (r, e.total))
        })
        .min_by_key(|&(r, t)| (t, r))
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
