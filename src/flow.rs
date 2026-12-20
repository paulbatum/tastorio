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
/// Most distinct science packs a goal's research may consume.
const MAX_PACKS: usize = 8;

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
    /// Investment items one more raw plate source (a smelter) is built from.
    pub source: &'a [&'a str],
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
    /// Science packs the closure's research consumes (item ids, ascending).
    pub packs: Vec<ItemId>,
    /// Per item: its index in [`FlowGraph::packs`].
    pack_index: Vec<Option<u8>>,
    /// Per recipe: whether it makes one of [`FlowGraph::packs`].
    pack_recipe: Vec<bool>,
    /// Locked machine recipes whose unlock re-plans the machines of their kind: lab packs and machine-only recipes.
    replan: Vec<RecipeId>,
    /// Hand ticks and raw items to make one more plate source ([`FlowGoal::source`]) from raw materials.
    source_ticks: i64,
    source_raw: Vec<(ItemId, i64)>,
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
            packs: Vec::new(),
            pack_index: Vec::new(),
            pack_recipe: Vec::new(),
            replan: Vec::new(),
            source_ticks: 0,
            source_raw: Vec::new(),
        };
        let mut packs: Vec<ItemId> = graph.techs.iter().flat_map(|t| t.packs.iter().map(|p| p.0)).collect();
        packs.sort_unstable();
        packs.dedup();
        if packs.len() > MAX_PACKS {
            bail!("research consumes {} kinds of science pack (at most {MAX_PACKS})", packs.len());
        }
        graph.pack_index = vec![None; graph.items.len()];
        for (k, &i) in packs.iter().enumerate() {
            graph.pack_index[i as usize] = Some(k as u8);
        }
        graph.packs = packs;
        graph.pack_recipe = graph
            .recipes
            .iter()
            .enumerate()
            .map(|(r, rec)| graph.pack_index[rec.product as usize].is_some() && graph.recipe_of[rec.product as usize] == Some(r as RecipeId))
            .collect();
        graph.replan = (0..graph.recipes.len() as RecipeId)
            .filter(|&r| {
                let rec = &graph.recipes[r as usize];
                rec.machine.is_some() && rec.unlock.is_some() && (graph.is_pack(r) || !rec.hand)
            })
            .collect();
        let mut costs = vec![None; graph.items.len()];
        let investments = goal.investments.iter().map(|&i| graph.item_index[i]).chain(graph.kinds.iter().filter_map(|k| k.item));
        for id in investments.collect::<Vec<_>>() {
            costs[id as usize] = Some(graph.unit_cost(id));
        }
        graph.build_cost = costs;
        let mut source_ticks = 0;
        let mut source_raw: Vec<(ItemId, i64)> = Vec::new();
        for &name in goal.source {
            let cost = graph
                .item(name)
                .and_then(|i| graph.build_cost(i))
                .ok_or_else(|| anyhow!("{name} is not an investment"))?;
            source_ticks += cost.hand_ticks;
            for &(raw, n) in &cost.raw {
                match source_raw.iter_mut().find(|e| e.0 == raw) {
                    Some(e) => e.1 += n,
                    None => source_raw.push((raw, n)),
                }
            }
        }
        graph.source_ticks = source_ticks;
        graph.source_raw = source_raw;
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

    /// Whether `recipe` makes a science pack the closure's research consumes.
    pub fn is_pack(&self, recipe: RecipeId) -> bool {
        self.pack_recipe[recipe as usize]
    }

    /// Whether `recipe` is usable at `state.tick` (its technology is researched).
    pub fn unlocked(&self, state: &FlowState, recipe: RecipeId) -> bool {
        self.recipes[recipe as usize].unlock.is_none_or(|t| state.tech_units[t as usize] <= 0.0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------------------------

/// An installed crafting machine: its kind, recipe, the tick its loaded work ends and the units of its product that
/// work has still to make (already counted in [`FlowState::stock`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowMachine {
    pub kind: KindId,
    pub recipe: Option<RecipeId>,
    pub free: i64,
    pub loaded: i64,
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
                let held = (c.loaded * c.product.1 - c.credited).max(0);
                if let Some(i) = g.item(c.product.0) {
                    s.stock[i as usize] += held;
                }
                let unmade = if c.craft_ticks > 0 { c.runs.iter().map(|&(_, n)| n).sum::<i64>() - c.done(now) } else { 0 };
                s.machines.push(FlowMachine { kind, recipe, free: c.run_end.max(now), loaded: (unmade * c.product.1).clamp(0, held) });
            }
            if let Some(r) = f.research.as_ref() {
                let mut model = r.clone();
                model.advance(now);
                s.labs = model.labs.len() as u16;
                for (k, pack) in LAB_PACKS.iter().enumerate() {
                    if let Some(i) = g.item(pack) {
                        s.stock[i as usize] += model.stock.iter().map(|st| st[k]).sum::<i64>() / LAB_DUR;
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
                self.machines.push(FlowMachine { kind, recipe, free: self.hand_free.max(self.tick), loaded: 0 });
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
    /// Share of its time the hand gives to science packs (machines make them; the hand mostly builds and makes
    /// intermediates): research stays finite with no pack machine, and each one visibly speeds it up.
    pub hand_pack_share: f64,
    /// Installed machine index held dedicated to its recipe until the next replan unlock (preventing short-demand
    /// recipes from gaming recipe ranking by graduating early into the flexible pool).
    pub pin_machine: Option<usize>,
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
            hand_pack_share: 0.25,
            pin_machine: None,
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

/// Per-call demand: recipe runs, net raw needs, and unspent stock surplus per item.
struct Demand {
    runs: Vec<f64>,
    raw: Vec<i64>,
    surplus: Vec<i64>,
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
    let mut surplus = vec![0i64; g.items.len()];
    for &i in &g.order {
        let need = gross[i as usize] - s.stock[i as usize];
        surplus[i as usize] = (-need).max(0);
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
    Demand { runs, raw: gross, surplus }
}

/// Runs of each recipe still needed to reach `s`'s goal and finish its research, net of its stock.
pub fn remaining_runs(g: &FlowGraph<'_>, s: &FlowState) -> Vec<f64> {
    expand(g, s).runs
}

/// Smallest `t` in `[lo, hi]` with `f(t) >= 0` for a non-decreasing, continuous, piecewise-linear slack `f`, or
/// None: secant steps bracket it, then false position (Illinois, with bisection when the bracket shrinks slowly)
/// narrows the bracket to one tick. Piecewise-linear slacks need a few probes where a galloping bisection needs twenty.
fn first_nonneg(lo: i64, hi: i64, mut f: impl FnMut(i64) -> f64) -> Option<i64> {
    let (mut a, mut fa) = (lo, f(lo));
    if fa >= 0.0 {
        return Some(lo);
    }
    let mut step = 512;
    let (b, fb) = loop {
        let probe = (a + step).min(hi);
        let fp = f(probe);
        if fp >= 0.0 {
            break (probe, fp);
        }
        if probe >= hi {
            return None;
        }
        // Extrapolate the secant (it overshoots convex slacks, bracketing the root at once), at least doubling.
        let slope = (fp - fa) / (probe - a) as f64;
        let jump = if slope > 0.0 && fp.is_finite() { (-fp / slope).min(1e15).ceil() as i64 + 1 } else { 0 };
        step = jump.max(step * 2);
        (a, fa) = (probe, fp);
    };
    Some(refine(a, fa, b, fb, f))
}

/// [`first_nonneg`] from a guess `hint` (say, the answer for a similar slack): galloping away from it brackets the
/// answer, so a close guess saves most probes.
fn first_nonneg_near(lo: i64, hi: i64, hint: i64, mut f: impl FnMut(i64) -> f64) -> Option<i64> {
    if hint <= lo || hint >= hi {
        return first_nonneg(lo, hi, f);
    }
    let (mut x, mut fx, mut step) = (hint, f(hint), 64);
    if fx >= 0.0 {
        loop {
            let probe = (x - step).max(lo);
            let fp = f(probe);
            if fp < 0.0 {
                return Some(refine(probe, fp, x, fx, f));
            }
            if probe == lo {
                return Some(lo);
            }
            (x, fx, step) = (probe, fp, step * 2);
        }
    }
    loop {
        let probe = (x + step).min(hi);
        let fp = f(probe);
        if fp >= 0.0 {
            return Some(refine(x, fx, probe, fp, f));
        }
        if probe >= hi {
            return None;
        }
        (x, fx, step) = (probe, fp, step * 2);
    }
}

/// The first tick in `(a, b]` with `f >= 0`, given `f(a) = fa < 0 <= fb = f(b)`: false position (Illinois, with
/// bisection when the bracket shrinks slowly) narrows the bracket to one tick.
fn refine(mut a: i64, mut fa: f64, mut b: i64, mut fb: f64, mut f: impl FnMut(i64) -> f64) -> i64 {
    let mut side = 0i8;
    let mut bisect = false;
    while b - a > 1 {
        let width = b - a;
        let x = if !bisect && fa.is_finite() && fb.is_finite() && fb > fa {
            let r = a as f64 + width as f64 * (-fa / (fb - fa));
            (r.ceil() as i64).clamp(a + 1, b - 1)
        } else {
            a + width / 2
        };
        let fx = f(x);
        if fx >= 0.0 {
            (b, fb) = (x, fx);
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        } else {
            (a, fa) = (x, fx);
            if side == -1 {
                fb *= 0.5;
            }
            side = -1;
        }
        bisect = !bisect && (b - a) * 2 > width;
    }
    b
}

/// Earliest tick machines starting at `starts` (ascending) complete `work` machine-ticks between them, or None
/// without machines.
fn spread_finish(starts: &[i64], work: f64) -> Option<i64> {
    let first = *starts.first()?;
    if work <= 0.0 {
        return Some(first);
    }
    let mut sum = 0.0;
    for (i, &st) in starts.iter().enumerate() {
        sum += st as f64;
        let tau = (work + sum) / (i + 1) as f64;
        if starts.get(i + 1).is_none_or(|&next| tau <= next as f64) {
            return Some(tau.ceil().min(i64::MAX as f64 / 4.0) as i64);
        }
    }
    None
}

/// A machine set to a recipe with runs left.
#[derive(Debug, Clone, Copy)]
struct Ded {
    kind: KindId,
    recipe: RecipeId,
    /// Tick its loaded work ends (not before now).
    free: i64,
    /// Runs per tick.
    rate: f64,
    /// Held dedicated to its recipe until the next replan unlock (does not join the pool early when its runs end).
    pinned: bool,
}

/// Installed machines, classified once per [`h_flow`] call.
struct Installed {
    ded: Vec<Ded>,
    /// Per kind: start ticks of idle machines (no recipe, or one without runs left), after a re-recipe visit.
    idle: Vec<Vec<i64>>,
    /// Per kind: installed machines.
    count: Vec<u16>,
}

impl Installed {
    fn new(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, d: &Demand) -> Self {
        let now = s.tick;
        let nk = g.kinds.len();
        let mut out = Self { ded: Vec::new(), idle: vec![Vec::new(); nk], count: vec![0; nk] };
        for (idx, m) in s.machines.iter().enumerate() {
            out.count[m.kind as usize] += 1;
            match m.recipe {
                Some(r) if d.runs[r as usize] > 0.0 => out.ded.push(Ded {
                    kind: m.kind,
                    recipe: r,
                    free: m.free.max(now),
                    rate: p.machine_utilization / g.machine_ticks(r, m.kind, p),
                    pinned: p.pin_machine == Some(idx),
                }),
                _ => out.idle[m.kind as usize].push(m.free.max(now) + p.recipe_setup),
            }
        }
        out
    }
}

/// When each machine's recipe group (indexed like `ded`, each starting at `starts`) finishes its runs.
fn group_finish(ded: &[Ded], starts: &[i64], runs: &[f64], out: &mut Vec<i64>) {
    out.clear();
    let mut group: Vec<i64> = Vec::new();
    for (j, m) in ded.iter().enumerate() {
        if let Some(first) = ded[..j].iter().position(|e| e.recipe == m.recipe) {
            out.push(out[first]);
            continue;
        }
        group.clear();
        group.extend(ded.iter().zip(starts).filter(|(e, _)| e.recipe == m.recipe).map(|(_, &st)| st));
        group.sort_unstable();
        out.push(spread_finish(&group, runs[m.recipe as usize] / m.rate).unwrap_or(i64::MAX / 4));
    }
}

/// A busy machine of a pack-capable kind, which the next unlock that re-plans its kind releases.
struct Busy {
    kind: KindId,
    free: i64,
    /// Its entry in [`PackMakers::shared`].
    shared: usize,
    /// Its entry in [`PackMakers::ded`], if it makes a lab pack.
    ded: Option<(usize, usize)>,
}

/// A machine-only recipe of a pack-capable kind with runs left and no machine set to it: once it is usable, its runs
/// occupy the first free machine of its kind, which makes no packs meanwhile.
struct Hosted {
    recipe: RecipeId,
    kind: KindId,
    /// Ticks its runs take on one machine.
    ticks: i64,
}

/// A machine of a pack-capable kind free for any pack from `start`, contributing `rate` hand ticks of work per tick
/// (negative entries cancel a stretch a machine-only recipe occupies).
#[derive(Debug, Clone, Copy)]
struct Share {
    start: i64,
    rate: f64,
    kind: KindId,
}

/// Science-pack makers for [`research_done`], built once per [`h_flow`] call.
struct PackMakers {
    /// Per lab pack ([`FlowGraph::packs`]): hand ticks per pack (infinite without a recipe), and whether the hand can
    /// craft it.
    ticks: Vec<f64>,
    hand: Vec<bool>,
    /// Per lab pack: the `(start, stop, packs per tick)` of machines set to it and of packs loaded into machines.
    ded: Vec<Vec<(i64, i64, f64)>>,
    /// Per lab pack: units loaded into machines (counted in stock) that are still to be made.
    loaded: Vec<f64>,
    /// Machines of pack-capable kinds free for any pack. Busy machines join once their recipe's runs and their own
    /// loaded work are done, after a re-recipe visit.
    shared: Vec<Share>,
    busy: Vec<Busy>,
    hosted: Vec<Hosted>,
    /// Per kind: whether it can craft a lab pack.
    kind: Vec<bool>,
    /// [`FlowParams::hand_pack_share`].
    hand_share: f64,
}

impl PackMakers {
    fn new(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, inst: &Installed, runs: &[f64]) -> Self {
        let now = s.tick;
        let np = g.packs.len();
        let pack_recipe = |k: usize| g.recipe_of[g.packs[k] as usize];
        let ticks = (0..np)
            .map(|k| pack_recipe(k).map_or(f64::INFINITY, |r| g.recipes[r as usize].hand_ticks / g.recipes[r as usize].per_run))
            .collect();
        let hand = (0..np).map(|k| pack_recipe(k).is_some_and(|r| g.recipes[r as usize].hand)).collect();
        let kind: Vec<bool> = (0..g.kinds.len())
            .map(|kk| (0..np).any(|k| pack_recipe(k).is_some_and(|r| g.recipes[r as usize].machine == Some(kk as KindId))))
            .collect();
        let h = |kk: KindId| p.machine_utilization * g.kinds[kk as usize].speed / p.machine_slow;
        let mut shared = Vec::new();
        for (kk, idle) in inst.idle.iter().enumerate() {
            if kind[kk] {
                shared.extend(idle.iter().map(|&start| Share { start, rate: h(kk as KindId), kind: kk as KindId }));
            }
        }
        let starts: Vec<i64> = inst.ded.iter().map(|m| m.free).collect();
        let mut finish = Vec::new();
        group_finish(&inst.ded, &starts, runs, &mut finish);
        let mut ded = vec![Vec::new(); np];
        let mut busy = Vec::new();
        for (j, m) in inst.ded.iter().enumerate() {
            if !kind[m.kind as usize] {
                continue;
            }
            let join_at = if m.pinned { now + INFEASIBLE } else { finish[j].max(m.free).saturating_add(p.recipe_setup) };
            shared.push(Share { start: join_at, rate: h(m.kind), kind: m.kind });
            let rec = &g.recipes[m.recipe as usize];
            let slot = g.is_pack(m.recipe).then(|| g.pack_index[rec.product as usize].unwrap() as usize);
            let made = slot.map(|k| {
                ded[k].push((m.free, finish[j], m.rate * rec.per_run));
                (k, ded[k].len() - 1)
            });
            if g.unlocked(s, m.recipe) {
                busy.push(Busy { kind: m.kind, free: m.free, shared: shared.len() - 1, ded: made });
            }
        }
        // Packs loaded into machines come out evenly until the machine's work ends.
        let mut loaded = vec![0.0; np];
        for m in s.machines.iter().filter(|m| m.loaded > 0 && m.free > now) {
            let Some(r) = m.recipe.filter(|&r| g.is_pack(r)) else { continue };
            let k = g.pack_index[g.recipes[r as usize].product as usize].unwrap() as usize;
            loaded[k] += m.loaded as f64;
            ded[k].push((now, m.free, m.loaded as f64 / (m.free - now) as f64));
        }
        let hosted = (0..g.recipes.len())
            .filter_map(|r| {
                let rec = &g.recipes[r];
                let k = rec.machine.filter(|&k| !rec.hand && kind[k as usize] && runs[r] > 0.0)?;
                let own = inst.ded.iter().any(|m| m.recipe as usize == r);
                let ticks = (runs[r] * g.machine_ticks(r as RecipeId, k, p) / p.machine_utilization).ceil() as i64;
                (!own).then_some(Hosted { recipe: r as RecipeId, kind: k, ticks })
            })
            .collect();
        Self { ticks, hand, ded, loaded, shared, busy, hosted, kind, hand_share: p.hand_pack_share }
    }
}

/// How far the cumulative pack `need` is from being made by `tau` (non-negative once it is), in hand ticks: each
/// pack's own machines first, then for every unlock window (the packs unlocking at or after `u`) the shared machines
/// and the hand's pack share from `hand_at` and after `u` (Hall's condition over the nested windows).
fn packs_slack(m: &PackMakers, ded: &[Vec<(i64, i64, f64)>], shared: &[Share], need: &[f64], unlock: &[i64], tau: i64, hand_at: i64) -> f64 {
    let mut work = [0.0f64; MAX_PACKS];
    for k in 0..need.len() {
        if need[k] <= 0.0 {
            continue;
        }
        let u = unlock[k];
        let made: f64 = ded[k].iter().map(|&(st, stop, rate)| (tau.min(stop) - st.max(u)).max(0) as f64 * rate).sum();
        let short = need[k] - made;
        if short > 0.0 {
            if m.ticks[k].is_infinite() {
                return f64::NEG_INFINITY;
            }
            work[k] = short * m.ticks[k];
        }
    }
    let (mut slack, mut acc, mut hand_ok, mut prev) = (f64::INFINITY, 0.0, true, i64::MAX);
    while let Some(u) = (0..need.len()).filter(|&k| need[k] > 0.0 && unlock[k] < prev).map(|k| unlock[k]).max() {
        for k in 0..need.len() {
            if need[k] > 0.0 && unlock[k] == u {
                acc += work[k];
                hand_ok &= m.hand[k];
            }
        }
        let mut cap: f64 = shared.iter().map(|e| (tau - e.start.max(u)).max(0) as f64 * e.rate).sum();
        if hand_ok {
            cap += m.hand_share * (tau - hand_at.max(u)).max(0) as f64;
        }
        slack = slack.min(cap - acc + 1e-6);
        prev = u;
    }
    slack
}

/// [`research_done`]'s answer.
struct Research {
    /// Completion tick per technology.
    done: Vec<i64>,
    /// Per lab pack: start of the last technology that consumes it (now if none is left).
    last_start: Vec<i64>,
    /// Per lab pack: ticks per pack the labs consume it at, on average from the first technology consuming it
    /// starting to the last finishing (0 if none is left).
    pace: Vec<f64>,
}

/// Completion of each technology with `labs` labs from `now` and `extra` more online at `extra_at`, and with the
/// science packs `makers` (plus optional pack-capable machines `opt`, and the hand's pack share from `hand_at`) can
/// make: a technology ends no earlier than its
/// lab time, nor than one unit after the cumulative packs it and the technologies before it consume exist (net of
/// stock, and of loaded packs only as they come out). Packs in stock leave the lab time alone. An unlock that re-plans
/// a machine kind (a locked lab pack or machine-only recipe) releases that kind's busy machines into the shared pool,
/// and a machine-only recipe without its own machine takes the first free shared one off packs while it runs.
#[allow(clippy::too_many_arguments)]
fn research_done(
    g: &FlowGraph<'_>,
    s: &FlowState,
    p: &FlowParams,
    d: &Demand,
    makers: &PackMakers,
    opt: &[Share],
    labs: u16,
    extra: u16,
    extra_at: i64,
    hand_at: i64,
) -> Research {
    let now = s.tick;
    let never = now + INFEASIBLE;
    let np = g.packs.len();
    let mut done = vec![now; g.techs.len()];
    let mut last_start = vec![now; np];
    let (mut first_start, mut last_done, mut gross) = (vec![never; np], vec![now; np], vec![0.0; np]);
    let mut need: Vec<f64> = g.packs.iter().enumerate().map(|(k, &i)| makers.loaded[k] - s.stock[i as usize] as f64).collect();
    let mut unlock: Vec<i64> = g
        .packs
        .iter()
        .map(|&i| match g.recipe_of[i as usize] {
            Some(r) if g.unlocked(s, r) => now,
            _ => never,
        })
        .collect();
    let mut ded = makers.ded.clone();
    let mut shared = makers.shared.clone();
    shared.extend_from_slice(opt);
    // Machines that may host a machine-only recipe (not the entries hosting adds).
    let mut host_free = vec![true; shared.len()];
    let host = |shared: &mut Vec<Share>, host_free: &mut Vec<bool>, job: &Hosted, at: i64| {
        let first = (0..host_free.len()).filter(|&i| host_free[i] && shared[i].kind == job.kind).min_by_key(|&i| shared[i].start);
        if let Some(i) = first {
            host_free[i] = false;
            let e = shared[i];
            let from = e.start.max(at);
            shared.push(Share { start: from, rate: -e.rate, ..e });
            shared.push(Share { start: from.saturating_add(job.ticks).saturating_add(p.recipe_setup), ..e });
        }
    };
    for job in makers.hosted.iter().filter(|j| g.unlocked(s, j.recipe)) {
        host(&mut shared, &mut host_free, job, now);
    }
    let mut replanned = vec![false; g.kinds.len()];
    // A lower bound on the next pack-bound technology's pack tick (cumulative needs only grow).
    let mut lo = now;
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
        let lab_end = if labs == 0 && extra == 0 {
            never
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
        for &(pack, n) in &tech.packs {
            if let Some(k) = g.pack_index[pack as usize] {
                let k = k as usize;
                let units = (left * n as f64).ceil();
                need[k] += units;
                gross[k] += units;
                last_start[k] = start;
                first_start[k] = first_start[k].min(start);
            }
        }
        let mut end = lab_end;
        if lab_end < never && need.iter().any(|&n| n > 0.0) {
            // The last unit starts once its packs exist (a pipelined tail, not the technology's whole lab time).
            let tail = (tech.unit_ticks.ceil() as i64).min(lab_end - start);
            let slack = |tau: i64| packs_slack(makers, &ded, &shared, &need, &unlock, tau, hand_at);
            let probe = lab_end - tail;
            if slack(probe) < 0.0 {
                let tau = first_nonneg(lo.max(probe + 1), never, slack).unwrap_or(never);
                lo = tau;
                end = tau + tail;
            }
        }
        done[t] = end.min(never);
        cur = done[t];
        for &(pack, _) in &tech.packs {
            if let Some(k) = g.pack_index[pack as usize] {
                last_done[k as usize] = done[t];
            }
        }
        for &r in &tech.unlocks {
            let rec = &g.recipes[r as usize];
            if g.is_pack(r) {
                unlock[g.pack_index[rec.product as usize].unwrap() as usize] = done[t] + p.gate_margin;
            }
            if let Some(k) = rec.machine
                && makers.kind[k as usize]
                && !replanned[k as usize]
                && d.runs[r as usize] > 0.0
                && g.replan.contains(&r)
            {
                replanned[k as usize] = true;
                let at = done[t] + p.gate_margin;
                for b in makers.busy.iter().filter(|b| b.kind == k) {
                    let stop = b.free.max(at);
                    shared[b.shared].start = shared[b.shared].start.min(stop + p.recipe_setup);
                    if let Some((pk, i)) = b.ded {
                        ded[pk][i].1 = ded[pk][i].1.min(stop);
                    }
                }
            }
        }
        for job in makers.hosted.iter().filter(|j| g.recipes[j.recipe as usize].unlock == Some(t as TechId)) {
            host(&mut shared, &mut host_free, job, done[t] + p.gate_margin);
        }
    }
    let pace = (0..np).map(|k| if gross[k] > 0.0 { (last_done[k] - first_start[k]) as f64 / gross[k] } else { 0.0 }).collect();
    Research { done, last_start, pace }
}

/// Predicted completion tick of each technology (in [`FlowGraph::techs`] order) on `s`'s labs and pack makers, with
/// nothing added.
pub fn tech_done(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams) -> Vec<i64> {
    let d = expand(g, s);
    let inst = Installed::new(g, s, p, &d);
    let makers = PackMakers::new(g, s, p, &inst, &d.runs);
    research_done(g, s, p, &d, &makers, &[], s.labs, 0, 0, s.hand_free.max(s.tick)).done
}

struct CraftCtx<'a> {
    /// `(recipe, start, stop, runs/tick)` of machines set to a recipe with work left.
    ded: &'a [(RecipeId, i64, i64, f64)],
    /// Per kind: ascending start ticks of machines free for any recipe (idle, released and optional).
    pool: &'a [Vec<i64>],
    /// Per kind without any machine but with a free slot: when one built at once starts (machine-only work only).
    virt: &'a [Option<i64>],
    hand_free: i64,
    extra_hand: f64,
    runs: &'a [f64],
}

/// How far the remaining crafts are from fitting by tick `t` (non-negative once they do), in machine ticks for
/// machine-only work and hand ticks for the rest. Machine capacity goes to machine-only work, then science packs (the
/// hand only gives them [`FlowParams::hand_pack_share`] of its time), then other dual-eligible work.
fn craft_slack(g: &FlowGraph<'_>, p: &FlowParams, c: &CraftCtx<'_>, t: i64, residual: &mut [f64]) -> f64 {
    residual.copy_from_slice(c.runs);
    for &(r, start, stop, rate) in c.ded {
        residual[r as usize] -= (t.min(stop) - start).max(0) as f64 * rate;
    }
    let nk = g.kinds.len();
    let mut dual = [0.0f64; 4];
    let mut pack = [0.0f64; 4];
    let mut only = [0.0f64; 4];
    let mut hand = c.extra_hand;
    let mut hand_packs = 0.0;
    for (r, &left) in residual.iter().enumerate() {
        if left <= 0.0 {
            continue;
        }
        let rec = &g.recipes[r];
        let is_pack = g.pack_recipe[r];
        match (rec.hand, rec.machine) {
            (true, Some(k)) if (k as usize) < 4 && is_pack => pack[k as usize] += left * rec.hand_ticks,
            (true, Some(k)) if (k as usize) < 4 => dual[k as usize] += left * rec.hand_ticks,
            (true, _) if is_pack => hand_packs += left * rec.hand_ticks,
            (true, _) => hand += left * rec.hand_ticks,
            (false, Some(k)) if (k as usize) < 4 => only[k as usize] += left * g.machine_ticks(r as RecipeId, k, p),
            _ => {}
        }
    }
    let mut slack = f64::INFINITY;
    for k in 0..nk.min(4) {
        let cap = c.pool[k].iter().take_while(|&&st| st < t).map(|&st| (t - st) as f64).sum::<f64>() * p.machine_utilization;
        let virt = c.virt[k].map_or(0.0, |v| (t - v).max(0) as f64 * p.machine_utilization);
        slack = slack.min(cap + virt - only[k]);
        let spare = (cap - (only[k] - virt).max(0.0)).max(0.0) * g.kinds[k].speed / p.machine_slow;
        hand_packs += (pack[k] - spare).max(0.0);
        hand += (dual[k] - (spare - pack[k]).max(0.0)).max(0.0);
    }
    if hand_packs > 0.0 {
        hand += hand_packs / p.hand_pack_share;
    }
    slack.min((t - c.hand_free).max(0) as f64 - hand) + 1e-6
}

/// Earliest tick `need` more plates of `sup` exist, counting sources it may still build into `free_slots`, and how
/// many of those come online before then.
fn supply_done(p: &FlowParams, sup: &FlowSupply, need: i64, now: i64, hint: i64) -> (i64, i64) {
    let need = need - sup.stored;
    if need <= 0 {
        return (now, 0);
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
    // `made` is a non-decreasing staircase close to piecewise-linear, so secant steps find its first tick quickly.
    let done = first_nonneg_near(now, now + INFEASIBLE, hint, |t| (made(t) - need) as f64).unwrap_or(now + INFEASIBLE);
    (done, (1..=sup.free_slots as i64).filter(|j| now + j * p.smelter_setup < done).count() as i64)
}

/// Remaining-ticks estimate of `state` reaching its goal: the bottleneck of research, crafting, supply and the
/// unlock-gated critical path, minimised over the machines and labs the estimate may build on its own.
///
/// Machines set to a recipe with runs left are dedicated to it. Each joins the pool free for any recipe (after a
/// re-recipe visit) once its recipe's machines finish its runs and its own loaded work is done (a science-pack
/// machine no sooner than the labs could consume its runs, at most until the last technology consuming its pack
/// starts), or at the next unlock still ahead that re-plans its kind, whichever is first. That release assumes the
/// planner re-recipes at the unlock, so the estimate steps up once the unlock passes: compare estimates from the same
/// side of an unlock. Machine-only recipes run on their own machines, or else on the first free machine of their kind
/// (a batch loads into one machine), which makes no science packs meanwhile; a kind with no machine yet but a free
/// slot counts one built at once. Like the machines it builds on its own, the smelters the estimate builds into free
/// supply slots cost their crafts.
pub fn h_flow(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams) -> FlowEstimate {
    let now = s.tick;
    let never = now + INFEASIBLE;
    let d = expand(g, s);
    let nk = g.kinds.len();
    let inst = Installed::new(g, s, p, &d);
    let makers = PackMakers::new(g, s, p, &inst, &d.runs);

    let hand_start = s.hand_free.max(now);
    let lab_cost = g.lab.and_then(|l| g.build_cost(l)).map_or(0, |c| c.hand_ticks);
    let max_k: Vec<u16> = (0..nk).map(|k| s.free_slots[k].min(p.max_optional)).collect();
    let max_l = s.lab_slots.min(p.max_optional);
    let speed_h = |k: usize| p.machine_utilization * g.kinds[k].speed / p.machine_slow;

    // Research per (optional pack-capable machine starts, added labs, their online tick, the hand's first pack tick):
    // evals that change none of them reuse it.
    let mut research_cache: Vec<(Vec<i64>, u16, i64, i64, Research)> = Vec::new();
    let mut scratch = vec![0.0; g.recipes.len()];
    let mut finish = Vec::new();
    // Each eval's searches start from the previous eval's answers (the descent's evals differ little).
    let mut craft_hint = now;
    let mut supply_hint = vec![now; s.supply.len()];
    let mut eval = |opt: &[u16], labs: u16| -> FlowEstimate {
        let mut extra_hand = 0.0;
        let mut raw_extra: Vec<(ItemId, i64)> = Vec::new();
        let mut pool = inst.idle.clone();
        let mut hand_cursor = hand_start;
        let mut placed = now;
        let mut key: Vec<i64> = Vec::new();
        for (k, &n) in opt.iter().enumerate() {
            let Some(cost) = g.kinds[k].item.and_then(|i| g.build_cost(i)) else { continue };
            // The character sites optional machines one after another, each once its crafts are done.
            for _ in 0..n {
                hand_cursor += cost.hand_ticks;
                placed = placed.max(hand_cursor) + p.build_setup;
                pool[k].push(placed);
                if makers.kind[k] {
                    key.push(placed);
                }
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
        let lab_at = if labs > 0 { placed.max(hand_cursor + lab_cost * labs as i64) + p.build_setup } else { 0 };
        // A kind with no machine but a free slot gets one, sited (and paid for) after the optional machines.
        let virt: Vec<Option<i64>> = (0..nk)
            .map(|k| {
                let none = inst.count[k] == 0 && opt[k] == 0 && s.free_slots[k] > 0;
                let cost = g.kinds[k].item.and_then(|i| g.build_cost(i)).filter(|_| none)?;
                hand_cursor += cost.hand_ticks;
                placed = placed.max(hand_cursor) + p.build_setup;
                extra_hand += cost.hand_ticks as f64;
                raw_extra.extend_from_slice(&cost.raw);
                Some(placed)
            })
            .collect();

        // Sources the estimate builds into free supply slots are paid for (in hand time and raw materials) like its own
        // machines, crediting any surplus raw stock left over from demand expansion.
        let mut built_sources = 0i64;
        let mut supply: Vec<i64> = s
            .supply
            .iter()
            .zip(&mut supply_hint)
            .map(|(sup, hint)| {
                let extra: i64 = raw_extra.iter().filter(|e| e.0 == sup.item).map(|e| e.1).sum();
                let need = (d.raw[sup.item as usize] + extra - d.surplus[sup.item as usize]).max(0);
                let (done, built) = supply_done(p, sup, need, now, *hint);
                *hint = done;
                built_sources += built;
                done - now
            })
            .collect();
        if built_sources > 0 && !g.source_raw.is_empty() {
            let mut total_built = 0i64;
            supply = s
                .supply
                .iter()
                .zip(&mut supply_hint)
                .map(|(sup, hint)| {
                    let src_raw: i64 = g.source_raw.iter().filter(|e| e.0 == sup.item).map(|e| e.1 * built_sources).sum();
                    let extra: i64 = raw_extra.iter().filter(|e| e.0 == sup.item).map(|e| e.1).sum();
                    let need = (d.raw[sup.item as usize] + extra + src_raw - d.surplus[sup.item as usize]).max(0);
                    let (done, built) = supply_done(p, sup, need, now, *hint);
                    *hint = done;
                    total_built += built;
                    done - now
                })
                .collect();
            built_sources = total_built;
        }
        extra_hand += (built_sources * g.source_ticks) as f64;

        // The hand turns to science packs only after the estimate's own builds, as after real ones.
        let hand_at = hand_start + extra_hand.round() as i64;
        let cached = research_cache.iter().position(|e| e.0 == key && e.1 == labs && e.2 == lab_at && e.3 == hand_at);
        let ri = cached.unwrap_or_else(|| {
            let shared: Vec<Share> = (0..nk)
                .filter(|&k| makers.kind[k])
                .flat_map(|k| pool[k][inst.idle[k].len()..].iter().map(move |&start| Share { start, rate: speed_h(k), kind: k as KindId }))
                .collect();
            let r = research_done(g, s, p, &d, &makers, &shared, s.labs, labs, lab_at, hand_at);
            research_cache.push((key, labs, lab_at, hand_at, r));
            research_cache.len() - 1
        });
        let research_out = &research_cache[ri].4;
        let done = &research_out.done;
        let research = done.iter().copied().max().unwrap_or(now);
        let ready: Vec<i64> = g
            .recipes
            .iter()
            .map(|rec| rec.unlock.map_or(now, |t| if s.tech_units[t as usize] > 0.0 { done[t as usize] + p.gate_margin } else { now }))
            .collect();

        // Dedicated machines start once their recipe is usable, and stop (joining the pool after a re-recipe visit)
        // when their recipe's runs are done, never before their own loaded work ends, or at the next unlock that
        // re-plans their kind. A science-pack machine also stays until the labs could have consumed its runs at their
        // pace (from its recipe's first start, so the hold fades with the runs), at most until the last technology
        // consuming its pack starts.
        let starts: Vec<i64> = inst.ded.iter().map(|m| m.free.max(ready[m.recipe as usize])).collect();
        group_finish(&inst.ded, &starts, &d.runs, &mut finish);
        let mut ded = Vec::with_capacity(inst.ded.len());
        for (j, m) in inst.ded.iter().enumerate() {
            let r = m.recipe as usize;
            let mut stop = finish[j];
            let mut join = if m.pinned { never } else { stop.max(starts[j]) };
            if !m.pinned && g.pack_recipe[r] {
                let k = g.pack_index[g.recipes[r].product as usize].unwrap() as usize;
                let first = inst.ded.iter().zip(&starts).filter(|(e, _)| e.recipe == m.recipe).map(|(_, &st)| st).min().unwrap_or(starts[j]);
                let paced = first.saturating_add((d.runs[r] * g.recipes[r].per_run * research_out.pace[k]).ceil() as i64);
                join = join.max(paced.min(research_out.last_start[k]));
            }
            join = join.saturating_add(p.recipe_setup);
            let replan = g
                .replan
                .iter()
                .filter(|&&e| g.recipes[e as usize].machine == Some(m.kind) && d.runs[e as usize] > 0.0 && ready[e as usize] > ready[r])
                .map(|&e| ready[e as usize])
                .min();
            if let Some(e) = replan {
                let at = m.free.max(e);
                stop = stop.min(at);
                join = join.min(at + p.recipe_setup);
            }
            ded.push((m.recipe, starts[j], stop, m.rate));
            pool[m.kind as usize].push(join);
        }
        for starts in &mut pool {
            starts.sort_unstable();
        }
        let ctx = CraftCtx { ded: &ded, pool: &pool, virt: &virt, hand_free: hand_start, extra_hand, runs: &d.runs };
        let crafting = first_nonneg_near(now, never, craft_hint, |t| craft_slack(g, p, &ctx, t, &mut scratch)).unwrap_or(never);
        craft_hint = crafting;

        // Machine-only recipes: on their own machines, else on all free machines of a purely machine-only kind (e.g.
        // stone furnaces smelting steel) or on the first free machine of a mixed kind (e.g. assemblers), once usable.
        let only_kind: Vec<bool> = (0..nk).map(|k| g.recipes.iter().all(|rec| rec.machine != Some(k as KindId) || !rec.hand)).collect();
        let mut machine_only = vec![now; nk];
        let mut only_done: Vec<(RecipeId, i64)> = Vec::new();
        let mut st: Vec<i64> = Vec::new();
        for (r, rec) in g.recipes.iter().enumerate() {
            let Some(k) = rec.machine.filter(|_| !rec.hand && d.runs[r] > 0.0) else { continue };
            st.clear();
            st.extend(ded.iter().filter(|e| e.0 as usize == r).map(|e| e.1));
            if st.is_empty() {
                if only_kind[k as usize] && !pool[k as usize].is_empty() {
                    st.extend(pool[k as usize].iter().map(|&t| t.max(ready[r])));
                } else {
                    st.extend(pool[k as usize].first().copied().into_iter().chain(virt[k as usize]).min().map(|first| first.max(ready[r])));
                }
            }
            st.sort_unstable();
            let work = d.runs[r] * g.machine_ticks(r as RecipeId, k, p) / p.machine_utilization;
            let f = spread_finish(&st, work).unwrap_or(never).min(never);
            machine_only[k as usize] = machine_only[k as usize].max(f);
            only_done.push((r as RecipeId, f));
        }
        let machine_only: Vec<i64> = machine_only.into_iter().map(|f| f - now).collect();

        // Critical path: a recipe finishes no earlier than its unlock plus its runs (dual recipes at the full hand
        // and machine rate, machine-only ones as above), nor before its last ingredient plus one run.
        let mut item_done = vec![now; g.items.len()];
        for &i in g.order.iter().rev() {
            let Some(r) = g.recipe_of[i as usize] else { continue };
            let n = d.runs[r as usize];
            if n <= 0.0 {
                continue;
            }
            let rec = &g.recipes[r as usize];
            let (mut f, one) = if rec.hand {
                let mut rate = 1.0 / rec.hand_ticks.max(1.0);
                let mut one = rec.hand_ticks;
                if let Some(k) = rec.machine {
                    let machines = inst.count[k as usize] + opt[k as usize];
                    let mt = g.machine_ticks(r, k, p);
                    rate += machines as f64 * p.machine_utilization / mt;
                    if machines > 0 {
                        one = one.min(mt);
                    }
                }
                (ready[r as usize] + (n / rate).ceil() as i64, one)
            } else {
                let f = only_done.iter().find(|e| e.0 == r).map_or(never, |e| e.1);
                (f, rec.machine.map_or(f64::INFINITY, |k| g.machine_ticks(r, k, p)))
            };
            if f >= never {
                item_done[i as usize] = never;
                continue;
            }
            for &(ing, _) in &rec.ingredients {
                f = f.max(item_done[ing as usize] + one.ceil() as i64);
            }
            item_done[i as usize] = f.min(never);
        }
        let critical = (0..g.items.len()).filter(|&i| s.demand[i] > 0).map(|i| item_done[i]).max().unwrap_or(now);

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

    // Coordinate descent over optional machines per kind and labs (repeating while a later axis unblocks an earlier one).
    let mut opt = vec![0u16; nk];
    let mut labs = 0u16;
    let mut best = eval(&opt, labs);
    loop {
        let prev_total = best.total;
        let prev_opt = opt.clone();
        let prev_labs = labs;
        for k in 0..nk {
            let start = opt[k] + 1;
            let has_virt = inst.count[k] == 0 && opt[k] == 0 && s.free_slots[k] > 0;
            for n in start..=max_k[k] {
                opt[k] = n;
                let e = eval(&opt, labs);
                if e.total < best.total {
                    best = e;
                } else if has_virt && n == 1 && max_k[k] > 1 {
                    // opt[k]=0 already includes one virtual machine, so probe n=2 past that plateau.
                    continue;
                } else {
                    opt[k] = best.optional_machines[k];
                    break;
                }
            }
            if opt[k] != best.optional_machines[k] {
                opt[k] = best.optional_machines[k];
            }
        }
        for l in (labs + 1)..=max_l {
            let e = eval(&opt, l);
            if e.total < best.total {
                best = e;
                labs = l;
            } else {
                break;
            }
        }
        if best.total >= prev_total || (labs == prev_labs && opt.get(1..) == prev_opt.get(1..)) {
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

/// The unlocked recipe with runs left for a new (or re-recipable) machine of `kind` that lowers [`h_flow`] the most
/// (ties: the lower crafting term, then recipe id), with the resulting estimate's total. `machine` re-recipes that
/// installed machine; None builds a new one.
pub fn best_recipe(g: &FlowGraph<'_>, s: &FlowState, p: &FlowParams, kind: KindId, machine: Option<usize>) -> Option<(RecipeId, i64)> {
    let runs = expand(g, s).runs;
    g.machine_recipes(kind)
        .filter(|&r| runs[r as usize] > 0.0)
        .filter_map(|r| {
            let inv = match machine {
                Some(m) => Investment::SetRecipe { machine: m, recipe: r },
                None => Investment::Machine { kind, recipe: Some(r) },
            };
            h_flow_after(g, s, p, inv).map(|e| (e.total, e.crafting, r))
        })
        .min()
        .map(|(total, _, r)| (r, total))
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
