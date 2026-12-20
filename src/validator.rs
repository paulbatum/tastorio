//! Offline plan validation producing `Diagnostic`s, plus box geometry helpers.
//!
//! Fast pre-flight checks for a plan covering names, reach, placement, seed-map
//! obstacles, recipe unlocks, and an approximate inventory.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use rustc_hash::FxHashMap;
use serde_json::Value;

use crate::types::{Box2D, Diagnostic, EntityProto, Plan, Point, Prototypes, SeedMap, Severity, Step, StepKind, TechProto};

/// Freeplay `created_items` minus the crash-site ship and debris items the scenario moves into the wrecks
/// (base/script/freeplay/freeplay.lua).
pub const FREEPLAY_INVENTORY: [(&str, f64); 5] =
    [("wood", 1.0), ("pistol", 1.0), ("firearm-magazine", 2.0), ("burner-mining-drill", 1.0), ("stone-furnace", 1.0)];
/// The seed map has no cliff orientation, so cliffs block the 2x2 core every orientation covers.
pub const CLIFF_BOX: Box2D = Box2D::new(-1.0, -1.0, 1.0, 1.0);
/// Maximum depth of automatic intermediate crafting when a craft is short of ingredients.
const CRAFT_DEPTH: usize = 8;

const CRAFTERS: [&str; 3] = ["assembling-machine", "furnace", "rocket-silo"];
const CHESTS: [&str; 5] = ["container", "logistic-container", "linked-container", "infinity-container", "temporary-container"];
/// Rail entity types. Rolling stock sits on them (separate collision layers).
const RAILS: [&str; 6] =
    ["straight-rail", "half-diagonal-rail", "curved-rail-a", "curved-rail-b", "legacy-straight-rail", "legacy-curved-rail"];
const ROLLING_STOCK: [&str; 4] = ["locomotive", "cargo-wagon", "fluid-wagon", "artillery-wagon"];

// ---------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------

/// Clockwise quarter turns from north for a direction name; `None`, diagonals, and unknown names are 0.
pub fn quarter_turns(direction: Option<&str>) -> u8 {
    match direction.unwrap_or("north") {
        "east" => 1,
        "south" => 2,
        "west" => 3,
        _ => 0,
    }
}

/// Clockwise quarter turns from north for an orthogonal direction name (`None` is north); `None` for diagonals and
/// unknown names.
fn orthogonal_turns(direction: Option<&str>) -> Option<u8> {
    match direction.unwrap_or("north") {
        "north" => Some(0),
        "east" => Some(1),
        "south" => Some(2),
        "west" => Some(3),
        _ => None,
    }
}

/// `box` rotated clockwise (y points south) by `turns` quarter turns about the origin.
pub fn rotate_turns(bx: Box2D, turns: u8) -> Box2D {
    let mut corners = [bx.left_top, bx.right_bottom];
    for _ in 0..turns % 4 {
        for c in &mut corners {
            *c = Point::new(-c.y, c.x);
        }
    }
    Box2D::new(
        corners[0].x.min(corners[1].x),
        corners[0].y.min(corners[1].y),
        corners[0].x.max(corners[1].x),
        corners[0].y.max(corners[1].y),
    )
}

/// `box` rotated to face `direction` (a step direction name; `None` is north).
pub fn rotate(bx: Box2D, direction: Option<&str>) -> Box2D {
    rotate_turns(bx, quarter_turns(direction))
}

/// `box` translated to `position`.
pub fn at(bx: Box2D, position: Point) -> Box2D {
    Box2D::new(
        bx.left_top.x + position.x,
        bx.left_top.y + position.y,
        bx.right_bottom.x + position.x,
        bx.right_bottom.y + position.y,
    )
}

/// Strict interior overlap: boxes that only touch do not overlap.
pub fn overlaps(a: Box2D, b: Box2D) -> bool {
    a.left_top.x < b.right_bottom.x
        && b.left_top.x < a.right_bottom.x
        && a.left_top.y < b.right_bottom.y
        && b.left_top.y < a.right_bottom.y
}

/// Inclusive containment of `point` in `box`.
pub fn contains(bx: Box2D, point: Point) -> bool {
    bx.left_top.x <= point.x && point.x <= bx.right_bottom.x && bx.left_top.y <= point.y && point.y <= bx.right_bottom.y
}

/// Euclidean distance from `point` to the nearest point of `box` (0 inside).
pub fn distance(point: Point, bx: Box2D) -> f64 {
    let dx = (bx.left_top.x - point.x).max(0.0).max(point.x - bx.right_bottom.x);
    let dy = (bx.left_top.y - point.y).max(0.0).max(point.y - bx.right_bottom.y);
    dx.hypot(dy)
}

/// Approximate minimum distance from the segment `start`-`end` to `box`, sampled every quarter tile.
pub fn segment_distance(start: Point, end: Point, bx: Box2D) -> f64 {
    let samples = ((start.dist(end) / 0.25).ceil() as usize).max(1);
    (0..=samples)
        .map(|i| {
            let t = i as f64 / samples as f64;
            distance(Point::new(start.x + (end.x - start.x) * t, start.y + (end.y - start.y) * t), bx)
        })
        .fold(f64::INFINITY, f64::min)
}

fn tile_box(x: i32, y: i32) -> Box2D {
    Box2D::new(x as f64, y as f64, x as f64 + 1.0, y as f64 + 1.0)
}

// ---------------------------------------------------------------------------------------------------------------
// Formatting helpers for diagnostic messages
// ---------------------------------------------------------------------------------------------------------------

fn kind_name(kind: StepKind) -> String {
    match serde_json::to_value(kind) {
        Ok(Value::String(s)) => s,
        _ => format!("{kind:?}"),
    }
}

/// A float with `.0` on integral values below 1e16, and `inf`/`-inf`/`nan` (Python `repr(float)` style).
fn py_float(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v.is_nan() {
        return "nan".into();
    }
    if v.fract() == 0.0 && v.abs() < 1e16 { format!("{v:.1}") } else { format!("{v}") }
}

/// `%g`-style: 6 significant digits, trailing zeros stripped, scientific outside 1e-4..1e6.
fn py_g(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v.is_nan() {
        return "nan".into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{v:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent value");
    let strip = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
    };
    if (-4..6).contains(&exp) {
        let decimals = (5 - exp).max(0) as usize;
        strip(&format!("{v:.decimals$}"))
    } else {
        format!("{}e{}{:02}", strip(mantissa), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn py_point(p: Point) -> String {
    format!("({}, {})", py_float(p.x), py_float(p.y))
}

/// A JSON value in Python literal style (`None`, `True`, single-quoted strings and keys), for messages.
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => n.as_f64().map(py_float).unwrap_or_else(|| n.to_string()),
        },
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter().map(|(k, v)| format!("'{k}': {}", py_repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Prototype lookups (local so this module stands alone)
// ---------------------------------------------------------------------------------------------------------------

fn placed_entity<'a>(p: &'a Prototypes, item: &str) -> Option<&'a EntityProto> {
    p.items.get(item)?.place_result.as_deref().and_then(|name| p.entities.get(name))
}

fn handcraftable(p: &Prototypes, recipe: &str) -> bool {
    p.recipes
        .get(recipe)
        .is_some_and(|r| r.categories.iter().any(|c| p.character.crafting_categories.contains(c)))
}

/// Whether `entity` has an inventory for the logical `role` (`prototypes.inventory_slot_for` is not None).
fn has_inventory(entity: &EntityProto, role: &str) -> bool {
    let kind = entity.kind.as_str();
    let crafter = CRAFTERS.contains(&kind);
    let chest = CHESTS.contains(&kind);
    let vehicle = matches!(kind, "car" | "spider-vehicle" | "cargo-wagon");
    match role {
        "fuel" | "burnt_result" => !entity.fuel_categories.is_empty(),
        "input" => crafter || chest || vehicle || matches!(kind, "lab" | "ammo-turret" | "artillery-turret"),
        "output" => crafter || chest || vehicle,
        "chest" => chest || vehicle,
        "wreck" => chest,
        "modules" => crafter || matches!(kind, "lab" | "mining-drill" | "beacon"),
        "ammo" => matches!(kind, "ammo-turret" | "car" | "spider-vehicle" | "artillery-turret" | "artillery-wagon"),
        _ => false,
    }
}

/// Whether two entity types may share tiles: rolling stock on rails.
fn may_overlap(a: &str, b: &str) -> bool {
    (RAILS.contains(&a) && ROLLING_STOCK.contains(&b)) || (ROLLING_STOCK.contains(&a) && RAILS.contains(&b))
}

/// Burner fuel slots (`energy_source` or `burner` `fuel_inventory_size`).
fn fuel_slots(p: &Prototypes, entity: &EntityProto) -> Option<i64> {
    let raw = p.raw_entity(&entity.name)?;
    ["energy_source", "burner"]
        .iter()
        .find_map(|key| raw.get(*key).and_then(|source| source.get("fuel_inventory_size")).and_then(Value::as_i64))
}

/// The most of `item` one `put` can place in `entity`'s `role` inventory, when known: one stack per crafter or lab
/// input (the game allows a few more, which plans never rely on), a stack per fuel slot, and a stack per chest slot.
fn put_cap(p: &Prototypes, entity: &EntityProto, role: &str, item: &str) -> Option<i64> {
    let stack = p.items.get(item)?.stack_size;
    let kind = entity.kind.as_str();
    match role {
        "fuel" => fuel_slots(p, entity).map(|slots| slots * stack),
        "input" if matches!(kind, "assembling-machine" | "furnace" | "lab") => Some(stack),
        "input" | "chest" if CHESTS.contains(&kind) => entity.inventory_size.map(|slots| slots * stack),
        _ => None,
    }
}

fn places_tile(p: &Prototypes, item: &str) -> bool {
    p.items.get(item).is_some_and(|proto| {
        p.raw
            .get(&proto.kind)
            .and_then(|group| group.get(item))
            .and_then(|entry| entry.get("place_as_tile"))
            .is_some_and(|v| !v.is_null() && v != &Value::Bool(false))
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Validation run
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Placed<'a> {
    name: String,
    position: Point,
    collision: Box2D,
    selection: Box2D,
    entity: Option<&'a EntityProto>,
    /// Quarter turns of an orthogonal placement (`None` for diagonals).
    turns: Option<u8>,
    /// The recipe a `recipe` step set (assembling machines).
    recipe: Option<String>,
}

fn place<'a>(entity: &'a EntityProto, position: Point, direction: Option<&str>) -> Placed<'a> {
    Placed {
        name: entity.name.clone(),
        position,
        collision: at(rotate(entity.collision_box, direction), position),
        selection: at(rotate(entity.selection_box, direction), position),
        entity: Some(entity),
        turns: orthogonal_turns(direction),
        recipe: None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Placed,
    Obstacles,
}

struct Run<'a> {
    p: &'a Prototypes,
    diagnostics: Vec<Diagnostic>,
    position: Point,
    walk: Option<(Point, Point)>,
    placed: Vec<Placed<'a>>,
    obstacles: Vec<Placed<'a>>,
    water: HashSet<(i32, i32)>,
    resources: FxHashMap<(i32, i32), String>,
    enabled: HashSet<String>,
    researched: HashSet<String>,
    triggers: Vec<&'a TechProto>,
    trigger_unlocks: FxHashMap<String, String>,
    /// Crafted or taken items, for craft-item triggers.
    produced: FxHashMap<String, f64>,
    /// Resources mined by hand or covered by a built drill, for mine-entity triggers.
    mined: BTreeSet<String>,
    inventory: FxHashMap<String, f64>,
    /// Items with some source so far.
    seen: HashSet<String>,
    /// Items gained in unknown quantity.
    unbounded: HashSet<String>,
    /// An earlier step yielded unknown items.
    uncertain: bool,
}

impl<'a> Run<'a> {
    fn new(p: &'a Prototypes, seed_map: Option<&SeedMap>, start_inventory: &BTreeMap<String, f64>) -> Self {
        let mut techs: Vec<&TechProto> = p.technologies.values().filter(|t| t.research_trigger.is_some()).collect();
        techs.sort_by(|a, b| a.name.cmp(&b.name));
        let trigger_unlocks =
            techs.iter().flat_map(|t| t.unlocks_recipes.iter().map(|r| (r.clone(), t.name.clone()))).collect();
        let mut run = Run {
            p,
            diagnostics: Vec::new(),
            position: seed_map.map_or(Point::default(), |m| m.spawn),
            walk: None,
            placed: Vec::new(),
            obstacles: Vec::new(),
            water: HashSet::new(),
            resources: FxHashMap::default(),
            enabled: p.recipes.values().filter(|r| r.enabled).map(|r| r.name.clone()).collect(),
            researched: HashSet::new(),
            triggers: techs,
            trigger_unlocks,
            produced: FxHashMap::default(),
            mined: BTreeSet::new(),
            inventory: start_inventory.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            seen: start_inventory.keys().cloned().collect(),
            unbounded: HashSet::new(),
            uncertain: false,
        };
        if let Some(map) = seed_map {
            for row in map.trees.iter().chain(&map.rocks) {
                if let Some(entity) = p.entities.get(&row.name) {
                    run.obstacles.push(place(entity, Point::new(row.x, row.y), None));
                }
            }
            for row in &map.cliffs {
                let position = Point::new(row.x, row.y);
                let bx = at(CLIFF_BOX, position);
                run.obstacles.push(Placed {
                    name: row.name.clone(),
                    position,
                    collision: bx,
                    selection: bx,
                    entity: p.entities.get(&row.name),
                    turns: None,
                    recipe: None,
                });
            }
            for row in &map.crash_site {
                if let Some(entity) = p.entities.get(&row.name) {
                    run.placed.push(place(entity, Point::new(row.x, row.y), None));
                }
            }
            for row in &map.crash_site_debris {
                if let Some(entity) = p.entities.get(&row.name) {
                    run.placed.push(place(entity, Point::new(row.x, row.y), None));
                }
            }
            run.water = map.water_tiles.iter().map(|t| (t.x, t.y)).collect();
            run.resources =
                map.resources.iter().map(|r| ((r.x.floor() as i32, r.y.floor() as i32), r.name.clone())).collect();
        }
        run
    }

    fn report(&mut self, i: usize, severity: Severity, code: &str, message: String) {
        self.diagnostics.push(Diagnostic { step_index: i, severity, code: code.to_string(), message });
    }

    fn have(&self, item: &str) -> f64 {
        self.inventory.get(item).copied().unwrap_or(0.0)
    }

    /// The entity a step at `position` acts on: a placed entity at exactly that position (the exporter's rule),
    /// else the first placed entity, then obstacle, whose selection box contains it.
    fn target(&self, position: Point) -> Option<(Group, usize)> {
        if let Some(k) = self
            .placed
            .iter()
            .position(|pl| pl.position == position)
            .or_else(|| self.placed.iter().position(|pl| contains(pl.selection, position)))
        {
            return Some((Group::Placed, k));
        }
        self.obstacles.iter().position(|pl| contains(pl.selection, position)).map(|k| (Group::Obstacles, k))
    }

    fn reach(&mut self, i: usize, step: &Step, bx: Box2D, limit: f64, what: &str, severity: Severity) {
        let d = distance(self.position, bx);
        if step.walk_towards || d <= limit {
            return;
        }
        if let Some((start, end)) = self.walk
            && segment_distance(start, end, bx) <= limit
        {
            return;
        }
        let message = format!(
            "{} {what} is {d:.2} tiles from the character at ({}, {}); reach is {}",
            kind_name(step.kind),
            py_g(self.position.x),
            py_g(self.position.y),
            py_g(limit)
        );
        self.report(i, severity, "out-of-reach", message);
    }

    fn gain(&mut self, item: &str, count: Option<f64>) {
        self.seen.insert(item.to_string());
        match count {
            None => {
                self.unbounded.insert(item.to_string());
            }
            Some(c) => *self.inventory.entry(item.to_string()).or_default() += c,
        }
    }

    fn add_produced(&mut self, item: &str, count: f64) {
        *self.produced.entry(item.to_string()).or_default() += count;
    }

    fn use_item(&mut self, i: usize, item: &str, count: f64, craft_missing: bool, depth: usize) {
        let have = self.have(item);
        self.inventory.insert(item.to_string(), (have - count).max(0.0));
        if self.unbounded.contains(item) || have >= count {
            return;
        }
        let short = count - have;
        let recipe = self.p.recipes.get(item);
        let made = recipe.and_then(|r| r.products.iter().find(|(name, _)| name == item).map(|(_, a)| *a));
        if let (Some(recipe), Some(made)) = (recipe, made)
            && craft_missing
            && made != 0.0
            && depth < CRAFT_DEPTH
            && self.enabled.contains(item)
            && handcraftable(self.p, item)
        {
            let times = (short / made).ceil();
            for (ingredient, amount) in &recipe.ingredients {
                self.use_item(i, ingredient, amount * times, true, depth + 1);
            }
            *self.inventory.entry(item.to_string()).or_default() += made * times - short;
            self.add_produced(item, made * times);
            return;
        }
        if self.seen.contains(item) || self.uncertain {
            let message = format!("needs {} {item} but only about {} are in inventory", py_g(count), py_g(have));
            self.report(i, Severity::Warning, "short-item", message);
        } else {
            self.report(i, Severity::Error, "missing-item", format!("needs {item}, which no earlier step provides"));
        }
    }

    fn check_names(&mut self, i: usize, step: &Step) -> bool {
        let mut ok = true;
        let checks = [
            ("item", step.item.as_deref(), self.p.items.contains_key(step.item.as_deref().unwrap_or(""))),
            ("recipe", step.recipe.as_deref(), self.p.recipes.contains_key(step.recipe.as_deref().unwrap_or(""))),
            ("tech", step.tech.as_deref(), self.p.technologies.contains_key(step.tech.as_deref().unwrap_or(""))),
        ];
        for (field, name, known) in checks {
            if let Some(name) = name
                && !known
            {
                self.report(i, Severity::Error, &format!("unknown-{field}"), format!("unknown {field} '{name}'"));
                ok = false;
            }
        }
        use StepKind::*;
        let positional = matches!(
            step.kind,
            Walk | Mine | Build | Put | Take | Rotate | Recipe | Limit | Priority | Filter | Drop | Launch | Shoot | Throw | Send
        );
        let mut missing = Vec::new();
        if positional && step.x.is_none() {
            missing.push("x");
        }
        if positional && step.y.is_none() {
            missing.push("y");
        }
        if matches!(step.kind, Craft | CancelCraft | Recipe) && step.recipe.is_none() {
            missing.push("recipe");
        }
        if step.kind == Tech && step.tech.is_none() {
            missing.push("tech");
        }
        if matches!(step.kind, Build | Put | Take | Drop | Throw | Equip) && step.item.is_none() {
            missing.push("item");
        }
        if !missing.is_empty() {
            let message = format!("{} step needs {}", kind_name(step.kind), missing.join(", "));
            self.report(i, Severity::Error, "missing-field", message);
        }
        ok && missing.is_empty()
    }

    fn run(mut self, plan: &Plan) -> Vec<Diagnostic> {
        for (i, step) in plan.steps.iter().enumerate() {
            if self.check_names(i, step) {
                self.dispatch(i, step);
                self.fire_triggers();
            }
        }
        self.diagnostics
    }

    fn dispatch(&mut self, i: usize, step: &Step) {
        use StepKind::*;
        match step.kind {
            Walk => self.step_walk(step),
            Build => self.step_build(i, step),
            Mine => self.step_mine(i, step),
            Put => self.step_put(i, step),
            Take => self.step_take(i, step),
            Recipe => self.step_recipe(i, step),
            Rotate | Limit | Filter | Priority | Launch => {
                self.act_on_entity(i, step);
            }
            Drop => self.step_drop(i, step),
            Throw => self.use_item(i, step.item.as_deref().unwrap_or_default(), 1.0, false, 0),
            Equip => self.use_item(i, step.item.as_deref().unwrap_or_default(), amount_or_one(step), false, 0),
            Craft => self.step_craft(i, step),
            Tech => self.step_tech(i, step),
            _ => {}
        }
    }

    fn research(&mut self, name: &str) {
        self.researched.insert(name.to_string());
        if let Some(tech) = self.p.technologies.get(name) {
            self.enabled.extend(tech.unlocks_recipes.iter().cloned());
        }
    }

    /// Approximate trigger research: crafted/taken items count as produced, drills on a resource as mining it.
    fn fire_triggers(&mut self) {
        let mut fired = true;
        while fired {
            fired = false;
            for k in 0..self.triggers.len() {
                let tech = self.triggers[k];
                if self.researched.contains(&tech.name) || !tech.prerequisites.iter().all(|p| self.researched.contains(p)) {
                    continue;
                }
                let Some(trigger) = &tech.research_trigger else { continue };
                let met = match trigger.get("type").and_then(Value::as_str) {
                    Some("craft-item") => {
                        let item = trigger.get("item").and_then(Value::as_str).unwrap_or_default();
                        let count = trigger.get("count").and_then(Value::as_f64).unwrap_or(1.0);
                        self.produced.get(item).copied().unwrap_or(0.0) >= count
                    }
                    Some("mine-entity") => trigger
                        .get("entities")
                        .and_then(Value::as_array)
                        .is_some_and(|names| names.iter().filter_map(Value::as_str).any(|n| self.mined.contains(n))),
                    _ => false,
                };
                if met {
                    self.research(&tech.name);
                    fired = true;
                }
            }
        }
    }

    fn check_unlocked(&mut self, i: usize, recipe: &str) {
        if self.enabled.contains(recipe) {
            return;
        }
        if let Some(tech) = self.trigger_unlocks.get(recipe).cloned() {
            let trigger = self.p.technologies[&tech].research_trigger.as_ref().map_or("None".into(), py_repr);
            let message = format!(
                "recipe {recipe} needs trigger technology {tech} ({trigger}), which earlier steps do not clearly satisfy"
            );
            self.report(i, Severity::Warning, "locked-recipe", message);
        } else {
            self.report(i, Severity::Error, "locked-recipe", format!("recipe {recipe} is not unlocked yet"));
        }
    }

    fn step_walk(&mut self, step: &Step) {
        let target = step_position(step);
        self.walk = Some((self.position, target));
        self.position = target;
    }

    fn step_build(&mut self, i: usize, step: &Step) {
        let item = step.item.as_deref().unwrap_or_default();
        let Some(entity) = placed_entity(self.p, item) else {
            if !places_tile(self.p, item) {
                self.report(i, Severity::Error, "not-placeable", format!("{item} does not place an entity"));
            }
            self.use_item(i, item, 1.0, false, 0);
            return;
        };
        let new = place(entity, step_position(step), step.direction.as_deref());
        self.reach(i, step, new.collision, self.p.character.build_distance, &entity.name, Severity::Error);
        let mut found = Vec::new();
        for other in &self.placed {
            if overlaps(new.collision, other.collision) && !other.entity.is_some_and(|o| may_overlap(&entity.kind, &o.kind)) {
                found.push((
                    "overlap",
                    format!("{} overlaps {} at {}", entity.name, other.name, py_point(other.position)),
                ));
            }
        }
        for other in &self.obstacles {
            if overlaps(new.collision, other.collision) {
                found.push((
                    "obstructed",
                    format!("{} is blocked by unmined {} at {}", entity.name, other.name, py_point(other.position)),
                ));
            }
        }
        for (code, message) in found {
            self.report(i, Severity::Error, code, message);
        }
        if entity.kind == "straight-rail"
            && new.turns.is_some()
            && [new.position.x, new.position.y].iter().any(|v| v.rem_euclid(2.0) != 1.0)
        {
            let message = format!("straight-rail at {} is off the rail grid; centres are odd integers", py_point(new.position));
            self.report(i, Severity::Error, "rail-grid", message);
        }
        if ROLLING_STOCK.contains(&entity.kind.as_str()) {
            self.check_on_rails(i, entity, new.position, new.turns);
        }
        if entity.kind != "offshore-pump" {
            let c = new.collision;
            let (x0, x1) = (c.left_top.x.floor() as i32, c.right_bottom.x.ceil() as i32);
            let (y0, y1) = (c.left_top.y.floor() as i32, c.right_bottom.y.ceil() as i32);
            let wet = (x0..x1)
                .flat_map(|x| (y0..y1).map(move |y| (x, y)))
                .find(|&(x, y)| self.water.contains(&(x, y)) && overlaps(c, tile_box(x, y)));
            if let Some((x, y)) = wet {
                self.report(i, Severity::Error, "water", format!("{} overlaps water tile ({x}, {y})", entity.name));
            }
        }
        self.use_item(i, item, 1.0, false, 0);
        if entity.kind == "mining-drill" {
            let covered: Vec<String> = self
                .resources
                .iter()
                .filter(|((x, y), _)| overlaps(new.collision, tile_box(*x, *y)))
                .map(|(_, name)| name.clone())
                .collect();
            self.mined.extend(covered);
        }
        self.placed.push(new);
    }

    /// Rolling stock needs orthogonal straight rails on its axis under both bogies (centre +- joint_distance / 2).
    fn check_on_rails(&mut self, i: usize, entity: &EntityProto, at: Point, turns: Option<u8>) {
        let Some(joint) = self.p.raw_entity(&entity.name).and_then(|e| e.get("joint_distance")).and_then(Value::as_f64) else {
            return;
        };
        let half = joint / 2.0;
        let vertical = turns.is_none_or(|t| t % 2 == 0);
        let along = |p: Point| if vertical { (p.x, p.y) } else { (p.y, p.x) };
        let (axis, centre) = along(at);
        let mut spans: Vec<(f64, f64)> = self
            .placed
            .iter()
            .filter(|pl| pl.entity.is_some_and(|e| e.kind == "straight-rail") && pl.turns.is_some_and(|t| (t % 2 == 0) == vertical))
            .filter_map(|pl| {
                let (a, c) = along(pl.position);
                ((a - axis).abs() < 1e-6).then_some((c - 1.0, c + 1.0))
            })
            .collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut covered = centre - half;
        for (lo, hi) in spans {
            if lo <= covered + 1e-6 && hi > covered {
                covered = hi;
            }
        }
        if turns.is_none() || covered + 1e-6 < centre + half {
            let message = format!(
                "{} at {} needs straight rails along its axis under both bogies ({} tiles)",
                entity.name,
                py_point(at),
                py_g(joint)
            );
            self.report(i, Severity::Error, "no-rails", message);
        }
    }

    fn step_mine(&mut self, i: usize, step: &Step) {
        let position = step_position(step);
        let c = &self.p.character;
        if let Some((group, k)) = self.target(position) {
            let placed = match group {
                Group::Placed => self.placed.remove(k),
                Group::Obstacles => self.obstacles.remove(k),
            };
            if group == Group::Obstacles {
                self.reach(i, step, placed.collision, c.reach_resource_distance, &placed.name, Severity::Error);
            } else {
                self.reach(i, step, placed.selection, c.reach_distance, &placed.name, Severity::Error);
            }
            for (item, amount) in placed.entity.map(|e| e.minable_results.as_slice()).unwrap_or_default() {
                self.gain(item, Some(*amount));
            }
            return;
        }
        let tile = (position.x.floor() as i32, position.y.floor() as i32);
        if let Some(resource) = self.resources.get(&tile).cloned() {
            let entity = self.p.entities.get(&resource);
            let res_box = at(
                entity.map_or(Box2D::EMPTY, |e| e.collision_box),
                Point::new(tile.0 as f64 + 0.5, tile.1 as f64 + 0.5),
            );
            self.reach(i, step, res_box, c.reach_resource_distance, &resource, Severity::Error);
            self.mined.insert(resource);
            let operations = if step.ticks.is_some() && step.amount.is_none() { None } else { Some(amount_or_one(step)) };
            for (item, amount) in entity.map(|e| e.minable_results.as_slice()).unwrap_or_default() {
                self.gain(item, operations.map(|ops| amount * ops));
            }
            return;
        }
        self.reach(i, step, Box2D { left_top: position, right_bottom: position }, c.reach_distance, "target", Severity::Warning);
        self.uncertain = true;
    }

    /// Reach and inventory-role checks for a step acting on an entity; the placed entity it targets, if tracked.
    fn act_on_entity(&mut self, i: usize, step: &Step) -> Option<usize> {
        let position = step_position(step);
        let limit = self.p.character.reach_distance;
        let Some((group, k)) = self.target(position) else {
            let point = Box2D { left_top: position, right_bottom: position };
            self.reach(i, step, point, limit, "untracked target", Severity::Warning);
            return None;
        };
        let placed = match group {
            Group::Placed => &self.placed[k],
            Group::Obstacles => &self.obstacles[k],
        };
        let (name, selection, entity) = (placed.name.clone(), placed.selection, placed.entity);
        self.reach(i, step, selection, limit, &name, Severity::Error);
        if let Some(role) = step.inventory.as_deref()
            && !role.is_empty()
            && !entity.is_some_and(|e| has_inventory(e, role))
        {
            self.report(i, Severity::Error, "no-inventory", format!("{name} has no {role} inventory"));
        }
        (group == Group::Placed).then_some(k)
    }

    fn step_put(&mut self, i: usize, step: &Step) {
        let item = step.item.as_deref().unwrap_or_default();
        if let Some(k) = self.act_on_entity(i, step) {
            self.check_put(i, step, k, item);
        }
        self.use_item(i, item, amount_or_one(step), false, 0);
        if step.amount.is_none() {
            self.inventory.insert(item.to_string(), 0.0);
        }
    }

    /// A put needs a recipe in an assembling machine and must fit the target inventory.
    fn check_put(&mut self, i: usize, step: &Step, k: usize, item: &str) {
        let Placed { name, position, entity, recipe, .. } = &self.placed[k];
        let (name, position, no_recipe) = (name.clone(), *position, recipe.is_none());
        let Some(entity) = *entity else { return };
        let fuel = self.p.items.get(item).is_some_and(|it| !it.fuel_categories.is_empty());
        let role = match step.inventory.as_deref().filter(|r| !r.is_empty()) {
            Some(role) => Some(role),
            None => [fuel.then_some("fuel"), Some("input"), Some("chest")]
                .into_iter()
                .flatten()
                .find(|role| has_inventory(entity, role)),
        };
        let Some(role) = role else { return };
        if role == "input" && entity.kind == "assembling-machine" && no_recipe {
            let message = format!("{name} at {} has no recipe, so it takes no {item}", py_point(position));
            self.report(i, Severity::Error, "no-recipe", message);
        }
        if let (Some(amount), Some(cap)) = (step.amount, put_cap(self.p, entity, role, item))
            && amount > cap
        {
            let message = format!("put {amount} {item} exceeds the {cap} that fit in {name}'s {role} inventory");
            self.report(i, Severity::Error, "over-cap", message);
        }
    }

    fn step_take(&mut self, i: usize, step: &Step) {
        self.act_on_entity(i, step);
        let item = step.item.as_deref().unwrap_or_default();
        let count = if step.all { None } else { step.amount.map(|a| a as f64) };
        self.gain(item, count);
        self.add_produced(item, count.unwrap_or(f64::INFINITY));
    }

    fn step_recipe(&mut self, i: usize, step: &Step) {
        let recipe = step.recipe.as_deref().unwrap_or_default();
        if let Some(k) = self.act_on_entity(i, step) {
            let placed = &mut self.placed[k];
            if placed.entity.is_some_and(|e| e.kind == "assembling-machine") {
                placed.recipe = (recipe != "none").then(|| recipe.to_string());
            } else {
                let message = format!("{} is not an assembling machine, so it takes no recipe", placed.name);
                self.report(i, Severity::Error, "not-a-crafter", message);
            }
        }
        self.check_unlocked(i, recipe);
    }

    fn step_drop(&mut self, i: usize, step: &Step) {
        let position = step_position(step);
        let point = Box2D { left_top: position, right_bottom: position };
        self.reach(i, step, point, self.p.character.drop_item_distance, "position", Severity::Error);
        self.use_item(i, step.item.as_deref().unwrap_or_default(), 1.0, false, 0);
    }

    fn step_craft(&mut self, i: usize, step: &Step) {
        let name = step.recipe.as_deref().unwrap_or_default();
        let recipe = &self.p.recipes[name];
        self.check_unlocked(i, name);
        if !handcraftable(self.p, name) {
            let message =
                format!("recipe {name} ({}) cannot be crafted by hand", recipe.categories.join(", "));
            self.report(i, Severity::Error, "not-handcraftable", message);
            return;
        }
        let Some(amount) = step.amount else {
            for (item, _) in &recipe.products {
                self.gain(item, None);
                self.produced.insert(item.clone(), f64::INFINITY);
            }
            return;
        };
        let times = amount as f64;
        for (item, per) in &recipe.ingredients {
            self.use_item(i, item, per * times, true, 0);
        }
        for (item, per) in &recipe.products {
            self.gain(item, Some(per * times));
            self.add_produced(item, per * times);
        }
    }

    fn step_tech(&mut self, i: usize, step: &Step) {
        let name = step.tech.as_deref().unwrap_or_default();
        let tech = &self.p.technologies[name];
        if let Some(trigger) = &tech.research_trigger {
            let message = format!("{name} completes by its trigger ({}), not by research", py_repr(trigger));
            self.report(i, Severity::Warning, "trigger-tech", message);
            return;
        }
        let missing: Vec<&str> =
            tech.prerequisites.iter().filter(|p| !self.researched.contains(*p)).map(String::as_str).collect();
        if !missing.is_empty() {
            let message = format!("{name} needs {} researched first", missing.join(", "));
            self.report(i, Severity::Warning, "tech-prerequisite", message);
        }
        self.research(name);
    }
}

fn step_position(step: &Step) -> Point {
    Point::new(step.x.unwrap_or_default(), step.y.unwrap_or_default())
}

/// `step.amount`, or 1 when it is missing or zero.
fn amount_or_one(step: &Step) -> f64 {
    match step.amount {
        Some(a) if a != 0 => a as f64,
        _ => 1.0,
    }
}

/// The freeplay starting inventory (crash-site start).
pub fn freeplay_inventory() -> BTreeMap<String, f64> {
    FREEPLAY_INVENTORY.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

/// Check `plan` without running the game, starting from the freeplay crash-site inventory.
pub fn validate_plan(plan: &Plan, prototypes: &Prototypes, seed_map: Option<&SeedMap>) -> Vec<Diagnostic> {
    validate_plan_with_inventory(plan, prototypes, seed_map, None)
}

/// Check `plan` without running the game. `start_inventory` defaults to the freeplay crash-site start.
pub fn validate_plan_with_inventory(
    plan: &Plan,
    prototypes: &Prototypes,
    seed_map: Option<&SeedMap>,
    start_inventory: Option<&BTreeMap<String, f64>>,
) -> Vec<Diagnostic> {
    let default;
    let inventory = match start_inventory {
        Some(inv) => inv,
        None => {
            default = freeplay_inventory();
            &default
        }
    };
    Run::new(prototypes, seed_map, inventory).run(plan)
}

pub fn severity_name(severity: Severity) -> &'static str {
    match severity {
        Severity::Warning => "warning",
        Severity::Error => "error",
    }
}

/// `step <index> <severity> <code>: <message>`.
pub fn format_diagnostic(d: &Diagnostic) -> String {
    format!("step {} {} {}: {}", d.step_index, severity_name(d.severity), d.code, d.message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CharacterProto, ItemProto, Recipe, TechProto};
    use serde_json::json;

    fn item(name: &str, place_result: Option<&str>) -> ItemProto {
        ItemProto {
            name: name.into(),
            kind: "item".into(),
            stack_size: 50,
            place_result: place_result.map(Into::into),
            fuel_value_mj: 0.0,
            fuel_categories: vec![],
        }
    }

    fn entity(name: &str, kind: &str, half_w: f64, half_h: f64, results: &[(&str, f64)]) -> EntityProto {
        EntityProto {
            name: name.into(),
            kind: kind.into(),
            collision_box: Box2D::new(-half_w + 0.1, -half_h + 0.1, half_w - 0.1, half_h - 0.1),
            selection_box: Box2D::new(-half_w, -half_h, half_w, half_h),
            crafting_speed: None,
            mining_speed: None,
            inventory_size: None,
            fuel_categories: if matches!(kind, "furnace" | "mining-drill" | "boiler") { vec!["chemical".into()] } else { vec![] },
            minable_time: Some(0.5),
            minable_results: results.iter().map(|(n, a)| (n.to_string(), *a)).collect(),
        }
    }

    fn recipe(name: &str, category: &str, ingredients: &[(&str, f64)], products: &[(&str, f64)], enabled: bool) -> Recipe {
        Recipe {
            name: name.into(),
            categories: vec![category.into()],
            energy: 0.5,
            ingredients: ingredients.iter().map(|(n, a)| (n.to_string(), *a)).collect(),
            products: products.iter().map(|(n, a)| (n.to_string(), *a)).collect(),
            enabled,
        }
    }

    fn tech(name: &str, prereqs: &[&str], unlocks: &[&str], trigger: Option<Value>) -> TechProto {
        TechProto {
            name: name.into(),
            prerequisites: prereqs.iter().map(|s| s.to_string()).collect(),
            count: trigger.is_none().then_some(10),
            time: Some(10.0),
            ingredients: vec![],
            unlocks_recipes: unlocks.iter().map(|s| s.to_string()).collect(),
            research_trigger: trigger,
        }
    }

    fn protos() -> Prototypes {
        let mut items = FxHashMap::default();
        for (name, place) in [
            ("wood", None),
            ("stone", None),
            ("coal", None),
            ("iron-ore", None),
            ("iron-plate", None),
            ("copper-plate", None),
            ("copper-cable", None),
            ("iron-gear-wheel", None),
            ("stone-brick", None),
            ("pistol", None),
            ("firearm-magazine", None),
            ("stone-furnace", Some("stone-furnace")),
            ("burner-mining-drill", Some("burner-mining-drill")),
            ("wooden-chest", Some("wooden-chest")),
            ("boiler", Some("boiler")),
            ("offshore-pump", Some("offshore-pump")),
            ("assembling-machine-1", Some("assembling-machine-1")),
            ("concrete", None),
        ] {
            items.insert(name.to_string(), item(name, place));
        }
        let mut entities = FxHashMap::default();
        for e in [
            entity("stone-furnace", "furnace", 1.0, 1.0, &[("stone-furnace", 1.0)]),
            entity("burner-mining-drill", "mining-drill", 1.0, 1.0, &[("burner-mining-drill", 1.0)]),
            entity("wooden-chest", "container", 0.5, 0.5, &[("wooden-chest", 1.0)]),
            entity("boiler", "boiler", 1.5, 1.0, &[("boiler", 1.0)]),
            entity("offshore-pump", "offshore-pump", 0.5, 0.5, &[("offshore-pump", 1.0)]),
            entity("assembling-machine-1", "assembling-machine", 1.5, 1.5, &[]),
            entity("tree-01", "tree", 0.5, 0.5, &[("wood", 4.0)]),
            entity("huge-rock", "simple-entity", 1.5, 1.5, &[("stone", 24.0), ("coal", 24.0)]),
            entity("cliff", "cliff", 2.0, 2.0, &[]),
            entity("iron-ore", "resource", 0.5, 0.5, &[("iron-ore", 1.0)]),
            entity("crash-site-chest-1", "container", 1.0, 1.0, &[]),
        ] {
            entities.insert(e.name.clone(), e);
        }
        let mut recipes = FxHashMap::default();
        for r in [
            recipe("iron-gear-wheel", "crafting", &[("iron-plate", 2.0)], &[("iron-gear-wheel", 1.0)], true),
            recipe("stone-furnace", "crafting", &[("stone", 5.0)], &[("stone-furnace", 1.0)], true),
            recipe(
                "burner-mining-drill",
                "crafting",
                &[("iron-gear-wheel", 3.0), ("stone-furnace", 1.0), ("iron-plate", 3.0)],
                &[("burner-mining-drill", 1.0)],
                true,
            ),
            recipe("wooden-chest", "crafting", &[("wood", 2.0)], &[("wooden-chest", 1.0)], true),
            recipe("iron-plate", "smelting", &[("iron-ore", 1.0)], &[("iron-plate", 1.0)], true),
            recipe("stone-brick", "smelting", &[("stone", 2.0)], &[("stone-brick", 1.0)], true),
            recipe("copper-cable", "crafting", &[("copper-plate", 1.0)], &[("copper-cable", 2.0)], false),
            recipe(
                "assembling-machine-1",
                "crafting",
                &[("iron-gear-wheel", 5.0), ("iron-plate", 9.0)],
                &[("assembling-machine-1", 1.0)],
                false,
            ),
        ] {
            recipes.insert(r.name.clone(), r);
        }
        let mut technologies = FxHashMap::default();
        for t in [
            tech(
                "electronics",
                &[],
                &["copper-cable"],
                Some(json!({"type": "craft-item", "item": "copper-plate", "count": 10})),
            ),
            tech("automation", &["electronics"], &["assembling-machine-1"], None),
        ] {
            technologies.insert(t.name.clone(), t);
        }
        Prototypes {
            raw: json!({"item": {"concrete": {"place_as_tile": {"result": "concrete"}}, "iron-plate": {}}}),
            recipes,
            items,
            entities,
            technologies,
            character: CharacterProto {
                reach_distance: 10.0,
                reach_resource_distance: 2.7,
                build_distance: 10.0,
                drop_item_distance: 10.0,
                item_pickup_distance: 1.0,
                running_speed: 0.15,
                mining_speed: 0.5,
                crafting_categories: vec!["crafting".into()],
                inventory_size: 80,
            },
        }
    }

    fn step(kind: StepKind) -> Step {
        Step::new(kind)
    }

    fn at_xy(kind: StepKind, x: f64, y: f64) -> Step {
        Step { x: Some(x), y: Some(y), ..Step::new(kind) }
    }

    fn build(x: f64, y: f64, item: &str) -> Step {
        Step { item: Some(item.into()), ..at_xy(StepKind::Build, x, y) }
    }

    fn craft(recipe: &str, amount: i64) -> Step {
        Step { recipe: Some(recipe.into()), amount: Some(amount), ..step(StepKind::Craft) }
    }

    fn validate(steps: Vec<Step>, seed_map: Option<&SeedMap>, inventory: Option<&[(&str, f64)]>) -> Vec<Diagnostic> {
        let plan = Plan { goal: "test".into(), seed: None, map_gen_settings: None, steps };
        let inv: Option<BTreeMap<String, f64>> = inventory.map(|i| i.iter().map(|(k, v)| (k.to_string(), *v)).collect());
        validate_plan_with_inventory(&plan, &protos(), seed_map, inv.as_ref())
    }

    fn codes(diags: &[Diagnostic]) -> Vec<&str> {
        diags.iter().map(|d| d.code.as_str()).collect()
    }

    fn seed_map(value: Value) -> SeedMap {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn geometry_rotate() {
        let bx = Box2D::new(-1.5, -1.0, 1.5, 1.0);
        assert_eq!(rotate(bx, None), bx);
        assert_eq!(rotate(bx, Some("north")), bx);
        assert_eq!(rotate(bx, Some("east")), Box2D::new(-1.0, -1.5, 1.0, 1.5));
        assert_eq!(rotate(bx, Some("south")), bx);
        assert_eq!(rotate(bx, Some("west")), Box2D::new(-1.0, -1.5, 1.0, 1.5));
        assert_eq!(rotate(bx, Some("northeast")), bx);
        let off = Box2D::new(0.0, 0.0, 2.0, 1.0);
        assert_eq!(rotate(off, Some("east")), Box2D::new(-1.0, 0.0, 0.0, 2.0));
        assert_eq!(quarter_turns(Some("west")), 3);
        assert_eq!(quarter_turns(None), 0);
    }

    #[test]
    fn geometry_overlap_contains_distance() {
        let a = at(Box2D::new(-1.0, -1.0, 1.0, 1.0), Point::new(5.0, 5.0));
        assert_eq!(a, Box2D::new(4.0, 4.0, 6.0, 6.0));
        assert!(overlaps(a, Box2D::new(5.0, 5.0, 7.0, 7.0)));
        assert!(!overlaps(a, Box2D::new(6.0, 4.0, 7.0, 6.0)), "touching edges do not overlap");
        assert!(contains(a, Point::new(6.0, 6.0)));
        assert!(!contains(a, Point::new(6.1, 6.0)));
        assert_eq!(distance(Point::new(5.0, 5.0), a), 0.0);
        assert_eq!(distance(Point::new(9.0, 10.0), a), 5.0);
        assert_eq!(distance(Point::new(0.0, 5.0), a), 4.0);
        let d = segment_distance(Point::new(0.0, 0.0), Point::new(10.0, 0.0), a);
        assert!((d - 4.0).abs() < 1e-9);
        assert_eq!(segment_distance(Point::new(0.0, 0.0), Point::new(0.0, 0.0), a), distance(Point::new(0.0, 0.0), a));
        assert_eq!(CLIFF_BOX, Box2D::new(-1.0, -1.0, 1.0, 1.0));
    }

    #[test]
    fn formatting() {
        assert_eq!(py_g(10.0), "10");
        assert_eq!(py_g(2.5), "2.5");
        assert_eq!(py_g(-0.58203125), "-0.582031");
        assert_eq!(py_g(1234567.0), "1.23457e+06");
        assert_eq!(py_g(0.0), "0");
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(py_float(1.5), "1.5");
        assert_eq!(py_repr(&json!({"type": "craft-item", "count": 10, "ok": true})), "{'type': 'craft-item', 'count': 10, 'ok': True}");
    }

    #[test]
    fn valid_sequence() {
        let mut resources = vec![];
        for x in 4..8 {
            for y in 2..8 {
                resources.push(json!({"name": "iron-ore", "x": x as f64 + 0.5, "y": y as f64 + 0.5, "amount": 500}));
            }
        }
        let map = seed_map(json!({
            "spawn": {"x": 0, "y": 0},
            "trees": [{"name": "tree-01", "x": 2.0, "y": 0.5}],
            "rocks": [{"name": "huge-rock", "x": 0, "y": -3}],
            "cliffs": [], "water_tiles": [{"name": "water", "x": 20, "y": 20}],
            "resources": resources,
        }));
        let put = |x, y, item: &str, amount, inv: &str| Step {
            item: Some(item.into()),
            amount: Some(amount),
            inventory: Some(inv.into()),
            ..at_xy(StepKind::Put, x, y)
        };
        let steps = vec![
            at_xy(StepKind::Mine, 2.0, 0.5),
            at_xy(StepKind::Mine, 0.0, -3.0),
            at_xy(StepKind::Walk, 4.0, 2.0),
            Step { direction: Some("south".into()), ..build(5.0, 5.0, "burner-mining-drill") },
            put(5.0, 5.0, "wood", 2, "fuel"),
            build(5.0, 7.0, "stone-furnace"),
            Step { amount: Some(5), ..at_xy(StepKind::Mine, 4.5, 2.5) },
            put(5.0, 7.0, "iron-ore", 5, "input"),
            Step {
                item: Some("iron-plate".into()),
                amount: Some(20),
                inventory: Some("output".into()),
                ..at_xy(StepKind::Take, 5.0, 7.0)
            },
            craft("burner-mining-drill", 1),
            put(5.0, 7.0, "coal", 5, "fuel"),
        ];
        assert_eq!(validate(steps, Some(&map), None), vec![]);
    }

    #[test]
    fn unknown_prototypes() {
        let d = validate(
            vec![
                build(1.0, 1.0, "flux-capacitor"),
                craft("nope", 1),
                Step { tech: Some("time-travel".into()), ..step(StepKind::Tech) },
            ],
            None,
            None,
        );
        assert_eq!(codes(&d), ["unknown-item", "unknown-recipe", "unknown-tech"]);
        assert_eq!(d[0].message, "unknown item 'flux-capacitor'");
    }

    #[test]
    fn missing_fields() {
        let d = validate(vec![step(StepKind::Build), step(StepKind::Craft)], None, None);
        assert_eq!(codes(&d), ["missing-field", "missing-field"]);
        assert_eq!(d[0].message, "build step needs x, y, item");
        assert_eq!(d[1].message, "craft step needs recipe");
    }

    #[test]
    fn out_of_reach_build() {
        let d = validate(vec![build(30.0, 0.0, "stone-furnace")], None, None);
        assert_eq!(codes(&d), ["out-of-reach"]);
        assert_eq!(d[0].severity, Severity::Error);
        assert_eq!(d[0].message, "build stone-furnace is 29.10 tiles from the character at (0, 0); reach is 10");
    }

    #[test]
    fn reach_follows_walk() {
        assert_eq!(validate(vec![at_xy(StepKind::Walk, 25.0, 0.0), build(30.0, 0.0, "stone-furnace")], None, None), vec![]);
        assert_eq!(validate(vec![at_xy(StepKind::Walk, 60.0, 0.0), build(30.0, 3.0, "stone-furnace")], None, None), vec![]);
        let towards = Step { walk_towards: true, ..build(30.0, 0.0, "stone-furnace") };
        assert_eq!(validate(vec![towards], None, None), vec![]);
    }

    #[test]
    fn overlapping_placement() {
        let d = validate(vec![build(0.0, 0.0, "stone-furnace"), build(1.0, 0.0, "burner-mining-drill")], None, None);
        assert_eq!(codes(&d), ["overlap"]);
        assert_eq!(d[0].step_index, 1);
        assert_eq!(d[0].message, "burner-mining-drill overlaps stone-furnace at (0.0, 0.0)");
    }

    #[test]
    fn rotated_collision() {
        let inv: &[(&str, f64)] = &[("wooden-chest", 1.0), ("stone-furnace", 1.0), ("boiler", 1.0)];
        let base = || vec![build(0.0, 0.0, "wooden-chest"), build(1.0, 4.0, "stone-furnace")];
        let mut ok = base();
        ok.push(build(1.5, 2.0, "boiler"));
        assert_eq!(validate(ok, None, Some(inv)), vec![]);
        let mut bad = base();
        bad.push(Step { direction: Some("east".into()), ..build(1.0, 1.5, "boiler") });
        assert_eq!(codes(&validate(bad, None, Some(inv))), ["overlap"]);
    }

    #[test]
    fn water_and_obstacles() {
        let map = seed_map(json!({
            "spawn": {"x": 0, "y": 0}, "water_tiles": [{"name": "water", "x": 2, "y": 2}],
            "rocks": [{"name": "huge-rock", "x": -4, "y": 0}], "trees": [], "cliffs": [], "resources": []
        }));
        let d = validate(vec![build(2.0, 2.0, "stone-furnace")], Some(&map), None);
        assert_eq!(codes(&d), ["water"]);
        assert_eq!(d[0].message, "stone-furnace overlaps water tile (2, 2)");
        assert_eq!(codes(&validate(vec![build(-4.0, 1.0, "stone-furnace")], Some(&map), None)), ["obstructed"]);
        assert_eq!(
            validate(vec![at_xy(StepKind::Mine, -4.0, 0.0), build(-4.0, 1.0, "stone-furnace")], Some(&map), None),
            vec![]
        );
        // Offshore pumps may sit on water.
        let inv: &[(&str, f64)] = &[("offshore-pump", 1.0)];
        assert_eq!(validate(vec![build(2.5, 2.5, "offshore-pump")], Some(&map), Some(inv)), vec![]);
    }

    #[test]
    fn cliffs_block_core() {
        let map = seed_map(json!({"spawn": {"x": 0, "y": 0}, "cliffs": [{"name": "cliff", "x": 3, "y": 3}]}));
        assert_eq!(codes(&validate(vec![build(3.0, 4.5, "stone-furnace")], Some(&map), None)), ["obstructed"]);
        assert_eq!(validate(vec![build(3.0, 5.5, "stone-furnace")], Some(&map), None), vec![]);
    }

    #[test]
    fn spawn_sets_start_position() {
        let map = seed_map(json!({"spawn": {"x": 100, "y": 0}}));
        assert_eq!(validate(vec![build(102.0, 0.0, "stone-furnace")], Some(&map), None), vec![]);
        assert_eq!(codes(&validate(vec![build(2.0, 0.0, "stone-furnace")], Some(&map), None)), ["out-of-reach"]);
    }

    #[test]
    fn crash_site_is_placed_and_lootable() {
        let map = seed_map(json!({"spawn": {"x": 0, "y": 0},
            "crash_site": [{"name": "crash-site-chest-1", "x": 3, "y": 0, "items": {"iron-plate": 8}}]}));
        assert_eq!(codes(&validate(vec![build(3.0, 1.0, "stone-furnace")], Some(&map), None)), ["overlap"]);
        let take = Step {
            item: Some("iron-plate".into()),
            amount: Some(8),
            inventory: Some("wreck".into()),
            ..at_xy(StepKind::Take, 3.0, 0.0)
        };
        assert_eq!(validate(vec![take], Some(&map), None), vec![]);
    }

    #[test]
    fn locked_recipe() {
        let d = validate(vec![craft("assembling-machine-1", 1)], None, None);
        assert_eq!((d[0].code.as_str(), d[0].severity), ("locked-recipe", Severity::Error));
        let tech = Step { tech: Some("automation".into()), ..step(StepKind::Tech) };
        let d = validate(vec![tech, craft("assembling-machine-1", 1)], None, None);
        assert!(!codes(&d).contains(&"locked-recipe"));
        assert_eq!(codes(&d)[0], "tech-prerequisite");
        assert_eq!(d[0].message, "automation needs electronics researched first");
    }

    #[test]
    fn trigger_technology() {
        let d = validate(vec![craft("copper-cable", 1)], None, None);
        assert_eq!((d[0].code.as_str(), d[0].severity), ("locked-recipe", Severity::Warning));
        assert_eq!(
            d[0].message,
            "recipe copper-cable needs trigger technology electronics ({'type': 'craft-item', 'item': 'copper-plate', 'count': 10}), which earlier steps do not clearly satisfy"
        );
        let take = Step { item: Some("copper-plate".into()), amount: Some(10), ..at_xy(StepKind::Take, 1.0, 1.0) };
        let d = validate(vec![take, craft("copper-cable", 1)], None, None);
        assert!(!codes(&d).contains(&"locked-recipe"));
        let d = validate(vec![Step { tech: Some("electronics".into()), ..step(StepKind::Tech) }], None, None);
        assert_eq!(codes(&d), ["trigger-tech"]);
    }

    #[test]
    fn inventory() {
        assert_eq!(codes(&validate(vec![build(1.0, 1.0, "wooden-chest")], None, None)), ["missing-item"]);
        let d = validate(vec![build(1.0, 1.0, "stone-furnace"), build(4.0, 1.0, "stone-furnace")], None, None);
        assert_eq!(codes(&d), ["short-item"]);
        assert_eq!(d[0].message, "needs 1 stone-furnace but only about 0 are in inventory");
    }

    #[test]
    fn craft_missing_intermediates() {
        // 3 gears need 6 plates, plus 3 plates directly, plus a furnace from 5 stone.
        let inv: &[(&str, f64)] = &[("iron-plate", 9.0), ("stone", 5.0)];
        assert_eq!(validate(vec![craft("burner-mining-drill", 1)], None, Some(inv)), vec![]);
        let inv: &[(&str, f64)] = &[("iron-plate", 8.0), ("stone", 5.0)];
        assert_eq!(codes(&validate(vec![craft("burner-mining-drill", 1)], None, Some(inv))), ["short-item"]);
    }

    #[test]
    fn not_handcraftable_and_not_placeable() {
        let d = validate(vec![craft("stone-brick", 1)], None, None);
        assert_eq!(codes(&d), ["not-handcraftable"]);
        assert_eq!(d[0].message, "recipe stone-brick (smelting) cannot be crafted by hand");
        let inv: &[(&str, f64)] = &[("iron-plate", 1.0), ("concrete", 1.0)];
        assert_eq!(codes(&validate(vec![build(1.0, 1.0, "iron-plate")], None, Some(inv))), ["not-placeable"]);
        assert_eq!(validate(vec![build(1.0, 1.0, "concrete")], None, Some(inv)), vec![]);
    }

    #[test]
    fn unknown_mine_target_makes_inventory_uncertain() {
        let d = validate(vec![at_xy(StepKind::Mine, 1.0, 1.0), build(1.0, 1.0, "wooden-chest")], None, None);
        assert_eq!(codes(&d), ["short-item"]);
        let d = validate(vec![at_xy(StepKind::Mine, 50.0, 0.0)], None, None);
        assert_eq!((d[0].code.as_str(), d[0].severity), ("out-of-reach", Severity::Warning));
    }

    #[test]
    fn untimed_craft_and_take_all_are_unbounded() {
        let inv: &[(&str, f64)] = &[("stone", 5.0)];
        let unbounded = Step { amount: None, ..craft("stone-furnace", 1) };
        let steps = vec![unbounded, build(1.0, 1.0, "stone-furnace"), build(4.0, 1.0, "stone-furnace")];
        assert_eq!(validate(steps, None, Some(inv)), vec![]);
        let take = Step { item: Some("wood".into()), all: true, amount: Some(1), ..at_xy(StepKind::Take, 1.0, 1.0) };
        let steps = vec![take, craft("wooden-chest", 50)];
        assert_eq!(validate(steps, None, Some(&[("wood", 0.0)])), vec![]);
    }

    #[test]
    fn drill_on_resource_fires_mine_trigger() {
        let mut p = protos();
        p.technologies.insert(
            "steam".into(),
            tech("steam", &[], &["assembling-machine-1"], Some(json!({"type": "mine-entity", "entities": ["iron-ore"]}))),
        );
        p.technologies.remove("automation");
        let map = seed_map(json!({"spawn": {"x": 0, "y": 0},
            "resources": [{"name": "iron-ore", "x": 3.5, "y": 3.5}]}));
        let plan = Plan {
            goal: "t".into(),
            seed: None,
            map_gen_settings: None,
            steps: vec![build(3.0, 3.0, "burner-mining-drill"), craft("assembling-machine-1", 1)],
        };
        let inv = [("burner-mining-drill".to_string(), 1.0), ("iron-plate".to_string(), 19.0)].into_iter().collect();
        assert_eq!(validate_plan_with_inventory(&plan, &p, Some(&map), Some(&inv)), vec![]);
    }

    #[test]
    fn inventory_role() {
        let put = Step { item: Some("wood".into()), amount: Some(1), inventory: Some("ammo".into()), ..at_xy(StepKind::Put, 1.0, 1.0) };
        let d = validate(vec![build(1.0, 1.0, "stone-furnace"), put], None, None);
        assert_eq!(codes(&d), ["no-inventory"]);
        assert_eq!(d[0].message, "stone-furnace has no ammo inventory");
    }

    #[test]
    fn put_without_amount_empties_stack() {
        let put = Step { item: Some("wood".into()), inventory: Some("fuel".into()), ..at_xy(StepKind::Put, 1.0, 1.0) };
        let steps = vec![build(1.0, 1.0, "stone-furnace"), put.clone(), put];
        assert_eq!(codes(&validate(steps, None, Some(&[("stone-furnace", 1.0), ("wood", 5.0)]))), ["short-item"]);
    }

    #[test]
    fn drop_reach() {
        let drop = Step { item: Some("wood".into()), ..at_xy(StepKind::Drop, 20.0, 0.0) };
        assert_eq!(codes(&validate(vec![drop], None, None)), ["out-of-reach"]);
    }

    /// `protos()` plus rails, a locomotive, a lab and a chest, with the raw fields the rail and fuel checks read.
    fn rail_protos() -> Prototypes {
        let mut p = protos();
        for (name, place) in [("rail", "straight-rail"), ("locomotive", "locomotive"), ("lab", "lab")] {
            p.items.insert(name.into(), item(name, Some(place)));
        }
        p.items.insert("automation-science-pack".into(), item("automation-science-pack", None));
        p.items.get_mut("coal").unwrap().fuel_categories = vec!["chemical".into()];
        let mut chest = entity("wooden-chest", "container", 0.5, 0.5, &[("wooden-chest", 1.0)]);
        chest.inventory_size = Some(16);
        let mut locomotive = entity("locomotive", "locomotive", 0.7, 2.7, &[]);
        locomotive.fuel_categories = vec!["chemical".into()];
        for e in [entity("straight-rail", "straight-rail", 1.1, 1.1, &[]), locomotive, entity("lab", "lab", 1.5, 1.5, &[]), chest] {
            p.entities.insert(e.name.clone(), e);
        }
        let burner = |slots: i64| json!({"energy_source": {"type": "burner", "fuel_inventory_size": slots}});
        p.raw = json!({
            "item": {"concrete": {"place_as_tile": {"result": "concrete"}}, "iron-plate": {}},
            "locomotive": {"locomotive": {"joint_distance": 4, "energy_source": {"type": "burner", "fuel_inventory_size": 3}}},
            "boiler": {"boiler": burner(1)},
            "furnace": {"stone-furnace": burner(1)},
        });
        p
    }

    fn validate_rails(steps: Vec<Step>, inventory: &[(&str, f64)]) -> Vec<Diagnostic> {
        let plan = Plan { goal: "place locomotive".into(), seed: None, map_gen_settings: None, steps };
        let inv: BTreeMap<String, f64> = inventory.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        validate_plan_with_inventory(&plan, &rail_protos(), None, Some(&inv))
    }

    fn facing(direction: &str, step: Step) -> Step {
        Step { direction: Some(direction.into()), ..step }
    }

    fn put(x: f64, y: f64, item: &str, amount: i64, role: &str) -> Step {
        Step { item: Some(item.into()), amount: Some(amount), inventory: Some(role.into()), ..at_xy(StepKind::Put, x, y) }
    }

    const RAILS_AND_LOCO: &[(&str, f64)] = &[("rail", 10.0), ("locomotive", 2.0), ("coal", 500.0)];

    #[test]
    fn rolling_stock_sits_on_rails() {
        let steps = vec![build(5.0, 1.0, "rail"), build(5.0, 3.0, "rail"), build(5.0, 2.0, "locomotive")];
        assert_eq!(validate_rails(steps, RAILS_AND_LOCO), vec![]);
        let horizontal = vec![
            facing("east", build(1.0, 5.0, "rail")),
            facing("east", build(3.0, 5.0, "rail")),
            facing("east", build(2.0, 5.0, "locomotive")),
        ];
        assert_eq!(validate_rails(horizontal, RAILS_AND_LOCO), vec![]);
        // Rolling stock still collides with everything else.
        let inv = &[("rail", 2.0), ("locomotive", 1.0), ("stone-furnace", 1.0)];
        let steps = vec![build(5.0, 1.0, "rail"), build(5.0, 3.0, "rail"), build(5.0, 5.0, "stone-furnace"), build(5.0, 2.0, "locomotive")];
        assert_eq!(codes(&validate_rails(steps, inv)), ["overlap"]);
    }

    #[test]
    fn rolling_stock_needs_rails_under_both_bogies() {
        let d = validate_rails(vec![build(5.0, 1.0, "rail"), build(5.0, 2.0, "locomotive")], RAILS_AND_LOCO);
        assert_eq!(codes(&d), ["no-rails"]);
        assert_eq!(d[0].message, "locomotive at (5.0, 2.0) needs straight rails along its axis under both bogies (4 tiles)");
        // Two rails cover [0, 4]: a centre at 1 needs [-1, 3].
        let rails = || vec![build(5.0, 1.0, "rail"), build(5.0, 3.0, "rail")];
        let mut off_joint = rails();
        off_joint.push(build(5.0, 1.0, "locomotive"));
        assert_eq!(codes(&validate_rails(off_joint, RAILS_AND_LOCO)), ["no-rails"]);
        let mut off_axis = rails();
        off_axis.push(build(6.0, 2.0, "locomotive"));
        assert_eq!(codes(&validate_rails(off_axis, RAILS_AND_LOCO)), ["no-rails"]);
        let mut across = rails();
        across.push(facing("east", build(5.0, 2.0, "locomotive")));
        assert_eq!(codes(&validate_rails(across, RAILS_AND_LOCO)), ["no-rails"]);
    }

    #[test]
    fn rails_snap_to_odd_centres() {
        let d = validate_rails(vec![build(2.0, 2.0, "rail")], RAILS_AND_LOCO);
        assert_eq!(codes(&d), ["rail-grid"]);
        assert_eq!(d[0].message, "straight-rail at (2.0, 2.0) is off the rail grid; centres are odd integers");
        assert_eq!(codes(&validate_rails(vec![build(1.0, 2.0, "rail")], RAILS_AND_LOCO)), ["rail-grid"]);
        assert_eq!(validate_rails(vec![build(-3.0, 1.0, "rail")], RAILS_AND_LOCO), vec![]);
    }

    #[test]
    fn target_prefers_exact_position() {
        // (5, 2) lies inside the first rail's selection box; the locomotive centred there is the target.
        let steps = vec![
            build(5.0, 1.0, "rail"),
            build(5.0, 3.0, "rail"),
            build(5.0, 2.0, "locomotive"),
            put(5.0, 2.0, "coal", 5, "fuel"),
        ];
        assert_eq!(validate_rails(steps, RAILS_AND_LOCO), vec![]);
    }

    #[test]
    fn assembler_put_needs_recipe() {
        let inv = &[("assembling-machine-1", 1.0), ("stone-furnace", 1.0), ("iron-plate", 100.0)];
        let recipe = |x, y, name: &str| Step { recipe: Some(name.into()), ..at_xy(StepKind::Recipe, x, y) };
        let d = validate_rails(vec![build(1.5, 1.5, "assembling-machine-1"), put(1.5, 1.5, "iron-plate", 10, "input")], inv);
        assert_eq!(codes(&d), ["no-recipe"]);
        assert_eq!(d[0].message, "assembling-machine-1 at (1.5, 1.5) has no recipe, so it takes no iron-plate");
        let steps = vec![
            build(1.5, 1.5, "assembling-machine-1"),
            recipe(1.5, 1.5, "iron-gear-wheel"),
            put(1.5, 1.5, "iron-plate", 10, "input"),
        ];
        assert_eq!(validate_rails(steps, inv), vec![]);
        let d = validate_rails(vec![build(5.0, 5.0, "stone-furnace"), recipe(5.0, 5.0, "iron-gear-wheel")], inv);
        assert_eq!(codes(&d), ["not-a-crafter"]);
    }

    #[test]
    fn puts_fit_the_target_inventory() {
        let inv = &[
            ("rail", 2.0),
            ("locomotive", 1.0),
            ("boiler", 1.0),
            ("wooden-chest", 1.0),
            ("lab", 1.0),
            ("coal", 2000.0),
            ("automation-science-pack", 100.0),
        ];
        let base = || {
            vec![
                build(5.0, 1.0, "rail"),
                build(5.0, 3.0, "rail"),
                build(5.0, 2.0, "locomotive"),
                build(0.5, 6.0, "boiler"),
                build(-2.5, 0.5, "wooden-chest"),
                build(-1.5, -4.5, "lab"),
            ]
        };
        let with = |extra: Step| {
            let mut steps = base();
            steps.push(extra);
            codes(&validate_rails(steps, inv)).into_iter().map(str::to_owned).collect::<Vec<_>>()
        };
        // Synthetic stacks are 50: fuel slots x stack, chest slots x stack, one stack per lab input.
        assert!(with(put(5.0, 2.0, "coal", 150, "fuel")).is_empty());
        assert_eq!(with(put(5.0, 2.0, "coal", 151, "fuel")), ["over-cap"]);
        assert!(with(put(0.5, 6.0, "coal", 50, "fuel")).is_empty());
        assert_eq!(with(put(0.5, 6.0, "coal", 51, "fuel")), ["over-cap"]);
        assert_eq!(with(Step { inventory: None, ..put(0.5, 6.0, "coal", 51, "fuel") }), ["over-cap"]);
        assert!(with(put(-2.5, 0.5, "coal", 800, "chest")).is_empty());
        assert_eq!(with(put(-2.5, 0.5, "coal", 801, "chest")), ["over-cap"]);
        assert_eq!(with(put(-1.5, -4.5, "automation-science-pack", 51, "input")), ["over-cap"]);
        let d = validate_rails([base(), vec![put(0.5, 6.0, "coal", 51, "fuel")]].concat(), inv);
        assert_eq!(d[0].message, "put 51 coal exceeds the 50 that fit in boiler's fuel inventory");
    }

    fn fixture(path: &str) -> Option<String> {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).ok()
    }

    #[test]
    fn gotlap_tail_plan_validates_cleanly() {
        let Ok(p) = Prototypes::shared() else { return };
        let Some(text) = fixture("plans/gotlap-tail.json") else { return };
        let plan: Plan = serde_json::from_str(&text).unwrap();
        let seed_map: Option<SeedMap> = fixture("runs/corpus/seed-346705522.json").map(|t| serde_json::from_str(&t).unwrap());
        assert_eq!(validate_plan(&plan, p, seed_map.as_ref()), vec![]);
    }

    #[test]
    fn milestone_plan_runs_on_synthetic_prototypes() {
        // Exercises every step kind in a real plan without the prototype dump; only checks it does not panic.
        let Some(text) = fixture("plans/milestone1-steel-axe.json") else { return };
        let plan: Plan = serde_json::from_str(&text).unwrap();
        let _ = validate_plan(&plan, &protos(), None);
    }
}
