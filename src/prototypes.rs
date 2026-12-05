//! Loading `data-raw-dump.json` into `Prototypes`, plus lookups (placed entity, handcraftable, inventory slots).
//!
//! Port of `tastorio/prototypes.py`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail};
use rustc_hash::FxHashMap;
use serde_json::{Map, Value};

use crate::types::{Box2D, CharacterProto, EntityProto, ItemProto, Point, Prototypes, Recipe, TechProto};

/// Every prototype type whose entries carry `stack_size` in the base dump.
pub const ITEM_TYPES: [&str; 16] = [
    "item",
    "ammo",
    "armor",
    "blueprint",
    "blueprint-book",
    "capsule",
    "copy-paste-tool",
    "deconstruction-item",
    "gun",
    "item-with-entity-data",
    "module",
    "rail-planner",
    "repair-tool",
    "selection-tool",
    "spidertron-remote",
    "upgrade-item",
];
/// Prototype types that have boxes but are not entities.
pub const NOT_ENTITY_TYPES: [&str; 2] = ["tile", "optimized-decorative"];
pub const CRAFTERS: [&str; 3] = ["assembling-machine", "furnace", "rocket-silo"];
pub const CHESTS: [&str; 5] =
    ["container", "logistic-container", "linked-container", "infinity-container", "temporary-container"];

/// The repository root: `$TASTORIO_ROOT` if set, else the crate directory.
pub fn repo_root() -> PathBuf {
    std::env::var_os("TASTORIO_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

/// The base-profile dump for the Factorio version pinned in `resources.lock.json`.
pub fn default_dump_path() -> Result<PathBuf> {
    let root = repo_root();
    let lock_path = root.join("resources.lock.json");
    let lock: Value = serde_json::from_str(
        &std::fs::read_to_string(&lock_path).with_context(|| format!("reading {}", lock_path.display()))?,
    )?;
    let version = lock["factorio_version"].as_str().ok_or_else(|| anyhow!("resources.lock.json has no factorio_version"))?;
    Ok(root.join("resources").join(version).join("derived/base/write-data/script-output/data-raw-dump.json"))
}

/// An energy string such as `4MJ` in megajoules (0 for missing).
pub fn energy_mj(text: Option<&str>) -> Result<f64> {
    let Some(text) = text.filter(|t| !t.is_empty()) else { return Ok(0.0) };
    let bad = || anyhow!("unrecognised energy value {text:?}");
    let body = text.strip_suffix('J').ok_or_else(bad)?;
    let (body, scale) = match body.chars().last() {
        Some('k') => (&body[..body.len() - 1], 1e3),
        Some('M') => (&body[..body.len() - 1], 1e6),
        Some('G') => (&body[..body.len() - 1], 1e9),
        Some('T') => (&body[..body.len() - 1], 1e12),
        Some('P') => (&body[..body.len() - 1], 1e15),
        _ => (body, 1.0),
    };
    let digits = body.trim_end();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return Err(bad());
    }
    let value: f64 = digits.parse().map_err(|_| bad())?;
    Ok(value * scale / 1e6)
}

fn num(value: &Value) -> Option<f64> {
    value.as_f64()
}

fn int(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| value.as_f64().map(|v| v as i64))
}

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

fn entries(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn parse_box(raw: Option<&Value>) -> Box2D {
    let corner = |v: &Value| -> Option<Point> {
        match v {
            Value::Array(xy) => Some(Point::new(num(xy.first()?)?, num(xy.get(1)?)?)),
            Value::Object(xy) => Some(Point::new(num(xy.get("x")?)?, num(xy.get("y")?)?)),
            _ => None,
        }
    };
    let parsed = raw.and_then(Value::as_array).and_then(|corners| {
        Some(Box2D { left_top: corner(corners.first()?)?, right_bottom: corner(corners.get(1)?)? })
    });
    parsed.unwrap_or(Box2D::EMPTY)
}

fn expected_amount(product: &Value) -> f64 {
    let mut amount = match product.get("amount").and_then(num) {
        Some(amount) => amount,
        None => {
            let min = product.get("amount_min").and_then(num).unwrap_or(0.0);
            let max = product.get("amount_max").and_then(num).unwrap_or(0.0);
            (min + max) / 2.0
        }
    };
    amount *= product
        .get("independent_probability")
        .or_else(|| product.get("probability"))
        .and_then(num)
        .unwrap_or(1.0);
    if let Some(shared) = product.get("shared_probability").filter(|s| s.as_object().is_some_and(|m| !m.is_empty())) {
        amount *= shared.get("max").and_then(num).unwrap_or(0.0) - shared.get("min").and_then(num).unwrap_or(0.0);
    }
    amount + product.get("extra_count_fraction").and_then(num).unwrap_or(0.0)
}

fn amounts(list: Option<&Value>) -> Vec<(String, f64)> {
    entries(list)
        .iter()
        .filter_map(|entry| Some((entry.get("name")?.as_str()?.to_owned(), expected_amount(entry))))
        .collect()
}

fn minable_results(minable: Option<&Map<String, Value>>) -> Vec<(String, f64)> {
    let Some(minable) = minable.filter(|m| !m.is_empty()) else { return Vec::new() };
    if minable.contains_key("results") {
        return amounts(minable.get("results"));
    }
    match minable.get("result").and_then(Value::as_str) {
        Some(result) => vec![(result.to_owned(), minable.get("count").and_then(num).unwrap_or(1.0))],
        None => Vec::new(),
    }
}

fn fuel_categories(prototype: &Map<String, Value>) -> Vec<String> {
    let truthy = |v: &&Value| v.as_object().is_some_and(|m| !m.is_empty());
    let source = prototype.get("energy_source").filter(truthy).or_else(|| prototype.get("burner").filter(truthy));
    match source {
        Some(source) if source.get("type").and_then(Value::as_str) == Some("burner") => match source.get("fuel_categories") {
            Some(categories) => strings(Some(categories)),
            None => vec!["chemical".to_owned()],
        },
        _ => Vec::new(),
    }
}

impl Prototypes {
    /// Build the typed view from a parsed dump.
    pub fn from_raw(raw: Value) -> Result<Self> {
        let groups = raw.as_object().ok_or_else(|| anyhow!("prototype dump is not an object"))?;
        let group = |kind: &str| groups.get(kind).and_then(Value::as_object);

        let mut recipes = FxHashMap::default();
        for (name, p) in group("recipe").ok_or_else(|| anyhow!("dump has no recipes"))? {
            recipes.insert(
                name.clone(),
                Recipe {
                    name: name.clone(),
                    categories: p.get("categories").map(|c| strings(Some(c))).unwrap_or_else(|| vec!["crafting".to_owned()]),
                    energy: p.get("energy_required").and_then(num).unwrap_or(0.5),
                    ingredients: amounts(p.get("ingredients")),
                    products: amounts(p.get("results")),
                    enabled: p.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                },
            );
        }

        let mut items = FxHashMap::default();
        for kind in ITEM_TYPES {
            for (name, p) in group(kind).into_iter().flatten() {
                items.insert(
                    name.clone(),
                    ItemProto {
                        name: name.clone(),
                        kind: kind.to_owned(),
                        stack_size: p.get("stack_size").and_then(int).ok_or_else(|| anyhow!("{name} has no stack_size"))?,
                        place_result: p.get("place_result").and_then(Value::as_str).map(str::to_owned),
                        fuel_value_mj: energy_mj(p.get("fuel_value").and_then(Value::as_str))?,
                        fuel_categories: strings(p.get("fuel_categories")),
                    },
                );
            }
        }

        let mut entities = FxHashMap::default();
        for (kind, group) in groups {
            if NOT_ENTITY_TYPES.contains(&kind.as_str()) {
                continue;
            }
            let Some(group) = group.as_object() else { continue };
            for (name, p) in group {
                let Some(p) = p.as_object() else { continue };
                if !["collision_box", "selection_box", "minable"].iter().any(|key| p.contains_key(*key)) {
                    continue;
                }
                let minable = p.get("minable").and_then(Value::as_object).filter(|m| !m.is_empty());
                entities.insert(
                    name.clone(),
                    EntityProto {
                        name: name.clone(),
                        kind: kind.clone(),
                        collision_box: parse_box(p.get("collision_box")),
                        selection_box: parse_box(p.get("selection_box")),
                        crafting_speed: p.get("crafting_speed").and_then(num),
                        mining_speed: p.get("mining_speed").and_then(num),
                        inventory_size: p.get("inventory_size").and_then(int),
                        fuel_categories: fuel_categories(p),
                        minable_time: minable.and_then(|m| m.get("mining_time")).and_then(num),
                        minable_results: minable_results(minable),
                    },
                );
            }
        }

        let mut technologies = FxHashMap::default();
        for (name, p) in group("technology").ok_or_else(|| anyhow!("dump has no technologies"))? {
            let unit = p.get("unit").and_then(Value::as_object);
            let unit_get = |key: &str| unit.and_then(|u| u.get(key));
            let ingredients = entries(unit_get("ingredients"))
                .iter()
                .filter_map(|i| match i {
                    Value::Object(i) => Some((i.get("name")?.as_str()?.to_owned(), int(i.get("amount")?)?)),
                    Value::Array(i) => Some((i.first()?.as_str()?.to_owned(), int(i.get(1)?)?)),
                    _ => None,
                })
                .collect();
            let unlocks_recipes = entries(p.get("effects"))
                .iter()
                .filter(|e| e.get("type").and_then(Value::as_str) == Some("unlock-recipe"))
                .filter_map(|e| e.get("recipe").and_then(Value::as_str).map(str::to_owned))
                .collect();
            technologies.insert(
                name.clone(),
                TechProto {
                    name: name.clone(),
                    prerequisites: strings(p.get("prerequisites")),
                    count: unit_get("count").and_then(int),
                    time: unit_get("time").and_then(num),
                    ingredients,
                    unlocks_recipes,
                    research_trigger: p.get("research_trigger").cloned(),
                },
            );
        }

        let c = groups
            .get("character")
            .and_then(|g| g.get("character"))
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("dump has no character prototype"))?;
        let field = |key: &str| c.get(key).and_then(num).ok_or_else(|| anyhow!("character has no {key}"));
        let character = CharacterProto {
            reach_distance: field("reach_distance")?,
            reach_resource_distance: field("reach_resource_distance")?,
            build_distance: field("build_distance")?,
            drop_item_distance: field("drop_item_distance")?,
            item_pickup_distance: field("item_pickup_distance")?,
            running_speed: field("running_speed")?,
            mining_speed: field("mining_speed")?,
            crafting_categories: strings(c.get("crafting_categories")),
            inventory_size: field("inventory_size")? as i64,
        };

        Ok(Prototypes { raw, recipes, items, entities, technologies, character })
    }

    /// Load the default dump (see [`default_dump_path`]).
    pub fn load() -> Result<Self> {
        Self::load_from(default_dump_path()?)
    }

    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_raw(serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?)
    }

    /// The default dump, loaded once per process (Python's `functools.cache`).
    pub fn shared() -> Result<&'static Prototypes> {
        static SHARED: OnceLock<std::result::Result<Prototypes, String>> = OnceLock::new();
        SHARED.get_or_init(|| Self::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
    }

    /// The entity an item places, if any.
    pub fn placed_entity(&self, item_name: &str) -> Option<&EntityProto> {
        self.entities.get(self.items.get(item_name)?.place_result.as_deref()?)
    }

    pub fn handcraftable(&self, recipe_name: &str) -> bool {
        self.recipes
            .get(recipe_name)
            .is_some_and(|r| r.categories.iter().any(|c| self.character.crafting_categories.contains(c)))
    }

    /// The `defines.inventory.*` for a logical role ("fuel", "input", "output", "chest", "modules", "ammo",
    /// "wreck", "burnt_result") on an entity, or None if the entity has no such inventory.
    pub fn inventory_slot_for(&self, entity_name: &str, role: &str) -> Result<Option<String>> {
        let entity = self.entities.get(entity_name).ok_or_else(|| anyhow!("unknown entity {entity_name:?}"))?;
        let name = match role {
            "fuel" | "burnt_result" => (!entity.fuel_categories.is_empty()).then_some(role),
            _ => role_inventory(role, &entity.kind).ok_or_else(|| anyhow!("unknown inventory role {role:?}"))?,
        };
        Ok(name.map(|n| format!("defines.inventory.{n}")))
    }

    /// The raw prototype table for an entity (`raw[type][name]`).
    pub fn raw_entity(&self, entity_name: &str) -> Option<&Value> {
        let entity = self.entities.get(entity_name)?;
        self.raw.get(&entity.kind)?.get(entity_name)
    }

    /// Where a mining drill drops its output, relative to its centre when facing north.
    pub fn vector_to_place_result(&self, entity_name: &str) -> Option<Point> {
        let v = self.raw_entity(entity_name)?.get("vector_to_place_result")?.as_array()?;
        Some(Point::new(num(v.first()?)?, num(v.get(1)?)?))
    }

    /// An electric pole's supply-area half-width.
    pub fn supply_area_distance(&self, entity_name: &str) -> Option<f64> {
        self.raw_entity(entity_name)?.get("supply_area_distance").and_then(num)
    }
}

/// `INVENTORY_ROLES[role].get(entity_type)`: `None` for an unknown role, `Some(None)` when the type lacks it.
fn role_inventory(role: &str, kind: &str) -> Option<Option<&'static str>> {
    let crafter = CRAFTERS.contains(&kind);
    let chest = CHESTS.contains(&kind);
    let vehicle = || match kind {
        "car" => Some("car_trunk"),
        "spider-vehicle" => Some("spider_trunk"),
        "cargo-wagon" => Some("cargo_wagon"),
        _ => None,
    };
    Some(match role {
        "input" => match kind {
            _ if crafter => Some("crafter_input"),
            _ if chest => Some("chest"),
            "lab" => Some("lab_input"),
            "ammo-turret" => Some("turret_ammo"),
            "artillery-turret" => Some("artillery_turret_ammo"),
            _ => vehicle(),
        },
        "output" => match kind {
            _ if crafter => Some("crafter_output"),
            _ if chest => Some("chest"),
            _ => vehicle(),
        },
        "chest" => if chest { Some("chest") } else { vehicle() },
        "wreck" => chest.then_some("chest"),
        "modules" => match kind {
            _ if crafter => Some("crafter_modules"),
            "lab" => Some("lab_modules"),
            "mining-drill" => Some("mining_drill_modules"),
            "beacon" => Some("beacon_modules"),
            _ => None,
        },
        "ammo" => match kind {
            "ammo-turret" => Some("turret_ammo"),
            "car" => Some("car_ammo"),
            "spider-vehicle" => Some("spider_ammo"),
            "artillery-turret" => Some("artillery_turret_ammo"),
            "artillery-wagon" => Some("artillery_wagon_ammo"),
            _ => None,
        },
        _ => return None,
    })
}

/// Free-function forms of the lookups.
pub fn placed_entity<'a>(prototypes: &'a Prototypes, item_name: &str) -> Option<&'a EntityProto> {
    prototypes.placed_entity(item_name)
}

pub fn handcraftable(prototypes: &Prototypes, recipe_name: &str) -> bool {
    prototypes.handcraftable(recipe_name)
}

pub fn inventory_slot_for(prototypes: &Prototypes, entity_name: &str, role: &str) -> Result<Option<String>> {
    prototypes.inventory_slot_for(entity_name, role)
}

pub fn vector_to_place_result(prototypes: &Prototypes, entity_name: &str) -> Option<Point> {
    prototypes.vector_to_place_result(entity_name)
}

pub fn supply_area_distance(prototypes: &Prototypes, entity_name: &str) -> Option<f64> {
    prototypes.supply_area_distance(entity_name)
}

/// Fails unless `role` is one of the logical inventory roles.
pub fn check_role(role: &str) -> Result<()> {
    if matches!(role, "fuel" | "burnt_result") || role_inventory(role, "").is_some() {
        Ok(())
    } else {
        bail!("unknown inventory role {role:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn protos() -> Option<&'static Prototypes> {
        match Prototypes::shared() {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("skipping: {e}");
                None
            }
        }
    }

    #[test]
    fn energy_parsing() {
        assert_eq!(energy_mj(Some("4MJ")).unwrap(), 4.0);
        assert_eq!(energy_mj(Some("150kJ")).unwrap(), 0.15);
        assert_eq!(energy_mj(Some("2.5GJ")).unwrap(), 2500.0);
        assert_eq!(energy_mj(None).unwrap(), 0.0);
        assert!(energy_mj(Some("4MW")).is_err());
    }

    #[test]
    fn loads_real_dump() {
        let Some(p) = protos() else { return };
        assert_eq!((p.entities.len(), p.items.len(), p.recipes.len(), p.technologies.len()), (348, 253, 442, 197));
        assert_eq!(p.entities["iron-ore"].minable_time, Some(1.0));
        assert_eq!(p.character.mining_speed, 0.5);
        assert_eq!(p.character.reach_distance, 10.0);
        let furnace = &p.entities["stone-furnace"];
        assert_eq!(furnace.kind, "furnace");
        assert_eq!(furnace.collision_box, Box2D::new(-0.7, -0.7, 0.7, 0.7));
        assert_eq!(furnace.selection_box, Box2D::new(-0.8, -1.0, 0.8, 1.0));
        assert_eq!(furnace.crafting_speed, Some(1.0));
        assert_eq!(furnace.fuel_categories, vec!["chemical"]);
        assert_eq!(furnace.minable_results, vec![("stone-furnace".to_owned(), 1.0)]);
        let coal = &p.items["coal"];
        assert_eq!((coal.stack_size, coal.fuel_value_mj), (50, 4.0));
        let gear = &p.recipes["iron-gear-wheel"];
        assert_eq!(gear.ingredients, vec![("iron-plate".to_owned(), 2.0)]);
        assert!(gear.enabled);
        let axe = &p.technologies["steel-axe"];
        assert_eq!(axe.prerequisites, vec!["steel-processing"]);
        assert_eq!(axe.count, None);
        assert!(axe.research_trigger.is_some());
        assert_eq!(p.entities["huge-rock"].minable_results, vec![("stone".to_owned(), 37.0), ("coal".to_owned(), 37.0)]);
    }

    #[test]
    fn lookups() {
        let Some(p) = protos() else { return };
        assert_eq!(p.placed_entity("stone-furnace").map(|e| e.name.as_str()), Some("stone-furnace"));
        assert!(p.placed_entity("iron-plate").is_none());
        assert!(p.handcraftable("iron-gear-wheel"));
        assert!(!p.handcraftable("iron-plate"));
        let slot = |e: &str, r: &str| p.inventory_slot_for(e, r).unwrap();
        assert_eq!(slot("stone-furnace", "fuel").as_deref(), Some("defines.inventory.fuel"));
        assert_eq!(slot("stone-furnace", "input").as_deref(), Some("defines.inventory.crafter_input"));
        assert_eq!(slot("wooden-chest", "input").as_deref(), Some("defines.inventory.chest"));
        assert_eq!(slot("lab", "input").as_deref(), Some("defines.inventory.lab_input"));
        assert_eq!(slot("lab", "output"), None);
        assert_eq!(slot("wooden-chest", "fuel"), None);
        assert!(p.inventory_slot_for("wooden-chest", "bogus").is_err());
        assert!(p.inventory_slot_for("no-such-entity", "fuel").is_err());
        assert_eq!(p.vector_to_place_result("burner-mining-drill"), Some(Point::new(-0.35, -1.3)));
        assert_eq!(p.supply_area_distance("small-electric-pole"), Some(2.5));
        assert!(check_role("wreck").is_ok() && check_role("bogus").is_err());
    }
}
