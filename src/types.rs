//! Shared core types, with JSON shapes matching the files the crate reads and writes:
//! plans (`plans/*.json`), seed maps (`runs/corpus/seed-*.json`), and bench reports (`runs/corpus/*.json`).

use std::collections::BTreeMap;
use std::fmt;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------

/// A map position in tiles (y points south). Serialised as `{"x": .., "y": ..}` like the seed map.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn dist(self, other: Point) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

impl From<(f64, f64)> for Point {
    fn from((x, y): (f64, f64)) -> Self {
        Self { x, y }
    }
}

/// An integer tile coordinate: the tile whose left-top corner is `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Tile {
    pub x: i32,
    pub y: i32,
}

impl Tile {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// The tile containing `point`.
    pub fn containing(point: Point) -> Self {
        Self { x: point.x.floor() as i32, y: point.y.floor() as i32 }
    }

    pub fn centre(self) -> Point {
        Point::new(self.x as f64 + 0.5, self.y as f64 + 0.5)
    }
}

/// An axis-aligned box from `left_top` to `right_bottom`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Box2D {
    pub left_top: Point,
    pub right_bottom: Point,
}

impl Box2D {
    pub const EMPTY: Box2D = Box2D::new(0.0, 0.0, 0.0, 0.0);

    pub const fn new(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self { left_top: Point::new(left, top), right_bottom: Point::new(right, bottom) }
    }
}

/// A cardinal entity direction (the only ones placement code uses). Steps carry the full 8-way set as strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    #[default]
    North,
    East,
    South,
    West,
}

impl Direction {
    pub const ALL: [Direction; 4] = [Direction::North, Direction::East, Direction::South, Direction::West];

    /// Clockwise quarter turns from north.
    pub fn quarter_turns(self) -> u8 {
        self as u8
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Direction::North => "north",
            Direction::East => "east",
            Direction::South => "south",
            Direction::West => "west",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.as_str() == text)
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Plan IR
// ---------------------------------------------------------------------------------------------------------------

/// Step kinds (`steps.FIELDS`). Serialised in snake_case, e.g. `cancel_craft`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    Walk,
    Mine,
    Craft,
    CancelCraft,
    Build,
    Put,
    Take,
    Rotate,
    Recipe,
    Tech,
    Limit,
    Priority,
    Filter,
    Drop,
    Pick,
    Wait,
    Launch,
    Enter,
    Drive,
    Equip,
    Shoot,
    Throw,
    Send,
    NeverIdle,
    KeepWalking,
    KeepOnPath,
    KeepCrafting,
    Pause,
    Save,
    Speed,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// One plan step. Only `kind` plus non-default fields are serialised, in field order.
/// Enumerated string fields (`direction`, `inventory`, priorities, `acceleration`, `steering`) stay strings so
/// that `steps.rs` can validate them against its allow-lists and report readable errors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub kind: StepKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tech: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub reverse: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_priority: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_priority: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticks: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceleration: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steering: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub walk_towards: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_order: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub wait_for: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cancel: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub all: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub split: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
}

impl Step {
    /// A step of `kind` with every other field at its default.
    pub fn new(kind: StepKind) -> Self {
        Self {
            kind,
            x: None,
            y: None,
            item: None,
            recipe: None,
            tech: None,
            amount: None,
            direction: None,
            inventory: None,
            reverse: false,
            input_priority: None,
            output_priority: None,
            slot: None,
            ticks: None,
            acceleration: None,
            steering: None,
            name: None,
            speed: None,
            walk_towards: false,
            no_order: false,
            wait_for: false,
            cancel: false,
            all: false,
            split: false,
            comment: None,
        }
    }

    pub fn position(&self) -> Option<Point> {
        Some(Point::new(self.x?, self.y?))
    }
}

/// A plan file. `seed` and `map_gen_settings` are always written (as `null` when absent), like `Plan.to_dict`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub goal: String,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub map_gen_settings: Option<Value>,
    #[serde(default)]
    pub steps: Vec<Step>,
}

// ---------------------------------------------------------------------------------------------------------------
// Seed map (runs/corpus/seed-*.json, written by headless::inspect_seed)
// ---------------------------------------------------------------------------------------------------------------

/// Factorio's `table_to_json` writes an empty table as `[]`, so accept either a list or a map.
fn lenient_list<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ListOrMap<T> {
        List(Vec<T>),
        Map(BTreeMap<String, T>),
    }
    Ok(match Option::<ListOrMap<T>>::deserialize(deserializer)? {
        None => Vec::new(),
        Some(ListOrMap::List(list)) => list,
        Some(ListOrMap::Map(map)) => map.into_values().collect(),
    })
}

/// Item counts that may arrive as `{}` or `[]` (empty).
fn lenient_counts<'de, D>(deserializer: D) -> Result<BTreeMap<String, i64>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Option::<Value>::deserialize(deserializer)? {
        Some(Value::Object(map)) => map.into_iter().filter_map(|(k, v)| Some((k, v.as_i64()?))).collect(),
        _ => BTreeMap::new(),
    })
}

fn default_resource_amount() -> i64 {
    1000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceEntry {
    pub name: String,
    pub x: f64,
    pub y: f64,
    #[serde(default = "default_resource_amount")]
    pub amount: i64,
}

/// A rock, tree, or cliff: entity name and centre position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedPosition {
    pub name: String,
    pub x: f64,
    pub y: f64,
}

/// A water tile by its left-top tile position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterTile {
    pub name: String,
    pub x: i32,
    pub y: i32,
}

/// A crash-site container and its loot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrashSiteEntry {
    pub name: String,
    pub x: f64,
    pub y: f64,
    #[serde(default, deserialize_with = "lenient_counts")]
    pub items: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchBBox {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearestToSpawn {
    pub x: f64,
    pub y: f64,
    pub distance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourcePatch {
    pub name: String,
    pub tile_count: i64,
    pub total_amount: i64,
    pub centroid: Point,
    pub bbox: PatchBBox,
    pub nearest_to_spawn: NearestToSpawn,
}

/// The water tile (left-top position) whose centre is closest to spawn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearestWater {
    pub x: i32,
    pub y: i32,
    pub distance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedMap {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub map_exchange_string: Option<String>,
    #[serde(default)]
    pub radius: Option<f64>,
    pub spawn: Point,
    #[serde(default, deserialize_with = "lenient_list")]
    pub resources: Vec<ResourceEntry>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub rocks: Vec<NamedPosition>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub trees: Vec<NamedPosition>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub cliffs: Vec<NamedPosition>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub water_tiles: Vec<WaterTile>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub crash_site: Vec<CrashSiteEntry>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub crash_site_debris: Vec<NamedPosition>,
    #[serde(default, deserialize_with = "lenient_list")]
    pub resource_patches: Vec<ResourcePatch>,
    #[serde(default)]
    pub nearest_water: Option<NearestWater>,
}

// ---------------------------------------------------------------------------------------------------------------
// Prototypes (from data-raw-dump.json)
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    pub name: String,
    pub categories: Vec<String>,
    pub energy: f64,
    pub ingredients: Vec<(String, f64)>,
    pub products: Vec<(String, f64)>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ItemProto {
    pub name: String,
    /// Prototype type, e.g. `item`, `ammo`, `gun`.
    pub kind: String,
    pub stack_size: i64,
    pub place_result: Option<String>,
    pub fuel_value_mj: f64,
    pub fuel_categories: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EntityProto {
    pub name: String,
    /// Prototype type, e.g. `mining-drill`, `furnace`.
    pub kind: String,
    pub collision_box: Box2D,
    pub selection_box: Box2D,
    pub crafting_speed: Option<f64>,
    pub mining_speed: Option<f64>,
    pub inventory_size: Option<i64>,
    pub fuel_categories: Vec<String>,
    pub minable_time: Option<f64>,
    pub minable_results: Vec<(String, f64)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TechProto {
    pub name: String,
    pub prerequisites: Vec<String>,
    /// None for formula-priced (infinite) or trigger technologies.
    pub count: Option<i64>,
    pub time: Option<f64>,
    pub ingredients: Vec<(String, i64)>,
    pub unlocks_recipes: Vec<String>,
    pub research_trigger: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CharacterProto {
    pub reach_distance: f64,
    pub reach_resource_distance: f64,
    pub build_distance: f64,
    pub drop_item_distance: f64,
    pub item_pickup_distance: f64,
    pub running_speed: f64,
    pub mining_speed: f64,
    pub crafting_categories: Vec<String>,
    pub inventory_size: i64,
}

/// Typed view of the prototype dump. `raw` keeps the full dump for one-off lookups
/// (e.g. `vector_to_place_result`, `supply_area_distance`).
#[derive(Debug, Clone)]
pub struct Prototypes {
    pub raw: Value,
    pub recipes: FxHashMap<String, Recipe>,
    pub items: FxHashMap<String, ItemProto>,
    pub entities: FxHashMap<String, EntityProto>,
    pub technologies: FxHashMap<String, TechProto>,
    pub character: CharacterProto,
}

// ---------------------------------------------------------------------------------------------------------------
// Sites
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct DrillFurnaceSlot {
    pub drill: Point,
    pub furnace: Point,
    pub direction: Direction,
    pub stand: Point,
    pub distance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DrillSlot {
    pub drill: Point,
    pub stand: Point,
    pub distance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wreck {
    pub name: String,
    pub position: Point,
    pub items: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, Default)]
pub struct Sites {
    pub seed: Option<u64>,
    pub spawn: Point,
    pub map_exchange_string: Option<String>,
    pub huge_rocks: Vec<Point>,
    pub trees: Vec<Point>,
    pub iron_slots: Vec<DrillFurnaceSlot>,
    pub copper_slots: Vec<DrillFurnaceSlot>,
    pub stone_slots: Vec<DrillFurnaceSlot>,
    pub coal_slots: Vec<DrillSlot>,
    /// Centre of the water tile closest to spawn.
    pub nearest_water: Option<Point>,
    pub wrecks: Vec<Wreck>,
    /// No building here.
    pub blocked: rustc_hash::FxHashSet<Tile>,
    /// The character cannot stand here.
    pub walk_blocked: rustc_hash::FxHashSet<Tile>,
}

// ---------------------------------------------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct EntityPlacement {
    pub item: String,
    pub position: Point,
    pub direction: Option<Direction>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PowerLabBlock {
    pub pump: EntityPlacement,
    pub boiler: EntityPlacement,
    pub engine: EntityPlacement,
    pub poles: Vec<EntityPlacement>,
    pub labs: Vec<EntityPlacement>,
    pub assemblers: Vec<EntityPlacement>,
    pub stand: Point,
    pub distance: f64,
}

impl PowerLabBlock {
    /// Every placement in build order: pump, boiler, engine, poles, labs, assemblers.
    pub fn entities(&self) -> impl Iterator<Item = &EntityPlacement> {
        [&self.pump, &self.boiler, &self.engine]
            .into_iter()
            .chain(&self.poles)
            .chain(&self.labs)
            .chain(&self.assemblers)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoalLoop {
    pub drills: Vec<EntityPlacement>,
    pub stand: Point,
    pub distance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FurnaceRow {
    pub furnaces: Vec<EntityPlacement>,
    pub stand: Point,
}

// ---------------------------------------------------------------------------------------------------------------
// Validator
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub step_index: usize,
    pub severity: Severity,
    pub code: String,
    pub message: String,
}

// ---------------------------------------------------------------------------------------------------------------
// Headless run and bench
// ---------------------------------------------------------------------------------------------------------------

/// Parsed runner trace. Its summary is this struct serialised without `events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    pub completed: bool,
    /// "done" | "goal" | "stall", or None if the run had not finished.
    pub reason: Option<String>,
    pub final_tick: Option<i64>,
    pub steps_executed: usize,
    pub warnings: Vec<Value>,
    pub errors: Vec<Value>,
    pub final_position: Option<Value>,
    pub final_inventory: BTreeMap<String, i64>,
    #[serde(skip)]
    pub events: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedResult {
    pub seed: u64,
    /// "PASS" | "VALIDATED" | "FAIL:<stage>".
    pub status: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub est_ticks: Option<i64>,
    #[serde(default)]
    pub real_ticks: Option<i64>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub validation_warnings: usize,
    #[serde(default)]
    pub validation_errors: usize,
    #[serde(default)]
    pub headless_warnings: usize,
    #[serde(default)]
    pub headless_errors: usize,
    #[serde(default)]
    pub wall_seconds: f64,
}

impl SeedResult {
    pub fn new(seed: u64, status: impl Into<String>) -> Self {
        Self {
            seed,
            status: status.into(),
            reason: String::new(),
            detail: String::new(),
            est_ticks: None,
            real_ticks: None,
            steps: None,
            validation_warnings: 0,
            validation_errors: 0,
            headless_warnings: 0,
            headless_errors: 0,
            wall_seconds: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchSummary {
    pub total: usize,
    pub passed: usize,
    pub validated_only: usize,
    pub median_ticks: Option<f64>,
    pub min_ticks: Option<i64>,
    pub max_ticks: Option<i64>,
    /// Passes finishing under the report's `target_ticks`.
    #[serde(alias = "under_12m")]
    pub under_target: usize,
    /// "<stage>/<reason>" -> count, sorted by key.
    pub failures: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    /// The benchmarked goal's CLI name; reports without one are Steel Axe% reports.
    #[serde(default = "steel_axe_goal")]
    pub goal: String,
    pub beam_width: usize,
    pub max_ticks: i64,
    /// Pass time counted by `BenchSummary.under_target`.
    #[serde(default = "steel_axe_target_ticks")]
    pub target_ticks: i64,
    pub skip_headless: bool,
    pub summary: BenchSummary,
    pub results: Vec<SeedResult>,
}

fn steel_axe_goal() -> String {
    "steel-axe".into()
}

fn steel_axe_target_ticks() -> i64 {
    12 * 3600
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_round_trip_omits_defaults() {
        let text = r#"{"kind":"take","x":-17.140625,"y":-0.58203125,"item":"iron-plate","amount":2,"inventory":"chest","comment":"Loot"}"#;
        let step: Step = serde_json::from_str(text).unwrap();
        assert_eq!(step.kind, StepKind::Take);
        assert_eq!(serde_json::to_string(&step).unwrap(), text);
    }

    #[test]
    fn step_kind_snake_case() {
        assert_eq!(serde_json::to_string(&StepKind::CancelCraft).unwrap(), r#""cancel_craft""#);
        assert_eq!(serde_json::to_string(&Step::new(StepKind::NeverIdle)).unwrap(), r#"{"kind":"never_idle"}"#);
    }

    #[test]
    fn direction_lowercase() {
        assert_eq!(serde_json::to_string(&Direction::West).unwrap(), r#""west""#);
        assert_eq!(Direction::parse("south"), Some(Direction::South));
    }

    #[test]
    fn seed_map_accepts_empty_tables() {
        let text = r#"{"seed":1,"spawn":{"x":0,"y":0},"cliffs":{},"crash_site":[{"name":"w","x":1,"y":2,"items":[]}]}"#;
        let map: SeedMap = serde_json::from_str(text).unwrap();
        assert!(map.cliffs.is_empty());
        assert!(map.crash_site[0].items.is_empty());
    }

    fn fixture(path: &str) -> Option<String> {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).ok()
    }

    #[test]
    fn corpus_seed_map_parses() {
        let Some(text) = fixture("runs/corpus/seed-346705522.json") else { return };
        let map: SeedMap = serde_json::from_str(&text).unwrap();
        assert_eq!(map.seed, Some(346705522));
        assert!(!map.resources.is_empty() && !map.water_tiles.is_empty() && !map.crash_site.is_empty());
        assert!(map.nearest_water.is_some());
    }

    #[test]
    fn milestone_plan_round_trips_steps() {
        let Some(text) = fixture("plans/milestone1-steel-axe.json") else { return };
        let raw: Value = serde_json::from_str(&text).unwrap();
        let plan: Plan = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(plan.seed, Some(346705522));
        for (step, original) in plan.steps.iter().zip(raw["steps"].as_array().unwrap()) {
            assert_eq!(&serde_json::to_value(step).unwrap(), original);
        }
    }
}

