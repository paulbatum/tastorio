//! Compile plans to FTG-format `steps.lua`, package them as a runner mod, zip and install it, and parse the runner's
//! trace.
//!
//! Headless runs live in `headless.rs`. `emit_steps_lua` writes
//! `step[n] = {n, "<action>", <positional args>, <modifiers>}` lines ending in `{"break"}`. Two runners execute
//! them: `ftg` (mods/ftg-runner/, needs a player; `mine` position 4 is a tick count, 1000 meaning "All") and
//! `tastorio` (mods/tastorio-runner/, headless with a trace; `mine` position 4 is a tick limit and `amount = n`
//! counts operations).

use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

use crate::prototypes::repo_root;
use crate::steps::{kind_name, pyjson};
use crate::types::{Box2D, Plan, Point, Prototypes, RunResult, Step, StepKind};

pub const FTG_FILES: [&str; 5] = ["control.lua", "goals.lua", "settings.lua", "locale/en/locale.cfg", "LICENSE"];
pub const FTG_GOALS: [&str; 4] = ["Any%", "Steel Axe", "Getting On Track Like A Pro", "Supply challenge"];
pub const FTG_MINE_ALL: i64 = 1000;
pub const WSL_USERS_DIR: &str = "/mnt/c/Users";
const LUA_MODIFIERS: [&str; 5] = ["cancel", "no_order", "wait_for", "walk_towards", "all"];
const DEFAULT_SLOT: &str = "defines.inventory.chest";
/// The entity name FTG's `build` step takes for the `rail` item.
const FTG_RAIL: &str = "straight-rail";

/// Which runner mod executes the exported steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunnerKind {
    /// The vendored FTG runtime: for playing in the GUI and sharing.
    #[default]
    Ftg,
    /// The headless-capable runner that writes a trace.
    Tastorio,
}

impl RunnerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RunnerKind::Ftg => "ftg",
            RunnerKind::Tastorio => "tastorio",
        }
    }

    /// The runner's source mod directory.
    pub fn source_dir(self) -> PathBuf {
        repo_root().join("mods").join(match self {
            RunnerKind::Ftg => "ftg-runner",
            RunnerKind::Tastorio => "tastorio-runner",
        })
    }
}

impl FromStr for RunnerKind {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "ftg" => Ok(RunnerKind::Ftg),
            "tastorio" => Ok(RunnerKind::Tastorio),
            _ => bail!("unknown runner {text:?}; expected one of ['ftg', 'tastorio']"),
        }
    }
}

impl fmt::Display for RunnerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A Lua value as the exporter writes it.
#[derive(Debug, Clone, PartialEq)]
pub enum Lua {
    /// Source emitted verbatim, such as `defines.direction.north`.
    Raw(String),
    Nil,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Pos(Option<(f64, f64)>),
}

/// A Lua number: `math.huge` for infinity, integers without a fraction, else the shortest round-trip float (see `pyjson::float_repr`).
pub fn lua_number(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "math.huge".into() } else { "-math.huge".into() };
    }
    if value.fract() == 0.0 {
        return format!("{}", value as i64);
    }
    pyjson::float_repr(value)
}

pub fn lua_string(text: &str) -> String {
    let escaped = text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r");
    format!("\"{escaped}\"")
}

impl fmt::Display for Lua {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Lua::Raw(source) => f.write_str(source),
            Lua::Nil | Lua::Pos(None) => f.write_str("nil"),
            Lua::Bool(b) => f.write_str(if *b { "true" } else { "false" }),
            Lua::Int(i) => write!(f, "{i}"),
            Lua::Num(n) => f.write_str(&lua_number(*n)),
            Lua::Str(s) => f.write_str(&lua_string(s)),
            Lua::Pos(Some((x, y))) => write!(f, "{{{}, {}}}", lua_number(*x), lua_number(*y)),
        }
    }
}

fn opt_str(value: Option<&str>) -> Lua {
    value.map_or(Lua::Nil, |s| Lua::Str(s.to_owned()))
}

/// `value`, or `default` when it is missing or empty.
fn or_str<'a>(value: &'a Option<String>, default: &'a str) -> &'a str {
    value.as_deref().filter(|s| !s.is_empty()).unwrap_or(default)
}

/// `value`, or `default` when it is missing or zero.
fn or_int(value: Option<i64>, default: i64) -> i64 {
    value.filter(|&v| v != 0).unwrap_or(default)
}

fn rotate(b: Box2D, direction: Option<&str>) -> Box2D {
    let turns = match direction.unwrap_or("north") {
        "east" => 1,
        "south" => 2,
        "west" => 3,
        _ => 0,
    };
    let mut corners = [(b.left_top.x, b.left_top.y), (b.right_bottom.x, b.right_bottom.y)];
    for _ in 0..turns {
        corners = corners.map(|(x, y)| (-y, x));
    }
    let [(x0, y0), (x1, y1)] = corners;
    Box2D::new(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))
}

fn contains(b: Box2D, centre: (f64, f64), point: (f64, f64)) -> bool {
    b.left_top.x + centre.0 <= point.0
        && point.0 <= b.right_bottom.x + centre.0
        && b.left_top.y + centre.1 <= point.1
        && point.1 <= b.right_bottom.y + centre.1
}

type Placed = (Option<(f64, f64)>, String, Option<String>);
/// Positional Lua arguments and extra named fields.
type Args = (Vec<Lua>, Vec<(&'static str, Lua)>);

struct Emitter<'a> {
    p: &'a Prototypes,
    runner: RunnerKind,
    /// position -> (entity, direction), in insertion order.
    placed: Vec<Placed>,
}

impl Emitter<'_> {
    fn entity_at(&self, position: Option<(f64, f64)>) -> Option<&str> {
        if let Some((_, name, _)) = self.placed.iter().find(|(spot, _, _)| *spot == position) {
            return Some(name);
        }
        let position = position?;
        self.placed.iter().find_map(|(spot, name, direction)| {
            let spot = (*spot)?;
            let selection = self.p.entities.get(name)?.selection_box;
            contains(rotate(selection, direction.as_deref()), spot, position).then_some(name.as_str())
        })
    }

    fn slot(&self, step: &Step, roles: &[Option<&str>]) -> Result<Lua> {
        if let Some(entity) = self.entity_at(pos(step)) {
            let explicit = [step.inventory.as_deref().filter(|s| !s.is_empty())];
            let roles = if explicit[0].is_some() { &explicit[..] } else { roles };
            for role in roles.iter().flatten() {
                if let Some(slot) = self.p.inventory_slot_for(entity, role)? {
                    return Ok(Lua::Raw(slot));
                }
            }
        }
        Ok(Lua::Raw(DEFAULT_SLOT.into()))
    }

    fn item<'s>(&self, step: &'s Step) -> Result<(&'s str, &crate::types::ItemProto)> {
        let name = step.item.as_deref().ok_or_else(|| anyhow!("{} step has no item", kind_name(step.kind)))?;
        let item = self.p.items.get(name).ok_or_else(|| anyhow!("unknown item {name:?}"))?;
        Ok((name, item))
    }

    /// Positional arguments after the action name, and extra named fields.
    fn args(&mut self, step: &Step) -> Result<Args> {
        use StepKind::*;
        let position = pos(step);
        let at = Lua::Pos(position);
        Ok(match step.kind {
            Walk | Launch => (vec![at], vec![]),
            Mine => {
                let building = self.placed.iter().position(|(spot, _, _)| *spot == position).map(|i| self.placed.remove(i));
                match self.runner {
                    RunnerKind::Ftg => {
                        let ticks = match step.ticks {
                            Some(ticks) => ticks,
                            None => self.ftg_mine_ticks(step, building.is_some())?,
                        };
                        (vec![at, Lua::Int(ticks)], vec![])
                    }
                    RunnerKind::Tastorio => match (step.ticks, step.amount) {
                        (Some(ticks), None) => (vec![at, Lua::Int(ticks)], vec![]),
                        (ticks, amount) => (
                            vec![at, ticks.map_or(Lua::Num(f64::INFINITY), Lua::Int)],
                            vec![("amount", Lua::Int(or_int(amount, 1)))],
                        ),
                    },
                }
            }
            Craft | CancelCraft => (vec![Lua::Int(or_int(step.amount, -1)), opt_str(step.recipe.as_deref())], vec![]),
            Build => {
                if let Some(entity) = step.item.as_deref().and_then(|item| self.p.placed_entity(item)) {
                    let entry = (position, entity.name.clone(), step.direction.clone());
                    match self.placed.iter_mut().find(|(spot, _, _)| *spot == position) {
                        Some(existing) => *existing = entry,
                        None => self.placed.push(entry),
                    }
                }
                let direction = Lua::Raw(format!("defines.direction.{}", or_str(&step.direction, "north")));
                // FTG's build handler takes rails by entity name and maps `straight-rail` back to the `rail` item.
                let item = match (self.runner, step.item.as_deref()) {
                    (RunnerKind::Ftg, Some("rail")) => Some(FTG_RAIL),
                    (_, item) => item,
                };
                (vec![at, opt_str(item), direction], vec![])
            }
            Put => {
                let (name, item) = self.item(step)?;
                let fuel = (!item.fuel_categories.is_empty()).then_some("fuel");
                let slot = self.slot(step, &[fuel, Some("input"), Some("chest")])?;
                (vec![at, Lua::Str(name.into()), Lua::Int(or_int(step.amount, -1)), slot], vec![])
            }
            Take => {
                let slot = self.slot(step, &[Some("output"), Some("chest")])?;
                (vec![at, opt_str(step.item.as_deref()), Lua::Int(or_int(step.amount, -1)), slot], vec![])
            }
            Rotate => (vec![at, Lua::Bool(step.reverse)], vec![]),
            Recipe => (vec![at, opt_str(step.recipe.as_deref())], vec![]),
            Tech => (vec![opt_str(step.tech.as_deref())], vec![]),
            Limit => (vec![at, Lua::Int(step.amount.unwrap_or(-1)), self.slot(step, &[Some("chest")])?], vec![]),
            Priority => (
                vec![
                    at,
                    Lua::Str(or_str(&step.input_priority, "none").into()),
                    Lua::Str(or_str(&step.output_priority, "none").into()),
                ],
                vec![],
            ),
            Filter => {
                let kind = self.entity_at(position).and_then(|e| self.p.entities.get(e)).map(|e| e.kind.as_str());
                let kind = kind.filter(|k| matches!(*k, "splitter" | "inserter")).unwrap_or("inventory");
                let item = Lua::Str(or_str(&step.item, "none").into());
                (vec![at, item, Lua::Int(or_int(step.slot, 1)), Lua::Str(kind.into())], vec![])
            }
            Drop | Throw => (vec![at, opt_str(step.item.as_deref())], vec![]),
            Pick | Wait => (vec![Lua::Int(or_int(step.ticks, 1))], vec![]),
            Drive => (
                vec![
                    Lua::Int(or_int(step.ticks, 1)),
                    Lua::Raw(format!("defines.riding.acceleration.{}", or_str(&step.acceleration, "nothing"))),
                    Lua::Raw(format!("defines.riding.direction.{}", or_str(&step.steering, "straight"))),
                ],
                vec![],
            ),
            Equip => {
                let (name, item) = self.item(step)?;
                let slot = match item.kind.as_str() {
                    "armor" => "Armor".to_owned(),
                    "gun" => format!("Weapon {}", or_int(step.slot, 1)),
                    _ => format!("Ammo {}", or_int(step.slot, 1)),
                };
                (vec![Lua::Int(step.amount.unwrap_or(-1)), Lua::Str(name.into()), Lua::Str(slot)], vec![])
            }
            Shoot => (vec![at, Lua::Int(or_int(step.ticks, 1))], vec![]),
            Send => (vec![at, step.amount.map_or(Lua::Nil, Lua::Int)], vec![]),
            Save => (vec![Lua::Str(or_str(&step.name, "tastorio").into())], vec![]),
            Speed => (vec![Lua::Num(step.speed.filter(|&s| s != 0.0).unwrap_or(1.0))], vec![]),
            Enter | NeverIdle | KeepWalking | KeepOnPath | KeepCrafting | Pause => (vec![], vec![]),
        })
    }

    /// Ticks to hand-mine `amount` ore, or FTG's "All" for buildings, trees and rocks (FTG advances when they are
    /// destroyed). A single operation counts as ore only when it targets a tile centre.
    fn ftg_mine_ticks(&self, step: &Step, building: bool) -> Result<i64> {
        let amount = or_int(step.amount, 1);
        let on_tile_centre = matches!((step.x, step.y), (Some(x), Some(y)) if x.rem_euclid(1.0) == 0.5 && y.rem_euclid(1.0) == 0.5);
        if building || (amount == 1 && !on_tile_centre) {
            return Ok(FTG_MINE_ALL);
        }
        let ore_time = self
            .p
            .entities
            .get("iron-ore")
            .and_then(|e| e.minable_time)
            .ok_or_else(|| anyhow!("iron-ore has no mining time"))?;
        // +2 ticks: 1 tick for mining_state setup + 1 tick for float completion in Factorio 2.1.
        Ok((amount as f64 * ore_time * 60.0 / self.p.character.mining_speed).ceil() as i64 + 2)
    }

    fn line(&mut self, n: usize, step: &Step) -> Result<String> {
        let (positional, mut named) = self.args(step)?;
        if let Some(comment) = step.comment.as_deref().filter(|c| !c.is_empty()) {
            named.push(("comment", Lua::Str(comment.into())));
        }
        for modifier in LUA_MODIFIERS {
            let set = match modifier {
                "cancel" => step.cancel,
                "no_order" => step.no_order,
                "wait_for" => step.wait_for,
                "walk_towards" => step.walk_towards,
                _ => step.all,
            };
            if set {
                named.push((modifier, Lua::Bool(true)));
            }
        }
        let mut parts = vec![n.to_string(), lua_string(action_name(step.kind))];
        parts.extend(positional.iter().map(Lua::to_string));
        parts.extend(named.iter().map(|(key, value)| format!("{key} = {value}")));
        Ok(format!("step[{n}] = {{{}}}", parts.join(", ")))
    }
}

fn pos(step: &Step) -> Option<(f64, f64)> {
    step.position().map(|Point { x, y }| (x, y))
}

/// The FTG action name for a kind (`cancel_craft` -> `cancel crafting`, ...).
pub fn action_name(kind: StepKind) -> &'static str {
    match kind {
        StepKind::CancelCraft => "cancel crafting",
        StepKind::NeverIdle => "never idle",
        StepKind::KeepWalking => "keep walking",
        StepKind::KeepOnPath => "keep on path",
        StepKind::KeepCrafting => "keep crafting",
        other => kind_name(other),
    }
}

/// The FTG-format steps.lua for `plan`. Inventories are resolved from the entities earlier steps built.
pub fn emit_steps_lua(plan: &Plan, prototypes: &Prototypes, runner: RunnerKind) -> Result<String> {
    let mut emitter = Emitter { p: prototypes, runner, placed: Vec::new() };
    let mut lines = vec!["local step = {}".to_owned(), String::new()];
    let mut n = 1usize;
    for (i, step) in plan.steps.iter().enumerate() {
        // Upstream FTG's on_player_mined_entity advances a `mine` step on the first mined ore,
        // so multi-ore mining (`amount > 1` with no explicit `ticks`) must expand into one step per ore.
        let split_count = match (runner, step.kind, step.ticks, step.amount) {
            (RunnerKind::Ftg, StepKind::Mine, None, Some(amount)) if amount > 1 => amount as usize,
            _ => 0,
        };
        if split_count > 0 {
            let mut one = step.clone();
            one.amount = Some(1);
            one.ticks = Some(FTG_MINE_ALL);
            for k in 1..=split_count {
                one.comment = step.comment.as_deref().filter(|c| !c.is_empty()).map(|c| format!("{c} ({k}/{split_count})"));
                lines.push(emitter.line(n, &one).with_context(|| format!("step {} ({k}/{split_count})", i + 1))?);
                n += 1;
            }
        } else {
            lines.push(emitter.line(n, step).with_context(|| format!("step {}", i + 1))?);
            n += 1;
        }
    }
    lines.push(format!("step[{n}] = {{\"break\"}}"));
    lines.extend(["", "return step", ""].map(String::from));
    Ok(lines.join("\n"))
}

/// The technology named by the goal ("automation" or "research automation"), if any.
pub fn goal_tech(plan: &Plan, prototypes: &Prototypes) -> Option<String> {
    let goal = plan.goal.trim();
    let name = goal.strip_prefix("research ").unwrap_or(goal).trim();
    prototypes.technologies.contains_key(name).then(|| name.to_owned())
}

/// The entity named by a `place <entity>` goal ("place locomotive"), if any.
pub fn goal_entity(plan: &Plan, prototypes: &Prototypes) -> Option<String> {
    let name = plan.goal.trim().strip_prefix("place ")?.trim();
    prototypes.entities.contains_key(name).then(|| name.to_owned())
}

/// The FTG goal matching the plan's goal; FTG's goals.lua errors on any other, so the rest run as Any%.
pub fn ftg_goal(plan: &Plan) -> &'static str {
    let goal = plan.goal.trim().to_lowercase();
    if matches!(goal.as_str(), "steel axe" | "steel-axe" | "research steel-axe") {
        return "Steel Axe";
    }
    if goal == "place locomotive" {
        return "Getting On Track Like A Pro";
    }
    FTG_GOALS.into_iter().find(|g| g.to_lowercase() == goal).unwrap_or("Any%")
}

/// Current UTC time as `YYYY-MM-DD HH:MM:SS`.
fn timestamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// variables.lua as FTG's GenerateScript::AddVariableFile writes it.
pub fn ftg_variables_lua(plan: &Plan, tas_name: &str, version: &str) -> String {
    let settings = [
        ("GOAL", Lua::Str(ftg_goal(plan).into())),
        ("LOGLEVEL", Lua::Int(1)),
        ("PRINT_SAVEGAME", Lua::Bool(true)),
        ("PRINT_TECH", Lua::Bool(true)),
        ("PRINT_COMMENT", Lua::Bool(true)),
    ];
    let mut out = String::from("--[[ GENERATED FILE - do not modify this file as it is controlled from the FTG GUI ]]\n\n");
    for (key, value) in settings {
        out += &format!("{key} = {value}\n");
    }
    out += "\nlocal tas_generator = {\n\tname = \"Tastorio\",\n";
    out += &format!("\tversion = {},\n\ttas = {{\n\t\tname = {},\n", lua_string(version), lua_string(tas_name));
    out += &format!("\t\ttimestamp = {},\n\t}},\n}}\n\nreturn tas_generator\n", lua_string(&timestamp()));
    out
}

/// Options for [`export_mod`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub mod_name: String,
    pub stall_ticks: i64,
    pub crash_site: bool,
    pub runner: RunnerKind,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { mod_name: "tastorio-run".into(), stall_ticks: 600, crash_site: true, runner: RunnerKind::Ftg }
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

fn write_file(path: &Path, text: &str) -> Result<()> {
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

fn copy_file(from: &Path, to: &Path) -> Result<()> {
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(from, to).with_context(|| format!("copying {} to {}", from.display(), to.display()))?;
    Ok(())
}

fn remove_dir_if_present(path: &Path) {
    let _ = std::fs::remove_dir_all(path);
}

/// Write the runner's mod with `plan` as its steps to `out_dir/<mod_name>` and return it.
pub fn export_mod(plan: &Plan, out_dir: impl AsRef<Path>, prototypes: &Prototypes, options: &ExportOptions) -> Result<PathBuf> {
    let mod_dir = out_dir.as_ref().join(&options.mod_name);
    remove_dir_if_present(&mod_dir);
    std::fs::create_dir_all(&mod_dir).with_context(|| format!("creating {}", mod_dir.display()))?;
    let mut info = read_json(&RunnerKind::Tastorio.source_dir().join("info.json"))?;
    let map = info.as_object_mut().ok_or_else(|| anyhow!("runner info.json is not an object"))?;
    map.insert("name".into(), Value::from(options.mod_name.clone()));
    map.insert("title".into(), Value::from(format!("Tastorio run: {}", plan.goal)));
    map.insert("description".into(), Value::from(format!("TAS for: {}", plan.goal)));
    write_file(&mod_dir.join("info.json"), &(pyjson::dumps_indent(&info, 2) + "\n"))?;
    let source = options.runner.source_dir();
    let variables = match options.runner {
        RunnerKind::Ftg => {
            for name in FTG_FILES {
                copy_file(&source.join(name), &mod_dir.join(name))?;
            }
            let version = info["version"].as_str().ok_or_else(|| anyhow!("runner info.json has no version"))?;
            ftg_variables_lua(plan, &options.mod_name, version)
        }
        RunnerKind::Tastorio => {
            copy_file(&source.join("control.lua"), &mod_dir.join("control.lua"))?;
            let mut settings = vec![
                ("GOAL", Lua::Str(plan.goal.clone())),
                ("GOAL_TECH", opt_str(goal_tech(plan, prototypes).as_deref())),
            ];
            // Only `place <entity>` goals write GOAL_ENTITY, so research goals export unchanged.
            if let Some(entity) = goal_entity(plan, prototypes) {
                settings.push(("GOAL_ENTITY", Lua::Str(entity)));
            }
            settings.push(("STALL_TICKS", Lua::Int(options.stall_ticks)));
            settings.push(("CREATE_CRASH_SITE", Lua::Bool(options.crash_site)));
            let body: String = settings.iter().map(|(key, value)| format!("  {key} = {value},\n")).collect();
            format!("return {{\n{body}}}\n")
        }
    };
    write_file(&mod_dir.join("variables.lua"), &variables)?;
    write_file(&mod_dir.join("steps.lua"), &emit_steps_lua(plan, prototypes, options.runner)?)?;
    Ok(mod_dir)
}

/// Write a runner mod that dispatches between multiple pre-compiled plans by map seed at runtime, via a Lua
/// metatable in `steps.lua` so neither runner's control.lua needs changes.
pub fn export_multi_seed_mod(plans: &[Plan], out_dir: impl AsRef<Path>, prototypes: &Prototypes, options: &ExportOptions) -> Result<PathBuf> {
    let first = plans.first().ok_or_else(|| anyhow!("export_multi_seed_mod requires at least one plan"))?;
    let mut seeds = Vec::with_capacity(plans.len());
    for plan in plans {
        let seed = plan.seed.ok_or_else(|| anyhow!("plan {:?} has no seed; multi-seed export requires explicit seeds", plan.goal))?;
        if seeds.contains(&seed) {
            bail!("duplicate seed {seed} in multi-seed export");
        }
        seeds.push(seed);
    }
    let mod_dir = export_mod(first, out_dir, prototypes, options)?;
    for (plan, seed) in plans.iter().zip(&seeds) {
        write_file(&mod_dir.join(format!("steps_{seed}.lua")), &emit_steps_lua(plan, prototypes, options.runner)?)?;
    }
    let entries: Vec<String> = seeds.iter().map(|s| format!("  [{s}] = require(\"steps_{s}\"),")).collect();
    let dispatcher = format!(
        "local by_seed = {{\n{}\n}}\n\
         local active\n\
         local function resolve()\n  \
         if not active then\n    \
         local seed = game and game.surfaces and game.surfaces.nauvis and game.surfaces.nauvis.map_gen_settings.seed\n    \
         active = by_seed[seed] or by_seed[{}]\n  \
         end\n  \
         return active\n\
         end\n\
         return setmetatable({{}}, {{\n  \
         __index = function(_, k) return resolve()[k] end,\n  \
         __len = function() return #resolve() end,\n\
         }})\n",
        entries.join("\n"),
        seeds[0]
    );
    write_file(&mod_dir.join("steps.lua"), &dispatcher)?;
    Ok(mod_dir)
}

/// Every file under `dir`, recursively, sorted by path components.
fn files_under(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).with_context(|| format!("listing {}", current.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                found.push(path);
            }
        }
    }
    found.sort_by(|a, b| a.components().cmp(b.components()));
    Ok(found)
}

fn mod_stem(mod_dir: &Path) -> Result<(String, Value)> {
    let info = read_json(&mod_dir.join("info.json"))?;
    let name = info["name"].as_str().ok_or_else(|| anyhow!("info.json has no name"))?;
    let version = info["version"].as_str().ok_or_else(|| anyhow!("info.json has no version"))?;
    Ok((format!("{name}_{version}"), info))
}

/// Pack `mod_dir` as `<name>_<version>.zip` (beside it by default) with a `<name>_<version>/` top-level folder.
pub fn zip_mod(mod_dir: impl AsRef<Path>, out_zip: Option<&Path>) -> Result<PathBuf> {
    let mod_dir = mod_dir.as_ref();
    let (stem, _) = mod_stem(mod_dir)?;
    let out_zip = match out_zip {
        Some(path) => path.to_path_buf(),
        None => mod_dir.parent().unwrap_or(Path::new(".")).join(format!("{stem}.zip")),
    };
    let file = std::fs::File::create(&out_zip).with_context(|| format!("creating {}", out_zip.display()))?;
    let mut archive = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for path in files_under(mod_dir)? {
        let relative = path.strip_prefix(mod_dir)?;
        let name: Vec<String> = relative.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        archive.start_file(format!("{stem}/{}", name.join("/")), options)?;
        archive.write_all(&std::fs::read(&path)?)?;
    }
    archive.finish()?;
    Ok(out_zip)
}

/// The Windows Factorio mods directory as seen from WSL (`/mnt/c/Users/*/AppData/Roaming/Factorio/mods`).
pub fn default_mods_dir() -> Result<PathBuf> {
    let mut users: Vec<PathBuf> = std::fs::read_dir(WSL_USERS_DIR)
        .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    users.sort();
    users
        .into_iter()
        .map(|user| user.join("AppData/Roaming/Factorio/mods"))
        .find(|mods| mods.exists())
        .ok_or_else(|| anyhow!("no Factorio mods directory matches {WSL_USERS_DIR}/*/AppData/Roaming/Factorio/mods; pass one explicitly"))
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    for path in files_under(from)? {
        copy_file(&path, &to.join(path.strip_prefix(from)?))?;
    }
    Ok(())
}

/// Whether `entry_name` in `mods_dir` is a mod generated by tastorio.
fn is_tastorio_mod(mods_dir: &Path, entry_name: &str) -> bool {
    if entry_name.starts_with("tastorio-") {
        return true;
    }
    read_json(&mods_dir.join(entry_name).join("info.json"))
        .ok()
        .and_then(|info| info.get("author").and_then(Value::as_str).map(|a| a == "tastorio"))
        .unwrap_or(false)
}

/// Copy an exported mod into `mods_dir` (default: the Windows Factorio install seen from WSL), enable it,
/// and disable any other tastorio-generated mods in `mod-list.json` so only one runner mod is active.
pub fn install_mod(mod_dir: impl AsRef<Path>, mods_dir: Option<&Path>) -> Result<PathBuf> {
    let mod_dir = mod_dir.as_ref();
    let mods_dir = match mods_dir {
        Some(dir) => dir.to_path_buf(),
        None => default_mods_dir()?,
    };
    let info = read_json(&mod_dir.join("info.json"))?;
    let name = info["name"].as_str().ok_or_else(|| anyhow!("info.json has no name"))?;
    let target = mods_dir.join(name);
    remove_dir_if_present(&target);
    std::fs::create_dir_all(&target)?;
    copy_tree(mod_dir, &target)?;
    let listing_path = mods_dir.join("mod-list.json");
    let mut listing = if listing_path.is_file() {
        read_json(&listing_path)?
    } else {
        serde_json::json!({"mods": [{"name": "base", "enabled": true}]})
    };
    let root = listing.as_object_mut().ok_or_else(|| anyhow!("mod-list.json is not an object"))?;
    let entries = root
        .entry("mods")
        .or_insert_with(|| Value::Array(Vec::new()))
        .as_array_mut()
        .ok_or_else(|| anyhow!("mod-list.json mods is not a list"))?;
    let mut found = false;
    for entry in entries.iter_mut() {
        let obj = entry.as_object_mut().ok_or_else(|| anyhow!("mod-list.json entry is not an object"))?;
        let Some(entry_name) = obj.get("name").and_then(Value::as_str).map(str::to_owned) else { continue };
        if entry_name == name {
            obj.insert("enabled".into(), Value::Bool(true));
            found = true;
        } else if is_tastorio_mod(&mods_dir, &entry_name) {
            obj.insert("enabled".into(), Value::Bool(false));
        }
    }
    if !found {
        entries.push(serde_json::json!({"name": name, "enabled": true}));
    }
    let temporary = listing_path.with_extension("json.tmp");
    write_file(&temporary, &(pyjson::dumps_indent(&listing, 2) + "\n"))?;
    std::fs::rename(&temporary, &listing_path)?;
    Ok(target)
}

/// Parse the tastorio-runner's `trace.jsonl` events.
pub fn parse_trace(events: Vec<Value>) -> RunResult {
    let complete = events.iter().find(|e| e["event"] == "complete").cloned();
    let of = |kind: &str| events.iter().filter(|e| e["event"] == kind).cloned().collect::<Vec<_>>();
    let final_inventory = complete
        .as_ref()
        .and_then(|c| c.get("inventory"))
        .and_then(Value::as_object)
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect())
        .unwrap_or_default(); // table_to_json writes {} as []
    RunResult {
        completed: complete.is_some(),
        reason: complete.as_ref().and_then(|c| c["reason"].as_str().map(str::to_owned)),
        final_tick: match &complete {
            Some(c) => c["tick"].as_i64(),
            None => events.last().and_then(|e| e["tick"].as_i64()),
        },
        steps_executed: of("step").len(),
        warnings: of("warning"),
        errors: of("error"),
        final_position: complete.as_ref().and_then(|c| c.get("position")).cloned().filter(|p| !p.is_null()),
        final_inventory,
        events,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn protos() -> Option<&'static Prototypes> {
        Prototypes::shared().map_err(|e| eprintln!("skipping: {e}")).ok()
    }

    fn step(kind: StepKind, f: impl FnOnce(&mut Step)) -> Step {
        let mut s = Step::new(kind);
        f(&mut s);
        s
    }

    fn at(x: f64, y: f64) -> impl FnOnce(&mut Step) {
        move |s| {
            s.x = Some(x);
            s.y = Some(y);
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tastorio-exporter-{tag}-{}", std::process::id()));
        remove_dir_if_present(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn small_plan() -> Plan {
        let mut plan = Plan::new("research automation", Some(1));
        plan.steps = vec![
            step(StepKind::Walk, at(1.0, -2.5)),
            step(StepKind::Build, |s| {
                at(0.0, 0.0)(s);
                s.item = Some("stone-furnace".into());
                s.direction = Some("east".into());
            }),
            step(StepKind::Put, |s| {
                at(0.3, 0.4)(s);
                s.item = Some("coal".into());
                s.amount = Some(5);
            }),
            step(StepKind::Put, |s| {
                at(0.0, 0.0)(s);
                s.item = Some("iron-ore".into());
            }),
            step(StepKind::Take, |s| {
                at(0.0, 0.0)(s);
                s.item = Some("iron-plate".into());
                s.amount = Some(3);
                s.comment = Some("say \"hi\"".into());
                s.wait_for = true;
            }),
            step(StepKind::Craft, |s| {
                s.recipe = Some("iron-gear-wheel".into());
                s.amount = Some(2);
            }),
            step(StepKind::Mine, |s| {
                at(10.5, 3.5)(s);
                s.amount = Some(4);
            }),
            step(StepKind::Mine, at(0.0, 0.0)),
            step(StepKind::CancelCraft, |s| s.recipe = Some("iron-gear-wheel".into())),
            step(StepKind::Speed, |s| s.speed = Some(2.0)),
            step(StepKind::NeverIdle, |_| {}),
        ];
        plan
    }

    #[test]
    fn lua_values() {
        assert_eq!(Lua::Num(f64::INFINITY).to_string(), "math.huge");
        assert_eq!(Lua::Num(3.0).to_string(), "3");
        assert_eq!(Lua::Num(-0.25).to_string(), "-0.25");
        assert_eq!(Lua::Pos(Some((1.0, -2.5))).to_string(), "{1, -2.5}");
        assert_eq!(Lua::Str("a\"b\\c\n".into()).to_string(), r#""a\"b\\c\n""#);
        assert_eq!(Lua::Pos(None).to_string(), "nil");
        assert_eq!("tastorio".parse::<RunnerKind>().unwrap(), RunnerKind::Tastorio);
        assert!("x".parse::<RunnerKind>().is_err());
    }

    #[test]
    fn small_plan_steps_lua() {
        let Some(p) = protos() else { return };
        let plan = small_plan();
        let ftg = emit_steps_lua(&plan, p, RunnerKind::Ftg).unwrap();
        let expected = [
            "local step = {}",
            "",
            r#"step[1] = {1, "walk", {1, -2.5}}"#,
            r#"step[2] = {2, "build", {0, 0}, "stone-furnace", defines.direction.east}"#,
            r#"step[3] = {3, "put", {0.3, 0.4}, "coal", 5, defines.inventory.fuel}"#,
            r#"step[4] = {4, "put", {0, 0}, "iron-ore", -1, defines.inventory.crafter_input}"#,
            r#"step[5] = {5, "take", {0, 0}, "iron-plate", 3, defines.inventory.crafter_output, comment = "say \"hi\"", wait_for = true}"#,
            r#"step[6] = {6, "craft", 2, "iron-gear-wheel"}"#,
            r#"step[7] = {7, "mine", {10.5, 3.5}, 1000}"#,
            r#"step[8] = {8, "mine", {10.5, 3.5}, 1000}"#,
            r#"step[9] = {9, "mine", {10.5, 3.5}, 1000}"#,
            r#"step[10] = {10, "mine", {10.5, 3.5}, 1000}"#,
            r#"step[11] = {11, "mine", {0, 0}, 1000}"#,
            r#"step[12] = {12, "cancel crafting", -1, "iron-gear-wheel"}"#,
            r#"step[13] = {13, "speed", 2}"#,
            r#"step[14] = {14, "never idle"}"#,
            r#"step[15] = {"break"}"#,
            "",
            "return step",
            "",
        ]
        .join("\n");
        assert_eq!(ftg, expected);
        let tastorio = emit_steps_lua(&plan, p, RunnerKind::Tastorio).unwrap();
        assert!(tastorio.contains(r#"step[7] = {7, "mine", {10.5, 3.5}, math.huge, amount = 4}"#));
        assert!(tastorio.contains(r#"step[8] = {8, "mine", {0, 0}, math.huge, amount = 1}"#));
    }

    #[test]
    fn export_small_plan_mods() {
        let Some(p) = protos() else { return };
        let plan = small_plan();
        let out = temp_dir("small");
        let options = ExportOptions { runner: RunnerKind::Tastorio, stall_ticks: 900, ..Default::default() };
        let mod_dir = export_mod(&plan, &out, p, &options).unwrap();
        let variables = std::fs::read_to_string(mod_dir.join("variables.lua")).unwrap();
        assert_eq!(
            variables,
            "return {\n  GOAL = \"research automation\",\n  GOAL_TECH = \"automation\",\n  STALL_TICKS = 900,\n  CREATE_CRASH_SITE = true,\n}\n"
        );
        let info = read_json(&mod_dir.join("info.json")).unwrap();
        assert_eq!(info["name"], "tastorio-run");
        assert_eq!(info["title"], "Tastorio run: research automation");
        assert!(mod_dir.join("control.lua").is_file() && mod_dir.join("steps.lua").is_file());

        let ftg = export_mod(&plan, &out, p, &ExportOptions { mod_name: "ftg-run".into(), ..Default::default() }).unwrap();
        for name in FTG_FILES {
            assert!(ftg.join(name).is_file(), "{name}");
        }
        let variables = std::fs::read_to_string(ftg.join("variables.lua")).unwrap();
        assert!(variables.starts_with("--[[ GENERATED FILE"));
        assert!(variables.contains("GOAL = \"Any%\"\n") && variables.contains("\t\tname = \"ftg-run\",\n"));

        let archive = zip_mod(&ftg, None).unwrap();
        let stem = mod_stem(&ftg).unwrap().0;
        assert_eq!(archive, out.join(format!("{stem}.zip")));
        let mut reader = zip::ZipArchive::new(std::fs::File::open(&archive).unwrap()).unwrap();
        let names: Vec<String> = reader.file_names().map(str::to_owned).collect();
        assert!(names.contains(&format!("{stem}/locale/en/locale.cfg")) && names.contains(&format!("{stem}/steps.lua")));
        let mut steps = String::new();
        std::io::Read::read_to_string(&mut reader.by_name(&format!("{stem}/steps.lua")).unwrap(), &mut steps).unwrap();
        assert_eq!(steps, std::fs::read_to_string(ftg.join("steps.lua")).unwrap());

        let mods = out.join("mods");
        std::fs::create_dir_all(&mods).unwrap();
        let installed = install_mod(&ftg, Some(&mods)).unwrap();
        assert!(installed.join("locale/en/locale.cfg").is_file());
        let listing = read_json(&mods.join("mod-list.json")).unwrap();
        assert_eq!(listing["mods"][1], serde_json::json!({"name": "ftg-run", "enabled": true}));
        install_mod(&ftg, Some(&mods)).unwrap();
        assert_eq!(read_json(&mods.join("mod-list.json")).unwrap()["mods"].as_array().unwrap().len(), 2);

        // Installing another tastorio-generated mod disables the previous one while keeping `base` enabled.
        let second_mod = export_mod(&plan, &out, p, &ExportOptions { mod_name: "tastorio-gotlap".into(), ..Default::default() }).unwrap();
        install_mod(&second_mod, Some(&mods)).unwrap();
        let after = read_json(&mods.join("mod-list.json")).unwrap();
        assert_eq!(after["mods"][0], serde_json::json!({"name": "base", "enabled": true}));
        assert_eq!(after["mods"][1], serde_json::json!({"name": "ftg-run", "enabled": false}));
        assert_eq!(after["mods"][2], serde_json::json!({"name": "tastorio-gotlap", "enabled": true}));

        let mut second = plan.clone();
        second.seed = Some(2);
        let multi = export_multi_seed_mod(&[plan.clone(), second], &out, p, &ExportOptions::default()).unwrap();
        assert!(multi.join("steps_1.lua").is_file() && multi.join("steps_2.lua").is_file());
        assert!(std::fs::read_to_string(multi.join("steps.lua")).unwrap().contains("active = by_seed[seed] or by_seed[1]"));
        assert!(export_multi_seed_mod(&[plan.clone(), plan], &out, p, &ExportOptions::default()).is_err());
        remove_dir_if_present(&out);
    }

    #[test]
    fn place_goal_exports_goal_entity() {
        let Some(p) = protos() else { return };
        let plan = Plan::new("place locomotive", Some(1));
        assert_eq!(goal_entity(&plan, p).as_deref(), Some("locomotive"));
        assert_eq!(goal_tech(&plan, p), None);
        assert_eq!(goal_entity(&Plan::new("research steel-axe", Some(1)), p), None);
        assert_eq!(goal_entity(&Plan::new("place flux-capacitor", Some(1)), p), None);
        let out = temp_dir("place");
        let options = ExportOptions { runner: RunnerKind::Tastorio, ..Default::default() };
        let mod_dir = export_mod(&plan, &out, p, &options).unwrap();
        let variables = std::fs::read_to_string(mod_dir.join("variables.lua")).unwrap();
        assert!(variables.contains("  GOAL_TECH = nil,\n  GOAL_ENTITY = \"locomotive\",\n  STALL_TICKS = 600,\n"), "{variables}");
        remove_dir_if_present(&out);
    }

    #[test]
    fn ftg_goal_maps_place_locomotive() {
        assert_eq!(ftg_goal(&Plan::new("place locomotive", None)), "Getting On Track Like A Pro");
        assert_eq!(ftg_goal(&Plan::new("research steel-axe", None)), "Steel Axe");
        assert_eq!(ftg_goal(&Plan::new("place stone-furnace", None)), "Any%");
    }

    #[test]
    fn ftg_splits_multi_ore_mine_and_satisfies_contract() {
        let Some(p) = protos() else { return };
        let mut plan = Plan::new("place locomotive", Some(1));
        plan.steps = vec![
            step(StepKind::Mine, |s| {
                at(-3.5, 27.5)(s);
                s.amount = Some(3);
                s.comment = Some("Hand-mine 3 coal".into());
            }),
            step(StepKind::Build, |s| {
                at(11.0, 1.0)(s);
                s.item = Some("rail".into());
            }),
        ];
        let ftg = emit_steps_lua(&plan, p, RunnerKind::Ftg).unwrap();
        assert!(ftg.contains(r#"step[1] = {1, "mine", {-3.5, 27.5}, 1000, comment = "Hand-mine 3 coal (1/3)"}"#), "{ftg}");
        assert!(ftg.contains(r#"step[2] = {2, "mine", {-3.5, 27.5}, 1000, comment = "Hand-mine 3 coal (2/3)"}"#), "{ftg}");
        assert!(ftg.contains(r#"step[3] = {3, "mine", {-3.5, 27.5}, 1000, comment = "Hand-mine 3 coal (3/3)"}"#), "{ftg}");
        assert!(ftg.contains(r#"step[4] = {4, "build", {11, 1}, "straight-rail", defines.direction.north}"#), "{ftg}");
        assert!(ftg.contains(r#"step[5] = {"break"}"#), "{ftg}");
        // Tastorio runner keeps 1:1 step indexing with `amount = 3`.
        let tastorio = emit_steps_lua(&plan, p, RunnerKind::Tastorio).unwrap();
        assert!(tastorio.contains(r#"step[1] = {1, "mine", {-3.5, 27.5}, math.huge, amount = 3"#), "{tastorio}");
        assert!(tastorio.contains(r#"step[3] = {"break"}"#), "{tastorio}");
    }

    #[test]
    fn ftg_builds_rails_by_entity_name() {
        let Some(p) = protos() else { return };
        let mut plan = Plan::new("place locomotive", None);
        plan.steps = vec![step(StepKind::Build, |s| {
            at(11.0, 1.0)(s);
            s.item = Some("rail".into());
        })];
        let ftg = emit_steps_lua(&plan, p, RunnerKind::Ftg).unwrap();
        assert!(ftg.contains(r#"step[1] = {1, "build", {11, 1}, "straight-rail", defines.direction.north}"#), "{ftg}");
        let tastorio = emit_steps_lua(&plan, p, RunnerKind::Tastorio).unwrap();
        assert!(tastorio.contains(r#"step[1] = {1, "build", {11, 1}, "rail", defines.direction.north}"#), "{tastorio}");
    }

    /// sha256 and length of `steps.lua` for the checked-in plans (golden values; any change to the emitted Lua must be
    /// deliberate and update these).
    const STEPS_LUA_GOLDENS: [(&str, RunnerKind, &str, usize); 6] = [
        ("plans/milestone1-steel-axe.json", RunnerKind::Ftg, "3c9a5b90ce2c56bf90bb34256954f337f99063eaa090c20ec73e173bf2ed0abe", 36009),
        ("plans/milestone1-steel-axe.json", RunnerKind::Tastorio, "5e885ee653a8c64ff9a74281c52a9eaafc78c3513ca03038331a37e5489a8f11", 36163),
        ("plans/milestone0-burner.json", RunnerKind::Ftg, "f637e742d73e92cfd7811f8567d649fa88ae7e4d72cacb36816c75aae37bd247", 9841),
        ("plans/milestone0-burner.json", RunnerKind::Tastorio, "8755f61aaecb3c7bdd5c211685de7b409702b1a8411851585d771ee3960a36de", 10091),
        ("plans/demo-hello.json", RunnerKind::Ftg, "82c3e0365ea227ddeded71a7be6e8ab5de47dfd97be69824d477185db80b2fa3", 1175),
        ("plans/demo-hello.json", RunnerKind::Tastorio, "49dbafe80bd90260f11e0af41c2152b1c36728459f911789320284e85c5d42b7", 1192),
    ];

    #[test]
    fn milestone_plans_match_golden_steps_lua() {
        let Some(p) = protos() else { return };
        for (name, runner, digest, len) in STEPS_LUA_GOLDENS {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
            let plan = Plan::load(&path).unwrap();
            let lua = emit_steps_lua(&plan, p, runner).unwrap();
            assert!(lua.starts_with("local step = {}\n\nstep[1] = {1, "));
            assert!(lua.ends_with(" = {\"break\"}\n\nreturn step\n"));
            assert_eq!(lua, emit_steps_lua(&plan, p, runner).unwrap(), "{name} ({runner}) is not deterministic");
            if runner == RunnerKind::Tastorio {
                assert!(lua.ends_with(&format!("step[{}] = {{\"break\"}}\n\nreturn step\n", plan.steps.len() + 1)));
                assert_eq!((crate::resources::sha256_hex(lua.as_bytes()).as_str(), lua.len()), (digest, len), "{name} ({runner})");
            } else {
                // FTG contract: no single multi-ore mine step (>1000 ticks) and contiguous 1-based step indices.
                let mut expected_idx = 1usize;
                for line in lua.lines().filter(|l| l.starts_with("step[")) {
                    assert!(line.starts_with(&format!("step[{expected_idx}] = ")), "{name} bad step index: {line}");
                    if line.contains(r#", "mine", "#) {
                        assert!(!line.contains("math.huge"), "{name} FTG mine uses math.huge: {line}");
                    }
                    expected_idx += 1;
                }
            }
            if name.contains("milestone1") && runner == RunnerKind::Tastorio {
                let out = temp_dir("milestone");
                let options = ExportOptions { runner, ..Default::default() };
                let mod_dir = export_mod(&plan, &out, p, &options).unwrap();
                let variables = std::fs::read_to_string(mod_dir.join("variables.lua")).unwrap();
                assert!(variables.contains("GOAL_TECH = \"steel-axe\""));
                remove_dir_if_present(&out);
            }
        }
    }

    #[test]
    fn trace_parsing() {
        let events: Vec<Value> = serde_json::from_str(
            r#"[{"event":"step","tick":1},{"event":"warning","tick":2,"message":"w"},
                {"event":"complete","tick":9,"reason":"goal","position":{"x":1,"y":2},"inventory":[]}]"#,
        )
        .unwrap();
        let result = parse_trace(events);
        assert!(result.completed);
        assert_eq!((result.reason.as_deref(), result.final_tick, result.steps_executed), (Some("goal"), Some(9), 1));
        assert_eq!(result.warnings.len(), 1);
        assert!(result.final_inventory.is_empty());
        let unfinished = parse_trace(serde_json::from_str(r#"[{"event":"step","tick":5}]"#).unwrap());
        assert_eq!((unfinished.completed, unfinished.final_tick, unfinished.reason), (false, Some(5), None));
    }
}
