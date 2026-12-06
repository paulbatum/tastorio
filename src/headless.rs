//! Driving headless Factorio: creating saves, running mods for a number of ticks, inspecting seeds, and parsing
//! the `tastorio-runner` trace.
//!
//! Each run happens in an isolated
//! work directory holding its own `config.ini` and write-data (saves, mods, script-output), so runs never touch the
//! user's Factorio install and may run concurrently. Only `base` plus the requested mod directories are enabled.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rustc_hash::FxHashMap;
use serde_json::{Map, Value, json};

use crate::exporter::{ExportOptions, RunnerKind, export_mod};
use crate::types::{Plan, Prototypes, RunResult, SeedMap};

/// Mods shipped with the game; all but `base` are disabled in every run.
pub const BUNDLED_MODS: [&str; 4] = ["base", "quality", "elevated-rails", "space-age"];
/// Crude oil wells are scattered a few tiles apart, so they need a wider gap to form one field.
pub const PATCH_GAPS: [(&str, i64); 1] = [("crude-oil", 12)];
pub const DEFAULT_PATCH_GAP: i64 = 2;
/// Stall limit `run_plan_headless` uses when none is given.
pub const DEFAULT_STALL_TICKS: i64 = 600;

/// The repository root (where `resources.lock.json`, `mods/` and `resources/` live).
pub fn repo_root() -> PathBuf {
    crate::prototypes::repo_root()
}

// ---------------------------------------------------------------------------------------------------------------
// Locating the locked headless install
// ---------------------------------------------------------------------------------------------------------------

/// Paths of the headless Factorio pinned by `resources.lock.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Install {
    pub version: String,
    /// `resources/<version>`.
    pub version_dir: PathBuf,
}

impl Install {
    /// Read the lock file under `root` (no check that the binary exists; see [`Install::executable_checked`]).
    pub fn from_root(root: &Path) -> Result<Self> {
        let lock_path = root.join("resources.lock.json");
        let text = fs::read_to_string(&lock_path).with_context(|| format!("cannot read {}", lock_path.display()))?;
        Self::from_lock(root, &text)
    }

    /// Parse lock-file `text` (see [`crate::resources::Lock::parse`]).
    pub fn from_lock(root: &Path, text: &str) -> Result<Self> {
        let lock = crate::resources::Lock::parse(text)?;
        Ok(Self { version_dir: root.join("resources").join(&lock.version), version: lock.version })
    }

    /// The install for this repository.
    pub fn locate() -> Result<Self> {
        Self::from_root(&repo_root())
    }

    pub fn executable(&self) -> PathBuf {
        self.version_dir.join("headless/factorio/bin/x64/factorio")
    }

    pub fn read_data(&self) -> PathBuf {
        self.version_dir.join("headless/factorio/data")
    }

    /// The executable, or an error telling the user how to fetch it.
    pub fn executable_checked(&self) -> Result<PathBuf> {
        let path = self.executable();
        ensure!(path.is_file(), "{} is missing; run `tastorio resources sync`", path.display());
        Ok(path)
    }
}


// ---------------------------------------------------------------------------------------------------------------
// File helpers
// ---------------------------------------------------------------------------------------------------------------

/// Write `data` to `path` via a sibling `.tmp` file and rename, creating parent directories.
pub fn write_atomic(path: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let mut name = path.file_name().ok_or_else(|| anyhow!("{} has no file name", path.display()))?.to_os_string();
    name.push(".tmp");
    let temporary = path.with_file_name(name);
    fs::write(&temporary, data).with_context(|| format!("cannot write {}", temporary.display()))?;
    fs::rename(&temporary, path).with_context(|| format!("cannot replace {}", path.display()))?;
    Ok(())
}

/// Serialise as pretty JSON indented by `indent` spaces per level (the layout of Python's
/// `json.dumps(value, indent=indent)`).
pub fn to_json_indented(value: &impl serde::Serialize, indent: usize) -> Result<String> {
    let spaces = vec![b' '; indent];
    let formatter = serde_json::ser::PrettyFormatter::with_indent(&spaces);
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    value.serialize(&mut serializer)?;
    Ok(String::from_utf8(out)?)
}

fn copy_dir(source: &Path, target: &Path) -> Result<()> {
    fs::create_dir_all(target).with_context(|| format!("cannot create {}", target.display()))?;
    for entry in fs::read_dir(source).with_context(|| format!("cannot read {}", source.display()))? {
        let entry = entry?;
        let to = target.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &to)?;
        } else {
            fs::copy(entry.path(), &to).with_context(|| format!("cannot copy to {}", to.display()))?;
        }
    }
    Ok(())
}

fn remove_dir(path: &Path) {
    let _ = fs::remove_dir_all(path);
}

/// A uniquely named temporary directory, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(prefix: &str) -> Result<Self> {
        Self::new_in(&std::env::temp_dir(), prefix)
    }

    pub fn new_in(parent: &Path, prefix: &str) -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!("{prefix}{}-{unique}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).with_context(|| format!("cannot create {}", path.display()))?;
        Ok(Self(path))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        remove_dir(&self.0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Running the game
// ---------------------------------------------------------------------------------------------------------------

/// Outcome of `factorio --benchmark`: script output lands in `script_output_dir`.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub returncode: i32,
    pub stdout: String,
    pub stderr: String,
    pub script_output_dir: PathBuf,
}

impl BenchmarkResult {
    /// The last `lines` lines of stdout+stderr, for error messages.
    pub fn tail(&self, lines: usize) -> String {
        let all = format!("{}{}", self.stdout, self.stderr);
        let all: Vec<&str> = all.trim().lines().collect();
        all[all.len().saturating_sub(lines)..].join("\n")
    }
}

fn mod_name(mod_dir: &Path) -> Result<String> {
    let path = mod_dir.join("info.json");
    let text = fs::read_to_string(&path).with_context(|| format!("{} is not a mod directory", mod_dir.display()))?;
    let info: Value = serde_json::from_str(&text).with_context(|| format!("cannot parse {}", path.display()))?;
    info["name"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow!("{} is not a mod directory: info.json has no name", mod_dir.display()))
}

/// Write config.ini and a fresh mods directory into `work_dir`; return the factorio command with its prefix.
fn prepare(install: &Install, work_dir: &Path, mods: &[PathBuf]) -> Result<Command> {
    let executable = install.executable_checked()?;
    let write_data = work_dir.join("write-data");
    let config = write_data.join("config/config.ini");
    let read_data = install.read_data();
    write_atomic(&config, format!("[path]\nread-data={}\nwrite-data={}\n", read_data.display(), write_data.display()))?;
    let mod_dir = write_data.join("mods");
    remove_dir(&mod_dir);
    fs::create_dir_all(&mod_dir)?;
    let mut listing: Vec<Value> = BUNDLED_MODS.iter().map(|name| json!({"name": name, "enabled": *name == "base"})).collect();
    for source in mods {
        let name = mod_name(source)?;
        copy_dir(source, &mod_dir.join(&name))?;
        listing.push(json!({"name": name, "enabled": true}));
    }
    write_atomic(&mod_dir.join("mod-list.json"), serde_json::to_string(&json!({"mods": listing}))?)?;
    let mut command = Command::new(executable);
    command.current_dir(work_dir).arg("--config").arg(&config).arg("--mod-directory").arg(&mod_dir);
    Ok(command)
}

fn absolute(path: &Path) -> Result<PathBuf> {
    fs::create_dir_all(path).with_context(|| format!("cannot create {}", path.display()))?;
    Ok(fs::canonicalize(path)?)
}

/// Create a new map save in `work_dir/write-data/saves/` and return its path.
pub fn create_save(
    install: &Install,
    work_dir: &Path,
    save_name: &str,
    seed: Option<u64>,
    map_gen_settings: Option<&Value>,
    mods: &[PathBuf],
) -> Result<PathBuf> {
    let work_dir = absolute(work_dir)?;
    let mut command = prepare(install, &work_dir, mods)?;
    let file = if save_name.ends_with(".zip") { save_name.to_string() } else { format!("{save_name}.zip") };
    let save = work_dir.join("write-data/saves").join(file);
    fs::create_dir_all(save.parent().unwrap())?;
    let _ = fs::remove_file(&save);
    command.arg("--create").arg(&save);
    if let Some(settings) = map_gen_settings {
        let path = work_dir.join("map-gen-settings.json");
        write_atomic(&path, serde_json::to_string(settings)?)?;
        command.arg("--map-gen-settings").arg(&path);
    }
    if let Some(seed) = seed {
        command.arg("--map-gen-seed").arg(seed.to_string());
    }
    let output = command.output().context("cannot start factorio")?;
    if !output.status.success() || !save.is_file() {
        bail!(
            "factorio --create failed ({}); see {}",
            output.status.code().unwrap_or(-1),
            work_dir.join("write-data/factorio-current.log").display()
        );
    }
    Ok(save)
}

/// Load `save` and run `ticks` updates with `mods` enabled.
pub fn run_benchmark(install: &Install, work_dir: &Path, save: &Path, ticks: i64, mods: &[PathBuf]) -> Result<BenchmarkResult> {
    let work_dir = absolute(work_dir)?;
    let mut command = prepare(install, &work_dir, mods)?;
    let output_dir = work_dir.join("write-data/script-output");
    remove_dir(&output_dir);
    let save = fs::canonicalize(save).with_context(|| format!("cannot find {}", save.display()))?;
    command.arg("--benchmark").arg(&save).arg("--benchmark-ticks").arg(ticks.to_string());
    let output = command.output().context("cannot start factorio")?;
    Ok(BenchmarkResult {
        returncode: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        script_output_dir: output_dir,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Runner trace
// ---------------------------------------------------------------------------------------------------------------

fn event_kind(event: &Value) -> &str {
    event["event"].as_str().unwrap_or("")
}

/// Summarise the runner's trace events (`start`, `step`, `warning`, `error`, `research`, `complete`).
pub fn parse_trace(events: Vec<Value>) -> RunResult {
    let complete = events.iter().find(|e| event_kind(e) == "complete");
    let of = |kind: &str| events.iter().filter(|e| event_kind(e) == kind).cloned().collect::<Vec<_>>();
    let final_tick = match complete {
        Some(c) => c["tick"].as_i64(),
        None => events.last().and_then(|e| e["tick"].as_i64()),
    };
    // table_to_json writes an empty inventory as [].
    let final_inventory: BTreeMap<String, i64> = complete
        .and_then(|c| c["inventory"].as_object())
        .map(|inv| inv.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect())
        .unwrap_or_default();
    RunResult {
        completed: complete.is_some(),
        reason: complete.and_then(|c| c["reason"].as_str()).map(str::to_string),
        final_tick,
        steps_executed: events.iter().filter(|e| event_kind(e) == "step").count(),
        warnings: of("warning"),
        errors: of("error"),
        final_position: complete.map(|c| c["position"].clone()).filter(|p| !p.is_null()),
        final_inventory,
        events,
    }
}

/// Parse `trace.jsonl` text: one JSON event per non-blank line.
pub fn parse_trace_text(text: &str) -> Result<RunResult> {
    let events = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| serde_json::from_str(line).with_context(|| format!("bad trace line {}", n + 1)))
        .collect::<Result<Vec<Value>>>()?;
    Ok(parse_trace(events))
}

/// Set `STALL_TICKS` in an exported runner mod's `variables.lua`.
pub fn set_stall_ticks(mod_dir: &Path, stall_ticks: i64) -> Result<()> {
    let path = mod_dir.join("variables.lua");
    let text = fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut found = false;
    let lines: Vec<String> = text
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("STALL_TICKS") {
                found = true;
                format!("  STALL_TICKS = {stall_ticks},")
            } else {
                line.to_string()
            }
        })
        .collect();
    ensure!(found, "{} has no STALL_TICKS setting", path.display());
    write_atomic(&path, lines.join("\n") + "\n")
}

/// Run an already-exported `tastorio-runner` mod on a fresh map of `seed` for `max_ticks` ticks and parse its trace.
/// `stall_ticks`, when given, overrides the stall limit baked into the mod (in a private copy).
pub fn run_mod_headless(
    mod_dir: &Path,
    seed: Option<u64>,
    map_gen_settings: Option<&Value>,
    max_ticks: i64,
    stall_ticks: Option<i64>,
) -> Result<RunResult> {
    let temporary = TempDir::new("tastorio-run-")?;
    run_mod_headless_in(&Install::locate()?, temporary.path(), mod_dir, seed, map_gen_settings, max_ticks, stall_ticks)
}

/// [`run_mod_headless`] in a caller-owned `work_dir` (kept afterwards for inspection).
pub fn run_mod_headless_in(
    install: &Install,
    work_dir: &Path,
    mod_dir: &Path,
    seed: Option<u64>,
    map_gen_settings: Option<&Value>,
    max_ticks: i64,
    stall_ticks: Option<i64>,
) -> Result<RunResult> {
    let mut mod_path = mod_dir.to_path_buf();
    if let Some(stall) = stall_ticks {
        let copy = work_dir.join("mod-src").join(mod_name(mod_dir)?);
        remove_dir(&copy);
        copy_dir(mod_dir, &copy)?;
        set_stall_ticks(&copy, stall)?;
        mod_path = copy;
    }
    let save = create_save(install, work_dir, "plan", seed, map_gen_settings, &[])?;
    let result = run_benchmark(install, work_dir, &save, max_ticks, &[mod_path])?;
    let trace = result.script_output_dir.join("trace.jsonl");
    if result.returncode != 0 || !trace.is_file() {
        bail!("headless run failed ({}):\n{}", result.returncode, result.tail(15));
    }
    parse_trace_text(&fs::read_to_string(&trace)?)
}

/// Export `plan` as a `tastorio-runner` mod in a temporary directory and run it headless on a fresh map of its seed
/// for `ticks` ticks.
pub fn run_plan_headless(plan: &Plan, ticks: i64, prototypes: &Prototypes, stall_ticks: i64) -> Result<RunResult> {
    let work = TempDir::new("tastorio-run-")?;
    run_plan_headless_in(plan, ticks, prototypes, stall_ticks, work.path())
}

/// [`run_plan_headless`] in a caller-owned `work_dir`.
pub fn run_plan_headless_in(plan: &Plan, ticks: i64, prototypes: &Prototypes, stall_ticks: i64, work_dir: &Path) -> Result<RunResult> {
    let options = ExportOptions { stall_ticks, runner: RunnerKind::Tastorio, ..ExportOptions::default() };
    let mod_dir = export_mod(plan, work_dir.join("mod-src"), prototypes, &options)?;
    run_mod_headless(&mod_dir, plan.seed, plan.map_gen_settings.as_ref(), ticks, None)
}

// ---------------------------------------------------------------------------------------------------------------
// Seed inspection
// ---------------------------------------------------------------------------------------------------------------

fn num(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap_or(0.0)
}

fn float(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

fn patch_gap(name: &str) -> i64 {
    PATCH_GAPS.iter().find(|(n, _)| *n == name).map_or(DEFAULT_PATCH_GAP, |(_, gap)| *gap)
}

/// Group resource tiles into patches: same name, within the name's gap (Chebyshev, in tiles) of each other.
/// Sorted by distance of the patch's nearest tile to spawn, then name.
pub fn cluster_patches(resource_tiles: &[Value], spawn: &Value) -> Vec<Value> {
    let (sx, sy) = (num(spawn, "x"), num(spawn, "y"));
    let mut by_name: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for tile in resource_tiles {
        by_name.entry(tile["name"].as_str().unwrap_or("")).or_default().push(tile);
    }
    let mut patches: Vec<(f64, String, Value)> = Vec::new();
    for (name, tiles) in by_name {
        let gap = patch_gap(name);
        let mut cells: FxHashMap<(i64, i64), usize> = FxHashMap::default();
        for (i, t) in tiles.iter().enumerate() {
            cells.insert((num(t, "x").floor() as i64, num(t, "y").floor() as i64), i);
        }
        let mut parent: Vec<usize> = (0..tiles.len()).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (&(x, y), &i) in &cells {
            for dx in -gap..=gap {
                for dy in -gap..=gap {
                    if let Some(&j) = cells.get(&(x + dx, y + dy)) {
                        let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                        parent[ri] = rj;
                    }
                }
            }
        }
        // Groups in order of their first member.
        let mut group_of_root: FxHashMap<usize, usize> = FxHashMap::default();
        let mut groups: Vec<Vec<&Value>> = Vec::new();
        for (i, tile) in tiles.iter().enumerate() {
            let r = root(&mut parent, i);
            let index = *group_of_root.entry(r).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[index].push(tile);
        }
        for members in groups {
            let xs: Vec<f64> = members.iter().map(|t| num(t, "x")).collect();
            let ys: Vec<f64> = members.iter().map(|t| num(t, "y")).collect();
            let count = members.len() as f64;
            let distance = |t: &Value| (num(t, "x") - sx).hypot(num(t, "y") - sy);
            let mut nearest = members[0];
            for &t in &members[1..] {
                if distance(t) < distance(nearest) {
                    nearest = t;
                }
            }
            let nearest_distance = distance(nearest);
            let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
            let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let patch = json!({
                "name": name,
                "tile_count": members.len(),
                "total_amount": members.iter().map(|t| t["amount"].as_i64().unwrap_or(0)).sum::<i64>(),
                "centroid": {"x": float(xs.iter().sum::<f64>() / count), "y": float(ys.iter().sum::<f64>() / count)},
                "bbox": {"min_x": float(min(&xs)), "min_y": float(min(&ys)), "max_x": float(max(&xs)), "max_y": float(max(&ys))},
                "nearest_to_spawn": {"x": nearest["x"].clone(), "y": nearest["y"].clone(), "distance": float(nearest_distance)},
            });
            patches.push((nearest_distance, name.to_string(), patch));
        }
    }
    patches.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    patches.into_iter().map(|(_, _, patch)| patch).collect()
}

/// The water tile (by its left-top tile position) whose centre is closest to spawn, with that distance.
pub fn nearest_water(water_tiles: &[Value], spawn: &Value) -> Value {
    let (sx, sy) = (num(spawn, "x"), num(spawn, "y"));
    let distance = |t: &Value| (num(t, "x") + 0.5 - sx).hypot(num(t, "y") + 0.5 - sy);
    let mut best: Option<&Value> = None;
    for tile in water_tiles {
        if best.is_none_or(|b| distance(tile) < distance(b)) {
            best = Some(tile);
        }
    }
    match best {
        None => Value::Null,
        Some(tile) => json!({"x": tile["x"].clone(), "y": tile["y"].clone(), "distance": float(distance(tile))}),
    }
}

/// Normalise the raw seed-inspector dump and add derived `resource_patches` and `nearest_water`.
pub fn summarize_dump(dump: Value) -> Result<Value> {
    let Value::Object(mut result) = dump else { bail!("seed-inspector dump is not a JSON object") };
    for key in ["resources", "rocks", "trees", "cliffs", "water_tiles"] {
        // table_to_json writes an empty Lua table as {}.
        if !result.get(key).is_some_and(Value::is_array) {
            result.insert(key.to_string(), Value::Array(Vec::new()));
        }
    }
    let spawn = result.get("spawn").cloned().ok_or_else(|| anyhow!("seed-inspector dump has no spawn"))?;
    let patches = cluster_patches(result["resources"].as_array().unwrap(), &spawn);
    let water = nearest_water(result["water_tiles"].as_array().unwrap(), &spawn);
    result.insert("resource_patches".into(), Value::Array(patches));
    result.insert("nearest_water".into(), water);
    Ok(Value::Object(result))
}

/// Generate a fresh map for `seed` and return the starting area within `radius` tiles of spawn, writing the JSON
/// to `out_path` when given.
pub fn inspect_seed(seed: u64, radius: u32, map_gen_settings: Option<&Value>, out_path: Option<&Path>) -> Result<SeedMap> {
    let raw = inspect_seed_raw(seed, radius, map_gen_settings, out_path)?;
    serde_json::from_value(raw).context("cannot parse seed-inspector dump")
}

/// [`inspect_seed`] returning the JSON as written, rather than a typed [`SeedMap`].
pub fn inspect_seed_raw(seed: u64, radius: u32, map_gen_settings: Option<&Value>, out_path: Option<&Path>) -> Result<Value> {
    ensure!(radius > 0, "radius must be positive");
    let install = Install::locate()?;
    let temporary = TempDir::new("tastorio-seed-")?;
    let work = temporary.path();
    let inspector = work.join("mod-src/seed-inspector");
    copy_dir(&repo_root().join("mods/seed-inspector"), &inspector)?;
    fs::write(inspector.join("config.lua"), format!("return {{radius = {radius}}}\n"))?;
    let save = create_save(&install, work, "seed", Some(seed), map_gen_settings, &[])?;
    let result = run_benchmark(&install, work, &save, 1, &[inspector])?;
    let dump = result.script_output_dir.join("seed-map.json");
    if result.returncode != 0 || !dump.is_file() {
        bail!("seed inspection failed ({}):\n{}", result.returncode, result.tail(10));
    }
    let seed_map = summarize_dump(serde_json::from_str(&fs::read_to_string(&dump)?)?)?;
    if let Some(out) = out_path {
        write_atomic(out, to_json_indented(&seed_map, 1)? + "\n")?;
    }
    Ok(seed_map)
}

/// The `inspect` CLI summary: counts, nearest water, and the nearest patch of each resource.
pub fn inspect_summary(seed_map: &Value) -> Value {
    let mut counts = Map::new();
    for key in ["resources", "rocks", "trees", "cliffs", "water_tiles"] {
        counts.insert(key.into(), json!(seed_map[key].as_array().map_or(0, Vec::len)));
    }
    let mut nearest = Map::new();
    for patch in seed_map["resource_patches"].as_array().into_iter().flatten() {
        let name = patch["name"].as_str().unwrap_or("").to_string();
        nearest.entry(name).or_insert_with(|| patch.clone());
    }
    json!({
        "seed": seed_map["seed"].clone(),
        "spawn": seed_map["spawn"].clone(),
        "counts": counts,
        "nearest_water": seed_map["nearest_water"].clone(),
        "nearest_patches": nearest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::is_version;

    const LOCK: &str = r#"{"factorio_version":"2.1.25","schema":1,"sources":{
        "api":{"sha256":"ee2dc3e9d6d3ae9670b5227e5369f2a608e62ecaf64bacd6aa6308367bfcf484","url":"https://a/b"},
        "headless":{"sha256":"78da2f5aa99e9e0af7586d6bf82c04aae91165d53036720dabb26e855688f3ae","url":"https://c/d"}}}"#;

    #[test]
    fn binary_resolution_from_lock() {
        let install = Install::from_lock(Path::new("/repo"), LOCK).unwrap();
        assert_eq!(install.version, "2.1.25");
        assert_eq!(install.executable(), Path::new("/repo/resources/2.1.25/headless/factorio/bin/x64/factorio"));
        assert_eq!(install.read_data(), Path::new("/repo/resources/2.1.25/headless/factorio/data"));
    }

    #[test]
    fn malformed_locks_rejected() {
        let root = Path::new("/repo");
        assert!(Install::from_lock(root, "not json").is_err());
        assert!(Install::from_lock(root, &LOCK.replace("\"schema\":1", "\"schema\":2")).is_err());
        assert!(Install::from_lock(root, &LOCK.replace("2.1.25", "2.1")).is_err());
        assert!(Install::from_lock(root, &LOCK.replace("https://a/b", "http://a/b")).is_err());
        assert!(Install::from_lock(root, &LOCK.replace("ee2dc3", "EE2DC3")).is_err());
    }

    #[test]
    fn missing_binary_reported() {
        let install = Install::from_lock(Path::new("/nonexistent-root"), LOCK).unwrap();
        let error = install.executable_checked().unwrap_err().to_string();
        assert!(error.contains("is missing"), "{error}");
    }

    #[test]
    fn repo_lock_resolves() {
        let install = Install::locate().unwrap();
        assert!(install.executable().ends_with("headless/factorio/bin/x64/factorio"));
        assert!(install.version_dir.starts_with(repo_root().join("resources")));
    }

    #[test]
    fn version_check() {
        assert!(is_version("2.1.25"));
        assert!(!is_version("2.1"));
        assert!(!is_version("2.1.x"));
        assert!(!is_version("2..1"));
    }

    const TRACE: &str = r#"{"event":"start","tick":0,"steps":3}
{"event":"step","step_index":1,"tick":5,"action":"walk"}

{"event":"warning","step_index":2,"tick":9,"action":"put","message":"not enough coal to put"}
{"event":"research","tick":20,"tech":"automation"}
{"event":"step","step_index":2,"tick":30,"action":"put"}
{"event":"error","step_index":3,"tick":40,"message":"no progress for 600 ticks"}
{"event":"complete","tick":50,"reason":"goal","position":{"x":1.5,"y":-2.0},"inventory":{"iron-plate":7,"wood":1}}
"#;

    /// `plans/gotlap-tail.json` with its test-only start mod reaches `place locomotive` with a clean trace.
    #[test]
    #[ignore = "runs headless Factorio (a few seconds)"]
    fn gotlap_tail_reaches_goal() {
        let prototypes = Prototypes::shared().unwrap();
        let root = repo_root();
        let plan = Plan::load(root.join("plans/gotlap-tail.json")).unwrap();
        let work = TempDir::new("tastorio-tail-").unwrap();
        let options = ExportOptions { runner: RunnerKind::Tastorio, ..ExportOptions::default() };
        let runner = export_mod(&plan, work.path().join("mod-src"), prototypes, &options).unwrap();
        let install = Install::locate().unwrap();
        let save = create_save(&install, work.path(), "plan", plan.seed, plan.map_gen_settings.as_ref(), &[]).unwrap();
        let mods = [runner, root.join("mods/gotlap-tail-start")];
        let run = run_benchmark(&install, work.path(), &save, 1200, &mods).unwrap();
        assert_eq!(run.returncode, 0, "{}", run.tail(15));
        let result = parse_trace_text(&fs::read_to_string(run.script_output_dir.join("trace.jsonl")).unwrap()).unwrap();
        assert_eq!(result.reason.as_deref(), Some("goal"));
        assert_eq!((result.warnings.len(), result.errors.len()), (0, 0), "{:?} {:?}", result.warnings, result.errors);
        assert_eq!(result.steps_executed, plan.steps.len());
        assert!(result.events.iter().any(|e| e["event"] == "built" && e["name"] == "locomotive"));
    }

    #[test]
    fn trace_complete_run() {
        let run = parse_trace_text(TRACE).unwrap();
        assert!(run.completed);
        assert_eq!(run.reason.as_deref(), Some("goal"));
        assert_eq!(run.final_tick, Some(50));
        assert_eq!(run.steps_executed, 2);
        assert_eq!(run.warnings.len(), 1);
        assert_eq!(run.warnings[0]["message"], "not enough coal to put");
        assert_eq!(run.errors.len(), 1);
        assert_eq!(run.final_position, Some(json!({"x": 1.5, "y": -2.0})));
        assert_eq!(run.final_inventory, BTreeMap::from([("iron-plate".into(), 7), ("wood".into(), 1)]));
        assert_eq!(run.events.len(), 7);
    }

    #[test]
    fn trace_incomplete_run_uses_last_tick() {
        let text = TRACE.lines().take(5).collect::<Vec<_>>().join("\n");
        let run = parse_trace_text(&text).unwrap();
        assert!(!run.completed);
        assert_eq!(run.reason, None);
        assert_eq!(run.final_tick, Some(20));
        assert_eq!(run.final_position, None);
        assert!(run.final_inventory.is_empty());
    }

    #[test]
    fn trace_empty_inventory_list_and_empty_trace() {
        let run = parse_trace_text(r#"{"event":"complete","tick":3,"reason":"stall","position":{"x":0,"y":0},"inventory":[]}"#).unwrap();
        assert!(run.completed && run.final_inventory.is_empty());
        assert_eq!(run.reason.as_deref(), Some("stall"));
        let empty = parse_trace_text("\n\n").unwrap();
        assert!(!empty.completed);
        assert_eq!(empty.final_tick, None);
        assert_eq!(empty.steps_executed, 0);
        assert!(parse_trace_text("{bad").is_err());
    }

    #[test]
    fn run_result_summary_omits_events() {
        let value = serde_json::to_value(parse_trace_text(TRACE).unwrap()).unwrap();
        let keys: Vec<&str> = value.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["completed", "reason", "final_tick", "steps_executed", "warnings", "errors", "final_position", "final_inventory"]);
    }

    #[test]
    fn stall_ticks_rewritten() {
        let dir = TempDir::new("tastorio-test-").unwrap();
        fs::write(dir.path().join("variables.lua"), "return {\n  GOAL = \"x\",\n  STALL_TICKS = 600,\n}\n").unwrap();
        set_stall_ticks(dir.path(), 1200).unwrap();
        let text = fs::read_to_string(dir.path().join("variables.lua")).unwrap();
        assert!(text.contains("  STALL_TICKS = 1200,\n") && !text.contains("600"));
        fs::write(dir.path().join("variables.lua"), "return {}\n").unwrap();
        assert!(set_stall_ticks(dir.path(), 5).is_err());
    }

    #[test]
    fn temp_dir_removed_on_drop() {
        let path = {
            let dir = TempDir::new("tastorio-test-").unwrap();
            fs::write(dir.path().join("f"), "x").unwrap();
            dir.path().to_path_buf()
        };
        assert!(!path.exists());
    }

    #[test]
    fn write_atomic_and_indent() {
        let dir = TempDir::new("tastorio-test-").unwrap();
        let path = dir.path().join("a/b.json");
        write_atomic(&path, to_json_indented(&json!({"k": [1]}), 1).unwrap()).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "{\n \"k\": [\n  1\n ]\n}");
        assert!(!dir.path().join("a/b.json.tmp").exists());
    }

    #[test]
    fn clusters_by_gap() {
        let tile = |name: &str, x: f64, y: f64| json!({"name": name, "x": x, "y": y, "amount": 10});
        let tiles = vec![
            tile("iron-ore", 10.5, 0.5),
            tile("iron-ore", 12.5, 0.5), // within gap 2 of the first
            tile("iron-ore", 20.5, 0.5), // separate patch
            tile("crude-oil", 30.5, 0.5),
            tile("crude-oil", 40.5, 0.5), // within the oil gap of 12
        ];
        let patches = cluster_patches(&tiles, &json!({"x": 0, "y": 0}));
        let summary: Vec<(String, i64, f64)> = patches
            .iter()
            .map(|p| (p["name"].as_str().unwrap().to_string(), p["tile_count"].as_i64().unwrap(), p["nearest_to_spawn"]["distance"].as_f64().unwrap()))
            .collect();
        assert_eq!(summary.len(), 3);
        assert_eq!(summary[0].0, "iron-ore");
        assert_eq!(summary[0].1, 2);
        assert!((summary[0].2 - 10.5f64.hypot(0.5)).abs() < 1e-12);
        assert_eq!((summary[1].0.as_str(), summary[1].1), ("iron-ore", 1));
        assert_eq!((summary[2].0.as_str(), summary[2].1), ("crude-oil", 2));
        assert_eq!(patches[0]["total_amount"], 20);
        assert_eq!(patches[0]["centroid"]["x"], 11.5);
        assert_eq!(patches[0]["bbox"]["max_x"], 12.5);
    }

    #[test]
    fn nearest_water_tile_centre() {
        let tiles = vec![json!({"name": "water", "x": 5, "y": 5}), json!({"name": "water", "x": -2, "y": 0})];
        let water = nearest_water(&tiles, &json!({"x": 0, "y": 0}));
        assert_eq!(water["x"], -2);
        assert!((water["distance"].as_f64().unwrap() - 1.5f64.hypot(0.5)).abs() < 1e-12);
        assert!(nearest_water(&[], &json!({"x": 0, "y": 0})).is_null());
    }

    #[test]
    fn summarize_normalises_empty_tables() {
        let dump = json!({"seed": 1, "spawn": {"x": 0, "y": 0}, "resources": {}, "cliffs": {}, "crash_site": []});
        let result = summarize_dump(dump).unwrap();
        assert_eq!(result["cliffs"], json!([]));
        assert_eq!(result["trees"], json!([]));
        assert_eq!(result["resource_patches"], json!([]));
        assert!(result["nearest_water"].is_null());
        let map: SeedMap = serde_json::from_value(result.clone()).unwrap();
        assert_eq!(map.seed, Some(1));
        assert_eq!(inspect_summary(&result)["counts"]["resources"], 0);
    }

    #[test]
    fn corpus_patches_golden() {
        let Ok(text) = fs::read_to_string(repo_root().join("runs/corpus/seed-346705522.json")) else { return };
        let stored: Value = serde_json::from_str(&text).unwrap();
        let recomputed = summarize_dump(stored.clone()).unwrap();
        let (ours, theirs) = (recomputed["resource_patches"].as_array().unwrap(), stored["resource_patches"].as_array().unwrap());
        assert_eq!(ours.len(), theirs.len());
        for (a, b) in ours.iter().zip(theirs) {
            assert_eq!(a["name"], b["name"]);
            assert_eq!(a["tile_count"], b["tile_count"]);
            assert_eq!(a["total_amount"], b["total_amount"]);
            for key in ["x", "y", "distance"] {
                let (x, y) = (a["nearest_to_spawn"][key].as_f64().unwrap(), b["nearest_to_spawn"][key].as_f64().unwrap());
                assert!((x - y).abs() < 1e-9);
            }
            assert!((a["centroid"]["x"].as_f64().unwrap() - b["centroid"]["x"].as_f64().unwrap()).abs() < 1e-9);
        }
        assert_eq!(recomputed["nearest_water"]["x"], stored["nearest_water"]["x"]);
        assert_eq!(recomputed["nearest_water"]["y"], stored["nearest_water"]["y"]);
    }
}
