//! Benchmarking a goal's solver across the seed corpus into a `BenchReport`.
//!
//! [`BenchConfig`] names the goal ([`GoalSpec`]), whose `run_seed` is the per-seed pipeline. The caller supplies that
//! pipeline as a `runner` closure; [`run_benchmark`] runs it in parallel, streams one status line per finished seed,
//! and writes the report. Passes are counted against the goal's `target_ticks`.

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::goals::GoalSpec;
use crate::headless::{self, repo_root, to_json_indented, write_atomic};
use crate::types::{BenchReport, BenchSummary, Diagnostic, Plan, Prototypes, RunResult, SeedMap, SeedResult, Severity};
use crate::validator::validate_plan;

/// The original two development seeds used for fast headless showcase & progress-video history.
pub const SHOWCASE_SEEDS: [u64; 2] = [346705522, 3210708451];

/// The Any% development corpus.
pub const DEFAULT_SEEDS: [u64; 10] =
    [346705522, 3210708451, 97138427, 785026941, 1284916307, 1897342061, 2260384597, 2789613842, 3681950274, 4206831593];

/// The 50-seed stress corpus: [`DEFAULT_SEEDS`] followed by 40 seeds, one from each 1/40th slice of the u32 range.
pub const STRESS_SEEDS: [u64; 50] = [
    346705522, 3210708451, 97138427, 785026941, 1284916307, 1897342061, 2260384597, 2789613842, 3681950274, 4206831593,
    36969181, 122348934, 243199510, 340250435, 458297017, 570775806, 731897143, 805562690, 953805108, 1041666534,
    1119917914, 1189893619, 1368197240, 1406981184, 1560005710, 1621918216, 1808004958, 1930307106, 1984887326, 2050920644,
    2227409545, 2298407193, 2415919103, 2488282086, 2681046901, 2697240075, 2854745266, 2955022829, 3041825202, 3188580052,
    3265491695, 3415810105, 3469896004, 3611001870, 3726063128, 3763684631, 3876944608, 4014537280, 4134335601, 4219349475,
];

/// Curated edge-case seeds that exposed bugs or tricky geometry, collected for targeted investigation and regression testing.
pub const EDGE_CASE_SEEDS: &[u64] = &[
    2449426204, // validate/out-of-reach on Steel Axe%
];

/// Directory holding cached seed maps and bench reports.
pub fn corpus_dir() -> PathBuf {
    repo_root().join("runs/corpus")
}

/// Map-gen settings the corpus is generated with.
pub fn map_settings_path() -> PathBuf {
    repo_root().join("plans/any-percent-map-gen.json")
}

pub fn load_map_settings() -> Result<Value> {
    let path = map_settings_path();
    let text = std::fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

/// The cached seed map `runs/corpus/seed-<seed>.json`, inspecting (and caching) the seed if it is missing or lacks
/// `crash_site_debris`.
pub fn cached_seed_map(seed: u64, map_gen_settings: Option<&Value>) -> Result<SeedMap> {
    let cache = corpus_dir().join(format!("seed-{seed}.json"));
    if cache.exists() {
        let text = std::fs::read_to_string(&cache).with_context(|| format!("cannot read {}", cache.display()))?;
        let map: SeedMap = serde_json::from_str(&text).with_context(|| format!("cannot parse {}", cache.display()))?;
        if map.crash_site.is_empty() || !map.crash_site_debris.is_empty() {
            return Ok(map);
        }
    }
    headless::inspect_seed(seed, 128, map_gen_settings, Some(&cache))
}

/// Parse `default` (10 seeds), `showcase` (2 original seeds), `stress50` (50 seeds), `edge` (curated edge cases), or comma-separated unsigned 32-bit seeds.
pub fn parse_seeds(value: &str) -> Result<Vec<u64>, String> {
    match value {
        "default" => return Ok(DEFAULT_SEEDS.to_vec()),
        "showcase" => return Ok(SHOWCASE_SEEDS.to_vec()),
        "stress50" => return Ok(STRESS_SEEDS.to_vec()),
        "edge" | "edge-cases" => return Ok(EDGE_CASE_SEEDS.to_vec()),
        _ => {}
    }
    let seeds: Vec<i128> = value
        .split(',')
        .map(|part| part.trim().parse::<i128>())
        .collect::<Result<_, _>>()
        .map_err(|_| "expected default, showcase, stress50, edge, or comma-separated integer seeds".to_string())?;
    let mut distinct = seeds.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != seeds.len() || seeds.iter().any(|s| !(0..1i128 << 32).contains(s)) {
        return Err("seeds must be distinct unsigned 32-bit integers".to_string());
    }
    Ok(seeds.into_iter().map(|s| s as u64).collect())
}

/// Median: the middle value, or the mean of the two middle values for an even count. `None` when empty.
fn median(values: &[i64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(sorted[n / 2] as f64),
        _ => Some((sorted[n / 2 - 1] + sorted[n / 2]) as f64 / 2.0),
    }
}

/// Summary counts over `results`; passes finishing under `target_ticks` count toward `under_target`.
pub fn summarize(results: &[SeedResult], target_ticks: i64) -> BenchSummary {
    let ticks: Vec<i64> = results.iter().filter(|r| r.status == "PASS").filter_map(|r| r.real_ticks).collect();
    let mut failures: BTreeMap<String, usize> = BTreeMap::new();
    for r in results {
        if let Some(stage) = r.status.strip_prefix("FAIL:") {
            *failures.entry(format!("{stage}/{}", r.reason)).or_default() += 1;
        }
    }
    BenchSummary {
        total: results.len(),
        passed: results.iter().filter(|r| r.status == "PASS").count(),
        validated_only: results.iter().filter(|r| r.status == "VALIDATED").count(),
        median_ticks: median(&ticks),
        min_ticks: ticks.iter().copied().min(),
        max_ticks: ticks.iter().copied().max(),
        under_target: ticks.iter().filter(|&&t| t < target_ticks).count(),
        failures,
    }
}

/// `%g`-style formatting: 6 significant digits, trailing zeros stripped, scientific outside 1e-4..1e6.
pub fn format_g(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    if !value.is_finite() {
        return if value.is_nan() { "nan".into() } else if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sci = format!("{value:.5e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let strip = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() };
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.abs())
    } else {
        strip(&format!("{value:.*}", (5 - exponent) as usize))
    }
}

/// `mm:ss (N ticks)`, or `-` when absent.
pub fn duration(ticks: Option<f64>) -> String {
    let Some(ticks) = ticks else { return "-".into() };
    let total_seconds = (ticks.trunc() as i64).div_euclid(60);
    let (minutes, seconds) = (total_seconds.div_euclid(60), total_seconds.rem_euclid(60));
    format!("{minutes:02}:{seconds:02} ({} ticks)", format_g(ticks))
}

/// [`duration`] for integer tick counts.
pub fn duration_ticks(ticks: Option<i64>) -> String {
    duration(ticks.map(|t| t as f64))
}

/// Label of the `under_target` count, e.g. `Under 12m`, `Under 12m30s`, or `Under 43210 ticks`.
pub fn target_label(target_ticks: i64) -> String {
    let seconds = target_ticks / 60;
    if target_ticks % 3600 == 0 {
        format!("Under {}m", target_ticks / 3600)
    } else if target_ticks % 60 == 0 {
        format!("Under {}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("Under {target_ticks} ticks")
    }
}

/// The per-seed line printed as each seed finishes, ending with `  | <detail>` when the result has one.
pub fn status_line(r: &SeedResult) -> String {
    format!(
        "{:10} {} {}  est={}  real={}  steps={}  warnings={}  errors={}  wall={:.1}s",
        r.seed,
        r.status,
        r.reason,
        duration_ticks(r.est_ticks),
        duration_ticks(r.real_ticks),
        r.steps.map_or("-".to_string(), |s| s.to_string()),
        r.validation_warnings + r.headless_warnings,
        r.validation_errors + r.headless_errors,
        r.wall_seconds,
    ) + &if r.detail.is_empty() { String::new() } else { format!("  | {}", r.detail) }
}

/// The report as JSON in the `runs/corpus/*.json` schema, indented by 2. The median of an odd number of passes is
/// written as an integer, of an even number as a float.
pub fn report_json(report: &BenchReport) -> Result<String> {
    let mut value = serde_json::to_value(report)?;
    if let Some(median) = report.summary.median_ticks
        && report.summary.passed % 2 == 1
        && median.fract() == 0.0
    {
        value["summary"]["median_ticks"] = Value::from(median as i64);
    }
    Ok(to_json_indented(&value, 2)? + "\n")
}

/// Write the report atomically to `path`.
pub fn write_report(path: &Path, report: &BenchReport) -> Result<()> {
    write_atomic(path, report_json(report)?)
}

pub fn read_report(path: &Path) -> Result<BenchReport> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("cannot parse {}", path.display()))
}

/// The benchmarked goal and the report header fields recorded alongside the results.
#[derive(Debug, Clone, Copy)]
pub struct BenchConfig {
    pub goal: &'static GoalSpec,
    pub beam_width: usize,
    pub max_ticks: i64,
    pub skip_headless: bool,
}

/// A seed's benchmark result and the plan produced by its solver, when available.
pub struct SeedRun {
    pub result: SeedResult,
    pub plan: Option<Plan>,
}

/// The benchmark report plus the plans that passed headless verification.
pub struct BenchRun {
    pub report: BenchReport,
    pub plans: BTreeMap<u64, Plan>,
}

/// Validate a goal's `plan` against `seed_map` and, unless `config.skip_headless`, run it headless for
/// `config.max_ticks` ticks with `stall_ticks`, recording the counts and verdict in `result`. A run passes when it
/// reaches the plan's goal with no warnings or errors. `stage` is set to the step in progress, so a goal's `run_seed`
/// can report an error as `FAIL:<stage>`.
pub fn check_plan(
    plan: &Plan,
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    config: &BenchConfig,
    stall_ticks: i64,
    result: &mut SeedResult,
    stage: &mut &'static str,
) -> Result<()> {
    *stage = "validate";
    let diagnostics = validate_plan(plan, prototypes, Some(seed_map));
    if !record_validation(&diagnostics, result) {
        return Ok(());
    }
    if config.skip_headless {
        result.status = "VALIDATED".into();
    } else {
        *stage = "headless";
        let run = headless::run_plan_headless(plan, config.max_ticks, prototypes, stall_ticks)?;
        record_headless(&run, result);
    }
    Ok(())
}

/// One-line description of a validator diagnostic: `step <index> <code>: <message>`.
pub fn diagnostic_detail(d: &Diagnostic) -> String {
    format!("step {} {}: {}", d.step_index, d.code, d.message)
}

/// One-line description of a runner trace warning or error event, e.g.
/// `warning step 356 @25294 build: no steam-engine to build`. Events without a `message` fall back to their JSON.
pub fn headless_event_detail(event: &Value) -> String {
    let Some(message) = event["message"].as_str() else {
        return event.to_string();
    };
    let mut parts = vec![event["event"].as_str().unwrap_or("event").to_string()];
    if let Some(step) = event["step_index"].as_i64() {
        parts.push(format!("step {step}"));
    }
    if let Some(tick) = event["tick"].as_i64() {
        parts.push(format!("@{tick}"));
    }
    let head = parts.join(" ");
    match event["action"].as_str() {
        Some(action) => format!("{head} {action}: {message}"),
        None => format!("{head}: {message}"),
    }
}

/// Record validator counts in `result`. On errors, marks it `FAIL:validate` with the first error and returns false;
/// otherwise the first warning (if any) becomes the detail and it returns true.
pub fn record_validation(diagnostics: &[Diagnostic], result: &mut SeedResult) -> bool {
    let errors: Vec<&Diagnostic> = diagnostics.iter().filter(|d| d.severity == Severity::Error).collect();
    result.validation_errors = errors.len();
    result.validation_warnings = diagnostics.iter().filter(|d| d.severity == Severity::Warning).count();
    if let Some(first) = errors.first() {
        result.status = "FAIL:validate".into();
        result.reason = first.code.clone();
        result.detail = diagnostic_detail(first);
        return false;
    }
    if let Some(warning) = diagnostics.iter().find(|d| d.severity == Severity::Warning) {
        result.detail = diagnostic_detail(warning);
    }
    true
}

/// Record a headless run's verdict in `result`. A run passes when it reaches the plan's goal with no warnings or
/// errors; on failure the first headless error (else warning) replaces any validator detail.
pub fn record_headless(run: &RunResult, result: &mut SeedResult) {
    result.real_ticks = if run.completed { run.final_tick } else { None };
    result.headless_warnings = run.warnings.len();
    result.headless_errors = run.errors.len();
    if run.reason.as_deref() == Some("goal") && run.warnings.is_empty() && run.errors.is_empty() {
        result.status = "PASS".into();
        return;
    }
    result.status = "FAIL:headless".into();
    result.reason = match run.reason.as_deref() {
        Some("goal") => (if run.errors.is_empty() { "warnings" } else { "errors" }).into(),
        Some(other) => other.into(),
        None => "tick limit".into(),
    };
    if let Some(first) = run.errors.first().or(run.warnings.first()) {
        result.detail = headless_event_detail(first);
    }
}

/// Write `plan` to `<dir>/seed-<seed>.json`.
pub fn save_seed_plan(dir: &Path, seed: u64, plan: &Plan) -> Result<PathBuf> {
    let path = dir.join(format!("seed-{seed}.json"));
    plan.save(&path)?;
    Ok(path)
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

/// Run `runner` for each seed on up to `workers` threads, printing [`status_line`] as each seed finishes, and write
/// the report (results in `seeds` order) atomically to `out_path` when given.
///
/// `wall_seconds` is measured here around each `runner` call. A panicking runner yields `FAIL:worker`. With
/// `save_plans`, every produced plan (passing or not) is written there as `seed-<N>.json` as its seed finishes.
pub fn run_benchmark<F>(
    seeds: &[u64],
    workers: usize,
    config: BenchConfig,
    runner: F,
    out_path: Option<&Path>,
    save_plans: Option<&Path>,
) -> Result<BenchRun>
where
    F: Fn(u64) -> SeedRun + Sync,
{
    ensure!(workers >= 1, "workers must be positive");
    if let Some(dir) = save_plans {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.min(seeds.len()).max(1))
        .build()
        .context("cannot build worker pool")?;
    let runs: Vec<SeedRun> = pool.install(|| {
        seeds
            .par_iter()
            .map(|&seed| {
                let start = Instant::now();
                let mut run = match catch_unwind(AssertUnwindSafe(|| runner(seed))) {
                    Ok(run) => run,
                    Err(payload) => {
                        let mut failed = SeedResult::new(seed, "FAIL:worker");
                        failed.reason = "panic".into();
                        failed.detail = panic_message(payload.as_ref());
                        SeedRun { result: failed, plan: None }
                    }
                };
                if let (Some(dir), Some(plan)) = (save_plans, &run.plan)
                    && let Err(e) = save_seed_plan(dir, seed, plan)
                {
                    eprintln!("{seed}: cannot save plan: {e:#}");
                }
                let result = &mut run.result;
                result.wall_seconds = (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
                let mut stdout = std::io::stdout().lock();
                let _ = writeln!(stdout, "{}", status_line(result));
                let _ = stdout.flush();
                run
            })
            .collect()
    });
    let mut results = Vec::with_capacity(runs.len());
    let mut plans = BTreeMap::new();
    for SeedRun { result, plan } in runs {
        if result.status == "PASS" && let Some(plan) = plan {
            plans.insert(result.seed, plan);
        }
        results.push(result);
    }
    let report = BenchReport {
        goal: config.goal.name.into(),
        beam_width: config.beam_width,
        max_ticks: config.max_ticks,
        target_ticks: config.goal.target_ticks,
        skip_headless: config.skip_headless,
        summary: summarize(&results, config.goal.target_ticks),
        results,
    };
    if let Some(path) = out_path {
        write_report(path, &report)?;
    }
    Ok(BenchRun { report, plans })
}

/// The closing summary block printed after the per-seed lines.
pub fn summary_text(report: &BenchReport, out_path: &Path) -> String {
    let s = &report.summary;
    let mut lines = vec![format!("\nVerified passes   {}/{}", s.passed, s.total)];
    if report.skip_headless {
        lines.push(format!("Validated only    {}/{}", s.validated_only, s.total));
    }
    lines.push(format!("{:17} {}", "Median finish", duration(s.median_ticks)));
    lines.push(format!("{:17} {}", "Min finish", duration_ticks(s.min_ticks)));
    lines.push(format!("{:17} {}", "Max finish", duration_ticks(s.max_ticks)));
    lines.push(format!("{:17} {}", target_label(report.target_ticks), s.under_target));
    for (failure, count) in &s.failures {
        lines.push(format!("  {failure}  {count}"));
    }
    lines.push(format!("Report            {}", out_path.display()));
    lines.join("\n")
}

/// Rank of a status for flip detection: PASS > VALIDATED > any failure.
fn status_rank(status: &str) -> u8 {
    match status {
        "PASS" => 2,
        "VALIDATED" => 1,
        _ => 0,
    }
}

/// A signed tick delta with seconds, e.g. `+412 (+6.9s)`; `0` when equal.
pub fn tick_delta(delta: i64) -> String {
    if delta == 0 {
        return "0".into();
    }
    format!("{delta:+} ({:+.1}s)", delta as f64 / 60.0)
}

/// `new - old` as [`tick_delta`], or `-` when either side is missing.
fn optional_delta(old: Option<i64>, new: Option<i64>) -> String {
    match (old, new) {
        (Some(old), Some(new)) => tick_delta(new - old),
        _ => "-".into(),
    }
}

/// Median/min/max over `est_ticks` of the non-failed (PASS or VALIDATED) results.
fn est_stats(report: &BenchReport) -> (Option<f64>, Option<i64>, Option<i64>) {
    let ticks: Vec<i64> = report.results.iter().filter(|r| status_rank(&r.status) > 0).filter_map(|r| r.est_ticks).collect();
    (median(&ticks), ticks.iter().copied().min(), ticks.iter().copied().max())
}

/// Seed-level verdict comparing `old` to `new`: a status flip wins over a tick change on the compared measure.
fn seed_verdict(old: &SeedResult, new: &SeedResult, ticks: fn(&SeedResult) -> Option<i64>) -> &'static str {
    match status_rank(&new.status).cmp(&status_rank(&old.status)) {
        std::cmp::Ordering::Less => "REGRESSED",
        std::cmp::Ordering::Greater => "FIXED",
        std::cmp::Ordering::Equal => match (ticks(old), ticks(new)) {
            _ if status_rank(&new.status) == 0 => "",
            (Some(o), Some(n)) if n > o => "slower",
            (Some(o), Some(n)) if n < o => "faster",
            _ => "",
        },
    }
}

/// A diff of `new` against `baseline`: a warning when they differ in goal or target, summary deltas, a per-seed table
/// for shared seeds (status flips and tick deltas, with regressions flagged), and seeds present on only one side.
/// Finish times are compared on `real_ticks`, or on `est_ticks` when either report skipped headless verification.
pub fn format_comparison(new: &BenchReport, baseline: &BenchReport) -> String {
    let (n, b) = (&new.summary, &baseline.summary);
    let use_est = new.skip_headless || baseline.skip_headless;
    let mut lines = vec!["\nComparison against baseline".to_string()];
    if new.goal != baseline.goal {
        lines.push(format!("Warning: goal {} differs from the baseline's goal {}", new.goal, baseline.goal));
    } else if new.target_ticks != baseline.target_ticks {
        lines.push(format!(
            "Warning: target {} ticks differs from the baseline's target {} ticks",
            new.target_ticks, baseline.target_ticks
        ));
    }
    let count = |label: &str, old: usize, new_value: usize, old_total: usize, new_total: usize| {
        let delta = new_value as i64 - old as i64;
        let delta = if delta == 0 { String::new() } else { format!("  ({delta:+})") };
        format!("{label:17} {old}/{old_total} -> {new_value}/{new_total}{delta}")
    };
    lines.push(count("Verified passes", b.passed, n.passed, b.total, n.total));
    if use_est {
        lines.push(count("Validated only", b.validated_only, n.validated_only, b.total, n.total));
    }
    let stat = |label: &str, old: Option<f64>, new_value: Option<f64>| {
        let delta = match (old, new_value) {
            (Some(o), Some(nv)) => format!("  {}", tick_delta((nv - o).round() as i64)),
            _ => String::new(),
        };
        format!("{label:17} {} -> {}{delta}", duration(old), duration(new_value))
    };
    let f = |v: Option<i64>| v.map(|t| t as f64);
    lines.push(stat("Median finish", b.median_ticks, n.median_ticks));
    lines.push(stat("Min finish", f(b.min_ticks), f(n.min_ticks)));
    lines.push(stat("Max finish", f(b.max_ticks), f(n.max_ticks)));
    if use_est {
        let (bm, bmin, bmax) = est_stats(baseline);
        let (nm, nmin, nmax) = est_stats(new);
        lines.push(stat("Median estimate", bm, nm));
        lines.push(stat("Min estimate", f(bmin), f(nmin)));
        lines.push(stat("Max estimate", f(bmax), f(nmax)));
    }
    let delta = n.under_target as i64 - b.under_target as i64;
    let delta = if delta == 0 { String::new() } else { format!("  ({delta:+})") };
    lines.push(format!("{:17} {} -> {}{delta}", target_label(new.target_ticks), b.under_target, n.under_target));

    let old_by_seed: BTreeMap<u64, &SeedResult> = baseline.results.iter().map(|r| (r.seed, r)).collect();
    let new_seeds: std::collections::BTreeSet<u64> = new.results.iter().map(|r| r.seed).collect();
    let ticks: fn(&SeedResult) -> Option<i64> = if use_est { |r| r.est_ticks } else { |r| r.real_ticks };
    let shared: Vec<(&SeedResult, &SeedResult)> =
        new.results.iter().filter_map(|r| old_by_seed.get(&r.seed).map(|&old| (old, r))).collect();
    if !shared.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "{:>10}  {:30}  {:20}  {:20}  {}",
            "seed", "status", "est delta", "real delta", "verdict"
        ));
        let (mut regressed, mut fixed, mut slower, mut faster) = (0, 0, 0, 0);
        for (old, new_result) in &shared {
            let status = if old.status == new_result.status {
                new_result.status.clone()
            } else {
                format!("{} -> {}", old.status, new_result.status)
            };
            let verdict = seed_verdict(old, new_result, ticks);
            match verdict {
                "REGRESSED" => regressed += 1,
                "FIXED" => fixed += 1,
                "slower" => slower += 1,
                "faster" => faster += 1,
                _ => {}
            }
            let marker = if verdict == "REGRESSED" { "!!" } else { "  " };
            lines.push(
                format!(
                    "{:>10}  {status:30}  {:20}  {:20}  {marker}{verdict}",
                    new_result.seed,
                    optional_delta(old.est_ticks, new_result.est_ticks),
                    optional_delta(old.real_ticks, new_result.real_ticks),
                )
                .trim_end()
                .to_string(),
            );
        }
        lines.push(format!(
            "Shared seeds {}: {regressed} regressed, {fixed} fixed, {slower} slower, {faster} faster ({} ticks)",
            shared.len(),
            if use_est { "est" } else { "real" },
        ));
    }
    let only_new: Vec<String> =
        new.results.iter().filter(|r| !old_by_seed.contains_key(&r.seed)).map(|r| r.seed.to_string()).collect();
    let only_old: Vec<String> =
        baseline.results.iter().filter(|r| !new_seeds.contains(&r.seed)).map(|r| r.seed.to_string()).collect();
    if !only_new.is_empty() {
        lines.push(format!("Only in new ({}): {}", only_new.len(), only_new.join(", ")));
    }
    if !only_old.is_empty() {
        lines.push(format!("Only in baseline ({}): {}", only_old.len(), only_old.join(", ")));
    }
    lines.join("\n")
}

/// Process exit code: 1 if any seed failed.
pub fn exit_code(report: &BenchReport) -> i32 {
    i32::from(!report.summary.failures.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goals::steel_axe::SPEC;
    use crate::headless::TempDir;

    const TARGET: i64 = 12 * 3600;

    fn result(seed: u64, status: &str, reason: &str, real: Option<i64>) -> SeedResult {
        let mut r = SeedResult::new(seed, status);
        r.reason = reason.into();
        r.real_ticks = real;
        r
    }

    #[test]
    fn parse_seeds_variants() {
        assert_eq!(parse_seeds("default").unwrap(), DEFAULT_SEEDS.to_vec());
        assert_eq!(parse_seeds("edge").unwrap(), EDGE_CASE_SEEDS.to_vec());
        assert_eq!(parse_seeds("edge-cases").unwrap(), EDGE_CASE_SEEDS.to_vec());
        assert_eq!(parse_seeds("1,2,4294967295").unwrap(), vec![1, 2, 4294967295]);
        assert_eq!(parse_seeds("0").unwrap(), vec![0]);
        assert!(parse_seeds("1,x").unwrap_err().contains("comma-separated"));
        assert!(parse_seeds("").is_err());
        assert!(parse_seeds("1,1").unwrap_err().contains("distinct"));
        assert!(parse_seeds("4294967296").unwrap_err().contains("32-bit"));
        assert!(parse_seeds("-1").unwrap_err().contains("32-bit"));
    }

    #[test]
    fn summarize_counts() {
        let results = vec![
            result(1, "PASS", "", Some(44000)),
            result(2, "PASS", "", Some(40000)),
            result(3, "PASS", "", Some(50000)),
            result(4, "FAIL:headless", "warnings", Some(48000)),
            result(5, "FAIL:headless", "warnings", None),
            result(6, "FAIL:optimize", "RuntimeError", None),
            result(7, "VALIDATED", "", None),
        ];
        let s = summarize(&results, TARGET);
        assert_eq!((s.total, s.passed, s.validated_only), (7, 3, 1));
        assert_eq!(s.median_ticks, Some(44000.0));
        assert_eq!((s.min_ticks, s.max_ticks), (Some(40000), Some(50000)));
        assert_eq!(s.under_target, 1);
        assert_eq!(summarize(&results, 44001).under_target, 2);
        assert_eq!(summarize(&results, 40000).under_target, 0);
        assert_eq!(
            s.failures,
            BTreeMap::from([("headless/warnings".into(), 2), ("optimize/RuntimeError".into(), 1)])
        );
        let keys: Vec<&String> = s.failures.keys().collect();
        assert_eq!(keys, ["headless/warnings", "optimize/RuntimeError"]);
    }

    #[test]
    fn summarize_even_and_empty() {
        let s = summarize(&[result(1, "PASS", "", Some(100)), result(2, "PASS", "", Some(201))], TARGET);
        assert_eq!(s.median_ticks, Some(150.5));
        let empty = summarize(&[], TARGET);
        assert_eq!((empty.median_ticks, empty.min_ticks, empty.max_ticks), (None, None, None));
        assert!(empty.failures.is_empty());
    }

    #[test]
    fn duration_formats() {
        assert_eq!(duration(None), "-");
        assert_eq!(duration_ticks(Some(48493)), "13:28 (48493 ticks)");
        assert_eq!(duration_ticks(Some(0)), "00:00 (0 ticks)");
        assert_eq!(duration(Some(47605.5)), "13:13 (47605.5 ticks)");
        assert_eq!(duration(Some(47605.25)), "13:13 (47605.2 ticks)");
        assert_eq!(duration_ticks(Some(6_000_000)), "1666:40 (6e+06 ticks)");
    }

    #[test]
    fn target_labels() {
        assert_eq!(target_label(12 * 3600), "Under 12m");
        assert_eq!(target_label(750 * 60), "Under 12m30s");
        assert_eq!(target_label(43210), "Under 43210 ticks");
    }

    #[test]
    fn format_g_golden() {
        for (value, text) in [
            (1.0, "1"),
            (0.5, "0.5"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-2.5, "-2.5"),
            (999999.5, "1e+06"),
        ] {
            assert_eq!(format_g(value), text, "{value}");
        }
    }

    #[test]
    fn status_line_format() {
        let mut r = result(97138427, "PASS", "", Some(44989));
        r.est_ticks = Some(44578);
        r.steps = Some(465);
        r.validation_warnings = 1;
        r.headless_warnings = 2;
        r.wall_seconds = 112.716;
        assert_eq!(
            status_line(&r),
            "  97138427 PASS   est=12:22 (44578 ticks)  real=12:29 (44989 ticks)  steps=465  warnings=3  errors=0  wall=112.7s"
        );
        assert!(status_line(&SeedResult::new(1, "FAIL:inspect")).contains("est=-  real=-  steps=-"));
    }

    #[test]
    fn report_json_schema() {
        let results = vec![result(1, "PASS", "", Some(44749))];
        let report = report(false, results);
        let text = report_json(&report).unwrap();
        assert!(text.starts_with(concat!(
            "{\n  \"goal\": \"steel-axe\",\n  \"beam_width\": 20,\n  \"max_ticks\": 70000,\n",
            "  \"target_ticks\": 43200,\n  \"skip_headless\": false,\n  \"summary\": {"
        )));
        assert!(text.contains("\"median_ticks\": 44749,"));
        assert!(text.contains("\"under_target\": 0,") && !text.contains("under_12m"));
        assert!(text.ends_with("}\n"));
        let back: BenchReport = serde_json::from_str(&text).unwrap();
        assert_eq!(back, report);
    }

    #[test]
    fn corpus_report_round_trips() {
        let path = corpus_dir().join("baseline.json");
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        let report = read_report(&path).unwrap();
        assert_eq!(summarize(&report.results, report.target_ticks), report.summary);
        // Re-serialized, the report gains its defaulted goal and target and renames the summary's `under_12m`.
        let mut original: Value = serde_json::from_str(&text).unwrap();
        original["goal"] = Value::from(report.goal.clone());
        original["target_ticks"] = Value::from(report.target_ticks);
        if let Some(under) = original["summary"].as_object_mut().and_then(|s| s.remove("under_12m")) {
            original["summary"]["under_target"] = under;
        }
        let ours: Value = serde_json::from_str(&report_json(&report).unwrap()).unwrap();
        assert_eq!(ours, original);
    }

    #[test]
    fn old_format_report_defaults_to_steel_axe() {
        let text = r#"{
            "beam_width": 20, "max_ticks": 70000, "skip_headless": true,
            "summary": {"total": 1, "passed": 1, "validated_only": 0, "median_ticks": 40000, "min_ticks": 40000,
                        "max_ticks": 40000, "under_12m": 1, "failures": {}},
            "results": [{"seed": 1, "status": "PASS", "real_ticks": 40000}]
        }"#;
        let report: BenchReport = serde_json::from_str(text).unwrap();
        assert_eq!((report.goal.as_str(), report.target_ticks), ("steel-axe", 43200));
        assert_eq!(report.summary.under_target, 1);
        assert_eq!(report.summary, summarize(&report.results, report.target_ticks));
    }

    #[test]
    fn corpus_reports_parse() {
        let Ok(entries) = std::fs::read_dir(corpus_dir()) else { return };
        for entry in entries {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if !name.ends_with(".json") || name.starts_with("seed-") {
                continue;
            }
            // Only files shaped like bench reports; other JSON (plans, seed maps) may also be saved here.
            let Ok(Value::Object(fields)) = serde_json::from_str::<Value>(&std::fs::read_to_string(&path).unwrap()) else {
                continue;
            };
            if fields.contains_key("results") && fields.contains_key("summary") {
                read_report(&path).unwrap_or_else(|e| panic!("{e:#}"));
            }
        }
    }

    #[test]
    fn run_benchmark_parallel_ordered_and_written() {
        let dir = TempDir::new("tastorio-bench-test-").unwrap();
        let out = dir.path().join("sub/report.json");
        let plans_dir = dir.path().join("plans/nested");
        let config = BenchConfig { goal: &SPEC, beam_width: 3, max_ticks: 100, skip_headless: true };
        let seeds = [5, 1, 4, 2, 3];
        let BenchRun { report, plans } = run_benchmark(
            &seeds,
            3,
            config,
            |seed| {
                std::thread::sleep(std::time::Duration::from_millis(10 * seed));
                let result = match seed {
                    4 => panic!("boom {seed}"),
                    2 => result(seed, "FAIL:validate", "E1", None),
                    _ => result(seed, "PASS", "", Some(1000 * seed as i64)),
                };
                SeedRun { result, plan: Some(Plan::new(SPEC.goal, Some(seed))) }
            },
            Some(&out),
            Some(&plans_dir),
        )
        .unwrap();
        for seed in [1, 2, 3, 5] {
            assert_eq!(Plan::load(&plans_dir.join(format!("seed-{seed}.json"))).unwrap(), Plan::new(SPEC.goal, Some(seed)));
        }
        assert!(!plans_dir.join("seed-4.json").exists(), "a panicking seed has no plan");
        assert_eq!(report.results.iter().map(|r| r.seed).collect::<Vec<_>>(), seeds);
        assert_eq!((report.goal.as_str(), report.target_ticks), ("steel-axe", 43200));
        assert_eq!(report.results[2].status, "FAIL:worker");
        assert_eq!(report.results[2].detail, "boom 4");
        assert!(report.results.iter().all(|r| r.wall_seconds > 0.0));
        assert_eq!(report.summary.passed, 3);
        assert_eq!(plans.keys().copied().collect::<Vec<_>>(), [1, 3, 5]);
        assert_eq!(report.summary.median_ticks, Some(3000.0));
        assert_eq!(exit_code(&report), 1);
        assert_eq!(read_report(&out).unwrap(), report);
        assert!(!dir.path().join("sub/report.json.tmp").exists());
        let text = summary_text(&report, &out);
        assert!(text.contains("Verified passes   3/5") && text.contains("Validated only    0/5"));
        assert!(text.contains("Median finish     00:50 (3000 ticks)"));
        assert!(text.contains("  validate/E1  1") && text.contains("  worker/panic  1"));
        assert!(text.contains("Under 12m         3\n"));
        assert!(run_benchmark(&seeds, 0, config, |_| unreachable!(), None, None).is_err());
    }

    fn diagnostic(step_index: usize, severity: Severity, code: &str, message: &str) -> Diagnostic {
        Diagnostic { step_index, severity, code: code.into(), message: message.into() }
    }

    #[test]
    fn validation_detail_surfaces_first_warning_or_error() {
        let warn = |i, code| diagnostic(i, Severity::Warning, code, &format!("{code} message"));
        let mut r = SeedResult::new(1, "");
        assert!(record_validation(&[warn(7, "W1"), warn(9, "W2")], &mut r));
        assert_eq!((r.validation_warnings, r.validation_errors, r.detail.as_str()), (2, 0, "step 7 W1: W1 message"));
        assert!(status_line(&r).ends_with("  | step 7 W1: W1 message"));

        let mut r = SeedResult::new(1, "");
        let error = diagnostic(3, Severity::Error, "E1", "out of reach");
        assert!(!record_validation(&[warn(1, "W1"), error], &mut r));
        assert_eq!((r.status.as_str(), r.reason.as_str(), r.detail.as_str()), ("FAIL:validate", "E1", "step 3 E1: out of reach"));
        assert_eq!((r.validation_warnings, r.validation_errors), (1, 1));

        let mut r = SeedResult::new(1, "");
        assert!(record_validation(&[], &mut r));
        assert_eq!(r.detail, "");
        assert!(status_line(&r).ends_with("wall=0.0s"));
    }

    fn run_result(reason: Option<&str>, warnings: Vec<Value>, errors: Vec<Value>) -> RunResult {
        RunResult {
            completed: reason.is_some(),
            reason: reason.map(Into::into),
            final_tick: Some(40000),
            steps_executed: 10,
            warnings,
            errors,
            final_position: None,
            final_inventory: BTreeMap::new(),
            events: Vec::new(),
        }
    }

    #[test]
    fn headless_detail_surfaces_first_error_then_warning() {
        let warning = serde_json::json!({"event": "warning", "step_index": 356, "task_id": 357, "action": "build",
            "message": "no steam-engine to build", "tick": 25294});
        let error = serde_json::json!({"event": "error", "step_index": 12, "message": "boom", "tick": 99});
        assert_eq!(headless_event_detail(&warning), "warning step 356 @25294 build: no steam-engine to build");
        assert_eq!(headless_event_detail(&error), "error step 12 @99: boom");
        assert_eq!(headless_event_detail(&serde_json::json!({"x": 1})), "{\"x\":1}");

        let validated = |detail: &str| {
            let mut r = SeedResult::new(1, "");
            r.detail = detail.into();
            r
        };
        let mut r = validated("step 7 W1: w");
        record_headless(&run_result(Some("goal"), vec![warning.clone()], vec![error.clone()]), &mut r);
        assert_eq!((r.status.as_str(), r.reason.as_str(), r.detail.as_str()), ("FAIL:headless", "errors", "error step 12 @99: boom"));
        assert_eq!((r.headless_warnings, r.headless_errors, r.real_ticks), (1, 1, Some(40000)));

        let mut r = validated("");
        record_headless(&run_result(Some("goal"), vec![warning], vec![]), &mut r);
        assert_eq!((r.reason.as_str(), r.detail.as_str()), ("warnings", "warning step 356 @25294 build: no steam-engine to build"));

        let mut r = validated("step 7 W1: w");
        record_headless(&run_result(None, vec![], vec![]), &mut r);
        assert_eq!((r.status.as_str(), r.reason.as_str(), r.detail.as_str(), r.real_ticks), ("FAIL:headless", "tick limit", "step 7 W1: w", None));

        let mut r = validated("step 7 W1: w");
        record_headless(&run_result(Some("goal"), vec![], vec![]), &mut r);
        assert_eq!((r.status.as_str(), r.real_ticks), ("PASS", Some(40000)));
    }

    #[test]
    fn parse_seeds_stress50() {
        let seeds = parse_seeds("stress50").unwrap();
        assert_eq!(seeds.len(), 50);
        assert_eq!(seeds[..10], DEFAULT_SEEDS);
        let distinct: std::collections::BTreeSet<u64> = seeds.iter().copied().collect();
        assert_eq!(distinct.len(), 50);
        assert!(seeds.iter().all(|&s| s < 1 << 32));
        // The 40 extra seeds each fall in their own 1/40th slice of the u32 range.
        let width = (1u64 << 32) / 40;
        let slices: Vec<u64> = seeds[10..].iter().map(|s| s / width).collect();
        assert_eq!(slices, (0..40).collect::<Vec<_>>());
        assert!(parse_seeds("stress").unwrap_err().contains("stress50"));
    }

    #[test]
    fn tick_delta_formats() {
        assert_eq!(tick_delta(0), "0");
        assert_eq!(tick_delta(412), "+412 (+6.9s)");
        assert_eq!(tick_delta(-60), "-60 (-1.0s)");
    }

    fn report(skip_headless: bool, results: Vec<SeedResult>) -> BenchReport {
        BenchReport {
            goal: SPEC.name.into(),
            beam_width: 20,
            max_ticks: 70000,
            target_ticks: SPEC.target_ticks,
            skip_headless,
            summary: summarize(&results, SPEC.target_ticks),
            results,
        }
    }

    fn row<'a>(text: &'a str, seed: u64) -> &'a str {
        let prefix = format!("{seed:>10}  ");
        text.lines().find(|l| l.starts_with(&prefix)).unwrap_or_else(|| panic!("no row for {seed} in\n{text}"))
    }

    #[test]
    fn comparison_real_ticks() {
        let with_est = |mut r: SeedResult, est: i64| {
            r.est_ticks = Some(est);
            r
        };
        let baseline = report(
            false,
            vec![
                with_est(result(1, "PASS", "", Some(44000)), 43000),
                with_est(result(2, "PASS", "", Some(40000)), 39000),
                result(3, "FAIL:headless", "warnings", None),
                result(4, "PASS", "", Some(50000)),
                result(5, "FAIL:optimize", "E", None),
                result(6, "PASS", "", Some(41000)),
            ],
        );
        let new = report(
            false,
            vec![
                with_est(result(1, "PASS", "", Some(43400)), 42500),
                with_est(result(2, "PASS", "", Some(40120)), 39000),
                result(3, "PASS", "", Some(42000)),
                result(4, "FAIL:headless", "warnings", Some(51000)),
                result(5, "FAIL:validate", "E2", None),
                result(7, "PASS", "", Some(30000)),
            ],
        );
        let text = format_comparison(&new, &baseline);
        assert!(text.starts_with("\nComparison against baseline\n"));
        assert!(text.contains("Verified passes   4/6 -> 4/6\n"), "{text}");
        assert!(!text.contains("Validated only") && !text.contains("estimate"));
        // Baseline passes 40000,41000,44000,50000; new passes 30000,40120,42000,43400.
        assert!(text.contains("Median finish     11:48 (42500 ticks) -> 11:24 (41060 ticks)  -1440 (-24.0s)"), "{text}");
        assert!(text.contains("Min finish        11:06 (40000 ticks) -> 08:20 (30000 ticks)  -10000 (-166.7s)"));
        assert!(text.contains("Max finish        13:53 (50000 ticks) -> 12:03 (43400 ticks)  -6600 (-110.0s)"));
        assert!(text.contains("Under 12m         2 -> 3  (+1)\n"));
        let r1 = row(&text, 1);
        assert!(r1.contains(" PASS ") && r1.contains("-500 (-8.3s)") && r1.contains("-600 (-10.0s)") && r1.ends_with("  faster"));
        let r2 = row(&text, 2);
        assert!(r2.contains("  0  ") && r2.contains("+120 (+2.0s)") && r2.ends_with("  slower"));
        assert!(row(&text, 3).contains("FAIL:headless -> PASS") && row(&text, 3).ends_with("  FIXED"));
        assert!(row(&text, 4).contains("PASS -> FAIL:headless") && row(&text, 4).ends_with("!!REGRESSED"));
        assert!(row(&text, 4).contains("+1000 (+16.7s)"));
        let r5 = row(&text, 5);
        assert!(r5.contains("FAIL:optimize -> FAIL:validate") && !r5.contains("REGRESSED") && r5.ends_with('-'));
        assert!(text.contains("Shared seeds 5: 1 regressed, 1 fixed, 1 slower, 1 faster (real ticks)"));
        assert!(text.contains("Only in new (1): 7"));
        assert!(text.contains("Only in baseline (1): 6"));
        assert!(!text.lines().any(|l| l.starts_with("         6  ") || l.starts_with("         7  ")));
    }

    #[test]
    fn comparison_skip_headless_uses_est_ticks() {
        let validated = |seed, est| {
            let mut r = result(seed, "VALIDATED", "", None);
            r.est_ticks = Some(est);
            r
        };
        let baseline = report(true, vec![validated(1, 45000), validated(2, 46000), result(3, "FAIL:validate", "E", None)]);
        let mut failed = result(2, "FAIL:validate", "E", None);
        failed.est_ticks = Some(1);
        let new = report(true, vec![validated(1, 45300), failed, validated(3, 44000)]);
        let text = format_comparison(&new, &baseline);
        assert!(text.contains("Validated only    2/3 -> 2/3"), "{text}");
        assert!(text.contains("Median finish     - -> -"));
        // Estimate stats ignore failed seeds, including the failed seed's est_ticks.
        assert!(text.contains("Median estimate   12:38 (45500 ticks) -> 12:24 (44650 ticks)  -850 (-14.2s)"), "{text}");
        assert!(text.contains("Min estimate      12:30 (45000 ticks) -> 12:13 (44000 ticks)  -1000 (-16.7s)"));
        assert!(text.contains("Max estimate      12:46 (46000 ticks) -> 12:35 (45300 ticks)  -700 (-11.7s)"));
        assert!(row(&text, 1).contains("+300 (+5.0s)") && row(&text, 1).ends_with("  slower"));
        assert!(row(&text, 2).contains("VALIDATED -> FAIL:validate") && row(&text, 2).ends_with("!!REGRESSED"));
        assert!(row(&text, 3).contains("FAIL:validate -> VALIDATED") && row(&text, 3).ends_with("  FIXED"));
        assert!(text.contains("Shared seeds 3: 1 regressed, 1 fixed, 1 slower, 0 faster (est ticks)"));
        assert!(!text.contains("Only in"));
    }

    #[test]
    fn comparison_disjoint_seed_sets() {
        let baseline = report(false, vec![result(1, "PASS", "", Some(40000)), result(2, "PASS", "", Some(41000))]);
        let new = report(false, vec![result(3, "PASS", "", Some(42000))]);
        let text = format_comparison(&new, &baseline);
        assert!(text.contains("Verified passes   2/2 -> 1/1  (-1)"), "{text}");
        assert!(text.contains("Under 12m         2 -> 1  (-1)"));
        assert!(!text.contains("Shared seeds") && !text.contains("verdict"));
        assert!(text.contains("Only in new (1): 3"));
        assert!(text.contains("Only in baseline (2): 1, 2"));
        let empty = format_comparison(&report(false, vec![]), &report(false, vec![]));
        assert!(empty.contains("Median finish     - -> -") && !empty.contains("Only in"));
        assert!(!empty.contains("Warning"));
    }

    #[test]
    fn comparison_warns_on_goal_or_target_mismatch() {
        let baseline = report(false, vec![result(1, "PASS", "", Some(40000))]);
        let mut new = report(false, vec![result(1, "PASS", "", Some(40000))]);
        new.target_ticks = 750 * 60;
        let text = format_comparison(&new, &baseline);
        assert!(text.contains("\nWarning: target 45000 ticks differs from the baseline's target 43200 ticks\n"), "{text}");
        assert!(text.contains("Under 12m30s      1 -> 1\n"), "{text}");
        new.goal = "other".into();
        let text = format_comparison(&new, &baseline);
        assert!(text.contains("\nWarning: goal other differs from the baseline's goal steel-axe\n"), "{text}");
        assert!(!text.contains("Warning: target"));
    }
}
