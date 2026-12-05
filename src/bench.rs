//! Benchmarking the Steel Axe% solver across the seed corpus into a `BenchReport`.
//!
//! Port of `tastorio/bench.py`. The per-seed pipeline is supplied by the caller as a `runner` closure;
//! [`run_benchmark`] runs it in parallel, streams one status line per finished seed, and writes the report.

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::headless::{self, repo_root, to_json_indented, write_atomic};
use crate::types::{BenchReport, BenchSummary, SeedMap, SeedResult};

/// The Any% development corpus.
pub const DEFAULT_SEEDS: [u64; 10] =
    [346705522, 3210708451, 97138427, 785026941, 1284916307, 1897342061, 2260384597, 2789613842, 3681950274, 4206831593];

/// Ticks under which a pass counts toward `under_12m`.
pub const TWELVE_MINUTES: i64 = 12 * 3600;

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

/// The cached seed map `runs/corpus/seed-<seed>.json`, inspecting (and caching) the seed if it is missing.
pub fn cached_seed_map(seed: u64, map_gen_settings: Option<&Value>) -> Result<SeedMap> {
    let cache = corpus_dir().join(format!("seed-{seed}.json"));
    if cache.exists() {
        let text = std::fs::read_to_string(&cache).with_context(|| format!("cannot read {}", cache.display()))?;
        return serde_json::from_str(&text).with_context(|| format!("cannot parse {}", cache.display()));
    }
    headless::inspect_seed(seed, 128, map_gen_settings, Some(&cache))
}

/// Parse `default` or comma-separated distinct unsigned 32-bit seeds.
pub fn parse_seeds(value: &str) -> Result<Vec<u64>, String> {
    if value == "default" {
        return Ok(DEFAULT_SEEDS.to_vec());
    }
    let seeds: Vec<i128> = value
        .split(',')
        .map(|part| part.trim().parse::<i128>())
        .collect::<Result<_, _>>()
        .map_err(|_| "expected default or comma-separated integer seeds".to_string())?;
    let mut distinct = seeds.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != seeds.len() || seeds.iter().any(|s| !(0..1i128 << 32).contains(s)) {
        return Err("seeds must be distinct unsigned 32-bit integers".to_string());
    }
    Ok(seeds.into_iter().map(|s| s as u64).collect())
}

/// Python's `statistics.median`.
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

pub fn summarize(results: &[SeedResult]) -> BenchSummary {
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
        under_12m: ticks.iter().filter(|&&t| t < TWELVE_MINUTES).count(),
        failures,
    }
}

/// Python's `format(value, "g")`: 6 significant digits, trailing zeros stripped, scientific outside 1e-4..1e6.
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

/// The per-seed line printed as each seed finishes.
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
    )
}

/// The report as JSON in the `runs/corpus/*.json` schema (`json.dumps(report, indent=2)`). Like Python's
/// `statistics.median`, the median of an odd number of passes is written as an integer, of an even number as a float.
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

/// Report header fields recorded alongside the results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchConfig {
    pub beam_width: usize,
    pub max_ticks: i64,
    pub skip_headless: bool,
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
/// `wall_seconds` is measured here around each `runner` call. A panicking runner yields `FAIL:worker`.
pub fn run_benchmark<F>(
    seeds: &[u64],
    workers: usize,
    config: BenchConfig,
    runner: F,
    out_path: Option<&Path>,
) -> Result<BenchReport>
where
    F: Fn(u64) -> SeedResult + Sync,
{
    ensure!(workers >= 1, "workers must be positive");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.min(seeds.len()).max(1))
        .build()
        .context("cannot build worker pool")?;
    let results: Vec<SeedResult> = pool.install(|| {
        seeds
            .par_iter()
            .map(|&seed| {
                let start = Instant::now();
                let mut result = match catch_unwind(AssertUnwindSafe(|| runner(seed))) {
                    Ok(result) => result,
                    Err(payload) => {
                        let mut failed = SeedResult::new(seed, "FAIL:worker");
                        failed.reason = "panic".into();
                        failed.detail = panic_message(payload.as_ref());
                        failed
                    }
                };
                result.wall_seconds = (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
                let mut stdout = std::io::stdout().lock();
                let _ = writeln!(stdout, "{}", status_line(&result));
                let _ = stdout.flush();
                result
            })
            .collect()
    });
    let report = BenchReport {
        beam_width: config.beam_width,
        max_ticks: config.max_ticks,
        skip_headless: config.skip_headless,
        summary: summarize(&results),
        results,
    };
    if let Some(path) = out_path {
        write_report(path, &report)?;
    }
    Ok(report)
}

/// The closing summary block `bench.py` prints after the per-seed lines.
pub fn summary_text(report: &BenchReport, out_path: &Path) -> String {
    let s = &report.summary;
    let mut lines = vec![format!("\nVerified passes   {}/{}", s.passed, s.total)];
    if report.skip_headless {
        lines.push(format!("Validated only    {}/{}", s.validated_only, s.total));
    }
    lines.push(format!("{:17} {}", "Median finish", duration(s.median_ticks)));
    lines.push(format!("{:17} {}", "Min finish", duration_ticks(s.min_ticks)));
    lines.push(format!("{:17} {}", "Max finish", duration_ticks(s.max_ticks)));
    lines.push(format!("Under 12m         {}", s.under_12m));
    for (failure, count) in &s.failures {
        lines.push(format!("  {failure}  {count}"));
    }
    lines.push(format!("Report            {}", out_path.display()));
    lines.join("\n")
}

/// Process exit code: 1 if any seed failed.
pub fn exit_code(report: &BenchReport) -> i32 {
    i32::from(!report.summary.failures.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::TempDir;

    fn result(seed: u64, status: &str, reason: &str, real: Option<i64>) -> SeedResult {
        let mut r = SeedResult::new(seed, status);
        r.reason = reason.into();
        r.real_ticks = real;
        r
    }

    #[test]
    fn parse_seeds_variants() {
        assert_eq!(parse_seeds("default").unwrap(), DEFAULT_SEEDS.to_vec());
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
        let s = summarize(&results);
        assert_eq!((s.total, s.passed, s.validated_only), (7, 3, 1));
        assert_eq!(s.median_ticks, Some(44000.0));
        assert_eq!((s.min_ticks, s.max_ticks), (Some(40000), Some(50000)));
        assert_eq!(s.under_12m, 1);
        assert_eq!(
            s.failures,
            BTreeMap::from([("headless/warnings".into(), 2), ("optimize/RuntimeError".into(), 1)])
        );
        let keys: Vec<&String> = s.failures.keys().collect();
        assert_eq!(keys, ["headless/warnings", "optimize/RuntimeError"]);
    }

    #[test]
    fn summarize_even_and_empty() {
        let s = summarize(&[result(1, "PASS", "", Some(100)), result(2, "PASS", "", Some(201))]);
        assert_eq!(s.median_ticks, Some(150.5));
        let empty = summarize(&[]);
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
    fn format_g_matches_python() {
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
        let config = BenchConfig { beam_width: 20, max_ticks: 70000, skip_headless: false };
        let results = vec![result(1, "PASS", "", Some(44749))];
        let report = BenchReport {
            beam_width: config.beam_width,
            max_ticks: config.max_ticks,
            skip_headless: config.skip_headless,
            summary: summarize(&results),
            results,
        };
        let text = report_json(&report).unwrap();
        assert!(text.starts_with("{\n  \"beam_width\": 20,\n  \"max_ticks\": 70000,\n  \"skip_headless\": false,\n  \"summary\": {"));
        assert!(text.contains("\"median_ticks\": 44749,"));
        assert!(text.ends_with("}\n"));
        let back: BenchReport = serde_json::from_str(&text).unwrap();
        assert_eq!(back, report);
    }

    #[test]
    fn corpus_report_round_trips() {
        let path = corpus_dir().join("baseline.json");
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        let report = read_report(&path).unwrap();
        assert_eq!(summarize(&report.results), report.summary);
        let original: Value = serde_json::from_str(&text).unwrap();
        let ours: Value = serde_json::from_str(&report_json(&report).unwrap()).unwrap();
        assert_eq!(ours, original);
    }

    #[test]
    fn run_benchmark_parallel_ordered_and_written() {
        let dir = TempDir::new("tastorio-bench-test-").unwrap();
        let out = dir.path().join("sub/report.json");
        let config = BenchConfig { beam_width: 3, max_ticks: 100, skip_headless: true };
        let seeds = [5, 1, 4, 2, 3];
        let report = run_benchmark(
            &seeds,
            3,
            config,
            |seed| {
                std::thread::sleep(std::time::Duration::from_millis(10 * seed));
                match seed {
                    4 => panic!("boom {seed}"),
                    2 => result(seed, "FAIL:validate", "E1", None),
                    _ => result(seed, "PASS", "", Some(1000 * seed as i64)),
                }
            },
            Some(&out),
        )
        .unwrap();
        assert_eq!(report.results.iter().map(|r| r.seed).collect::<Vec<_>>(), seeds);
        assert_eq!(report.results[2].status, "FAIL:worker");
        assert_eq!(report.results[2].detail, "boom 4");
        assert!(report.results.iter().all(|r| r.wall_seconds > 0.0));
        assert_eq!(report.summary.passed, 3);
        assert_eq!(report.summary.median_ticks, Some(3000.0));
        assert_eq!(exit_code(&report), 1);
        assert_eq!(read_report(&out).unwrap(), report);
        assert!(!dir.path().join("sub/report.json.tmp").exists());
        let text = summary_text(&report, &out);
        assert!(text.contains("Verified passes   3/5") && text.contains("Validated only    0/5"));
        assert!(text.contains("Median finish     00:50 (3000 ticks)"));
        assert!(text.contains("  validate/E1  1") && text.contains("  worker/panic  1"));
        assert!(run_benchmark(&seeds, 0, config, |s| SeedResult::new(s, "PASS"), None).is_err());
    }
}
