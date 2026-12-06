//! Archive improvements on the default headless benchmark corpus.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use serde_json::json;

use crate::bench::{self, BenchRun, DEFAULT_SEEDS, SHOWCASE_SEEDS};
use crate::headless::TempDir;
use crate::resources::Resources;
use crate::types::BenchSummary;

const PENDING_PREFIX: &str = ".pending-";

#[derive(Default)]
pub struct ArchiveOptions {
    pub no_archive: bool,
    pub force_archive: bool,
    pub note: Option<String>,
}

fn archive_reason(summary: &BenchSummary, previous: Option<&BenchSummary>, force: bool) -> Option<&'static str> {
    if force {
        return Some("forced");
    }
    let all_passed = summary.passed == summary.total;
    let Some(previous) = previous else {
        return all_passed.then_some("first full pass");
    };
    if summary.passed > previous.passed {
        return Some("more passing seeds");
    }
    if all_passed
        && let (Some(new), Some(old)) = (summary.median_ticks, previous.median_ticks)
        && new * 100.0 <= old * 98.0
    {
        return Some("median improved by at least 2%");
    }
    None
}

fn best_snapshot(goal_dir: &Path, total: usize) -> Result<Option<BenchSummary>> {
    let entries = match fs::read_dir(goal_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("reading {}", goal_dir.display())),
    };
    let mut best: Option<BenchSummary> = None;
    for entry in entries {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(PENDING_PREFIX) {
            continue;
        }
        let path = entry.path().join("bench.json");
        if !entry.path().is_dir() || !path.try_exists()? {
            continue;
        }
        let summary = bench::read_report(&path)?.summary;
        if summary.total != total {
            continue;
        }
        let rank = |s: &BenchSummary| (s.passed, -s.median_ticks.unwrap_or(f64::INFINITY));
        if best.as_ref().is_none_or(|previous| rank(&summary) > rank(previous)) {
            best = Some(summary);
        }
    }
    Ok(best)
}

fn command_text(root: &Path, program: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(root)
        .output()
        .with_context(|| format!("running {program} {}", args.join(" ")))?;
    ensure!(
        output.status.success(),
        "{program} {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn finish_name(median_ticks: Option<f64>) -> String {
    let Some(ticks) = median_ticks else { return "no-median".into() };
    let seconds = ticks as i64 / 60;
    format!("{:02}m{:02}s", seconds / 60, seconds % 60)
}

/// Publish a complete snapshot in one rename. If another run took the same name, try the next suffix.
fn publish_snapshot(staging: &Path, goal_dir: &Path, name: &str) -> Result<PathBuf> {
    for count in 1.. {
        let dir = if count == 1 { name.into() } else { format!("{name}-{count}") };
        let target = goal_dir.join(&dir);
        match fs::symlink_metadata(&target) {
            Ok(_) => continue,
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| format!("checking {}", target.display())),
        }
        match fs::rename(staging, &target) {
            Ok(()) => return Ok(target),
            Err(_) if fs::symlink_metadata(&target).is_ok() => continue,
            Err(error) => return Err(error).with_context(|| format!("publishing {}", target.display())),
        }
    }
    unreachable!()
}

/// Archive an eligible run and return the repository-relative snapshot path and reason.
pub fn archive(
    root: &Path,
    seeds: &[u64],
    run: &BenchRun,
    options: &ArchiveOptions,
) -> Result<Option<(PathBuf, &'static str)>> {
    let BenchRun { report, plans } = run;
    let eligible_seeds = seeds == DEFAULT_SEEDS || seeds == SHOWCASE_SEEDS;
    if options.no_archive || report.skip_headless || !eligible_seeds {
        return Ok(None);
    }

    let goal_dir = root.join("history").join(&report.goal);
    let previous = best_snapshot(&goal_dir, report.summary.total)?;
    let summary = &report.summary;
    let Some(reason) = archive_reason(summary, previous.as_ref(), options.force_archive) else {
        return Ok(None);
    };

    let date = command_text(root, "date", &["-u", "+%F"])?;
    let git_sha = command_text(root, "git", &["rev-parse", "--short", "HEAD"])?;
    let dirty = !command_text(root, "git", &["status", "--porcelain"])?.is_empty();
    let factorio_version = Resources::new(root).load_lock()?.version;
    let prev_median_ticks = previous.and_then(|s| s.median_ticks);
    let delta_ticks = summary.median_ticks.zip(prev_median_ticks).map(|(new, old)| new - old);
    let mut meta = json!({
        "goal": report.goal,
        "git_sha": git_sha,
        "dirty": dirty,
        "date": date,
        "factorio_version": factorio_version,
        "passed": summary.passed,
        "total": summary.total,
        "median_ticks": summary.median_ticks,
        "min_ticks": summary.min_ticks,
        "max_ticks": summary.max_ticks,
        "prev_median_ticks": prev_median_ticks,
        "delta_ticks": delta_ticks,
        "reason": reason,
    });
    if let Some(note) = &options.note {
        meta["note"] = json!(note);
    }

    fs::create_dir_all(&goal_dir).with_context(|| format!("creating {}", goal_dir.display()))?;
    let staging = TempDir::new_in(&goal_dir, PENDING_PREFIX)?;
    for result in report.results.iter().filter(|r| r.status == "PASS") {
        let seed = result.seed;
        let plan = plans.get(&seed).with_context(|| format!("missing plan for passing seed {seed}"))?;
        plan.save(staging.path().join(format!("seed-{seed}.json")))?;
    }
    fs::write(staging.path().join("meta.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
    bench::write_report(&staging.path().join("bench.json"), report)?;

    let dirty_suffix = if dirty { "_dirty" } else { "" };
    let finish = finish_name(summary.median_ticks);
    let name = format!("{date}_{git_sha}{dirty_suffix}_{finish}");
    let target = publish_snapshot(staging.path(), &goal_dir, &name)?;
    Ok(Some((target.strip_prefix(root)?.to_owned(), reason)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goals::steel_axe::SPEC;
    use crate::types::{BenchReport, Plan, SeedResult, Step, StepKind};
    use serde_json::Value;

    fn run(passed: usize, ticks: i64) -> BenchRun {
        let mut plans = std::collections::BTreeMap::new();
        let results: Vec<_> = DEFAULT_SEEDS
            .iter()
            .enumerate()
            .map(|(index, &seed)| {
                if index >= passed {
                    return SeedResult::new(seed, "FAIL:headless");
                }
                let mut plan = Plan::new(SPEC.goal, Some(seed));
                plan.map_gen_settings = Some(json!({"peaceful_mode": true}));
                plan.steps.push(Step::new(StepKind::NeverIdle));
                plans.insert(seed, plan);
                let mut result = SeedResult::new(seed, "PASS");
                result.real_ticks = Some(ticks);
                result
            })
            .collect();
        let report = BenchReport {
            goal: SPEC.name.into(),
            beam_width: 20,
            max_ticks: SPEC.default_max_ticks,
            target_ticks: SPEC.target_ticks,
            skip_headless: false,
            summary: bench::summarize(&results, SPEC.target_ticks),
            results,
        };
        BenchRun { report, plans }
    }

    #[test]
    fn improvement_gate() {
        let summary = |passed, ticks| run(passed, ticks).report.summary;
        let full = summary(10, 50_000);
        let partial = summary(9, 49_000);
        assert_eq!(archive_reason(&full, None, false), Some("first full pass"));
        assert_eq!(archive_reason(&partial, None, false), None);
        assert_eq!(archive_reason(&partial, Some(&summary(8, 45_000)), false), Some("more passing seeds"));
        assert_eq!(archive_reason(&summary(9, 40_000), Some(&partial), false), None);
        assert_eq!(archive_reason(&partial, Some(&full), false), None);
        assert_eq!(archive_reason(&summary(10, 49_050), Some(&full), false), None);
        assert_eq!(archive_reason(&summary(10, 49_000), Some(&full), false), Some("median improved by at least 2%"));
        assert_eq!(archive_reason(&summary(10, 48_000), Some(&full), false), Some("median improved by at least 2%"));
        assert_eq!(archive_reason(&partial, Some(&full), true), Some("forced"));
        assert_eq!(archive_reason(&summary(0, 0), None, true), Some("forced"));
    }

    #[test]
    fn suppresses_ineligible_runs_even_when_forced() {
        let root = TempDir::new("tastorio-history-test-").unwrap();
        let run = run(10, 50_000);
        for force_archive in [false, true] {
            let disabled = ArchiveOptions { no_archive: true, force_archive, ..ArchiveOptions::default() };
            assert!(archive(root.path(), &DEFAULT_SEEDS, &run, &disabled).unwrap().is_none());
            let enabled = ArchiveOptions { force_archive, ..ArchiveOptions::default() };
            assert!(archive(root.path(), &DEFAULT_SEEDS[..9], &run, &enabled).unwrap().is_none());
            let mut reordered = DEFAULT_SEEDS;
            reordered.swap(0, 1);
            assert!(archive(root.path(), &reordered, &run, &enabled).unwrap().is_none());
            let skipped = BenchRun { report: BenchReport { skip_headless: true, ..run.report.clone() }, plans: Default::default() };
            assert!(archive(root.path(), &DEFAULT_SEEDS, &skipped, &enabled).unwrap().is_none());
        }
        assert!(!root.path().join("history").exists());
    }

    fn initialize_repo(root: &Path) -> String {
        let git = |args: &[&str]| command_text(root, "git", args).unwrap();
        git(&["init", "--quiet"]);
        fs::write(root.join("resources.lock.json"), include_str!("../resources.lock.json")).unwrap();
        git(&["add", "resources.lock.json"]);
        let tree = git(&["write-tree"]);
        let commit = git(&["-c", "user.name=Tastorio Test", "-c", "user.email=test@example.com", "commit-tree", &tree, "-m", "fixture"]);
        git(&["update-ref", "HEAD", &commit]);
        git(&["rev-parse", "--short", "HEAD"])
    }

    fn metadata(path: &Path) -> Value {
        serde_json::from_str(&fs::read_to_string(path.join("meta.json")).unwrap()).unwrap()
    }

    #[test]
    fn writes_and_reads_snapshots() {
        let root = TempDir::new("tastorio-history-test-").unwrap();
        let root = root.path();
        let sha = initialize_repo(root);
        let version = Resources::new(root).load_lock().unwrap().version;
        let options = ArchiveOptions::default();

        assert!(archive(root, &DEFAULT_SEEDS, &run(9, 47_820), &options).unwrap().is_none());
        let first = run(10, 47_820);
        let date_before = command_text(root, "date", &["-u", "+%F"]).unwrap();
        let (path, reason) = archive(root, &DEFAULT_SEEDS, &first, &options).unwrap().unwrap();
        let date_after = command_text(root, "date", &["-u", "+%F"]).unwrap();
        let snapshot = root.join(&path);
        let meta = metadata(&snapshot);
        let date = meta["date"].as_str().unwrap();
        assert!(date == date_before || date == date_after);
        assert_eq!(path, PathBuf::from(format!("history/steel-axe/{date}_{sha}_13m17s")));
        assert_eq!(reason, "first full pass");
        assert_eq!(meta, json!({
            "goal": "steel-axe", "git_sha": sha, "dirty": false, "date": date, "factorio_version": version,
            "passed": 10, "total": 10, "median_ticks": 47_820.0, "min_ticks": 47_820, "max_ticks": 47_820,
            "prev_median_ticks": null, "delta_ticks": null, "reason": reason,
        }));
        let report_path = snapshot.join("bench.json");
        assert_eq!(bench::read_report(&report_path).unwrap(), first.report);
        assert_eq!(fs::read_to_string(&report_path).unwrap(), bench::report_json(&first.report).unwrap());
        assert_eq!(fs::read_dir(&snapshot).unwrap().count(), 12);
        for seed in DEFAULT_SEEDS {
            let plan_path = snapshot.join(format!("seed-{seed}.json"));
            assert_eq!(Plan::load(&plan_path).unwrap(), first.plans[&seed]);
        }
        assert!(archive(root, &DEFAULT_SEEDS, &first, &options).unwrap().is_none());

        let forced_options = ArchiveOptions { force_archive: true, note: Some("Partial run".into()), ..ArchiveOptions::default() };
        let partial = run(8, 45_000);
        let (path, reason) = archive(root, &DEFAULT_SEEDS, &partial, &forced_options).unwrap().unwrap();
        let snapshot = root.join(path);
        let meta = metadata(&snapshot);
        let date = meta["date"].as_str().unwrap();
        assert_eq!(snapshot, root.join(format!("history/steel-axe/{date}_{sha}_dirty_12m30s")));
        assert_eq!(fs::read_dir(&snapshot).unwrap().count(), 10);
        assert!(!snapshot.join(format!("seed-{}.json", DEFAULT_SEEDS[8])).exists());
        assert_eq!(reason, "forced");
        assert_eq!(meta["note"], "Partial run");
        assert_eq!(meta["dirty"], true);
        assert_eq!(meta["prev_median_ticks"], 47_820.0);
        assert_eq!(meta["delta_ticks"], -2820.0);
        for suffix in [2, 3] {
            let (path, _) = archive(root, &DEFAULT_SEEDS, &partial, &forced_options).unwrap().unwrap();
            let meta = metadata(&root.join(&path));
            let date = meta["date"].as_str().unwrap();
            assert_eq!(path, PathBuf::from(format!("history/steel-axe/{date}_{sha}_dirty_12m30s-{suffix}")));
        }

        let faster = run(10, 46_800);
        let (path, _) = archive(root, &DEFAULT_SEEDS, &faster, &options).unwrap().unwrap();
        let meta = metadata(&root.join(path));
        assert_eq!(meta["prev_median_ticks"], 47_820.0);
        assert_eq!(meta["delta_ticks"], -1020.0);
        // This would qualify against the first full pass, but the faster snapshot now sets the threshold.
        assert!(archive(root, &DEFAULT_SEEDS, &run(10, 46_000), &options).unwrap().is_none());
    }

    #[test]
    fn incomplete_snapshot_is_not_published() {
        let root = TempDir::new("tastorio-history-test-").unwrap();
        initialize_repo(root.path());
        let mut run = run(10, 47_820);
        let last_seed = DEFAULT_SEEDS[9];
        run.plans.remove(&last_seed);
        let error = archive(root.path(), &DEFAULT_SEEDS, &run, &ArchiveOptions::default()).unwrap_err();
        assert!(error.to_string().contains(&format!("missing plan for passing seed {last_seed}")));
        assert_eq!(fs::read_dir(root.path().join("history/steel-axe")).unwrap().count(), 0);
    }
}
