use std::io::Write;
use std::path::PathBuf;
use std::process::{Command as ProcessCommand, ExitCode, Stdio};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use serde_json::Value;

use tastorio::bench::{self, BenchConfig};
use tastorio::exporter::{ExportOptions, RunnerKind, export_mod, install_mod, zip_mod};
use tastorio::goals::{self, GoalSpec, gotlap, steel_axe, steel_axe_micro};
use tastorio::search::{ScheduleDomain, SearchResult};
use tastorio::headless;
use tastorio::history::{self, ArchiveOptions};
use tastorio::resources::{self, Resources};
use tastorio::trace_diff;
use tastorio::types::{Plan, Prototypes, SeedMap, Severity};
use tastorio::validator::{format_diagnostic, validate_plan};

/// Tastorio: Factorio speedrun planning — goal search, plan validation, export, headless runs, and resources.
#[derive(Parser)]
#[command(name = "tastorio", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct SolveArgs {
    #[arg(long)]
    seed: u64,
    /// Reuse an existing seed-map JSON instead of inspecting the seed headless.
    #[arg(long)]
    seed_map: Option<PathBuf>,
    /// Map-gen-settings JSON file.
    #[arg(long)]
    map_gen_settings: Option<PathBuf>,
    /// Beam search width per macro candidate.
    #[arg(long, default_value_t = 20)]
    beam_width: usize,
    /// Write the plan JSON here.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Run the plan in headless Factorio and print a summary.
    #[arg(long)]
    verify: bool,
}

#[derive(Args)]
struct TraceArgs {
    #[arg(long, default_value = "steel-axe", value_parser = parse_goal)]
    goal: &'static GoalSpec,
    #[arg(long)]
    seed: u64,
    /// map-gen-settings JSON file.
    #[arg(long)]
    map_gen_settings: Option<PathBuf>,
    /// Reuse an existing seed-map JSON.
    #[arg(long)]
    seed_map: Option<PathBuf>,
    #[arg(long, default_value_t = 20)]
    beam_width: usize,
    /// Headless tick cap.
    #[arg(long)]
    ticks: Option<i64>,
    #[arg(long)]
    stall_ticks: Option<i64>,
    /// Analyze this trace.jsonl instead of running headless.
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Write the headless run's trace.jsonl here.
    #[arg(long)]
    save_trace: Option<PathBuf>,
    /// Also write the report as JSON.
    #[arg(long)]
    json: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Solve Steel Axe% for one seed and print (or write) the plan.
    SteelAxe(SolveArgs),
    /// Solve Getting on track like a pro for one seed.
    Gotlap {
        #[command(flatten)]
        args: SolveArgs,
        /// Print per-candidate and finalist search progress.
        #[arg(long)]
        verbose: bool,
    },
    /// Benchmark a goal's solver on the seed corpus.
    Bench {
        /// Goal to benchmark.
        #[arg(long, default_value = "steel-axe", value_parser = parse_goal)]
        goal: &'static GoalSpec,
        /// `default` (10 seeds), `showcase` (2 original seeds), `stress50` (50 seeds), `edge` (curated edge cases), or comma-separated seeds.
        #[arg(long, default_value = "default")]
        seeds: String,
        /// Parallel workers (default: goal's headless default, or 8 for --skip-headless).
        #[arg(long)]
        workers: Option<usize>,
        #[arg(long, default_value_t = 20)]
        beam_width: usize,
        /// Headless tick cap (default: the goal's own cap).
        #[arg(long)]
        max_ticks: Option<i64>,
        /// Validate plans without verifying the goal headless.
        #[arg(long)]
        skip_headless: bool,
        /// Report path (default runs/corpus/latest.json).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Baseline report to diff the new report against.
        #[arg(long, value_name = "PATH")]
        compare: Option<PathBuf>,
        /// Disable automatic snapshots of headless default-corpus benchmarks.
        #[arg(long)]
        no_archive: bool,
        /// Snapshot a headless default-corpus benchmark regardless of improvement.
        #[arg(long)]
        force_archive: bool,
        /// Record a note in the snapshot metadata if archived.
        #[arg(long, value_name = "TEXT")]
        note: Option<String>,
        /// Save every produced plan (passing or failing) as DIR/seed-<N>.json, creating DIR if needed.
        #[arg(long, value_name = "DIR")]
        save_plans: Option<PathBuf>,
    },
    /// Check a plan offline against prototypes and (optionally) its seed map.
    Validate {
        plan: PathBuf,
        #[arg(long)]
        seed_map: Option<PathBuf>,
    },
    /// Write a plan as a runner mod.
    Export {
        plan: PathBuf,
        /// Directory to write the mod folder into.
        #[arg(long)]
        out: PathBuf,
        /// ftg: the FTG runtime, for playing in the GUI and sharing; tastorio: the headless-capable runner.
        #[arg(long, default_value = "ftg")]
        runner: RunnerKind,
        /// Also pack the mod as <name>_<version>.zip beside it.
        #[arg(long)]
        zip: bool,
        /// Copy the exported mod into the Factorio mods directory (default: Windows install via WSL) and enable it.
        #[arg(long, num_args = 0..=1, value_name = "MODS_DIR")]
        install: Option<Option<PathBuf>>,
    },
    /// Print (and optionally copy to the Windows clipboard) a seed's map exchange string.
    Exchange {
        #[arg(long)]
        seed: u64,
        /// Reuse an existing seed-map JSON instead of the cached corpus / seed inspector.
        #[arg(long)]
        seed_map: Option<PathBuf>,
        /// map-gen-settings JSON file (default: plans/any-percent-map-gen.json when inspecting).
        #[arg(long)]
        map_gen_settings: Option<PathBuf>,
        /// Copy the map exchange string to the Windows clipboard via PowerShell.
        #[arg(long)]
        copy: bool,
    },
    /// Dump the starting area of a seed as JSON (runs the seed inspector headless).
    Inspect {
        #[arg(long)]
        seed: u64,
        /// Half-width of the square around spawn, in tiles.
        #[arg(long, default_value_t = 128)]
        radius: u32,
        /// Write the full JSON here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// map-gen-settings JSON file.
        #[arg(long)]
        map_gen_settings: Option<PathBuf>,
    },
    /// Compare the sim's predicted step timings against a headless run.
    TraceDiff(TraceArgs),
    /// Acquire, verify, and index the version-locked Factorio resources.
    Resources {
        #[command(subcommand)]
        command: ResourcesCommand,
    },
}

#[derive(Subcommand)]
enum ResourcesCommand {
    /// Download and extract the locked resources.
    Sync {
        #[arg(long, value_parser = ["api", "headless"])]
        only: Option<String>,
    },
    /// Check installed resources against the lock, offline.
    Verify,
    /// Generate data.raw and prototype locale.
    Dump {
        #[arg(long, value_parser = ["base", "space-age"])]
        profile: String,
    },
    /// Write locator indexes for the API and any dumps.
    Index,
    /// Re-lock to another exact game version.
    Lock { version: String },
}

fn parse_goal(name: &str) -> Result<&'static GoalSpec, String> {
    goals::find_goal(name).map_err(|e| e.to_string())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &PathBuf) -> Result<T> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

fn print_diagnostics(plan: &Plan, prototypes: &Prototypes, seed_map: Option<&SeedMap>) -> bool {
    let diagnostics = validate_plan(plan, prototypes, seed_map);
    for d in &diagnostics {
        println!("{}", format_diagnostic(d));
    }
    diagnostics.iter().any(|d| d.severity == Severity::Error)
}

fn load_solve_seed_map(seed: u64, path: Option<&PathBuf>, settings: Option<&Value>, goal: &GoalSpec) -> Result<SeedMap> {
    if let Some(path) = path {
        return read_json(path);
    }
    let map = headless::inspect_seed(seed, 128, settings, None)?;
    if goal.name == gotlap::SPEC.name {
        gotlap::inspect_if_treeless(seed, map, settings)
    } else {
        Ok(map)
    }
}

fn solve_command(args: SolveArgs, goal: &GoalSpec, verbose: bool) -> Result<ExitCode> {
    anyhow::ensure!(args.beam_width > 0, "--beam-width must be positive");
    let settings: Option<Value> = args.map_gen_settings.as_ref().map(read_json).transpose()?;
    let prototypes = Prototypes::shared()?;
    let seed_map = load_solve_seed_map(args.seed, args.seed_map.as_ref(), settings.as_ref(), goal)?;
    if goal.name == gotlap::SPEC.name {
        let (search, plan) = gotlap::build_gotlap_plan(&seed_map, prototypes, args.beam_width, settings, verbose)?;
        let ticks = goal.default_max_ticks.min(search.est_ticks + search.est_ticks / 10 + 3600);
        let summary = search_summary("GOTLAP", &search, &plan);
        finish_solve(&args, &summary, plan, prototypes, &seed_map, ticks, gotlap::VERIFY_STALL_TICKS)
    } else {
        let opts = steel_axe_micro::HybridOptions { verbose, ..steel_axe_micro::HybridOptions::new(args.beam_width) };
        let (sched, profile) = steel_axe_micro::optimize_steel_axe_micro_profiled(&seed_map, prototypes, &opts)?;
        let plan = steel_axe_micro::schedule_plan(&sched, prototypes, settings)?;
        let summary = format!(
            "Solved Steel Axe%: {} ({} steps, {} micro actions, est {} ticks = {:.1}s, {}/{} macro candidates feasible, {} + {} states expanded)",
            sched.config,
            plan.steps.len(),
            sched.micro.len(),
            sched.est_ticks,
            sched.est_ticks as f64 / 60.0,
            profile.feasible,
            profile.configs,
            profile.split_expanded[0],
            profile.split_expanded[1]
        );
        finish_solve(&args, &summary, plan, prototypes, &seed_map, goal.default_max_ticks, steel_axe::VERIFY_STALL_TICKS)
    }
}

/// The summary line and task sequence of a macro-task schedule search.
fn search_summary<D: ScheduleDomain>(name: &str, search: &SearchResult<D>, plan: &Plan) -> String {
    let tasks: Vec<String> = search.tasks.iter().map(ToString::to_string).collect();
    format!(
        "Solved {name}: {} ({} steps, est {} ticks = {:.1}s, {} macro candidates, {} states expanded)\nTasks: {}",
        search.config,
        plan.steps.len(),
        search.est_ticks,
        search.est_ticks as f64 / 60.0,
        search.candidates_evaluated,
        search.states_expanded,
        tasks.join(" -> ")
    )
}

fn finish_solve(
    args: &SolveArgs,
    summary: &str,
    plan: Plan,
    prototypes: &Prototypes,
    seed_map: &SeedMap,
    ticks: i64,
    stall_ticks: i64,
) -> Result<ExitCode> {
    if print_diagnostics(&plan, prototypes, Some(seed_map)) {
        eprintln!("plan failed validation");
        return Ok(ExitCode::FAILURE);
    }
    println!("{summary}");
    if let Some(out) = &args.out {
        plan.save(out)?;
        println!("{}", out.display());
    }
    if args.verify {
        let run = headless::run_plan_headless(&plan, ticks, prototypes, stall_ticks)?;
        println!("{}", headless::to_json_indented(&run, 1)?);
        if plan.goal == gotlap::SPEC.goal {
            let passed = run.reason.as_deref() == Some("goal") && run.warnings.is_empty() && run.errors.is_empty();
            println!("{} reason={} warnings={} errors={}", if passed { "PASS" } else { "FAIL" },
                run.reason.as_deref().unwrap_or("incomplete"), run.warnings.len(), run.errors.len());
            if !passed {
                return Ok(ExitCode::FAILURE);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn trace_diff_command(args: TraceArgs) -> Result<ExitCode> {
    anyhow::ensure!(args.beam_width > 0, "--beam-width must be positive");
    let settings: Option<Value> = args.map_gen_settings.as_ref().map(read_json).transpose()?;
    let prototypes = Prototypes::shared()?;
    println!("Loading seed map...");
    let seed_map = load_solve_seed_map(args.seed, args.seed_map.as_ref(), settings.as_ref(), args.goal)?;
    println!("Searching schedules...");
    if args.goal.name == gotlap::SPEC.name {
        let result = gotlap::optimize_gotlap_schedule(&seed_map, prototypes, args.beam_width, true)?;
        compare_trace(&args, result, prototypes, settings, gotlap::VERIFY_STALL_TICKS)
    } else {
        let opts = steel_axe_micro::HybridOptions { verbose: true, ..steel_axe_micro::HybridOptions::new(args.beam_width) };
        let result = steel_axe_micro::optimize_steel_axe_micro(&seed_map, prototypes, &opts)?;
        compare_trace(&args, result, prototypes, settings, steel_axe::VERIFY_STALL_TICKS)
    }
}

fn compare_trace<S: trace_diff::TraceSchedule>(
    args: &TraceArgs,
    result: S,
    prototypes: &Prototypes,
    settings: Option<Value>,
    default_stall_ticks: i64,
) -> Result<ExitCode> {
    let run = match &args.trace {
        Some(path) => trace_diff::read_trace(path)?,
        None => {
            let plan = result.plan(prototypes, args.goal.goal, settings)?;
            println!("Running {} steps headless...", plan.steps.len());
            let ticks = args.ticks.unwrap_or(args.goal.default_max_ticks);
            let stall_ticks = args.stall_ticks.unwrap_or(default_stall_ticks);
            let run = headless::run_plan_headless(&plan, ticks, prototypes, stall_ticks)?;
            if let Some(path) = &args.save_trace {
                let lines: String = run.events.iter().map(|e| e.to_string() + "\n").collect();
                headless::write_atomic(path, lines)?;
            }
            run
        }
    };
    let report = result.analyze(prototypes, &run)?;
    println!("{}", trace_diff::format_report(&report));
    if let Some(path) = &args.json {
        headless::write_atomic(path, headless::to_json_indented(&report.to_json(), 1)? + "\n")?;
    }
    Ok(ExitCode::SUCCESS)
}

fn resources_command(command: ResourcesCommand) -> Result<ExitCode> {
    let resources = Resources::default();
    match command {
        ResourcesCommand::Sync { only } => resources::sync(&resources, only.as_deref())?,
        ResourcesCommand::Verify => {
            resources::verify(&resources)?;
            println!("OK: resources match {}", resources.lock_path().display());
        }
        ResourcesCommand::Dump { profile } => resources::dump(&resources, &profile)?,
        ResourcesCommand::Index => resources::index(&resources)?,
        ResourcesCommand::Lock { version } => resources::lock_version(&resources, &version)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Command::SteelAxe(args) => solve_command(args, &steel_axe::SPEC, true),
        Command::Gotlap { args, verbose } => solve_command(args, &gotlap::SPEC, verbose),
        Command::Bench {
            goal, seeds, workers, beam_width, max_ticks, skip_headless, out, compare, no_archive, force_archive, note, save_plans,
        } => {
            let workers = workers.unwrap_or(if skip_headless { 8 } else { goal.default_headless_workers });
            let max_ticks = max_ticks.unwrap_or(goal.default_max_ticks);
            anyhow::ensure!(workers >= 1 && beam_width >= 1 && max_ticks >= 1, "--workers, --beam-width and --max-ticks must be positive");
            let seeds = bench::parse_seeds(&seeds).map_err(|e| anyhow::anyhow!("--seeds: {e}"))?;
            let out = out.unwrap_or_else(|| bench::corpus_dir().join("latest.json"));
            let baseline = compare.as_deref().map(bench::read_report).transpose()?;
            let config = BenchConfig { goal, beam_width, max_ticks, skip_headless };
            let runner = |seed| (goal.run_seed)(seed, &config);
            let run = bench::run_benchmark(&seeds, workers, config, runner, Some(&out), save_plans.as_deref())?;
            if let Some(dir) = &save_plans {
                println!("Saved plans -> {}/", dir.display());
            }
            let report = &run.report;
            println!("{}", bench::summary_text(report, &out));
            if let Some(baseline) = &baseline {
                println!("{}", bench::format_comparison(report, baseline));
            }
            let options = ArchiveOptions { no_archive, force_archive, note };
            if let Some((path, reason)) = history::archive(&headless::repo_root(), &seeds, &run, &options)? {
                println!("Archived snapshot -> {}/ ({reason})", path.display());
            }
            Ok(ExitCode::from(bench::exit_code(report) as u8))
        }
        Command::Validate { plan, seed_map } => {
            let prototypes = Prototypes::shared()?;
            let plan = Plan::load(&plan)?;
            let seed_map: Option<SeedMap> = seed_map.as_ref().map(read_json).transpose()?;
            if print_diagnostics(&plan, prototypes, seed_map.as_ref()) {
                return Ok(ExitCode::FAILURE);
            }
            println!("OK: {} steps", plan.steps.len());
            Ok(ExitCode::SUCCESS)
        }
        Command::Export { plan, out, runner, zip, install } => {
            let prototypes = Prototypes::shared()?;
            let plan = Plan::load(&plan)?;
            let options = ExportOptions { runner, ..ExportOptions::default() };
            let mod_dir = export_mod(&plan, &out, prototypes, &options)?;
            println!("{}", mod_dir.display());
            if zip {
                println!("{}", zip_mod(&mod_dir, None)?.display());
            }
            if let Some(mods_dir) = install {
                let installed = install_mod(&mod_dir, mods_dir.as_deref())?;
                println!("installed {}", installed.display());
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Exchange { seed, seed_map, map_gen_settings, copy } => {
            let settings: Option<Value> = match map_gen_settings {
                Some(path) => Some(read_json(&path)?),
                None => bench::load_map_settings().ok(),
            };
            let map: SeedMap = match &seed_map {
                Some(path) => read_json(path)?,
                None => bench::cached_seed_map(seed, settings.as_ref())?,
            };
            let exchange = map.map_exchange_string.as_deref()
                .ok_or_else(|| anyhow::anyhow!("seed {seed} has no map_exchange_string"))?;
            println!("{exchange}");
            if copy {
                copy_to_windows_clipboard(exchange)?;
                eprintln!("copied to Windows clipboard");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Inspect { seed, radius, out, map_gen_settings } => {
            let settings: Option<Value> = map_gen_settings.as_ref().map(read_json).transpose()?;
            let seed_map = headless::inspect_seed_raw(seed, radius, settings.as_ref(), out.as_deref())?;
            println!("{}", headless::to_json_indented(&headless::inspect_summary(&seed_map), 1)?);
            Ok(ExitCode::SUCCESS)
        }
        Command::TraceDiff(args) => trace_diff_command(args),
        Command::Resources { command } => resources_command(command),
    }
}

fn copy_to_windows_clipboard(text: &str) -> Result<()> {
    const FALLBACK: &str = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    let spawn = |bin: &str| {
        ProcessCommand::new(bin)
            .args(["-NoProfile", "-Command", "$input | Set-Clipboard"])
            .stdin(Stdio::piped())
            .spawn()
    };
    let mut child = match spawn("powershell.exe") {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            spawn(FALLBACK).with_context(|| format!("spawning {FALLBACK}"))?
        }
        Err(e) => return Err(e).context("spawning powershell.exe"),
    };
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(text.as_bytes())?;
    }
    let status = child.wait()?;
    anyhow::ensure!(status.success(), "powershell.exe Set-Clipboard exited with {status}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_archive_flags() {
        let command = Cli::try_parse_from(["tastorio", "bench"]).unwrap().command;
        assert!(matches!(command, Command::Bench { no_archive: false, force_archive: false, note: None, .. }));
        let command = Cli::try_parse_from(["tastorio", "bench", "--no-archive", "--force-archive", "--note", "a faster opening"])
            .unwrap()
            .command;
        assert!(matches!(command, Command::Bench { no_archive: true, force_archive: true, note: Some(note), .. }
            if note == "a faster opening"));
    }

    #[test]
    fn bench_save_plans_flag() {
        let command = Cli::try_parse_from(["tastorio", "bench"]).unwrap().command;
        assert!(matches!(command, Command::Bench { save_plans: None, .. }));
        let command = Cli::try_parse_from(["tastorio", "bench", "--save-plans", "runs/plans"]).unwrap().command;
        assert!(matches!(command, Command::Bench { save_plans: Some(dir), .. } if dir == PathBuf::from("runs/plans")));
        assert!(Cli::try_parse_from(["tastorio", "bench", "--save-plans"]).is_err());
    }

    #[test]
    fn gotlap_supports_solve_bench_and_trace() {
        let cmd = Cli::try_parse_from(["tastorio", "gotlap", "--seed", "42", "--verify", "--verbose"]).unwrap().command;
        let Command::Gotlap { args, verbose } = cmd else { panic!("wrong command") };
        assert_eq!((args.seed, args.beam_width, args.verify, verbose), (42, 20, true, true));
        let cmd = Cli::try_parse_from(["tastorio", "bench", "--goal", "gotlap"]).unwrap().command;
        assert!(matches!(cmd, Command::Bench { goal, .. } if goal.name == "gotlap"));
        for (flags, name) in [(vec![], "steel-axe"), (vec!["--goal", "gotlap"], "gotlap")] {
            let cmd = Cli::try_parse_from(["tastorio", "trace-diff", "--seed", "42"].into_iter().chain(flags)).unwrap().command;
            assert!(matches!(cmd, Command::TraceDiff(TraceArgs { goal, ticks: None, stall_ticks: None, .. }) if goal.name == name));
        }
        let cmd = Cli::try_parse_from(["tastorio", "export", "plan.json", "--out", "out", "--install"]).unwrap().command;
        assert!(matches!(cmd, Command::Export { install: Some(None), .. }));
        let cmd = Cli::try_parse_from(["tastorio", "export", "plan.json", "--out", "out", "--install", "/tmp/mods"]).unwrap().command;
        assert!(matches!(cmd, Command::Export { install: Some(Some(p)), .. } if p == PathBuf::from("/tmp/mods")));
        let cmd = Cli::try_parse_from(["tastorio", "exchange", "--seed", "346705522", "--copy"]).unwrap().command;
        assert!(matches!(cmd, Command::Exchange { seed: 346705522, copy: true, .. }));
    }
}
