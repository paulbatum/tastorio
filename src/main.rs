use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::Value;

use tastorio::bench::{self, BenchConfig};
use tastorio::exporter::{ExportOptions, RunnerKind, export_mod, zip_mod};
use tastorio::goals::steel_axe::{self, VERIFY_STALL_TICKS, VERIFY_TICKS, optimize_steel_axe_schedule, replay_schedule};
use tastorio::goals::{self, GoalSpec};
use tastorio::headless;
use tastorio::resources::{self, Resources};
use tastorio::trace_diff;
use tastorio::types::{Plan, Prototypes, SeedMap, Severity};
use tastorio::validator::{format_diagnostic, validate_plan};

/// Tastorio: Factorio speedrun planning — Steel Axe% search, plan validation, export, headless runs, and resources.
#[derive(Parser)]
#[command(name = "tastorio", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Solve Steel Axe% for one seed and print (or write) the plan.
    SteelAxe {
        #[arg(long)]
        seed: u64,
        /// Reuse an existing seed-map JSON instead of inspecting the seed headless.
        #[arg(long)]
        seed_map: Option<PathBuf>,
        /// map-gen-settings JSON file.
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
    },
    /// Benchmark a goal's solver on the seed corpus.
    Bench {
        /// Goal to benchmark.
        #[arg(long, default_value = "steel-axe", value_parser = parse_goal)]
        goal: &'static GoalSpec,
        /// `default` (10 seeds), `stress50` (50 seeds), `edge` (curated edge cases), or comma-separated seeds.
        #[arg(long, default_value = "default")]
        seeds: String,
        #[arg(long, default_value_t = 4)]
        workers: usize,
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
    /// Compare the sim's predicted step timings against a headless run of the Steel Axe% plan.
    TraceDiff {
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
        #[arg(long, default_value_t = VERIFY_TICKS)]
        ticks: i64,
        #[arg(long, default_value_t = VERIFY_STALL_TICKS)]
        stall_ticks: i64,
        /// Analyze this trace.jsonl instead of running headless.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Write the headless run's trace.jsonl here.
        #[arg(long)]
        save_trace: Option<PathBuf>,
        /// Also write the report as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
    },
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

fn steel_axe_command(
    seed: u64,
    seed_map: Option<PathBuf>,
    map_gen_settings: Option<PathBuf>,
    beam_width: usize,
    out: Option<PathBuf>,
    verify: bool,
) -> Result<ExitCode> {
    let settings: Option<Value> = map_gen_settings.as_ref().map(read_json).transpose()?;
    let prototypes = Prototypes::shared()?;
    let seed_map: SeedMap = match &seed_map {
        Some(path) => read_json(path)?,
        None => headless::inspect_seed(seed, 128, settings.as_ref(), None)?,
    };
    let (search, plan) = steel_axe::build_steel_axe_plan(&seed_map, prototypes, beam_width, settings, true)?;
    if print_diagnostics(&plan, prototypes, Some(&seed_map)) {
        eprintln!("plan failed validation");
        return Ok(ExitCode::FAILURE);
    }
    println!(
        "Solved Steel Axe%: {} ({} steps, est {} ticks = {:.1}s, {} macro candidates, {} states expanded)",
        search.config,
        plan.steps.len(),
        search.est_ticks,
        search.est_ticks as f64 / 60.0,
        search.candidates_evaluated,
        search.states_expanded
    );
    let tasks: Vec<String> = search.tasks.iter().map(ToString::to_string).collect();
    println!("Tasks: {}", tasks.join(" -> "));
    if let Some(out) = &out {
        plan.save(out)?;
        println!("{}", out.display());
    }
    if verify {
        let run = headless::run_plan_headless(&plan, VERIFY_TICKS, prototypes, VERIFY_STALL_TICKS)?;
        println!("{}", headless::to_json_indented(&run, 1)?);
    }
    Ok(ExitCode::SUCCESS)
}

fn trace_diff_command(
    seed: u64,
    map_gen_settings: Option<PathBuf>,
    seed_map: Option<PathBuf>,
    beam_width: usize,
    ticks: i64,
    stall_ticks: i64,
    trace: Option<PathBuf>,
    save_trace: Option<PathBuf>,
    json: Option<PathBuf>,
) -> Result<ExitCode> {
    let settings: Option<Value> = map_gen_settings.as_ref().map(read_json).transpose()?;
    let prototypes = Prototypes::shared()?;
    println!("Loading seed map...");
    let seed_map: SeedMap = match &seed_map {
        Some(path) => read_json(path)?,
        None => headless::inspect_seed(seed, 128, settings.as_ref(), None)?,
    };
    println!("Searching schedules...");
    let result = optimize_steel_axe_schedule(&seed_map, prototypes, beam_width, true)?;
    let run = match &trace {
        Some(path) => trace_diff::read_trace(path)?,
        None => {
            let plan = replay_schedule(&result, prototypes, settings)?;
            println!("Running {} steps headless...", plan.steps.len());
            let run = headless::run_plan_headless(&plan, ticks, prototypes, stall_ticks)?;
            if let Some(path) = &save_trace {
                let lines: String = run.events.iter().map(|e| e.to_string() + "\n").collect();
                headless::write_atomic(path, lines)?;
            }
            run
        }
    };
    let report = trace_diff::analyze_run(&result, prototypes, &run)?;
    println!("{}", trace_diff::format_report(&report));
    if let Some(path) = &json {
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
        Command::SteelAxe { seed, seed_map, map_gen_settings, beam_width, out, verify } => {
            steel_axe_command(seed, seed_map, map_gen_settings, beam_width, out, verify)
        }
        Command::Bench { goal, seeds, workers, beam_width, max_ticks, skip_headless, out, compare } => {
            let max_ticks = max_ticks.unwrap_or(goal.default_max_ticks);
            anyhow::ensure!(workers >= 1 && beam_width >= 1 && max_ticks >= 1, "--workers, --beam-width and --max-ticks must be positive");
            let seeds = bench::parse_seeds(&seeds).map_err(|e| anyhow::anyhow!("--seeds: {e}"))?;
            let out = out.unwrap_or_else(|| bench::corpus_dir().join("latest.json"));
            let baseline = compare.as_deref().map(bench::read_report).transpose()?;
            let config = BenchConfig { goal, beam_width, max_ticks, skip_headless };
            let runner = |seed| (goal.run_seed)(seed, &config);
            let report = bench::run_benchmark(&seeds, workers, config, runner, Some(&out))?;
            println!("{}", bench::summary_text(&report, &out));
            if let Some(baseline) = &baseline {
                println!("{}", bench::format_comparison(&report, baseline));
            }
            Ok(ExitCode::from(bench::exit_code(&report) as u8))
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
        Command::Export { plan, out, runner, zip } => {
            let prototypes = Prototypes::shared()?;
            let plan = Plan::load(&plan)?;
            let options = ExportOptions { runner, ..ExportOptions::default() };
            let mod_dir = export_mod(&plan, &out, prototypes, &options)?;
            println!("{}", mod_dir.display());
            if zip {
                println!("{}", zip_mod(&mod_dir, None)?.display());
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Inspect { seed, radius, out, map_gen_settings } => {
            let settings: Option<Value> = map_gen_settings.as_ref().map(read_json).transpose()?;
            let seed_map = headless::inspect_seed_raw(seed, radius, settings.as_ref(), out.as_deref())?;
            println!("{}", headless::to_json_indented(&headless::inspect_summary(&seed_map), 1)?);
            Ok(ExitCode::SUCCESS)
        }
        Command::TraceDiff { seed, map_gen_settings, seed_map, beam_width, ticks, stall_ticks, trace, save_trace, json } => {
            trace_diff_command(seed, map_gen_settings, seed_map, beam_width, ticks, stall_ticks, trace, save_trace, json)
        }
        Command::Resources { command } => resources_command(command),
    }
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
