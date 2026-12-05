use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::Value;

use tastorio::bench::{self, BenchConfig};
use tastorio::exporter::{ExportOptions, RunnerKind, export_mod, zip_mod};
use tastorio::headless;
use tastorio::steel_axe::{self, VERIFY_STALL_TICKS, VERIFY_TICKS};
use tastorio::types::{Plan, Prototypes, SeedMap, Severity};
use tastorio::validator::validate_plan;

/// Native tastorio: Steel Axe% search, plan validation, export, and benchmarking.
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
    /// Benchmark the Steel Axe% solver on the seed corpus.
    Bench {
        /// `default` or comma-separated seeds.
        #[arg(long, default_value = "default")]
        seeds: String,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 20)]
        beam_width: usize,
        #[arg(long, default_value_t = VERIFY_TICKS)]
        max_ticks: i64,
        /// Validate plans without verifying the goal headless.
        #[arg(long)]
        skip_headless: bool,
        /// Report path (default runs/corpus/latest.json).
        #[arg(long)]
        out: Option<PathBuf>,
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
}

fn read_json<T: serde::de::DeserializeOwned>(path: &PathBuf) -> Result<T> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

fn print_diagnostics(plan: &Plan, prototypes: &Prototypes, seed_map: Option<&SeedMap>) -> bool {
    let diagnostics = validate_plan(plan, prototypes, seed_map);
    for d in &diagnostics {
        println!("{}", steel_axe::format_diagnostic(d));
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
        let run = steel_axe::run_plan_headless(&plan, VERIFY_TICKS, prototypes, VERIFY_STALL_TICKS)?;
        println!("{}", headless::to_json_indented(&run, 1)?);
    }
    Ok(ExitCode::SUCCESS)
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Command::SteelAxe { seed, seed_map, map_gen_settings, beam_width, out, verify } => {
            steel_axe_command(seed, seed_map, map_gen_settings, beam_width, out, verify)
        }
        Command::Bench { seeds, workers, beam_width, max_ticks, skip_headless, out } => {
            anyhow::ensure!(workers >= 1 && beam_width >= 1 && max_ticks >= 1, "--workers, --beam-width and --max-ticks must be positive");
            let seeds = bench::parse_seeds(&seeds).map_err(|e| anyhow::anyhow!("--seeds: {e}"))?;
            let out = out.unwrap_or_else(|| bench::corpus_dir().join("latest.json"));
            let config = BenchConfig { beam_width, max_ticks, skip_headless };
            let runner = |seed| steel_axe::run_seed(seed, beam_width, max_ticks, skip_headless);
            let report = bench::run_benchmark(&seeds, workers, config, runner, Some(&out))?;
            println!("{}", bench::summary_text(&report, &out));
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
