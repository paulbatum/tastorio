//! Profile the Steel Axe% micro planner on corpus seeds.
//!
//! `cargo run --release --example prof_micro -- [SEED ...] [--beam-width N]` (default seed 346705522, beam 20)
//! prints, per seed, Split 1 and Split 2 search time and expansions, the winner's search estimate and exact-replay
//! ticks, and offline validator error/warning counts for the exported plan.

use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tastorio::bench;
use tastorio::goals::steel_axe_micro::{HybridOptions, optimize_steel_axe_micro_profiled, schedule_plan};
use tastorio::types::{Prototypes, Severity};
use tastorio::validator::validate_plan;

const DEFAULT_SEED: u64 = 346705522;
const DEFAULT_BEAM_WIDTH: usize = 20;

fn parse_args() -> Result<(Vec<u64>, usize)> {
    let mut seeds = Vec::new();
    let mut beam_width = DEFAULT_BEAM_WIDTH;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--beam-width" {
            let v = args.next().context("--beam-width needs a value")?;
            beam_width = v.parse().with_context(|| format!("bad --beam-width {v}"))?;
        } else if arg == "-h" || arg == "--help" {
            println!("usage: prof_micro [SEED ...] [--beam-width N]   (default seed {DEFAULT_SEED}, beam {DEFAULT_BEAM_WIDTH})");
            std::process::exit(0);
        } else {
            seeds.push(arg.parse().with_context(|| format!("bad seed {arg}"))?);
        }
    }
    if beam_width == 0 {
        bail!("--beam-width must be positive");
    }
    if seeds.is_empty() {
        seeds.push(DEFAULT_SEED);
    }
    Ok((seeds, beam_width))
}

fn profile_seed(seed: u64, beam_width: usize, settings: &serde_json::Value, prototypes: &'static Prototypes) -> Result<bool> {
    let seed_map = bench::cached_seed_map(seed, Some(settings))?;
    let opts = HybridOptions::new(beam_width);
    let started = Instant::now();
    let (sched, prof) = optimize_steel_axe_micro_profiled(&seed_map, prototypes, &opts)?;
    let solve_secs = started.elapsed().as_secs_f64();
    let plan = schedule_plan(&sched, prototypes, Some(settings.clone()))?;
    let diags = validate_plan(&plan, prototypes, Some(&seed_map));
    let errors = diags.iter().filter(|d| d.severity == Severity::Error).count();
    let warnings = diags.iter().filter(|d| d.severity == Severity::Warning).count();

    println!("seed {seed} (beam {beam_width}): {} candidates, {} feasible", prof.configs, prof.feasible);
    for (k, name) in ["split 1", "split 2"].iter().enumerate() {
        println!(
            "  {name}: {:8.2}s summed, {:9} expanded, {} truncated",
            prof.split_secs[k], prof.split_expanded[k], prof.split_truncated[k]
        );
    }
    println!(
        "  wall: search {:.2}s, replay {:.3}s ({} finalists), solve {:.2}s",
        prof.search_wall_secs, prof.replay_wall_secs, prof.replayed, solve_secs
    );
    println!(
        "  ticks: split1 {}, est {}, exact {} ({:+})",
        sched.split1_ticks,
        prof.winner_search_ticks,
        sched.est_ticks,
        sched.est_ticks - prof.winner_search_ticks
    );
    println!("  plan: {} steps, validator {errors} errors, {warnings} warnings", plan.steps.len());
    for d in diags.iter().take(5) {
        println!("    {:?} {}: {}", d.severity, d.code, d.message);
    }
    Ok(errors == 0 && warnings == 0)
}

fn main() -> Result<ExitCode> {
    let (seeds, beam_width) = parse_args()?;
    let settings = bench::load_map_settings()?;
    let prototypes = Prototypes::shared()?;
    let mut clean = true;
    for seed in seeds {
        match profile_seed(seed, beam_width, &settings, prototypes) {
            Ok(ok) => clean &= ok,
            Err(e) => {
                println!("seed {seed}: FAIL {e:#}");
                clean = false;
            }
        }
    }
    Ok(if clean { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
