//! Steel Axe% TAS plan compiler (port of `tastorio/steel_axe.py`) and the per-seed benchmark runner.
//!
//! [`build_steel_axe_plan`] runs [`optimize_steel_axe_schedule`] (beam search over atomic macro-tasks on the fast
//! [`crate::sim::SimState`]) to choose the fastest task order, batching, and stone strategy, then replays the winning
//! schedule into a Plan.

use std::path::Path;

use anyhow::Result;
use serde_json::Value;

use crate::bench;
use crate::exporter::{ExportOptions, RunnerKind, export_mod};
use crate::headless::{self, TempDir};
use crate::scheduler::{ScheduleSearchResult, optimize_steel_axe_schedule, replay_schedule};
use crate::types::{Diagnostic, Plan, Prototypes, RunResult, SeedMap, SeedResult, Severity};
use crate::validator::validate_plan;

/// ~19.4 min cap for headless verification.
pub const VERIFY_TICKS: i64 = 70000;
/// Stall limit for headless verification runs.
pub const VERIFY_STALL_TICKS: i64 = 1200;

/// Search the fastest Steel Axe% schedule for `seed_map` and replay it into a plan.
pub fn build_steel_axe_plan(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    map_gen_settings: Option<Value>,
    verbose: bool,
) -> Result<(ScheduleSearchResult, Plan)> {
    let search = optimize_steel_axe_schedule(seed_map, prototypes, beam_width, verbose)?;
    let plan = replay_schedule(&search, prototypes, map_gen_settings)?;
    Ok((search, plan))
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
    headless::run_mod_headless(&mod_dir, plan.seed, plan.map_gen_settings.as_ref(), ticks, None)
}

pub fn severity_name(severity: Severity) -> &'static str {
    match severity {
        Severity::Warning => "warning",
        Severity::Error => "error",
    }
}

pub fn format_diagnostic(d: &Diagnostic) -> String {
    format!("step {} {} {}: {}", d.step_index, severity_name(d.severity), d.code, d.message)
}

/// Solve, validate, and (unless `skip_headless`) verify one corpus seed, like `bench.py run_seed`.
pub fn run_seed(seed: u64, beam_width: usize, max_ticks: i64, skip_headless: bool) -> SeedResult {
    let mut result = SeedResult::new(seed, "FAIL:inspect");
    let mut stage = "inspect";
    let outcome = (|| -> Result<()> {
        let settings = bench::load_map_settings()?;
        let seed_map = bench::cached_seed_map(seed, Some(&settings))?;

        stage = "optimize";
        let prototypes = Prototypes::shared()?;
        let search = optimize_steel_axe_schedule(&seed_map, prototypes, beam_width, false)?;
        result.est_ticks = Some(search.est_ticks);
        stage = "replay";
        let plan = replay_schedule(&search, prototypes, Some(settings))?;
        result.steps = Some(plan.steps.len());

        stage = "validate";
        let diagnostics = validate_plan(&plan, prototypes, Some(&seed_map));
        let errors: Vec<&Diagnostic> = diagnostics.iter().filter(|d| d.severity == Severity::Error).collect();
        result.validation_errors = errors.len();
        result.validation_warnings = diagnostics.iter().filter(|d| d.severity == Severity::Warning).count();
        if let Some(first) = errors.first() {
            result.status = "FAIL:validate".into();
            result.reason = first.code.clone();
            result.detail = first.message.clone();
        } else if skip_headless {
            result.status = "VALIDATED".into();
        } else {
            stage = "headless";
            let run = run_plan_headless(&plan, max_ticks, prototypes, VERIFY_STALL_TICKS)?;
            result.real_ticks = if run.completed { run.final_tick } else { None };
            result.headless_warnings = run.warnings.len();
            result.headless_errors = run.errors.len();
            if run.reason.as_deref() == Some("goal") && run.warnings.is_empty() && run.errors.is_empty() {
                result.status = "PASS".into();
            } else {
                result.status = "FAIL:headless".into();
                result.reason = match run.reason.as_deref() {
                    Some("goal") => (if run.errors.is_empty() { "warnings" } else { "errors" }).into(),
                    Some(other) => other.into(),
                    None => "tick limit".into(),
                };
                if let Some(first) = run.errors.first().or(run.warnings.first()) {
                    result.detail = first.to_string();
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = outcome {
        result.status = format!("FAIL:{stage}");
        result.reason = "RuntimeError".into();
        result.detail = format!("{e:#}");
    }
    result
}
