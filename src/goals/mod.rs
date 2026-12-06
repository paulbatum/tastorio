//! Speedrun goals. Each goal module implements [`crate::search::ScheduleDomain`], compiles its searched schedule
//! into a `Plan`, and registers a [`GoalSpec`] in [`GOALS`] so `tastorio bench --goal <name>` can run it.

use anyhow::{Result, anyhow};

use crate::bench::{BenchConfig, SeedRun};

pub mod gotlap;
pub mod opening;
pub mod steel_axe;
pub mod steel_axe_micro;

/// A benchmarkable goal: its names, tick budgets, and per-seed pipeline.
#[derive(Debug)]
pub struct GoalSpec {
    /// CLI name (`tastorio bench --goal <name>`), recorded as `BenchReport.goal`.
    pub name: &'static str,
    /// The `Plan.goal` string of this goal's plans.
    pub goal: &'static str,
    /// Headless tick cap when `--max-ticks` is omitted.
    pub default_max_ticks: i64,
    /// Parallel headless workers when `--workers` is omitted.
    pub default_headless_workers: usize,
    /// Passes finishing under this many ticks count toward `BenchSummary.under_target`.
    pub target_ticks: i64,
    /// Solve, validate, and (unless `config.skip_headless`) verify one corpus seed.
    pub run_seed: fn(u64, &BenchConfig) -> SeedRun,
}

/// Every registered goal.
pub static GOALS: &[&GoalSpec] = &[&steel_axe::SPEC, &gotlap::SPEC];

/// The registered goal called `name`.
pub fn find_goal(name: &str) -> Result<&'static GoalSpec> {
    GOALS.iter().copied().find(|g| g.name == name).ok_or_else(|| {
        let known: Vec<&str> = GOALS.iter().map(|g| g.name).collect();
        anyhow!("unknown goal `{name}` (known goals: {})", known.join(", "))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_goal_by_name() {
        let spec = find_goal("steel-axe").unwrap();
        assert_eq!((spec.goal, spec.default_max_ticks, spec.target_ticks), ("research steel-axe", 70000, 12 * 3600));
        // Steel Axe% is planned by the Macro+Micro planner.
        let micro: fn(u64, &BenchConfig) -> SeedRun = steel_axe_micro::run_seed;
        assert!(std::ptr::fn_addr_eq(spec.run_seed, micro));
        let spec = find_goal("gotlap").unwrap();
        assert_eq!((spec.goal, spec.default_max_ticks, spec.target_ticks), ("place locomotive", 216_000, 144_000));
        let err = find_goal("nope").unwrap_err().to_string();
        assert!(err.contains("`nope`") && err.contains("steel-axe"), "{err}");
    }

    #[test]
    fn goal_names_are_distinct() {
        let mut names: Vec<&str> = GOALS.iter().map(|g| g.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), GOALS.len());
    }
}
