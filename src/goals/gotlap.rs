//! Getting on Track Like a Pro: bootstrap steam power, research railway and place a locomotive.
use super::{
    GoalSpec,
    opening::{self, OpeningProgress, OpeningTask, Ore},
};
use crate::{
    bench::{self, BenchConfig, SeedRun},
    blocks::find_coal_loops,
    headless,
    search::{self, ScheduleDomain, SearchResult},
    sim::*,
    sites::{extract_sites_with, footprint},
    types::*,
};
use anyhow::{Result, anyhow};
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::{collections::BTreeSet, fmt, sync::Arc};
mod layout;
pub use layout::{FieldMachine, GotlapLayout, PadKind, TourStop, build_layout};
pub use service::Role;
pub mod micro;
pub mod post_micro;
mod service;

pub const VERIFY_TICKS: i64 = 216_000;
pub const VERIFY_STALL_TICKS: i64 = 1200;
pub static SPEC: GoalSpec = GoalSpec {
    name: "gotlap",
    goal: "place locomotive",
    default_max_ticks: VERIFY_TICKS,
    default_headless_workers: 2,
    target_ticks: 144000,
    run_seed,
};

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum BuildOrder {
    AmsFirst,
    LabsFirst,
}
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Build {
    Red(u8),
    Green(u8),
    Engine(u8),
    Gear(u8),
    Cable(u8),
    Labs(u8),
    Iron(u8),
    Copper(u8),
    Loop,
    SteelRow,
}
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct GotlapConfig {
    pub iron: usize,
    pub copper: usize,
    pub loops: usize,
    pub stone_drills: usize,
    pub labs: usize,
    pub labs0: usize,
    pub red: usize,
    pub green: usize,
    pub engine: usize,
    pub gear: usize,
    pub cable: usize,
    pub steel_furnaces: usize,
    pub order: BuildOrder,
}
impl fmt::Display for GotlapConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "labs={} red={} green={} iron={} cu={} loops={} stone={} order={:?}",
            self.labs, self.red, self.green, self.iron, self.copper, self.loops, self.stone_drills, self.order
        )?;
        if self.gear > 0 {
            write!(f, " gear={}", self.gear)?;
        }
        Ok(())
    }
}
pub fn build_list(cfg: &GotlapConfig) -> Vec<Build> {
    use Build::*;
    let extra_iron = cfg.iron.saturating_sub(6);
    let iron1 = Iron(extra_iron.min(4) as u8);
    let iron2 = Iron(extra_iron.saturating_sub(4) as u8);
    let labs1 = Labs(cfg.labs.saturating_sub(cfg.labs0).min(4) as u8);
    let labs2 = Labs(cfg.labs.saturating_sub(cfg.labs0 + 4) as u8);
    let mut v = match cfg.order {
        BuildOrder::AmsFirst => vec![Red(cfg.red as u8), iron1, labs1],
        BuildOrder::LabsFirst => vec![labs1, Red(cfg.red.min(3) as u8), iron1, Red(cfg.red.saturating_sub(3) as u8)],
    };
    if cfg.loops >= 2 {
        v.push(Loop);
    }
    let green = Green(cfg.green as u8);
    v.extend(if cfg.order == BuildOrder::AmsFirst {
        [iron2, green]
    } else {
        [green, iron2]
    });
    v.extend([Copper(cfg.copper.saturating_sub(2) as u8), labs2, SteelRow]);
    if cfg.loops >= 3 {
        v.push(Loop);
    }
    v.extend([Engine(cfg.engine as u8), Gear(cfg.gear as u8), Cable(cfg.cable as u8)]);
    v.retain(|b| {
        !matches!(
            b,
            Red(0) | Green(0) | Engine(0) | Gear(0) | Cable(0) | Labs(0) | Iron(0) | Copper(0)
        )
    });
    v
}
/// Anonymous assemblers an expansion places, if it places assemblers.
pub fn assembler_count(b: Build) -> Option<usize> {
    match b {
        Build::Red(n) | Build::Green(n) | Build::Engine(n) | Build::Gear(n) | Build::Cable(n) => Some(n as usize),
        _ => None,
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Horizon {
    Short,
    Long,
}
impl Horizon {
    pub fn ticks(self) -> i64 {
        match self {
            Self::Short => 5400,
            Self::Long => 10800,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Open(OpeningTask),
    /// A Split-1 micro action (`micro::GotlapSplit1`).
    Micro(micro::GotlapMicroAction),
    /// A Split-2 (post-power) micro action (`post_micro::GotlapSplit2`).
    PostMicro(post_micro::GotlapPostAction),
    BuildPower,
    LoadAutomation,
    HandRed { batch: i64 },
    BuildNext,
    Cycle { h: Horizon },
    SmeltSteel,
    Finish,
}
impl fmt::Display for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open(t) => write!(f, "{t}"),
            Self::Micro(a) => write!(f, "{a}"),
            Self::PostMicro(a) => write!(f, "{a}"),
            Self::HandRed { batch } => write!(f, "HandRed(batch={batch})"),
            Self::Cycle { h } => write!(f, "Cycle(h={h:?})"),
            _ => write!(f, "{self:?}()"),
        }
    }
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Progress {
    pub open: OpeningProgress,
    pub micro: micro::MicroProgress,
    pub post: post_micro::PostProgress,
    pub power: bool,
    pub automation_loaded: bool,
    pub next_build: usize,
    pub red_hand: i64,
    pub red_loaded: i64,
    pub green_loaded: i64,
    pub kits_queued: i64,
    pub red_gears_queued: i64,
    pub steel: u8,
    pub engines: u8,
    pub loco_kit: bool,
    pub done: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Key {
    flags: [bool; 7],
    counts: [i64; 17],
}
impl Progress {
    fn key(&self) -> Key {
        let p = &self.open;
        Key {
            flags: [
                p.wrecks_done,
                p.handmined,
                p.coal_built,
                self.power,
                self.automation_loaded,
                self.loco_kit,
                self.done,
            ],
            counts: [
                p.wrecks_looted as i64,
                p.huge_mined.count_ones() as i64,
                p.big_mined.count_ones() as i64,
                p.used_trees.len() as i64,
                p.coal_mined,
                p.stone_mined,
                p.iron_built as i64,
                p.stone_built as i64,
                p.copper_built as i64,
                self.next_build as i64,
                self.steel as i64,
                self.engines as i64,
                self.red_hand / 10,
                self.red_loaded / 20,
                self.green_loaded / 20,
                self.kits_queued / 20,
                self.red_gears_queued / 40,
            ],
        }
    }
}
fn candidates(sites: &Sites, map: &SeedMap, p: &Prototypes) -> Vec<GotlapConfig> {
    let stone = sites.huge_rocks.iter().take(3).filter(|r| r.dist(sites.spawn) <= 65.).count() * 24
        + map
            .rocks
            .iter()
            .filter(|r| {
                matches!(r.name.as_str(), "big-rock" | "big-sand-rock") && Point::new(r.x, r.y).dist(sites.spawn) <= 65.
            })
            .count()
            .min(10)
            * 19;
    let mut result = vec![];
    for (labs, green, red, iron, copper, loops) in [
        (8, 4, 5, 12, 4, 2),
        (10, 4, 5, 12, 4, 2),
        (10, 5, 6, 14, 4, 3),
        (12, 5, 5, 14, 4, 3),
        (12, 5, 5, 16, 5, 3),
    ] {
        let iron = iron.min(sites.iron_slots.len());
        let copper = copper.min(sites.copper_slots.len());
        if iron < 4 || copper < 2 {
            continue;
        }
        let stone_drills = if stone >= 220 { 0 } else { 2.min(sites.stone_slots.len()) };
        let mut reserved = FxHashSet::default();
        for s in sites.iron_slots[..iron]
            .iter()
            .chain(&sites.copper_slots[..copper])
            .chain(&sites.stone_slots[..stone_drills])
        {
            reserved.extend(footprint(s.drill));
            reserved.extend(footprint(s.furnace));
        }
        let loops = find_coal_loops(sites, map, p, 4, loops, &reserved).len();
        if loops == 0 {
            continue;
        }
        assert!(60. * labs as f64 + 77.5 * (red + green + 1) as f64 <= LOAD_LIMIT * 1800.);
        for order in [BuildOrder::AmsFirst, BuildOrder::LabsFirst] {
            let cfg = GotlapConfig {
                iron,
                copper,
                loops,
                stone_drills,
                labs,
                labs0: 2,
                red,
                green,
                engine: 1,
                gear: 0,
                cable: 0,
                steel_furnaces: 6,
                order,
            };
            if !result.contains(&cfg) {
                result.push(cfg);
            }
        }
    }
    result
}

fn execute_task<'a>(
    sim: &mut SimState<'a>,
    p: &Progress,
    task: Task,
    layout: &'a GotlapLayout,
    cfg: &GotlapConfig,
) -> SimResult<Progress> {
    let mut next = p.clone();
    match task {
        Task::Open(t) => opening::execute_open(sim, &mut next.open, t, &layout.base, &layout.coal_loops[0])?,
        Task::Micro(a) => next = micro::execute(sim, p, a, layout, cfg, None)?,
        Task::PostMicro(a) => next = post_micro::execute(sim, p, a, layout, cfg, None)?,
        _ => service::execute(sim, &mut next, task, layout, cfg)?,
    }
    finish_task(sim, &mut next);
    Ok(next)
}
/// Bookkeeping after every task: smelter counts and research progress.
fn finish_task(sim: &mut SimState, next: &mut Progress) {
    next.open.iron_built = sim.iron_smelters.len();
    next.open.copper_built = sim.copper_smelters.len();
    sim.advance_research(sim.tick);
    if let Some(r) = sim.factory.as_ref().and_then(|f| f.research.as_ref()) {
        [next.red_loaded, next.green_loaded] = r.delivered;
    }
}
/// Plate and hand-crafting cost of an expansion, excluding the poles shared by a cell.
pub(super) fn build_cost(b: Build, l: &GotlapLayout) -> (i64, i64, i64) {
    let (i, c, t, n) = match b {
        Build::Labs(n) => (36, 15, 1330, n),
        Build::Red(n) | Build::Green(n) | Build::Engine(n) | Build::Gear(n) | Build::Cable(n) => (22, 5, 419, n),
        Build::Iron(n) | Build::Copper(n) => (9, 0, 276, n),
        Build::SteelRow => (0, 0, 31, l.steel_row.furnaces.len() as u8),
        Build::Loop => (9, 0, 245, 4),
    };
    (i * n as i64, c * n as i64, t * n as i64)
}
fn metal_available(sim: &SimState, metal: Metal, horizon: i64) -> i64 {
    sim.inv.get(metal.plate())
        + sim
            .smelters(metal)
            .iter()
            .map(|s| {
                let mut forecast = s.clone();
                forecast.available(sim.tick + horizon)
            })
            .sum::<i64>()
}
pub fn legal_next_tasks(sim: &mut SimState, p: &Progress, l: &GotlapLayout, cfg: &GotlapConfig) -> Vec<Task> {
    if p.done {
        return vec![];
    }
    if !p.power {
        let mut tasks = opening_tasks(sim, &p.open, l, cfg)
            .into_iter()
            .map(Task::Open)
            .collect::<Vec<_>>();
        // When the site is capped at six iron pairs, the opening builds all of them.
        // Larger fields finish the remaining pairs in their later Iron expansion.
        let opening_iron = if cfg.iron <= 6 { cfg.iron } else { 4 };
        if p.open.coal_built
            && p.open.iron_built >= opening_iron
            && p.open.copper_built >= 2
            && sim.inv.get("wood") >= l.need_wood - 2 * cfg.stone_drills as i64
            && (p.open.stone_built > 0
                || sim.inv.get("stone")
                    >= 6 + (10 * (cfg.iron - p.open.iron_built + cfg.copper - p.open.copper_built)
                        + 5 * (cfg.steel_furnaces + l.coal_loops[1..].iter().map(|c| c.drills.len()).sum::<usize>()))
                        as i64)
        {
            tasks.push(Task::BuildPower);
        }
        return tasks;
    }
    if !p.automation_loaded {
        return vec![Task::LoadAutomation];
    }
    let f = sim.factory.as_ref().unwrap();
    let r = f.research.as_ref().unwrap();
    if p.engines >= 2
        && p.loco_kit
        && r.predict_done("railway").is_some()
        && (p.steel >= 2
            || sim.inv.get("steel-plate")
                + f.crafters
                    .iter()
                    .filter(|c| c.role == "steel")
                    .map(|c| c.credit(sim.tick))
                    .sum::<i64>()
                >= 31)
    {
        return vec![Task::Finish];
    }
    if p.steel == 0
        && f.crafters.iter().any(|c| c.role == "steel")
        && sim.unlock_tick("steel-plate").is_some_and(|t| t <= sim.tick + 3600)
        && metal_available(sim, Metal::Iron, 0) >= 270
    {
        return vec![Task::SmeltSteel];
    }
    let mut tasks = vec![Task::Cycle { h: Horizon::Short }];
    if sim.craft_end - sim.tick < 5400 {
        tasks.push(Task::Cycle { h: Horizon::Long });
    }
    if let Some(&b) = l.builds.get(p.next_build) {
        let (iron, copper, _) = build_cost(b, l);
        let needs_am = matches!(
            b,
            Build::Red(_) | Build::Green(_) | Build::Engine(_) | Build::Gear(_) | Build::Cable(_)
        );
        if metal_available(sim, Metal::Iron, 7200) >= iron
            && metal_available(sim, Metal::Copper, 7200) >= copper
            && (!needs_am || sim.unlock_tick("assembling-machine-1").is_some_and(|t| t <= sim.tick + 3600))
            && (!matches!(b, Build::Engine(_)) || r.predict_done("engine").is_some())
        {
            tasks.push(Task::BuildNext);
        }
    }
    if p.red_hand < 155 && p.red_loaded < 155 && !f.crafters.iter().any(|c| c.role == "red" && c.loaded > 0) {
        tasks.extend([Task::HandRed { batch: 10 }, Task::HandRed { batch: 20 }]);
    }
    tasks
}
pub fn estimate_remaining_ticks(sim: &SimState, p: &Progress, l: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
    if p.done {
        return 0;
    }
    let f = sim.factory.as_ref().unwrap();
    let r = f.research.as_ref();
    let labs = r.map_or(0, |r| r.labs.len()) as i64;
    let eff = (labs + cfg.labs as i64).max(2);
    let mut red = p.red_loaded;
    let mut green = p.green_loaded;
    let mut unfunded_work = 0;
    for (count, dur, mixed) in [
        (10, 606, false),
        (75, 303, false),
        (50, 303, false),
        (20, 909, false),
        (100, 909, true),
        (200, 1818, true),
        (75, 1818, true),
    ] {
        let funded = count.min(if mixed { red.min(green) } else { red });
        unfunded_work += (count - funded) * dur;
        red -= funded;
        if mixed {
            green -= funded;
        }
    }
    let last = r
        .and_then(|r| r.techs.iter().rev().find_map(|t| r.predict_done(t.name)))
        .unwrap_or(sim.tick);
    let research = 2 * unfunded_work / eff + (last - sim.tick).max(0);
    let count = |role| f.crafters.iter().filter(|c| c.role == role).count() as i64;
    let red = (530 - p.red_loaded).max(0) * 607 / if count("red") > 0 { count("red") } else { cfg.red as i64 }
        + if count("red") == 0 { 2500 } else { 0 };
    let green = (375 - p.green_loaded).max(0) * 729
        / if count("green") > 0 {
            count("green")
        } else {
            cfg.green as i64
        }
        + (sim.unlock_tick("logistic-science-pack").unwrap_or(sim.tick) - sim.tick).max(0);
    let (ib, cb, tb) = l.builds[p.next_build..]
        .iter()
        .map(|&b| build_cost(b, l))
        .fold((0, 0, 0), |(i, c, t), (ii, cc, tt)| (i + ii, c + cc, t + tt));
    let kits = (375 - p.kits_queued).max(0);
    let hand = (sim.craft_end - sim.tick).max(0)
        + kits * 341 / 2
        + (520 - p.red_hand - p.red_gears_queued).max(0) * 31
        + tb
        + if p.engines == 0 { 1860 } else { 0 }
        + if p.loco_kit { 0 } else { 775 }
        + 303;
    let ib = ib
        + 2 * (530 - p.red_loaded).max(0)
        + kits * 11 / 2
        + if p.steel == 0 { 270 } else { 0 }
        + if p.engines == 0 { 80 } else { 0 }
        + 11;
    let cb = cb + (530 - p.red_loaded).max(0) + kits * 3 / 2 + 15;
    let iron = (ib - metal_available(sim, Metal::Iron, 0)).max(0) * 252 / (p.open.iron_built.max(1) as i64);
    let copper = (cb - metal_available(sim, Metal::Copper, 0)).max(0) * 252 / (p.open.copper_built.max(1) as i64);
    // Green throughput starts only after the expansion hands us its assemblers.
    let remaining = &l.builds[p.next_build..];
    let green_setup = remaining.iter().position(|b| matches!(b, Build::Green(_))).map_or(0, |i| {
        remaining[..=i].iter().map(|&b| build_cost(b, l).2).sum::<i64>()
    });
    research.max(red).max(green).max(hand).max(iron).max(copper)
        + green_setup
        + tb / 2
        + 400
        + RESEARCH_GATE_MARGIN
        + if p.green_loaded < 375 { 729 + 1818 } else { 0 }
}
fn first_unset(mask: u64, n: usize) -> Option<usize> {
    (0..n).find(|&i| mask & (1 << i) == 0)
}

fn opening_tasks(sim: &SimState, prog: &OpeningProgress, layout: &GotlapLayout, cfg: &GotlapConfig) -> Vec<OpeningTask> {
    let mut tasks = Vec::new();
    let n_iron = layout.iron_slots.len().min(6);
    let n_copper = layout.copper_slots.len().min(2);
    let n_stone = layout.stone_slots.len();
    let n_coal = layout.coal_loops[0].drills.len() as i64;
    let coal = sim.inv.get("coal");
    let stone = sim.inv.get("stone");
    let wood = sim.inv.get("wood");

    // 1. Opening wreck choice (once, before placing iron 1).
    if !prog.wrecks_done && prog.iron_built == 0 && prog.huge_mined == 0 {
        let max_w = 3.min(layout.iron_wrecks.len());
        for k in BTreeSet::from([0, 2.min(max_w), max_w]) {
            tasks.push(OpeningTask::LootWrecks { count: k });
        }
        return tasks;
    }

    // 2. Opening coal/stone before iron 1: prefer a nearby huge rock, else hand-mine coal ore.
    let near_huge = !layout.huge_rocks.is_empty() && layout.huge_rocks[0].dist(layout.sites.spawn) <= 65.0;
    if prog.iron_built == 0 {
        if near_huge && prog.huge_mined & 1 == 0 {
            return vec![OpeningTask::MineHugeRock { idx: 0 }];
        }
        if coal < 10 {
            if layout.handmine_coal.is_some() {
                return vec![OpeningTask::MineOre {
                    item: Ore::Coal,
                    count: 24,
                }];
            }
            if !layout.huge_rocks.is_empty() && prog.huge_mined & 1 == 0 {
                return vec![OpeningTask::MineHugeRock { idx: 0 }];
            }
        }
        return vec![OpeningTask::PlaceIronSmelters {
            count: 1,
            initial_coal: 3,
        }];
    }

    // 4. Optional early hand-mining into iron smelter 1.
    if prog.iron_built == 1 && !prog.handmined && layout.handmine_ore.is_some() {
        tasks.push(OpeningTask::HandmineIron { count: 6 });
    }

    // Enough stone (or passive stone drills) for `need` stone?
    let can_afford_stone = |need: i64| stone >= need || prog.stone_built > 0;

    // 5. Mine extra rocks / ore only when actually short on coal or stone.
    // Leave fuel for the active smelters while they make the loop's drills.
    let need_pre_coal = n_coal + if prog.iron_built < 2 { 6 } else { 8 };
    if !prog.coal_built && coal < need_pre_coal && layout.handmine_coal.is_some() && prog.coal_mined < 48 {
        tasks.push(OpeningTask::MineOre {
            item: Ore::Coal,
            count: 12,
        });
    }
    let stone_rem = 10 * ((cfg.iron - prog.iron_built) + (cfg.copper - prog.copper_built)) as i64
        + 5 * (cfg.steel_furnaces + 1 + cfg.loops * 4) as i64;
    if prog.stone_built == 0 && stone < stone_rem {
        if let Some(hr) = first_unset(prog.huge_mined, layout.huge_rocks.len()) {
            tasks.push(OpeningTask::MineHugeRock { idx: hr });
        }
        if let Some(br) = first_unset(prog.big_mined, layout.big_rocks.len()) {
            tasks.push(OpeningTask::MineBigRock { idx: br });
        } else if layout.handmine_stone.is_some() && prog.stone_mined < 160 {
            tasks.push(OpeningTask::MineOre {
                item: Ore::Stone,
                count: 20,
            });
        }
    }

    // 6. Chop a tree if we still need wood for stone chests or power poles.
    let wood_needed_still = layout.need_wood - 2 * prog.stone_built as i64;
    if wood < wood_needed_still && prog.used_trees.len() < layout.sites.trees.len() {
        tasks.push(OpeningTask::ChopTree { search_off_grid: true });
    }

    // 7. Coal loop (once iron >= 2 so 2 drills easily produce 36 plates before fuel runs out).
    if !prog.coal_built && prog.iron_built >= 2 && can_afford_stone(5 * n_coal) && coal >= n_coal {
        tasks.push(OpeningTask::BuildCoalLoop);
    }

    // 8. Stone drills (if configured).
    if n_stone > 0
        && prog.stone_built == 0
        && prog.coal_built
        && wood >= 2 * n_stone as i64
        && can_afford_stone(5 * n_stone as i64)
    {
        tasks.push(OpeningTask::BuildStoneDrills { count: n_stone });
    }

    // 9. Expand iron smelters (ramping up to 4 drills before the coal loop if there is rock coal).
    if prog.iron_built < n_iron {
        let rem = n_iron - prog.iron_built;
        if !prog.coal_built {
            let max_pre = rem.min(4usize.saturating_sub(prog.iron_built));
            for b in BTreeSet::from([1.min(max_pre), 2.min(max_pre)]) {
                if b > 0 && can_afford_stone(10 * b as i64) && coal >= 6 * b as i64 + n_coal {
                    tasks.push(OpeningTask::PlaceIronSmelters {
                        count: b,
                        initial_coal: 3,
                    });
                }
            }
        } else {
            // With the coal loop running, offer smooth ramp batches (2, 4, or all remaining).
            for b in BTreeSet::from([2.min(rem), 4.min(rem), rem]) {
                if can_afford_stone(10 * b as i64) {
                    tasks.push(OpeningTask::PlaceIronSmelters {
                        count: b,
                        initial_coal: 3,
                    });
                }
            }
        }
    }

    // 10. Copper smelters (even before the coal loop with rock coal, so copper starts smelting early).
    if prog.copper_built == 0
        && prog.iron_built >= 2
        && can_afford_stone(10 * n_copper as i64)
        && (prog.coal_built || coal >= 6 * n_copper as i64 + n_coal)
    {
        tasks.push(OpeningTask::PlaceCopperSmelters {
            count: n_copper,
            initial_coal: 3,
        });
    }

    tasks
}
pub type ScheduleSearchResult = SearchResult<Gotlap<'static>>;
pub struct Gotlap<'a> {
    pub seed_map: &'a SeedMap,
    pub prototypes: &'a Prototypes,
    pub sites: Arc<Sites>,
}

impl<'a> Gotlap<'a> {
    pub fn new(seed_map: &'a SeedMap, prototypes: &'a Prototypes) -> Self {
        Self {
            seed_map,
            prototypes,
            sites: Arc::new(extract_sites_with(seed_map, prototypes, 24)),
        }
    }
}

impl ScheduleDomain for Gotlap<'_> {
    type Config = GotlapConfig;
    type Layout = GotlapLayout;
    type Task = Task;
    type State = Progress;
    type Key = Key;

    fn name(&self) -> &str {
        "GOTLAP"
    }

    fn candidates(&self) -> Vec<GotlapConfig> {
        candidates(&self.sites, self.seed_map, self.prototypes)
    }

    fn build_layout(&self, cfg: &GotlapConfig) -> Result<GotlapLayout> {
        build_layout(&self.sites, self.seed_map, self.prototypes, cfg)
    }

    fn config_label(&self, cfg: &GotlapConfig) -> String {
        cfg.to_string()
    }

    fn init_sim<'a>(sim: &mut SimState<'a>, _: &'a GotlapLayout, _: &GotlapConfig) {
        sim.cfg = SimConfig::GOTLAP;
        sim.factory = Some(Box::default());
    }
    fn route_cache(layout: &GotlapLayout) -> &RouteCache {
        &layout.route_cache
    }

    fn legal_next_tasks(sim: &mut SimState<'_>, prog: &Progress, layout: &GotlapLayout, cfg: &GotlapConfig) -> Vec<Task> {
        legal_next_tasks(sim, prog, layout, cfg)
    }

    fn execute_task<'s>(
        sim: &mut SimState<'s>,
        prog: &Progress,
        task: Task,
        layout: &'s GotlapLayout,
        cfg: &GotlapConfig,
    ) -> SimResult<Progress> {
        execute_task(sim, prog, task, layout, cfg)
    }

    fn estimate_remaining_ticks(sim: &SimState<'_>, prog: &Progress, layout: &GotlapLayout, cfg: &GotlapConfig) -> i64 {
        estimate_remaining_ticks(sim, prog, layout, cfg)
    }

    fn is_done(prog: &Progress) -> bool {
        prog.done
    }

    fn key(prog: &Progress) -> Key {
        prog.key()
    }
}

/// Search the fastest GOTLAP schedule: Split 1 on the micro engine for every macro candidate, then the post-power
/// macro search from each candidate's Split-1 frontier, keeping the fastest exactly replayed finalist.
pub fn optimize_gotlap_schedule(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    verbose: bool,
) -> Result<ScheduleSearchResult> {
    let domain = Gotlap::new(seed_map, prototypes);
    let r = micro::optimize(&domain, prototypes, &micro::HybridOptions::new(beam_width, verbose))?;
    // The result's config, layout and task types do not borrow, so it can be retyped free of the domain's lifetime.
    Ok(SearchResult {
        config: r.config,
        layout: r.layout,
        tasks: r.tasks,
        est_ticks: r.est_ticks,
        candidates_evaluated: r.candidates_evaluated,
        states_expanded: r.states_expanded,
    })
}

/// Replay the winning task sequence with exact routing and recorded steps to emit the `Plan`.
pub fn replay_schedule(
    result: &ScheduleSearchResult,
    prototypes: &Prototypes,
    map_gen_settings: Option<Value>,
) -> Result<Plan> {
    let (sim, _) = search::replay(result, prototypes, true).map_err(|e| anyhow!("replay failed: {e}"))?;
    Ok(sim.to_plan(SPEC.goal, map_gen_settings))
}

/// Replay `result.tasks` with exact routing (no steps) to get the true simulated ticks.
pub fn exact_replay_ticks(result: &ScheduleSearchResult, prototypes: &Prototypes) -> Option<i64> {
    search::exact_replay_ticks(result, prototypes)
}

// ---------------------------------------------------------------------------------------------------------------
// Plans and the benchmark runner
// ---------------------------------------------------------------------------------------------------------------

/// Search the fastest GOTLAP schedule for `seed_map` and replay it into a plan.
pub fn build_gotlap_plan(
    seed_map: &SeedMap,
    prototypes: &Prototypes,
    beam_width: usize,
    map_gen_settings: Option<Value>,
    verbose: bool,
) -> Result<(ScheduleSearchResult, Plan)> {
    let search = optimize_gotlap_schedule(seed_map, prototypes, beam_width, verbose)?;
    let plan = replay_schedule(&search, prototypes, map_gen_settings)?;
    Ok((search, plan))
}

/// Solve, validate, and (unless `config.skip_headless`) verify one corpus seed for the benchmark.
pub fn run_seed(seed: u64, config: &BenchConfig) -> SeedRun {
    let mut result = SeedResult::new(seed, "FAIL:inspect");
    let mut stage = "inspect";
    let outcome = (|| -> Result<Plan> {
        let settings = bench::load_map_settings()?;
        let seed_map = inspect_if_treeless(seed, bench::cached_seed_map(seed, Some(&settings))?, Some(&settings))?;

        stage = "optimize";
        let prototypes = Prototypes::shared()?;
        let search = optimize_gotlap_schedule(&seed_map, prototypes, config.beam_width, false)?;
        result.est_ticks = Some(search.est_ticks);
        stage = "replay";
        let plan = replay_schedule(&search, prototypes, Some(settings))?;
        result.steps = Some(plan.steps.len());

        let capped = BenchConfig {
            max_ticks: config.max_ticks.min(search.est_ticks + search.est_ticks / 10 + 3600),
            ..*config
        };
        bench::check_plan(
            &plan,
            &seed_map,
            prototypes,
            &capped,
            VERIFY_STALL_TICKS,
            &mut result,
            &mut stage,
        )?;
        Ok(plan)
    })();
    if let Err(e) = &outcome {
        result.status = format!("FAIL:{stage}");
        result.reason = "RuntimeError".into();
        result.detail = format!("{e:#}");
    }
    SeedRun { result, plan: outcome.ok() }
}

/// Search farther for wood when automatic inspection found no trees in the starting area.
pub fn inspect_if_treeless(seed: u64, seed_map: SeedMap, settings: Option<&Value>) -> Result<SeedMap> {
    if seed_map.trees.is_empty() {
        headless::inspect_seed(seed, 256, settings, None)
    } else {
        Ok(seed_map)
    }
}

#[cfg(test)]
mod tests;
