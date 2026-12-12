//! Building and servicing the hand-fed science and engine factory.
use super::{Build, GotlapConfig, GotlapLayout, PadKind, Progress, Task, TourStop, VERIFY_TICKS};
use crate::goals::opening;
use crate::sim::{COAL_KJ_LO, Factory, LAB_DUR, LAB_PACK_LIMIT, Metal, PowerState, SimError, SimResult, SimState, TAKE_MARGIN, sim_bail};
use crate::sites::dist;
use crate::types::Tile;

/// The legacy macro schedule's fixed machine roles. Roles are assigned when an expansion installs its machines (the
/// next free pads in layout order) and tag the placed crafters; the layout's assembler pads stay anonymous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Lab,
    Red,
    Green,
    Engine,
    Gear,
    Cable,
}
impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Self::Lab => "lab",
            Self::Red => "red",
            Self::Green => "green",
            Self::Engine => "engine",
            Self::Gear => "gear",
            Self::Cable => "cable",
        }
    }

    /// The role a legacy-installed crafter was tagged with.
    pub fn of_crafter(tag: &str) -> Option<Self> {
        [Self::Red, Self::Green, Self::Engine, Self::Gear, Self::Cable].into_iter().find(|r| r.name() == tag)
    }
}

pub(super) const RED: &str = "automation-science-pack";
pub(super) const GREEN: &str = "logistic-science-pack";
pub(crate) const RESEARCH: [&str; 7] = ["automation", GREEN, "steel-processing", "logistics", "engine", "logistics-2", "railway"];

fn factory<'s, 'a>(sim: &'s SimState<'a>) -> &'s Factory<'a> {
    sim.factory.as_deref().expect("GOTLAP initializes a factory")
}

fn plates(sim: &mut SimState, iron: i64, copper: i64) -> SimResult<()> {
    sim.wait_and_harvest_plates(Metal::Iron, iron, 8, 0)?;
    sim.wait_and_harvest_plates(Metal::Copper, copper, 8, 0)
}

fn wait_unlock(sim: &mut SimState, recipe: &str) -> SimResult<()> {
    let tick = sim.unlock_tick(recipe).ok_or_else(|| SimError(format!("research for {recipe} is unfunded")))?;
    sim.wait_until(tick, "Wait for research unlock");
    Ok(())
}

fn held_or_pending(sim: &SimState, item: &str) -> i64 {
    sim.inv.get(item) + sim.pending.iter().filter(|(_, p, _)| *p == item).map(|(_, _, n)| n).sum::<i64>()
}

pub(super) fn pole_built(sim: &SimState, pos: crate::types::Point) -> bool {
    sim.built.binary_search(&Tile::containing(pos)).is_ok()
}

pub(super) fn pole_count(sim: &SimState, l: &GotlapLayout, cells: &[usize]) -> i64 {
    cells.iter().flat_map(|&i| l.link_poles[i].iter().chain(&l.cells[i].poles)).filter(|p| !pole_built(sim, p.position)).count() as i64
}

fn wire_cell(sim: &mut SimState, l: &GotlapLayout, i: usize) -> SimResult<()> {
    wire_cell_checked(sim, l, i, &mut |_, _| Ok(()))
}

/// Wire machine cell `i` to the power network, calling `before_first` once the first unbuilt pole is in reach.
pub(super) fn wire_cell_checked(
    sim: &mut SimState,
    l: &GotlapLayout,
    i: usize,
    before_first: &mut dyn FnMut(&mut SimState, crate::types::Point) -> SimResult<()>,
) -> SimResult<()> {
    let mut first = true;
    let mut check = |sim: &mut SimState, pos| {
        if std::mem::take(&mut first) { before_first(sim, pos) } else { Ok(()) }
    };
    for pole in &l.link_poles[i] {
        if pole_built(sim, pole.position) {
            continue;
        }
        // A long shore-to-field link can cross several service stands.
        if dist(sim.pos, pole.position) > sim.reach {
            let poi = l.route_cache.poi.as_ref().unwrap();
            let stand = poi
                .pois()
                .iter()
                .copied()
                .filter(|&pt| dist(pt, pole.position) <= sim.reach && sim.clear(pt))
                .min_by(|&a, &b| dist(a, sim.pos).total_cmp(&dist(b, sim.pos)))
                .or_else(|| {
                    l.spawn_reach.iter().map(|t| t.centre()).filter(|&pt| dist(pt, pole.position) <= sim.reach).min_by(|&a, &b| {
                        dist(a, sim.pos).total_cmp(&dist(b, sim.pos)).then_with(|| a.x.total_cmp(&b.x)).then_with(|| a.y.total_cmp(&b.y))
                    })
                })
                .ok_or_else(|| SimError("no reachable stand for power line".into()))?;
            sim.walk_to(stand, "Walk along power line")?;
        }
        check(sim, pole.position)?;
        sim.build(pole, "Connect steam power to machine field")?;
    }
    sim.walk_to(l.cells[i].stand, "Walk to machine cell")?;
    for pole in &l.cells[i].poles {
        if !pole_built(sim, pole.position) {
            check(sim, pole.position)?;
            sim.build(pole, "Wire machine cell")?;
        }
    }
    Ok(())
}

fn build_power(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout, cfg: &GotlapConfig) -> SimResult<()> {
    let n = cfg.labs0 as i64;
    let chest_fuel = 60;
    let iron = 84 + 36 * n + 20;
    let copper = l.power_pole_crafts + 15 * n + 10;
    plates(sim, iron, copper)?;
    let extra_iron = (50 - sim.iron_smelted_total()).max(0);
    let extra_copper = (10 - sim.copper_smelted_total()).max(0);
    plates(sim, iron + extra_iron, copper + extra_copper)?;
    sim.set_tech_done("steam-power", sim.tick);
    sim.set_tech_done("electronics", sim.tick);
    opening::ensure_stone_for(sim, 5)?;
    sim.craft("lab", 1, "Craft first lab to unlock science packs")?;
    let first_lab = sim.pending.iter().find(|(_, item, _)| *item == "lab").unwrap().0;
    for (recipe, count) in [
        ("offshore-pump", 1),
        ("boiler", 1),
        ("steam-engine", 2),
        ("iron-chest", 1),
        ("burner-inserter", 1),
        ("small-electric-pole", l.power_pole_crafts),
        ("lab", n - 1),
    ] {
        sim.craft(recipe, count, "Craft steam power and labs")?;
    }
    sim.set_tech_done(RED, first_lab + 2);
    // The boiler fuel is needed at placement. Collect it while hand-crafting the plant.
    opening::ensure_coal_for(sim, 6 + chest_fuel)?;
    let c = &l.power.chains[0];
    sim.walk_to(l.power.stand, "Walk to steam power")?;
    sim.build(&c.pump, "Place offshore pump")?;
    sim.build(&c.boiler, "Place boiler")?;
    sim.put(c.boiler.position, "coal", 5, "fuel", "Start boiler")?;
    for e in &c.engines {
        sim.build(e, "Place steam engine")?;
    }
    sim.build(&c.chest, "Place boiler fuel chest")?;
    sim.put(c.chest.position, "coal", chest_fuel, "chest", "Stock boiler fuel chest")?;
    sim.build(&c.inserter, "Place boiler feed inserter")?;
    sim.put(c.inserter.position, "coal", 1, "fuel", "Start boiler feed inserter")?;
    sim.factory.as_mut().unwrap().power = Some(PowerState {
        capacity_kw: 1800.,
        load_kw: 0.,
        chest: c.chest.position,
        boiler: c.boiler.position,
        coal_in: 5 + chest_fuel,
        chest_put: chest_fuel,
        committed_kj: 0.,
        drain_horizon: VERIFY_TICKS,
    });
    wire_cell(sim, l, 0)?;
    for m in l.pads(PadKind::Lab).take(cfg.labs0) {
        sim.place_lab(&m.placement, "Place starting lab")?;
    }
    wait_unlock(sim, RED)?;
    sim.craft(RED, 10, "Craft automation research packs")?;
    sim.queue_research(&RESEARCH, "Queue locomotive research")?;
    p.power = true;
    Ok(())
}

pub(super) fn recipe(role: Role) -> &'static str {
    match role {
        Role::Red => RED,
        Role::Green => GREEN,
        Role::Engine => "engine-unit",
        Role::Gear => "iron-gear-wheel",
        Role::Cable => "copper-cable",
        Role::Lab => unreachable!(),
    }
}

fn install_machines(sim: &mut SimState, l: &GotlapLayout, role: Role, count: usize, progress: &mut Progress) -> SimResult<()> {
    let (kind, installed) = if role == Role::Lab {
        (PadKind::Lab, factory(sim).research.as_ref().unwrap().labs.len())
    } else {
        (PadKind::Assembler, factory(sim).crafters.iter().filter(|c| c.electric).count())
    };
    let targets: Vec<_> = l.pads(kind).skip(installed).take(count).collect();
    if targets.len() != count {
        sim_bail!("missing {role:?} placements");
    }
    let mut cells: Vec<_> = targets.iter().map(|m| m.cell).collect();
    cells.dedup();
    let poles = (pole_count(sim, l, &cells) - held_or_pending(sim, "small-electric-pole")).max(0);
    let pole_crafts = (poles + 1) / 2;
    let n = count as i64;
    let (item, iron, copper) = if role == Role::Lab {
        ("lab", 36 * n, 15 * n)
    } else {
        wait_unlock(sim, "assembling-machine-1")?;
        ("assembling-machine-1", 22 * n, (9 * n + 1) / 2)
    };
    plates(sim, iron, copper + pole_crafts)?;
    sim.craft("small-electric-pole", pole_crafts, "Craft machine field poles")?;
    sim.craft(item, n, "Craft machines for field")?;
    let initial_red = if role == Role::Red { 12 * n } else { 0 };
    if initial_red > 0 {
        plates(sim, 2 * initial_red, initial_red)?;
        sim.craft("iron-gear-wheel", initial_red, "Craft starting red science gears")?;
        progress.red_gears_queued += initial_red;
    }
    for cell in cells {
        wire_cell(sim, l, cell)?;
        for m in targets.iter().filter(|m| m.cell == cell) {
            if role == Role::Lab {
                sim.place_lab(&m.placement, "Place lab")?;
            } else {
                let idx = sim.place_crafter(&m.placement, role.name(), true)?;
                if sim.unlock_tick(recipe(role)).is_some_and(|t| t <= sim.tick) {
                    sim.set_crafter_recipe(idx, recipe(role), "Set assembler recipe")?;
                }
            }
        }
    }
    if initial_red > 0 {
        sim.wait_for_item("iron-gear-wheel", initial_red)?;
    }
    Ok(())
}

fn build_next<'a>(sim: &mut SimState<'a>, p: &mut Progress, l: &'a GotlapLayout, cfg: &GotlapConfig) -> SimResult<()> {
    match l.builds[p.next_build] {
        Build::Iron(n) | Build::Copper(n) => {
            let (metal, slots, total) = if matches!(l.builds[p.next_build], Build::Iron(_)) {
                (Metal::Iron, &l.iron_slots, cfg.iron)
            } else {
                (Metal::Copper, &l.copper_slots, cfg.copper)
            };
            let start = sim.smelters(metal).len();
            let another = l.builds[p.next_build + 1..]
                .iter()
                .any(|b| matches!((b, metal), (Build::Iron(_), Metal::Iron) | (Build::Copper(_), Metal::Copper)));
            let count = if another { (n as usize).min(total - start) } else { total - start };
            if count > 0 {
                opening::place_smelters(sim, metal, slots, start, count, 8, false)?;
            }
        }
        Build::Loop => {
            let i = 1 + factory(sim).extra_coal_loops.len();
            let state = opening::build_coal_loop(sim, &l.coal_loops[i])?;
            sim.factory.as_mut().unwrap().extra_coal_loops.push(state);
        }
        Build::SteelRow => {
            let n = l.steel_row.furnaces.len() as i64;
            opening::ensure_stone_for(sim, 5 * n)?;
            sim.craft("stone-furnace", n, "Craft steel smelters")?;
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            for f in &l.steel_row.furnaces {
                sim.place_crafter(f, "steel", false)?;
            }
        }
        item => {
            let (role, n) = match item {
                Build::Labs(n) => (Role::Lab, n),
                Build::Red(n) => (Role::Red, n),
                Build::Green(n) => (Role::Green, n),
                Build::Engine(n) => (Role::Engine, n),
                Build::Gear(n) => (Role::Gear, n),
                Build::Cable(n) => (Role::Cable, n),
                _ => unreachable!(),
            };
            install_machines(sim, l, role, n as usize, p)?;
            if role == Role::Red {
                let reds: Vec<usize> = (0..factory(sim).crafters.len()).filter(|&i| factory(sim).crafters[i].role == role.name()).collect();
                let mut left = reds.len() as i64;
                for i in reds {
                    if sim.inv.get("iron-gear-wheel") > 0 && sim.inv.get("copper-plate") > 0 {
                        let cell = l.pad_at(factory(sim).crafters[i].pos).ok_or_else(|| SimError("red assembler off the field".into()))?.cell;
                        sim.walk_to(l.cells[cell].stand, "Walk to red assemblers")?;
                        feed_assembler(sim, p, i, role, left)?;
                    }
                    left -= 1;
                }
            }
        }
    }
    // An expansion can outlast a whole red-science batch. Deliver it before
    // starting another build so the labs keep advancing the green-science gate.
    let waiting_red: i64 = factory(sim).crafters.iter().filter(|c| c.role == Role::Red.name()).map(|c| c.credit(sim.tick)).sum();
    if p.red_loaded < 155 && waiting_red >= 5 {
        refuel(sim, l, 5400)?;
        service_queue(sim, p, 5400)?;
        service_field(sim, p, l)?;
    }
    // Spare hand-crafting time during expansion can supply circuits for the first
    // green kits. Use pairs so the copper-cable intermediates divide evenly.
    if p.green_loaded < 25 && sim.craft_end - sim.tick < 1200 && sim.unlock_tick("electronic-circuit").is_some_and(|t| t <= sim.tick) {
        let pairs = ((sim.inv.get("copper-plate") - 14) / 3).min(sim.inv.get("iron-plate") / 2).clamp(0, 8);
        if held_or_pending(sim, "electronic-circuit") < 25 && pairs > 0 {
            sim.craft("electronic-circuit", 2 * pairs, "Stock circuits for green science kits")?;
        }
    }
    p.next_build += 1;
    Ok(())
}

fn smelt_steel(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout) -> SimResult<()> {
    let n = l.steel_row.furnaces.len() as i64;
    plates(sim, 45 * n, 0)?;
    opening::ensure_coal_for(sim, 5 * n)?;
    sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
    wait_unlock(sim, "steel-plate")?;
    for i in 0..factory(sim).crafters.len() {
        if !factory(sim).crafters[i].electric {
            sim.fuel_crafter(i, 5, "Fuel steel furnace")?;
            sim.load_crafter(i, 9, "Smelt steel")?;
        }
    }
    p.steel = 1;
    Ok(())
}

fn collect_steel(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout) -> SimResult<i64> {
    let mut gained = 0;
    for i in 0..factory(sim).crafters.len() {
        let c = &factory(sim).crafters[i];
        if !c.electric && c.credit(sim.tick) >= 9 {
            sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
            gained += sim.take_crafter(i, "Take finished steel")?;
        }
    }
    if factory(sim).crafters.iter().filter(|c| !c.electric).map(|c| c.credited).sum::<i64>() >= 51 {
        p.steel = 2;
    }
    Ok(gained)
}

fn finish(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout) -> SimResult<()> {
    let idx = factory(sim)
        .crafters
        .iter()
        .position(|c| c.role == Role::Engine.name())
        .ok_or_else(|| SimError("engine assembler missing".into()))?;
    if sim.inv.get("engine-unit") < 20 {
        let cell = l.pad_at(factory(sim).crafters[idx].pos).ok_or_else(|| SimError("engine assembler off the field".into()))?.cell;
        sim.walk_to(l.cells[cell].stand, "Walk to engine assembler")?;
        sim.wait_crafter(idx, 20 - sim.inv.get("engine-unit"), "Wait for engines")?;
        sim.take_crafter(idx, "Take locomotive engines")?;
    }
    p.engines = 3;
    collect_steel(sim, p, l)?;
    if sim.inv.get("steel-plate") < 31 {
        sim.walk_to(l.steel_row.stand, "Walk to steel smelters")?;
        for i in 0..factory(sim).crafters.len() {
            let c = &factory(sim).crafters[i];
            if c.electric || c.credited >= c.loaded {
                continue;
            }
            sim.wait_crafter(i, c.loaded - c.credited, "Wait for locomotive steel")?;
            sim.take_crafter(i, "Take locomotive steel")?;
            if sim.inv.get("steel-plate") >= 31 {
                break;
            }
        }
    }
    opening::ensure_stone_for(sim, 1)?;
    let circuits = (10 - held_or_pending(sim, "electronic-circuit")).max(0);
    plates(sim, 1 + circuits, (3 * circuits + 1) / 2)?;
    sim.craft("electronic-circuit", circuits, "Complete locomotive circuits")?;
    sim.wait_for_item("electronic-circuit", 10)?;
    sim.walk_to(l.rail.stand, "Walk to locomotive site")?;
    sim.arrive();
    wait_unlock(sim, "rail")?;
    sim.craft("rail", 1, "Craft two straight rails")?;
    sim.craft("locomotive", 1, "Craft locomotive")?;
    for rail in &l.rail.rails {
        sim.build(rail, "Place straight rail")?;
    }
    sim.build(&l.rail.loco, "Place locomotive")?;
    sim.pause("GOTLAP complete");
    p.done = true;
    Ok(())
}

pub(super) fn top_up_goal(sim: &SimState, h: i64) -> i64 {
    let power = factory(sim).power.as_ref().unwrap();
    (((h + 7200) as f64 * power.load_kw / 60. - power.power_margin_kj()) / COAL_KJ_LO).ceil().max(0.) as i64
}

fn refuel(sim: &mut SimState, l: &GotlapLayout, h: i64) -> SimResult<i64> {
    let mut fuel = 0;
    if top_up_goal(sim, h) > 0 {
        let power = factory(sim).power.as_ref().unwrap();
        fuel = (sim.inv.get("coal") - 60).clamp(0, 200).min(1500 - power.chest_put);
        if fuel > 0 {
            sim.walk_to(l.power.stand, "Walk to boiler fuel chest")?;
            sim.refuel_power(fuel, "Refuel steam power")?;
        }
    }
    Ok(fuel)
}

fn harvest(sim: &mut SimState, l: &GotlapLayout, h: i64) -> SimResult<i64> {
    let reserve = 60 + top_up_goal(sim, h);
    let mut gained = 0;
    // Keep enough iron for the steel row during the build-out. Later service
    // runs can skip remote smelters once they hold a batch of science plates.
    let iron_limit = if factory(sim).crafters.iter().any(|c| c.role == Role::Engine.name()) { 180 } else { 300 };
    for &stop in &l.tour {
        match stop {
            TourStop::Iron(i) | TourStop::Copper(i) => {
                let (metal, limit) = if matches!(stop, TourStop::Iron(_)) { (Metal::Iron, iron_limit) } else { (Metal::Copper, 80) };
                if i < sim.smelters(metal).len() && sim.inv.get(metal.plate()) < limit {
                    let (n, fuel) = sim.harvest_smelter(metal, i, 8, None, reserve)?;
                    gained += n + i64::from(fuel);
                }
            }
            TourStop::Loop(i) if sim.inv.get("coal") < 400 => {
                gained += sim.harvest_loop_at(i)?;
            }
            TourStop::Stone(i) if i < sim.stone_drills.len() && sim.inv.get("stone") < 40 => {
                gained += sim.harvest_stone_at(i, 4)?;
            }
            _ => (),
        }
    }
    Ok(gained)
}

fn total_loaded(sim: &SimState, role: Role) -> i64 {
    factory(sim).crafters.iter().filter(|c| c.role == role.name()).map(|c| c.loaded).sum()
}

fn service_queue(sim: &mut SimState, p: &mut Progress, h: i64) -> SimResult<()> {
    let labs = factory(sim).research.as_ref().unwrap().labs.len() as i64;
    let red_needed = (530 + labs - p.red_hand - 10 - total_loaded(sim, Role::Red)).max(0);
    let red_room: i64 = factory(sim).crafters.iter().filter(|c| c.role == Role::Red.name()).map(|c| service_room(c, sim.tick)).sum();
    // Reserve enough copper to run the red field while the next batch of green kits is hand-crafted.
    let reserve = red_needed.min(red_room).min(30);
    let green_present = factory(sim).crafters.iter().any(|c| c.role == Role::Green.name());
    // Inserters and belts both draw from existing gears before hand-crafting their own.
    // Finish the current gear batch before scheduling kits, so a few ticks of travel
    // drift cannot change which gears are left for the red assemblers.
    let can_make_kits = green_present && sim.unlock_tick(GREEN).is_some_and(|t| t <= sim.tick + h);
    let gear_end = sim.pending.iter().filter(|(_, item, _)| *item == "iron-gear-wheel").map(|entry| entry.0).max();
    if can_make_kits
        && let Some(ready) = gear_end
        && ready - sim.tick < 450
    {
        sim.wait_until(ready, "Wait for queued green kit ingredients");
    }
    if can_make_kits && gear_end.is_none_or(|ready| ready <= sim.tick) {
        let needed = (375 + labs + 1 - p.kits_queued).max(0);
        let time = (h - (sim.craft_end - sim.tick).max(0)).max(0);
        // A short belt batch supplies both ingredients on the next service.
        let m = ((needed + 1) / 2)
            .min(12)
            .min(time / if red_needed > 0 { 403 } else { 341 })
            .min((sim.inv.get("iron-plate") - 1) / 11)
            .min((sim.inv.get("copper-plate") - reserve) / 3);
        if m > 0 {
            sim.craft("inserter", 2 * m, "Craft inserters for green science")?;
            sim.craft("transport-belt", m, "Craft belts for green science")?;
            p.kits_queued += 2 * m;
        }
    }
    if sim.craft_end - sim.tick <= h
        && p.engines == 0
        && sim.unlock_tick("engine-unit").is_some_and(|t| t <= sim.tick + h)
        && sim.inv.get("iron-plate") >= 81
    {
        sim.craft("pipe", 40, "Craft engine pipes")?;
        sim.craft("iron-gear-wheel", 20, "Craft engine gears")?;
        p.engines = 1;
    }
    if p.engines == 1 && held_or_pending(sim, "iron-gear-wheel") < 20 && sim.inv.get("iron-plate") >= 41 {
        // Hand crafting a kit or a building can use gears from the engine batch.
        sim.craft("iron-gear-wheel", 20 - held_or_pending(sim, "iron-gear-wheel"), "Replace engine gears")?;
    }
    if !p.loco_kit
        && factory(sim).research.as_ref().unwrap().predict_done("railway").is_some()
        && sim.inv.get("iron-plate") >= 11
        && sim.inv.get("copper-plate") >= 15
    {
        sim.craft("electronic-circuit", 10, "Craft locomotive circuits")?;
        p.loco_kit = true;
    }
    let gear_reserve = if p.engines == 1 { 20 } else { 0 };
    let held = (held_or_pending(sim, "iron-gear-wheel") - gear_reserve).max(0);
    let budget = (h - (sim.craft_end - sim.tick).max(0)).max(0);
    let g = (red_needed.min(red_room + 15) - held).min((sim.inv.get("iron-plate") - 1) / 2).min(budget / 31);
    if g > 0 && (red_room > 0 || total_loaded(sim, Role::Red) > 0) {
        sim.craft("iron-gear-wheel", g, "Craft red science gears")?;
        p.red_gears_queued += g;
    }
    Ok(())
}

// Bound unfinished science work by a short service horizon. Take-all may collect
// early output from the entire previous load, delaying the next guaranteed take.
pub(super) fn service_room(c: &crate::sim::Crafter, now: i64) -> i64 {
    let room = c.max_load(now);
    if matches!(c.role, "red" | "green") && c.craft_ticks > 0 {
        room.min((5400 / c.craft_ticks + 1 - (c.loaded - c.done(now))).max(0))
    } else {
        room
    }
}

fn assembler_load(sim: &SimState, p: &Progress, i: usize, role: Role, remaining: i64) -> i64 {
    let c = &factory(sim).crafters[i];
    if c.recipe.is_none() {
        return 0;
    }
    let inv = |name| sim.inv.get(name);
    let distribute = |n: i64| (n.max(0) + remaining - 1) / remaining;
    let amount = match role {
        Role::Red => distribute(inv("copper-plate").min(inv("iron-gear-wheel") - if p.engines == 1 { 20 } else { 0 })),
        Role::Green => distribute(inv("inserter").min(inv("transport-belt"))),
        Role::Engine if p.engines == 1 && inv("steel-plate") >= 20 && inv("iron-gear-wheel") >= 20 && inv("pipe") >= 40 => 20,
        Role::Gear => distribute((inv("iron-plate") - 60) / 2),
        Role::Cable => distribute(inv("copper-plate") - 30),
        _ => 0,
    };
    let affordable = (sim.power_margin_kj() * 60. / (77.5 * c.craft_ticks as f64)).floor() as i64;
    let amount = amount.min(service_room(c, sim.tick)).min(affordable);
    if role == Role::Engine && amount < 20 { 0 } else { amount.max(0) }
}

fn feed_assembler(sim: &mut SimState, p: &mut Progress, i: usize, role: Role, remaining: i64) -> SimResult<i64> {
    let amount = assembler_load(sim, p, i, role, remaining);
    if amount == 0 {
        return Ok(0);
    }
    sim.load_crafter(i, amount, "Load assembler ingredients")?;
    if role == Role::Engine {
        p.engines = 2;
    }
    Ok(amount)
}

fn service_field(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout) -> SimResult<i64> {
    let mut work = 0;
    let counts = |role| factory(sim).crafters.iter().filter(|c| c.role == role).count() as i64;
    let mut remaining = [
        counts(Role::Red.name()),
        counts(Role::Green.name()),
        counts(Role::Engine.name()),
        counts(Role::Gear.name()),
        counts(Role::Cable.name()),
    ];
    for (cell_idx, cell) in l.cells.iter().enumerate().rev() {
        for m in l.pads(PadKind::Assembler).filter(|m| m.cell == cell_idx) {
            let Some(i) = factory(sim).crafters.iter().position(|c| c.pos == m.placement.position) else {
                continue;
            };
            let Some(role) = Role::of_crafter(factory(sim).crafters[i].role) else { continue };
            sim.walk_to(cell.stand, "Service machine cell")?;
            sim.sync_crafts();
            let c = &factory(sim).crafters[i];
            // Wait for the entire final load; after take-all only a later load can certify another take.
            let full = c.loaded * c.product.1 - c.credited;
            let j = match role {
                Role::Red => 0,
                Role::Green => 1,
                Role::Engine => 2,
                Role::Gear => 3,
                Role::Cable => 4,
                Role::Lab => unreachable!(),
            };
            if c.credit(sim.tick) >= full || (role != Role::Engine && assembler_load(sim, p, i, role, remaining[j]) > 0) {
                work += sim.take_crafter(i, "Take assembler output")?;
            }
            if factory(sim).crafters[i].recipe.is_none() && sim.unlock_tick(recipe(role)).is_some_and(|t| t <= sim.tick) {
                sim.set_crafter_recipe(i, recipe(role), "Set unlocked assembler recipe")?;
                work += 1;
            }
            work += feed_assembler(sim, p, i, role, remaining[j])?;
            remaining[j] -= 1;
        }
        if l.pads(PadKind::Lab).any(|m| m.cell == cell_idx) {
            for m in l.pads(PadKind::Lab).filter(|m| m.cell == cell_idx) {
                let model = factory(sim).research.as_ref().unwrap();
                let Some(i) = model.labs.iter().position(|&pos| pos == m.placement.position) else {
                    continue;
                };
                sim.walk_to(cell.stand, "Service research labs")?;
                sim.sync_crafts();
                let model = factory(sim).research.as_ref().unwrap();
                // Funding the nominal red-only bill opens the mixed-pack service policy.
                // Tech boundaries round fractional unit work, so the last red-only tech
                // can still need a fraction of one more pack.
                let mixed = model.head >= 4 || model.delivered[0] >= 155;
                let n = model.labs.len() as i64;
                let mut loads = [0; 2];
                for (k, item) in [RED, GREEN].into_iter().enumerate() {
                    if !mixed && k == 1 {
                        continue;
                    }
                    let held = if !mixed { sim.inv.get(item).min((155 - model.delivered[0]).max(0)) } else { sim.inv.get(item) };
                    let stock = model.stock.iter().map(|s| (s[k] + LAB_DUR - 1) / LAB_DUR).sum::<i64>();
                    let target = ((held + stock + n - 1) / n).min(LAB_PACK_LIMIT);
                    loads[k] = (target - (model.stock[i][k] + LAB_DUR - 1) / LAB_DUR).clamp(0, held);
                }
                if loads != [0, 0] {
                    sim.load_lab(i, loads[0], loads[1], "Load research packs")?;
                    work += loads[0] + loads[1];
                }
            }
        }
    }
    work += collect_steel(sim, p, l)?;
    Ok(work)
}

fn pace(sim: &mut SimState, h: i64) {
    let f = factory(sim);
    let r = f.research.as_ref().unwrap();
    let Some(tech) = r.techs.get(r.head) else {
        return;
    };
    let stock = r.stock.iter().map(|s| if tech.green { s[0].min(s[1]) } else { s[0] }).filter(|&s| s > 0).min().unwrap_or(0);
    if sim.craft_end - sim.tick <= h / 2 || f.crafters.iter().any(|c| c.credit(sim.tick) >= 10) || stock < 20 * LAB_DUR {
        return;
    }
    let mut until = (sim.craft_end - h / 2).min(sim.tick + stock / tech.rate);
    for c in &f.crafters {
        if let Some(&(start, n)) = c.runs.last() {
            let halfway = start + c.craft_ticks * ((n + 1) / 2) + TAKE_MARGIN;
            if halfway > sim.tick {
                until = until.min(halfway);
            }
        }
    }
    let power = f.power.as_ref().unwrap();
    let power_ticks = (power.power_margin_kj() * 60. / power.load_kw) as i64;
    sim.wait_until(until.min(sim.tick + (power_ticks - h).max(0)), "Wait for service");
}

fn cycle(sim: &mut SimState, p: &mut Progress, l: &GotlapLayout, h: i64) -> SimResult<()> {
    let start = sim.tick;
    pace(sim, h);
    let waited = sim.tick - start;
    let old_end = sim.craft_end;
    if sim.craft_end - sim.tick < 2400 && sim.inv.get("iron-plate") > 20 {
        service_queue(sim, p, h)?;
    }
    let harvested = harvest(sim, l, h)?;
    let prepaid = refuel(sim, l, h)?;
    service_queue(sim, p, h)?;
    let work = service_field(sim, p, l)?;
    let fuel = refuel(sim, l, h)?;
    if harvested + work + fuel + prepaid == 0 && old_end == sim.craft_end && waited <= 60 {
        // With every ingredient already in flight the next useful service can be a completion event.
        let next = sim
            .pending
            .iter()
            .map(|x| x.0)
            .chain(factory(sim).crafters.iter().filter(|c| c.run_end > sim.tick).map(|c| c.run_end + TAKE_MARGIN))
            .filter(|&t| t > sim.tick + 60)
            .min();
        if let Some(t) = next {
            sim.wait_until(t.min(sim.tick + h / 2), "Wait for service");
        } else {
            sim_bail!("idle cycle");
        }
    }
    Ok(())
}

pub(super) fn execute<'a>(sim: &mut SimState<'a>, p: &mut Progress, task: Task, l: &'a GotlapLayout, cfg: &GotlapConfig) -> SimResult<()> {
    match task {
        Task::Open(_) | Task::Micro(_) | Task::PostMicro(_) => unreachable!(),
        Task::BuildPower => build_power(sim, p, l, cfg),
        Task::LoadAutomation => {
            sim.wait_for_item(RED, 10)?;
            sim.walk_to(l.cells[0].stand, "Walk to automation labs")?;
            sim.load_lab(0, 5, 0, "Fund automation")?;
            sim.load_lab(1, 5, 0, "Fund automation")?;
            p.automation_loaded = true;
            Ok(())
        }
        Task::HandRed { batch } => {
            plates(sim, 2 * batch, batch)?;
            sim.craft(RED, batch, "Hand craft red research packs")?;
            p.red_hand += batch;
            Ok(())
        }
        Task::BuildNext => build_next(sim, p, l, cfg),
        Task::Cycle { h } => cycle(sim, p, l, h.ticks()),
        Task::SmeltSteel => smelt_steel(sim, p, l),
        Task::Finish => finish(sim, p, l),
    }
}
