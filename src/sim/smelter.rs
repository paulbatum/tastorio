//! Drill-fed furnace model: fuel bounds, burners, and conservative plate production.

use super::*;

// ---------------------------------------------------------------------------------------------------------------
// Machines
// ---------------------------------------------------------------------------------------------------------------

/// Cumulative fuel inserts minus the minimum burn implied by observed production.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuelBounds {
    pub put: i64,
    pub per_unit_milli: i64,
}

impl FuelBounds {
    pub fn content_hi(&self, produced_lo: i64) -> i64 {
        (self.put - produced_lo * self.per_unit_milli / 1000).max(0)
    }

    pub(super) fn room(&self, produced_lo: i64) -> i64 {
        (45 - self.content_hi(produced_lo)).max(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuelBounds2 {
    pub drill: FuelBounds,
    pub furnace: FuelBounds,
}

impl FuelBounds2 {
    pub fn new(put: i64) -> Self {
        Self { drill: FuelBounds { put, per_unit_milli: 150 }, furnace: FuelBounds { put, per_unit_milli: 72 } }
    }

    pub(super) fn top_up(&self, sm: &Smelter, requested: i64) -> (i64, i64) {
        let drill = requested.min(self.drill.room(sm.drill_produced));
        let furnace = ((3 * requested + 4) / 5).min(self.furnace.room(sm.produced_total));
        (drill, furnace)
    }
}

/// Which burner of a smelter slot a fuel operation targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Burner {
    Drill,
    Furnace,
}

/// What has gone into a burner's single fuel slot. Unburnt wood and coal cannot share the slot (a later `put` would
/// short-insert), so wood goes in 1 item at a time and coal waits until that wood has moved into the burner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BurnerSlot {
    pub last_item: Option<&'static str>,
    /// Before this tick unburnt wood may still sit in the slot.
    pub wood_slot_until: i64,
    /// Upper bound on when the wood put in last stops burning.
    pub wood_burn_hi: i64,
}

/// A stone furnace, optionally fed by a burner drill, optionally topped up with hand-mined ore.
///
/// Smelters placed by [`Smelter::new`] (the paired drill + furnace opening) keep one fuel clock: the furnace gets at
/// least as much fuel as the drill and burns slower, so `furnace_fuel_until` mirrors `drill_fuel_until`. Smelters
/// placed by [`Smelter::furnace_only`] track the furnace's own clock and may gain a drill later
/// ([`Smelter::attach_drill`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Smelter {
    pub slot: DrillFurnaceSlot,
    /// "iron-plate" or "copper-plate".
    pub item: &'static str,
    pub last_tick: i64,
    /// The limiting fuel clock: the furnace's for an undrilled smelter, else the earlier of drill and furnace.
    /// Derived from the two clocks below; do not write.
    pub fuel_until: i64,
    pub stored: i64,
    /// Ticks of progress toward the next plate.
    pub acc: i64,
    /// Hand-fed ore not yet smelted.
    pub extra_ore: i64,
    pub produced_total: i64,
    pub has_drill: bool,
    pub drill_fuel_until: i64,
    pub furnace_fuel_until: i64,
    /// Whether the furnace's fuel clock is tracked independently of the drill's.
    pub furnace_tracked: bool,
    /// Drill-fed plates count from this tick (first-ore latency after attaching a drill).
    pub drill_start: i64,
    /// Conservative upper bound on the ore in the furnace's input slot (<= [`INPUT_CAP`]).
    pub buffered_ore: i64,
    pub drill_burner: BurnerSlot,
    pub furnace_burner: BurnerSlot,
    /// Plates made without hand-fed ore establish a lower bound on drill work.
    pub(super) drill_produced: i64,
    /// Enables backfilling the fuel bounds even when no plan steps were recorded.
    pub(super) drill_fuel_put: i64,
    pub(super) furnace_fuel_put: i64,
    pub(super) hand_ore_put: i64,
    pub(super) drill_attach: i64,
    /// Energy put into the drill, bounding the ore it can have mined.
    pub(super) drill_energy_kj: i64,
    /// Hand-fed ore not yet smelted even if the furnace had smelted it as fast as possible since it went in (always
    /// fuelled, no drill ore ahead of it), counted down from `hand_hi_since`. A lower bound on the real hand-fed ore
    /// left, which may be well below `extra_ore` when the fuel clock is conservative.
    pub(super) hand_hi_left: i64,
    pub(super) hand_hi_since: i64,
    /// Earliest tick the real drill can have burnt all its fuel (it burns at most its full power).
    pub(super) drill_dry_lo: i64,
}

/// Ore the furnace input holds (one stack); hand-fed `put`s must stay within it.
pub const INPUT_CAP: i64 = 50;
/// Fuel items a burner may be modelled to hold (stack 50, with margin).
pub const FUEL_SLOT_LIMIT: i64 = 45;
/// Conservative furnace-only burn ticks per fuel item (real 90 kW: coal 2667t, wood 1333t).
pub const FUEL_TICKS_FURNACE_COAL: i64 = 2530;
pub const FUEL_TICKS_FURNACE_WOOD: i64 = 1265;
/// A burner whose fuel clock is within this many ticks of running out is "low" (servicing and events).
pub const LOW_FUEL_TICKS: i64 = 2500;
/// Ticks from attaching a fuelled drill until drill-fed plates start counting (first ore + smelt).
pub const DRILL_FIRST_PLATE_TICKS: i64 = 192 + SAFETY;
pub(super) const DRILL_ORE_TICKS_REAL: i64 = 240;
/// Real ticks per plate of a stone furnace smelting from a stocked input.
pub(super) const SMELT_TICKS_REAL: i64 = 192;
pub(super) const DRILL_ORE_KJ: i64 = 600;
pub(super) const DRILL_POWER_KW: i64 = 150;
pub(super) const UNKNOWN_ENERGY_KJ: i64 = i64::MAX / 4;

/// Burn ticks per item of `fuel` in a furnace working alone.
pub fn furnace_fuel_ticks(fuel: &str) -> i64 {
    if fuel == "wood" { FUEL_TICKS_FURNACE_WOOD } else { FUEL_TICKS_FURNACE_COAL }
}

pub(super) fn fuel_kj(fuel: &str) -> i64 {
    if fuel == "wood" { 2000 } else { 4000 }
}

pub(super) fn fuel_name(item: &str) -> Option<&'static str> {
    match item {
        "coal" => Some("coal"),
        "wood" => Some("wood"),
        _ => None,
    }
}

impl Smelter {
    /// A drill + furnace pair sharing one fuel clock.
    pub fn new(slot: DrillFurnaceSlot, item: &'static str, last_tick: i64, fuel_until: i64) -> Self {
        let mut sm = Self {
            slot,
            item,
            last_tick,
            fuel_until,
            stored: 0,
            acc: 0,
            extra_ore: 0,
            produced_total: 0,
            has_drill: true,
            drill_fuel_until: fuel_until,
            furnace_fuel_until: fuel_until,
            furnace_tracked: false,
            drill_start: i64::MIN,
            buffered_ore: 0,
            drill_burner: BurnerSlot::default(),
            furnace_burner: BurnerSlot::default(),
            drill_produced: 0,
            drill_fuel_put: 0,
            furnace_fuel_put: 0,
            hand_ore_put: 0,
            drill_attach: last_tick,
            drill_energy_kj: UNKNOWN_ENERGY_KJ,
            hand_hi_left: 0,
            hand_hi_since: last_tick,
            // Fuel clocks count FUEL_TICKS_COAL per coal (FUEL_TICKS_WOOD per wood); the drill burns at most 1600 (800).
            drill_dry_lo: last_tick + (fuel_until - last_tick).max(0) * 1600 / FUEL_TICKS_COAL,
        };
        sm.refresh_buffer();
        sm
    }

    /// An undrilled furnace placed at `now` with `fuel_amount` `fuel_item`.
    pub fn furnace_only(slot: DrillFurnaceSlot, item: &'static str, now: i64, fuel_amount: i64, fuel_item: &str) -> Self {
        let mut sm = Self::new(slot, item, now, now);
        sm.has_drill = false;
        sm.furnace_tracked = true;
        sm.drill_start = i64::MAX;
        sm.drill_energy_kj = 0;
        sm.drill_fuel_until = now;
        sm.drill_dry_lo = now;
        sm.furnace_fuel_until = now;
        if fuel_amount > 0 {
            sm.refuel_furnace(now, fuel_amount, fuel_item);
        }
        sm.sync_clock();
        sm.refresh_buffer();
        sm
    }

    pub(super) fn sync_clock(&mut self) {
        self.fuel_until =
            if self.has_drill { self.drill_fuel_until.min(self.furnace_fuel_until) } else { self.furnace_fuel_until };
    }

    pub(super) fn refresh_buffer(&mut self) {
        let mined_hi = if self.has_drill {
            let elapsed = (self.last_tick - self.drill_attach).max(0);
            (elapsed / DRILL_ORE_TICKS_REAL + 1).min(self.drill_energy_kj / DRILL_ORE_KJ)
        } else {
            0
        };
        self.buffered_ore = (self.hand_ore_put + mined_hi - self.produced_total).clamp(0, INPUT_CAP).max(self.extra_ore);
    }

    pub fn advance(&mut self, now: i64) {
        if now <= self.last_tick {
            return;
        }
        let furnace_end = now.min(self.furnace_fuel_until);
        let drill_end = if self.has_drill { furnace_end.min(self.drill_fuel_until) } else { i64::MIN };
        let mut t = self.last_tick;
        while t < furnace_end && self.stored < OUTPUT_CAP {
            let made;
            if self.extra_ore > 0 {
                let need = (SMELT_TICKS_ORE - self.acc).max(0);
                if furnace_end - t < need {
                    self.acc += furnace_end - t;
                    break;
                }
                t += need;
                self.acc = 0;
                self.extra_ore -= 1;
                made = 1;
            } else {
                let start = t.max(self.drill_start);
                if start >= drill_end {
                    break;
                }
                let total = self.acc + drill_end - start;
                self.acc = total.rem_euclid(SMELT_TICKS_DRILL);
                t = drill_end;
                made = total.div_euclid(SMELT_TICKS_DRILL).min(OUTPUT_CAP - self.stored);
                self.drill_produced += made;
            }
            self.stored += made;
            self.produced_total += made;
        }
        if self.stored >= OUTPUT_CAP {
            self.stored = OUTPUT_CAP;
            self.acc = 0;
        }
        self.last_tick = now;
        self.refresh_buffer();
    }

    pub fn available(&mut self, now: i64) -> i64 {
        self.advance(now);
        self.stored
    }

    pub fn take_plates(&mut self, now: i64, count: i64) {
        self.advance(now);
        self.stored = (self.stored - count).max(0);
    }

    pub fn next_plate_tick(&self) -> i64 {
        let rate = if self.extra_ore > 0 { SMELT_TICKS_ORE } else { SMELT_TICKS_DRILL };
        self.last_tick + (rate - self.acc).max(1) + SAFETY
    }

    /// Add drill fuel (the legacy single-clock refuel).
    pub fn refuel(&mut self, now: i64, amount: i64, fuel_item: &str) {
        self.refuel_drill(now, amount, fuel_item);
    }

    /// Before refuelling at `now`: a drill that may have run dry (by `now + margin`) restarts like a new one, since
    /// the furnace has drained the ore it delivered and the next drill-fed plate needs a fresh mining cycle and smelt.
    pub fn restart_drill_if_dry(&mut self, now: i64, margin: i64) {
        self.advance(now);
        if self.has_drill && now + margin > self.drill_dry_lo && self.drill_start < now + DRILL_FIRST_PLATE_TICKS {
            self.drill_start = now + DRILL_FIRST_PLATE_TICKS;
            if self.extra_ore == 0 {
                self.acc = 0;
            }
        }
    }

    pub fn refuel_drill(&mut self, now: i64, amount: i64, fuel_item: &str) {
        self.advance(now);
        self.drill_fuel_until = self.drill_fuel_until.max(now) + amount * fuel_ticks(fuel_item);
        self.drill_dry_lo = self.drill_dry_lo.max(now) + amount * fuel_kj(fuel_item) * 60 / DRILL_POWER_KW;
        if !self.furnace_tracked {
            self.furnace_fuel_until = self.drill_fuel_until;
        }
        self.drill_fuel_put += amount;
        self.drill_energy_kj = self.drill_energy_kj.saturating_add(amount * fuel_kj(fuel_item));
        self.record_fuel(Burner::Drill, now, fuel_item, amount);
        self.sync_clock();
        self.refresh_buffer();
    }

    /// Add furnace fuel, tracking the furnace clock independently from here on.
    pub fn refuel_furnace(&mut self, now: i64, amount: i64, fuel_item: &str) {
        self.advance(now);
        self.furnace_tracked = true;
        self.furnace_fuel_until = self.furnace_fuel_until.max(now) + amount * furnace_fuel_ticks(fuel_item);
        self.furnace_fuel_put += amount;
        self.record_fuel(Burner::Furnace, now, fuel_item, amount);
        self.sync_clock();
    }

    /// Attach a burner drill at `now` with `amount` `fuel_item`.
    pub fn attach_drill(&mut self, now: i64, amount: i64, fuel_item: &str) {
        self.advance(now);
        self.has_drill = true;
        self.drill_attach = now;
        self.drill_start = now + DRILL_FIRST_PLATE_TICKS;
        self.drill_fuel_until = now;
        self.drill_dry_lo = now;
        self.drill_energy_kj = 0;
        if amount > 0 {
            self.refuel_drill(now, amount, fuel_item);
        }
        self.sync_clock();
        self.refresh_buffer();
    }

    pub fn put_ore(&mut self, now: i64, count: i64) {
        self.advance(now);
        self.settle_hand_hi(now);
        if self.hand_hi_left == 0 {
            // The runner may put the ore a little earlier than the sim's tick.
            self.hand_hi_since = now - SAFETY;
        }
        self.hand_hi_left += count;
        if self.extra_ore == 0 {
            // `acc` was drill-limited progress, but the real furnace may still be waiting for the drill's ore. Its next
            // plate is surely done by the earlier of a full smelt of this ore and the drill-limited plate.
            self.acc = (self.acc - (SMELT_TICKS_DRILL - SMELT_TICKS_ORE)).max(0);
        }
        self.extra_ore += count;
        self.hand_ore_put += count;
        self.refresh_buffer();
    }

    pub(super) fn settle_hand_hi(&mut self, now: i64) {
        let done = ((now - self.hand_hi_since) / SMELT_TICKS_REAL).clamp(0, self.hand_hi_left);
        self.hand_hi_left -= done;
        self.hand_hi_since += done * SMELT_TICKS_REAL;
    }

    /// The runner took every plate at `now` (a `take` with no amount). Keep only hand-fed ore that is surely still
    /// unsmelted: the real furnace may already have turned the rest into the plates just taken.
    pub fn drain(&mut self, now: i64) {
        self.advance(now);
        self.stored = 0;
        self.settle_hand_hi(now);
        self.extra_ore = self.extra_ore.min(self.hand_hi_left);
        self.refresh_buffer();
    }

    pub fn burner(&self, burner: Burner) -> &BurnerSlot {
        match burner {
            Burner::Drill => &self.drill_burner,
            Burner::Furnace => &self.furnace_burner,
        }
    }

    /// Upper bound on the fuel items `burner` still holds, from the minimum burn its production implies.
    pub fn fuel_content_hi(&self, burner: Burner) -> i64 {
        match burner {
            Burner::Drill => FuelBounds { put: self.drill_fuel_put, per_unit_milli: 150 }.content_hi(self.drill_produced),
            Burner::Furnace => FuelBounds { put: self.furnace_fuel_put, per_unit_milli: 72 }.content_hi(self.produced_total),
        }
    }

    /// Fuel items that can surely be put into `burner` without overflowing its slot.
    pub fn fuel_room(&self, burner: Burner) -> i64 {
        (FUEL_SLOT_LIMIT - self.fuel_content_hi(burner)).max(0)
    }

    /// First tick at or after `now` the burner surely pulls fuel from its slot, or `i64::MAX` if it has no work.
    pub(super) fn work_start(&self, burner: Burner, now: i64) -> i64 {
        match burner {
            Burner::Drill if self.has_drill => now,
            Burner::Drill => i64::MAX,
            Burner::Furnace if self.extra_ore > 0 => now,
            Burner::Furnace if self.has_drill && self.drill_fuel_until > now => {
                now.max(self.drill_attach + DRILL_ORE_TICKS_REAL + 30)
            }
            Burner::Furnace => i64::MAX,
        }
    }

    pub(super) fn record_fuel(&mut self, burner: Burner, now: i64, fuel_item: &str, amount: i64) {
        let Some(item) = fuel_name(fuel_item) else { return };
        if amount <= 0 {
            return;
        }
        let start = self.work_start(burner, now);
        let real = match burner {
            Burner::Drill => 800,
            Burner::Furnace => 1334,
        };
        let slot = match burner {
            Burner::Drill => &mut self.drill_burner,
            Burner::Furnace => &mut self.furnace_burner,
        };
        if item == "wood" {
            let mut entry = start.max(now + 1);
            if slot.last_item == Some("wood") {
                entry = entry.max(slot.wood_burn_hi);
            }
            slot.wood_slot_until = entry;
            slot.wood_burn_hi = entry.saturating_add(real * amount + 30);
        }
        slot.last_item = Some(item);
    }

    /// Whether `amount` `item` can go into `burner` at `now` without overflowing the slot or mixing wood and coal.
    pub fn check_fuel_put(&self, burner: Burner, now: i64, item: &str, amount: i64) -> SimResult<()> {
        let Some(item) = fuel_name(item) else { sim_bail!("{item} is not smelter fuel") };
        if burner == Burner::Drill && !self.has_drill {
            sim_bail!("no drill to fuel at {:?}", self.slot.drill);
        }
        let room = self.fuel_room(burner);
        if amount > room {
            sim_bail!("{amount} {item} would overflow the {burner:?} fuel slot (room {room})");
        }
        let slot = self.burner(burner);
        if now < slot.wood_slot_until {
            sim_bail!("unburnt wood may still sit in the {burner:?} fuel slot until tick {}", slot.wood_slot_until);
        }
        if item == "wood" {
            if amount != 1 {
                sim_bail!("wood goes into a burner 1 item at a time (asked for {amount})");
            }
            if slot.last_item == Some("coal") {
                sim_bail!("wood after coal would share the {burner:?} fuel slot");
            }
            if self.work_start(burner, now) == i64::MAX {
                sim_bail!("the {burner:?} has no work to burn wood immediately");
            }
        }
        Ok(())
    }

    /// First tick in (`from`, `until`] at which `pred` holds for a forecast copy (`pred` monotone in time).
    pub(super) fn first_tick(&self, from: i64, until: i64, pred: impl Fn(&Smelter) -> bool) -> Option<i64> {
        let holds = |t: i64| {
            let mut c = self.clone();
            c.advance(t);
            pred(&c)
        };
        if until <= from || !holds(until) {
            return None;
        }
        let (mut lo, mut hi) = (from, until);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if holds(mid) { hi = mid } else { lo = mid }
        }
        Some(hi)
    }

    pub(super) fn production_horizon(&self, now: i64) -> i64 {
        self.furnace_fuel_until.min(now + 200_000)
    }

    /// Tick the next plate is counted after `now`, if fuel and ore allow one.
    pub fn next_plate_event(&self, now: i64) -> Option<i64> {
        let mut base = self.clone();
        base.advance(now);
        if base.stored >= OUTPUT_CAP {
            return None;
        }
        let made = base.produced_total;
        base.first_tick(now, base.production_horizon(now), |c| c.produced_total > made)
    }

    /// Tick the output reaches [`OUTPUT_CAP`] after `now` if nothing is taken.
    pub fn output_cap_event(&self, now: i64) -> Option<i64> {
        let mut base = self.clone();
        base.advance(now);
        if base.stored >= OUTPUT_CAP {
            return None;
        }
        base.first_tick(now, base.production_horizon(now), |c| c.stored >= OUTPUT_CAP)
    }
}
