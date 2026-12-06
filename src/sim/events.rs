//! Event clock: events a [`SimState`] can wait for and when they next occur.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimEventKind {
    PlateReady { metal: Metal, idx: usize },
    /// Output reaches [`OUTPUT_CAP`]: production stops until plates are taken.
    OutputCap { metal: Metal, idx: usize },
    /// Last tick to refuel before the burner is within [`LOW_FUEL_TICKS`] of running out.
    FuelLow { metal: Metal, idx: usize, burner: Burner },
    FuelOut { metal: Metal, idx: usize, burner: Burner },
    /// The coal loop holds a harvestable batch.
    CoalReady { loop_idx: usize },
    /// A coal loop drill reaches the 46-coal cap (production is lost after this under saturation).
    CoalSaturated { loop_idx: usize, drill: usize },
    CraftDone,
    BoilerLow,
    BoilerEmpty,
}

impl SimEventKind {
    /// Whether waiting past this event can lose production.
    pub fn is_loss(self) -> bool {
        !matches!(self, SimEventKind::PlateReady { .. } | SimEventKind::CoalReady { .. } | SimEventKind::CraftDone)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimEvent {
    pub tick: i64,
    pub kind: SimEventKind,
}

impl<'a> SimState<'a> {
    /// Future smelter events: next plate, output cap, and low-fuel / out-of-fuel deadlines per burner.
    pub fn next_smelter_events(&self) -> Vec<SimEvent> {
        self.smelter_events(true)
    }

    pub(super) fn smelter_events(&self, plates: bool) -> Vec<SimEvent> {
        let tick = self.tick;
        let mut events = Vec::new();
        for metal in [Metal::Iron, Metal::Copper] {
            for (idx, sm) in self.smelters(metal).iter().enumerate() {
                let mut push = |at: Option<i64>, kind| {
                    if let Some(at) = at.filter(|&t| t > tick) {
                        events.push(SimEvent { tick: at, kind });
                    }
                };
                if plates {
                    push(sm.next_plate_event(tick), SimEventKind::PlateReady { metal, idx });
                }
                push(sm.output_cap_event(tick), SimEventKind::OutputCap { metal, idx });
                let mut clocks = Vec::new();
                if sm.has_drill {
                    clocks.push((Burner::Drill, sm.drill_fuel_until));
                }
                if sm.furnace_tracked {
                    clocks.push((Burner::Furnace, sm.furnace_fuel_until));
                }
                for (burner, until) in clocks {
                    push(Some(until - LOW_FUEL_TICKS), SimEventKind::FuelLow { metal, idx, burner });
                    push(Some(until), SimEventKind::FuelOut { metal, idx, burner });
                }
            }
        }
        events
    }

    /// Saturating-model (stock, tick) of coal loop drill `i`, as `harvest_loop_at` would initialise it.
    pub(super) fn loop_sat_base(&self, l: usize, i: usize) -> (i64, i64) {
        if let Some(stock) = self.factory.as_ref().and_then(|f| f.loop_sat.get(l)).filter(|v| !v.is_empty()) {
            return stock[i];
        }
        let cs = self.coal_loop_state(l).unwrap();
        (0, if cs.taken[i] == 0 { cs.start_tick + 300 } else { self.tick })
    }

    pub(super) fn loop_stock_at(&self, l: usize, i: usize, t: i64) -> i64 {
        if self.cfg.coal_saturation {
            saturated_stock(self.loop_sat_base(l, i), t)
        } else {
            self.coal_loop_state(l).unwrap().available(i, t)
        }
    }

    /// Future coal loop events: a harvestable batch (as `harvest_coal_loop_now` requires) and each drill reaching
    /// the 46-coal cap.
    pub fn next_coal_events(&self) -> Vec<SimEvent> {
        let tick = self.tick;
        let mut events = Vec::new();
        for l in 0..=self.extra_loop_count() {
            let Some(cs) = self.coal_loop_state(l) else { continue };
            let n = cs.coal_loop.drills.len();
            let total = |t: i64| (0..n).map(|i| self.loop_stock_at(l, i, t)).sum::<i64>();
            let threshold = if l == 0 { 1 } else { 8 };
            if n > 0 && total(tick) < threshold {
                let (mut lo, mut hi) = (tick, tick.max(cs.start_tick + 300) + 300 * (threshold + 1));
                if total(hi) >= threshold {
                    while hi - lo > 1 {
                        let mid = lo + (hi - lo) / 2;
                        if total(mid) >= threshold { hi = mid } else { lo = mid }
                    }
                    events.push(SimEvent { tick: hi, kind: SimEventKind::CoalReady { loop_idx: l } });
                }
            }
            for i in 0..n {
                let full = if self.cfg.coal_saturation {
                    let (stock, since) = self.loop_sat_base(l, i);
                    since + 300 * (46 - stock).max(0)
                } else {
                    cs.start_tick + 300 + 300 * (cs.taken[i] + 46)
                };
                if full > tick {
                    events.push(SimEvent { tick: full, kind: SimEventKind::CoalSaturated { loop_idx: l, drill: i } });
                }
            }
        }
        events
    }

    /// The next queued hand-craft batch to land in inventory.
    pub fn next_craft_event(&self) -> Option<SimEvent> {
        self.pending
            .iter()
            .map(|e| e.0)
            .filter(|&t| t > self.tick)
            .min()
            .map(|tick| SimEvent { tick, kind: SimEventKind::CraftDone })
    }

    /// The next boiler fuel deadline: low fuel, then empty.
    pub fn next_boiler_event(&self) -> Option<SimEvent> {
        if !self.power_built {
            return None;
        }
        [(self.boiler_fuel_until - LOW_FUEL_TICKS, SimEventKind::BoilerLow), (self.boiler_fuel_until, SimEventKind::BoilerEmpty)]
            .into_iter()
            .find(|&(t, _)| t > self.tick)
            .map(|(tick, kind)| SimEvent { tick, kind })
    }

    /// Every future event above, earliest first.
    pub fn next_events(&self) -> Vec<SimEvent> {
        self.events_from(true)
    }

    /// [`Self::next_events`] without single-plate [`SimEventKind::PlateReady`] events (the costliest to forecast).
    pub fn next_events_except_plates(&self) -> Vec<SimEvent> {
        self.events_from(false)
    }

    pub(super) fn events_from(&self, plates: bool) -> Vec<SimEvent> {
        let mut events = self.smelter_events(plates);
        events.extend(self.next_coal_events());
        events.extend(self.next_craft_event());
        events.extend(self.next_boiler_event());
        events.sort_by_key(|e| e.tick);
        events
    }
}
