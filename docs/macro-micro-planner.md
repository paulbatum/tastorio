# Macro-Split + Micro-Action Planner Design

## 1. Problem Statement

Tastorio's current schedule search (`src/search.rs` + `src/goals/*.rs`) uses coarse, imperative macro-tasks (`PlaceIronSmelters`, `BuildPower`, `BuildCoalLoop`, `QueueRedScience`) built on top of blocking simulation helpers (`ensure_coal`, `ensure_stone`, `wait_and_harvest_plates`, `wait_for_item`). This keeps full-run search fast, but creates three recurring failure classes:

1. **Hidden blocking waits cause resource starvation:** `wait_and_harvest_plates` calls `ensure_coal(60.min(2 * refuel_coal * low))` before touching starving smelters, camping at a 4-drill coal loop for 60+ seconds when several smelters are low while iron/copper drills run dry. Because the wait is hidden inside an atomic macro-task, the optimizer cannot interrupt it or interleave a quick refuel trip.
2. **Sequential build scripts starve the hand-crafting queue:** `build_power` and `install_machines` block until 100% of iron, copper, and stone are collected before queuing crafts. The character stands or walks with 150–200 iron plates and an empty crafting queue even when iron-only items (`boiler`, `steam-engine`, `iron-chest`, `burner-inserter`, gears) could craft before the remaining copper or coal is collected.
3. **Rigid macro primitives & distorted heuristics waste the opening:** `PlaceIronSmelters` only builds matched `(drill + furnace)` pairs, preventing Milestone 0's zero-idle opening (placing extra stone furnaces ahead of their drills and hand-mining 1 iron ore at a time into them, or fueling drill 1 with starting wood before mining a rock). Worse, heuristics that divide total run iron by `iron_built` create huge score cliffs that prune branches overlapping rock/tree mining with smelting.

Patching these with hand-coded priority rules only plays whack-a-mole with failure modes. We want an **optimizer-driven** architecture where these behaviors emerge from the game's actual physics and objective, while still scaling to GOTLAP (~44m) and beyond.

---

## 2. Two-Layer Architecture

We separate **global strategy** (avoiding local minima on big upfront investments like steam power, assemblers, or bots) from **local execution** (eliminating idle time, starvation, and wasted crafting capacity):

```
┌────────────────────────────────────────────────────────────────────┐
│  Layer 1: Macro Layer (speedrun splits + global factory sizing)    │
│  - Chooses global factory sizing (drills, loops, labs, assemblers) │
│  - Emits minimal declarative SplitTargets + cumulative budgets     │
│  - Passes a diverse frontier of states between splits              │
└───────────────────────────────┬────────────────────────────────────┘
                                │ SplitTarget + frontier states
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│  Layer 2: Trait-Based Micro Search Engine (src/search.rs / micro)  │
│  - Time-bucketed beam with per-key Pareto dominance on SimState    │
│  - Uses ONLY non-blocking actions (primitives + domain options)    │
│  - Explicit WaitNextEvent; shared conservative physics model       │
└────────────────────────────────────────────────────────────────────┘
```

### Why directly on `SimState` instead of flat CP-SAT?
- Flat CP-SAT over individual actions worked well for Milestone 0 (~2 min, ~50 steps) but does not scale to 44-minute runs (~4,700 steps) and requires translating walking geometry, reach-entry timing, crafting queues, and fuel burn into simplified math constraints.
- Searching directly on `SimState` in compiled Rust uses the same conservative physics model and `PoiRouter` travel times as plan emission, eliminating solver-to-sim translation mismatches (while still requiring headless verification for sim-to-game margins).

### Separation of shared machinery vs. domain ownership
To avoid turning `micro` into a Steel-Axe-specific module that has to be rewritten for GOTLAP:
- **Shared (`src/search.rs` / `src/micro.rs` + `src/sim/mod.rs`):** the time-bucketed beam, per-key Pareto dominance, multi-seed frontier handoff, incumbent seeding, prototype-driven recursive bill-of-materials expansion, and non-blocking physical `SimState` operations.
- **Domain-owned (`src/goals/*.rs`):** action generation (both primitives and parameterised non-blocking options such as GOTLAP's service cycle without internal waits), progress state, event sources (`next_events`), structural key + dominance dimensions, and ranking heuristics.

---

## 3. Search Engine Redesign (P0 Foundation)

The existing `beam_search` in `src/search.rs` cannot support micro-actions as written:
- It groups layers by **action depth** (`for _ in 0..max_depth`), making a 1-tick `Craft` compete with a 1,450-tick `MineOre` and preventing cross-depth merging.
- Its `key(state)` cannot inspect `SimState`, and deduplication keeps only the **earliest `tick`**, discarding resource-rich, better-positioned, or better-fueled states.
- It returns **one** completion and prunes every state at `sim.tick >= best_done.tick`, which breaks frontier handoff.

We upgrade the search engine with five changes:

1. **Time-bucketed beam (replacing depth layers):** Bucket active states by game time (e.g. 300–600t tick windows) and expand buckets in chronological order. States at different action depths that reach the same time window compete fairly and merge across depths.
2. **Sim-aware structural key + per-key Pareto set:**
   - **Structural key:** per-slot furnace/drill state, built blocks (coal loop, power, labs, steel row), **exact sets/bitmasks** of consumed wrecks/rocks/trees (not counts, since rock identity changes walk distance), and current POI / in-flight walk state.
   - **Bounded Pareto set per key (cap 3–4 labels):** retain non-dominated trade-offs across `(tick, spendable/buffered stock, fuel runway, near-term craft queue)`. Treat eviction beyond the cap as lossy beam pruning; only claim true dominance when one state can reproduce the other's continuation.
3. **Multi-seed input & slack-window frontier collection:** Accept a slice of starting `(SimState, State, history)` entries and keep collecting distinct-key completions until `sim.tick > best_done + slack` (e.g. `slack = 1200t`, capped at beam width). Only apply a hard `best_done` cutoff at the final goal.
4. **Incumbent seeding:** Seed the search with the existing macro schedule expressed in micro actions (or compare directly against it), guaranteeing no regressions and immediately catching vocabulary gaps.
5. **Exact-routing consistency:** Anchor all static micro-action targets (stands, rocks, wrecks, hand-mining tiles) to `PoiRouter` POIs so search walk times match exact replay. Keep multiple finalist schedules per config, recompute event-relative waits during exact replay, and fail loudly if a replay precondition breaks rather than silently diverging. In exact replay a service visit with nothing left to do is a no-op (search alone prunes it), and a wait for a loss deadline that exact timing has already dealt with stops at the first event instead.

---

## 4. Layer 1: Macro Splits, Cumulative Budgets & Global Heuristic

### Minimal split predicates & cumulative budgets
- **Split predicates stay minimal** so strategy emerges from the optimizer rather than being hardcoded into checkpoints. For example, Split 1 completes when **steam power + first lab are online** — *not* when an arbitrary `>= 4 iron + all copper` count is reached.
- **Budgets are cumulative** (current split + remaining splits, expanded recursively from Factorio's prototype recipes so intermediates like gears/circuits/inserters are accounted for once). Separate:
  1. **Required completion predicate** (what ends this split),
  2. **Allowed lookahead work** (what may be crafted/built early from later splits), and
  3. **Configuration capacity** (layout slot limits).
- **Drop hand-tuned `terminal_credit` formulas.** Instead of ad-hoc iron-surplus credits that double-count or reward hoarding when research is the critical path, rank states with a **single global heuristic `h_global(sim, cfg)`** covering the whole remaining run:
  - Uses a **closed-form smooth iron ramp** (drills come online at most as fast as iron/stone allow, removing the `iron_built == 1` cliff).
  - Accounts for **fuel debt** (forecast machine output only up to each machine's `fuel_until`, adding refuel time when fuel runs short so lazy states don't look artificially fast).
  - Counts held, buffered, and in-flight outputs once; accounts for wreck plates and hand-fed smelting.
  - Optionally uses a **fast greedy rollout** (pilot method) to rank the top-K candidates in a bucket when the lower bound is loose.

### Macro sizing
- **Iteration 1 (Steel Axe%):** Keep parallel Level-1 configuration search (`ScheduleConfig`), passing each config's split targets to the micro engine.
- **Future (GOTLAP / Oil / Bots):** Defer a flow/MIP sizer until measured results show configuration selection limits quality.

---

## 5. Layer 2: Non-Blocking Actions, Crafting & Events

### Enforceable "no hidden waits" contract
Every action except `WaitNextEvent` may consume physical character time (walking, reach-entry, mining, 1-tick dispatch) but **must never silently wait** for materials, crafts, or fuel. Specifically:
- Micro crafting checks recipe unlocks and ingredient availability **without** triggering `wait_for_pending_ingredients` (`PENDING_GUARD = 300t`).
- `build`, `put`, and `load_labs` check readiness before executing and fail/are illegal if items are not ready by reach-entry.

### Primitive Action Vocabulary (Steel Axe% domain)
- **Opening:** `LootWreck { idx }`, `MineHugeRock { idx }`, `MineBigRock { idx }`, `ChopTree`, `MineOre { ore, count }` (including `count = 1` for early iron hand-mining so Milestone-0-style interleaving is expressible, alongside larger batches for coal/stone).
- **Smelters (decoupled):**
  - `PlaceFurnace { metal, slot_idx }` — places an undrilled stone furnace (5 stone, 0 iron), optionally fueling it with coal.
  - `FeedFurnaceOre { metal, slot_idx, count }` — puts hand-mined ore into an existing furnace (with over-cap check).
  - `PlaceDrill { metal, slot_idx, fuel }` — attaches a burner drill to a slot (pairing with an existing furnace or placing both if held), supporting `Wood(1)` for drill 1 before rock coal.
- **Servicing (0 wait):**
  - `HarvestCoalLoop` — takes ready coal from coal loop(s); never camps.
  - `ServiceSmelters { metal, refuel }` — harvests ready plates at reach-entry and refuels low smelters using coal currently in inventory (`refuel` in `{0, 2, 4}`). Never calls `ensure_coal`.
  - `HarvestStoneDrills { refuel }` — collects ready stone, refuels if coal held.
- **Building & Research (0 wait):** `BuildCoalLoop`, `BuildStoneDrills`, `BuildPower`, `BuildLabs`, `BuildSteelRow`, `LoadLabs` (partial loads allowed), `FuelBoiler { coal }`, `LoadSteelRow` (partial per-furnace loads allowed once `steel-processing` is unlocked).
- **Waiting (explicit):** `WaitNextEvent`.

### Crafting & FIFO queue discipline
To avoid a Cartesian branching explosion (`recipe × batch`) and Factorio FIFO queue traps (a long craft blocking an urgent drill/furnace):
1. **Canonical craft-before-act ordering:** At each decision point, zero-time craft choices happen before choosing a timed physical action, eliminating craft/walk transpositions.
2. **Horizon-bounded, deadline-aware batching:** Keep the committed craft queue short (e.g. `<= 600–1200t`) so urgent short items can always slip in. For each needed recipe in the recursive bill of materials, offer deduplicated meaningful quantities (`1`, next-build/delivery need, and queue-horizon fit — plus bulk when no competing urgent craft or unlock is near).
3. **Class priority / promotion:** Order craft classes (drills/furnaces, power, labs, science, steel furnaces) with reserves so low-priority bulk crafts don't steal plates from an imminent higher-priority build, while allowing search to promote an urgent class.

### `WaitNextEvent` event sources
`WaitNextEvent` advances `sim.tick` to the earliest actionable event from the domain's `next_events(sim)` list, never coalescing past a loss or deadline event:
- **Deadlines & loss events:** last safe *departure* tick to refuel an active drill/furnace/boiler before it stalls; furnace output hitting `OUTPUT_CAP` (90); coal loop hitting saturation; labs running dry; boiler empty; pending craft completion; tech unlock/completion; walk arrival.
- **Production thresholds:** earliest tick where arrival-ready plates + inventory unlock the next affordable craft/build, or coal loop produces a harvestable batch.
- Do **not** hard-ban consecutive waits or hand-mining after 3 drills; return a dead end only when no future event can change state.

---

## 6. SimState Physics & Drift Hardening (P0/P1)

Finer, more frequent actions expose sim-to-game assumptions that coarse macros hid. Four simulator upgrades are required:

1. **Two-stage `Smelter` model (P0):**
   - Replace the single `fuel_until` with independent `drill_fuel_until` and `furnace_fuel_until`, `has_drill: bool`, `buffered_ore` (with conservative upper bound `<= 50` for over-cap / `short insert` checks), and first-ore latency.
   - Model furnace-only coal burn conservatively (~2,530t/coal at 90 kW vs. ~1,520t/coal for a drill).
   - Guard the single fuel slot against mixing unburnt wood and coal: wood may only be inserted 1 item at a time so it moves into the burner immediately.
2. **Recipe unlock & powered research gating (P0):**
   - Gate micro `Craft` on actual trigger/tech unlocks (`steam-power` at 50 *smelted* iron — wreck plates do not count; `electronics` at 10 *smelted* copper; `automation-science-pack` after the first lab finishes crafting) without hidden `PENDING_GUARD` waits.
   - Gate lab research progress on powered boiler fuel (`boiler_fuel_until`), and model the 50th steel plate completion as an explicit terminal event (supporting partial `steel_row` loads and per-furnace clocks).
3. **Saturation-aware coal & frequent-visit accounting (P0):**
   - Enable `coal_saturation` for micro mode so repeated visits never bank idle saturation time.
   - Count plate output at reach-entry, reset after drains, reject zero-yield visits, and bound repeated fuel/ore `put`s against residual slot contents to prevent `short insert` headless warnings.
4. **Headless calibration & GOTLAP regression protection (P1):**
   - Calibrate 1-ore and small-batch `mine` timings and furnace-only smelting in headless Factorio (`trace-diff`) and preserve FTG's multi-ore expansion (`exporter.rs`).
   - Run strict headless GOTLAP regression checks whenever shared `SimState` internals change.

---

## 7. Steel Axe% Migration & Phased Rollout

### Split structure: 2 splits (Option B)
We use **2 lightweight splits** for Steel Axe% (the `steel-processing` completion boundary is a pure wait event with heavy overlap across it, so splitting there adds friction with no benefit):
- **Split 1 (`Spawn → Power + First Lab Online`):** Minimal completion predicate (power block + at least 1 lab placed & fueled); cumulative budget allows early iron/copper/coal/stone ramp. Passes a diverse frontier of completions within slack to Split 2.
- **Split 2 (`Power Online → 50 Steel Plates Smelted`):** Overlaps remaining lab/iron/steel-row construction, red science crafting & partial lab loads, boiler refueling, and partial steel-row smelting through the 50th steel plate.

### Incremental Implementation Order
1. **P0 — Measure headroom & prove expressiveness first:**
   - Add hidden-wait, idle-craft-queue, and smelter-stall counters to `trace-diff` to bound the available gain per seed.
   - Implement the two-stage `Smelter`, non-blocking unlock-checked `craft`, and non-blocking servicing ops.
   - **Manually encode** a Milestone-0-style opening (including 1-ore mining, an undrilled furnace, early crafts, and optionally 1-wood drill 1) using the new micro actions and verify exact replay + warning-free headless PASS before asking search to discover it.
2. **P0 — Time-bucketed Pareto beam on Split 1 only:**
   - Implement the upgraded search engine and run it on Split 1, comparing against a small best-first reference and the manually encoded opening. Instrument where good prefixes drop (missing action, precondition, key collision, beam truncation, replay failure).
3. **P1 — Attach existing Steel Axe% continuation, then migrate Split 2:**
   - Attach Split 1's frontier to the existing Steel Axe% continuation to measure end-to-end gain and sweep frontier width (`F = 1, 4, 8`).
   - Migrate Split 2 onto the micro engine (with partial science/steel loads and powered lab tracking).
4. **P1 — Benchmark & archive:**
   - `cargo test --all-targets` (0 warnings), including new unit tests for two-stage `Smelter`, unlock gating, and `WaitNextEvent`.
   - `tastorio bench --goal steel-axe --seeds stress50 --skip-headless` → 50/50 VALIDATED with 0 validator warnings.
   - `tastorio bench --goal steel-axe --seeds default --compare <latest history/steel-axe bench.json>` → 10/10 strict headless PASS (0 warnings, 0 errors), comparing median, worst seed, per-seed deltas, and planner-only wall time.
   - Verify GOTLAP `showcase` headless regression stays green.

---

## 8. Forward Path to GOTLAP

Because `micro` is trait-based and supports domain-supplied non-blocking **options** alongside primitive actions:
- GOTLAP can keep its validated `Factory` / `Crafter` / `ResearchModel` / `PowerState` invariants and non-blocking service cycle as a bounded option while migrating its biggest bottlenecks (Split 1 opening + `BuildPower`, coal-loop servicing, and expansion craft overlap) onto the exact same engine.
- GOTLAP Split 1 runs on the engine (`src/goals/gotlap/micro.rs`, summarized in [gotlap.md](gotlap.md)); remaining GOTLAP splits can migrate incrementally without rewriting the search core.
