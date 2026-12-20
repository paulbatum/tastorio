# Generic Factory Planner (Prototype-Driven Machine Pool + Flow Heuristic)

Architecture for Tastorio's prototype-driven factory planner (anonymous machine pools, on-demand expansion, and the `h_flow` makespan model) and the remaining steps toward fully goal-agnostic and belted factories. The objective is for machine counts, recipe assignments (including gears, cables, circuits, inserters, belts, science, and re-reciping idle assemblers), and build ordering to emerge directly from Factorio's `Prototypes` and a goal's Bill of Materials.

## 1. Structural Challenges

Generalizing Tastorio's goal-agnostic micro search engine (`src/micro.rs`) beyond fixed machine roles, hardcoded build orders, and static factory-sizing tables requires solving three structural problems:

1. **Dynamic machine assignment:** Rather than binding each assembler pad to a permanent role at layout time, the search must be able to assign anonymous assemblers to any unlocked BOM recipe (science packs, gears, cables, circuits, inserters, belts, engines) and repurpose finished assemblers as unlocks and bottlenecks shift.
2. **On-demand expansion:** Rather than imposing a fixed expansion sequence, the planner needs to choose which machine kind (assemblers, labs, smelters, coal loops, steel furnaces) to build next from current bottlenecks and available layout capacity.
3. **Investment-payoff horizon in beam search:** Building an assembler, lab, or smelter spends plates and crafting time immediately while paying back over the next 5–15 minutes. Without a heuristic that prices future throughput gains, a time-bucketed beam prunes investment branches before their payoff arrives.

## 2. Prototype-Driven Goal & BOM Graph

A goal is specified declaratively by its terminal requirements (items to craft/place, technologies to research, entities to build) rather than an imperative build script.

- **Recursive BOM + tech graph:** `FlowGraph` (`src/flow.rs`) builds a goal-scoped graph over `Prototypes` (`src/prototypes.rs`) alongside `BillOfMaterials` (`src/micro.rs`) that computes:
  - The closed set of reachable items and recipes required by the goal and its prerequisite technologies.
  - For each recipe: ingredients, product yield, nominal energy, unlock technology, and eligible crafters (character hand-craft, `stone-furnace`, `assembling-machine-1`).
  - Technology dependency DAG and science-pack bills.
- **No hand-authored recipe split in the flow model:** Within `FlowGraph`, every unlocked recipe is eligible for hand-crafting (if hand-craftable) and/or machine-crafting (if its category matches an unlocked machine).

## 3. Anonymous Machine-Pool Layout

Decouple physical siting from recipe assignment:

- **Anonymous powered slots:** Layout reserves pools of generic pads by entity class — assembler pads, lab pads, stone-furnace pads, ore smelter slots, and coal loops — wired into reachable `MachineCell`s without binding a `Role` to each pad.
- **Capacity-bounded siting:** Site up to a seed-feasible upper bound per entity class (constrained by steam power capacity, ore patch slots, and walkable routing). Unused pads cost nothing during execution; the planner builds only as many machines as it chooses to place.
- **Preserved simulator invariants:** All placements continue to use `SimState::place_crafter`, `SimState::set_crafter_recipe`, `SimState::load_crafter`, `SimState::place_lab`, and `PowerState` (`src/sim/factory.rs`), keeping invariants I1–I6 intact.

## 4. Generic Micro Actions & Symmetry Breaking

The `MicroDomain` (`src/micro.rs`) action vocabulary is derived from the goal's BOM graph and anonymous layout pools:

- **`Craft { recipe, count }`:** Zero-time non-blocking hand-craft with canonical craft-before-act ordering and a horizon-bounded craft queue. (GOTLAP Split 2 currently uses a goal-defined canonical craft table; generalizing this to derive directly from `FlowGraph` is covered in Section 6.)
- **`Invest { kind }` + `PlaceMachine { kind }`:** With no investment planned, `Invest` (zero-time, so replays reproduce it) picks the next kind (`Assembler`, `Lab`, `Iron`, `Copper`, `CoalLoop`, `SteelRow`) among those with capacity left whose placement `h_flow` (with full optional builds enabled so coupled machines do not starve each other, scored by `invest_flow_score`) does not rate a loss; hand-crafting then works towards it. `PlaceMachine` places its next batch of open slots once required items, poles, and fuel are ready by reach entry.
- **`SetRecipe { machine_idx, recipe }`:** Assigns or switches an emptied or finished electric crafter (taking its output first) to any unlocked BOM recipe via `SimState::set_crafter_recipe`. This naturally allows idle assemblers (e.g., red science assemblers after red demand is met) to pivot to gears, circuits, inserters, belts, or engines without building extra machines.
- **Targeted non-blocking servicing:** `ServiceCrafters`, `LoadLabs`, `ServiceSmelters`, `HarvestCoalLoop`, `HarvestStoneDrills`, `RefuelPower`, and `WaitNextEvent` — zero hidden waits, event-relative wait recomputation during exact replay.

### Canonicalization (Symmetry Breaking)

Because anonymous assemblers in the same cell are interchangeable, treating per-slot recipe permutations as distinct structural keys would explode the beam:

- **Canonical placement order:** Always fill open slots of a given `kind` in layout order.
- **Canonical recipe assignment:** `SetRecipe` targets only the first unassigned (or first emptied, out-of-demand) assembler of the nearest cell, and that choice is forced: an idle machine is always at least as good as a dedicated one in `h_flow` (it stays flexible), so letting it wait would leave pads idle. Candidates are ranked by `h_flow` with the other idle assemblers left out of the model, the candidate machine pinned to its recipe (`pin_machine`) so short-demand recipes cannot score as flexible pool capacity after a brief run, and planned lab capacity included so science packs are priced at the factory's target lab rate. The ranking key is total time, then crafting, critical-path, and research terms, so a recipe that relieves the next bottleneck wins ties. Recipes whose ingredients are not raw or crafted by hand in bulk are not offered: another assembler's product goes into the character's inventory, where its own hand crafts use it up first. A machine that has finished its loaded work may switch recipe when `h_flow` rates the switch better than keeping it by a hysteresis margin (comparing dedicated against dedicated, at the same tick); the evaluations are bounded per decision point and run only for targets whose term is near the bottleneck. This is how machines follow an unlock that re-plans their kind, so the domain keeps non-engine loads short (`load_room`).
- **Multiset key:** In `MicroDomain::Key`, represent active assemblers by sorted recipe counts `(recipe_id, count)` rather than slot-indexed vectors.

## 5. Prototype-Driven Flow Lower Bound (`h_flow`)

To guide sizing, investment selection, and recipe assignment across multi-minute horizons without hand-tuned priority rules, `src/flow.rs` provides a pure-Rust continuous flow / makespan estimator (`h_flow`), while Split 2's beam heuristic (`h_split2`) combines fast pipeline lower bounds.

### Model inputs (read directly from `SimState` + `Prototypes`)
- Remaining item and science-pack demand (subtracting held inventory, pending hand-crafts, in-flight crafter runs, and lab stocks).
- Current installed capacity: 1× character hand-craft rate, active assemblers by recipe (plus idle/re-recipable assemblers), active labs, active iron/copper smelters, coal loops, and remaining power headroom.
- Per-entity build costs (plates + hand-craft ticks) and a calibrated logistics/service tax per active machine (bootstrapped from `trace-diff` measurements).

### Makespan estimation
For a given `SimState`, estimate the minimum remaining ticks across coupled bottlenecks:

1. **Research chain:** Remaining tech-tree pack durations divided by lab capacity (accounting for tech-unlock precedence and mixed-pack gates), in the simulator's lab-queue order. When packs are short, a technology also ends no earlier than one unit after the cumulative packs it needs exist: each pack's own machines, then (per unlock window, since locked packs can only use capacity after their unlock) idle, released and optionally built machines, plus a small share of the hand's time (`hand_pack_share`). Packs loaded into machines count only as they come out.
2. **Crafting throughput (hand + machines):** Total remaining craft-seconds across all BOM recipes. Assign machine-only recipes to machines; split dual-eligible recipes (gears, cables, circuits, inserters, belts, science) optimally between the character's 1× queue and installed + optionally built assemblers (charging each added assembler its plate/craft build cost and service tax). Machines cover science packs first, since the hand only gives them its pack share.
3. **Resource supply (iron, copper, steel, coal):** Smooth ramp lower bound from current smelter counts and remaining layout slot capacity, including fuel debt up to each machine's `fuel_until`. Smelters the ramp builds into free slots before supply finishes charge both their hand-craft time (`source_ticks`) and raw material cost (`source_raw`), so building a real smelter is priced accurately against leaving the slot free.

`h_flow` loops coordinate descent over optional machines and optional labs until convergence, returning the bottleneck makespan `max(research, crafting, iron, copper, steel)` plus any mandatory unlock-gate latencies.

A machine set to a recipe is dedicated to it until its recipe's runs and its own loaded work are done, or until the next unlock still ahead that re-plans its kind (a lab pack or machine-only recipe); it then joins the pool free for any recipe after a re-recipe visit. A science-pack machine cannot usefully run ahead of the labs, so it also stays until the labs could have consumed its remaining runs at their pace, at most until the last technology consuming its pack starts; the hold fades out as its runs run out. The unlock release assumes the planner re-recipes there, so `h_flow` steps up once such an unlock passes: compare estimates from the same side of it. Machine-only recipes run on their own machines; if none are dedicated yet, a purely machine-only kind (such as `stone-furnace` smelting steel) uses all free machines of its kind, while a mixed kind (such as `assembling-machine-1`, which also crafts science packs and intermediates) uses the first free machine, which research then loses for packs while it runs. A kind with no machine but a free slot counts one built at once, so no state is infeasible while capacity can still be built or re-reciped.

### Why this discovers assemblers automatically
When hand-crafting saturates (e.g., 25+ minutes of gears, circuits, inserters, and belts in a GOTLAP run), adding an assembler (or re-reciping an idle one) immediately reduces the `crafting` makespan term by far more than its ~7s craft + 22 iron cost. Evaluating `h_flow` inside `Invest` and `SetRecipe` therefore discovers both *which* recipes to offload and *when* to build or pivot machines across unlocks.

### Macro layout sizing from the same model
`src/goals/gotlap/sizing.rs` evaluates the flow model at the post-power handoff for every capacity mix the seed's `Sites` (ore slots) and the steam engine's power allow: labs, anonymous assemblers, iron and copper smelters. Each mix is installed at the handoff with its build costs paid: the assemblers carry no recipe and the steel furnaces are set to steel, since the model's own unlock gating and pack coupling time the science and engine work. The capacity candidates are the mix with the best `h_flow` estimate and its best trade-offs along every axis: the best mix for each other value of each capacity axis, each axis's best alternative first, up to a fixed candidate budget. Coal loops follow from the burners' average fuel draw.

## 6. Remaining Hand-Fed Generalization

`src/flow.rs`, anonymous machine pads, `Invest`/`PlaceMachine`, `SetRecipe`/re-reciping, and flow-derived sizing are live in GOTLAP, while `src/goals/gotlap/post_micro.rs` still carries GOTLAP-specific scaffolding. Before adding additional hand-fed mid-game goals without duplicating `post_micro.rs`, two layers remain to generalize:

1. **BOM-driven hand-crafting and staging:** Replace GOTLAP's hardcoded `CRAFTS` table, item reserves, and special-cased steel/engine/locomotive staging with demand and readiness logic derived directly from `FlowGraph`.
2. **Goal-agnostic beam heuristic:** `h_flow` currently drives sizing, `Invest`, and `SetRecipe`, while Split 2's per-node beam heuristic (`h_split2`) is a hand-tuned pipeline estimator for speed. Deriving a fast incremental/cached lower bound directly from `FlowGraph` would remove the need to author a custom beam heuristic per goal.

## 7. Scaling Beyond Hand-Fed (Belts, Inserters & Cell Synthesis)

In the hand-fed era, the character is the logistics network, so 2D layout reduces to packing reachable cells. Extending the same generic approach to belted factories, direct insertion, pipes, trains, and bots requires two architectural boundaries:

### Simulator vs. Headless Factorio boundary
Add exploitable game mechanics (belts, machine-to-machine inserters, pipes, trains, bots) to `SimState` strictly as **closed-form, conservative, event-driven flow/buffer abstractions** (for example, modeling a belt as throughput cap + travel latency rather than simulating individual item positions tick-by-tick). Keep `SimState` small and microsecond-cloneable for search, while using headless Factorio (`trace-diff`) as the exact ground-truth verifier and margin calibrator.

### Decoupling logical flow from 2D place-and-route
Searching raw tile-level `PlaceBelt` / `PlaceInserter` actions directly inside a full-run micro beam fails because multi-entity setups form a reward desert and 2D placement explodes combinatorially. Instead, separate the problem into three generic layers:

1. **Logical synthesis (`src/flow.rs`):** Derives what to automate, machine counts, and recipe transitions purely from `Prototypes` and the goal BOM.
2. **Local cell synthesis:** Synthesizes compact `belt + inserter + assembler` cells (including direct insertion and power coverage) from prototype footprints and inserter pickup/drop rules using a spatial constraint solver (e.g., CP-SAT) rather than hand-authored blueprints.
3. **Global routing & micro scheduling:** Places synthesized cells on the seed terrain, routes belts/pipes/rails between cell ports, and schedules character build and service actions on the micro engine.
