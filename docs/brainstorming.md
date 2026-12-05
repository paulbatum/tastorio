# Computing Factorio Speedruns

Source: https://share.gemini.google/UvBnNCBYXoTy

---

## Prompt 1

> Given a fixed map seed, is it possible to calculate the perfect factorio speed run or is it not computable

It is **theoretically computable**, not uncomputable—meaning an algorithm exists that is guaranteed to find the exact, tick-perfect speedrun for a given seed and halt. However, it is **practically intractable**, requiring more compute than the physical universe can provide.

### Why it is computable

In computability theory, a problem is computable if a Turing machine can solve it in a finite number of steps. A Factorio speedrun meets this bar for three reasons:

- **Deterministic, discrete ticks:** Factorio runs at a fixed 60 ticks per second. Given a fixed map seed and an exact sequence of inputs, the outcome is 100% deterministic.
- **Finite inputs per tick:** On any single tick, the player has a finite (though large) set of legal inputs: movement directions, cursor coordinates within reach, crafting queue clicks, entity placement, and GUI actions.
- **A known finite upper bound:** As long as the seed is winnable at all, there is some known valid run that finishes in $T$ ticks (for example, a 2-hour human run is $432,000$ ticks). Because the optimal run cannot be longer than $T$, you only need to search input sequences of length $\le T$.

With a finite branching factor and a finite maximum depth $T$, the entire game tree is **finite**. A brute-force breadth-first search (BFS) testing every possible 1-tick input, then every 2-tick sequence, and so on, is mathematically guaranteed to terminate and output the absolute fastest possible run.

**What about Turing completeness?** Factorio's circuit network is Turing-complete, which usually raises the specter of the Halting Problem. That doesn't break computability here for two reasons: first, bounding the search to $\le T$ ticks eliminates infinite loops; second, even without a time bound, Factorio's map is capped at $2\text{ million} \times 2\text{ million}$ tiles and runs in finite memory, making the whole game a massive Finite State Machine where reachability is still decidable.

### Why it is impossible to actually calculate

Computable just means "finite"—not "doable."

Even if you aggressively pruned the player's choices down to just 100 meaningful actions per tick, a 1.5-hour speedrun ($324,000$ ticks) produces a search space of $100^{324,000}$ possible input sequences. For scale, the Shannon number for chess is roughly $10^{120}$, and the observable universe has about $10^{80}$ atoms.

Beyond raw tree size, Factorio's optimization problem simultaneously nests several **NP-hard** subproblems:

- **Resource scheduling:** Balancing power, mining, smelting, and crafting ratios over time.
- **Spatial packing & routing:** Laying out assemblers, belts, and inserters to minimize travel and latency.
- **Traveling Salesman Problem (TSP):** Routing the engineer's hand-crafting, mining, and building path across the map.

Because these subproblems are tightly coupled—moving one iron smelter changes your walking path, which changes when you hand-craft your next miner, which shifts your entire tech tree—you can't cleanly solve them in isolation without losing global optimality.

### How close we can actually get

In practice, finding a near-perfect run relies on **decomposition and heuristics** rather than exact computation:

- **Macro optimization:** Modeling the tech tree and production ratios as a Mixed-Integer Linear Program (MILP) or dependency graph to find the theoretical minimum resource and time floor.
- **Micro optimization:** Using Tool-Assisted Speedrun (TAS) scripting frameworks (like Factorio's Lua-based TAS generators) to execute human-designed build orders with zero wasted ticks, perfect walking lines, and frame-accurate hand-feeding.

---

## Prompt 2

> Tas is just tooling to execute the strategy. How would you develop the strategy.

Developing the strategy means breaking an intractable problem into **coupled layers**—economy, space, and engineer routing—and iterating between them until the bottlenecks disappear.

Here is how you systematically engineer a near-optimal Factorio speedrun strategy for a fixed seed.

### 1. Work backwards from the rocket (the theoretical floor)

Every speedrun strategy starts at the end. You calculate the exact minimum bill of materials for the win condition:

- **Total science packs** required for the minimal tech tree.
- **Total rocket materials** (low-density structures, rocket fuel, processing units, silo).
- **Critical path dependencies:** Certain techs *cannot* be parallelized (e.g., you can't research Rocket Silo until you have Rocket Control Units / Yellow & Purple Science).

This gives you your **hard lower bound** on raw ore, oil, and lab-seconds. Any strategy that mines more ore or builds more infrastructure than the ROI justifies is wasting time.

### 2. Optimize the macro economy (the reinvestment tradeoff)

Factorio is an exponential growth problem with a hard finish line. The core strategic question is: **at any given minute, should your iron go into more miners/smelters (growing your economy) or into science/rocket parts (advancing the win condition)?**

You solve this by stripping out the 2D map entirely and modeling the game as a **time-discretized Mixed-Integer Linear Program (MILP)** or an abstract economic simulator:

- **Variables:** Number of miners, furnaces, assemblers, and labs active in each time bucket (e.g., every 10 seconds).
- **Constraints:** Power limits, recipe ratios, and tech prerequisites.
- **Objective:** Minimize the time bucket where the rocket launches.

This tells you the exact "shape" of the optimal base—for example, whether it's faster to rush 48 stone furnaces immediately or stay lean, rush Construction Bots, and scale up later. It also tells you the exact **cut-off point** where you stop expanding the factory and drain every buffer into the final rocket.

### 3. Map the economy onto the fixed seed (spatial optimization)

Once you know *what* you need to build and *when*, you anchor it to the specific seed's geometry. This is a **Facility Location Problem**:

- **Centroid placement:** Place your main smelting and mall near the weighted center of your starting iron, copper, coal, and stone patches to minimize both belt cost and walking time.
- **Direct insertion vs. belts:** On a fixed seed, you can design hyper-specific, ugly, zero-waste layouts tailored to the exact tile shapes of the ore patches—using direct insertion (e.g., miner straight into furnace, or copper cable straight into green circuits) to cut belt crafting costs.
- **Water and oil routing:** Identify the shortest path to water (for steam power and oil) and crude oil, deciding early whether to pipe fluids to the base or move the refinery to the oil.

### 4. Schedule the engineer (the single-threaded bottleneck)

In the early and mid-game, the engineer is a single-threaded CPU with two parallel pipelines: **walking/placing** and **hand-crafting**.

To optimize this, you treat the build order as a **Vehicle Routing Problem with Time Windows (VRPTW)**:

- **Never idle the crafting queue:** Hand-crafting is free labor. Every second the engineer walks between iron and coal, they should be hand-crafting gears, circuits, or miners.
- **Batching vs. just-in-time:** Walking back and forth to grab iron plates wastes ticks. The strategy groups nearby builds into single "loops" so the engineer picks up plates, drops off coal, and places assemblers in one continuous sweep.

### 5. Discover non-obvious timings with hierarchical search

Humans and MILP solvers are great at clean, structured bases, but the *true* optimal strategy is usually chaotic—hand-feeding a single assembler for 40 seconds, tearing down early smelters to reuse the stone, or deliberately starving one science pack to hit a power spike 15 seconds earlier.

To find those optimizations, you can't use raw Reinforcement Learning (the 300,000+ tick horizon is too long). Instead, you use **Hierarchical Search** on top of a fast, headless Factorio simulator:

1. **Abstract into macro-actions:** Instead of "move north 1 tick," actions are high-level intents like *"place 4 burner miners on Iron Patch A"* or *"craft 10 green circuits."*
2. **Run Evolutionary Algorithms or Monte Carlo Tree Search (MCTS):** Mutate the order and timing of macro-actions across thousands of simulated runs.
3. **Feed back into the TAS:** Take the winning high-level sequence, hand it to the spatial/routing layer to tighten the walking paths, and re-simulate.

In practice, this creates a tight loop: **Math sets the economic target → Seed geometry dictates the layout → Search/simulation exposes hidden idle time → TAS executes it to the tick.**

---

## Prompt 3

> Are there extremely short goals that don’t require brute force for perfect? What about building 4 burner drills.

**Yes.** For extremely short goals like getting 4 burner mining drills, you don't need tick-by-tick brute force at all. The problem is small enough that you can find the **mathematically proven optimal strategy** in milliseconds using event-based scheduling solvers (like **CP-SAT** or **Branch-and-Bound**).

### Why "4 burner drills" is solvable to perfection

In a full speedrun, you have millions of interacting spatial and economic choices. For 4 burner drills, almost all of that complexity collapses:

- **Tiny bill of materials:** You start with 1 drill, 1 stone furnace, and 8 iron plates. Each additional burner drill costs **9 iron plates** (3 plates + 3 gears) and **5 stone** (1 stone furnace). To get 3 more drills, you only need **19 more iron plates**, **15 stone**, and a handful of fuel (wood or coal).
- **No factory geometry:** You aren't placing belts, inserters, or power poles. The entire 2D map collapses into a tiny distance matrix between 4 points: your spawn, the nearest iron tile, the nearest stone/rock, and the nearest tree or coal tile.
- **Event-driven, not tick-driven:** You never need to search 60 ticks per second. In an optimal run, the engineer only makes a new decision at **discrete events**—arriving at an ore patch, finishing a hand-mine, or a furnace outputting a plate. For 4 drills, there are only a few dozen decision points total.

### How a solver finds the exact optimum

Instead of brute-forcing inputs, you model the problem as a **parallel job-shop scheduling problem** with two concurrent pipelines:

1. **The Engineer:** Walking, hand-mining, placing/picking up entities, and feeding fuel.
2. **The Crafting Queue & Machines:** Hand-crafting gears/furnaces/drills while your placed drill(s) and furnace(s) run in the background.

A constraint solver (like Google OR-Tools) can evaluate every possible ordering of those ~30–50 events and **prove** the exact minimum tick count. It will automatically answer the real strategic questions for that specific seed:

- Is it faster to mine a nearby **huge rock** (instant stone + coal) than to walk to the stone patch?
- Does placing Drill #2 on iron immediately pay off before crafting Drills #3 and #4, or is it faster to hand-mine the remaining iron?
- Is it worth crafting an extra temporary stone furnace to smelt in parallel, then picking it up to craft the final drill?

### Where the "provably perfect" cliff is

As you extend the goal, exact optimality breaks down pretty quickly:

- **4 burner drills (~1 minute):** Easily solvable to mathematical perfection.
- **First Automation / Red Science (~3–5 minutes):** Still solvable to near-perfection if you pre-select a few candidate placement tiles for the boiler, steam engine, and lab.
- **Green Science / First Smelting Column (~10–15 minutes):** This is where exact solvers hit the wall. Once you start laying belts and inserters, **2D spatial packing** couples tightly with **walking paths**, and the number of discrete events explodes past what exact branch-and-bound can prune.

---

## Prompt 4

> Can you be more precise about when the transistion occurs and why

The transition from "provably optimal" to "intractable" isn't a smooth slope—it is a **computational phase transition** that happens the moment you leave the **Burner Phase** and introduce **2D logistics (belts, inserters, and power poles)**, roughly 4 to 8 minutes into a run.

Exact solvers (like CP-SAT or Branch-and-Bound) don't fail just because the run gets longer. They fail because four mathematical properties that make exact optimization possible all break down at the same time.

### 1. The shift from 0D distance to 2D spatial coupling

In the 4-drill opening, the 2D map doesn't actually matter as a grid. You only need a **distance matrix** between a handful of points (spawn, iron, stone, coal). Where you place Drill #1 on the iron patch barely affects where you place Drill #2.

The moment you add **belts, inserters, and power poles**, entity placement becomes tightly coupled to exact $(x,y)$ coordinates and orientations:

- Placing a furnace 1 tile to the left might put it outside a power pole's $7 \times 7$ supply area, forcing an extra pole.
- Rotating an inserter changes which lane of a belt it drops onto, which changes downstream throughput.

Instead of choosing *which patch* to use ($O(1)$ choices), the solver has to choose *which tile and rotation* for every entity, multiplying the branching factor by hundreds at every placement event.

### 2. Dominance pruning collapses

Exact solvers stay fast by proving that entire branches of the search tree are strictly worse than a known solution and throwing them away (**dominance pruning**).

- **In the 4-drill problem:** If State A and State B are at tick 1,200, and State A has more iron plates, more stone, and is closer to the coal patch, State B is strictly dominated. The solver deletes State B immediately.
- **In the Red/Green Science phase:** States become **incomparable**. State A has 12 more iron plates; State B has 10% more Red Science researched; State C has a slightly shorter belt to copper; State D has more coal buffered in the boiler. None strictly dominates the others.

Because the solver cannot prove any of them is strictly worse, it has to keep exploring *all* of them. The search tree stops pruning and explodes exponentially.

### 3. The event-horizon cliff

Even if you froze the 2D map and only solved the **scheduling order** (when to craft, mine, and feed), exact job-shop scheduling is NP-hard.

Modern CP-SAT solvers can prove optimality for roughly **50 to 150 tightly coupled discrete events** in seconds or minutes.

- **4 burner drills:** ~30–50 events (hand-mines, walks, placements, crafts). Solves in milliseconds.
- **First steam power + 1 lab:** ~100–150 events. Solves in minutes or hours if you pre-fix the building coordinates.
- **Automated Green Science:** 500+ events. Because runtime grows exponentially with event count, going from 150 events to 500 events isn't 3x harder—it's $10^{50}\times$ harder.

### 4. Discrete events break down into continuous transport

Before belts, machines are isolated: a burner drill outputs directly into a furnace, or the engineer grabs plates directly. You can model production as clean, discrete timestamps.

Once you place a belt, **transit time and lane physics** enter the equation. An iron plate takes time to travel 15 tiles, can be blocked by belt compression, and interacts with inserter swing angles. To keep the solution *provably* tick-perfect, the solver can no longer jump from event to event—it has to simulate belt state, pushing it back toward tick-by-tick search.

### Summary of the Regimes

| Phase | Typical Time | Spatial Model | Discrete Events | Exact Optimality |
| --- | --- | --- | --- | --- |
| **Burner Opening** (e.g., 4 drills) | 0–2 min | 0D (distance matrix) | ~30–50 | **Provably optimal** (milliseconds) |
| **Early Power & Hand-Fed Red** | 2–6 min | Fixed candidate tiles | ~100–200 | **Provably optimal only if layout is fixed** |
| **Belts, Inserters & Green Science** | 6–15+ min | Coupled 2D grid + transit | 500+ | **Intractable** (must use heuristics/decomposition) |

---

## Prompt 5

> Has anyone tried to write this infrastructure solvers and tools for factorio. Search online. Yes I know about tas.

Yes—people have built solvers for several **isolated slices** of the problem (exact belt routing, static production ratios, and small spatial layouts), and researchers have built AI benchmarks for open-ended play.

However, **nobody has built a general-purpose dynamic build-order solver** that generates a full Factorio speedrun strategy from scratch. Every attempt to combine time, economy, and 2D space hits the exact complexity walls discussed earlier.

Here is what actually exists today, broken down by layer:

### 1. Exact Spatial Solvers (SAT, CP-SAT, and MILP)

This is where real solvers have had the most success, because they strip out *time* and solve static 2D geometry:

- **`Factorio-SAT` (GitHub, R-O-C-K-E-T):** The most famous exact solver in the Factorio community. It encodes belt tiles, undergrounds, splitters, and lane colors as boolean clauses and feeds them to a SAT solver to find provably minimal belt balancers. It actually beat human records—for example, discovering a 16-to-16 balancer one tile shorter than the best human-designed one.
- **CP-SAT & MILP Layout Generators:** Developers have extended this approach using Google OR-Tools **CP-SAT** and **SCIP** for belt networks, and Python **PuLP (MILP)** scripts to generate ultra-dense "MILP spaghetti" sub-factories packed into fixed footprints.
- **Macro Block Placement (`kevinburke/factorio-layout-optimizer`):** A solver that arranges pre-made blueprint blocks to minimize belt travel distance between them. Tellingly, the author had to disable blueprint rotation because adding rotation alone caused the solver's complexity to blow up.

### 2. Steady-State Economic Solvers (Linear Programming)

- Tools like **YAFC, Helmod, Factory Planner, FactorioLab**, and newer interior-point LP mods (like **Factory Solver**) solve the production graph using Linear Programming.
- They handle massive recipe loops, byproducts, beacons, and Space Age quality recycling cascades effortlessly.
- **The catch:** They are strictly *steady-state* (solving for items/second at equilibrium). They have no concept of time, bootstrapping, or when to stop expanding and pivot to the rocket.

### 3. Academic AI & Evolutionary Optimization

- ***"The Factory Must Grow: Automation in Factorio"* (GECCO 2021):** Researchers tested Simulated Annealing, Genetic Programming, and Evolutionary Reinforcement Learning on Factorio. To keep it tractable, they had to shrink the problem down to routing belts across tiny $3\times 3$, $6\times 6$, and $12\times 12$ grids.
- **Factorio Learning Environment (FLE, 2025):** A major AI benchmark built to test frontier LLM agents on both 24 structured factory-building tasks and unbounded open-play maps. Even strong models with encyclopedic knowledge of Factorio recipes consistently fail at **action sequencing and spatial debugging**—confirming that coupling planning with 2D layout is still brutally hard for AI.

### 4. The Missing Piece: Dynamic Build-Order Solvers

There is no Factorio equivalent of StarCraft 2's *Evolution Chamber* (a genetic algorithm that discovers optimal build orders from scratch).

- A few developers have tried encoding early-game crafting, gathering, and build orders into **SATPLAN / MiniZinc (mixed ILP)** models, only to find that tracking integer resource quantities alongside growing producer counts across time steps doesn't scale well in pure SAT or ILP.
- Because of that gap, even the fastest Factorio TAS runs (sub-1-hour Any%) still rely on **human-engineered macro strategies and blueprints**, with tooling used to optimize execution rather than invent the build order.

If someone *were* to build the missing piece today, the most realistic target would be an **abstract, 0D dynamic build-order optimizer** (ignoring the 2D grid entirely) just to solve the pure economic reinvestment curve—or an exact CP-SAT solver strictly scoped to the first 2–5 minutes of the burner phase.

---

## Prompt 6

> If someone built a 1d factorio how would that be different in solvability

Collapsing Factorio to 1D removes the nastiest geometric bottlenecks—2D packing, planar belt routing, and 2D walking—making it **dramatically more solvable in practice**, even though the full speedrun remains **NP-hard**.

In 2D Factorio, the spatial layer is what kills automated solvers. In 1D, the spatial layer shrinks enough that the **economic scheduling problem** becomes the main bottleneck instead.

### What becomes easy in 1D

- **Engineer routing collapses:** In 2D, finding the shortest path to visit multiple patches and machines is the **Traveling Salesman Problem (NP-hard)**. In 1D, visiting a set of points on a line is trivial—you just sweep left or right.
- **No 2D packing or rotations:** You eliminate 4-way entity rotations, inserter-hand geometry, and 2D power-pole coverage puzzles. Placing a factory becomes a simple **1D ordering problem** (which machine goes at index $x$, and does it face left or right).
- **Belt routing becomes interval scheduling:** Assuming 1D Factorio has underground belts or stacked "tracks" so items can pass other machines (otherwise a single building blocks the whole world), routing belts is just assigning intervals to tracks. That is a classic **interval coloring problem**, which can be solved in polynomial time—compared to 2D planar routing, which is NP-hard.

### What stays hard (why it's still NP-hard)

Even if you strip out space entirely (a **0D Factorio** where everything is infinitely close), three hard problems remain:

- **Dynamic scheduling (RCPSP):** Deciding *when* to build miners vs. smelters vs. science, while keeping the engineer's hand-crafting queue busy, is a **Resource-Constrained Project Scheduling Problem**. That is still NP-hard and still hits the event-horizon cliff once you pass a few hundred discrete events.
- **Optimal 1D ordering:** Even though 1D layout is *much* simpler than 2D, ordering machines on a line to minimize total belt length and item transit latency is the **Minimum Linear Arrangement** problem—which is also NP-hard, just with a vastly smaller search space.
- **Dominance pruning still breaks:** Once you have multiple resource types (iron, copper, coal, power, science), game states remain incomparable. An exact solver still can't easily prove that "more iron" beats "faster Red Science" without exploring both branches.

### How far solvability actually moves

- **Exact optimality (CP-SAT / MILP):** In 2D Factorio, exact solvers hit a wall around **4–8 minutes** (the moment belts and inserters appear). In 1D, because you can encode machine positions and belt tracks cleanly as linear variables, you could likely prove exact optimality much further—potentially through **early automated Red and Green Science** on a small map.
- **Full-run strategy discovery:** This is the biggest change. In 2D Factorio, nobody has built an automated strategy finder (like StarCraft's *Evolution Chamber*) because the AI would also have to invent valid 2D blueprints on the fly. In 1D, a fast heuristic or MILP can auto-layout any build order in milliseconds. That decouples **strategy** from **geometry**, making it genuinely feasible for an evolutionary algorithm or MCTS to discover a near-optimal full speedrun from scratch.

---

## Prompt 7

> If you have stacked tracks can you still claim it’s 1d

Strictly speaking, **no**—stacked tracks make it **1.5D** (a 2D ribbon with a tiny, fixed height).

The reason people still lump it in with "1D" is that **computationally**, a bounded ribbon behaves like 1D, whereas **strict 1D** breaks Factorio.

### Why strict 1D barely works

If you only have a single 1D line with zero stacking or undergrounds, any building acts as a permanent wall:

- An assembler can only ever receive inputs from its immediate left and right neighbors.
- You can't route a 3-ingredient recipe (like Blue Science) to a machine at all, unless you use a single **sushi belt** that passes *through* buildings—at which point you're already adding a second layer (the belt layer vs. the building layer).

### Why 1.5D is still "1D" to a solver

To an optimization algorithm, the difference between **1.5D** (length $N$, fixed $k$ tracks) and **true 2D** ($N \times N$) is massive:

- **Bounded pathwidth:** In true 2D, belts can wrap around each other in arbitrary planar tangles, and the "frontier" of the factory grows in every direction. In 1.5D with a small fixed number of tracks (say, 4), a solver can sweep strictly from left to right and only keep track of what's on those 4 tracks at position $x$.
- **No 2D routing or packing:** The engineer still only walks left and right (no 2D Traveling Salesman Problem), and buildings don't have 2D footprints or 4-way rotations to pack together.

### The catch: bounded vs. unbounded tracks

- **Unbounded tracks** (you can stack as many belts as you want) makes routing completely trivial—you've essentially just built a **0D Factorio** with transit delays.
- **Bounded tracks** (e.g., 2 to 4 tracks, like a highway or Factorio's own main bus) is the sweet spot: it's technically 1.5D, it forces real logistics tradeoffs, and it stays dramatically more solvable than 2D.

---

## Prompt 8

> can you help me understand why 1d with unbounded tracks behaves like 0D with transit delays. Aren't those transit delays variable based on ordering of buildings and that is basically a dimension?

You’re right to push back—calling it "0D with transit delays" was an oversimplification. The ordering *is* a real dimension, and it still creates a genuine 1D optimization problem.

The cleaner way to say it is that unbounded tracks collapse **routing** to 0D, while leaving **placement** in 1D.

### What actually collapses to 0D: Routing

In 2D (or bounded 1.5D), space creates **interference**. Placing a belt from A to B can physically block a belt from C to D, forcing detours, undergrounds, or a completely different layout.

With unbounded tracks, interference disappears. Every machine can connect directly to every other machine on its own private track, with zero collisions. Topologically, the factory is just an unrestricted graph—every possible ordering of buildings is automatically valid and routable.

### What stays 1D: Placement & Distance

As you pointed out, the coordinates $x_1, x_2, \dots, x_n$ along the line still matter, because the distance $\vert{}x_i - x_j\vert{}$ directly drives three speedrun costs:

- **Transit delay:** Items take time proportional to $\vert{}x_i - x_j\vert{}$ to reach the next machine.
- **Belt cost:** Longer connections burn more iron plates on belts.
- **Engineer travel:** The engineer still has to walk along the 1D line to place, feed, and collect from buildings.

Choosing the optimal 1D ordering to minimize those weighted distances is the **Minimum Linear Arrangement** problem—which is genuinely 1D and still **NP-hard**.

### Why it still feels "almost 0D" to a solver

Even though placement is still 1D and NP-hard, removing spatial interference changes the solver's job completely:

- **No feasibility cliffs:** In 2D, moving one assembler by a tile can break an entire belt network and make the state invalid. With unbounded tracks, swapping two buildings never breaks anything—it just smoothly changes the distance costs.
- **Clean linear math:** $\vert{}x_i - x_j\vert{}$ is trivial to encode in a MILP or CP-SAT solver compared to 2D collision and planar routing constraints.

So it’s not truly 0D—it’s **1D without collision**. You still have a spatial dimension to optimize, you just never have to untangle spaghetti.

---

## Prompt 9

> lets say you wanted to make a simplified factorio so that you could try as hard as possible to make progress on the np hard parts of the problem in a way that would help you guide planning for full factorio speed runs. so the simplifications would be about dimensionality, not the science tree and production chains.

To build a simplified Factorio that actually guides real speedruns, you don't want 0D (which ignores space) or 1D (which invents fake linear puzzles). You want **Graph-Factorio**: a weighted node-and-edge model where 2D geometry is compressed into **calibrated costs, latencies, and capacities**, while the full tech tree and production chains remain 100% intact.

If you strip out space completely, a solver will "cheat"—for example, building 200 tiny, hyper-optimized micro-steps with zero belt cost or walking time. To make the output transfer back to a real seed, you preserve the **economic and temporal consequences** of 2D space without simulating the 2D grid.

### The 4 Dimensionality Simplifications

### 1. Replace the 2D map with a Seed-Derived Zone Graph

Instead of tiles, the world is a small graph of **Zones** pulled directly from your fixed seed: *Spawn, Iron Patch, Copper Patch, Coal, Stone, Water, Oil,* and *Main Base*.

- Edges between zones have a fixed distance $d$ (in tiles), taken from the real Euclidean/Manhattan distance on your seed.
- This immediately kills 2D pathfinding and collision avoidance while preserving the real geography of your map.

### 2. Replace 2D Packing with a "Blueprint Logistics Tax"

You don't place individual inserters, power poles, or internal belts. Instead, every production building you add to a zone automatically charges a **fractional logistics tax** calibrated from real speedrun blueprints:

- *Example:* Building 1 Stone Furnace doesn't just cost 5 stone—it costs `5 stone + 2 yellow belts + 2 inserters + 0.15 power poles + 1.5 seconds of engineer placement time`.
- This forces the solver to respect the true iron/copper/time cost of scaling up a factory block without having to solve 2D tile packing.

### 3. Replace Planar Belt Routing with Capacity-Limited Edges

To move items between two zones, the solver buys a **Transport Edge** of length $d$:

- **Upfront cost:** $d$ yellow belts (or pipes for fluids).
- **Throughput cap:** 15 items/sec per yellow belt edge (30 for red).
- **Transit latency:** Items take $d / 1.875$ seconds to arrive after the belt is placed.

This keeps the solver honest about real speedrun tradeoffs: *Is it faster to smelt at the iron patch or belt raw ore to the base? When does upgrading to red belts pay off?*

### 4. Model the Engineer as a Two-Pipeline Graph Walker

In a real speedrun, the primary bottleneck shifts over time—from raw resources, to hand-crafting speed, to physical placement speed, and finally back to resources once construction bots unlock. You capture this cleanly without 2D movement:

- The engineer occupies one Zone at a time and takes $d / v$ seconds to walk along an edge.
- **Pipeline 1 (Physical):** Walking, hand-mining, placing buildings, or manually carrying a stack of items between zones (hand-feeding).
- **Pipeline 2 (Parallel):** The hand-crafting queue, which runs continuously even while walking.
- Once **Construction Bots** are researched, the engineer's placement-speed bottleneck relaxes to bot throughput.

### What NP-Hard Problems You Can Now Actually Solve

By compressing 2D geometry into a weighted graph + logistics tax, the state space shrinks by orders of magnitude. You can now throw **time-discretized MILP (e.g., Gurobi/SCIP)**, **CP-SAT**, or **Evolutionary Algorithms** directly at the strategic NP-hard core:

- **The Reinvestment Curve:** Exactly how much iron to pour into miners/smelters vs. science at every 30-second interval, and the exact minute to stop expanding and drain all buffers into the rocket.
- **The Hand-Feed vs. Automate Threshold:** Discovering when it is mathematically faster for the engineer to walk 200 copper plates to a temporary lab than to pay the upfront iron cost of a 60-tile belt edge.
- **Tech & Upgrade Timing:** Proving whether rushing Steel Furnaces, Productivity Modules, or Construction Bots actually pays back its research and crafting cost before the rocket launches.

### Closing the Loop Back to Full Factorio

To make this a genuine planning tool rather than a toy, you run it in a **calibration loop**:

1. Run the Graph-Factorio solver to generate a macro timeline (e.g., *"At 18:00, pivot from 48 to 96 iron furnaces; start Blue Science at 24:30"*).
2. Build those exact blocks in real Factorio (or a TAS sandbox) and measure their *actual* belt/pole overhead and human/TAS placement time.
3. Plug those measured numbers back into your **Blueprint Logistics Tax** and re-solve.

For a concrete look at how speedrunners structure these early-game jumpstart blocks and material splits in practice, see [Factorio Space Age Optimized Speedrun Jumpstarts](https://www.youtube.com/watch?v=aENa-jc19nA), which showcases the exact kind of tight, pre-calculated early builds you would use to calibrate your simplified model's logistics tax.

---

## Prompt 10

> probably we could bootstrap these taxes by analyzing an existing tas? this seems to be state of the art - https://www.youtube.com/watch?v=fkmRd5uJoKI but i'm not sure if zaspar shared the actual tas script - is it available online?

As of now, **Zaspar's 57:21 TAS script does not appear to be publicly posted on GitHub or the Factorio Mod Portal**—the best place to get it is the **Steelaxe Discord server** [1.1.3, 1.2.1].

### Where Zaspar's 57:21 TAS stands

- **No public repo or mod page yet:** In the description of [Factorio Any% Tool-Assisted Speedrun in 57:21](https://www.youtube.com/watch?v=fkmRd5uJoKI), Zaspar links to the toolchain ([`theis999/Factorio-TAS-Generator`](https://github.com/theis999/Factorio-TAS-Generator)) rather than the run's step file [2.3.1]. In his [r/factorio FAQ](https://www.reddit.com/r/factorio/comments/1rtsdca/toolassisted_speedrun_for_factorio_finishes_the/) for the run, he answered *"Can I run the TAS locally?"* with *"Yes! Check the mod portal page (TODO: make the mod portal page...)"* [2.2.1]—and no Mod Portal upload has surfaced since.
- **How to actually get it:** In that same FAQ, he directs anyone wanting to inspect or build on Factorio TASes to the dedicated TAS channel in the **Steelaxe Discord** (`discord.gg/antielitz`) [1.2.1].
- **Version caveat (1.1.92 vs. 2.0):** The 57:21 run was built on **Factorio 1.1.92** [[00:00](https://www.youtube.com/watch?v=fkmRd5uJoKI&t=0)] and still uses pre-2.0 recipes like Rocket Control Units [1.1.3]. If you're planning for Factorio 2.0+, the late-game bill of materials will differ.

### Public TAS scripts you can parse right now

Because **Factorio TAS Generator (FTG)** stores runs as a **CSV-like step list** (`Walk`, `Build`, `Put`, `Take`, `Craft`, `Mine`) before compiling them into a Lua mod [1.1.1, 1.1.3], any FTG-based run is trivial to parse into logistics taxes. Two public alternatives are available immediately:

- **[`vinaghost/FactorioToolAssistedSpeedrun`](https://github.com/vinaghost/FactorioToolAssistedSpeedrun) (Factorio 2.0):** An active Factorio 2.0 Any% TAS using the same FTG / `TAS_step_planner` ecosystem [3.1.3]. Even as a work-in-progress, its early- and mid-game step lists give you current 2.0 entity ratios.
- **[`gotyoke/Factorio-AnyPct-TAS`](https://github.com/gotyoke/Factorio-AnyPct-TAS) (Factorio 0.18):** A complete, open-source 1h 21m 20s Any% TAS containing over 35,000 scripted Lua tasks [1.1.2]. Older game version, but it covers a full rocket launch end-to-end [1.1.2].
- **Zaspar's Developer Commentary:** If you want the macro reasoning behind his 57:21 build order (like delaying brick paths until ~26 minutes due to stone starvation [1.1.3]), he also published a 90-minute walkthrough ([Factorio TAS in 57:21: Developer's Commentary](https://www.youtube.com/watch?v=tImNejO5g48)) [3.1.2, 3.1.5].

### One catch when bootstrapping taxes from a TAS

Extracting **material taxes** (belts, inserters, and poles per furnace or assembler) from a TAS step file is a strong baseline, because TAS layouts are ruthlessly material-efficient. However, two TAS-specific quirks will skew your **time and walking taxes** if you aren't careful:

1. **Zero-bot, superhuman hand-building:** FTG does not support construction bots [1.1.1], and a TAS places entities at tick-perfect speed while walking [1.1.2]. Your Graph-Factorio model would underestimate how much a human benefits from rushing bots, or overestimate how fast a human can lay down a 48-furnace stack.
2. **TAS-only movement tech:** Around [[26:21](https://www.youtube.com/watch?v=fkmRd5uJoKI&t=1581)] and [[27:55](https://www.youtube.com/watch?v=fkmRd5uJoKI&t=1675)], Zaspar uses a **conveyor-belt accelerator** ("zippering"—rapidly placing and replacing belts under the engineer's feet) to boost travel speed across long distances [2.2.2, 3.1.9]. If you calibrate your zone-to-zone edge travel speed from the TAS timestamps, you'll want to filter out those segments unless you're optimizing for a TAS rather than a human run.
