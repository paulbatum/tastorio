# Getting on track like a pro

The objective is to place a locomotive. The domain in `src/goals/gotlap.rs` searches factory sizes and build orders, then schedules expansion and service trips. Wreck loot, mining, and burner smelters fund a steam power block. Labs start on hand-crafted red science. Hand-fed assemblers make red and green science and engine units (and any other assembler recipe the planner picks), while a stone furnace row smelts steel for the engines, rail and locomotive. The character crafts green science ingredients, gears and the final rolling stock. Research runs in the order automation, logistic-science-pack, steel-processing, logistics, engine, logistics-2, railway.

## Search

`optimize_gotlap_schedule` runs `micro::optimize` in `src/goals/gotlap/micro.rs`. For every macro candidate it searches Split 1 on the micro engine (`GotlapSplit1`, see [macro-micro-planner.md](macro-micro-planner.md)): spawn until steam power, cell 0's poles, the starting labs and ten red science packs are in place and the research queue is set. Split 1 runs once per iron-goal variant (`IRON_GOALS`, set by a leading `SetIronGoal` action), and each candidate and variant shares a `SharedCutoff`. The handoff requires held stone and wood for every later expansion and drilled opening smelters. The boiler's fuel chest starts with at least `MIN_CHEST_COAL` coal and post-power service tops it up.

The post-power search (Split 2, `GotlapSplit2` in `src/goals/gotlap/post_micro.rs`) then runs from each Split-1 frontier seed on its own, since its outcome barely tracks the Split-1 tick. The layout's assembler pads are anonymous (`PadKind` in `src/goals/gotlap/layout.rs`): Split 2 places assemblers without a recipe and its `SetRecipe` action picks one from the assembler recipes of the `src/flow.rs` graph that still have flow demand. It targets only the first unassigned assembler of the nearest cell, or else that cell's first emptied assembler whose recipe has no demand left (re-reciping), and the search key counts assemblers as a recipe multiset. The config's red, green and engine assembler counts bound each recipe: an idle assembler is set at once to the most critical unlocked recipe under its bound, with any recipe `h_flow` rates better offered beside it; a pad whose bounded recipe is still locked waits for it, and other idle assemblers are offered only recipes that lower `h_flow`. The legacy macro schedule tags the crafters it installs with fixed roles instead. The macro opening's own schedule for the same config joins the finalists as an incumbent. Micro actions become `Task::Micro` tasks, so `search::replay`, plan export and `trace-diff --goal gotlap` handle the joined schedule like any other. Micro schedules set `runner_bounds` and `pad_estimated_walks` on their first action; exact replay then keeps to the walk times search planned.

## Simulator guarantees

| Invariant | Implementation |
| --- | --- |
| I1. Every spend is covered by the character’s real inventory. | Strict crafting in `src/sim/mod.rs` deducts ingredients when queued, delays leftover credit, and waits for pending intermediates near completion. Takes credit a lower bound on production. |
| I2. A machine take finds output. | `Crafter::credit` in `src/sim/factory.rs` uses the slow craft time and `TAKE_MARGIN`. A take-all can also collect output ahead of the simulated clock. Later takes must account for that surplus. |
| I3. Each put fits the real inventory slot. | `Crafter::max_load`, lab stock accounting, and split smelter fuel accounting bound what could still occupy each slot. |
| I4. Recipe use follows its research unlock. | `ResearchModel` tracks progress and individual labs’ stocks. `unlock_tick` adds `RESEARCH_GATE_MARGIN` to predicted lab completion. Trigger technologies have their own completion ticks. |
| I5. Electric machines can work at nominal speed. | `PowerState` bounds installed load by `LOAD_LIMIT` and charges committed work against prepaid coal at `COAL_KJ_LO`. |
| I6. Real inventory fits the character. | `SimConfig::GOTLAP.slot_limit` reserves spare slots for differences between credited and collected output. |

## Rail placement

`find_rail_site` in `src/blocks.rs` reserves two adjacent straight rail segments on the same axis. Their centres have odd integer coordinates and are two tiles apart. The locomotive faces along that axis with its centre halfway between them. The stand must reach all three placements while remaining outside the locomotive footprint. Rails remain walkable during replay.

## Headless calibration

Use the same seed, map settings, and beam width for the plan and its trace. For example, run `tastorio trace-diff --goal gotlap --seed 346705522 --map-gen-settings plans/any-percent-map-gen.json --save-trace /tmp/gotlap.jsonl --json /tmp/gotlap-report.json`. Reuse the recorded run with `--trace` when inspecting the same plan.

Check that the trace ends with reason `goal` and zero warnings and errors. The research gates table gives slack in ticks, computed as simulated completion plus `RESEARCH_GATE_MARGIN` minus real completion. Look for at least 60 ticks of slack per tech, total drift within 2%, and single-step drift at most 300 ticks. Queued-intermediate waits should consume at most 2% of the run. Inspect the first divergent step and its task before adjusting the corresponding margin in `src/sim/factory.rs` or `src/sim/mod.rs`. Recheck the corpus after a change. Reduce the research margin only when all default seeds retain at least 120 ticks of slack.
