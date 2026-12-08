# Tastorio

A single Rust crate (`src/`, one `tastorio` binary; `./target/release/tastorio --help` lists commands) plus the Lua mods in `mods/` it runs inside Factorio. Test with `cargo test --all-targets` (keep it warning-free).

- [docs/brainstorming.md](docs/brainstorming.md) — Initial brainstorming conversation on computing/optimizing Factorio speedruns, tractability boundaries, simplified graph-based Factorio models, and bootstrapping logistics taxes from TAS runs.
- [docs/headless.md](docs/headless.md) — The locked Factorio resources (`tastorio resources`), running headless Factorio, the seed inspector, and how to control a character with no player. Read before writing mods or code that runs the game.
- [docs/tastorio.md](docs/tastorio.md) — The crate's modules: prototype lookups, the TAS plan IR, the offline validator, sites and blocks, the goal-agnostic sim and schedule search, goals such as Steel Axe%, exporting plans to runner mods, benchmarking by goal, and trace diffs. Read before writing, checking, or running plans.
- [docs/gotlap.md](docs/gotlap.md) — Read before working on the GOTLAP goal. Covers the production model, simulation margins, rail geometry, and headless calibration.
- [docs/generic-factory-planner.md](docs/generic-factory-planner.md) — Design for generalizing the micro planner with anonymous machine pools, `SetRecipe` / re-reciping, and a prototype-driven flow heuristic (`h_flow`) to replace hardcoded roles, build orders, and sizing tables.

## Workflow notes

- Whenever the user asks for a map exchange string, also copy it to the Windows clipboard via PowerShell piped on stdin (`powershell.exe -NoProfile -Command '$input | Set-Clipboard'`), since `>>>...<<<` would otherwise be parsed as redirection.
- Long-running optimizers, searches, and verification runs should stream live progress (`println!` per candidate or seed) so stalls or infinite loops are caught early; check in every ~60s on background runs to confirm they are still making forward progress. Use release builds for anything beyond unit tests.
- Keep search loops fast by using cheap travel approximations during exploration (`SimState::new(.., record_steps: false, fast_routing: true)`) and running exact A* routing only when replaying top finalists.
