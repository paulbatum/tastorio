# Headless Factorio

## Locked resources

`resources.lock.json` pins an exact Factorio version and the URL and sha256 of its Lua API archive and Linux headless build. `tastorio resources` (`src/resources.rs`) manages them under `resources/<version>/`:

- `sync [--only api|headless]` downloads (with `curl`, through the content-addressed cache `.cache/downloads/`), checks, and extracts both into `api/` and `headless/`, stamping each with its archive's sha256.
- `verify` checks the install against the lock offline, including that any dumps were generated from it.
- `dump --profile base|space-age` runs the headless build to write `derived/<profile>/write-data/script-output/data-raw-dump.json` (and prototype locale). The `base` dump is what `Prototypes` loads.
- `index` writes JSONL locator indexes to `indexes/`: every API symbol with its doc page, and every prototype in each dump.
- `lock VERSION` re-pins to another exact release using Wube's published checksums.

## Runs

`src/headless.rs` runs the locked headless Factorio in an isolated work directory: its own `config.ini`, `write-data/`, and `write-data/mods/` with only `base` plus the mod directories passed in. Saves land in `write-data/saves/`, and files from `helpers.write_file` in `write-data/script-output/`.

- `create_save` wraps `--create` (with `--map-gen-seed` / `--map-gen-settings`).
- `run_benchmark` wraps `--benchmark <save> --benchmark-ticks N`. The first `on_tick` fires at tick 0 of the loaded save. There is no console, RCON, or player, so mods drive everything from events.
- `run_mod_headless` runs a runner mod on a fresh map and parses its `trace.jsonl` into a `RunResult`.
- `inspect_seed` runs `mods/seed-inspector` on a fresh save and adds `resource_patches` and `nearest_water`. CLI: `tastorio inspect --seed N [--radius 128] [--out file.json] [--map-gen-settings FILE]`. The radius is a square half-width around spawn, written into the mod's `config.lua` in the isolated copy.

## Controlling a character without a player

`game.players` stays empty in `--create` and `--benchmark`. A character made with `surface.create_entity{name = "character", position = ..., force = "player"}` is fully controllable through its `LuaControl` members: `walking_state`, `begin_crafting`, `get_main_inventory`, `insert`, `can_reach_entity`, `teleport`, `picking_state`, and `mining_state`. `mods/tastorio-runner` relies on all of these.

Mining acts on the character's selected entity: call `character.update_selected_entity(position)` before setting `mining_state = {mining = true, position = position}`, or mining silently resets to false. A mined-out entity or completed tree ends the mining.
