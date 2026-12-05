# Headless runner

`tools/headless.py` runs the locked headless Factorio (see `resources.lock.json`) in an isolated work directory: its own `config.ini`, `write-data/`, and `write-data/mods/` with only `base` plus the mod directories passed in. Saves land in `write-data/saves/`, and files from `helpers.write_file` in `write-data/script-output/`.

- `create_save` wraps `--create` (with `--map-gen-seed` / `--map-gen-settings`).
- `run_benchmark` wraps `--benchmark <save> --benchmark-ticks N`. The first `on_tick` fires at tick 0 of the loaded save. There is no console, RCON, or player, so mods drive everything from events.
- `inspect_seed` runs `mods/seed-inspector` on a fresh save and adds `resource_patches` and `nearest_water`. CLI: `uv run python -m tools.headless inspect --seed N [--radius 128] [--out file.json]`. The radius is a square half-width around spawn, written into the mod's `config.lua` in the isolated copy.

## Controlling a character without a player

`game.players` stays empty in `--create` and `--benchmark`. A character made with `surface.create_entity{name = "character", position = ..., force = "player"}` is fully controllable through its `LuaControl` members: `walking_state`, `begin_crafting`, `get_main_inventory`, `insert`, `can_reach_entity`, `teleport`, `picking_state`, and `mining_state`. `tests/mods/character-probe` exercises all of these.

Mining acts on the character's selected entity: call `character.update_selected_entity(position)` before setting `mining_state = {mining = true, position = position}`, or mining silently resets to false. A mined-out entity or completed tree ends the mining.
