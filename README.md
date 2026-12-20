# Tastorio

A computational planner for Factorio speedruns. Instead of hand-scripting step-by-step TAS runs, Tastorio inspects a map seed's terrain, searches factory layouts and action schedules against a fast offline simulator built directly from Factorio's prototypes, and verifies the resulting plans end-to-end in headless Factorio.

## How it works

1. **Inspect** — Runs headless Factorio on a seed to dump resources, water, trees, rocks, cliffs, and crash-site wreckage.
2. **Search** — Plans site layouts and character/factory schedules on a conservative, tick-accurate simulator guided by a prototype-driven flow model.
3. **Validate & verify** — Checks plans offline against Factorio's prototypes and runs them in headless Factorio (with `trace-diff` to inspect sim-vs-game timing drift).
4. **Export** — Packages any plan as a Factorio mod, either for headless verification or GUI playback.

## Quick start

```sh
cargo build --release
./target/release/tastorio resources sync      # fetch the locked Factorio API docs and headless build
./target/release/tastorio resources dump --profile base
./target/release/tastorio --help              # list available goals and commands
```

To solve and verify a goal on a seed, or benchmark across the seed corpus:

```sh
./target/release/tastorio gotlap --seed 346705522 --map-gen-settings plans/any-percent-map-gen.json --verify
./target/release/tastorio bench --help
```

See [docs/brainstorming.md](docs/brainstorming.md) for the motivation behind the project, and [AGENTS.md](AGENTS.md) for an index of architecture docs.

## License & Attribution

Tastorio is licensed under the [MIT License](LICENSE).

The vendored Factorio TAS runner in [`mods/ftg-runner/`](mods/ftg-runner/) is adapted from [Factorio-TAS-Generator](https://github.com/theis999/Factorio-TAS-Generator) (MIT License, Copyright (c) 2022 MortenTobiasNielsen; see [`mods/ftg-runner/LICENSE`](mods/ftg-runner/LICENSE)) with minor compatibility fixes for Factorio 2.1. Tastorio's exported `steps.lua` and `variables.lua` formats also follow Factorio-TAS-Generator's conventions.
