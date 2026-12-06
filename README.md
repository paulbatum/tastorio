# Tastorio

Computational planning and optimization for Factorio speedruns: a Rust toolkit that searches Steel Axe% schedules, compiles them into TAS plans, validates them offline, and runs them in headless Factorio.

```sh
cargo build --release
./target/release/tastorio resources sync      # fetch the locked Factorio API docs and headless build
./target/release/tastorio resources dump --profile base
./target/release/tastorio steel-axe --seed 346705522 --map-gen-settings plans/any-percent-map-gen.json --verify
./target/release/tastorio --help              # every command
```

See [docs/brainstorming.md](docs/brainstorming.md) for the initial brainstorming notes.

## License & Attribution

Tastorio is licensed under the [MIT License](LICENSE).

The vendored Factorio TAS runner in [`mods/ftg-runner/`](mods/ftg-runner/) is adapted from [Factorio-TAS-Generator](https://github.com/theis999/Factorio-TAS-Generator) (MIT License, Copyright (c) 2022 MortenTobiasNielsen; see [`mods/ftg-runner/LICENSE`](mods/ftg-runner/LICENSE)) with minor compatibility fixes for Factorio 2.1. Tastorio's exported `steps.lua` and `variables.lua` formats also follow Factorio-TAS-Generator's conventions.
