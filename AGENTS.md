# Tastorio

- [docs/brainstorming.md](docs/brainstorming.md) — Initial brainstorming conversation on computing/optimizing Factorio speedruns, tractability boundaries, simplified graph-based Factorio models, and bootstrapping logistics taxes from TAS runs.
- [docs/headless.md](docs/headless.md) — Running headless Factorio from Python (`tools/headless.py`), the seed inspector, and how to control a character with no player. Read before writing mods or tools that run the game.
- [docs/tastorio.md](docs/tastorio.md) — The `tastorio` package: prototype lookups, the TAS plan IR, the offline plan validator, and exporting plans to the `tastorio-runner` mod and running them headless. Read before writing, checking, or running plans.

## Workflow notes

- Whenever the user asks for a map exchange string, also copy it to the Windows clipboard via PowerShell piped on stdin (`powershell.exe -NoProfile -Command '$input | Set-Clipboard'`), since `>>>...<<<` would otherwise be parsed as redirection.
