---
name: sprite-dev
description: >-
  Orchestrate CPU- and memory-intensive Tastorio work (builds, tests, benchmarks,
  headless Factorio runs, and delegated Claude Code sessions) on a Fly.io Sprite
  from the user's local machine, then hand off mods and map exchange strings to
  Windows Factorio. Activate when the user says "use sprites", "run on sprite",
  "offload to sprite", or asks to drive a Sprite-based dev session. Only for
  agents running locally; do not activate when already running inside a Sprite.
---

# Sprite-Based Development (`fly sprites`)

Split work cleanly between local and the Fly.io Sprite:
- **Local (you):** planning, code review, git sync, and Windows handoff (installing exported mods and copying map exchange strings to the Windows clipboard).
- **Sprite:** `cargo build --release`, `cargo test`, `tastorio bench`, `steel-axe` / `gotlap` solves, headless Factorio verification, and delegated `claude -p` coding turns.

Sprites auto-sleep when idle ($0 idle burn) and wake in under a second on any `fly sprites exec` call.

## Session start: sync check

Before running builds, benchmarks, or delegating work on the Sprite, check whether local and Sprite are on the same commit:

```sh
git status -sb && git rev-parse --short HEAD
fly sprites exec -- bash -c 'cd ~/tastorio && git fetch -q && git status -sb && git rev-parse --short HEAD'
```

- If the Sprite is clean and behind `origin/main`, fast-forward it (`git -C /home/sprite/tastorio pull --ff-only`) and rebuild (`cargo build --release`) if Rust sources changed.
- If local has unpushed commits that the Sprite needs, ask the user before pushing (or transfer specific files if they don't want to push yet).
- If the Sprite has uncommitted changes or unpushed commits, report them before pulling or overwriting.

## Invocation basics

- **Sandbox:** run `fly` and `./scripts/sprite-install.py` with `BypassSandbox: true` (they need network access, `~/.fly`, `/mnt/c/...`, or `powershell.exe`).
- **Target Sprite:** the repo's `.sprite` file (set via `fly sprites use -o <org> <name>`, gitignored) selects the default org and Sprite for all `fly sprites` commands. Check with `fly sprites info` or override with `-o <org> -s <name>`.
- **Remote repo path:** `/home/sprite/tastorio` (release binary: `/home/sprite/tastorio/target/release/tastorio`).
- **Clean output vs shell PATH:**
  - For `tastorio` commands, invoke the binary directly (`fly sprites exec -- /home/sprite/tastorio/target/release/tastorio ...`) to avoid `.bashrc` warnings on stdout/stderr.
  - For shell commands needing `cargo`, `gh`, or `claude`, prepend mise/local shims:
    `export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"`

## Running commands & delegating to Claude

- **Build / test / solve / benchmark:**
  ```sh
  fly sprites exec -- bash -c 'export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"; cd ~/tastorio && cargo test --all-targets --release'
  fly sprites exec -- /home/sprite/tastorio/target/release/tastorio bench --goal steel-axe --seeds default --no-archive
  ```
- **Delegate a coding task to Claude Code on the Sprite:**
  ```sh
  fly sprites exec -- bash -c 'export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"; cd ~/tastorio && claude -p --permission-mode auto --settings '\''{"env":{"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS":"0"}}'\'' "<prompt>"'
  ```
  Always include `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` in `-p` mode so background subagents/workflows aren't killed at 10 minutes. See `.agents/skills/cli-delegation/SKILL.md` for `--model`, `--effort ultracode`, `--output-format json`, and read-only `--tools`.
- **Long-running or unattended jobs (surviving laptop sleep/disconnect):**
  Sprites auto-pause after ~30s whenever there is no active inbound HTTP request, no detachable session writing `stdout`, and no active **Tasks API** lease. Plain `tmux` with output redirected to a file does **not** prevent auto-pause, and `sprite-env services` auto-restart on boot/wake but also do not keep a Sprite awake.
  To run an unattended job inside `tmux` without the Sprite pausing mid-run, acquire a **Tasks API** lease over `/.sprite/api.sock` via `sprite-env curl` with a self-renewing background heartbeat inside the Sprite (and release it on exit with `trap` so the Sprite returns to sleep when done):
  ```sh
  # Inside the tmux script (runs 100% autonomously on the Sprite):
  (while true; do
    sprite-env curl -s -X DELETE http://localhost/v1/tasks/work >/dev/null 2>&1
    sprite-env curl -s -X POST http://localhost/v1/tasks -H "Content-Type: application/json" -d '{"name":"work","expire":"3600s"}' >/dev/null
    sleep 1800
  done) &
  HB_PID=$!
  trap 'kill $HB_PID 2>/dev/null; sprite-env curl -s -X DELETE http://localhost/v1/tasks/work >/dev/null 2>&1' EXIT
  ```
  List active leases with `sprite-env curl -s http://localhost/v1/tasks`.

## Installing a Sprite plan in Windows Factorio

Never rebuild Rust or re-solve locally just to test a plan in Windows Factorio. Have the Sprite write `plan.json` (e.g. `--out /tmp/plan.json`), then run one local command:

```sh
./scripts/sprite-install.py /tmp/plan.json
```

This pulls the plan JSON from the Sprite, installs `tastorio-run` into Windows Factorio (`mods/` + `mod-list.json`), and pipes the Sprite's `tastorio exchange` output directly into the Windows clipboard via PowerShell without passing the exchange string through agent context.

- Pass `--remote-export` when `src/exporter.rs` or `mods/ftg-runner/` was edited on the Sprite and not yet synced/rebuilt locally (exports the `.zip` on the Sprite and installs it directly).
- Pass `--print` only if the user explicitly asks to see the exchange string in chat.

## Checkpoints, file transfer, and git sync

- **Checkpoints** (~1s full-filesystem snapshot; use only for environment/OS/toolchain changes, not normal code development — git handles code):
  ```sh
  fly sprites checkpoint create --comment "<reason>"
  fly sprites checkpoint list
  fly sprites restore --yes <version>
  ```
- **File transfer:** `fly sprites file pull <remote> <local>` and `fly sprites file push <local> <remote>`.
- **Git sync:** commit & push from the Sprite when a change is ready, then `git pull` locally. Do not push unless the user asks.
