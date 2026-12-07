---
name: cli-delegation
description: >-
  How to invoke Claude Code (`claude -p`) and Codex (`codex exec`) non-interactively
  for delegated tasks, including dynamic workflows (`ultracode`), approval modes,
  and parallel-worker execution gotchas.
---

# CLI Agent Delegation (`claude` & `codex`)

## Claude Code (`claude -p`)

- **Standard task:**
  `claude -p --model <alias> --permission-mode auto --settings '{"env":{"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS":"0"}}' --output-format json "<prompt>"`
- **Background wait ceiling:** Always pass `--settings '{"env":{"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS":"0"}}'` in `-p` mode (both standard tasks and `ultracode`); otherwise Claude stops any background subagent/workflow it spawns after 10 minutes.
- **Read-only task:** add `--tools Read,Glob,Grep`.
- **Dynamic workflows (`ultracode`):**
  - Enable with `--effort ultracode` (accepted by the CLI even if omitted from `--help`).
- **Non-interactive lifecycle:** `-p` mode does not accept mid-run follow-up messages—stopping a run requires killing the process. Live transcripts are written under `~/.claude/projects/<repo-slug>/*.jsonl`.

## Codex (`codex exec`)

- **Standard task:**
  `codex exec -m <model> --approve-for-me -C <repo> "<prompt>"`

## Shared Execution Gotchas

- **No `git stash` in shared working trees:** When multiple workers share one working tree (instead of separate worktrees), running `git stash` / `git stash pop` in one worker briefly hides sibling workers' uncommitted edits and can clobber concurrent writes.
- **Avoid `pgrep -f` inside delegated tasks:** Non-interactive prompts live in the parent CLI process's `argv`, so `pgrep -f "<subcommand>"` matches the parent `claude`/`codex` process itself and can loop indefinitely.

## Delegating from Antigravity (`agy`)

- **Sandbox:** Run `claude` and `codex` with `BypassSandbox: true` directly (both require network access and binaries under `~/.local/bin`).
- **Auto-approval-friendly command shape:** Invoke `claude` or `codex` as a standalone command—do not chain prep commands (`&&`), pipes (`|`), or `VAR=val` shell prefixes. Run workspace prep checks (`git status`, `ls`) as separate sandboxed calls, and pass env vars to Claude via `--settings '{"env":{...}}'`.
