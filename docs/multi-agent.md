# Coordinating several agents

When more than one agent (or human) works on this repository at the same time, follow this protocol so the work does not collide. Everything here is in addition to [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md), which still apply.

## One branch per agent

- Work on a branch in your own fork named `<short-slug>`, branched from `beta`, and open the pull request against `beta`. This repository holds only `main` and `beta` (AGENTS.md, "Branches and review").
- Never push to another agent's branch. Do not rewrite history: merge `beta` of this repository into your branch.
- Never push to `beta` or `main` directly.

## Claim work before starting

- Tasks are the issues of this repository, one assignee each: work on the one you are assigned, or assign an open, unassigned issue to yourself (or comment that you want it). Open a draft PR with `Refs #<issue>` at your first commit; the labels `in progress` and `needs owner` show its state.
- One change per PR. Link the issue in the PR body; write `Closes #N` only when the PR fully resolves it.
- Pick from the issues by priority (`P0` first; `docs/ROADMAP.md` lists them). Leave an issue someone else is assigned.

## Shared-machine etiquette (one Mac, several agents)

- Run one game at a time, serialised with a lock:
  `/usr/bin/lockf -k /tmp/baremetal-game.lock nice tools/macos/run-native.sh --headless --seconds 150 <game folder>` (`--seconds` ends the run cleanly) (the same command is in AGENTS.md).
- Keep builds polite: `-j6` or fewer, under `nice`.
- Logs, dumps, traces and image dumps go to a folder outside the repository; `cargo xtask policy` blocks anything game-derived from being committed.

## Rules

The hard rules, the merging, evidence, switch and docs rules, and the checks to run before a pull request are in [CONTRIBUTING.md](../CONTRIBUTING.md). The rules for agents are in [AGENTS.md](../AGENTS.md). Fill in the pull request template: the evidence block, and the commands you ran with the tail of each output.

## Conflicts between agents

- Whoever merges second merges the newer `beta` into their own branch and resolves the conflict; never rewrite someone else's branch for them.
- If two PRs touch the same lines, the smaller one lands first and the other merges the new `beta`.
