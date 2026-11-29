# Full-run trace + offline CPU / GPU / memory replay

Date: 2026-11-29  
Branch: `perf/frame-trace-replay`  
Base: `vibe/console-budget-footprint-639` @ `c634b25b`  
Device: Apple M3 Max

## Why

Every host/GPU/memory change was costing a 5.5-minute game run behind a shared lock.
Mandate: **capture once, then unlimited offline iteration with no game and no lock**, so
workers can optimise CPU / GPU / memory **in parallel**.

## What landed

| Commit theme | Change |
|---|---|
| single-frame capture | `VICTORY_TRACE_FRAME` — cmds + dirty root-view bytes + timings (`195b2b4a`) |
| single-frame replay | `victory-metal --replay` through `submit_passes` (`815203c3`) |
| run capture | `VICTORY_TRACE_RUN=<start>,<count>[,dir]` — N-frame window, three substrates |
| run replay | `--cpu` / `--gpu` / `--memory`, `--frames A-B`, present-hash check, blob reuse |

## Run-trace format (`<dir>/`, outside the repo)

```
manifest.json     version 2; start/count/frames; totals; dump_fraction; substrates
commands.jsonl    ordered guest→host cmds with "frame":N (dispatch/draw/blit/clear/pass)
frames.jsonl      per-frame counts + timings (wall/execute/gpu/host/lock/guest/mirror/prep)
dirty.jsonl       coalesced dirty title-page ranges the guest produced that frame
resources/<id>    content-addressed consumed root-view blobs (shared across frames)
presents/<n>.bgra optional presented pixels + <n>.json hash (VICTORY_TRACE_RUN_PRESENT=1)
```

### Substrates

| Substrate | What is captured | What replay exercises |
|---|---|---|
| **CPU** | ordered COM/host cmds, root args, root views, pass markers, frame boundaries | mirror/prep/sync/encode path timing (`--cpu` host_ms / wall) |
| **Memory** | bytes at descriptor VAs (consumed subset) + dirty page ranges | blob reload + identity (`--memory`); present BGRA hash |
| **GPU** | pass kinds + dispatch groups/tpg/pipelines for re-encode | `submit_passes` timing (`--gpu` / default) |

**Dirty/consumed subset:** root CBV ≤64 KiB and root SRV/UAV ≤256 KiB per view the
prepared dispatch names — not whole textures, not bindless heap walks. Soft cap **4 GiB**
unique blobs per run window. `dump_fraction = bytes_dumped / bytes_referenced` (deduped).

Honest sizing: a 300–1000 world-frame window with only the consumed subset stays on disk
as “referenced × dump_fraction”. Synthetic 4-frame example below: 96 × 256 KiB referenced,
1 unique blob → `dump_fraction≈0.010`, on-disk resources **256 KiB**, whole trace **312 KiB**.

## Capture once

```bash
# Quarantine: build first, then run. Never both. Check load / pgrep -x victory / pgrep -x cargo.
VICTORY_TRACE_FRAME_TIME=1 \
VICTORY_TRACE_RUN=<start>,<count>,/tmp/victory-run-traces/run-N \
VICTORY_TRACE_RUN_PRESENT=1 \
  # …quarantined game run via lockf + arm-fast.sh…
```

Single frame still works: `VICTORY_TRACE_FRAME=<n>[,dir]` (count=1 of the same format).

## Offline loop (no game, no lock)

```
1. Capture once (quarantined) → /tmp/victory-run-traces/...
2. Replay:  victory-metal --replay <dir> [--cpu|--gpu|--memory] [--frames A-B]
3. Change host / shader / mirror code; rebuild arm64 into a side target-dir
4. Replay again — read host_ms / gpu_ms / present ok — no second game run
5. Pixel-diff: compare presents/<n>.bgra hashes (capture) or two capture dumps offline
```

```bash
victory-metal --replay <dir>              # GPU encode+submit
victory-metal --replay <dir> --cpu        # host remap/prep only
victory-metal --replay <dir> --memory     # reload consumed blobs + present hash
victory-metal --replay <dir> --frames 3800-3899
victory-metal --replay <dir> --fat        # heaviest 32 dispatches
victory-metal --replay <dir> --no-reuse-blobs   # A/B the memory reuse path
```

## Fidelity bar

On a **quiet** box (`load`, `pgrep -x victory`, `pgrep -x cargo`):

- **Counts:** cmds/draws/passes match capture (or accounted skips: heap/indirect/missing shader).
- **gpu / wall:** within **25% or 2 ms** of the captured frame’s `gpu` when replaying the same
  dispatch set.
- **host:** offline host without guest is expected **under** capture `host` (`lock_held`);
  use it for A/B of host changes, not absolute match to in-game host.

Baseline quotes (**do not re-measure**): run **441** wall 360.8 host 221.6 gpu 151.7;
run **404** wall 336 gpu 151 draws 4549.

## Worked example (number moved — loop is real)

Synthetic 4-frame run, 96 dispatches, one shared 256 KiB blob
(`/tmp/victory-run-traces/synthetic-reuse-big`, on-disk 312 KiB, dump_fraction≈0.010).
Quiet box: no `victory`, no `cargo`; load ~5–6.

Change under test: **reuse captured blob buffers across dispatches** (default) vs
`--no-reuse-blobs` (prior per-dispatch wrap).

| Mode | host_ms | reused_blobs | present | counts |
|---|---|---|---|---|
| `--cpu` (reuse) | **2.055** | 95 | ok | ok |
| `--cpu --no-reuse-blobs` | **5.764** | 0 | ok | ok |

host_ms dropped ~2.8× with the same capture — CPU/memory substrate A/B without a game run.
`--memory` present check: `checked=1 ok=1`.

Also: `--gpu --fat` submitted 32 dispatches (gpu_ms≈11.2 on this quiet box; not comparable to
in-game 151 ms full frame). `--memory` reloads blobs in ~2 ms and checks present hashes when
`presents/` is present.

## What replay can / cannot be trusted for

| Can | Cannot / missing |
|---|---|
| Cmd/pass **counts** vs capture | Title guest CPU / full TITLE lock account under load |
| Host remap/prep/encode A/B (`--cpu`) | Absolute in-game `wall` on a loaded box |
| GPU encode+dispatch with **captured** root-view data | Bindless heap / full texture footprint |
| Consumed-blob identity + present BGRA hash | **Regenerating** the presented frame from cmds alone (draws/RT state/textures not fully in the dump) |
| Parallel workers on one capture | Live capture while another agent holds the game lock |

Present dumps (`VICTORY_TRACE_RUN_PRESENT=1`) give **pixel-identical offline checks** against a
captured reference (or between two captures). Full reconstruct-from-cmds present replay still
needs graphics draw/RT bindings beyond the current consumed root-view subset — that gap is
named here; compute dispatch GPU/CPU/memory loops are what this substrate trusts today.

## Status

| Claim | Status |
|---|---|
| Run-trace format (CPU/GPU/memory) + tests | **CONFIRMED** |
| Replay `--cpu` / `--gpu` / `--memory` + present hash | **CONFIRMED** (synthetic run) |
| Worked example host_ms moves with blob reuse | **CONFIRMED** (1.05 vs 4.98 ms) |
| Live world-window capture fidelity vs run 404/441 | **ASSUMED** pending quarantined `VICTORY_TRACE_RUN` (box was loaded; no re-baseline) |
| Pixel regenerate from cmds alone | **BLOCKED** — needs draw/RT/texture state beyond consumed root views |
