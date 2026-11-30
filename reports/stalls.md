# Title wait stalls (import `WaitForSingleObject`)

Date: 2026-11-30  
Branch: `fix/title-wait-stalls`  
Worktree: `upstream/wt-stalls`  
Baseline log: `Native-Victory-arm64-recomp/runs/next-004016.log` (intro-fix + green pair)

## Symptom (CONFIRMED, 4016)

First 2000 `frame time` lines:

| metric | value |
|---|---|
| frames >60 ms | **50 (2.5%)** |
| worst wall | **2808 ms** |
| hitch `import` median / max | **7017 / 128309 ms** (summed over threads) |
| hitch `import_max` median / max | **223 / 2808 ms** |
| hitch guest / gpu / lock_held med | **89 / 1.1 / 21 ms** |
| hitch `present` / `drawable` | **0** |
| hitch `fence_polls` | **0** on 49/50 |

Hottest import on hitch frames: `KERNEL32.dll!WaitForSingleObject` (then `Sleep`). `import_max` matches `wall` on the worst frames → one wait call spans the hitch. GPU is idle (`gpu ~1 ms`); the crash-shaped `kIOGPUCommandBufferCallbackErrorTimeout` is the same starvation (no CBs while blocked).

## What it is not (CONFIRMED from 4016 + code)

| suspect | evidence |
|---|---|
| Drawable / present | `present=0 drawable=0` on hitches |
| `fence_wait` / `fence_poll` TITLE path | `fence_waits=0`, `fence_polls≈0`; timer_fences ~0 |
| `Event::wait` 1 ms poll | parks on Condvar (`victory-platform` macOS Event) |
| TITLE held for seconds | hitch `lock_held` median 21 ms |

## Counter (landed `d87b797a`)

Under `VICTORY_TRACE_FRAME_TIME=1`, each present emits `frame waits:` ranking up to eight
`WaitForSingleObject` buckets: `kind/timeout/{got|to}` with `n=`, `ms=`, `max=`.

Kinds: `fence_event` (handle registered with `SetEventOnCompletion`), `event`, `sem`,
`thread`, `mutex`, `timer`, `other`. Timeouts: `t0`, `t1`, `t2_16`, `t17_100`, `t101_1k`,
`t1k_plus`, `tinf`.

Unit test: `frame_time::tests::wait_sites_rank_by_elapsed`.

## Working hypothesis (ASSUMED until 4025 `frame waits:`)

Title blocked on a sync object our HLE signals late. Leading candidates after the counter:

1. **`fence_event`**: GPU `publish_cells` raises the completed-value cell, but
   `SetEventOnCompletion` waiters only wake on `fence::set` / `sync_host_changed`
   (timer refresh or `GetCompletedValue`). `timer_needed` ignores outstanding completion
   waiters (`held` / `requested` / `back` only).
2. **`sem` / job-pool events**: workers delayed; not a fence.
3. Short `t1` timeouts × high `n` (poll loop) vs one `tinf/got` spanning seconds.

## Measure (run 4025)

Queued on shared `game.lock` with load1 `< 8` then lockf. Env: `VICTORY_TRACE_FRAME_TIME=1`,
`VICTORY_PASSES_PER_BUFFER=8`, 240 s TERM. Binary:
`wt-stalls/target-stalls-arm/aarch64-apple-darwin/release/victory` @ `d87b797a`.
Log: `runs/next-004025.log`.

| | before (4016) | after (4025 counter-only) |
|---|---|---|
| intro >60 ms / 2000 | **50 (2.5%)** | *queued* |
| hitch `import_max` med/max | **223 / 2808** | *queued* |
| `frame waits:` on hitch | (none) | *queued* |
| IOGPU CB timeout (world) | (same bug shape) | not yet |

## Verdict so far

| item | status |
|---|---|
| Hitch = host-import wait, not GPU/present | **CONFIRMED** (4016) |
| Wait attribution counter | **CONFIRMED** (`d87b797a`) |
| Named object kind on hitch | **BLOCKED** (4025 not GO yet) |
| Fix + hitch rate / import_max down | pending kind |
| IOGPU timeout gone | pending world prove after fix |
