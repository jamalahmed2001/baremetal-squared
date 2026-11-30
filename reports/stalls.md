# Title wait stalls (import `WaitForSingleObject`)

Date: 2026-11-30  
Branch: `fix/title-wait-stalls`  
Worktree: `upstream/wt-stalls`  
Commits: `d87b797a` (counter), `f80a5128` (report)  
Binary: `target-stalls-arm/aarch64-apple-darwin/release/victory` sha16=`2de5486389484e64`

## Symptom (CONFIRMED, 4016)

First 2000 `frame time` lines:

| metric | value |
|---|---|
| frames >60 ms | **50 (2.5%)** |
| worst wall | **2808 ms** |
| hitch `import` median / max | **7017 / 128309 ms** |
| hitch `import_max` median / max | **223 / 2808 ms** |
| hitch guest / gpu / lock_held med | **89 / 1.1 / 21 ms** |
| hitch `present` / `drawable` | **0** |
| hitch `fence_polls` | **0** on 49/50 |

Hottest import: `KERNEL32.dll!WaitForSingleObject`. GPU idle while blocked → same shape as later `kIOGPUCommandBufferCallbackErrorTimeout`.

## Counter (CONFIRMED `d87b797a`)

`VICTORY_TRACE_FRAME_TIME=1` emits `frame waits:` ranking `kind/timeout/{got|to}` for every finished `WaitForSingleObject`.  
`fence_event` = handle currently registered with `SetEventOnCompletion`.  
Test: `frame_time::tests::wait_sites_rank_by_elapsed`.

## Hitch kind (CONFIRMED, run 4025 partial — killed ~8 s / 79 frames)

On hitch frames (`wall>60`):

| bucket | role on worst hitch (wall 2761) |
|---|---|
| **`event/tinf/got`** | **n=5293 ms=15295 max=1524** — dominant |
| **`sem/tinf/got`** | n=7098 ms=1755 max=1124 |
| `sem/t1/to` | n=93 — 1 ms poll timeouts (background) |
| **`fence_event/*`** | **0 / 2 hitch lines** |

So the title is blocked on ordinary `CreateEventW` / `CreateSemaphoreW` objects with `INFINITE` (and some 1 ms semaphore polls), **not** on fence `SetEventOnCompletion` waiters, and not on a polled `Event::wait` implementation (Condvar park).

Also ruled out from 4016: present/drawable, `fence_wait`/`fence_poll` TITLE path, multi-second `lock_held`.

## What we still need

1. **Which** event/semaphore (create site / owner). Arm64 `caller_chain` is empty in this host; next counter should tag handles without guest frames (create seq + long-wait log, or host backtrace under a `VICTORY_*` switch).
2. Full quiet 240 s intro (4025/4026 were SIGKILL’d mid-run; no DONE; no new `.ips` — likely external `pkill -x victory` / fleet). Bar needs hitch rate + `import_max` after a fix.
3. World run for IOGPU timeout — only after intro hitch rate moves.

## Working hypothesis (ASSUMED)

Something signals job-pool events / semaphores late (or many waiters unblock in one burst, charging open `import_max` to that present). Not the Metal completed-value cell / timer fence poll path.

## Measure table

| | before (4016) | after (4025 counter-only, partial) |
|---|---|---|
| intro >60 ms / frames | **50 / 2000 (2.5%)** | 2 / 79 (same shape; run killed) |
| hitch `import_max` med/max | **223 / 2808** | 1006 / 1660 (n=2) |
| hitch `frame waits:` top | (none) | **`event/tinf/got`, `sem/tinf/got`** |
| `fence_event` on hitch | — | **absent** |
| IOGPU CB timeout | same bug shape | not measured |

## Verdict

| item | status |
|---|---|
| Hitch = host-import wait, not GPU/present | **CONFIRMED** |
| Wait kind on hitch = event/sem INFINITE, not fence_event | **CONFIRMED** (4025) |
| Attribution counter | **CONFIRMED** |
| Named create-site / late signaler | **BLOCKED** (need handle tag; arm64 no guest chain) |
| Fix + hitch rate / import_max down | pending |
| IOGPU timeout gone | pending |

## Runs

- 4016 baseline: `Native-Victory-arm64-recomp/runs/next-004016.log`
- 4025 counter prove (killed): `.../next-004025.log` — use for kind, not rate
- 4026 retry (killed): `.../next-004026.log`
