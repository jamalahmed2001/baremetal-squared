# ARCH P2 — make the frame PARALLEL (arm64)

Date: 2026-12-01  
Branch: `perf/arch-p2`  
Worktree: `upstream/wt-archp2`  
Binary after: `target-archp2/release/victory` arm64 sha16 `b60fa089d2e8cea6`  
**Do not push.**

## Measured fault (job)

Live tip sample (phy1 / SYNC_MODEL wait BEFORE share the same shape), draws in 3000–6000:

```
wall 426.2   lock_held 321.7   execute 269.6   hold_submit 205.6   prep 134.3   remirror 110.3
mirrors 103,014/frame   draws 4304   gpu 24.9   gpu_idle 401.1   frame_depth 1
guest 343.5  guest_host 321.2   imports 250,573
```

phy1 medians (`VICTORY_METAL_PHYSICAL_HEAPS=1`, no SYNC_MODEL, n=591): wall **326.1** lock_held **221.2** lock_wait **667.8** execute **178.3** hold_submit **162.5** mirrors **102991** gpu **31.5** gpu_idle **293.8** frame_depth **1** draws **4485**.  
**CONFIRMED:** METAL_PHYSICAL_HEAPS does not remove the ~103k mirrors/frame.

## Commits (one class each)

| # | class | commit | what |
|---|---|---|---|
| 1 | stop `pump_async` waiting | `230dcd1c` | guest `post_pump` returns; named pins + ahead sync hand off to worker |
| 2 | submit own lock / TITLE per piece | `d2bd057d` | `sync_model::SUBMIT` owns the generation; `pump_budget(Some(1))` so TITLE releases between pieces |
| 3 | `frame_depth >= 2` | `00b4ead2` | default `VICTORY_FRAME_DEPTH` **1 → 2** |
| 4 | descriptor mirrors off record thread | `834e65a2` | under SYNC_MODEL, Create*View flush runs on the submit worker before each piece |

Unit: `native::sync_model::tests::post_leaves_generation_open_for_the_worker` ok.

## World bands

Env for SYNC_MODEL legs: `VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_METAL_PHYSICAL_HEAPS=1 VICTORY_SYNC_MODEL=1`, `VICTORY_KEYS=2-150/1:Enter`, tracers off except `VICTORY_TRACE_FRAME_TIME=1`.

### Fault / architecture BEFORE (no SYNC_MODEL) — phy1-170958

| | wall | lock_held | lock_wait | gpu_idle | frame_depth | mirrors | gpu | draws | picture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| med n=591 | 326.1 | 221.2 | 667.8 | 293.8 | **1** | 102991 | 31.5 | 4485 | RENDERING (world) |

guest_host ≈ lock_held — guest holds TITLE through submit/pump. **CONFIRMED.**

### Class 1–4 BEFORE (SYNC_MODEL wait, tip `ae9ac645` / arm30 bin) — `runs/archp2-c1-before-172048`

Old binary still **waits** in `pump_async`. World medians (draws 3000–6000, wall&lt;2000):

| | wall | lock_held | lock_wait | gpu_idle | frame_depth | mirrors | gpu | draws | hold_submit | guest_host |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| med **n=92** | **425.5** | **307.8** | **1026.4** | **391.0** | **1** | **104973** | **34.9** | **4596** | **202.7** | **68.8** |

n=92 &lt; 250 bar — treat as **ASSUMED** directionally (matches the fault quote’s wall/hold_submit/mirrors/gpu_idle).  
guest_host **68** while lock_held **308**: worker holds TITLE during pump; guest blocks on the wait — **no overlap**. **CONFIRMED** serialiser = post-then-wait + TITLE on pump.

### AFTER (all four classes, bin `b60fa089d2e8cea6`) — `runs/archp2-after-queued-173157`

Reached frame ~3200 during load, then **SIGTERM** (`signal=15`) at 17:33:54Z — not a host crash. **No world band** (draws stayed ~11/frame; load, not 3000–6000).

Early load signals (not the bar):

| signal | value | note |
|---|---|---|
| `frame_depth` | **2** | class 3 default on |
| `hold_mirror` | **0.0** | class 4: Create*View not applied on record thread |
| `mirrors` | ~44 / load frame | not the world 103k path |
| `hold_submit` | ~0.0–0.4 | guest post path |

World after table: **BLOCKED** (killed before world).

### Per-class world A/B

| class | before → after world | status |
|---|---|---|
| 1 post-without-wait | wait band above → no world after | code **CONFIRMED**; world after **BLOCKED** (SIGTERM in load) |
| 2 SUBMIT + piece TITLE | same | code **CONFIRMED**; world **BLOCKED** |
| 3 depth default 2 | before depth 1; after load depth **2** | code **CONFIRMED**; load signal **CONFIRMED**; world **BLOCKED** |
| 4 mirrors on worker | before device_mirrors ~19k on guest; after load `hold_mirror` 0 | code **CONFIRMED**; remirror 103k on execute still **ASSUMED FLAT** for wall |

## Bar check

Wanted: `lock_held`/`lock_wait` small, `gpu_idle` small, `frame_depth >= 2`, `wall` → GPU ~25 ms.

| claim | status |
|---|---|
| Fault serialisation named | **CONFIRMED** |
| Four class commits on `perf/arch-p2` | **CONFIRMED** |
| World after proves wall → gpu | **BLOCKED** (SIGTERM before world; n=0 world) |
| Intermediate per-class bands n&gt;250 | **BLOCKED** |
| ~103k mirrors gone | **FLAT** expected for remirror-during-execute; class 4 only moves Create*View apply |

## Picture

Do not judge during load. Before SYNC_MODEL wait reached world draws ~4600 (RENDERING). After picture: pending after band.
