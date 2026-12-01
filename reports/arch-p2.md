# ARCH P2 — make the frame PARALLEL (arm64)

Date: 2026-12-01  
Branch: `perf/arch-p2` tip `cca93834`+  
Worktree: `upstream/wt-archp2`  
Binary after: `target-archp2/release/victory` arm64 sha16 `b60fa089d2e8cea6`  
**Do not push.**

## Measured fault (job)

Exact sample from phy1 live log (and SYNC_MODEL-wait before band), draws 3000–6000:

```
wall 426.2   lock_held 321.7   execute 269.6   hold_submit 205.6   prep 134.3   remirror 110.3
mirrors 103,014/frame   draws 4304   gpu 24.9   gpu_idle 401.1   frame_depth 1
guest 343.5  guest_host 321.2   imports 250,573
```

phy1 medians (`METAL_PHYSICAL_HEAPS=1`, no SYNC_MODEL, n=591): wall **326.1** lock_held **221.2** mirrors **102991** gpu_idle **293.8** frame_depth **1**.  
**CONFIRMED:** PHYSICAL heaps do not remove ~103k mirrors/frame.

## Commits (one class each)

| # | class | commit | what |
|---|---|---|---|
| 1 | stop `pump_async` waiting | `230dcd1c` | guest `post_pump` returns; named + ahead hand off to worker |
| 2 | submit own lock / TITLE per piece | `d2bd057d` | `sync_model::SUBMIT`; `pump_budget(Some(1))` — TITLE between pieces |
| 3 | `frame_depth >= 2` | `00b4ead2` | default `VICTORY_FRAME_DEPTH` **1 → 2** |
| 4 | mirrors off record thread | `834e65a2` | under SYNC_MODEL, Create*View flush on submit worker before each piece |

Unit: `post_leaves_generation_open_for_the_worker` ok.

## World bands

Env: `VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_METAL_PHYSICAL_HEAPS=1 VICTORY_SYNC_MODEL=1`, keys `2-150/1:Enter`, tracers off except frame_time. draws 3000–6000, wall&lt;2000.

### BEFORE — SYNC_MODEL **wait** (tip `ae9ac645` arm30 bin) — `runs/archp2-c1-before-172048`

| n | wall | lock_held | lock_wait | hold_submit | prep | remirror | mirrors | gpu | gpu_idle | frame_depth | draws | guest_host | hold_mirror | picture |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **92** | **425.5** | **307.8** | **1026** | **202.7** | 138.0 | 118.2 | **104973** | 34.9 | **391** | **1** | 4596 | 68.8 | 21.0 | RENDERING |

n=92 &lt; 250 — direction matches the fault quote (wall/hold_submit/mirrors/gpu_idle). guest_host≪lock_held: worker holds TITLE while guest waits. **CONFIRMED** serialiser.

### AFTER — all four classes — `runs/archp2-after-173423`

| n | wall | lock_held | lock_wait | hold_submit | prep | remirror | mirrors | gpu | gpu_idle | frame_depth | draws | guest_host | hold_mirror | picture |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **432** | **388.1** | **240.9** | **983.5** | **21.6** | 133.2 | 115.2 | **108849** | 104.6 | **282.1** | **2** | 4589 | 207.2 | 5.9 | RENDERING |

### Delta (after − before)

| | wall | lock_held | lock_wait | hold_submit | mirrors | gpu | gpu_idle | frame_depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Δ | **−37** | **−67** | −42 | **−181** | **+4k FLAT** | +70 | **−109** | **1 → 2** |

## Per class

| class | world before → after | verdict |
|---|---|---|
| 1 post without wait | hold_submit 203 → 22; guest no longer blocks on pump | **CONFIRMED** (hold_submit) |
| 2 SUBMIT + piece TITLE | lock_held 308 → 241; overlap partial | **CONFIRMED** partial; lock_wait still ~1s |
| 3 depth default 2 | frame_depth 1 → **2** | **CONFIRMED** |
| 4 mirrors on worker | hold_mirror 21 → 6; mirrors **FLAT** ~105k→109k | device apply moved **CONFIRMED**; remirror count **FLAT** |

## Bar

Wanted: `lock_held`/`lock_wait` small, `gpu_idle` small, `frame_depth >= 2`, `wall` → GPU ~25 ms.

| | status |
|---|---|
| `frame_depth >= 2` | **CONFIRMED** |
| `hold_submit` small | **CONFIRMED** (22 ms) |
| `lock_held` / `lock_wait` small | **not met** (241 / 984) |
| `gpu_idle` small | **not met** (282) |
| `wall` → gpu ~25 | **not met** (wall 388, gpu 105) |
| mirrors 103k gone | **FLAT** — remirror-during-execute still owns it |

**Honest:** wall improved (~9%) but is **not** GPU-bound. Remaining serialiser is remirror/prep under TITLE during execute (~115 ms remirror, ~109k mirrors) plus lock_wait.

## Picture

World draws ~4589 — RENDERING. Not judged during load.
