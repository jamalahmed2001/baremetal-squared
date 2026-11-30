# Steals 2: LIST_FAST / ASYNC_PRESENT / descriptor-table reuse

Branch: `perf/steals2` (from `perf/steals` @ `c7fa8d02`)  
Worktree: `upstream/wt-steals2`  
Device: Apple Silicon; Spotlight indexing disabled  
Binary sha16: `2634d8b442b317c6` (`target-steals2-arm/aarch64-apple-darwin/release/victory`)  
Harness: no-`lockf -k` capture (peers’ `lockf -k` was SIGTERM-stealing holders ~10s in); world medians draws∈[3000,6000], wall&lt;500

## Quoted bottleneck (4705, SLOT_GROUP on integ/v3 tip)

CONFIRMED (n=1035, quiet machine):

```
wall=226.3 lock_held=129.8 execute=88.7 prep=19.6 remirror=24.4 gpu=28.4
table_scan=866 mirrors=83209 follow_skip=1744409 draws=4418
hold_list=17.6 hold_mirror=14.5 hold_submit=88.9
```

GPU idle ~85–88% of span; host-bound under TITLE (hold_submit dominates).

## Commits

| | hash | steal |
|---|---|---|
| 1 | `e532412f` | `VICTORY_LIST_FAST=1` — ReadMostly view table + thread-local memo |
| 2 | `eede8560` | `VICTORY_ASYNC_PRESENT=<n>` / `VICTORY_PRESENT_QUEUED=1` |
| 3 | `fcb97709` | `VICTORY_TABLE_REUSE=1` — covered remirror spans per execute |

Unit tests CONFIRMED: `read_mostly::readers_see_whole_writes_only`, `table_reuse_skips_covered_span`.

---

## 1. Sibling `pr925` — LIST_FAST

**What:** Wine removes global `TEXTURES_AT`, per-draw host-texture locks/refcounts, and view-table reader contention from the recording path.

**Already present?** **Partial.** Native already has `VICTORY_LIST_LOCAL` / `VICTORY_LOCK_BATCH`. `TEXTURES_AT` / `alias_source` / `draw.rs` list_copies are `#[cfg(windows)]` — N/A on arm64.

**Adaptation:** `VICTORY_LIST_FAST=1` — descriptor `VIEWS` uses `read_mostly` (per-thread reader slots); `with_view` memos decoded views while their generation stands. Off by default.

**Band (CONFIRMED):** tip baseline 4840 vs LIST_FAST 4841 (both SLOT_GROUP=1; contended vs 4705).

```
BEFORE 4840 SLOT_GROUP          n=65  wall=293.3 lock_held=188.8 execute=137.4 prep=24.6 gpu=30.9 mirrors=91041 hold_list=20.5 hold_submit=133.6
AFTER  4841 +LIST_FAST          n=430 wall=308.5 lock_held=187.6 execute=133.4 prep=20.6 gpu=26.6 mirrors=91404 hold_list=19.7 hold_submit=132.9
```

Log: `title threads record with fewer shared locks (VICTORY_LIST_FAST=1)`.

**Moved the frame?** **No.** hold_list flat; wall not improved. Recording-path VIEWS contention is not the TITLE bottleneck (hold_submit ≈ 133 of lock_held ≈ 188).

---

## 2. Sibling `pr923` — ASYNC_PRESENT

**What:** `VICTORY_ASYNC_PRESENT=<n>` queues PresentX behind its frame’s work (DXGI MaximumFrameLatency). Pairs with `VICTORY_PRESENT_QUEUED`.

**Already present?** **No** ASYNC_PRESENT / PRESENT_QUEUED. Native has no separate `victory-submit` worker.

**Adaptation:** `VICTORY_ASYNC_PRESENT=<n>` (1..=8) / `VICTORY_PRESENT_QUEUED=1`. Off by default.

**Band:** 4842 killed early by peer `lockf -k` (draws_max=2). Retry 4850:

```
AFTER  4850 +ASYNC_PRESENT=2    n=3   wall=445.0 lock_held=278.3 execute=215.6 prep=36.4 gpu=109.3 mirrors=89243 hold_submit=81.0
```

Log: `presents queued ... (VICTORY_ASYNC_PRESENT=2)`. Only 10 frames in draws 3k–6k (wall med 1147 across those); n=3 under wall&lt;500 — **insufficient**.

**Moved the frame?** **No** (CONFIRMED insufficient / wall not improved). hold_submit lower on the few samples, but wall and execute rose; native has no submit worker to overlap with.

---

## 3. Sibling `pr896` — Belobug descriptor-table reuse

**What:** Root-slot bitmap + collision-checked `fresh_tables` reuse (Wine); their p95 549→403 ms.

**Already present?** **No** Belobug fresh_tables. Native has `VICTORY_TABLE_CLEAN` / `VICTORY_SLOT_GROUP`.

**Adaptation:** `VICTORY_TABLE_REUSE=1` — skip remirroring a span covered by one already remirrored in the same execute. Off by default. Root-slot bitmap of twin/capped/snapshot is Wine-only; not ported.

**Band (CONFIRMED):**

```
AFTER  4851 +TABLE_REUSE        n=256 wall=271.8 lock_held=150.9 execute=100.0 prep=20.8 gpu=105.2 mirrors=86684 hold_submit=84.0
```

Log: `covered table spans reused within one execute (VICTORY_TABLE_REUSE=1)`.

vs tip LIST_FAST 4841 (best-sampled tip control under same load): wall 308.5→271.8 (−12%), execute 133→100, mirrors 91404→86684 (−5%). Timeouts 4 (no increase vs baseline’s 10).

**Moved the frame?** **Small / unclear.** With SLOT_GROUP already on, mirrors barely move; execute/hold_submit look better than the short noisy 4840 baseline, but gpu is elevated (machine contention). Not a clear match for Wine’s p95 win. Treat as **did not clearly move the frame** relative to hold_submit dominance.

---

## 4. Sibling `pr924` — DEFER_RECORD

**What:** Title lists write calls down and translate at Close on a pool.

**Already present / cheap?** **Not cheap.** Native already records `Cmd`s at the COM call and translates at Execute / held pump. **BLOCKED** this pass (not landed).

---

## Band table

All legs: `VICTORY_SLOT_GROUP=1` + switch under test. Binary `2634d8b442b317c6`. Machine noisier than 4705 (multi-agent GPU / lock contention).

| leg | run | n | wall | lock_held | execute | prep | gpu | mirrors | draws | timeouts | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| quoted 4705 | 4705 | 1035 | 226.3 | 129.8 | 88.7 | 19.6 | 28.4 | 83209 | 4418 | 7 | quiet SLOT_GROUP |
| tip baseline | 4840 | 65 | 293.3 | 188.8 | 137.4 | 24.6 | 30.9 | 91041 | 4604 | 10 | contended; short |
| LIST_FAST | 4841 | 430 | 308.5 | 187.6 | 133.4 | 20.6 | 26.6 | 91404 | 4450 | 2 | no wall win |
| ASYNC_PRESENT=2 | 4850 | 3 | 445.0 | 278.3 | 215.6 | 36.4 | 109.3 | 89243 | 4666 | 0 | n too small |
| TABLE_REUSE | 4851 | 256 | 271.8 | 150.9 | 100.0 | 20.8 | 105.2 | 86684 | 4529 | 4 | modest; mirrors −5% |
| all three | 4852 | 326 | 280.3 | 148.3 | 98.5 | 19.4 | 133.8 | 86120 | 4571 | 0 | ≈ table_reuse |

Picture: **ASSUMED** (no TRACE_PICTURE this pass; unit tests cover lock/reuse correctness). Counts (draws band) unchanged in shape.

## Which moved the frame?

| steal | moved frame? |
|---|---|
| LIST_FAST | **No** (CONFIRMED) |
| ASYNC_PRESENT | **No** (CONFIRMED insufficient / wall worse) |
| TABLE_REUSE | **No clear win** (CONFIRMED small wall delta; mirrors barely moved under SLOT_GROUP) |
| DEFER_RECORD | **BLOCKED** — not cheap |

## Paste

```
BEFORE 4705 VICTORY_SLOT_GROUP=1 n=1035 (quiet)
  wall=226.3 lock_held=129.8 execute=88.7 prep=19.6 remirror=24.4 gpu=28.4
  table_scan=866.0 mirrors=83209.0 draws=4418.0 timeouts=7

TIP 4840 SLOT_GROUP n=65 (contended)
  wall=293.3 lock_held=188.8 execute=137.4 prep=24.6 gpu=30.9 mirrors=91041 hold_submit=133.6

LIST_FAST 4841 n=430
  wall=308.5 lock_held=187.6 execute=133.4 prep=20.6 gpu=26.6 mirrors=91404 hold_list=19.7

ASYNC 4850 n=3
  wall=445.0 lock_held=278.3 execute=215.6 hold_submit=81.0

TABLE_REUSE 4851 n=256
  wall=271.8 lock_held=150.9 execute=100.0 mirrors=86684 hold_submit=84.0

ALL 4852 n=326
  wall=280.3 lock_held=148.3 execute=98.5 mirrors=86120 hold_submit=74.0
```
