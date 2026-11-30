# Steals 2: LIST_FAST / ASYNC_PRESENT / descriptor-table reuse

Branch: `perf/steals2` (from `perf/steals` @ `c7fa8d02`)  
Worktree: `upstream/wt-steals2`  
Device: Apple Silicon; Spotlight indexing disabled  
Binary sha16: `2634d8b442b317c6` (`target-steals2-arm/aarch64-apple-darwin/release/victory`)  
Harness: `T/opencode/arm-capture.sh` + world medians draws∈[3000,6000], wall&lt;500  
Bands: queued behind merge-offlock victory (`runs/steals2-bands.sh` → n≥4750)

## Quoted bottleneck (4705, SLOT_GROUP on integ/v3 tip)

CONFIRMED (n=1035):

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

---

## 1. Sibling `pr925` — LIST_FAST

**What:** Wine removes global `TEXTURES_AT`, per-draw host-texture locks/refcounts, and view-table reader contention from the recording path (list keeps host textures; `alias_source` looks before lock; scratch_view; table memo).

**Already present?** **Partial.** Native already has `VICTORY_LIST_LOCAL` / `VICTORY_LOCK_BATCH` (pending roots, queued draws, Create*View mirror batches). `TEXTURES_AT` / `alias_source` / `draw.rs` list_copies are `#[cfg(windows)]` — N/A on arm64.

**Adaptation:** `VICTORY_LIST_FAST=1` — descriptor `VIEWS` uses `read_mostly` (per-thread reader slots) instead of one Mutex word every reader writes; `with_view` memos decoded views while their generation stands. Off by default. Test: `read_mostly::readers_see_whole_writes_only` (CONFIRMED ok).

**Band:** pending run `list_fast` (SLOT_GROUP=1 + LIST_FAST=1). Expectation: modest cut to `hold_list` / lock wait on Create*View; unlikely to move wall much (hold_submit ≈ 89 of lock_held 130).

**Moved the frame?** **BLOCKED** — band in flight.

---

## 2. Sibling `pr923` — ASYNC_PRESENT

**What:** `VICTORY_ASYNC_PRESENT=<n>` queues PresentX behind its frame's work and returns once ≤n frames are not yet prepared (DXGI MaximumFrameLatency). Pairs with `VICTORY_PRESENT_QUEUED`.

**Already present?** **No** ASYNC_PRESENT / PRESENT_QUEUED. Native `Title::present` drained held work (`pump` before and after). No separate `victory-submit` worker (`VICTORY_ASYNC_SUBMIT` is Wine).

**Adaptation:** `VICTORY_ASYNC_PRESENT=<n>` (1..=8) — queue present, return once ≤n Present actions remain waiting; timer / next submit pumps. `VICTORY_PRESENT_QUEUED=1` — wait until ≤1 present waiting. Off by default. Idle-escape after three 2 ms ticks if held behind title-only waits (sibling shape).

**Band:** pending run `async_present` (ASYNC_PRESENT=2). Win needs title CPU after PresentX overlapping timer pump; may not move wall if ExecuteCommandLists already did the prep on the title thread.

**Moved the frame?** **BLOCKED** — band in flight.

---

## 3. Sibling `pr896` — Belobug descriptor-table reuse

**What:** Root-slot bitmap + collision-checked `fresh_tables` reuse (Wine D3D12 `draw.rs`); their p95 549→403 ms.

**Already present?** **No** Belobug fresh_tables (windows `draw.rs`). Native remirrors title tables in place; `VICTORY_TABLE_CLEAN` / `VICTORY_SLOT_GROUP` already cut table_scan.

**Adaptation:** `VICTORY_TABLE_REUSE=1` — within one `NativeHost::execute`, skip remirroring a span covered by a span already remirrored (merge overlapping marks). Off by default. Test: `table_reuse_skips_covered_span` (CONFIRMED ok). Root-slot bitmap of twin/capped/snapshot is Wine-only; not ported.

**Band:** pending run `table_reuse`. With SLOT_GROUP already on, overlapping remirrors are rare — may not move mirrors/wall.

**Moved the frame?** **BLOCKED** — band in flight.

---

## 4. Sibling `pr924` — DEFER_RECORD

**What:** Title lists write calls down and translate at Close on a pool (`VICTORY_DEFER_RECORD=1`).

**Already present / cheap?** **Not cheap to port.** Native already records `Cmd`s into `NativeList` at the COM call and translates (remirror/prep/encode) at `ExecuteCommandLists` / held pump — the Wine “translate at Close” split does not map without a second recording IR. **BLOCKED** this pass (reported, not landed).

---

## Band table (fill when `steals2-bands` finishes)

All legs: `VICTORY_SLOT_GROUP=1` + switch under test. Binary `2634d8b442b317c6`.

| leg | run | n | wall | lock_held | execute | prep | gpu | mirrors | draws | timeouts | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| quoted 4705 | 4705 | 1035 | 226.3 | 129.8 | 88.7 | 19.6 | 28.4 | 83209 | 4418 | 7 | SLOT_GROUP only |
| tip baseline | ≥4750 | — | — | — | — | — | — | — | — | — | pending |
| LIST_FAST | | | | | | | | | | | pending |
| ASYNC_PRESENT=2 | | | | | | | | | | | pending |
| TABLE_REUSE | | | | | | | | | | | pending |
| all three | | | | | | | | | | | pending |

Picture: **ASSUMED** (no TRACE_PICTURE this pass; unit tests cover lock/reuse correctness).

## Which moved the frame?

| steal | moved frame? |
|---|---|
| LIST_FAST | **BLOCKED** (band pending); offline: maps to VIEWS contention only |
| ASYNC_PRESENT | **BLOCKED** (band pending); native has no submit worker |
| TABLE_REUSE | **BLOCKED** (band pending); may be no-op with SLOT_GROUP |
| DEFER_RECORD | **BLOCKED** — not cheap |

## Paste (quoted before)

```
BEFORE 4705 VICTORY_SLOT_GROUP=1 n=1035
  wall=226.3 lock_held=129.8 execute=88.7 prep=19.6 remirror=24.4 gpu=28.4
  table_scan=866.0 mirrors=83209.0 follow_skip=1744409.0 draws=4418.0 cmds=8804.0 timeouts=7
```
