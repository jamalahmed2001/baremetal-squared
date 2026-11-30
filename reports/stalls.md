# Multi-second stalls (run 1250 shapes)

Date: 2026-11-29  
Branch: `perf/stalls` (from `integ/consolidated` @ `6009971f` = perf/wall + hostfp2 + lock + prologue)  
Worktree: `upstream/wt-stalls`  
Binary (Shape 2): `target-stalls-arm/aarch64-apple-darwin/release/victory` sha16=`4a2e98a6f1a9e964`  
Commits: `97623091` (Shape 1), `c4eb9826` (Shape 2)

Quoted baselines (not re-measured): **1250** (below); **1030** wall 268 host 158 gpu 100.

## Shape names (from run 1250's own site lines)

### Shape 1 — take storm (draw-heavy)

Frames with `draws` 3k–7k and `lock_takes` 11k–26k. Sites from `frame lock takes:`:

| site | role | example n (wall 11085 / 8318) |
|---|---|---:|
| `glue.rs:2811` | `dispatch` | 5,670 / 4,409 |
| `glue.rs:2897` | `dispatch_mesh_from` | 3,894 / 6,601 |
| `glue.rs:4274` | `execute_indirect` Dispatch | 1,881 / 1,844 |
| `glue.rs:4355` | `execute_indirect` Draw | 570 / 872 |
| `glue.rs:3881` | `dispatch_threads` | 1,685 / 496 |
| `glue.rs:4473` | `set_heaps` | 372 / 375 |
| `glue.rs:4177` / `:4218` | `draw` / `draw_indexed` | hundreds |

Cause: one TITLE take per COM return. Existing run coalescing only shares a take **inside** one call stack and must not park across a COM return (runs 389–393).

Also on these frames: large `hold_sync` / `remirror` / `prep` (e.g. wall 11085 `hold_sync=9138`, wall 8318 `remirror=5495`) — Shape 2 work stacked on the storm.

### Shape 2 — long HoldSync (light draws)

Frames with `draws` ~9 and `lock_takes` ~300–400 (not a storm). Sites:

| site | role | example (wall 10026) |
|---|---|---|
| `glue.rs:811` | `submit` → `sync_apply_bookkeep` (HoldSync) | n=53 wait≈5 ms **hold=8752 ms** |
| `glue.rs:4960` | `reset_list` waiting on TITLE | n=8 wait=187 ms |
| `host@0x102cbe4fc` | slid host `ExecuteCommandLists` → `glue::submit` | n=2 total **9915 ms** (≈5 s × 2) |

Who holds TITLE for seconds: **`HoldSync`** inside `glue::submit` (`ExecuteCommandLists`), dominated by the `for batch in batches(jobs) { sync_apply_bookkeep }` loop. `max_hold` 312–2.6 s per take; the multi-second wall is the **sum** of many HoldSync takes plus guest import wait. Prefer existing build-under / do-after (`sync_jobs`, `run_offlock`, `HoldSync` split) — CPU uploads already offlock; residual was **GPU blit encode** (`upload_texture_runs` + `flush_texture_uploads`) under TITLE.

## Change (Shape 1) — `97623091`

Under `VICTORY_LOCK_BATCH` (default on): queue `dispatch` / `dispatch_threads` / `dispatch_mesh_from` / `ExecuteIndirect` Dispatch+Draw / `draw` / `draw_indexed` / `set_heaps`; flush every 64 or on the next non-queued list / submit / Close / Reset take. No TITLE park across a COM return.

## Change (Shape 2) — `c4eb9826`

`sync_apply_bookkeep` stamps CPU levels **and** GPU run plans into `PendingUploads` only (no encode/flush under HoldSync). `glue::submit` releases TITLE, sets `BLOCK_TITLE_PUMP`, then `PendingUploads::run_offlock` (GPU blit + CPU `replaceRegion`). Same build-under / do-after as CPU uploads and offlock probes. Submit `ORDER` still serializes the offlock window.

## Unit tests

`native::glue::lock_batch_tests` release `--test-threads=1`: **13 ok**.  
`sync_apply_bookkeep_then_offlock_upload_fills_texture` + `sync_apply_bookkeep_then_offlock_gpu_plan_fills_texture`: **ok**.

## Measure (run 1710)

Queued on shared `game.lock` with load1 gate `< 4` (daemon queue pid in `runs/1710/queue.pid`). Env: `VICTORY_COUNT_GREEN=1`, `VICTORY_PASSES_PER_BUFFER=8`, `VICTORY_TRACE_FRAME_TIME=1`, `VICTORY_FRAME_DUMP=f250`. Score: `runs/1710/score.py`.

Cadence bar: frames with wall `>40 ms` / `>500 ms` in pre-story and prologue go **down**; counts unchanged; f250 pixel-identical.

| | before (1250 log score) | after (1710) |
|---|---|---|
| stalls `wall>1s` | **17** | *BLOCKED — quiet GO* |
| max wall | **11,085 ms** | *BLOCKED* |
| all `>40 ms` / `>500 ms` | **118** / **27** | *BLOCKED* |
| pre~40% `>40` / `>500` | **3** / **1** | *BLOCKED* |
| mid~40–80% `>40` / `>500` | **31** / **6** | *BLOCKED* |
| Shape2 light `hold_sync≥100` | **42** (max 8873 ms) | *BLOCKED* |
| load1 at GO | (1250 integ) | never reached (fleet load 5–26; foreign victory held lock) |

Pixel: `VICTORY_FRAME_DUMP=f250` → `dumps/stalls-1710/f250` (not yet).

**BLOCKED exact:** through ~00:01Z queue stayed on `BUSY cargo/victory` / `LOAD load1>4` while flicker/pipeline/storepatch agents rotated the shared lock. Queue left running (PPID 1); fill this table when `GO`+`DONE` land.

## Verdict

| Item | Status |
|---|---|
| Shape 1 named (dispatch take storm) | CONFIRMED (1250 site lines) |
| Shape 2 named (HoldSync / `glue::submit` / `host@` = ExecuteCommandLists) | CONFIRMED |
| LOCK_BATCH list-op queue + tests | CONFIRMED (`97623091`) |
| HoldSync GPU upload offlock + tests | CONFIRMED (`c4eb9826`; offlock CPU+GPU tests + lock_batch 13 ok) |
| Quiet-box cadence miss / stall count | **BLOCKED** (run 1710 queued; no quiet GO yet) |
| Pixel-identical | **BLOCKED** (same) |
