# Wrong #3: TITLE serialises ~150 title threads on recording

Date: 2026-11-29  
Branch: `perf/lock-shard` (from `perf/wall` @ `5af3a6ca`)  
Worktree: `upstream/wt-lockshard`

## Evidence (quoted; not re-derived)

Quiet-ish world window from run **1000** (`draws≥1000`):

| window | n | lock_held | lock_wait | lock_takes |
|---|---:|---:|---:|---:|
| all world | 503 | **158.6** | **552.1** | ~20028 |
| quiet `gpu<120` | 79 | **157.4** | **569.2** | ~20154 |

Task quote (`lock_held 158` / `lock_wait 644`) is the same band; wait ≈ 3.5–4× held because many title threads queue on one mutex.

Storm frame (run 1000, `draws≥4000`, `lock_takes>18000`):

| site (tip lines) | n | wait ms | hold ms |
|---|---:|---:|---:|
| `dispatch` | 14491 | 1368 | 367 |
| `dispatch_mesh_from` | 11248 | 1195 | 506 |
| `mirror_ranges` | 10169 | 1030 | 66 |
| `execute_indirect` Dispatch | 2058 | 410 | 270 |

Prior negative (do not retry): parking TITLE across COM returns — runs **389–393** (`reports/lock-batch-drain.md`).

## What actually needs the global lock

`TitleList::segments` already documents the hard rule: shared host objects use non-atomic `Rc`, so clone/drop of Title-owned graphs must stay under TITLE (or become `Arc`).

| Recording call | Needs TITLE when | Why |
|---|---|---|
| First `Dispatch` / mesh / EI after a new pipeline (or targets) | always | `pipe()` reads/writes `Title.pipelines` / `console_pipes` and clones `Rc<ComputePso>` / render PSO onto the list |
| Warm `Dispatch` / mesh / EI Dispatch with PSO already on the list | **no** (this change) | List already holds the `Rc`; same pattern as bound-heap `root_table` under `with_plain_list` |
| `set_heaps`, clears, texture copies, `reset_list`, submit `segments()` | always | Clone/drop shared heap/texture/`NativeList` `Rc`s; submit snapshots require `_locked: &Title` |
| Cold `Create*View` mirror apply | always | Heap entry writes on `NativeHost` |
| HoldSync / HoldSubmit / timer pump | always | Shared maps + `host.execute` |

**Named negative (unchanged):** converting the whole recording/`NativeList` graph to `Arc` (heaps, textures, bindings, command `Rc`s) is required before *every* list COM can leave TITLE. Warm pipeline reuse is the slice that does not need that conversion.

## Change

After a TITLE resolve succeeds, remember on the list:

- `compute_key` — title pipeline whose compute PSO is on `NativeList`
- `graphics_bound` — `Draw` / `Mesh` + `TargetFormats`

Then `Dispatch`, warm `DispatchMesh` / mesh EI, and warm `ExecuteIndirect(Dispatch)` record under the list mutex only (`VICTORY_LIST_LOCAL`, default on). Cleared on `SetPipelineState` key change, `OMSetRenderTargets`, refused binds, and list reset. Diagnostics that need Title maps (`TRACE_PASSES` / `TRACE_FLOW` / `TRACE_RECORD_WRITERS` / `DEBUG_FILL_INPUT`) keep the TITLE path. No cross-COM TITLE park.

## Unit tests

`native::glue::lock_batch_tests::warm_dispatch_records_without_title_after_first_bind` — first dispatch takes TITLE; next 32 take none. Existing `singular_ops_do_not_park_title_across_calls` still holds (null PSO → every call still takes TITLE).

## Whole-frame measure

**BLOCKED** at write time: shared `game.lock` held (foreign `victory` PID; load1 ≈ 10). Re-queue when quiet:

- Quarantine: `pgrep -x cargo` empty, no foreign victory, `lockf -k …/game.lock`
- `VICTORY_PASSES_PER_BUFFER=8`, `VICTORY_TRACE_FRAME_TIME=1`, budget as wall tip
- Bar: world quiet medians — `lock_wait` down, wall down or flat, `draws`/`cmds`/`dispatches`/`passes_c` unchanged, present pixel-identical vs prior same-pose dump

## Status

- **CONFIRMED:** storm take sites; Rc/`segments` constraint; warm list-local dispatch/mesh/EI Dispatch shipped; unit test added.
- **ASSUMED:** warm reuse cuts most of the ~14k+11k+2k recording takes on storm frames; `lock_wait` follows.
- **BLOCKED:** quiet-box after numbers + pixel — game.lock busy.
