# Second host-lock pass

CPU work against `native-up`, with no Metal device or game run. Changes stay in
`baremetal-gpu`, `baremetal-metal`, and documentation. The coordinator must compare
identical world-frame windows before interpreting these microbenchmarks as FPS gains.

## Buffer mirrors and cache accounting

The host remembers its last pool mapping and buffer. A matching mapping generation
and containing range resolve without the pool mutex or a buffer hash lookup. Other
single-mapping views binary-search the existing immutable mapping snapshot. Views
crossing mappings, holes, spans, and host-owned buffers still use the established
resolver. Pool generations are published with release/acquire atomics after every
observer mutation; snapshot construction still takes the pool mutex. Releases clear
the remembered wrap and existing ownership. Unique slot stamps reuse their allocation.

Non-null raw buffer views resolved directly from a pool no longer retain decoded
backend snapshots. Nulls, images, samplers, spans/aliases with expensive validation,
and buffer views eligible for lazy typed promotion still use the cache.
Metal's same-allocation raw-buffer path writes only the three entry words. Fresh
slots share a weakly indexed ownership wrapper already held by other raw slots.
Reference counts still describe every slot; transitions still retain removed
allocations through reconciliation. `Heap::commit_set` is unchanged.

`BAREMETAL_TRACE_FRAME_TIME=1` adds:

- `miss_constant`, `miss_buffer`, `miss_typed`, `miss_image`, `miss_sampler`,
  `miss_null`, `miss_unknown`: decode-cache misses by kind.
- `miss_cold` (never cached), `miss_evicted` (capacity eviction), `miss_stale`
  (dependency invalidation), `miss_uncacheable` (raw-buffer bypass or no decodable
  view), `miss_disabled`: reasons for those misses. These are two marginal
  histograms over the same misses, not counts of backend entry writes.
- `cache_evictions`: snapshots discarded at the bound; `cache_entries_max`:
  maximum resident snapshot count in the interval; `cache_working`: distinct
  successfully cached/replayed records used in the title frame.
- `pool_last`, `pool_search`: successful remembered/binary-search pool resolutions;
  `buffer_fast`: same-allocation raw writes; `buffer_retained`: shared ownership
  reused for another slot.

The default snapshot bound remains 8,192. `BAREMETAL_MIRROR_CACHE_LIMIT=N` changes it
for a measured working set. No game trace here proves that live *cacheable* records
still exceed the bound after removing raw buffers. Compare `miss_evicted` with
`cache_working`, and size from that frame measurement. For the original buffer-miss
distribution, also run with `BAREMETAL_BUFFER_FAST=0`; otherwise those buffers appear
under `miss_uncacheable`. Exact eviction/stale attribution retains diagnostic record
keys for the run, but never their allocations; tracing off retains no such history.

## Clean tables

`(heap address, first entry, exclusive end)` identifies a clean table during one
`NativeHost::execute` preparation. Repeated checks compare its pool, resource, and
span epochs instead of reading title memory or walking entries. `table_clean`,
`table_scan`, and `table_entries_skipped` report the result.

Marks expire at every preparation boundary, including error returns. This is
necessary: the title copies descriptor records with plain stores, with no device
notification. Each submission's first use therefore scans the records again.
Descriptors used by submitted work must remain stable during its use, the same
descriptor-write exclusion required by the existing backend. Held queue segments
get separate preparation scopes.

Reported writes invalidate overlapping ranges; heap destruction invalidates every
range of that heap. Pool creation/remap/unmap/release, resource registration,
replacement/release/eviction, mip policy, depth-twin creation, and span replacement
invalidate dependency comparisons. A failed read or mirror does not establish a
clean mark. A dependency change *during* a scan, such as first twin creation, also
prevents marking that scan clean. Pending unrealized resources keep their existing
retry-on-resource-change behavior. Typed promotion is still done after remirroring.

CPU tests exercise range boundaries, disjoint writes, heap reuse, plain stores at
the next submission, mapping failures/recovery, resource changes, span refresh,
first twin creation during a scan, and the disabled path.

## Lock scope, texture probes, and timer

Each native `CopyDescriptors`/`CopyDescriptorsSimple` call mirrors all copied
destinations under one acquisition. `mirror_batches` counts batches and
`device_mirrors` still counts descriptors. `device_mirror` measures each batch's
whole duration including its one wait. Byte copies already run without `TITLE`.
Mirrors remain eager: heap-indexing shaders and auxiliary heap tables can observe
entries outside bound tables, so deferring arbitrary writes is not justified.

Pipeline/topology/viewport/scissor/blend/stencil/index/vertex setters (including
`IASetIndexBuffer`), non-table scalar root updates, and plain
buffer-copy/value-write/memory-wait (`Wait*ValueX`) recording use the list mutex
alone under `BAREMETAL_LIST_LOCAL`. On top of that, `BAREMETAL_LIST_BINDS_LOCAL`
(on unless `0`, and off when `BAREMETAL_LIST_LOCAL=0`) keeps `SetDescriptorHeaps`,
`Set*RootDescriptorTable`, scalar root overwrites of pending tables, list `Reset`,
and warm-cache draw/dispatch/indirect pipeline hits on the list mutex as well.
`list_local` counts these calls. Published heaps and pipelines wrap their `Title`-owned
`Rc` handles inside `Arc<TitleOwned<T>>` so worker threads only touch atomic `Arc`
refcounts; overwritten root tables, reset lists, and last-dropped wrappers move onto
`RETIRED` for drop under `TITLE`, eliminating `list_fallback`. Cold pipeline/heap
misses, render-target binds, clears, texture copies, list destruction, and fence
queries retain `TITLE`. Fence queries also perform completion/copy-back work.

Texture probes snapshot CPU metadata under `TITLE`, read/hash title memory outside
it, then apply only still-current results. Serial, last-upload hash, upload count,
and GPU ownership reject results invalidated during the unlocked interval.
`sync_probe` times the unlocked work; `probe_reads` counts reads and `probe_stale`
counts rejected results. The hot and blank working sets are capped at 1,024
snapshots each per submission, with the existing separate 2 ms budgets, minimum
32 visits, whole-read budgets, and round-robin continuation. With
`BAREMETAL_PROBE_PER_FRAME=1`, `Title::probe_jobs` shares one `2 * PROBE_BUDGET`
budget across all submissions of a presented frame (`Title::round_probe_budget`,
fed back from `read_probes` through `Title::apply_probes`) and caps post-budget
snapshots at `MIN_SYNC_HOT` (32), matching the locked reference path (#111).
Unvisited keys remain tracked by the background scanner; tracking is not discarded
to impose the work bound. Large sets can take additional submissions to visit. Whole
reads, hashing, and staging detile already ran outside `TITLE` and continue to do so.
Final Metal uploads and host bookkeeping still hold it. CPU tests compare probe
policy, reject release/replacement/upload/GPU-write races, and check bounded work,
per-frame budget sharing, and fairness.

Before unlocking, `TitleGuard` publishes whether held work, outstanding fence
signals, or copy-back work remain. Timer ticks with none of these obligations skip
`TITLE` (`timer_skipped`); `timer_ticks` still counts actual refreshes. Pending GPU
signals stay pending until completion is observed, and memory/fence waits continue
polling. A producer that arrives after an idle check is seen by the next tick.

## A/B switches

All changes default on. Each switch below set to `0` restores its reference path:

| Switch | Reference behavior |
| --- | --- |
| `BAREMETAL_BUFFER_FAST` | Original pool lookup, raw-buffer snapshots, Metal entry ownership path |
| `BAREMETAL_TABLE_CLEAN` | Scan every bound table at every remirror |
| `BAREMETAL_MIRROR_BATCH` | One acquisition per copied descriptor |
| `BAREMETAL_MIRROR_DEFER` | Eager `TITLE` acquisition on every device descriptor creation and copy |
| `BAREMETAL_TIMER_NONBLOCK` | Blocking `TITLE` acquisition on every timer tick |
| `BAREMETAL_LIST_LOCAL` | All list recording (including `IASetIndexBuffer` and `Wait*ValueX`) takes `TITLE` |
| `BAREMETAL_LIST_BINDS_LOCAL` | Root-table/heap binds, scalar overwrites of tables, list reset, and pipeline cache hits take `TITLE` (`IASetIndexBuffer`/`Wait*ValueX` still follow `BAREMETAL_LIST_LOCAL`, and the `Guessed::made` tuple key, `execute_indirect` diagnostic gating, `with_list_raw` target/clear/copy paths, single-pass `build_segments`, and batched `DREW` updates stay active) |
| `BAREMETAL_SYNC_PROBES_OFFLOCK` | Probe reads under `TITLE` |
| `BAREMETAL_TIMER_IDLE` | Every timer tick acquires `TITLE` |
| `BAREMETAL_MIRROR_CACHE` | Disable decoded snapshot replay, including typed snapshots |

Cache-off retains the independent pool, table, lock, and Metal optimizations; use
the other switches too when comparing with the original implementation.

## CPU measurements and validation

Offline release x86_64 under Rosetta (the host removed in #196), tracing off, median of seven samples, no GPU.
The recording backend verifies final entries and cannot measure Objective-C or
Metal residency cost.

| Benchmark | Before/reference | After | Unit |
| --- | ---: | ---: | --- |
| Repeated 16-entry table | 637.5 | 29.0 | ns/check |
| 50,000 distinct raw buffer records | 947.0 | 671.5 | ns/mirror, including fault-safe record read |
| Pool resolution + recording-backend write | 48.8 | 24.7 | ns/view |
| Existing 100,000-slot / 2,000-view ring, paired reference/fast | 190.5 | 231.9 | ns/mirror |

The first baseline was measured on starting HEAD `38806503`. The same-build
`BAREMETAL_TABLE_CLEAN=0` comparison is 658.7 versus 29.0 ns/check. The distinct
buffer benchmark compares reference and optimized paths in the same binary; both
share the atomic generation read and release-generation check.

The repeated-view ring **regresses about 22%** in paired runs (median of three
seven-sample runs per mode, alternating mode order). Its initial starting-HEAD
baseline was 184.4 ns/mirror; timing varied across the session, so the paired
reference is the more useful comparison. Direct raw mirrors no longer share the
cache's decode work and stamp across fresh slots. Reusing stamps in overwritten
slots helps those slots, but fresh slots still allocate a stamp. The distinct-view
path gains about 29%; the 45,000 game buffer mirrors' repeat distribution will
determine the net result. Use `BAREMETAL_BUFFER_FAST=0` for the coordinator's A/B run.
These measurements do not establish the game's miss distribution or gains for
lock batching, texture sync, or timer work.

Run CPU benchmarks using `cargo test -j4 --offline --release
-p baremetal-gpu native::host::mirror_tests -- --ignored
--nocapture --test-threads=1`. The real-Metal companion test
`raw_buffer_fast_path_matches_reference_ownership_and_residency` is compiled here
for the coordinator, along with the existing descriptor/residency regressions.

The required workspace clippy command currently fails on two existing
`collapsible_if` diagnostics in `baremetal-shader/src/emit/bitcode/execute.rs`
(lines 379 and 394). That crate is outside this task's editable scope. Strict
Windows-target clippy scoped to `baremetal-gpu` and `baremetal-metal` passes.

Validation completed offline with the pinned compiler already on PATH and the
local dependency cache (`CARGO_HOME=/tmp/baremetal-covered-cargo`, target directory
inside this tree): release x86_64 `baremetal` build; release x86_64 GPU/Metal test
compilation without execution; 69 selected CPU tests, including residency and
frame accounting; the 33 host mirror tests also with mirror cache, table clean,
and buffer fast paths disabled; three CPU benchmarks and the table-clean-off
comparison. No Metal-dependent test or game was run. Changes remain uncommitted.

## Following the title's pages only where they changed

`BAREMETAL_FOLLOW_CHANGED=0` makes following the title's pages under heap buffer views (`NativeHost::follow_title_pages`) walk every followed view again, as before. On by default it walks only the views over title ranges whose mappings changed since the last look, from the pool table's change log (`PoolTable::changed_since`, the last 16,384 changes); every view when the log does not reach back that far. A world heap follows ~800,000 views and the look ran ~5 times a frame (the pool table changes thousands of times a second while the world streams): ~65 ms a frame under the lock, ~25 ms with this.

## Deferred descriptor mirrors and non-blocking timer (#93, #182, #23)

`BAREMETAL_MIRROR_DEFER` (on unless `0`; `descriptor.rs`, `native/glue.rs`, `native/host.rs`) moves device descriptor creations (`Create*View`, `CreateSampler*`) and copies (`CopyDescriptorsSimple`, `CopyDescriptors`) off `TITLE`:

- **Captured realization on creation (`CreatedRealize`):** `descriptor::record` captures `[VIEW_TAG, i, generation]` (`record: [u8; 12]`) and `CreatedRealize` (`Nothing`, `Placed(address, res)`, or `Object(r)`) before releasing `VIEWS` and passes them directly to `glue::mirror_created`. Unlike #93's copy-only queue, a placed texture created in a CPU staging slot and immediately overwritten by another view before drain still realizes its `Placed(address, res)` at drain without re-reading the reused slot.
- **Zero-queue fast paths:** creations outside shader-visible heaps (`HEAPS`, now an `RwLock`) whose `CreatedRealize` is `Nothing` (CBVs, samplers, buffer views in CPU staging heaps — ~74% of all device descriptor calls in the world), non-heap sampler copies, and RTV/DSV copies (`kind` 2 or 3) need neither realization nor a host heap entry and return immediately without touching `DEFERRED` or `TITLE`.
- **Ordered batch drain (`drain_deferred`):** remaining creations and copies push `DeferredOp` entries to `DEFERRED` (`DEFERRED_ANY` maintained strictly under `DEFERRED`'s lock; `mirror_copied_ranges` reads freshly copied destination bytes via `read_unaligned` instead of per-slot `safe_read`, with an opportunistic `try_lock_kind` flush every 1,024 items past 4,096). Every `TITLE` acquisition (`lock()` and `try_lock_kind()`, including `submit`, `with_list`, `resource_released`, `heap_released`, `fence_poll`, and the timer) drains `DEFERRED` first under a fresh `begin_mirror_scope` (`prep_scope` bump), skipping heap-slot mirrors or overwritten copies whose current 12-byte record no longer matches. Tests keep `mirror_defer()` off unless `TEST_DEFER` is set on the test thread.
- **Non-blocking timer (`BAREMETAL_TIMER_NONBLOCK`, on unless `0`):** `start_timer` uses `try_lock_kind(Metric::HoldTimer)` instead of blocking `lock()`; when `TITLE` is held and `TIMER_PENDING` is set, it sets `REFRESH_DUE` and returns to sleep, and `TitleGuard::drop` runs `refresh` right before unlocking `TITLE`.

Measured on `dev` (`d23b1864`) on an M5 Pro, 48 GB (Series S, warm-cache A-B-A 180 s headless runs with `BAREMETAL_TRACE_FRAME_TIME=1`, settled world frames `draws >= 1500`, `wall < 600 ms`, `n = 432` before / `504` after): median `device_mirror` drops from `658.45` to `4.20 ms`/frame (`-99.4%`, `19,666.5` `device_mirrors`, `5,090` `mirrors_deferred`), `lock_takes` from `18,716` to `361` (`-98.1%`), `hold_mirror` from `31.15` to `0.00 ms`, `lock_held` from `180.60` to `157.35 ms` (`173.60` to `133.90 ms` in the last 64 frames), summed `lock_wait` from `750.20` to `376.15 ms` (`-49.9%`; `712.95` to `323.35 ms` in the last 64 frames, `-54.6%`), settled `wall` from `215.70 ms` (`4.64 fps`) to `177.60 ms` (`5.63 fps`, `-38.10 ms`, `+21.3%`), last-64 `wall` from `205.30 ms` (`4.87 fps`) to `153.15 ms` (`6.53 fps`, `+34.1%`), and `run-summary.sh --compare` `fps last` rises from `2.9` to `6.3 fps` (`+194` frames in 180 s). In a 20 s untraced `sample` in the world (`frames 1344..1600`, ~6.6 fps), `Mutex::lock` samples under `descriptor::record`, `descriptor::copy_simple`, and `glue::start_timer` are all `0`. Tests: `glue::creations_and_copies_while_the_title_is_held_queue_without_waiting_and_survive_staging_reuse`, `glue::overwriting_a_deferred_copy_with_a_placed_creation_skips_the_stale_copy_at_drain`, `glue::a_contended_timer_refresh_runs_when_the_current_holder_unlocks`.

## Per-frame probe budget on the off-lock path (#111, #23)

When texture probes moved outside `TITLE` (`BAREMETAL_SYNC_PROBES_OFFLOCK`, on unless `0`), `BAREMETAL_PROBE_PER_FRAME=1` stayed wired only to the locked fallback (`Title::sync_jobs_within`). `BAREMETAL_PROBE_PER_FRAME` is now a `textures::switch` flag (`=1` on, `=0` or unset off) shared by `sync_jobs_within` and `probe_jobs` (`Title::round_probe_budget`, `Title::record_probe_time`). `ProbeJobs` carries the frame number and remaining per-round budget, capping each round's snapshot under `TITLE` at `MIN_SYNC_HOT` (32) once the frame's `2 * PROBE_BUDGET` is spent; `read_probes` enforces `jobs.budget` and returns per-round elapsed durations; `apply_probes` records the frame's probe time and reports `SyncCost` when `BAREMETAL_TRACE_TEXTURE_SYNC=1`. Measured on an M5 Pro, 48 GB (Series S, headless settled world frames with `BAREMETAL_TEXTURE_SCAN_MBPS=300`, 28 November): median `sync_probe` drops from 87.7 to 12.4 ms/frame (`probe_reads` 30,617 to 2,667), `hold_sync` under `TITLE` drops from 32.0 to 15.8 ms/frame, and settled frame wall time drops from 249.4 ms (4.01 fps) to 210.0 ms (4.76 fps). Test: `offlock_probe_tests::offlock_probe_per_frame_shares_one_budget_per_frame_and_caps_exhausted_rounds`.

## List-local binds, resets, and warm pipeline hits (#127, #23)

`BAREMETAL_LIST_BINDS_LOCAL` (on unless `0`, disabled when `BAREMETAL_LIST_LOCAL=0`; `native/list_local.rs`) moves `Set*RootDescriptorTable`, `SetDescriptorHeaps`, `Reset`, `IASetIndexBuffer`, `Wait*ValueX`, scalar root overwrites of tables, and warm-cache pipeline hits (`Dispatch`, `DispatchX`, `DispatchMesh`, `DrawInstanced`, `DrawIndexedInstanced`, `ExecuteIndirect`) off `TITLE` onto each list's own mutex:

- **Safe `Rc` ownership (`TitleOwned<T>` + `RETIRED`):** `NativeHeap`, `ComputePso`, `MetalRenderPipeline`, and `Binding` use non-atomic `Rc` internally. `TitleOwned<T>` wraps each `Rc<T>` inside an `Arc` so worker threads only clone/drop atomic `Arc`s; if the last `Arc` drops outside `TITLE`, `Drop` moves the `Rc<T>` by value onto `RETIRED` without touching its `Rc` refcount. `reset_list` moves the previous `MetalList` onto `RETIRED` via `std::mem::take`, and `lock()`, `try_lock()`, and `TitleGuard::drop` drain `RETIRED` in a cascading loop while `TITLE` is held.
- **Published heap and pipeline mirrors (`PUBLISHED_HEAPS`, `PUBLISHED_PIPES`):** realized descriptor heaps and compiled/refused pipelines (`t.pipelines`, `t.console_pipes`, `t.rect_pipes`, `t.thread_pipes`, and `Guessed::made`, excluding `put_off` entries) are published under `RwLock` mirrors keyed by stack-allocated `CompactTargets` and `CompactStrides` keys with zero heap allocation on lookup.
- **Single-pass segment assembly (`with_list_raw` + `build_segments`):** render-target binds, clears, and texture copies leave `FastState` untouched (`with_list_raw`, updating `sync_targets` on `OMSetRenderTargets`), and `submit` merges plain `Cmd`s and `FastCmd`s by `(segment, plain_cmd_pos)` in a single pass directly into the submission snapshot without mutating or double-cloning list state. Eager `flow_words` (`mach_vm_read_overwrite`) and `format!` work in `execute_indirect`, string keys in `Guessed::made`, and per-record `DREW` mutex acquisitions in indirect/mesh dispatches are also gated or deduplicated.

Measured on `dev` (`e176667f`) on an M5 Pro, 48 GB (Series S, paired 220 s headless runs with `BAREMETAL_TEXTURE_SCAN_MBPS=300` and `BAREMETAL_TRACE_FRAME_TIME=1`, settled lit-world frames `draws >= 2000`, `wall < 600 ms`, `submits = 28`): median `hold_list` drops from 14.50 to 0.40 ms/frame (-97.2%), `lock_takes` from 36,848 to 18,288.5 (-50.4%), `list_local` rises from 13,431 to 32,027 (+138.5%), `list_fallback` drops from 43 to 0, `lock_held` from 231.00 to 211.45 ms/frame (mean 246.35 to 223.01 ms), summed `lock_wait` from 1,054.20 to 884.85 ms/frame (mean 1,132.08 to 930.83 ms, -17.8%), and settled frame `wall` drops from 320.00 ms (3.12 fps) to 288.25 ms (3.47 fps) (-31.75 ms, +11.2%; mean 338.56 to 301.73 ms, -36.83 ms, +12.2%). Test: `list_local::tests::root_table_reset_and_interleaved_commands_record_while_title_is_held`.

Some switches send recording back through the locked path, whose hooks they need for each command (`glue::FAST_RECORDING_OFF`, each row with its reason). With `BAREMETAL_TRACE_FRAME_TIME`, each time the set of such switches that are on changes (a trace window opening at frame N, say), the log says `list-local recording: switches taking the locked path` with that set, one line per change, so a measured run shows which path it measured (#16; `list_local::fast_allowed`). Without it nothing is logged. Most turn off all list-local work. `BAREMETAL_TRACE_PRESENT` (draws, mesh), `BAREMETAL_TRACE_RECTS` (draws), `BAREMETAL_TRACE_RECORD_WRITERS` (direct and indirect dispatches) and `BAREMETAL_TRACE_DISPATCH_FLAGS` (indirect dispatches) turn off only the work they trace. `BAREMETAL_UPSCALER=9` and `9-check` no longer turn it off: only FidelityFX's programs, the only dispatches `metalfx::skip` and `metalfx::after` act on, take the locked path (`metalfx::takes_lock`). `BAREMETAL_AMBIENT` (on by default) still turns all of it off unless `BAREMETAL_AMBIENT_FAST=1` (#598): by default, a run records no draw or dispatch list-local, and the narrowed rows and the MetalFX change only help with `BAREMETAL_AMBIENT_FAST=1` or `BAREMETAL_AMBIENT=0`.

## Cold render pipelines outside the lock (#202)

`BAREMETAL_RENDER_COMPILE_OFFLOCK` (on unless `0`) moves a cold vertex/pixel pipeline's two waits off `TITLE` and the list mutex. `graphics_inner` finds the pipeline uncached (not a rectangle list, not a builder, not mesh) and returns without recording, leaving a step in `COLD_WORK`: translate the stages' shaders (`Shader::native`, a `OnceLock`, so a racing prewarm thread or second recorder shares one result), or wait for the `pipeline-compile` thread's signal (the capture mesh pipelines already use, now also taken for render pipelines). `with_list_cold` (draw, indexed draw, indirect draw) runs the step with both locks released and records again; the lookup then hits the cache or the pending compile and finishes inline. Compile results stay in `compiling_render` and the caches, all touched only under `TITLE`, so a thread that looks the same key up meanwhile takes the pending compile or the published pipeline: one is kept, nothing is built twice. `pipe_offlock`/`pipe_offlocks` (`BAREMETAL_TRACE_FRAME_TIME=1`) count the unlocked time. At most four rounds, then the lookup is inline as before. Rectangle lists, builders, guessed pipelines and compute still wait under the lock.
