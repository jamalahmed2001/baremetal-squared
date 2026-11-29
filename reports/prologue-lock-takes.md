# Prologue TITLE lock takes

Date: 2026-11-29  
Branch: `perf/prologue-lock-takes` (from `perf/wall` @ `5af3a6ca`)  
Worktree: `upstream/wt-lock`  
Binary: `target-prologue/release/victory` sha16=`c647cd233c007c9d` (rebuild after disk reclaim)  
Commit: `162a79b1`

Quoted baselines (not re-measured): **1211** wall 301.2 lock_held 253.5 lock_wait 683.4 guest_max 1.0 lock_takes 4,737…17,238 lock_max_hold 108.6 ms longest present gap 6,670 ms; **1030** wall 268 host 158 gpu 100.

## Attribution (run 1200, prologue storm frame)

`lock_takes=4867` `device_mirrors=2463` `mirror_batches=2436` (≈1:1):

| site (f6c3bc54) | n | function | why not coalesced |
|---|---:|---|---|
| `glue.rs:1450` | 2134 | `buffer_created` | HoldResource via `with_title_kind` — outside LOCK_BATCH |
| `glue.rs:1771` / 1-wide CopyDescriptors | ~2463 mirrors as batches | `mirror_ranges` | one TITLE take per COM call; never entered Create*View pending queue |

Dominator: **`buffer_created`**. Second: **1-wide `mirror_ranges`**.  
Deliberate non-fix: parking TITLE across COM returns (runs 389–393).

## Change (`162a79b1`)

Under `VICTORY_LOCK_BATCH` (default on):

1. Queue `buffer_created` / `texture_created` / `resource_released` / `pipeline_released`; flush every 64 or on next list/submit/mirror take (resources before mirrors).
2. `mirror_ranges` with total ≤ 64 destinations → `mirror()` pending queue. Large single CopyDescriptors still one-shot.

No TITLE park across a COM return.

## Unit tests

`native::glue::lock_batch_tests` release `--test-threads=1`: **12 ok**.

## Measure (run 1600, 240 s, series-s, tip `162a79b1`)

| | before (1211 / 1200 storm) | after (1600) |
|---|---|---|
| lock_takes max / p50 | 17,238 / ~4,867 storm | **132 / 51** |
| lock_wait max / p50 | 683.4 (up to 3.4 s class) | **567.3 / 0.0** (p99 26.3) |
| longest present gap | 6,670 ms | **3,740 ms** (2 gaps >2 s; **0 >5 s**) |
| high-mirror frame | mirrors≈batches (1:1) | mirrors/batch med **36** (e.g. 2520 mirrors / 67 batches) |

Residual takes (~50–130): list COM (`draw_indexed`, `set_heaps`, `reset_list`, …) — one take per call by design.  
Residual multi-second walls: **long holds** (`lock_max_hold` up to 1.7 s, `hold_sync`), not take storms (`lock_wait≈0` on those frames).

## Pixel proof

Runs **1601** (LOCK_BATCH on) / **1602** (LOCK_BATCH=0) queued for `VICTORY_FRAME_DUMP=f250,…` A/B (1600 used `250,` = wall-clock seconds and never dumped). Status filled when dumps land.

## Verdict

| Item | Status |
|---|---|
| Attribution | CONFIRMED |
| LOCK_BATCH extension + tests | CONFIRMED |
| lock_takes / frame down | CONFIRMED (max 4867→132) |
| lock_wait down (p50 / p99) | CONFIRMED (p50 0; max still sync-hold class) |
| Multi-second present gaps from take storm | CONFIRMED gone (>5 s gone); residual gaps are hold/sync |
| Pixel-identical | *pending 1601/1602* |
