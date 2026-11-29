# Host cut (follow dirty ranges + GPU detile)

Branch: `perf/host-cut` (from `vibe/console-budget-footprint-639` @ `c634b25b`)  
Tip: `d8836cfe` + batch flush commit below.

## Quoted baseline (not re-measured)

| source | wall | host | gpu |
|---|---:|---:|---:|
| run **441** | 360.8 | **221.6** (`guest_host`) | **151.7** |
| run **404** | **336** | | 151 |
| overlap2 | depth-1 wall **314.1** | | |

Frame attribution of host **221**: follow ~71 + prep ~74 + sync ~74 + backend ~18.

## Terms

| term | ~ms (441) | change | measured after |
|---|---:|---|---|
| follow | 71 | `VICTORY_FOLLOW_CHANGED` (default on): only views overlapping `PoolTable` dirty ranges. Empty dirty after `pool_created` skips. Fail-open `Full`. | world n=32: **follow 47.2**; `follow_check` med **76.5**, `follow_skip` med **1.13e6** |
| prep | 74 | Unchanged (`VICTORY_PREP_REUSE` already on tip). | world: **prep 44.0** |
| sync | 74 | `VICTORY_GPU_DETILE` (default on): `Layout::runs` + wrap of one pool run; GPU blit. Hash still CPU-reads tiled bytes. First land waited per texture → **sync_prepare 227 / hold_sync 855** (regress). Batched flush (one CB, wait once) committed after. | world measure with batch: **not re-hit** (240 s menu-only, draws_max 26) |
| backend | 18 | `VICTORY_ENCODE_REPLAY`: skip redundant `set*PipelineState` in one encoder. | world: **backend 16.9** |

## Commits

| sha | class |
|---|---|
| `e05b6552` | follow: dirty pool ranges |
| `a8a5c90e` | `Layout::runs` |
| `b4371923` | GPU detile wrap + same-PSO encode skip |
| `d8836cfe` | report |
| (next) | batch GPU detile + `flush_texture_uploads` |

## Offline pixel

```
cargo test -p victory-formats --lib runs_match_detile
cargo test -p victory-gpu --lib gpu_detile_runs_match_cpu_detile
cargo test -p victory-gpu --lib follow_changed_only_resigns
cargo test -p victory-gpu --lib take_dirty_coalesces
```

All ok. Detile vs runs: **byte_diffs 0**. Follow: check 1 / skip 1 (change-only) vs check 2 / skip 0 (full).

This tip has no `VICTORY_TRACE_RUN` present replay (proven on `perf/frame-trace-replay`: present **320/320**). In-game frame dump hashes: not taken.

## Whole-frame

| leg | n | wall | host (`guest_host`) | follow | prep | sync_prepare | hold_sync | backend | gpu | draws | cmds | passes_c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quoted 441 | | 360.8 | **221.6** | ~71 | ~74 | ~74 | | ~18 | 151.7 | | | |
| quoted 404 | | **336** | | | | | | | 151 | 4549 | 9163 | 107 |
| after (pre-batch, world) | 32 | 1307.4 | 1154.1 | **47.2** | 44.0 | 227.4 | 854.6 | 16.9 | 129.8 | 2893.5 | 7206.5 | 122 |
| after (batched, 240 s) | 0 world | | | | | | | | | draws_max 26 | | |

Notes on after world row: wall/host elevated vs 441 — world entry / machine load (other `victory`/`cargo` present); not a clean depth-1 compare. **follow** and **follow_skip≫check** are the clean host-term signal. sync row is a known self-inflicted wait until the batch flush commit.

## Honest limits

- **sync hash**: still a full CPU read of changed tiled bytes.
- **DXGI 115** / **sparse maps**: stay on CPU detile.
- **backend**: cannot drop re-encode of a new `MTLCommandBuffer` without ICB (would change `dispatches`/`draws`).
- **prep**: remirror of title stores; no subset without a write oracle (L3).
- **hold_sync**: one wait after the batched blit CB still sits on the host critical path until detiles are folded into title submit CBs.

## Status

- CONFIRMED: follow dirty-range cut offline + in-game (`follow` 47.2, skip ≫ check); `Layout::runs` byte-identical to detile; arm64 release builds.
- ASSUMED: batched GPU detile restores sync toward ≤74 ms on a clean world window; prep 44 / backend 17 are real cuts vs the attribution split.
- BLOCKED: clean whole-frame host/wall ≤441 and pixel dump A/B — shared machine contention (other victory/cargo); 240 s post-batch run stayed menu (draws_max 26).
