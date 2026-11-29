# Host cut (follow dirty ranges + GPU detile)

Branch: `perf/host-cut` (from `vibe/console-budget-footprint-639` @ `c634b25b`)

## Quoted baseline (not re-measured)

| source | wall | host | gpu |
|---|---:|---:|---:|
| run **441** | | **221.6** | **151.7** |
| run **404** | **336** | | 151 |
| overlap2 (if clean) | depth-1 wall **314.1** | | |

Frame attribution of host **221**: follow ~71 + prep ~74 + sync ~74 + backend ~18.

## Terms

| term | ~ms | change | after (in-game) |
|---|---:|---|---|
| follow | 71 | `VICTORY_FOLLOW_CHANGED` (default on): signature-check only views overlapping `PoolTable` dirty ranges. Empty dirty after `pool_created` skips. Fail-open `DirtyRanges::Full`. Not a store-hook. | TBD (needs `VICTORY_TRACE_FRAME_TIME=1`) |
| prep | 74 | Unchanged here (`VICTORY_PREP_REUSE` already on this tip). Title record rewrites stay. | TBD |
| sync | 74 | `VICTORY_GPU_DETILE` (default on): `Layout::runs` + wrap of one pool run; GPU blit instead of CPU linear staging/`replaceRegion`. Hash still reads tiled bytes (change detection). | TBD |
| backend | 18 | `VICTORY_ENCODE_REPLAY` (default on): skip redundant `set*PipelineState` in one encoder. **Honest limit:** Metal command buffers cannot be recommitted; a whole-stream ICB replay would change `dispatches`/`draws` counts and is not landed. | TBD |

## Commits

| sha | class |
|---|---|
| `e05b6552` | follow: dirty pool ranges (`FOLLOW_CHANGED`) |
| `a8a5c90e` | `Layout::runs` |
| `b4371923` | GPU detile wrap + same-PSO encode skip |

## Offline pixel (no game bytes)

```
cargo test -p victory-formats --lib runs_match_detile
cargo test -p victory-gpu --lib gpu_detile_runs_match_cpu_detile
cargo test -p victory-gpu --lib follow_changed_only_resigns
cargo test -p victory-gpu --lib take_dirty_coalesces
```

All four ok. `gpu_detile_runs_match_cpu_detile`: byte-identical linear texels vs `Layout::detile` (byte_diffs **0**). Follow test: change-only checks **1** / skips **1**; full walk checks **2** / skips **0**; same GPU-visible near/far entries.

This tree has no `VICTORY_TRACE_RUN` offline present replay (that lives on `perf/frame-trace-replay`; present **320/320** there). In-game frame dump hashes: not yet.

## Honest limits

- **sync hash**: still a CPU read of changed tiled bytes so `last` stays a full content hash. Skipping it for probe-only would miss stores the samples do not show.
- **DXGI 115**: CPU detile (`to_host` nibble swap). GPU blit would be the wrong host format.
- **sparse maps**: `PoolTable::resolve` of the whole texture fails → CPU detile of the hashed snapshot.
- **backend ~18 ms**: cannot drop re-encode of a new `MTLCommandBuffer` without ICB; ICB coalesce changes command counts vs the bar (`draws`/`cmds`/`passes` unchanged).
- **prep ~74 ms**: remirror of title descriptor stores; no dirty-range subset without a write oracle (L3).

## Whole-frame (fill after harness)

Harness: arm64 release, `VICTORY_TRACE_FRAME_TIME=1`, `VICTORY_METAL_TEXTURE_BUDGET_MB=4348`, `VICTORY_TEXTURE_DROP_TOP_MIP=1`, lockf, no `pkill`.

| leg | n | wall | host | follow | prep | sync_prepare | backend | gpu | draws | cmds | passes_c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quoted 441 / 404 | | 336 | 221.6 | ~71 | ~74 | ~74 | ~18 | 151.7 | 4549 | 9163 | 107 |
| after | | | | | | | | | | | |

## Status

- CONFIRMED: unit tests above (counts, byte_diffs 0 on detile vs runs).
- ASSUMED: dirty follow ranges stay sparse on warm world (`follow_skip` ≫ `follow_check`); one-pool-run textures dominate the 219 MB/frame staging.
- BLOCKED: in-game host/wall ms and present-frame hashes — shared `victory` still held the game lock at implement time (pid live; no `pkill`).
