# Quality dial: top GPU consumers gated (playable > pretty)

## Ranked consumers

Warm world `VICTORY_TRACE_GPU_PASSES` top= labels on **run 441** (same footprint tip, gpu~153;
n=844 frames with total_gpu>80) plus prior RCA (`reports/three-shaders.md`, `fat-cb-mem.md`,
`gpu-stalls.md`). Offline `--cost` quoted from those reports (M3 Max).

| # | Consumer | ms/frame (441 med) | key hashes | what it is |
|---|---|---:|---|---|
| 1 | Fat lighting/filter CB | **60.4** | `08aeb5e5…` first-hash; 22 pipes incl. hangers `2a9c/53ec/6962` @507×1 and heavy `d95f/af1d/6d05/394c` | Mixed buffer-array + image-space compute CB (`cmds=22`) |
| 2 | Froxel / clustered volume UAV | **26.9** | `983e9558…` (+ `c6f6953b…`, `9708d4b7…`) | ~291× `5×5×33` buffer writes in a ~1090-cmd CB; mostly dispatch floor |
| 3 | Clustered lighting texture UAV | **13.8** | `603fc8be…` | Wave64 tiled lighting write to a texture UAV |
| 4 | Hangers (subset of #1) | **~15 each offline** | `2a9c…`, `53ec…`, `6962…` | 507×1 buffer-array; trip-count CBV sensitive |
| — | mesh / other | residual | | not gated here |

#1+#2+#3 ≈ **101 ms** of ~150 ms GPU (~67% on 441 tops; three-shaders had ~77% on first-hash
buckets). Resolution is not the lever (`resolution: no`); only dropping commands helps.

Offline `--cost` (quoted): hangers TIMEOUT @ zero CBV / ~12–15 ms @ `u32:1`; `d95f` 15.5→0.15 ms
with fill; froxel `983e` @5×5×33 ≈ noop (0.006 ms).

## Switches (off by default)

| env | removes (pixel effect) | hashes |
|---|---|---|
| `VICTORY_SKIP_HANGERS=1` | Three 507×1 fat-CB hangers only — part of the lighting/filter buffer work | `2a9c…`,`53ec…`,`6962…` |
| `VICTORY_SKIP_FAT_CB=1` | Entire fat lighting/filter/buffer CB (incl. hangers + image siblings) | 22-pipe run-350 list |
| `VICTORY_SKIP_FROXEL=1` | Clustered/froxel volume buffer updates — lighting that reads them goes empty/stale | `983e…`,`c6f6…`,`9708…` |
| `VICTORY_SKIP_CLUSTER_LIGHT=1` | Tiled/clustered lighting texture UAV write | `603fc8be…` |

Same drop path as `VICTORY_SKIP_PIPELINES` (`no_pipeline` / drop counters). `FAT_CB` subsumes `HANGERS`
when both are on. Documented in `docs/native-host.md`. Commits: one switch each on `perf/quality-dial`.

## Build

- Branch tip: quality-dial commits on `vibe/console-budget-footprint-639` (`c634b25b` + 4 dials).
- Binary: `target-quality/release/victory` **arm64** sha256 `c2b0ab2f66e4f0f6…`
- Switches default off → work identical to footprint tip aside from the new env checks.
- **Baseline quoted (not re-run):** run **404** wall **336** gpu **151** draws **4549**.
  Also: 380 wall 544; 376 wall 462.

## Ladder (world medians, gpu>80)

| run | flags | wall | gpu | draws | notes |
|---|---|---:|---:|---:|---|
| 404 | *(quoted baseline)* | 336 | 151 | 4549 | ship tree |
| 470 | `SKIP_HANGERS` | *pending* | | | |
| 471 | `SKIP_FAT_CB` | *pending* | | | |
| 472 | `SKIP_FROXEL` | *pending* | | | |
| 473 | `SKIP_CLUSTER_LIGHT` | *pending* | | | |
| 474 | FAT_CB+FROXEL+CLUSTER_LIGHT | *pending* | | | |

Harness: `arm-fast.sh` + `VICTORY_METAL_TEXTURE_BUDGET_MB=4348`. Ladder queued behind live lock.

## Playable verdict

*Filled after ladder.* Target ~20–30 fps ⇒ wall ~33–50 ms. Baseline wall 336 ≈ **3 fps**.
If all-on still leaves wall ≫ 50, the dial alone does not reach playable — say so with the number.

## Status

- **CONFIRMED:** ranking from prior TRACE/`--cost`; four switches + tests green; arm64 binary built.
- **ASSUMED:** run-348/350 hash sets still dominate on the 404-class tree (gpu 151).
- **BLOCKED:** ladder numbers — waiting on shared `game.lock` / in-flight victory.
