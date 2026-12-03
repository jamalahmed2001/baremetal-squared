# GPU budget switch (wired-memory slow-run)

Branch: `perf/gpu-budget` from `vibe/console-budget-footprint-639`  
Quoted baselines (not re-measured): **1030** wall 268 host 158 gpu 100; wall swing **309 vs 538**.

## Switch

`VICTORY_GPU_BUDGET_MB=<n>` (off unless a number above zero) arms the existing host-texture
eviction path (`Title::keep_to_budget`). It wins over `VICTORY_METAL_TEXTURE_BUDGET_MB` when both
are set. Budget trace also logs Metal `currentAllocatedSize`. Try **4096** (Halfwave).

Commits: `8ddd5f87` (switch+tests), `b7257937` (docs), `f33e161a` (texture-live eviction + allocated log).

## Slow-run class

*(fill after proves 1500–1505)*

| evidence | WITHOUT | WITH=4096 |
|---|---|---|
| wall median / min / max / spread | | |
| FAILED To Free (log stream) | | |
| memory_pressure wired pages | | |
| ioreg / metal allocated | | |

## Variance

| leg | runs | wall spread | host med | gpu med | draws |
|---|---|---:|---:|---:|---:|
| WITHOUT | 1500,1502,1504 | | | | |
| WITH=4096 | 1501,1503,1505 | | | | |

## Pixel

| pair | byte_diffs |
|---|---:|
| 1500 vs 1501 f250 | |
| 1502 vs 1503 f250 | |

## Verdict

- CONFIRMED: *(pending)*
- ASSUMED: *(pending)*
- BLOCKED: *(pending)*
