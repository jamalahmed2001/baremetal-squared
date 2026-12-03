# GPU pass overhead (TBDR tile load/store)

Date: 2026-11-29  
Branch: `perf/gpu-pass-overhead` (from `vibe/console-budget-footprint-639` @ `c634b25b`)  
Device: Apple Silicon arm64 host

## Per-pass cost evidence (offline, existing logs)

Warm world frames, `VICTORY_TRACE_GPU_PASSES=1`, run **374** (n=120, `total_gpu` 140–220):

| Kind | med ms | share | med passes | med cmds |
|---|---:|---:|---:|---:|
| compute | **150.4** | **89%** | 107 | 3706 |
| mesh | 11.7 | 7% | 30 | 4058 |
| render | **5.4** | **3%** | 101 | 440 |
| blit | 0.9 | 1% | 90 | 968 |

Frame-time medians (untraced, clean-ish):

| run | n | wall | gpu | draws | cmds | passes_render | passes_compute | passes_blit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 380 | 210 | 544.0 | 170.8 | 4548 | 9156 | 126 | 107 | 90 |
| 410 | 467 | 310.7 | 150.3 | 4567 | 9207 | 126 | 107 | 90 |
| 411 | 657 | 300.4 | 150.3 | 4491 | 9074 | 126 | 107 | 90 |

Correlation (run 380, draws≥1000, gpu 50–400):  
`corr(gpu, passes_render)=0.12`, `corr(gpu, draws)=0.26`, **`corr(resid_vs_draws, passes_render)=0.05`**.  
Terciles by `passes_render` do **not** show higher `gpu/draw` at higher pass counts (low_pr 39.7 µs/draw vs high_pr 37.1).

### Arithmetic upper bound

```
render kind ≈ 5.4 ms / ~101 passes ≈ 53 µs/pass (includes all colour draws)
mesh kind   ≈ 11.7 ms / ~30 passes  ≈ 390 µs/pass (gated mesh work)
compute     ≈ 150 ms — not colour-attachment tile traffic
```

Even if **all** of the 5.4 ms render bill were pure tile load/store (it is not: 440 cmds),
halving render pass count saves **≤2.7 ms** GPU. Mesh merges are blocked wherever a
compute/blit sits between draws (pool-buffer fence ordering; test kept).

**Verdict:** per-pass TBDR overhead on colour/depth attachments is a **small** slice of the
~150–170 ms GPU bill (order **few ms**, not tens). The dominant bill is compute (~89%).

Load/store before the change: every title render attachment used `Load` (unless clear) and
always `Store`. `DontCare` was only on the present composite.

## Change

1. **Clear→draw fold** (`NativeHost::execute`): consecutive full clears whose colour/depth
   `Rc`s sit on the next draw's targets become that pass's `clear: Some` load action (one
   Metal encoder). Skipped across twin depth blits and for rectangle clears.
2. **Store `DontCare`**: if the next pass in the same submission that names an attachment
   clears it, the earlier pass sets `store: false` → Metal `DontCare`. Compute/blit between
   keeps `Store` (may sample).

Tests: `a_clear_before_draws_folds_into_one_pass`; updated
`a_dropped_dispatch_between_two_draws_keeps_them_in_two_passes` (3→2 passes).  
Commit: `9ca6bc53`.

## Encode replay (L5)

`VICTORY_FRAME_FINGER` is not in tree. On clean run 410, `prep_reuse` median was **0**
(within-submit reuse only; not a cross-frame signal). Cross-frame changed-command fraction
**not measured** here — dropped for this task (pass overhead already small).

## Whole-frame before/after

Quarantined harness `arm-fast.sh`, budget 4348, >150 world frames, frame-index dump `f250`.

| leg | run | n | wall | gpu | draws | cmds | passes_render | passes_compute | passes_blit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (tip without fold) | TBD | | | | | | | | |
| after (`9ca6bc53`) | TBD | | | | | | | | |

Pixel (`f250`):

| pair | sha256 (16) | bytes | byte_diffs |
|---|---|---:|---:|
| base vs after | TBD | | |

## Status

- **CONFIRMED:** render ≈3% / ~5.4 ms of attributed GPU; weak gpu↔pass correlation after
  controlling for draws; clear-fold + store DontCare landed with unit tests.
- **ASSUMED:** fold engagement in-world is tens of clears/frame (pass count drop TBD on measure).
- **BLOCKED:** whole-frame A/B + pixel proof waiting on a clean game lock (other agents held
  `game.lock` continuously during this session; waiter queued as runs 450/451).
