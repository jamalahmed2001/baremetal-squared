# Remaining ~5× compute cost (offline Metal harness)

## Named cause

The remaining gap after falsifying `xchg` is **two regimes**, not one shader bug:

1. **Bulk compute passes (~30 µs/cmd × thousands)** are almost entirely the **Metal
   per-dispatch floor × command count**. At the world's common shape
   (`groups=5x5x33`, `tpg=8x8x1` or `64x1x1`), translated top hashes cost ≈ a no-op
   kernel of the same shape. Per-shader ALU / spills / loops are not the bill.
2. **Fat dispatches (~2.7–5.9 ms × ~22 cmds)** are **volume under real memory/texture
   traffic**. With scratch bindings the same kernels early-out and look nearly free;
   closing to multi-ms needs real SRV/UAV/heap traffic (and the M1 vs this M3 Max).

Wave32-host doubling remains a ≤2× floor on wave64 groups. It does not explain the
bulk 30 µs floor or the multi-ms outliers by itself.

## Harness

```bash
# Kept containers outside the repo (counts/hashes only on stdout):
cargo run --release -p victory-metal -- --cost <container> \
  [--groups WxHxD[,...]] [--tpg XxYxZ] [--iters N]
```

Device for these numbers: **Apple M3 Max** (run-348 RCA was an **M1**; treat absolute
ms as ~2× optimistic vs that host). Bindings are scratch buffers + zero user-data —
enough to issue, not to exercise heap/texture paths.

### Representative results (p50 GPU ms, `GPUEndTime−GPUStartTime`)

| hash | tpg | notes | 5×5×33 real | 5×5×33 noop | 256×256 real | 256×256 noop |
|---|---|---|---|---|---|---|
| `983e955837be6c7b` | 64×1×1 | 80 dwords, 0 TGSM, wave64 | 0.011 | 0.009 | 0.185 | 0.184 |
| `04243e6c51b24703` | **8×8×1** | 112 dwords, 0 TGSM, wave64 | 0.016 | 0.009 | 0.278 | 0.184 |
| `047e35aa41121fab` | **8×8×1** | 176 dwords, 256 B TGSM | 0.014 | 0.006 | 0.149 | 0.086 |
| `34046961ba5a083e` | 256×1×1 | 5 title barriers, 2560 B TGSM | 0.045 | 0.009 | 0.468 | 0.088 |
| `188b5d8dc29f2a14` | 8×4×1 | 57 882 dwords, 1478 back-edges, heap+memory | 0.038 @32² | 0.011 | 0.117 @128² | 0.052 |

Also measured: `549846898e1daad2`, `9708d4b79d6c030e`, `f983fb6f4c8c481e`,
`c6f6953bcc9ee1e0` — same pattern as the light rows (5×5×33 ≈ noop).

### Structure / PSO (counts only)

- Light top hashes: native code **80–384 dwords**, **0–8 back-edges**, often **0**
  static TGSM; `maxTotalThreadsPerThreadgroup` equals declared `tpg` (also true of the
  trivial MSC `affine.dxil` fixture → **not** a spill proof by itself).
- Heavier title programs exist (tens of k dwords, thousands of back-edges, TGSM ≥2 KiB)
  but stay ~noop-class offline without real descriptors.
- Host `dxil_tpg` matches native `numthreads` for every probed hash; direct `Dispatch`
  encodes the title's group counts (`list::dispatch`). No offline evidence of a host
  over-dispatch bug for these shapes. `DispatchX` only rounds up partial groups.

## Ranked hypotheses

### H1 (primary, bulk) — Dispatch-floor × volume

**Claim:** The ~39 ms / ~1241-cmd pass is ~N × ~30 µs launch/encode cost. Shader body
at `5x5x33` is within noise of a no-op.

**Predict:** Halving that pass's `cmds` (same total groups, fewer dispatches) cuts that
pass's attributed GPU ms by **~2×**. Micro-optimising those hashes' ALU changes it
by **&lt;10%**.

### H2 (primary, fat cmds) — Memory/texture-bound work at large `groups=`

**Claim:** The ~5.9 ms/cmd outliers are large dispatches doing real heap/texture
traffic the scratch harness does not feed. Offline ratio real/noop grows with TGSM /
loopy shaders even on zeros; full cost needs real views.

**Predict:** For a hash `H` named on a 2.7–5.9 ms label, offline `--cost` with
representative buffer/texture footprints (or a warm `VICTORY_TRACE_COMMITS=1` capture
of sizes only) shows **real ≫ noop** at the labeled `groups=`, with ms within ~2× of
the in-game per-cmd after M1↔M3 scaling. If real stays ≈ noop with realistic sizes,
reject H2.

### H3 — Wave32-host issue-width (≤2×)

**Claim:** Wave64 groups still run as two Metal simdgroups. Caps at ~2× vs a true
wave64 host; cannot carry the bulk 30 µs floor alone.

**Predict:** Unchanged by halves-local `xchg` elision on these hashes (already
`exchanges=false`). A WaveSize(64) host (unavailable on Metal) would cut wave64
compute issue by about **~2×**, not ~5×.

### H4 — Host over-dispatch

**Claim:** Host launches more groups than the title asked.

**Status:** **Falsified offline** for probed direct shapes (tpg match; groups from
title). Remains open only for indirect/`DispatchX` edge cases (gate already ruled out
as the frame's main term).

### H5 — MSC spill / bad MSL as the main 5×

**Claim:** Translator+MSC spills dominate every hot pass.

**Status:** **Weak for the bulk** (body ≈ noop). Plausible **amplifier inside H2** for
fat memory-bound kernels; `maxTotalThreadsPerThreadgroup==tpg` is not evidence (MSC
affine also reports 64).

## Confirm command

```bash
# 1) Offline (no game): reproduce the table for a labeled hash
cargo run --release -p victory-metal -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/<hash> \
  --groups 1x1x1,5x5x33,128x128x1,256x256x1 --iters 16

# 2) Warm world: name the 22 fat cmds and the bulk pass
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Accept H1 if the ~1241-cmd pass stays ~30 µs/cmd and those hashes match the
# offline ≈noop row. Accept H2 if the ~22-cmd tops name large groups= and those
# hashes are heavy offline once real traffic is present (or stay multi-ms in-game
# while offline scratch stays ≪ in-game → memory-bound).
```

## Tests

```
cargo test -p victory-shader --lib  → 492 passed; 1 failed (pre-existing
  emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves);
  3 ignored
cargo test -p victory-metal --lib   → 75 passed; 0 failed; 1 ignored
cargo test -p victory-gpu --lib     → 576 passed; 0 failed; 12 ignored
```

## Status

- **CONFIRMED (offline):** bulk `5x5x33` cost ≈ no-op for top/light `8x8`/`64×1`
  hashes; fat multi-ms cannot be the shader ALU of those light programs; host tpg
  matches native; harness output above.
- **ASSUMED:** fat 2.7–5.9 ms cmds are memory/texture-bound at large `groups=` (H2);
  M1 absolute ms ~2× these M3 Max numbers.
- **BLOCKED:** none for the offline question. Live confirm of H1/H2 needs the warm
  run above (not taken here).
