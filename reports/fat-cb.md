# Fat 22-dispatch CB (~59 ms): why ~2.7 ms per image pass?

## Measured target (given; do not re-derive)

Warm world, run 348, `VICTORY_TRACE_GPU_PASSES=1` (575 world frames): the
fattest compute CB is **~59 ms**, **cmds=22 / pipes=22**, first-hash label
`08aeb5e5c0096fb6` (always `×1`). Equal share ≈ **2.7 ms/cmd**. Run 349
kept the same fat CB (mean **59.4 ms**, n=465) and still showed bulk
`983e955837be6c7b×~300` / `603fc8be4bf3c3ca×~110` — ICB did not coalesce
them (roots differed; see below).

Device for offline `--cost`: **Apple M3 Max** (run 348/349 were **M1**;
treat absolute ms as ~2× optimistic).

---

## 1. The 22 pipelines

### What run 349 actually logged

Multi-pipe top labels in run 349’s binary **did not yet carry** `tpg=` /
`groups=` (sha `bd36d92aad13ff21`; that format landed in `5c87d4fd` on
`rca/three-shaders` after the run). Labels name only the alphabetical
top-3 of equal `×1` pipes, so the log never lists all 22 hashes.

Stable top-3 on `pipes=22` frames:

| hash | role (from container / prior RCA) |
|---|---|
| `08aeb5e5c0096fb6` | wave32 buffer UAV array, `[32,1,1]` — first-hash key |
| `1a8df0d2a89d8502` | light sibling, `[32,1,1]`, buffer UAV |
| `1bad0b2cd627a617` | image pass, `[8,8,1]`, texture SRV/UAV `dw8` |

When the set grows to 23 pipes, `13e65ab7dcd43a2d` (`[16,16,1]`, texture
UAV) enters the top-3 ahead of `1a8d`.

**Per-pipe ms cannot be split from the CB’s single `GPUEnd−GPUStart`.**
The 2.7 ms figure is arithmetic (`59/22`), not a measurement. Offline
`--cost` supplies per-hash ms below.

### Instrumentation landed here

With `VICTORY_TRACE_GPU_PASSES=1`, a compute pass with **more than three
pipes** now also emits an uncapped line:

```
gpu pass pipes: cmds=22 gates=2 pipes=22 <hash>×1 tpg=… groups=… …
```

That is the confirm path for the full 22-row table (hashes, `tpg`,
`groups` only — no game bytes).

### Offline cost of known members (M3 Max)

| hash | tpg | groups (assumed for image) | target | real p50 | noop p50 | notes |
|---|---|---|---|---:|---:|---|
| `08aeb5e5…` | 32×1×1 | 1×1×1 | buffer UAV table | 0.047 ms | 0.009 | ALU ≫ noop at 1 group; still ≪ 2.7 |
| `08aeb5e5…` | 32×1×1 | 4096×1×1 | buffer UAV table | 0.065 ms | 0.019 | |
| `1a8df0d2…` | 32×1×1 | 1×1×1 | buffer UAV | 0.004 ms | 0.002 | ≈ noop |
| `1bad0b2c…` | 8×8×1 | 1×1×1 | tex UAV **240×135** (`--uav-tex`) | 0.008 ms | 0.002 | not a ms-scale floor |
| `1bad0b2c…` | 8×8×1 | **240×135×1** | tex UAV **240×135** | **0.106 ms** | 0.044 | ~32k pixels; **≪ 2.7** |
| `1bad0b2c…` | 8×8×1 | 1920×1080×1 | same tex (over-run shape) | **6.35 ms** | 2.63 | pixel-as-group |
| `13e65ab7…` | 16×16×1 | 120×68×1 | tex UAV 240×135 | 0.030 ms | 0.013 | 1080p / 16 |
| `13e65ab7…` | 16×16×1 | 240×135×1 | tex UAV 240×135 | 0.107 ms | 0.045 | |

`--uav-tex 240x135` binds a real RGBA16F UAV into the used `dw8` heap
entries (not a scratch buffer). For `1bad…` it did **not** move the
240×135 cost into the multi-ms regime.

---

## 2. Image-pass verdict (numbers)

**Question:** is ~2.7 ms/cmd the shader, a tiny-grid dispatch floor, or
an over-run?

| Hypothesis | Evidence | Verdict |
|---|---|---|
| Shader ALU/memory at real 240×135 | `1bad…` real p50 **0.106 ms** with `--uav-tex 240x135`; noop 0.044 | **Rejected** as the 2.7 ms term |
| Dispatch floor on a tiny grid | `1bad…` @ 1×1×1 real **0.008 ms** | **Rejected** |
| Over-run (wrong group count) | Same pipe @ **1920×1080×1** groups → **6.35 ms** | **Plausible** for multi-ms cmds; needs labeled `groups=` |
| CB-level stalls / barriers across 22 pipes | Whole CB ~59 ms vs sum of offline bodies ≪ 10 ms if all are 240×135-class | **Open**; confirm with full `gpu pass pipes:` |

So: a correct 240×135 image pass is **tens to ~100 µs**, not 2.7 ms.
The absurd equal-share comes from either **host over-dispatch** (groups
far above tile grid) on some of the 22, or **non-shader CB cost**
(serialization / barriers / residency) dominating the interval — not
from bandwidth on 32k pixels.

Bandwidth check: one 240×135 RGBA16F touch ≈ 0.12 MiB ≈ **≪ 0.01 ms**
at ~400 GB/s M3 Max peak.

---

## 3. ICB second target (per-command bindings)

### Why run 349 did not coalesce

`same_direct_compute_run` required **identical `root.0` bytes**. Bulk
passes reuse one pipeline with **different root constants / table
bases** each dispatch (`983e…×~300`, `603fc…×~100`). With
`inheritBuffers=true`, one parent bind cannot express that, so every
command stayed a separate Metal dispatch.

### Fix (landed, `VICTORY_INDIRECT_COMMANDS=1`, default off)

- ICB descriptor: `inheritPipelineState=true`, **`inheritBuffers=false`**
- Compatibility: same pipeline + `tpg`, both direct — **roots/heaps may differ**
- Each ICB slot `setKernelBuffer` for heaps + a staging buffer of that
  dispatch’s root bytes
- Test: `icb_direct_run_accepts_per_command_root_bindings`

### Predicted drop

Using the pass-trace floor (~30 µs/cmd from run 348 bulk) and run 349
shapes (`983e×~300` visible in tops; companions in the same CBs):

```
~300 cmds × 30 µs  ≈  9 ms   on 983e runs alone
+ companions (c6f6 / 9708 / …) in the same CBs
→ ~1.5–2× on the 983e / 603fc first-hash buckets (~35 ms / ~14 ms)
```

Fat 22-pipe CB: **&lt;10%** (only 22 cmds; not floor-bound).

Offline `--icb-cost` still models L→1 execute; world confirm required
for the 30 µs floor.

### Confirm run

```bash
# A: baseline (ICB off) — already have run 348/349 class
VICTORY_TRACE_GPU_PASSES=1 VICTORY_TRACE_FRAME_TIME=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Read `gpu pass pipes:` on the ~59 ms CB (all 22 with tpg/groups).
# Read 983e / 603fc tops: expect hash×N still large.

# B: ICB on
VICTORY_INDIRECT_COMMANDS=1 VICTORY_TRACE_GPU_PASSES=1 VICTORY_TRACE_FRAME_TIME=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Expect: 983e/603fc first-hash passes’ cmds → ~pipe count (×N collapses);
# those buckets’ mean ms down ~1.5–2×; 08ae ~59 ms CB nearly unchanged.
# Compare with: tools/macos/run-summary.sh --compare <A.log> <B.log>
```

---

## Tests

```
cargo test -p victory-metal --target-dir target-rca
# lib + resources (incl. icb_direct_*) + render + mesh: green
cargo test -p victory-gpu --target-dir target-rca   # green
cargo test -p victory-shader --lib --target-dir target-rca
# 492 ok; 1 failed pre-existing:
#   emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves
```

## Status

- **CONFIRMED (offline):**
  - Run 349 fat CB mean 59.4 ms, pipes=22; top-3 `08ae` / `1a8d` / `1bad`;
    no multi-pipe `tpg=` in that binary.
  - `1bad…` @ 240×135 with `--uav-tex 240x135`: real p50 **0.106 ms**
    (output above); @ 1×1×1 **0.008 ms**; @ 1920×1080 groups **6.35 ms**.
  - `08ae` / `1a8d` remain sub-0.1 ms at plausible 1D shapes.
  - ICB now coalesces same-pipeline runs with **different roots**; unit
    test green; flag still default off.
- **ASSUMED:** image `groups=240x135` (1080p / 8) and `120x68` (1080p / 16)
  for `1bad` / `13e65`; M1 absolute ms ~2× these M3 numbers; ICB world
  drop ~1.5–2× on bulk first-hash buckets; residual fat-CB ms is
  over-run and/or CB stalls once groups are named.
- **BLOCKED:** full 22-hash × `tpg` × `groups` × target-size table from
  existing logs — run 349 labels capped at top-3 without shapes.
  **Exact gap:** no `gpu pass pipes:` / multi-pipe `tpg=` lines in
  `main-next-000349.log`. Closed by the confirm run above on a build
  that includes this branch’s dump line.
