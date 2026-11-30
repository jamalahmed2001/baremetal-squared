# Three compute hashes ≈ 77% of world GPU (run 348)

## Attribution (given target; do not re-derive)

Warm world, run 348, `VICTORY_TRACE_GPU_PASSES=1`, GPU ms/frame by **first
shader hash in the pass** (575 world frames):

| first hash | ms/frame |
|---|---:|
| `08aeb5e5c0096fb6` | 58.6 |
| `983e955837be6c7b` | 35.7 |
| `603fc8be4bf3c3ca` | 13.8 |
| mesh (all) | 12.7 |
| `8f25aaac31f8ff6e` | 9.3 |
| `051205d2a083c911` | 5.7 |

Those three compute first-hashes sum to ~108 ms of ~141 ms compute. Pass
labels name at most three pipes and used to omit `groups=` when `pipes>1`;
multi-pipe top entries now carry `tpg=` / `groups=` (or `indirect`) so a
future warm run can name shapes without a second instrument.

**Caveat:** “first hash” is a label key for the whole command buffer’s
`GPUEnd−GPUStart`, not that shader’s alone. Re-aggregation of run 348:

| first hash | passes as first | mean cmds | mean ms | visible cmds/frame (tops) |
|---|---:|---:|---:|---:|
| `08aeb5e5…` | 586 | **22** | 59.1 | **1** (always `×1`) |
| `983e9558…` | 961 | ~1132 | 35.3 | ~300 |
| `603fc8be…` | 923 | ~775 | 14.1 | ~104 |

`corr(compute_ms, compute_cmds) ≈ 0.48` on warm presents: the fat 22-cmd
pass adds ~68 ms compute for only ~200 extra cmds versus presents without
it. Bulk passes still look like floor×cmds; the correlation is diluted by
the fat pass.

Device for offline `--cost`: **Apple M3 Max** (run 348 was **M1**; treat
absolute ms as ~2× optimistic). Scratch bindings + zero user-data unless
noted.

---

## `08aeb5e5c0096fb6` — 58.6 ms/frame (fat 22-pipe pass)

### What it is

| | |
|---|---|
| Container / DXIL | 36 068 / 149 912 bytes |
| Native | **4320** dwords, 48 VGPRs, **wave32**, `[32,1,1]`, LDS 0 |
| Flow | 54 branches, 39 back-edges, 0 native `s_barrier` |
| Root | Descriptor CBV (`reg0`, 2 SGPR) + 2 tables |
| Tables | `slot0×12` (buffer **UAV** `dw4`), `slot1×19` (buffer **SRV** `dw4`) |
| Host | `root_cbvs=1`, no heap/memory path; `user_data_dwords=8` |

Indexed buffer SRV/UAV arrays plus a root CBV: heavy **1D buffer compute**
(not a full-screen `8×8` image kernel). Same binding family as sibling
`1a8df0d2a89d8502` (light, 192 dwords, also `[32,1,1]`, `slot0×12` UAV +
root CBV) which always co-ranks in this pass.

The pass itself is always `cmds=22 gates=2 pipes=22` with each pipe `×1`
(alphabetical top-3: `08ae…`, `1a8df0…`, `1bad0b2…`). Sibling
`1bad0b2cd627a617` in that set is **`[8,8,1]`** with texture SRVs/UAVs
(`dw8`) and an immediate sampler — an **image-space** kernel in the same
CB. So the 58.6 ms bucket is a **mixed fat lighting/filter/buffer bundle**,
not one shader.

**Output targets (counts only):** this hash writes **buffer UAVs** (table
of 12); it does not declare a texture UAV. Image outputs in the same pass
belong to siblings such as `1bad…` (texture UAVs at `lb7`/`lb8`).

### Real shape

Title records: **one dispatch per frame** of this hash inside the 22-pipe
CB (`×1`, two of the 22 are indirect/`gates=2`). Exact `groups=` were
omitted from multi-pipe labels in run 348; harness shapes below. Confirm
on the next warm run (labels now include `groups=` for the top three).

### Cost model (offline `--cost`)

```
# M3 Max, scratch/zeros, iters=16
1x1x1:     real p50 0.016 ms   noop 0.002   (~8× body density at 1 group)
4096x1x1:  real p50 0.026 ms   noop 0.009
65536x1x1: real stays well below the in-game ~2.7 ms/cmd share
```

Sibling `1bad…` at a 1080p-class grid (`groups=240x135x1`, `tpg=8x8x1`):

```
real p50 0.766 ms   noop 0.052   (~15×)   # still scratch descriptors
```

So: **08ae alone is ALU-heavier than a no-op but not the multi-ms term
under scratch**; the pass’s multi-ms budget matches **large 2D (and real
texture) work among the other 21 pipes**, with 08ae as the alphabetical
first-hash key. Implied bandwidth for a single 1080p RGBA16F touch is
~16 MiB ≈ 0.04 ms at ~400 GB/s M3 Max peak — one touch is cheap; **many
texture/buffer round-trips across 22 dispatches** are required to approach
tens of ms (H2 from `reports/gpu-cost-remaining.md`).

### Over-run verdict

**No host over-dispatch evidence for this hash** (one title dispatch;
`tpg` matches native `[32,1,1]`; indirect ones are gated). Over-run remains
open only as “are any of the 22 pipes host-extra (twins/clears)?” — not as
wrong group counts for 08ae itself.

### Fix prediction

| Change | Predicted move of this **pass’s** ~59 ms | Confirm |
|---|---|---|
| Warm run with new multi-pipe `groups=` labels; `--cost` each top pipe at those shapes with real-sized scratch/textures | Names which of the 22 own the ms; expect `8×8` texture pipes ≫ `32×1` buffer pipes offline once traffic is real | `VICTORY_TRACE_GPU_PASSES=1` headless 90 s; compare top label `groups=` to `--cost` |
| `VICTORY_INDIRECT_COMMANDS=1` | **&lt;10%** on this pass (only 22 cmds; not floor-bound) | same warm A/B |
| Cut or skip host-only siblings in the 22 if any are twins/extra | **~1/22 per removed equal pipe**, more if a removed pipe was a fat `8×8` | pass cmd list + kind traces |

---

## `983e955837be6c7b` — 35.7 ms/frame (bulk tiny UAV)

### What it is

| | |
|---|---|
| Container / DXIL | 776 / 2 724 bytes |
| Native | **80** dwords, 8 VGPRs, **wave64**, `[64,1,1]`, LDS 0 |
| Flow | 2 branches, 1 back-edge |
| Root | Table + 2 constant dwords |
| Tables | `slot0×1` → buffer **UAV** `dw4` @ `lb12` |
| Host | `root_srvs=1` (translated view of that UAV), `user_data_dwords=8` |

Minimal **per-tile buffer write** (constants → one UAV). Same world grid
family as companions `c6f6953bcc9ee1e0` (`[4,64,1]`, three UAVs) and
`9708d4b79d6c030e` (`[64,1,1]`, two UAVs) that share its bulk passes
(`983e×300–700`, `c6f6×…`, `9708×…`).

**Output:** one buffer UAV. Grid **`5×5×33` = 825 groups** (world common
shape; solo labels on this family show `groups=5x5x33`) → **52 800
threads/dispatch**. That is a **clustered / froxel-sized** grid (deep Z,
tiny XY), not 1080p.

### Real shape

Direct `Dispatch` at **`tpg=64x1x1` `groups=5x5x33`**, hundreds of times
per frame (~300 visible in tops; pass cmds ~1100 including companions).

### Cost model

```
groups=5x5x33:  real p50 0.006 ms   noop 0.005   # ≈ no-op
```

Body × ~300 ≈ 1.8 ms; pass ≈ 35 ms → **~30 µs/cmd launch floor × command
count** dominates (same regime as `reports/fewer-compute-commands.md`).
Bytes: one UAV touch × 825×64 threads × ~16 B ≈ **0.8 MiB/dispatch** ×
~300 ≈ **~0.25 GiB/frame** → **≪ 1 GB/s** vs ~400 GB/s M3 Max — **not
bandwidth-bound**.

### Over-run verdict

**Not over-running groups** for this hash offline (tpg match; shape is the
title’s 5×5×33). The waste is **repeating the same tiny pipeline hundreds
of times per CB**, not a too-large grid.

### Fix prediction

| Change | Predicted move of this **pass’s** ~35 ms | Confirm |
|---|---|---|
| `VICTORY_INDIRECT_COMMANDS=1` coalescing runs of this pipe | **~2×** (order: save ~300 cmds × ~30 µs ≈ 9 ms on this hash’s runs; more with companions) | warm A/B `VICTORY_TRACE_GPU_PASSES=1`; expect `983e×N` passes’ cmds → ~pipes |
| ALU micro-opts on this hash | **&lt;10%** | offline `--cost` already ≈ noop |

---

## `603fc8be4bf3c3ca` — 13.8 ms/frame (bulk table + texture UAV)

### What it is

| | |
|---|---|
| Container / DXIL | 10 120 / 21 640 bytes |
| Native | **800** dwords, 40 VGPRs, **wave64**, `[64,1,1]`, LDS 0 |
| Flow | 30 branches, 12 back-edges |
| Root | 2 tables + 4 constant dwords |
| Tables | `slot0×30` SRVs (buffers `dw4` + **one texture SRV `dw8`** @ `lb74`); `slot1×3` → **texture UAV `dw8`** @ `lb10` + 2 CBVs |
| PSO | `staticThreadgroupMemoryLength=256` (host lowering; native LDS 0) |

**Tiled/clustered lighting-style** compute: many buffer SRVs + sample a
texture + **write a texture UAV**, driven by 4 root constants. Same
`[64,1,1]` wave64 class as 983e, heavier body and image traffic.

**Output:** texture UAV (table slot1). With the world **`5×5×33`** grid,
the natural output extent is that **825-cell cluster volume** (not a
fullscreen UAV from this tpg alone).

### Real shape

First-hash bulk passes ~775 cmds / ~14 ms; this hash ~100–116× per such
pass among ~38 pipes. Shape **assumed `5×5×33`** with companions (same
bulk as 983e’s world grid; no solo `groups=` line for this hash in run
348). Confirm with the new multi-pipe labels.

### Cost model

```
groups=5x5x33:  real p50 0.016 ms   noop 0.005   # ~3× body, still tens of µs
```

~100 dispatches × 0.016 ≈ 1.6 ms body vs ~14 ms pass → **still mostly
dispatch floor**, with a **larger body + texture UAV** than 983e (H2
amplifier when real descriptors are bound; scratch understates).
Bandwidth at 5×5×33 texture UAV (e.g. one RGBA16F texel per thread):
~52 800 × 8 B ≈ **0.4 MiB/dispatch** × ~100 ≈ **40 MiB/frame** plus up to
30 SRV reads — still **≪ Mac peak** unless each thread streams large
buffer ranges (plausible; scratch cannot show it).

### Over-run verdict

**No evidence of wrong group counts** offline (tpg match; grid matches the
world’s known 5×5×33 family). Not a fullscreen over-dispatch of this
shader.

### Fix prediction

| Change | Predicted move of this **pass’s** ~14 ms | Confirm |
|---|---|---|
| `VICTORY_INDIRECT_COMMANDS=1` on this bulk CB | **~1.5–2×** (floor term) | warm A/B; cmds in `603fc…` first-hash passes drop toward pipe count |
| `--cost` at labeled `groups=` with real texture footprint | If real ≫ 0.016 ms toward in-game per-cmd, expect **memory-bound residual** after ICB | offline + warm |

---

## Cross-cutting

1. **Two regimes under three first-hash buckets:** fat 22-pipe memory/volume
   pass (`08ae…` key) vs bulk floor×cmds (`983e…`, `603fc…`).
2. **ICB (`VICTORY_INDIRECT_COMMANDS=1`)** is the lever for the two bulk
   buckets; it barely touches the fat pass.
3. **Fat pass** needs named `groups=` (landed in labels) + real descriptor
   traffic offline; suspect `8×8` texture siblings, not the 08ae buffer
   kernel, for most of the 59 ms.
4. **Mac bandwidth (~400 GB/s M3 Max)** is not the story for 983e/603fc at
   5×5×33 scratch sizes; it can matter inside the fat pass once textures
   are real.

### Confirm (offline already; warm next)

```bash
cargo run --release -p victory-metal -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/<hash> \
  --groups 5x5x33,240x135x1,4096x1x1 --iters 16

VICTORY_TRACE_GPU_PASSES=1 VICTORY_TRACE_FRAME_TIME=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Read top compute labels for groups= on the 22-pipe and bulk passes.

VICTORY_INDIRECT_COMMANDS=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Expect bulk first-hash ms down ~1.5–2×; 08ae pass nearly unchanged.
```

### Tests

```
cargo test -p victory-metal -p victory-gpu   # metal lib 76 ok; gpu lib 576 ok
cargo test -p victory-shader --lib           # 492 ok; 1 failed pre-existing
  emit::wave32_tests::a_branch_on_a_first_lane_read_is_not_uniform_across_the_halves
```

## Status

- **CONFIRMED (offline):** binding/tpg decode for all three; 983e @ `5x5x33`
  ≈ noop; 603fc @ `5x5x33` small body; 08ae is wave32 buffer-array kernel
  and only `×1` in a 22-pipe ~59 ms CB; `1bad…` @ `240x135x1` ≫ noop;
  corr(cmds,ms)≈0.48; harness output above.
- **ASSUMED:** 603fc world shape is `5x5x33`; fat-pass ms dominated by
  `8×8` texture siblings under real traffic; M1 absolute ms ~2× these M3
  numbers; ICB ~1.5–2× on bulk first-hash passes.
- **BLOCKED:** none for offline. Exact `groups=` for the 22 pipes in run
  348 were not logged (label cap); next warm run with the updated labels
  closes that.
