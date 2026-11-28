# Translated compute dispatch cost (~33 µs/cmd; one pass ~1.2 ms/cmd)

## Finding (given; not re-derived)

Warm world, run 344, `VICTORY_TRACE_GPU_PASSES=1` (see `reports/gpu-rca.md`):

```
compute 81%   mesh 15%   render 3%   blit 1%
top: compute 86.4 ms / 2,566 cmds  (~33 µs/cmd)
     compute 57.8 ms / 2,482 cmds  (~23 µs/cmd)
     compute 18.6 ms /    15 cmds  (~1.24 ms/cmd)
     compute 14.9 ms /   339 cmds
```

Console whole frame ≈ 33 ms. Series S GPU ≈ 1.5× slower than this M1, not 5–10×.
Resolution, command count / gates, `use_resource`, and the diagnostic itself are already
ruled out as the main term. **Compute owns ~81% of attributed GPU time.**

## Naming the shader(s)

Pass labels used to say only `compute cmds=N`. They now include the pipeline hash(es)
from `name_pipeline` (container blake3 prefix, same string as other traces), plus
`tpg=` (`numthreads`) and `groups=` / `indirect` / mixed `pipes=N hash×cmds`.

Code: `gpu_passes::compute_label`, `gfx::pass_label`, `name_pipeline` also stores names
when `VICTORY_TRACE_GPU_PASSES=1`. Off by default; documented in `docs/native-host.md`.

**Offline this session:** hashes are not in the given summary. The next warm confirm run
prints them in `top=[...]`. Until then the hot work is identified only by kind and
cmd density (bulk ~thousands of cmds at tens of µs; one thin pass of 15 cmds at ~1.2 ms).

## Wave-width rule (actual code)

Native host always translates with `Options { wave32_host: true, .. }`
(`crates/victory-gpu/src/native/shaders.rs`). Apple's MSC accepts `WaveSize(32)` only;
Apple GPUs run 32-lane SIMD groups (`emit/lower/halves.rs`).

| Console program | Host rule (`emit/lower.rs` + `halves.rs`) |
|---|---|
| Wave32, or group ≤ 32 lanes | No half-split; no `xchg` for wave ops |
| Wave64, group > 32 lanes | Emits `WaveSize(32)`; one console wave = **two host waves** in the group (flat ids `64n..64n+31` and `64n+32..64n+63`) |
| Cross-half ballot / readlane / reduction / prefix | Two **group barriers** + one TGSM dword per thread per op (`xchg` array) |
| Divergent cross-lane refuse → lockstep retry | Every thread follows one PC (`emit/lockstep.rs`); `VICTORY_NO_LOCKSTEP=1` disables |

`numthreads` is unchanged (`threads_of` / DXIL `[numthreads]`): a `[64,1,1]` group is still
64 threads, but they form two Metal SIMD groups and must meet at every `xchg` barrier.
World compute containers are predominantly wave64 in dumps documented in
`docs/native-host.md` (lockstep / HDR corpus notes); typical fixture group size is
`[64,1,1]` (`shader_tests::group_sizes_come_from_the_converted_container`).

A pure “2× waves” story reaches ~2×, not 5–10×. Extra density comes from **barrier + LDS
round-trips the console never does** (registers / wave ops stay in-wave on RDNA2), and
from rare lockstep / spill cases.

## Per-dispatch cost mechanisms (ranked)

### H1 (primary) — Wave64 → 2× host waves + cross-half `xchg` on hot compute

**Claim:** The bulk (~33 µs/cmd over thousands of cmds) and the outlier (~1.2 ms/cmd over
15 cmds) are translated wave64 compute. Host runs ~2× SIMD groups; every ballot / named
lane read / whole-wave reduce that crosses the half inserts two group barriers and a
shared-memory round trip. That matches “shaders cost ~5–10×” when those ops sit in the
inner path: issue width × barrier latency × TGSM traffic, not more draws.

**Why the 15-cmd pass is different:** either (a) the same mechanism on a **much larger
dispatch** (`groups=` product × `tpg` ≫ the bulk shaders), or (b) a denser shader
(more `xchg` sites / lockstep / spill) at similar size. The new label’s `hash` + `tpg` +
`groups` separates (a) from (b) without a second instrument.

### H2 — Lockstep on the 1.2 ms shader

**Claim:** That thin pass is a lockstep-retried wave64 program: every lane runs the full
scalarized wave PC. Catastrophic per dispatch, rare in the bulk set (bulk at 23–33 µs
would not fit a ~64× scalar blow-up on every cmd).

### H3 — Spill / VGPR pressure after MSC

**Claim:** Hot DXIL + MSC spills to threadgroup/device memory; bandwidth-bound without
more cmds. Plausible amplifier on top of H1; not the first thing the label proves.

### H4 — Host dispatch shape (thread-count rounding, gates)

**Claim:** `DispatchX` / `thread_counts` rounds up groups; gates add a tiny compute before
indirect. Already weakly falsified for the frame (−37% cmds → −4% GPU). Remains a few-%
term inside the compute kind.

## Falsifiable prediction

**Single strongest check:** one warm run with the new labels. Take the hash `H` on the
~1.2 ms/cmd pass (15 cmds).

1. If that label shows **large `groups=`** (thread count = groups×tpg on the order of
   millions) and `tpg` product ≥ 64 → predict **H1(a)**: cost is mostly work volume under
   wave32 host + `xchg`. A WaveSize(64)-capable host (unavailable on Metal) would cut that
   pass by about **~2×** from wave count alone; cutting cross-half sites (or fewer ballots)
   is needed for the rest of the 5–10×.
2. If `groups=` is modest but ms/cmd stays ~1.2 → predict **H1(b) or H2**: dense lowering.
   Then `VICTORY_NO_LOCKSTEP=1` on the same warm window: if `H` disappears or the 15-cmd
   pass drops out of the top (refused / not encoded), **confirm H2** and expect that pass’s
   ~18 ms to vanish (factor ≈ ∞ for that pass; frame GPU down by that share). If `H` still
   runs at ~1.2 ms/cmd, **reject H2** → stay on H1(b)/H3.

For the bulk ~33 µs passes: if top hashes have `tpg` product ≤ 32, **reject H1** for the
bulk (no half-split). If they are wave64-sized (`tpg` ≥ 64) and dominate cmds, **H1 stands**
for the 81% compute share.

### Confirm command

```bash
# Warm caches first (one untraced world present), then:
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Read warm-window `gpu passes:` top= labels (hash, tpg, groups).
# Optional lockstep A/B on the same build:
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 VICTORY_NO_LOCKSTEP=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Offline, for hash H from the label (kept container / dump outside the repo):
#   cargo run --release -p victory-shader --example sweep -- <corpus> --list <H.list> -j 4
# Quote hash, tpg, groups, and translate ok/refused only — no game bytes in-repo.
```

## Status

**ASSUMED** for the causal story (H1 primary; H2 for the 1.2 ms outlier until lockstep A/B).
Instrumentation + unit tests for hash/group labels: landed on `rca/shader-cost`.
Live confirm run not taken (offline task).
