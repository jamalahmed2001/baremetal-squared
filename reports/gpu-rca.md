# World-frame GPU bill (~177 ms for ~4,300 draws)

## Finding (given; not re-derived)

Warm world frame on this M1 host: ~420–520 ms host CPU plus **~177 ms GPU** for
~4,300 draws and ~7,000 dispatches. Console whole frame ≈ 33 ms. Series S GPU is
~1.5× slower than this M1, not 5×, so the host asks for ~5× the work or runs
shaders ~5× slower.

Already ruled out by measurement:

| Candidate | Result |
|---|---|
| Resolution | 1080p output did not change the GPU number |
| Command count / gate batching | ~2,800 fewer gate dispatches (−37% commands) cut GPU only ~4% |
| `use_resource` | 17× *higher* on the faster Rosetta run |
| Arm “1 fps” | cold-cache first-run artifact |

## Instrumentation (`VICTORY_TRACE_GPU_PASSES=1`)

Apple Silicon does not expose Metal’s timestamp counter set, so encoder-boundary
sample buffers are not available. The switch therefore:

1. Forces **one submission pass per command buffer** (same split as
   `VICTORY_PASSES_PER_BUFFER=1`).
2. Opens a pass id with kind + count-only label (`compute` / `render` / `mesh` /
   `blit` / `clear`, cmds, gates, mesh_extra).
3. On buffer completion, attributes `GPUStartTime`/`GPUEndTime` to that pass.
4. At each `glue::present`, logs `gpu passes:` with kind totals (ms, share,
   passes, cmds, gates, mesh_extra) and the top 12 heaviest passes.

Code: `crates/victory-metal/src/gpu_passes.rs`, wired in `gfx.rs` `submit_passes`
/ `commit_piece` and `glue::present`. Documented in `docs/native-host.md`.
Unit tests cover attribution, equal split of a shared buffer, and labels (no
game bytes).

Absolute `total_gpu` can inflate versus an untraced run (extra CB overhead).
**Kind shares and top labels are the signal.** Compare beside
`VICTORY_TRACE_FRAME_TIME=1`’s whole-buffer `gpu=` / `gpu_span=`.

### Confirm run

```bash
# Warm caches first (one untraced world present), then:
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh --headless --seconds 90 <game folder>
# Read the warm-window `gpu passes:` lines (after cold pipelines settle).
```

## 1. Host work the console would not run

From code paths that encode GPU commands the Series GPU never sees:

| Extra | Where | Why console does not |
|---|---|---|
| **Indirect gates** | `gfx.rs` `encode_gate`: one (or batched) compute dispatch per indirect record / run before the real dispatch or draw | Count clamp + oversized-record guard; Metal reads raw indirect args with no host filter. Counted in `dispatches` and in pass `gates=`. Gate batching cut commands 37% / GPU 4% → gates are not the 5×. |
| **Depth-twin copies** | `twin.rs` + `BlitOp::CopyDepthPlane`: full-plane copies whenever UAV↔depth use flips | Console allows depth+UAV on one resource; Metal does not. Frame line `twin_copies`. Shows under kind `blit`. |
| **Mesh output splits** | `MeshPipelineDesc::more`: up to **4** mesh draws per title draw when vertex payload exceeds Metal’s limit | Console stores the full mesh output in one pass. `mesh_extra` and `mesh_split_drawn`. Kind `mesh`. |
| **Rectangular colour clears** | `encode_color_clear_rects`: scratch render clear + blit copies | Stand-in for console clear paths Metal lacks in that form. Kind `clear`. |
| **Targetless MSAA stand-in** | `targetless_samples`: 4× sample positions for conservative raster | Console has conservative raster; host shades four samples. Inflates fragment work in those light-volume passes (kind `render`). |
| **Per-pass Load/Store** | Render attachments default to Load+Store | Console can discard; host often reloads. Cost sits inside `render`/`mesh` intervals. |

None of these alone explains 5× if gates only moved GPU 4%. Together with
shader shape (below) they are the candidates the pass trace must rank.

## 2. Translated-shader shapes that can cost ~5×

Native options always set `wave32_host: true` (`native/shaders.rs`). Console
wave64 compute becomes **two host waves** (`emit/lower/halves.rs`):

| Shape | Mechanism | Plausible multiplier |
|---|---|---|
| **Wave64 → 2× host waves** | Every console wave is two Metal SIMD groups; occupancy and issue scale with wave count | ~2× wave launches on wave64 compute / mesh helpers |
| **Cross-half `xchg`** | Ballot / readlane / reductions / prefixes that cross the half: two group barriers + shared dword per thread per op | Adds barrier + LDS traffic on hot HDR / lighting compute |
| **Lockstep fallback** | Wave64 groups refused on divergent cross-lane ops re-translate so every thread follows one PC | Runs ~64× more scalar work per console wave on those shaders (rare but catastrophic if in the hot path) |
| **Spill / VGPR pressure** | Translator + MSC path; large VGPR programs spill to threadgroup/device memory | Bandwidth-bound passes inflate without more draws |
| **Missing / emulated intrinsics** | DPP, some LDS forms, whole-wave ops lowered through `xchg` or refused then lockstep | Same as cross-half / lockstep |
| **Mesh ×4** | Split mesh runs the mesh function up to four times | Up to 4× mesh stage for those pipelines |

A pure “2× waves” story gets to ~2×, not 5×. Reaching ~5× needs either
(a) host-extra *passes* dominating (twins + splits + clears + loads), or
(b) a hot compute/mesh category whose lowered shape is several times denser
(barriers, lockstep, spill), or (c) both.

## 3. Ranked hypotheses and falsifiable predictions

### H1 (primary) — Mesh + lighting compute dominate, not gates/blits

**Claim:** Of the ~177 ms, the plurality is `mesh` and/or `compute` kind GPU
time from translated world shading (G-buffer mesh, deferred/HDR compute), not
gates, twin blits, or clears.

**Predict:** Warm `gpu passes:` shows `mesh` + `compute` ≥ **60%** of
`total_gpu`, with `gates` large in counts but not as a separate kind, and
`blit`+`clear` each **< 15%**. Top entries are mesh/render/compute with high
`cmds`, not tiny gate-sized blips.

**Confirm:** run above; if `blit`+`clear` ≥ 40% or top passes are clear/blit
labels, reject H1.

**Reject → next:** H2.

### H2 — Depth-twin + attachment traffic

**Claim:** Twin plane copies and Load+Store on large depth/HDR targets own a
large share of the 177 ms (host-only copies + bandwidth).

**Predict:** `blit` ≥ **25%** of attributed GPU, and/or top passes are blit
labels; frame line `twin_copies` scales with that share across two runs.

**Confirm:** same switch; also compare a window with fewer twin transitions if
one can be arranged without game content in-repo. If `blit` stays &lt; 10%,
reject H2.

### H3 — Wave64 lowering density on hot compute

**Claim:** Hot compute is wave64-on-wave32 with frequent `xchg`/lockstep, so
shaders are ~2–4× denser than console waves; with mesh splits this approaches
~5× without many extra passes.

**Predict:** `compute` ≥ **40%** of GPU; top compute passes have modest `cmds`
but large ms/cmd. A/B with `VICTORY_NO_LOCKSTEP=1` (if those shaders still
translate) changes that share; if lockstep is rare in the hot set, ms/cmd stays
high → spill/xchg rather than lockstep.

**Confirm:** `gpu passes:` + existing frame-time `dispatches`/`draws`; optional
lockstep A/B. If `compute` &lt; 20% while `mesh`/`render` dominate with high
`mesh_extra`, prefer H1 mesh-split over H3.

### H4 (residual) — Many thin passes / CB overhead

**Claim:** The 177 ms is partly measurement/serialization from many encoders
and (under the pass trace) one-CB-per-pass.

**Predict:** With the switch on, `total_gpu` is **materially higher** than
untraced `gpu=` from `VICTORY_TRACE_FRAME_TIME` alone (e.g. &gt; +20%), while
kind *shares* still match H1–H3. Untraced `gpu≈177` with traced
`total_gpu≫177` means use shares only; if untraced `gpu` itself collapses when
passes are coalesced differently (`VICTORY_PASSES_PER_BUFFER`), overhead is in
play.

**Confirm:** same build, warm window, switch off vs on; compare `gpu=` vs
`total_gpu`.

## Offline verdict (ASSUMED until the confirm run)

**Best present explanation without a live pass trace:** ~5× is mostly **shader
shape on real world work** (H1+H3: wave32 host doubling plus mesh splits and
cross-half traffic on lighting/G-buffer), with **host-extra gates already
falsified as the main term** (−4% GPU). Twins/clears (H2) are real but
secondary unless the pass trace says otherwise.

**Single strongest check:** one warm headless run with
`VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_PASSES=1`. If `mesh`+`compute`
own ≥60% of attributed GPU, H1 stands; if `blit` owns ≥25%, pivot to H2.

## Status

ASSUMED (instrumentation + offline ranking landed; live confirm run not taken
in this task — offline only).
