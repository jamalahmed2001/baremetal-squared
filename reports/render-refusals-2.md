# Render refusals 2 — image dwords 6–7 + spilled lane-mask joins

Branch `fix/shader-refusals` in `wt-shaders` (upstream fork). Continues
`reports/shader-refusals.md` (dword 5) and the texvis harvest
(`#466` / `#448` / `#387`, ~92 of 355 dropped draws). Goal: the remaining
two world classes (~104 draws).

Corpus: `rca/refused-299` (6,141 containers). Sweeps outside the repo under
`rca/shader-refusals-sweeps/`. Bar: **no regressions**.

## Commits (this tree)

| Commit | Class |
|---|---|
| `c0a78f8b` | image dword 5 from getDimensions (prior) |
| `d5941e6c` | image dwords 6–7 as 0 (no host DCC) — `#540` remainder |
| `843b44f1` | spilled lane-mask joins numbered — `#574` |
| `900e40d4` | harvest `#650` load metallib from memory |

## Class 1 — image dwords 6–7 (`#540` remainder)

### What the host can answer

GFX10 WORD6/WORD7 are compression / DCC metadata (COMPRESSION_EN,
META_DATA_ADDRESS, …). Mesa leaves both dwords **0** before filling a DCC
address. The Metal host has **no DCC**, so **0 / 0** is the host value for
every view it serves — same pattern as dword 5 from `getDimensions`.

Live uses in the refused class (sampled) are float math and VGPR spills of
those bits, not metadata-address walks. A program that needs a real DCC
pointer still cannot be served on Metal; that case was not observed as the
blocking read in this corpus.

### What the host cannot answer

After dwords 6–7 become 0, **190** compute containers that were on this class
move to **`an image's base address (dword 0)`**. The host does not give image
base addresses through `descriptor_data` (nor through the view-address table’s
known bits). That is a separate refusal; do not invent a title GPU VA.

### Sweep (`after-dword5.tsv` → `after-dword67.tsv`)

| | |
|---|---|
| ok | 4587 → **4595** (+8) |
| Newly translated | **8** (all pixel; were image dwords 6–7) |
| REGRESSIONS | **0** |
| Other reason now | 199 (190 → image base address dword 0; 7 → program input) |
| Output changed | 10 (compute; zeros for 6–7 on already-ok paths) |

Newly translated: `pixel_02920b525799df26`, `pixel_1d783acf6fcb0de6`,
`pixel_282f76d97ade36eb`, `pixel_3070134f7b8f7386`, `pixel_752cf40838dc92a9`,
`pixel_898561fb8b869dc7`, `pixel_ea1cc95c56625669`, `pixel_eb6595ffa2feb8c6`.

Unit test: `image_descriptor_dwords_5_to_7_read_as_data`.

## Class 2 — lane-mask “program input” (`#574`)

### Re-check after dwords 6–7

Program-input count stayed **209** after dword 5, then **216** after dwords
6–7 (7 image-class computes advanced into this message). Upstream’s write-up
holds: this class sits behind image / buffer descriptor data refusals.

### Fix

`mask_number` now:

1. Follows `st.restored` (mask spilled to a VGPR lane and read back).
2. Joins all-mask phis as **numbers** (preserves inactive-lane bits a ballot
   at the join would drop).
3. Names refusals via `unwritten_mask`: spill-join vs bare join vs live-in
   (“program input”), instead of always “a program input”.

### Sweep (`after-dword67.tsv` → `after-spill-mask.tsv`)

| | |
|---|---|
| ok | 4595 → **4623** (+28) |
| Newly translated | **28** (all pixel) |
| REGRESSIONS | **0** |
| Other reason now | 227 (mostly former program-input compute) |
| Output changed | 29 |

Newly translated breakdown:

| n | was |
|--:|---|
| 20 | not written by a scalar ALU instruction |
| 6 | shifted on the host's lanes |
| 2 | a program input |

Former program-input **compute** (214) largely advances, as `#574` predicted:

| n | now |
|--:|---|
| 108 | image base address (dword 0) |
| 53 | written by a scalar instruction of the other width |
| 27 | not written by a scalar ALU instruction |
| 12 | register joining a lane mask and data |
| 7 | buffer dword 1 |
| 3 | buffer dword 3 |
| … | smaller |

So the spill-join path unblocks the class into the next walls (image dword 0,
buffer fields, width mismatch). Those are not solved here.

Tests: `a_mask_spilled_to_a_vgpr_lane_and_read_back_at_a_join_has_a_number`,
`a_join_of_two_compares_is_no_spilled_mask`; full `victory-shader` 423 passed.

## Combined vs dword-5 baseline

`after-dword5.tsv` → `after-spill-mask.tsv`: **+36** ok (4587 → 4623),
**0 regressions**.

## `#650` — load Metal libraries from memory

Harvested as `900e40d4`. `newLibraryWithData` on owned `DispatchData` instead
of temp-file write/delete. `victory-metal` lib tests: 47 passed.

**ASSUMED** load-time effect: removes one temp-dir write + unlink per metallib
load (vertex/pixel/mesh/compute); no shader-translation change. Not timed on a
world boot in this session.

## World run (recovered draws)

Baseline ranking (`next-000376`, texvis report): **52** program-input + **52**
image dwords 5–7 among 355 dropped draws.

World binary: arm64 build of the texvis tree + the three shader commits
(`wt-texvis/target-refusals2/release/victory`, sha `4ec102a93fc73425…`),
harness `…/T/opencode/arm-fast.sh` n=421, budget
`VICTORY_METAL_TEXTURE_BUDGET_MB=4348` + `VICTORY_TEXTURE_DROP_TOP_MIP=1`.
Quarantine: build finished before run. Log:
`Native-Victory-arm64-recomp/runs/next-000421.log` (329 s, frame 3480, rc 143
TERM).

`run-summary.sh --compare next-000376 next-000421` (unique reason+shader):

| before | after | change | reason |
|------:|------:|-------:|---|
| 52 | 0 | **−52 gone** | image dwords N to N |
| 52 | 0 | **−52 gone** | program input |
| 1 | 78 | **+77** | image base address (dword 0) |
| 9 | 30 | +21 | lane mask … other width |
| 0 | 5 | +5 | not written by a scalar ALU |
| 253 | 251 | −2 | all refused lines |

Both target **reason strings** stop dropping draws. Most of those programs
still refuse under the next wall (especially image dword 0), so **net unique
refused shaders only fall by 2**. Corpus newly translated (+36) are mostly
pixel containers not bound in this world window.

**CONFIRMED recovered as named classes: 52 + 52 = 104 draw-slots cleared.**
**CONFIRMED net newly translating in this world log: ~2 unique refused
shaders.** Remaining drop mass sits on image dword 0 / other-width / buffer
fields.

## What remains refused (and why)

| Class | Why |
|---|---|
| Image **base address (dword 0)** as data | Host has no title GPU VA for images in `descriptor_data` / view-address known bits |
| Buffer dword 1 / 3 as data | Address high bits, stride/swizzle, format — still Missing where unread by host tables |
| Lane-mask “other width” / VALU-written | Wave32/64 width mismatch or non-SOP writers after spill unblocks |
| Lane-mask join of untracked mask | Separate join classes (`#434` / `#444` partially harvested) |
| Real DCC metadata pointer | Host has no DCC; zeros are wrong if a shader walks metadata by address |

## Verdict

- **CONFIRMED** — dwords 6–7 as 0: +8 newly translated, 0 regressions; spill-mask
  joins: +28 newly translated, 0 regressions; unit tests green.
- **ASSUMED** — host views are uncompressed (WORD6/7 = 0); `#650` saves temp-file
  I/O per library load without changing translation.
- **BLOCKED** (next wall) — image base address dword 0 for ~190 corpus computes /
  the bulk of the old program-input compute set after `#574`; host cannot invent
  that VA.
