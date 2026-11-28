# Shader refusals — restore refused draws (next-000367)

Refs #641 (related #540, tracking #4).

## Corpus

| | |
|---|---|
| Path | outside the repo (`rca/refused-299`) |
| Size | **6141** containers (refused dump from an earlier boot/world run) |
| Sweeps | `rca/shader-refusals-sweeps/baseline-main.tsv` → `after-dword5.tsv` |

Live run `next-000367` (unique refused lines) for context — not the corpus tally:

| n | reason |
|--:|---|
| 60 | a lane mask holding lanes elsewhere read as data: a program input |
| 55 | a descriptor's address or format read as data: an image's dwords 5 to 7 |
| 45 | a lane-mask join of an untracked mask: data, at a join of several edges |
| 22 | a descriptor's address or format read as data: a buffer's dword 1 (…) |

Aggregated by prefix, descriptor address/format was the largest live class (87).

## Corpus baseline (`origin/main` @ `26817285`)

`sweep`: **ok 4584 / refused 1557**.

Top refusal reasons (by count):

| n | stage | reason |
|--:|---|---|
| 273 | vertex | a lane mask read as data |
| 207 | compute | a lane mask holding lanes elsewhere: a program input |
| 200 | compute | a descriptor's address or format read as data: an image's dwords 5 to 7 |
| 162 | compute | a lane-mask join of an untracked mask: data, at a join of several edges |
| 8 | pixel | an image's dwords 5 to 7 |

(**208** containers on the image dwords 5–7 class.)

## Fix (this commit)

In `Lower::descriptor_data`, rebuild GFX10 image **dword 5** from `getDimensions`:

- `MAX_MIP` [7:4] = view mip count − 1 (same `levels` as dword 3's last level)
- `ARRAY_PITCH` [3:0] = 1 only for a 3D UAV, else 0
- `PERF_MOD` [22:20] = 4 (as Mesa writes)

Guess (marked in code + `docs/native-host.md`): the view's mip count is the resource's. Dwords **6–7** (metadata address / compression) stay refused as `an image's dwords 6 to 7`.

Unit test: `gfx_refusal_tests::image_descriptor_dword_5_reads_as_data_and_6_to_7_stay_refused`.

## Sweep after

`sweep`: **ok 4587 / refused 1554** (+3 ok).

`tools/corpus/compare.sh baseline-main.tsv after-dword5.tsv`:

| | |
|---|---|
| Newly translated | **3** (compute) |
| REGRESSIONS | **0** |
| Other reason now | **0** |
| Output changed | **3566** (ok before and after) |

Newly translated (was image dwords 5–7):

- `compute_7bc776ad7536135c`
- `compute_cd4e49742135ce3b`
- `compute_e487768c1c93ecf7`

Image class after: **197** compute + **8** pixel still refuse, now as **dwords 6 to 7** (metadata).

### Why 3566 fingerprints changed

Every program that already translated and ran `descriptor_data` for an image now emits the dword-5 rebuild beside dwords 1–4 (same unconditional path). Shaders that never read dword 5 still get those extra DXIL ops in the fingerprint; behaviour for previously translating programs is unchanged (dword 5 was `Missing` and unread, or overwritten before use). No regression and no “other reason” moves.

## Verdict

- **CONFIRMED** — +3 newly translated from the image dwords 5–7 class; 0 regressions; unit tests green (`cargo test -p victory-shader`: 421 passed).
- **ASSUMED** — view mip count ≡ resource mip count for `MAX_MIP`; `PERF_MOD = 4`; `ARRAY_PITCH` only for 3D UAV.
- Remaining 205 image-meta refusals need a separate commit (dwords 6–7), or a different top class next (`a program input` lane mask, #574).
