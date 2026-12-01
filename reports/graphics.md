# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip `29c01e0b`. Worktree `wt-gfx2`.
`DIDNT-WORK.md` was **not on disk**; bans taken from `LESSONS.md` + Status
(no TITLE yield, no 4-way dispatch IC re-run, no per-worker mirror APPLY,
no offline-artifact FPS claims, kill by PID only, `draws>=3000` for picture).

Binary after classes: arm64 `target-gfx-base/release/victory`
sha16 `b9b63d874e76e9c1` (`file` = arm64). No push.

## 1. On-screen fault list (catalogue)

Sources: tip corpus sweep `rca/graphics-sweeps/baseline-tip.tsv`
(ok **4821** / refused **1320** of 6141), live world log
`runs/lsfix-bisect-locksplit-20261201-003129` (18 unique refusal lines at
world bind storm), and prior picture notes (`visuals-landed.md`,
`debug-graphics`).

| Fault (what the user sees) | Evidence | Class |
|---|---|---|
| Flat / beige / washed world | Geometry draws (`recorded` 4k–8k) with missing lighting/ambient; RT off | missing ambient stand-in (`ambient.rs` **absent** on tip); refused lighting computes |
| Blurry / wrong surfaces | Format / sampler / mip / UAV clear wrong | `#690` IMAGE_FORMATS **ported**; remainder of #690 (UAV regions, RTV layers) still open; `#587` uint clear was `v as f32` |
| Glimpses of recognisable geometry only | Shading passes dropped (`no_pipeline` / refused) | top refusals below |
| Missing effects / local light | Refused compute + barrier/order races | `#556` fills after order event; `#419` RENDER_BARRIERS closed upstream |
| Depth / shadow wrong | Twin / UAV clear bits | depth twins present; uint clear was wrong (`#587`) |

### Tip corpus refusal classes (largest first, baseline-tip)

| n | reason |
|--:|---|
| 326 | a lane mask read as data |
| 282 | other-width scalar (lane mask holding lanes elsewhere) |
| 174 | lane-mask join: data, several edges |
| 143 | not written by a scalar ALU |
| 92 | register joining a lane mask and data |
| 87 | first half of an interpolation |
| 62 | lane-mask join: data, on the host's lanes |
| … | smaller (CB descriptor-as-data, view swizzle #407, root UAV, …) |

Live world (warm cache, 18 unique): other-width, host-lanes join, view
swizzle, root UAV, compressed integer export, dword outside descriptor.

### Picture gate status

**BLOCKED** (session start) — shared `game.lock` / other victory PIDs
(`wt-g4` then `wt-g5`) held the machine through triage + first classes.
Baseline dump dir prepared empty:
`rca/graphics-baseline-20261201-180041/`. After-class dump dir:
`rca/graphics-after-interp-half/` (sha16 `74b7e3011c1f8702`). Exclusive
`draws>=3000` / `VICTORY_FRAME_DUMP=f2800` run queued when the other
game exits (see §6 if landed this session).

## 2. Community PRs (read before writing)

| PR | State on BareMetal | On tip before this branch? | Action |
|---|---|---|---|
| **#556** fills before order event | CLOSED (#478) | **No** — signalled order event then encoded fills | **Ported** `33b652e3` |
| **#587** uint UAV clear bits | MERGED | **No** — `values.map(\|v\| v as f32)` | **Ported** `ab94ce3c` |
| **#678** ambient for active profile | MERGED | **N/A** — `ambient.rs` missing entirely | **BLOCKED** — needs ambient stack first |
| **#690** formats/samplers/mips/twins/UAV | MERGED | **No** | **IMAGE_FORMATS** `0057ae14` + **UAV_CLEAR_REGIONS** `29c01e0b`; twins already fuller on tip; RTV layers / `#703` next |
| **#703** texture write / dirty rows | MERGED | **No** | Next host class |
| **#415** depth twins part 1 | CLOSED | DepthTwin already on tip | Skip / later planner parts |
| **#419** render barriers | CLOSED | Not present as `RENDER_BARRIERS` | Candidate after picture baseline |

Also harvested BareMetal `44400a0b` lighting mask fixes and `4e157d4c`
interpolation-half export (not numbered in the brief list).

## 3. Classes fixed (one commit each)

| Commit | Class | Gate |
|---|---|---|
| `33b652e3` | `#556` refused-pass fills **before** queue order event | unit order rationale; picture **BLOCKED** (no exclusive run) |
| `ab94ce3c` | `#587` uint UAV clear preserves channel bits (f64 exact clear) | port + module tests; picture **BLOCKED** |
| `e44b14cf` | lane-mask/data **pair XOR swap** → data stays a number | unit ok |
| `782522b0` | wave64 **bitreplicate EXEC** → mask number (not other-width) | unit ok |
| `fa787ef4` | leftover **first-interp half** → 0 in compressed colour export (BareMetal `4e157d4c`) | unit `compressed_export_of_a_half_left_from_a_first_interpolation_half` **ok**; corpus below |
| `0057ae14` | `#690` **IMAGE_FORMATS** Sint/SNORM/signed-BC DXGI → Metal | unit `native_image_formats_match_layout_and_descriptor_types` **ok**; picture **pending** |
| `29c01e0b` | `#690` **UAV_CLEAR_REGIONS** mip/slice/rect (+ Sint bits) | unit `unordered_clear_keeps_pixels_outside_the_requested_mip_slices_and_rect` **ok**; picture **pending** |

### Corpus after shader classes

`baseline-tip.tsv` → `after-mask-classes.tsv` → `after-interp-half.tsv`

| | tip | after mask | after interp-half |
|---|---:|---:|---:|
| ok | 4821 | 4838 | **4904** |
| refused | 1320 | 1303 | **1237** |
| Newly translated (vs prior) | — | **17** compute | **66** pixel (65 first-interp + 1 ALU-mask) |
| REGRESSIONS | — | **0** | **0** |
| Output changed (ok→ok) | — | — | **25** pixel (ASSUMED: half export now resolves via `value_half` / zero-fill on already-ok compressed paths; no refusal churn) |

First-interp class: **87 → 22** remaining (pixel). BareMetal reported 63/85 on
their corpus; we cleared **65/87** on refused-299.

Top remaining after interp-half: lane-mask-as-data (vertex 293), other-width
(compute 267), several-edges join (174), ALU-not-written (110+), join mask+data
(93).

## 4. Frame cost

**BLOCKED** — no same-tree A/B wall/gpu with `draws>=3000` while another
agent held the game. Expectation (ASSUMED): `#556`/`#587`/`#690` formats are
correctness-only on the default path; shader classes add translated
draws/dispatches that should not raise wall if GPU-bound the same way
`visuals-landed` recovered draws/frame cheaply.

## 5. Verdicts

- **CONFIRMED** — tip corpus 4821 ok / 1320 refused; top class was lane-mask
  as data (326) and other-width (282); first-interp was 87 pixel.
- **CONFIRMED** — `#556` order bug present; fixed.
- **CONFIRMED** — `#587` uint clear cast bug present; fixed.
- **CONFIRMED** — lighting subclasses (XOR swap + bitreplicate) unit-green;
  corpus +17 compute / 0 reg.
- **CONFIRMED** — interpolation-half export class unit-green; corpus **+66**
  pixel / 0 reg; first-interp refusals 87→22.
- **CONFIRMED** — `#690` IMAGE_FORMATS unit-green (layout + descriptor types).
- **CONFIRMED** — `#690` UAV_CLEAR_REGIONS unit-green (mip/slice/rect).
- **ASSUMED** — lighting + interp-half pixel programs move recognisable
  shading/effects back on screen once pipelines bind.
- **ASSUMED** — IMAGE_FORMATS + UAV regions fix wrong/washed *surfaces* (not
  the beige lighting plate; that needs ambient / `#678`).
- **BLOCKED** — picture screenshots at `draws>=3000`, live refusal-count
  delta, and frame-cost A/B until exclusive run completes (waiter
  re-queued under `runs/graphics-*` behind wt-g5).
- **BLOCKED** — `#678` ambient (module absent); `#703` dirty rows not started.

## 6. What's next

1. Exclusive catalogue/A/B: `VICTORY_FRAME_DUMP=f2800`, comma-list
   `VICTORY_KEYS` covering the whole run, record sha16 `b9b63d874e76e9c1`,
   dump under `rca/graphics-after-interp-half/`, compare refusals vs prior
   world log.
2. If picture still beige after shaders+formats: ambient stack for `#678`.
3. Next shader refusal class: lane-mask-as-data / other-width remainder.
