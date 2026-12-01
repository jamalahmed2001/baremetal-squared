# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip `1d667f7c`. Worktree `wt-gfx2`.
Bans from `upstream/wt-consol2/reports/DIDNT-WORK.md` + LESSONS (no TITLE
yield, no 4-way dispatch IC, no per-worker mirror APPLY, no offline-artifact
FPS claims, kill by PID only, `draws>=3000` for picture).

Binary after attachments: arm64 `target-gfx-base/release/victory`
sha16 `73c6a62eaeed366d` (`file` = arm64). No push.

## 1. On-screen fault list (catalogue)

Sources: tip corpus sweep `rca/graphics-sweeps/after-interp-half.tsv`
(ok **4904** / refused **1237** of 6141), live world notes, prior picture
reports (`visuals-landed.md`, `debug-graphics`).

| Fault (what the user sees) | Evidence | Class |
|---|---|---|
| Flat / beige / washed world | Geometry draws (`recorded` 4k–8k) with missing lighting/ambient; RT off | ambient stand-in (`ambient.rs` **absent** on tip); refused lighting computes |
| Blurry / wrong surfaces | Format / sampler / mip / UAV clear wrong | `#690` IMAGE_FORMATS + UAV regions **ported**; RTV/DSV attachments **ported** this session |
| Glimpses of recognisable geometry only | Shading passes dropped (`no_pipeline` / refused) | top refusals below |
| Missing effects / local light | Refused compute + barrier/order races | `#556` fills before order event; `#419` still open |
| Depth / shadow wrong | Twin / non-base DSV clears dropped | `#690` DSV subresources **ported** (`depth_target_of`) |
| CPU texture writes stale | Dirty rows / write tracking | `#703` not started (tip has `TextureSkip`, not BM dirty-row upload) |

### Tip corpus refusal classes (after interp-half)

| n | reason |
|--:|---|
| 317 | a lane mask read as data |
| 267 | other-width scalar (lane mask holding lanes elsewhere) |
| 174 | lane-mask join: data, several edges |
| 144 | not written by a scalar ALU |
| 93 | register joining a lane mask and data |
| 62 | lane-mask join: data, on the host's lanes |
| 22 | first half of an interpolation (was 87) |
| … | smaller (CB descriptor, view swizzle #407, root UAV, …) |

### Picture gate status

**BLOCKED** — exclusive `draws>=3000` / `VICTORY_FRAME_DUMP=f2800` run
queued as `runs/graphics-20261201-1905` (sha16 `73c6a62eaeed366d`) behind
other `victory` PIDs. Dump dir: `rca/graphics-after-attachments/`.

## 2. Community PRs (read before writing)

| PR | State on BareMetal | On tip before this branch? | Action |
|---|---|---|---|
| **#556** fills before order event | CLOSED (#478) | **No** | **Ported** `33b652e3` |
| **#587** uint UAV clear bits | MERGED | **No** | **Ported** `ab94ce3c` |
| **#678** ambient for active profile | MERGED | **N/A** — `ambient.rs` missing | **BLOCKED** — needs `#544` ambient stack first |
| **#690** formats/samplers/mips/twins/UAV | MERGED | **No** | IMAGE_FORMATS `0057ae14` + UAV_CLEAR_REGIONS `29c01e0b` + **ATTACHMENTS** `1d667f7c` |
| **#703** texture write / dirty rows | MERGED | Partial (`TextureSkip`) | Next host class |
| **#415** depth twins part 1 | CLOSED | DepthTwin already on tip | Skip / later planner parts |
| **#419** render barriers | CLOSED | Not present as `RENDER_BARRIERS` | Candidate after picture baseline |

## 3. Classes fixed (one commit each)

| Commit | Class | Gate |
|---|---|---|
| `33b652e3` | `#556` refused-pass fills **before** void order event | unit order rationale; picture **BLOCKED** |
| `ab94ce3c` | `#587` uint UAV clear preserves channel bits | port + module tests; picture **BLOCKED** |
| `e44b14cf` | lane-mask/data **pair XOR swap** → data stays a number | unit ok |
| `782522b0` | wave64 **bitreplicate EXEC** → mask number | unit ok |
| `fa787ef48` | leftover **first-interp half** → 0 in compressed colour export | corpus +66 pixel / 0 reg |
| `0057ae14` | `#690` **IMAGE_FORMATS** Sint/SNORM/signed-BC DXGI → Metal | unit ok |
| `29c01e0b` | `#690` **UAV_CLEAR_REGIONS** mip/slice/rect (+ Sint bits) | unit ok |
| `1d667f7c` | `#690` **ATTACHMENTS** RTV layers + DSV mip/slice shared by clear/draw | unit `depth_clear_and_draw_binding_share_the_dsv_mip_and_slice` + RTV mip/slice **ok**; picture **pending** |

### Corpus after shader classes

| | tip | after mask | after interp-half |
|---|---:|---:|---:|
| ok | 4821 | 4838 | **4904** |
| refused | 1320 | 1303 | **1237** |
| Newly translated | — | **17** compute | **66** pixel |
| REGRESSIONS | — | **0** | **0** |

ATTACHMENTS is host-only (no corpus delta).

## 4. Frame cost

**BLOCKED** — no same-tree A/B wall/gpu with `draws>=3000` while another
agent held the game. Expectation (ASSUMED): attachments are correctness-only
(extra Metal texture views for non-base DSV/RTV); should not raise wall if
GPU-bound the same way.

## 5. Verdicts

- **CONFIRMED** — tip corpus 4904 ok / 1237 refused after interp-half.
- **CONFIRMED** — `#556` / `#587` / lighting subclasses / interp-half / IMAGE_FORMATS / UAV regions unit-green.
- **CONFIRMED** — `#690` ATTACHMENTS unit-green: non-base DSV clear+bind share identity; RTV mip/slice still green; layered RTV shape accepted.
- **ASSUMED** — DSV mip/slice binding restores shadow/depth passes that tip previously dropped (`native_dsv_base_view` filter).
- **ASSUMED** — lighting + interp-half pixel programs move recognisable shading back once pipelines bind.
- **BLOCKED** — picture screenshots at `draws>=3000`, live refusal-count delta, frame-cost A/B (waiter `runs/graphics-20261201-1905`).
- **BLOCKED** — `#678` ambient (module absent); `#703` dirty-row upload not started; `#419` barriers.

## 6. What's next

1. Exclusive catalogue/A/B once waiter frees: dump under
   `rca/graphics-after-attachments/`, compare refusals vs prior world log,
   name which surfaces/effects came back.
2. If picture still beige: port `#544` ambient stack, then `#678` profile select.
3. Next host class: `#703` dirty-row uploads (opt-in write tracking).
4. Next shader class: lane-mask-as-data / other-width remainder (hard — BM
   docs say several-edges need stale-joins guess).
