# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip `fb372c73`. Worktree `wt-gfx2`.
Bans from `upstream/wt-consol2/reports/DIDNT-WORK.md` (no TITLE yield, no
4-way dispatch IC, no per-worker mirror APPLY, no offline-artifact FPS
claims, kill by PID only, `draws>=3000` for picture).

Binary: arm64 `target-gfx-base/release/victory`
sha16 `edebb091e7da2c49` (`file` = arm64). No push.

## 1. On-screen fault list (catalogue)

Sources: corpus `rca/graphics-sweeps/after-interp-half.tsv` (ok **4904** /
refused **1237** of 6141), prior picture notes, tip code gaps.

| Fault (what the user sees) | Evidence | Class |
|---|---|---|
| Flat / beige / washed world | Geometry draws 4k–8k; RT lighting off | **ambient stand-in ported** `#544`/`#678` (default-on via `VICTORY_AMBIENT`) |
| Blurry / wrong surfaces | Format / mip / UAV clear | `#690` IMAGE_FORMATS + UAV regions + ATTACHMENTS |
| Glimpses of geometry only | Shading dropped (`no_pipeline` / refused) | remaining refusals below |
| Missing effects / local light | Refused compute + order races | `#556` fills-before-order; `#419` open |
| Depth / shadow wrong | Non-base DSV clears dropped | `#690` DSV subresources (`depth_target_of`) |
| CPU texture writes stale | Dirty-row upload | `#703` not started |

### Corpus refusal classes (after interp-half)

| n | reason |
|--:|---|
| 317 | a lane mask read as data |
| 267 | other-width scalar |
| 174 | lane-mask join: several edges |
| 144 | not written by a scalar ALU |
| 93 | register joining mask and data |
| 62 | host-lanes join |
| 22 | first half of an interpolation |

### Picture gate status

**BLOCKED** — exclusive `draws>=3000` / `VICTORY_FRAME_DUMP=f2800` waiter
`runs/graphics-20261201-1905` still behind wt-detile pid 60973. Dump dir
`rca/graphics-after-attachments/` (binary now includes ambient). sha16
`edebb091e7da2c49`.

## 2. Community PRs

| PR | On tip before? | Action |
|---|---|---|
| **#556** fills before order | No | **Ported** |
| **#587** uint UAV clear | No | **Ported** |
| **#544** ambient RT-off stand-in | Missing | **Ported** `d90d7fb3` |
| **#678** ambient profile select | Needs #544 | **Ported** `fb372c73` |
| **#690** formats/UAV/attachments | No | IMAGE_FORMATS + UAV regions + **ATTACHMENTS** `1d667f7c` |
| **#703** dirty rows | Partial TextureSkip | Next |
| **#415** depth twins | Present | Skip |
| **#419** render barriers | Absent | Later |

## 3. Classes fixed (one commit each)

| Commit | Class | Gate |
|---|---|---|
| (earlier) | `#556` / `#587` / mask XOR / bitreplicate / interp-half | corpus +83 ok; picture pending |
| `0057ae14` | `#690` IMAGE_FORMATS | unit ok |
| `29c01e0b` | `#690` UAV_CLEAR_REGIONS | unit ok |
| `1d667f7c` | `#690` ATTACHMENTS RTV layers + DSV mip/slice | unit `depth_clear_and_draw…` + RTV mip/slice **ok** |
| `d90d7fb3` | `#544` Metal ambient stand-in (default-on) | ambient unit tests **5 ok** |
| `fb372c73` | `#678` ambient passes for active profile | unit `settings_default_to_the_stream_profile…` **ok** |

### Corpus (shader classes only)

| | tip | after mask | after interp-half |
|---|---:|---:|---:|
| ok | 4821 | 4838 | **4904** |
| refused | 1320 | 1303 | **1237** |
| REGRESSIONS | — | 0 | 0 |

Host classes (attachments/ambient) do not change corpus.

## 4. Frame cost

**BLOCKED** — no exclusive A/B yet. ASSUMED: attachments = extra Metal views
(correctness); ambient adds a few full-screen compute/blit passes — watch
wall/gpu on the gated run; if wall rises, report cost and leave
`VICTORY_AMBIENT=0` as escape.

## 5. Verdicts

- **CONFIRMED** — corpus 4904/1237 after interp-half; ATTACHMENTS unit-green;
  ambient `#544`/`#678` unit-green (5 tests); binary arm64 sha16
  `edebb091e7da2c49`.
- **ASSUMED** — ambient stand-in is the main fix for beige RT-off interiors;
  DSV mip/slice restores shadow/depth attachments tip previously dropped.
- **BLOCKED** — picture screenshots at `draws>=3000`, live refusal delta,
  frame-cost A/B until waiter runs (wt-detile holds game).
- **BLOCKED** — `#703` dirty-row upload; `#419` barriers; large remaining
  shader refusal classes (lane-mask-as-data / other-width).

## 6. What's next

1. When waiter frees: dump `f2800`, summarise refusals, name surfaces/effects
   that came back vs beige baseline.
2. If still beige with ambient on: TRACE_TARGETS / PASS walk.
3. `#703` dirty rows; then next shader refusal class.
