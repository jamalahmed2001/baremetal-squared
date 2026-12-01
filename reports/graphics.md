# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip `5e022625`. Worktree `wt-gfx2`.
Bans from `upstream/wt-consol2/reports/DIDNT-WORK.md` (no TITLE yield, no
4-way dispatch IC, no per-worker mirror APPLY, no offline-artifact FPS
claims, kill by PID only, picture gate needs world content not splash).

## 1. On-screen fault list (catalogue)

Sources: corpus `rca/graphics-sweeps/after-interp-half.tsv` (ok **4904** /
refused **1237** of 6141), live run `runs/graphics-20261201-1933`
(sha16 `edebb091e7da2c49`, ambient+#690 tip), dump
`rca/graphics-after-ambient/f2800.{ppm,png}`.

| Fault (what the user sees) | Evidence | Class |
|---|---|---|
| Flat / beige / washed world | Live world: `no_pipeline` 7k–9k after first binds ~3896; RT off | ambient `#544`/`#678` ported (default-on); **world picture still pending** |
| Splash/key-art sharp, scene plane empty | f2800 present: PRESENTED 1920×1080 `draws 0 clears 1`; overlay draws 9 | dump is load art, not 3D world — see §Picture |
| Blurry / wrong surfaces | Format / mip / UAV clear | `#690` IMAGE_FORMATS + UAV regions + ATTACHMENTS |
| Glimpses of geometry only | Shading dropped (`no_pipeline` / refused) | other-width **just fixed**; remaining below |
| Missing effects / local light | Refused compute + order races | `#556` fills-before-order; `#419` open |
| Depth / shadow wrong | Non-base DSV clears dropped | `#690` DSV subresources |
| CPU texture writes stale | Dirty-row upload | `#703` not started (BM experimental write-watch) |

### Corpus refusal classes (after interp-half; before other-width)

| n | reason |
|--:|---|
| 317 | a lane mask read as data |
| **267** | **other-width scalar** ← this commit |
| 174 | lane-mask join: several edges |
| 144 | not written by a scalar ALU |
| 93 | register joining mask and data |
| 62 | host-lanes join |
| 22 | first half of an interpolation |

### Live refusals (run 1933, first-bind cluster ~3896..4102)

| n | reason |
|--:|---|
| **72** | other-width scalar (top live class; matches corpus #2) |
| 43 | several-edges join |
| 31 | not written by a scalar ALU |
| 19 | register joining mask and data |
| 16 | host-lanes join |

### Picture gate status

| Dump | draws (recorded) | What it shows | Verdict |
|---|---|---|---|
| `rca/graphics-after-ambient/f2800.png` | ~9.7k at frame 2816 | Sharp Leonida key-art / load plane; presented RT `draws 0` | **CONFIRMED splash, not world** — does not score ambient/world shading |
| World `f4000` after other-width | queued `runs/graphics-20261201-1950-world` | behind wt-mem victory | **BLOCKED** on exclusive lock |

Binary for ambient dump: arm64 `target-gfx-base/release/victory` sha16
`edebb091e7da2c49`. Next binary: `target-gfx-ow` @ `5e022625`.

## 2. Community PRs

| PR | On tip before? | Action |
|---|---|---|
| **#556** fills before order | No | **Ported** |
| **#587** uint UAV clear | No | **Ported** |
| **#544** ambient RT-off stand-in | Missing | **Ported** `d90d7fb3` |
| **#678** ambient profile select | Needs #544 | **Ported** `fb372c73` |
| **#690** formats/UAV/attachments | No | IMAGE_FORMATS + UAV regions + **ATTACHMENTS** `1d667f7c` |
| **#423** / harvest #433 other-width | Missing | **Ported** `5e022625` |
| **#703** dirty rows | Partial TextureSkip | Next (large write-watch; off by default upstream) |
| **#415** depth twins | Present | Skip |
| **#419** render barriers | Absent / CLOSED upstream | Later |

## 3. Classes fixed (one commit each)

| Commit | Class | Gate |
|---|---|---|
| (earlier) | `#556` / `#587` / mask XOR / bitreplicate / interp-half | corpus +83 ok; picture pending |
| `0057ae14` | `#690` IMAGE_FORMATS | unit ok |
| `29c01e0b` | `#690` UAV_CLEAR_REGIONS | unit ok |
| `1d667f7c` | `#690` ATTACHMENTS RTV layers + DSV mip/slice | unit ok |
| `d90d7fb3` | `#544` Metal ambient stand-in (default-on) | ambient unit tests 5 ok |
| `fb372c73` | `#678` ambient passes for active profile | unit ok |
| **`5e022625`** | **`#423` wave64 32-bit SOP on mask halves** | unit `split_32bit_wave64…` **ok**; corpus sweep in flight |

### Corpus (shader classes)

| | tip | after mask | after interp-half | after other-width |
|---|---:|---:|---:|---:|
| ok | 4821 | 4838 | **4904** | *(sweep running)* |
| refused | 1320 | 1303 | **1237** | |
| REGRESSIONS | — | 0 | 0 | |

Host classes (attachments/ambient) do not change corpus.

## 4. Frame cost

Ambient dump run (1933): overall frames 1..4096 ≈ **7.3 fps**; load held ~30 fps;
world first-bind valley frame 3968 ≈ **0.5 fps** (shader compile storm). No
exclusive A/B vs pre-ambient. ASSUMED: attachments = extra Metal views;
ambient = a few full-screen passes (`VICTORY_AMBIENT=0` escape); other-width
= translator only (no host cost once cached).

## 5. Verdicts

- **CONFIRMED** — corpus 4904/1237 after interp-half; ATTACHMENTS + ambient
  unit-green; live top refusal = other-width (72); other-width unit-green
  `5e022625`; f2800 dump is splash/key-art (presented `draws 0`).
- **ASSUMED** — clearing other-width restores a large chunk of refused lighting
  / world compute once world dump is scored; ambient helps RT-off interiors
  only when the 3D scene plane is the one presented.
- **BLOCKED** — world screenshot at `draws>=3000` *with scene draws on the
  presented plane* (target `f4000` after other-width); corpus delta for
  other-width; frame-cost A/B; `#703`; remaining mask classes.

## 6. What's next

1. Finish corpus compare after-other-width vs after-interp-half (expect ~267
   class cut, 0 regressions).
2. Exclusive world dump `f4000` (`runs/graphics-20261201-1950-world`) — name
   surfaces/effects that came back; refuse count DOWN vs run 1933.
3. If still beige: TRACE_TARGETS / PASS walk on world presents.
4. `#703` dirty rows; then several-edges / ALU / lane-mask-as-data.
