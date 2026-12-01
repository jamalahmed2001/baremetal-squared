# GRAPHICS — make the picture show gameplay

Branch `perf/graphics-packet` @ tip `9e3bc7a`. Worktree `wt-gfx2`.
Bans from `upstream/wt-consol2/reports/DIDNT-WORK.md` (no TITLE yield, no
4-way dispatch IC, no per-worker mirror APPLY, no offline-artifact FPS
claims, kill by PID only). Picture gate needs **world** content (scene-plane
draws), not splash.

## 1. On-screen fault catalogue

Sources: corpus after-interp-half → after-other-width; live run
`runs/graphics-20261201-1933` (ambient+#690, sha16 `edebb091e7da2c49`);
dump `rca/graphics-after-ambient/f2800.{ppm,png}`.

| Fault | Evidence | Status |
|---|---|---|
| Splash sharp, 3D scene empty | f2800: PRESENTED 1920×1080 `draws 0 clears 1`; image = Leonida key-art | **CONFIRMED** load art, not world |
| Flat / beige world | Live after first binds ~3896: `no_pipeline` 7k–9k; RT off | ambient `#544`/`#678` on tip; **world dump BLOCKED** |
| Missing lighting / effects | Live refusals dominated by other-width (72) then several-edges / ALU | other-width **reason cleared**, 0 newly translated → **FLAT** for picture |
| Wrong formats / mips / depth | `#690` | ATTACHMENTS landed |
| Stale CPU texture rows | `#703` | not started |

### Live refusals (run 1933, binds ~3896..4102) — pre other-width binary

| n | reason |
|--:|---|
| 72 | other-width scalar |
| 43 | several-edges join |
| 31 | not written by a scalar ALU |
| 19 | register joining mask and data |
| 16 | host-lanes join |

### Picture dumps

| Dump | draws recorded | Presented plane | Verdict |
|---|---|---|---|
| `rca/graphics-after-ambient/f2800.png` | ~9.7k @ frame 2816 | `draws 0` (splash/key-art) | **not a world gate** |
| World `f4000` | waiter `runs/graphics-20261201-1950-world` | behind pr681/steal2 lockf | **BLOCKED** |

## 2. Community PRs

| PR | Action |
|---|---|
| `#556` / `#587` / `#544` / `#678` / `#690` slices | **Ported** (earlier commits) |
| `#423` wave64 half SOP | **Ported** `5e022625` |
| BareMetal `44400a0b` wave32 `_b64` bitwise in `mask_number` | **Ported** `9e3bc7a` |
| `#703` dirty rows | Next (experimental upstream) |
| `#415` | Skip (present) |
| `#419` | Later (CLOSED upstream) |

## 3. Classes this session (one commit each)

| Commit | Class | Corpus | Picture |
|---|---|---|---|
| `5e022625` | wave64 `mask_half_number` (#423) | unit ok; corpus wave32-dominant | — |
| `9e3bc7a` | wave32 `_b64` bitwise as per-dword | other-width **267→0**; newly translated **0**; 0 regressions | **FLAT** |
| `fde26188` | reports catalogue | — | — |

### Corpus compare (`after-interp-half` → `after-other-width`)

| | before | after |
|---|---:|---:|
| ok | 4904 | **4904** |
| refused | 1237 | **1237** |
| newly translated | — | **0** |
| other reason now | — | **274** (compute) |
| REGRESSIONS | — | **0** |

Other-width migrations (of 267):

| n | now refuses as |
|--:|---|
| 127 | register joining mask and data |
| 125 | not written by a scalar ALU (VECTOR) |
| 11 | constant buffer descriptor as data |
| 2+2 | lane mask as data / descriptor-only |

Top reasons **after**: lane-mask-as-data 319; ALU/VECTOR 269; mask+data join 220;
several-edges 179. other-width **0**.

## 4. Frame cost

Run 1933 (ambient tip, pre other-width code in binary): overall 1..4096 ≈ **7.3 fps**;
world first-bind valley ~0.5 fps. No exclusive A/B for translator-only class
(ASSUMED: no host cost once cached). Ambient escape: `VICTORY_AMBIENT=0`.

## 5. Verdicts

- **CONFIRMED** — f2800 is splash (presented `draws 0`); live top refusal was
  other-width; corpus other-width 267→0 with 0 newly translated / 0 regressions;
  ambient+#690 unit-green on tip.
- **ASSUMED** — VECTOR / mask+data join are the next walls for the same lighting
  computes; clearing them is required before picture moves.
- **FLAT** — other-width class for the picture gate (refusal *reason* gone,
  refusal *count* and visible shading unchanged).
- **BLOCKED** — world screenshot at scene draws (`f4000`); live refusal delta
  after rebuild; `#703`.

## 6. What's next

1. Exclusive world `f4000` dump once `game.lock` free + `target-gfx-base` rebuild
   finishes (sha16 + `file`=arm64).
2. Next shader class that can **newly translate**: VECTOR (`not written by a
   scalar ALU`) or mask+data join — not another WIDTH-only port.
3. `#703` dirty rows if world still wrong after translator progress.
