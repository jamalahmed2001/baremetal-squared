# G5 — no mid-frame pipeline compiles

## Verdict
**ASSUMED** — in-frame compile count is 0 on the after world band (CONFIRMED); settled after band is thin (n=10) so p90→median is not fully proven on a long settled stretch.

## Change
- Default: frame never waits on a pipeline/shader compile (`glue::compile_wait` = 0; unready translations / mesh+pixel links put off to workers; `metal::within` uses `try_recv` only). Missing pipelines drop that frame’s draw/dispatch and retry later.
- `VICTORY_INLINE_COMPILES=1` restores the old budget (10 s / 20 ms archive).
- Counters: `inline_compiles` / `inline_compile_wait` on `VICTORY_TRACE_FRAME_TIME`; log `waited for a pipeline compile on the frame` at powers of two; process total `metal::inline_compiles()`.
- Compile pool: performance cores − 2, QoS −15 (BareMetal #655). #671 / #684 read; ASSUMED not required for the hitch gate (disk archive already serves hits).

## Binary
- `file`: Mach-O arm64 (`target-g5-arm64/aarch64-apple-darwin/release/victory`)
- sha16: `b5f94edb79210602`

## Gate (world band draws 3000–6000)

| | before (`INLINE=1`) | after (default) |
|---|---|---|
| n | 396 | 10 |
| wall median | **272.3** | **633.5** |
| wall p90 | **455.8** | **1001.8** |
| `inline_compiles` band sum | **226** | **0** |
| `inline_compiles` band max | 64 | 0 |
| max frame_time draws | ≥4592 | **5602** (≥3000 → RENDERING) |

### Notes
- Before KEYS Enter@0.5s stuck at draws≤22; Enter every 2s + Down/Enter pairs reached world.
- After briefly hit the world band (max draws 5602) with **zero** in-frame compile waits, then left the 3–6k draws window (put-off of cold pipelines — 19 put-off log lines). Walls on those 10 rows are cold-entry, not a long settled stretch.
- Before’s elevated p90 vs median lines up with inline hitch waits (band sum 226, log max 1024).

## Claims
| Claim | Status |
|---|---|
| Hitch site is native `metal::within` / `glue::compile_wait` | CONFIRMED |
| Default frame path never waits on a compile (`inline_compiles`=0) | CONFIRMED (after band) |
| World-band p90 falls toward median on a settled after stretch | ASSUMED (after n=10; left band early) |
| Picture RENDERING (draws≥3000) | CONFIRMED (after max 5602) |
| BareMetal #671/#684 needed for hitch gate | ASSUMED no |

## Runs
- before: `upstream/runs/g5-before-20261201-183106/` (`INLINE=1`)
- after: `upstream/runs/g5-after-20261201-184147/` (default)
- compare: `upstream/runs/g5-compare.txt`
