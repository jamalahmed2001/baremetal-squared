# Parallel encode recover (hold_submit)

Date: 2026-11-30  
Branch: `perf/parallel-encode-recover` (from `ship/v1` @ `b54707b5`)  
Commits: `d82f345c` metal · `1511703e` PARALLEL_HOST width 6 · `82ff5227` docs · this report  
Device: Apple Silicon, arm64 host (`target-parenc-arm` sha16 `7f869fd8ae7c8542`)

## Why

`trackB` exclusive world band had `hold_submit` as the largest owned TITLE term
(`lock_held = hold_submit 64.6 + …`). Encode ran on one core while the GPU sat mostly idle.
`0daa44ad` shipped `VICTORY_PARALLEL_ENCODE` (run 1300 verified, f250 pixel-identical), then a
union merge / `7161954c` revert removed the code. This branch hand-ports it onto `ship/v1`
(no union merge).

## Split (from `0daa44ad`)

| parallel | serial (caller) |
|---|---|
| encode each piece into its own `MTLCommandBuffer` on workers | heap-set flush before fan-out |
| | commit in title order; piece/queue events; fence signals |
| | TITLE follow/prep/group/resident |

Default **off** (`VICTORY_PARALLEL_ENCODE=1`). Needs residency sets. Falls back to serial when
`VICTORY_TRACE_GPU_FAILS`, gate stats, or `VICTORY_TRACE_GPU_PASSES` is on. Encode stays under
TITLE.

Adaptations vs `0daa44ad` for this tree: first-CB `take_blit_wait`; piece commit takes `Retained`
and uses `finish_commit` (prep-ahead defer).

Also recovered `896cb985`: `VICTORY_PARALLEL_HOST` default worker width **6**.

## Offline proof

```
cargo test -p victory-metal --lib --target-dir target-parenc-arm parallel_encode -- --test-threads=4
cargo test -p victory-metal --lib --target-dir target-parenc-arm -- --test-threads=4
cargo test -p victory-gpu --lib parallel_host --target-dir target-parenc-arm -- --test-threads=4
```

| test | result |
|---|---|
| `chunk_spreads_across_workers` | ok |
| `piece_ranges_cover_every_pass_in_order` | ok |
| `parallel_encode_commits_pieces_in_order` | ok |
| victory-metal lib | **110 passed**, 1 ignored |
| victory-gpu `parallel_host` | 5 passed, 1 ignored |

## Original measure (quoted, run **1300**)

arm64 @ `6c06f5d2`; `VICTORY_PARALLEL_ENCODE=1` workers=12; world medians `cmds>2000` hold_submit>40 (n=357).

| leg | run | wall | host | hold_submit | backend | gpu | note |
|---|---:|---:|---:|---:|---:|---:|---|
| quoted serial | 994 | — | 182.9 | **125.1** | **19.6** | — | enc_sum 13.1 |
| quoted host | 1030 | 268 | 158 | — | — | 100 | |
| after parallel | **1300** | 333.7 | **137.1** | **72.2** | **12.9** | 107.0 | f250 byte_diffs **0** vs 940 |

## Recover measure (this tree)

Env: `victory-manual.env` + `TRACE_FRAME_TIME=1` `PASSES_PER_BUFFER=8` `CHANGE_PROPORTIONAL=1`
`PERSISTENT_DESC=1` `FRAME_DUMP=f250,<ppm>` `VICTORY_EXCLUSIVE=1`; on-leg adds
`PARALLEL_ENCODE=1` workers=12. Exclusive `game.lock` behind trackB 4046: **4610** off then
**4611** on, 900 s each.

### World STEADY band

**Not reached.** Both legs stalled in story load / shader prewarm after ~f768 (fps → 0.2). Frame-time
`draws` stayed ≤11; `cmds` ≤57. Filters `draws∈[3000,6000]` and `cmds>2000 ∧ hold_submit>40`
matched **n=0**. Same for trackB 4045 on this machine with the STEADY scorer.

### Loading / present window (what we have)

Medians over `frame time:` rows with `wall<2000` (boot→load crawl; not the trackB world band).

| leg | run | n | wall | lock_held | hold_submit | gpu | prep | backend | timeouts | par_enc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 4610 | 749 | **60.7** | **1.0** | **0.4** | 1.3 | 0.0 | 0.3 | **0** | — |
| on | 4611 | 643 | **42.7** | **0.6** | **0.3** | 0.7 | 0.0 | 0.3 | **0** | workers=12 pieces≈5 |

On-leg logs `par_enc_workers=12` / `par_enc_pieces≈5` — parallel path engaged. `hold_submit` here
was already sub-millisecond on the median; the 64.6 ms world term was never in these logs.

### Pixel proof

| pair | sha256 (16) | byte_diffs |
|---|---|---:|
| 4610 vs 4611 f250 | `a8aaf2a0a91b2ff2` both | **0** |
| same as original 940 vs 1300 | `a8aaf2a0a91b2ff2` | **0** |

## Status

- **CONFIRMED:** hand-port on `ship/v1`; ordered-commit unit test; metal lib green; PARALLEL_HOST
  width 6 restored; parallel path live under the flag (`par_enc_*`); f250 pixel-identical off/on
  (and matches original 940/1300 hash); `kIOGPUCommandBufferCallbackErrorTimeout` = 0 both legs;
  original run 1300 numbers as quoted (`hold_submit` 125.1→72.2).
- **ASSUMED:** world-band `hold_submit` cut from original still applies once STEADY world frames
  exist on this tree; loading-window wall/lock_held drop (60.7→42.7 / 1.0→0.6) is real but not the
  trackB 64.6 ms term.
- **BLOCKED:** world STEADY / `cmds>2000` band on this tree in 900 s — both legs stuck in load after
  ~f768. A longer exclusive remeasure (or a warm save past load) is needed before claiming the
  64.6 ms term moved.
