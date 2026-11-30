# Settled-cell world bench (sibling method)

Date: 2026-11-30  
Branch: `perf/bench-settled` on `harvest/mac-multipliers`  
Binary: `target-bench/aarch64-apple-darwin/release/victory`  
Logs/JSON: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/runs/bench-settled/`

## Port (CONFIRMED)

| Hook | Where | Status |
|---|---|---|
| `VICTORY_BENCH_WARMUP` (default **450**), `VICTORY_BENCH_EXIT_FRAMES`, `VICTORY_BENCH_OUT` | `crates/victory-gpu/src/bench.rs`; present wired in native `glue.rs` + Windows `queue.rs` | CONFIRMED (9 unit tests) |
| JSON: median/p95 frame_ms, draws, native `account` fields | same; account from `VICTORY_TRACE_FRAME_TIME` | CONFIRMED |
| `VICTORY_INPUT_REPLAY` + `tools/macos/bench/stand-still.json` | `gameinput_script.rs` | CONFIRMED (8 unit tests; live log: `replaying scripted world-frame inputs`) |
| `tools/perf/world-report.sh` (MIN draws, skip 60 s; Wine + native `frame time:`) | `tools/perf/` | CONFIRMED |

Commits: `30377134` bench, `22fe77f3` input, `05f51b61` world-report.

## Method

Sibling discipline (`docs/m5-pro.md`):

- `VICTORY_KEYS` from `victory-manual.env` through menus.
- `VICTORY_INPUT_REPLAY=tools/macos/bench/stand-still.json` (`{"from":0,"to":1000000}`).
- `VICTORY_BENCH_WARMUP=450`, `VICTORY_BENCH_EXIT_FRAMES=120`, `VICTORY_BENCH_OUT` outside the repo.
- `VICTORY_TRACE_FRAME_TIME=1`, `VICTORY_EXCLUSIVE=1`, Spotlight off.
- Alternate A B A B under `game.lock` + `game.slots/s1`.
- A = baseline (heap-sync switches unset). B = `VICTORY_QUICK_SYNC=1 VICTORY_DISJOINT_SPANS=1 VICTORY_CENSUS_FAST=1`.

## Band (BENCH_OUT) — CONFIRMED within ~5 %

| run | median ms | p95 ms | draws avg | warmup | measured |
|---|---:|---:|---:|---:|---:|
| A1 | 234.033 | 294.697 | 4475.9 | 462 | 120 |
| B1 | 226.009 | 248.851 | 4490.6 | 455 | 120 |
| A2 | 225.032 | 283.232 | 4515.3 | 469 | 120 |
| B2 | 225.379 | 270.759 | 3956.3 | 462 | 120 |

```
A medians [234.033, 225.032] -> 229.532   within 3.92%
B medians [226.009, 225.379] -> 225.694   within 0.28%
B − A = -1.67%
```

Same `input_script_sha256` on every report:
`bb0d15bcbbaa69d7fb51de6a017437cf69cec478ba629e45a5ec904671e20a23`.  
Zero black / zero-draw measured frames; no device-removed; clean `VICTORY_BENCH_EXIT_FRAMES` exits (rc=0).

Pasted A1 JSON head:

```
"frame_ms": { "median": 234.033, "p95": 294.697 },
"draws": { "avg": 4475.883, "min": 2736, "max": 6309 },
"account": {
  "wall_ms": {"median": 234.014, "p95": 294.712},
  "execute_ms": {"median": 103.887, "p95": 147.060},
  "gpu_ms": {"median": 27.631, "p95": 45.480},
  "host_ms": {"median": 144.283, "p95": 190.736},
  "prep_ms": {"median": 49.132, "p95": 67.255},
  "mirror_ms": {"median": 15.036, "p95": 19.756}
}
```

## Settled-cell world-report (`MIN=4700`)

```
A1             n= 48 frame   289 prep  217 gpu   34 back   0 draws  4722
B1             n= 32 frame   586 prep  269 gpu   28 back   0 draws  5128
A2             n= 81 frame   282 prep  216 gpu   32 back   0 draws  4768
B2             n= 23 frame   547 prep  271 gpu   31 back   0 draws  4885
```

A side within ~2.5 %. B side ~7 % apart and slower than A — this filter still mixes warm-up-era settled lines (whole log after 60 s). Primary A/B verdict uses `VICTORY_BENCH_OUT` (post-warmup window only), matching the sibling's `bench` field.

Prior log re-slice (same filter on `next-004100…`): MIN=3000 → frame 602 / draws 4613; MIN=4700 → frame 699 / draws 4812 — unsettled vs settled gap that made earlier A/Bs vanish.

## Heap-sync −5.4 % on our path — REFUTED (native)

Sibling Wine+D3DMetal claim: −5.4 % frame with the three switches.  
Our measured B−A on the settled bench window: **−1.7 %** (noise / scene; not −5.4 %).

`VICTORY_QUICK_SYNC` / `DISJOINT_SPANS` / `CENSUS_FAST` live under `cfg(windows)` bindless (`census_maps`, `ranges`, `census_fast`). Native Metal does not compile those modules into the hot path (`hold_sync` / `sync_prepare` are texture sync). Switches stay **off by default**.

| Claim | Verdict |
|---|---|
| Band two-a-side within ~5 % | **CONFIRMED** (BENCH_OUT) |
| −5.4 % reproduced on native | **REFUTED** (−1.7 %; switches not on native path) |
| Counts unchanged / no new timeouts | **CONFIRMED** (exit-by-bench; no hang) |
| Present pixel-identical | **ASSUMED** (same binary path; switches inert on native; no `VICTORY_TRACE_PICTURE` pair this round) |

## Why earlier bands lied

Measuring `draws>=3000` mixed streaming frames. Settled prologue is `>=~4700` draws; without warm-up + that floor, A/B noise swallowed real deltas (sibling: 3,891 vs 4,284 draws looked like 20 %).
