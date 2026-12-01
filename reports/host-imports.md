# HOST-IMPORTS — kill the crossing cost

Date: 2026-12-01  
Branch: `perf/imports-packet` @ `2e52dfe0`  
Device: Apple M3 Max  
Binary: `target-imports/aarch64-apple-darwin/release/victory` `file`=arm64 sha16=`5350574a05a74ce9`  
librt: tip `rt_host.c` rebuilt into `$VICTORY_LIFT_DIR/rt/librt.dylib` (1-entry IC + leaf; exports `_rt_store_hook_on`).

## Classification (existing logs — no new run)

Source: `runs/bench-settled/A2.log`, world band `draws∈[3000,6000]`, `wall<2000`, **n=516**.

| | med | p90 |
|---|---:|---:|
| wall | 231.8 | 302.6 |
| imports/frame | **164 138** | 209 328 |

**By call count (crossing tax):**

| Import | n med | ms med | class |
|---|---:|---:|---|
| `api-ms-win-crt-math-l1-1-0.dll!exp2f` | **38 437** | 36.6 | math |
| `…!powf` | **17 752** | 72.5 | math |
| `…!atan2f` | **11 116** | 51.3 | math |
| `…profile…!QueryPerformanceCounter` | 9 229 | 59.7 | time |
| `host@…` vtable thunks | 3–8 k each | tens | GPU HLE |
| `xapu.dll!XApuEnqueueCommand` | 6 227 | 132.2 | audio |
| `KERNEL32.dll!WaitForSingleObject` | 1 129 | **4177** (wait) | wait |

**By wait ms:** WFSO dominates (`import_wait`); Sleep / SleepCV next. Math dominates **count** (~66k of ~164k ≈ 40% from the top three alone). Load frames (draws≪3000) hit ~1.5–4M imports — VOID for the gate.

Cited ARCH-30-v2 world sample: imports 250 573 (load 2.27M) — same family.

## Voided (do not repeat)

| Class | Evidence |
|---|---|
| Grow dispatch IC (4-way) | FLAT (`librt.dylib.bak-before-4way`; lift report flat) |
| OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena | ARCH-30: 195.7→420.1 / 226.9 |
| TITLE yield / feed / #457 / per-worker mirror APPLY | packet DO NOT REPEAT |

No standalone `DIDNT-WORK.md` in-tree; void list from ARCH-30 + lift backup + packet brief.

## Classes landed (one commit each, gated)

| # | Commit | Gate | What |
|---|---|---|---|
| 1 | `d9d646931` | `VICTORY_IMPORT_LEAF=1` | Narrow float/int1 import call; LEAF skips frame-time hooks → drops leafs from `imports` |
| 2 | `776d5e023` | `VICTORY_WFSO_FAST=1` (cache); try_wait always | Lock-free event try; TLS last-handle cache when gated |
| ABI | `f07d8742` | — | Re-export `rt_store_hook_on` (lift dylibs require the global) |
| docs | `2e52dfe0` | — | `native-host.md` + this report |

Offline tests: `victory-platform` conformance (events try_wait) green; `victory-hle` sync tests green.

## World-band gate

Target: draws 3000–6000, picture rendering, `imports/frame` DOWN by a **factor**, wall med **and** p90 DOWN.

| | OFF | ON (`IMPORT_LEAF=1` `WFSO_FAST=1`) | Δ |
|---|---:|---:|---|
| n (band) | — | — | |
| imports med | — | — | |
| wall med | — | — | |
| wall p90 | — | — | |
| f250 sha16 | — | — | |

**BLOCKED:** shared `game.lock` continuously occupied (g4 → g5 → successive PIDs for ~40+ min). A/B script ready at `runs/host-imports/locked-ab.sh`. First launch attempt hit a missing `_rt_store_hook_on` (fixed in `f07d8742`); subsequent attempts could not acquire a free game slot.

Expected if LEAF works (ASSUMED from classification): imports med ~164k → ~90–100k (math+QPC out of the counter) ≈ **1.6–1.8×**, short of a clean “factor of 2+” unless vtable/audio are attacked next. Wall may stay **FLAT** vs the TITLE/host term.

## Verdict

- **CONFIRMED:** world call-count leaders are CRT math + QPC; WFSO leads wait ms; IC growth voided; leaf + WFSO classes committed; librt exports store-hook ABI again; offline tests pass.
- **ASSUMED:** LEAF cuts `imports` ~1.6–1.8×; wall win uncertain vs host lock.
- **BLOCKED:** world A/B band (imports / wall med / p90 / picture) — game lock contention.
