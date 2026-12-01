# HOST-IMPORTS — kill the crossing cost

Date: 2026-12-01  
Branch: `perf/imports-packet`  
Device: Apple M3 Max  
Binary: `target-imports/aarch64-apple-darwin/release/victory` `file`=arm64 sha16=`5350574a05a74ce9`  
librt: rebuilt into `$VICTORY_LIFT_DIR/rt/librt.dylib` from tip `rt_host.c` (1-entry IC + leaf path; 4-way IC left voided).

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
| Grow dispatch IC (4-way) | FLAT (`librt.dylib.bak-before-4way`; lift report flat 119→146 / 129→162) |
| OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena | ARCH-30: 195.7→420.1 / 226.9 — not a factor cut |
| TITLE yield / feed / #457 / per-worker mirror APPLY | packet DO NOT REPEAT |

No standalone `DIDNT-WORK.md` in-tree; void list taken from ARCH-30 + lift backup + this packet brief.

## Classes landed (one commit each, gated)

| # | Commit | Gate | What |
|---|---|---|---|
| 1 | `d9d646931` | `VICTORY_IMPORT_LEAF=1` | Narrow float/int1 import call; LEAF skips frame-time hooks → drops leafs from `imports` |
| 2 | `776d5e023` | `VICTORY_WFSO_FAST=1` (cache); try_wait always | Lock-free event try; TLS last-handle cache when gated |

Specialized float marshalling runs whenever the signature matches (cost); hook skip is LEAF-only (count).

## World-band gate

Target: draws 3000–6000, picture rendering, `imports/frame` DOWN by a **factor**, wall med **and** p90 DOWN.

| | OFF (LEAF/WFSO unset) | ON (`IMPORT_LEAF=1` `WFSO_FAST=1`) | Δ |
|---|---:|---:|---|
| n (band) | *pending* | *pending* | |
| imports med | | | |
| wall med | | | |
| wall p90 | | | |
| f250 sha16 | | | |

Status of live prove: **BLOCKED** on shared `game.lock` (g4-packet run PID 94661) — queued A/B in `runs/host-imports/`.

## Verdict (so far)

- **CONFIRMED:** world call-count leaders are CRT math + QPC; WFSO leads wait ms; 4-way IC voided; classes committed + librt rebuilt; platform event tests green.
- **ASSUMED:** LEAF will cut `imports` by ~1.5–2× (math+QPC share); wall cut may be modest vs host lock term.
- **BLOCKED:** world A/B band until game lock free.
