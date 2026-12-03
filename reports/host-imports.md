# HOST-IMPORTS — kill the crossing cost

Date: 2026-12-01  
Branch: `perf/imports-packet` @ `ba952560a`  
Device: Apple M3 Max  
Binary: `target-imports/aarch64-apple-darwin/release/victory` `file`=arm64 sha16=`5350574a05a74ce9`  
librt: tip `rt_host.c` rebuilt into `$VICTORY_LIFT_DIR/rt/librt.dylib` at 20:21Z (`-DRT_TSO -DRT_MULTI`; strings has `VICTORY_IMPORT_LEAF`; exports `_rt_store_hook_on`). Prior install was **identical** to `librt.dylib.bak-pre-imports-leaf` (LEAF never actually in the dylib until this rebuild).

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

## Offline gate (world-522) — REQUIRED before box

Harness: `T/opencode/offline-gate.sh` → `victory replay-host captures/world-522`.  
Class under test: `VICTORY_IMPORT_LEAF=1` + `VICTORY_WFSO_FAST=1`.  
Not TITLE-held (not lock / hold_submit / frame_depth) — guest import / HLE wait path. host-replay stand-ins do **not** run guest imports, so this is a dead-class reject gate only.

Warmup discarded; 3-run medians (quiet GPU after steal2 exit):

| term | BEFORE (OFF) med | AFTER (LEAF+WFSO) med | ratio |
|---|---:|---:|---:|
| host_ms | 220.006 | 218.329 | 1.008× |
| prep | 219.990 | 218.316 | 1.008× |
| sync | 0 | 0 | — |
| backend | 0 | 0 | — |
| submit_ms (hold_submit stand-in) | 121.139 | 122.552 | 0.988× |
| mirrors / remirror / table_scan | *absent* | *absent* | — |
| detile | *absent* | *absent* | — |
| imports / import_wait | *absent* | *absent* | — |

Band lines (all 3+3 after warmup): `capture_host` **IN_BAND**; `capture_hold_submit` **OUT_OF_BAND** (known dense-frame stand-in, same as portarm/offline-submits); cbs **MATCH** 51.

Paste (AFTER run 3):

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51 host_jsonl=true
  replay:  host=218.329 follow=0.013 prep=218.316 sync=0.000 backend=0.000 submit_ms=119.891 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=218.329 tol=±21.5 → IN_BAND
  band: capture_hold_submit=91.0 replay_submit=119.891 tol=±10.0 → OUT_OF_BAND
  cbs: capture=51 replay=51 → MATCH
```

**Offline: FLAT** — no host term moved by a factor (noise ≤1.01×). Target terms `imports` / `import_wait` never appear on this harness. Per offline-first brief: **do not burn a game run**.

## World-band gate

Target: draws 3000–6000, picture rendering, `imports/frame` DOWN by a **factor**, wall med **and** p90 DOWN.

| | OFF | ON (`IMPORT_LEAF=1` `WFSO_FAST=1`) | Δ |
|---|---:|---:|---:|
| n (band) | — | — | |
| imports med | — | — | |
| wall med | — | — | |
| wall p90 | — | — | |
| f250 sha16 | — | — | |

**STOPPED — no box.** Offline replay was FLAT; earlier waiters (`runs/host-imports/locked-ab.sh`) aborted on occupied lock and are not re-armed. Guest-import A/B on the live title is outside this gate’s remit (would need a different prove brief that explicitly allows a game run for guest-only classes).

## Verdict

- **CONFIRMED:** world call-count leaders are CRT math + QPC; WFSO leads wait ms; IC growth voided; leaf + WFSO classes committed; librt now actually carries LEAF (rebuilt 20:21Z); offline tests pass.
- **CONFIRMED FLAT (offline):** host_ms / prep / submit ~1.00× before vs after LEAF+WFSO on world-522; mirrors/detile/imports absent on harness.
- **STOPPED:** no world band — offline gate rejected a game burn.
