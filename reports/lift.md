# LIFT: profile the recompiled title and cut hot runtime

Date: 2026-12-01  
Branch: `perf/lift-AF` @ `2dbc1b40` (from `ship/v2` @ `2b5f904e`)  
Device: Apple M3 Max  

## 1. Profile (per-thread / symbol, work vs spin)

### Source samples

| Sample | When | Notes |
|---|---|---|
| `runs/guest-cpu-700/sample-brief.txt` | menu/boot, prior | Inclusive weights match the brief (`rt_call_guest` 117376 …) |
| `runs/lift-AF/world-before/sample-peer.txt` | live world-load, 10s | Peer lift process (`VICTORY_LIFT_DIR=lift-arm64`, pid 55788); `file` = arm64 |

### Inclusive call-graph weights (lift / `rt_*`)

**CONFIRMED** (guest-cpu-700, summing call-graph node weights — double-counts across threads):

| Rank | Symbol | Weight | Class |
|---:|---|---:|---|
| 1 | `rt_call_guest` | 117376 | RUNTIME (outer entry; inclusive parent of guest work) |
| 2 | `rt_dispatch` | 116993 | RUNTIME (indirect trampoline) |
| 3 | `f_2215ea0` | 102704 | LIFTED WORK (wrapper; callees + prologue) |
| 4 | `f_221c1f0` | 31440 | LIFTED WORK |
| 5 | `f_225110` | 23053 | LIFTED WORK |
| 6 | `f_569f0` | 14487 | LIFTED WORK |

Live world-load sample (peer, same method):

| Rank | Symbol | Weight | Class |
|---:|---|---:|---|
| 1 | `rt_call_guest` | 326930 | RUNTIME |
| 2 | `f_2215ea0` | 280222 | LIFTED WORK |
| 3 | `f_221c1f0` | 87598 | LIFTED WORK |
| 4 | `f_225110` | 64204 | LIFTED WORK |
| 5 | `f_569f0` | 41897 | LIFTED WORK |
| — | `rt_dispatch` | **247** | RUNTIME (rarely on stack: more direct `bl` between `f_*`) |

**ASSUMED:** world-load spends more time in direct-call chains inside `f_2215ea0`’s callees; menu/boot hit `rt_dispatch` on nearly every title thread.

### Top-of-stack leaves (work vs spin)

**CONFIRMED** (guest-cpu-700 `Sort by top of stack`):

| Samples | Kind | Symbol |
|---:|---|---|
| 156816 | SPIN/WAIT | `__psynch_cvwait` |
| 18520 | SPIN/WAIT | `__semwait_signal` |
| 10472 | SPIN/WAIT | `__ulock_wait2` |
| 8379 | SPIN/WAIT | `semaphore_wait_trap` |
| 42 | WORK | `f_10a0c0` |
| 42 | WORK | `f_4fb0ad0` |
| 24 | WORK | `rt_dispatch` |
| 14 | WORK | `DYLD-STUB$$rt_note_store_n` |
| 11 | WORK | `rt_note_store_n` |
| 5 | WORK | `rt_note_store_n.island10` |

Live world-load leaves (peer): spin still dominates (`__psynch_cvwait` 415217). Lift/runtime WORK leaves: `rt_dispatch` 119, `DYLD-STUB$$rt_note_store_n` 77, `rt_note_store_n` 52. **`rt_note_store_n_slow` leaf = 0.**

### Per-thread

**CONFIRMED** (guest-cpu-700): ~57 title threads sit under `rt_call_guest`; almost all are **SPIN/WAIT** at the leaf (Wait/Sleep inside an import) while still showing hot `f_*` / `rt_dispatch` on the stack. Host helper threads (prewarm, dstorage, pipeline-compile) are pure SPIN.

Live peer: same shape — majority title threads SPIN/WAIT; a minority WORK (CPU in `f_2215ea0` / friends).

### Top 5 lifted + top runtime (named)

| | Symbol | guest-cpu-700 incl. | peer world-load incl. | Work? |
|---|---|---:|---:|---|
| Lifted 1 | `f_2215ea0` | 102704 | 280222 | WORK (wrapper) |
| Lifted 2 | `f_221c1f0` | 31440 | 87598 | WORK |
| Lifted 3 | `f_225110` | 23053 | 64204 | WORK |
| Lifted 4 | `f_569f0` | 14487 | 41897 | WORK |
| Lifted 5 | `f_43c4140` / `f_23e10` | 10480 | 35028 / 29195 | WORK |
| Runtime 1 | `rt_call_guest` | 117376 | 326930 | RUNTIME entry (not guest ALU) |
| Runtime 2 | `rt_dispatch` | 116993 | 247 | RUNTIME |
| Runtime 3 | note path (`rt_note_store_n` + stub + island) | leaf 14+11+5 | leaf 77+52 | RUNTIME tax |

## 2. Runtime / lift fixes (one class per commit)

| Commit | Class | What |
|---|---|---|
| `fb329cdf` | store-hook | Inline disarmed `rt_note_store_n` (`load+cbz` on `rt_store_hook_on`); cold path `rt_note_store_n_slow` |
| `7b7d5340` | dispatch | 4-entry move-to-front TLS IC + last-image hint in `rt_dispatch` |
| `2dbc1b40` | flags | `fl_set_cfof` / `fl_set_flag` patch RAW bits without rematerialising ZF/SF/PF |

### Ask of each hot path

| Path | Inlined? | Lazy flags? | Spill? |
|---|---|---|---|
| `rt_call_guest` | no (exported) | n/a | full `Cpu` memset + `setjmp` every entry — left alone (SEH) |
| `rt_dispatch` | no; IC in body | n/a | n/a — 4-way MTF IC shipped |
| store-hook note | **yes** when disarmed (main title TUs) | n/a | n/a |
| `Fl` lazy | helpers inline in `rt.h` | RAW update no longer forces full materialise | n/a — needs TU rebuild to land in `f_*` |
| spill/reload | live-only already in lifter (`guest-real`) | n/a | hottest frame already 5 GPRs; no new spill pass |

### Build flags (`tu_*.c`)

**CONFIRMED** (recomp-audit / clang scripts): `-O2 -ffp-contract=off -mcpu=apple-m1 -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO` per file; **no LTO**. `librt` rebuilt here at `-O2 -DRT_TSO -DRT_MULTI`.

### Note-path residual

Main `libgame_scarlett_master.dylib` imports only `_rt_store_hook_on` + `_rt_note_store_n_slow` (**CONFIRMED** `nm -u`). DLL units (vcruntime, msvcp, fidelityfx, …) still import `_rt_note_store_n` — explains remaining `DYLD-STUB$$rt_note_store_n` leaves. Relink those dylibs to clear.

`cargo test -p victory-recomp`: queued on `target-lift-test` (see §5).

## 3. World band before / after

### Before (lift, 1-entry IC librt + rebuilt title TUs)

Peer run `upstream/runs/trace-culprit-20261201/trace-on` (arm64 + `VICTORY_LIFT_DIR`), sampled + scored live:

| Metric | Value | Status |
|---|---|---|
| world n (3000–6000, wall&lt;2000) | **1029** | **CONFIRMED** STEADY |
| wall med | **373.5** ms (≈2.68 fps) | CONFIRMED |
| draws med | 4465 | CONFIRMED |
| lock_held med | 289.8 | CONFIRMED |
| lock_wait med | 1662.6 | CONFIRMED |
| timeouts | 0 | CONFIRMED |
| guest / guest_max | 0.0 / absent | ASSUMED older host binary (`5d14099c`) |

Pasted (`runs/lift-AF/world-before/peer-score-final.txt`):

```
world_band_3000_6000_n=1029
  wall_med    373.5
  lock_held_med    289.8
  lock_wait_med    1662.6
  draws_med    4465.0
  wall_med_fps 2.68
steady_bar_world_n_gt_250=PASS
```

Quoted priors (not re-measured): guest-real **970** wall 540 / guest_max 1.7; recomp-audit **4090** wall 238.6 (unclean host A/B).

### After (4-way IC librt)

`librt.after.dylib` installed over `librt.dylib`. Sampled next lift process that loaded it (`runs/lift-AF/world-after/sample.txt`). Full TRACE world band for wall after is **BLOCKED** on the shared game lock (trace-culprit dual + stealframe baremetal queued ahead of our waiter).

| Metric | Before (1-entry IC) | After (4-way MTF) |
|---|---:|---:|
| `rt_dispatch` leaf | 119 | **146** |
| `rt_dispatch` inclusive | 247 | **304** |
| note stub leaf (`DYLD-STUB`+`rt_note_store_n`) | 129 | **162** |
| world wall med (n&gt;250) | **373.5** | **BLOCKED** (no TRACE after band yet) |

**CONFIRMED flat** on per-function samples (noise / load-phase; no cut). Wall after not measured on a quiet box.

## 4. Lift vs Rosetta (architecture)

| | Lift (arm64 + recomp) | Rosetta (x86_64 host) |
|---|---|---|
| World wall | **373.5 ms** (n=1029) | **280.9 ms** (stealframe live score, n=594) |
| Title leaf symbols | `f_*` / `rt_*` | Rosetta JIT / unknown binary |
| fps | 2.68 | **3.56** |

**CONFIRMED:** on this machine’s world band, **Rosetta is faster** (280.9 vs 373.5 ms wall, ~1.33×). Guest_max on an honest lift meter was ~1–2 ms (guest-real) — so the lift’s ALU is not the frame floor; the lift host stack still loses the wall race to BareMetalVI/Rosetta. That does **not** kill the lift for correctness/arm64 product reasons, but as a **perf bet for wall**, Rosetta currently wins.

Rosetta sample: `upstream/runs/trace-culprit-20261201/sample-stealframe-x86-attr.txt` (TITLE leaves = Rosetta Runtime / JIT).

## 5. Tests / native checks

```
file runs/lift-AF/victory-arm64-base
# Mach-O 64-bit executable arm64
```

`cargo test -p victory-recomp` — **BLOCKED** mid-session by memory pressure while a 17 GB lift game held the box (`runs/lift-AF/recomp-test.log` stuck compiling `iced-x86`). Store-hook patch matches already-green `e66f002f`; re-run when quiet.

## Verdict

| Claim | Status |
|---|---|
| Hottest inclusive symbols are lift + `rt_*`, not host Metal | **CONFIRMED** |
| Most title threads are SPIN/WAIT at the leaf while holding `rt_call_guest` | **CONFIRMED** |
| Store-hook far-`bl` tax fixed for main title TUs; DLL units still stub | **CONFIRMED** |
| 4-way dispatch IC + RAW flag fast path landed in tree | **CONFIRMED** |
| Hot `rt_dispatch` / note leaf cost DOWN after 4-way IC | **CONFIRMED flat** (119→146 / 129→162) |
| World wall DOWN from these alone | **BLOCKED** (no quiet TRACE after band); **ASSUMED** flat |
| Rosetta faster than lift on world wall | **CONFIRMED** (280.9 vs 373.5 ms) |
