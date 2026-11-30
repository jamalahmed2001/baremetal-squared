# Recomp audit: is the lifted title built/runnable well?

Date: 2026-11-30  
Branch: `perf/recomp-audit` (from `ship/v2` @ `2b5f904e`)  
Device: Apple silicon (shared lab Mac)

## 1. Sample attribution

### Inclusive / call-graph (guest-cpu-700, 3s sample — quoted prior)

`sample` call-graph weights (sum of node sample counts) put lifted + runtime symbols at the top of guest work:

| Rank | Symbol | Weight |
|---:|---|---:|
| 1 | `rt_call_guest` | 117376 |
| 2 | `f_2215ea0` | 102704 |
| 3 | `rt_dispatch` | 92274 |
| 4 | `f_221c1f0` | 31440 |
| 5 | `f_225110` | 18866 |

**CONFIRMED:** `f_2215ea0` is the hottest *lifted* frame on the inclusive graph (a thin wrapper that calls `f_43a42e0`, `rt_dispatch`, `f_4de8620`, `f_22160b0`, `f_2216160`). Time attributed to it is largely callees + prologue/spill, not a dense loop body.

### Leaf / top-of-stack (same guest-cpu-700 file)

Ignoring waits (`__psynch*`, `__semwait*`, …), the hottest **leaves** in the lift/runtime were:

| Samples | Symbol |
|---:|---|
| 42 | `f_10a0c0` |
| 42 | `f_4fb0ad0` |
| 24 | `rt_dispatch` |
| 14 | `DYLD-STUB$$rt_note_store_n` |
| 11 | `rt_note_store_n` |
| 5 | `rt_note_store_n.island10` |

**CONFIRMED:** a measurable leaf tax is the store-hook note path (stub + island + `rt_note_store_n`), not only the named `f_*` bodies. `victory_hle` did not appear in the top lift leaves on this sample.

### After fix (run 4090 world window, new `librt` + `tu_00090` only)

World samples still showed `rt_note_store_n` / `DYLD-STUB$$rt_note_store_n` as leaves because **only one TU** had been rebuilt with the inline check at sample time.

### After full title rebuild (offline, 18:12Z)

All 279 `tu_*.o` recompiled against the new `rt.h`, dylib relinked (795 MB). Undefineds are only `_rt_store_hook_on` and `_rt_note_store_n_slow` — **no** `_rt_note_store_n` import. Spot-check:

| Symbol | `bl rt_note_store_n` | `bl …_slow` (cold) |
|---|---:|---:|
| `f_2215ea0` | **0** | 1 |
| `f_221c1f0` | **0** | 4 |
| `f_10a0c0` | **0** | 8 |
| `f_6d8da0` | **0** | 6 |
| `f_4d9f6c0` | **0** | 0 |

**CONFIRMED:** process-wide hot path no longer stubs into `rt_note_store_n`. A world `sample` on a process that *loaded* this dylib was not taken (another agent held the lock on an older mapping).

## 2. Build flags the game actually runs

From `reports/scratch-2026-11-25/clang-lift-unit.sh` / `build-arm64-lift.sh` and the objects on disk:

| Artifact | Flags |
|---|---|
| Each `tu_*.c` | `clang -arch arm64 -O2 -ffp-contract=off -mcpu=apple-m1 -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -fPIC -c` — **per file**, not one unit |
| Link | `clang -arch arm64 -dynamiclib … -undefined dynamic_lookup -lrt` — **no LTO / no ThinLTO** |
| `librt.dylib` (before) | `-O1 -DRT_TSO -DRT_MULTI` |

**CONFIRMED:** no cross-`tu_*` inlining (no LTO). Far call islands are real in the 700MB+ dylib (`f_*.island*`). `-disable-machine-sink` / `-enable-misched=false` are compile-time speed flags; runtime quality cost **ASSUMED**, not re-measured here (`-O2` vs `-O3` not A/B’d — wall time dominated by other frame bands).

## 3. Concrete inefficiency (named + fixed)

### Site

`lift-arm64/game_scarlett_master/tu_00090.c` line **7864** (in `f_2215ea0`):

```c
sst64((u8*)(r1 + (u64)(s64)1040ll), r0);
```

`sst64` always called external `rt_note_store_n` (design said disarmed = one NT branch).

### Before (disassembly of `_f_2215ea0`)

```
bl  _rt_note_store_n.island3   ; every shared store
stlr …
```

And `_rt_note_store_n` in `-O1` librt opened a **0x70** frame (8 callee saves) *before* the `cbz` on the arm flag.

### Fix (one class)

In `crates/victory-recomp/src/rt.h` / `rt_host.c`:

- Export `volatile int rt_store_hook_on`.
- Inline `rt_note_store_n`: `if (!rt_store_hook_on) return; else rt_note_store_n_slow(…)`.
- Keep a thin exported `rt_note_store_n` for older `.o` (`RT_NOTE_STORE_NO_INLINE` in `rt_host.c` only).
- Rebuild `librt` at `-O2`.

### After (`_f_2215ea0`)

```
adrp/ldr  rt_store_hook_on   ; GOT
cbnz  cold                   ; predicted not taken when disarmed
stlr  …                      ; fall through
…
cold: bl _rt_note_store_n_slow.island3
```

Thin export in librt:

```
ldr w8, [rt_store_hook_on]
cbz w8, ret
b   rt_note_store_n_slow
ret
```

Semantics unchanged (still notes when armed). No feature switch required.

## 4. Before / after

### Microbench (`cargo test -p victory-recomp --test store_hook`)

```
bench ns/store plain=0.280 disarmed=0.354 armed_miss=6.041 armed_hit=5.782
```

**CONFIRMED:** disarmed ≈ plain (was a far `bl` + fat frame). Litmus ok.

### Diff / litmus suite

`cargo test -p victory-recomp` — all packages green (diff, bits, forms, legacy, vex, e2e, kat, litmus, store_hook).

### World band (honest)

| Run | Lift | world n | wall med | guest_max med | guest med | notes |
|---|---|---:|---:|---:|---:|---|
| **4081** (before) | old librt + old tus | 24 | **364.5** | 1.3 | 365.7 | `wt-parenc` binary, ended before our rebuild |
| **4090** (partial after) | new librt `-O2` + **tu_00090 only** | 985 | **238.6** | 1.0 | 197.4 | different host binary/features; **not** a clean lift-only A/B |

**ASSUMED:** guest_max 1.3→1.0 and guest sum drop partly reflect the thinner note path; wall drop is **not** attributed solely to this fix (parenc host + longer world window).  
**CONFIRMED:** codegen + microbench prove the hot-path store note tax is gone when disarmed; guest results unchanged under recomp tests.

## Verdict

| Claim | Status |
|---|---|
| Lifted title is compiled `-O2` per TU, no LTO | **CONFIRMED** |
| Hottest inclusive symbol `f_2215ea0` is a call wrapper; leaf tax includes `rt_note_store_n` stubs | **CONFIRMED** |
| Disarmed store-hook was not the designed cheap branch | **CONFIRMED** (fixed) |
| Full-process `_rt_note_store_n` import/stubs cleared | **CONFIRMED** offline (nm/dyld + hot-symbol asm); live world sample on that mapping **BLOCKED** (lock held) |
| World wall win from this fix alone | **ASSUMED** / not isolated |

## Follow-ups (not this commit)

- Finish all-TU rebuild; re-sample world for stub counts → 0.
- Optional: LTO or hot-function clustering to cut `*.island` far calls.
- Measure `-O2` with sink/misched enabled on a single hot TU (compile cost vs runtime).
