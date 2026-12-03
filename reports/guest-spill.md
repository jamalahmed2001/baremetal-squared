# Guest spill tax

Date: 2026-11-29  
Branch: `perf/guest-spill` from `vibe/console-budget-footprint-639` @ `82ff433e`  
Device: Apple M3 Max  

Quoted baselines (not re-measured): run **441** wall 360.8; run **600** wall 282.5 host 224.3 gpu 95.5.  
Menu `guest_max` from `reports/guest-cpu.md` run **701**: **33.3** ms (= wall; cadence-locked). World `guest_max` was not reached in 700/701.

## 1. Spill source (named)

Hottest title frames (`sample` on run 700) and the C they came from (`lift-arm64/game_scarlett_master`, no game bytes):

| Rank | Function | ARM (pre-fix) | C: SPILL sites | Live GPRs | Live XMM / XH | Why the spills |
|---|---|---|---:|---|---|---|
| 1 | `f_2215ea0` | 515 insns; ldr 99 str 100 ldp 65 stp 62; ldapr/stlr 2/1; bl 7 | 6 | r0,r1,r2,r4,r6 | none | **Cpu\* ABI**: every `SPILL()`/`RELOAD()` wrote r0..r15 and x0..x15, so clang kept 32 locals live across 5 calls. Not TSO. |
| 2 | `f_4d9f6c0` | (sample 22) | 1 | r1,r4 | x0 + all xh (vzeroupper) | Full-file spill around a Y prologue; only r1/r4 and xmm0 are real. |
| 3 | `f_221c1f0` | (sample 19) | 14 | 12 GPRs | none | Same full-file spill × 14 call sites. |

`rt_dispatch` was hot on the before sample; TLS IC is already in (`65e17525`). Remaining per-crossing cost is the **register file marshalling**, not the hash lookup.

Honest floor: a call still has to commit the function's **used** GPRs into `Cpu` so the callee's prologue can load them. For `f_2215ea0` that is 5 GPR stores + 5 loads per call, not 32+32.

## 2. Fix (one class)

Live-only prologue / `SPILL` / `RELOAD` in `victory-recomp` (`6d7bec8d`, `62714314`): bitmasks from iced `InstructionInfo`, plus RSP on call/ret, all xh on `vzeroupper`, VEX xmm highs (emitter does `xh{d}=xz()`), and `SPILLY`/`RELOADY` always defined.

Existing `tu_*.c` for `game_scarlett_master` rewritten the same way (440k functions; outside the repo) and re-clang'd into `libgame_scarlett_master.dylib`. `librt` unchanged.

Tests: `victory-recomp --lib` 16 ok; `diff` / `diff_bits` / `diff_forms` / `e2e` / `kat` / `litmus` ok.

## 3. World guest_max / wall

Measure after the dylib link (run **960**, arm64, `VICTORY_TRACE_FRAME_TIME=1`, world window draws≥1500). Fill in after the lockf run.

| | guest_max | wall | gpu | notes |
|---|---:|---:|---:|---|
| Quoted 600 | — | 282.5 | 95.5 | host 224.3 |
| Menu 701 | 33.3 | 33.3 | 3.4 | cadence-locked; not the bar |
| After live-spill (world) | TBD | TBD | TBD | |

## Verdict

- **CONFIRMED:** hottest guest is spill/reload of unused `Cpu` locals (function + registers + why in the table).
- **ASSUMED:** world `guest_max` is compute-bound (wall ≫ 33), so cutting the spill moves wall.
- **BLOCKED:** world numbers until the clang/link and lockf run finish.
