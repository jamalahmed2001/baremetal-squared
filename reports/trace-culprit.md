# TRACE culprit: who holds the frame (per-thread / per-symbol, instrumentation OFF)

Date: 2026-12-01  
Worktree: `upstream/wt-trace2` branch `perf/frame-trace-replay` @ `5d14099c`  
Binary: `runs/trace-culprit-20261201/target/release/victory` — **Mach-O 64-bit executable arm64** (`file` check)  
Outside-repo runs: `upstream/runs/trace-culprit-20261201/`  
**Do not push.**

## Verdict (named culprit)

**Primary: (c) the single serialize / lock chain.**  
Title threads sit blocked inside recompiled guest `rt_call_guest → f_2215ea0` with leaf `__psynch_cvwait` / `__ulock_wait2`, while host work under TITLE (`execute` / `remirror`) is the scarce resource they wait on. Matches #681’s shape (“title threads idle waiting”).

**Secondary: (d) instrumentation is material on this tree.**  
Same late window (`t=450..700`): TRACE ON ≈ **2.0 fps (500 ms)** vs TRACE OFF ≈ **3.0 fps (333 ms)** → **≈ −167 ms wall when the timers are off**. `lock_takes` med **42 803**/frame with TRACE ON — the meters are inside the number. This inflates every prior TRACE-ON lever score on a non–lock-split tree; it does **not** invent the wait shape (OFF sample still shows title leaves as waits).

| Candidate | Status |
|---|---|
| (a) our host work alone | **ASSUMED partial** — `execute`/`remirror` are the hold content; leaf CPU of host workers is tiny vs waits |
| (b) recompiled guest compute | **REFUTED as leaf owner** — title GUEST leaf ≈ 0%; `f_2215ea0` is on-stack of *waiters* |
| (c) serialize / lock chain | **CONFIRMED primary** |
| (d) instrumentation | **CONFIRMED secondary inflation (~167 ms)** on this tree |

No fix in this track (not unambiguous-and-cheap beyond “stop believing TRACE-ON ms as absolute”).

---

## 1. Per-thread / per-symbol (settled world, TRACE ON)

Sample: `sample 55788 10` → `trace-on/sample-world.txt` during world (`draws≈4500`).  
Process: victory arm64. Span ≈ 5877 ms.

### Leaf categories (all threads)

| Category | samples | share |
|---|---:|---:|
| KERNEL_WAIT | 346 799 | **99.7%** |
| OTHER | 837 | 0.2% |
| METAL | 169 | 0.0% |
| HOST (`victory` / `librt`) | 132 | 0.0% |
| MALLOC | 24 | 0.0% |
| GUEST (`f_*` / `libgame_*`) | 23 | 0.0% |

### Which threads

| Role | samples | share |
|---|---:|---:|
| other / workers | 182 040 | 52.3% |
| **title** | **136 116** | **39.1%** |
| audio | 17 632 | 5.1% |
| main / drawable (parked) | 5 877 each | 1.7% |
| texture / metal / timer | ≪1% | |

**Title threads (n=56):** leaf **KERNEL_WAIT 100.0%**. Hot leaves: `__psynch_cvwait` 100 822, `__ulock_wait2` 29 385.  
**`f_2215ea0` on stack:** 48 threads / **100 851** samples, of which **100 825** leaf-wait.  
Hottest *function* by inclusive-ish sum: **`f_2215ea0` ≈ 282 142** (order of the old ~247k claim) under `rt_call_guest`; **it is a WAIT frame, not guest compute.**

### Sort by top of stack (paste)

```
__psynch_cvwait                          410084
__ulock_wait2                             35259
__workq_kernreturn                        32561
__semwait_signal                          32062
semaphore_wait_trap                       30396
__psynch_mutexwait                        29138
… textures::scan_round (victory)           2789   ← hottest HOST leaf
h_fma_ps (libgame_*)                       2327   ← hottest GUEST *compute* leaf (tiny vs waits)
```

Inclusive-ish: `import_call` sum ≈ 322 683; `execute` sum ≈ 12 804 (on stack, rarely leaf).

### Host named workers (encode/texture/timer)

Only **263** thread-samples total across 212 short-lived workers: ~57% still waiting, ~34% HOST (texture hash / detile). Not a 100% submission thread in this sample window — the wall is **many title waiters**, not one hot encode leaf.

### TRACE OFF sample (same shape)

`trace-off/sample-world.txt`: title leaf still **100% KERNEL_WAIT**; `f_2215ea0` on stack ≈ 101 465 / wait 101 439. **CONFIRMED** the wait picture is not an artifact of TRACE_FRAME_TIME.

---

## 2. Instrumentation overhead (TRACE ON vs OFF)

Both bands: `VICTORY_PARALLEL_HOST=1`, `VICTORY_COUNT_GREEN=1`, `PASSES_PER_BUFFER=8`, headless Series S, 720 s, `n` via present pacing (OFF has no `frame time:` lines).  
Spotlight indexing disabled. One game at a time (queued behind stealframe after an accidental overlap was stopped).

### TRACE ON (`VICTORY_TRACE_FRAME_TIME=1`, `TRACE_GPU_IDLE=1` set; idle switch inert on this tree)

```
world_band_3000_6000_n=1029
  wall_med    373.5
  lock_held_med    289.8
  lock_wait_med    1662.6
  guest_med    0.0
  guest_host_med    220.1
  lock_takes_med    42803
  execute_med    199.0
  prep_med    134.4
  remirror_med    111.2
  hold_submit_med    122.7
  hold_sync_med    36.0
  wall_med_fps 2.68
steady_bar_world_n_gt_250=PASS
```

Present pacing (settled): `presents_per_s_med 3.00` → implied wall 333.3 ms.

### TRACE OFF (both TRACE_* unset; COUNT_GREEN only)

```
pacing_lines=662
settled_windows=442
presents_per_s_med 3.00
implied_wall_ms_med 333.3
longest_gap_ms_med 419.0
frame_time_lines=0
```

### Same late window `t=450..700` (paste)

| | presents/s med | implied wall | longest_ms med |
|---|---:|---:|---:|
| TRACE ON | **2.0** | **500.0** | 460.3 |
| TRACE OFF | **3.0** | **333.3** | 404.6 |
| **Δ (OFF−ON)** | **+1.0 (+50%)** | **−166.7 ms** | −55.7 |

**CONFIRMED:** on this arm64 tree without lock-split, TRACE_FRAME_TIME costs on the order of **~170 ms** of wall in the late world window. Cleanfind’s x86_64 lock-split tree (`lock_takes` hundreds, not 43k) may see a smaller fraction — **ASSUMED**, not re-measured here.

---

## 3. Offline `replay-host` cross-check

In-band: `baremetal replay-host captures/world-522 --frames 3700` (stealframe tip binary; capture already on disk).

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51
  replay:  host=440.489 follow=0.318 prep=440.171 submit_ms=204.235 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=440.489 → OUT_OF_BAND (absolute)
  cbs: MATCH
```

### What replay covers / does not

| Covers (relative / host-prep dialect) | Does **not** cover |
|---|---|
| prep / follow / census-style host CPU on captured views | **guest** (`f_*`, title threads) |
| CB count identity | **TITLE lock / lock_wait / import waits** |
| | live **submission/encode** scheduling vs title |
| | present / pacing wall |

Warm host_ms offline remains a **relative** A/B for remap/blob/prep-shaped work only (same honesty as `reports/frame-trace-replay.md`). Absolute host/wall need the live process.

---

## 4. How this reframes `execute` 73.8

Cleanfind PH STEADY named **`execute` 73.8** from TRACE-ON timers on an x86_64 lock-split tree (wall 195.7). That remains a real hold-content timer. This track asks who owns the **wall**:

1. Title threads are not burning guest ALU in `f_2215ea0` — they are **blocked** there.  
2. Cutting `execute` still matters as the work behind TITLE, but levers judged only on TRACE-ON ms are **biased high** when `lock_takes` is enormous.  
3. Next structural cut is contention / hold duration on the TITLE path (or fewer waits into it), not “recompile `f_2215ea0` faster.”

---

## Claims table

| Claim | Status | Evidence |
|---|---|---|
| `f_2215ea0` ~250k+ inclusive on world sample | **CONFIRMED** | sum 282 142 (ON), same order OFF |
| Leaf of that symbol is wait, not work | **CONFIRMED** | title leaf wait 100 825 / 100 851 |
| Wall owned by lock/wait chain, not guest compute | **CONFIRMED** | 99.7% KERNEL_WAIT leaves; guest leaf ≪1% |
| TRACE ON inflates wall ~170 ms (this tree) | **CONFIRMED** | pacing t=450..700 ON 500 vs OFF 333 |
| Instrumentation creates the wait shape | **REFUTED** | OFF sample identical wait shape |
| Offline replay proves absolute host ms | **REFUTED** | OUT_OF_BAND 214.9 → 440 |
| One submission thread at 100% CPU | **NOT SEEN** here | encode/texture leaf samples 263 total |
| Cheap fix this turn | **BLOCKED** | name clear; fix is lock/hold architecture, not a one-liner |

---

## Artifacts

| Path | What |
|---|---|
| `upstream/runs/trace-culprit-20261201/trace-on/` | TRACE ON log, scores, `sample-world.txt` |
| `upstream/runs/trace-culprit-20261201/trace-off/` | TRACE OFF log, pacing, `sample-world.txt` |
| `…/trace-on-off-delta.txt` | pacing window delta |
| `…/replay-host.out` | offline host replay paste |
| `…/bin.txt` | `Mach-O 64-bit executable arm64` |
