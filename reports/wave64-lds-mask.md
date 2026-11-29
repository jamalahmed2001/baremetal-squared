# Wave64 LDS/mask: remaining un-pairable classes

Date: 2026-11-29  
Branch: `perf/wave64-lds-mask`  
Base: `perf/wave64-coverage` @ `c42b0f82`  
Device: Apple M-series (arm64), Series S  
Baselines quoted (not re-measured): run **600** gpu **95.5**; `paired2` / coverage tip wave ratio **1.34** (host_sg **1,212,466** / console **906,951**)

## Verdict

| Claim | Status |
|---|---|
| `v_cndmask` bit-select is per-twin-lane in principle | **CONFIRMED** (`lane_bit` + `paired_ballot`) |
| Pairing LDS-free cndmask via `alu_free` | **CONFIRMED** breaks 3 `split_wave` mask-joins (upper-half bits) |
| Pairing LDS-free cndmask via console-flow retry | **CONFIRMED** breaks the **same** 3 `split_wave` tests on Metal |
| Keep cndmask-of-mask unpaired (named floor) | **CONFIRMED** (reverted enablement; `split_wave` green again) |
| LDS + EXEC-narrow gather under twin-lane fences | **CONFIRMED** un-pairable (`tile_wave`; top fat volume) |
| Multi-wave buffer/LDS atomics | **CONFIRMED** un-pairable (append counts halve) |
| Wave ratio falls below **1.34** | **CONFIRMED** not this branch (enablement reverted for correctness) |
| Warm `gpu` falls | **BLOCKED** / N/A (no pairing shipped) |
| Present 320/320 | **ASSUMED** |

## Class-by-class

### 1. `v_cndmask_b32` of a lane-mask SGPR

**Semantic question:** twin lanes hold the two halves of a 64-bit mask — is the select computable per twin lane?

**Answer:** the *bit test* is per-lane (`lane_bit` with console lane id; `paired_ballot` builds both words). Mask **joins** under paired twin state are not correct yet: both the fast path and console flow, when paired, fail GPU mask-join tests with the same upper-half / wrong-bit pattern.

**Exact un-pairable behaviour (GPU):**

| Test | Symptom when paired |
|---|---|
| `a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them` | upper 32 lanes all 0, expected 1 |
| `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes` | lanes 50..63 all 1, expected 0 |
| `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed` | lanes 0..9 all 0, expected 1 |

**Tried and reverted:** console-flow prefer (`8797a0da`) and post-success console-flow retry (`a4cd6149`) — both paired those pipes and failed the three tests; reverted (`6b355a43`, `903fe694`).

**Floor:** `v_cndmask_b32` reading a lane-mask SGPR stays off `alu_free` / stays unpaired until paired mask-join modelling is fixed. Not “mask needs 64 host lanes” — it needs correct twin-lane join/OR of mask numbers.

### 2. LDS without lockstep

**Semantic:** both twins’ LDS addresses can live in one host thread; `paired_inst` already fences group-shared memory.

**Exact un-pairable pattern:** EXEC-narrowing switch + LDS gather under twin-lane fences (`tile_wave` poison / wrong values; `10e9683f` keeps `console_cf && LDS` unpaired). Dominant remaining volume:

| hash | tpg | ops |
|---|---|---|
| `0a8d3c21ed3903f6` | 4×4×4 | LDS + cndmask + EXEC-narrow |
| `6655a3522e84f9d2` | 256×1×1 | LDS + barrier + EXEC-narrow |
| `c6f6953bcc9ee1e0` | 4×64×1 | LDS |

Lockstep LDS already pairs. Synchronized multi-wave LDS stays on halves by gate.

### 3. Multi-wave buffer / LDS atomics

**Semantic:** one atomic per console lane (twins should each fire); `ds_append` needs one wave-level add of a 64-lane ballot count.

**Exact failure:** `heap_tests::lanes_of_split_waves_that_swap_counts_at_once_all_append` — counts **16** vs expected **32** when paired (half the console lanes). Named ops: `buffer_atomic_*`, `ds_append`, `ds_consume` in multi-wave groups. Excluded from `alu_free`; `synchronized` also blocks pairing.

## Measure

### Offline wave ratio (frame 3807)

Quoted coverage tip: host_sg **1,212,466** / console **906,951** = **1.34**.  
This branch ships **no** new paired class after revert → ratio **unchanged at 1.34**.

A transient experiment (console-flow retry, before revert) would have saved ~98k host_sg (**~1.23**) on 35 hashes — withdrawn because it failed `split_wave`.

### Warm gpu

Quoted **600** gpu **95.5**. Not improved here (no pairing shipped). Other agents held the game lock for most of the session.

### Residual (~1.7×)

From `reports/gpu-structural-gap.md`: even at wave ratio 1.0, encode/scheduling residual ≈ **1.7×**. With wave floor still **1.34** (LDS/cndmask/atomics), 30 fps on this GPU needs either a correct paired mask-join+LDS model or that residual cut — wave tax alone at 1.34 is still large vs ~33 ms.

## Correctness gates

| Gate | Result |
|---|---|
| `split_wave_tests` after revert | **81 ok** / 0 fail / 1 ignored (was 3 fail under pairing) |
| `console_tests` | tip expectations restored |
| Full `victory-gpu` suite | *not re-run full; split_wave is the pairing bar* |
| Corpus | no enablement shipped → **0 regressions** vs coverage tip |
| Present 320/320 | **ASSUMED** |

## Commits

| Commit | What |
|---|---|
| `8797a0da` / `a4cd6149` | attempted console-flow pairing for LDS-free cndmask |
| `6b355a43` / `903fe694` | revert — `split_wave` green |
| `2ad5652a` + this file | class-by-class floor report |

## Final line

**CONFIRMED** remaining wave floor is real: (1) `v_cndmask_b32` of a lane-mask SGPR — mask-join under twin lanes wrong on GPU for both alu_free and console_cf pairing (3 `split_wave` tests); (2) LDS under EXEC-narrow gather (`tile_wave`); (3) multi-wave `buffer_atomic_*` / `ds_append` / `ds_consume` (append counts halve). Offline ratio stays **1.34**; warm gpu not moved.  
**ASSUMED** present 320/320.  
**BLOCKED** shipping a ratio drop — pairing these classes fails correctness gates until twin-lane mask-join (and LDS EXEC-narrow) are modelled correctly.
