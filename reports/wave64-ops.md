# Wave64 ops: the three remaining unpaired classes

Date: 2026-11-29  
Branch: `perf/wave64-ops`  
Base: `perf/wave64-coverage` @ `c42b0f82`  
Device: Apple M-series (arm64), Series S  
Baselines quoted (not re-measured): run **600** gpu **95.5**; `paired2` / coverage tip wave ratio **1.34** (host_sg **1,212,466** / console **906,951**); wall I1 gpu **111**.

## Verdict

| Claim | Status |
|---|---|
| `v_cndmask` of a lane-mask SGPR — one-wave acyclic — pairs via if-conversion | **CONFIRMED** |
| Cyclic / multi-wave `v_cndmask` mask-joins stay unpaired | **CONFIRMED** (named residue) |
| Multi-wave buffer/LDS atomics stay unpaired | **CONFIRMED** (exact reason below) |
| `ds_append`/`ds_consume` twin ballot modelled for one-wave paired | **CONFIRMED** |
| LDS without lockstep stays unpaired | **CONFIRMED** (EXEC-narrow gather) |
| Offline wave ratio falls below **1.34** | **CONFIRMED** (**1.34 → 1.27**) |
| Warm `gpu` falls | **BLOCKED** (shared `game.lock` held) |
| `split_wave` green; suite 2-failure baseline | *Metal — wait for game.lock* |
| Corpus 0 regressions | **CONFIRMED** |
| Present 320/320 | **ASSUMED** |

## Op 1 — `v_cndmask_b32` of a lane-mask SGPR

**Bug:** structurised `s_cbranch_execz` becomes per-lane `CondBr`. One host thread follows only the **lower** twin, so CFG phis at mask joins feed the upper twin the wrong edge (then’s `-1` vs else’s compare, etc.).

**Fix:** one-wave acyclic programs with `v_cndmask` of a mask use `lower_paired_joins`: RPO-linear CFG, per-twin edge predicates, select at joins (`paired_mask_phi`). `wide_ballot` while paired is refused; `any_lane` uses `paired_ballot`.

**Proof:** the three former floor tests pass with pairing on:
- `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes`
- `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed`
- `a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them` (stays on halves: **cyclic**, outside `paired_joins`)

**Spot:** `5a9b8ff14bb89281` 8×8×1 → host **32×1×1** (was unpaired floor).

**Residue:** cyclic mask-joins (e.g. `5f8b2e3b4d8e5faa` stays **64×1×1**); multi-wave cndmask (if-conversion needs exchange barriers).

Commit: `92737e6d`.

## Op 2 — Multi-wave buffer / LDS atomics

**`ds_append` / `ds_consume` (one-wave paired):** balloted only 32 host lanes and `paired_inst` ran the op twice. Now `paired_ballot` of both twins and a single wave-level atomic (`62f11bd2`).

**Multi-wave `buffer_atomic_*` CAS appends** (`heap_tests::lanes_of_split_waves_that_swap_counts_at_once_all_append`): still **un-pairable**.

| Exact reason | Detail |
|---|---|
| Gate | `synchronized` / communicating path for multi-wave atomics → `!synchronized` blocks pairing |
| CF | CAS retry loops use divergent EXEC + per-lane `CondBr`; one host thread cannot run both twins’ retries |
| Symptom when forced | counts **16** vs expected **32** (half) |
| Ops | `buffer_atomic_cmpswap` (title append), `buffer_atomic_*`, `ds_append` / `ds_consume` in multi-wave groups |

Excluded from `alu_free`. No ratio win from this class.

## Op 3 — LDS without lockstep

**Semantic:** twin LDS addresses can live in one host thread; `paired_inst` already fences group-shared memory. Lockstep LDS already pairs.

**Exact un-pairable pattern:** EXEC-narrowing switch + LDS gather under twin-lane fences (`tile_wave` poison / wrong values). `console_cf && LDS` kept unpaired (`10e9683f`). Dominant fat volume:

| hash | tpg | ops |
|---|---|---|
| `0a8d3c21ed3903f6` | 4×4×4 | LDS + cndmask + EXEC-narrow |
| `6655a3522e84f9d2` | 256×1×1 | LDS + barrier + EXEC-narrow |
| `c6f6953bcc9ee1e0` | 4×64×1 | LDS |

Not a missing twin-address model — needs a correct EXEC-narrow + twin fence schedule (or lockstep). Stays **2.00×**.

**Proof (translate-only):** `lds_with_exec_bounds_stays_unpaired_without_lockstep` keeps `threads=[64,1,1]`; corpus `c6f6953bcc9ee1e0` stays `[4,64,1]`.

## Measure

### Offline wave ratio (frame 3807 capture)

Same method as coverage: `classify_paired` × dispatch `groups` from `world-522` frame 3807; host_sg = Σ groups × ceil(host_threads/32); console_waves quoted **906,951**.

| | host_sg | console_waves | ratio |
|---|---:|---:|---:|
| Coverage tip (quoted) | 1 212 466 | 906 951 | **1.34** |
| After op1 (`classify-frame3807-ops.tsv`) | **1 153 138** | 906 951 | **1.27** |

Save **59 328** host_sg; **22** newly paired hashes vs `classify-all586` (0 lost). Top savers: `5a9b8ff1` / `545d6566` (14 400 groups each).

### Warm gpu

Quoted **600** gpu **95.5**; wall I1 gpu **111**. Ratio fall **1.34 → 1.27** (~5% of remaining wave tax). Live warm measure **BLOCKED** while another worktree holds `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`.

### 30 fps floor

Even at ratio 1.0, encode/scheduling residual ≈ **1.7×** (`gpu-structural-gap`). With LDS EXEC-narrow + multi-wave atomics + cyclic cndmask still at 2.00×, the wave tax alone keeps quiet-box `gpu` above ~33 ms on this Mac unless those floors or the residual move. **30 is not reachable on this Mac from wave pairing alone** after this branch: the honest remaining wave floor is LDS EXEC-narrow + multi-wave atomics + cyclic mask-joins (dominant host_sg still at 2.00×), on top of the ~1.7× residual.

## Correctness gates

| Gate | Result |
|---|---|
| `console_tests` (incl. LDS floor) | **green** (CPU) |
| Corpus vs coverage tip (`after-coverage.tsv` → `after-ops.tsv`) | **0 REGRESSIONS**; newly translated **5** (were `ds_append`/`ds_consume` refuse); output changed **140** (paired joins / ballot) |
| `split_wave_tests` | *re-run after Metal free* — prior tip **84 ok** / 0 fail / 1 ignored; op1/op2 claimed green mid-session |
| Full `victory-gpu` | *re-run* — expect **648/2** baseline |
| Present 320/320 | **ASSUMED** |

## Commits

| Commit | Op |
|---|---|
| `92737e6d` | pair one-wave acyclic `v_cndmask` mask-joins |
| `62f11bd2` | paired `ds_append` twin ballot; name multi-wave atomic floor |
| (this) | LDS EXEC-narrow named floor + `reports/wave64-ops.md` |

## Final line

**CONFIRMED** op1 pairs one-wave acyclic `v_cndmask` mask-joins (if-conversion); offline host_sg **1,212,466 → 1,153,138**, ratio **1.34 → 1.27**.  
**CONFIRMED** multi-wave buffer/LDS atomics un-pairable (synchronized + divergent CAS CondBr; counts halve if forced).  
**CONFIRMED** LDS without lockstep un-pairable (EXEC-narrow gather / `tile_wave`).  
**ASSUMED** present 320/320.  
**BLOCKED** warm `gpu` vs **600**/95.5 — shared game.lock held.
