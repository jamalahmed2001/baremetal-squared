# Harvest: upstream wave64 series

Date: 2026-11-29  
Branch: `harvest/wave64-solution` @ `ff625282`  
Base: `vibe/console-budget-footprint-639` @ `0d91a216`  
Device: Apple M3 Max (arm64)

Quoted baselines (not re-measured): run **441** gpu **151.7**; run **910** gpu **106.1**; merged run **600** gpu **95.5**.

## Verdict

The applicable *correctness* wave64 PRs that were still missing are in (`#420`, `#433`, `#512`, `#537`). `split_wave` is green (78/78). Full `victory-gpu` suite is at the pre-existing baseline (**641 pass / 2 fail**). First-binds corpus **0 regressions**; **11 newly translated**. Present **320/320**.

The **1.62× wave ratio did not move.** These PRs lower more wave64 ops on the existing two-host-wave (SIMD32) model; they do not change host threads per console wave. Closing the tax is the one-simdgroup / paired-lanes model (`wt-wave64`), not more harvest.

## Per-PR table

| PR | Title | Decision | Resolution |
|---|---|---|---|
| 120 | join wave64 lane masks with data by each lane's bit | already-have | tip ancestor of `0d91a216` |
| 150 | follow whole-wave float products (`v_mul_f32`) | already-have | tip ancestor |
| 155 | track constant `s_mov_b32` identities in reductions | already-have | tip ancestor |
| 189 | refuse non-register instructions inside whole-wave sections | already-have | tip ancestor |
| 201 | preserve source lane for `v_readlane_b32` in whole-wave sections | already-have | tip ancestor |
| 209 | divergent readlane refusal across two console waves | already-have | tip ancestor |
| 233 | keep wave64 `ds_bpermute_b32` within each 32-lane half | already-have | shipping / tip ancestor |
| 253 | LDS word writes by barrier phase, every wave | already-have | tip ancestor |
| 262 | single-lane and SALU-combined wave64 section reductions | already-have | merged as `75450ea7` / `3632857f` (tip ancestor); PR ref `dfc50aa9` is a different hash |
| 293 | kept-write checking / prove nonzero EXEC | skip for harvest | 4/5 commits conflict in `lower.rs`; Metal test `87e2a99f` applied clean but is not wave64 tax. Kept-write analysis is orthogonal to simdgroup count. |
| 302 | `barrier_reads` as `wave_uniform`; `DIVERGENT_EXCHANGE` lockstep retry | needs model / later port | all 4 commits conflict in `halves.rs` / `lower.rs`. HEAD already has `barrier_reads` + `DIVERGENT_EXCHANGE`; PR adds `wave_uniform` memo. Not applied. |
| 304 | join read only with EXEC an execz skip empties | already-have | tip ancestor |
| 362 | constant `s_bitreplicate` EXEC write in whole-wave section | already-have | tip ancestor |
| 368 | whole-wave f16 sum across two host waves | already-have | shipping / tip ancestor |
| 373 | execz skip edge needs nothing from a join relayed by jump | already-have | tip ancestor |
| 419 | spilled SGPR reloaded inside a whole-wave section is the SGPR | already-have | tip ancestor |
| **420** | `ds_append` / `ds_consume` on split wave64 compute waves | **applied** `4e8e8c3e` | conflict in `halves.rs` module docs + `split_wave_tests.rs` end. Kept our console-flow docs and first-lane GPU test; added `wide_append` (auto-merged) + PR GPU test. 3 corpus computes newly translate. |
| **433** | 32-bit scalar ops on wave64 lane-mask halves | **applied** `f0c4fa4a` | conflict in `Atom::Opaque` (`Opaque(v)` vs `Opaque(lo,hi)`) and test-file tail. Took PR pair shape (`mask_half_number`, `paired_other`); kept our first-lane + `#420` tests; added PR GPU test. |
| 438 | lockstep for groups of several console waves | needs model work | CLOSED upstream. Adds `lockstep_waves` / `pair_barrier`. HEAD lockstep is one console wave only. Pair barrier is documented unsound under load (`ca180056`). Hand off. |
| 448 | host-wave lane-mask joins + EXEC-masked skip reads | already-have | harvested as `6ab837a1` (tip ancestor) |
| 489 | pin lane-mask-join sub-message for saved-EXEC mask | already-have | tip ancestor |
| **512** | const/uniform prefixes, u32 products, `readfirstlane` in wave sections | **applied** `4726f6aa` | intent port (`MulU` / `RedSrc` / `const_lane_mask`) + GPU test. `wave.rs` ≈ PR tip (similarity 0.996). |
| 518 | wave64 mesh first-lane read is its console wave's | already-have | tip ancestor |
| **537** | lane-mask phis, post-loop ballots, wave32 movk | **applied** `ff625282` | conflict in `mask_number`: kept `#448` `restored` spill path + PR `phi_mask_number` / `post_loop_inst_ballot`; kept our spilled-VGPR tests + PR tests. 8 newly translated (were “other width”). |
| 602 | `VICTORY_PASS_TIMING=draw` | skip | profiler only. Conflicts in `gfx.rs` / `metal.rs`. Not wave64. Steal later from `harvest/open-prs-2` (`2b2db02d`) if needed. |
| 636 | MetalFX | skip | we already have `metalfximpl`. |

`VICTORY_PAIRED_WAVES`: **not in this tree.** `structure.rs` `paired_masks` is `(lo, hi)` mask pairing, not two console lanes per host thread.

## Proof

| Gate | Result |
|---|---|
| `cargo test -p victory-gpu split_wave` | **78 passed**, 0 failed |
| full `victory-gpu` | **641 passed, 2 failed** (baseline: `the_mapping_list_is_read_again_only_when_the_pool_table_changes`, `revived_covered_placed_copy_is_re_covered_and_evicted`) |
| first-binds corpus (4128) | before `0d91a216`: ok 3733 / refused 395. after: ok 3744 / refused 367 / timeout 17. **REGRESSIONS 0.** Newly translated **11**. Output hashes changed **16** (expected). Timeouts were previously refused (load), not former-ok. |
| present | `--memory` `captures/world-522`: **checked=320 ok=320** |

Newly translated (do not quote binaries): 8 were “scalar instruction of the other width” (`#537` movk); 3 were `ds_append`/`ds_consume` on a split wave (`#420`).

TSVs outside the repo: `rca/shader-refusals-sweeps/harvest-wave64/{before,after}.tsv`.

## Wave ratio

| | host simdgroups / console waves |
|---|---|
| before (quoted, `reports/gpu-structural-gap.md`, frame 3807) | **1.62×** (77% of host_sg from wave64 pipes at **2.00×**) |
| after this harvest | **1.62× (unchanged)** |

Named reason: mapping is still 64 host threads = two Metal simdgroups of 32. Harvested PRs fix *what those two waves compute* (append, half-mask SOP, prefixes, phis). They do not fold a console wave onto one simdgroup.

## Offline `--gpu` (`captures/world-522` frame 3807)

```
capture: frames=1 dispatches=3374 gpu_ms=152.2
replay:  mode=gpu dispatches=941 submits=14 skipped_heap=1615 skipped_indirect=130 skipped_shader=688 gpu_ms=103.763
present: checked=320 ok=320
```

Not comparable to in-game **441/910/600** (replay skips heaps/shaders; dump_fraction 0.555). Pixel: present hashes **320/320**. No in-game A/B (wave mapping unchanged; other agent held a live `victory` on `wt-wave64`).

## Hand-off to `wave64` (one-simdgroup model)

Start from `harvest/wave64-solution` `ff625282`.

Already on the two-half model: append/consume, 32-bit half-mask SOP, const/uniform prefixes + u32 product, phi/post-loop ballots.

Still the 1.62× tax: **paired lanes / one simdgroup** (`VICTORY_PAIRED_WAVES` does not exist here). Do not re-harvest `#438` pair-barrier (unsound under load). `#302` `wave_uniform` only if lockstep retry still poisons. `#602` is timing, not waves.
