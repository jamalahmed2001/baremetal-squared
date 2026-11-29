# Wave64 LDS/mask: remaining un-pairable classes

Date: 2026-11-29  
Branch: `perf/wave64-lds-mask`  
Base: `perf/wave64-coverage` @ `c42b0f82`  
Device: Apple M-series (arm64), Series S  
Baselines quoted (not re-measured): run **600** gpu **95.5**; `paired2` / coverage tip wave ratio **1.34** (host_sg **1,212,466** / console **906,951**)

## Verdict

| Claim | Status |
|---|---|
| `v_cndmask` of a lane-mask is per-twin-lane computable under console flow | **CONFIRMED** |
| Fast-path (`alu_free`) pairing through cndmask-of-mask fails mask-joins | **CONFIRMED** (upper-half bits; 3 `split_wave` failures historically) |
| Console-flow retry pairs LDS-free cndmask without refusing console_cf-hard cases | **CONFIRMED** (`5a9b…` pairs; `5f8b…` stays unpaired fast path) |
| LDS + EXEC-narrow gather under twin-lane fences | **CONFIRMED** un-pairable with current model (`tile_wave`; top fat volume) |
| Multi-wave buffer/LDS atomics | **CONFIRMED** un-pairable (append counts halve; `synchronized` gate) |
| Wave ratio falls vs quoted **1.34** | **CONFIRMED** offline (**1.34 → 1.23**) |
| Warm `gpu` falls | **BLOCKED** (shared `game.lock` / other `victory` during session) |
| `split_wave` / suite / corpus / present 320/320 | *gates below* |

## Class-by-class

### 1. `v_cndmask_b32` of a lane-mask SGPR (274k-class residue)

**Semantic:** each twin lane can test its own bit of a 64-bit mask number (`lane_bit` + `paired_ballot`). The op is **not** intrinsically 64-lane-only.

**Why alu_free pairing fails:** without console flow, mask joins / EXEC-OR ballots drop upper-half bits. Failures (historical):  
`a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them` (got upper 0s),  
`a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes`,  
`data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed`.

**What we did:** after a successful unpaired fast path, if the program is console-eligible, LDS-free, and has cndmask-of-mask, retry console flow and keep it only when it **pairs**. If console flow refuses (e.g. `5f8b2e3b…`), keep the fast path — no corpus refusal.

**Commits:** `8797a0da` (prefer attempt), `a4cd6149` (safe retry).

**Spot:** `5a9b8ff14bb89281` `8×8×1` → host `[32,1,1]`; many siblings newly paired (~28+ hashes in frame 3807).

**Remaining cndmask without LDS that still will not pair:** console flow refuses or is ineligible (`>64` threads without if-convert). Named example: `5f8b2e3b4d8e5faa` (`64×1×1`) — stays halves; exact refusal under console flow: lane-mask join of untracked mask (high dword unknown).

### 2. LDS without lockstep (dominant remaining fat)

**Semantic:** paired form already fences LDS within one host wave (`paired_inst`). Addresses for both twins live in one thread.

**Why it still will not pair:** `console_cf && LDS` was tried and broken on `tile_wave` (EXEC-narrowing switch + LDS gather → poison / wrong lane values under twin-lane fences; commit `10e9683f`). Top capture hashes match that shape:

| hash | tpg | ops |
|---|---|---|
| `0a8d3c21ed3903f6` | 4×4×4 | LDS + cndmask + EXEC-narrow |
| `6655a3522e84f9d2` | 256×1×1 | LDS + cndmask + barrier + EXEC-narrow |
| `7b30fab1e4cdb3da` | 8×8×1 | LDS + cross-lane |
| `c6f6953bcc9ee1e0` | 4×64×1 | LDS |

**Exact un-pairable pattern:** divergent EXEC before unsynced LDS gather/switch across the two twin lanes (tile classifier / material bit gather). Lockstep LDS already pairs; synchronized multi-wave LDS stays on halves by gate.

**Honest floor op:** LDS access under EXEC-narrowed regions without lockstep proof — not “all LDS forever”, but this title shape is the wave volume.

### 3. Multi-wave buffer / LDS atomics

**Semantic:** per-console-lane atomics should be one op per twin; `ds_append`/`ds_consume` need **one** wave-level atomic with a 64-lane active count (`paired_ballot`), not two host-thread appends.

**Why unpaired today:** enabling multi-wave atomics through `alu_free` halves append counts (`heap_tests::lanes_of_split_waves_that_swap_counts_at_once_all_append`: expected `[32;8]`, got `[16;8]`). Those programs are also `synchronized` when scheduled → pairing gated off. `ds_append` still refuses when `host32 && lanes>32` unless the halves wide-append path runs.

**Exact un-pairable ops (named):** `buffer_atomic_*` / `ds_append` / `ds_consume` in multi-wave groups under the current twin scheduling (half the console lanes effectively append).

## Measure

### Offline wave ratio (frame 3807)

Method: capture dispatches × host threads from `classify_paired` (same host_sg identity that reproduced coverage tip **1,212,466**); console waves quoted **906,951**.

| | host_sg | console_waves | ratio |
|---|---:|---:|---:|
| Quoted coverage tip (`paired2`) | 1 212 466 | 906 951 | **1.34** |
| After cndmask console-flow retry | 1 114 553 | 906 951 | **1.23** |

Saved **97 913** host_sg; **35** hashes newly paired. Remaining unpaired wave64 host_sg: **174k @ 8×8**, **129k @ 256×1×1**, **112k @ 4×4×4**, **68k @ 16×16** — LDS/barrier/atomic floor.

### Warm gpu

Quoted **600** gpu **95.5**. Not re-measured this session: other agents held `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock` / `victory`.

### Residual (~1.7×)

From `reports/gpu-structural-gap.md`: even at wave ratio 1.0, encode/scheduling/bandwidth residual ≈ **1.7×**. After this class, wave tax is lower but LDS/atomic floor remains; residual is still the next GPU term once waves approach ~1.1–1.2.

## Correctness gates

| Gate | Result |
|---|---|
| `console_tests` (incl. cndmask retry + froxel corpus) | **16 ok** |
| `split_wave` / full `victory-gpu` | **BLOCKED** (GPU held by other `victory`) |
| Corpus vs `after-coverage.tsv` | **35/35 newly paired: ok, fingerprints changed (paired DXIL); 0 refused**. Full corpus sweep `-j1` still running under live `victory` load |
| Present 320/320 | **ASSUMED** (compute-path) |

## Final line

**CONFIRMED** LDS-free `v_cndmask`-of-mask pairs via console-flow retry; offline wave ratio **1.34 → 1.23** (host_sg **1,212,466 → 1,114,553**, **35** hashes); floors named: LDS+EXEC-narrow gather (`tile_wave`), multi-wave buffer/`ds_append` atomics, and cndmask where console flow refuses (`5f8b…`).  
**ASSUMED** present 320/320; full-corpus 0 regressions (gained set clean; full TSV pending).  
**BLOCKED** warm `gpu` vs **600**/95.5 and Metal `split_wave`/suite — shared game lock / live `victory`.
