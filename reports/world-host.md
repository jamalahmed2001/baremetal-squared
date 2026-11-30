# World host ≤ 100 ms

Branch: `perf/world-host` @ `67550b5c`  
Device: Apple Silicon (arm64 host build)  
Quoted baseline (not re-measured): run **1030** steady world (draws≥1500 wall&lt;2000, n=478) wall **267.7** / lock_held **158.1** / prep **47.0** / remirror **27.0** / execute **81.8** / executes **38**/frame / encode_replay **0**

## World host breakdown (before)

Measure: run **1800**, `VICTORY_TRACE_FRAME_TIME=1`, tip before this change (`victory-before` sha16 `30b05c4b5ac3c442` @ `6009971f`).  
Launch load1=**4.93** (load5/15 still ~12). Crashed rc=3 @ frame 2662 (Breakpad) after ~5 min — **stall-contaminated**; lock_wait medians thousands of ms. Ranking only, not a quiet host/wall bar.

| band | n | wall | host | follow | prep | remirror | mirror | execute | backend | encode_replay | draws | executes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| draws≥1500, wall 500–1000 (least-bad) | 2 | 809.9 | 730.6 | **0.4** | **327.1** | **311.1** | 315.3 | 351.1 | 13.2 | **0** | 1668 | 40 |
| draws≥1500, wall&lt;2000 | 7 | 1191.9 | 1097.3 | 0.4 | 664.1 | 643.7 | 559.9 | 686.2 | 14.9 | **0** | 2011 | 40 |

**Largest unfixed term named:** `prep` (remirror≈prep on 1800; follow already ~0.4 after hostfp2). `encode_replay=0` everywhere: the gate still required `stream_direct && side_effect_free`.

## Change

Commit `67550b5c` — encode-replay across waits and ExecuteIndirect:

- Drop `stream_direct` and `side_effect_free` from the encode-replay lookup gate (fingerprint already covers every field `prep` reads, including EI; waits/signals still reach `submit_passes`).
- Store **primary** Prep only (one per input command); EI record expansion re-runs via `more_records` on replay.

Tests (arm64 release, ok): `identical_list_replays_encode_prep_across_executes`, `encode_replay_reuses_prep_on_a_signaled_submit`, `identical_indirect_list_replays_encode_prep_across_executes`, `distinct_copies_do_not_encode_replay_across_each_other`, `encode_replay_survives_dirty_that_misses_title_views`.

Note: hit path still runs `remirror_cmd`, so remirror ms remain. Cache on this branch is still **one last-finger slot** (`perf/replay-cache` adds the multi-finger LRU).

## After — run 1801 (no world)

`victory-after` sha16 `07ffce8e8eb73616` @ `67550b5c`. Launch load1=**4.26**. SIGTERM rc=143 @ frame 2316 (~5 min, not the 900s timer — foreign kill). max draws=**11** (intro only). No `VICTORY_PASSES_PER_BUFFER`. Not a world measure.

## After — run 1802 (quiet launch, world entry)

Same after binary. Launch load1=**4.79**, `VICTORY_PASSES_PER_BUFFER=8`, kill-only-our-VPID. Reached world (10 frames with draws≥1500, max 7511) then Breakpad rc=3 @ frame 2226 (~5 min; incomplete_fence×21, `0x80000003`). No STEADY band (every world frame wall≫2000 / lock_wait≫10 s) — stall-contaminated, same class of crash as 1800.

| band | n | wall | host | prep | remirror | execute | encode_replay | prep_reuse | draws | executes | lock_wait |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| draws≥1500 (all) | 10 | 14153 | 13028 | 3427 | 3390 | 3489 | **0** | **0** | 4122–7511 | 19–95 | 9350–118766 |
| draws≥4000 | 5 | 19403 | 18997 | 3427 | 3390 | 3489 | **0** | **0** | 6586 | 85 | 16644 |

`encode_replay>0` frames: **0 / 2225**. Cross-checks (other trees, same gate lift): pipeline **1961** encode_replay=0 on sparse world; replay-cache **2600** (multi-slot LRU on top of this tip) also encode_replay=0 on world — fingerprints are not repeating (`hash_roots` hashes `Root::Constants` **values**).

## Status

- **CONFIRMED:** prep was the named term (1800 ranking); commit `67550b5c` + unit tests green; quiet-launch 1802 reached world with encode_replay=**0** on every frame (incl. ~85 executes/frame); gate lift alone does **not** cut prep/host on world.
- **ASSUMED:** STEADY quiet host/wall would also show encode_replay=0 until (1) multi-finger LRU *and* (2) fingerprint stops hashing constant **values** (shape only) so streams can match. Remirror (~27 of ~47 prep ms on 1030) stays even on hits.
- **BLOCKED:** quiet STEADY world band — 1800/1802 both die at world entry (Breakpad / incomplete fence); that is the stalls Shape-2 class, not this change. No pixel proof (no stable present window).
