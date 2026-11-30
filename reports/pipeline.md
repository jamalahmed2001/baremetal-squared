# Pipeline: Wrong #1 (encode-replay on world streams) then #4 (overlap)

Date: 2026-11-29 / 30  
Branch: `perf/pipeline`  
Device: Apple M3 Max

## Quoted baseline — run **1030** STEADY world

| | med |
|---|---:|
| wall | **267.7** |
| cpu_guest_plus_held | **159.2** |
| residual | **107.1** ≈ gpu **99.7** |
| executes / cmds | **38** / **9023** |
| encode_replay / prep_reuse | **0** / **0** |
| follow_check / follow_skip | **0** / **1.7M** |
| prep / remirror | **47** / **27** |

## Wrong #1 — proves

### Gate lift (waits/signals + EI) + primary-only store

Unit green. Necessary: old gates blocked store+hit on every world submit.

### Multi-slot cache (`VICTORY_ENCODE_REPLAY_SLOTS=64`)

Unit green (`encode_replay_survives_an_intervening_distinct_stream`). Addresses 38 executes/frame thrashing a single last-finger slot.

### Constant-shape fingerprint + RootArgs rebuild

`hash_roots` / `same_prep_inputs` treat `Root::Constants` by **length** only. `reuse_prep` clears `root`/`bufs`, keeps `heap`, re-runs `translated_args` (+ memory/view-address) so GPU words match the *new* constants.

Unit green: `encode_replay_hits_when_only_root_constants_change` (warm `[2,3]` → next `[4,6]` hits and output is `i*4+6`). Existing encode/prep-reuse suite still green.

### Run **1961** (gates only)

rc=3 @ 2441; world n=4 load ramp; **encode_replay=0** all frames.

### Run **1962** (gates + multi-slot)

bin `a48840a10664797c`. SIGTERM rc=143 @ 2326. world n=1. **encode_replay=0**.

### Run **1963** (gates + multi-slot + constant-shape) — quiet launch

bin `255368f5f78cbab5` tip `c7fbf0f5`+dirty. LAUNCH 00:35:57Z load1=7.73; rc=3 @ frame 2773; incomplete_fence=60. world n=2 (noisy — not 1030-class STEADY).

| | STEADY world p50 (n=2) |
|---|---:|
| wall | 1622.7 |
| lock_held | 1233.7 |
| execute / prep | 571.5 / 534.0 |
| remirror | (702 / 320 on the two frames) |
| **encode_replay** | **0.0** (process max 8 on 6 non-world frames) |
| **prep_reuse** | **984.5** (frames 1569 / 400) |
| follow_check | 19 / **402947** (2nd world frame dirty) |
| cmds | 6520 |

## RCA

| Hypothesis | Verdict |
|---|---|
| Gate (waits/EI) blocks world hits | **partly** — lifted; still 0 encode_replay |
| Single-slot thrashed by ~38 executes | **partly** — multi-slot; still 0 on 1962 |
| Dirty oracle blocks encode-replay | **sometimes** — 2nd world frame follow_check=402k; 1st had 19 and still encode_replay=0 |
| Constant **values** in finger/same_prep | **CONFIRMED for prep_reuse** — 1030 had prep_reuse=0; 1963 world prep_reuse≈1k. Unit proves encode-replay hit when *only* constants change |
| Whole-stream finger never matches across executes | **LIKELY for encode_replay=0** — prep_reuse fires *inside* a submit (consecutive cmds); encode_replay needs the entire list stream to recur. World’s ~38 executes are distinct streams (views/PSO/draw mix), so multi-slot + shape still miss |

Remirror still ~prep on world (encode-replay hit path remirrors; prep_reuse does not — remirror cost is the non-reused first cmds + table churn).

## Next

1. encode_replay on world needs either stream-level identity beyond constants (most cmds never recur as a whole list) **or** accept prep_reuse as the Wrong #1 win and move remirror off the hot path (descriptor-store-sites / marked slots).
2. Re-measure on a true quiet STEADY (900s, no rc=3) once box is free — 1963 is signal, not 1030-comparable numbers.
3. Wrong #4 overlap still blocked until host execute/prep drop on quiet STEADY.

## Final

**PARTIAL.** Constant-shape is the right fix for `prep_reuse=0` on STEADY (world prep_reuse ~1k vs 1030’s 0). Cross-execute `encode_replay` stays ~0 on world: whole streams do not repeat. Multi-slot + gate lift remain necessary once a stream does. Quiet STEADY host/wall delta vs 1030 **not** established (1963 rc=3, n=2, wall 1.6s).
