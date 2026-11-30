# Fingerprint identity: do stream fingerprints ever repeat?

Date: 2026-11-30  
Branch: `perf/fingerprint-identity`  
Device: Apple Silicon (arm64); `VICTORY_PASSES_PER_BUFFER=8`

## Why

After gate lift and multi-slot LRU, world `encode_replay` stayed 0. Question: do full stream fingerprints ever repeat? If not, encode-replay is void; if they do and the cache still misses, fix lookup.

## Commits

| Commit | Change |
|---|---|
| `63921762` / `73839c6e` | Finger identity + ablations under `TRACE_FRAME_TIME` |
| `09457692` | Reuse-Err fresh-prep fallback (`encode_hit` was cleared too early) |
| `2b89f26c` | `finger_stored` / `finger_store_empty` |
| `2ea2036b` | `same_prep_inputs` Constants by length + `reuse_prep` rebuilds RootArgs |

## Measure

### Run **2704** (pre-fix) — dups exist, encode_replay=0

World n=6. Clean-follow row: `executes=37` **`finger_dup=9`** (ablations also 9) **`encode_replay=0`** `follow_check=0` `follow_skip=322745`.

### Run **2707** (store attribution) — repeating fingers are prep-empty

| executes | finger_dup | finger_stored | finger_store_empty | finger_slot_hit | encode_replay | draws |
|---:|---:|---:|---:|---:|---:|---:|
| 51 | **9** | 18 | **10** | **0** | **0** | 3354 |
| 32 | 0 | 17 | 1 | 0 | 0 | 3968 |
| 42 | 0 | 22 | 2 | 0 | 0 | 2655 |

When `finger_dup>0`, `finger_store_empty≈finger_dup` and `finger_slot_hit=0`: the streams that repeat never produced a `Prep` to cache. Streams that **do** store (`finger_stored`) do **not** repeat (`finger_dup=0` on those frames’ productive set; shape ablation also 0).

Pipeline **1963** (constant-shape encode finger) also had clean-follow `encode_replay=0` — confirming productive streams stay unique even without hashing constant **values**.

## Verdict

- **CONFIRMED:** Full fingerprints sometimes repeat on world frames.
- **CONFIRMED:** Those repeats are **prep-empty** streams (`finger_store_empty`); LRU never gets a useful entry (`finger_slot_hit=0`).
- **CONFIRMED:** Productive streams (successful prep / draws) do **not** share fingerprints within a frame — encode-replay cannot cut `prep`/`execute` on this workload.
- **CONFIRMED:** Encode-replay as a host lever is **void** here. Not a single fingerprint field on productive work: the whole stream identity differs (`finger_shape_dup=0` whenever `finger_stored` dominates and `finger_dup=0`).
- **ASSUMED:** Within-execute `prep_reuse` with Constants length-only + RootArgs rebuild (1963 showed `prep_reuse` hundreds) is the next real cut; landed as one class on this branch.
- **BLOCKED:** Quiet STEADY prove of prep_reuse host/wall drop vs 1030 (runs keep dying rc=3 / foreign SIGKILL before a clean STEADY window).

## Stop

No further encode-replay / fingerprint spending on this workload. Next host cut is prep_reuse (or cheaper per-command prep), not stream replay.
