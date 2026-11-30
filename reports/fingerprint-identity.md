# Fingerprint identity: do stream fingerprints ever repeat?

Date: 2026-11-30  
Branch: `perf/fingerprint-identity`  
Device: Apple Silicon (arm64 host build)  
Load: quiet-ish after writemask 2702 (load1≈2–6); PASSES_PER_BUFFER=8

## Why

After gate lift (`perf/world-host`) and multi-slot LRU (`perf/replay-cache` @ `5e44af00`), world `encode_replay` stayed 0. Open question: do full stream fingerprints ever repeat? If not, encode-replay is void; if they do and the cache still misses, lookup/reuse is wrong.

## What landed

| Commit | Change |
|---|---|
| `63921762` | `finger_dup` / `finger_recent` / `finger_const_dup` / `finger_shape_dup` under `VICTORY_TRACE_FRAME_TIME=1` |
| `73839c6e` | `finger_view_dup` / `finger_addr_dup` ablations |
| `09457692` | Fix reuse-Err fallback (`encode_hit` was cleared before fresh-prep); `finger_slot_hit` / `finger_slot_miss` / `finger_dup_gated` |

Offline: `fingerprint_identity_names_root_constants_as_differing_field`, encode-replay suite (incl. blit replay + fallback) green.

## Measure — run **2704** (pre-fix binary `1e9356502ed9e406`)

rc=3 @ frame 2243 (~3 min; Breakpad). World `draws≥1000` n=6. Load at launch ~6.

| executes | finger_dup | finger_recent | finger_const_dup | finger_shape_dup | encode_replay | follow_check | follow_skip | draws |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 37 | **9** | 10 | 9 | 9 | **0** | 0 | 322745 | 2962 |
| 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1037 |
| 110 | 2 | 3 | 2 | 8 | 0 | 61 | 1.2M | 8118 |
| 42 | 0 | 1 | 0 | 1 | 0 | 400547 | 403639 | 1736 |
| 21 | 0 | 1 | 0 | 0 | 0 | 206259 | 0 | 1222 |
| 81 | 2 | 3 | 2 | 10 | 0 | 227337 | 1.8M | 2792 |

Medians (world): `finger_dup=1`, `finger_shape_dup=4.5`, `encode_replay=0`, `executes=39.5`.

Cross-check: pipeline run **1963** (constant-shape finger already) also had clean-follow world `encode_replay=0` with `prep_reuse` hundreds — so ignoring `Root::Constants` values alone does not produce encode-replay hits; identity is not “constants-only”.

## Verdict

- **CONFIRMED:** Full stream fingerprints **do repeat** on world frames (`finger_dup=9` of 37 on a clean-follow frame; ablations equal → complete identity, not a single differing field). Encode-replay is **not** void for lack of identity.
- **CONFIRMED:** With duplicates present and `follow_check=0` / large `follow_skip` (pool-views-clean gate open), `encode_replay` stayed **0** → lookup/reuse path is wrong, not the fingerprint.
- **CONFIRMED:** Reuse-`Err` cleared `encode_hit` before the fresh-prep fallback (unreachable `Err(_) if encode_hit`), which could drop the command and leave the LRU slot empty for later same-finger executes. Fix in `09457692`.
- **ASSUMED:** Fix + `finger_slot_*` attribution on run **2705** yields `encode_replay>0` and/or names gated vs slot-miss. Prove in flight.
- **BLOCKED:** Quiet STEADY bar (`encode_replay>0`, prep/execute down vs 1030, present pixel-identical). 2704 crashed rc=3; machine also SIGKILL’d earlier fingerprint runs (2700/2701/2703).

## Named field?

Not applicable as a void-lever answer: when `finger_dup>0` and equals `finger_const_dup`/`finger_shape_dup`, no single fingerprint field is what blocks reuse — the streams match and the cache still misses.

## Next

1. Score **2705** (`d4cb2a4b7955c307`): expect `finger_slot_hit` / `encode_replay` on rows like 2704’s first world frame.
2. If still `encode_replay=0` with `finger_slot_hit>0`, reuse fails every time — dig blit/draw reuse. If `finger_slot_miss` with `finger_dup>0`, store never sticks.
3. Prep structural cut only after encode-replay either hits or is proven gated; do not spend on constant-shape as a substitute for this miss.
