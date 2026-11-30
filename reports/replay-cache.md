# Replay cache: multi-finger LRU

Date: 2026-11-29 / 2026-11-30  
Branch: `perf/replay-cache` @ `5e44af00` (from `perf/world-host` @ `67550b5c`)  
Device: Apple Silicon (arm64 host build)

## Why

Quoted (not re-derived): run **1030** world band `wall 268.4` / `host 158.2` / `gpu 99.7`, with `prep ~47` + `execute ~82` inside `lock_held 158`. Run **1961** (gate lift only) kept `encode_replay=0`. Cause named by pipeline: world frames have **~38 executes**; a single last-finger slot is thrashed before any stream can repeat.

## What landed

| Change | Switch | Behaviour |
|---|---|---|
| Multi-finger LRU | `VICTORY_ENCODE_REPLAY` (default on) + `VICTORY_ENCODE_REPLAY_SLOTS` (default **32**) | Finger → primary `Prep` + heap ranges; hit takes the slot; store pushes MRU and evicts oldest past the limit |
| Correctness | same as `perf/world-host` | Same fingerprint fields; pool dirty that hits title views still forces fresh prep; waits/signals still reach `submit_passes`; EI expansions via `more_records` |

Commit: `5e44af00` `gpu: multi-slot encode-replay cache by stream fingerprint`.

## Offline proof

| Test | Result |
|---|---|
| `encode_replay_survives_an_intervening_distinct_stream` | ok (default 32 slots) |
| same with `VICTORY_ENCODE_REPLAY_SLOTS=1` | **fails** (`A after intervening B must still hit: before=0 after=0`) |
| `encode_*` suite (7 tests) | ok |

## Whole-frame measure (run 2600)

`VICTORY_PASSES_PER_BUFFER=8`; arm64 `target-replaycache` sha16 `afcf60893c565e62` @ `5e44af00`. Headless ~3 min; **rc=3** (Breakpad) at frame 2107. Not a quiet STEADY box (shared machine had just finished other lock holders).

| leg | run | n (draws≥1000) | wall | host | prep | execute | executes | encode_replay | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| quoted 1030 | 1030 | | 268.4 | 158.2 | ~47 | ~82 | ~38 | 0 | world band (quoted) |
| gate lift | 1961 | | — | — | — | — | — | **0** | single-slot |
| multi-slot | 2600 | 4 | 2323 med | 1956 med | 673 med | 699 med | 41.5 med | **0** | noisy; rc=3 |

World-frame detail (all `encode_replay=0`, `prep_reuse=0`):

| wall | lock_held | prep | execute | executes | follow_check | follow_skip | draws |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3300.6 | 2737.0 | 629.2 | 649.9 | 37 | 0 | 393924 | 2932 |
| 1345.5 | 1174.9 | 716.9 | 747.8 | 46 | 124112 | 0 | 4319 |
| 7689.5 | 3100.9 | 2113.1 | 2185.9 | 123 | 200403 | 1446484 | 6981 |
| 10491.7 | 9625.0 | 430.2 | 491.4 | 31 | 215692 | 857383 | 1572 |

Hit rate: **0 / all frames** (`encode_replay>0` frames = 0; menu n≈2004 also 0).

The first world row has `follow_check=0` and large `follow_skip` (dirty misses title views → pool-views-clean gate open) and still `encode_replay=0`. So multi-slot alone does not produce hits: stream fingerprints are not repeating (same signal as pipeline run 1962: `prep_reuse=0` on every frame).

### Counts / present

- `native draws so far` at frame 2048: `recorded=9697 encoded=9697` (no drop delta).
- Present dumps written under the tree's `VICTORY_DUMP_TARGETS` ppm path; no controlled quiet before/after pixel pair (run crashed; not STEADY).

## Status

- **CONFIRMED:** Multi-slot LRU + intervening-stream unit test (fails at 1 slot); encode-replay suite green; run 2600 still `encode_replay=0` even on a clean-follow world frame with 37 executes — slot count was necessary but not sufficient.
- **ASSUMED:** Fingerprints include per-command root constants that change every draw/dispatch, so streams never match across executes (pipeline RCA after 1962). Next lever: constant-shape fingerprint + rebuild `RootArgs` on reuse — out of this change's class.
- **BLOCKED:** Quiet STEADY world bar (`encode_replay>0`, `prep`/`execute` down vs 1030, present pixel-identical). Run 2600 was noisy (wall≫268), crashed rc=3, and never hit replay.
