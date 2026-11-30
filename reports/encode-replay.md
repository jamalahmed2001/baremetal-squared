# Encode replay: record host work once, skip on unchanged frames

Date: 2026-11-29  
Branch: `perf/encode-replay-fix` (from `perf/encode-replay` @ `e341c9cf`)  
Device: Apple Silicon (arm64 host build)

## Why

Quiet-box / world host is the lock term. Quoted baselines (not re-derived):

| source | wall | host | gpu | notes |
|---|---:|---:|---:|---|
| run **600** | **282.5** | **224.3** | **95.5** | hold_timer 95.1 inside host |
| run **830** (pre-wave64) | **313** | **239** | **251** | takes 42718 |
| run **831** (consolidated) | **362** | **160** | **227** | takes 20857; host fell, wall rose (overlap lost) |
| run **960** (partial, crashed) | — | **~180** | **~91** | takes **13659**, follow_skip **466217**; incomplete fence → rc=3 @ frame 2673 |

## Crash (run 960) and side effect

Timer warned `pending queue work or incomplete fence: fence … signal of 24 requested 6.7s … 26.7s`, then title crash handler rc=3 at frame 2673.

**Side effect that was skipped / mis-replayed:** prep-cache hit on a stream whose fingerprint ignored blit addresses (Copy/Fill hashed only a discriminant). Wrong `Prep` blit pointers wrote the wrong ranges; a memory wait ahead of a held `Signal` never retired, so the Signal stayed unsubmitted.

**Fix:** (1) fingerprint every prep-facing field (roots, views, copy/fill addresses, texture copies, clears, upscales, topology, EI fields). (2) refuse prep replay when `waits` or `signals` on `host.execute` are non-empty — those are side effects the title depends on; force a full prep + submit.

## What landed

| Commit theme | Switch | What is skipped / replayed | Forced full prep / still re-done |
|---|---|---|---|
| Pool dirty oracle | `VICTORY_FOLLOW_CHANGED` | Views over dirty ranges only | Full follow when `Full` |
| Cross-execute prep replay | `VICTORY_ENCODE_REPLAY` | Matching fingerprint + clean followed views → remirror + reuse **primary** `Prep` (waits/signals/EI OK) | Fingerprint miss; Metal CB encode; residency; texture sync |
| World-stream gate lift | same (`perf/pipeline`) | Primary-only cache; EI via `more_records`; signal still submitted | — |
| Multi-slot LRU | `VICTORY_ENCODE_REPLAY_SLOTS` | Finger → primary Prep (default 64) | Evicted slots |
| Constant-shape finger | same (`perf/pipeline`) | Constants hashed/compared by **length**; `reuse_prep` rebuilds `RootArgs` | Value mismatch was STEADY miss |
| Fingerprint completeness | same | Full prep-facing fields (constants = shape) | — |
| Same-PSO Metal binds | same | Redundant `set*PipelineState` | Binds / draw encode |

## Offline proof

| Test | Result |
|---|---|
| `identical_list_replays_encode_prep_across_executes` | ok (`encode_replayed` rises; GPU words match) |
| `encode_replay_with_a_signal_still_signals` | ok (hit **and** fence 7 completes) |
| `identical_indirect_list_replays_encode_prep_across_executes` | ok (EI hit; GPU words match) |
| `encode_replay_survives_an_intervening_distinct_stream` | ok |
| `encode_replay_hits_when_only_root_constants_change` | ok (hit + GPU words = new constants) |
| `distinct_copies_do_not_encode_replay_across_each_other` | ok |

## Whole-frame measure (run 980)

Quarantine clean; `lockf` on shared `game.lock`; arm64 `target-erfix-arm` sha16 `6f2b04492ed8c117` @ `21c018be` / report `2b014523`. Headless 360s; stopped by `--seconds` at frame **10688** (past crash frame 2673).

| leg | run | n | wall | host | gpu | takes | follow_skip | encode_replay | overlap | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| quoted 600 | 600 | | 282.5 | 224.3 | 95.5 | | | | additive-ish | world |
| quoted 960 partial | 960 | | — | ~180 | ~91 | 13659 | 466217 | | — | crashed @ 2673 |
| after fix (menu) | 980 | 2000 steady | 33.3 | 0.7 | 3.2 | 80 | 0 (steady) | **0** | wall 33.3 vs host+gpu 3.9 | draws=11 entire run |
| after fix (world) | 980 | 0 | — | — | — | — | — | — | — | **no draws≥1000** |

`follow_skip` peaked at **5895** early (loading); `incomplete fence` / `pending queue work` warnings: **0**. No crash / Breakpad / rc=3.

### Pixel proof

| pair | sha256 | byte_diffs |
|---|---|---|
| 940 vs 980 f250 | `a8aaf2a0a91b2ff218775a0d2b6a229c9c4488dce4f835689a24559f9f414490` | **0** |

## Status

- **CONFIRMED:** Side-effect gate + full fingerprint; unit tests above; run 980 reached frame 10688 with **0** incomplete-fence warnings and no crash; f250 pixel-identical to 940 (0 byte diffs).
- **ASSUMED:** On a world window (draws≥1000), `encode_replay` becomes nonzero on quiet signal-free pieces and host/wall fall vs 600 with overlap preserved. This menu run had `encode_replay=0` (streams did not repeat under the new finger / gate).
- **BLOCKED:** Clean whole-frame **world** `host`/`wall`/overlap — run 980 stayed at draws=11 for 360s (same Enter-spam keys as 940, which also had `world_ge1500=0`). Need a world-entry prove for the 600-class numbers.
