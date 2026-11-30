# HANDLES mutex shard — measure first

Date: 2026-11-30  
Branch: `perf/handles-shard`  
Worktree: `upstream/wt-handles`  
Commit: `05ab7775` (HANDLES wait/hold under `VICTORY_TRACE_FRAME_TIME`)  
Binary: `target-handles-arm/.../victory-handles` sha16=`757c99c6`  
Run: **4050** smoke log `next-004050-smoke-44043.log` (~62 s, 1483 frames; rc=139 SIGSEGV — not used as a stability bar)

## Hypothesis

Title threads serialise on one global `HANDLES` mutex (`host_posix.rs`); with ~40k `SetEvent`/frame that wait could explain residual / intro hitch.

## Counters

Under `VICTORY_TRACE_FRAME_TIME=1`: `handles_wait`, `handles_hold`, `handles_takes`, `handles_max_wait`, `handles_max_hold` (also on `frame account:`).

## Result (CONFIRMED: wait is small — STOP, do not shard)

| metric | med | p99 | max |
|---|---:|---:|---:|
| `handles_wait` ms | **0.0** | 1.1 | 16.7 |
| `handles_hold` ms | **0.0** | 0.7 | 7.1 |
| `handles_max_wait` ms | 0.0 | 0.0 | (see takes storms; per-take max rounds ~0) |
| `residual` ms | 31.5 | 38.9 | 2975.7 |
| `import_max` ms | 33.4 | 46.7 | 2853.8 |

- Sum ratio `Σ handles_wait / Σ residual⁺` = **0.14%**
- Per-frame wait/residual: med **0**, p99 **2.2%**, max 21% only on a tiny-residual frame
- Worst residual frame (2975.7 ms): `handles_wait=16.7` (**0.56%**), despite `handles_takes=45054`
- Hitch band residual>60 (n=14): sum wait/sum residual = **0.48%**
- wall>60: 14 / 1483

Take storms are real (max 45k takes/frame); mutex wait/hold are not. Residual stays in title `WaitForSingleObject` / Sleep (import), not HANDLES acquisition.

## Verdict

| item | status |
|---|---|
| Instrument HANDLES wait/hold | **CONFIRMED** (`05ab7775`) |
| Wait large vs residual → shard | **FALSIFIED** (≤1% of residual; max wait 17 ms) |
| Shard table | **STOP** — do not shard for nothing |
| Intro >60 ms / residual down from shard | **N/A** (no shard) |

## Close/reuse note (if revisited)

A future shard by `handle % N` keeps close/reuse atomic **per shard** (one mutex owns that handle's slot); allocate still needs a single `NEXT_HANDLE` (or per-shard freelist) so a freed handle is not dual-published across shards.
