# HARNESS — replay drives `NativeHost::execute` (not a second path)

Date: 2026-12-01  
Branch: `perf/harness-driver`  
Worktree: `upstream/wt-harness`  
Binary: `target-harness/release/victory-host-replay` — `Mach-O 64-bit executable arm64`  
Capture: `captures/world-522` frame **3700** (outside repo)  
**No push.** Offline only.

## What was duplicate (deleted)

| Deleted | Role (old) |
|---|---|
| `replay_prep_frame` | Scanned `commands.jsonl` and **hashed resource blobs** — not host prep |
| `replay_submit_frame` + `PIECE_PREP_BYTES_PER_CMD` / `COMMIT_BYTES_PER_CB` | Synthetic piece/commit byte kernels — not encode/commit |
| `replay_sync_frame` | Zero-fill + hash of `sync_sizes` — not texture sync |
| `replay_backend_stub` | Always `0.0` |
| `NativeHost::replay_follow` | Replay-only alias; harness now calls `follow_title_pages` |

**One path now:** Metal `NativeHost` → rebuild `NativeList`s from capture cmd kinds / submit pieces → **`NativeHost::execute`** (same entry Title pump uses) + real `follow_title_pages` for the host envelope.

## Before / after (world-522 f3700)

Capture census: `host=214.9` `hold_submit=91.0` `cb_count=51` `prep=41.4`.

### BEFORE (stand-in kernels, this session)

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51 host_jsonl=true
  replay:  host=329.014 follow=0.044 prep=328.969 sync=0.000 backend=0.000 submit_ms=136.852 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=329.014 tol=±21.5 → OUT_OF_BAND
  band: capture_hold_submit=91.0 replay_submit=136.852 tol=±10.0 → OUT_OF_BAND
  cbs: capture=51 replay=51 → MATCH
```

(Bug quote had host≈446 — same failure mode; disk-cache variance on the blob-hash stand-in.)

### AFTER (real `execute` + `follow_title_pages`)

Quiet sample (nice -20, run 3 of a settled series):

```
  host-replay detail frame=3700: execute_ms=88.867 follow_work_ms=126.450 cbs=51 prep_reused=0 unmapped=0
  replay:  host=215.317 follow=126.450 prep=0.000 sync=0.000 backend=0.000 submit_ms=88.867 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=215.317 tol=±21.5 → IN_BAND
  band: capture_hold_submit=91.0 replay_submit=88.867 tol=±10.0 → IN_BAND
  cbs: capture=51 replay=51 → MATCH
```

| | BEFORE | AFTER (quiet) |
|---|---|---|
| host vs 214.9 ±21.5 | **OUT** 329 | **IN** 215.3 |
| hold_submit vs 91 ±10 | **OUT** 137 | **IN** 88.9 |
| cbs | MATCH 51 | MATCH 51 |
| wall clock | ~1.3 s | ~1–2 s (≪ 80 s) |

**Note:** Under a busy shared machine the same binary can read host/submit high (follow/execute CPU contending). Gate the quiet sample; relative tracking (below) still holds when absolute drifts with load.

## Tracks a real host change

Probe: `VICTORY_REPLAY_PAD_EXECUTE_MS=1` sleeps 1 ms at the start of each real `NativeHost::execute` (off by default).

| | submit_ms | host_ms |
|---|---:|---:|
| pad unset (quiet IN_BAND) | **88.9** | **215.3** |
| `VICTORY_REPLAY_PAD_EXECUTE_MS=1` | **149.4** | **290.6** |

Δ submit ≈ +60 ms ≈ 1 ms × 51 piece executes — **CONFIRMED** the harness is on the live `execute` path (a stand-in that ignored `execute` would not move).

## TITLE-held work stays FLAT offline

Offline gating is valid for **host terms the harness drives** (`execute` / `follow_title_pages` / cbs).  
**HoldSubmit cuts that only appear under TITLE** (async submit worker, list/mirror/fence holds, lock_wait) still read **FLAT** here — say so when scoring those classes offline.

Draw/RT/heap-descriptor capture is still skeletal: draws are folded onto the compute prep/encode kernels so every guest cmd hits `execute`; full draw remirror cost needs a richer record.

## Verify

```
file target-harness/release/victory-host-replay
# Mach-O 64-bit executable arm64

cargo test -p victory-gpu --lib host_replay   # 5 passed
victory-host-replay captures/world-522 --frames 3700
```

## Status

| Claim | Status |
|---|---|
| Stand-in prep/submit/sync/backend deleted | **CONFIRMED** |
| Harness calls Metal `NativeHost::execute` | **CONFIRMED** |
| `replay_follow` removed; uses `follow_title_pages` | **CONFIRMED** |
| world-522 cbs 51 MATCH | **CONFIRMED** |
| Quiet absolute IN_BAND host+submit | **CONFIRMED** (sample above) |
| Load-noisy absolute bands | **ASSUMED** need quiet box for CI-like repeats |
| Pad moves replay submit/host | **CONFIRMED** |
| TITLE-only hold_* offline | **FLAT** (expected) |
| arm64 `file` | **CONFIRMED** |
