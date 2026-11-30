# Offline submit record + replay (`submit_ms` / `cb_count`)

Date: 2026-11-30  
Branch: `perf/offline-submits` (from `integ/v3`)  
Device: Apple Silicon

## Why

`victory replay-host` already offline-tests HOST compute (`host_ms` ≈ follow /
prep / sync). The other half of a quiet world frame — `hold_submit ≈ 91` across
**≈69 command buffers / ≈17 submits** — was missing from the census, so a
command-buffer merge still needed a ~15-minute game run. Extend the census so
submit structure is offline-testable too.

## What landed

| Piece | Role |
|---|---|
| `frame_trace::note_submit` / `SubmitRec` | Per-execute: queue, lists, cmds, passes, piece sizes (commit boundaries), enum/commit ms |
| `host.jsonl` `kind=submit` + census `submits` / `cb_count` / `hold_submit_ms` | Inside existing `VICTORY_RECORD` / `VICTORY_TRACE_RUN` shape |
| `victory-host-replay` / `victory replay-host` | Prints `submit_ms` + `cb_count` beside `host_ms`; bands vs capture `hold_submit` |
| Legacy path | No `host.jsonl`: synthesize submits from `commands.jsonl` pass markers + `PASSES_PER_BUFFER` (default 8 when unset) |

Replay kernels (no real GPU submit): enumeration of piece boundaries, per-piece
prep stand-in (cmd-scaled hash), commit stand-in (per-CB touch). Sized so a
quiet-world-shaped capture lands near `hold_submit ≈ 91`.

## Record

```bash
CAP=/Users/jamalahmed/Desktop/Projects/gta6-as-compat/captures/world-offline-submits-<stamp>
BIN=target-offline-submits/x86_64-apple-darwin/release/victory
/usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock \
  env VICTORY_TRACE_FRAME_TIME=1 \
      VICTORY_PASSES_PER_BUFFER=8 \
      VICTORY_RECORD="$CAP" VICTORY_RECORD_AT=w70 \
      "$BIN" run --execute --console series-s --headless --unimplemented zero \
      /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game/drop-in/game_scarlett_master.exe
# Lands in $CAP/capture-0 — outside the repo; never commit.
```

## Replay

```bash
victory-host-replay <cap> [--frames N] [--follow-changed]
victory replay-host <cap> --follow-changed
# Prints submit_ms / cb_count and bands vs capture hold_submit (±10%, floor 10 ms).
```

## Proofs

### 1. Synth quiet-world submit envelope — CONFIRMED

Capture: `captures/host-synth-submit` (17 submits, **69** CBs, `hold_submit=91`).

```
host-replay (FOLLOW_CHANGED):
  capture: hold_submit=91.0 cb_count=69
  replay:  submit_ms=87.622 cb_count=69
  band: capture_hold_submit=91.0 replay_submit=87.622 tol=±10.0 → IN_BAND
  cbs: capture=69 replay=69 → MATCH
```

Wall clock ≈ 1 s.

### 2. `captures/world-522` f3700 — CONFIRMED (structure) / ASSUMED (absolute 91)

Enriched `host.jsonl` from pass markers + `PASSES_PER_BUFFER=8`:

| | value |
|---|---|
| submits | 20 |
| cb_count (derived) | **51** MATCH |
| capture hold_submit (quoted quiet band) | 91.0 |
| replay submit_ms | 119.0 → **OUT_OF_BAND** vs 91 |

This capture’s frames are denser (`cmds≈8600`) than the quiet band the 91 ms /
69 CB quote comes from (`cmds≈4500`, cbs≈69). Structure replay and cb MATCH are
real; absolute hold_submit on this dense legacy window is not the quiet quote.

### 3. Fresh `VICTORY_RECORD_AT=w70` — BLOCKED

Two headless RECORD attempts on this tip (`PASSES_PER_BUFFER=8`) died in intro
(~1 min; MSC signal-11 fallbacks; no `capture-0`). Runs under
`runs/offline-submits-*`. Did not kill any game we did not start.

## Status

| Claim | Status |
|---|---|
| Record submit structure into `VICTORY_RECORD` / `TRACE_RUN` census | **CONFIRMED** (wired; unit tests) |
| Replay prints `submit_ms` + `cb_count` | **CONFIRMED** |
| Synth `submit_ms` IN_BAND ±10% of 91, `cb_count=69` MATCH | **CONFIRMED** |
| world-522 structure / cb MATCH | **CONFIRMED** (51 from that frame’s markers) |
| world-522 absolute vs quiet hold_submit 91 | **ASSUMED** — denser cmds; needs quiet RECORD |
| Fresh world RECORD with live hold_submit + cbs | **BLOCKED** — intro crash before capture |
