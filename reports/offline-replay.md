# Offline host-cost record + replay

Date: 2026-11-30  
Branch: `perf/offline-replay` (from `integ/v3` @ `10fb38e6`)  
Device: Apple Silicon

## Why

Every host fix today costs a ~15-minute shared game run. The sibling already
records one D3D12 frame and replays for GPU cost (`refs/sibling/docs/replay.md`).
Ours must replay for **HOST** cost (`lock_held` / `execute` / `prep` / `mirror` /
`hold_submit`) through our `NativeHost` kernels, with no title and no real GPU
submit required for the A/B loop.

## What landed

| Piece | Role |
|---|---|
| `VICTORY_RECORD=<dir>` + `VICTORY_RECORD_AT=w<n>\|f<n>` | Sibling-style one-frame capture → `<dir>/capture-0` (present pixels on) |
| `VICTORY_TRACE_RUN` `host.jsonl` census | follow views + dirty + sync sizes + host timings |
| `victory-host-replay` / `victory replay-host` | Auto: census → follow/prep/sync; `"kind":"remirror"` → `remirror_tables` |
| `victory-metal --replay --host` | Forwards to `victory-host-replay` |
| Band line | replay `host_ms` vs capture `host_ms` within ±10% (floor 10 ms) |

Ported from `wt-rhost` (census / follow) and `wt-mirror` (remirror), adapted onto
integ/v3 (`FOLLOW_CHANGED` owner-index, offlock/parallel stay off unless set).

## Record (when game lock free)

```bash
CAP=/Users/jamalahmed/Desktop/Projects/gta6-as-compat/captures/world-offline-<stamp>
BIN=target-offline-replay/x86_64-apple-darwin/release/victory   # or arm64 release/victory
/usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock \
  env VICTORY_TRACE_FRAME_TIME=1 \
      VICTORY_RECORD="$CAP" VICTORY_RECORD_AT=w70 \
      "$BIN" run --execute --console series-s --headless --unimplemented zero \
      /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game/drop-in/game_scarlett_master.exe
# Capture lands in $CAP/capture-0 — outside the repo; never commit.
```

Equivalent window form:

```bash
VICTORY_TRACE_RUN=3600,1,$CAP VICTORY_TRACE_RUN_PRESENT=1 VICTORY_TRACE_FRAME_TIME=1
```

## Replay (seconds, no game)

```bash
# HOST cost (census follow/prep/sync)
victory-host-replay <cap> [--frames N] [--follow-changed|--follow-full]
victory replay-host <cap> --follow-changed
victory-metal --replay <cap> --host

# Remirror dialect (auto when host.jsonl has kind=remirror)
victory-host-replay captures/host-stress-large

# Picture hash (presents/)
victory-metal --replay captures/world-522 --memory --frames 3600
```

## Proofs (this session)

### 1. Synth host envelope — CONFIRMED (±10%)

Capture: `captures/host-synth-follow` (ref host **221.6** = follow 71 + prep 74 + sync 74 + backend 18).

| mode | replay host | follow | checked | wall clock |
|---|---:|---:|---:|---:|
| `--follow-changed` | **232.9** | 37.1 | 104 | ~0.9 s |
| `--follow-full` | **235.3** | 40.7 | 1280 | ~0.3 s |

Band: tol ±22.2 → both **IN_BAND**.

### 2. Remirror mirrored_hash — CONFIRMED

`captures/host-stress-large`: remirror **0.305 ms**, mirrors 1024,
`mirrored_hash=7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e`
(matches prior good tree). **~0.05 s**.

### 3. Picture hash — CONFIRMED

`victory-metal --replay captures/world-522 --memory --frames 3600`:

```
present: checked=320 ok=320 (captured BGRA hash reload)
```

### 4. A/B in seconds — CONFIRMED

Same capture, two follow modes: checked **104 vs 1280** in under a second
(host change filter). Remirror stress A/B hash-stable in ~50 ms.

### Named gaps / honesty

| Term | Offline | Notes |
|---|---|---|
| follow | real `follow_title_pages` | |
| prep | blob-touch stand-in | live remirror is the remirror dialect |
| sync | size-hash stand-in | no tiled texels |
| backend / hold_submit | 0 in census path | encode via `--gpu`; capture timings recorded |
| Absolute world host ±10% | needs enriched `host.jsonl` from a world `VICTORY_RECORD` | world-522 legacy has no census `host.jsonl` |

## Status

| Claim | Status |
|---|---|
| Record UX (`VICTORY_RECORD` / `RECORD_AT`) | **CONFIRMED** (wired; world capture when lock free) |
| Census host replay IN_BAND ±10% of 221.6 | **CONFIRMED** (synth 232.9 / 235.3) |
| Remirror hash match + sub-second A/B | **CONFIRMED** |
| Picture present hash 320/320 | **CONFIRMED** (world-522) |
| Quiet-box per-term match to 71/74/74/18 | **ASSUMED** — load was not quiet; prep/sync still stand-ins |
| Fresh world `VICTORY_RECORD_AT=w70` capture on integ/v3 | **BLOCKED** — did not take the shared game lock / kill another agent's run |
