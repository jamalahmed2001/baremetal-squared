# Frame replay: host path offline

Date: 2026-11-29  
Branch: `perf/replay-host`  
Base: `vibe/console-budget-footprint-639` @ `5939da89`  
Device: Apple M3 Max

## Why

Offline replay covered CPU cmds, GPU encode/submit, and memory present hashes. Host was a
stub (~1–2 ms) vs the game's **221.6** (`lock_held`, run **441**). Host is the wall at 30 fps
(`wall = guest 33 + max(host 221, gpu ~70)`). This closes the offline loop for host changes.

Quoted baseline (not re-measured): run **441** host **221.6** gpu **151.7**; run **404** wall **336**.

Host-term model (`reports/host-cut.md`): follow ~71 + prep ~74 + sync ~74 + backend ~18.

## What landed

| Commit theme | Change |
|---|---|
| `VICTORY_FOLLOW_CHANGED` | Follow only views over PoolTable dirty (default on; `=0` full walk) |
| host capture | `host.jsonl`: follow view census + dirty union + sync job sizes; timings + follow/sync/backend |
| `victory-host-replay` | Real `NativeHost::replay_follow` (= `follow_title_pages`); prep from resource blobs; sync hash over captured sizes; backend encode left to `--gpu` |
| metal `--replay --host` | Forwards to `victory-host-replay` |

```bash
cargo build --release -p victory-gpu --bin victory-host-replay -p victory-metal
victory-host-replay <trace-dir> [--frames A-B] [--follow-changed|--follow-full]
victory-metal --replay <trace-dir> --host
```

## Offline vs game host breakdown

### `world-522` (legacy dump)

`dirty.jsonl` empty (change-proportional only). No `host.jsonl`. Root-view blobs ~1.3 MB/f3700.
Absolute host on that dump alone: **named gap**.

### Synthetic fixture (outside repo: `captures/host-synth-follow`)

Large multi-mapping views (signature walks page records), sparse dirty, sync sizes ~231 MB.
Capture reference terms: follow 71 / prep 74 / sync 74 / backend 18 / host 221.6.

`load` at measure: **16.2 / 17.3 / 13.5** (game still held lock — not a quiet box).

| | follow | prep | sync | backend | host | checked | skipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| capture ref | 71 | 74 | 74 | 18 | **221.6** | — | — |
| offline `--follow-changed` | **43.1** | 0.1 | 224.8 | 0 | **268.0** | 104 | 1176 |
| offline `--follow-full` | **45.7** | 0.1 | 211.5 | 0 | **257.3** | 1280 | 0 |

Absolute host tol = max(25%×221.6, 10) = **55.4** → band [166.2, 277.0]. Both offline hosts **IN_BAND**.

Per-term honesty:
- **follow**: real `follow_title_pages`; synth volume → ~43–46 ms (vs 71). Directional.
- **prep**: blob touch only (no live descriptor remirror) → ~0.1 vs 74. **Named gap** until heap records in capture.
- **sync**: hash stand-in over captured **sizes** (no tiled texels) → ~220 vs 74. Volume A/B only.
- **backend**: 0 here; use metal `--gpu` encode. Capture term 18.

## Predicted-vs-actual delta (FOLLOW_CHANGED)

**Change:** dirty-only follow (default) vs `VICTORY_FOLLOW_CHANGED=0` full walk.

### Offline (synth, load ~16)

| | follow_ms | checked | skipped |
|---|---:|---:|---:|
| B `--follow-full` | 45.696 | 1280 | 0 |
| A `--follow-changed` | 43.149 | 104 | 1176 |
| **Predicted Δ** | **−2.5 ms** follow; **12× fewer** signature checks | | |

Skip/check counts prove the filter. Follow ms delta is small on this synth (overlap test still
visits every entry; savings are signature walks only).

### Game

| Run | env | follow / host |
|---|---|---|
| — | — | **BLOCKED** — shared `victory` lock; no `pkill`. Queue `lockf` + `VICTORY_TRACE_FRAME_TIME=1` A/B |

## Envelope (per subsystem)

| Subsystem | Predicts | Tolerance | Notes |
|---|---|---|---|
| **CPU (cmds)** | Relative remap/blob/PSO | quiet noise | Absolute guest CPU not offline |
| **GPU** | Relative compute; abs ballpark mid-window | 25% or 2 ms of 151.7 | `reports/frame-trace-replay.md` |
| **Host** | Relative follow/sync A/B with `host.jsonl`; absolute ballpark when census+sizes present | abs: 25% or 10 ms of 221.6; A/B: quiet noise | Without `host.jsonl`: not absolute. Prep remirror / sync detile / backend encode need richer or `--gpu` |
| **Memory** | Absolute present BGRA | bit-exact | 320/320 world-522 |
| **Wall** | Not offline | — | Needs guest + present |

### Named gaps

| Term | Missing from capture | Still trusted |
|---|---|---|
| Prep remirror of live heaps | Descriptor records | Relative blob/remap; capture `prep_ms` |
| Sync detile of tiled texels | Texel bytes (sizes only) | Relative size A/B |
| Backend draw/blit encode | RT/texture bytes | metal `--gpu`; capture `backend_ms` |
| lock_wait / guest | Live threads | — |

## Status

| Claim | Status |
|---|---|
| FOLLOW_CHANGED unit tests | **CONFIRMED** |
| `host.jsonl` + `victory-host-replay` | **CONFIRMED** |
| Offline host in ±55.4 of 221.6 (synth, load~16) | **CONFIRMED** 268 / 257 IN_BAND |
| Offline FOLLOW_CHANGED check/skip delta | **CONFIRMED** 104/1176 vs 1280/0 |
| Quiet-box absolute + per-term match to 71/74/74/18 | **ASSUMED** — needs quiet load + enriched TRACE_RUN |
| Game predicted-vs-actual follow Δ | **BLOCKED** — game lock held |
