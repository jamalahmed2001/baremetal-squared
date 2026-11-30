# Architecture: host ≤ 33 ms and wall ≈ max(host, gpu)

Date: 2026-11-30  
Branch: `perf/arch-host`  
Checkout: `wt-arch`  
Device: Apple Silicon (arm64 host + lift)

## Goal

Cut the world host so `wall ≈ max(host, gpu)` and host ≤ 33 ms (30 fps target). Deliverable is a
**measured** world band, not a 30 fps claim.

Baseline quoted from run **2801** (world-survives, `draws≥3000`): first-world wall **632** / host **588** /
gpu **97** / prep **242** / remirror **208**; held-band after GPU timeout med wall **7158** / remirror
**6234**. Remirror ≈ prep ≈ execute (nested, not additive).

## 1. Store-sites A/B (runs 2200 / 2201)

Binary: `wt-integ/target-integ/release/victory` sha `c69c1b093f09e566` (integ + world-survives +
`perf/descriptor-store-sites`). `VICTORY_PASSES_PER_BUFFER=8`.

| run | flag | status |
|---|---|---|
| **2200** | STORE_SITES unset (off) | Partial — foreign TERM at ~7 min (frame ~2685); n=32 world |
| **2201** | STORE_SITES=1 | **Not yet** — A/B parent killed; durable waiter queued under `.arch-host-queue/` |

### 2200 partial band (`draws>3000`, n=32)

| metric | all med | wall&lt;2000 (n=4) |
|---|---:|---:|
| wall | 4669 | 1558 |
| lock_held | 3903 | 1409 |
| prep | 3388 | 978 |
| remirror | 3330 | 953 |
| execute | 3564 | 1087 |
| gpu | 38 | 24 |

First world row: wall **940** / remirror **184** / draws **3308**.

### Shipping context (run **2300**, not store-sites)

`perf/wall` shipping sha `42017b5609482b47`, draws 3–6k n=1113: wall **519** prep **311** remirror **284**.
Elevated vs run **1030** remirror **27**, but ~10× below integ tip 2200. Remirror regression bisect and
restore agents currently own `game.lock` (runs 2900/2901/3100…).

### Verdict (so far)

- **BLOCKED** on on/off remirror cut: 2201 absent. Cannot default `VICTORY_STORE_SITES` on yet.
- **CONFIRMED**: 2200 off-path still remirror-dominated when it reaches the world.
- Durable waiter: `wt-arch/.arch-host-queue/run-2201.sh` (respawn watch) — finishes 2201 when lock frees.

## 2. prep_reuse

**CONFIRMED** on branch as `1e6432d7` (from `2ea2036b`, no AI attribution):
`same_prep_inputs` treats `Root::Constants` by length; `reuse_prep` rebuilds RootArgs.
Encode-replay remains void on world (`finger_slot_hit=0`). World-band measure **BLOCKED** on lock.

## 3. Frame = max(host, gpu)

`VICTORY_FRAME_DEPTH≥2` alone left wall flat (gpu 102→226, wall 309→312) because prep stays under
TITLE. Architecture change deferred until host cuts (#1/#2) land and are measured. Will report
`wall / max(host,gpu)` explicitly on the measured band.

## Status

| Class | State |
|---|---|
| Store-sites A/B → default-on | **BLOCKED** (2201 pending lock) |
| prep_reuse merge | **CONFIRMED** code on `perf/arch-host` |
| prep_reuse world measure | **BLOCKED** on lock |
| max(host,gpu) architecture | **ASSUMED** after host cuts; not started |
