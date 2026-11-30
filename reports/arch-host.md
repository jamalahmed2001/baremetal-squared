# Architecture: host ≤ 33 ms and wall ≈ max(host, gpu)

Date: 2026-11-30  
Branch: `perf/arch-host`  
Checkout: `wt-arch`  
Device: Apple Silicon (arm64 host + lift)

## Goal

Cut the world host so `wall ≈ max(host, gpu)` and host ≤ 33 ms (30 fps target). Deliverable is a
**measured** world band, not a 30 fps claim.

Baseline **2801** first-world: wall **632** / host **588** / gpu **97** / prep **242** / remirror **208**.
Held-band after GPU timeout: wall **7158** / remirror **6234**. Remirror ≈ prep ≈ execute (nested).

## 1. Store-sites A/B — leave OFF

Binary integ sha `c69c1b093f09e566`. `PASSES_PER_BUFFER=8`.

| run | flag | n | wall | host | prep | remirror | gpu | draws |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **2200** | off | 32 | 4669 | 3903 | 3388 | **3330** | 38 | 3975 |
| **2201** | on | 27 | 5607 | 4690 | 3200 | **3094** | 82 | 3519 |

Quiet `wall<2000`: remirror **953 → 983** (n=4 each).

**CONFIRMED:** `VICTORY_STORE_SITES=1` does **not** cut remirror/prep/wall. **Do not default on.**
ASSUMED: marks empty → full-scan fallback and/or timeout-poison dominates (shipping 2300 remirror 284
on `perf/wall` shows a separate integ remirror regression).

## 2. prep_reuse — landed, host not moved

Commit `1e6432d7` (Constants-by-length + RootArgs rebuild). Unit
`prep_reuse_rebuilds_root_args_when_only_constants_change` ok.

| run | tip | n | wall | host | prep | remirror | prep_reuse | gpu | wall/max(h,g) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2200** | integ (no Constants-by-len) | 32 | 4669 | 3903 | 3388 | 3330 | 6216 | 38 | **1.20** |
| **2210** | arch-host + prep_reuse | 77 | 6904 | 6357 | 5644 | 5605 | 6197 | 37 | **1.09** |

Quiet `wall<2000`: 2200 remirror 953 / prep 978; 2210 remirror 1184 / prep 1213.

**CONFIRMED:** `prep_reuse` already fires thousands of times/frame before Constants-by-len; the length-only
change does **not** cut prep or wall. Remirror remains nested inside prep (~99%). Host ≫ 33 ms.

## 3. Frame = max(host, gpu)

Commit `3e57e6cb`: default `VICTORY_FRAME_DEPTH` **1 → 2**. Prior depth≥2 left wall flat when host filled
`gpu_span`. On these storm bands host ≫ gpu so wall already ≈ max(host,gpu) (~1.1×); overlap cannot
create 30 fps until remirror/host falls.

Measure **2211** (depth default 2, same tip) queued behind restore-agent lock.

| | wall | host | gpu | max(h,g) | wall/max | vs 33 ms |
|---|---:|---:|---:|---:|---:|---|
| 2210 (depth 1) | 6904 | 6357 | 37 | 6357 | 1.09 | host **192×** over |
| 2211 (depth 2) | *pending* | | | | | |

## Status

| Class | State |
|---|---|
| Store-sites default-on | **CONFIRMED no** |
| prep_reuse | **CONFIRMED** code; **CONFIRMED** no wall/prep cut on world band |
| FRAME_DEPTH default 2 | **CONFIRMED** code; measure **pending** (2211) |
| 30 fps | **not claimed** — host multi-second |
