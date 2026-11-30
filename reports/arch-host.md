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

## 1. Store-sites A/B (runs 2200 / 2201) — verdict

Binary: `wt-integ/target-integ/release/victory` sha `c69c1b093f09e566`.
`VICTORY_PASSES_PER_BUFFER=8`. Same binary; one variable `VICTORY_STORE_SITES`.

| run | flag | n world | wall | lock_held | prep | remirror | execute | gpu | draws |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2200** | off | 32 | 4669 | 3903 | 3388 | **3330** | 3564 | 38 | 3975 |
| **2201** | on | 27 | 5607 | 4690 | 3200 | **3094** | 3508 | 82 | 3519 |

Quiet slice `wall<2000`:

| run | n | wall | remirror | prep |
|---|---:|---:|---:|---:|
| 2200 | 4 | 1558 | **953** | 978 |
| 2201 | 4 | 1764 | **983** | 1003 |

Notes: 2200 was foreign-TERM'd early (~7 min) then 2201 completed a full 900 s TERM (rc=143,
frame 3290). Launch load for 2201 was high (~19, mds); both bands are storm-dominated.

### Verdict

- **CONFIRMED:** `VICTORY_STORE_SITES=1` does **not** cut `remirror` / `prep` / `wall` on this world
  band (quiet remirror 953 → 983; all-band 3330 → 3094 is noise inside a multi-second storm).
- **Do not default it on.** Flag stays off; full-scan fallback path remains for `=1` experiments.
- **ASSUMED why:** marks empty or sparse → fallback full scan; and/or remirror ms here is dominated by
  post-timeout poison (same class as 2801 held-band), not by the bound-table scan the hook targets.
  Shipping **2300** remirror **284** on `perf/wall` shows the integ tip's multi-second remirror is a
  separate regression from STORE_SITES.

## 2. prep_reuse

**CONFIRMED** code on branch as `1e6432d7` (from `2ea2036b`): Constants-by-length + RootArgs rebuild.
Encode-replay void on world. World-band measure: in progress.

## 3. Frame = max(host, gpu)

Deferred until host cuts measured. `VICTORY_FRAME_DEPTH≥2` alone left wall flat because prep stays
under TITLE.

## Status

| Class | State |
|---|---|
| Store-sites → default-on | **CONFIRMED no** — leave off |
| prep_reuse merge | **CONFIRMED** |
| prep_reuse world measure | in progress |
| max(host,gpu) architecture | pending after prep_reuse band |
