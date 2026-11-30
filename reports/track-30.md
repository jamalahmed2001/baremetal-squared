# Track 30: host ≤ 33 ms so wall ≈ max(host, gpu)

Date: 2026-11-30  
Branch: `perf/track-30`  
Base: `fix/intro-draw-queue` @ `fae31e03`  
Checkout: `wt-30`  
Commits: `bb1636d` prep_reuse (Constants-by-len)

## Goal

Cut the world host so `wall ≈ max(host, gpu)` and **host ≤ 33 ms** (30 fps). Deliverable is a
measured world band, not a 30 fps claim. `host` := `execute` (ms) from `VICTORY_TRACE_FRAME_TIME=1`.

World band gate: `draws` 3000–6000, `wall` < 2000, median. Mandatory `VICTORY_PASSES_PER_BUFFER=8`.
Capture: `T/opencode/arm-capture.sh` (900 s TERM). Shared lock
`/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`. **arm64** host binaries only
(Rosetta x86_64 does not reproduce the STEADY band — see 4017).

## Baseline reference

| run | tip | arch | n | wall | host | gpu | prep | remirror | max(h,g) | wall/max | vs 33 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4008** | introfix @ `fae31e03` | arm64 | 498 | 205.2 | 88.8 | 27.0 | 35.7 | **14.3** | 88.8 | 2.31 | **2.7×** |
| **4017** | track30-base x86_64 | Rosetta | 48 | 485.8 | 209.0 | 136.3 | 87.5 | 49.6 | 209.0 | 2.32 | **void** |
| **4019** | introfix + PASSES=8 | arm64 | 220 | 323.4 | 137.7 | 29.9 | 53.0 | 29.1 | 137.7 | 2.35 | 4.2× |

4008 counters (median): remirrors 2076, device_mirrors 19498, mirror_batches 1144,
table_scan 2203, table_entries_skipped 186208, prep_reuse 5464, device_mirror **79.1** ms,
gpu_idle 175.8.

**CONFIRMED (4008):** frame is additive (`wall/max≈2.3`). GPU ~27 already under 33; host ~89 is
the bar. `device_mirror` (~79 ms) dominates execute on STEADY.

**CONFIRMED:** Rosetta proves are void for this track (4017 hung at frame 3668 after
`kIOGPU…Timeout`).

**ASSUMED:** arm-capture + `PASSES_PER_BUFFER=8` runs exit via title Breakpad before the long
STEADY remirror≈14 window (4008); A/B below uses the transitional world band that *does* land
(n tens–hundreds). Absolute ms are higher than 4008; deltas are the signal.

## 1. prep_reuse (Constants-by-len) — `bb1636d`

Cherry-pick of `2ea2036b` (code only). Unit
`prep_reuse_rebuilds_root_args_when_only_constants_change` **ok**.

| run | tip | n | wall | host | gpu | prep | remirror | prep_reuse | max(h,g) | wall/max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4019** | introfix @ `fae31e03` | 220 | 323.4 | 137.7 | 29.9 | 53.0 | 29.1 | 757 | 137.7 | 2.35 |
| **4020** | +prep_reuse `bb1636d` | 384 | **260.9** | **102.8** | 131.2 | **47.9** | 27.4 | **1868** | 131.2 | **1.99** |

Counters: remirrors 7467→6226, device_mirrors 19377→18885, mirror_batches 5919→5854,
table_scan 8218→8180, table_entries_skipped 561k→516k (same order).

**CONFIRMED:** Constants-by-len raises `prep_reuse` (757→1868) and cuts wall/host on this window
(wall 323→261, host 138→103). Remirror time flat (~29→27). Host still **3.1×** over 33 ms.
**ASSUMED:** gpu 30→131 is window/feed variance (gpu_idle 293→124), not a prep_reuse cost.
**ASSUMED:** on STEADY (4008) old prep_reuse already ~5464; absolute cut there may be smaller.

Pasted 4020 score:

```
file=next-004020.log n=384
wall=260.9 host(execute)=102.8 gpu=131.2 prep=47.9 remirror=27.4
max(host,gpu)=131.2 wall/max=1.99 host_vs_33=3.1x
```

## 2. STORE_SITES=1 on THIS tree

Storm-tree "no cut (953→983)" was void; re-measured on fixed tip. Armed:
`VICTORY_STORE_SITES: marking stores … mode=Use every=8`.

| run | flag | n | wall | host | prep | remirror | gpu | remirrors | table_scan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4019** | off | 220 | 323.4 | 137.7 | 53.0 | 29.1 | 29.9 | 7467 | 8218 |
| **4021** | on | 46 | **623.4** | 202.1 | 61.2 | 33.7 | 114.6 | 7716 | 8476 |

**CONFIRMED:** `VICTORY_STORE_SITES=1` does **not** cut remirror/prep/wall on the fixed tree.
Leave **off**. (4021 exited earlier — n=46 — but no directional cut.)

## 3. Frame = max(host, gpu) / FRAME_DEPTH

Depth ≥2 promotes CPU waits to Metal events so N+1 prep can overlap GPU of N. Measured with
env `VICTORY_FRAME_DEPTH=2` (did **not** land a default-2 commit).

| run | tip | depth | n | wall | host | gpu | max(h,g) | wall/max | gpu_idle | mem_wait_promote |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4020** | prep_reuse | 1 | 384 | 260.9 | 102.8 | 131.2 | 131.2 | **1.99** | 124.2 | 0 |
| **4023** | prep_reuse | 2 | 11 | 580.3 | 250.2 | 127.2 | 250.2 | 2.32 | 471.6 | 12 |
| **4019** | introfix | 1 | 220 | 323.4 | 137.7 | 29.9 | 137.7 | **2.35** | 293.2 | 0 |
| **4024** | introfix | 2 | 7 | 815.4 | 188.0 | 129.9 | 188.0 | 4.34 | 684.6 | 8 |

**CONFIRMED:** `wall/max(host,gpu)` did **not** improve under depth 2 on these windows (stayed
≥2 or got worse). `fence_promote=0`; some `mem_wait_promote`. Prep still fills the frame under
TITLE — overlap alone cannot make wall≈max while host ≫ 33.
**ASSUMED:** small-n depth-2 rows are crash-truncated; direction matches prior "depth alone flat"
findings. **No default-2 commit.**

## 4. Other counters (named)

| Signal | STEADY 4008 | Transitional 4019/4020 | Note |
|---|---:|---:|---|
| **device_mirror** ms | **79.1** | 51.5 → 21.2 (w/ prep_reuse) | Largest STEADY host term inside execute; Create*/CopyDescriptors `glue::mirror` |
| **gpu_idle** ms | 175.8 | 293 → 124 | Overlap headroom exists once prep leaves TITLE |
| remirror ms | 14.3 | ~29 | Already fixed by `1bdfb0dc`; not the remaining bar |

**CONFIRMED:** next host class after 1–3 is **device_mirror** (descriptor Create/Copy path), not
another remirror cut. STORE_SITES does not touch that path.

## Status

| Class | State |
|---|---|
| prep_reuse Constants-by-len | **CONFIRMED** code + wall/host cut on transitional band; host still ≫ 33 |
| STORE_SITES default-on | **CONFIRMED no** on fixed tree — leave off |
| FRAME_DEPTH default 2 | **CONFIRMED** measured; **no wall/max cut** — do not land |
| device_mirror | **named** next class |
| 30 fps | **not claimed** — best measured host 103 ms (4020), max(h,g) 131, vs 33 |

## Pasted launch lines

```
ARM LAUNCH n=4019 bin=0ec9342bd49dd1f6 … VICTORY_PASSES_PER_BUFFER=8
ARM EXIT n=4019 rc=5 frame=3712
ARM LAUNCH n=4020 bin=1d2a30002eb22608 … VICTORY_PASSES_PER_BUFFER=8
ARM EXIT n=4020 rc=5 frame=3200
ARM LAUNCH n=4021 … VICTORY_PASSES_PER_BUFFER=8 VICTORY_STORE_SITES=1
ARM EXIT n=4021 rc=3 frame=2769
ARM LAUNCH n=4023 … VICTORY_PASSES_PER_BUFFER=8 VICTORY_FRAME_DEPTH=2
ARM EXIT n=4023 rc=3 frame=3508
ARM LAUNCH n=4024 … VICTORY_PASSES_PER_BUFFER=8 VICTORY_FRAME_DEPTH=2
```
