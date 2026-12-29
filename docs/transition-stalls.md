# Transition stalls (read-only forensics) • 2026-12-29

Evidence only. No production edits. No game runs. No builds.
Sources under `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/upstream/runs/`.
Absent on disk: `p1-quiet-load*`, `p1-capture-load` (no `run.log`).

Canonical shape (matches the mission numbers): **`p1-stable-boat`**.
Zero-fault corroboration: **`p1-window-load`**, **`p1-window-load-cap`**, **`p1-stable-intro`**.

## Proven shape across runs

| Run | Frames | p50 / p95 / p99 ms | `>500ms` | faults | put_off max | [64:1500] mean | [1500:2000] mean / `>500` | Onset (first wall>1s after fr 100) |
|---|---|---|---|---|---|---|---|---|
| **p1-stable-boat** | 2015 | 33.4 / 62.1 / 6341 | 69 | 7 | 2048 | **34.8** | **506.0 / 52** | **1914** (7368 ms) |
| p1-qm-boat | 1817 | 33.4 / 77.0 / 6543 | 76 | 1 | 2048 | 33.9 | 1416 / 73 | 1666 |
| p1-stable-load | 1739 | 33.3 / 42.1 / 384 | 18 | 4 | 2048 | 34.0 | 569 / 14 | 1726 |
| p1-window-load | 1808 | 33.4 / 47.3 / 2296 | 23 | **0** | 1024 | 33.8 | 219 / 20 | 1605 |
| p1-window-load-cap | 1762 | 33.4 / 47.1 / 3439 | 47 | **0** | 1024 | 33.7 | 596 / 44 | 1658 |
| p1-stable-intro | 1799 | 33.4 / 42.3 / 4942 | 48 | **0** | 1024 | 34.0 | 721 / 45 | 1755 |
| p1-stable-house | 1649 | 33.3 / 43.9 / 10141 | 25 | 1 | 1024 | 34.1 | 1816 / 22 | 1628 |
| p1-qm-city | 1544 | 33.3 / 43.6 / 620 | 16 | 11 | 2048 | 34.5 | 7141 / 14 | 1531 |

`p1-stable-boat` sub-buckets (the “[1500:2000] collapse” is almost entirely post-1913):

| Window | n | mean wall ms | frames `>500ms` |
|---|---|---|---|
| [64:1500] | 1437 | 34.8 | 1 |
| [1500:1800] | 301 | 35.0 | 0 |
| [1800:1913] | 114 | 33.4 | 0 |
| **[1914:2000]** | **87** | **2749** | **52** |
| [2000:2015] | 16 | 8634 | 14 |

Wall-time burn on `p1-stable-boat`: frames [64:1913] = **64.2 s**; frames [1913:] = **377.3 s** of 478.6 s summed frame wall (the ~540 s `--seconds` cap dies here). Every window past ~1800 that still needs wall-clock time runs out inside this cluster.

Zero-fault load still pays: `p1-window-load` has 0 faults / 0 hangs, p50 33.4 / p95 47.3, yet **20** frames ≥2 s consume **57.3 s** (~19% of a 300 s cap; p99 ≈2290 ms). Same onset pattern (put_off → first multi-second frame), milder amplitude.

## 1. Worst 30 frames — `p1-stable-boat`

Events between the previous frame-time line and this one are attributed to the frame (put_off / first-bind / slow-CB / hw_rt that fire while the frame is being produced). Startup frame 1 (wall≈32 s) excluded. CB column: count of `metal4: command buffer slow (>500ms)` in-window; “max” is the highest-`wall_ms` of those; `late` = gpu_ms&lt;100 with wall_ms&gt;500.

| # | frame | wall ms | put_off | Δput_off | first binds | pso_miss ms | remirror ms | cb_latency / max | gpu ms | slow CB (serial / gpu_ms / wall_ms / waits) | hw_rt | dominates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2015 | 24175.5 | 2048 | +0 | 15 | 135.9 | 16522.3 | 34854 / 10244 | 3555 | 7×; max ser=6055 gpu=0 wall=10245 waits=`["ext:…"]` (late 4) | — | recovery + CB lateness |
| 2 | 2004 | 11448.3 | 1024 | +0 | 47 | 158.5 | 10793.0 | 4605 / 560 | 605 | 2×; max ser=5756 gpu=54 wall=560 waits=`[]` (late 2) | — | recovery (remirror) |
| 3 | 2012 | 11177.0 | 2048 | +0 | 0 | 0.0 | 8869.6 | 28162 / 2856 | 2173 | 11×; max ser=5965 gpu=282 wall=2633 waits=`[]` (late 9) | — | recovery + CB lateness |
| 4 | 2014 | 10052.3 | 2048 | +0 | 22 | 22.1 | 9416.9 | 16481 / 1562 | 996 | 11×; max ser=6017 gpu=0 wall=1543 waits=`[]` (late 9) | blas_live=2738 | recovery + CB lateness |
| 5 | 2011 | 9206.7 | 2048 | +0 | 0 | 0.0 | 8712.4 | 3787 / 459 | 457 | — | — | recovery (remirror) |
| 6 | 2005 | 9133.0 | 2048 | **+1024** | 52 | 159.2 | 8336.7 | 2446 / 330 | 629 | — | — | recovery (remirror) |
| 7 | 2008 | 9081.9 | 2048 | +0 | 0 | 0.0 | 8216.8 | 4653 / 546 | 559 | 1×; max ser=5855 gpu=99 wall=514 waits=`[]` | — | recovery (remirror) |
| 8 | 2013 | 8849.0 | 2048 | +0 | 32 | 120.7 | 7973.3 | 4384 / 573 | 329 | 3×; max ser=5991 gpu=123 wall=553 waits=`[]` | — | recovery (remirror) |
| 9 | 2009 | 8735.0 | 2048 | +0 | 0 | 0.0 | 8197.5 | 11305 / 1306 | 346 | 8×; max ser=5884 gpu=199 wall=1251 waits=`[]` (late 7) | — | recovery + CB lateness |
| 10 | 2007 | 8558.6 | 2048 | +0 | 4 | 10.3 | 7709.8 | 6734 / 844 | 652 | 4×; max ser=5825 gpu=210 wall=691 waits=`[]` | — | recovery (remirror) |
| 11 | 2006 | 8052.6 | 2048 | +0 | 36 | 38.6 | 7141.6 | 4601 / 581 | 536 | 1×; max ser=5798 gpu=125 wall=554 waits=`[]` | — | recovery (remirror) |
| 12 | 2010 | 7763.0 | 2048 | +0 | 0 | 0.0 | 7506.7 | 3585 / 424 | 413 | — | — | recovery (remirror) |
| 13 | 1939 | 7503.2 | 1024 | +0 | 0 | 0.0 | 6227.4 | 12964 / 1733 | 996 | 7×; max ser=5012 gpu=207 wall=1276 waits=`[]` (late 6) | — | recovery + CB lateness |
| 14 | 1964 | 7401.7 | 1024 | +0 | 0 | 0.0 | 6679.4 | 6890 / 768 | 805 | 5×; max ser=5567 gpu=0 wall=768 waits=`[]` (late 3) | — | recovery + CB lateness |
| 15 | **1914** | **7368.4** | **1024** | **+1024** | **1752** | **972.6** | 2518.6 | 8237 / 1316 | 1494 | 7×; max ser=4460 gpu=51 wall=1316 waits=`[]` (late 6; 1 gpu-dom) | **blas_live=412** | **compile stall** |
| 16 | 1937 | 7292.1 | 1024 | +0 | 2 | 168.4 | 6064.1 | 16270 / 1759 | 277 | 7×; max ser=4964 gpu=186 wall=1753 waits=`[]` (late 6) | — | recovery + CB lateness |
| 17 | 1938 | 7272.3 | 1024 | +0 | 0 | 0.0 | 6068.1 | 13362 / 1397 | 846 | 11×; max ser=4989 gpu=161 wall=1281 waits=`[]` (late 9) | — | recovery + CB lateness |
| 18 | 1965 | 6762.5 | 1024 | +0 | 0 | 0.0 | 6197.0 | 5300 / 674 | 339 | 4×; max ser=5586 gpu=208 wall=670 waits=`[]` | — | recovery (remirror) |
| 19 | 1953 | 6476.9 | 1024 | +0 | 26 | 17.3 | 5365.7 | 1305 / 327 | 469 | — | — | recovery (remirror) |
| 20 | 1942 | 6341.6 | 1024 | +0 | 0 | 0.0 | 5445.9 | 4290 / 560 | 352 | 1×; max ser=5077 gpu=124 wall=504 waits=`[]` | — | recovery (remirror) |
| 21 | 1945 | 6337.1 | 1024 | +0 | 2 | 12.9 | 5534.7 | 10247 / 1309 | 482 | 7×; max ser=5146 gpu=320 wall=1197 waits=`[]` (late 6) | — | recovery + CB lateness |
| 22 | 2002 | 6225.4 | 1024 | +0 | 73 | 172.6 | 5870.7 | 542 / 232 | 353 | — | — | recovery (remirror) |
| 23 | 1936 | 6164.2 | 1024 | +0 | 0 | 0.0 | 5110.2 | 10829 / 1438 | 730 | 7×; max ser=4943 gpu=0 wall=1325 waits=`[]` (late 6) | — | recovery + CB lateness |
| 24 | 1940 | 5946.1 | 1024 | +0 | 0 | 0.0 | 5282.3 | 5408 / 692 | 566 | 4×; max ser=5034 gpu=171 wall=659 waits=`[]` | — | recovery + CB lateness |
| 25 | 2003 | 5606.9 | 1024 | +0 | 24 | 112.9 | 5424.1 | 558 / 86 | 179 | — | — | recovery (remirror) |
| 26 | 1959 | 5578.0 | 1024 | +0 | 9 | 18.3 | 5313.3 | 911 / 198 | 254 | — | — | recovery (remirror) |
| 27 | 1941 | 5546.9 | 1024 | +0 | 0 | 0.0 | 4844.1 | 5806 / 722 | 308 | 4×; max ser=5056 gpu=186 wall=676 waits=`[]` | — | recovery + CB lateness |
| 28 | 1944 | 5508.5 | 1024 | +0 | 4 | 44.1 | 5034.3 | 7989 / 924 | 410 | 6×; max ser=5121 gpu=217 wall=924 waits=`[]` | — | recovery + CB lateness |
| 29 | 1960 | 5386.7 | 1024 | +0 | 0 | 0.0 | 5162.0 | 960 / 165 | 357 | — | — | recovery (remirror) |
| 30 | 1963 | 5309.0 | 1024 | +0 | 0 | 0.0 | 5037.3 | 1099 / 182 | 227 | — | — | recovery (remirror) |

Dominance among the worst 30: **compile stall 1**, **recovery (remirror) 16**, **recovery + CB lateness 13**. Pure GPU-heavy CB does not lead any of the top 30.

## 2. Causal chain (counters)

### What STARTS (not at frame 1500 — at frame ~1914 on boat)

Frames 64→1913 stay at ~30 fps. The transition is a single phase change on the frame that produces the first `pipelines put off` storm:

| Counter | Just before (fr 1913) | Onset frame (fr 1914 window) |
|---|---|---|
| wall ms | 39.2 | **7368** |
| `pipelines put off` | 0 | **1 → 1024** (power-of-two log lines in &lt;3 s wall) |
| `first bind` (this frame field) | ~0/frame | **1752** (bin [1900:2000) = 2070 of 2422 run total; [64:1500] had only 17) |
| `pso_miss_ms` / `pipe_offlock` | 0 | **972.6** |
| `archive_session` | 6 | **57** (`archive_miss` 0→1) |
| `native draws` (glue) | fr 1856: recorded=9845, put_off=0 | fr 1920: recorded=**25149**, put_off=**97** |
| `hw_rt: feed` | none | **first feed** `frame=0 blas_live=412` (then 64→1772, 128→2738) |
| msc translate | — | **no** mid-run `msc` translate spike; only startup converter lines + prewarm `msc_hits=1336 msc_misses=0` |

So: **not** a quiet “frame 1500” boundary. The [1500:2000] mean is an artifact of averaging a still-fast 1500–1913 with a collapsed 1914–2000. What starts is a **gameplay/streaming pipeline-compile wave** (first binds + put_off 1024–2048) coincident with **hw_rt feed** starting and recorded draws exploding — a new scene-work phase, not msc cold-translate.

Cross-run: every listed run’s first wall&gt;1 s after frame 100 lands within one frame of its first `put_off=1` log (onset 1531–1914 depending on scene). put_off 1024–2048 always fires in that same window.

### Which cost dominates which stall class

**Class A — onset compile stall (one frame, e.g. 1914)**  
- Dominated by **compile stall**: `pso_miss_ms≈973`, 1752 first binds, put_off 0→1024.  
- Secondary: remirror already 2519 ms; slow CBs in-window are mostly **completion-callback lateness** (6/7 with gpu≪wall, waits often `[]` or external serial waits) — the CPU held the frame for compiles while CBs aged on the wall clock.  
- GPU-heavy is the minority (1/7 CBs with gpu≈wall on ser=4462).

**Class B — sustained recovery (almost all later worst frames)**  
- Dominated by **recovery pay**: `remirror_ms` is 45–95% of wall (e.g. 2015: 16522 of 24175; 2004: 10793 of 11448). `lock_held≈wall`.  
- Draws stay huge (fr 1984: recorded=75942, put_off=158).  
- put_off second doubling 1024→2048 at fr ~2005 coincides with another remirror spike, not a new bind storm of 1914’s size.

**Class C — completion-callback lateness (co-factor on ~half of Class B)**  
- Across transition slow CBs (frame_at 1500–2015, n=137): mean **gpu_ms=111**, mean **wall_ms=3564**; **108/137** have gpu&lt;100 and wall&gt;500; only **5/137** are gpu-dominated (gpu&gt;0.5×wall); **52/137** have non-empty `waits` (external fence serials).  
- Frame-time `cb_latency` often exceeds wall (e.g. 2015: 34854 vs 24175) while `gpu` is a few seconds — lateness / queue depth, not shader ALU.

**Class D — GPU-heavy CB**  
- Present but **not** the lead cost on the worst frames. A few individual CBs are GPU-long (ser=4462 gpu=1178 wall=1191 at onset; ser=6075 gpu=737 wall=33802 still wall-dominated). Do not treat the transition as “the GPU got slower” first.

**Faults** (7 on stable-boat) arrive after the main stall cluster — same conclusion as `docs/boat-forensics.md`. Zero-fault runs still show Class A→B.

## 3. Minimal next lever (ranked by evidence weight)

### #1 lever (highest weight): move the put_off / first-bind compile wave off the frame path earlier

**Why:** every run’s multi-second onset is within one frame of `pipelines put off` starting; Class A is literally `pso_miss` + first-bind count; Class B remirror follows the draw/put_off ramp that the compile wave unlocks. Prewarm already reports `archive_warm=true` for **compute** (`msc_hits=1336`) but the storm is **graphics** first-binds (vertex/pixel/compute mix) with `archive_session` jumping 6→57 — archive/prewarm coverage does not include this wave.

**Measurement that confirms it:**
1. Baseline: `p1-stable-boat`-class run; record onset frame F0, put_off time-to-1024, first-bind count on F0, wall ms on F0, and sum(wall) for F0..F0+100.
2. Change: prewarm / off-thread compile the pipelines that today first-bind in [F0−64, F0+64] (or compile put_off work on a worker before the title reaches that scene phase) — **no per-hash hardcoding**; select by “about to be bound / put_off queue”, same transferable rule for every scene.
3. Pass: onset F0 wall drops by ≥50%, put_off 0→1024 no longer lands inside a single frame-time sample (either reaches 1024 before F0 or drains without `pso_miss_ms>200` on F0), and sum(wall) F0..F0+100 falls enough that a 540 s cap reaches the prior certification window (boat 4500..6500). Fail closed if only remirror improves while put_off onset is unchanged.

### Alternatives (lower weight)

| Rank | Lever | Evidence weight | Confirm by |
|---|---|---|---|
| 2 | Cap / budget remirror work per frame (Class B) | High on amplitude after onset; **does not** explain F0 | After #1 (or with put_off held), remirror_ms/wall on F0+10..F0+100; if remirror still &gt;50% wall with put_off flat, remirror is the residual |
| 3 | Extend `--seconds` / scene cap to separate “slow transition” from “broken transition” | Medium — measurement hygiene, not a fix | Same binary, 900–1200 s cap: if fps recovers after put_off plateaus and boat 4500..6500 is reached at ≥15 fps, transition is finite cost; if put_off keeps climbing and wall stays multi-second, transition is unbounded |
| 4 | Off-thread Metal PSO create only (narrower than #1) | Medium — subset of #1 | `pso_miss_ms` on F0 → 0 while first-bind count unchanged; if wall barely moves, remirror/draws dominate and #2 rises |
| 5 | Hunt GPU-heavy CBs / waits | Low for this defect | Only 5/137 transition slow CBs are gpu-dominated; fixing those cannot explain remirror-led frames |
| 6 | Blame msc mid-run translate | Rejected | No mid-run msc translate lines; prewarm msc_misses=0 |

## VERDICT

The transition stall is a **pipeline-compile onset at the gameplay/streaming phase change** (put_off 1024–2048 + first-bind spike + hw_rt feed start + draw ramp), followed by **remirror recovery pay** with **CB completion lateness** as a co-factor. It is not a frame-1500 cliff, not msc translate, and not primarily GPU-heavy command buffers. Next lever: **prewarm or off-thread the put_off/first-bind compile wave before that phase**, proven by onset-frame `pso_miss` / put_off timing / F0..F0+100 wall sum.
