# FEED: prep outside TITLE, overlap with GPU

Date: 2026-11-30  
Branch: `perf/feed-overlap` @ tip  
Base: `perf/offlock-prep` @ `e146e1f9`  
Binary: `target-feed-arm/.../victory` arm64 sha16 `52057f24a0cefdf9`  
Device: Apple Silicon; Spotlight indexing disabled  
Harness: opencode `arm-capture` / `feed-ab2` (sets `VICTORY_KEYS`; `VICTORY_PASSES_PER_BUFFER=8` on the scored legs)

## Why (quoted; not re-derived)

| report | claim |
|---|---|
| `feed-rate.md` | wall ≈ gpu_span; gpu_idle/span ≈ 0.88; GPU idles between commits while host preps under TITLE |
| `prep-ahead.md` | residual is host feed gaps; lead+burst idle_frac 0.65 → 0.29; rest is prep still under TITLE |
| `chain-overlap.md` | HoldSubmit/`host.execute` before `cb.commit` is the serialiser; ORDER is not the wait |
| `frame-overlap-3.md` | depth≥2 TITLE yield: hold_submit 81.6 → 29.2 |

## Why depth≥2 piece yield was not the default

**CONFIRMED (code before this branch):**

1. `VICTORY_FRAME_DEPTH` defaulted to **1**.
2. At depth ≥ 2, `yield_pieces = depth2 && !feed` while `VICTORY_FEED_AHEAD` defaults **on** → submit kept TITLE and called `t.pump()` under one HoldSubmit.
3. Feed-ahead `Title::pump_budget(Some(1))` **ignored** `max_pieces` and drained every ready piece under that hold.
4. `VICTORY_PREP_AHEAD` is gated on feed-ahead, so `FEED_AHEAD=0` (to get yield) also killed burst.

## Change

| Commit | Class |
|---|---|
| `a620f548` | honour `pump_budget` under feed-ahead; yield TITLE between pieces at depth ≥2; (briefly) default depth 2 |
| follow-up | **keep default `FRAME_DEPTH=1`** — depth≥2+offlock cut idle but raised wall (below) |

Behaviour when `VICTORY_FRAME_DEPTH≥2`:

- submit: `hold_segments` then `with_title_kind(HoldSubmit, pump_budget(Some(1)))` loop (TITLE frees between pieces).
- timer: `pump_budget(Some(1))` at depth ≥ 2.
- feed-ahead still re-promotes; prep-ahead still lead+bursts inside each one-piece take.
- offlock unchanged (`VICTORY_OFFLOCK_PREP=1`).

Unit: `frame_depth::*`, `hold::max_pieces_stops_after_one_execute`, `feed_ahead::*`, `with_title_yielded_*`, `offlock_prep::*`, `depth_two_promotes_*`, `commit_burst_*` green.

## Measure

World gate: `draws∈[3000,6000]`, `wall<2000`. Same tip; legs also set `VICTORY_PASSES_PER_BUFFER=8` `VICTORY_EXCLUSIVE=1`.

| step | run | config | n | wall | gpu_idle | gpu_idle_span | hold_submit | execute | gpu | prep | timeouts |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 quote | 4071 | world encode ON | 2380 | 239.9 | 211.1 | 0.884 | 88.9 | 101.2 | 27.5 | 44.6 | — |
| A depth1 | **4773** | `FRAME_DEPTH=1` `OFFLOCK=0` | **293** | **253.2** | **227.3** | **0.898** | **90.7** | **108.1** | **22.6** | **52.1** | **8** |
| B yield+offlock | **4774** | depth **2** `OFFLOCK=1` | **528** | **417.9** | **143.6** | **0.344** | **133.8** | **266.9** | **277.1** | **212.6** | **0** |

Last half (same gate):

| leg | n | wall | gpu_idle | idle_span | hold_submit | execute |
|---|---:|---:|---:|---:|---:|---:|
| A 4773 | 147 | 259.1 | 234.5 | 0.906 | 91.6 | 107.9 |
| B 4774 | 264 | 409.6 | 139.2 | 0.340 | 132.2 | 262.9 |

Loading (`draws≤50`) short legs 4771/4772 (SIGTERM’d early by contention) already showed hold_submit 1.2→0.3 and idle_span 0.73→0.56 with wall flat ~33 — not the world bar.

### What moved

- **gpu_idle** 227 → **144** (−37%); **gpu_idle_span** 0.90 → **0.34** (−62%). Former idle filled: `gpu` 23 → 277.
- **wall** 253 → **418** (+65%) — **bar not met** (need wall↓ too).
- **hold_submit** 91 → **134** — did **not** reproduce overlap-3’s 85→29; execute/prep inflated (108→267, 52→213).
- `mem_wait_promote` 0 → 12 (depth≥2 promote fires); `dep_stall` still ~0.3 ms; `burst_cbs` still on (47→25).
- draws ~4424 / ~4566 (same band); cbs 69 → 81.

### Honest read

Yield+prep_ahead+offlock **does** overlap enough host prep with GPU to cut idle fraction hard. The host path under depth≥2 yield is **heavier** (prep/execute), so wall tracks a longer host+busy-GPU critical path and rises. No STOP write→read pair found — pieces leave TITLE; the miss is cost, not a forbidden unlock.

## Pixel / counts / timeouts

| Gate | Result |
|---|---|
| timeouts | A **8** (depth1 baseline); B **0** — no new timeouts on the yield leg |
| counts | draws/cbs in-band noise only |
| f250 / offline present | not landed this session (shared-machine SIGTERM on early legs; B exited rc=5 @ f2816) |

## Status

- **CONFIRMED:** why yield was off (depth 1 + feed kept TITLE + budget ignored); yield+budget honor shipped; world A/B on tip `52057f24a0cefdf9`.
- **CONFIRMED:** `gpu_idle` and `gpu_idle_span` **DOWN** (227→144, 0.90→0.34).
- **CONFIRMED:** `wall` **UP** (253→418); hold_submit did not fall to ~29; prep/execute inflated.
- **ASSUMED:** prep inflation is yield/offlock re-work under TITLE churn, not a missing STOP pair.
- **BLOCKED:** full bar (`gpu_idle/span`↓ **and** `wall`↓); defaulting `FRAME_DEPTH=2` — default stays **1**; set `VICTORY_FRAME_DEPTH=2` + `VICTORY_OFFLOCK_PREP=1` to opt in.
