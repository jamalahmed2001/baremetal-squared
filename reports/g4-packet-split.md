# G4 — THE PACKET SPLIT

Date: 2026-12-01  
Branch: `perf/g4-packet` tip `3ee42cecb`  
Worktree: `upstream/wt-g4`  
Binary: `target-g4-arm64/release/victory` arm64 sha16 `5c12991e12849553`  
Gate run: `upstream/runs/g4-packet-20261201-185655` (timeout 780 s → exit 124; GPU drain hung 66 CBs)  
Prior load-only: `upstream/runs/g4-packet-20261201-175931` sha16 `ed263a4e0950df1e`  
**Do not push.**

## Target

```
record frame N+1 (title, owned packet)  ||  prepare+encode frame N (worker, no TITLE)  ||  GPU renders N-1
=> wall = max(record, prepare, gpu), each <= ~33 ms, with NO single hold over a few ms.
```

## Measured fault (do not re-derive)

TITLE one mutex; `pump_async` posted then **waited**; `frame_depth` default 1.

| wall | lock_held | guest_host | gpu | gpu_idle | lock_max_hold | frame_depth |
|---:|---:|---:|---:|---:|---:|---:|
| 426 | 321 | 321 | 24.9 | 401 | **92** | 1 |

## Commits (one class each)

| # | class | commit | what |
|---|---|---|---|
| 1 | Owned packet | `5ffe14b7` | `FramePacket` owns list snapshots + named + heap starts |
| 2 | Hand-off queue | `0cac560b` | `sync_model::post_pump` returns (no `PUMP_CV.wait`) |
| 3 | Submit off TITLE | `30816f8c` → `169b0328` → `417a31d75` | worker + piece TITLE under `SUBMIT`; TITLE-free raw **reverted**; segment flush default under packet-split |
| 4 | frame_depth ≥ 2 | `e2d13399` | packet-split default depth **2** |

Unit: `packet::tests` 2 ok; `sync_model::tests::post_leaves_generation_open_for_the_worker` ok.

## Switch

`VICTORY_PACKET_SPLIT=1` (off by default). Owned-packet hand-off, no guest pump wait, depth default 2, mirrors on worker. Worker: `SUBMIT` + one TITLE hold per segment piece (`FEED_FLUSH_SEGMENTS` defaults on with packet-split).

## Bands

Env: `VICTORY_PACKET_SPLIT=1 VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_METAL_PHYSICAL_HEAPS=1 VICTORY_TRACE_FRAME_TIME=1`, setup Down/Enter then continuous Enter, headless 780 s, Series S, `VICTORY_LIFT_DIR=lift-arm64` (`librt` restored from `bak-pre-imports-leaf` after an 18:13 rebuild dropped `_rt_note_store_n_slow`).

### BEFORE — fault quote

| band | n | wall med/p90 | lock_max_hold | gpu_idle | frame_depth | draws | picture |
|---|---:|---|---:|---:|---:|---:|---|
| world | (quote) | 426 / — | **92** | 401 | 1 | ≥3000 | RENDERING |

### AFTER — gate run `g4-packet-20261201-185655` sha16 `5c12991e12849553`

Scorer world/prologue bands require `wall<2000`. The only draws≥3000 frames had wall 2913 / 10098 → **n=0** in the scorer. Documented below without that filter.

| band | n | wall med/p90 | lock_max_hold med/p90/max | gpu_idle med | frame_depth | draws | picture |
|---|---:|---|---|---:|---:|---:|---|
| load draws≤50 | 2127 | 33.3 / 37.6 | **0.4 / 2.5 / 551.6** | 1.5 | **2** | 4 | LOAD |
| world 3000–6000 wall&lt;2000 | **0** | — | — | — | **2** | — | **FAIL gate** |
| world draws≥3000 any wall | **2** | 6506 / 2913 | **117 / 50 / 184** | 4132 | **2** | 3641 | entered then hung |
| prologue 700–2000 wall&lt;2000 | **0** | — | — | — | — | — | **BLOCKED** |

Load holds&gt;90 ms: **6** of 2127 (sites: `glue.rs:1118` piece pump). After the two world-sized frames the GPU left **66** CBs in flight (~655 s); timeout drain then exit 124.

## Per class

| class | evidence | verdict |
|---|---|---|
| 1 Owned packet | unit `packet_holds_owned_segment_snapshots`; submit builds `FramePacket` | **CONFIRMED** |
| 2 Hand-off no wait | unit `post_leaves_*`; guest `post` returns; load `hold_submit` med **0.4** (vs fault 202) | **CONFIRMED** (load); world entry still `hold_submit` med **180** on the two slow frames |
| 3 Submit off TITLE | TITLE-free raw encode → boot GPU timeout. Shipped: piece TITLE + segment flush. Load lock_max_hold med/p90 small; spikes remain at piece pump; world entry lock_max_hold **184** | TITLE-free **BLOCKED**; piece+segment path **ASSUMED** on load; world hitch **FAIL** |
| 4 frame_depth ≥ 2 | every scored frame `frame_depth=2` | **CONFIRMED** |

## Gate

| check | status |
|---|---|
| p90 near median (world) | **FAIL** — no wall&lt;2000 world sample; two entry frames wall 2.9s / 10s |
| lock_max_hold few ms (world) | **FAIL** — entry max **184** ms (load p90=2.5 but max=552) |
| frame_depth ≥ 2 | **CONFIRMED** |
| picture RENDERING draws≥3000 | **ASSUMED** briefly (2 frames draws≈3640) then GPU hang — not a STEADY world band |

## Status

**BLOCKED** on the world/prologue gates: architecture classes 1/2/4 land and show on load (`hold_submit`↓, `frame_depth=2`); class 3 TITLE-free encode is not shippable; piece-TITLE + segment flush still allows multi-hundred-ms single holds and the first world-sized submits did not produce a STEADY band (wall≫33 ms, then 66 CB hang). Live path: `VICTORY_PACKET_SPLIT=1`.
