# G4 — THE PACKET SPLIT

Date: 2026-12-01  
Branch: `perf/g4-packet` tip `b2331549`  
Worktree: `upstream/wt-g4`  
Binary: `target-g4-arm64/release/victory` arm64 sha16 `ed263a4e0950df1e`  
Run: `upstream/runs/g4-packet-20261201-175931` (780 s, exit 124 timeout)  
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
| 3 | Submit off TITLE | `30816f8c` → `169b0328` | PACKET_SPLIT worker; TITLE-free raw encode **reverted** after boot GPU timeouts; piece TITLE under `SUBMIT` |
| 4 | frame_depth ≥ 2 | `e2d13399` | packet-split default depth **2** |

Unit: `packet::tests` 2 ok; `sync_model::tests::post_leaves_generation_open_for_the_worker` ok.

## Switch

`VICTORY_PACKET_SPLIT=1` (off by default). Owned-packet hand-off, no guest pump wait, depth default 2, mirrors on worker. Worker: `SUBMIT` + one TITLE hold per piece.

## Bands

Env: `VICTORY_PACKET_SPLIT=1 VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_METAL_PHYSICAL_HEAPS=1 VICTORY_TRACE_FRAME_TIME=1`, continuous Enter (0.5 s step), headless 780 s, Series S, `VICTORY_LIFT_DIR=lift-arm64`.

### BEFORE — fault quote

| band | n | wall med/p90 | lock_max_hold | gpu_idle | frame_depth | draws | picture |
|---|---:|---|---:|---:|---:|---:|---|
| world | (quote) | 426 / — | **92** | 401 | 1 | ≥3000 | RENDERING |

### AFTER — load frames only (world never reached)

`frame_time` draws stayed at **11** for the whole run (n=23058). Cumulative `frame presented` draws capped at **90112**. Scorer world/prologue bands: **n=0**.

| band | n | wall med/p90 | lock_max_hold med/p90/max | gpu_idle med | frame_depth | draws | picture |
|---|---:|---|---|---:|---:|---:|---|
| load draws=11 | 17774+ | 33.3 / 39.7 | **0.5 / 1.2 / 135.8** | 0.6 | **2** | 11 | LOAD (not judged) |
| world 3000–6000 | **0** | — | — | — | — | — | **BLOCKED** |
| prologue 700–2000 | **0** | — | — | — | — | — | **BLOCKED** |

All frames wall&lt;2000: lock_max_hold med **0.4** p90 **1.0**; holds&gt;90 ms: **7** of 23057 (spikes remain).

## Per class

| class | evidence | verdict |
|---|---|---|
| 1 Owned packet | unit `packet_holds_owned_segment_snapshots`; submit builds `FramePacket` | **CONFIRMED** |
| 2 Hand-off no wait | unit `post_leaves_*`; guest `post` returns; load `hold_submit` med **0.6** (vs fault 202) | **CONFIRMED** (load); world **BLOCKED** |
| 3 Submit off TITLE | TITLE-free raw encode → boot GPU timeout (exit 70, first attempt). Shipped: piece TITLE under SUBMIT. lock_max_hold med/p90 tiny on load; **7** spikes &gt;90 ms remain | TITLE-free **BLOCKED**; piece path **ASSUMED** helpful; world gate **BLOCKED** |
| 4 frame_depth ≥ 2 | every scored frame `frame_depth=2` | **CONFIRMED** |

## Gate

| check | status |
|---|---|
| p90 near median (world) | **BLOCKED** — no world sample |
| lock_max_hold few ms (world) | **BLOCKED** — no world sample; load p90=1.2 but max=136 and 7×&gt;90 ms |
| frame_depth ≥ 2 | **CONFIRMED** |
| picture RENDERING draws≥3000 | **BLOCKED** — load only (encoded draws=11) |

## Status

**BLOCKED** on world/prologue gates (load stall). Architecture classes 1/2/4 landed and show on load; class 3 TITLE-free encode not shippable yet; piece-TITLE hand-off is the live path under `VICTORY_PACKET_SPLIT=1`.
