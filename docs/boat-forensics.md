# Boat-window forensics (read-only) • 2026-12-29

Evidence only. No production edits. No game runs. Sources under
`/Users/jamalahmed/Desktop/Projects/gta6-as-compat/upstream/runs/` and
`/tmp/bmvi-*.log`, `/tmp/bm-cert.log`.

Boat tags on disk today: **`p1-boat-postready`**, **`p1-stable-boat`** only.
`p1-boat-newready` and `p1-capture-load` are **absent**. Picture-only leftover
`picture/p1-boat/` (09:45) has 6109-byte black presents and no `run.log`.

Target window for certification is frames **4500..6500**. Neither run today
reached it (cap ≈540 s wall; both exited on `--seconds`).

## 1. Timeline per boat run

| Run | Start (UTC) | End (UTC) | Wall s | Frames (`frame time:`) | Eff. FPS | Mean / p50 wall ms | `command buffer failed` lines | `slow (>500ms)` CB | Frames wall>1s | BIN_SHA (meta) |
|---|---|---|---|---|---|---|---|---|---|---|
| p1-boat-postready | 10:28:48 | 10:37:48 | 540.7 | 1857 | 3.50 | 285.8 / 33.5 | 46 | 248 | 64 | `071df156…eef279` |
| p1-stable-boat | 10:56:25 | 11:05:27 | 542.4 | 2015 | 4.21 | 237.5 / 33.4 | 7 | 141 | 68 | `bc604774…6b01f3` |

### Stall clusters (frame wall >1000 ms, gap ≤15 s) and CPU neighbours

| Run | Cluster | Wall-clock (UTC) | Stall frames | Nearby CB faults (±5 s) | What else was on the box (stamped logs) |
|---|---|---|---|---|---|
| postready | C0 | 10:29:18..10:29:20 | 2 | 0 | healAB2 relaunched workers at 10:27:04 (`workers: 1`). `_build-parity.log` 10:28:12: watcher start → **ERROR no bench binary** (no compile). |
| postready | **C1 (main)** | **10:30:23..10:33:07** | **51** | **0** | No stamped cargo `Finished`/`Compiling` in this window. Next build-parity stamp is **10:43:33** (after the run). Supervisor 10:33:32: `merge deferred: a build or benchmark is in flight` (the boat run itself). **No idle/heavy sample during C1.** |
| postready | C2–C3 | 10:33:28, 10:34:05 | 1+1 | 0 | Still no concurrent cargo stamp. |
| postready | C4–C5 | 10:34:51..10:35:27 | 1+2 | 3+18 | First gfx CB failures begin **10:34:47** (after the main stall). Fault storm at 10:35:23. |
| postready | C6–C9 | 10:36:15..10:37:39 | 1+1+3+1 | 0–4 | RT-build CB failures 10:35:57..10:37:46; run ends 10:37:48. |
| stable | C0 | 10:56:58..10:57:01 | 2 | 0 | Prior house run ended 10:55:46. Build-parity last DONE **10:53:49**. `_v857.log` already `heavy=2 idle=5%` at 10:55:53. |
| stable | **C1 (main)** | **10:58:14..11:04:00** | **65** | **0** | `_v857.log`: 10:58:16 / 11:00:42 still `heavy=2 idle=13–15%`. At 11:01:47 `heavy=0 idle=77%` then immediately refuses a gate: `load1=19.85` with top CPU **node / esbuild / Virtualization VM / ReportCrash** (not cargo). CB faults only from **11:04:58**. |
| stable | C2 | 11:04:24 | 1 | 0 | Late RT/gfx failures 11:04:58..11:05:26; exit 11:05:27. |

### Correlation (contention vs faults vs neither)

| Run | Correlates with concurrent heavy procs? | Correlates with own CB faults? | Notes |
|---|---|---|---|
| p1-boat-postready | **Not shown.** Worker relaunch at 10:27 is noted, but build-parity did **not** compile during the run (10:28 ERROR; next compile 10:43). No idle/heavy counter covers C1. | **No for the main stall.** C1 has 0 nearby faults; failures start ~10:34:47 after C1. | Slowness onset = draw ramp (~frame 1728), not fault onset. |
| p1-stable-boat | **Mixed / weak.** `heavy=2` is present both in the fast phase (10:57..10:58, ~28 fps) and the stall. Clearing to `heavy=0` at 11:01:47 does **not** restore sustained fps (16/52 frames still >1 s). Other CPU (node/esbuild/VM) still high (`load1≈20`). | **No for the main stall.** 0/68 stall frames within 5 s of a fault; faults are end-of-run. | Stall onset aligns with recorded-draws jump (9845 → 25149 at frames 1856→1920). During stall, mean `lock_held≈4019 ms` of `wall≈4163 ms` (internal hold, not lock wait alone). |

## 2. First 2000 frames: draws / `put_off` (real work or stalled from the start?)

Both runs do **real, fast work from the start**. Frames ~64..1700 sit near **30 fps** with `put_off=0`. The collapse begins only when cumulative recorded draws explode (gameplay / streaming ramp), still far below the 4500 boat window.

### p1-boat-postready — `native draws so far` every 64 frames

| frame | recorded | encoded | put_off | Δrecorded | s since prev | ts (UTC) |
|---|---|---|---|---|---|---|
| 64 | 63 | 63 | 0 | 63 | — | 10:29:22 |
| 128 | 127 | 127 | 0 | 64 | 2.1 | 10:29:24 |
| 256 | 255 | 255 | 0 | 64 | 2.1 | 10:29:28 |
| 512 | 626 | 626 | 0 | 179 | 2.8 | 10:29:37 |
| 1024 | 3031 | 3031 | 0 | 569 | 2.1 | 10:29:55 |
| 1536 | 7640 | 7640 | 0 | 549 | 2.3 | 10:30:12 |
| 1664 | 8732 | 8732 | 0 | 578 | 2.1 | 10:30:17 |
| 1728 | 20255 | 20127 | 128 | 11523 | 9.2 | 10:30:26 |
| 1792 | 127430 | 127221 | 209 | 107175 | 93.1 | 10:31:59 |
| 1856 | 239888 | 239589 | 299 | 112458 | 309.0 | 10:37:08 |

Frame-index buckets (postready): `[64:1500]` mean wall ≈33–36 ms (~28–30 fps, `>500ms` ≈0); `[1500:2000]` mean 1255 ms (~0.8 fps, 98 frames >500 ms).

### p1-stable-boat — same

| frame | recorded | encoded | put_off | Δrecorded | s since prev | ts (UTC) |
|---|---|---|---|---|---|---|
| 64 | 63 | 63 | 0 | 63 | — | 10:57:03 |
| 128 | 127 | 127 | 0 | 64 | 2.1 | 10:57:05 |
| 256 | 255 | 255 | 0 | 64 | 2.1 | 10:57:09 |
| 512 | 511 | 511 | 0 | 64 | 2.3 | 10:57:18 |
| 1024 | 2764 | 2764 | 0 | 260 | 2.1 | 10:57:36 |
| 1536 | 6985 | 6985 | 0 | 615 | 2.1 | 10:57:54 |
| 1792 | 9209 | 9209 | 0 | 540 | 2.1 | 10:58:03 |
| 1856 | 9845 | 9845 | 0 | 636 | 2.1 | 10:58:05 |
| 1920 | 25149 | 25052 | 97 | 15304 | 28.9 | 10:58:34 |
| 1984 | 75942 | 75784 | 158 | 50793 | 211.6 | 11:02:05 |

Frame-index buckets (stable): `[64:1500]` mean wall ≈33–36 ms (~28–30 fps); `[1500:2000]` mean 507 ms (~2 fps, 52 frames >500 ms).

**Answer:** not stalled from the beginning. Menu/load-ish frames are healthy; the 540 s budget is burned by multi-second frames after the draw ramp (~1728 postready / ~1920 stable), so the process never reaches 4500.

## 3. 15 fps boat certification on disk

| Log | When | Scene window | FPS |
|---|---|---|---|
| **`/tmp/bm-cert.log`** | **Mon Dec 28 19:30–19:37 UTC** (evening, not this morning) | **boat 4500..6500** | **`cert-boat-off` FPS=15.02**; **`cert-boat-on` FPS=15.27**; faults=0; recorded draws OK (12.8M / 13.4M) |
| `upstream/runs/_bench-watcher.log` | Sat Dec 26 22:44 UTC | boat 4500..6500 | FPS=10.90 (older baseline) |
| `upstream/runs/_wave1-gates.log` | Dec 27 ~09:00 UTC | **intro** 1800..3600 | FPS=15.94 — **not boat** |

No Dec 29 morning boat log on disk reports ~15 fps in 4500..6500.

## VERDICT

**(c) insufficient evidence** to call today's boat abort either pure external contention or an internal regression versus the 15 fps cert. The contention hypothesis fails a direct log test on `p1-stable-boat`: `_v857.log` shows `heavy=2` throughout the **fast** ~28 fps stretch (10:57–10:58) as well as the stall, and `heavy=0` at 11:01:47 does not restore sustained fps while `load1` stays ~20 from node/esbuild/VM. The fault hypothesis also fails: both main stall clusters (postready 10:30:23–10:33:07, stable 10:58:14–11:04:00) have **zero** nearby `command buffer failed` lines; faults arrive later. What the logs do show is an internal phase change — recorded draws and `put_off` jump, `lock_held` absorbs almost all wall time — that burns the 540 s cap around frame ~1800–2000. Whether that phase is slower than the Dec 28 evening cert (`/tmp/bm-cert.log`, boat 4500..6500 at 15.02/15.27 fps) cannot be judged because **today's binaries never entered 4500..6500**. **Missing measurement:** one contention-gated boat run (`heavy=0`, idle ≥70%, no concurrent node/esbuild/cargo) on the current binary that actually reaches frames **4500..6500** and emits the same FPS summary as `bm-cert.log`.
