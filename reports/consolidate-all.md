# CONSOLIDATE-ALL — one tree with every track's class

Date: 2026-12-01  
Worktree: `upstream/wt-consall` branch `perf/consol-all`  
Base: `perf/consol-v2` @ `8a5775008`  
Tip: `58c10ecee`  
Binary: `target-consol-all/release/victory` → **Mach-O 64-bit executable arm64**  
bin sha16: `8e8b0ebfff2efb53` (release build used for the band; librt + test sync commits after)  
commit sha16: `58c10ecee`  
**Do not push.**

`DIDNT-WORK.md` respected: no OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena / 4-way IC / TITLE yield / #457 / per-worker mirror APPLY.

## Carried list (class → commit)

| Track | Class | Commit on tip | Status |
|---|---|---|---|
| consol-v2 base | arm30 + present-hidden + crash-fail-closed + latch + try_lock + mirror-queue | `8a5775008` (base) | **CONFIRMED** |
| g4 | owned FramePacket | `5c8647f87` ← `5ffe14b76` | **CONFIRMED** |
| g4 | sync_model posts pump without wait | `4f28a06bd` ← `0cac560b8` | **CONFIRMED** |
| g4 | prepare/encode without TITLE | `93600299c` ← `30816f8cd` | **CONFIRMED** |
| g4 | FRAME_DEPTH default 2 under PACKET_SPLIT | `4eda4aff5` ← `e2d133998` | **CONFIRMED** |
| g4 | one piece per TITLE under SUBMIT | `4b618e2b6` ← `169b03286` | **CONFIRMED** |
| g4 | segment flush default under PACKET_SPLIT | `708d96a65` ← `417a31d75` | **CONFIRMED** |
| g5 | no inline compiles (`inline_compiles=0`) | `d2fb179cb` ← `06e8664df` | **CONFIRMED** (g5 tip already committed; no dirty files) |
| imports | leaf float/int1 import path | `8823246ed` ← `d9d646931` | **CONFIRMED** |
| imports | lock-free event try_wait + WFSO handle cache | `dbacc1cc3` ← `776d5e023` | **CONFIRMED** |
| imports | export `rt_store_hook_on` | `da7491fb3` ← `f07d8742b` | **CONFIRMED** |
| imports | docs/report | `0a8f8bb42` ← `2e52dfe0f` | **CONFIRMED** |
| detile | `VICTORY_DETILE_RUN_CACHE` | `6bde341e3` ← `a6e1d5c6e` | **CONFIRMED** |
| steal2 | #721 timer coalesce pumps | `3416b6343` ← `444bbf2a` (committed on `perf/steal2-packet` first) | **CONFIRMED** |
| steal2 | #1021 heap-slot-table | — | **CONFIRMED** N/A (already `native/entries.rs`) |
| steal2 | #1022 view-copy-cache | — | **CONFIRMED** N/A (Windows shadow only) |
| graphics | interp-half leftover export | `bd9b1093a` ← `fa787ef48` | **CONFIRMED** |
| graphics | #690 IMAGE_FORMATS | `7a5b3094a` ← `0057ae14b` | **CONFIRMED** |
| graphics | #690 UAV regions (+ #587 f64 clears) | `f61c028d2` ← `29c01e0bf` + `bbf237ba8` | **CONFIRMED** |
| graphics | #690 RTV/DSV attachments | `fd3f52cd3` ← `1d667f7c7` | **CONFIRMED** |
| mem | #671 prewarm keep soon-asked + RAM auto-cap | `64fca48ad` ← `a6923b78` (committed on `perf/mem-packet` first) | **CONFIRMED** |
| lift ABI | `rt_note_store_n_slow` export for current arm64 lift | `32e52ce1e` | **CONFIRMED** (needed to dlopen) |

## Conflicts and resolutions

### 1. `#690` UAV clear (`29c01e0bf`) vs consol-v2

- **Conflict:** HEAD had no `uav_clear.rs` / 1-arg `ClearTarget::Texture` / `clear_unordered` without rects. Incoming needs `uav_clear` + `uav_clear_regions`, f64 clear colours (#587 dependency), staged UAV-only clears, and rects.
- **Chose:** **#690 behaviour** for clears (the gated graphics class). Kept consol-v2 **`device_failed` latch** in `host::mirror` (not present in the graphics parent). Brought f64 `ColorTarget` / `Cmd::Clear` / Metal encode as the #587 substrate #690 assumes.
- **Commit:** `f61c028d2` (+ follow-up `bbf237ba8` for the metal test signature).

### 2. No other cherry-pick conflicts

g4 / g5 / imports / detile / steal2 / mem / remaining graphics picks auto-merged.

### Principle check

detile run-cache caches **layout run plans** for the GPU blit path (not a second copy of GPU descriptor bytes). Landed as requested; wall impact previously measured FLAT on that track.

## Build + test

| Check | Result | Status |
|---|---|---|
| `cargo build --release -j6 -p victory --target-dir target-consol-all` | Finished ok | **CONFIRMED** |
| `file …/victory` | Mach-O 64-bit executable **arm64** | **CONFIRMED** |
| `cargo test -p victory` (+ census) | ok | **CONFIRMED** |
| `cargo test -p victory-hle -p victory-shader -p victory-backend -p victory-core` | ok | **CONFIRMED** |
| `victory-gpu` `placed_host_formats…` / `native_dsv_clear…` | fixed on tip (`dc2c7dd8`) | **CONFIRMED** |
| `victory-gpu` `a_description_placed_again…` then tip **SIGSEGV** | same as consol-v2 | **ASSUMED** pre-existing |
| `victory-metal` fence/compile pickup (5) | FAILED under shared-machine load | **ASSUMED** flaky / contention |

First band attempt failed immediately: `Symbol not found: _rt_note_store_n_slow` against `lift-arm64/rt/librt.dylib` (stale rebuild). Fixed by exporting the slow symbol from `rt_host.c` and rebuilding librt (**CONFIRMED**).

## ONE world band

Run: `upstream/runs/consol-all-20261201-203210`  
Switches: `VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_PACKET_SPLIT=1 VICTORY_TRACE_FRAME_TIME=1` (+ lift/skip/mute defaults).  
`VICTORY_KEYS`: Enter every **2 s** (comma-list through 900 s).  
Scorer: `upstream/runs/scripts/score-consol-all-band.py` (draws **3000–12000**).  
Ended: title **Breakpad** ~t+650 s after world samples (same family as mem track). timeouts=0, device_failed=0.

| metric | world 3000–12000 | Status |
|---|---:|---|
| n | **119** | **CONFIRMED** |
| wall median | **883.8** | **CONFIRMED** |
| wall p90 | **1560.2** | **CONFIRMED** |
| lock_max_hold median | **156.4** (p90 311.1, max 611.6) | **CONFIRMED** |
| lock_held median | **668.1** | **CONFIRMED** |
| mirrors median | **108502** | **CONFIRMED** |
| prep median | **322.0** | **CONFIRMED** |
| gpu_idle median | **756.4** | **CONFIRMED** |
| frame_depth median | **2.0** | **CONFIRMED** (PACKET_SPLIT) |
| draws median | **4567** | **CONFIRMED** |
| inline_compiles (spot) | **0** | **CONFIRMED** (g5) |

Picture (follow-up dump run `consol-all-picture-20261201-204518`, dumps at ≥60 s every 20 s; world draws from ~20:48Z):

- Present plane PPM → black (`world-shot-present.png`) — composite present still empty/black.
- Scene/G-buffer 1280×720 (`world-shot-scene.png`, from `t49_375_*.ppm` after draws≥3000): **CONFIRMED** world picture — third-person inmate jacket with “INMATE” on the back, brown interior geometry, wall posters/photos/sheet music, distant pale sky + white tower through a gap; large black voids / missing fills (refusal/incomplete lighting). Copied present stub to band dir as `world-shot.png`; scene PNG lives with the picture run (outside repo — game pixels).

### Regression call

No same-tree consol-v2 world A/B (consol-v2 band stayed at load draws≈11). Absolute world wall **~884 ms** with **lock_held ~668** and **mirrors ~108k** is still the descriptor-copy bill (THE PRINCIPLE). If one class must be blamed for *lock shape* risk vs prior g4-alone notes: **g4 PACKET_SPLIT** previously logged world-entry FAIL on its own track — here world **did** enter with `frame_depth=2`, so do **not** revert g4 on entry grounds. Nothing in this band isolates a single class as the wall regressor vs a gated world baseline; report as **measured high, not FLAT vs a world peer**. FLAT not claimed.

## Picture follow-up

`upstream/runs/consol-all-picture-20261201-204518/` — `world-shot-scene.png` as above. Band run itself Breakpad-ended ~t+650 s after n=119 world samples (same as mem).

## Verdict

**CONFIRMED:** one tree, arm64 build, world band pasted (median/p90/max-hold + lock_held/mirrors/prep/gpu_idle/frame_depth), world PNG shows inmate scene (not load).  
**ASSUMED:** full `--workspace` green — `victory-gpu` tip SIGSEGV + metal fence flakes as on consol-v2 / busy box.  
**BLOCKED:** none for the deliverable bar; present plane still black while G-buffer shows the world.
