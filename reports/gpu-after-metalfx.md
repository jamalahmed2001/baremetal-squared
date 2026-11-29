# GPU after MetalFX: ranked consumers and ICB cut

Date: 2026-11-29  
Branch: `perf/gpu-after-metalfx` @ `fec31dbf` (base `0d91a216` + ICB default-on)  
Device: Apple M3 Max (arm64)  
Capture: `captures/world-522` (no re-capture)  
Baselines quoted (not re-measured): run **441** gpu **151.7**; run **910** MetalFX gpu **106.1**

## 1. Ranked consumers (post-MetalFX ~106 ms)

In-game kind shares from pre-MetalFX `VICTORY_TRACE_GPU_PASSES` (run 374 / quality-dial on 441) with the FFX fat CB removed by MetalFX HLE. Offline `--gpu` on `world-522` f3700 (warm) with `--exclude-pipe` confirms the FFX prize and ranks the rest of the **runnable** compute subset. Absolute offline understates the bulk dispatch floor (replay already batches per execute; heap/indirect/draws skipped).

| # | Consumer | ms | hashes / target | what it is |
|---|---|---:|---|---|
| 1 | MetalFX temporal encode | **~15** ASSUMED (910 leftover vs 60.3 FFX prize) | `Pass::Upscale` / `MTLFXTemporalScaler` | Native upscaler; not in the capture |
| 2 | Froxel / clustered volume UAV (bulk) | **~27** in-game (441); offline Δ only **~4** after FFX exclude | `983e9558…`, `c6f6953b…`, `9708d4b7…` | Hundreds of direct small-grid dispatches; body ≈ noop offline → **dispatch floor** |
| 3 | Other fat image/buffer computes | **~19** offline after FFX exclude (f3700) | `39ef1081…`, `a5c970cc…`, `93067381…`, `6655a352…` (120×68), `c26c45cd…` (1013×1) | Title fat pipes beside the FFX CB |
| 4 | Clustered lighting texture UAV | **~14** in-game (441); **~6** offline after FFX exclude | `603fc8be…` | Wave64 tiled lighting; **not** FFX (no DLL nest) |
| 5 | Mesh / render / blit / residual compute | residual of ~106 | many | ~7–11% mesh historically |

Offline warm f3700 (`victory-metal --replay --gpu`):

| config | gpu_ms | Δ vs prior |
|---|---:|---:|
| full (FFX hangers still in capture) | **102.2** | — |
| `--exclude-pipe` FFX set (7 hashes) | **39.6** | **−62.6** ≈ fat-CB prize |
| + froxel three | 35.7 | −3.9 (floor understated offline) |
| + cluster `603fc` | 33.3 | −6.3 |
| + fat-other five | 20.4 | −19.2 |
| residual after broader bulk exclude | 17.3 | — |

**No second FFX-class library** in the warm tops: `xboxbvhbuilder` already suppressed (`VICTORY_BVH_BUILDER` default off); Bink is startup/video, not the world GPU bill. MetalFX encode (~15 ms) is real Apple work — not cut without a quality change.

Honest ceiling: after MetalFX the remaining ~90 ms is mostly the **title’s own compute** (bulk floor + fat volumes + lighting). Reaching **33 ms** needs collapsing the dispatch floor **and** lightening fat title work — not another DLL swap.

## 2. Cut (one class): ICB coalesce default on

Host encoding of consecutive same-pipeline+`tpg` direct computes into one `executeCommandsInBuffer` (already implemented; was opt-in).

| | |
|---|---|
| Commit | `fec31dbf` |
| Switch | `VICTORY_INDIRECT_COMMANDS=0` restores one dispatch per command (default **on**) |
| Class | Metal per-dispatch floor on bulk title compute (froxel / `hash×N`), not shader ALU |
| Pixel | ICB on/off writes match (`icb_direct_*`); **not** a deliberate visual change |
| Prior in-game prove | pre-MetalFX runs **376→362**: gpu **163.6 → 109.9** (−54 ms), `icb_runs≫0` |

Offline ICB on/off after FFX exclude: f3700 **34.6 → 32.7** (−1.9); f3800 **35.3 → 30.2** (−5.1). Expected small: the replay GPU model already batches submits, so it does not price the in-game per-dispatch floor.

Tests: `victory-metal` lib `icb::*` 4 ok; `resources` `icb_direct_*` 2 ok.

## 3. Whole-frame before / after

| | gpu | wall | host | draws | cmds | notes |
|---|---:|---:|---:|---:|---:|---|
| **441** (quoted) | **151.7** | 360.8 | 221.6 | — | — | pre-MetalFX |
| **910** (quoted) | **106.1** | 281.4 | 180.3 | 4447 | 9026 | MetalFX on; ICB off (then-default) |
| **970 / 981** (this tip) | — | — | — | — | — | **BLOCKED** — see below |

Pixel: `VICTORY_FRAME_DUMP=f3000` armed on 970/981; no warm PPM landed (runs died in loading). ICB pixel identity rests on `icb_direct_*` (same writes on/off).

### Game-run attempts

| run | result |
|---|---|
| 970 | MetalFX engaged; died ~frame 64 (~7 s); another agent’s `victory` (wt-guest) then held the machine **without** `game.lock` |
| 980 | harness error: `/usr/bin/timeout` missing on macOS |
| 981 | our bin live; died ~frame 192 (~10 s); wt-ov3 relaunched without the shared lock |

Shared lock used correctly on our side; other agents bypassed it. No `pkill -x victory` from this session.

## 4. Status

- **CONFIRMED:** post-MetalFX ranking (table); offline FFX exclude ≈ −63 ms; no second translated library in GPU tops; ICB default-on commit + tests; offline ICB Δ small as expected.
- **ASSUMED:** MetalFX encode ≈ 15 ms of the 106.1; in-game ICB still cuts ~30–50 ms of remaining bulk floor (historical −54 on heavier baseline) → predicted warm gpu **~55–75** if the prove lands.
- **BLOCKED:** whole-frame gpu/wall/draws on this tip + f3000 PPM — lock contention / early death while other agents run unlocked `victory` (970, 981). Re-run when the machine is exclusive: `arm-fast`-style lockf + PID-only terminator (never `pkill -x victory`).
