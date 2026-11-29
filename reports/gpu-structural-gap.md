# GPU structural gap: ~95 ms Mac vs ~33 ms console (2.9×)

Date: 2026-11-29  
Branch: `perf/gpu-structural-gap` @ tip `0d91a216` + ICB default-on + wave accounting  
Device: Apple M3 Max (arm64), Series S console model (20 CU, wave64)  
Capture: `captures/world-522` frame **3807** (warm; 3374 dispatches)  
Baselines quoted (not re-measured): run **441** gpu **151.7**; run **910** MetalFX gpu **106.1**; merged **600** gpu **95.5**

## Verdict

The 2.9× is **structural**, not per-instruction. The single biggest named factor is
**wave64 → 2 host simdgroups** on the ALU volume:

| Factor | Status | Numbers |
|---|---|---|
| Wave emulation (wave64 → SIMD32) | **CONFIRMED** | Whole-frame host/console waves = **1.62×** (true FSPX flags); **77%** of host_sg from wave64 pipes at **2.00×** |
| Occupancy (VGPR / maxThreads) | **FALSIFIED** as primary | **56%** of host_sg is wave64 with vgpr≤24; fat dispatches hold **82%** of waves in **91** cmds |
| Redundant Mac-only passes | **FALSIFIED** as primary | Blit kind historically **~1%** / ~0.9 ms; frame 3807: 884 fills + 42 copies (title blit stream, not a second lighting pass) |
| MetalFX encode | **ASSUMED** ~15 ms | 910 leftover vs FFX prize; console FSR cheaper |
| Dispatch floor (tiny cmds) | **Addressed by ICB** | **81.7%** of cmds are tiny (&lt;64 host_sg) but only **2.5%** of waves; ICB default-on lands here |

Honest floor on this host: Metal has no `WaveSize(64)`. Title compute that is already
instruction-optimal (froxel store-zero; cluster float/tex M/N≈1.07) still pays the wave
split on fat work. Closing to ~33 ms needs either a wider wave model or less title work
(quality / pass cuts), not another translator op re-lower.

## 1. Whole-frame waves (candidate 1)

FSPX `wave64` parsed for all **586** pipes in frame 3807 (`dumps/first-binds-corpus`).

```
direct cmds=2906  indirect=468
threads=47.1e6
host_simdgroups=1_472_835
console_waves=906_951
ratio = 1.62
host_sg from wave64 pipes = 77.1% (always 2.00×)
host_sg from wave32 pipes = 22.9% (1.00×)
```

Top hashes (prior “falsified for three”):

| hash | role | w64 | vgpr | cmds | host_sg | ratio |
|---|---|:---:|---:|---:|---:|---:|
| `983e9558…` | froxel | ✓ | 8 | 291 | 2 378 | 2.00 |
| `603fc8be…` | cluster | ✓ | 40 | 99 | 5 198 | 2.00 |
| `c6f6953b…` | froxel sib | ✓ | 32 | 113 | 9 664 | 2.00 |

Those three are **tiny** in wave volume. The frame’s waves sit in fat full-screen
dispatches (`8×8×1`, `4×4×4`, `256×1×1`, …) — almost all wave64 at **2.00×**. Re-checking
only the top three hashes hid the frame-level 1.62×.

Unit tests: `victory_metal::wave_gap::*` (`wave_counts` 2× / 1× / mixed ∈ (1.4, 2)).

## 2. Occupancy (candidate 2)

| bucket | share of host_sg |
|---|---:|
| wave64, vgpr≤24 | **56.0%** |
| wave64, vgpr≤48 | 11.9% |
| wave32, vgpr≤80 | 10.4% |
| wave64, vgpr≤80 | 8.7% |
| vgpr&gt;80 (either) | **2.3%** |

Dispatch size: **82.4%** of waves are in **91** fat dispatches (≥4096 host_sg);
**81.7%** of cmds are tiny and only **2.5%** of waves (dispatch-floor class, not
occupancy).

MSC convert spot check (`/tmp/wave64-dxil/out.dxil`): `maxThreads/tg **64**` for a
tpg=64 compute — no Softmax-style occupancy clamp on that kernel.

**Not** the 2.9× driver: most wave volume is low-VGPR wave64.

## 3. More work than the console (candidate 3)

Frame 3807 capture counts: draws 4329, dispatches 3374, blits 926 (884 fill / 42 copy),
clears 36. Manifest averages (~4078 / 3185 / 868 / 835) match the title’s own stream under
the Series S path — not a Mac-only second lighting graph.

Depth twins (`VICTORY_DEPTH_TWINS` default on) add sync blits; GPU-pass attribution puts
blit at **~1%**. No Mac-only pass class found that accounts for tens of ms.

MetalFX replaces FFX hangers (run 910: hanger hashes absent; **−45.6** ms vs 441). That
is less work than lifted FFX, not more — residual encode **~15** ms ASSUMED.

## 4. Pipeline overhead (candidate 4)

| Piece | ms | note |
|---|---:|---|
| MetalFX temporal | ~15 ASSUMED | after removing ~60 ms FFX fat CB |
| ICB coalesce | cuts tiny-cmd floor | run **362** icb_runs p50 **126**, icb_cmds **1328**, gpu p50 **90.2** (pre-MetalFX); tip now defaults ICB **on** |
| Resolve/copy/barrier | small | blit ~1%; TBDR pass fold ≤ few ms (`gpu-pass-overhead`) |

## 5. Gap arithmetic (honest floor)

Quoted after MetalFX+ICB class: gpu **~95** / console **~33** → **2.9×**.

```
title_mac ≈ 95 − 15(MetalFX) = 80
title_console ≈ 33 − ~4(FSR) = 29
title ratio ≈ 2.76×
wave ratio (confirmed) = 1.62×
residual after waves ≈ 2.76 / 1.62 ≈ 1.70×
```

Residual (ASSUMED split): remaining per-dispatch / encoder tax on non-ICB cmds,
cross-half barrier programs on a minority of fat pipes, bandwidth / scheduling vs
RDNA2 — not a single missing translate CSE. Per-pass ALU for froxel/cluster already
optimal (prior reports).

**Not fixable on Metal:** true wave64. `Options::wave32_host` is required; Apple GPUs
are SIMD32.

## 6. Fix landed (one class)

**ICB coalesce default on** (`VICTORY_INDIRECT_COMMANDS=0` restores one-dispatch).

- Class: Metal per-dispatch floor on the **81.7%** tiny cmds (froxel `hash×N`), not ALU.
- Tests: `icb::parse_env_defaults_on_unless_exact_zero` + existing `icb_*`.
- Does **not** remove the 1.62× wave tax on fat ALU volume; explains why ~95 remains ≫ 33.

## 7. Status

- **CONFIRMED:** whole-frame wave ratio **1.62×** (586/586 pipes, FSPX wave64); 77% host_sg at 2.00×; tiny cmds ≢ wave volume; occupancy not primary (vgpr buckets); ICB default-on + `wave_gap` tests.
- **ASSUMED:** MetalFX ≈15 ms; residual ≈1.7× after waves = encode/scheduling/bandwidth, not a new instruction expander.
- **BLOCKED:** fresh quarantined game `gpu`/`wall` / present 320/320 on this tip — `game.lock` held by other agents’ `victory` during the session; offline wave math + prior runs 362/600/910 used instead. No `pkill -x victory`.
