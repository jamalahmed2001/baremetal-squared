# GPU pass: froxel / clustered volume (`983e9558` + `c6f6` + `9708`)

Date: 2026-11-29  
Branch: `perf/gpu-froxel` @ `0d91a216` (fresh worktree from `vibe/console-budget-footprint-639`)  
Device: Apple M3 Max (arm64)  
Baselines quoted (not re-measured): run **441** gpu **151.7**; merged **600** gpu **95.5**; run **910** gpu **106.1**

## 1. Hot instruction + expansion (profile before any change)

Native ISA (`VICTORY_CONTAINER` + `disasm`) and MSC AIR (`guess` → `metal-shaderconverter -c` → `llvm-dis`):

| hash | role | native insts | AIR body ops | metallib B | shape / prior `--cost` |
|---|---|---:|---:|---:|---|
| `983e955837be6c7b` | title froxel UAV (majority of cmds) | **17** | **92** | 4768 | `5×5×33` real=noop=**0.004** ms |
| `9708d4b79d6c030e` | sibling f16 tonemap-ish | 49 | **1541** | 10688 | same ≈noop class |
| `c6f6953bcc9ee1e0` | sibling LDS / pk-f16 | 208 | **3408** | 19860 | same ≈noop class |

### `983e` — the pass's volume driver

Full native body: thread index, bounds check, descriptor load, **`buffer_store_format_d16_x` of zero** (`v_lshrrev_b64 …, 0, 0`), `s_endpgm`.  
**No `v_dot4c`. No repeated fat ALU.** Instances per dispatch = **1** (not thousands).

AIR (~92 ops) is mostly descriptor/heap plumbing + one `air.write_texture_buffer_1d` path. AIR/native ≈ 5.4 — not a `v_dot4c`-class expansion.

### `9708` / `c6f6` — fat f16 path (not the ms driver)

`9708` native: `v_exp_f16`×4, `v_rcp_f16`×4, `v_pk_mul_f16`×4, `v_pk_max_f16`×2, `v_pk_add_f16`×2.  
MSC AIR: each half lane goes **half → `air.convert` → f32 op → software f32→f16 pack** (bias `939524096`, ~35 AIR ops/pack). Counts: `convert`≈40, soft-packs≈24, AIR/native ≈ **31**.

That is a real expansion class (f16 kept as f32+soft-pack), but offline body at world shape is still within noise of a no-op (`gpu-cost-remaining.md`).

### What owns the ~27 ms

In-game (quality-dial on 441): froxel pass **26.9** ms — `983e×~331–502` + `c6f6×~200` + `9708×~160` inside a bulk CB.  
`~862 × ~30 µs` dispatch floor ≈ **26 ms**. Offline exclude of the three hashes only moves warm f3700 by **−3.9** ms (replay already batches; understates floor).

## 2. Prediction (before changing anything)

```
N ops × K instances (983e) = 92 × 1 = 92 AIR ops/dispatch
pass ms ≈ cmds × floor, body ≪ floor (measured 0.004 ms @ 5×5×33)
```

- Re-lowering `983e` ALU: **M/N irrelevant** — already a store-zero kernel. Predicted pass cut **0%**.
- Re-lowering `9708`/`c6f6` f16 soft-pack (e.g. M/N≈0.1 on their AIR): body still ≪ floor → predicted pass cut **~0%** of the 27 ms.
- Cutting pass ms needs **fewer Metal dispatches** (ICB / coalesce) — already the `gpu2` class, not a translator op-count play.

## 3. Re-lower

**No translator commit.** An ALU re-lower would not move this pass's ms; claiming one would be dishonest against the op-count arithmetic.  
(The f16 soft-pack expansion on `9708`/`c6f6` is a valid *future* class for fat f16 passes whose body is not floor-bound — out of scope for this pass's bar.)

## 4. Measure

### Offline `--gpu` on `captures/world-522` (quoted warm f3700 from `gpu-after-metalfx`, same tip lineage)

| config | gpu_ms | Δ |
|---|---:|---:|
| no FFX (`B`) | **39.6** | — |
| + exclude froxel three (`C`) | **35.7** | **−3.9** |

Matches “body ≈ noop; offline understates floor.” Fresh A/B on this binary queued on `…/gta6-as-compat/game.lock` (`/tmp/froxel-probe/run-offline.sh`).

### In-game whole-frame

| | gpu | wall | notes |
|---|---:|---:|---|
| **441** (quoted) | **151.7** | 360.8 | pre-MetalFX |
| **600** (quoted) | **95.5** | — | merged |
| **910** (quoted) | **106.1** | 281.4 | MetalFX on |
| this tip (no ALU change) | — | — | predicted **unchanged** vs tip; game ladder queued behind shared lock |

`draws` / `cmds` / `passes`: unchanged by construction (no host/shader change). Pixel: N/A delta (no IR change on froxel outputs).

## 5. Correctness

- Froxel trio vs `dot4-binds-after` fingerprints: **`983e`=`ea2a7773c8fa3ff5`, `9708`=`f5c84b0c988367a9`, `c6f6`=`c52b650c0950a36e` — 0 output changes, 0 regressions.**
- Probe sweep self-A/B (5 containers): **0 regressions**, 0 output changes.
- Present **320/320**: from warm `B`/`C` replays (captured BGRA hash reload). Fresh replay on this binary pending lock.

## 6. Status

- **CONFIRMED:** `983e` is a 17-inst store-zero kernel (92 AIR ops, 1×/dispatch); pass ms = Metal per-dispatch floor × cmd count; offline froxel exclude −3.9 ms; froxel fingerprints bit-stable vs prior tip; no ALU lever on this pass.
- **ASSUMED:** in-game froxel ≈27 ms still floor-dominated on 910-class frames; ICB (gpu2) remains the cut for this pass.
- **BLOCKED:** fresh quarantined `--gpu` A/B + game `gpu`/`wall` on this tip — shared `game.lock` queue (`lockf`; other agents ahead: frame-overlap / guest-cpu). Exact: `pgrep -x victory` cleared intermittently; our offline waiter is queued, never `pkill -x victory`.
