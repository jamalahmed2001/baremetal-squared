# Offline replay usable (world-522 arbiter)

Date: 2026-11-30  
Branch: `fix/replay-usable` from `perf/wall` @ `5af3a6ca`  
Device: Apple Silicon (arm64 `victory-metal`)

## Problem

`victory-metal --replay captures/world-522` timed out at 900 s. Log flooded with millions of identical

`victory-msc-worker: IRError code 4: Resource SRV in space 1 register 255 / space 2 register 1 … not referenced by the root signature`

Soft IRErrors were not remembered (only MSC SIGSEGV was). Each failing DXIL re-spawned a worker per command.

## What landed

| Change | Class |
|---|---|
| Soft IRError remembered by DXIL (`disk::remember_msc_refusal` / in-process map); worker writes `{out}.err`, parent reports **once per hash** | metal |
| Offline replay: failed PSO hashes skipped on later dispatches; `disk::use_dir` for offline MSC cache | replay |
| `layout_of` matches host `list.rs::layout`: `ROOT_CBV_SPACE`, `MEMORY_SPACE` page table + view-addresses, static samplers | replay |

## Prove (world-522)

| run | note | wall (real) | host_ms | gpu_ms | skipped_shader | MSC refused lines | present |
|---|---|---:|---:|---:|---:|---:|---|
| 522a | refuse cache only (broken layout) | ~91 s | 3115.7 | 97.8 | 209051 | 203 (119× t255 / 84× t1 space2) | 320/320 ok |
| 522b | + spaces/MEMORY | ~105 s | 1710.6 | 104.0 | 46052 | 98 (SMP s0) | 320/320 ok |
| **522c** | **+ static samplers (deliverable)** | **104.8 s** | **1488.5** | **110.7** | **0** | **0** | **320/320 ok** |
| 522d | same binary, MSC disk warm | 88.2 s | 3809.0 | 108.3 | 0 | 0 | 320/320 ok |

```
run replay:
  capture: frames=320 dispatches=1019304 wall_ms=522.8 host_ms=223.1 gpu_ms=150.3 dump_fraction=0.555
  replay:  mode=gpu dispatches=492672 draws_seen=1305334 passes_seen=96087 submits=4671
           skipped_heap=486542 skipped_indirect=40090 skipped_shader=0 skipped_non_compute=1594228
           reused_blobs=2859 wall_ms=94667.326 host_ms=1488.485 gpu_ms=110.708
  present: checked=320 ok=320 (captured BGRA hash reload)
```

Present integrity (capture BGRA reload): first `3600` hash `9b4a1530f967c1ae3d77ccbf2f8b1f3b944c7d144359ea8c263d652fa2c13c23`, last `3919` hash `8ac997c6acd87e2d43944dfbc45e7c91d46f04d3e8d64d6d7a4f7735d2d12d46` — all 320 checked ok.

No 900 s timeout. Log has O(1) refusal lines per distinct DXIL (zero after layout fix).

## Named root-signature mismatch

**CONFIRMED:** not “translator emitting an SRV the title’s root signature lacks,” and not a mis-read of the title RTS0. The offline replay’s `layout_of` built a **host synthetic** `RootLayout` that did not match what the translator put in the DXIL:

| DXIL declares (translator) | Broken `layout_of` | Host `list.rs::layout` |
|---|---|---|
| `t255` in `ROOT_CBV_SPACE` (1) = `VIEW_STRIDES` | root SRVs in **space 0** | `ROOT_CBV_SPACE` |
| `t1` in `MEMORY_SPACE` (2) = view-addresses | **omitted** | `MEMORY_SPACE` register 1 |
| immediate samplers `s0`… | **empty** `static_samplers` | encoded `[u32; 10]` list |

Example DXIL short-hashes from the first refusal log (before layout fix):

- `c7cb747277c90975` — `IRError code 4: Resource SRV in space 1 register 255 …`
- `9a8612d2a2990c8e` — `IRError code 4: Resource SRV in space 2 register 1 …`

After spaces/`MEMORY_SPACE` only, the same class of shaders moved to `Resource SMP in space 0 register 0` until static samplers were added. With host-shaped layout: **0** MSC refusals, **0** skipped_shader.

## Status

- **CONFIRMED:** Soft IRError remember-by-DXIL stops worker spam; world-522 finishes (~105 s wall) with host/gpu numbers and present 320/320; root cause was offline `layout_of` ≠ host layout (spaces + MEMORY + samplers).
- **ASSUMED:** Present check remains capture BGRA reload (not a re-render hash); remirror bisect can use this arbiter for host/gpu/wall once layout stays host-shaped.
- **BLOCKED:** none for the finish bar.
