# Console frame model vs Mac — architecture for ~30 ms

Date: 2026-11-28  
Branch: `arch/frame-replay` (from `perf/arm-gpu-attr`)  
Offline design + first step only (no game run).

## Measured target (given; not re-derived)

Native arm64 world frame ≈ **483 ms** =

| Side | ms | Split |
|---|---:|---|
| CPU | **~370** | follow **164** · texture sync **111** · prep **51** · backend **27** |
| GPU | **~105** | dispatch-floor passes (constants healthy → real work) |

A Series console runs the same frame in **~33 ms**. Micro-optimising the host translation path cannot close a ~15× gap; the host must stop doing work the console never does.

Sources for the split: `reports/execute-group.md` (follow 164 / group 3.5), `reports/change-proportional.md` / `reports/arm-change-signal.md` (texture + remirror scale), `reports/arm-gpu-attr.md` (GPU pass attribution port), `reports/fat-cb.md` / `reports/fewer-compute-commands.md` (GPU floor × cmds).

---

## 1. The console's model (from our own sources)

State this precisely: **the title's CPU writes command buffers, descriptor records and tiled textures straight into GPU-visible memory, and the GPU reads them directly. The console CPU does no per-frame translation of the frame.**

| Claim | Citation |
|---|---|
| Title VA = GPU address for resources; CPU and GPU share one memory | `docs/metal-backend.md` §Why / §2 ("Apple Silicon and the console both have one memory the CPU and GPU share"; "a resource's GPU address is its CPU address") |
| Zero-copy on Mac is the local form of that for **buffers**: `newBufferWithBytesNoCopy` over title pages; GPU reads/writes the same pages | `docs/metal-backend.md` §2; prototype checks CPU write → next dispatch, GPU write → host pointer |
| Descriptor heaps are title memory the GPU indexes; Mac mirrors them into an `MTLBuffer` of converter entries the GPU then reads | `docs/metal-backend.md` §Descriptor heaps (24-byte `IRDescriptorTableEntry`; root table = GPU address of first entry in the top-level argument buffer at slot 2) |
| Ring heaps: ~94k fresh ring-heap entries per world frame the host was mirroring at ~1.1 µs each | `docs/host-lock-third-pass.md` opening |
| Title rewrites ~40k descriptor records / frame with plain stores (#43); no device call reports them | `reports/change-proportional.md`; `docs/native-host.md` `VICTORY_TRACE_DESCRIPTORS` |
| `ExecuteIndirect` records live in title memory; Metal reads them on the GPU (no CPU copy of counts) | `docs/native-host.md` "ExecuteIndirect on the native host" |
| Tiled textures: console GPU samples tiled layout in place; Mac must detile into `MTLTexture` (tiling ≠ Apple's) | `docs/metal-backend.md` §2 "What it removes" (texture detile still needed); `docs/native-host.md` texture-sync sections |
| Residency: what a heap names must be named to Metal (`MTLResidencySet` / `useResource`); console residency is implicit in the shared map | `docs/metal-backend.md` §Residency |
| Console type / memory budgets only | `crates/victory-gpu/src/console.rs` (Series X/S title memory and CU counts — not the frame model itself) |

**What the Mac host pays that the console does not:** descriptor decoding → Metal heap entries; texture detile/hash/upload; pool-page follow walks; pass grouping / Metal re-encode of every draw and dispatch; residency-set maintenance. That is the entire ~370 ms CPU bill plus the encode part of `backend`.

---

## 2. Mac equivalent of "the GPU reads what the CPU wrote"

| Console | Closest Mac primitive | Already in tree | Gap |
|---|---|---|---|
| GPU reads title command buffer | Metal **indirect command buffer (ICB)** + parent encoder binds | Gate path for EI counts; ICB coalesce on `perf/indirect-commands` (`VICTORY_INDIRECT_COMMANDS`, default off) — **not** on this tip | Direct runs still one Metal dispatch each; ICB rejected once as "larger than a gate per record" (`docs/native-host.md` EI section) — **re-evaluated** below |
| GPU reads title descriptor heap | Converter **argument buffers**: heap buffers at slots 0/1, top-level AB at slot 2 | Done for bound tables (`gfx.rs` / `msc.rs`) | Host still **remirrors** title RDNA records → IR entries every submission |
| GPU samples tiled texture in place | No Mac tiled layout match | CPU/compute detile + upload | Cannot be "GPU reads title bytes as texels" without a detile kernel over the pool buffer |
| GPU reads EI / draw args in place | `dispatchThreadgroupsWithIndirectBuffer` / draw indirect over title (or gated) buffers | Done | — |

### ICB rejection re-evaluated (with measured numbers)

Old reason: per-slot argument binds in an ICB cost more than a gate per record.  
New numbers (`reports/fewer-compute-commands.md`): ~3 798 compute cmds/frame × ~30 µs floor ≈ **114 ms**. Coalescing same-pipeline runs → ~3 200 cmds saved × 30 µs ≈ **~96 ms** GPU. With `inheritPipelineState` / `inheritBuffers` (or per-command root staging when roots differ — `reports/fat-cb.md`), ICB encode is paid once per run. Offline `--icb-cost` shows L→1 executes and speedups; **warm world confirm still open**. Roots that differ per dispatch blocked coalesce on run 349 until `inheritBuffers=false` + per-command binds (fat-cb fix, other branch).

### Argument buffers today

`crates/victory-metal/src/gfx.rs` already builds the converter top-level argument buffer and binds heaps. Missing for console parity: **persistent** heap mirrors updated only where the title wrote (ring tail / dirty pages), and optional **ICB** so the GPU also reads the command stream.

---

## 3. Ranked architecture (toward ~30 ms)

Layers ranked by predicted cut of the measured 370 + 105. Each has correctness surface and a falsifiable first step.

### L1 — Change-only page follow (`VICTORY_FOLLOW_CHANGED`) — **first step on this branch**

| | |
|---|---|
| Removes | **~60–120 ms** of the **164 ms** `follow` (when dirty pages ≪ followed views); matching drop in `execute` |
| GPU | 0 |
| Correctness | Still remirror any view whose alias signature changed; `DirtyRanges::Full` on overflow; pool remap/unmap/release note dirty; `pool_created` alone is empty dirty (skip). Dep stamps / never-mirrored unchanged |
| First step | Flag default **on**, `=0` full walk; counters `follow_check` / `follow_skip`; test `follow_changed_only_resigns_views_over_dirty_ranges` |
| Confirm run | A/B default vs `VICTORY_FOLLOW_CHANGED=0`, same window, `VICTORY_TRACE_FRAME_TIME=1` — expect `follow_skip` ≫ `follow_check` on warm frames |

### L2 — Change-proportional texture sync (`VICTORY_CHANGE_PROPORTIONAL`, arm64)

| | |
|---|---|
| Removes | Most of **111 ms** texture sync when dirty pages ≪ bound staging (offline ceiling ~90% if 1/10 pages dirty — `reports/change-proportional.md`) |
| GPU | 0 |
| Correctness | Issue #1 under Rosetta (masked-store straddle); arm64 store-hook / watch; fail toward full read on overflow |
| Status | Code already on this tip; confirm still needed in-game |

### L3 — Persistent / dirty descriptor remirror (same flag + ring-aware skip)

| | |
|---|---|
| Removes | Remirror share of **prep ~51 ms** (offline: checks 532k → ~40k dirty-page records, ~7.5% — `reports/change-proportional.md`) |
| GPU | 0 |
| Correctness | Still mirror dirty pages, never-mirrored, pool/resource dep invalidation; host device writes should not inflate dirty forever |
| Status | Dirty-page remirror shipped behind `VICTORY_CHANGE_PROPORTIONAL`; true "ring tail only" (no scan) is a later refinement |

### L4 — ICB coalesce (`VICTORY_INDIRECT_COMMANDS`)

| | |
|---|---|
| Removes | CPU encode slightly; **GPU ~60–96 ms** of the ~105 ms floor-bound bill if world matches run-348 cmd shapes |
| Correctness | Same pipeline + tpg; roots equal **or** per-command root binds; gated EI keeps gate + clamps |
| Confirm | A/B with `VICTORY_TRACE_GPU_PASSES=1` — bulk `hash×N` collapses toward pipe count; mean ms down ~1.5–2× on those buckets |

### L5 — Frame encode replay

| | |
|---|---|
| Removes | **backend ~27 ms** plus structure rebuild when the prepared list matches; fraction of remirror/prep if bindings stable |
| What may change every frame | Root constants / CBV ring offsets; RT/DS identities; heap table bases; EI records written on GPU; a few PSO binds |
| Realistic change fraction | **ASSUMED 5–15%** of commands differ in a warm world (PASS_FINGER already reuses group bounds on identical cut/`same()` sequences on `perf/execute-group`; not measured here). Not &lt;1% (CBV rings move); not ~50% (pass structure repeats) |
| Correctness | Fingerprint must include PSO, RT set, heap ptrs, root bytes (or patchable slots); CBV ring content can stay in title memory the GPU already reads if AB holds GPU VAs |
| First step (later) | `VICTORY_FRAME_FINGER` count identical vs changed prepared cmds across presents — no encode skip until the fraction is measured |

### L6 — Wave64 without `WaveSize(64)` (`docs/metal-backend.md:758`)

| | |
|---|---|
| Removes | At most **~2× issue width** on wave64 groups; **~0%** on current top hashes (already `exchanges=false` — `reports/wave64-cost.md`) |
| Verdict | Does **not** carry the bulk 30 µs floor; cannot alone put GPU at 30 ms |

---

## 4. What 30 ms requires (arithmetic)

Target wall ≈ **30–33 ms** (30 fps).

```
Need:  CPU_host ≈ 0–few ms   AND   GPU ≈ ≤30 ms
Have:  CPU ≈ 370               GPU ≈ 105
```

| If we land… | CPU left | GPU left |
|---|---:|---:|
| L1 follow | 370−~100 ≈ **270** | 105 |
| + L2 texture | 270−~100 ≈ **170** | 105 |
| + L3 remirror | 170−~30 ≈ **140** | 105 |
| + L5 replay (backend) | 140−~27 ≈ **113** | 105 |
| + L4 ICB (~96) | 113 | 105−~96 ≈ **~9** floor residue |
| Fat-CB / CBV-spin stalls | — | **open** (`reports/gpu-stalls.md`: multi-ms pipes can be CBV-driven spins, not floor) |

**Does this design reach 30 ms?**

- **GPU side:** ICB can bring the *dispatch-floor* portion under ~30 ms **if** fat multi-ms / stall passes are a small share of the arm **105 ms** (Rosetta fat CB alone was ~59 ms — if that remains on arm, ICB does not fix it; CBV content / refused writers must). Wave64-without-WaveSize64 does not close the floor.
- **CPU side:** L1–L5 remove the named 370 ms *terms* only if dirty oracles stay sparse and frame structure repeats. Residual host work (lock, residency reconcile, first-time PSO, EI expand) must fall to single-digit ms — that is "GPU reads what CPU wrote" for descriptors + commands, not another micro-opt pass.
- **Honest ceiling on this design alone:** **~30 ms is reachable only if** (CPU translation → ~0 via L1–L5) **and** (GPU floor collapsed via L4) **and** (stall/fat passes ≤ ~30 ms after correct CBV/groups). Missing any one leaves &gt;30 ms wall.

---

## 5. Single first change (implemented here)

**`VICTORY_FOLLOW_CHANGED` (default on; `=0` = full walk).**

- `PoolTable` coalesces dirty title ranges on map/unmap/release; `follow_title_pages` signature-checks only overlapping views; empty dirty after `pool_created` alone skips all views; `refresh_spans` peeks the same set.
- Prediction (from `reports/execute-group.md`): **60–120 ms** off warm-world `follow` / `execute` when `follow_skip` ≫ `follow_check`.
- Reject if `follow_skip` ≈ 0 on warm frames (dirty floods to `Full`, or every mapping touches every view).

No game run in this work. Offline: unit tests below + package tests green.
