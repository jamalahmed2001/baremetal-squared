<h1 align="center">baremetal²</h1>

<p align="center">
<b>Native ARM64 + Direct Metal compatibility runtime harness for running D3D12.X / GDK console binaries directly on Apple Silicon.</b><br>
No Wine, no CrossOver, no Rosetta, no Game Porting Toolkit. Ahead-of-time x86-64 to ARM64 recompilation, Rust HLE system calls, GFX10-to-DXIL-to-Metal shader translation, and direct Metal 3 / Metal 4 execution.
</p>

<p align="center">
<img alt="Apple Silicon M1+" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B%20(M3%20Max%20tuned)-555555">
<img alt="macOS 15+" src="https://img.shields.io/badge/macOS-15%2B%20(Metal%204%20on%20macOS%2026%2B)-blue">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

> [!IMPORTANT]
> **Clean-room harness only.** This repository contains **zero game files, assets, encryption keys, shaders, saves, or proprietary console/Microsoft SDK headers or libraries**. You must supply your own legally obtained console software stored outside this repository, plus an external install of Apple's Metal Shader Converter (`libmetalirconverter.dylib`).

---

## Current State (`v108.0` on Apple M3 Max, 30-core GPU, 36 GB Unified RAM, macOS 26.5)

This fork extends [BareMetalVI](https://github.com/BareMetalVI/BareMetalVI) with a focused Apple9 (M3 Max) CPU and GPU performance stack targeting smooth 1080p full hardware ray-traced global illumination with temporal upscaling, 2x MetalFX frame interpolation, and console-grade lighting:

| Metric | Measured State (`1920x1080` @ `0.50` TAAU / `MTLFXTemporalScaler`, Full VRT1 HW RTGI) |
| --- | --- |
| **1080p raw native frame time** | ~44-47 ms CPU / ~45-50 ms GPU (`960x540 -> 1920x1080` TAAU, `F16_PACKED + HOST_DAZ`, full VRT1 HW-RT) |
| **1080p with 2x MetalFX Frame Interpolation** | ~32-40 FPS displayed (`BAREMETAL_PRESENT_INTERPOLATION=on`, Apple `MTLFXFrameInterpolator`) |
| **Shader corpus translation** | 40,648 containers + 698 linked mesh/pixel pairs translated, **0 refused** |
| **Parallel prep verification** | **0 mismatches** across ~590,000 verified commands (`BAREMETAL_PARALLEL_PREP=verify`, including indirect/count draws & dispatches) |
| **Runtime stability** | 0 mid-run GPU errors (`cb_failed=0`), 0 refused shaders across multi-thousand-frame 1080p world runs |
| **Visual parity** | Full VRT1 hardware RTGI + shadows + reflections (`estimate-warm` with capped RTGI bounce `BAREMETAL_AMBIENT_KEEP_CAP` and `bound_air`), 4-corner conservative raster (`CONSERVATIVE_MAX_DIM=96`) |

---

## Key Engineering Additions (`v80` -> `v108.0`)

### GPU & Direct Metal (`crates/baremetal-metal`, `crates/baremetal-backend`)
- **Exact `reads_typed_buffers` & `heap_unknown` compute barrier narrowing (`v104.0`, `v107.0`):** Plumbs `Binding.typed_buffers` into `HeapAccess` and narrows `compute_hazards.rs` so `wave_narrow_scope` and per-resource `memoryBarrierWithResources` only flush the Apple AGX texture L1 cache when a prior wave wrote textures or the next wave reads `MTLTextureTypeTextureBuffer` typed views.
- **Flat-slab recycled `OwnedPassBundle` (`v107.0`, `v107.1`):** Eliminates per-pass heap allocations in `async_encode.rs` with recycled flat-slab buffers and `RebuildScratch`.
- **Apple9 TBDR Multi-Clear G-Buffer Folding & Render-Pass Merging (`v84.1`, `v102.0`, `v108.0`):** `BAREMETAL_CLEAR_FOLD=1` folds consecutive `Clear(RT0..RTN, Depth)` sequences directly into the following render pass's `MTLLoadAction::Clear`, paired with `BAREMETAL_MERGE_RENDER_PASSES=1`, `BAREMETAL_PRIVATE_TARGETS=256`, `BAREMETAL_PRIVATE_DEPTH=1`, `BAREMETAL_ELIDE_NOOP_RENDER_PASS=1`, and `BAREMETAL_INLINE_COMPUTE_FILLS=1` (`BAREMETAL_MERGE_BLITS` kept opt-in after verifying GPU timeout safety).
- **Full VRT1 Hardware Ray Tracing (`v91`-`v94`, `v107.2`):** Player-anchored near-field dynamic BLAS cap (`BAREMETAL_HW_RT_DYNAMIC_CAP`), far-refit culling (`BAREMETAL_HW_RT_CULL_FAR_REFITS=1`), per-job parallel BLAS scratch ranges, `Refit | PreferFastIntersection`, compacted static BLASes, `ev.signaledValue() < serial` wait avoidance, and proper BLAS-to-TLAS AS encoder ordering.
- **Capped RTGI indirect bounce & air-scattering (`v108.0`):** Wires `BAREMETAL_AMBIENT_KEEP=1` + `BAREMETAL_AMBIENT_KEEP_CAP` into `estimate` / `estimate-warm` ambient modes so real VRT1 diffuse bounce is preserved without fireflies while `bound_air` prevents volumetric foliage glare.
- **Opt-in Native Metal 4 Backend (`v100.0`, `v100.1`, `v107.0`, `BAREMETAL_METAL4=1`, default off):** Objective-C shim (`mtl4_shim.m`) + `mtl4.rs` targeting macOS 26+ SDK (`MTL4CommandQueue`, 32-slot `MTL4CommandAllocator` ring, 32x512 KiB per-slot TLAB with dedicated residency set, per-slot transient residency set, unified `MTL4ComputeCommandEncoder` for compute+blit, and `MTLSharedEvent` interop with Metal 3).

### CPU & Descriptor Pipeline (`crates/baremetal-gpu`, `apps/baremetal`, `tools/macos`)
- **Zero-alloc descriptor batching, `spans_made`-safe certification & 8-slot MRU (`v96`, `v101.0`, `v105.0`, `v107.0`, `v108.0`):** Per-heap exact `CleanHeap` `sync_tables` fast-skip, fast `quick_run_prefix`, blocked-span `mark_partial`, `spans_made`-only clean-mark retention in `batch_tables_guest`, 8-slot inline `Check` MRU ring, and recycled `refresh_spans` scratch buffers + non-view `pending_mirror` fast-skip in `host.rs`.
- **6-way parallel descriptor & bindless scans with exact-claim dedup (`v92`, `v95`, `v98`, `v101`, `v102.1`, `v107.0`, `v108.0`):** 6-way reused-scratch `classify_spans_guest`, 6-slot `bake_scan_workers`, `SharedTableScanDedup`, local-first exact table-span dedup (`claim_table_span_exact`), and off-lock `SubmitArena` drop on the submit thread.
- **Submission argument caching & mimalloc (`v98.0`):** Per-submission `SubArgCache` (`memory_table`, `write_pairs`, `view_addresses`, `view_strides`) and opt-in per-thread `BAREMETAL_MIMALLOC=1`.
- **Verified 6-way parallel command prep (`v102.0`, `v104.0`, `v105.0`, `v106.0`, `BAREMETAL_PARALLEL_PREP=1|verify`):** Supports direct and indirect/count Draws & Dispatches (~99% coverage), `memory`, `atomic_locks`, `VIEW_STRIDES`, `span_mru` fast-path in `resolve_or_alias`, commit-time host-table GPU address binding (post-`sync_tables`), `fill_deps` stale-remap bailout guard, and a `verify` diff mode (0 mismatches).
- **Apple M3 native ahead-of-time lift (`v102.1`):** Opt-in `BAREMETAL_LIFT_MCPU=native` in `tools/macos/lift-all.sh` (with `-DRT_NEON_HELPERS`) so recompiled guest ARM64 units tune directly for the host Apple Silicon microarchitecture.

---

## Building & Running (Bring Your Own Binary)

### Prerequisites
- Apple Silicon Mac (M3+ with 36 GB+ unified memory recommended for full hardware RTGI)
- macOS 15+ (macOS 26+ SDK for optional Metal 4 support)
- Rust toolchain `1.98.1` (pinned in `rust-toolchain.toml`)
- Apple Metal Shader Converter installed externally (`/usr/local/lib/libmetalirconverter.dylib`)

### Build the harness
```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked -p baremetal
```

### Lift your own console executable to native ARM64
```bash
BAREMETAL_LIFT_MCPU=native \
BAREMETAL_OUTPUT=1920x1080 \
BAREMETAL_RENDER_SCALE=0.5 \
BAREMETAL_UPSCALER=6 \
tools/macos/lift-all.sh /path/to/your/title-dir /path/to/output-lift-dir 8
```

### Run tests & asset-policy check
```bash
cargo test --workspace --locked --no-run
cargo xtask policy
```
GPU and Metal tests run serialized (`-- --test-threads=1`).

---

## Architecture

| Crate / Path | Role |
| --- | --- |
| `crates/baremetal-recomp` | Ahead-of-time x86-64 -> ARM64 recompiler and NEON runtime helpers |
| `crates/baremetal-loader` | PE loader, native ARM64 image binding, SEH/TEB, resolution patches |
| `crates/baremetal-hle` | Win32 / UCRT / DirectStorage / GameInput / WASAPI / XAudio2 HLE |
| `crates/baremetal-gpu` | D3D12.X host, descriptor mirroring, texture baking, HW-RT BVH feed |
| `crates/baremetal-shader` | GFX10-to-DXIL translator & bitcode optimizer (`F16_PACKED`, `HOST_DAZ`, `VRT1`) |
| `crates/baremetal-metal` | Direct Metal 3 & opt-in Metal 4 backend, compute hazards, TBDR folding |
| `apps/baremetal` | CLI runner, window/swapchain, MetalFX frame interpolation, `mimalloc` |

---

## Credits & License

Forked from [BareMetalVI](https://github.com/BareMetalVI/BareMetalVI), with upstream credit to `VIctory-Metal` and the open-source Apple Silicon direct-Metal runtime community. Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
