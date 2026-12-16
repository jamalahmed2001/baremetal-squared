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

## Current State (`v120.0` on Apple M3 Max, 30-core GPU, 36 GB Unified RAM, macOS 26.5)

This fork extends [BareMetalVI](https://github.com/BareMetalVI/BareMetalVI) with a focused Apple9 (M3 Max) CPU and GPU performance stack targeting smooth 1080p full hardware ray-traced global illumination with temporal upscaling, 2x MetalFX frame interpolation, and hitch-free frame pacing:

| Metric | Measured State (`1920x1080` @ `0.50` TAAU / `MTLFXTemporalScaler`, Full VRT1 HW RTGI) |
| --- | --- |
| **1080p lighter scenes (`p10`)** | **26.7-28.3 FPS raw native** (`35.4 ms` wall, `23.9-31.1 ms` GPU, `24.3-33.6 ms` CPU) / **53.5-56.5 FPS displayed** with 2x MetalFX interpolation |
| **1080p heavy world scenes (`p50` / `p95` / `max`)** | **54.6-60.0 ms median**, **`p95 = 71.9 ms`**, **`p99 = 83.0 ms`**, **`max = 88.9 ms`** (**0 frames >100 ms**, **0 frames >150 ms** across 300 steady-state world frames) |
| **Command buffers & render passes** | `30` CBs/frame (`p95 = 32`, down from `p95 = 61`), `106` render passes (`p95 = 109`, down from `p95 = 202`), `hold_fence = 0.1 ms` (down from `8.2 ms`) |
| **Descriptor mirroring & cache** | `1,363-1,724` remirrors/frame (down `-77%` from `5,948`), **0 `MirrorCache` evictions** (`CACHE_LIMIT = 32768`), **0 cold shader translations** on warmed cache |
| **Runtime stability** | **0 mid-run GPU errors (`cb_failed = 0`)**, 0 parallel-prep mismatches across ~590k verified commands, clean multi-scene 1080p visual verification |
| **Visual parity** | Full VRT1 hardware RTGI + shadows + reflections (`estimate-warm` with `AMBIENT_KEEP=1`, `AMBIENT_KEEP_CAP=3.0`, `AMBIENT_LEVEL=0.88`, `AMBIENT_FLOOR=0.38`, `DYNAMIC_CAP=128`), 4-corner conservative raster (`CONSERVATIVE_MAX_DIM=96`), synchronous `F16_PACKED=1` fallback for mesh/compute/render pipelines |

---

## Key Engineering Additions (`v80` -> `v120.0`)

### GPU & Direct Metal (`crates/baremetal-metal`, `crates/baremetal-backend`)
- **Batched VRT1 BVH sanitize + BLAS + TLAS encoding & AS size caching (`v111.0`, `v114.0`, `v116.0`):** Consolidates per-frame BVH sanitize, BLAS build/refit, and TLAS build into 3 Metal encoders, caches dynamic BLAS acceleration structure sizes, and resolves chained `BLAS_ALIAS` roots with stale cleanup.
- **Render-pass coalescing, clear folding, and same-attachment merging (`v84.1`, `v108.0`, `v111.0`, `v114.0`, `v115.0`, `v119.0`):** Folds consecutive color/depth/stencil clears into `MTLLoadAction::Clear`, coalesces standalone same-size clear-only render passes, elides skippable no-op render passes, merges adjacent indirect and same-attachment (`same_attachment` / `BAREMETAL_MERGE_SAME_TARGETS=1`) render passes, and drops `passes_render` p95 from `202` to `109`.
- **Compute hazard & deferred wave-narrow barrier narrowing (`v104.0`, `v107.0`, `v111.0`, `v113.0`, `v119.0`):** Deferred `owed_tex_write` and `wave_narrow_scope_deferred` buffer-only barrier deferral, `Title`/`TitleBuffers` narrowing, per-buffer `memoryBarrierWithResources`, batched `useResources:count:usage:` for both compute and render encoders, and render RT residency-set `hw_rt_vrt1_bind_headers_only` fast path.
- **Submit+Signal CB coalescing & optional async compute / queue-fence modes (`v119.0`, `v120.0`):** Coalesces `Job::Submit` with trailing same-queue `Job::Signal` onto a single Metal command buffer (`cbs` p95 `61 -> 32`, `hold_fence` `8.2 -> 0.1 ms`), plus opt-in `BAREMETAL_SIDE_QUEUE` (second Metal queue for compute overlap) and `BAREMETAL_QUEUE_FENCE_ORDER` / `BAREMETAL_CB_CARRY`.
- **Flat-slab recycled `OwnedPassBundle` & zero-alloc root scratch (`v107.0`, `v118.0`):** Eliminates per-pass heap allocations in `async_encode.rs` and uses `[u8; 256]` stack patching for `StaticSamplers::with_args` and HW-RT root scratch.
- **Capped RTGI indirect bounce & air-scattering (`v108.0`):** Wires `BAREMETAL_AMBIENT_KEEP=1` + `BAREMETAL_AMBIENT_KEEP_CAP` into `estimate` / `estimate-warm` ambient modes with `bound_air` glare control.
- **Opt-in Native Metal 4 Backend (`v100.0`, `v107.0`, `BAREMETAL_METAL4=1`, default off):** Objective-C shim (`mtl4_shim.m`) + `mtl4.rs` targeting macOS 26+ SDK.

### CPU, Shaders & Descriptor Pipeline (`crates/baremetal-gpu`, `crates/baremetal-shader`, `apps/baremetal`, `tools/macos`)
- **Zero-eviction `MirrorCache` & fast 12-byte hashing (`v114.0`, `v120.0`):** Raises `CACHE_LIMIT` from `8192` to `32768` with hot-preserving `touch_gen` partial eviction (`cache_evictions = 0`) and inline `u64 + u32` 12-byte key hashing.
- **Spans-safe descriptor batching, 8-way MRU & `root_view_mru` (`v108.0`, `v112.0`, `v113.0`, `v118.0`, `v119.0`, `v120.0`):** Clean-table self-invalidation fix on fresh spans, `mru_inv`-guarded `is_clean` fallback in `try_fast_skip_sync_tables`, 8-slot `[Option<Table>; 8]` clean-table MRU, 4-entry `spans_replaced`-validated `root_view_mru` ring + `root_args` capacity reuse, `Pages::holds` unchanged page-table reuse (`#889`), and hoisted remirror gap-span reuse.
- **6-way parallel `sync_named` & compact `bake_cmds` scan (`v112.0`, `v114.0`, `v118.0`, `v120.0`):** 6-way parallel `sync_named_list_scan`, compact `bake_cmds` draw+dispatch index scanning with `FastSlice` chunking, `sync_named_ensure` `rv_epoch` scratch reuse, and `changed_since` held-segment caching.
- **Synchronous `F16_PACKED=1` mesh/compute/render fallback (`v112.0`, `v113.0`, `v115.0`):** Adds `with_f16_packed_disabled`, `BAREMETAL_BITCODE_OPT_PS`, cached `native_no_f16_packed` variants, and a 200 ms synchronous fallback so complex mesh/compute/render shaders compile cleanly without visual holes.
- **Verified 6-way parallel command prep & M3 native AOT lift (`v102.0`-`v106.0`, `v111.0`, `v116.0`):** Supports direct and indirect/count draws & dispatches (`BAREMETAL_PARALLEL_PREP=1|verify`), VB/IB `span_mru`, direct-index `revalidate_memory_cache`, plain-read `read_title` value waits, 250 us rate-limited `fence_poll`, and `BAREMETAL_LIFT_MCPU=native`.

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
