# BareMetalVI CPU Performance Roadmap (110+ ms → ~20 ms/frame)

**Base branch:** `main` (`78a33b95`)  
**Goal:** Cut steady-state CPU frame time on Apple Silicon (arm64) from **~110–220 ms/frame (~5–9 FPS)** down to **~18–20 ms/frame (~50–55 FPS)** via **19 maximally disjoint, parallelizable issues** organized into 3 execution waves.

> **Relationship to `perf/optimization-plan` (`9fad73e4..2ce6daac`):** Several Wave 1 issues already have partial or complete prototypes on `perf/optimization-plan` (noted per issue below) that can be split/cherry-picked into clean PRs against `main`. The core architectural changes that break the ~110 ms → ~20 ms ceiling (sticky parent-texture residency, timer-handoff fix, unlocked submit worker, snapshot-staged `GUEST_DESCRIPTORS=1`, incremental 32 KiB L2 page-table patching, parallel Metal encoding, GPU compute detiling, Recompiler v2) are net-new work.

---

## 1. Empirical Baseline & Where the 100+ ms Actually Goes

Measurements come from the `1dd709b4` steady-state arm64 baseline (`wall=113.15 ms`, `lock_held=99.20 ms`, `hold_sync=50.20 ms`, `sync_named=20.60 ms`) combined with live `BAREMETAL_TRACE_FRAME_TIME=2` telemetry on an **Apple M4 Pro (24 GB, Series S)** running `2ce6daac` across Cold World Frame 1 (`draws=6268`, `dispatches=1839`, `cbs=71`) and Warm World Frame 2 (`draws=5388`, `dispatches=2152`, `cbs=65`):

| CPU Subsystem | Cold World Frame #1 | Warm World Frame #2 | Root Cause on `main` (`78a33b95`) |
|---|---:|---:|---|
| **`set_commit`** (`commits`/`adds`/`removes`) | `178–826 ms` (8–16) | **`60.9 ms`** (9 / 805 / 859) | Child `MTLTexture` views added to `MTLResidencySet` + ring-heap refcount `1→0→1` churn removes and re-adds live textures 9×/frame (`crates/baremetal-metal/src/dense.rs`, `gfx.rs`). |
| **`prep`** (`remirror`, `memory_table`, `typed`) | `35.5–45.4 ms` | **`61.9 ms`** (`remirror=29.9`, `memory_table=19.9`, `typed=3.5`) | `GUEST_DESCRIPTORS="0"` mirrors ~48k buffer views/frame on CPU; `batch_tables` skips all `ExecuteIndirect` commands; streaming triggers 8× full 2-level page-table rebuilds (~2.5 ms each). |
| **`hold_sync`** (`sync_named`, `sync_begin`, `upload`) | `79.7–99.6 ms` | **`42.8 ms`** (`sync_named=18.7`, `sync_begin=15.1`, `aliases=7.8`) | Per-frame bindless list/held scan (`10.5 ms`); `MEMO_KEEP=16` forces 2,013 refreshes/frame; O(N_textures) linear `refresh_pool_aliases()` walk on every pool remap. |
| **`drain_deferred` + `timer_pump` lock steals** | `16.2–19.5 ms` + `8.3 ms` | **`27.8 ms`** (`realize=13.0`) + **`55.6 ms` `timer_pump`** | Every `TitleGuard` drains `DEFERRED` under `TITLE`; inverted `!timer_wake::enabled()` guard (`glue.rs:681`) disables submit handoff so the timer thread steals `TITLE` 516×/frame. |
| **Net Metal encoding + `follow`/`blit`/`build`/`commit`** | `20.2–23.0 ms` (+ `162 ms` cold `GATE`) | **`25.7 ms`** (`18.8` enc + `3.3` follow + `2.5` blit + `0.7` build + `0.4` commit; `enc_gate=0.9 ms`) | Serial single-threaded encoding of 65 CBs under `TITLE`; lazy MSL compile of `GATE` (~160 ms) and `ambient_raise` (~351 ms) on first use. |
| **Cold mesh lock holds (`glue.rs:4779`)** | `943 ms` (`longest=134 ms`) | — | MSC + `newLibraryWithData` are already off-lock, but guessed vertex+pixel mesh GFX10→DXIL translation still runs synchronously under `TITLE` (`pipeline.rs:cold_mesh_stages`). |

**Key Structural Takeaways:**
1. **Pure Metal command encoding is only ~19–23 ms** (and steady-state `enc_gate` is only **0.9–1.2 ms** once `GATE` MSL is precompiled).
2. **Five structural walls** keep the CPU above 100 ms:
   - Global `TITLE` mutex serialization (`submit_now`, `TitleGuard::drain`, `timer refresh:0` lock-stealing).
   - `MTLResidencySet::commit()` thrashing from child texture views and ring-heap `1→0→1` eviction churn.
   - CPU-side per-slot buffer mirroring (~48k/frame) and full multi-MB page-table rebuilds on pool remaps.
   - Submit-time bindless rediscovery and O(N_textures) alias walks.
   - Single-threaded Metal encoding and conservative whole-pool synthetic compute barriers (~290/frame).

---

## 2. Execution Dependency Graph (3 Waves)

Every issue within a wave owns a **completely disjoint file set** so contributors can branch from `main` and work simultaneously with zero merge conflicts.

```text
WAVE 1 (12 issues — 100% DISJOINT FILES, branch from main simultaneously)
 ├── W1-01  Metal: Sticky parent residency, GATE/ambient precompile, ring gates  [dense.rs, gfx.rs, ambient.rs, metal.rs, buffer_batch.rs]
 ├── W1-02  Metal: O((W+N) log W) compute_hazards + VA-interval decoder         [compute_hazards.rs, gfx/guest.rs]
 ├── W1-03  GPU: Timer handoff bug, off-lock guessed mesh, list_local RT/Clear  [glue.rs, pipeline.rs, list_local.rs]
 ├── W1-04  GPU: Indirect batch_tables fix + lock-free buffer view fast path    [descriptor.rs, descriptor_batch.rs, guest_descriptors.rs]
 ├── W1-05  GPU: Incremental 32 KiB L2 page-table patching engine               [addr.rs, memory.rs]
 ├── W1-06  GPU: Bindless bake epoch/dense memo + bucketed pool aliases + watch [textures.rs, bake.rs, names.rs, write_watch.rs, content_hash.rs]
 ├── W1-07  GPU: Zero-syscall pool read_title + held-segment prep-ahead         [title.rs]
 ├── W1-08  Formats: ARM64 NEON 256B micro-tile texture detiling (1B..16B)      [baremetal-formats/src/texture.rs]
 ├── W1-09  Recomp: Enlarged rt_ic for imp_area, no dmb on 128b SIMD, SPILL opt [baremetal-recomp/*, lift-all.sh]
 ├── W1-10  Shader: Split unbounded_textures/buffers + fail-fast sampler check  [baremetal-shader/*]  (isolated for sweep CI)
 ├── W1-11  HLE/Loader/Platform: Cached TID/TEB, lock-free wakes, APU scratch   [baremetal-hle/*, teb.rs, thread.rs]
 └── W1-12  Switches: Bench & graduate 9 already-built main switches to default [switches/list.rs, docs/switches.md]

WAVE 2 (4 issues — DISJOINT FILES, architecture integration)
 ├── W2-01  NativeHost: Wire GUEST_DESCRIPTORS=1, L2 patch, exact RootPair      [host.rs, table_clean.rs, note_written.rs]  ← W1-04, W1-05, W1-10
 ├── W2-02  Submit: Unlock submit_now() from TITLE lock & submit-only drain     [glue.rs, list.rs, entries.rs]              ← W1-03, W1-04
 ├── W2-03  Metal: Sound COMPUTE_EXACT_HAZARDS=1 & narrow buffer barriers       [compute_hazards.rs, gfx.rs (barriers)]     ← W1-02, W1-10, W2-01
 └── W2-04  Metal/GPU: GPU compute detiling kernel from zero-copy pool buffers  [gfx/detile.rs (new), backend, textures.rs] ← W1-06, W1-08

WAVE 3 (3 issues — DISJOINT FILES, break ~40 ms → ~20 ms ceiling)
 ├── W3-01  Arena & Arc: Flat single-pass bump arena + Arc GPU resource handles [host.rs, list_local.rs, backend/lib.rs]    ← W2-01, W2-02
 ├── W3-02  Metal: Coordinator/worker parallel cb.enqueue() + ParallelEncoder   [gfx.rs (submit_passes), metal.rs]          ← W1-01, W2-02, W3-01
 └── W3-03  Overlap: Bounded intra-frame GPU encodeWaitForEvent (5 s safe)      [title.rs, gfx.rs (error handler)]          ← W1-07, W2-02
```

---

## 3. Wave 1 — 12 Disjoint Parallel Issues (Branch Directly from `main`)

### Issue W1-01: Sticky Parent-Texture Residency, Startup MSL Precompile & Gate/Clear Ring Buffers
- **Priority:** P0 — saves **~60 ms/frame steady-state** (`set_commit`) on 24 GB Macs + **~510 ms** cold stalls (`GATE` + `ambient`)
- **Exclusive Files:**
  - `crates/baremetal-metal/src/dense.rs`
  - `crates/baremetal-metal/src/gfx.rs` (`commit_set`, `write_texture`, `write_typed_buffer`, `encode_gates_into`, `encode_color_clear_rects`)
  - `crates/baremetal-metal/src/gfx/ambient.rs`
  - `crates/baremetal-metal/src/gfx/buffer_batch.rs`
  - `crates/baremetal-metal/src/metal.rs`
- **Reusable from `perf/optimization-plan`:** `95676b65` (O(changed) dense residency, NEON buffer batch, fence pooling) and `437d9b46` (2-gen view cache, `write_texture` fast path, encode dedup fixes).
- **Design & Invariants:**
  1. **Parent-texture residency deduplication:** In `write_texture()` (`gfx.rs:2209` on `main`), when `t.tex.parentTexture()` is `Some(parent)`, track `parent` in `Dense.allocations` and retain the child view in `Slot.view` (matching `#500` buffer-backed textures). Verify under Metal GPU Validation Layer that parent residency covers `newTextureViewWithPixelFormat` child views.
  2. **Sticky / lazy-removal residency:** Stop removing still-live textures from `MTLResidencySet` in `Dense::reconcile()` when their descriptor-heap refcount drops `1 → 0`. Keep live textures resident until destruction/eviction (or reclaim unused entries in a low-frequency sweep every ~120 frames when residency bytes exceed 70% of `recommendedMaxWorkingSetSize`). Decouple `RETIRED_OBJECTS > 4096` view flushes from triggering mid-frame `heap.commit_set()`.
  3. **Eager MSL pipeline precompile:** Compile `GATE` (`gate`/`gates`) and `ambient.rs` compute pipelines during `Metal::new()` instead of lazily on the first world frame.
  4. **Eliminate per-pass Metal allocations:** Suballocate `gate_buffer` and >4 KiB `table_buf` (`encode_gates_into`, `gfx.rs:5089` on `main`) from a per-frame ring buffer; cache `encode_color_clear_rects` scratch textures by `(pixel_format, next_pow2(w), next_pow2(h))`; quantize read-only `texbuf_window` widths to fixed multiples so 256-element windows share one `MTLTexture`.
- **Verification:** Unit tests for sticky `Dense::reconcile`, parent-texture dedup, and gate ring allocator; `bench.sh` confirms steady-state `set_commits ≈ 0` and `set_commit < 1 ms`.

---

### Issue W1-02: O((W+N) log W) Compute Hazard Planner & Fast Title-VA Interval Decoding
- **Priority:** P1 — reduces compute hazard planning CPU and prepares Wave 2 exact barrier elision
- **Exclusive Files:**
  - `crates/baremetal-metal/src/gfx/compute_hazards.rs`
  - `crates/baremetal-metal/src/gfx/guest.rs`
- **Design & Invariants:**
  1. Replace `conflicts(&wave, &next)` O(W×N) nested loops (`compute_hazards.rs:61-63`) with **sorted coalesced interval sets + binary search (`partition_point`)** → O((W+N) log W).
  2. Memoize decoded `Access` intervals per `(heap, table_span)` within each compute pass.
  3. Add a fast path in `gfx/guest.rs` to decode `(title_va, title_va + size)` directly from raw 16-byte V# words (2 shifts + 1 multiply; zero page-table lookups, zero volatile Metal heap reads) when `PoolTable::has_va_aliases == false`.
- **Verification:** Differential unit tests comparing O((W+N) log W) against the O(W×N) reference across overlapping, adjacent, and aliased spans.

---

### Issue W1-03: Fix Timer-Handoff Lock-Stealing Bug, Off-Lock Guessed Mesh Translation & `list_local` RT/Clears
- **Priority:** P0 — eliminates **`~55 ms` `timer_pump` lock steals**, **`~134 ms` cold mesh lock holds**, and recording lock waits
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/glue.rs` (timer loop L621–695, `dispatch_mesh_from`, `targets`/`clear_rtv`/`clear_dsv`)
  - `crates/baremetal-gpu/src/pipeline.rs` (`cold_mesh_stages`)
  - `crates/baremetal-gpu/src/native/list_local.rs`
- **Reusable from `perf/optimization-plan`:** `cef5f52b` (decouple submit `DREW` from `TITLE`) and `00311b61`/`b569152b` (`list_local` fast recording & inline vertex slots).
- **Design & Invariants:**
  1. **Fix `glue.rs:681` timer-handoff bug:** Remove the inverted `!super::timer_wake::enabled() &&` guard so `SubmitHandoff::imminent()` suppresses `timer_pump` when the submit worker is active, and remove `!DEFERRED_ANY` from `glue.rs:638` so the timer thread stops waking 500×/s to steal `TITLE`.
  2. **Move guessed vertex+pixel mesh GFX10→DXIL translation off `TITLE`:** Extend `cold_mesh_stages()` (`pipeline.rs`) and `dispatch_mesh_from()` to detect cold `"vertex"`/`"pixel"` stages of guessed mesh pipelines and run `shader.native()`, `native_rect()`, `translate_extra()`, and `translate_targets()` off-lock in the `ColdWork` loop before acquiring `TITLE`.
  3. **Move `OMSetRenderTargets`, `ClearRenderTargetView`, `ClearDepthStencilView` into `list_local`:** Record raw RTV/DSV descriptor records locally on the command list and resolve targets at submission time.
- **Verification:** Unit test proving `SubmitHandoff::imminent()` suppresses `timer_should_pump` when `TIMER_COMPLETION_WAKE=on`; unit test for `list_local` RT/Clear recording; `BAREMETAL_TRACE_TITLE_LOCK=1` confirms `timer refresh:0` and RT/Clear lock waits drop near 0 ms.

---

### Issue W1-04: Indirect `batch_tables` Fix, Lock-Free Buffer View Creation & `GUEST_DESCRIPTORS=verify` Hardening
- **Priority:** P0 — unblocks **-15 to -25 ms `remirror`** + **-10 ms `drain_deferred`**
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/descriptor.rs`
  - `crates/baremetal-gpu/src/native/descriptor_batch.rs`
  - `crates/baremetal-gpu/src/native/guest_descriptors.rs`
- **Reusable from `perf/optimization-plan`:** `00311b61` / `2ce6daac` changes in `descriptor.rs` and `descriptor_batch.rs`.
- **Design & Invariants:**
  1. **Enable `batch_tables` for indirect commands (`descriptor_batch.rs:203, 212` on `main`):** Remove `indirect: None, count: None` guards on `Cmd::Dispatch` and `Cmd::Draw` (their root descriptor tables are static at submit time).
  2. **Bypass `VIEWS` mutex, `fence(SeqCst)`, and `DEFERRED` for single-pool buffer views:** In `descriptor.rs`, when a CBV/SRV/UAV buffer view maps cleanly inside a single pool (lock-free read-only pool range check), write `[GUEST_BUF_TAG, v0, v1, v2, v3, check]` directly into the title's descriptor slot without acquiring `VIEWS` or pushing a `DeferredOp`. Keep `VIEWS`/`DEFERRED` strictly for textures, samplers, and multi-pool/host-owned spans (guaranteeing zero 1-frame-late GPU fallback misses).
  3. **Harden snapshot-staged `guest_descriptors.rs`:** Ensure compact snapshot jobs copy bound dirty slots into an immutable per-submission staging buffer (~3 MB/frame `memcpy`, never reading live ring-heap memory asynchronously on GPU to avoid ring-overwrite races) and fix any mismatches under `BAREMETAL_GUEST_DESCRIPTORS=verify`.
- **Verification:** Unit tests for indirect `batch_tables`, single-pool lock-free view writes, and zero `GuestDifferenceKind` mismatches under `BAREMETAL_GUEST_DESCRIPTORS=verify`.

---

### Issue W1-05: Incremental 32 KiB L2 Page-Table Patching Engine
- **Priority:** P0 — saves **`3.6–19.9 ms/frame`** during streaming
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/addr.rs`
  - `crates/baremetal-gpu/src/native/memory.rs`
- **Reusable from `perf/optimization-plan`:** `00311b61` (NEON page-table splat) and `2ce6daac` (coalesced follow spans).
- **Design & Invariants:**
  1. Expose `PoolTable::changed_l2_blocks(since_gen)` and `PoolTable::has_va_aliases: AtomicBool` in `memory.rs`.
  2. Implement `PageTableCache::patch_from(&PoolTable, since_gen) -> DirtyL2Runs` in `addr.rs`, exploiting the existing 2-level directory (`LEVEL_1` + 32 KiB `BLOCK`s) to patch **only dirty 32 KiB L2 blocks** in place instead of rebuilding and full-slice comparing the entire multi-MB `Vec<u32>` on every `memory.generation()` bump.
- **Verification:** Randomized differential test comparing `patch_from` against full table builds over 1,000 random map/unmap/alias mutations.

---

### Issue W1-06: Bindless Bake Epoch Memo, Spatial Pool-Alias Index & `TEXTURE_WRITE_WATCH=1` Graduation
- **Priority:** P0 — saves **`15–25 ms/frame` in `hold_sync`**
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/textures.rs`
  - `crates/baremetal-gpu/src/native/textures/bake.rs`
  - `crates/baremetal-gpu/src/native/textures/names.rs`
  - `crates/baremetal-gpu/src/native/textures/write_watch.rs`
  - `crates/baremetal-gpu/src/native/content_hash.rs`
- **Reusable from `perf/optimization-plan`:** `00311b61` (AES content hashing) and `645909af` (batch plain probe reads, `Arc<Layout>`, bake fast-path fixes).
- **Design & Invariants:**
  1. **Spatial bucket index for `refresh_pool_aliases()` (`-4.5 to -7.8 ms`):** Index `pool_origin`-tracked textures and `copies_of` by 1 MiB–16 MiB address buckets so `pools.changed_since()` visits only overlapping textures (O(k) instead of O(N_textures × submissions)).
  2. **O(1) LRU `keep_to_budget()`:** Replace full-map walks with an indexed/intrusive LRU checked at most once per frame (at present, not per submission).
  3. **Flat `ensure_dense` + epoch invalidation (`bake.rs:177`):** Replace `MEMO_KEEP = 16` with version/epoch invalidation and store `(key, version, mirrored_gen)` inline in `ensure_dense` to eliminate dual HashMap lookups; invalidate held-segment scans only when `pool_gen` or the segment changes.
  4. **Recording-time deduplicated bindless hints:** Accept pre-deduplicated `(cbv_addr, table_range)` sets per list so `sync_named_list_scan` (`8.4 ms`) doesn't re-walk 5,400–6,200 draws at submit time.
  5. **Graduate `TEXTURE_WRITE_WATCH=1`** paired with `PROBES_ASYNC=on` after `check`-mode verification. *(Do NOT use `mprotect` + SIGBUS on hot descriptor heaps/buffers: 16 KiB arm64 `mprotect` downgrades trigger cross-core TLB shootdown IPIs and race with GPU mappings.)*
- **Verification:** Differential tests for bucketed alias lookup vs. linear walk, epoch memo invalidation on replacement/eviction, and `TEXTURE_WRITE_WATCH=check` overlap verification.

---

### Issue W1-07: Zero-Syscall Pool `read_title` & Held-Segment Prep-Ahead
- **Priority:** P1 — removes per-poll kernel traps and hides wait-release latency
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/title.rs`
- **Design & Invariants:**
  1. In `read_title()` (`title.rs:1347` on `main`), when `memory.resolve(address, n)` hits a live pool mapping held by `Arc<PoolTable>`, perform a direct aligned atomic load instead of calling `safe_read` (`mach_vm_read_overwrite` kernel syscall) on every pump/timer poll. Retain `safe_read` for non-pool addresses.
  2. Pre-prepare held consumer queue segments waiting on a fence or `ValueWait` so release only triggers encode/commit.
- **Verification:** Unit tests verifying atomic pool reads, non-pool `safe_read` fallback, and strict FIFO preservation for pre-prepared held segments.

---

### Issue W1-08: ARM64 NEON 256B Micro-Tile Texture Detiling (1B / 2B / 4B / 8B / 16B)
- **Priority:** P1 — cuts off-lock `sync_prepare` detiling CPU 3–5×
- **Exclusive Files:**
  - `crates/baremetal-formats/src/texture.rs`
  - `crates/baremetal-formats/examples/texture_layout_bench.rs`
- **Reusable from `perf/optimization-plan`:** Cherry-pick `9fad73e4` + `645909af` directly.
- **Verification:** Bit-exact differential unit tests against scalar reference for all BPP/BC block sizes and partial edge tiles + benchmark output.

---

### Issue W1-09: Recompiler v2 — Cached `imp_area` in Enlarged `rt_ic`, Remove 128-bit SIMD `dmb`, SEH-Safe Liveness-Pruned `SPILL`/`RELOAD`
- **Priority:** P1 — cuts lifted guest CPU 30–50% (prevents guest threads from becoming the bottleneck once host drops < 25 ms)
- **Exclusive Files:**
  - `crates/baremetal-recomp/src/rt_host.c`
  - `crates/baremetal-recomp/src/rt.h`
  - `crates/baremetal-recomp/src/rt_vec.h`
  - `crates/baremetal-recomp/src/lift.rs`
  - `crates/baremetal-recomp/src/lib.rs`
  - `tools/macos/lift-all.sh`
- **Reusable from `perf/optimization-plan`:** `88b038dc` (flat dispatch hash, fast import calls, hardware `crc32c`, NEON/TSO refinements).
- **Design & Invariants:**
  1. **Cache `imp_area` COM/HLE thunks in enlarged `rt_ic` (`256 → 4096`):** Store tagged `{ target, ptr }` (or thin `RtFn` wrapper) inside `rt_ic` so D3D12 COM vtable calls hit the IC fast path instead of missing `images[0]` + atomic `n_imps` every call; emit direct cached calls for `call [rip + iat_slot]`.
  2. **Remove `dmb ishld`/`dmb ish` on `o_ld128`/`o_st128` (`rt.h:146-147`):** 128-bit SSE/AVX loads/stores are non-atomic on x86-64. Extend thread-local access elision in `lift.rs` to `rbp`-frame locals and pure math leaf functions.
  3. **SEH-safe liveness-pruned `SPILL`/`RELOAD`:** Track `used_gprs`/`used_xmms` per function in `lift.rs` — omit loading/spilling registers the function never touches (100% SEH-safe because `Cpu *c` already retains them for `RtlVirtualUnwind`), and omit dead Win64 volatile registers across calls while preserving modified callee-saved registers before potentially-unwinding calls.
  4. **Re-enable `-mllvm -enable-misched=true`** in `lift-all.sh` (disabling only on individual giant TUs that regress compile time).
- **Verification:** `baremetal-recomp` difftests, SEH unwind tests, TSO litmus tests, and `--relift` stability run.

---

### Issue W1-10: Shader Translator — Split `unbounded_textures`/`unbounded_buffers` & Fail-Fast Sampler-Dword Refusal
- **Priority:** P0 — unblocks sound `RAW_BINDLESS` barrier elision AND kills **34–101 s/shader** refusal blowups
- **Exclusive Files:**
  - `crates/baremetal-shader/src/**` *(strictly isolated so ONLY this PR triggers the CI shader corpus sweep requirement)*
- **Reusable from `perf/optimization-plan`:** `ed3a3706` (guard cross-page tail walks, widen L2 loads, CSE page-table lookups).
- **Design & Invariants:**
  1. **Split `StageHeapAccess::unbounded`** into `unbounded_textures: bool` and `unbounded_buffers: bool` in shader metadata so `compute_hazards.rs` can soundly elide buffer RAW hazards when only textures are bindless-indexed (never ignoring unified-heap buffer SRVs).
  2. **Fail fast on unsupported sampler-dword data reads:** Detect unsupported sampler-dword reads *before* running heavy `SHADER_OPT` passes so large 125–138 KB refused compute shaders fail in `< 50 ms` instead of stalling for 34–101 seconds each.
- **Verification:** Mandatory `baremetal-shader --example sweep` + `tools/corpus/compare.sh` with **`Regressions: 0`** + unit tests for metadata split and fast refusal.

---

### Issue W1-11: HLE / Loader / Platform Hot-Path Caching
- **Priority:** P2 — reduces guest-thread HLE/TLS/sync overhead
- **Exclusive Files:**
  - `crates/baremetal-hle/src/host_posix.rs`
  - `crates/baremetal-hle/src/host_posix/sync.rs`
  - `crates/baremetal-hle/src/host_posix/system.rs`
  - `crates/baremetal-hle/src/modules/apu.rs`
  - `crates/baremetal-loader/src/native/teb.rs`
  - `crates/baremetal-platform/src/macos/thread.rs`
- **Reusable from `perf/optimization-plan`:** Cherry-pick `ba5432ca` directly.
- **Verification:** `cargo test -p baremetal-hle -p baremetal-loader -p baremetal-platform`.

---

### Issue W1-12: Graduate the 9 Already-Implemented `main` Fast-Path Switches to Default ON
- **Priority:** P0 — free baseline speedup on `main`; land first so all other Wave 1 PRs benchmark against the same defaults
- **Exclusive Files:**
  - `crates/baremetal-core/src/switches/list.rs`
  - `docs/switches.md`
- **Design:** Validate with `bench.sh` on `main` and flip the 9 switches currently `"off"` on `main`: `ENTRY_CACHE=1`, `DESCRIPTOR_BATCH_SYNC=1`, `PLAIN_READS=1`, `SPAN_PRUNE=1`, `TEXTURE_HELPERS=1`, `TWIN_FAST=1`, `COMPUTE_NARROW_BARRIERS=1`, `TEXBUF_WINDOW=on`, `BARRIER_LEGACY_READ_ONLY=on`.
- **Verification:** `bench.sh` 3-run before/after table + `cargo xtask policy` + switch doc parity check.

---

## 4. Wave 2 — 4 Disjoint Architectural Integration Issues

### Issue W2-01: `NativeHost` Integration — Snapshot-Staged `GUEST_DESCRIPTORS=1`, Incremental L2 `memory_table`, Exact `RootPair` Spans
- **Depends on:** W1-04, W1-05, W1-10
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/host.rs`
  - `crates/baremetal-gpu/src/native/table_clean.rs`
  - `crates/baremetal-gpu/src/native/note_written.rs`
- **Expected Impact:** **`prep` 36–62 ms → ~6 ms**
- **Design:**
  1. Wire W1-05's incremental 32 KiB L2 patcher into `host.rs::memory_table()` backed by a persistent triple-buffered `MTLBuffer` (`19.9 ms → < 0.3 ms`).
  2. Graduate snapshot-staged `BAREMETAL_GUEST_DESCRIPTORS=1` to default ON (`remirror` `21–30 ms → ~4–5 ms`).
  3. Hoist scratch `Vec`s in `materialize_typed_buffers` and use inline decoded metadata instead of locking `view_records()`.
  4. Resolve `StageHeapElem::RootPair` (`host.rs:660-674`) into exact `[addr, addr + span)` ranges instead of emitting whole-pool `pool_pairs: true`.
- **Verification:** `baremetal-gpu` unit tests + `GUEST_DESCRIPTORS=verify` 0 mismatches + `bench.sh`.

---

### Issue W2-02: Unlock `baremetal submit` Worker from `TITLE` Lock & Submit-Only Deferred Drain
- **Depends on:** W1-03, W1-04
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/glue.rs` (submit ownership split & `TitleGuard`)
  - `crates/baremetal-gpu/src/native/list.rs`
  - `crates/baremetal-gpu/src/native/entries.rs`
- **Expected Impact:** **`drain_deferred` 16–28 ms → < 2 ms**, **`lock_wait` → ~0 ms**, full Guest↔Submit CPU overlap
- **Design:**
  1. Split `Title` ownership so the dedicated `baremetal submit` thread owns submission execution (`prep`, `remirror`, `build`, `Metal::submit_passes`) without holding `TITLE`; keep a narrow sharded `RwLock` only for resource create/destroy handoffs and fence visibility.
  2. Remove `guard.drain(false)` from arbitrary `TitleGuard` acquisitions (`glue.rs:76-88, 476-477`); drain deferred ops once at submit-start using persistent per-heap dirty bitsets and a fast realized-key set (`realize=13 ms → < 0.5 ms`).
- **Verification:** Concurrency stress tests + `BAREMETAL_TRACE_TITLE_LOCK=1` + `bench.sh`.

---

### Issue W2-03: Sound `COMPUTE_EXACT_HAZARDS=1` & Narrow Buffer Barriers
- **Depends on:** W1-02, W1-10, W2-01
- **Exclusive Files:**
  - `crates/baremetal-metal/src/gfx/compute_hazards.rs`
  - `crates/baremetal-metal/src/gfx.rs` (compute barrier emission path only)
- **Expected Impact:** Drops **~200+ redundant synthetic whole-pool WAW barriers/frame** (`full_pct` 36–42% → <22%)
- **Design:**
  1. Use W1-10's `unbounded_buffers` flag (so texture-only bindless reads do not block buffer hazard elision while buffer bindless reads stay 100% sound) and W2-01's exact `RootPair` ranges.
  2. Allow `Wave::add_bound_views()` to track exact buffer slots even when read-only textures are bound; graduate `COMPUTE_EXACT_HAZARDS=1` after visual verification on `#329`/`#681` scenes, narrowing buffer-only synthetic barriers to `MTLBarrierScope::Buffers`.
- **Verification:** Visual diff against `#329`/`#681` reference scenes + `compute_hazards` unit tests + `bench.sh`.

---

### Issue W2-04: GPU Compute Detiling Kernel for Persistent Pool Textures
- **Depends on:** W1-06, W1-08
- **Exclusive Files:**
  - `crates/baremetal-metal/src/gfx/detile.rs` *(new file)*
  - `crates/baremetal-backend/src/resources.rs` (new backend detile-upload trait method)
  - `crates/baremetal-gpu/src/native/textures.rs` (upload dispatch hook)
- **Expected Impact:** Offloads large streaming texture detiling + copy (`sync_prepare=48–197 ms`) from CPU to GPU
- **Design:** Encode an MSL compute detile kernel (GFX10 64 KiB XOR micro-tile math for 1B/2B/4B/8B/16B & BCn) reading directly from zero-copy shared pool `MTLBuffer` → target `MTLTexture` for non-partial persistent textures; keep W1-08 NEON CPU `replaceRegion` for tiny (<16 KiB) or partial-hole textures.
- **Verification:** GPU-vs-CPU bit-exact readback tests for every supported BPP/BC format + `bench.sh`.

---

## 5. Wave 3 — 3 Disjoint Parallel-Encoding & Overlap Issues

### Issue W3-01: Single-Pass Flat Submission Bump Arena & `Arc` GPU Resource Handles
- **Depends on:** W2-01, W2-02
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/host.rs`
  - `crates/baremetal-gpu/src/native/list_local.rs`
  - `crates/baremetal-backend/src/lib.rs`
- **Design:** Replace `Rc`/`RefCell` on read-mostly GPU handles (`ComputePso`, `MetalRenderPipeline`, `Binding`, `Buffer`, `Texture`) with `Arc` (making passes `Send`) and collapse `FastCmd` → `Cmd` → `Prep` → `Pass` heap allocations into a single reusable per-worker bump arena.
- **Verification:** Compile-time `Send` assertions + allocation counter test + `bench.sh`.

---

### Issue W3-02: Coordinator / Worker Parallel Metal Encoding (`cb.enqueue()` + `MTLParallelRenderCommandEncoder`)
- **Depends on:** W1-01, W2-02, W3-01
- **Exclusive Files:**
  - `crates/baremetal-metal/src/gfx.rs` (`submit_passes` + thread-local `EncodeContext`)
  - `crates/baremetal-metal/src/metal.rs`
- **Expected Impact:** **Net Metal encoding `~19–26 ms` → `~6.5 ms` wall time** across 2–4 P-cores
- **Design:**
  - **Serial Coordinator (`< 0.3 ms`):** Commits any dirty `MTLResidencySet` (not thread-safe), calls `cb = queue.commandBuffer()` + `cb.enqueue()` in strict FIFO order, and reserves monotonic `(wait_seq, signal_seq)` tickets on `queue.2`.
  - **Parallel Encode Workers (2–4 P-cores):** Each owns a thread-local `EncodeContext` (own gate scratch, `Held` dedup state, `MTLFence` pool, ring suballocator), encodes pass groups in parallel (splitting giant render passes via `MTLParallelRenderCommandEncoder`), and commits via a monotonic commit ring so a waiting CB never commits ahead of its signaling CB.
- **Verification:** Multi-pass ordering tests + Metal GPU Validation Layer + `bench.sh`.

---

### Issue W3-03: Bounded Intra-Frame GPU `encodeWaitForEvent` (Metal 5 s Timeout-Safe)
- **Depends on:** W1-07, W2-02
- **Exclusive Files:**
  - `crates/baremetal-gpu/src/native/title.rs`
  - `crates/baremetal-metal/src/gfx.rs` (producer CB completion error handler)
- **Design:** Lower committed intra-frame `FenceWait` and matched `Write*ValueBottomOfPipeX` ↔ `Wait*ValueX` pairs to GPU `encodeWaitForEvent` **strictly under two safety invariants** (preventing the `292c648e` Metal 5-second `kIOGPUCommandBufferCallbackErrorTimeout` hang regression):
  1. Only when the producer CB is already committed AND has `< 2` queued CBs (`< 500 ms` backlog).
  2. Producer CB attaches an `addCompletedHandler` that **unconditionally signals the `MTLSharedEvent` on CB error/abort**.
- **Verification:** Regression test matching `a_committed_producer_does_not_put_an_unsatisfied_wait_on_metal` + simulated CB-error signal test + `bench.sh`.

---

## 6. Target Frame-Time Progression (Heavy World Frame, Apple M4 Pro 24 GB)

| Milestone | Effective CPU Wall Time | Expected FPS | Primary Wins Landed |
|---|---:|---:|---|
| **`main` (`78a33b95`) baseline** | **~115–220 ms** | **~5–9 FPS** | Serial `TITLE`, residency churn, CPU mirroring, timer lock steals |
| **After Wave 1 (12 parallel PRs)** | **~45–60 ms** | **~17–22 FPS** | Sticky residency (`-60 ms`), timer fix (`-55 ms`), `hold_sync` (`-20 ms`), indirect batch, NEON detile, Recomp v2, 9 switches |
| **After Wave 2 (4 parallel PRs)** | **~28–35 ms** | **~28–35 FPS** | `GUEST_DESCRIPTORS=1`, L2 page-table patch, unlocked `submit_now()`, sound exact hazards, GPU detile |
| **After Wave 3 (3 parallel PRs)** | **~18–20 ms** | **~50–55 FPS** | Flat bump arena, parallel `cb.enqueue()` Metal encoding across P-cores, safe GPU event waits |

### Final Target Breakdown (~18–20 ms/frame)

| CPU Bucket | Current Steady-State | Target |
|---|---:|---:|
| Residency Set Commits (`set_commit`) | 60.9 ms | ~0.2 ms |
| Submission Prep (`remirror` + `memory_table` + `typed` + `other`) | 36–62 ms | ~6.0 ms |
| Texture Sync & Bindless (`hold_sync`) | 35–43 ms | ~4.5 ms |
| Deferred Drain & Lock Contention (`drain_deferred` + `timer_pump`) | 20–35+ ms | ~1.5 ms |
| Net Metal Encoding + `follow` + `blit` + `build` + `commit` | 25–27 ms | ~6.5 ms (wall) |
| Non-Overlapped Guest / HLE CPU | 8–12 ms | ~1.5 ms |
| **Total Effective CPU Frame Wall Time** | **~110–220 ms** | **~18–20 ms** |

---

## 7. Team Coordination & PR Verification Checklist

Follow [docs/multi-agent.md](multi-agent.md) and [CONTRIBUTING.md](../CONTRIBUTING.md):

1. **Branching:** One issue per assignee; branch `<login>/<short-slug>` from `main`; open a draft PR with `Refs #<issue>` at the first commit.
2. **Wave 1 Merge Order:** Zero file overlap across `W1-01`..`W1-12`. Land **`W1-12`** (`switches/list.rs`) first so all other PRs benchmark on the same baseline.
3. **Mandatory Checks Before Review:**
   ```bash
   export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
   cargo test --workspace --locked --no-run
   tools/macos/clippy-macos.sh
   cargo xtask policy
   ```
   Plus unit tests for changed crates (`-- --test-threads=1` for `baremetal-gpu` and `baremetal-metal`), a serialized headless benchmark via `/usr/bin/lockf -k /tmp/baremetal-game.lock` (`BENCH_PROFILES=<dir> tools/macos/bench.sh <scene> <game>` + `tools/macos/run-summary.sh --compare`), and for **`W1-10` only**, a full shader corpus sweep (`Regressions: 0`).
