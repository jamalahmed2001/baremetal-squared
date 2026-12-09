# Native GPU host and submission

Frozen notes from the [native host diary](native-host.md) and its [continuation](native-host-2.md).

## Interfaces for the Metal backend

Goal: `baremetal-gpu`'s Metal backend wraps title memory pages as `MTLBuffer` objects with no copy and no shadow.

1. **One VM object per physical-page pool.** `XMemAllocatePhysicalPages` should create one `PagePool` per pool (instead of one section with a 64 KiB view per page). A `PagePool` is one Mach memory entry from `mach_make_memory_entry_64(MAP_MEM_NAMED_CREATE)`: anonymous, zero filled, committed on first touch. `XMemMapPhysicalPages` and `XMemVirtualAlloc` map ranges of it into the title's address space with `PagePool::map(offset, len, Some(address), prot)`. Any number of mappings, at any addresses, of any part of it are the same physical pages.
2. **Stable addresses.** A mapping stays at its address until the title unmaps or remaps it. The title's virtual addresses are the CPU's virtual addresses (identity), so a GPU address the title holds is already a pointer. Remapping a range (`XMemMapPhysicalPages` over mapped pages) replaces the pages at that address, which is the moment a backend must drop and rebuild any `MTLBuffer` over it (`title_memory_remapped` in `baremetal-gpu`).
3. **Alignment.** Map at and in multiples of 16 KiB (`vm_kernel_page_size`; the Rosetta host, removed in #196, needed it too, where `getpagesize()` said 4 KiB). Note that Rosetta reported a 4 KiB page size, so two reported 4 KiB pages cannot hold the two 16 KiB buffers used by the descriptor-table test; that test sizes its arena as `(2 * 16 KiB).div_ceil(page_size())` pages, so it always holds 32 KiB. Checked on an M5 Pro with macOS 27 (a short Objective-C program, not in the repository, built for arm64 and for x86-64 under Rosetta): `newBufferWithBytesNoCopy` over a pool mapping returns a buffer whose `contents` is the same pointer, for the whole mapping, for a 4 KiB-aligned and a 16 KiB-aligned sub-range, and for a mapping of a sub-range of the pool at another address. A write through a buffer over mapping B is seen through mapping A at once (one VM object). Only the 16 KiB multiple is guaranteed to stay valid on other OS versions.
4. **What the backend may assume.** Memory is `MTLStorageModeShared`. CPU and GPU see one copy, so the shadow copies and the copy-back disappear, and so does `baremetal-gpu/src/watch.rs` (write-guard tracking and its page-tracking lock). Ordering is by command buffers and fences only: a CPU write the title makes before it submits is visible to that submission, and the title's own fences order the rest. Create buffers with `hazardTrackingModeUntracked`; the title already tracks hazards.
5. **Sizes.** `device.maxBufferLength` bounds one `MTLBuffer`; wrap each pool mapping (or each large allocation's mapping) separately and keep an address-to-buffer interval map keyed by the mapping's start. Pool mappings that are contiguous in address are still separate VM entries, so a buffer cannot span two mappings; the backend should ask for allocations large enough that they are one mapping (`XMemVirtualAlloc` of a range is). The native host does not wrap title mappings: it wraps each pool's own mapping once (`native/memory.rs`), so a title range may run over several title mappings when each follows the one before it both in title memory and in the same pool, which is how the 64 KiB pages of one allocation are reported. `PoolTable::resolve` follows such mappings and gives one pointer into the pool; a range over a gap, an empty mapping, two pools, or mappings that are not next to each other in the pool is refused. Such a range is not lost: `NativeHost::resolve` then shows it through a buffer of its own (`NativeHost::span`): the range's 64 KiB pages, as they are mapped now, side by side in an alias made with `mach_vm_remap` from the pools' own mappings (`baremetal_metal::mem::Stitch`, `ComputeBackend::wrap_title_span`), wrapped by one `MTLBuffer` whose deallocator unmaps the alias; pages the title has not mapped read as zeros, a view inside an existing span reuses it, and the alias is made again when the title maps the range differently (the old buffer is kept for the run: a heap entry may still name it). The title needs this: its culling shaders take the scene from one buffer view of 174 MiB over a whole arena whose pages are three runs of one pool that are not next to each other; with that view null they read an empty scene and the GPU-driven path drew nothing (shadow atlas 0.8% written, 97% with the view). Span buffers follow the title's memory (`NativeHost::refresh_spans`, at the start of every submission, one comparison when the pool table did not change): when it changed, each span's layout is compared with the range as it is mapped now; heap entries that show a span whose layout changed or whose buffer was replaced (`NativeHeap::spanned`: entry to span and buffer version) are mirrored again, which makes the span again; entries left with the null view because their memory was unmapped (`NativeHeap::unmapped`, at most 4,096 a heap) are tried again; a span no entry asked for again is dropped. This matters for entries no bound table covers (a shader loads them from the heap itself), which nothing else writes again. A replaced span buffer is kept until the work submitted before it was replaced has finished (`ComputeBackend::work_done`; a backend that cannot tell keeps 64 submissions, `SPAN_GRACE`); see docs/hang-notes.md. Test: `heap_tests::a_heap_entry_outside_every_table_shows_pages_mapped_after_the_view_was_made` (a view written while its range is unmapped reaches the first page, then a second page, a page mapped in place of it, and loses a page unmapped, with no write of the view in between).
6. **Protection.** The CPU side can set a mapping `READ` while a buffer over it is live; `PagePool::map(.., Protect::READ)` makes a read-only alias (for CPU-side guards or for the GPU's read-only use) of pages another mapping writes.

Provided (`baremetal_hle::modules::xmem_physical`, branch `native/host-mem`):

- Every `XMemAllocatePhysicalPages` makes one pool (`PagePool`). `pools()` lists them as `PoolInfo { id, base, len, memory_entry }`: `base` is the pool's own read-write mapping of all of it, 16 KiB aligned, made with the pool and never moved, protected or unmapped while it lives; `memory_entry` is the Mach entry (a send right the pool owns).
- `set_observer(Some(Arc<dyn Observer>))` delivers `pool_created`, `mapped(at, len, &PoolInfo, pool_offset)`, `unmapped(at, len)` and `pool_released`, synchronously and under the page-table lock (no calls back into `xmem`). A backend that starts late wraps `pools()` and then hears the rest. On Windows the same events fire, next to `baremetal_gpu::title_memory_remapped`.
- Title mappings are `mach_vm_map` of a run of the pool over the title's reservation (`FIXED | OVERWRITE`), one call per run. Unmapping a page leaves no access, and cuts a larger mapping in two without touching the rest (no event for what stays). A title address is an alias only: the buffer over `base` serves every address showing that pool, from the table the events build.
- Two points differ from item 4 above. A pool is not process-lifetime: when the title has freed every page and unmapped every view, `pool_released` fires and `base` is unmapped right after it returns, so the backend must drop its buffer there (a pool kept for good would keep the memory of a freed 6 GiB allocation). And `base` is not itself a title address: the GPU address of a page is its title address, translated through the table.
- Only 64 KiB aligned title addresses are accepted by `XMemMapPhysicalPages`, as on Windows.
- `XMemFreePhysicalPages` gives page numbers back, and `XMemAllocatePhysicalPages` takes the lowest freed numbers first, then new ones (`Physical::number`). A number whose page a view still shows waits until the last such view is unmapped (`pinned`), so a title mapping a number never reaches two pages. Numbers used to only grow, and the title keeps them in 25 bits (`number >> 4` in 21): past about 128 GiB allocated since start-up, live numbers were rebuilt as other pages' (issue #15). Now they stay under 25 bits while under 128 GiB of pages live at once, or are kept mapped.

## Console pipeline descriptions (device slots 0x1c8 and 0x218)

Observed at run time (`BAREMETAL_DUMP_DESC=1` dumps the first descriptions and the bytes behind every pointer and size pair). The title creates most of its pipelines through these two device methods, `(this, desc, iid, out)` with the pipeline state's IID.

* **0x218, compute.** `desc` is a root signature object pointer and one 0x60-byte record: pairs (pointer, size) of the pipeline registers (0x1c bytes), the hash (0x14), the GFX10 code and the metadata, then two pointers and a 64-bit hash. These are the entries of kinds 0, 1, 6 and 7 of the `FSPX` layout `baremetal_shader::native::fspx_program` reads, so the host builds that part and a container (`pipeline::create_compute_pieces`) and the compute path translates it. When `desc`'s root signature is one of ours, its blob goes in as one more entry, which sizes root constants (below, "Compute root constants").
* **0x1c8, graphics.** `desc` is a root signature pointer, then stage slots of 0x160 bytes from +0x08. A slot holds 16-byte (pointer, size) pairs: pair 0 a register image (0x17c to 0x1d8 bytes, starting `08d80540` or `00d80540`), pair 1 a blob that holds an input signature (element count, then rows with the semantic names, "POSITION", "COLOR", "TEXCOORD", as an `ISG1` part does), then up to three (code, metadata) pairs at pairs 2/3, 4/5 and 6/7, which of them filled varies. At slot+0x108 there is a block of host pointers, `0x0401000000000160` (the slot size), a 40-byte hash and `0x8000000000000000`. The metadata is the compute metadata with a 0x10-byte header, `u32 2, u32 size - 0xc, u32 (0x76 seen), u8 0x40, u8 first user-data dword, u8 count of 0x41 records, u8 0`, then the same 32-byte tagged records (0x41 resource, 0x42 view declaration, 0x43 hash). The slot layout is therefore known; what is not: which of the code pairs is the vertex shader, the pixel shader or a variant, how the register image maps to the stage records (`SPI_SHADER_*`, `SPI_PS_INPUT_*`, `DB_SHADER_CONTROL`), where a pixel shader's export patches are, and the graphics state (blend, rasterizer, formats), which is not in the description. Until the translator takes these pieces, `pipeline::create_unread_1c8` hands out a pipeline with no shaders and its draws are dropped.

**The graphics state is device method 0x1b8.** Found by `BAREMETAL_TRACE_MISSING=<bytes>` (every unwritten slot logs its first calls, `BAREMETAL_TRACE_MISSING_CALLS=n` more, with its arguments and the bytes behind pointers): the title calls device slot 0x1b8 about 42,000 times at start-up, `(this, base, count, records, iid, out)`, `base` a pipeline 0x1c8 made, `iid` the pipeline state's, and uses the result as the pipeline it binds (`BAREMETAL_TRACE_BIND=1` counts binds by kind). Each of the `count` (1 to 3) records is 83 dwords, a tag then the D3D12 structure of its kind: 0 `D3D12_DEPTH_STENCIL_DESC`, 1 `D3D12_RASTERIZER_DESC`, 2 `D3D12_BLEND_DESC`. The GDK reference settled the rest: 0x1b8 is CreateDerivedGraphicsPipelineStateX, a record is its derived state description (a type, then a union whose largest member is the blend description), and tag 5 is depth-stencil options (back-face stencil masks, stencil reference values, depth bounds and color-write switches; ignored, `native::console_state`). A state a call leaves out is the base pipeline's, not D3D12's default; the host already starts each variant from a copy of its base's state. The register image (pair 0) is the reference's packet, which holds blend, rasterizer, depth-stencil and target state as well as the shader registers. Target formats are in no record: a draw takes them from the targets `OMSetRenderTargets` bound, and the topology from `IASetPrimitiveTopology`. `native::console_state` decodes the records into `native::state::Graphics` (`apply`, `graphics_state_for`), `variant.rs` is the device method, and `glue::pipe` makes a console pipeline again for each set of targets. Command lists have no Xbox-specific state methods (every slot the title calls is written), and the title writes no packets into list memory while our lists keep it on the call path. `BAREMETAL_TRACE_STREAM=1` shows that the stream pipelines (device 0x2b0, PC style) carry all their state, and `BAREMETAL_DUMP_STATE=1` dumps what the host pointers at the end of each 0x1c8 slot point at (not understood).

Labelling the code pairs (by scanning the code for `exp` and `v_interp` encodings, 12 graphics descriptions, `BAREMETAL_DUMP_DESC_DIR=<dir>` writes every piece to a file): pair 2/3 (`c0`) is the pixel shader (it has `v_interp`, and `exp` to mrt0 and others), pair 4/5 (`c1`) the vertex shader (`exp pos0` and `exp param`), and pair 6/7 (`c2`) a second vertex shader (more exports, larger: probably the variant that runs with a geometry stage or as a primitive shader). A slot with no `c0` is a pipeline without a pixel shader (depth only). So a description is a root signature and one slot per pipeline, the slots after the first being the next pipelines of an array the title keeps (as for compute, whose descriptions are 0x68 apart). What is still open is the vertex input mapping (the signature blob says which semantics, not which VGPRs), the pixel shader's export patch source, and the register image fields.

## ExecuteIndirect on the native host

Moved to [native-host-2.md](native-host-gpu.md#executeindirect-on-the-native-host-1) (#171: records, count buffers and their gates, the limit on groups a record may run, and type 105).

## Native mesh pipelines (known containers; raw 0x1c8 layout still open)

The native host now accepts a mesh producer and its paired pixel shader from a pipeline
stream (console subobject 24 = mesh, 2 = pixel). `native::ms_io` already decodes the
container's FSSM stage registers: mesh slot 0x48, output semantics at stage-data +0xc8
(count +0x188), clip/cull control +0x194, and the packed thread/vertex/primitive/topology
fields at +0x448. This path is reused, not inferred from IA topology. Linked translation
explicitly selects the mesh and pixel hardware stages. A synthetic FSSM pair tests the
register decoding, pairing, channel pruning and depth-only output removal.

Before conversion, mesh and pixel containers are translated together with the native
wave32 and zero-copy options. Arbitrary outputs/channels the emitted pixel shader never
reads are removed; system outputs remain. A depth-only pipeline removes all arbitrary
outputs. This is the Wine route's `LINK_MESH_OUTPUTS=all` policy, always enabled for native
mesh. The Metal layout is measured **after** linking, and a program over Metal's 32,768
bytes is then made to fit ("Mesh programs over Metal's output limit" below). An unknown
footprint, or one still above 32,768 bytes, is refused before creating a Metal pipeline.
Exactly 32,768 bytes is accepted. Limit warnings occur once per source mesh shader, and each
refused dispatch is counted.

### Mesh programs over Metal's output limit

**The limit.** Metal refuses a mesh pipeline at creation with "Total mesh size (N) exceeds the
maximum mesh size allowed (32768)". Apple's Metal Feature Set Tables do not list this limit
(their mesh rows are the thread groups per grid, the 16,384-byte payload and 124 scalar inputs
to a fragment function; a mesh vertex of more scalars is refused with "Mesh unique scalar count
of N exceeds limit of 124"). Measured on an M4 Pro, macOS 27.0.1, by handing Metal mesh
pipelines of our own shaders (`crates/baremetal-metal/examples/mesh_pair.rs` and a small Swift
tool that calls `makeRenderPipelineState`): 32,768 bytes builds; 33,280, 34,816, 36,864, 40,960
and 65,536 bytes all fail at creation with that text, as do the title's linked programs (33,792
to 39,424 bytes). Nothing over the limit can be drawn here, so nothing can hang. The size is
the **declared** one: a shader that declares 128 vertices and calls `SetMeshOutputCounts(3, 1)`
is counted as 128, with any fragment function. A contributor's M5 Max (macOS 26.5) is reported
to build such pipelines; that is not checked here, and the host keeps 32,768 on every Mac: a
program that fits it fits anywhere, and the only cost where a GPU would take more is the four
passes below for the few programs that need them.

**What Metal counts** (`baremetal_shader::emit::mesh_footprint`, numbers checked against the size
in Metal's error text):

* a vertex is its clip and cull distances (4 bytes each), then its position (16 bytes at the
  next multiple of 16), then every other output in the order the signature's **elements** are
  declared (the order of `PSV0` and the DXIL metadata; not the register order `OSG1` is sorted
  by, which the earlier measure used), each at the next multiple of its own size: a `float3` is
  12 bytes at a multiple of 12. The distances are counted a second time there, as the element
  that declares them;
* the declared vertex count is rounded up to a multiple of 4 (129 vertices count as 132);
* a primitive is its per-primitive outputs laid out the same way; its indices are free.

**Fitting** (`baremetal_shader::emit::translate_fitted`, used by `Shader::native_linked`), in this
order, stopping at the first step that fits:

1. *As linked.* A program within the limit is exactly what `translate_linked` makes, byte for
   byte: nothing changes for the pipelines that already drew.
2. *Reordered.* The vertex outputs are declared in the order that takes the least storage
   (`tightest_order`, an exact search): `float3 float float3 float` takes 48 bytes, `float
   float float3 float3` 32. The stages link by semantic, so the pixel program is untouched, and
   every output and store is the same; only the element numbers differ.
3. *Split in four passes* (`MeshSplit`). Each pass leaves out a different block of `excluded`
   vertices (pass n the vertices `n * excluded` and up) and declares that many fewer. A
   triangle has three corners, so at least one of the four blocks holds none of them: it is
   drawn by the first such pass and culled in the others (all corners 0, as the program's own
   culled primitives). Every lane computes its vertex as always, in every pass; only where it
   is stored (vertices after the block move down) and which primitives are emitted differ. The
   four passes are four mesh functions of one pipeline (`MeshPipelineDesc::more`); a mesh draw
   runs them one after the other with the same groups, arguments and targets, direct or
   indirect. `excluded` is the least that fits, counted in Metal's fours.

A program too large even for that (more than 32,768 bytes for three quarters of its vertices:
341 bytes a vertex at 128) stays refused, with its size. Guessed pipelines' mesh-style vertex
programs are not linked and so not fitted.

Each pair of a mesh and a pixel container has its own translation (the kept outputs, their
order and the passes depend on what the pixel program reads); the pipeline library keys a
pipeline by the DXIL of all its passes.

The passes draw the same triangles, each once, but not in the program's order: within one
dispatch all groups run pass 0, then all pass 1. A pass with depth testing draws the same
picture; blending that depends on the order of overlapping triangles of one dispatch would not.

On the containers earlier runs kept and the 737 mesh + pixel pairs their logs name
(`baremetal translate --mesh-pairs <pairs> <containers>`): 711 fit as linked, 22 fit reordered
(260 to 308 bytes a vertex as declared, 220 to 248 reordered), 4 are split (two 4-layer
programs with four clip distances, 260 and 264 bytes a vertex in any order: passes of 124
vertices), none is left over the limit.

Without the game: `baremetal translate --mesh-pairs <file> <folder of kept containers>` links and
fits each `mesh pixel` pair of container hashes in the file (a run's `first bind` log lines
name a pipeline's stages) and prints the outcome and the outputs in element order;
`BAREMETAL_MESH_PAIRS_OUT=<dir>` also writes the DXIL of every pass and of the pixel program.
`cargo run -p baremetal-metal --example mesh_pair -- <mesh.dxil> [<pixel.dxil>]` builds such a
pair as a pipeline through the backend, or with `--dump <prefix>` writes the converted Metal
libraries to hand to Metal directly (the files of `BAREMETAL_DUMP_MESH_PAIRS`).
`BAREMETAL_LIST_DXIL=1` adds a hash of each translation's DXIL to `baremetal translate --list`,
to compare two builds over the same containers.

Log and counters: `mesh outputs over Metal's limit: declared in a tighter order` /
`... reordered and drawn in passes` once per pair (info, with the bytes before and after), and
`mesh_split_drawn` in the periodic `native draws so far` line (dispatches drawn in passes;
they are in `mesh_drawn` too).

`baremetal-metal` creates `MTLMeshRenderPipelineDescriptor` with the same colour formats,
blend/write masks, depth/stencil, raster, culling, viewport and scissor handling as vertex
pipelines. Mesh and fragment arguments use their own top-level buffer at slot 2, resource
and sampler heaps at slots 0/1, and dispatch arguments at slot 4. Page-table buffers are
made resident for the mesh stage. Optional converted amplification DXIL creates an object
function and may supply a separate root block. The converter's version-1 mesh and
amplification reflection supplies the entry name, threadgroup dimensions, output maxima,
topology and payload size; reflection is stored with the metallib in its own cache format.
The ABI follows [Apple's reflection model](https://github.com/apple/game-porting-toolkit/blob/main/docs/metal-shader-converter/reflection.md).

Direct `DispatchMesh(x,y,z)` preserves all three dimensions. `DispatchMeshX` uses `(x,1,1)`;
amplification launches, argument addresses, unknown flags and external console payloads are
explicitly refused. `ExecuteIndirect` type 10 uses the same record-address path as
other indirect operations. It resolves the complete 12-byte record at submission, then
Metal reads it at execution, preserving preceding GPU writes. Mesh commands snapshot the
graphics roots/targets and ignore stale IA vertex/index state. Resource lifetimes and pass
ordering are the existing native command-list machinery.

The periodic `native draws so far` line replaces `mesh`/`mesh_indirect` dropped counts with
`mesh_drawn`, `mesh_refused_over_limit`, `mesh_refused_conversion`, and
`mesh_refused_no_pipeline`. As with the existing `encoded` counter, `mesh_drawn` means
handed to the native list; it does not certify successful GPU completion. Submission-time
unmapped-memory/root/target failures retain their existing diagnostics.

**Remaining gap:** the unlabelled 0x1c8 register image is not the FSSM stage-data record.
The available source documents only its fixed-function offsets, not the mesh-stage map.
Slots without a vertex producer still become `Pipe::Skipped`, and mesh dispatches using
those slots count as `mesh_refused_no_pipeline`. No guessed threadgroup/output limits have
been invented. Console amplification programs are not translated by `baremetal-shader` and
are refused explicitly; optional object functions are supported for already-converted
DXIL through the backend. Root-changing indirect signatures remain unsupported. Count buffers also gate type-10
mesh records through the upstream GPU gate, using their three-word dispatch layout. This work does not establish that the game world renders.

Tests: `cargo test -p baremetal-shader mesh` is CPU-only. `baremetal-metal --test mesh` exercises
our HLSL mesh/fragment pair, direct and indirect draws, optional amplification payloads,
root constants and both residency modes. `baremetal-gpu an_indirect_mesh` checks an aliased
title-memory record written by a preceding GPU copy and graphics-state snapshotting.

The initial mesh smoke tests accidentally inherited `Cull::Back` and clockwise front
faces, while `tri_ms` emits a counterclockwise triangle. The vertex smoke tests explicitly
disabled culling. Both mesh smoke tests now do the same. `mesh_culling_matches_winding`
reproduces the old all-clear result with back/CW and checks all six culling/winding
combinations. This is the leading explanation for the GPU's completed-but-empty draw;
the corrected pixel tests still need a run outside the GPU-less agent sandbox.

Independent diagnostics in `--test mesh` separate execution from rasterization:

- `mesh_uav_proves_execution_without_rasterization`: a mesh with zero output primitives
  writes 256 distinct words (32 lanes in each of 2x2x2 groups) through a root UAV. Tests
  zero groups, direct dispatch and an indirect record populated by a preceding GPU copy.
- `mesh_fullscreen_constant_fragment_without_stage_in`: a position-only full-screen
  triangle and constant red fragment, no resources or user varyings, culling off; checks
  an explicit viewport and the default viewport.
- `mesh_triangle_direct_and_indirect_read_title_memory` and the separate
  `mesh_triangle_amplified_direct_and_indirect_read_title_memory`: the original linked
  color/roots and amplification payload checks. Each test covers both residency modes.

Apple's MSC 4.0 beta 3 headers match our 32-byte mesh and 20-byte amplification reflection
layouts, stage IDs 5/6, and reflection version 1. The release-info functions return `bool`;
their FFI declarations now match. Native mesh grids go through Metal's mesh draw commands,
with roots at slot 2 and resource/sampler heaps at 0/1 for each consuming stage. The draw
arguments/uniforms at 4/5 in Apple's geometry/tessellation emulation helpers are not native
mesh dispatch parameters; the redundant mesh/object slot-4 bindings have been removed.
The converted fixture has a primitive count of 1, triangle indices 0/1/2, and matching
`user(texcoord0)` mesh/fragment interfaces. Rasterization and sample-count descriptor
defaults are enabled and 1. The depth-state guard is preserved.

Use the unpacked **universal** library (no Apple files are vendored):

```sh
export BAREMETAL_MSC_DYLIB=<folder>/MetalShaderConverter.pkg/Payload/usr/local/lib/libmetalirconverter.dylib
export MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1
cargo test -j6 --release --target aarch64-apple-darwin -p baremetal-metal --test mesh -- --nocapture --test-threads=1
cargo test -j6 --release --target aarch64-apple-darwin -p baremetal-gpu an_indirect_mesh -- --nocapture --test-threads=1
```

The tests honor `BAREMETAL_MSC_DYLIB` and otherwise use the installed default; without either,
they skip.
The converter-only reflection/fixture test and ABI layout test run without a GPU on both
architectures. These diagnostics use synthetic HLSL, compiled fixtures and test-only output;
they add no runtime diagnostic switch. The game was not launched.

## `DispatchX` with thread counts

`DispatchX(x, y, z, flags)` (list slot 0x270) is how the title's ray-tracing builder runs its node writers. The host ignored the flags and ran `x * y * z` groups. With flag 0x20 the counts are threads, not groups: a dispatch for 45 nodes of a 64-lane program ran 45 groups, 2,880 lanes, and wrote 2,835 empty nodes (child pointers -1, infinite boxes) past the acceleration structure, over whatever the title had mapped after it: texture chunks and the CPU structures of drawables. That was the crash on the way into the prologue (Series S, about 141 s in, frame ~1860: image+0x55ceb22, or the fatal-error path at image+0x55e56f8).

What was measured (Series S, headless, 2026-11-27):

- The two writers (compute `28918b7150a7aad5` and `caa78b8ca62bc3d6`, 64 lanes a group) are always dispatched with flags 0x20 and `x` = 45, 3, 51, 27, 38, ... . A third shader (`4ddd6f9702fab2a7`, 32 lanes a group) always gets 0x8020 and 1 x 1 x 1. No other flags value occurs.
- `x` is a node count: in one structure, the second writer's region starts exactly `x * 128` bytes after the first's (128 bytes a node).
- Both writers count their nodes with `s_bcnt1_i32_b64 exec` at entry, so run as whole groups they would each count 64.
- Dropping the two writers' dispatches alone removes the crash (two full 320 s runs); dropping a third builder shader instead does not.

The flags are `D3D12XBOX_DISPATCH_FLAGS` (GDK reference; #40, this was a guess from AMD's register headers until checked there): 0x20 `USE_THREAD_DIMENSIONS`, the counts are total threads in each dimension, and 0x8000 `W32`, 32-lane waves (wave64 otherwise). The second fits what was seen: the one shader dispatched with it is the one built for 32-lane waves. Guess: the console's lanes past the counts exist with EXEC off, they are not missing. The writers force EXEC on for their whole-wave sums and mask the operand with the EXEC they saved, which is what the compiler does for lanes that are off.

How it runs now (`list::dispatch_x`, `native::glue::dispatch_threads`):

1. The pipeline's shader is translated a second time with `Options::thread_counts` (`pipeline::native_threads`), at the first such dispatch, and cached on disk like any translation. Its host pipeline is kept by title pipeline (`Title::thread_pipes`). The first translation let the container go (keeping every compute shader's would hold 121 MB for the three that need it), so the second reads it again from title memory, where the title last held it when it made a pipeline of it, and uses it only if it still hashes to the shader. Guess: the title keeps its shader containers where they were; in the runs so far it did.
2. The host dispatches `ceil(count / group size)` groups in each dimension and passes the three counts in user-data dwords after the root signature's own (`emit::DISPATCH_THREADS`, filled in `NativeHost::translated_args`).
3. In the translation, EXEC on entry is a lane mask of its own instead of "every lane" (`ir::Program::thread_counts`, `structure::masks_in_order`). The lane's bit is `group id * group size + thread id < count`, for each dimension with more than one lane a group (`Lower::launched`). Every host thread still runs, so whole-wave sections and the exchange between the two host waves of a console wave (`lower/halves.rs`) see all 64 lanes; lanes past the counts store nothing and are off in ballots.

Limits:

- If there is no second translation (refused, or the container is gone or changed), the shader is logged as refused ("compute <hash> by thread counts") and the dispatch is dropped and logged once ("a dispatch of thread counts without a host compute pipeline"): run as groups it would write over other memory.
- A compute pipeline made of pieces (device method 0x218) cannot be translated again: the host put its container together, so the title holds it nowhere. None of the title's dispatches of thread counts is of one.
- The D3D12 host (Windows) still runs the counts as groups and logs that once. It needs the same translation.
- `ExecuteIndirect` has no flags argument, but a `DISPATCH_L2` signature (type 105) holds dispatch flags in its description (GDK reference; "ExecuteIndirect on the native host"). With 0x20 its counts are threads; such a signature is dropped and logged, not run. The title's pass 0, so their counts are groups.
- Other flag bits are ignored. `BAREMETAL_TRACE_DISPATCH_FLAGS=1` logs each flags value once, with its unknown bits.

Tests: `split_wave_tests::a_dispatch_of_thread_counts_starts_the_lanes_past_them_off`, `a_dispatch_of_thread_counts_in_32_lane_waves` and `a_whole_wave_sum_under_thread_counts_leaves_out_the_lanes_past_them` run our own programs on Metal (`baremetal-gpu`); `structure::tests::exec_on_entry_is_a_lane_mask_under_thread_counts` and `lower::tests::a_program_for_thread_counts_reads_the_count_of_each_dimension_with_lanes` need no GPU (`baremetal-shader`), nor do `pipeline::pieces_tests::a_compute_shader_is_translated_again_for_thread_counts` and `list::tests::dispatch_x_flags_say_when_the_counts_are_threads` (`baremetal-gpu`).

## Command buffers of at most N passes

macOS stops a command buffer that runs too long on the GPU (`kIOGPUCommandBufferCallbackErrorTimeout`). With the ray-traced passes running, a world submission of 72 to 80 passes ran 6 to 21 s on an M4 Pro and failed so again and again (13 time-outs in 600 s of one run), although none of its passes alone took more than 1.4 s when each was timed in a command buffer of its own. With `BAREMETAL_PASSES_PER_BUFFER=<n>`, `submit_passes` (`baremetal-metal`, `gfx.rs`) commits a submission's passes in command buffers of at most `n` passes. The default is 0, the whole submission in one command buffer as before: the split has only run on that one Mac. 1 is the safest value: with 8, three runs of 490 to 800 s had no time-out, but a later run with more of the world's passes running had one piece of 8 take 6.3 s and time out (11 time-outs in 339 s), while one pass per command buffer had no GPU error in 337 s. A slower GPU, or a heavier pass, may need fewer passes a piece than a faster one; the cost of 1 is more command buffers.

The earlier pieces are committed as they fill: each gets the submission's waits again (values already reached, since the host keeps unsatisfied waits on the CPU) and the heaps' residency sets again (`Metal::next_piece`): a residency set keeps its allocations resident only for the command buffers it is given to. A first version that attached them to the first piece alone faulted the GPU (`kIOGPUCommandBufferCallbackErrorPageFault`) in the world's later passes, the tiled cascade shadows and the final gather, 90 to 135 s into every run; it did not with every submission waited for on the CPU, and two runs of 307 and 339 s with the sets attached per piece had no fault; encoders stay in order across pieces through the order fence where it is in play, and through Metal's tracking otherwise.

What a submission owes if the GPU fails it (`Owed`: its bottom-of-pipe value writes, its fence signals, the queue's order event) is split among its pieces. Each piece owes the value writes of its own passes and ends by raising the submission's piece event to its number; the next piece waits for that value. The last piece owes the fence signals and the order event too. A piece the GPU fails pays its own share on the CPU, once (the writes, then the event), so the next piece still runs, the later pieces' writes and signals come from the GPU, and nothing is paid twice. Each piece is in flight on its own (`recover_lost` pays one Metal never reports on, which also lets the next piece go). Guess: a failed piece does not raise the piece event itself; if Metal did run that signal, the next piece could start before the CPU has written the failed piece's values. Tests: `owed_tests::a_long_submission_is_cut_into_command_buffers_of_at_most_n_passes`, `owed_tests::a_failed_earlier_piece_pays_its_own_writes_and_the_later_pieces_still_run` (the test drops the first piece's command buffer, as the GPU would fail it: no real GPU failure is made), `heap_set_tests::the_next_piece_of_a_split_submission_attaches_the_heaps_again`.

### The G-buffer's shards: a mesh program's first-lane read was each host wave's (#517)

With the world drawing, the G-buffer held long fans and sheets on every kind of mesh geometry
(characters, cars, buildings): some triangles right, others spread from a point. They were there
before lighting. The common G-buffer mesh programs are wave64 NGG groups of 128 threads, and their
threads are console lanes (`lane_index_at`), so each 32-lane host wave is half a console wave.
They take wave-wide values with `v_readfirstlane_b32` (7 to 10 per program), several from values
that differ per lane: meshlets packed several to a group give each lane its own meshlet's vertex
and primitive counts. That lowered to `waveReadLaneFirst`, the host wave's own first lane, so lanes
32 to 63 of each console wave read lane 32's value, not lane 0's, and built their vertices and
primitives from the wrong meshlet.

A wave64 mesh program's `v_readfirstlane_b32` now reads the console wave's first active lane where
every thread runs the block once (`once_blocks`): each host wave finds its own first lane on and
that lane's value, its lane 0 stores the value and its lane 1 whether any lane was on, and after a
group barrier every thread takes the lower half's value if it had a lane on, else the upper half's
(`mesh_first_lane`, `halves.rs`; the same exchange #302 proposes for compute). Elsewhere the read
stays per host wave. Cost: two group barriers and 4 bytes of group-shared memory per thread.
Test: `export_tests::a_wave64_mesh_programs_first_lane_read_is_its_console_waves`. Over the
21,579-shader corpus nothing is newly refused or newly translated, and the output of 6,959 vertex
(mesh) programs changes. On an M3 Max (Series X, preview `b3c1a1b0`, `BAREMETAL_GUESS_GRAPHICS=1`),
G-buffer dumps from 140 to 290 s show no fans, where every run before had them.

### The G-buffer's shards: a mesh program's first-lane read was each host wave's (#517)

With the world drawing, the G-buffer held long fans and sheets on every kind of mesh geometry
(characters, cars, buildings): some triangles right, others spread from a point. They were there
before lighting. The common G-buffer mesh programs are wave64 NGG groups of 128 threads, and their
threads are console lanes (`lane_index_at`), so each 32-lane host wave is half a console wave.
They take wave-wide values with `v_readfirstlane_b32` (7 to 10 per program), several from values
that differ per lane: meshlets packed several to a group give each lane its own meshlet's vertex
and primitive counts. That lowered to `waveReadLaneFirst`, the host wave's own first lane, so lanes
32 to 63 of each console wave read lane 32's value, not lane 0's, and built their vertices and
primitives from the wrong meshlet.

A wave64 mesh program's `v_readfirstlane_b32` now reads the console wave's first active lane where
every thread runs the block once (`once_blocks`): each host wave finds its own first lane on and
that lane's value, its lane 0 stores the value and its lane 1 whether any lane was on, and after a
group barrier every thread takes the lower half's value if it had a lane on, else the upper half's
(`mesh_first_lane`, `halves.rs`; the same exchange #302 proposes for compute). Elsewhere the read
stays per host wave. Cost: two group barriers and 4 bytes of group-shared memory per thread.
Test: `export_tests::a_wave64_mesh_programs_first_lane_read_is_its_console_waves`. Over the
21,579-shader corpus nothing is newly refused or newly translated, and the output of 6,959 vertex
(mesh) programs changes. On an M3 Max (Series X, preview `b3c1a1b0`, `BAREMETAL_GUESS_GRAPHICS=1`),
G-buffer dumps from 140 to 290 s show no fans, where every run before had them.

## Zero-count dispatches, draws and buffer blits

D3D12 treats zero-sized dispatches (`Dispatch`, `DispatchX` with thread counts), draws with zero
vertices/indices/instances/mesh groups, zero-width/height viewports, and zero-length buffer copies
or fills as no-ops, whereas Metal's validation layer asserts on `dispatchThreadgroups` with a zero
grid dimension, `fillBuffer`/`copyFromBuffer` with a zero byte length, and `drawPrimitives`/
`drawIndexedPrimitives` with `instanceCount == 0`. `NativeList` now skips recording empty direct
commands (after checking the bound pipeline), and `baremetal-metal` skips encoding zero-sized direct
dispatches, blits, draws and non-positive viewports (tests: `baremetal-metal`
`zero_sized_dispatch_and_blit_do_not_fail_validation` and `zero_count_draws_do_not_fail_validation`,
`baremetal-gpu` `native::tests::zero_count_commands_are_not_recorded_and_still_check_pipeline`).

## Described pipeline rectangle-list draws complete their outputs

The earlier fallback drew each three-corner described rectangle as one `Triangles` primitive.
It avoided the guessed pipeline's four-vertex strip convention, but covered only half of each
lighting tile. `Options::rect_list` now has a described-vertex path: after lowering, it replays
all control flow for console vertex IDs `3r`, `3r+1`, `3r+2`, with the original instance ID in
each evaluation. Exports are collected as SSA values through branches and loops. Six host
vertices select the original triangle and its completion. `emit::rect::complement` is shared
with `rectangle_gs` and emits both triangles with matching winding. Described lists use the
supplied p0 pivot, so the second triangle is `(p2, p1, p1 + p2 - p0)`, even after a transform
makes the parallelogram non-orthogonal. The geometry path retains its right-angle inference.
Every float output, including interpolants and all four position components, is completed;
integer outputs retain a stored corner as in the geometry
path. The export loop in `lower.rs` still computes values into `ready` before consecutive stores.

`glue::pipe` caches rectangle variants separately, including target formats, and requests the
vertex shader's existing `native_rect` cache only for described vertex stages. Ordinary draws
and mesh dispatches retain their own variants. `Topology::Rectangles` carries console counts
through `NativeList`. Metal expands direct records to `(count / 3 * 6, instances, first * 2,
first_instance)`. Its existing counted-indirect `gate` compute pass applies the identical
mapping to GPU-written records, with or without a count buffer, into private scratch buffers.
It preserves instance counts/base instances, suppresses records past the GPU count, and never
changes title records. Existing encoder fences and scratch-buffer hazard tracking order writers,
expansion and drawing. An incomplete trailing rectangle is omitted. Overflowing arguments or a
first vertex not divisible by three draw nothing; the vertex-ID tile convention starts at a
three-vertex boundary.

Vertex and instance IDs follow the existing ordinary-draw convention: `io::raise` maps console
v0/v3 to `Input::VertexId`/`Input::InstanceId`, and `lower::input` loads `SV_VertexID`/`SV_InstanceID`
directly, without adding either draw base. `gfx::encode_render` follows Apple's installed
`metal_irconverter_runtime.h` helpers: direct arrays pass first vertex as `vertexStart`, first
instance as `baseInstance`, and both in the converter's slot-4 draw arguments. Indirect draws
bind the same record for both consumers; counted draws use the gated record for both.

Offline conversion of the hand-assembled fixture with Metal Shader Converter 4.0b3 confirms
that both ordinary and rectangle shaders begin with `SV_VertexID = air.vertex_id - air.base_vertex`
and `SV_InstanceID = air.instance_id - air.base_instance`. Ordinary arrays starting at vertex 3
therefore expose IDs starting at 0. For rectangles, native IDs `2*first + j` become `j` after
subtracting `2*first`, and the replay uses `r = j / 6`, console IDs `3r..3r+2`. With first vertex 3,
Metal IDs 6..11 become replay IDs 0..5 and complete tile 0, exactly as ordinary IDs 0..2 describe
its first triangle. The original test's tile-1 expectation was wrong; no runtime change is
needed. Indexed ordinary controls use indices 0..5 and a nonzero base vertex: Metal adds the base,
then the converter removes it. Rectangle replay preserves the original instance input in all
three evaluations, so one instance with `first_instance = 1` still reads v3 = 0. These are facts
about the current host mapping, not claims about undocumented console draw-base registers.

Every rectangle argument set has the following expectation, for direct, indirect and accepted
counted-indirect draws alike. Ranges below are inclusive; complete tiles are the shader's `id / 3`.

| Console arguments | Expanded Metal arguments | Replay SV_VertexID | Complete tiles | Instance rows |
|---|---|---|---|---|
| `[6,1,0,0]` | `[12,1,0,0]` | 0..11 | 0, 1 | 0 |
| `[6,1,0,1]` | `[12,1,0,1]` | 0..11 | 0, 1 | 0 |
| `[4,2,3,0]` | `[6,2,6,0]` | 0..5 | 0 | 0, 1 |
| `[4,2,3,1]` | `[6,2,6,1]` | 0..5 | 0 | 0, 1 |
| `[5,1,0,1]` | `[6,1,0,1]` | 0..5 | 0 | 0 |

The last three cases discard their incomplete tail. The first two culling configurations retain
both triangles; the reversed back-face configuration retains none. With GPU count 1, record 0
uses the table above and record 1 (`[6,2,0,1]`) becomes all zeros. If that gate fails, its two tiles
and two rows paint outside every accepted case when visible. Changing only base instance would
redraw the same row and hide that failure. Both original argument records and the count stay
unchanged in title memory.

Guessed pipelines keep their fetched-attribute strip expansion. That mode reads three attributes
before executing the program and is only correct for affine vertex operations; it cannot complete
a vertex-ID-only shader. Described shader-pulled inputs are replayed with each console ID.
Ordinary stage-in attributes cannot be fetched for another vertex by a DXIL vertex invocation:
those rectangle variants were refused, and are now drawn as strip instances ("Described
rectangle lists with stage-in attributes" below). Indexed rectangles still need index fetching
and remain dropped.

### Described rectangle lists with stage-in attributes

A described vertex shader whose attributes come through the input layout (`POSITION`,
`TEXCOORD` and so on in its signature, fetched by Metal's stage-in function) cannot be replayed
for the two other corners in one invocation as a vertex-ID program can: the invocation has one
vertex's attributes. `Options::rect_list` now gives such a program the three corners the way a
guessed pipeline's rectangles get them, through the vertex descriptor
(`emit::rect::expand_stage_in`, `Module::rectangle_strip_values`):

- Every attribute the program reads is declared three times: as it is, and for corners 1 and 2
  with the corner in the top bits of the semantic index (`corner << RECT_CORNER_SHIFT | index`,
  shift 28). `Graphics::vertex_layout` (`state::rect_strip`) maps corner n to the same element n
  vertices further on, and steps every stream by instance with three times its stride: an
  instance is a rectangle. A layout with a per-instance element of its own is refused ("a
  rectangle list with per-instance vertex attributes").
- The whole program is evaluated three times (the same replay as the vertex-ID path, control
  flow included), copy n loading corner n's elements, with console vertex ID
  `3 * SV_InstanceID + n` (the converter's instance ID excludes the base instance, so IDs count
  from the draw's first vertex, as in ordinary draws) and console instance ID 0.
- Four host vertices, a triangle strip: the right-angle corner (opposite the longest
  `SV_Position.xy` side, the rule of `right_angle`; `v1` for ties and without a position),
  the next two corners in the list's order, and their sum less the first for every float output
  (an integer output keeps a stored corner). The strip's two triangles face as the list's
  triangle does, so culling is the list's. This path infers the corner rather than taking `p0`
  as the vertex-ID path does: a rectangle the title drew through a guessed pipeline stored top
  left, bottom left, bottom right ("Rectangle-list corners" above), the tiled lighting's are top
  left, bottom left, top right, and the corner opposite the longest side gives the rectangle's
  own fourth corner for both. In game, the Brightness calibration logo (`vertex f272259e344bd8d9`)
  stores top left, bottom left, bottom right (`(-0.2, 0.325)`, `(-0.2, -0.325)`, `(0.2, -0.325)`).
- The host draws them as it draws a guessed pipeline's rectangles: `Binding::rect_strip` (set
  in `Title::make_render` from the vertex shader's inputs) makes `glue::graphics_inner` choose
  `Topology::TriangleStrip`, a direct draw is `(4, vertices / 3, 0, first / 3)`, and an indirect
  one is `DrawCall::Rects`, whose record the backend's gate rewrites on the GPU.

Shortcuts, as in the guessed path: the title's instance count is not drawn (a direct draw
draws each rectangle once; an indirect record with an instance count other than 1 draws
nothing), and the stream's stride is the layout's extent, as for every described pipeline, not
the stride of the bound vertex buffer view.

Tests: `baremetal-shader` `emit::rect_tests::stage_in_rectangles_declare_three_corners_and_complete_their_outputs`;
`baremetal-gpu` `native::state::tests::a_described_rectangle_list_reads_three_corners_per_instance`,
`native::tests::rect_tests::stage_in_rectangle_lists_cover_their_rectangles_as_two_triangles_do`
(every pixel, right angle at each stored corner, against the same rectangles drawn as two
triangles each, culled faces included),
`stage_in_rectangle_lists_draw_from_a_first_vertex_and_from_gpu_records` and
`texture_tests::described_stage_in_rectangle_lists_are_drawn_as_strip_instances` (the draw the
list methods record). The programs are `baremetal_shader::native::synthetic::rect_vertex` and
`rect_pixel`. `baremetal translate --sets <file> <containers>` makes the host pipelines of
listed shader sets without the title (`native::offline`; the layout and targets are stand-ins).

### The page table in described graphics pipelines

A described vertex or pixel shader that reads title memory at an address it computes
(`HostShader::memory`) was refused ("reads title memory through the page table in a graphics
pipeline"): only compute, mesh and guessed pipelines were given the table. The draw path
already binds it for either stage of any translated pipeline (`NativeHost::prepare`:
`memory_args` for the vertex stage's argument block and again for the pixel stage's, the
table's buffer kept with the submission's `Prep`), so the refusal is lifted
(`shaders::gfx_page_table`). Tests: `native::tests::addr_tests::described_vertex_and_pixel_shaders_read_the_pool`
(both stages, and again after a remap) and
`a_page_table_lasts_until_the_gpu_ran_the_draw_submitted_with_it`
(`synthetic::memory_pair`).

Tests use shared hand-assembled programs in `baremetal-shader/tests/programs/rect.rs`, never game
instructions. `emit::rect_tests::vertex_id_rectangles_complete_position_and_interpolants` checks
that live output expressions contain the fourth-corner sum and difference. The CPU module test
`replay_keeps_loop_phis_conditional_exports_and_instance_ids` evaluates all six output vertices
across two sheared parallelograms and two instance IDs, with a loop and separate return paths.
`state_tests::vertex_id_rectangle_lists_cover_both_triangles_direct_and_indirect` checks every
pixel's coverage and UVs, instancing/base instance, nonzero first vertex, incomplete tails,
winding/culling, GPU-written arguments, counted suppression, and unchanged title records.
`state_tests::ordinary_vertex_and_instance_ids_exclude_draw_bases` uses every argument set above
with the same hand-assembled shader in ordinary direct, indexed, indirect and counted-indirect
draws, including first vertex/base vertex 3. It checks the supplied and absent complementary
halves of each tile against explicit expectations shared with the rectangle test.
`texture_tests::described_rectangle_lists_select_the_expanded_pipeline_direct_and_indirect`
checks described stream selection, separate cached variants, direct/indirect agreement, and
switching back to ordinary triangles. The revised GPU tests and lighting appearance still
need verification on a Metal device.

### Dual-source conversion on every render entry path

`RenderPipelineDesc::needs_dual_source` combines the explicit hint with `Blend::second_source`
from the blend states. Both vertex and mesh pipeline conversion use it, including asynchronous
compiles and diagnostic library dumps. This fixes direct backend callers such as
`state_tests::a_second_source_colour_blends`, which set Src1 factors but leave the hint false.
The converter's existing `IRCompilerSetDualSourceBlendingConfiguration` switch and distinct
library-cache key are reused. No DXIL output rewriting is added. The test now covers synchronous
and asynchronous creation, and the same pixel shader without Src1 factors remains an ordinary
conversion. GPU verification remains pending.

## Concurrent compute encoders and barrier-wave indirect gating (#129, #23)

Under `BAREMETAL_PASS_TIMING=1`, the large multi-dispatch world compute passes (`6a04b371a8e26853` + `7de0f9db96ddd295` at 335–821 dispatches, `0e45e59e93b736e4` + `d3d595d35a4ee7bb` at 106–742 dispatches, and `660814153af43185` + `caf96a3229145fa6` at 446–570 indirect dispatches) cost 12–34 ms a pass (~20–45 µs per dispatch, twenty times the 1.0–1.25 µs hardware floor). Splitting them with `BAREMETAL_PASS_TIMING_BY_PROGRAM=1` and `BAREMETAL_TRACE_INDIRECT_GPU=1` showed two backend causes:

1. `MTLCommandBuffer::computeCommandEncoder` and `MTLComputePassDescriptor::computePassDescriptor` both default to `MTLDispatchType::Serial`, which drains all GPU cores and flushes caches after every `dispatchThreadgroups` call — serializing hundreds of 1-threadgroup dispatches (and 71.5 %-empty indirect dispatches) that run concurrently on D3D12/Xbox until a barrier.
2. Because macOS command lists dropped `ResourceBarrier` (`0xd0`), enhanced `Barrier` (`0x490`) ordering, and console pipeline `sync`s (`0x418`/`0x420`), `encode_compute` gated every indirect compute record one by one (`encode_gate`: ~1,267 extra `[1, 1, 1]` dispatches and ~2,534 buffer barriers a world frame).

Command lists on macOS now record `Cmd::Barrier` through `with_plain_list` (without taking `TITLE`, and checking `l.fast` so barriers between warm `list_local` dispatches are never dropped by back-to-back deduplication) on `barrier` (`0xd0`, skipping `BEGIN_ONLY` split-barrier starts), `barrier_groups` (`0x490` global/buffer groups and texture barriers with `sync_before != 0`), and `sync` (`0x418`/`0x420` — **guess**: console pipeline sync slots order prior GPU work before subsequent dispatches). `NativeHost::execute` sets a barrier at each command-list boundary in a multi-list submission and propagates `barrier_before` onto `Dispatch` and `RenderPass` (carrying barriers across dropped commands while keeping multi-record `ExecuteIndirect` expansions `1..n` unsplit). `encode_compute` and `pass_timing::Samples::compute` open compute encoders with `MTLDispatchType::Concurrent` (`BAREMETAL_CONCURRENT_COMPUTE=0` restores `Serial`), partition active dispatches into barrier-free waves separated by `memoryBarrierWithScope(Buffers | Textures)`, batch all indirect records in each wave into one `[64, 1, 1]` `encode_gates_into` dispatch (`BAREMETAL_COMPUTE_BATCH_GATES=0` restores per-record gating; inline `setBytes` up to 4 KiB), and skip redundant pipeline, heap, and static-sampler binds.

Measured on an M5 Pro 48 GB, Series S, `1280x720` lit-world switches (`3926a6a4`, 220 s headless):

- `BAREMETAL_TRACE_FRAME_TIME=1` settled world `gpu`: **72.90 ms to 51.10 ms median** (**-21.80 ms/frame, -29.9 %**; mean 75.30 to 52.36 ms, p90 92.10 to 66.00 ms) on the matched 245-frame window, and **72.40 ms to 52.00 ms median** (-20.40 ms/frame, mean 74.88 to 52.95 ms) across all 468 settled world frames (`last frame` 1515 to 1770, `dispatches` 4,152 to 2,893/frame, `enc_gate` 1.00 to 0.40 ms, 0 GPU errors).
- `BAREMETAL_PASS_TIMING=1`: `6a04b371a8e26853` (>=500 dispatches) **12.78 to 2.60 ms/pass** (4.9x) and (368 dispatches) **3.53 to 0.56 ms/pass** (1.52 µs/dispatch); `0e45e59e93b736e4` (100–399 dispatches) **4.68 to 1.20 ms/pass** (3.9x); `660814153af43185` (525–570 indirect dispatches) **14.09 to <0.9 ms/pass** (>15x); `a1bf269d5b19f025` (36 dispatches) **3.57 to 1.91 ms/pass**. (`b0095eb50222e808`, 1 dispatch/frame inside the 11-dispatch `5e436c09d90ed218` pass, accounts for ~9.8 ms/frame via `synchronized.rs` `comm_waves` lowering and is a translator follow-up.)
- Inter-pass `BAREMETAL_FENCE_ON_BARRIER=1` experiment: two-wave fence lists raised pass-timing coverage to 100–107 % of command-buffer GPU time (1–7 % inter-pass overlap), but per-pass `newFence` + multi-fence `waitForFence` fan-out raised matched `gpu` from 51.10 to 53.10 ms because consecutive dispatches already merge into one `Pass::Compute`; single-fence encoder chaining remains the default.
- `BAREMETAL_TRACE_PASSES` (`skip=40, presents=2`): 0 `PASSFAIL` across 7,647 commands, matching non-zero coverage and channel means across `1280x720`, `853x480`, `426x240`, and `427x240` targets.
- Tests: `list::tests::barriers_and_syncs_mark_the_native_list_while_discard_and_split_begin_do_not`, `native::list_local::tests::warm_fast_path_dispatches_preserve_intervening_barriers`, `native::vertex_tests::barriers_propagate_to_dispatches_and_render_passes_without_splitting_multi_record_indirect`, `resources::barrier_free_indirect_compute_dispatches_batch_into_one_gate_and_barriers_split_producers`.

## Off-lock device descriptor creations, copies, and timer refresh (#182, #23)

Device descriptor writes (`CreatePlacedShaderResourceView` 0x230, `CreateConstantBufferView` 0x88, `CreateSampler*` 0x1e8, `CreatePlacedUnorderedAccessView` 0x238, and `CopyDescriptorsSimple` 0xc0) accounted for ~20,000 calls a world frame and 84% of title threads' `Mutex::lock` wait on `TITLE` (with another ~9% in `glue::start_timer`). #93's opt-in `BAREMETAL_MIRROR_DEFER` could not queue creations because re-reading a CPU staging slot at drain loses a placed texture once the title reuses that slot.

`descriptor::record` now captures both the 12-byte `[VIEW_TAG, i, generation]` record and `CreatedRealize` (`Nothing`, `Placed(address, res)`, or `Object(r)`) by value and passes them to `glue::mirror_created`, with `BAREMETAL_MIRROR_DEFER` on by default (`=0` restores eager locking):

- Non-heap creations with `CreatedRealize::Nothing` (~74% of world device descriptor calls: CBVs, samplers, and buffer views staged in CPU heaps outside `HEAPS`), non-heap sampler copies, and RTV/DSV copies (`kind` 2 or 3) return immediately without touching `DEFERRED` or `TITLE`.
- Remaining creations and copies push `DeferredOp` entries to `DEFERRED` (`HEAPS` is now an `RwLock`, `DEFERRED_ANY` is updated strictly inside `DEFERRED`'s lock, and `mirror_copied_ranges` reads freshly copied destination bytes via `read_unaligned` instead of `safe_read`). Every `TITLE` acquisition (`lock()` / `try_lock_kind()`, including `submit`, `with_list`, `resource_released`, `heap_released`, `fence_poll`, and `start_timer`) drains `DEFERRED` first in write order under a fresh `prep_scope`, realizing every captured `CreatedRealize` even if its staging slot was reused and skipping any heap-slot mirror or overwritten copy whose slot bytes no longer match `record` (`NativeHost::mirror_expected`, `slot_matches`).
- `start_timer` uses `try_lock_kind(Metric::HoldTimer)` unless `BAREMETAL_TIMER_NONBLOCK=0`; when `TITLE` is held while `TIMER_PENDING` is set, it sets `REFRESH_DUE` and `TitleGuard::drop` runs `refresh` right before unlocking `TITLE`.

Measured on `dev` (`d23b1864`, M5 Pro 48 GB, Series S, warm-cache A-B-A 180 s headless runs, settled world frames `draws >= 1500`, `wall < 600 ms`): median `device_mirror` drops from `658.45` to `4.20 ms`/frame (`-99.4%`), `lock_takes` from `18,716` to `361` (`-98.1%`), `hold_mirror` from `31.15` to `0.00 ms`, summed `lock_wait` from `750.20` to `376.15 ms` (`-49.9%`; `712.95` to `323.35 ms` in the last 64 frames), settled `wall` from `215.70 ms` (`4.64 fps`) to `177.60 ms` (`5.63 fps`), last-64 `wall` from `205.30 ms` (`4.87 fps`) to `153.15 ms` (`6.53 fps`), and `run-summary.sh --compare` `fps last` rises from `2.9` to `6.3 fps` (`+194` frames in 180 s), with `0` `Mutex::lock` samples under `descriptor::record`, `copy_simple`, and `start_timer` in a 20 s untraced world `sample`. Tests: `glue::creations_and_copies_while_the_title_is_held_queue_without_waiting_and_survive_staging_reuse`, `glue::overwriting_a_deferred_copy_with_a_placed_creation_skips_the_stale_copy_at_drain`, `glue::a_contended_timer_refresh_runs_when_the_current_holder_unlocks`.

## A split submission still pays its fence signals

Issue #10 asked to confirm that a refused submission still commits and signals. On the default path (one command buffer a submission) it does:

- A pass `submit_passes` cannot encode is dropped.
- The command buffer still commits, and its fence signals and order event are encoded after the passes that ran. Test: `tests/render.rs` `a_refused_pass_keeps_its_fence_signal_and_the_passes_after_it`.
- Title fences are safe in any case. `ID3D12CommandQueue::Signal` goes alone in a submission with no passes, and `Title::pump` keeps it for retry on any error.
- Empty draws, and draws with no render targets, are skipped, not refused. The host drops a draw with no colour or depth target unless its pipeline can run without attachments, and the backend drops a draw with zero counts (`empty_draw`).

Two holes were left on the split path (an old per-buffer pass switch; off by default, and `run-native.sh` does not set it):

- **The next piece cannot start.** If `next_piece` gets no command buffer, the passes from there on are lost. Their fills were paid after the last committed piece, but the fence signals and the queue's order event were not: those are encoded only by the last piece, which never existed. Every later command buffer of the queue then waits for the order value until `recover_lost` pays it 30 s later, and a fence's waiters wait until the title's watchdog. Now they are attached to the last committed piece's `Owed` with the fills, and paid from its completion handler after them (`Owed::attach_refund`, `pay_refund`): fills first, a release fence, then the events raised, never lowered. That is the console's order. Fills and events share one lock, so a payer never raises an event before the fills attached with it are written. A last committed piece that the GPU never reports on, or that was left at a stop, has no completion handler. Its recovery (`Owed::recover`, from `recover_lost` or the stop) now pays the refund too, and counts the piece as done, so a later attach pays at once. Before, refunded fills were not paid on that path either.
- **No piece event.** The piece event was made after the queue's order value was raised. If it could not be made, the submission returned as never committed with that value lost (the same 30 s wait). It is now made before anything else, so the failure touches no queue or fence state.

`Fence::encode_signal` failing on the committed path is retry-safe as it was: only a rewound or repeated fence needs a new event, its epoch is pushed only once the event exists, and the title queues its lone Signal again. Host policy, like the recoveries above: the console has no refused submissions. Tests (`victory-metal` `owed_tests`; both fail without the change):

- `a_piece_that_cannot_start_still_raises_the_fence_and_order_event`
- `a_split_submission_without_its_piece_event_leaves_the_queue_order_untouched`
- `recovery_pays_the_refund_of_pieces_that_never_started`

## Caps on direct draws and dispatches (#20)

A count past what any of the title's calls asks for is a garbage value: a record or argument the title left unfinished, or read at the wrong place. Metal runs whatever it is given, and a command buffer of billions of vertices or groups never ends. Every command behind it on the queue then times out. On a 16 GB Mac, the WindowServer waits on the GPU until its watchdog panics the kernel, and a process stopped in that state can keep about 14 to 20 GB wired.

Indirect records were already capped on the GPU by the gate (baremetal-metal `GATE`, "The most groups a record may ask for" in native-host.md's ExecuteIndirect section):

- a dispatch or mesh dispatch runs nothing past 2^22 groups in all;
- a draw draws nothing past 2^20 instances or 2^26 vertices (or indices) in all.

Direct calls had no cap. `NativeList` now applies the same limits when the call is recorded (`list::MAX_GROUPS`, `MAX_INSTANCES`, `MAX_VERTICES`) to:

- `Dispatch`, `DispatchX` with thread counts (the groups it rounds up to), and `DispatchMesh`;
- `DrawInstanced` and `DrawIndexedInstanced`.

A call past a cap records nothing, but still needs its pipeline set, as an empty call does. The first call of each kind is logged as "a direct call asks for more work than any of the title's should", with the counts it asked for. The stats line ("native draws so far") counts them all as `capped_dispatch`, `capped_draw` and `capped_mesh`. The products are taken in 128 bits, so three garbage words cannot overflow back under the cap.

Guess: no direct call of the title's comes near the caps. Its indirect records ask for 9,192 groups at most here, and a 3840 x 2160 compute pass of 8 x 8 groups is 129,600. If a run logs the line for a real call, raise the cap for that kind rather than removing it.

Tests (CPU only, the `Recording` backend: no GPU runs): `native::list::cap_tests`.

Not done here, still open in #20:

- **A translated loop with no iteration counter.** Every loop header gets one today (`LOOP_LIMIT`, 2^14 passes, `BAREMETAL_SHADER_LOOP_LIMIT`), so there is nothing to refuse yet.
- **The GPU tests in parallel.** `cargo test -p baremetal-gpu` with the default thread count hung a 16 GB M1 Pro's GPU in about a second (80 command queues), then the kernel panicked. Run them one at a time (`--test-threads=1`) on such a Mac until the tests share a device and queue or take a lock.

### The two wave votes used as branches on the default path (#2, 28 November)

The screen-lighting computes' two vote shapes (`s_bcnt1_i32_b64 sN, vcc` then `s_cbranch_scc0`; `s_and_b64 vcc, exec, sM` then `s_cbranch_vccz`) are refused on the fast path with "a cross-lane operation between host waves in divergent code". With the host's default forms (`BAREMETAL_PAIRED_WAVES` off), if-conversion above takes both. Value tests on Metal (`baremetal-gpu`, `split_wave_tests`, M5 Max), with the forms set explicitly so the environment cannot change them (`default_forms`):

* `the_vote_shapes_are_refused_on_the_fast_path_and_translated_by_default`: both shapes and the two variants below, in groups of 128 and 256 threads: refused with the forms off, translated with them on.
* Each shape in groups of two and four console waves, where the waves vote differently: a whole wave in the vote, one with lanes 0..35 (its halves count 32 and 4; both see 36), and waves with no lane, which skip.
* `the_vote_shapes_with_an_empty_lower_half_take_the_whole_waves_branch_on_the_default_path`: one wave's lanes all in its upper host half, voting 4 lanes, so its lower half alone counts 0. Inside the branch it reads lane 3 (lower half, EXEC off). A per-half vote would skip the read in the lower half. The upper half stores the whole wave's count plus lane 3's value.
* `the_vote_shapes_on_the_default_path_run_at_world_scale`: all four programs at 1 to 4,096 groups of 128 and 256 threads. Every count is right and finishes in about 8 ms a dispatch. The spinning barrier of #438 hung at 128 groups.

The paired-form tests of the same shapes are unchanged (they now share the bodies).

**Corpus** (a prologue run to the first world frame, 3,243 shaders, `--example sweep -j 4`, Series X).

| Forms | Translated | Refused | Timeouts |
|---|---|---|---|
| If-conversion, synchronized loops and communicating waves off | 3,072 | 165 | 6 |
| Default | 3,080 | 155 | 8 |
| Default, with the `ds_append` change | 3,081 | 155 | 7 |
| `BAREMETAL_PAIRED_WAVES=1` | 3,085 | 150 | 8 |

The timeouts are at 120 s. Two shaders (`216c04a7`, `eac03f28`) are a timeout in one sweep and a refusal in another: with `--timeout 900`, both refuse for a lane-mask join after about 108 s, so this is timing.

* With the forms off, 19 programs are refused with that message. By instruction count: 4 have 7,000 to 8,500, 6 have 2,600 to 3,700, 9 have under 900. Only those 4 are in the size range of the issue's 16 large programs (4,000 to 29,000 instructions), which came from other runs; this corpus does not hold all 16.
* With the forms on:
  * 8 translate (9 with the `ds_append` change, below): `00fc302d`, `08b62ac5`, `46130467`, `67a13ba4`, `ab95b63f`, `e265a835`, `e2a55bc9`, `facae4e1`. Two of the four largest are among them.
  * 4 reach "a title barrier not proved exactly once on every group path" (`607fa9c7`, `7675b795`, `898d9c1a`, `95d5d072`). These are cyclic title barriers, as in the round 3 report. The paired form refuses them too ("an s_barrier the console waves of a lockstep group may reach unevenly").
  * 5 move to refusals that belong to other open issues:
    * "a register joining a lane mask and data, read as data": `eee76bf6`, `22bac47e`;
    * descriptor fields read as numbers: `cea489b7`, `fa229615`, `7a9921fa`.

    The paired form translates all 5. Two of them are the other two of the four largest.
  * 2 kept the message, at a divergent `ds_append`: `3eb987c4`, `785aac59`. With the schedule taking it (below), `3eb987c4` translates, and `785aac59` is now tried by the schedule and refused there at 0x0 with "a register joining a lane mask and data, read as data". The paired form refuses it at the append.
* Default against paired (before the `ds_append` change): 5 more translated and no changed outputs. The paired form also translates `3eb987c4`.
* Neither switch makes a shader that translated with the forms off refuse or change its output.

**Why if-conversion was not tried.** `BAREMETAL_TRACE_CONSOLE_FLOW` now also says why (`predicate::ineligible`, `console if-conversion: not tried: <why>`). The reason is the first rule that fails: group size, a waterfall, the keep-lanes retry going first, an indirect branch, or the first instruction outside the proof and its offset.

**A divergent `ds_append` in the schedule.** Both programs above first go to the keep-lanes retry, which keeps the refusal. In the communicating schedule they stopped at a `ds_append` that some console waves skip. The schedule now takes `ds_append` and `ds_consume` (`predicate.rs`), also inside a loop (`785aac59` has its append in one, `3eb987c4` has no loop). The 64-lane form (`wide_append`) already takes a guard: the ballot counts only guarded lanes, the console wave's first guarded lane does the atomic once, and lanes outside it keep their register. It also meets both halves at exchanges, so it cannot run inside a guarded block (the generic LDS path there refused it as "a synchronized loop exchange inside an instruction guard"). It runs outside one, with the guard being wave reach and EXEC. Its order against the other LDS accesses is the LDS phase fences' (`lds_phase_barriers` fences before it as an atomic, and the next access fences itself). Its exchanges add barriers but never remove one.

* Values on Metal: `a_ds_append_some_console_waves_skip_counts_each_wave_once_on_the_default_path`. Append and consume, wave 0 skipping, wave 1 with lanes only in its upper half and later waves whole, in groups of 112 (a last wave of 48 lanes), 128, 256, 512 and 1,024 threads. Each wave gets one old value in all its lanes, and the waves' counts step the counter from its start without a gap, in whatever order they added. Lanes outside keep their value. It runs at 1 to 4,096 groups, about 5 ms a dispatch. Without the change the default path refuses it.
* In a loop: `a_ds_append_in_a_loop_of_different_trips_per_wave_counts_each_pass_once_on_the_default_path`. Each console wave loops as many times as its index (wave 0 not at all), by EXEC, and appends with its whole wave each pass. Each pass's old value marks one bit, `1 << (old / 64)`. In groups of 128, 256 and 384 threads, wave w holds w bits, no two waves share one, and together they are every pass. Lanes of one wave that loop different numbers of times are not tested. Limited to programs without a loop, the default path refuses it with this issue's message.
* Corpus: one more translated (`3eb987c4`), no regression and no changed output. `785aac59` has a new reason (above). Limited to programs without a loop, `785aac59` goes back to this issue's message, so its append is in a loop. `216c04a7` and `eac03f28` swap timeout and refusal again (timing, above). No shader in the corpus is refused with this issue's message on the default path now.

**In game** (three headless runs on `dev` code, Series X).

* The world loads at about 125 to 155 s. Enter is pressed every 3 s up to 300 s, or in the third run only up to 139 s.
* 5 of the 8 programs if-conversion translates bind at the first world frame in every run: `08b62ac5`, `46130467`, `ab95b63f`, `e2a55bc9`, `facae4e1`. The other 3 are not bound in these runs.
* `785aac59` is refused in game with this message. It is in the vote family: its refusal is at 0x288, and the `ds_append` that keeps it out of the fallback is at 0x8b4.
* There were no GPU errors.
* By that frame or a few after it, at least 32,768 pipelines had been put off in each run (the count is logged at powers of two) once its compile budget was spent (`pipe`, "pipelines put off for their translations"). Under `BAREMETAL_TRACE_TARGETS`, each of the bound programs has one "draws dropped" line across the frames that follow.
* The title stops presenting within about 20 frames of the first world frame in every run. That includes the run whose presses ended before the world loaded, so the presses are not the cause.
* A pass trace from the first world present (`BAREMETAL_TRACE_PASSES=<dir>,0,24`) recorded 26 submissions, all draws and clears, before presents stopped.

A fourth run with the `ds_append` change (Enter every 3 s up to 300 s, 360 s) bound the same 5 programs, refused `785aac59` for the lane-mask join rather than this message, refused nothing with this message, and had no GPU errors. `3eb987c4` is not used in that stretch of the game.

Not established: whether those programs run on any later dispatch, and whether the light targets become non-zero. That waits for a world that keeps presenting.

**After merging `dev` (28 November, the same 3,243 shaders, `--no-cache`).** `dev` 3,097 translated and 146 refused; this branch 3,098 and 145, with no timeouts in either. The only differences are `3eb987c4` (now translated) and `785aac59` (a new reason): no regression and no changed output. With the three forms off, the same 19 programs are refused with this issue's message. With the default forms:

* 12 translate: the 8 above, `3eb987c4`, and `cea489b7`, `fa229615`, `7a9921fa` (which `dev`'s descriptor work now takes).
* 3 are refused with "a register joining a lane mask and data, read as data": `22bac47e`, `eee76bf6`, `785aac59`. `eee76bf6` and `785aac59` are refused in game.
* 4 are refused with "a title barrier not proved exactly once on every group path": `607fa9c7`, `7675b795`, `898d9c1a`, `95d5d072`. `898d9c1a` is refused in game. The barrier-loop unrolling (`emit/unroll.rs`) takes none of them. In `607fa9c7` and `95d5d072`, the barrier loop's trip count is not a constant (or is over 8). `7675b795` and `898d9c1a` have no loop that ends in a back `s_cbranch_scc0`/`scc1`, which is the only loop the unrolling looks at.

No shader of this corpus is refused with this issue's message on the default path. The corpus does not hold all of the issue's 16 large programs, nor #1's four light-list programs (`0c028454`, `eae3498e`, `b8f3f797`, `191ecaed`). No open issue names either remaining message.

Two headless runs of the merged branch with the README's lit-world switches (`--console series-x`, 480 s and 600 s, `BAREMETAL_TRACE_PASSES`) never reached the world. Frames stalled behind Metal compiles after dev's prewarm (16,384 shaders before the title). After the second run, the machine's load average was 25 to 32 from other builds. Both the switches and the prewarm differ from the earlier runs, so the cause is not established. None of the 19 programs was registered, and neither run had a GPU error. The light-target check is still not done. A run on an idle machine (or windowed, as #1's check was) is the next step.

**VCC_HI of a 32-lane program, read before any write (29 November).** A 32-lane program's VCC is VCC_LO alone, and the console compiler allocates VCC_HI (s107) as one more general SGPR (spilled with `v_writelane_b32`, used as a scalar operand). The hardware does not initialize it at launch. `Lower::inputs` already read the general SGPRs above a compute program's initialized ones (s0 to s105) as zero when the paths only seem to reach a read before a write, but it kept s106 and s107 aside as VCC. So two lighting programs were refused as "a hardware SGPR input": `64cdd17cf0656202` reaches `s_bitcmp0_b32 vcc_hi, 8` from a path that skips the `s_buffer_load_dword vcc_hi`, and that path sets `s44 = 0` so that `s_and_b32 s44, s44, exec_lo; s_cbranch_scc0` always branches past the read. In `111db6cab0a908bf` the stale VCC_HI joins a written one through exec-masked if/else arms down to `s_nand_b32 s83, vcc_hi, exec_lo`. Now s107 of a 32-lane program reads zero like the other general SGPRs (not a guess: no correct program depends on a register the hardware leaves as the last wave left it). VCC_LO (a lane mask) and the VCC_HI of a 64-lane program are still refused. Sweep (`BAREMETAL_PAIRED_WAVES=1 BAREMETAL_STALE_JOINS=1`, against `d0619db5`): of the 333 lighting programs, 7 more translate (299 to 306), with no output changed and no regression. Of the 35 programs the lit world binds and refuses, both translate; nothing else comes up refused next. On `dev` (`BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`, no stale joins), the 333 lighting programs keep 147 translated: the 5 refused as "a hardware SGPR input" (`1d0e07258604cab6`, `3b49a7b89d9ee933`, `60c458117eb08b9f`, `b7b388ca6f225294`, `eb12fcb1ed428833`) are now refused next as "a descriptor read only as data", and the two programs above are refused earlier for their descriptors there; no output changed, no regression, and the 55 refused-world programs do not change. Test: `mask_tests::a_wave32_program_reads_vcc_hi_before_writing_it_as_zero`, which also checks that storing s107 read before any write lowers to the same DXIL as storing 0.

**Selects and carry-ins on constant lane sets (29 November).** Three of the world's refused compute programs were refused as "a carry-in from an untracked mask" (5fd877ee998f6c60, d1ebbffa7c533040) and "a lane-mask join of an untracked mask: data whose high dword is not known" (5f8b2e3b4d8e5faa) before the lane-mask swap fix (#157, "A swap of a lane mask and data by three `s_xor_b64`" below). With that fix all three translate, but not correctly. The first two rank equal keys inside the wave. For each candidate lane they do a `v_cmp_eq` of the keys, an `s_and_b32` with a constant (`-2`, ...) feeding a `v_cndmask_b32`, and a `v_add_co_ci_u32` whose carry-in is a constant SGPR or pair (`s_mov_b32 s10, -4`, `s_brev_b32`, `s_bfm_b32`: the lanes above it). There were two faults. First, the carry-in looked its mask up only among the masks made from EXEC and compares (`Structured::masks`), not among the constants (`Structured::other`) as `v_cndmask_b32` does. Second, such a mask is no branch guard, so console lanes came only on a second pass, once "a constant lane mask" reached an effect. In these programs the result reaches the store only through an else section's guarded write (`s_andn2_b32 exec_lo, -1, exec_lo; v_mov_b32 v14, 0`). `Lower::write_placed` keeps a value with no DXIL form as 0 for the lanes outside the guard, so nothing was refused and the lanes that ran the ranking stored with 0 instead of their rank. Now the carry-in also reads `other`, and a select or carry-in whose mask holds a constant or opaque atom asks for console lanes on the first pass (`selects_by_lane_set`, next to `reads_mask_as_data`). Sweeps (`BAREMETAL_PAIRED_WAVES=1 BAREMETAL_STALE_JOINS=1`): the 333 lighting containers are identical, with no output changed. Of the world's 55 dumped refused-world containers, 0 regressions and 2 outputs changed: 5fd877ee998f6c60 and d1ebbffa7c533040, now computed per console lane (with the carry-in change alone their output is the old one). Test: `gfx_refusal_tests::a_select_and_a_carry_in_on_constant_lane_sets_take_each_lanes_bit`. **Not fixed:** 5f8b2e3b4d8e5faa (64 lanes, paired waves) has the same silent 0 for another value. Inside a branch, `s_and_b64 s[12:13], s[12:13], exec` and then `s_cselect_b32` are "a cross-lane operation between host waves in divergent code"; the value they feed reaches an else section's guarded write and is kept as 0. Its output did not change and is not to be trusted. The general fault is that a guarded write keeps a missing value as 0, so a later read by those lanes is not refused. It is left in `write_placed`: making it refuse would also refuse programs whose kept lanes never read the value, and how many there are has not been measured.

**Two wave64 masks sharing a low dword (29 November).** `Structured::masks` and `Structured::other`, which the lowering reads at a select or carry-in, are keyed by the mask's low dword alone. In a 64-lane program two pairs can share it: `s_mov_b32 s11, ..` between two reads of `s[10:11]` gives a second mask with the same low dword and another high dword, and both uses took whichever mask was entered last, so lanes 32 to 63 of one of them were wrong without a refusal. Now a low dword whose pairs hold different masks is left out of both tables when `Structured` is built (`paired_masks` keeps the exact pairs), and its uses are refused as "an untracked mask". Sweeps (`BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`, against `30b3789f`, with the change above): the 333 lighting containers are identical (147 translated, no output changed); of the 55 refused-world containers, 0 regressions, 0 newly translated, and 2 outputs changed, 5fd877ee998f6c60 and d1ebbffa7c533040, both from the change above (they already translated on `dev`, with 0 for the ranking lanes). No container of either corpus that translates reads such a low dword, so the removal changes nothing there yet. Test: `gfx_refusal_tests::two_wave64_masks_sharing_a_low_dword_are_not_taken_for_each_other` (fails without the fix). It also caught a test program of ours: `split_wave_tests::a_wave64_prefix_sum_whose_rows_s_bitreplicate_and_s_bfm_select_runs` read lane 31 into `s9`, the high dword of the EXEC it had saved in `s[8:9]`, then restored EXEC from `s[8:9]`. The console then keeps lanes 32 to 63 only where the sum read (528) has a bit, but the lookup by low dword gave the saved mask and every lane stored. With the fix that restore is refused ("a lane mask read as data"); the test now reads into `s10`, with the same output as on `dev`, and checks that the `s9` form is refused.

**An opaque wave64 mask read with another high dword (#236).** The check above compares the masks of a low dword's pairs. An opaque mask (one the pass can't see into: loaded, or built from scalars) is an `Atom::Opaque` of its low dword alone, and it lowers with that low dword's own high dword (`structure::pair_high`: the next register of the instruction, input or phi that gives it; the `s_addc_u32`/`s_subb_u32` of a 64-bit add or sub; else the high dword every 2-dword operand reading it reads with it). So after `s_load_dwordx2 s[10:11]` and `s_mov_b32 s11, 0`, a select of `s[10:11]` gave console lanes 32 to 63 the loaded bits where the console gives 0. The same went for that pair as EXEC (`s_and_saveexec_b64`) or in a mask built from it, which the tables don't key. Now a wave64 pair whose high dword isn't the one `pair_high` finds (or for which it finds none) is an `Atom::Split`, which lowers as a refusal wherever the mask is used ("an opaque lane mask read with another high dword than its own"). `lower` calls the same `pair_high`, so the two can't drift apart. A low dword written alone (`s_bitset1_b32 s2` on a copied pair) and read with one high dword still lowers as before. Test: `mask_tests::an_opaque_mask_with_a_high_dword_written_apart_is_refused` (a select of a loaded pair, a select of a 64-bit add, EXEC from a loaded pair, a mask built from a loaded pair, a low dword written alone and read with two highs; all ten cases translate on `dev` and are refused here; the programs without the `s_mov_b32` still translate). Swept on the kept corpus (21,598 containers, against `dev` 61034a05): 0 regressions, 0 newly translated, 0 changed outputs, and 2 already refused programs (`0044833ae66f6413`, `3086c38965b5005e`) now give this reason instead of "a lane mask read as data". So two programs of the title read such a pair; both were refused before.

## Indexed rectangle lists of one rectangle (#13)

The host drew no indexed rectangle list (topology 17). Indexed expansion needs the three indices
of each rectangle, and a strip's vertex program only has a vertex ID. `BAREMETAL_TRACE_RECTS=1`
named the ones a world run still dropped (369 in a 480 s run, 128 of them in world frames):
one vertex and pixel program pair. Every draw was an `ExecuteIndirect` of one record: 4 indices,
0 to 1,620 instances, first index 0, base vertex 0. The bound index buffer held 8 bytes, the
16-bit indices `[0, 1, 2, 3]`. The vertex program reads its stage-in corner attribute and picks
its tile from a buffer by its instance ID. It never reads its vertex ID.

Such a draw is instances of the index buffer's one rectangle. When the bound index buffer holds 3
to 5 indices counting up from 0 (`glue::one_rect_indices`), the host makes the strip pipeline's
one-rectangle variant (`Graphics::one_rect`). Its vertex streams use Metal's constant step
function, so every instance reads the same three corners, and the instance ID is the console's.
A direct draw becomes `(4, instances, 0, first instance)`. An indirect record goes to the gate as
`DrawCall::InstancedRect` (kind 5), which writes the same words from the record on the GPU.

* A record of more than one rectangle (over 5 indices), or one that does not start at vertex 0
  (first index plus base vertex), draws nothing. The host cannot index such a draw, and the
  record is only known on the GPU. A direct draw like that is still dropped.
* Guess: an index buffer that holds anything else stays dropped. Drawing it would need the
  vertex program to read its indices.
* Shortcut: the one-rectangle variant's console vertex IDs are still the strip's,
  `3 * instance + corner`. The title's program of these draws does not read them.
* Guessed pipelines too (#14): a program that fetches its corners from the vertex buffer itself
  (no input layout) gets a guessed state whose streams are the bound strides times three, one
  rectangle an instance. Until #14 the one-rectangle variant made only a described strip's
  streams constant, so a guessed one still read instance `i`'s corners 60 bytes further along,
  past the buffer's one rectangle: parallelograms and triangles of junk corners, drawn tile by
  tile. In the prison walk this was the tiled draw (vertex `7cfab2bc54b2fc59`, records
  `[4, N, 0, 0, 0]`) that blends a half-resolution texture into HDR: the "blocks" of old content.

## Gates of a pass together (#23)

Every `ExecuteIndirect` record goes through a gate before it runs (docs/native-host.md, "ExecuteIndirect").
A pass's gates write into one buffer, a record every 40 bytes (`Metal::gate_buffer`), and a render pass's
records are all gated by one dispatch of a thread a record (`Metal::encode_gates`, kernel `gates`): it reads a
table of the count words' and the records' GPU addresses, so the pass names their buffers and binds none. A
compute pass's records are still gated one by one, each just before its dispatch: an earlier dispatch of the
pass may write a later one's record. A world frame gates about 4,700 records, nearly all of them mesh draws;
while each had a buffer and a dispatch of its own, the gates were 13.3 ms of a frame's 25.2 ms of encoding
under the host lock (2.8 us a record, most of it the buffer); they are 1.0 ms of 12.0 ms now.

## A held wait is broken after `BAREMETAL_HOLD_LIMIT`

Issue #10: windowed runs (M1 Max 64 GB and M3 Max 36 GB, Series X) die entering the intro
mission, at frames 799 and 807 on the M1 Max. The GPU stops reporting on a command buffer
(`never reported on by the GPU`). Queues stay held behind fences 4 to 5 signals behind, and audio
drops to 0. About 25 to 30 s later the title stops itself: it writes to address 0 at
`image+0x23cf683`. Its crash reporter then faults at `image+0x55e56f8`. Windowed runs on an M5 Max
(2026-11-28, `dev`) show the same holds without the crash: a barrier word read `now Some(0)` for
7 s with 15 segments queued behind it, and fences one to four signals behind. Nothing on the macOS
path broke a held wait: the Windows path's 10 s valve (`queue.rs`) was never ported, and
`recover_lost` pays a lost command buffer only 30 s after it was committed, by when the title's
watchdog may have fired.

Now: `Held` notes when a queue head is first found held (`hold.rs`; before, only when an item was
pushed, which counts the time it waited behind other held work). `Title::pump` breaks every head
held for `BAREMETAL_HOLD_LIMIT` seconds before testing the queues (off unless set):

- A segment's waits are dropped, so it runs at once.
- A fence wait is popped.
- A Signal or present is never broken: it is retried, and dropping it would lose a signal.

Each break is logged as an error, with what held the head and its value now. `Stats::broken`
counts the breaks. A title fence left behind by a command buffer the GPU never reports on is not
a queue head, so no break raises it. Raising it is still left to `recover_lost`, 30 s after the
commit; only the queues held behind it go on. So whether the break keeps a run past the title's
watchdog is not shown. `stuck()` (the `pending queue work or incomplete fence` warning) times heads
the same way and names fence-wait heads (`fence <key> wait for <value>, GPU at <reached>`), where
they used to show `waits []`.

The switches:

- `BAREMETAL_TRACE_HOLD=1`: on macOS, logs each queue head the moment it is first found held and the moment it goes on, at info level: `hold: queue <q> held on value wait ["<address> cmp <D3D12 comparison> ref <reference> mask <mask> now <current value>"]` (only the waits that do not hold), `hold: queue <q> held on fence <title fence> wait for <value>, GPU at <reached>`, then `hold: queue <q> released after <time> (...)`. A signal or present not queued yet (a present waiting for a drawable, which happens most frames, or a signal the backend refused) is logged only at its release, and only when it was held for 1 s or more (`... released after <time> (a signal or present not queued yet)`). Tells apart the two ways a run stalls (#10): a queue held on a value wait or a fence wait that never comes (a `held` line with no `released`), against a stall where nothing is held. Each head is reported once however many pumps find it held, so a steady run logs a pair of lines per held head.
- `BAREMETAL_HOLD_LIMIT=<seconds>`: on macOS, a queue head held this long has its wait broken, as a last resort for a run that is stuck. Off by default (unset, `0` or not a number: nothing is broken); why it is not on is below. Read when the title's device is made. Each break is an error line, `a held wait was broken after <time> (last resort, BAREMETAL_HOLD_LIMIT): queue <q>, <n> held, <what held it>`.

Host policy, not console behaviour: a console wait is never broken. A broken wait lets work run
before what it waited for, so its results may be wrong for a frame.

Why it is off by default: two 600 s headless runs into a world load on the same build (M5 Max
64 GB, Series X, 2026-11-28) went differently.

- With the break off, waits that went on by themselves were held for up to 29.6 s, while the
  GPU fell several signals behind during the load. Frames kept coming, slowly (4,345 to 4,719).
- With `BAREMETAL_HOLD_LIMIT=20`, the break fired on such a wait. It waited for a barrier word to
  reach 4347 while the word read 4346, written by work the GPU had been behind on for 24 s. The
  GPU caught up 2 s later, then the title submitted nothing more and drew no frame for the last
  five minutes.

That is one run each, but slow waits are as long as the title's own watchdog (25 to 30 s, from
the #404 reports, not from reading the title), so no limit under the watchdog is safe for every
run. Set it by hand for a run that stalls for good. Tests:

- `hold::tests::a_head_queued_behind_others_is_timed_from_when_it_is_held`
- `hold::tests::the_break_releases_an_old_value_wait_and_an_old_fence_wait`
- `hold::tests::pumped_reports_each_hold_and_release_once`
- `hold::tests::a_head_that_runs_at_once_reports_no_hold`
- `title::timer_cpu_tests::a_wait_nothing_satisfies_is_broken_after_the_limit`
- `title::timer_cpu_tests::the_hold_limit_is_off_unless_set`

Which command buffer the GPU never finishes is still open (#10).

#### `BAREMETAL_TRACE_RECORDS`: indirect work as the GPU has it at the dispatch

`BAREMETAL_TRACE_RECORDS=<hash>[,<hash>...]` (or `1` for every compute program; off unless set;
`native::rec_trace`): for each indirect compute dispatch, including those the host drops for
want of a host pipeline, the host copies the first record (3 dwords) and the count dword, if
there is one, on the GPU in queue order right before the dispatch. It reads them back two
presents later and counts by program and state (`ran` or `dropped`): runs, runs with no groups,
groups (a count of 0 makes none). Every 64 presents one line `BAREMETAL_TRACE_RECORDS at present
<n>: <hash> <state> runs N zero N groups N | ...`, largest first (160 at most). Records read when
the frame is done (`BAREMETAL_TRACE_INDIRECT_GPU`, the flow trace) miss what the title writes
again or clears later in the frame. This title clears its tiled-lighting records within the
frame, so only this trace gives their group counts. Shortcut: only the first record of a
dispatch is counted. The copies' texture starts filled with `0xFFFF_FFFF`, and a frame is read only
once none of its rows still holds that: the GPU can run seconds behind presents (a world load), and
a row read before its copy ran used to count as no groups. A frame still unwritten 120 presents
later counts those rows as `unread`; dispatches past 2,048 in a frame are counted as `over_cap`.
The line goes to the run log (`tracing`). Test: `rec_trace::tests::a_record_makes_its_groups_unless_its_count_is_zero`.

What it showed, before rows were checked for being written (so a 0 there may be a row read too
early; to measure again) on the path with console compute pipelines (`BAREMETAL_CONSOLE_COMPUTE=1`, 330 s,
2026-11-29): of about 235 dropped compute programs, four had work. `898d9c1a5605ad81` had
754,883 groups in 888 runs; `0c565c326d2764ae` and `20db23d0b37f4e9e` had 92,810 and 63,675;
`6b9a7a8c152de2d7` had 35,412. 85 of the 86 refused tiled-lighting variants that write the
427x240 lighting targets had 0 groups in that scene.

## Mesh pipeline preparation outside the recording locks (#202)

Direct and indirect mesh recording queue the first Metal mesh pipeline compile during pipeline
lookup. The caller waits for the worker's completion signal with neither the title lock nor
the list lock held, using the original compile budget. It then reacquires both locks, checks
the current list state and picks up the result through the ordinary cache path. A lookup for
the same pipeline and targets can collect the request even if the frame's admission budget has
since expired. If the result is still pending, the existing policy defers the dispatch.
Repeated lookups of an already queued compile still poll without waiting. Cold mesh/pixel
linking for a described pipeline also runs after both locks are released when the frame has
budget left. The in-memory result, including a refusal, is keyed by the immutable digests of
the two shader containers. Recording resumes against the current pipeline and targets.

## ExecuteIndirect on the native host

The prologue world load (frame ~2112) is the first place the title uses `ExecuteIndirect`. It creates five command signatures, each with one argument and no count buffer, and passes `max` 1 every time:

| Stride | Argument type | Record | Native host |
|---|---|---|---|
| 12 | 2, `DISPATCH` | `D3D12_DISPATCH_ARGUMENTS`: three group counts | `dispatchThreadgroupsWithIndirectBuffer` |
| 12 | 105, console `DISPATCH_L2` (`DISPATCH_SINGLE`) | three group counts (GDK reference, below) | as `DISPATCH`, unless its flags make them thread counts |
| 16 | 0, `DRAW` | `D3D12_DRAW_ARGUMENTS` | `drawPrimitives:indirectBuffer:` |
| 20 | 1, `DRAW_INDEXED` | `D3D12_DRAW_INDEXED_ARGUMENTS` | `drawIndexedPrimitives:...indirectBuffer:` |
| 12 | 10, `DISPATCH_MESH` | `D3D12_DISPATCH_MESH_ARGUMENTS`: three group counts | `drawMeshThreadgroupsWithIndirectBuffer` when its mesh pipeline is available (a described mesh stage of a stream pipeline, or a guessed mesh pipeline) |

The words the log prints after a plain dispatch's type (`[2, 1, 0, 0]`) are not part of its argument description; only root-constant, view and vertex-buffer arguments use them, and `DISPATCH_L2`, whose first word is its dispatch flags (0 in `[105, 0, 60000, 0]`; the 60000 is past its description).

How it runs (`signature::command`, `native::glue::execute_indirect`): each of the `max` records becomes one draw or dispatch command whose counts are the title address `arguments + offset + i * stride`. At submission that address is resolved to its pool buffer like any other (`NativeHost::resolve`), and Metal reads the record on the GPU when the command runs, so records a culling pass writes earlier in the same submission are honoured, and nothing is copied on the CPU. D3D12's draw, indexed-draw and dispatch records are word for word Metal's `MTLDrawPrimitivesIndirectArguments`, `MTLDrawIndexedPrimitivesIndirectArguments` and `MTLDispatchThreadgroupsIndirectArguments`, and Metal's base vertex and base instance semantics are D3D12's (Metal adds the base instance to `instance_id` and D3D12 does not add it to `SV_InstanceID`; the converted shader corrects for that from the draw arguments it reads, below). The converted vertex shader reads the draw's own arguments from buffer 4 (`IRRuntimeDrawParams`), so an indirect draw binds the record itself there, which is what the converter runtime's indirect `IRRuntimeDrawPrimitives` does; direct draws keep writing their counts with `setVertexBytes`. An indexed record's start index counts from the bound index buffer's address. GPU tests: `baremetal-metal` `indirect_draws_read_their_records_from_title_memory` and `indirect_dispatch_reads_its_group_counts_from_title_memory`, and `baremetal-gpu` `an_indirect_dispatch_reads_a_record_written_earlier_on_the_gpu`.

Recorded as one command (2026-11-28). The title lock trace counted ~387 executions a second in a world, ~0.3 ms each, all under the `TITLE` lock. Recording each record as its own command copied the whole list state (root arguments, targets, vertex buffers) per record, and the submission then prepared each one again (root tables mirrored, arguments translated). Now an execution is one command (`NativeList::indirect_records`) holding the first record's address, the stride and `max`. At submission the host prepares it once and expands it into `max` draws or dispatches (`NativeHost::more_records`): the same preparation, each record's own address resolved, and the count index `i` for record `i`. The GPU work is the same: one draw or dispatch per record, in order, each gated by the count as before. If record 0's address cannot be resolved the whole execution is dropped (before, only that record was); a later record that cannot be resolved is dropped alone. Tests compare the batched path with the per-record one for several record shapes: `baremetal-gpu` `batched_indirect_dispatches_write_what_one_by_one_ones_do` (strides 12 and 16, no count and counts 0 to 4), `batched_indirect_mesh_dispatches_draw_what_one_by_one_ones_do` and `batched_indirect_rectangle_lists_draw_what_one_by_one_ones_do`.

A count buffer runs too. D3D12 runs `min(count, max)` records, the count read on the GPU when the work runs. Each record still becomes one command, which also names the count's title address and its own index `i` (`NativeList::dispatch_indirect_counted`, `draw_indirect_counted`). Before it runs, `baremetal-metal` encodes a one-thread kernel (`gfx.rs`, `GATE`) that copies the record into a small buffer of its own (Metal-tracked, so what reads it waits for the write), or writes zeros there when `i` is not below the count; the indirect command then reads that buffer. A zeroed record dispatches no groups and draws no vertices. Dispatches are gated in their own compute encoder, between memory barriers, each just before it runs (an earlier dispatch of the pass may write a later one's record); draws in a compute pass encoded just before their render pass, ordered with the rest by the same fence. A pass's gates share one buffer, and a render pass's records one dispatch ("Gates of a pass together", in this file). So a count written earlier in the same submission (a culling pass) is honoured, and the CPU never reads it. Tests: `baremetal-metal` `a_count_buffer_limits_the_indirect_draws_that_run` and `a_count_buffer_limits_the_indirect_dispatches_that_run`, `baremetal-gpu` `a_count_written_earlier_on_the_gpu_limits_the_indirect_dispatches`. An indirect command buffer was the other choice; the converted shaders' argument-buffer bindings make encoding them there larger than a gate per record.

The most groups a record may ask for. Metal runs whatever counts an indirect buffer holds. In a world run (Series S, 2026-11-27) the record of one plain dispatch (type 2, compute `0af6bb55602abf70`, 8 x 4 lanes a group) held `[510, 1182027346, 1314076063]` when the GPU read it: the first word written on the GPU earlier in the submission, the other two left over (float bits; the record is in memory the title reuses). That command buffer never ended, Metal never reported on it, and every command buffer behind it on its queue failed: this was the stop that ended world runs after two to four minutes (#7). So every indirect dispatch goes through the gate, counted or not, and so does every indirect mesh dispatch; a record that asks for more than 2^22 groups in all (4,194,304) runs nothing. That limit is a guard of ours, not a console rule: it is D3D12's most for `DispatchMesh`, and far above what the title's records ask for (9,192 groups at most in these runs). It is not D3D12's 65,535 groups a dimension for a plain dispatch: other ports of this title report records of 67,440 to 115,200 x 1 x 1 on 2560x1440 targets (eight groups a tile; not measured here), and the D3D12 runtime neither drops nor clamps an oversized dispatch. Guess: on the console the record never holds such counts when the dispatch runs. Here it does because its writer is refused: compute `eee76bf6265f33bb` (16 x 16 lanes a group, 64-lane waves) begins by storing `[0, 1, 1]` (`buffer_store_dwordx3`) in 25 dispatch records 32 bytes apart, the ones the ray-traced passes run from (`0af6bb55602abf70`, `52f01bcb9deb1536`, `67662685792cf604`, `caa50df725bcb2cb`, 8 x 4 lanes a group), and is dropped ("a cross-lane operation between host waves in divergent code"). So those records keep what their memory held: zeros most frames (`[n, 0, 0]`: the pass does not run at all), leftovers when the title reuses the memory. `BAREMETAL_TRACE_RECORD_WRITERS=<those four hashes>` lists 88 compute programs that hold the records' buffer for unordered access, 13 of them dropped (nine for that reason). Indirect draws are gated too, counted or not: a record of more than 2^20 instances, or of more than 2^26 vertices (or indices) in all, draws nothing. In a world run on the 2026-11-28 preview (M5 Pro, Series S, `BAREMETAL_PASSES_PER_BUFFER=1`, `BAREMETAL_TRACE_COMMITS=1`) the one pass committed and never done was a render pass of one indirect draw (vertex `6adfc332b21374b3`, pixel `5d62a6c8f962e840`) whose record the GPU read as `[3, 864026624, 0, 0]`: three vertices, 864,026,624 instances (0x33800000, the float bits another record of that run held in its y and z). The GPU stayed at 100 % for it; the waits behind it timed out 5 s apart; the stop on SIGTERM waited its 23 s and left with 9 command buffers still in flight (`in_flight=15 left=9`), the kernel restarted the GPU 13 s later, and the driver kept 18.75 GB until a reboot. So a stop cannot give the memory back while the GPU still runs work that does not end; only not starting that work does. Guess: the limits are ours, no draw of the title's comes near them (D3D12 has none). Which program should have written the instance count is not known. Tests: `baremetal-metal` `an_indirect_dispatch_past_the_most_groups_runs_nothing` and `an_indirect_draw_past_the_most_instances_draws_nothing`, `baremetal-gpu` `an_indirect_mesh_dispatch_past_the_most_groups_draws_nothing`.

The type-105 records are not the ones that held leftovers: the first three of each pipeline held `[0, 0, 0]`, then `[0, 1, 1]` in title memory (`BAREMETAL_TRACE_DISPATCH_FLAGS=1`), three words, as the record of `DISPATCH_L2` is (below).

Still dropped, logged once per signature ("indirect execution dropped"), except rectangle lists, logged once as "native host drops work: an indirect rectangle-list draw":

- Signatures with more than one argument: root constants, root views, vertex or index buffers changed per record. Their values are per record in GPU memory, so they cannot be read on the CPU at submission time. None seen yet.
- Mesh dispatches whose pipeline is undecoded, fails translation/conversion, or exceeds the output-storage limit (native-host.md, "Mesh programs over Metal's output limit").
- Mesh dispatches (type 10) under a pipeline that is not a mesh pipeline, and draws of a mesh pipeline ("a mesh dispatch of a vertex pipeline", "a draw of a mesh pipeline"). A guessed pipeline whose vertex program exports primitives is a mesh pipeline (native-host.md, "Guessed graphics pipelines"); its type-10 records run as `drawMeshThreadgroupsWithIndirectBuffer`, counted ones gated like the rest. Test: `baremetal-gpu` `a_counted_indirect_mesh_dispatch_runs_only_the_records_below_the_count`.
- Indirect draws of guessed rectangle strips and indexed rectangle lists (topology 17) remain dropped. Described non-indexed rectangles now expand GPU records and shader outputs (native-host.md, "Described pipeline rectangle-list draws complete their outputs"). The older guessed path draws instances of four vertices and still needs its own count mapping. The title's indexed signature (stride 20) is one (run 1 dropped it on this path, the only one an indexed record without a count buffer drops on); so are direct indexed rectangle lists, which the host also drops. First windowed run with this change (2026-11-27, Series S): the draw, dispatch and type-105 signatures ran, and only the mesh signature and the indexed rectangle-list draw dropped.

Direct draws and dispatches have the same caps, applied when they are recorded: see [Caps on direct draws and dispatches](native-host-gpu.md#caps-on-direct-draws-and-dispatches-20).

Type 105 is the console's `DISPATCH_L2` (the GDK reference also names it `DISPATCH_SINGLE`; #40, this was a guess until checked there). Its record is `DISPATCH`'s three group counts, and its argument description carries one more word, the dispatch flags (`D3D12XBOX_DISPATCH_FLAGS`, as `DispatchX` takes). The title passes 0; its stride, 12, fits the record. With the flag `USE_THREAD_DIMENSIONS` (0x20) the counts would be threads: the host does not decode such a signature (`signature::command`), so its executions are dropped and logged once per signature ("indirect execution dropped") instead of run as up to 64 times as many lanes. The other flags (wave32, cache and ordering hints) leave the record as it is.

## Encoder state is sent only when it changes (#23)

A Metal encoder keeps what it is given (pipeline, cull, winding, fill, depth clip, depth bias, depth and
stencil state, stencil reference, blend colour, viewport, scissor, the buffer at each slot) across draws and
pipeline changes, until it ends. `encode_render` sent about eleven of those messages and two or three heap
bindings a stage for every draw, and within a pass they nearly always repeat the draw before: in the world
runs `enc_render` is 7 to 10 ms a frame (2 to 2.8 us a draw) and `enc_compute` 5 to 7 ms (1.6 to 2.1 us a
dispatch). Each value is now kept in `SentRender` beside the encoder and sent only when it differs
(`set_if_changed`); a new encoder starts empty, so nothing carries over from another pass. The heaps'
residency sets (`use_heap_cb`, timed as `heap_sets`) are attached only when a draw's or dispatch's heaps
differ from the one before: the command buffer already holds the set, and the heap is not written while
the pass is encoded. `bind_root_render` binds a heap at its slot only when the buffer, or the stages it
goes to (vertex, mesh, mesh and object), changed; the compute side already did this for pipelines and heap
bindings. A split mesh program's further pipelines (`MeshDispatch::more`) forget the pipeline sent, and the
gates run in an encoder of their own, before the render encoder. Root arguments, draw arguments and
`useResource` calls are still sent every draw. Expected: about 1 us a draw and 0.5 us a dispatch, 3 to 6 ms
of a world frame under the host lock; not yet measured in the game.
`render_target_tests::each_draw_keeps_its_own_state_when_repeated_state_is_not_resent` draws four times in
one pass (another viewport, scissor and depth state, then the same again) and checks each draw got its own.



## Vertex-ID rectangle lists (#360)

When `Options::rect_list` translates a guessed vertex program whose `Reg::V(0)` (`SV_VertexID`)
input is read outside the ignored vertex-index operand of a `VERTEX_TABLE` stage-in fetch
(`Lower::rect_vertex_id`, `emit/lower/rect.rs`), the program has no fetched position from which
`Lower::vertex_fetch` alone can extrapolate the fourth corner, and strip instances past the first
would otherwise see `SV_VertexID = 0..3` again. `Lower::run_rect_by_id` lowers the program body
three times in one invocation - with `v0 = 3 * SV_InstanceID + 0..2` and `v3` (`SV_InstanceID`)
fixed at `0` as on the console's non-instanced rectangle list - finds the right-angle corner
opposite the longest `SV_Position.xy` side, extrapolates the missing fourth corner `p + q - r`
across every exported float channel (keeping bitwise-equal shared corner values exact), and emits
the `storeOutput` calls back to back after all values are computed. Programs with unordered-access
writes are refused rather than replaying side effects.

Tests: `baremetal-shader` `emit::export_tests::a_vertex_id_rect_list_export_makes_every_value_before_its_first_store`,
`baremetal-gpu` `native::tests::mesh_tests::a_rectangle_of_a_vertex_id_program_covers_half_its_rectangle`
(64 of 64 texels) and `vertex_id_rectangle_lists_draw_half_tiles_multiple_rects_and_interpolated_params`
(32 of 64 half-tile, multi-rectangle direct and indirect draws, and interpolated `TEXCOORD` across
the fourth corner).

## Alpha to coverage of the blend description (#397)

`Graphics::read` (`native/state.rs`) starts the blend subobject (type 8) at its word 1
(`IndependentBlend`) and never read word 0, `D3D12_BLEND_DESC::AlphaToCoverageEnable`; a pipeline
that asked for alpha to coverage covered its whole pixel whatever its alpha, so alpha-tested
edges (hair cards, fences, foliage) drew as solid quads. Word 0 is now read into `Graphics`,
carried by `baremetal_backend::resources::Raster::alpha_to_coverage`, and set as
`alphaToCoverageEnabled` on both `MTLRenderPipelineDescriptor` and
`MTLMeshRenderPipelineDescriptor`. `BAREMETAL_ALPHA_TO_COVERAGE=0` leaves it off, as before.
A console derived-state record's tag 2 carries the same word 0 (`native/console_state.rs`).

On this machine Metal applies alpha to coverage at `rasterSampleCount` 1 as well: the GPU test
draws a fragment of alpha 0.25 into a one-sample target and nothing is written, where the same
pipeline without alpha to coverage writes it (a threshold the hardware's one sample mask bit
decides). Not covered: base pipelines whose state is guessed from the register image
(`Graphics::guess_from`); there the equivalent is `DB_ALPHA_TO_MASK`, which is not read.

Tests: `baremetal-gpu` `native::state::tests::blend_depth_stencil_and_raster_subobjects_are_read`
(word 0 into `Raster::alpha_to_coverage`) and
`native::tests::state_tests::alpha_to_coverage_cuts_low_alpha_fragments`.

## The title's descriptor writes announce themselves (#536; `BAREMETAL_DESC_SITES`)

The safety net `remirror_tables` exists because the title also copies descriptor records
with plain stores (`memcpy`/`memmove`/`memset` bulk plus inline vector-swap tails), which no
device call reports: every submission re-reads and compares the records of every bound table
to discover what changed. That is the measured cost #280/#536 name, and it is why clean
tables (`table_clean.rs`) never outlive one submission without announces: plain title stores
give no notification.

Behind `BAREMETAL_DESC_SITES` the title's record-copying stores announce the write generation
of the 4 KiB heap chunk they land in (`baremetal_core::desc_writes`). A scan takes those
generations before it reads any record, and its clean mark survives submissions while they
hold, so the next submission can skip the rescan. `BAREMETAL_DESC_SITES=check` never skips
and counts entries changed without an announce. Details: `docs/switches/BAREMETAL_DESC_SITES.md`.
