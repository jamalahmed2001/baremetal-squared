//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host. One
//!   of two immediate samplers chosen by uniform control flow takes two
//!   entries; the sampling runs with both and the result is chosen.
//! * **Root CBVs** as root descriptors `b<i>` in [`ROOT_CBV_SPACE`], `i`
//!   the title's root parameter index ([`HostShader::root_cbvs`]); the
//!   address the title sets is the buffer's.
//! * **Root SRVs and root UAVs** (raw buffers; changed 2026-11-24) are
//!   resource-heap views the host makes: a raw SRV (UAV) of the whole host
//!   copy holding the root address, at the heap index the host writes into
//!   the [`HostShader::user_data`] entry marked [`ROOT_SRV_VIEW`]
//!   ([`ROOT_UAV_VIEW`]) (dword `index` = the root descriptor's own first
//!   user-data dword, which such a program never reads as data), and the
//!   root address's byte offset in that copy into the entry marked
//!   [`ROOT_VIEW_OFFSET`] (its second); the shader adds that offset to
//!   every offset it reads at. Host root descriptors have no bounds, so a
//!   shader reading past the copy read other memory or faulted; through
//!   the view it reads 0 and its writes there are dropped. One view per
//!   host copy (and kind) serves every draw of a list. In programs that
//!   use title memory (below) root SRVs and UAVs are title memory instead;
//!   elsewhere [`HostShader::root_srvs`] and [`HostShader::root_uavs`] now
//!   hold only the host's own tables (`VIEW_STRIDES`).
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the shader reads it as the root SRV view above. The
//!   vertex index, the stride and the attribute offset are the shader's
//!   own arithmetic on data in that buffer (per-stream headers), not
//!   descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*` (a store of fewer
//!   than four channels writes 0 to the others, as GFX10 does; none is at
//!   an offset inside the element). The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way. Buffers read by element through
//!   the resource heap (no used-resource entry, so no stride) are raw too,
//!   addressed at element × the view's stride + offset, the stride from
//!   the view-stride table: root SRV `t`[`VIEW_STRIDES`] in
//!   [`ROOT_CBV_SPACE`], listed in [`HostShader::root_srvs`], whose dword
//!   `i` the host keeps at the byte stride of the buffer view at heap
//!   index `i`.
//! * **Constant buffers in the heap** (added 2026-11-24): scalar buffer
//!   loads through a descriptor taken from the resource heap itself (root
//!   type 5, so no used-resource entry) read a raw buffer view, not a
//!   constant buffer view: the title's constant buffers are 16-byte
//!   aligned, the host's views 256. The host makes a raw view at the
//!   constant buffer's address for each constant buffer view in the heap.
//!   Constant buffers in descriptor tables are read the same way (scalar
//!   loads and per-lane rows), so tables are never copied per draw.
//! * **Rectangle lists** ([`rectangle_gs`]): a geometry shader made from a
//!   vertex shader's outputs completes each rectangle with its fourth
//!   corner opposite the right angle ([`right_angle`]), as the console's
//!   hardware does.
//! * **Heap indices** (added 2026-11-24) are clamped to [`HEAP_VIEWS`] − 1
//!   (samplers [`HEAP_SAMPLERS`] − 1): the host's heaps have at least that
//!   many slots, those past its own null, so an index past the heap (data
//!   still wrong; the console would read whatever memory follows its heap)
//!   reads nothing instead of faulting the device.
//! * **Buffer views at computed heap indices** (added 2026-11-24): a
//!   buffer read through a descriptor the shader takes from the resource
//!   heap itself first looks up the view-stride table (root SRV
//!   `t`[`VIEW_STRIDES`], which then covers every index below
//!   [`HEAP_VIEWS`], dynamic slots too); where it holds 0 (no buffer view
//!   there) the shader reads heap index [`NULL_BUFFER_VIEW`] instead (for
//!   unordered access the index below), which the host keeps a null raw
//!   buffer SRV (UAV). The index comes from data, and a texture descriptor
//!   read as a buffer one is a wild address (the texture's shifted 8 bits
//!   down: GPU faults at low addresses).
//! * **Heap access** ([`HostShader::heap`], [`HostShader::heap_writes`],
//!   added 2026-11-24): whether the shader takes descriptors from the
//!   resource heap itself, and unordered access views among them; the
//!   host then keeps everything the heap's views reach current, and
//!   copies back what such views may have written.
//!
//! * **Texture atomics** (added 2026-11-23): a texture UAV the shader uses
//!   atomically is declared a 32-bit unsigned single-channel view; the
//!   host's view at that index must be an R32 integer view. Global loads
//!   from a root SRV read it raw. 64-bit texture atomics (two dwords per
//!   value; added 2026-11-24) are SM 6.6's on typed heap resources: the
//!   host's view must be `R32G32_UINT` (low dword in R) and the device must
//!   report 64-bit atomics on typed resources (options 9) and on descriptor
//!   heap resources (options 11), else the pipeline is refused.
//!
//! * **Root parameters past the user SGPRs** (added 2026-11-24): a
//!   compute program whose root signature does not fit its 16 user SGPRs
//!   loads the rest from memory whose 40-bit address is in user data 0-1;
//!   the table starts with user-data dword 16. They are user data as any
//!   other: the host fills dword `index` as above.
//! * What shaders write through a root UAV is the title's to see.
//! * **Title memory** (added 2026-11-24, decision 0005's unified-memory
//!   item): accesses at addresses the program computes (pointers in root
//!   constants or loaded from memory, BVH nodes) go through a page table,
//!   the root SRV `t0` in [`MEMORY_SPACE`] ([`HostShader::memory`]), dwords:
//!   4096 level-1 entries for address bits 28-39 (a level-2 block number,
//!   0 for none), then blocks of 4096 entries for bits 16-27 (64 KiB pages),
//!   two dwords each: the resource-heap index of a raw SRV of the host
//!   memory holding the page, whose raw UAV is the next index, and the low
//!   dword of the title address that memory starts at (byte offset =
//!   address low dword - it). Block 0 names null views (its entry 0 is
//!   how the shader tells a miss); addresses at or above 2^40 use it. The
//!   root UAV `u0` in [`MEMORY_SPACE`] ([`HostShader::memory_writes`]) takes
//!   bit `block × 4096 + page` for each page a shader writes (pages of an
//!   access's first and last byte: what the host copies back) and for each
//!   page with no copy an access reached, or for an address whose 256 MiB
//!   region has no block, bit `level-1 index` (block 0's bits). Reads there
//!   give 0, writes are dropped. In such a program (and one with root
//!   parameters past its user SGPRs, and a vertex or pixel program with
//!   [`Options::zero_copy_memory`]) root SRVs and UAVs are title memory
//!   too: no root views; the shader reads their addresses as user data
//!   (root type [`RootType::Descriptor`] in [`HostShader::user_data`],
//!   dword 0 the address's low dword, 1 the high), and the host must have
//!   a copy holding each such address.
//!   With [`Options::zero_copy_memory`] (the native Metal host, whose views are of the title's own
//!   memory) nothing is marked: no `u0` ([`HostShader::memory_writes`] is false), no atomics, and
//!   a miss is the null view, unrecorded.
//! * **View addresses** ([`HostShader::view_addresses`]): a buffer
//!   descriptor's dwords 0-1 read as numbers (the BVH SRV's base address)
//!   and an image descriptor's dwords 1-3 read only for sizes come from the
//!   root SRV `t1` in [`MEMORY_SPACE`]: per resource-heap index, four
//!   dwords, a console descriptor's first four as far as the host knows
//!   them: a buffer view's title address (high dword bits 0-15; stride bits
//!   0), a texture view's width and height - 1 (dword 1 bits 30-31, dword 2
//!   bits 0-13 and 14-29), first and last level (dword 3 bits 12-15, 16-19)
//!   and type (bits 28-31) with an identity swizzle; zeros for anything
//!   else. A program that can see a bit of a field the table gives as 0
//!   is refused (`Lower::seen_bits`).
//! * **Write marks** ([`HostShader::view_marks`], with
//!   [`Options::view_marks`]; added 2026-11-25): every store or atomic
//!   through an unordered buffer view from the heap (tables, the heap
//!   itself, root UAVs as their heap views) also sets bits in the root UAV
//!   `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`], a bitmap of
//!   [`VIEW_WRITE_BITS`] bits, so the host copies back only what shaders
//!   wrote. The root SRV `t`[`VIEW_MARKS`] there holds two dwords per heap
//!   index: a base bit and a phase (0-65535); a write of byte `x` of the
//!   view (its offset in the view, an element times the stride plus the
//!   offset) sets bit `base + ((phase + x) >> 16)`, for the access's first
//!   and last byte, at most [`VIEW_WRITE_BITS`] − 1. Base
//!   [`VIEW_MARK_NONE`]: nothing is marked. The host gives each copy of
//!   title memory a run of bits, one per 64 KiB title page it touches, and
//!   a view the bit of its first byte's page as base with that byte's
//!   offset in its page as phase. Writes at computed addresses mark the
//!   page-table bitmap instead ("Title memory").
//! * **Atomic locks** ([`Options::atomic_locks`]; added 2026-11-25): a
//!   64-bit image atomic (an R32G32_UINT view) takes a lock word, reads
//!   the texel, writes the result and frees the lock, in a loop each lane
//!   leaves once it has had the lock. The [`ATOMIC_LOCKS`] lock words are
//!   dwords of the root UAV `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] from
//!   byte [`ATOMIC_LOCKS_AT`], past the written pages and the read marks,
//!   chosen by a hash of the coordinates (texels that share one only wait
//!   for each other), so such a shader sets [`HostShader::view_marks`] and
//!   the host makes that buffer [`VIEW_WRITES_BYTES`] long, zeroed. Locks
//!   are free again when the shader ends.
//! * **Ordered atomics** (with the locks on, on the native host, `zero_copy_memory`): a pixel
//!   program's 64-bit image atomic at the pixel's own position, in a program run once a pixel
//!   (`ordered`), is a load and a store through a rasterizer-ordered view instead: the host runs
//!   overlapping pixels there one after another, so it needs no lock word. The order holds within
//!   one render pass. `BAREMETAL_NO_ORDERED_ATOMICS=1` leaves them their locks.
//! * **Read marks** (with [`Options::view_marks`]; added 2026-11-25):
//!   every image instruction that reads a texture shader view the program
//!   takes from the resource heap itself (not through a table, whose slots
//!   the host makes for the draw) also sets bit
//!   [`VIEW_READS`] + the view's heap index in the same bitmap, after the
//!   written pages, where still clear: the host makes views it left null
//!   until a shader reads them (textures the title placed itself).
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).

mod bitcode;
mod rayquery;
pub(crate) mod rayquery_match;
#[cfg(all(test, windows))]
mod bvh_tests;
#[cfg(test)]
mod builder_tests;
#[cfg(test)]
mod bvh_no_hit_tests;
#[cfg(test)]
mod host_daz_tests;
mod bvh_visibility;
mod container;
pub(crate) use container::{SigElement as TestSigElement, signature as test_signature};
#[cfg(test)]
mod container_tests;
pub mod graphics;
mod ordered;
mod mesh;
#[cfg(test)]
mod mesh_fit_tests;
pub use mesh::{
    MESH_SPLIT_PASSES, METAL_MESH_OUTPUT_BYTES, MeshFit, MeshFootprint, MeshSplit, mesh_footprint, mesh_outputs_text,
    metal_mesh_bytes,
};
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod flow_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod lockstep;
#[cfg(test)]
mod lockstep_tests;
mod heap_access;
mod lower;
mod rect;
mod unroll;
#[cfg(test)]
mod unroll_tests;
#[cfg(test)]
mod rect_tests;
pub use rect::{CORNER_SHIFT as RECT_CORNER_SHIFT, rectangle_gs, right_angle};
#[cfg(test)]
mod export_tests;
#[cfg(test)]
mod gfx_refusal_tests;
#[cfg(test)]
mod mask_tests;
#[cfg(all(test, windows))]
mod memory_tests;
mod sampler;
#[cfg(test)]
mod sample_tests;
#[cfg(all(test, windows))]
mod semantics_tests;
mod shader;
#[cfg(all(test, windows))]
mod stride_tests;
#[cfg(all(test, windows))]
mod synthetic_tests;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod wave;
mod water_tile_lighting;
#[cfg(test)]
mod wave32_tests;
#[cfg(test)]
mod console_tests;
#[cfg(test)]
mod synchronized_tests;
#[cfg(test)]
mod communicating_tests;
#[cfg(test)]
mod predicate_tests;
#[cfg(test)]
mod rcp_fast_tests;
#[cfg(test)]
mod apple9_fast_shader_tests;
#[cfg(test)]
mod agx_fp16_sat_tests;
#[cfg(test)]
mod conservative_hiz_tests;
#[cfg(test)]
mod shadow_tile_tests;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use heap_access::{StageHeapAccess, classify_heap_access};
pub use sampler::StaticSampler;
pub use shader::{
    ATOMIC_LOCKS, ATOMIC_LOCKS_AT, HEAP_SAMPLERS, HEAP_VIEWS, MEMORY_SPACE, NULL_BUFFER_VIEW,
    ROOT_CBV_SPACE, SAMPLER_SPACE, SAMPLER_WORDS_REG, SLOT_FAULTS, SLOT_MEMORY, SLOT_SAMPLER_HEAP,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_VIEW_ADDRESSES, USER_DATA_SPACE, VIEW_INTEGER,
    VIEW_MARK_NONE, VIEW_MARKS, VIEW_MIN_LOD_STEPS, VIEW_READS, VIEW_SIGNED, VIEW_STRIDE_BITS,
    VIEW_STRIDES, VIEW_WRITE_BITS, VIEW_WRITES, VIEW_WRITES_BYTES,
};
pub(crate) use bitcode::census;

/// The loop limit without an override: 2^14.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `BAREMETAL_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass is still slow (2^14 times a 4K screen
/// is about 10^11 iterations); a lower limit shows whether such loops are
/// what makes a frame slow, a higher one whether the limit cuts a genuine
/// loop short. The value is part of the translation, so the shader cache
/// must key on it (`baremetal-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("BAREMETAL_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// The environment switches the translator reads while it translates, besides
/// [`loop_limit`]'s: each one changes what a translation is, so a cache of
/// translations must key on them too (`baremetal-gpu`'s does). Without that, a
/// warm cache serves translations made without the switch, so a debug switch
/// does nothing, and a translation made with one is served to later runs
/// without it.
pub const TRANSLATION_SWITCHES: &[&str] = &[
    "BAREMETAL_DEBUG_PS",
    "BAREMETAL_DEBUG_PS_RED",
    "BAREMETAL_DEBUG_VS_PARAM",
    "BAREMETAL_DEBUG_VS_POS",
    "BAREMETAL_DEBUG_VS_TRI",
    "BAREMETAL_NO_CONSOLE_FLOW",
    "BAREMETAL_NO_ORDERED_ATOMICS",
    "BAREMETAL_EXPORT_INTERLEAVED",
    "BAREMETAL_STALE_JOINS",
    "BAREMETAL_SHADER_OPT",
    "BAREMETAL_PROVE_DESCRIPTOR_RELAYS",
    "BAREMETAL_PROVE_MESH_SPILL_COPIES",
    "BAREMETAL_GUESS_VERTEX_CONSTANT_TAIL",
    // Apple GPUs flush FP32 denormals in compares/arithmetic (`lower::host_daz`); off by default.
    "BAREMETAL_HOST_DAZ",
    "BAREMETAL_HW_RT",
    "BAREMETAL_RT_FLAGS",
    "BAREMETAL_RT_PROVE_V2",
    "BAREMETAL_RT_FIRST_HIT",
    "BAREMETAL_RT_DYNAMIC_FLAGS",
    "BAREMETAL_RT_FORCE_OPAQUE",
    "BAREMETAL_RT_NO_SOFT_BVH",
    "BAREMETAL_RT_VRT1_SLIM",
    "BAREMETAL_SHADER_RT_DIET",
    "BAREMETAL_BITCODE_OPT",
    "BAREMETAL_BITCODE_OPT_PS",
    "BAREMETAL_SHADER_REMAT_V2",
    "BAREMETAL_SHADER_REMAT_V3",
    "BAREMETAL_SHADER_REMAT_CAP",
    "BAREMETAL_F16_PACKED",
    "BAREMETAL_F16_LEAN",
    "BAREMETAL_FAST_MINMAX",
    "BAREMETAL_FAST_LEGACY_MUL",
    "BAREMETAL_SHADER_CLEAN",
    "BAREMETAL_SHADER_CLEAN_PASSES",
    "BAREMETAL_CVT_LEAN",
    "BAREMETAL_AGX_FP16_SAT",
    "BAREMETAL_VRT1_FLIP_FACING",
    "BAREMETAL_CONSERVATIVE_HIZ",
];

/// The [`TRANSLATION_SWITCHES`] that are set, as `NAME=value` lines in the
/// list's order; empty when none is. Read once per process.
pub fn translation_switches() -> &'static str {
    static SET: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    // Unset `SHADER_OPT` keys as its default, as when `main` put the default in the environment.
    let opt = &baremetal_core::switches::SHADER_OPT;
    SET.get_or_init(|| switches_from(|name| std::env::var_os(name).or_else(|| (name == opt.name).then(|| opt.default.into()))))
}

/// [`translation_switches`] from `get` instead of the environment. Pure, for
/// testing.
pub(crate) fn switches_from(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> String {
    TRANSLATION_SWITCHES
        .iter()
        .filter_map(|name| get(name).map(|v| format!("{name}={}\n", v.to_string_lossy())))
        .collect()
}

/// `BAREMETAL_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the host binds as root descriptors: `t<index>`
    /// in [`ROOT_CBV_SPACE`] (the host's own tables, and title root SRVs in
    /// programs using title memory; others are views, module notes).
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the host binds as root descriptors:
    /// `u<index>` in [`ROOT_CBV_SPACE`] (likewise).
    pub root_uavs: Vec<u8>,
    /// Whether the shader reads title memory at addresses it computes: the
    /// host binds the page table `t0` in [`MEMORY_SPACE`] (module notes,
    /// "Title memory").
    pub memory: bool,
    /// Whether the host binds the page bitmap `u0` in [`MEMORY_SPACE`]
    /// (pages written and pages missed): whenever [`HostShader::memory`].
    pub memory_writes: bool,
    /// Whether it reads buffer views' title addresses or texture views'
    /// sizes from their descriptors: the host binds the view addresses `t1`
    /// in [`MEMORY_SPACE`] (module notes, "View addresses").
    pub view_addresses: bool,
    /// Whether it reads sampler descriptors' console words as data: the host
    /// binds the sampler-words table `t`[`SAMPLER_WORDS_REG`] in
    /// [`MEMORY_SPACE`] (four dwords per sampler-heap index, #11).
    pub sampler_words: bool,
    /// Whether it takes descriptors from the resource heap at indices it
    /// computes (root type 5, not through a table): the host cannot tell
    /// which views it reads, so every view in the heap must be current.
    pub heap: bool,
    /// Whether some of those are unordered access views: it may write
    /// through any of the heap's.
    pub heap_writes: bool,
    /// Whether it marks the pages it writes through buffer views: the host
    /// binds the view-mark table `t`[`VIEW_MARKS`] and the bitmap
    /// `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] (module notes, "Write
    /// marks").
    pub view_marks: bool,
    /// Pixel inputs split off an input the code reads two ways: (original, new) `TEXCOORD`
    /// indices. The vertex shader must write the new one with the original's values.
    pub splits: Vec<(u32, u32)>,
    /// Minimum descriptor-table entries needed for each `RootType::Table` root slot: `(slot, count)`.
    pub table_entries: Vec<(u8, u32)>,
    /// The program was lowered with hardware ray queries ([`Options::hw_rt`]): the host should
    /// bind a `RaytracingAccelerationStructure` (TLAS) for the heap index in user data at
    /// [`HW_RT_TLAS`] / [`USER_HW_RT_TLAS`].
    pub uses_hw_rt: bool,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    /// Classifies this shader's unbounded resource-heap accesses into textures (`ResourceKind`
    /// `1..=9`) vs buffers/non-textures (`10..=16` or unknown/unannotated), keeping the legacy
    /// combined `unbounded` flag for backward compatibility.
    pub fn stage_heap_access(&self) -> StageHeapAccess {
        classify_heap_access(&self.dxil, &self.user_data)
    }

    /// Whether this shader has any dynamically-indexed (unbounded) texture resource-heap handle.
    pub fn unbounded_textures(&self) -> bool {
        self.stage_heap_access().unbounded_textures
    }

    /// Whether this shader has any dynamically-indexed (unbounded) buffer/non-texture
    /// resource-heap handle.
    pub fn unbounded_buffers(&self) -> bool {
        self.stage_heap_access().unbounded_buffers
    }
}

/// [`UserData::dword`] of a root descriptor's entry that takes the heap
/// index of the host's raw SRV of it (module notes, "Root SRVs and root
/// UAVs"); dwords 0 and 1 are its address (programs using title memory).
pub const ROOT_SRV_VIEW: u32 = 2;
/// As [`ROOT_SRV_VIEW`], for the raw UAV of a root UAV.
pub const ROOT_UAV_VIEW: u32 = 3;
/// [`UserData::dword`] of a root descriptor's entry that takes its
/// address's byte offset in the view [`ROOT_SRV_VIEW`] or [`ROOT_UAV_VIEW`]
/// names.
pub const ROOT_VIEW_OFFSET: u32 = 4;
/// [`UserData::slot`] of a dword no root parameter fills: the host writes
/// the dispatch's thread count in dimension [`UserData::dword`] (0 to 2)
/// there ([`Options::thread_counts`]).
pub const DISPATCH_THREADS: u8 = u8::MAX;

/// [`UserData::slot`] for the four coverage bits of the draw's 2×2 pixel quad.
pub const QUAD_SAMPLE_MASK: u8 = u8::MAX - 1;

/// [`UserData::slot`] for the host frame interval as f32 seconds.
pub const FRAME_SECONDS: u8 = u8::MAX - 2;

/// [`UserData::slot`] for the resource-heap index of the TLAS acceleration structure when
/// [`HostShader::uses_hw_rt`] (filled by the host under `BAREMETAL_HW_RT=1`).
pub const HW_RT_TLAS: u8 = u8::MAX - 3;

/// [`UserData::index`] that holds the TLAS heap index for [`HW_RT_TLAS`].
pub const USER_HW_RT_TLAS: u32 = 0x120;

/// Cache-key tag for `BAREMETAL_HW_RT` modes so `0` / `1` / `safe` / `vrt1` never collide.
pub fn hw_rt_cache_tag(hw_rt: bool, safe: bool) -> &'static str {
    hw_rt_cache_tag_mode(hw_rt, safe, lower::bvh::hw_rt_vrt1_env())
}

/// Cache-key tag with an explicit `vrt1` flag (tests; avoids reading the process env).
pub fn hw_rt_cache_tag_mode(hw_rt: bool, safe: bool, vrt1: bool) -> &'static str {
    if hw_rt && vrt1 {
        "hw_rt=vrt1"
    } else {
        match (hw_rt, safe) {
            (false, _) => "hw_rt=0",
            (true, false) => "hw_rt=1",
            (true, true) => "hw_rt=safe",
        }
    }
}

/// `BAREMETAL_SHADER_RT_DIET`: default on for RayQuery modules; `"0"` kills it.
pub fn rt_diet_enabled() -> bool {
    rt_diet_enabled_for(std::env::var("BAREMETAL_SHADER_RT_DIET").ok().as_deref())
}

/// Pure form of [`rt_diet_enabled`] for tests.
pub fn rt_diet_enabled_for(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

thread_local! {
    static FORCE_F16_PACKED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `BAREMETAL_F16_PACKED=1`: lower `v_{add,sub,subrev,mul,min,max}_f16` and
/// `v_pk_{add,mul,min,max,fma,fmac}_f16` directly as native DXIL `half` (Apple9 2x FP16 ALU).
pub fn f16_packed_enabled() -> bool {
    if FORCE_F16_PACKED_OFF.get() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_F16_PACKED").ok().as_deref().map(str::trim),
            Some("1" | "on")
        )
    })
}

/// Run `f` with [`f16_packed_enabled`] forced off; restores the prior thread-local on exit/panic.
pub fn with_f16_packed_disabled<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE_F16_PACKED_OFF.set(self.0);
        }
    }
    let prev = FORCE_F16_PACKED_OFF.get();
    FORCE_F16_PACKED_OFF.set(true);
    let _guard = Guard(prev);
    f()
}

/// `BAREMETAL_CVT_LEAN=1`: lower `v_cvt_u32_f32` in 6 instructions (exact bit-for-bit).
pub fn cvt_lean_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("BAREMETAL_CVT_LEAN").ok().as_deref().map(str::trim),
            Some("1" | "on")
        )
    })
}

/// Helper matching MetalX's `typed_buf_v2` gate (enabled whenever `TYPED_BUF_CSE` runs).
pub(crate) fn typed_buf_v2() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TYPED_BUF_V2.get() {
        return on;
    }
    true
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_TYPED_BUF_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn typed_buf_cse_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

#[cfg(test)]
pub(crate) fn typed_buf_v2_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

#[cfg(test)]
pub(crate) fn parse_typed_buf_v2_pass(value: Option<&str>) -> u32 {
    if typed_buf_v2_for(value) {
        bitcode::opt::TYPED_BUF_CSE
    } else {
        0
    }
}

/// `BAREMETAL_AGX_FP16_SAT`: Apple AGX native `half` source modifiers (`fp16`) and
/// known-bits `u24`/`i24` shift-mask elision (`sat`). Off by default (cache-keyed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum AgxFp16SatOpt {
    #[default]
    Off,
    /// Native `half` `FAbs` / `-0.0h - x` modifiers (fold into free AGX `.abs`/`.neg`).
    Fp16,
    /// Known-bits `u24`/`i24` `(x << 8) >> 8` elision in `lower` and `bitcode::opt::FOLD`.
    Sat,
    /// Both `fp16` and `sat` (`1` / `on` / `all`).
    All,
}

impl AgxFp16SatOpt {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value.map(str::trim) else {
            return Self::Off;
        };
        if raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("on")
            || raw.eq_ignore_ascii_case("all")
        {
            Self::All
        } else if raw.eq_ignore_ascii_case("fp16") {
            Self::Fp16
        } else if raw.eq_ignore_ascii_case("sat") {
            Self::Sat
        } else {
            Self::Off
        }
    }

    pub(crate) fn sat(self) -> bool {
        matches!(self, Self::Sat | Self::All)
    }

    pub(crate) fn fp16(self) -> bool {
        matches!(self, Self::Fp16 | Self::All)
    }
}

pub(crate) fn agx_fp16_sat_opt() -> AgxFp16SatOpt {
    #[cfg(test)]
    if let Some(mode) = TEST_AGX_FP16_SAT_OPT.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<AgxFp16SatOpt> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        AgxFp16SatOpt::parse(std::env::var("BAREMETAL_AGX_FP16_SAT").ok().as_deref())
    })
}

#[cfg(test)]
thread_local! {
    static TEST_AGX_FP16_SAT_OPT: std::cell::Cell<Option<AgxFp16SatOpt>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with [`agx_fp16_sat_opt`] overridden on this thread (tests only).
#[cfg(test)]
pub(crate) fn with_agx_fp16_sat_opt<R>(mode: AgxFp16SatOpt, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<AgxFp16SatOpt>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_AGX_FP16_SAT_OPT.set(self.0);
        }
    }
    let _guard = Restore(TEST_AGX_FP16_SAT_OPT.replace(Some(mode)));
    f()
}

/// `BAREMETAL_BITCODE_OPT`: bitcode optimization pass mask (`0`/unset = off; `1`/`default` =
/// safe core + EXEC-SSA + REMAT + SINK_D + SPILL_SHRINK + INT_OPT + PURE_SLOT_STRIDES +
/// TYPED_BUF_CSE + ZERO_SIGN; `core` = `DEAD|FOLD|REUSE|FACTS|LOADS|GUARDS|CHAINS|EXEC_SSA|EXEC_SSA_V2`;
/// or explicit numeric/hex bitmask). Always respects `BAREMETAL_SHADER_RT_DIET`.
pub fn bitcode_opt_passes() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| {
        bitcode_opt_passes_for(
            std::env::var("BAREMETAL_BITCODE_OPT").ok().as_deref(),
            rt_diet_enabled(),
        )
    })
}

/// [`bitcode_opt_passes`], or non-empty `BAREMETAL_BITCODE_OPT_PS` for [`HwStage::Ps`].
pub fn bitcode_opt_passes_for_stage(stage: HwStage) -> u32 {
    if stage == HwStage::Ps {
        if let Ok(val) = std::env::var("BAREMETAL_BITCODE_OPT_PS") {
            let val = val.trim();
            if !val.is_empty() {
                return bitcode_opt_passes_for(Some(val), rt_diet_enabled());
            }
        }
    }
    bitcode_opt_passes()
}

pub fn bitcode_opt_passes_for(value: Option<&str>, rt_diet: bool) -> u32 {
    use bitcode::opt::*;
    let core = DEAD | FOLD | REUSE | FACTS | LOADS | GUARDS | CHAINS | EXEC_SSA | EXEC_SSA_V2;
    let full = core
        | REMAT
        | SINK_D
        | SPILL_SHRINK
        | INT_OPT
        | PURE_SLOT_STRIDES
        | TYPED_BUF_CSE
        | ZERO_SIGN;
    let base = match value.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some("core") => core,
        Some("1" | "on" | "default" | "all") => full,
        Some(raw) => raw
            .strip_prefix("0x")
            .or_else(|| raw.strip_prefix("0X"))
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .or_else(|| raw.parse::<u32>().ok())
            .unwrap_or(0),
    };
    if rt_diet {
        base | RT_DIET
    } else {
        base & !RT_DIET
    }
}

/// `BAREMETAL_RT_FLAGS`: default on under VRT1; `"0"` keeps M1 `DEFAULT_RAY_FLAGS`.
pub fn rt_flags_enabled() -> bool {
    rt_flags_enabled_for(std::env::var("BAREMETAL_RT_FLAGS").ok().as_deref())
}

/// Pure form of [`rt_flags_enabled`] for tests.
pub fn rt_flags_enabled_for(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `BAREMETAL_RT_PROVE_V2=1`: enable MetalX M2 prove_v2 (dynamic masks + wider flag proofs).
pub fn rt_m2_prove_v2() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_M2_PROVE_V2.get() {
        return on;
    }
    rt_m2_prove_v2_for(std::env::var("BAREMETAL_RT_PROVE_V2").ok().as_deref())
}

pub fn rt_m2_prove_v2_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `BAREMETAL_RT_FIRST_HIT=1`: enable MetalX lane-mask latch `ACCEPT_FIRST_HIT_AND_END_SEARCH` proof.
pub fn rt_first_hit() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_FIRST_HIT.get() {
        return on;
    }
    rt_first_hit_for(std::env::var("BAREMETAL_RT_FIRST_HIT").ok().as_deref())
}

pub fn rt_first_hit_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `BAREMETAL_RT_DYNAMIC_FLAGS=1`: runtime 16-entry ray-flags lookup table for unprovable sites.
pub fn rt_dynamic_flags() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_DYNAMIC_FLAGS.get() {
        return on;
    }
    rt_dynamic_flags_for(std::env::var("BAREMETAL_RT_DYNAMIC_FLAGS").ok().as_deref())
}

pub fn rt_dynamic_flags_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `BAREMETAL_RT_FORCE_OPAQUE=opaque` / `1` (off by default, diagnostic ceiling only).
pub fn rt_m2_force() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_M2_FORCE.get() {
        return on;
    }
    rt_m2_force_for(std::env::var("BAREMETAL_RT_FORCE_OPAQUE").ok().as_deref())
}

pub fn rt_m2_force_for(value: Option<&str>) -> bool {
    value == Some("opaque")
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RT_M2_PROVE_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_RT_FIRST_HIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_RT_DYNAMIC_FLAGS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_RT_M2_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants`, `Table` or `Descriptor` (see the module notes for the
    /// value).
    pub root: RootType,
    /// Dword within the parameter; for a root descriptor
    /// [`ROOT_SRV_VIEW`], [`ROOT_UAV_VIEW`] or [`ROOT_VIEW_OFFSET`] name
    /// its view's heap index or its offset in that view instead.
    pub dword: u32,
}

/// The `dx.op.barrier` form of a group barrier that orders both LDS and UAV memory (an `s_barrier`
/// in a program that writes UAVs, and the barriers the translator adds there). Apple's Metal Shader
/// Converter lowers the combined mode `1|2|8` to an atomic fence on device, thread-group and
/// texture memory, then an execution-only rendezvous; `1|8` to a rendezvous with the thread-group
/// memory flag (#323, `docs/native-host-2.md`). An A/B switch: the native host sets it from
/// `BAREMETAL_BARRIER_FENCE`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BarrierFence {
    /// Separate UAV fences before and after the LDS rendezvous (`2`, `1|8`, `2`), except
    /// LDS-only `1|8` for the barriers of the console schedule reached by the split-LDS retry
    /// (#313, #323).
    #[default]
    Translator,
    /// `1|2|8` at every such barrier, the split-LDS retry's included (as before #313).
    Combined,
    /// `1|8` at every such barrier: no UAV fence.
    LdsOnly,
    /// A UAV fence alone (`2`), then `1|8`: the device fence before a rendezvous that keeps the
    /// thread-group memory flag, with no second rendezvous.
    Split,
}

impl BarrierFence {
    /// The form a switch value names: unset or empty is [`Self::Translator`]; `combined`, `lds`
    /// and `split` the others. Another value is an error naming it.
    pub fn from_switch(value: Option<&str>) -> Result<BarrierFence, String> {
        match value.map(str::trim) {
            None | Some("") => Ok(BarrierFence::Translator),
            Some("combined") => Ok(BarrierFence::Combined),
            Some("lds") => Ok(BarrierFence::LdsOnly),
            Some("split") => Ok(BarrierFence::Split),
            Some(other) => Err(format!("{other:?} is not combined, lds or split")),
        }
    }
}

/// Apple9-safe exact clean-up passes [`Options::shader_clean`] can ask for.
pub mod clean {
    /// Instructions without an effect that nothing reads are left out.
    pub const DEAD: u32 = super::bitcode::opt::DEAD;
    /// Integer constants folded; identities give their operand.
    pub const FOLD: u32 = super::bitcode::opt::FOLD;
    /// One instruction for one value.
    pub const REUSE: u32 = super::bitcode::opt::REUSE;
    /// What a branch taken says about its condition.
    pub const FACTS: u32 = super::bitcode::opt::FACTS;
    /// One read for one place within a block while nothing is stored.
    pub const LOADS: u32 = super::bitcode::opt::LOADS;
    /// Passes that exist here with WinMac SHADER_CLEAN semantics (NEED/MEET/TABLES absent).
    pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
    /// Default when `BAREMETAL_SHADER_CLEAN=1` names no mask.
    pub const ALL: u32 = MODULE;
}

/// `BAREMETAL_SHADER_CLEAN` / `BAREMETAL_SHADER_CLEAN_PASSES`: 0 unless on is `1`.
pub fn shader_clean_passes(on: Option<&str>, passes: Option<&str>) -> u32 {
    if on.map(str::trim) != Some("1") {
        return 0;
    }
    let mask = passes.map(str::trim).and_then(|v| match v.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    });
    mask.map_or(clean::ALL, |m| m & clean::ALL)
}

/// How a translation is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Use the native heap's W range metadata for 3D unordered views.
    pub volume_uav_range: bool,
    /// Guard console LDS reads, writes and atomics against the declared LDS allocation.
    pub lds_bounds: bool,
    /// Let thread zero run recognized constant LDS initializers independently of EXEC.
    pub lds_first_init: bool,
    /// Retry split-wave compute loops with host-wave-uniform mask branches.
    pub wide_loop_exits: bool,
    /// Apply the scoped water tile allocation and writer workarounds.
    pub water_tile_lighting: bool,
    /// Translated pixel shaders read and apply the draw's quad sample mask.
    pub quad_sample_mask: bool,
    /// Replace a static pixel CBV dword with the host frame interval.
    pub frame_seconds_at: Option<u32>,
    /// Disable the acyclic multi-console-wave if-conversion fallback (round 1).
    /// Kept in Options so a cached success cannot bypass the refusal switch.
    pub no_if_convert: bool,
    /// Use only host-wave lowering (`Flow::Host`), never console control flow.
    /// Mirrors `BAREMETAL_NO_CONSOLE_FLOW` for per-translation tests and hosts.
    pub no_console_flow: bool,
    /// The form of group barriers that fence both LDS and UAVs ([`BarrierFence`]).
    pub barrier_fence: BarrierFence,
    /// Disable the noncommunicating multi-wave loop fallback (round 2).
    pub no_sync_loops: bool,
    /// Disable the LDS/extended-atomic/large-group fallback (round 3).
    pub no_comm_waves: bool,
    /// Return misses from BVH node tests without reading node memory. Hosts that suppress
    /// the builder must enable this too; ordinary translation keeps full intersection tests.
    pub bvh_no_hit: bool,
    /// Lower recognized RDNA2 GPURT `image_bvh*_intersect_ray` traversal loops with DXIL
    /// `RayQuery` / `TraceRayInline` instead of the software node test (`lower/bvh.rs`).
    /// Off by default (`BAREMETAL_HW_RT=0`); `=1` is full/legacy; `=safe`/`2` visibility walks;
    /// `=vrt1`/`3` is the console-accurate VRT1 structure-image lift. Part of the shader cache key.
    /// Use [`hw_rt_cache_tag`] so `0`/`1`/`safe`/`vrt1` never collide.
    pub hw_rt: bool,
    /// Synthesize an occluder for shadow-ray programs when the BVH builder is suppressed.
    pub shadow_occlusion: bool,
    /// The ray-tracing structure builder's atomics and coherent loads run between global
    /// memory fences (`lower::builder`; the fence half of bulbulogludemir's VIctory-Metal port,
    /// #422). Each `buffer_atomic*` and `global_atomic*` stands between two fences and each
    /// coherent (`glc`/`dlc`) load follows one, so a group cannot read what another group has
    /// not yet made visible (#920). The native host sets it for the builder's own programs
    /// whenever the builder runs (`BAREMETAL_BVH_BUILDER=1`, #920); part of the cache key.
    pub builder_fenced: bool,
    /// Writes through buffer views mark the pages they write (module notes,
    /// "Write marks"); the host must then bind the view-mark table and the
    /// bitmap ([`HostShader::view_marks`]).
    pub view_marks: bool,
    /// 64-bit image atomics run as 32-bit locks around plain loads and
    /// stores (module notes, "Atomic locks"), for hosts that claim the
    /// 64-bit atomics and leave the texels untouched (D3DMetal).
    pub atomic_locks: bool,
    /// Compute-stage biased samples run as gradient samples with the quad
    /// gradients scaled by `2^bias`, for hosts that ignore the bias of a
    /// compute shader's sample (D3DMetal, #30).
    pub bias_as_gradients: bool,
    /// The host runs wave64 programs in 32-lane waves whatever `WaveSize`
    /// says (D3DMetal): a compute group that is one console wave of more
    /// than 32 lanes gets group barriers where its lanes read LDS other
    /// lanes may have written, which the console's lockstep made safe.
    pub narrow_waves: bool,
    /// The host's waves are 32 lanes and cannot be asked for 64 (Apple's
    /// Metal Shader Converter refuses `WaveSize(64)`): compute programs of
    /// the console's 64-lane waves run as two host waves per console wave,
    /// the lanes' own and the other half's reached through group-shared
    /// memory (module notes, "Wave64 on a 32-lane host"). Implies
    /// [`Self::narrow_waves`]. Off for D3D12.
    pub wave32_host: bool,
    /// Let each host half of the two particle light atlas programs reduce its own light set.
    pub particle_local_waves: bool,
    /// Lockstep (`lockstep.rs`) also for compute groups of several console waves, in the paired
    /// form: each host thread runs two console lanes (n and n + 32), so a console wave is one host
    /// wave and the group's barriers fall as on the console, with no wait between host waves
    /// (#376; after TaynanGT/Vice-Tay 5e588e8). Off by default; the native host sets it from
    /// `BAREMETAL_PAIRED_WAVES=1`.
    pub paired_waves: bool,
    /// Run proven wave64 compute as 32-lane host waves (`lower/native32.rs`). Also on with bit 262144.
    pub native_wave32: bool,
    /// The host's title memory is the memory the GPU reads and writes (the native Metal
    /// host: one buffer per pool, no copies): accesses at computed addresses still go through
    /// the page table of "Title memory" to find the host view, but mark nothing, so the
    /// program binds no bitmap [`HostShader::memory_writes`] and does no atomics for the
    /// pages it writes. Memory no view holds reads 0 and its writes are dropped, unrecorded,
    /// if the host's null view is bounds-checked. Off for D3D12.
    pub zero_copy_memory: bool,
    /// 16-bit float multiply-adds (`v_fma_f16`, `v_fmac_f16`, `v_mad_f16`, `v_mac_f16`) run as one
    /// native `half` multiply-add, rounded once as the console's fused one is, instead of in f32
    /// and narrowed to a half (#708). The module then declares native 16-bit types. Off by
    /// default; the native host sets it from `BAREMETAL_NATIVE_F16=1`.
    pub native_f16: bool,
    /// Shorter exact f16 RNE narrowing (`lower::f16_lean`; `BAREMETAL_F16_LEAN=1`). Off by default.
    pub f16_lean: bool,
    /// Float min/max/med3 as plain DXIL FMin/FMax (`BAREMETAL_FAST_MINMAX=1`). Off by default.
    pub fast_minmax: bool,
    /// Legacy float mul/mad/mac as plain fmul/FMad (`BAREMETAL_FAST_LEGACY_MUL=1`). Off by default.
    pub fast_legacy_mul: bool,
    /// Exact bitcode clean-up passes (`clean`; `BAREMETAL_SHADER_CLEAN=1`). Off by default.
    pub shader_clean: u32,
    /// `BAREMETAL_RCP_FAST=1` (native Metal host, port of zverdvd `68f0d31ad`): console
    /// reciprocals (`v_rcp_f32`, `v_rcp_iflag_f32`, 1 ULP on GFX10) emit `fdiv arcp` instead of
    /// exact division, keeping infinities, NaNs and signed zero. Compute and pixel stages only:
    /// depth and colour passes draw one surface with two programs whose positions must agree to
    /// the last bit. Off by default; part of the shader cache key.
    pub rcp_fast: bool,
    /// `BAREMETAL_CONSERVATIVE_HIZ=1` (native Metal host, port of zverdvd `497a18deb`): a level-0
    /// single-channel 2D sample (`image_sample_lz`, 32-bit coords and data) reads the minimum of
    /// the 2x2 texels a bilinear sample weighs via one `textureGather.f32` and three `FMin`s.
    /// Set per program for the depth pyramid's first level (`CS_InitDepthPyramid3x3`,
    /// `2dc602192abf6288`); off by default and part of the shader cache key.
    pub min_gather_samples: bool,
    /// A guessed graphics vertex shader ([`graphics`]) drawn as a rectangle list: each fetched
    /// attribute is read for the rectangle's three corners (instance-stepped, so one instance is a
    /// rectangle), or when the program reads `SV_VertexID` directly its body runs for console
    /// vertex ids `3 * instance + 0..2`, and the strip vertex id 0 to 3 picks a corner, the fourth
    /// being the sum of two corners less the right-angle one (`SV_Position.xy` or the first
    /// two-channel float fetch).
    /// For a described vertex shader, instead evaluates the whole program at the three console
    /// vertex IDs and completes its outputs. Draw six host vertices per rectangle as a triangle
    /// list, doubling the first vertex. The instance ID is unchanged (shader-pulled attributes
    /// are evaluated with each console ID). A described vertex shader with stage-in attributes
    /// is instead drawn as the guessed ones are, a four-vertex strip instance a rectangle: it
    /// declares each attribute for the three corners (semantic index `corner <<
    /// RECT_CORNER_SHIFT | index`, instance-stepped by the host), evaluates the program with
    /// each corner's attributes and console vertex ID `3 * instance + corner`, and the console
    /// instance ID reads 0.
    pub rect_list: bool,
    /// A guessed graphics vertex shader that must also write these parameters (bit n: `TEXCOORD`
    /// n, undefined values) because its pixel shader reads them.
    pub extra_params: u32,
    /// For the extra parameters: `copy_params[m] = n + 1` writes the values of `TEXCOORD` n to
    /// `TEXCOORD` m too (a pixel input split off one read two ways, [`HostShader::splits`]).
    pub copy_params: [u8; 32],
    /// A compute program for dispatches that give thread counts, not group counts (the console's
    /// `DispatchX` with thread dimensions): the last group in a dimension is partial. The host
    /// runs whole groups, rounded up, and passes the counts ([`DISPATCH_THREADS`]); every thread
    /// still runs, as the console's lanes do, but a thread past a count starts with EXEC off, so
    /// it stores nothing and a count of EXEC leaves it out.
    /// Guess: that is what the console's lanes past the count do (`docs/native-host.md`).
    pub thread_counts: bool,
    /// A pixel program's colour targets of integer formats (bit n: `SV_Target` n): their outputs
    /// are declared uint and store the exported dwords' bits as they are. D3D12 wants a target's
    /// output type to match its format, and the console exports integer bits in float registers.
    pub integer_targets: u8,
    /// A guessed vertex or mesh program's pixel shader's parameter inputs (`TEXCOORD` n bits,
    /// [`graphics::HALF`] i bits), when it reads halves the program's own guess left out for
    /// room: the program exports those halves and no others, and no `TEXCOORD` the pixel shader
    /// does not read (but those [`Self::copy_params`] copy), so they fit.
    pub pixel_reads: Option<(u32, u64)>,
    /// Retry shaders still refused for a sampler descriptor's dword as data by reading the host's
    /// companion sampler-words table (`t`[`SAMPLER_WORDS_REG`] in [`MEMORY_SPACE`], #11).
    /// On by default; hosts without the table set it `false`.
    pub sampler_words: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            volume_uav_range: false,
            lds_bounds: false,
            lds_first_init: false,
            wide_loop_exits: false,
            water_tile_lighting: false,
            quad_sample_mask: false,
            frame_seconds_at: None,
            no_if_convert: false,
            no_console_flow: false,
            barrier_fence: BarrierFence::Translator,
            no_sync_loops: false,
            no_comm_waves: false,
            bvh_no_hit: false,
            hw_rt: false,
            shadow_occlusion: false,
            builder_fenced: false,
            view_marks: false,
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: false,
            particle_local_waves: false,
            paired_waves: false,
            native_wave32: false,
            zero_copy_memory: false,
            native_f16: false,
            f16_lean: false,
            fast_minmax: false,
            fast_legacy_mul: false,
            shader_clean: 0,
            rcp_fast: false,
            min_gather_samples: false,
            rect_list: false,
            extra_params: 0,
            copy_params: [0; 32],
            thread_counts: false,
            integer_targets: 0,
            pixel_reads: None,
            sampler_words: true,
        }
    }
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container, without write marks.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate_with(container, Options::default())
}

/// [`translate`] made as `options` say.
pub fn translate_with(container: &[u8], options: Options) -> Result<HostShader, ShaderError> {
    translate_kept(container, options, None, None, MeshFit::default())
}

/// Translate a mesh/pixel pair together, dropping arbitrary outputs the emitted pixel
/// shader never reads (including depth-only pairs). The host measures the linked DXIL.
pub fn translate_linked(mesh: &[u8], pixel: Option<&[u8]>, options: Options)
    -> Result<(HostShader, Option<HostShader>), ShaderError>
{
    translate_linked_with(mesh, pixel, options, options)
}

/// [`translate_linked`] with separate [`Options`] for the mesh and pixel stages (used when a
/// per-stage policy such as `BAREMETAL_SELECTIVE_F16_W32=denylist_cs_ps` adjusts PS options
/// without altering `HwStage::Ms`).
pub fn translate_linked_with(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    mesh_options: Options,
    pixel_options: Options,
) -> Result<(HostShader, Option<HostShader>), ShaderError> {
    let (ms, ps, _) = link_with(mesh, pixel, mesh_options, pixel_options)?;
    Ok((ms, ps))
}

/// A mesh program linked to its pixel program and made to fit Metal's mesh output limit
/// ([`translate_fitted`]).
pub struct FittedMesh {
    /// The mesh program: one translation, or the [`MESH_SPLIT_PASSES`] passes of a split, to be
    /// drawn one after the other with the same arguments ([`MeshSplit`]).
    pub passes: Vec<HostShader>,
    pub pixel: Option<HostShader>,
    /// What was done, for the host's log and counters.
    pub fit: Fitted,
}

/// What [`translate_fitted`] did to a mesh program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fitted {
    /// It fits as linked (or its footprint is unknown): nothing was changed.
    AsLinked,
    /// Its outputs were declared in the tightest order: from `from` bytes to `bytes`.
    Reordered { from: u32, bytes: u32 },
    /// Reordered, and drawn in passes that each leave out `excluded` vertices; a pass is `bytes`.
    Split { from: u32, excluded: u16, bytes: u32 },
    /// Still `bytes` after reordering, and too large to split: `passes` is the reordered program.
    TooLarge { from: u32, bytes: u32 },
}

/// [`translate_linked`], then whatever makes the mesh program's outputs fit Metal's limit
/// (`METAL_MESH_OUTPUT_BYTES`), in this order, stopping at the first that does:
///
/// 1. nothing, when the linked program fits: its DXIL is the one [`translate_linked`] makes;
/// 2. the vertex outputs declared in the order that takes the least storage ([`MeshFit`]);
/// 3. that order, drawn in [`MESH_SPLIT_PASSES`] passes of fewer vertices each ([`MeshSplit`]).
///
/// The pixel program is the same in all three: the stages link by semantic.
pub fn translate_fitted(mesh: &[u8], pixel: Option<&[u8]>, options: Options) -> Result<FittedMesh, ShaderError> {
    translate_fitted_with(mesh, pixel, options, options)
}

/// [`translate_fitted`] with separate [`Options`] for the mesh and pixel stages so PS-only
/// selective ISA policies never leak into `HwStage::Ms`.
pub fn translate_fitted_with(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    mesh_options: Options,
    pixel_options: Options,
) -> Result<FittedMesh, ShaderError> {
    let (ms, ps, reads) = link_with(mesh, pixel, mesh_options, pixel_options)?;
    let over = |s: &HostShader| mesh_footprint(&s.dxil).and_then(|f| Some((f, f.bytes()?))).filter(|f| f.1 > METAL_MESH_OUTPUT_BYTES);
    let Some((_, from)) = over(&ms) else {
        return Ok(FittedMesh { passes: vec![ms], pixel: ps, fit: Fitted::AsLinked });
    };
    let fitted = |fit| translate_kept(mesh, mesh_options, Some(&reads), Some(HwStage::Ms), fit);
    let reordered = fitted(MeshFit { reorder: true, split: None })?;
    let Some((footprint, bytes)) = over(&reordered) else {
        let bytes = metal_mesh_bytes(&reordered.dxil).unwrap_or(0);
        return Ok(FittedMesh { passes: vec![reordered], pixel: ps, fit: Fitted::Reordered { from, bytes } });
    };
    let Some(excluded) = footprint.split_excluded() else {
        return Ok(FittedMesh { passes: vec![reordered], pixel: ps, fit: Fitted::TooLarge { from, bytes } });
    };
    let passes = (0..MESH_SPLIT_PASSES)
        .map(|pass| fitted(MeshFit { reorder: true, split: Some(MeshSplit { pass, excluded }) }))
        .collect::<Result<Vec<_>, _>>()?;
    let bytes = passes.iter().filter_map(|p| metal_mesh_bytes(&p.dxil)).max().unwrap_or(0);
    Ok(FittedMesh { passes, pixel: ps, fit: Fitted::Split { from, excluded, bytes } })
}

/// The mesh and pixel programs linked, and the pixel inputs that were kept.
fn link_with(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    mesh_options: Options,
    pixel_options: Options,
) -> Result<(HostShader, Option<HostShader>, lower::KeptOutputs), ShaderError> {
    let unfitted = MeshFit::default();
    let ps = pixel.map(|p| translate_kept(p, pixel_options, None, Some(HwStage::Ps), unfitted)).transpose()?;
    if ps.as_ref().is_some_and(|p| p.stage != HwStage::Ps) {
        return Err(ShaderError::Malformed("mesh consumer is not a pixel shader"));
    }
    let reads = match &ps {
        Some(ps) => pixel_input_reads(&ps.dxil)?,
        None => lower::KeptOutputs::new(),
    };
    let ms = translate_kept(mesh, mesh_options, Some(&reads), Some(HwStage::Ms), unfitted)?;
    if ms.stage != HwStage::Ms { return Err(ShaderError::Malformed("mesh producer is not a mesh shader")); }
    let ps = pixel.map(|p| translate_kept(p, pixel_options, Some(&reads), Some(HwStage::Ps), unfitted)).transpose()?;
    Ok((ms, ps, reads))
}

/// The arbitrary (non system value) input channels an emitted pixel shader reads, by
/// `(UPPERCASE_NAME, semantic index)`: the emitted signature's read masks, not the console's
/// declared masks.
fn pixel_input_reads(dxil: &[u8]) -> Result<lower::KeptOutputs, ShaderError> {
    let mut reads = lower::KeptOutputs::new();
    let c = Container::parse(dxil)?;
    let Some(part) = c.part(FourCC::ISG1) else { return Ok(reads) };
    let count = crate::dxbc::u32_at(part.data, 0)? as usize;
    let base = crate::dxbc::u32_at(part.data, 4)? as usize;
    for i in 0..count {
        let at = base + i * 32;
        if crate::dxbc::u32_at(part.data, at + 12)? != 0 { continue; }
        let name_at = crate::dxbc::u32_at(part.data, at + 4)? as usize;
        let name = part.data.get(name_at..).and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let index = crate::dxbc::u32_at(part.data, at + 8)?;
        let mask = *part.data.get(at + 25).ok_or(ShaderError::Malformed("signature truncated"))?;
        *reads.entry((String::from_utf8_lossy(name).to_ascii_uppercase(), index)).or_insert(0) |= mask;
    }
    Ok(reads)
}

const UNMADE_MASK_JOIN: &str = "a lane-mask join of an untracked mask: a value the translation could not make";

struct EmitFailure {
    error: ShaderError,
    unmade_mask_join: bool,
}

impl From<ShaderError> for EmitFailure {
    fn from(error: ShaderError) -> Self {
        let unmade_mask_join = is_unmade_mask_join(&error);
        Self { error, unmade_mask_join }
    }
}

fn is_unmade_mask_join(error: &ShaderError) -> bool {
    matches!(error, ShaderError::Unsupported { what: UNMADE_MASK_JOIN, .. })
}

fn prove_mesh_spill_copies() -> bool {
    #[cfg(test)]
    if let Some(on) = PROVE_MESH_SPILL_COPIES.get() {
        return on;
    }
    baremetal_core::env_flag("BAREMETAL_PROVE_MESH_SPILL_COPIES", true)
}

#[cfg(test)]
thread_local! {
    static PROVE_MESH_SPILL_COPIES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn translate_kept(container: &[u8], options: Options, keep: Option<&lower::KeptOutputs>, stage: Option<HwStage>, fit: MeshFit) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let mut native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            stage.map_or(matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms), |want| p.stage == want)
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    if options.wave32_host && options.water_tile_lighting {
        water_tile_lighting::rewrite(&c.digest, &mut native);
    }
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let (p, st) = crate::range::build_with_thread_counts(
        &native.patched_code(),
        native.wave64,
        native.vgprs,
        options.thread_counts && native.stage == HwStage::Cs,
    )?;
    let guessed = graphics::is_guessed(&c);
    let computed_buffers =
        (guessed || native.stage == HwStage::Cs) && options.zero_copy_memory;
    let emit = |st: Result<structure::Structured, ShaderError>| -> Result<HostShader, EmitFailure> {
        let res = resource::track_graphics(
            &p, &native.layout, native.stage, st.as_ref().ok(), computed_buffers,
        )?;
        let io = io::raise_graphics(&p, &native, guessed)?;
        emit_kept(&c, &native, &p, &st?, &io, &res, options, keep, fit)
    };
    let result = emit(st);
    if native.stage == HwStage::Ms
        && native.wave64
        && result.as_ref().is_err_and(|failure| failure.unmade_mask_join)
        && prove_mesh_spill_copies()
    {
        return emit(structure::structure_spill_copies(&p)).or(result).map_err(|failure| failure.error);
    }
    result.map_err(|failure| failure.error)
}

/// The atlas kernels take the min/max of their lanes' grid cells, OR their
/// light masks, and shade only each lane's own set. The two kernels share
/// the same group size and have no LDS. Pin the code so unrelated kernels
/// keep their cross-half exchanges.
fn is_particle_light_atlas(native: &NativeProgram) -> bool {
    if !matches!(&native.io, crate::native::StageIo::Cs(cs)
        if native.wave64 && cs.threads == [64, 1, 1] && cs.lds_bytes() == 0)
    {
        return false;
    }
    let expected = match native.code.len() {
        27_584 => 0x8db0_3966_3694_a5cf_eb2d_e498_2372_9c5e,
        25_984 => 0xc69c_8941_c025_21df_8bf4_007d_5180_47be,
        28_992 => 0x2e57_1030_dd23_88ee_98b6_08eb_842e_c23c,
        27_776 => 0xe27f_2422_8013_b730_a64a_4e94_ca26_9845,
        _ => return false,
    };
    u128::from_be_bytes(container::md5(&native.code)) == expected
}

/// Emits a program whose earlier stages already ran, without write marks.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_with(c, native, p, st, io, res, Options::default())
}

/// [`emit`] made as `options` say. A refused compute program of one console wave on a 32-lane
/// host is tried again in lockstep (`lockstep.rs`); its refusal is then lockstep's.
pub fn emit_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    options: Options,
) -> Result<HostShader, ShaderError> {
    emit_kept(c, native, p, st, io, res, options, None, MeshFit::default()).map_err(|failure| failure.error)
}

/// Cheap O(N) pre-check before `SHADER_OPT` / lockstep / retry passes: detects provably
/// irrecoverable reads of a sampler-heap descriptor dword as data (flowing directly without
/// intervening PHIs, 3-XOR swaps, conditional selects, or spills into an effect instruction or
/// scalar branch in a reachable non-discard block).
///
/// Returns `None` whenever a sampler dword crosses a PHI join, spill, 3-XOR swap, or select so
/// valid shaders saved by `DEAD_LANES` or `SAMPLER_SWAPS` are never falsely rejected.
fn early_sampler_dword_refusal(
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    res: &resource::Resources,
) -> Option<ShaderError> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::{EXEC, Reg};
    use std::collections::{HashMap, HashSet};

    if !st.discards.is_empty() {
        return None;
    }

    let mut tainted: HashMap<ir::Value, u32> = HashMap::new();
    let mut scalar_sites: HashSet<(usize, usize)> = HashSet::new();
    for &(site, addr) in &res.scalar {
        scalar_sites.insert(site);
        if native.layout.get(addr.param).map(|rp| rp.root) != Some(RootType::SamplerHeap) {
            continue;
        }
        let inst = &p.blocks[site.0].insts[site.1];
        if inst.name().starts_with("s_buffer_load_dword") {
            continue;
        }
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            continue;
        };
        for k in 0..16u8 {
            if let Some(v) = inst.write(Reg::S(code + k)) {
                tainted.insert(v, (addr.offset / 4 + u32::from(k)) % 4);
            }
        }
    }
    if tainted.is_empty() {
        return None;
    }

    let mut def_inst_at: HashMap<ir::Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def_inst_at.insert(v, (b, i));
            }
        }
    }
    let def_of = |v: ir::Value| def_inst_at.get(&v).map(|&(b, i)| &p.blocks[b].insts[i]);
    let has_xor_swap = p.blocks.iter().any(|block| {
        block.insts.iter().any(|inst| {
            let halves = match inst.name() {
                "s_xor_b32" => 1,
                "s_xor_b64" => 2,
                _ => return false,
            };
            (0..halves).any(|h| structure::xored_back(inst, h, def_of).is_some())
        })
    });

    // Reverse post-order of blocks reachable from entry (excluding statically unreachable blocks).
    let mut visited = vec![false; p.blocks.len()];
    let mut post = Vec::with_capacity(p.blocks.len());
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            post.push(b);
            continue;
        }
        if visited[b] || st.reach.get(b).copied() == Some(structure::Bool::FALSE) {
            continue;
        }
        visited[b] = true;
        stack.push((b, true));
        for succ in p.blocks[b].exit.successors().into_iter().rev() {
            if !visited[succ] {
                stack.push((succ, false));
            }
        }
    }
    post.reverse();

    let reg_in_op = |op: &Operand, reg: Reg| -> bool {
        match (*op, reg) {
            (Operand::Scalar { code, dwords }, Reg::S(r)) => r >= code && r < code.saturating_add(dwords),
            (Operand::Vector { reg: v, dwords }, Reg::V(r)) => r >= v && r < v.saturating_add(dwords),
            _ => false,
        }
    };
    let is_const_zero_or_all_ones = |op: &Operand| {
        matches!(
            *op,
            Operand::Const(0x80 | 0xC1) | Operand::Literal(0 | u32::MAX)
        )
    };

    for &b in &post {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if res.waterfall.compares.contains(&(b, i)) {
                continue;
            }
            let name = inst.name();
            if matches!(name, "v_writelane_b32" | "v_readlane_b32") {
                continue;
            }
            let effect = matches!(inst.fields, Fields::Exp { .. })
                || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                || name.contains("store")
                || name.contains("atomic")
                || name == "s_barrier"
                || matches!(inst.fields, Fields::Ds { .. })
                    && !(name.starts_with("ds_read")
                        || name.starts_with("ds_swizzle")
                        || name.contains("permute"));

            // `s_mov_b64` lowers dword-by-dword (`lower.rs:8667`, `8280-8301`), so a clean half
            // beside a dead sampler dword stays usable (`Val::I32`). Propagate taint strictly
            // per-half and never into EXEC or mask registers.
            if name == "s_mov_b64" {
                if let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = &inst.fields
                    && let Some(&Operand::Scalar { code: s, .. }) = src.first()
                    && s != crate::gfx10::NULL
                {
                    for h in 0..2u8 {
                        if let Some(src_v) = inst.read(Reg::S(s + h))
                            && let Some(&dw) = tainted.get(&src_v)
                            && let Some(w) = inst.write(Reg::S(d + h))
                            && !matches!(Reg::S(d + h), Reg::S(c) if c == EXEC || c == EXEC + 1)
                            && !st.masks.contains_key(&w)
                            && !st.highs.contains_key(&w)
                        {
                            tainted.insert(w, dw);
                        }
                    }
                }
                continue;
            }

            // Find any data (non-descriptor, non-EXEC) read of a tainted sampler dword.
            let tainted_dword = inst.reads.iter().find_map(|&(reg, val)| {
                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    return None;
                }
                let descriptor_op = match &inst.fields {
                    Fields::Image { rsrc, sampler, .. } => {
                        reg_in_op(rsrc, reg) || sampler.as_ref().is_some_and(|s| reg_in_op(s, reg))
                    }
                    Fields::Buffer { rsrc, .. } => reg_in_op(rsrc, reg),
                    Fields::Smem { base, .. }
                        if name.starts_with("s_buffer_") || scalar_sites.contains(&(b, i)) =>
                    {
                        reg_in_op(base, reg)
                    }
                    _ => false,
                };
                if descriptor_op {
                    return None;
                }
                tainted.get(&val).copied()
            });

            let Some(dword) = tainted_dword else { continue };

            if effect || matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") {
                return Some(ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what: lower::SAMPLER_WORDS[dword as usize],
                });
            }

            // Instructions that write EXEC or a tracked lane mask take the mask-lowering path
            // (`lower.rs:8303-8334`), where SCC comes from mask ops rather than data evaluation.
            let writes_exec_or_mask = inst.writes.iter().any(|&(reg, w)| {
                matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    || st.masks.contains_key(&w)
                    || st.highs.contains_key(&w)
            });

            // Propagate conservatively through pure single-flow ALU ops (never selects/cmovs,
            // never 3-XOR swap chains, never masking with constant 0/-1, never EXEC/mask writers).
            let skip_prop = writes_exec_or_mask
                || matches!(
                    name,
                    "v_cndmask_b32"
                        | "s_cselect_b32"
                        | "s_cselect_b64"
                        | "s_cmov_b32"
                        | "s_cmov_b64"
                )
                || (has_xor_swap && matches!(name, "s_xor_b32" | "s_xor_b64"))
                || match &inst.fields {
                    Fields::Sop { src, .. }
                        if name.starts_with("s_and") || name.starts_with("s_or") =>
                    {
                        src.iter().any(is_const_zero_or_all_ones)
                    }
                    Fields::Valu(v)
                        if name.starts_with("v_and") || name.starts_with("v_or") =>
                    {
                        v.src.iter().any(is_const_zero_or_all_ones)
                    }
                    Fields::Sop { .. } | Fields::Valu(_) | Fields::Vintrp { .. } => false,
                    _ => true,
                };
            if !skip_prop {
                for &(_, w) in &inst.writes {
                    tainted.insert(w, dword);
                }
            }
        }
    }
    None
}

/// Features of `p` that decide whether sampler-specific retry passes can have any effect.
#[derive(Clone, Copy)]
struct SamplerRetryHints {
    has_writelane: bool,
    has_xor_swap: bool,
    try_data_joins: bool,
}

impl SamplerRetryHints {
    #[cfg(test)]
    const fn all() -> Self {
        Self {
            has_writelane: true,
            has_xor_swap: true,
            try_data_joins: true,
        }
    }

    fn of(p: &ir::Program) -> Self {
        let mut has_writelane = false;
        let mut has_xor = false;
        for block in &p.blocks {
            for inst in &block.insts {
                match inst.name() {
                    "v_writelane_b32" => has_writelane = true,
                    "s_xor_b32" | "s_xor_b64" => has_xor = true,
                    _ => {}
                }
            }
        }
        let has_xor_swap = if has_xor {
            let mut defs = std::collections::HashMap::new();
            for (b, block) in p.blocks.iter().enumerate() {
                for (i, inst) in block.insts.iter().enumerate() {
                    for &(_, v) in &inst.writes {
                        defs.insert(v, (b, i));
                    }
                }
            }
            let def_of = |v: ir::Value| defs.get(&v).map(|&(b, i)| &p.blocks[b].insts[i]);
            p.blocks.iter().any(|block| {
                block.insts.iter().any(|inst| {
                    let halves = match inst.name() {
                        "s_xor_b32" => 1,
                        "s_xor_b64" => 2,
                        _ => return false,
                    };
                    (0..halves).any(|h| structure::xored_back(inst, h, def_of).is_some())
                })
            })
        } else {
            false
        };
        Self {
            has_writelane,
            has_xor_swap,
            // `Lower::sampler_edge` unconditionally returns `false` since #130, so
            // `SAMPLER_DATA_JOINS` is a guaranteed no-op during real translation.
            try_data_joins: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_kept(
    c: &Container, native: &NativeProgram, p: &ir::Program, st: &structure::Structured,
    io: &io::Io, res: &resource::Resources, options: Options, keep: Option<&lower::KeptOutputs>, fit: MeshFit,
) -> Result<HostShader, EmitFailure> {
    let _clean = shader::CleanScope::new(options.shader_clean);
    // Fail fast on provably irrecoverable sampler-dword data reads BEFORE running expensive
    // `SHADER_OPT` (bit 512), paired-wave, or multi-round lockstep retry passes.
    if !options.sampler_words
        && let Some(err) = early_sampler_dword_refusal(native, p, st, res)
    {
        return Err(EmitFailure::from(err));
    }

    let local_atlas = options.particle_local_waves && options.wave32_host && is_particle_light_atlas(native);
    let options = Options {
        shadow_occlusion: options.bvh_no_hit
            && options.shadow_occlusion
            && native.stage == HwStage::Cs
            && bvh_visibility::writes_occlusion(p, st),
        particle_local_waves: false,
        ..options
    };
    if local_atlas {
        let local = Options { particle_local_waves: true, ..options };
        if let Ok(shader) = emit_fast(c, native, p, st, io, res, local, keep, fit) {
            return Ok(shader);
        }
    }
    let mut lockstep_cache = lockstep::Cache::default();
    // `BAREMETAL_SHADER_OPT` bit 512 (`lower::lockstep_first`): one split console wave with LDS
    // in lockstep where that writes fewer group barriers than the chain below (`paired_first`
    // takes only groups of several waves, so the chain is `emit_retried`). Run the chain first so
    // refused shaders fail without paying for an extra lockstep pass; when the chain succeeds,
    // compare against lockstep (reusing `lockstep_cache`) and keep whichever wrote fewer barriers.
    if lower::lockstep_first(native, p) && lockstep::fits(native, st, &options) {
        let (chain, chain_barriers) = counting_barriers(|| {
            emit_retried(&mut lockstep_cache, c, native, p, st, io, res, options, keep, fit)
        });
        if chain.is_err() {
            MADE_BARRIERS.set(chain_barriers);
            return chain;
        }
        let (lock, lock_barriers) = counting_barriers(|| {
            lockstep::retry_cached(&mut lockstep_cache, c, native, p, io, res, options, false)
        });
        if let Ok(lock) = lock
            && lockstep_wins(lock_barriers, chain_barriers)
        {
            MADE_BARRIERS.set(lock_barriers);
            return Ok(lock);
        }
        MADE_BARRIERS.set(chain_barriers);
        return chain;
    }
    if paired_first(native, p, st, &options) {
        // Lockstep's paired form before the communicating schedule (round 3): see `paired_first`.
        // Only the fast translation or the paired form itself is taken here, never the rest of
        // `emit_retried`'s chain (the per-lane scalar join shortcut, unrolled loops, lockstep with
        // barriers in group loops): for anything else the options as given decide, as before.
        let paired = Options { no_comm_waves: true, ..options };
        match emit_fast(c, native, p, st, io, res, paired, keep, fit) {
            Ok(s) => return Ok(s),
            Err(ShaderError::Unsupported { .. }) => {
                if let Ok(s) =
                    lockstep::retry_cached(&mut lockstep_cache, c, native, p, io, res, paired, false)
                {
                    return Ok(s);
                }
            }
            Err(_) => {}
        }
    }
    emit_retried(&mut lockstep_cache, c, native, p, st, io, res, options, keep, fit)
}

thread_local! {
    /// The group barriers (`dx.op.barrier` calls) written in the last program [`emit_fast`] made on
    /// this thread; read through [`counting_barriers`].
    static MADE_BARRIERS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// `emit`'s result and the group barriers of the program it returns: those of the last program
/// [`emit_fast`] made during it (each way of the chain ends in `emit_fast`, and none makes a
/// program it then drops), or `None` when it made none.
fn counting_barriers<T, E>(emit: impl FnOnce() -> Result<T, E>) -> (Result<T, E>, Option<usize>) {
    MADE_BARRIERS.set(None);
    let r = emit();
    (r, MADE_BARRIERS.take())
}

/// Bit 512's choice: lockstep's translation where both were counted and it writes strictly fewer
/// group barriers than the chain's. Pure, for testing.
fn lockstep_wins(lockstep: Option<usize>, chain: Option<usize>) -> bool {
    matches!((lockstep, chain), (Some(l), Some(c)) if l < c)
}

/// Whether a program the communicating schedule may take (round 3: LDS, title barriers or
/// atomics in a wave64 group of several console waves on a 32-lane host) tries lockstep's paired
/// form first. Both run every console wave's branches alike, but the schedule makes each
/// exchange between the two host halves of a console wave a group rendezvous (two barriers and a
/// slot store and load per thread), while the paired form holds both halves in one host thread
/// and needs no barrier of its own: one 16x16 world reduction with 22 first-lane reads took
/// 10.86 ms a dispatch through the schedule (#334; docs/native-host-2.md, "Paired form before the
/// communicating schedule"). The schedule stays the fallback for what the paired form refuses
/// (a title barrier its waves may reach unevenly, for one).
///
/// Programs with an atomic keep the schedule (`lower::atomic`: buffer, global and image atomics,
/// and every LDS instruction other than a plain read, write, swizzle or permute, so LDS atomics
/// such as `ds_add_u32`, `ds_append`/`ds_consume`, GWS and ordered count): no Metal test covers
/// the paired form's atomics in a group of several console waves yet, and none of them was
/// measured slow.
fn paired_first(native: &NativeProgram, p: &ir::Program, st: &structure::Structured, options: &Options) -> bool {
    let crate::native::StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    !options.no_comm_waves
        && options.paired_waves
        && native.wave64
        && lanes > 64
        && lockstep::fits(native, st, options)
        && lower::communicates(native, p)
        && !p.blocks.iter().flat_map(|b| &b.insts).any(lower::atomic)
}

/// [`emit_kept`] with `options` as they are: [`emit_plain`], then lockstep's swap retry.
#[allow(clippy::too_many_arguments)]
fn emit_retried(
    lockstep_cache: &mut lockstep::Cache,
    c: &Container, native: &NativeProgram, p: &ir::Program, st: &structure::Structured,
    io: &io::Io, res: &resource::Resources, options: Options, keep: Option<&lower::KeptOutputs>, fit: MeshFit,
) -> Result<HostShader, EmitFailure> {
    let hints = SamplerRetryHints::of(p);
    let mut tries = || {
        let r = emit_plain(lockstep_cache, c, native, p, st, io, res, options, keep, fit);
        // Last, swaps judged by what they give back (`structure::lockstep_swaps`), only where
        // every other way refuses, so what translated without it keeps its output (#221's
        // review). Still refused: the earlier reason.
        match r {
            Err(e @ ShaderError::Unsupported { .. }) if lockstep::fits(native, st, &options) => {
                lockstep::retry_cached(lockstep_cache, c, native, p, io, res, options, true).map_err(|_| e)
            }
            r => r,
        }
    };
    retry_dead_lanes_with(hints, options.sampler_words, &mut tries)
}

/// Whether `e` is the refusal of a lane-mask join whose data a host lane has no bit of.
fn host_lanes(e: &ShaderError) -> bool {
    matches!(e, ShaderError::Unsupported { what, .. } if *what == lower::HOST_LANES)
}

#[cfg(test)]
fn retry_dead_lanes(mut emit: impl FnMut() -> Result<HostShader, ShaderError>) -> Result<HostShader, EmitFailure> {
    retry_dead_lanes_with(SamplerRetryHints::all(), false, &mut emit)
}

fn retry_dead_lanes_with(
    hints: SamplerRetryHints,
    sampler_words: bool,
    emit: &mut dyn FnMut() -> Result<HostShader, ShaderError>,
) -> Result<HostShader, EmitFailure> {
    match emit() {
        // Refused for a lane-mask join whose data a host lane does not know its bit of: once more
        // with the demanded-lanes proof taking wave64 and lane branches (`lower::HOST_LANE_JOINS`),
        // so what translated keeps its output (#102). Still refused: the first reason.
        Err(e @ ShaderError::Unsupported { what, .. }) if what == lower::HOST_LANES && !lower::DEAD_LANES.get() => {
            let _dead = Raised::new(&lower::DEAD_LANES);
            let _joins = Raised::new(&lower::HOST_LANE_JOINS);
            emit().map_err(|_| EmitFailure::from(e))
        }
        // Refused for a descriptor dword with no host value: everything again with the
        // demanded-lanes proof (`lower::DEAD_LANES`), so what translated without it keeps its
        // output. Still refused: the earlier reason.
        Err(e @ ShaderError::Unsupported { what, .. }) if lower::no_host_value(what) && !lower::DEAD_LANES.get() => {
            let _dead = Raised::new(&lower::DEAD_LANES);
            let mut r = emit();
            // Still refused, and for a sampler's dword: run only the sampler retries whose
            // relevant instructions exist in the program (`hints`).
            if let Err(ShaderError::Unsupported { what: later, .. }) = r
                && [what, later]
                    .iter()
                    .any(|w| lower::SAMPLER_WORDS.contains(w))
            {
                let _samplers = Raised::new(&lower::SAMPLER_JOINS);
                if hints.has_writelane {
                    r = emit().or(r);
                }
                if r.is_err() {
                    let _data = Raised::new(&lower::SAMPLER_DATA_JOINS);
                    if hints.try_data_joins {
                        r = emit().or(r);
                    }
                    if r.is_err() {
                        let _swaps = Raised::new(&lower::SAMPLER_SWAPS);
                        let last = if hints.has_xor_swap { Some(emit()) } else { None };
                        let mut sampler = match &last {
                            Some(res) => matches!(res, Err(ShaderError::Unsupported { what, .. })
                                if lower::SAMPLER_WORDS.contains(what)),
                            None => matches!(&r, Err(ShaderError::Unsupported { what, .. })
                                if lower::SAMPLER_WORDS.contains(what)),
                        };
                        if let Some(last) = last {
                            r = last.or(r);
                        }
                        if r.is_err() && sampler && hints.has_writelane {
                            let _spills = Raised::new(&lower::SAMPLER_SPILL_JOINS);
                            let spill = emit();
                            sampler = matches!(&spill, Err(ShaderError::Unsupported { what, .. })
                                if lower::SAMPLER_WORDS.contains(what));
                            r = spill.or(r);
                        }
                        // Retry 7: only after tries 1..6 still refused for a sampler's dword,
                        // read sampler words from the host's companion raw SRV (`t3, space 2`, #11).
                        if r.is_err() && sampler && sampler_words {
                            let _words = Raised::new(&lower::SAMPLER_WORDS_LOAD);
                            r = emit().or(r);
                        }
                    }
                }
            }
            r.map_err(|later| EmitFailure {
                // Keep the first diagnostic if mesh spill proof cannot finish the translation.
                unmade_mask_join: is_unmade_mask_join(&later),
                error: e,
            })
        }
        r => r.map_err(EmitFailure::from),
    }
}

/// A thread-local switch raised until dropped, so a panic in a try (the corpus sweep catches
/// them) does not leave it on for the next program.
struct Raised(&'static std::thread::LocalKey<std::cell::Cell<bool>>);

impl Raised {
    fn new(flag: &'static std::thread::LocalKey<std::cell::Cell<bool>>) -> Self {
        flag.set(true);
        Self(flag)
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

/// [`emit_retried`] without its swap retry: the fast path, lockstep, and the barrier fallbacks.
#[allow(clippy::too_many_arguments)]
fn emit_plain(
    lockstep_cache: &mut lockstep::Cache,
    c: &Container, native: &NativeProgram, p: &ir::Program, st: &structure::Structured,
    io: &io::Io, res: &resource::Resources, options: Options, keep: Option<&lower::KeptOutputs>, fit: MeshFit,
) -> Result<HostShader, ShaderError> {
    let r = match emit_fast(c, native, p, st, io, res, options, keep, fit) {
        Err(ShaderError::Unsupported { what, .. }) if lockstep::fits(native, st, &options) => {
            let r = lockstep::retry_cached(lockstep_cache, c, native, p, io, res, options, false);
            if r.is_err() && what == lower::SCALAR_LANE_JOIN {
                // shortcut: lanes that skipped an arm keep their own edge's scalar there, which
                // is not the console's; until lockstep takes these programs it is what they had.
                lower::PER_LANE_SCALAR_JOINS.set(true);
                let fast = emit_fast(c, native, p, st, io, res, options, keep, fit);
                lower::PER_LANE_SCALAR_JOINS.set(false);
                // Still refused: lockstep's reason, as before.
                fast.or(r)
            } else {
                r
            }
        }
        r => r,
    };
    match r {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && (what == lower::UNPROVED_TITLE_BARRIER || what == lockstep::UNEVEN_BARRIER) =>
        {
            // Last, when the unroller cannot take the loop (a trip count that is not made of
            // constants): lockstep with barriers in loops the whole group runs alike (#273). The
            // first unproved barrier stays the diagnostic if this retry also refuses a barrier.
            unrolled(c, native, options, keep, fit).map_or_else(
                || {
                    if what != lockstep::UNEVEN_BARRIER || lockstep::GROUP_LOOPS.get() {
                        return r;
                    }
                    lockstep::GROUP_LOOPS.set(true);
                    let looped = lockstep::retry_cached(lockstep_cache, c, native, p, io, res, options, false);
                    lockstep::GROUP_LOOPS.set(false);
                    // Once all the barriers are proved, report any remaining lowering
                    // failure at its own instruction. Keep the first unproved barrier otherwise.
                    match looped {
                        Err(ShaderError::Unsupported { what: lockstep::UNEVEN_BARRIER, .. }) => r,
                        result => result,
                    }
                },
                Ok,
            )
        }
        r => r,
    }
}

/// A compute program refused for a title barrier, translated again with each loop of a constant
/// trip count that holds a barrier unrolled (`unroll.rs`). None when there is no such loop or the
/// unrolled program is refused too (the refusal stays the original's).
fn unrolled(
    c: &Container, native: &NativeProgram, options: Options, keep: Option<&lower::KeptOutputs>, fit: MeshFit,
) -> Option<HostShader> {
    let code = unroll::barrier_loops(&native.patched_code(), native.wave64, native.vgprs)?;
    let native = NativeProgram { code, ..native.clone() };
    let (p, st) =
        crate::range::build_with_thread_counts(&native.code, native.wave64, native.vgprs, options.thread_counts).ok()?;
    let st = st.ok()?;
    let res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), options.zero_copy_memory).ok()?;
    let io = io::raise_graphics(&p, &native, graphics::is_guessed(c)).ok()?;
    // The swap retry stays `emit_kept`'s last step, after this and #273's loop rule.
    let mut cache = lockstep::Cache::default();
    emit_plain(&mut cache, c, &native, &p, &st, &io, &res, options, keep, fit).ok()
}

/// [`emit_with`] without the lockstep fallback, preserving linked signatures.
#[allow(clippy::too_many_arguments)]
fn emit_fast(
    c: &Container, native: &NativeProgram, p: &ir::Program, st: &structure::Structured,
    io: &io::Io, res: &resource::Resources, options: Options, keep: Option<&lower::KeptOutputs>, fit: MeshFit,
) -> Result<HostShader, ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    if pixel {
        for e in outputs.iter_mut().filter(|e| e.kind == 16) {
            // Metal Shader Converter maps a target's output from red onward, whatever column
            // the element starts at: start every target at red, so that an export of only blue
            // and alpha (or alpha alone) stays in those channels. The stores' columns and the
            // written mask follow the element.
            e.cols += e.col;
            e.col = 0;
            if e.comp == 9 && e.index < 8 && options.integer_targets >> e.index & 1 != 0 {
                e.comp = 5;
            }
        }
    }
    if let (false, Some((texcoords, halves))) = (pixel, options.pixel_reads) {
        let copied = |n: u32| options.copy_params.iter().any(|&from| u32::from(from) == n + 1);
        // Past every row the program had: an export finds its parameter's element by row.
        let first = outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        outputs.retain(|e| match e.name.as_str() {
            graphics::HALF => false,
            "TEXCOORD" if e.kind == 0 => (e.index < 32 && texcoords >> e.index & 1 != 0) || copied(e.index),
            _ => true,
        });
        for (row, i) in (first..).zip((0..64u32).filter(|&i| halves >> i & 1 != 0)) {
            outputs.push(container::SigElement {
                name: graphics::HALF.into(),
                index: i,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
        }
    }
    if !pixel && options.extra_params != 0 {
        let mut row = outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        for n in (0..32u32).filter(|n| options.extra_params >> n & 1 != 0) {
            // By name: a `HALF` element (`graphics::HALF`) of another parameter may have index n.
            if outputs.iter().any(|e| e.kind == 0 && e.index == n && e.name == "TEXCOORD") {
                continue;
            }
            outputs.push(container::SigElement {
                name: "TEXCOORD".into(),
                index: n,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
            row += 1;
        }
    }
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = |st, res| lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs: inputs.clone(),
        outputs: outputs.clone(),
        prims: prims.clone(),
        mesh_stride,
        mesh_fit: fit,
        view_marks: options.view_marks,
        atomic_locks: options.atomic_locks,
        bias_as_gradients: options.bias_as_gradients,
        narrow_waves: options.narrow_waves,
        wave32_host: options.wave32_host,
        zero_copy_memory: options.zero_copy_memory,
        volume_uav_range: options.volume_uav_range,
        rect_list: options.rect_list,
        copy_params: options.copy_params,
        bvh_no_hit: options.bvh_no_hit,
        builder_fenced: options.builder_fenced,
    };
    let guessed = graphics::is_guessed(c);
    // `BAREMETAL_HW_RT=safe`/`2` selects find_bvh_walks sites (TLS also set by tests).
    let l = match lower::bvh::with_hw_rt_safe_sites(lower::bvh::hw_rt_safe_env(), || {
        lower::lower_graphics_pruned(&parts(st, res), guessed, keep, options)
    }) {
        // A console wave the host splits needs both halves at each group
        // barrier, and lanes that left early for the end never arrive.
        // Kept on to the end with EXEC off (`ir::keep_lanes_to_end`), they do.
        Err(e @ ShaderError::Unsupported { what, .. })
            if options.wave32_host
                && native.stage == HwStage::Cs
                && matches!(what, lower::DIVERGENT_EXCHANGE | lower::SPLIT_LDS) =>
        {
            let Some(q) = ir::keep_lanes_to_end(p) else {
                return Err(e);
            };
            return emit_fast(c, native, &q, &structure::structure(&q)?, io, res, options, keep, fit);
        }
        // Discarded lanes kept on as helpers can read what no surviving
        // lane does (a register only killed lanes skipped writing); such a
        // program kills them as the console does (`structure::killing`).
        Err(first) if !st.discards.is_empty() => {
            let st = structure::killing(p)?;
            let res = resource::track_graphics(
                p, &native.layout, native.stage, Some(&st), guessed && options.zero_copy_memory,
            )?;
            match lower::bvh::with_hw_rt_safe_sites(lower::bvh::hw_rt_safe_env(), || {
                lower::lower_graphics_pruned(&parts(&st, &res), guessed, keep, options)
            }) {
                // A descriptor or sampler dword: its own retries (`retry_dead_lanes`, the
                // `SAMPLER_*` chain) may still translate the killing form, so it stays the error.
                l @ Err(ShaderError::Unsupported { what, .. }) if lower::no_host_value(what) => l?,
                // Both forms refused, the first at a host-lanes join: that refusal, so its retry
                // (`retry_dead_lanes`, `lower::HOST_LANE_JOINS`) runs on the first form, as for a
                // program with no discard. Only once both refused, so what translated keeps its
                // output (#102).
                Err(_) if host_lanes(&first) && !lower::DEAD_LANES.get() => return Err(first),
                l => l?,
            }
        }
        l => l?,
    };
    MADE_BARRIERS.set(Some(l.barriers));
    Ok(HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        memory: l.memory,
        memory_writes: l.memory_writes,
        view_addresses: l.view_addresses,
        sampler_words: l.sampler_words,
        heap: l.heap,
        heap_writes: l.heap_writes,
        view_marks: l.view_marks,
        splits: l.splits,
        table_entries: l.table_entries,
        uses_hw_rt: l.uses_hw_rt,
    })
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }

    #[test]
    fn the_translation_switches_list_only_those_set() {
        use super::switches_from;
        assert_eq!(switches_from(|_| None), "");
        let set = |name: &str| match name {
            "BAREMETAL_DEBUG_PS_RED" => Some("1".into()),
            "BAREMETAL_NO_ORDERED_ATOMICS" => Some("".into()),
            "BAREMETAL_DEBUG_ELSEWHERE" => Some("1".into()),
            _ => None,
        };
        assert_eq!(
            switches_from(set),
            "BAREMETAL_DEBUG_PS_RED=1\nBAREMETAL_NO_ORDERED_ATOMICS=\n"
        );
    }

    /// Every switch the translator reads from the environment is a translation
    /// switch (part of the cache key), or one of those that are keyed another
    /// way or change no translation. A new environment read of a `BAREMETAL_`
    /// switch in `emit` fails here until it is put in one of the two lists.
    #[test]
    fn every_environment_switch_the_translator_reads_is_keyed() {
        // Keyed by `loop_limit`; a D3D12 device choice; paths of tools and
        // test programs.
        const NOT_TRANSLATION: &[&str] = &[
            "BAREMETAL_SHADER_LOOP_LIMIT",
            "BAREMETAL_SHADER_CENSUS",
            "BAREMETAL_TRACE_CONSOLE_FLOW",
            "BAREMETAL_WARP",
            "BAREMETAL_PC_DXC",
            "BAREMETAL_DXIL",
            "BAREMETAL_DEBUG_MISSING",
            "BAREMETAL_MSC_DYLIB",
        ];
        fn files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    files(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.to_string_lossy().ends_with("_tests.rs")
                {
                    out.push(path);
                }
            }
        }
        let mut paths = Vec::new();
        files(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit"),
            &mut paths,
        );
        let mut read = Vec::new();
        for path in &paths {
            for line in std::fs::read_to_string(path).unwrap().lines() {
                let Some(at) = line.find("env::var") else {
                    continue;
                };
                let rest = &line[at..];
                if let Some(start) = rest.find("\"BAREMETAL_") {
                    let name = &rest[start + 1..];
                    read.push(name[..name.find('"').unwrap()].to_string());
                }
            }
        }
        assert!(
            read.iter().any(|n| n == "BAREMETAL_DEBUG_PS_RED"),
            "the scan finds the reads: {read:?}"
        );
        for name in &read {
            assert!(
                TRANSLATION_SWITCHES.contains(&name.as_str())
                    || NOT_TRANSLATION.contains(&name.as_str()),
                "{name} is read while translating but is in neither list"
            );
        }
    }
    use super::container::SigElement;
    #[cfg(windows)]
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    #[test]
    fn with_f16_packed_disabled_forces_off_and_restores() {
        let before = f16_packed_enabled();
        with_f16_packed_disabled(|| {
            assert!(!f16_packed_enabled());
        });
        assert_eq!(f16_packed_enabled(), before);
    }

    #[test]
    fn bitcode_opt_passes_for_stage_applies_ps_override_only_to_pixel() {
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(v) => unsafe { std::env::set_var("BAREMETAL_BITCODE_OPT_PS", v) },
                    None => unsafe { std::env::remove_var("BAREMETAL_BITCODE_OPT_PS") },
                }
            }
        }
        let _restore = Restore(std::env::var_os("BAREMETAL_BITCODE_OPT_PS"));
        let ps = "0xb83ff01f";
        unsafe { std::env::set_var("BAREMETAL_BITCODE_OPT_PS", ps) };
        let expected = bitcode_opt_passes_for(Some(ps), rt_diet_enabled());
        let base = bitcode_opt_passes();
        assert_eq!(bitcode_opt_passes_for_stage(HwStage::Ps), expected);
        assert_eq!(bitcode_opt_passes_for_stage(HwStage::Cs), base);
        assert_eq!(bitcode_opt_passes_for_stage(HwStage::Vs), base);
    }

    // The original compute path built relative-move ranges with full entry EXEC,
    // then structured the resulting program again for a thread-count dispatch.
    fn translate_compute_before(
        container: &[u8],
        options: Options,
    ) -> Result<HostShader, ShaderError> {
        let c = Container::parse(container)?;
        let native = crate::native_programs(c.part(FourCC::ACCC).unwrap().data)?.remove(0);
        let (mut p, mut st) =
            crate::range::build(&native.patched_code(), native.wave64, native.vgprs)?;
        if options.thread_counts {
            p.thread_counts = true;
            st = structure::structure(&p);
        }
        let res =
            resource::track_graphics(&p, &native.layout, native.stage, st.as_ref().ok(), false)?;
        let io = io::raise_graphics(&p, &native, false)?;
        emit_with(&c, &native, &p, &st?, &io, &res, options)
    }

    fn branching_compute(wave32: bool, tail: &[u32]) -> Vec<u8> {
        use crate::native::tests::{fspx, fspx_resource};
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF06_8002, // s_cmp_eq_u32 s2, 0 (root constant)
            0xBF85_0002, // s_cbranch_scc1 to second add
            0x4A00_0081, // v_add_nc_u32 v0, 1, v0
            0xBF82_0001, // s_branch join
            0x4A00_0082, // v_add_nc_u32 v0, 2, v0
        ];
        words.extend_from_slice(tail);
        words.extend([
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let records = [
            fspx_resource(2, 0, 0, 0, 2, 0),
            fspx_resource(3, 3, 0, 0, 4, 1),
        ];
        let part = fspx(&code, 5 << 1, [64, 1, 1], wave32, &records);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    }

    #[test]
    fn thread_count_translation_matches_the_original_compute_path() {
        let relative = [
            0x7E02_0282, // v_mov_b32 v1, 2
            0x3604_0081, // v_and_b32 v2, 1, v0
            0x7E02_0502, // v_readfirstlane_b32 s1, v2
            0xBEFC_0301, // s_mov_b32 m0, s1
            0x7E00_8700, // v_movrels_b32 v0, v0 (index 0 or 1)
        ];
        for wave32 in [true, false] {
            for tail in [&[][..], &relative[..]] {
                let c = branching_compute(wave32, tail);
                for thread_counts in [false, true] {
                    let options = Options {
                        thread_counts,
                        ..Options::default()
                    };
                    let expected = translate_compute_before(&c, options).unwrap();
                    let actual = translate_with(&c, options).unwrap();
                    assert_eq!(actual, expected); // DXIL and all host binding metadata
                    assert_eq!(
                        actual.user_data.iter().any(|u| u.slot == DISPATCH_THREADS),
                        thread_counts
                    );
                }
            }
        }
    }

    #[test]
    fn thread_count_translation_preserves_compute_refusals() {
        for wave32 in [true, false] {
            let c = branching_compute(wave32, &[0x9486_FF00, 0x0008_0008, 0x7E00_0206]); // s_bfe_u64 s[6:7], s[0:1], 0x80008; v_mov_b32 v0, s6
            for thread_counts in [false, true] {
                let options = Options {
                    thread_counts,
                    ..Options::default()
                };
                let expected = translate_compute_before(&c, options).unwrap_err();
                assert!(
                    matches!(
                        expected,
                        ShaderError::Unsupported {
                            what: "s_bfe_u64",
                            ..
                        }
                    ),
                    "{expected}"
                );
                assert_eq!(translate_with(&c, options).unwrap_err(), expected);
            }
        }
    }

    #[test]
    fn indexed_move_initializes_an_input_before_its_first_use() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Case {
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        }
        use Case::*;

        // A two-block do-while loop writes v[M0] from v2, then exports v1.
        // On the first two passes M0 selects v0 and v1 respectively. Both
        // registers initially contain raw perspective-center barycentrics.
        let words = |case| {
            let init = match case {
                WrongStart => 0xbe80_0382,   // s_mov_b32 s0, 2
                Wrap => 0xbe80_03c1,         // s_mov_b32 s0, -1
                UnknownStart => 0x8000_8080, // s_add_u32 s0, 0, 0
                _ => 0xbe80_0380,            // s_mov_b32 s0, 0
            };
            let mut w = vec![init, 0x7e04_0281, 0xbf82_0000]; // v_mov_b32 v2, 1; s_branch header
            let latch = w.len();
            if case == EarlyExit {
                w.extend([0xbf06_8000, 0xbf85_0000]); // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 exit
            }
            w.push(0xbe80_0302); // s_mov_b32 s0, s2
            let header = w.len();
            w[2] |= (header - 3) as u32;
            w.push(0xbefc_0300); // s_mov_b32 m0, s0
            w.push(match case {
                SkippedSlot => 0x8102_8200, // s_add_i32 s2, s0, 2
                Decrement => 0x8102_c100,   // s_add_i32 s2, s0, -1
                _ => 0x8102_8100,           // s_add_i32 s2, s0, 1
            });
            if case == ReadBeforeWrite {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            if case == MaskedWrite {
                w.extend([0x7d84_0480, 0xbe84_3c6a]); // v_cmp_eq_u32 vcc, 0, v2; s_and_saveexec_b32 s4, vcc_lo
            }
            w.push(match case {
                SourceIsOld => 0x7e00_8501, // v_movreld_b32 v0, v1
                NonzeroBase => 0x7e02_8502, // v_movreld_b32 v1, v2
                _ => 0x7e00_8502,           // v_movreld_b32 v0, v2
            });
            if case == MaskedWrite {
                w.push(0x887e_047e);
            } // s_or_b32 exec_lo, exec_lo, s4
            if case == ReadOnBackedge {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            let branch = if case == DivergentExit {
                w.push(0x7d84_0480); // v_cmp_eq_u32 vcc, 0, v2
                0xbf87_0000 // s_cbranch_vccnz latch
            } else {
                w.push(if matches!(case, ShortLoop | NonzeroBase) {
                    0xbf06_8102
                } else {
                    0xbf06_8402
                }); // s_cmp_eq_u32 s2, 1/4
                if case == ClobberedScc {
                    w.push(0xbf06_8000); // s_cmp_eq_u32 s0, 0 exits on the first pass
                }
                0xbf84_0000 // s_cbranch_scc0 latch
            };
            let rel = latch as i32 - (w.len() as i32 + 1);
            w.push(branch | u32::from(rel as u16));
            let exit = w.len();
            if case == EarlyExit {
                w[latch + 1] |= (exit - latch - 2) as u32;
            }
            let output = if matches!(case, ReadBeforeWrite | ReadOnBackedge) {
                3
            } else {
                1
            };
            w.extend([0xf800_1801, output, 0xbf81_0000]); // exp mrt0.x done vm; s_endpgm
            w
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let sig = super::container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &sig)]);
        let c = Container::parse(&bytes).unwrap();
        for case in [
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        ] {
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words(case).iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let shader = emit(&c, &native, &p, &st, &io, &res);
            // A raw barycentric read (the input not initialized first) is declared as
            // `SV_Barycentrics`: the program then reads the input, not the value moved in.
            let raw = |s: &super::HostShader| s.dxil.windows(15).any(|w| w == b"SV_Barycentrics");
            if matches!(case, Complete | NonzeroBase) {
                let shader = shader.unwrap();
                assert!(!raw(&shader), "{case:?}: reads the raw barycentric");
                assert!(
                    Container::parse(&shader.dxil)
                        .unwrap()
                        .part(FourCC::DXIL)
                        .is_some()
                );
                #[cfg(windows)]
                if let Ok(mut validator) =
                    validator::Validator::load(validator::Validator::default_path().as_deref())
                {
                    let mut dxil = shader.dxil;
                    validator.validate(&mut dxil).unwrap();
                    eprintln!("synthetic {case:?} SDK valid bytes={}", dxil.len());
                }
            } else {
                eprintln!("synthetic {case:?} {:?}", shader.as_ref().err());
                assert!(
                    match &shader {
                        Ok(s) => raw(s),
                        Err(e) => matches!(
                            e,
                            ShaderError::Unsupported { what: "barycentrics read directly", .. }
                        ),
                    },
                    "{case:?}: {:?}",
                    shader.as_ref().err()
                );
            }
        }
    }

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    #[test]
    fn immediate_sampler_slots_distinguish_comparison_uses() {
        let words = [
            0xBE81_0380u32, // s_mov_b32 s1, 0
            0xF40C_0000,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[0:1], null
            0xBE88_0380, // s_mov_b32 s8, 0
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xBE8B_0380, // s_mov_b32 s11, 0
            0x7E00_02F0, // v_mov_b32 v0, 0.5 (comparison reference)
            0x7E02_02F0, // v_mov_b32 v1, 0.5 (u)
            0x7E04_02F0, // v_mov_b32 v2, 0.5 (v)
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xF080_0108,
            0x0040_0301, // image_sample v3, v[1:2], s[0:7], s[8:11]
            0xF0A0_0108,
            0x0040_0400, // image_sample_c v4, v[0:2], s[0:7], s[8:11]
            0xF0BC_0108,
            0x0040_0500, // image_sample_c_lz v5, v[0:2], s[0:7], s[8:11]
            0xF080_0108,
            0x0040_0601, // image_sample v6, v[1:2], s[0:7], s[8:11]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_180F,
            0x0605_0403, // exp mrt0, v3, v4, v5, v6 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 7,
            layout: vec![crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let output = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[output], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();

        let sampler = StaticSampler::from_words([0; 4]);
        let comparison = StaticSampler {
            filter: sampler.filter | 0x80,
            ..sampler
        };
        assert_eq!(out.samplers, [[0; 4]; 2]);
        assert_eq!(out.static_samplers, [sampler, comparison]);
        #[cfg(windows)]
        if let Some(path) = super::validator::Validator::default_path() {
            let mut v = super::validator::Validator::load(Some(&path)).unwrap();
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask is
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let host = match super::host::Host::new(false) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 device ({e}); skipped");
                return;
            }
        };
        let ps = super::HostShader {
            splits: Vec::new(),
            table_entries: Vec::new(),
            uses_hw_rt: false,
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            sampler_words: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                splits: Vec::new(),
                table_entries: Vec::new(),
                uses_hw_rt: false,
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                sampler_words: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
            })
        };
        let ps = file("BAREMETAL_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("BAREMETAL_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        // D3DMetal under Wine does not check the hash, so it accepts both.
        // SAFETY: ntdll is always loaded; both names end with a NUL.
        let wine = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            GetProcAddress(
                GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                c"wine_get_version".as_ptr().cast(),
            )
        }
        .is_some();
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        let digests: &[&[u8]] = if wine { &[] } else { &[&[0u8; 16], &wrong] };
        for &digest in digests {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    #[test]
    fn dead_lane_retry_exposes_a_later_mask_join_for_spill_proof() {
        let first = || ShaderError::Unsupported { offset: 4, what: "a descriptor read only as data" };
        for (what, unmade_mask_join) in [(UNMADE_MASK_JOIN, true), ("another refusal", false)] {
            let attempts = std::cell::Cell::new(0);
            let failure = retry_dead_lanes(|| {
                attempts.set(attempts.get() + 1);
                if lower::DEAD_LANES.get() {
                    Err(ShaderError::Unsupported { offset: 16, what })
                } else {
                    Err(first())
                }
            }).unwrap_err();
            assert_eq!(attempts.get(), 2);
            assert!(!lower::DEAD_LANES.get());
            assert_eq!(failure.error, first());
            assert_eq!(failure.unmade_mask_join, unmade_mask_join);
        }
    }

    /// A program refused for a lane-mask join whose data a host lane has no bit of gets one more
    /// try with `lower::DEAD_LANES` and `lower::HOST_LANE_JOINS` up, never earlier, and both down
    /// after; refused again, it keeps the first reason (#102). It is the last try: the sampler
    /// tries (`SAMPLER_JOINS`, `SAMPLER_DATA_JOINS`, `SAMPLER_SWAPS`, `SAMPLER_SPILL_JOINS`) stay
    /// down, even when that try refuses for a sampler's dword.
    #[test]
    fn a_host_lanes_join_gets_a_retry_with_wave64_lane_branches() {
        let shader = triangle_mesh(TRIANGLE).unwrap();
        let first = || ShaderError::Unsupported { offset: 4, what: lower::HOST_LANES };
        for made in [true, false] {
            let attempts = std::cell::Cell::new(0);
            let r = retry_dead_lanes(|| {
                attempts.set(attempts.get() + 1);
                let samplers = lower::SAMPLER_JOINS.get()
                    || lower::SAMPLER_DATA_JOINS.get()
                    || lower::SAMPLER_SWAPS.get()
                    || lower::SAMPLER_SPILL_JOINS.get()
                    || lower::SAMPLER_WORDS_LOAD.get();
                match (attempts.get(), lower::DEAD_LANES.get(), lower::HOST_LANE_JOINS.get(), samplers) {
                    (1, false, false, false) => Err(first()),
                    (2, true, true, false) if made => Ok(shader.clone()),
                    (2, true, true, false) => Err(ShaderError::Unsupported { offset: 8, what: lower::SAMPLER_WORDS[0] }),
                    tried => panic!("try {tried:?}"),
                }
            });
            assert_eq!(attempts.get(), 2);
            assert!(!lower::DEAD_LANES.get() && !lower::HOST_LANE_JOINS.get());
            match r {
                Ok(s) => assert!(made && s == shader),
                Err(failure) => assert!(!made && failure.error == first()),
            }
        }
    }

    /// A program the demanded-lanes retry still refuses for a sampler's dword gets a third try
    /// with `lower::SAMPLER_JOINS` (and `DEAD_LANES`) up, and, refused again, a fourth with
    /// `lower::SAMPLER_DATA_JOINS` up too, then a fifth with `lower::SAMPLER_SWAPS` up too, and,
    /// if the fifth refuses for a sampler's dword, a sixth with `lower::SAMPLER_SPILL_JOINS` up
    /// too, never earlier: each try sees the later switches down, so what it translates keeps its
    /// output (#102). All are down after, and later tries that fail too leave the earlier errors.
    /// The host-lanes retry (`lower::HOST_LANE_JOINS`) is never one of them, even when a try
    /// refuses for a host-lanes join: each chain follows from its own first refusal, so the tries
    /// end.
    #[test]
    fn a_sampler_dword_the_retry_refuses_gets_up_to_four_more_tries() {
        let shader = triangle_mesh(TRIANGLE).unwrap();
        let refused = |offset, what| ShaderError::Unsupported { offset, what };
        // The try that translates (3 to 6, or none), and what the tries that fail refuse for.
        for (made_by, why) in [
            (3, lower::SAMPLER_WORDS[1]),
            (4, lower::SAMPLER_WORDS[1]),
            (5, lower::SAMPLER_WORDS[1]),
            (6, lower::SAMPLER_WORDS[1]),
            (0, lower::SAMPLER_WORDS[1]),
            (0, UNMADE_MASK_JOIN),
        ] {
            let attempts = std::cell::Cell::new(0);
            let r = retry_dead_lanes(|| {
                attempts.set(attempts.get() + 1);
                assert!(!lower::HOST_LANE_JOINS.get());
                let switches = (
                    lower::DEAD_LANES.get(),
                    lower::SAMPLER_JOINS.get(),
                    lower::SAMPLER_DATA_JOINS.get(),
                    lower::SAMPLER_SWAPS.get(),
                    lower::SAMPLER_SPILL_JOINS.get(),
                );
                match (attempts.get(), switches) {
                    (1, (false, false, false, false, false)) => {
                        Err(refused(4, lower::SAMPLER_WORDS[0]))
                    }
                    (2, (true, false, false, false, false)) => Err(refused(8, lower::HOST_LANES)),
                    (3, (true, true, false, false, false))
                    | (4, (true, true, true, false, false))
                    | (5, (true, true, true, true, false))
                    | (6, (true, true, true, true, true))
                        if attempts.get() == made_by =>
                    {
                        Ok(shader.clone())
                    }
                    (3, (true, true, false, false, false))
                    | (4, (true, true, true, false, false))
                    | (5, (true, true, true, true, false))
                    | (6, (true, true, true, true, true)) => Err(refused(16, why)),
                    tried => panic!("try {tried:?}"),
                }
            });
            // A fifth try refused for anything but a sampler's dword gets no sixth.
            let tries = match (made_by, why) {
                (0, UNMADE_MASK_JOIN) => 5,
                (0, _) => 6,
                _ => made_by,
            };
            assert_eq!(attempts.get(), tries);
            assert!(
                !lower::DEAD_LANES.get()
                    && !lower::SAMPLER_JOINS.get()
                    && !lower::SAMPLER_DATA_JOINS.get()
                    && !lower::SAMPLER_SWAPS.get()
                    && !lower::SAMPLER_SPILL_JOINS.get()
                    && !lower::SAMPLER_WORDS_LOAD.get()
            );
            match r {
                Ok(made) => assert!(made_by != 0 && made == shader),
                Err(failure) => {
                    assert_eq!(made_by, 0);
                    assert_eq!(failure.error, refused(4, lower::SAMPLER_WORDS[0]));
                    // The retry's error, not a later try's.
                    assert!(!failure.unmade_mask_join);
                }
            }
        }
    }

    /// Retry 7 (`lower::SAMPLER_WORDS_LOAD`) runs ONLY when `sampler_words == true` AND tries
    /// 1..6 still refused for a sampler's dword, never earlier, and resets to `false` after.
    #[test]
    fn retry_7_loads_sampler_words_only_after_earlier_tries_refuse_for_sampler_words() {
        let shader = triangle_mesh(TRIANGLE).unwrap();
        let refused = |offset, what| ShaderError::Unsupported { offset, what };
        for (made_by, why) in [
            (3, lower::SAMPLER_WORDS[1]),
            (6, lower::SAMPLER_WORDS[1]),
            (7, lower::SAMPLER_WORDS[1]),
            (0, lower::SAMPLER_WORDS[1]),
            (0, UNMADE_MASK_JOIN),
        ] {
            let attempts = std::cell::Cell::new(0);
            let mut emit = || {
                attempts.set(attempts.get() + 1);
                assert!(!lower::HOST_LANE_JOINS.get());
                let switches = (
                    lower::DEAD_LANES.get(),
                    lower::SAMPLER_JOINS.get(),
                    lower::SAMPLER_DATA_JOINS.get(),
                    lower::SAMPLER_SWAPS.get(),
                    lower::SAMPLER_SPILL_JOINS.get(),
                    lower::SAMPLER_WORDS_LOAD.get(),
                );
                match (attempts.get(), switches) {
                    (1, (false, false, false, false, false, false)) => {
                        Err(refused(4, lower::SAMPLER_WORDS[0]))
                    }
                    (2, (true, false, false, false, false, false)) => {
                        Err(refused(8, lower::HOST_LANES))
                    }
                    (3, (true, true, false, false, false, false))
                    | (4, (true, true, true, false, false, false))
                    | (5, (true, true, true, true, false, false))
                    | (6, (true, true, true, true, true, false))
                    | (7, (true, true, true, true, false, true))
                        if attempts.get() == made_by =>
                    {
                        Ok(shader.clone())
                    }
                    (3, (true, true, false, false, false, false))
                    | (4, (true, true, true, false, false, false))
                    | (5, (true, true, true, true, false, false))
                    | (6, (true, true, true, true, true, false))
                    | (7, (true, true, true, true, false, true)) => Err(refused(16, why)),
                    tried => panic!("try {tried:?}"),
                }
            };
            let r = retry_dead_lanes_with(SamplerRetryHints::all(), true, &mut emit);
            // A fifth try refused for anything but a sampler's dword gets no sixth or seventh.
            let tries = match (made_by, why) {
                (0, UNMADE_MASK_JOIN) => 5,
                (0, _) => 7,
                _ => made_by,
            };
            assert_eq!(attempts.get(), tries);
            assert!(
                !lower::DEAD_LANES.get()
                    && !lower::SAMPLER_JOINS.get()
                    && !lower::SAMPLER_DATA_JOINS.get()
                    && !lower::SAMPLER_SWAPS.get()
                    && !lower::SAMPLER_SPILL_JOINS.get()
                    && !lower::SAMPLER_WORDS_LOAD.get()
            );
            match r {
                Ok(made) => assert!(made_by != 0 && made == shader),
                Err(failure) => {
                    assert_eq!(made_by, 0);
                    assert_eq!(failure.error, refused(4, lower::SAMPLER_WORDS[0]));
                    assert!(!failure.unmade_mask_join);
                }
            }
        }
    }

    #[test]
    fn direct_sampler_dword_data_read_refuses_before_shader_opt_and_lockstep_passes() {
        use crate::native::tests::{fspx, fspx_resource};

        let bytes_of = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let options = Options {
            wave32_host: true,
            sampler_words: false,
            ..Default::default()
        };

        for dword in 0..4u32 {
            let r = 24 + dword;
            // Wave64 64-lane compute shader with LDS (eligible for `SHADER_OPT` bit 512
            // `lockstep_first` and `lockstep::fits`) that samples with `s[24:27]` and then reads
            // sampler dword `s<r>` directly as data into `buffer_store_dword`.
            let code = vec![
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
                0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
                0xBE8D_0380, // s_mov_b32 s13, 0
                0xF40C_0406,
                0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
                0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
                0xBE8F_0380, // s_mov_b32 s15, 0
                0xF408_0607,
                0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xF09C_0F08,
                0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
                0x7E04_0200 | r, // v_mov_b32 v2, s<r> (direct sampler-dword data read)
                0xBF8C_3F70, // s_waitcnt vmcnt(0)
                0x0604_0504, // v_add_f32 v2, v4, v2
                0xE070_0000,
                0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
                0xBF81_0000, // s_endpgm
            ];
            // Declare 256 bytes of LDS (PGM_RSRC2 bits [23:15] = 1) so `SHADER_OPT` bit 512
            // (`lockstep_first`) is armed.
            let part = fspx(
                &bytes_of(&code),
                (8 << 1) | (1 << 15),
                [64, 1, 1],
                false,
                &[fspx_resource(3, 3, 0, 0, 4, 0)],
            );
            let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);

            lower::SHADER_OPT_BITS.set(Some(64 | 128 | 512 | 1024));
            lockstep::RETRY_CALLS.set(0);
            let err = translate_with(&container, options).err();
            let lockstep_calls = lockstep::RETRY_CALLS.get();
            lower::SHADER_OPT_BITS.set(None);

            assert!(
                matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword as usize]),
                "dword {dword}: {err:?}"
            );
            assert_eq!(
                lockstep_calls, 0,
                "dword {dword}: refused sampler-dword data read must fail fast before SHADER_OPT/lockstep passes"
            );
        }
    }

    #[test]
    fn large_refused_sampler_dword_compute_shader_fails_fast() {
        use crate::native::tests::{fspx, fspx_resource};

        let bytes_of = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
            0x7E04_021A, // v_mov_b32 v2, s26 (sampler dword 2 read as data)
        ];
        // Pad to ~32 KiB of real VALU work (8,000 instructions) so running multiple lowering/lockstep
        // retries would be visibly expensive, while fail-fast returns immediately.
        code.extend(std::iter::repeat_n(0x0604_0504, 8_000)); // v_add_f32 v2, v4, v2
        code.extend([
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [64, 1, 1],
            false,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
        let options = Options {
            wave32_host: true,
            sampler_words: false,
            ..Default::default()
        };

        lower::SHADER_OPT_BITS.set(Some(64 | 128 | 512 | 1024));
        lockstep::RETRY_CALLS.set(0);
        let err = translate_with(&container, options).err();
        let lockstep_calls = lockstep::RETRY_CALLS.get();
        lower::SHADER_OPT_BITS.set(None);

        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[2]),
            "{err:?}"
        );
        assert_eq!(lockstep_calls, 0);
    }

    #[test]
    fn s_mov_b64_with_clean_half_beside_sampler_dword_translates_cleanly() {
        use crate::native::tests::{fspx, fspx_resource};

        let bytes_of = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let options = Options {
            wave32_host: true,
            ..Default::default()
        };

        let build = |overwrite_reg: u32, read_copied_reg: u32| {
            // Sample with s[24:27], overwrite one half of s[24:25] with constant 1, copy the
            // 64-bit pair via `s_mov_b64 s[28:29], s[24:25]`, and store `read_copied_reg`.
            let code = vec![
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
                0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
                0xBE8D_0380, // s_mov_b32 s13, 0
                0xF40C_0406,
                0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
                0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
                0xBE8F_0380, // s_mov_b32 s15, 0
                0xF408_0607,
                0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xF09C_0F08,
                0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
                0xBE80_0381 | (overwrite_reg << 16), // s_mov_b32 s<overwrite_reg>, 1
                0xBE9C_0418, // s_mov_b64 s[28:29], s[24:25]
                0x7E04_0200 | read_copied_reg, // v_mov_b32 v2, s<read_copied_reg>
                0xBF8C_3F70, // s_waitcnt vmcnt(0)
                0x0604_0504, // v_add_f32 v2, v4, v2
                0xE070_0000,
                0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
                0xBF81_0000, // s_endpgm
            ];
            let part = fspx(
                &bytes_of(&code),
                8 << 1,
                [32, 1, 1],
                true,
                &[fspx_resource(3, 3, 0, 0, 4, 0)],
            );
            crate::dxbc::build(&[(FourCC::ACCC, &part)])
        };

        // Low half clean (s24 = 1), high half dead sampler dword 1 (s25): reading s28 succeeds
        // without triggering Retry 7 (`sampler_words == false`).
        let low_clean = translate_with(&build(24, 28), options);
        assert!(low_clean.as_ref().is_ok_and(|s| !s.sampler_words), "clean low half must translate: {:?}", low_clean.err());

        // High half clean (s25 = 1), low half dead sampler dword 0 (s24): reading s29 succeeds
        // without triggering Retry 7 (`sampler_words == false`).
        let high_clean = translate_with(&build(25, 29), options);
        assert!(high_clean.as_ref().is_ok_and(|s| !s.sampler_words), "clean high half must translate: {:?}", high_clean.err());

        // Reading the still-tainted half (s29 when s25 held sampler dword 1) still fails fast
        // when `sampler_words == false`.
        lockstep::RETRY_CALLS.set(0);
        let tainted_half = translate_with(&build(24, 29), Options { sampler_words: false, ..options }).err();
        assert!(
            matches!(tainted_half, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[1]),
            "tainted high half must fail fast with dword 1: {tainted_half:?}"
        );
        assert_eq!(lockstep::RETRY_CALLS.get(), 0);
    }

    #[test]
    fn translated_bindless_compute_shaders_split_unbounded_textures_and_buffers() {
        use crate::native::tests::{fspx, fspx_resource};

        let bytes_of = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let options = Options {
            wave32_host: true,
            ..Default::default()
        };

        // (1) Dynamically-indexed bindless texture SRV only (output to bounded table UAV).
        let tex_only_code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (table UAV)
            0x7E18_0500, // v_readfirstlane_b32 s12, v0 (dynamic index)
            0x8E0C_850C, // s_lshl_b32 s12, s12, 5 (index * 32)
            0x800C_0C06, // s_add_u32 s12, s6, s12 (resource heap + dynamic offset)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0 (bindless texture SRV)
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0 (sampler)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let tex_part = fspx(
            &bytes_of(&tex_only_code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        let tex_shader = translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &tex_part)]), options)
            .expect("bindless texture-only shader should translate");
        let tex_access = tex_shader.stage_heap_access();
        assert!(tex_access.unbounded, "{tex_access:?}");
        assert!(tex_shader.unbounded_textures(), "{tex_access:?}");
        assert!(!tex_shader.unbounded_buffers(), "{tex_access:?}");

        // (2) Dynamically-indexed bindless raw buffer SRV (output to bounded table UAV).
        let buf_only_code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (table UAV)
            0x7E18_0500, // v_readfirstlane_b32 s12, v0 (dynamic index)
            0x8E0C_850C, // s_lshl_b32 s12, s12, 5 (index * 32)
            0x800C_0C06, // s_add_u32 s12, s6, s12 (resource heap + dynamic offset)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF408_0406,
            0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0 (bindless buffer SRV)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE030_0000,
            0x8004_0400, // buffer_load_dword v4, off, s[16:19], 0
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let buf_part = fspx(
            &bytes_of(&buf_only_code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        let buf_shader = translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &buf_part)]), options)
            .expect("bindless buffer-only shader should translate");
        let buf_access = buf_shader.stage_heap_access();
        assert!(buf_access.unbounded, "{buf_access:?}");
        assert!(!buf_shader.unbounded_textures(), "{buf_access:?}");
        assert!(buf_shader.unbounded_buffers(), "{buf_access:?}");
    }

    /// Triangle (0, 1, 2), each corner's 9-bit index in its 10-bit field.
    const TRIANGLE: u32 = 1 << 10 | 2 << 20;
    /// The edge flags of the three corners (bits 9, 19 and 29).
    const EDGE_FLAGS: u32 = 1 << 9 | 1 << 19 | 1 << 29;
    /// The culling bit.
    const CULL: u32 = 1 << 31;

    /// A one-wave (32-lane) triangle mesh program whose lanes all export
    /// primitive `prim` and, as vertex `lane`, the position
    /// (lane & 1 ? 3 : -1, lane & 2 ? 3 : -1, 0.5, 1): triangle (0, 1, 2)
    /// covers the whole target.
    fn triangle_mesh(prim: u32) -> Result<HostShader, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, prim
            prim,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let osg1 = container::signature(&[position], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// A primitive export's corners are 9-bit indices: the edge flag above
    /// each (bits 9, 19, 29) is no part of it. Masking ten bits made a
    /// flagged corner index 512 or more, past any mesh program's vertices
    /// (the draw test below shows the triangle). Flagged, unflagged and
    /// culled exports translate, and dxil.dll, where there is one, takes
    /// each module.
    #[test]
    fn primitive_export_indices_drop_the_edge_flags() {
        #[cfg(windows)]
        let mut validator = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        )
        .ok();
        for prim in [
            TRIANGLE,
            TRIANGLE | EDGE_FLAGS,
            TRIANGLE | EDGE_FLAGS | CULL,
        ] {
            let ms = triangle_mesh(prim).unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            let _ = &ms;
            #[cfg(windows)]
            if let Some(v) = validator.as_mut() {
                v.validate(&mut ms.dxil.clone())
                    .unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            }
        }
    }

    /// A triangle mesh program on the host GPU and on WARP (where they have
    /// mesh shaders): triangle (0, 1, 2) covers the target with its corners'
    /// edge flags set as without them; with the culling bit, nothing is lit.
    #[test]
    #[cfg(windows)]
    fn edge_flagged_triangles_draw_as_unflagged_ones() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ps = constant_color();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                eprintln!("no mesh shaders on the {label} device; skipped");
                continue;
            }
            for (prim, culled) in [
                (TRIANGLE, false),
                (TRIANGLE | EDGE_FLAGS, false),
                (TRIANGLE | EDGE_FLAGS | CULL, true),
            ] {
                let ms = triangle_mesh(prim).unwrap();
                let root = host
                    .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &ms.dxil, &ps)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![(0, Root::Constants(vec![0]))],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                let lit = texels.iter().filter(|t| t[3] != 0.0).count();
                if culled {
                    assert_eq!(lit, 0, "{label}, {prim:#x}: a culled triangle lit texels");
                    continue;
                }
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]),
                    "{label}, {prim:#x}: {lit} of 256 texels lit"
                );
            }
            eprintln!("{label}: edge-flagged triangles drew");
            ran += 1;
        }
        if ran == 0 {
            eprintln!("no device with mesh shaders; skipped");
        }
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// Emits a pixel program of `words` with these inputs and signatures.
    fn emit_pixel(
        words: &[u32],
        inputs: Vec<crate::native::PsInput>,
        input_addr: u32,
        isg1: &[u8],
        osg1: &[u8],
    ) -> Result<HostShader, ShaderError> {
        emit_pixel_kept(words, inputs, input_addr, isg1, osg1, None, Options::default())
    }

    /// [`emit_pixel`] linked to a producer: only the inputs in `keep` stay in the signature.
    fn emit_pixel_kept(
        words: &[u32],
        inputs: Vec<crate::native::PsInput>,
        input_addr: u32,
        isg1: &[u8],
        osg1: &[u8],
        keep: Option<&lower::KeptOutputs>,
        options: Options,
    ) -> Result<HostShader, ShaderError> {
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, isg1), (FourCC::OSG1, osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native)?;
        let out = emit_kept(&c, &native, &p, &st, &io, &res, options, keep, MeshFit::default())
            .map_err(|failure| failure.error)?;
        // dxil.dll, where there is one, checks the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        Ok(out)
    }

    #[test]
    fn quad_sample_mask_adds_position_and_host_data_to_the_pixel_shader() {
        let has = |data: &[u8], name: &[u8]| data.windows(name.len()).any(|w| w == name);
        let words = [
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_180F, 0, // exp mrt0, v0, v0, v0, v0 done vm
            0xBF81_0000,
        ];
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        for has_position in [false, true] {
            let inputs = if has_position { &[("SV_Position", 3, false)][..] } else { &[] };
            let isg1 = rows(inputs, true);
            let off = emit_pixel(&words, vec![], 0, &isg1, &osg1).unwrap();
            let on = emit_pixel_kept(
                &words, vec![], 0, &isg1, &osg1, None,
                Options { quad_sample_mask: true, ..Options::default() },
            ).unwrap();
            assert!(off.user_data.is_empty());
            assert_eq!(on.user_data, [UserData {
                index: 0, slot: QUAD_SAMPLE_MASK, root: crate::native::RootType::Constants, dword: 0,
            }]);
            assert!(has(&on.dxil, b"SV_Position"));
            assert_ne!(on.dxil, off.dxil);
        }
    }

    /// A float4 element per row (16-bit ones declared so in the part).
    fn rows(elements: &[(&str, u8, bool)], input: bool) -> Vec<u8> {
        let els: Vec<SigElement> = elements
            .iter()
            .enumerate()
            .map(|(row, &(name, kind, _))| SigElement {
                name: name.into(),
                index: if kind == 3 { 0 } else { row as u32 },
                kind,
                comp: 9,
                interp: 0,
                row: Some(row as u32),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            })
            .collect();
        let mut part = container::signature(&els, input);
        for (row, &(.., half)) in elements.iter().enumerate() {
            if half {
                part[8 + 32 * row + 16] = 6;
            }
        }
        part
    }

    /// Attribute 0 in row 0, 16-bit (one value per dword) or not.
    fn texcoord(fp16: bool) -> crate::native::PsInput {
        crate::native::PsInput {
            usage: crate::native::Usage::Generic,
            row: 0,
            mask: 1,
            attr: 0,
            flat: false,
            fp16,
            pack2: false,
            row2: 0,
        }
    }

    /// Two 16-bit values per dword, linked: parameter 0 packs TEXCOORD0 (dwords 0-1) and
    /// TEXCOORD1 (dwords 2-3), and the program reads only dword 2's low half (TEXCOORD1.x). A
    /// link prunes TEXCOORD0 and narrows TEXCOORD1 to x; the half is still found by the declared
    /// signature's packing. Before, the pruned signature was packed again, parameter 0 was gone
    /// and the pair was refused ("a packed input half no element holds").
    #[test]
    fn a_packed_half_is_found_in_the_declared_layout_after_a_link_prunes_inputs() {
        let words = [
            0xD742_0002, 0x0202_0080, // v_interp_p1ll_f16 v2, v0, attr0.z
            0xD75A_0003, 0x040A_0280, // v_interp_p2_f16 v3, v1, attr0.z, v2
            0x7E08_1703, // v_cvt_f32_f16 v4, v3
            0xF800_180F,
            0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
            0xBF81_0000,
        ];
        let inputs = || {
            vec![crate::native::PsInput { mask: 0b1111, pack2: true, row2: 1, ..texcoord(true) }]
        };
        let isg1 = rows(&[("TEXCOORD", 0, true), ("TEXCOORD", 0, true)], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let reads = |host: &HostShader| -> lower::KeptOutputs {
            let mut reads = pixel_input_reads(&host.dxil).unwrap();
            reads.retain(|_, mask| *mask != 0);
            reads
        };
        let full = emit_pixel(&words, inputs(), 1 << 1, &isg1, &osg1).unwrap();
        let keep = reads(&full);
        assert_eq!(keep, [(("TEXCOORD".to_string(), 1), 1)].into_iter().collect());
        let linked = emit_pixel_kept(&words, inputs(), 1 << 1, &isg1, &osg1, Some(&keep), Options::default()).unwrap();
        // The linked program reads the same element, now alone in its signature.
        assert_eq!(reads(&linked), keep);
        let c = Container::parse(&linked.dxil).unwrap();
        let sig = signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
        let arbitrary: Vec<_> = sig.iter().filter(|e| e.kind == 0).map(|e| (e.index, e.col, e.cols)).collect();
        assert_eq!(arbitrary, [(1, 0, 1)]);
    }

    /// A 16-bit read of an input no stage data marks 16-bit is refused saying which: an f16
    /// interpolation of it, or its high half.
    #[test]
    fn a_16_bit_read_of_a_32_bit_input_says_which() {
        let program = |interp: [u32; 4], inputs: Vec<crate::native::PsInput>| {
            let words = [
                interp[0],
                interp[1],
                interp[2],
                interp[3],
                0x7E08_1703, // v_cvt_f32_f16 v4, v3
                0xF800_180F,
                0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
                0xBF81_0000,
            ];
            let isg1 = rows(&[("TEXCOORD", 0, true)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, inputs, 1 << 1, &isg1, &osg1).unwrap_err().to_string()
        };
        // v_interp_p1ll_f16 v2, v0, attr0.x; v_interp_p2_f16 v3, v1, attr0.x, v2
        let p1ll = [0xD742_0002, 0x0202_0000, 0xD75A_0003, 0x040A_0200];
        // The same, both with `high`.
        let high = [0xD742_0002, 0x0202_0100, 0xD75A_0003, 0x040A_0300];
        let prefix = "a 16-bit read of a 32-bit input: ";
        for (interp, inputs, why) in [
            (p1ll, vec![texcoord(false)], "an f16 interpolation of an input not marked 16-bit"),
            (high, vec![texcoord(false)], "the high half of an input not marked 16-bit"),
        ] {
            let err = program(interp, inputs);
            assert!(err.contains(&format!("{prefix}{why}")), "{err}");
        }
    }

    /// A 16-bit result written over a first interpolation half keeps that
    /// half's high 16 bits, which have no host form: what reads only the low
    /// half translates, a read of the whole dword does not.
    #[test]
    fn a_half_over_a_first_interpolation_half_reads_as_a_half() {
        let program = |read: u32| {
            let words = [
                0xD742_0002u32,
                0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
                0xD75A_0003,
                0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
                0xCC21_0002,
                0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
                read,        // v4 from v2
                0xF800_180F,
                0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
                0xBF81_0000,
            ];
            let isg1 = rows(&[("TEXCOORD", 0, true)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(true)], 1 << 1, &isg1, &osg1)
        };
        program(0x7E08_1702).unwrap(); // v_cvt_f32_f16 v4, v2
        program(0x3408_0490).unwrap(); // v_lshlrev_b32 v4, 16, v2
        let whole = program(0x7E08_0302).unwrap_err(); // v_mov_b32 v4, v2
        assert!(whole.to_string().contains("first half"), "{whole}");
        let part = program(0x3408_0488).unwrap_err(); // v_lshlrev_b32 v4, 8, v2
        assert!(part.to_string().contains("first half"), "{part}");
    }

    /// A pixel export before the `done` one, both under a lane guard (EXEC
    /// narrowed without a branch): the lanes outside it are discarded at the
    /// `done` export, so the first one stores in every lane. With EXEC
    /// restored before the `done` export those lanes would write only the
    /// second target, which stays refused.
    #[test]
    fn an_export_before_a_discarding_done_export_stores_unguarded() {
        let program = |restore: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0080,    // v_cmpx_lt_f32 exec, 0, v0
                0xF800_000F,
                0x0000_0000, // exp mrt0, v0, v0, v0, v0
            ];
            words.extend(restore);
            words.extend([
                0xF800_181F,
                0x0000_0000, // exp mrt1, v0, v0, v0, v0 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false), ("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![], 1 << 8, &isg1, &osg1)
        };
        program(&[]).unwrap();
        let e = program(&[0xBEFE_0300]).unwrap_err(); // s_mov_b32 exec_lo, s0
        assert!(e.to_string().contains("a conditional export"), "{e}");
    }

    /// A wave32 pixel program of `words` (its `v0` is the pixel's position X), lowered.
    fn lower_pixel_words(words: &[u32]) -> lower::Lowered {
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 1 << 8, // v0 = Position.x
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![position],
            outputs: vec![target],
            prims: Vec::new(),
            mesh_stride: 0,
            mesh_fit: Default::default(),
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: false,
            zero_copy_memory: false,
            volume_uav_range: false,
            rect_list: false,
            copy_params: [0; 32],
            bvh_no_hit: false,
            builder_fenced: false,
            view_marks: false,
        })
        .expect("lower")
    }

    /// `v_readfirstlane_b32` of a non-uniform VGPR (`v0`) under a narrowed EXEC with no branch
    /// around it (a `v_cmpx` guard): `Lower::split_first_lane` takes it, so a helper lane inside
    /// the guard takes its own value instead of EXEC's first lane's, which the host's ballot never
    /// names, and one outside keeps the first lane's (#147). Before, this arm returned the first
    /// lane's value in every lane.
    #[test]
    fn a_helper_lane_reads_its_own_value_under_a_narrowed_first_lane_read() {
        let l = lower_pixel_words(&[
            0x7C22_0080, // v_cmpx_lt_f32 exec, 0, v0 (narrows EXEC, no branch)
            0x7E02_0500, // v_readfirstlane_b32 s1, v0
            0x7E08_0201, // v_mov_b32 v4, s1
            0xF800_180F,
            0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
            0xBF81_0000, // s_endpgm
        ]);
        assert_eq!(l.helper_lane_calls, 1, "a helper lane must read its own value, not EXEC's first lane's");
        assert_eq!(l.helper_lane_inside, 1, "only inside the read's guard");
    }

    /// The compiler reuses the j register (`v_mov` under a kill's EXEC) and
    /// interpolates in the other lanes: those still hold j, which
    /// structurisation's lane conditions prove. Interpolating in the lanes
    /// the copy ran in stays refused.
    #[test]
    fn an_interpolation_after_j_is_reused_in_other_lanes_translates() {
        let program = |other_lanes: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0480,    // v_cmpx_lt_f32 exec, 0, v2
                0x7E02_0280,    // v_mov_b32 v1, 0
            ];
            words.extend(other_lanes);
            words.extend([
                0xC80C_0000, // v_interp_p1_f32 v3, v0, attr0.x
                0xC80D_0001, // v_interp_p2_f32 v3, v1, attr0.x
                0xBEFE_0300, // s_mov_b32 exec_lo, s0
                0xF800_180F,
                0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("TEXCOORD", 0, false), ("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(false)], 1 << 1 | 1 << 8, &isg1, &osg1)
        };
        program(&[0x8A7E_7E00]).unwrap(); // s_andn2_b32 exec_lo, s0, exec_lo
        let e = program(&[]).unwrap_err();
        assert!(e.to_string().contains("computed barycentrics"), "{e}");
    }

    /// Two elements sharing a row, the one at the higher channels listed
    /// first (as console signatures have them): the signature part keeps
    /// them in element order within the row, as the validator does.
    #[test]
    fn elements_sharing_a_row_keep_their_order() {
        let el = |index, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col,
            cols,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(&[el(1, 1, 2), el(0, 0, 1)], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        emit_pixel(&words, vec![texcoord(false)], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// Pull-model barycentrics (`SPI_PS_INPUT_ADDR` bit 3: `<I/W, J/W, 1/W>`) and `POS_W_FLOAT`
    /// (bit 11: `1/W`) emit valid DXIL containers: reading `<I/W, J/W, 1/W>` without an existing
    /// `SV_Position` declares both `SV_Position` and `SV_Barycentrics`, while reading only `1/W`
    /// (pull-model index 2 or `POS_W_FLOAT`) declares no `SV_Barycentrics` (#557).
    #[test]
    fn pull_model_barycentrics_and_pos_w_emit_with_or_without_sv_position() {
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let empty_isg1 = container::signature(&[], true);
        let has = |s: &HostShader, name: &[u8]| s.dxil.windows(name.len()).any(|w| w == name);

        let all_three = [
            0x7E06_02F2u32, // v_mov_b32 v3, 1.0
            0xF800_180F,
            0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
            0xBF81_0000,
        ];
        let out = emit_pixel(&all_three, vec![], 1 << 3, &empty_isg1, &osg1).unwrap();
        assert!(has(&out, b"SV_Position") && has(&out, b"SV_Barycentrics"));

        let narrow_pos = container::signature(
            &[SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 2,
                usage: 0,
                half: false,
            }],
            true,
        );
        let out_narrow = emit_pixel(&all_three, vec![], 1 << 3, &narrow_pos, &osg1).unwrap();
        assert!(has(&out_narrow, b"SV_Position") && has(&out_narrow, b"SV_Barycentrics"));

        let rcp_w_only = [
            0xF800_180F,
            0x0202_0202, // exp mrt0 v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let out_rcp = emit_pixel(&rcp_w_only, vec![], 1 << 3, &empty_isg1, &osg1).unwrap();
        assert!(has(&out_rcp, b"SV_Position") && !has(&out_rcp, b"SV_Barycentrics"));

        let pos_w = [
            0x7E02_5500, // v_rcp_f32 v1, v0
            0xF800_180F,
            0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            0xBF81_0000,
        ];
        let out_pos_w = emit_pixel(&pos_w, vec![], 1 << 11, &narrow_pos, &osg1).unwrap();
        assert!(has(&out_pos_w, b"SV_Position") && !has(&out_pos_w, b"SV_Barycentrics"));
    }

    /// An unread float input packed beside the front face (as console
    /// signatures have it when the float was `nointerpolation`) takes the
    /// row's constant mode: DXIL wants one mode per row.
    #[test]
    fn a_row_keeps_one_interpolation_mode() {
        let el = |name: &str, kind, comp, row, col| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(
            &[
                el("TEXCOORD", 0, 9, 0, 0),
                el("SV_IsFrontFace", 13, 5, 0, 1),
                el("COLOR", 0, 9, 1, 0),
            ],
            true,
        );
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let color = crate::native::PsInput {
            row: 1,
            ..texcoord(false)
        };
        emit_pixel(&words, vec![color], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// The LLVM text `dxc -dumpbin` prints for a DXIL container, when dxc
    /// is installed.
    #[cfg(windows)]
    fn dump_dxil(container: &[u8]) -> Option<String> {
        let dxc = match std::env::var_os("BAREMETAL_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!("baremetal-interp-{}.dxil", std::process::id()));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[cfg(windows)]
    #[test]
    fn interpolated_f16_writes_the_op_sel_half_with_modifiers() {
        // p1_f32 v2, v0, attr0.x; then a p2_f16 completing it into v2.
        let p2 = |dst_high: bool, omod: u32, clamp: bool| {
            let vgpr = |n: u32| 256 + n;
            let mut w0 = 0x35u32 << 26 | 0x35au32 << 16 | 2;
            if dst_high {
                w0 |= 1 << 14; // op_sel[3]: the high destination half.
            }
            if clamp {
                w0 |= 1 << 15;
            }
            let w1 = vgpr(1) << 9 | vgpr(2) << 18;
            [w0, w1 | omod << 27]
        };
        let dump = |dst_high: bool, omod: u32, clamp: bool| {
            let [w0, w1] = p2(dst_high, omod, clamp);
            let words = [
                0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
                w0,
                w1, // v_interp_p2_f16 v2, attr0, v1, v0
                0xF800_180F,
                0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
                0xBF81_0000,
            ];
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: true,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage, half| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0, true)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15, false)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            super::emit(&c, &native, &p, &st, &io, &res).unwrap().dxil
        };
        let (Some(low), Some(high)) = (
            dump_dxil(&dump(false, 0, false)),
            dump_dxil(&dump(true, 1, true)),
        ) else {
            eprintln!("no dxc.exe; DXIL check skipped");
            return;
        };
        // The low-half write keeps the destination's high half.
        assert!(low.contains("-65536"), "low write keeps the high half");
        // The high-half write shifts the result up by 16.
        assert!(high.contains("shl i32"), "op_sel[3] writes the high half");
        // omod mul:2 and clamp (dx.op.unary.f32, opcode 7) are applied.
        assert!(high.contains("2.000000e+00"), "omod multiplies by two");
        assert!(
            high.contains("dx.op.unary.f32(i32 7"),
            "clamp saturates the result"
        );
        assert!(!low.contains("dx.op.unary.f32(i32 7"));
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }
}
