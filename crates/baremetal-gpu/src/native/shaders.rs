//! Title shaders on the native host: the console container translated to DXIL for a 32-lane
//! host (`Options { wave32_host: true, .. }`: the console's wave64 compute programs run as two host
//! waves), DXIL to a Metal library through the converter (`create_compute_pipeline` and
//! `create_render_pipeline` on the backend: every library is its own file name, because Metal
//! keeps libraries by URL), pipelines cached by the content of their DXIL, and what the host
//! cannot run refused, logged and counted instead of failing the submission.
//!
//! Title memory at addresses the shader computes is found through the page table of
//! `baremetal_shader`'s "Title memory", which `super::addr` fills with views of the pools
//! themselves (the pool-offset contract). What a translated shader needs
//! from the host that this one does not give yet, and is refused for: buffer views read from the
//! heap by index, and the write marks and view addresses of the shadow-copy design. Graphics
//! pipelines are given the page table as compute ones are, for the vertex and the pixel stage
//! ([`gfx_page_table`]). See docs/metal-backend.md.

use super::list::{Binding, ComputePso};
use super::state::{self, Graphics};
use super::title::{why, MeshRefusal, Pipe, Title};
use std::collections::HashMap;
use std::rc::Rc;
use baremetal_backend::resources::*;
use baremetal_shader::emit::{HostShader, Options};

/// One policy for dispatch and translation, fixed for the process before prewarm workers run.
/// Opting in restores the existing builder path; it does not make refused stages supported.
pub(crate) fn builder_runs() -> bool {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RUNS.get_or_init(|| {
        let runs = baremetal_core::switches::BVH_BUILDER.on();
        if !runs {
            tracing::info!("ray-tracing structure builder off (BAREMETAL_BVH_BUILDER=1 runs it)");
        }
        runs
    })
}

/// `BAREMETAL_BUILDER_FENCED=1`: the ray-tracing structure builder's own programs translate
/// with their atomics and coherent loads between global memory fences (`Options::builder_fenced`;
/// the fence half of #422's port of bulbulogludemir's VIctory-Metal fork, #920). Off by default,
/// for A/B runs; part of the shader cache key.
#[cfg(target_os = "macos")]
fn builder_fenced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switch_on!(baremetal_core::switches::BUILDER_FENCED);
        if on {
            tracing::info!("BAREMETAL_BUILDER_FENCED=1: the BVH builder's atomics and coherent loads run between global memory fences");
        }
        on
    })
}

/// `BAREMETAL_BUILDER_COHERENT=1`: the BVH builder's own programs are translated with coherent
/// title memory, fenced atomics and fenced coherent loads (`Options::builder_coherent`; ported from
/// bulbulogludemir's VIctory-Metal fork, #227). Off by default, for A/B runs; part of the cache key.
#[cfg(target_os = "macos")]
fn builder_coherent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switch_on!(baremetal_core::switches::BUILDER_COHERENT);
        if on {
            tracing::info!("BAREMETAL_BUILDER_COHERENT=1: the BVH builder's programs read and write title memory coherently");
        }
        on
    })
}

/// `o` for `container`: with [`builder_fenced`] / [`builder_coherent`], a builder program (found as
/// the pipeline layer finds them, `crate::pipeline::is_builder_container`) gets those options.
fn builder_options(container: &[u8], o: Options) -> Options {
    #[cfg(target_os = "macos")]
    {
        let builder = crate::pipeline::is_builder_container(container);
        Options {
            builder_fenced: builder_fenced() && builder,
            builder_coherent: builder_coherent() && builder,
            ..o
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        o
    }
}

/// [`builder_options`] with the fenced switch `on` (kept for tests that pin the fence half).
#[cfg(target_os = "macos")]
pub(crate) fn fenced_builder(on: bool, container: &[u8], o: Options) -> Options {
    Options { builder_fenced: on && crate::pipeline::is_builder_container(container), ..o }
}

/// [`builder_options`] with the coherent switch `on`.
#[cfg(target_os = "macos")]
pub(crate) fn coherent_builder(on: bool, container: &[u8], o: Options) -> Options {
    Options { builder_coherent: on && crate::pipeline::is_builder_container(container), ..o }
}

pub(super) fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::SAMPLE_MASK.on())
}

/// `BAREMETAL_HW_RT=1`/`safe`/`2`/`vrt1`/`3`: GPURT loops lower through DXIL `RayQuery` and Metal
/// binds a TLAS (`HostShader::uses_hw_rt`). Off by default.
pub(crate) fn hw_rt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::hw_rt::enabled();
        if on {
            let mode = if super::hw_rt::vrt1_mode() {
                "vrt1"
            } else if super::hw_rt::safe_mode() {
                "safe"
            } else {
                "1"
            };
            tracing::info!(
                mode,
                "BAREMETAL_HW_RT={mode}: GPURT RayQuery lowering active; Metal binds a TLAS"
            );
        }
        on
    })
}

/// Distinct shader-cache tag for `BAREMETAL_HW_RT` (`hw_rt=0` / `1` / `safe` / `vrt1`).
pub(crate) fn hw_rt_cache_tag() -> &'static str {
    if !super::hw_rt::enabled() {
        return "hw_rt=0";
    }
    if super::hw_rt::vrt1_mode() {
        return "hw_rt=vrt1";
    }
    baremetal_shader::emit::hw_rt_cache_tag(true, super::hw_rt::safe_mode())
}

/// The translation settings of the native host.
pub fn options() -> Options {
    Options {
        wave32_host: true,
        volume_uav_range: baremetal_core::switch_on!(baremetal_core::switches::VOLUME_UAV_RANGE),
        zero_copy_memory: true,
        bvh_no_hit: !builder_runs() && !hw_rt(),
        shadow_occlusion: baremetal_core::switches::SHADER_SHADOW_OCCLUSION.on(),
        particle_local_waves: baremetal_core::switches::SHADER_PARTICLE_LOCAL_WAVES.on(),
        no_if_convert: baremetal_core::env_on("BAREMETAL_NO_IF_CONVERT"),
        no_sync_loops: baremetal_core::env_on("BAREMETAL_NO_SYNC_LOOPS"),
        no_comm_waves: baremetal_core::env_on("BAREMETAL_NO_COMM_WAVES"),
        // Lockstep in the paired form as the retry for compute groups of several console waves
        // that the other forms refuse (#376, #2); BAREMETAL_PAIRED_WAVES=0 turns it off. Part of
        // the options, so of the shader cache key.
        paired_waves: paired_waves(std::env::var("BAREMETAL_PAIRED_WAVES").ok().as_deref()),
        atomic_locks: atomic_locks(),
        barrier_fence: barrier_fence(),
        lds_bounds: baremetal_core::switches::LDS_BOUNDS.on(),
        lds_first_init: baremetal_core::switches::LDS_FIRST_INIT.on(),
        wide_loop_exits: baremetal_core::switches::SHADER_WIDE_LOOP_EXITS.on(),
        water_tile_lighting: baremetal_core::switches::SHADER_WATER_TILE_LIGHTING.on(),
        quad_sample_mask: sample_mask_on(),
        // `BAREMETAL_NATIVE_F16=1`: 16-bit multiply-adds as native halves (#708). Part of the
        // options, so of the shader cache key.
        native_f16: baremetal_core::switches::NATIVE_F16.on(),
        merged_draws: false,
        hw_rt: hw_rt(),
        ..Options::default()
    }
}

/// `BAREMETAL_MERGE_DRAWS=1` (zero-overhead `OnceLock` when off).
pub fn merge_draws() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::MERGE_DRAWS.on();
        if on {
            tracing::info!(
                "BAREMETAL_MERGE_DRAWS=1: mesh pipelines also get a merged-draw variant"
            );
        }
        on
    })
}

/// `BAREMETAL_BARRIER_FENCE`: the form of group barriers that fence both LDS and UAVs (`emit`'s
/// `BarrierFence`, #323): `combined`, `lds` or `split`; unset, the translator's own. An A/B for the
/// converter's lowering of the combined barrier; another value warns once and is ignored. Part of
/// the options, so of the shader cache key.
fn barrier_fence() -> baremetal_shader::emit::BarrierFence {
    static FORM: std::sync::OnceLock<baremetal_shader::emit::BarrierFence> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| {
        let value = std::env::var("BAREMETAL_BARRIER_FENCE").ok();
        baremetal_shader::emit::BarrierFence::from_switch(value.as_deref()).unwrap_or_else(|e| {
            tracing::warn!("BAREMETAL_BARRIER_FENCE: {e}; the translator's own barriers are kept");
            Default::default()
        })
    })
}

/// Whether the paired retry is on for `BAREMETAL_PAIRED_WAVES` set to `value`: unless it is `0`.
pub fn paired_waves(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Whether 64-bit image atomics run under lock words (`emit`, "Atomic locks"): on a GPU without
/// them (Apple7, #117). `BAREMETAL_ATOMIC_LOCKS=0` or `1` overrides. Part of the options, so of
/// the shader cache key.
fn atomic_locks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| locks_wanted(std::env::var("BAREMETAL_ATOMIC_LOCKS").ok().as_deref(), gpu_image_atomics_64()))
}

/// [`atomic_locks`] for a switch value and whether the GPU has the atomics.
pub(super) fn locks_wanted(switch: Option<&str>, gpu_has_them: bool) -> bool {
    match switch.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => !gpu_has_them,
    }
}

#[cfg(target_os = "macos")]
fn gpu_image_atomics_64() -> bool {
    baremetal_metal::metal::image_atomics_64()
}

#[cfg(not(target_os = "macos"))]
fn gpu_image_atomics_64() -> bool {
    true
}

/// A console shader container as DXIL for the native host.
pub fn translate(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, options())
}

/// A translation and whether it came from a valid cache entry. A repaired entry is a miss.
pub fn translate_with_cache_status(container: &[u8]) -> (Result<HostShader, String>, bool) {
    use std::sync::atomic::{AtomicBool, Ordering};

    let translated = AtomicBool::new(false);
    let result = translate_cached_on_miss(container, options(), || {
        translated.store(true, Ordering::Relaxed);
    });
    (result, !translated.load(Ordering::Relaxed))
}

/// Whether [`translate`]'s translation is in the disk cache already.
pub fn cached(container: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", builder_options(container, super::exposure::configure(container, options()))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        false
    }
}

/// Keeps `container`, as the run is about to translate it, for later warm-ups
/// (`crate::prewarm::keep`); nothing with the shader cache off.
#[cfg(target_os = "macos")]
pub fn keep(container: &[u8]) {
    if let Some(dir) = crate::prewarm::kept_dir() {
        crate::prewarm::keep(&dir, &blake3::hash(container).to_hex()[..16], container);
    }
}

/// The files of the containers earlier runs kept ([`keep`]).
#[cfg(target_os = "macos")]
pub fn kept() -> Vec<std::path::PathBuf> {
    crate::prewarm::kept_dir().map(|dir| crate::prewarm::kept(&dir)).unwrap_or_default()
}

/// Notes that a run linked `mesh` to `pixel` (`crate::prewarm::keep_pair`), for later warm-ups.
#[cfg(target_os = "macos")]
pub(crate) fn keep_pair(mesh: &[u8], pixel: Option<&[u8]>) {
    if let Some(dir) = crate::prewarm::pairs_dir() {
        let short = |c: &[u8]| blake3::hash(c).to_hex()[..16].to_string();
        crate::prewarm::keep_pair(&dir, &short(mesh), pixel.map(short).as_deref());
    }
}

/// The mesh+pixel pairs earlier runs linked ([`keep_pair`]): the files of their kept containers
/// ([`kept`]), the pixel one `None` for a mesh program drawn without one.
#[cfg(target_os = "macos")]
pub fn linked_pairs() -> Vec<(std::path::PathBuf, Option<std::path::PathBuf>)> {
    let (Some(pairs), Some(kept)) = (crate::prewarm::pairs_dir(), crate::prewarm::kept_dir()) else {
        return Vec::new();
    };
    crate::prewarm::pairs(&pairs)
        .into_iter()
        .map(|(mesh, pixel)| (kept.join(mesh), pixel.map(|p| kept.join(p))))
        .collect()
}

/// Links the containers `mesh` and `pixel` into the linked shader cache, as a run's draw would
/// (`Shader::native_linked`). Returns whether the cache held them already, and whether the link
/// was made (a refusal is cached too, and is `false`).
#[cfg(target_os = "macos")]
pub fn link(mesh: &[u8], pixel: Option<&[u8]>) -> (bool, bool) {
    crate::pipeline::link_into_cache(mesh, pixel)
}

/// The container in one of [`kept`]'s files; `None` if it is damaged.
#[cfg(target_os = "macos")]
pub fn read_kept(file: &std::path::Path) -> Option<Vec<u8>> {
    crate::prewarm::read_kept(file)
}

/// [`baremetal_shader::emit::translate_with`] through the on-disk cache (`shader_cache::native_shader`):
/// `o` is part of the key.
fn translate_cached(container: &[u8], o: Options) -> Result<HostShader, String> {
    translate_cached_on_miss(container, o, || {})
}

fn translate_cached_on_miss(
    container: &[u8],
    o: Options,
    on_miss: impl Fn() + Send + Sync,
) -> Result<HostShader, String> {
    let o = builder_options(container, super::exposure::configure(container, o));
    let translate = |c: &[u8]| {
        on_miss();
        baremetal_shader::emit::translate_with(c, o).map_err(|e| e.to_string())
    };
    #[cfg(target_os = "macos")]
    {
        let key = if o.hw_rt {
            format!("{o:?} {}", hw_rt_cache_tag())
        } else {
            format!("{o:?}")
        };
        return crate::shader_cache::native_shader(container, &key, translate);
    }
    #[cfg(not(target_os = "macos"))]
    return translate(container);
}

/// A compute shader's container translated for dispatches of thread counts
/// (`Options::thread_counts`).
pub fn translate_threads(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { thread_counts: true, ..options() })
}

/// A vertex shader's rectangle variant: guessed attribute strips or described output expansion.
pub fn translate_rect(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: true, ..options() })
}

/// A guessed vertex shader's container translated for rectangle lists or not, writing the
/// `TEXCOORD` parameters in `extra` (bit n) too: those its pixel shader reads and it does not write;
/// with `pixel_reads`, exporting what its pixel shader reads (`Options::pixel_reads`).
pub fn translate_extra(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() })
}

/// Whether [`translate_extra`]'s translation is in the disk cache already.
pub fn extra_cached(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> bool {
    let o = Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() };
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", builder_options(container, super::exposure::configure(container, o))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, rect, extra, copy_params, pixel_reads, o);
        false
    }
}

/// A pixel shader's container translated for colour targets of integer formats (bit n: target n).
pub fn translate_targets(container: &[u8], integer: u8) -> Result<HostShader, String> {
    translate_cached(container, Options { integer_targets: integer, ..options() })
}

/// Whether [`translate_targets`]'s translation is in the disk cache already.
pub fn targets_cached(container: &[u8], integer: u8) -> bool {
    let o = Options { integer_targets: integer, ..options() };
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", builder_options(container, super::exposure::configure(container, o))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, o);
        false
    }
}

/// Bit n set: colour target n has an integer format.
pub fn integer_targets(color: &[Format]) -> u8 {
    color.iter().enumerate().filter(|(n, f)| *n < 8 && f.is_integer()).fold(0, |m, (n, _)| m | 1 << n)
}

/// Whether a described graphics pipeline whose vertex or pixel shader reads title memory at
/// computed addresses is given the page table (as compute, mesh and guessed pipelines always
/// are). `BAREMETAL_GFX_PAGE_TABLE=0` refuses such a pipeline as before; for comparing pictures.
pub fn gfx_page_table() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_GFX_PAGE_TABLE").as_deref() != Ok("0"))
}

/// Whether a described pipeline's rectangle list with stage-in vertex attributes is drawn (as
/// strips, [`state::rect_strip`]). `BAREMETAL_RECT_STAGE_IN=0` refuses it as before; for comparing
/// pictures.
pub fn rect_stage_in() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_RECT_STAGE_IN").as_deref() != Ok("0"))
}

/// What the host cannot give a translated shader (the reason is the refusal's); `memory`: it can
/// give the page table (compute, mesh and guessed graphics shaders, and described graphics
/// shaders unless [`gfx_page_table`] is off). A shader that indexes the resource
/// heap itself is not refused here: the bound heaps are at the converter's heap slots for every
/// stage (`bind_root_render`, `bind_root` in `baremetal-metal`).
pub fn unsupported(shader: &HostShader, memory: bool) -> Option<&'static str> {
    if shader.memory_writes {
        return Some("marks the pages it writes (translated without zero_copy_memory)");
    }
    if shader.memory && !memory {
        return Some("reads title memory through the page table in a graphics pipeline");
    }
    // The host translates without write marks, so a shader's `view_marks` is its atomics' lock
    // words, which it binds (`Binding::atomic_locks`) when the locks are on.
    if shader.view_marks && !options().atomic_locks {
        return Some("needs write marks");
    }
    None
}

/// Why a vertex shader and pixel shader cannot be a pipeline of the host, if they cannot.
fn refusal(vs: &HostShader, ps: Option<&HostShader>, memory: bool) -> Option<&'static str> {
    for s in [Some(vs), ps].into_iter().flatten() {
        if let Some(why) = unsupported(s, memory) {
            return Some(why);
        }
    }
    None
}

/// The thread-group size a compute container declares (`PSV0`'s runtime info).
pub fn threads_of(dxil: &[u8]) -> Option<[usize; 3]> {
    use baremetal_shader::{Container, FourCC};
    let container = Container::parse(dxil).ok()?;
    let part = container.part(FourCC::PSV0)?;
    // The runtime info is 48 bytes from version 2 on; the group size is its last three words.
    if u32::from_le_bytes(part.data.get(..4)?.try_into().ok()?) < 48 {
        return None;
    }
    let d = part.data.get(40..52)?;
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
    Some([n(0), n(1), n(2)]).filter(|t| t.iter().all(|&n| n > 0))
}

/// The bytes Metal counts for a mesh program's outputs, by the translator's measure
/// (`baremetal_shader::emit::mesh_footprint`, checked against Metal's own count).
pub(crate) fn metal_mesh_bytes(dxil: &[u8]) -> Option<u32> {
    baremetal_shader::emit::metal_mesh_bytes(dxil)
}

/// Whether a mesh program over Metal's output limit is made to fit (`translate_fitted`: its
/// outputs reordered, then drawn in passes). `BAREMETAL_MESH_FIT=0` leaves it as linked, so it is
/// refused as before; for comparing pictures.
pub fn mesh_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MESH_FIT").as_deref() != Ok("0"))
}

/// Default on for the native Metal host. The override only bypasses this
/// size guard; it does not add the missing native mesh dispatch support.
fn refuse_over_limit_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MESH_OVER_LIMIT").as_deref() != Ok("1"))
}

/// Counts of what the shader path did, and why it refused what it did.
#[derive(Default, Debug, Clone)]
pub struct ShaderStats {
    /// Pipelines made.
    pub pipelines: u64,
    /// Pipelines served from the library cache.
    pub cached: u64,
    /// Times a pipeline was not compiled within `Title::compile_wait`: its work is dropped that
    /// time and nothing is cached, so a later use picks the pipeline up.
    pub put_off: u64,
    /// Refusals, by reason, with how often.
    pub refused: Vec<(String, u64)>,
    /// Mesh source shaders warned for output storage, independently of the bounded detail list.
    mesh_limits: std::collections::HashSet<String>,
    /// Pipeline variants refused for mesh output storage.
    pub mesh_over_limit: u64,
    /// Refusals whose reason came after `refused` held its 256 reasons: counted, not detailed (#17).
    pub refused_past_cap: u64,
    /// Mesh pipelines made of a program drawn in several passes to fit Metal's mesh output
    /// limit (`baremetal_shader::emit::MeshSplit`).
    pub mesh_split: u64,
}

impl ShaderStats {
    /// All refusals.
    pub fn refusals(&self) -> u64 {
        self.refused.iter().map(|r| r.1).sum::<u64>() + self.mesh_over_limit + self.refused_past_cap
    }

    fn mesh_limit(&mut self, shader: &str, bytes: u32) {
        self.mesh_over_limit += 1;
        if self.mesh_limits.insert(shader.to_owned()) {
            tracing::warn!(shader, bytes, limit = baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES,
                "mesh outputs exceed Metal's limit; pipeline refused");
        }
    }

    fn refuse(&mut self, what: &str, reason: String) {
        let key = format!("{what}: {reason}");
        let listed = self.refused.len() < 256;
        match self.refused.iter_mut().find(|r| r.0 == key) {
            Some(r) => r.1 += 1,
            None if listed => {
                tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped");
                self.refused.push((key, 1));
            }
            None => {
                if self.refused_past_cap == 0 {
                    tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped (256 reasons listed: later new reasons are counted, not logged)");
                }
                self.refused_past_cap += 1;
            }
        }
    }
}

/// What a compute pipeline is kept by: its DXIL and the rest of its translation, which holds
/// what the host binds it by and the DXIL does not. One program under two root signatures
/// translates to the same DXIL with other user data
/// (`compute_pipelines_of_one_dxil_keep_each_binding`). [`Binding::of`] reads the stage, user
/// data, root views, `memory`, `view_addresses`, `view_marks`, static samplers, table entries and
/// `heap`; the other fields (`samplers`, `memory_writes`, `heap_writes`, `splits`) are hashed too,
/// so the key covers the whole translation. Every field is named, so a new one must be placed
/// here. The pipeline's name is left out: it is for diagnostics.
fn compute_key(shader: &HostShader) -> [u8; 32] {
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
        uses_hw_rt,
        splits,
        table_entries,
    } = shader;
    let mut h = blake3::Hasher::new();
    h.update(dxil);
    h.update(format!("{stage:?} {user_data:?} {samplers:?} {static_samplers:?} {root_cbvs:?} {root_srvs:?} {root_uavs:?} {memory} {memory_writes} {view_addresses} {heap} {heap_writes} {view_marks} {uses_hw_rt} {splits:?} {table_entries:?}").as_bytes());
    *h.finalize().as_bytes()
}

/// A translated compute shader to compile before the title starts.
pub struct PrewarmComputeShader {
    pub name: String,
    pub source: Option<[u8; 32]>,
    pub shader: HostShader,
}

/// The pipelines made, by the content of their DXIL (and, for compute, their binding; for
/// graphics, their state).
pub struct Libraries<B: GraphicsBackend> {
    compute: HashMap<[u8; 32], Pipe<B>>,
    prepared_sources: HashMap<[u8; 32], [u8; 32]>,
    render: HashMap<[u8; 32], Pipe<B>>,
}

impl<B: GraphicsBackend> Default for Libraries<B> {
    fn default() -> Self {
        Libraries {
            compute: HashMap::new(),
            prepared_sources: HashMap::new(),
            render: HashMap::new(),
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// The ready group-count pipeline for a prewarmed source container.
    pub(super) fn prepared_compute_pipe(&mut self, digest: &[u8; 32]) -> Option<Pipe<B>> {
        let key = self.libraries.prepared_sources.get(digest)?;
        let pipe = self.libraries.compute.get(key)?.clone();
        self.shaders.cached += 1;
        Some(pipe)
    }

    /// The compute pipeline of a translated shader: from the cache when its DXIL was converted
    /// before, else converted now. [`Pipe::Refused`] (counted) when the host cannot run it.
    pub fn compute_pipe(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        // Shaders indexing the heap themselves run: the heaps are bound for compute as for render
        // (`heap_tests::a_compute_shader_loads_a_texture_by_heap_index`).
        if let Some(why) = unsupported(shader, true) {
            self.shaders.refuse(name, why.into());
            return Pipe::Refused(why::UNSUPPORTED);
        }
        let key = compute_key(shader);
        if let Some(p) = self.libraries.compute.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_compute(shader, name);
        #[cfg(target_os = "macos")]
        if baremetal_metal::metal::render_compile_wait_pending() {
            return made;
        }
        if self.shaders.put_off == put_off {
            self.libraries.compute.insert(key, made.clone());
        }
        made
    }

    fn make_compute(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        let Some(threads) = threads_of(&shader.dxil) else {
            self.shaders.refuse(name, "no thread group size".into());
            return Pipe::Refused(why::NO_THREADS);
        };
        // Translator output carries no root signature: the argument buffer is laid out by the
        // binding the host fills it by.
        let binding = Binding { name: name.into(), ..Binding::of(shader) };
        let made = self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), self.compile_wait);
        match made {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => self.put_off(),
            Ok(Some(pso)) => {
                self.shaders.pipelines += 1;
                self.host.backend.name_pipeline(&pso, name);
                self.host.backend.note_frame_capture_compute(&pso, name, &shader.dxil);
                Pipe::Compute(Rc::new(ComputePso {
                    pso,
                    threads,
                    binding: Some(binding),
                }))
            }
            Err(e) => {
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                Pipe::Refused(why::CONVERSION)
            }
        }
    }

    /// One round of making the compute pipelines of `shaders` before the title runs
    /// (`glue::prepare_compute`), into the library [`Self::compute_pipe`] looks in. The first
    /// round starts every compile on the `pipeline-compile` threads; later rounds pick up those
    /// done. Returns the ones still compiling, and how many were made and how many failed. Quiet:
    /// what the title never uses is not counted or logged as its own work, and a shader the host
    /// refuses is left for the title's use to refuse (and count) as before.
    pub fn prepare_compute_round<'a>(
        &mut self,
        shaders: Vec<&'a PrewarmComputeShader>,
    ) -> (Vec<&'a PrewarmComputeShader>, usize, usize) {
        let (mut made, mut failed) = (0, 0);
        let left = shaders
            .into_iter()
            .filter(|entry| {
                let PrewarmComputeShader { name, source, shader } = entry;
                if unsupported(shader, true).is_some() {
                    return false;
                }
                let key = compute_key(shader);
                if let Some(pipe) = self.libraries.compute.get(&key) {
                    if let (Some(digest), Pipe::Compute(_)) = (source, pipe) {
                        self.libraries.prepared_sources.insert(*digest, key);
                    }
                    return false;
                }
                let Some(threads) = threads_of(&shader.dxil) else {
                    return false;
                };
                let binding = Binding { name: name.as_str().into(), ..Binding::of(shader) };
                match self.host.backend.create_compute_pipeline_within(
                    &shader.dxil,
                    binding.layout().as_ref(),
                    std::time::Duration::ZERO,
                ) {
                    Ok(None) => true,
                    Ok(Some(pso)) => {
                        made += 1;
                        self.host.backend.name_pipeline(&pso, name);
                        self.host.backend.note_frame_capture_compute(&pso, name, &shader.dxil);
                        self.libraries.compute.insert(
                            key,
                            Pipe::Compute(Rc::new(ComputePso {
                                pso,
                                threads,
                                binding: Some(binding),
                            })),
                        );
                        if let Some(digest) = source {
                            self.libraries.prepared_sources.insert(*digest, key);
                        }
                        false
                    }
                    Err(e) => {
                        failed += 1;
                        // Read at each failure: they are few (`failed=` of the warm-up line).
                        if baremetal_core::env_on("BAREMETAL_TRACE_WARM_FAILS") {
                            tracing::warn!("warm: compute pipeline {name} failed before the title: {e}");
                        }
                        false
                    }
                }
            })
            .collect();
        (left, made, failed)
    }

    /// The render pipeline of a translated vertex/mesh producer, pixel shader and graphics state.
    /// A mesh producer (`HwStage::Ms`: a described mesh stage of a stream pipeline, or a guessed
    /// vertex program that exports primitives) makes a mesh pipeline, also [`Pipe::Render`].
    /// For mesh pipelines `name` identifies the source mesh, independent of the pixel pairing.
    pub fn render_pipe(
        &mut self,
        vs: &HostShader,
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        self.render_pipe_passes(vs, &[], ps, graphics, name)
    }

    /// [`render_pipe`](Self::render_pipe) of a mesh program and the further passes it is drawn
    /// in (`baremetal_shader::emit::translate_fitted`): one pipeline, whose mesh draws run every
    /// pass. It is refused whole if any pass is over the limit.
    pub fn render_pipe_passes(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        if std::iter::once(&vs).chain(more).any(|pass| self.refuse_mesh(pass, name)) {
            return Pipe::MeshRefused(MeshRefusal::OverLimit);
        }
        if let Some(why) = refusal(vs, ps, graphics.is_guessed() || vs.stage == baremetal_shader::HwStage::Ms || gfx_page_table()) {
            self.shaders.refuse(name, why.into());
            return if vs.stage == baremetal_shader::HwStage::Ms { Pipe::MeshRefused(MeshRefusal::NoPipeline) } else { Pipe::Refused(why::UNSUPPORTED) };
        }
        let mut h = blake3::Hasher::new();
        h.update(&vs.dxil);
        h.update(ps.map_or(&[][..], |p| &p.dxil));
        h.update(format!("{graphics:?}").as_bytes());
        for pass in more {
            h.update(b"pass").update(&pass.dxil.len().to_le_bytes()).update(&pass.dxil);
        }
        // The arguments are part of the pipeline's binding.
        h.update(format!("{:?}{:?}", vs.user_data, ps.map(|p| &p.user_data)).as_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(p) = self.libraries.render.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_render(vs, more, ps, graphics, name);
        #[cfg(target_os = "macos")]
        if baremetal_metal::metal::render_compile_wait_pending() {
            return made;
        }
        if self.shaders.put_off == put_off {
            self.libraries.render.insert(key, made.clone());
        }
        made
    }

    /// A pipeline Metal is still compiling: no pipeline this time, and the caller caches nothing.
    fn put_off(&mut self) -> Pipe<B> {
        self.shaders.put_off += 1;
        if self.shaders.put_off.is_power_of_two() {
            tracing::info!(put_off = self.shaders.put_off, "pipelines put off for their compiles so far");
        }
        Pipe::Refused(why::PUT_OFF_COMPILE)
    }

    fn make_render(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        g: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        let mesh = vs.stage == baremetal_shader::HwStage::Ms;
        let failed = |w| if mesh { Pipe::MeshRefused(MeshRefusal::ConversionFailed) } else { Pipe::Refused(w) };
        for pass in std::iter::once(&vs).chain(more).filter(|_| mesh) {
            match baremetal_shader::emit::metal_mesh_bytes(&pass.dxil) {
                Some(bytes) if bytes > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES => {
                    // A mesh can occur in many target-format variants. Warn once by source shader,
                    // but keep the refusal reason in every cached pipeline for per-dispatch counts.
                    self.shaders.mesh_limit(name, bytes);
                    return Pipe::MeshRefused(MeshRefusal::OverLimit);
                }
                None => {
                    self.shaders.refuse(name, "mesh output footprint is unknown".into());
                    return failed(why::STATE);
                }
                _ => {}
            }
        }
        let mut rect_strip = false;
        let (attributes, streams) = if mesh { (Vec::new(), Vec::new()) } else {
            let Some(reads) = state::vertex_inputs(&vs.dxil) else {
                self.shaders.refuse(name, "no input signature".into());
                return failed(why::STATE);
            };
            rect_strip = !g.is_guessed() && state::rect_strip(&reads);
            if rect_strip && !rect_stage_in() {
                self.shaders.refuse(name, "translation: rectangle output expansion of stage-in vertex attributes is not supported (BAREMETAL_RECT_STAGE_IN=0)".into());
                return failed(why::STATE);
            }
            // A rectangle is an instance of the strip, so nothing else can step by instance.
            if rect_strip && g.inputs().iter().any(|e| e.per_instance) {
                self.shaders.refuse(name, "a rectangle list with per-instance vertex attributes".into());
                return failed(why::STATE);
            }
            let Some((mut attributes, streams)) = g.vertex_layout(&reads) else {
                self.shaders
                    .refuse(name, "the vertex shader reads an input the layout lacks".into());
                return failed(why::STATE);
            };
            // A system value ahead of the attributes takes an attribute number: described as the
            // attribute after it, which the converter's function ignores.
            for at in state::system_gaps(&vs.dxil) {
                if let Some(next) = attributes.get(at).copied() {
                    attributes.insert(at, next);
                }
            }
            (attributes, streams)
        };
        // Resolve colour and depth formats, reporting unknown formats as refusals.
        let (color, depth) = match (g.color_formats(), g.depth_format()) {
            (Ok(c), Ok(d)) => (c, d),
            (Err(dxgi), _) => {
                self.shaders
                    .refuse(name, format!("unknown target format {}", dxgi));
                return failed(why::STATE);
            }
            (_, Err(dxgi)) => {
                self.shaders
                    .refuse(name, format!("unknown depth format {}", dxgi));
                return failed(why::STATE);
            }
        };
        if g.samples > 1 {
            self.shaders.refuse(name, "multisampled targets".into());
            return failed(why::STATE);
        }
        let color_state = g.color_state();
        // A pixel shader with one output more than there are targets feeds target 0's second
        // blend source; the converter must be told, or Metal refuses the pipeline.
        let targets = ps.map_or_else(Vec::new, |p| state::pixel_targets(&p.dxil));
        let dual_source = state::dual_source(color.len(), &targets, &color_state);
        if env_set!("BAREMETAL_TRACE_PIPES") {
            tracing::info!(name, stencil = ?g.stencil(), depth = ?g.depth_test(), ?color_state, rect_strip, page_table = vs.memory || ps.is_some_and(|p| p.memory), "guessed pipeline state");
        }
        let ps_full = ps.map(|ps| Binding { name: name.into(), ..Binding::of(ps) });
        let mut vs_binding = Binding { name: name.into(), ..Binding::of(vs) };
        if let Some(p) = &ps_full {
            vs_binding.typed_buffers |= p.typed_buffers;
            vs_binding.heap_typed_buffers |= p.heap_typed_buffers;
            vs_binding.ps_heap_access = Some(p.heap_access.clone());
        }
        // As for compute: without the host's layout the converter makes the user-data block a
        // root CBV (a pointer), while the host writes its dwords inline, so the shader reads its
        // user data (descriptor table offsets, root constants) from address 0.
        let vs_layout = vs_binding.layout();
        let ps_layout = ps_full.as_ref().and_then(Binding::layout);
        let ps_binding = ps_full
            .filter(|b| b.memory || b.view_addresses || b.atomic_locks || b.dwords > 0 || !b.views.is_empty());
        let more_dxil: Vec<Vec<u8>> = more.iter().map(|pass| pass.dxil.clone()).collect();
        let desc = RenderPipelineDesc {
            vs: if mesh { &[] } else { &vs.dxil },
            mesh: mesh.then_some(MeshPipelineDesc { mesh: &vs.dxil, layout: vs_layout.as_ref(), amplification: None, amplification_layout: None, more: &more_dxil }),
            ps: ps.map(|p| &p.dxil[..]),
            vs_layout: vs_layout.as_ref(),
            ps_layout: ps_layout.as_ref(),
            attributes: &attributes,
            streams: &streams,
            color: &color,
            depth,
            depth_test: depth.and(g.depth_test()),
            cull: g.cull(),
            color_state: &color_state,
            dual_source,
            stencil: depth.and(g.stencil()),
            raster: g.raster(),
        };
        let wait = self.compile_wait;
        #[cfg(target_os = "macos")]
        let wait = {
            // Console states can leave topology unspecified until the draw. Keep a screen-like
            // vertex pass on the ordinary budget in either case.
            const UNDEFINED: u32 = 0;
            const TRIANGLE: u32 = 3;
            let screen = !mesh && !rect_strip && g.inputs().is_empty() && attributes.is_empty()
                && desc.depth_test.is_none() && desc.stencil.is_none()
                && matches!(g.topology_type, UNDEFINED | TRIANGLE);
            crate::prewarm::graphics_compile_wait(screen, wait)
        };
        match self.host.backend.create_render_pipeline_within(&desc, wait) {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => self.put_off(),
            Ok(Some(p)) => {
                self.shaders.pipelines += 1;
                self.shaders.mesh_split += u64::from(!more.is_empty());
                self.host.backend.name_render_pipeline(&p, name);
                Pipe::Render(Rc::new(p), Some(Rc::new(Binding {
                    ps: ps_binding.map(Rc::new),
                    rect_strip,
                    split_mesh: !more.is_empty(),
                    ..vs_binding
                })))
            }
            Err(e) => {
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                failed(why::CONVERSION)
            }
        }
    }

    /// `BAREMETAL_MERGE_DRAWS`: whether merged-draw attachment already ran for `pso`.
    #[cfg(target_os = "macos")]
    pub fn merged_draw_checked(&self, pso: &B::RenderPipeline) -> bool {
        self.host.backend.merged_render_pipeline_checked(pso)
    }

    /// `BAREMETAL_MERGE_DRAWS`: translate mesh+pixel with `merged_draws` and attach a non-fatal
    /// merged pipeline variant. Split mesh programs and translation/compile failures stay `None`.
    #[cfg(target_os = "macos")]
    pub fn attach_merged_draw(
        &mut self,
        pso: &B::RenderPipeline,
        mesh_container: Option<&[u8]>,
        pixel_container: Option<&[u8]>,
        g: &Graphics,
        name: &str,
    ) {
        if !merge_draws() || self.host.backend.merged_render_pipeline_checked(pso) {
            return;
        }
        let Some(mesh_container) = mesh_container else {
            // Don't permanent-refuse: container may appear on a later create after a cache hit.
            static NO_CONTAINER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if NO_CONTAINER.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                tracing::info!(name, "merged draws: mesh container missing; will retry");
            }
            return;
        };
        let mut options = options();
        options.merged_draws = true;
        options = pixel_container
            .map(|p| crate::native::exposure::configure(p, options))
            .unwrap_or(options);
        let fitted = match baremetal_shader::emit::translate_fitted(mesh_container, pixel_container, options) {
            Ok(f) => f,
            Err(e) => {
                tracing::info!(name, error = %e, "merged draws: pair not translated; draws stay unmerged");
                self.host.backend.attach_merged_render_pipeline(pso, None);
                return;
            }
        };
        if fitted.passes.len() != 1 {
            tracing::info!(name, passes = fitted.passes.len(), "merged draws: split mesh; not merged");
            self.host.backend.attach_merged_render_pipeline(pso, None);
            return;
        }
        let ms = &fitted.passes[0];
        let ps = fitted.pixel.as_ref();
        if let Some(bytes) = baremetal_shader::emit::metal_mesh_bytes(&ms.dxil)
            && bytes > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            tracing::info!(name, bytes, "merged draws: mesh outputs over Metal's limit; not merged");
            self.host.backend.attach_merged_render_pipeline(pso, None);
            return;
        }
        let vs_binding = Binding { name: format!("{name} merged").into(), ..Binding::of(ms) };
        let ps_full = ps.map(|ps| Binding { name: format!("{name} merged").into(), ..Binding::of(ps) });
        let vs_layout = vs_binding.layout();
        let ps_layout = ps_full.as_ref().and_then(Binding::layout);
        let (color, depth) = match (g.color_formats(), g.depth_format()) {
            (Ok(c), Ok(d)) => (c, d),
            _ => {
                static NO_FMT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if NO_FMT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                    tracing::info!(name, "merged draws: color/depth formats unavailable; not merged");
                }
                self.host.backend.attach_merged_render_pipeline(pso, None);
                return;
            }
        };
        let color_state = g.color_state();
        let targets = ps.map_or_else(Vec::new, |p| state::pixel_targets(&p.dxil));
        let dual_source = state::dual_source(color.len(), &targets, &color_state);
        let empty: [Vec<u8>; 0] = [];
        let desc = RenderPipelineDesc {
            vs: &[],
            mesh: Some(MeshPipelineDesc {
                mesh: &ms.dxil,
                layout: vs_layout.as_ref(),
                amplification: None,
                amplification_layout: None,
                more: &empty,
            }),
            ps: ps.map(|p| p.dxil.as_slice()),
            vs_layout: vs_layout.as_ref(),
            ps_layout: ps_layout.as_ref(),
            attributes: &[],
            streams: &[],
            color: &color,
            depth,
            depth_test: depth.and(g.depth_test()),
            cull: g.cull(),
            color_state: &color_state,
            dual_source,
            stencil: depth.and(g.stencil()),
            raster: g.raster(),
        };
        let merged = match self.host.backend.create_render_pipeline(&desc) {
            Ok(p) => p,
            Err(e) => {
                tracing::info!(name, error = %e, "merged draws: pipeline refused; draws stay unmerged");
                self.host.backend.attach_merged_render_pipeline(pso, None);
                return;
            }
        };
        use baremetal_backend::backend::MergedDrawLayout;
        let (mesh_user_at, mesh_user_dwords) = vs_layout.as_ref().map(MergedDrawLayout::user_block).unwrap_or((0, 0));
        let (fragment_user_at, fragment_user_dwords) =
            ps_layout.as_ref().map(MergedDrawLayout::user_block).unwrap_or((0, 0));
        let mesh_table_at = vs_layout.as_ref().and_then(MergedDrawLayout::table_offset).unwrap_or(u32::MAX);
        let fragment_table_at = ps_layout.as_ref().and_then(MergedDrawLayout::table_offset).unwrap_or(u32::MAX);
        let layout = MergedDrawLayout {
            mesh_user_at,
            mesh_user_dwords,
            fragment_user_at,
            fragment_user_dwords,
            mesh_table_at,
            fragment_table_at,
        };
        self.host.backend.name_render_pipeline(&merged, &format!("{name} merged"));
        self.host.backend.attach_merged_render_pipeline(pso, Some((merged, layout)));
        static ATTACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = ATTACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n == 1 || n == 4 || n == 16 || n.is_multiple_of(64) {
            tracing::info!(attached = n, name, "merged draws: variant attached");
        }
    }

    /// Refuse before converting any stages of an over-limit mesh pipeline.
    pub(crate) fn refuse_mesh(&mut self, shader: &HostShader, name: &str) -> bool {
        if shader.stage == baremetal_shader::HwStage::Ms
            && refuse_over_limit_mesh()
            && let Some(bytes) = metal_mesh_bytes(&shader.dxil)
            && bytes > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            // What is left after `translate_fitted`: outputs too large for its passes, the
            // fitting switched off, or a guessed pipeline's mesh-style vertex program.
            self.shaders.refuse(name, format!(
                "mesh outputs {bytes} bytes exceed Metal's 32,768-byte limit{} (BAREMETAL_MESH_OVER_LIMIT=1 bypasses this guard)",
                if mesh_fit() { "" } else { " and BAREMETAL_MESH_FIT=0 leaves them as they are" }
            ));
            return true;
        }
        false
    }

    /// A translation that failed, counted.
    pub fn refused_translation(&mut self, name: &str, reason: String) {
        self.shaders.refuse(name, format!("translation: {reason}"));
    }

    /// A pipeline compile that ended in `error`: if Metal's compiler died on it rather than
    /// refusing a shader the host cannot run, the frame spends the rest of its pipeline budget
    /// (`glue::compile_failed`), so the frame's other new pipelines are put off instead of each
    /// waiting about a second for a compiler that crashes (issue #181).
    #[cfg(target_os = "macos")]
    pub(crate) fn compile_failed(&mut self, name: &str, error: &str) {
        super::glue::compile_failed(name, error);
    }
}

#[cfg(test)]
mod builder_tests {
    use super::*;
    use baremetal_core::switches::BVH_BUILDER;
    use std::ffi::OsStr;

    #[test]
    fn builder_switch_is_off_unless_a_non_zero_number() {
        assert!(!BVH_BUILDER.on_for(None));
        for value in ["", "0", "00", "true", "yes"] {
            assert!(!BVH_BUILDER.on_for(Some(OsStr::new(value))), "{value:?}");
        }
        for value in ["1", "01", "1 ", " 1", "2"] {
            assert!(BVH_BUILDER.on_for(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn the_paired_retry_is_on_unless_switched_off_with_0() {
        assert!(paired_waves(None));
        for value in ["1", "", "true", "01", " 1"] {
            assert!(paired_waves(Some(value)), "{value:?}");
        }
        for value in ["0", " 0", "0 "] {
            assert!(!paired_waves(Some(value)), "{value:?}");
        }
    }

    // Run this in separate processes with the variable absent and set to 1. No process-wide
    // environment mutation races the prewarm workers or other tests.
    #[test]
    fn builder_switch_and_traversal_options_agree() {
        let runs = BVH_BUILDER.on_for(BVH_BUILDER.var_os().as_deref());
        assert_eq!(builder_runs(), runs);
        assert_eq!(options().bvh_no_hit, !runs);
    }
}

#[cfg(test)]
mod tests {
    /// Past 256 reasons the detail stops growing but the total stays exact (#17).
    #[test]
    fn refusals_past_the_detail_cap_are_counted() {
        let mut stats = super::ShaderStats::default();
        for i in 0..300 {
            stats.refuse("pixel aa", format!("reason {i}"));
        }
        stats.refuse("pixel aa", "reason 0".into());
        assert_eq!(stats.refused.len(), 256);
        assert_eq!(stats.refused_past_cap, 44);
        assert_eq!(stats.refusals(), 301);
    }
}
