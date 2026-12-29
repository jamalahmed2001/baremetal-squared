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
use baremetal_backend::resources::*;
use baremetal_shader::emit::{HostShader, Options};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// With the ray-tracing structure builder on (`BAREMETAL_BVH_BUILDER=1`), its own programs
/// translate with their atomics and coherent loads between global memory fences
/// (`Options::builder_fenced`; the fence half of #422's port of bulbulogludemir's VIctory-Metal
/// fork). Without them the arm64 title faults at world entry (#920). Part of the shader cache key.
#[cfg(target_os = "macos")]
fn builder_fenced() -> bool {
    baremetal_core::switches::BVH_BUILDER.on()
}

/// BLAKE3 container hash prefix of `CS_InitDepthPyramid3x3` (depth pyramid level 0).
const HIZ_INIT_SHADER: &str = "2dc602192abf6288";

/// `BAREMETAL_CONSERVATIVE_HIZ=1` (off by default, port of zverdvd `497a18deb`): the depth
/// pyramid's first level (`CS_InitDepthPyramid3x3`, `2dc602192abf6288`) takes 3x3 point taps that
/// miss up to a column and a row at 1280x720 into 512x256, causing intermittent occlusion culling
/// of objects behind thin gaps. With this switch, its single-channel 2D `image_sample_lz` taps
/// read the minimum of the 2x2 texels a bilinear sample weighs (`Options::min_gather_samples`).
fn conservative_hiz_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::env_on("BAREMETAL_CONSERVATIVE_HIZ");
        if on {
            tracing::info!(
                "BAREMETAL_CONSERVATIVE_HIZ=1: CS_InitDepthPyramid3x3 (2dc602192abf6288) uses minimum 2x2 gathers"
            );
        }
        on
    })
}

fn is_hiz_init_hash(hash: &str) -> bool {
    hash.starts_with(HIZ_INIT_SHADER)
}

/// Sets `Options::min_gather_samples` for `CS_InitDepthPyramid3x3` when
/// `BAREMETAL_CONSERVATIVE_HIZ=1`. Part of `Options`, so the shader cache keys on it.
pub(crate) fn conservative_hiz(container: &[u8], o: Options) -> Options {
    let min_gather_samples = o.min_gather_samples
        || (conservative_hiz_enabled()
            && is_hiz_init_hash(blake3::hash(container).to_hex().as_str()));
    Options { min_gather_samples, ..o }
}

/// Full per-container option adjustments (`exposure`, `rcp_fast`, `selective_isa`,
/// `conservative_hiz`, `fenced_builder`): single source of truth for cached, fallback, and
/// offline translation so every path produces identical DXIL and cache keys.
pub(crate) fn effective_options(container: &[u8], o: Options) -> Options {
    fenced_options(container, super::exposure::configure(container, o))
}

/// `o` for `container`: with [`builder_fenced`], a builder program (found as the pipeline
/// layer finds them, `crate::pipeline::is_builder_container`) gets `builder_fenced`.
fn fenced_options(container: &[u8], o: Options) -> Options {
    let o = super::rcp_fast::configure(container, o);
    let o = super::selective_isa::configure(container, o);
    let o = conservative_hiz(container, o);
    #[cfg(target_os = "macos")]
    return fenced_builder(builder_fenced(), container, o);
    #[cfg(not(target_os = "macos"))]
    o
}

/// [`fenced_options`] with the switch `on`.
#[cfg(target_os = "macos")]
pub(crate) fn fenced_builder(on: bool, container: &[u8], o: Options) -> Options {
    Options { builder_fenced: on && crate::pipeline::is_builder_container(container), ..o }
}

pub(super) fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::SAMPLE_MASK.on())
}

/// `BAREMETAL_HW_RT=1`/`safe`/`2`/`vrt1`/`3`: GPURT loops lower through DXIL `RayQuery` and Metal
/// binds a TLAS (`HostShader::uses_hw_rt`). Off by default.
#[cfg(target_os = "macos")]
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

#[cfg(not(target_os = "macos"))]
pub(crate) fn hw_rt() -> bool {
    false
}

/// Distinct shader-cache tag for `BAREMETAL_HW_RT` (`hw_rt=0` / `1` / `safe` / `vrt1`).
#[cfg(target_os = "macos")]
pub(crate) fn hw_rt_cache_tag() -> &'static str {
    if !super::hw_rt::enabled() {
        return "hw_rt=0";
    }
    if super::hw_rt::vrt1_mode() {
        return "hw_rt=vrt1";
    }
    baremetal_shader::emit::hw_rt_cache_tag(true, super::hw_rt::safe_mode())
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn hw_rt_cache_tag() -> &'static str {
    "hw_rt=0"
}

/// The translation settings of the native host.
pub fn options() -> Options {
    Options {
        wave32_host: true,
        volume_uav_range: baremetal_core::switch_on!(baremetal_core::switches::VOLUME_UAV_RANGE),
        zero_copy_memory: true,
        bvh_no_hit: !builder_runs() && !hw_rt(),
        hw_rt: hw_rt(),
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
        // `BAREMETAL_RCP_FAST=1`: CS/PS `v_rcp_f32` as `fdiv arcp` (zverdvd 68f0d31ad). Part of
        // the options, so of the shader cache key.
        rcp_fast: super::rcp_fast::enabled(),
        // Host companion sampler-words side buffer (`t3, space 2`) for #11 sampler-dword reads.
        sampler_words: true,
        ..Options::default()
    }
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

/// `D3D_SHADER_FEATURE_ATOMIC_INT64_ON_TYPED_RESOURCE` bit in DXIL `SFI0` (`shader.rs`).
const SFI0_ATOMIC64_TYPED: u64 = 0x40_0000;

/// True when a Metal Shader Converter failure reports an unsupported 64-bit atomic IR op
/// (e.g. `dx.op.atomicBinOp.i64` on pixel shaders, where Apple's converter rejects the op
/// even on Apple8+ hardware that advertises 64-bit image atomics).
pub fn is_unsupported_atomic64_error(err: &str) -> bool {
    err.contains("dx.op.atomicBinOp.i64") || err.contains("dx.op.atomicCompareExchange.i64")
}

/// True when a DXIL container's `SFI0` feature flags declare 64-bit typed-resource atomics
/// (`dx.op.atomicBinOp.i64` / `dx.op.atomicCompareExchange.i64`).
pub fn dxil_uses_atomic64_typed(dxil: &[u8]) -> bool {
    let Ok(container) = baremetal_shader::Container::parse(dxil) else {
        return false;
    };
    let Some(part) = container.part(baremetal_shader::FourCC::SFI0) else {
        return false;
    };
    let Ok(bytes) = <[u8; 8]>::try_from(part.data.get(..8).unwrap_or_default()) else {
        return false;
    };
    (u64::from_le_bytes(bytes) & SFI0_ATOMIC64_TYPED) != 0
}

/// True when a translated non-compute shader emits 64-bit typed-resource atomics that Apple's
/// Metal Shader Converter rejects in graphics stages (`IRError code 7: dx.op.atomic*.i64`),
/// so both prewarm and live lookup should proactively select the `atomic_locks: true` variant.
pub fn needs_atomic_locks_for_msc(shader: &HostShader) -> bool {
    !options().atomic_locks
        && shader.stage != baremetal_shader::HwStage::Cs
        && dxil_uses_atomic64_typed(&shader.dxil)
}

/// Re-translate `container` with `atomic_locks: true` (uses hardware ROV `read_modify_write64`
/// for own-pixel PS atomics, or 32-bit lock words otherwise). Cached under its own `Options` key.
pub fn translate_with_atomic_locks(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { atomic_locks: true, ..options() })
}

/// Rectangle-list vertex translation with `atomic_locks: true` (own cache key).
pub fn translate_rect_with_atomic_locks(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { atomic_locks: true, rect_list: true, ..options() })
}

/// Integer-target pixel translation with `atomic_locks: true` (own cache key).
pub fn translate_targets_with_atomic_locks(container: &[u8], integer: u8) -> Result<HostShader, String> {
    translate_cached(
        container,
        Options { atomic_locks: true, integer_targets: integer, ..options() },
    )
}

/// Thread-count compute translation with `atomic_locks: true` (own cache key).
pub fn translate_threads_with_atomic_locks(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(
        container,
        Options { atomic_locks: true, thread_counts: true, ..options() },
    )
}

/// Whether [`translate_with_atomic_locks`]'s translation is in the disk cache already.
pub fn atomic_locks_cached(container: &[u8]) -> bool {
    let o = Options { atomic_locks: true, ..options() };
    #[cfg(target_os = "macos")]
    return cached_with(container, o);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, o);
        false
    }
}

/// Whether [`translate_rect_with_atomic_locks`]'s translation is in the disk cache already.
pub fn rect_atomic_locks_cached(container: &[u8]) -> bool {
    let o = Options { atomic_locks: true, rect_list: true, ..options() };
    #[cfg(target_os = "macos")]
    return cached_with(container, o);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, o);
        false
    }
}

/// Whether [`translate_targets_with_atomic_locks`]'s translation is in the disk cache already.
pub fn targets_atomic_locks_cached(container: &[u8], integer: u8) -> bool {
    let o = Options { atomic_locks: true, integer_targets: integer, ..options() };
    #[cfg(target_os = "macos")]
    return cached_with(container, o);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, o);
        false
    }
}

thread_local! {
    static ATOMIC_LOCKS_RETRY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` allowing `shader.view_marks` (per-texel lock words) during a converter-aware
/// `atomic_locks: true` fallback when global `options().atomic_locks` is false.
pub fn with_atomic_locks_retry<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            ATOMIC_LOCKS_RETRY.with(|c| c.set(self.0));
        }
    }
    let prev = ATOMIC_LOCKS_RETRY.with(|c| c.replace(true));
    let _guard = Guard(prev);
    f()
}

fn allow_atomic_locks_retry() -> bool {
    ATOMIC_LOCKS_RETRY.with(std::cell::Cell::get)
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

/// Disk-cache settings key for `container` under `o` (after per-shader option adjustments).
#[cfg(target_os = "macos")]
pub(super) fn cache_settings_key(container: &[u8], o: Options) -> String {
    let o = effective_options(container, o);
    cache_settings_key_for(&o)
}

#[cfg(target_os = "macos")]
fn cache_settings_key_for(o: &Options) -> String {
    if o.hw_rt {
        format!("{o:?} {}", hw_rt_cache_tag())
    } else {
        format!("{o:?}")
    }
}

#[cfg(target_os = "macos")]
fn cached_with(container: &[u8], o: Options) -> bool {
    crate::shader_cache::native_present(container, &cache_settings_key(container, o))
}

/// Whether [`translate`]'s translation is in the disk cache already.
pub fn cached(container: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    return cached_with(container, options());
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        false
    }
}

/// Exact on-disk MSC cache breakdown for a batch of translated compute shaders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeMscCacheStats {
    pub hits: usize,
    pub misses: usize,
    pub unsupported: usize,
    pub converter_ready: bool,
}

impl ComputeMscCacheStats {
    /// True iff the converter opened and zero compilable compute shaders missed the MSC disk cache.
    pub fn all_cached(&self) -> bool {
        self.converter_ready && self.misses == 0
    }
}

/// Counts on-disk MSC cache hits, misses, and unsupported shaders across `shaders`
/// (fail-closed `converter_ready = false` with all compilable shaders counted as misses if MSC cannot open).
#[cfg(target_os = "macos")]
pub fn compute_msc_cache_stats(shaders: &[(String, HostShader)]) -> ComputeMscCacheStats {
    if shaders.is_empty() {
        return ComputeMscCacheStats {
            converter_ready: true,
            ..Default::default()
        };
    }
    static MSC: std::sync::OnceLock<Option<baremetal_metal::msc::Msc>> = std::sync::OnceLock::new();
    let msc = MSC
        .get_or_init(|| baremetal_metal::msc::Msc::try_open_default().ok())
        .as_ref();
    let mut stats = ComputeMscCacheStats {
        converter_ready: msc.is_some(),
        ..Default::default()
    };
    for (name, shader) in shaders {
        if unsupported(shader, true).is_some() || threads_of(&shader.dxil).is_none() {
            stats.unsupported += 1;
            continue;
        }
        let Some(msc) = msc else {
            stats.misses += 1;
            continue;
        };
        let binding = Binding {
            name: name.as_str().into(),
            shader_hash: Binding::parse_stage_hash(name, "compute"),
            ..Binding::of(shader)
        };
        if msc.is_cached(&shader.dxil, None, binding.layout().as_ref(), false) {
            stats.hits += 1;
        } else {
            stats.misses += 1;
        }
    }
    stats
}

/// Cumulative `(msc_hit, msc_miss, archive_hit, archive_miss)` counts for this process.
#[cfg(target_os = "macos")]
pub fn metal_cache_counts() -> (u64, u64, u64, u64) {
    let (ch, cm) = baremetal_metal::disk::counts();
    let (ah, am) = baremetal_metal::archive_counts();
    (ch, cm, ah, am)
}

/// Whether every compilable compute shader in `shaders` already has its converted library in the
/// on-disk MSC cache (fail-closed `false` if the converter cannot be opened).
#[cfg(target_os = "macos")]
pub fn all_compute_msc_cached(shaders: &[(String, HostShader)]) -> bool {
    compute_msc_cache_stats(shaders).all_cached()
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
    let o = effective_options(container, o);
    let translate = |c: &[u8]| {
        on_miss();
        baremetal_shader::emit::translate_with(c, o).map_err(|e| e.to_string())
    };
    #[cfg(target_os = "macos")]
    {
        let key = cache_settings_key_for(&o);
        return crate::shader_cache::native_shader(container, &key, translate);
    }
    #[cfg(not(target_os = "macos"))]
    return translate(container);
}

/// Translates `container` with `F16_PACKED` forced off using the exact same per-shader options
/// ([`effective_options`]), bypassing the `f16_packed=1` disk cache.
fn translate_with_f16_packed_off(container: &[u8], base: Options) -> Result<HostShader, String> {
    baremetal_shader::emit::with_f16_packed_disabled(|| {
        #[cfg(test)]
        assert!(
            !baremetal_shader::emit::f16_packed_enabled(),
            "no-f16-packed fallback must translate with F16_PACKED forced off"
        );
        let o = effective_options(container, base);
        baremetal_shader::emit::translate_with(container, o).map_err(|e| e.to_string())
    })
}

pub fn translate_no_f16_packed(container: &[u8]) -> Result<HostShader, String> {
    translate_with_f16_packed_off(container, options())
}

pub fn translate_rect_no_f16_packed(container: &[u8]) -> Result<HostShader, String> {
    translate_with_f16_packed_off(container, Options { rect_list: true, ..options() })
}

pub fn translate_targets_no_f16_packed(container: &[u8], integer: u8) -> Result<HostShader, String> {
    translate_with_f16_packed_off(container, Options { integer_targets: integer, ..options() })
}

pub fn translate_threads_no_f16_packed(container: &[u8]) -> Result<HostShader, String> {
    translate_with_f16_packed_off(container, Options { thread_counts: true, ..options() })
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
    return cached_with(container, o);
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
    return cached_with(container, o);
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
    // words, which it binds (`Binding::atomic_locks`) when the locks are on (globally or via
    // converter-aware per-shader fallback).
    if shader.view_marks && !options().atomic_locks && !allow_atomic_locks_retry() {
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

/// `BAREMETAL_PREWARM_GFX` (default on; `0` = no-op): cold graphics (render/mesh) pipeline compiles
/// take a zero frame wait so `pipeline-compile` workers finish them while the frame put_offs,
/// instead of paying `pso_miss` on the onset bind storm. Compute stays on the existing
/// `prepare_compute` / before_title path.
pub fn prewarm_gfx_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| prewarm_gfx_enabled_for(std::env::var("BAREMETAL_PREWARM_GFX").ok().as_deref()))
}

/// Parse helper for tests: unset / anything but `"0"` keeps the off-frame path on.
pub(crate) fn prewarm_gfx_enabled_for(raw: Option<&str>) -> bool {
    raw != Some("0")
}

/// Frame wait + whether this cold graphics bind takes the off-frame path.
/// `enabled && !atomic_locks_retry` → zero wait (workers compile; frame put_offs).
pub(crate) fn prewarm_gfx_select_frame_wait(
    enabled: bool,
    atomic_locks_retry: bool,
    ordinary: std::time::Duration,
) -> (std::time::Duration, bool) {
    if enabled && !atomic_locks_retry {
        (std::time::Duration::ZERO, true)
    } else {
        (ordinary, false)
    }
}

/// Graphics first-binds selected for the off-frame compile path (coverage of the put_off rule).
static PREWARM_GFX_COVERAGE: AtomicU64 = AtomicU64::new(0);
/// Compiles left to `pipeline-compile` workers with a zero frame wait (off-thread).
static PREWARM_GFX_OFF_THREAD: AtomicU64 = AtomicU64::new(0);
static PREWARM_GFX_LOGGED: AtomicBool = AtomicBool::new(false);

pub fn prewarm_gfx_coverage() -> u64 {
    PREWARM_GFX_COVERAGE.load(Ordering::Relaxed)
}

pub fn prewarm_gfx_off_thread_compiles() -> u64 {
    PREWARM_GFX_OFF_THREAD.load(Ordering::Relaxed)
}

fn note_prewarm_gfx_coverage() {
    PREWARM_GFX_COVERAGE.fetch_add(1, Ordering::Relaxed);
}

fn note_prewarm_gfx_off_thread() {
    let n = PREWARM_GFX_OFF_THREAD.fetch_add(1, Ordering::Relaxed) + 1;
    // One summary line per run once the off-thread path has evidence (power-of-two snapshot).
    if n.is_power_of_two() && !PREWARM_GFX_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            coverage = PREWARM_GFX_COVERAGE.load(Ordering::Relaxed),
            off_thread_compiles = n,
            "prewarm_gfx: graphics pipeline compiles moved off the frame path"
        );
    }
}

/// Test-only: reset process counters between cases that share the binary.
#[cfg(test)]
pub(crate) fn prewarm_gfx_reset_counters_for_test() {
    PREWARM_GFX_COVERAGE.store(0, Ordering::Relaxed);
    PREWARM_GFX_OFF_THREAD.store(0, Ordering::Relaxed);
    PREWARM_GFX_LOGGED.store(false, Ordering::Relaxed);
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
    /// Most recent `(shader, reason)` refusal (unbounded by the 256-entry detail cap so
    /// converter-aware fallbacks always see their own immediate refusal).
    last_refusal: Option<(String, String)>,
}

impl ShaderStats {
    /// All refusals.
    pub fn refusals(&self) -> u64 {
        self.refused.iter().map(|r| r.1).sum::<u64>() + self.mesh_over_limit + self.refused_past_cap
    }

    /// True if `what` currently has a recorded conversion refusal for an unsupported 64-bit atomic.
    pub fn has_atomic64_refusal(&self, what: &str) -> bool {
        if self
            .last_refusal
            .as_ref()
            .is_some_and(|(w, r)| w == what && is_unsupported_atomic64_error(r))
        {
            return true;
        }
        let prefix = format!("{what}: ");
        self.refused
            .iter()
            .any(|(k, _)| k.starts_with(&prefix) && is_unsupported_atomic64_error(k))
    }

    /// Removes recorded unsupported-atomic64 refusal(s) for `what` after a successful fallback compile.
    pub fn clear_atomic64_refusal(&mut self, what: &str) {
        if self
            .last_refusal
            .as_ref()
            .is_some_and(|(w, r)| w == what && is_unsupported_atomic64_error(r))
        {
            self.last_refusal = None;
        }
        let prefix = format!("{what}: ");
        let before = self.refused.len();
        self.refused
            .retain(|(k, _)| !(k.starts_with(&prefix) && is_unsupported_atomic64_error(k)));
        if self.refused.len() == before && self.refused_past_cap > 0 {
            self.refused_past_cap -= 1;
        }
    }

    fn mesh_limit(&mut self, shader: &str, bytes: u32) {
        self.mesh_over_limit += 1;
        if self.mesh_limits.insert(shader.to_owned()) {
            tracing::warn!(shader, bytes, limit = baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES,
                "mesh outputs exceed Metal's limit; pipeline refused");
        }
    }

    fn refuse(&mut self, what: &str, reason: String) {
        self.last_refusal = Some((what.to_owned(), reason.clone()));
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
        sampler_words,
        heap,
        heap_writes,
        view_marks,
        uses_hw_rt,
        splits,
        table_entries,
    } = shader;
    let mut h = blake3::Hasher::new();
    h.update(dxil);
    h.update(format!("{stage:?} {user_data:?} {samplers:?} {static_samplers:?} {root_cbvs:?} {root_srvs:?} {root_uavs:?} {memory} {memory_writes} {view_addresses} {sampler_words} {heap} {heap_writes} {view_marks} {uses_hw_rt} {splits:?} {table_entries:?}").as_bytes());
    *h.finalize().as_bytes()
}

/// The pipelines made, by the content of their DXIL (and, for compute, their binding; for
/// graphics, their state).
pub struct Libraries<B: GraphicsBackend> {
    compute: HashMap<[u8; 32], Pipe<B>>,
    render: HashMap<[u8; 32], Pipe<B>>,
}

impl<B: GraphicsBackend> Default for Libraries<B> {
    fn default() -> Self {
        Libraries {
            compute: HashMap::new(),
            render: HashMap::new(),
        }
    }
}

/// Whether `made` may be stored in `Libraries` (never cache put-off work or retriable atomic64 refusals).
pub(crate) fn should_cache_pipe<B: GraphicsBackend>(
    made: &Pipe<B>,
    put_off_changed: bool,
    retriable_atomic64: bool,
) -> bool {
    if put_off_changed || retriable_atomic64 {
        return false;
    }
    !matches!(made, Pipe::Refused(reason) if why::is_put_off(reason))
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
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
        let retriable_atomic64 = matches!(made, Pipe::Refused(why::CONVERSION))
            && !options().atomic_locks
            && self.shaders.has_atomic64_refusal(name);
        if should_cache_pipe(&made, self.shaders.put_off != put_off, retriable_atomic64) {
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
        let binding = Binding {
            name: name.into(),
            shader_hash: Binding::parse_stage_hash(name, "compute"),
            ..Binding::of(shader)
        };
        let made = self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), self.compile_wait);
        match made {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => self.put_off(),
            Ok(Some(pso)) => {
                self.shaders.pipelines += 1;
                self.host.backend.name_pipeline(&pso, name);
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

    /// One round of making the compute pipelines of `shaders` (name, translation) before the title
    /// runs (`glue::prepare_compute`), into the library [`Self::compute_pipe`] looks in. The first
    /// round starts every compile on the `pipeline-compile` threads; later rounds pick up those
    /// done. Returns the ones still compiling, and how many were made and how many failed. Quiet:
    /// what the title never uses is not counted or logged as its own work, and a shader the host
    /// refuses is left for the title's use to refuse (and count) as before.
    pub fn prepare_compute_round<'a>(&mut self, shaders: Vec<&'a (String, HostShader)>) -> (Vec<&'a (String, HostShader)>, usize, usize) {
        let (left, made, failed, _unsupported) = self.prepare_compute_round_detailed(shaders);
        (left, made, failed.len())
    }

    /// Detailed variant of [`Self::prepare_compute_round`] returning failed pipeline labels and
    /// unsupported count so startup and offline prewarm report exact counts and can retry fallbacks.
    pub(crate) fn prepare_compute_round_detailed<'a>(
        &mut self,
        shaders: Vec<&'a (String, HostShader)>,
    ) -> (Vec<&'a (String, HostShader)>, usize, Vec<String>, usize) {
        let (mut made, mut failed, mut unsupported_count) = (0, Vec::new(), 0);
        let left = shaders
            .into_iter()
            .filter(|(name, shader)| {
                if unsupported(shader, true).is_some() {
                    unsupported_count += 1;
                    return false;
                }
                let Some(threads) = threads_of(&shader.dxil) else {
                    unsupported_count += 1;
                    return false;
                };
                let key = compute_key(shader);
                if self.libraries.compute.contains_key(&key) {
                    return false;
                }
                let binding = Binding {
                    name: name.as_str().into(),
                    shader_hash: Binding::parse_stage_hash(name, "compute"),
                    ..Binding::of(shader)
                };
                match self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), std::time::Duration::ZERO) {
                    Ok(None) => true,
                    Ok(Some(pso)) => {
                        made += 1;
                        self.host.backend.name_pipeline(&pso, name);
                        self.libraries.compute.insert(key, Pipe::Compute(Rc::new(ComputePso { pso, threads, binding: Some(binding) })));
                        false
                    }
                    Err(e) => {
                        failed.push(name.clone());
                        // Read at each failure: they are few (`failed=` of the warm-up line).
                        if baremetal_core::env_on("BAREMETAL_TRACE_WARM_FAILS") {
                            tracing::warn!("warm: compute pipeline {name} failed before the title: {e}");
                        }
                        false
                    }
                }
            })
            .collect();
        (left, made, failed, unsupported_count)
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
        self.render_pipe_passes_with_ps_hash(vs, more, ps, graphics, name, None)
    }

    pub(crate) fn render_pipe_passes_with_ps_hash(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
        ps_hash: Option<u64>,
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
        let made = self.make_render(vs, more, ps, graphics, name, ps_hash);
        #[cfg(target_os = "macos")]
        if baremetal_metal::metal::render_compile_wait_pending() {
            return made;
        }
        let retriable_atomic64 = matches!(
            made,
            Pipe::Refused(why::CONVERSION) | Pipe::MeshRefused(MeshRefusal::ConversionFailed)
        ) && !options().atomic_locks
            && self.shaders.has_atomic64_refusal(name);
        if should_cache_pipe(&made, self.shaders.put_off != put_off, retriable_atomic64) {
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
        ps_hash: Option<u64>,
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
        let vs_hash = Binding::parse_stage_hash(name, if mesh { "mesh" } else { "vertex" })
            .or_else(|| Binding::parse_stage_hash(name, "vertex"));
        let ps_hash = ps_hash.or_else(|| Binding::parse_stage_hash(name, "pixel"));
        let ps_full = ps.map(|ps| Binding { name: name.into(), shader_hash: ps_hash, ..Binding::of(ps) });
        let mut vs_binding = Binding { name: name.into(), shader_hash: vs_hash, ..Binding::of(vs) };
        if let Some(p) = &ps_full {
            vs_binding.typed_buffers |= p.typed_buffers;
            vs_binding.heap_typed_buffers |= p.heap_typed_buffers;
            vs_binding.typed_buf_masks =
                super::list::combine_typed_buf_masks(vs_binding.typed_buf_masks, p.typed_buf_masks);
            vs_binding.ps_heap_access = Some(p.heap_access.clone());
            vs_binding.bake_buf_masks = match (vs_binding.bake_buf_masks, p.bake_buf_masks) {
                (Some(mut vm), Some(pm)) => {
                    for (v, m) in vm.iter_mut().zip(pm) {
                        *v |= m;
                    }
                    Some(vm)
                }
                _ => None,
            };
        }
        if !more.is_empty() {
            vs_binding.typed_buf_masks = None;
            vs_binding.heap_typed_buffers |= vs_binding.typed_buffers && vs_binding.heap;
        }
        // As for compute: without the host's layout the converter makes the user-data block a
        // root CBV (a pointer), while the host writes its dwords inline, so the shader reads its
        // user data (descriptor table offsets, root constants) from address 0.
        let vs_layout = vs_binding.layout();
        let ps_layout = ps_full.as_ref().and_then(Binding::layout);
        let ps_binding = ps_full
            .filter(|b| b.memory || b.view_addresses || b.sampler_words || b.atomic_locks || b.dwords > 0 || !b.views.is_empty());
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
        let (wait, off_frame) = {
            let (selected, off) = prewarm_gfx_select_frame_wait(
                prewarm_gfx_enabled(),
                allow_atomic_locks_retry(),
                self.compile_wait,
            );
            if off {
                note_prewarm_gfx_coverage();
                (selected, true)
            } else {
                #[cfg(target_os = "macos")]
                {
                    // Console states can leave topology unspecified until the draw. Keep a screen-like
                    // vertex pass on the ordinary budget in either case.
                    const UNDEFINED: u32 = 0;
                    const TRIANGLE: u32 = 3;
                    let screen = !mesh && !rect_strip && g.inputs().is_empty() && attributes.is_empty()
                        && desc.depth_test.is_none() && desc.stencil.is_none()
                        && matches!(g.topology_type, UNDEFINED | TRIANGLE);
                    (crate::prewarm::graphics_compile_wait(screen, self.compile_wait), false)
                }
                #[cfg(not(target_os = "macos"))]
                (selected, false)
            }
        };
        match self.host.backend.create_render_pipeline_within(&desc, wait) {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => {
                if off_frame {
                    note_prewarm_gfx_off_thread();
                }
                self.put_off()
            }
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

    #[test]
    fn conservative_hiz_targets_only_depth_pyramid_init_and_keys_options_apart() {
        assert!(is_hiz_init_hash("2dc602192abf6288"));
        assert!(is_hiz_init_hash("2dc602192abf62880123456789abcdef"));
        assert!(!is_hiz_init_hash("00fae01469d3945d"));
        assert!(!is_hiz_init_hash(""));

        let off = Options::default();
        assert!(!off.min_gather_samples);
        let on = Options { min_gather_samples: true, ..off };
        assert_ne!(format!("{off:?}"), format!("{on:?}"));
        assert!(!conservative_hiz(b"synthetic", off).min_gather_samples);
        assert!(conservative_hiz(b"synthetic", on).min_gather_samples);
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

    #[test]
    fn options_enables_sampler_words_and_layout_places_t3_between_view_addresses_and_locks() {
        use baremetal_backend::backend::RootParam;
        use baremetal_shader::emit::{MEMORY_SPACE, SAMPLER_WORDS_REG, VIEW_WRITES};

        assert!(super::options().sampler_words);
        let b = super::Binding {
            memory: true,
            view_addresses: true,
            sampler_words: true,
            atomic_locks: true,
            ..super::Binding::default()
        };
        let layout = b.layout().expect("layout");
        assert_eq!(
            layout.params,
            vec![
                RootParam::Srv { register: 0, space: MEMORY_SPACE },
                RootParam::Srv { register: 1, space: MEMORY_SPACE },
                RootParam::Srv { register: SAMPLER_WORDS_REG, space: MEMORY_SPACE },
                RootParam::Uav { register: VIEW_WRITES, space: MEMORY_SPACE },
            ]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cached_matches_translate_cached_on_miss_when_hw_rt_enabled() {
        use std::sync::atomic::{AtomicBool, Ordering};

        const CHILD_ENV: &str = "BAREMETAL_TEST_HW_RT_CACHED_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "native::shaders::tests::cached_matches_translate_cached_on_miss_when_hw_rt_enabled",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("BAREMETAL_HW_RT", "vrt1")
                .env_remove("BAREMETAL_NO_SHADER_CACHE")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        crate::shader_cache::use_native_cache(dir.path().to_path_buf())
            .expect("native shader cache opens in tempdir");
        assert!(super::hw_rt(), "BAREMETAL_HW_RT=vrt1 must enable hw_rt()");
        assert_eq!(super::hw_rt_cache_tag(), "hw_rt=vrt1");
        assert!(super::options().hw_rt);

        let container = b"hw-rt-cache-key-parity-test-container";
        assert!(
            super::cache_settings_key(container, super::options()).ends_with(" hw_rt=vrt1"),
            "cache_settings_key must include hw_rt_cache_tag when hw_rt is enabled"
        );
        assert!(!super::cached(container));
        assert!(!super::extra_cached(container, false, 1, [0; 32], None));
        assert!(!super::targets_cached(container, 1));

        let missed = AtomicBool::new(false);
        let _ = super::translate_cached_on_miss(container, super::options(), || {
            missed.store(true, Ordering::Relaxed);
        });
        assert!(missed.load(Ordering::Relaxed), "first translation must miss");
        assert!(
            super::cached(container),
            "cached() must hit the entry written by translate_cached_on_miss() under hw_rt"
        );

        let _ = super::translate_cached_on_miss(container, super::options(), || {
            panic!("second translation must hit cache under hw_rt");
        });

        let _ = super::translate_extra(container, false, 1, [0; 32], None);
        assert!(
            super::extra_cached(container, false, 1, [0; 32], None),
            "extra_cached() must match translate_extra() under hw_rt"
        );

        let _ = super::translate_targets(container, 1);
        assert!(
            super::targets_cached(container, 1),
            "targets_cached() must match translate_targets() under hw_rt"
        );
    }

    #[test]
    fn compute_msc_cache_stats_fails_closed_on_missing_or_unready_converter() {
        use super::ComputeMscCacheStats;
        assert!(ComputeMscCacheStats {
            hits: 10,
            misses: 0,
            unsupported: 2,
            converter_ready: true,
        }
        .all_cached());
        assert!(!ComputeMscCacheStats {
            hits: 10,
            misses: 1,
            unsupported: 2,
            converter_ready: true,
        }
        .all_cached());
        assert!(!ComputeMscCacheStats {
            hits: 0,
            misses: 0,
            unsupported: 0,
            converter_ready: false,
        }
        .all_cached());
        #[cfg(target_os = "macos")]
        {
            let empty = super::compute_msc_cache_stats(&[]);
            assert_eq!(empty.hits, 0);
            assert_eq!(empty.misses, 0);
            assert_eq!(empty.unsupported, 0);
            assert!(empty.all_cached());
        }
    }

    #[test]
    fn effective_options_is_shared_between_cached_and_no_f16_packed_fallback() {
        let code: Vec<u8> = [0x7E00_0281u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let ps = baremetal_shader::emit::graphics::container(
            baremetal_shader::HwStage::Ps,
            &code,
            &[0; 0x10],
        )
        .unwrap();
        let base = super::options();
        let eff = super::effective_options(&ps, base);
        assert_eq!(
            super::cache_settings_key(&ps, base),
            super::cache_settings_key_for(&eff),
            "cache_settings_key must use effective_options"
        );
        // `translate_no_f16_packed` must succeed on a valid container with F16_PACKED forced off.
        let fb = super::translate_no_f16_packed(&ps).expect("no-f16-packed fallback translates");
        assert_eq!(fb.stage, baremetal_shader::HwStage::Ps);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod sampler_words_gpu_tests {
    use super::*;
    use crate::native::host::NativeHost;
    use crate::native::list::NativeList;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_metal::mem::Alias;
    use baremetal_metal::metal::Metal;
    use std::sync::Arc;

    fn run(h: &NativeHost<Metal>, lists: &[&NativeList<Metal>]) {
        let q = h.backend.create_queue().unwrap();
        let f = h.backend.create_fence(0).unwrap();
        h.execute(&q, lists, &[], &[(&f, 1)]).unwrap();
        assert!(h.backend.wait(&f, 1, 10_000), "GPU did not finish");
    }

    fn title() -> Option<Title<Metal>> {
        if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
        {
            baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
            return None;
        }
        Some(Title::new(Metal::for_shader_test()?, Arc::new(PoolTable::default())))
    }

    /// Compute shader that loads a sampler's four console words (`s[24:27]`) from slot 3
    /// (byte offset `0x30`) of the sampler heap (`s7`) and writes all four dwords directly
    /// to a raw buffer UAV (`s[8:11]`), triggering Retry 7 (`sampler_words == true`, `t3, space 2`).
    fn sampler_words_slot3_container() -> Vec<u8> {
        let code: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (raw UAV from table 0)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0030, // s_load_dwordx4 s[24:27], s[14:15], 0x30 (sampler slot 3)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E0C_0280, // v_mov_b32 v6, 0
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0002, // s_cbranch_scc1 SKIP (lane 0 has v0 == 0; skips sample at runtime)
            0xF09C_0F08,
            0x00C4_0600, // image_sample_lz v[6:9], v[0:1], s[16:23], s[24:27]
            // SKIP: write all four sampler dwords to UAV offsets 0..16.
            0x7E04_0218, // v_mov_b32 v2, s24
            0x7E06_0219, // v_mov_b32 v3, s25
            0x7E08_021A, // v_mov_b32 v4, s26
            0x7E0A_021B, // v_mov_b32 v5, s27
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0 offset:0
            0xE070_0004,
            0x8002_0300, // buffer_store_dword v3, off, s[8:11], 0 offset:4
            0xE070_0008,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0 offset:8
            0xE070_000C,
            0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:12
            0xBF81_0000, // s_endpgm
        ];
        let mut uav = [0u8; 32];
        uav[0] = 0x41;
        uav[4..6].copy_from_slice(&[3, 3]);
        uav[16] = 1;
        uav[20..23].copy_from_slice(&[4, 4, 0]);
        crate::pipeline::test_compute_container(code, &[uav], 8)
    }

    #[test]
    fn a_compute_shader_reads_sampler_words_from_t3_space2_on_metal() {
        let container = sampler_words_slot3_container();
        let cs = translate(&container).expect("sampler-words compute shader translates");
        assert!(cs.sampler_words, "expected Retry 7 sampler_words flag");
        let binding = Binding::of(&cs);
        assert!(binding.sampler_words);
        let Some(mut t) = title() else { return };

        // Map one 64 KiB pool at a test title VA for the output UAV buffer.
        const VA: u64 = 0x18_0000_0000;
        const PAGE: usize = 0x1_0000;
        let mem = Alias::new(PAGE).unwrap();
        let pool = PoolInfo { id: 77, base: mem.primary as usize, len: PAGE, memory_entry: None };
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(VA as usize, PAGE, &pool, 0);
        let read_out = || -> [u32; 4] {
            // SAFETY: reads 4 dwords from our live mapped `mem` after GPU completion.
            unsafe {
                let s = std::slice::from_raw_parts(mem.primary.cast::<u32>(), 4);
                [s[0], s[1], s[2], s[3]]
            }
        };

        // Resource heap (16 entries) holding the output UAV at entry 2.
        let res_records = vec![0u8; 16 * 32];
        let res_start = res_records.as_ptr() as u64;
        let res_heap = t.host.heap(HeapKind::Resource, res_start, 16).unwrap();

        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[4], view[8]) = (1, 64, 1);
        [view[10], view[11]] = [VA as u32, (VA >> 32) as u32];
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, res_start + 64);
        assert!(t.host.mirror(res_start + 64).unwrap());

        // Sampler heap (16 entries, 16-byte stride per sampler slot): write a console sampler
        // (`CreateSamplerX`) at slot 3.
        let samp_records = vec![0u8; 16 * 16];
        let samp_start = samp_records.as_ptr() as u64;
        let samp_heap = t.host.heap(HeapKind::Sampler, samp_start, 16).unwrap();
        let slot3 = samp_start + 3 * 16;

        let mut cw = [0u32; 27];
        cw[1] = 0; // mag point
        cw[2] = 0; // min point
        cw[3] = 1; // mip point
        cw[5] = 0; // mode plain
        cw[6..9].copy_from_slice(&[1, 2, 3]);
        cw[9] = 1.0f32.to_bits();
        cw[10] = 5.25f32.to_bits();
        cw[11] = 0.5f32.to_bits();
        cw[13] = 1;
        cw[16] = 4;
        cw[17..21].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        let want_console = crate::sampler::encode_gfx10_words(&crate::sampler::console_fields(&cw));
        crate::descriptor::create_sampler_x(std::ptr::null_mut(), &cw, slot3);

        let Pipe::Compute(pso) = t.compute_pipe(&cs, "sampler words") else {
            panic!("compute_pipe failed: {:?}", t.shaders);
        };
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);

        let dispatch = |t: &Title<Metal>, sh: Option<&Rc<super::super::list::NativeHeap<Metal>>>| {
            // Seed sentinel words so we know the shader actually wrote fresh data.
            // SAFETY: inside `mem`'s mapped page before GPU dispatch.
            unsafe {
                std::slice::from_raw_parts_mut(mem.primary.cast::<u32>(), 4).fill(0xDEAD_BEEF);
            }
            let mut l = NativeList::default();
            l.set_heaps(Some(&res_heap), sh);
            l.set_compute_pipeline(&pso);
            l.set_compute_root_table(0, &res_heap, 2);
            l.dispatch(1, 1, 1).unwrap();
            run(&t.host, &[&l]);
            read_out()
        };

        // 1. Initial lazy populate via `each_view` reads the console sampler at slot 3.
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_console);

        // 2. Updating slot 3 to a D3D12 anisotropic sampler and mirroring updates `t3, space 2`.
        let mut dw = [0u32; 13];
        dw[0] = 0x55; // D3D12_FILTER_ANISOTROPIC
        dw[1..4].copy_from_slice(&[4, 5, 3]);
        dw[4] = (-2.0f32).to_bits();
        dw[5] = 8;
        dw[6] = 4;
        dw[7..11].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        dw[11] = 0.0f32.to_bits();
        dw[12] = f32::MAX.to_bits();
        let want_d3d = crate::sampler::encode_gfx10_words(&crate::sampler::d3d12_fields(&dw));
        crate::descriptor::create_sampler(std::ptr::null_mut(), &dw, slot3);
        assert!(t.host.mirror(slot3).unwrap());
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_d3d);

        // 3. Replaying the cached console sampler record via `mirror_cache::cached_mirror`
        //    must also update `heap.sampler_words`.
        let slot4 = samp_start + 4 * 16;
        crate::descriptor::create_sampler_x(std::ptr::null_mut(), &cw, slot4);
        assert!(t.host.mirror(slot4).unwrap());
        let rec4 = super::super::host::record_at(slot4);
        // SAFETY: `slot3` lies inside our live `samp_records` buffer.
        unsafe { std::ptr::copy_nonoverlapping(rec4.as_ptr(), slot3 as *mut u8, 12); }
        assert!(t.host.mirror(slot3).unwrap());
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_console);

        // 4. Dispatching with no bound sampler heap (`heaps.1 == None`) binds the shared zeroed
        //    32 KiB fallback buffer and reads `[0, 0, 0, 0]`.
        assert_eq!(dispatch(&t, None), [0, 0, 0, 0]);

        drop((res_records, samp_records, mem));
    }
}

#[cfg(test)]
mod prewarm_gfx_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn prewarm_gfx_enabled_defaults_on_and_zero_is_noop() {
        assert!(prewarm_gfx_enabled_for(None));
        assert!(prewarm_gfx_enabled_for(Some("")));
        assert!(prewarm_gfx_enabled_for(Some("1")));
        assert!(!prewarm_gfx_enabled_for(Some("0")), "BAREMETAL_PREWARM_GFX=0 must restore today's wait");
    }

    #[test]
    fn prewarm_gfx_select_frame_wait_zeros_when_on_and_skips_atomic_retry() {
        let ordinary = Duration::from_millis(250);
        let (wait, off) = prewarm_gfx_select_frame_wait(true, false, ordinary);
        assert!(off);
        assert_eq!(wait, Duration::ZERO, "off-frame path must not block the frame on pso_miss");

        let (wait, off) = prewarm_gfx_select_frame_wait(false, false, ordinary);
        assert!(!off);
        assert_eq!(wait, ordinary, "switch off keeps ordinary frame wait");

        let (wait, off) = prewarm_gfx_select_frame_wait(true, true, ordinary);
        assert!(!off);
        assert_eq!(wait, ordinary, "atomic-locks retry keeps ordinary wait");
    }

    #[test]
    fn prewarm_gfx_counters_track_coverage_and_off_thread_compiles() {
        prewarm_gfx_reset_counters_for_test();
        assert_eq!(prewarm_gfx_coverage(), 0);
        assert_eq!(prewarm_gfx_off_thread_compiles(), 0);
        note_prewarm_gfx_coverage();
        note_prewarm_gfx_coverage();
        note_prewarm_gfx_off_thread();
        assert_eq!(prewarm_gfx_coverage(), 2);
        assert_eq!(prewarm_gfx_off_thread_compiles(), 1);
        prewarm_gfx_reset_counters_for_test();
        assert_eq!((prewarm_gfx_coverage(), prewarm_gfx_off_thread_compiles()), (0, 0));
    }
}
