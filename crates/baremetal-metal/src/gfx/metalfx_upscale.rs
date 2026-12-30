//! `BAREMETAL_UPSCALER=9` (#745): MetalFX temporal upscaling replaces the title's FidelityFX
//! output. FidelityFX still runs; after its output pass, one MetalFX scaler upscales the inputs
//! FidelityFX read into a private RGB9E5Float texture, and a blit copies it over FidelityFX's
//! R9G9B9E5 output, which post-processing then reads. The mapping is the one `9-check` fitted
//! in world runs (#745): the title's jitter as it is, motion vectors in render pixels (scale 1).
//! If anything fails, the output is left as it was and the host's encoder order is still kept.
//! The native host leaves FidelityFX's own dispatches out only while MetalFX writes the output
//! ([`running`], #745), so a frame MetalFX does not write keeps FidelityFX's; only a frame already
//! recorded when MetalFX stops keeps last frame's composited output (counted, [`missed`]). With
//! `BAREMETAL_METALFX_PROBE=1`, every 64 frames a line compares the colour going in, the output
//! before the copy and after it; production replace / `6-mfx` skips that GPU→CPU readback.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use objc2_foundation::NSString;

/// Whether MetalFX wrote the output last time: the native host leaves FidelityFX's dispatches out
/// only then.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// Frames whose FidelityFX dispatches were left out but MetalFX did not write the output.
static MISSED: AtomicU64 = AtomicU64::new(0);
/// Frames that fell back because a required secondary output could not be produced cleanly.
static OUT2_FALLBACK: AtomicU64 = AtomicU64::new(0);
/// Frames whose motion texture was edge-clamped before MetalFX (sentinel / OOB → 0).
static MOTION_EDGE_CLAMPED: AtomicU64 = AtomicU64::new(0);

/// Title motion vectors are already in render pixels (`6-mfx` probe: scale `[1, 1]`).
pub(crate) const TITLE_MOTION_SCALE: [f32; 2] = [1.0, 1.0];
/// Title clears depth to 0 (far plane): reversed-Z for MetalFX.
pub(crate) const TITLE_DEPTH_REVERSED: bool = true;
/// Completion-owned 1×1 exposure textures kept while their command buffer may still read them.
const EXPOSURE_RING: usize = 8;

/// Whether MetalFX wrote the output last time.
pub fn running() -> bool {
    RUNNING.load(Relaxed)
}

/// MetalFX does not write the output (its inputs are not bound): FidelityFX's dispatches run.
pub fn stop() {
    RUNNING.store(false, Relaxed);
}

/// A frame whose FidelityFX dispatches were left out got no output from MetalFX.
pub fn missed() {
    MISSED.fetch_add(1, Relaxed);
}

pub fn missed_so_far() -> u64 {
    MISSED.load(Relaxed)
}

/// Required secondary TAAU output could not be copied; MetalFX replacement was not committed.
pub fn out2_fallback() {
    OUT2_FALLBACK.fetch_add(1, Relaxed);
}

pub fn out2_fallback_so_far() -> u64 {
    OUT2_FALLBACK.load(Relaxed)
}

fn note_motion_edge_clamped() {
    MOTION_EDGE_CLAMPED.fetch_add(1, Relaxed);
}

/// Frames that bound an edge-clamped motion texture into MetalFX temporal.
pub fn motion_edge_clamped_so_far() -> u64 {
    MOTION_EDGE_CLAMPED.load(Relaxed)
}

use super::*;
use crate::metalfx_temporal::{
    motion_edge_clamp_plan, Mtl4TemporalScaler, TemporalDesc, TemporalFrame, TemporalScaler,
    REACTIVE_MASK_FORMAT,
};

type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type RawFence = Retained<ProtocolObject<dyn MTLFence>>;
type PipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
/// `(detail, cut)` reactive-mask compute pipelines from one MSL library.
type ReactivePipelines = (PipelineState, PipelineState);

/// Ring of 1×1 exposure textures; a slot stays busy until its command buffer has finished.
#[derive(Default)]
struct ExposureRing {
    slots: Vec<(RawTexture, Option<Cb>)>,
    next: usize,
}

impl ExposureRing {
    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy.as_ref().is_some_and(|cb| cb.status().0 >= 4) {
                *busy = None;
            }
        }
    }

    /// Writes `value` into a free ring slot owned until `cb` completes; never overwrites an
    /// in-flight texel.
    fn acquire(
        &mut self,
        m: &Metal,
        value: f32,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<RawTexture, String> {
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                write_exposure(&self.slots[idx].0, value)?;
                self.slots[idx].1 = Some(cb.retain());
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < EXPOSURE_RING {
            let tex = exposure_texture(m, value)?;
            self.slots.push((tex.clone(), Some(cb.retain())));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx: exposure ring exhausted (in-flight submits)".into())
    }
}

#[derive(Default)]
pub(crate) struct Upscale {
    /// The scaler and its output texture; FidelityFX's output seen as RGB9E5Float (by its address);
    /// command buffers the scaler encoded into that have not run; sizes and formats MetalFX made
    /// no scaler for (not tried again). Exposure textures live in [`Self::exposure_ring`].
    scaler: Option<(TemporalScaler, RawTexture)>,
    exposure_ring: ExposureRing,
    view: Option<(usize, RawTexture)>,
    flight: Vec<Cb>,
    refused_desc: Option<TemporalDesc>,
    refused: bool,
    /// Reused across frames on the same queue (avoids `newFence` every encode).
    fence: Option<RawFence>,
    /// Opt-in (`BAREMETAL_METALFX_PROBE=1`) centre crops every 64 frames.
    frame: u64,
    probe: Option<(Cb, MTLPixelFormat, [RawBuffer; 4])>,
    /// Lazy-compiled sanitize kernel; `None` until first `encode`, `Some(Err)` on failure.
    sanitize_pipeline: Option<Result<PipelineState, String>>,
    /// Completion-owned ring of private sanitize textures (no cross-frame WAR across in-flight CBs).
    sanitize_ring: SanitizeRing,
    /// Lazy-compiled reactive-mask kernels; `None` until first attempt, `Some(Err)` sticks fail-closed.
    reactive_pipeline: Option<Result<ReactivePipelines, String>>,
    /// Completion-owned R8Unorm masks (one live bind per frame; never sampled after this CB).
    reactive_ring: ReactiveMaskRing,
    /// Two private depth copies at render size; ping-pong previous frame for disocclusion.
    prev_depth: PrevDepthRing,
    /// Lazy-compiled motion edge-clamp kernel; `None` until first attempt, `Some(Err)` fail-closed.
    motion_clamp_pipeline: Option<Result<PipelineState, String>>,
    /// Completion-owned RG16Float motion copies (sentinel / OOB zeroed).
    motion_clamp_ring: MotionClampRing,
}

/// `BAREMETAL_METALFX_PROBE=1` enables the 64-frame GPU→CPU crop readback in replace / `6-mfx`.
pub(crate) fn probe_crops_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| probe_crops_from_env(std::env::var("BAREMETAL_METALFX_PROBE").ok().as_deref()))
}

/// Parses the probe env value: only an explicit `1` turns crops on.
pub(crate) fn probe_crops_from_env(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether the title's second TAAU UAV can take a blit of MetalFX's output.
/// `R32Uint` matches `RGB9E5Float` (same 32-bit texels; copy goes through a format view).
pub(crate) fn out2_accepts_copy(
    width: usize,
    height: usize,
    format: MTLPixelFormat,
    want_w: usize,
    want_h: usize,
    want_format: MTLPixelFormat,
) -> bool {
    if width != want_w || height != want_h {
        return false;
    }
    format == want_format
        || (want_format == MTLPixelFormat::RGB9E5Float
            && matches!(format, MTLPixelFormat::R32Uint | MTLPixelFormat::RGB9E5Float))
}

/// Why a required secondary output cannot be produced before MetalFX replacement is committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequiredOutputGate {
    Ready,
    /// `output2` is set but size/format cannot take MetalFX's blit.
    Out2Incompatible,
}

/// Validates every required output before MetalFX replaces the title chain.
/// Primary is always required (caller already holds it); secondary only when `output2` is `Some`.
pub(crate) fn gate_required_outputs(
    output2: Option<(usize, usize, MTLPixelFormat)>,
    want_w: usize,
    want_h: usize,
    want_format: MTLPixelFormat,
) -> RequiredOutputGate {
    let Some((w, h, format)) = output2 else {
        return RequiredOutputGate::Ready;
    };
    if out2_accepts_copy(w, h, format, want_w, want_h, want_format) {
        RequiredOutputGate::Ready
    } else {
        RequiredOutputGate::Out2Incompatible
    }
}

/// Positive finite exposure for MetalFX; `1.0` on garbage.
pub(crate) fn sanitize_exposure(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        1.0
    }
}

impl Metal {
    /// Encodes `pass` into `cb` (no encoder open on it): snapshots real depth/motion for frame
    /// interpolation when enabled, then runs `9-check`'s compare or `9`/`6-mfx`'s upscale (unless
    /// `pass.capture_only`).
    pub(crate) fn encode_upscale(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) {
        if self.interp_capture.get() || pass.capture_only {
            self.interp_inputs.borrow_mut().capture_with_order(
                &self.dev,
                cb,
                &pass.depth.tex,
                &pass.motion.tex,
                crate::present_interp::CaptureMeta {
                    depth_reversed: TITLE_DEPTH_REVERSED,
                    motion_scale: TITLE_MOTION_SCALE,
                    jitter: pass.jitter,
                    reset: pass.reset,
                },
                |blit| {
                    if let Some(o) = order {
                        o.wait_blit(blit);
                    }
                },
                |blit| {
                    if let Some(o) = order {
                        o.update_blit(blit);
                        o.barrier();
                    }
                },
            );
        }
        if pass.capture_only {
            return;
        }
        if !pass.replace {
            return self.encode_upscale_check(cb, pass, order);
        }
        let mut upscale = self.metalfx_upscale.borrow_mut();
        let wrote = upscale.encode(self, cb, pass, order);
        RUNNING.store(wrote == Ok(true), Relaxed);
        if pass.left_out && wrote != Ok(true) {
            missed();
        }
        if let Err(error) = wrote
            && !std::mem::replace(&mut upscale.refused, true)
        {
            tracing::warn!(%error, "metalfx: MetalFX could not run; FidelityFX's output is used");
        }
    }
}

/// A 1x1 R16Float exposure texture. MetalFX's auto exposure wrote an all-zero output on a frame
/// whose colour held any +Inf texel (#745); an exposure texture does not.
pub(super) fn unit_exposure(m: &Metal) -> Result<RawTexture, String> {
    exposure_texture(m, 1.0)
}

/// Writes `value` (finite, > 0) into a new 1×1 R16Float exposure texture.
pub(crate) fn exposure_texture(m: &Metal, value: f32) -> Result<RawTexture, String> {
    exposure_texture_on_dev(&m.dev, value)
}

fn exposure_texture_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    value: f32,
) -> Result<RawTexture, String> {
    // SAFETY: a plain 1x1 descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R16Float,
            1,
            1,
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    let t = dev
        .newTextureWithDescriptor(&td)
        .ok_or("no exposure texture")?;
    write_exposure(&t, value)?;
    Ok(t)
}

/// Half-float bits for a positive finite exposure; `1.0` on garbage.
pub(crate) fn exposure_f16_bits(value: f32) -> u16 {
    float_to_f16_bits(sanitize_exposure(value))
}

fn float_to_f16_bits(v: f32) -> u16 {
    // IEEE754 binary16 from f32 (round-to-nearest-even), enough for MetalFX's exposure texel.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mut mant = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    // Round mantissa from 23 to 10 bits.
    mant += 0x1000;
    if mant & 0x80_0000 != 0 {
        mant = 0;
        exp += 1;
        if exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

pub(crate) fn write_exposure(
    tex: &ProtocolObject<dyn MTLTexture>,
    value: f32,
) -> Result<(), String> {
    let half = exposure_f16_bits(value);
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    // SAFETY: two bytes, one R16Float texel, into a shared 1x1 texture.
    unsafe {
        tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            region,
            0,
            NonNull::from(&half).cast(),
            2,
        );
    }
    Ok(())
}

/// RGB9E5 view of an R32Uint TAAU UAV, or a clone when formats already match.
fn out2_copy_dest(
    out2: &Texture,
    want_format: MTLPixelFormat,
) -> Option<RawTexture> {
    match out2.tex.pixelFormat() {
        MTLPixelFormat::R32Uint if want_format == MTLPixelFormat::RGB9E5Float => {
            out2.tex.newTextureViewWithPixelFormat(MTLPixelFormat::RGB9E5Float)
        }
        _ => Some(out2.tex.clone()),
    }
}

const SANITIZE_RING: usize = 4;

/// Completion-owned ring of private sanitize textures (prevents cross-frame WAR across in-flight CBs).
#[derive(Default)]
struct SanitizeRing {
    desc: Option<TemporalDesc>,
    slots: Vec<(RawTexture, Option<Cb>)>,
    next: usize,
}

impl SanitizeRing {
    fn clear(&mut self) {
        self.desc = None;
        self.slots.clear();
        self.next = 0;
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy.as_ref().is_some_and(|cb| cb.status().0 >= 4) {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        m: &Metal,
        desc: &TemporalDesc,
        usage: MTLTextureUsage,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<RawTexture, String> {
        if self.desc.as_ref() != Some(desc) {
            self.clear();
            self.desc = Some(*desc);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some(cb.retain());
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < SANITIZE_RING {
            let tex = alloc_sanitize_tex(m, desc.input, desc.color, usage)?;
            self.slots.push((tex.clone(), Some(cb.retain())));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx: sanitize ring exhausted (in-flight submits)".into())
    }
}

const SANITIZE_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
// Bitwise IEEE-754 check: immune to fast-math folding away isnan()/isinf().
static inline float sanitize_channel(float v) {
    uint bits = as_type<uint>(v);
    uint mag = bits & 0x7fffffffu;
    // Negative (including -0/-Inf/-NaN) or NaN (exp==0xff && mant!=0) -> 0.0f
    if ((bits & 0x80000000u) != 0u || mag > 0x7f800000u) return 0.0f;
    // +Inf (mag==0x7f800000) or > max finite RGB9E5 (65408.0f, 0x477f8000) -> 65408.0f
    if (mag >= 0x477f8000u) return 65408.0f;
    return v;
}
kernel void sanitize_color(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= src.get_width() || gid.y >= src.get_height()) return;
    float4 c = src.read(gid);
    dst.write(float4(
        sanitize_channel(c.r),
        sanitize_channel(c.g),
        sanitize_channel(c.b),
        sanitize_channel(c.a)
    ), gid);
}"#;

/// `BAREMETAL_METALFX_SANITIZE=0` disables the color sanitize pre-pass; default is on.
pub(crate) fn sanitize_enabled_from_env(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0"))
}

fn sanitize_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        sanitize_enabled_from_env(std::env::var("BAREMETAL_METALFX_SANITIZE").ok().as_deref())
    })
}

/// `BAREMETAL_METALFX_MOTION_CLAMP=0` disables motion edge clamp; default is on (sky sentinel fix).
pub(crate) fn motion_clamp_enabled_from_env(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0"))
}

fn motion_clamp_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        motion_clamp_enabled_from_env(std::env::var("BAREMETAL_METALFX_MOTION_CLAMP").ok().as_deref())
    })
}

/// CPU reference for the bitwise IEEE-754 sanitize rule (matches `SANITIZE_MSL` bit-for-bit).
#[cfg(test)]
pub(crate) fn sanitize_rgb9e5_channel(v: f32) -> f32 {
    let bits = v.to_bits();
    let mag = bits & 0x7fff_ffff;
    if (bits & 0x8000_0000) != 0 || mag > 0x7f80_0000 {
        0.0
    } else if mag >= 0x477f_8000 {
        65408.0
    } else {
        v
    }
}

/// (threadgroupsPerGrid, threadsPerThreadgroup) for a 16×16 sanitize dispatch over `w×h`.
pub(crate) fn sanitize_threadgroup_grid(w: usize, h: usize) -> ([usize; 3], [usize; 3]) {
    ([(w + 15) / 16, (h + 15) / 16, 1], [16, 16, 1])
}

fn compile_sanitize_pipeline(dev: &ProtocolObject<dyn MTLDevice>) -> Result<PipelineState, String> {
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(SANITIZE_MSL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let func = lib
        .newFunctionWithName(&NSString::from_str("sanitize_color"))
        .ok_or("sanitize_color not in library")?;
    dev.newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| e.localizedDescription().to_string())
}

fn alloc_sanitize_tex(
    m: &Metal,
    dims: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<RawTexture, String> {
    alloc_sanitize_tex_on_dev(&m.dev, dims, format, usage)
}

fn alloc_sanitize_tex_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    [w, h]: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<RawTexture, String> {
    // SAFETY: a plain 2D private descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| "no sanitize texture".into())
}

/// Sanitizes color before MetalFX and, when use_gate, replaces the empty gate blit encoder.
fn try_sanitize_color(
    m: &Metal,
    desc: &TemporalDesc,
    scaler: &TemporalScaler,
    color: &ProtocolObject<dyn MTLTexture>,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    use_gate: bool,
    fence: Option<&ProtocolObject<dyn MTLFence>>,
    order: Option<&Order<'_>>,
    pipeline_cache: &mut Option<Result<PipelineState, String>>,
    sanitize_ring: &mut SanitizeRing,
) -> Option<RawTexture> {
    if !sanitize_enabled() {
        return None;
    }
    let pipeline = pipeline_cache
        .get_or_insert_with(|| compile_sanitize_pipeline(&m.dev))
        .as_ref()
        .map_err(|e| {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: sanitize compile failed; raw color"));
        })
        .ok()?;
    let usage = MTLTextureUsage::ShaderWrite | scaler.usage()[0];
    let sc = match sanitize_ring.acquire(m, desc, usage, cb) {
        Ok(t) => t,
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: sanitize texture acquire failed"));
            return None;
        }
    };
    let raw_enc = cb.computeCommandEncoder()?;
    let enc = Encoding::new(raw_enc);
    if use_gate {
        if let Some(o) = order { o.wait_compute(&enc); }
    }
    enc.setComputePipelineState(&**pipeline);
    // SAFETY: color (src) and sc (dst) are live private/shared textures matching the kernel.
    unsafe {
        enc.setTexture_atIndex(Some(color), 0);
        enc.setTexture_atIndex(Some(&*sc), 1);
    }
    let (groups, gs) = sanitize_threadgroup_grid(desc.input[0], desc.input[1]);
    enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(gs));
    if let (true, Some(f)) = (use_gate, fence) {
        enc.updateFence(f);
    }
    enc.end();
    Some(sc)
}

/// Exactly two previous-depth slots; never grows past two textures.
const PREV_DEPTH_SLOTS: usize = 2;
const REACTIVE_MASK_RING: usize = 4;

/// Pure plan for whether this frame enables a reactive mask on the scaler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReactiveMaskPlan {
    pub format: Option<MTLPixelFormat>,
    pub bind: bool,
}

/// Fail closed unless every gate is open: usable inputs, a compiled kernel, and a mask texture.
pub(crate) fn reactive_mask_plan(inputs_ok: bool, pipeline_ok: bool, mask_ready: bool) -> ReactiveMaskPlan {
    if inputs_ok && pipeline_ok && mask_ready {
        ReactiveMaskPlan {
            format: Some(REACTIVE_MASK_FORMAT),
            bind: true,
        }
    } else {
        ReactiveMaskPlan {
            format: None,
            bind: false,
        }
    }
}

/// Whether colour/depth match render size and formats the reactive kernel can sample.
pub(crate) fn reactive_inputs_usable(
    input: [usize; 2],
    color_size: [usize; 2],
    color_format: MTLPixelFormat,
    depth_size: [usize; 2],
    depth_format: MTLPixelFormat,
) -> bool {
    color_size == input
        && depth_size == input
        && reactive_color_format_ok(color_format)
        && reactive_depth_format_ok(depth_format)
}

fn reactive_color_format_ok(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::RGBA16Float
            | MTLPixelFormat::RGBA32Float
            | MTLPixelFormat::BGRA8Unorm
            | MTLPixelFormat::RGBA8Unorm
            | MTLPixelFormat::RGB10A2Unorm
            | MTLPixelFormat::RGB9E5Float
    )
}

fn reactive_depth_format_ok(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::R32Float
            | MTLPixelFormat::R16Float
            | MTLPixelFormat::Depth32Float
            | MTLPixelFormat::Depth16Unorm
            // The title supplies Depth32Float_Stencil8 (MTLPixelFormat 260). Without it
            // `reactive_inputs_usable` returned false on EVERY frame, so the reactive mask was
            // never active in-game. The scaler reads the depth plane, not the stencil.
            | MTLPixelFormat::Depth32Float_Stencil8
    )
}

/// Compile the reactive kernel only when inputs already look usable (fail closed otherwise).
pub(crate) fn reactive_should_build_pipeline(inputs_ok: bool) -> bool {
    inputs_ok
}

/// Bookkeeping for the 2-entry previous-depth ring (no textures): slot count never exceeds 2.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrevDepthRingState {
    pub key: Option<([usize; 2], u32)>,
    pub slot_count: usize,
    pub frames: u32,
}

/// Records one frame against `state`; on size/format change reallocates conceptually to exactly 2.
pub(crate) fn note_prev_depth_frame(
    state: &mut PrevDepthRingState,
    dims: [usize; 2],
    format_id: u32,
) {
    let key = (dims, format_id);
    if state.key != Some(key) {
        state.key = Some(key);
        state.slot_count = PREV_DEPTH_SLOTS;
        state.frames = 0;
    }
    state.frames = state.frames.saturating_add(1);
}

/// Two private depth copies at render size; ping-pong the previous frame for disocclusion.
#[derive(Default)]
struct PrevDepthRing {
    slots: [Option<RawTexture>; PREV_DEPTH_SLOTS],
    /// Next slot to store this frame's depth into.
    write: usize,
    /// Slot holding the previous frame's depth, once at least one store has run.
    prev: Option<usize>,
    key: Option<([usize; 2], MTLPixelFormat)>,
}

impl PrevDepthRing {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn ensure(
        &mut self,
        m: &Metal,
        dims: [usize; 2],
        format: MTLPixelFormat,
    ) -> Result<(), String> {
        self.ensure_on_dev(&m.dev, dims, format)
    }

    fn ensure_on_dev(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        dims: [usize; 2],
        format: MTLPixelFormat,
    ) -> Result<(), String> {
        if self.key == Some((dims, format)) && self.slots.iter().all(|s| s.is_some()) {
            return Ok(());
        }
        self.clear();
        for slot in &mut self.slots {
            *slot = Some(alloc_prev_depth_tex_on_dev(dev, dims, format)?);
        }
        self.key = Some((dims, format));
        Ok(())
    }

    fn previous(&self) -> Option<&ProtocolObject<dyn MTLTexture>> {
        self.prev
            .and_then(|i| self.slots[i].as_deref())
    }

    fn store_dest(&self) -> RawTexture {
        self.slots[self.write]
            .as_ref()
            .expect("ensure before store")
            .clone()
    }

    fn finish_store(&mut self) {
        self.prev = Some(self.write);
        self.write = 1 - self.write;
    }

    #[cfg(test)]
    fn slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

/// Completion-owned R8Unorm reactive masks (no cross-frame sampling of a stale mask).
#[derive(Default)]
struct ReactiveMaskRing {
    key: Option<[usize; 2]>,
    slots: Vec<(RawTexture, Option<Cb>)>,
    next: usize,
}

impl ReactiveMaskRing {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy.as_ref().is_some_and(|cb| cb.status().0 >= 4) {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        m: &Metal,
        dims: [usize; 2],
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<RawTexture, String> {
        if self.key != Some(dims) {
            self.clear();
            self.key = Some(dims);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some(cb.retain());
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < REACTIVE_MASK_RING {
            let tex = alloc_reactive_mask_tex(m, dims)?;
            self.slots.push((tex.clone(), Some(cb.retain())));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx: reactive mask ring exhausted (in-flight submits)".into())
    }
}

const REACTIVE_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
// Depth-delta disocclusion (no motion reprojection) + local luma contrast for fine detail.
// prev_depth may alias depth on the first frame (dd=0).
kernel void reactive_mask(
    texture2d<float, access::read>  color [[texture(0)]],
    texture2d<float, access::read>  depth [[texture(1)]],
    texture2d<float, access::read>  prev_depth [[texture(2)]],
    texture2d<float, access::write> mask [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = color.get_width();
    uint h = color.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float reactive = 0.0f;
    float d0 = depth.read(gid).r;
    float d1 = prev_depth.read(gid).r;
    float dd = fabs(d0 - d1);
    float refd = max(max(fabs(d0), fabs(d1)), 1e-3f);
    if (dd > 0.01f * refd + 1e-4f) reactive = 1.0f;
    // Thin-feature luma: centre vs cross neighbours (not full 3x3 range — keeps TAA history).
    float3 c = color.read(gid).rgb;
    float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    float acc = 0.0f;
    uint n = 0u;
    int2 offs[4] = { int2(1,0), int2(-1,0), int2(0,1), int2(0,-1) };
    for (uint i = 0u; i < 4u; i++) {
        int2 q = int2(gid) + offs[i];
        if (q.x < 0 || q.y < 0 || q.x >= int(w) || q.y >= int(h)) continue;
        acc += dot(color.read(uint2(q)).rgb, float3(0.2126f, 0.7152f, 0.0722f));
        n += 1u;
    }
    if (n > 0u) {
        float edge = fabs(luma - acc / float(n));
        // Soft edges: tiny nudge. Hard thin contrast (cables vs sky): full reject.
        if (edge > 0.2f) {
            float hard = saturate((edge - 0.2f) * 2.0f);
            float thin = hard > 0.5f ? 1.0f : hard * 0.05f;
            reactive = max(reactive, thin);
        }
    }
    mask.write(float4(reactive), gid);
}
// Title camera-cut flag: whole mask reactive (scaler reset alone drops history; this steers weights).
kernel void reactive_mask_cut(
    texture2d<float, access::write> mask [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= mask.get_width() || gid.y >= mask.get_height()) return;
    mask.write(float4(1.0f), gid);
}"#;

fn compile_reactive_pipelines(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> Result<ReactivePipelines, String> {
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(REACTIVE_MSL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let detail = lib
        .newFunctionWithName(&NSString::from_str("reactive_mask"))
        .ok_or("reactive_mask not in library")?;
    let cut = lib
        .newFunctionWithName(&NSString::from_str("reactive_mask_cut"))
        .ok_or("reactive_mask_cut not in library")?;
    let detail = dev
        .newComputePipelineStateWithFunction_error(&detail)
        .map_err(|e| e.localizedDescription().to_string())?;
    let cut = dev
        .newComputePipelineStateWithFunction_error(&cut)
        .map_err(|e| e.localizedDescription().to_string())?;
    Ok((detail, cut))
}

fn alloc_reactive_mask_tex(m: &Metal, dims: [usize; 2]) -> Result<RawTexture, String> {
    alloc_reactive_mask_tex_on_dev(&m.dev, dims)
}

fn alloc_reactive_mask_tex_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    [w, h]: [usize; 2],
) -> Result<RawTexture, String> {
    // SAFETY: plain 2D private R8Unorm descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            REACTIVE_MASK_FORMAT,
            w,
            h,
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| "no reactive mask texture".into())
}

fn alloc_prev_depth_tex_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    [w, h]: [usize; 2],
    format: MTLPixelFormat,
) -> Result<RawTexture, String> {
    // SAFETY: plain 2D private depth-sized descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| "no previous-depth texture".into())
}

const MOTION_CLAMP_RING: usize = 4;

/// Completion-owned motion copies after edge clamp (no cross-frame WAR across in-flight CBs).
#[derive(Default)]
struct MotionClampRing {
    key: Option<([usize; 2], MTLPixelFormat)>,
    slots: Vec<(RawTexture, Option<Cb>)>,
    next: usize,
}

impl MotionClampRing {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy.as_ref().is_some_and(|cb| cb.status().0 >= 4) {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        m: &Metal,
        dims: [usize; 2],
        format: MTLPixelFormat,
        usage: MTLTextureUsage,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<RawTexture, String> {
        let key = (dims, format);
        if self.key != Some(key) {
            self.clear();
            self.key = Some(key);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some(cb.retain());
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < MOTION_CLAMP_RING {
            let tex = alloc_motion_clamp_tex(m, dims, format, usage)?;
            self.slots.push((tex.clone(), Some(cb.retain())));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx: motion clamp ring exhausted (in-flight submits)".into())
    }
}

const MOTION_CLAMP_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
// Zero non-finite / sentinel (-10000) / out-of-frame motion so temporal history stays in-rect.
kernel void motion_edge_clamp(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = src.get_width();
    uint h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float4 v = src.read(gid);
    uint bx = as_type<uint>(v.x) & 0x7fffffffu;
    uint by = as_type<uint>(v.y) & 0x7fffffffu;
    bool finite = (bx < 0x7f800000u) && (by < 0x7f800000u);
    float lim_x = min(float(w), 4096.0f);
    float lim_y = min(float(h), 4096.0f);
    bool valid = finite && (fabs(v.x) < lim_x) && (fabs(v.y) < lim_y);
    float2 clean = valid ? v.xy : float2(0.0f, 0.0f);
    dst.write(float4(clean, 0.0f, 0.0f), gid);
}"#;

fn compile_motion_clamp_pipeline(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> Result<PipelineState, String> {
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(MOTION_CLAMP_MSL), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let func = lib
        .newFunctionWithName(&NSString::from_str("motion_edge_clamp"))
        .ok_or("motion_edge_clamp not in library")?;
    dev.newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| e.localizedDescription().to_string())
}

fn alloc_motion_clamp_tex(
    m: &Metal,
    dims: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<RawTexture, String> {
    alloc_motion_clamp_tex_on_dev(&m.dev, dims, format, usage)
}

fn alloc_motion_clamp_tex_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    [w, h]: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<RawTexture, String> {
    // SAFETY: plain 2D private motion-sized descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| "no motion clamp texture".into())
}

fn motion_format_ok(f: MTLPixelFormat) -> bool {
    matches!(
        f,
        MTLPixelFormat::RG16Float | MTLPixelFormat::RG32Float | MTLPixelFormat::RGBA16Float
    )
}

/// Builds the edge-clamped motion texture, or `None` to keep today's raw motion path.
fn try_motion_edge_clamp(
    m: &Metal,
    input: [usize; 2],
    motion: &ProtocolObject<dyn MTLTexture>,
    motion_usage: MTLTextureUsage,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    order: Option<&Order<'_>>,
    fence: Option<&ProtocolObject<dyn MTLFence>>,
    use_gate: bool,
    pipeline_cache: &mut Option<Result<PipelineState, String>>,
    ring: &mut MotionClampRing,
) -> Option<RawTexture> {
    if !motion_clamp_enabled() {
        return None;
    }
    let format = motion.pixelFormat();
    let dims = [motion.width(), motion.height()];
    if dims != input || !motion_format_ok(format) {
        return None;
    }
    let pipeline = pipeline_cache
        .get_or_insert_with(|| compile_motion_clamp_pipeline(&m.dev))
        .as_ref()
        .map_err(|e| {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: motion edge clamp compile failed; raw"));
        })
        .ok()?;
    let usage = MTLTextureUsage::ShaderWrite | motion_usage;
    let dst = match ring.acquire(m, input, format, usage, cb) {
        Ok(t) => t,
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: motion clamp acquire failed"));
            return None;
        }
    };
    debug_assert!(motion_edge_clamp_plan(true, true, true));
    let raw_enc = cb.computeCommandEncoder()?;
    let enc = Encoding::new(raw_enc);
    if use_gate {
        if let Some(o) = order {
            o.wait_compute(&enc);
        }
    }
    enc.setComputePipelineState(&**pipeline);
    // SAFETY: motion (src) and dst match motion_edge_clamp bindings.
    unsafe {
        enc.setTexture_atIndex(Some(motion), 0);
        enc.setTexture_atIndex(Some(&*dst), 1);
    }
    let (groups, gs) = sanitize_threadgroup_grid(input[0], input[1]);
    enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(gs));
    if let (true, Some(f)) = (use_gate, fence) {
        enc.updateFence(f);
    }
    enc.end();
    note_motion_edge_clamped();
    Some(dst)
}

fn blit_depth_to(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
    dims: [usize; 2],
) -> Result<(), String> {
    let blit = Encoding::new(cb.blitCommandEncoder().ok_or("no blit for previous depth")?);
    let size = MTLSize {
        width: dims[0],
        height: dims[1],
        depth: 1,
    };
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    // SAFETY: same size/format private textures; one mip, one slice.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            src, 0, 0, origin, size, dst, 0, 0, origin,
        );
    }
    blit.end();
    Ok(())
}

/// Builds the reactive mask for this frame, or `None` to keep today's `reactive: None` path.
fn try_reactive_mask(
    m: &Metal,
    input: [usize; 2],
    color: &ProtocolObject<dyn MTLTexture>,
    depth: &ProtocolObject<dyn MTLTexture>,
    camera_cut: bool,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    order: Option<&Order<'_>>,
    fence: Option<&ProtocolObject<dyn MTLFence>>,
    use_gate: bool,
    pipeline_cache: &mut Option<Result<ReactivePipelines, String>>,
    mask_ring: &mut ReactiveMaskRing,
    prev_depth: &mut PrevDepthRing,
) -> Option<RawTexture> {
    let inputs_ok = reactive_inputs_usable(
        input,
        [color.width(), color.height()],
        color.pixelFormat(),
        [depth.width(), depth.height()],
        depth.pixelFormat(),
    );
    if !reactive_should_build_pipeline(inputs_ok) {
        return None;
    }
    let pipelines = pipeline_cache
        .get_or_insert_with(|| compile_reactive_pipelines(&m.dev))
        .as_ref()
        .map_err(|e| {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: reactive mask compile failed; none"));
        })
        .ok()?;
    if prev_depth.ensure(m, input, depth.pixelFormat()).is_err() {
        return None;
    }
    let mask = match mask_ring.acquire(m, input, cb) {
        Ok(t) => t,
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(%e, "metalfx: reactive mask acquire failed"));
            return None;
        }
    };
    let prev_tex: &ProtocolObject<dyn MTLTexture> = prev_depth.previous().unwrap_or(depth);
    let raw_enc = cb.computeCommandEncoder()?;
    let enc = Encoding::new(raw_enc);
    if use_gate {
        if let Some(o) = order {
            o.wait_compute(&enc);
        }
    }
    let (groups, gs) = sanitize_threadgroup_grid(input[0], input[1]);
    if camera_cut {
        enc.setComputePipelineState(&*pipelines.1);
        // SAFETY: mask is a live private R8Unorm matching reactive_mask_cut.
        unsafe {
            enc.setTexture_atIndex(Some(&*mask), 0);
        }
    } else {
        enc.setComputePipelineState(&*pipelines.0);
        // SAFETY: colour/depth/prev/mask match reactive_mask bindings.
        unsafe {
            enc.setTexture_atIndex(Some(color), 0);
            enc.setTexture_atIndex(Some(depth), 1);
            enc.setTexture_atIndex(Some(prev_tex), 2);
            enc.setTexture_atIndex(Some(&*mask), 3);
        }
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(gs));
    if let (true, Some(f)) = (use_gate, fence) {
        enc.updateFence(f);
    }
    enc.end();
    let dest = prev_depth.store_dest();
    if blit_depth_to(cb, depth, &dest, input).is_err() {
        return None;
    }
    prev_depth.finish_store();
    debug_assert!(reactive_mask_plan(true, true, true).bind);
    Some(mask)
}

impl Upscale {
    fn encode(
        &mut self,
        m: &Metal,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) -> Result<bool, String> {
        let [color, depth, motion, fsr] = [&pass.color, &pass.depth, &pass.motion, &pass.output];
        let [color, depth, motion, fsr] = [&color.tex, &depth.tex, &motion.tex, &fsr.tex];
        let output_format = match fsr.pixelFormat() {
            MTLPixelFormat::R32Uint | MTLPixelFormat::RGB9E5Float => MTLPixelFormat::RGB9E5Float,
            other => other,
        };
        let input = [color.width(), color.height()];
        let inputs_ok = reactive_inputs_usable(
            input,
            input,
            color.pixelFormat(),
            [depth.width(), depth.height()],
            depth.pixelFormat(),
        );
        // Probe pipeline only when inputs allow; a sticky Err keeps fail-closed with no mask.
        let pipeline_ok = if reactive_should_build_pipeline(inputs_ok) {
            match &self.reactive_pipeline {
                Some(Ok(_)) => true,
                Some(Err(_)) => false,
                None => {
                    let compiled = compile_reactive_pipelines(&m.dev);
                    let ok = compiled.is_ok();
                    if let Err(ref e) = compiled {
                        tracing::warn!(%e, "metalfx: reactive mask compile failed; none");
                    }
                    self.reactive_pipeline = Some(compiled);
                    ok
                }
            }
        } else {
            false
        };
        let want_reactive = reactive_mask_plan(inputs_ok, pipeline_ok, true).format.is_some();
        let desc = TemporalDesc {
            input,
            output: [fsr.width(), fsr.height()],
            color: color.pixelFormat(),
            depth: depth.pixelFormat(),
            motion: motion.pixelFormat(),
            output_format,
            // An exposure texture of 1, not auto exposure (#745, `unit_exposure`).
            auto_exposure: false,
            reactive_mask_format: want_reactive.then_some(REACTIVE_MASK_FORMAT),
        };
        // Gate every required output before committing to MetalFX replacement.
        let out2_dims = pass.output2.as_ref().map(|t| {
            (t.tex.width(), t.tex.height(), t.tex.pixelFormat())
        });
        if gate_required_outputs(out2_dims, desc.output[0], desc.output[1], desc.output_format)
            != RequiredOutputGate::Ready
        {
            out2_fallback();
            return Ok(false);
        }
        let out2_dest = match &pass.output2 {
            Some(out2) => match out2_copy_dest(out2, desc.output_format) {
                Some(dest) => Some(dest),
                None => {
                    out2_fallback();
                    return Ok(false);
                }
            },
            None => None,
        };
        self.frame += 1;
        if let Some((cb, format, crops)) = self.probe.take_if(|p| p.0.status().0 >= 4)
            && cb.status() == MTLCommandBufferStatus::Completed
        {
            report(self.frame, format, &crops);
        }
        self.flight.retain(|cb| cb.status().0 < 4);
        self.exposure_ring.reclaim();
        self.sanitize_ring.reclaim();
        self.reactive_ring.reclaim();
        self.motion_clamp_ring.reclaim();
        let made = self.scaler.as_ref().map(|s| *s.0.desc());
        if made != Some(desc) {
            // Never make a scaler while the old one's work is in flight (a scaler made then
            // aborted the process, #745): MetalFX writes nothing until it has run, and the native
            // host runs FidelityFX's dispatches again meanwhile.
            if !self.flight.is_empty() || self.refused_desc == Some(desc) {
                return Ok(false);
            }
            self.scaler = None;
            self.sanitize_ring.clear();
            self.reactive_ring.clear();
            self.motion_clamp_ring.clear();
            self.prev_depth.clear();
            let made = TemporalScaler::new(&m.dev, desc).and_then(|scaler| {
                let output = output(m, desc.output, scaler.usage()[3], desc.output_format)?;
                Ok((scaler, output))
            });
            self.scaler = Some(made.inspect_err(|_| self.refused_desc = Some(desc))?);
            tracing::info!(
                ?desc,
                "metalfx: MetalFX temporal upscaling replaces FidelityFX's"
            );
        }
        let fresh = made != Some(desc);
        // One fence reused across frames; gate blit only when `Order` must be waited on first.
        let use_gate = order.is_some();
        if use_gate && self.fence.is_none() {
            self.fence = Some(m.dev.newFence().ok_or("no fence")?);
        }
        let fence = self.fence.clone();
        // FidelityFX's output seen in MetalFX's format (the host binds it as R32Uint over the same
        // memory), for the copy; made once per output texture.
        let key = Retained::as_ptr(fsr) as usize;
        if self.view.as_ref().is_none_or(|v| v.0 != key) {
            let view = match fsr.pixelFormat() {
                MTLPixelFormat::R32Uint => fsr
                    .newTextureViewWithPixelFormat(MTLPixelFormat::RGB9E5Float)
                    .ok_or("no R9G9B9E5 view of FidelityFX's output")?,
                _ => fsr.clone(),
            };
            self.view = Some((key, view));
        }
        let target = &self.view.as_ref().expect("made above").1;
        let (scaler, output) = self.scaler.as_ref().expect("made above");
        let exposure = self
            .exposure_ring
            .acquire(m, sanitize_exposure(pass.exposure), cb)?;
        let sanitized = try_sanitize_color(
            m, &desc, scaler, color, cb,
            use_gate, fence.as_deref(), order,
            &mut self.sanitize_pipeline, &mut self.sanitize_ring,
        );
        let reset = should_reset_history(pass.reset, fresh);
        let motion_clamped = try_motion_edge_clamp(
            m,
            input,
            motion,
            scaler.usage()[2],
            cb,
            order,
            fence.as_deref(),
            use_gate,
            &mut self.motion_clamp_pipeline,
            &mut self.motion_clamp_ring,
        );
        let reactive = if want_reactive {
            try_reactive_mask(
                m,
                input,
                sanitized.as_deref().unwrap_or(color),
                depth,
                pass.reset,
                cb,
                order,
                fence.as_deref(),
                use_gate,
                &mut self.reactive_pipeline,
                &mut self.reactive_ring,
                &mut self.prev_depth,
            )
        } else {
            None
        };
        if want_reactive && reactive.is_none() {
            // Scaler expects a mask; skip MetalFX this frame rather than bind a wrong/empty mask.
            return Ok(false);
        }
        if sanitized.is_none() && reactive.is_none() && motion_clamped.is_none() {
            if let (true, Some(fence)) = (use_gate, fence.as_deref()) {
                let gate = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
                if let Some(order) = order { order.wait_blit(&gate); }
                gate.updateFence(fence);
                gate.end();
            }
        }
        let color_for_scaler: &ProtocolObject<dyn MTLTexture> =
            sanitized.as_deref().unwrap_or(color);
        let motion_for_scaler: &ProtocolObject<dyn MTLTexture> =
            motion_clamped.as_deref().unwrap_or(motion);
        let frame = TemporalFrame {
            color: color_for_scaler,
            depth,
            motion: motion_for_scaler,
            output,
            exposure: Some(&exposure),
            reactive: reactive.as_deref(),
            jitter: pass.jitter,
            motion_scale: TITLE_MOTION_SCALE,
            depth_reversed: TITLE_DEPTH_REVERSED,
            reset,
            fence: fence.as_deref().filter(|_| use_gate),
        };
        let encoded = scaler.encode(cb, &frame);
        self.flight.push(cb.retain());
        let Some(blit) = cb.blitCommandEncoder().map(Encoding::new) else {
            // Without a blit, a compute encoder still orders what follows after MetalFX.
            if let (Some(order), Some(e)) = (order, cb.computeCommandEncoder()) {
                if let (true, Some(fence)) = (use_gate, fence.as_deref()) {
                    e.waitForFence(fence);
                }
                order.update_compute(&e);
                order.barrier();
                e.endEncoding();
            }
            return encoded
                .and(Err("no blit encoder for the copy".into()))
                .map(|()| false);
        };
        if let (true, Some(fence)) = (use_gate, fence.as_deref()) {
            blit.waitForFence(fence);
        }
        if let Some(order) = order {
            order.wait_blit(&blit);
        }
        let probe = encoded.is_ok()
            && probe_crops_enabled()
            && self.frame.is_multiple_of(64)
            && self.probe.is_none();
        let crops = |t: &RawTexture| probe.then(|| super::metalfx_check::crop(m, &blit, t));
        let before = [crops(color), crops(target), crops(output)];
        if encoded.is_ok() {
            let size = MTLSize {
                width: desc.output[0],
                height: desc.output[1],
                depth: 1,
            };
            let origin = MTLOrigin { x: 0, y: 0, z: 0 };
            // SAFETY: both textures are `desc.output` in size, of one format, one mip, one slice.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    output, 0, 0, origin, size, target, 0, 0, origin,
                );
            }
            if let Some(dest) = &out2_dest {
                // SAFETY: size/format match `output` (gated / viewed above); TAA 1.20.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        output, 0, 0, origin, size, dest, 0, 0, origin,
                    );
                }
            }
        }
        if let ([Some(Ok(c)), Some(Ok(f)), Some(Ok(o))], Some(Ok(a))) = (before, crops(target)) {
            self.probe = Some((cb.retain(), desc.output_format, [c, f, o, a]));
        }
        if let Some(order) = order {
            order.update_blit(&blit);
            order.barrier();
        }
        blit.end();
        if encoded.is_ok() {
            let t = crate::wire_overlay::Target {
                input: [input[0] as u32, input[1] as u32],
                output: [desc.output[0] as u32, desc.output[1] as u32],
                jitter: pass.jitter,
                reversed: TITLE_DEPTH_REVERSED,
                near: 0.0,
            };
            crate::wire_overlay::upscaled(pass.jitter);
            if let Some(plan) = crate::wire_overlay::resolve_plan(&t) {
                if let Some((cov, wdepth)) =
                    crate::wire_overlay::coverage_targets(&m.dev, plan.size)
                {
                    let rgb9e5 = crate::wire_overlay::dst_is_rgb9e5(target);
                    if let Err(e) = crate::wire_overlay::encode_resolve(
                        &m.dev, cb, &plan, &cov, &wdepth, target, depth, rgb9e5,
                    ) {
                        tracing::warn!(%e, "BAREMETAL_WIRE_OVERLAY: resolve skipped");
                    }
                }
            }
        }
        encoded.map(|()| true)
    }
}

/// Logs the colour's non-finite texels, and the mean colour and black share of FidelityFX's /
/// TAAU's output, MetalFX's and the title's after the copy (`BAREMETAL_METALFX_PROBE=1` only).
fn report(frame: u64, format: MTLPixelFormat, crops: &[RawBuffer; 4]) {
    let colour = super::metalfx_check::words::<u16>(&crops[0]);
    let non_finite = colour
        .chunks_exact(4)
        .filter(|p| p[..3].iter().any(|&h| h & 0x7c00 == 0x7c00));
    let non_finite = non_finite.count();
    let summary = |b: &RawBuffer| {
        let (mut sum, mut black, mut n) = ([0f64; 3], 0usize, 0usize);
        if format == MTLPixelFormat::RGBA16Float {
            for p in super::metalfx_check::words::<u16>(b).chunks_exact(4) {
                let c = [
                    super::metalfx_check::half(p[0]),
                    super::metalfx_check::half(p[1]),
                    super::metalfx_check::half(p[2]),
                ];
                if c.iter().all(|v| v.is_finite()) {
                    (0..3).for_each(|i| sum[i] += f64::from(c[i]));
                }
                black += usize::from(c == [0.0; 3]);
                n += 1;
            }
        } else {
            for &t in super::metalfx_check::words::<u32>(b) {
                let c = super::metalfx_check::rgb9e5(t);
                (0..3).for_each(|i| sum[i] += f64::from(c[i]));
                black += usize::from(c == [0.0; 3]);
                n += 1;
            }
        }
        let n = n.max(1) as f64;
        (sum.map(|s| (s / n) as f32), (black as f64 / n) as f32)
    };
    let [fsr, metalfx, after] = [&crops[1], &crops[2], &crops[3]].map(summary);
    tracing::info!(
        frame,
        non_finite,
        ?fsr,
        ?metalfx,
        ?after,
        "metalfx: colour's non-finite texels; mean RGB and black share of the outputs"
    );
}

/// History reset: pass-level reset (CBV / frame jump) or a freshly created/resized scaler.
pub(crate) fn should_reset_history(pass_reset: bool, scaler_fresh: bool) -> bool {
    pass_reset || scaler_fresh
}

/// MetalFX's output: private, `format`, `usage`.
fn output(
    m: &Metal,
    dims: [usize; 2],
    usage: MTLTextureUsage,
    format: MTLPixelFormat,
) -> Result<RawTexture, String> {
    output_on_dev(&m.dev, dims, usage, format)
}

fn output_on_dev(
    dev: &ProtocolObject<dyn MTLDevice>,
    [w, h]: [usize; 2],
    usage: MTLTextureUsage,
    format: MTLPixelFormat,
) -> Result<RawTexture, String> {
    // SAFETY: a plain 2D descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| "no MetalFX output texture".into())
}

type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;

const MTL4_SANITIZE_RING: usize = 8;

/// Event-mark-owned ring of 1×1 exposure textures for native Metal 4 `MTL4FXTemporalScaler`.
#[derive(Default)]
struct Mtl4ExposureRing {
    slots: Vec<(RawTexture, Option<(SharedEvent, u64)>)>,
    next: usize,
}

impl Mtl4ExposureRing {
    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy
                .as_ref()
                .is_some_and(|(ev, mark)| ev.signaledValue() >= *mark)
            {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        value: f32,
        event: &SharedEvent,
        mark: u64,
    ) -> Result<RawTexture, String> {
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                write_exposure(&self.slots[idx].0, value)?;
                self.slots[idx].1 = Some((event.clone(), mark));
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < EXPOSURE_RING {
            let tex = exposure_texture_on_dev(dev, value)?;
            self.slots.push((tex.clone(), Some((event.clone(), mark))));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx-mtl4: exposure ring exhausted (in-flight submits)".into())
    }
}

/// Event-mark-owned ring of private sanitize textures for native Metal 4 `MTL4FXTemporalScaler`.
#[derive(Default)]
struct Mtl4SanitizeRing {
    desc: Option<TemporalDesc>,
    slots: Vec<(RawTexture, Option<(SharedEvent, u64)>)>,
    next: usize,
}

impl Mtl4SanitizeRing {
    fn clear(&mut self) {
        self.desc = None;
        self.slots.clear();
        self.next = 0;
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy
                .as_ref()
                .is_some_and(|(ev, mark)| ev.signaledValue() >= *mark)
            {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        desc: &TemporalDesc,
        usage: MTLTextureUsage,
        event: &SharedEvent,
        mark: u64,
    ) -> Result<RawTexture, String> {
        if self.desc.as_ref() != Some(desc) {
            self.clear();
            self.desc = Some(*desc);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some((event.clone(), mark));
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < MTL4_SANITIZE_RING {
            let tex = alloc_sanitize_tex_on_dev(dev, desc.input, desc.color, usage)?;
            self.slots.push((tex.clone(), Some((event.clone(), mark))));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx-mtl4: sanitize ring exhausted (in-flight submits)".into())
    }
}

/// Computes the `TemporalDesc` for `pass` (shared by Metal 3 and Metal 4 paths).
fn temporal_desc_for_pass(
    pass: &UpscalePass<Rc<Texture>>,
    reactive_format: Option<MTLPixelFormat>,
) -> TemporalDesc {
    let [color, depth, motion, fsr] = [
        &pass.color.tex,
        &pass.depth.tex,
        &pass.motion.tex,
        &pass.output.tex,
    ];
    let output_format = match fsr.pixelFormat() {
        MTLPixelFormat::R32Uint | MTLPixelFormat::RGB9E5Float => MTLPixelFormat::RGB9E5Float,
        other => other,
    };
    TemporalDesc {
        input: [color.width(), color.height()],
        output: [fsr.width(), fsr.height()],
        color: color.pixelFormat(),
        depth: depth.pixelFormat(),
        motion: motion.pixelFormat(),
        output_format,
        auto_exposure: false,
        reactive_mask_format: reactive_format,
    }
}

fn reactive_format_for_pass(
    pass: &UpscalePass<Rc<Texture>>,
    pipeline: &Option<Result<ReactivePipelines, String>>,
) -> Option<MTLPixelFormat> {
    let color = &pass.color.tex;
    let depth = &pass.depth.tex;
    let input = [color.width(), color.height()];
    let inputs_ok = reactive_inputs_usable(
        input,
        input,
        color.pixelFormat(),
        [depth.width(), depth.height()],
        depth.pixelFormat(),
    );
    let pipeline_ok = matches!(pipeline, Some(Ok(_)));
    reactive_mask_plan(inputs_ok, pipeline_ok, true).format
}

/// Event-mark-owned ring of private R8Unorm reactive masks for Metal 4.
#[derive(Default)]
struct Mtl4ReactiveMaskRing {
    key: Option<[usize; 2]>,
    slots: Vec<(RawTexture, Option<(SharedEvent, u64)>)>,
    next: usize,
}

/// Event-mark-owned motion edge-clamp ring for Metal 4.
#[derive(Default)]
struct Mtl4MotionClampRing {
    key: Option<([usize; 2], MTLPixelFormat)>,
    slots: Vec<(RawTexture, Option<(SharedEvent, u64)>)>,
    next: usize,
}

impl Mtl4MotionClampRing {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy
                .as_ref()
                .is_some_and(|(ev, mark)| ev.signaledValue() >= *mark)
            {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        dims: [usize; 2],
        format: MTLPixelFormat,
        usage: MTLTextureUsage,
        event: &SharedEvent,
        mark: u64,
    ) -> Result<RawTexture, String> {
        let key = (dims, format);
        if self.key != Some(key) {
            self.clear();
            self.key = Some(key);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some((event.clone(), mark));
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < MOTION_CLAMP_RING {
            let tex = alloc_motion_clamp_tex_on_dev(dev, dims, format, usage)?;
            self.slots.push((tex.clone(), Some((event.clone(), mark))));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx-mtl4: motion clamp ring exhausted (in-flight submits)".into())
    }
}

impl Mtl4ReactiveMaskRing {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn reclaim(&mut self) {
        for (_, busy) in &mut self.slots {
            if busy
                .as_ref()
                .is_some_and(|(ev, mark)| ev.signaledValue() >= *mark)
            {
                *busy = None;
            }
        }
    }

    fn acquire(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        dims: [usize; 2],
        event: &SharedEvent,
        mark: u64,
    ) -> Result<RawTexture, String> {
        if self.key != Some(dims) {
            self.clear();
            self.key = Some(dims);
        }
        self.reclaim();
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if self.slots[idx].1.is_none() {
                self.slots[idx].1 = Some((event.clone(), mark));
                self.next = idx.wrapping_add(1);
                return Ok(self.slots[idx].0.clone());
            }
        }
        if n < REACTIVE_MASK_RING {
            let tex = alloc_reactive_mask_tex_on_dev(dev, dims)?;
            self.slots.push((tex.clone(), Some((event.clone(), mark))));
            self.next = self.slots.len();
            return Ok(tex);
        }
        Err("metalfx-mtl4: reactive mask ring exhausted (in-flight submits)".into())
    }
}

/// Device-level native Metal 4 `MTL4FXTemporalScaler` state (zero Metal 3 fallbacks for `6-mfx`).
#[derive(Default)]
pub(crate) struct Mtl4Upscale {
    scaler: Option<(Mtl4TemporalScaler, RawTexture)>,
    exposure_ring: Mtl4ExposureRing,
    sanitize_ring: Mtl4SanitizeRing,
    sanitize_pipeline: Option<Result<PipelineState, String>>,
    reactive_pipeline: Option<Result<ReactivePipelines, String>>,
    reactive_ring: Mtl4ReactiveMaskRing,
    motion_clamp_pipeline: Option<Result<PipelineState, String>>,
    motion_clamp_ring: Mtl4MotionClampRing,
    prev_depth: PrevDepthRing,
    view: Option<(usize, RawTexture)>,
    out2_view: Option<(usize, RawTexture)>,
    flight: Vec<(SharedEvent, u64)>,
    refused_desc: Option<TemporalDesc>,
    pending_fresh: bool,
}

// SAFETY: Metal textures, events, pipelines, and `Mtl4TemporalScaler` are accessed under `Mutex`.
unsafe impl Send for Mtl4Upscale {}

impl Mtl4Upscale {
    /// Validates `pass` and ensures a matching `MTL4FXTemporalScaler` + private output texture
    /// exist (O(1) steady-state check on `TITLE` before async or sync Metal 4 handoff).
    /// Returns `Err` to fail closed to Metal 3 (only if creation fails, out2 is incompatible, or
    /// an old scaler is still in flight during a resize).
    pub(crate) fn prepare(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        compiler: &crate::mtl4::Mtl4Compiler,
        pass: &UpscalePass<Rc<Texture>>,
    ) -> Result<(), String> {
        let color = &pass.color.tex;
        let depth = &pass.depth.tex;
        let input = [color.width(), color.height()];
        let inputs_ok = reactive_inputs_usable(
            input,
            input,
            color.pixelFormat(),
            [depth.width(), depth.height()],
            depth.pixelFormat(),
        );
        if reactive_should_build_pipeline(inputs_ok) && self.reactive_pipeline.is_none() {
            let res = compile_reactive_pipelines(dev);
            if let Err(ref e) = res {
                tracing::warn!(%e, "metalfx-mtl4: reactive mask compile failed; none");
            }
            self.reactive_pipeline = Some(res);
        }
        let reactive_format = reactive_format_for_pass(pass, &self.reactive_pipeline);
        let desc = temporal_desc_for_pass(pass, reactive_format);
        let out2_dims = pass
            .output2
            .as_ref()
            .map(|t| (t.tex.width(), t.tex.height(), t.tex.pixelFormat()));
        if gate_required_outputs(out2_dims, desc.output[0], desc.output[1], desc.output_format)
            != RequiredOutputGate::Ready
        {
            return Err("out2_incompatible".into());
        }
        if let Some(out2) = &pass.output2 {
            let key = Retained::as_ptr(&out2.tex) as usize;
            if self.out2_view.as_ref().is_none_or(|v| v.0 != key) {
                let dest = out2_copy_dest(out2, desc.output_format)
                    .ok_or_else(|| "no out2 copy view".to_string())?;
                self.out2_view = Some((key, dest));
            }
        }
        let made = self.scaler.as_ref().map(|s| *s.0.desc());
        if made != Some(desc) {
            self.flight
                .retain(|(ev, mark)| ev.signaledValue() < *mark);
            if !self.flight.is_empty() || self.refused_desc == Some(desc) {
                return Err("metalfx-mtl4: scaler resize in flight or refused".into());
            }
            self.scaler = None;
            self.sanitize_ring.clear();
            self.reactive_ring.clear();
            self.motion_clamp_ring.clear();
            self.prev_depth.clear();
            let created = Mtl4TemporalScaler::new(dev, compiler, desc).and_then(|scaler| {
                let out_tex = output_on_dev(dev, desc.output, scaler.usage()[3], desc.output_format)?;
                Ok((scaler, out_tex))
            });
            match created {
                Ok(pair) => {
                    self.scaler = Some(pair);
                    self.pending_fresh = true;
                    tracing::info!(
                        ?desc,
                        "metalfx-mtl4: native MTL4FXTemporalScaler active (zero Metal 3 fallbacks)"
                    );
                }
                Err(e) => {
                    self.refused_desc = Some(desc);
                    return Err(e);
                }
            }
        }
        if sanitize_enabled() && self.sanitize_pipeline.is_none() {
            let res = compile_sanitize_pipeline(dev);
            if let Err(ref e) = res {
                tracing::warn!(%e, "metalfx-mtl4: sanitize compile failed; raw color");
            }
            self.sanitize_pipeline = Some(res);
        }
        if motion_clamp_enabled() && self.motion_clamp_pipeline.is_none() {
            let res = compile_motion_clamp_pipeline(dev);
            if let Err(ref e) = res {
                tracing::warn!(%e, "metalfx-mtl4: motion edge clamp compile failed; raw");
            }
            self.motion_clamp_pipeline = Some(res);
        }
        Ok(())
    }

    /// Encodes sanitize (if enabled) + producer barrier + native `MTL4FXTemporalScaler` +
    /// consumer barrier + primary & companion `output2` blit copies inside the active Metal 4 CB.
    pub(crate) fn encode_mtl4(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        mtl4: &mut crate::mtl4::Mtl4QueueInner,
        batch: &mut crate::mtl4::OpenBatch,
        pass: &UpscalePass<Rc<Texture>>,
    ) -> Result<(), String> {
        let [color, depth, motion, fsr] = [
            &pass.color.tex,
            &pass.depth.tex,
            &pass.motion.tex,
            &pass.output.tex,
        ];
        let reactive_format = reactive_format_for_pass(pass, &self.reactive_pipeline);
        let desc = temporal_desc_for_pass(pass, reactive_format);
        self.flight
            .retain(|(ev, mark)| ev.signaledValue() < *mark);
        self.exposure_ring.reclaim();
        self.sanitize_ring.reclaim();
        self.reactive_ring.reclaim();
        self.motion_clamp_ring.reclaim();

        let (scaler, scaler_output) = self
            .scaler
            .as_ref()
            .filter(|(s, _)| *s.desc() == desc)
            .ok_or_else(|| "metalfx-mtl4: scaler not prepared for desc".to_string())?;
        let scaler_usage = scaler.usage();
        let scaler_any = scaler.as_any_object();
        let scaler_output = scaler_output.clone();
        let want_reactive = desc.reactive_mask_format.is_some();

        // Cached RGB9E5 view for FidelityFX's R32Uint output (0 allocations in steady state).
        let fsr_key = Retained::as_ptr(fsr) as usize;
        if self.view.as_ref().is_none_or(|v| v.0 != fsr_key) {
            let view = match fsr.pixelFormat() {
                MTLPixelFormat::R32Uint => fsr
                    .newTextureViewWithPixelFormat(MTLPixelFormat::RGB9E5Float)
                    .ok_or("no R9G9B9E5 view of FidelityFX's output")?,
                _ => fsr.clone(),
            };
            self.view = Some((fsr_key, view));
        }
        let target = self.view.as_ref().expect("view cached").1.clone();

        let out2_dest = match &pass.output2 {
            Some(out2) => {
                let key = Retained::as_ptr(&out2.tex) as usize;
                if self.out2_view.as_ref().is_none_or(|v| v.0 != key) {
                    let dest = out2_copy_dest(out2, desc.output_format)
                        .ok_or_else(|| "no out2 copy view".to_string())?;
                    self.out2_view = Some((key, dest));
                }
                Some(self.out2_view.as_ref().expect("out2_view cached").1.clone())
            }
            None => None,
        };

        let exposure = self.exposure_ring.acquire(
            dev,
            sanitize_exposure(pass.exposure),
            &mtl4.completion_event,
            batch.mark,
        )?;

        // Register scaler_output + exposure in sticky extra_set and retain all objects on the active
        // Metal 4 allocator slot (Metal 4 CBs & residency sets are non-retaining).
        {
            let out_ptr = NonNull::from(ProtocolObject::from_ref(&*scaler_output));
            // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
            let out_any: Retained<AnyObject> =
                unsafe { Retained::cast_unchecked(scaler_output.clone()) };
            batch.add_extra_alloc(out_ptr, out_any.clone(), None);
            mtl4.retain_for_active_slot(out_any);

            let exp_ptr = NonNull::from(ProtocolObject::from_ref(&*exposure));
            // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
            let exp_any: Retained<AnyObject> =
                unsafe { Retained::cast_unchecked(exposure.clone()) };
            batch.add_extra_alloc(exp_ptr, exp_any.clone(), None);
            mtl4.retain_for_active_slot(exp_any);

            mtl4.retain_for_active_slot(scaler_any);
            // SAFETY: `MTLTexture` view/handle is an `AnyObject`.
            mtl4.retain_for_active_slot(unsafe { Retained::cast_unchecked(target.clone()) });
            if let Some(ref d2) = out2_dest {
                // SAFETY: `MTLTexture` view/handle is an `AnyObject`.
                mtl4.retain_for_active_slot(unsafe { Retained::cast_unchecked(d2.clone()) });
            }
        }

        // Optional color sanitize pre-pass inside the open MTL4 compute encoder.
        let sanitized: Option<RawTexture> = if sanitize_enabled()
            && let Some(Ok(pso)) = self.sanitize_pipeline.as_ref()
        {
            let usage = MTLTextureUsage::ShaderWrite | scaler_usage[0];
            match self.sanitize_ring.acquire(
                dev,
                &desc,
                usage,
                &mtl4.completion_event,
                batch.mark,
            ) {
                Ok(sc) => {
                    let sc_ptr = NonNull::from(ProtocolObject::from_ref(&*sc));
                    // SAFETY: `MTLTexture` is an `AnyObject`.
                    let sc_any: Retained<AnyObject> =
                        unsafe { Retained::cast_unchecked(sc.clone()) };
                    batch.add_extra_alloc(sc_ptr, sc_any.clone(), None);
                    mtl4.retain_for_active_slot(sc_any);
                    // SAFETY: `MTLComputePipelineState` is an `AnyObject`.
                    let pso_any: Retained<AnyObject> =
                        unsafe { Retained::cast_unchecked(pso.clone()) };
                    mtl4.retain_for_active_slot(pso_any);

                    let (cenc, _) = super::ensure_compute_enc_mtl4(
                        mtl4,
                        batch,
                        crate::mtl4::STAGE_DISPATCH,
                        true,
                    )
                    .map_err(|()| "metalfx-mtl4: compute encoder failed")?;
                    let tbl = mtl4.present_fs_args_raw();
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, color, 0);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, &sc, 1);
                    crate::mtl4::Mtl4Queue::set_pipeline(cenc, pso);
                    crate::mtl4::Mtl4Queue::set_argument_table(cenc, tbl);
                    let (groups, gs) = sanitize_threadgroup_grid(desc.input[0], desc.input[1]);
                    crate::mtl4::Mtl4Queue::dispatch_direct(cenc, groups, gs);
                    batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
                    batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
                    Some(sc)
                }
                Err(e) => {
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        tracing::warn!(%e, "metalfx-mtl4: sanitize texture acquire failed");
                    });
                    None
                }
            }
        } else {
            None
        };

        let fresh = std::mem::replace(&mut self.pending_fresh, false);
        let reset = should_reset_history(pass.reset, fresh);
        let color_for_scaler: &ProtocolObject<dyn MTLTexture> =
            sanitized.as_deref().unwrap_or(color);
        let motion_clamped: Option<RawTexture> = if motion_clamp_enabled()
            && motion_format_ok(motion.pixelFormat())
            && [motion.width(), motion.height()] == desc.input
            && let Some(Ok(pso)) = self.motion_clamp_pipeline.as_ref()
        {
            let usage = MTLTextureUsage::ShaderWrite | scaler_usage[2];
            match self.motion_clamp_ring.acquire(
                dev,
                desc.input,
                motion.pixelFormat(),
                usage,
                &mtl4.completion_event,
                batch.mark,
            ) {
                Ok(dst) => {
                    let dst_ptr = NonNull::from(ProtocolObject::from_ref(&*dst));
                    // SAFETY: `MTLTexture` is an `AnyObject`.
                    let dst_any: Retained<AnyObject> =
                        unsafe { Retained::cast_unchecked(dst.clone()) };
                    batch.add_extra_alloc(dst_ptr, dst_any.clone(), None);
                    mtl4.retain_for_active_slot(dst_any);
                    // SAFETY: `MTLComputePipelineState` is an `AnyObject`.
                    let pso_any: Retained<AnyObject> =
                        unsafe { Retained::cast_unchecked(pso.clone()) };
                    mtl4.retain_for_active_slot(pso_any);

                    let (cenc, _) = super::ensure_compute_enc_mtl4(
                        mtl4,
                        batch,
                        crate::mtl4::STAGE_DISPATCH,
                        true,
                    )
                    .map_err(|()| "metalfx-mtl4: motion clamp compute encoder failed")?;
                    let tbl = mtl4.present_fs_args_raw();
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, motion, 0);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, &dst, 1);
                    crate::mtl4::Mtl4Queue::set_pipeline(cenc, pso);
                    crate::mtl4::Mtl4Queue::set_argument_table(cenc, tbl);
                    let (groups, gs) = sanitize_threadgroup_grid(desc.input[0], desc.input[1]);
                    crate::mtl4::Mtl4Queue::dispatch_direct(cenc, groups, gs);
                    batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
                    batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
                    note_motion_edge_clamped();
                    Some(dst)
                }
                Err(e) => {
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        tracing::warn!(%e, "metalfx-mtl4: motion clamp acquire failed");
                    });
                    None
                }
            }
        } else {
            None
        };
        let motion_for_scaler: &ProtocolObject<dyn MTLTexture> =
            motion_clamped.as_deref().unwrap_or(motion);
        let reactive: Option<RawTexture> = if want_reactive {
            let Some(Ok((detail, cut))) = self.reactive_pipeline.as_ref() else {
                return Err("metalfx-mtl4: reactive pipeline missing".into());
            };
            self.prev_depth
                .ensure_on_dev(dev, desc.input, depth.pixelFormat())?;
            let mask = self.reactive_ring.acquire(
                dev,
                desc.input,
                &mtl4.completion_event,
                batch.mark,
            )?;
            {
                let mask_ptr = NonNull::from(ProtocolObject::from_ref(&*mask));
                // SAFETY: `MTLTexture` is an `AnyObject`.
                let mask_any: Retained<AnyObject> =
                    unsafe { Retained::cast_unchecked(mask.clone()) };
                batch.add_extra_alloc(mask_ptr, mask_any.clone(), None);
                mtl4.retain_for_active_slot(mask_any);
                let pso = if pass.reset { cut } else { detail };
                // SAFETY: `MTLComputePipelineState` is an `AnyObject`.
                let pso_any: Retained<AnyObject> =
                    unsafe { Retained::cast_unchecked(pso.clone()) };
                mtl4.retain_for_active_slot(pso_any);

                let (cenc, _) = super::ensure_compute_enc_mtl4(
                    mtl4,
                    batch,
                    crate::mtl4::STAGE_DISPATCH,
                    true,
                )
                .map_err(|()| "metalfx-mtl4: reactive compute encoder failed")?;
                let tbl = mtl4.present_fs_args_raw();
                if pass.reset {
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, &mask, 0);
                } else {
                    let prev = self.prev_depth.previous().unwrap_or(depth);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, color_for_scaler, 0);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, depth, 1);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, prev, 2);
                    crate::mtl4::Mtl4Queue::arg_set_texture(tbl, &mask, 3);
                }
                crate::mtl4::Mtl4Queue::set_pipeline(cenc, pso);
                crate::mtl4::Mtl4Queue::set_argument_table(cenc, tbl);
                let (groups, gs) = sanitize_threadgroup_grid(desc.input[0], desc.input[1]);
                crate::mtl4::Mtl4Queue::dispatch_direct(cenc, groups, gs);
                batch.enc_last_stage = crate::mtl4::STAGE_DISPATCH;
                batch.enc_all_stages |= crate::mtl4::STAGE_DISPATCH;
            }
            let dest = self.prev_depth.store_dest();
            {
                let dest_ptr = NonNull::from(ProtocolObject::from_ref(&*dest));
                // SAFETY: `MTLTexture` is an `AnyObject`.
                let dest_any: Retained<AnyObject> =
                    unsafe { Retained::cast_unchecked(dest.clone()) };
                batch.add_extra_alloc(dest_ptr, dest_any.clone(), None);
                mtl4.retain_for_active_slot(dest_any);
                let (copy_enc, _) =
                    super::ensure_compute_enc_mtl4(mtl4, batch, crate::mtl4::STAGE_BLIT, true)
                        .map_err(|()| "metalfx-mtl4: previous-depth blit failed")?;
                // SAFETY: `copy_enc` is a live `MTL4ComputeCommandEncoder`.
                let e = unsafe {
                    &*(copy_enc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>)
                };
                let copy_size = MTLSize {
                    width: desc.input[0],
                    height: desc.input[1],
                    depth: 1,
                };
                let origin = MTLOrigin { x: 0, y: 0, z: 0 };
                // SAFETY: same size/format depth textures; one mip, one slice.
                unsafe {
                    e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        depth, 0, 0, origin, copy_size, &dest, 0, 0, origin,
                    );
                }
                batch.enc_last_stage = crate::mtl4::STAGE_BLIT;
                batch.enc_all_stages |= crate::mtl4::STAGE_BLIT;
            }
            self.prev_depth.finish_store();
            Some(mask)
        } else {
            None
        };
        if want_reactive && reactive.is_none() {
            return Err("metalfx-mtl4: reactive mask required but missing".into());
        }

        // Ensure all prior compute/render/blit/sanitize writes to color/depth/motion finish and
        // flush caches BEFORE `MTL4FXTemporalScaler` runs its internal Metal 4 encoders.
        let cenc = if let Some(existing) = batch.open_compute_enc.take() {
            existing
        } else {
            let (opened, _) =
                super::ensure_compute_enc_mtl4(mtl4, batch, crate::mtl4::STAGE_DISPATCH, true)
                    .map_err(|()| "metalfx-mtl4: pre-barrier compute encoder failed")?;
            batch.open_compute_enc = None;
            opened
        };
        crate::mtl4::Mtl4Queue::barrier_producer_aliasing(
            cenc,
            crate::mtl4::STAGE_ALL_UNIFIED_RENDER,
            crate::mtl4::STAGE_ALL_WITH_ML,
        );
        mtl4.close_encoder(cenc);
        batch.enc_last_stage = 0;
        batch.enc_all_stages = 0;
        batch.pending_queue_stages = 0;
        batch.pending_queue_render_only = false;
        batch.unbarriered_render_roots.clear();

        let cb_raw = mtl4
            .active_cb_raw()
            .ok_or_else(|| "metalfx-mtl4: no active MTL4 command buffer".to_string())?;
        let frame = TemporalFrame {
            color: color_for_scaler,
            depth,
            motion: motion_for_scaler,
            output: &scaler_output,
            exposure: Some(&exposure),
            reactive: reactive.as_deref(),
            jitter: pass.jitter,
            motion_scale: TITLE_MOTION_SCALE,
            depth_reversed: TITLE_DEPTH_REVERSED,
            reset,
            fence: None,
        };
        let (scaler, _) = self.scaler.as_ref().expect("scaler verified above");
        scaler.encode_on_mtl4_cb(cb_raw, &frame)?;
        self.flight
            .push((mtl4.completion_event.clone(), batch.mark));

        // Require the next encoder (the copy blit below AND any later pass) to wait on every stage
        // `MTL4FXTemporalScaler` may have executed on (Dispatch | Blit | Render | MachineLearning).
        batch.pending_queue_stages = crate::mtl4::STAGE_ALL_WITH_ML;
        batch.pending_queue_render_only = false;
        batch.pending_aliasing = true;
        batch.unbarriered_render_roots.clear();

        // Copy `scaler_output` -> `target` (and companion `output2` when present) inside the SAME CB.
        let (copy_enc, _) =
            super::ensure_compute_enc_mtl4(mtl4, batch, crate::mtl4::STAGE_BLIT, true)
                .map_err(|()| "metalfx-mtl4: post-upscale blit encoder failed")?;
        // SAFETY: `copy_enc` is a live `MTL4ComputeCommandEncoder`.
        let e = unsafe {
            &*(copy_enc as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>)
        };
        let copy_size = MTLSize {
            width: desc.output[0],
            height: desc.output[1],
            depth: 1,
        };
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        // SAFETY: both textures are `desc.output` in size, matching pixel format (via view if R32Uint).
        unsafe {
            e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &scaler_output, 0, 0, origin, copy_size, &target, 0, 0, origin,
            );
        }
        if let Some(ref dest) = out2_dest {
            // SAFETY: size/format gated & viewed above; companion TAAU UAV 1.20.
            unsafe {
                e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &scaler_output, 0, 0, origin, copy_size, dest, 0, 0, origin,
                );
            }
        }
        batch.enc_last_stage = crate::mtl4::STAGE_BLIT;
        batch.enc_all_stages |= crate::mtl4::STAGE_BLIT;
        batch.cb_last_stages |= crate::mtl4::STAGE_ALL_WITH_ML;
        batch.cb_ended_render_only = false;
        batch.pending_aliasing = true;
        RUNNING.store(true, Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod motion_edge_clamp_tests {
    use super::*;
    use crate::metalfx_temporal::{
        motion_edge_clamp_plan, motion_edge_clamp_texel, sky_like_history_kept,
    };

    #[test]
    fn motion_clamp_env_defaults_on_and_plan_fails_closed() {
        assert!(motion_clamp_enabled_from_env(None));
        assert!(motion_clamp_enabled_from_env(Some("1")));
        assert!(!motion_clamp_enabled_from_env(Some("0")));
        assert!(!motion_edge_clamp_plan(false, true, true));
        assert!(motion_edge_clamp_plan(true, true, true));
    }

    #[test]
    fn sky_sentinel_motion_clamps_to_zero_and_keeps_history() {
        let size = [1280, 720];
        let clamped = motion_edge_clamp_texel([-10000.0, -10000.0], size);
        assert_eq!(clamped, [0.0, 0.0]);
        assert!(sky_like_history_kept(false, false, clamped));
        assert!(!sky_like_history_kept(false, false, [-10000.0, -10000.0]));
        assert_eq!(should_reset_history(false, false), false);
    }
}

#[cfg(test)]
mod reactive_mask_tests {
    use super::*;
    use crate::metalfx_temporal::{
        reactive_bind_count, reactive_luma_thin, reactive_mask_texel, thin_edge_history_kept,
        title_jitter_r2, REACTIVE_LUMA_EDGE_FLOOR, REACTIVE_LUMA_EDGE_GAIN,
        REACTIVE_LUMA_SOFT_SCALE,
    };

    #[test]
    fn all_inputs_set_desc_format_and_bind_once() {
        let plan = reactive_mask_plan(true, true, true);
        assert_eq!(plan.format, Some(REACTIVE_MASK_FORMAT));
        assert!(plan.bind);
        let desc = TemporalDesc {
            input: [1280, 720],
            output: [1920, 1080],
            color: MTLPixelFormat::RGBA16Float,
            depth: MTLPixelFormat::R32Float,
            motion: MTLPixelFormat::RG16Float,
            output_format: MTLPixelFormat::RGB9E5Float,
            auto_exposure: false,
            reactive_mask_format: plan.format,
        };
        assert_eq!(reactive_bind_count(&desc), 1);
    }

    #[test]
    fn missing_or_bad_input_fails_closed_without_pipeline() {
        assert!(!reactive_should_build_pipeline(false));
        assert_eq!(
            reactive_mask_plan(false, true, true),
            ReactiveMaskPlan {
                format: None,
                bind: false
            }
        );
        assert_eq!(
            reactive_mask_plan(true, false, true),
            ReactiveMaskPlan {
                format: None,
                bind: false
            }
        );
        assert_eq!(
            reactive_mask_plan(true, true, false),
            ReactiveMaskPlan {
                format: None,
                bind: false
            }
        );
        assert!(!reactive_inputs_usable(
            [1280, 720],
            [1280, 720],
            MTLPixelFormat::RGBA16Float,
            [640, 360],
            MTLPixelFormat::R32Float,
        ));
        assert!(!reactive_inputs_usable(
            [1280, 720],
            [1280, 720],
            MTLPixelFormat::RGBA16Float,
            [1280, 720],
            MTLPixelFormat::RG8Unorm,
        ));
        assert!(reactive_inputs_usable(
            [1280, 720],
            [1280, 720],
            MTLPixelFormat::RGBA16Float,
            [1280, 720],
            MTLPixelFormat::R32Float,
        ));
    }

    #[test]
    fn fail_closed_reactive_none_matches_todays_desc() {
        // Any gate false → no mask format (byte-for-byte today's TemporalDesc path).
        let closed = reactive_mask_plan(false, true, true);
        assert!(closed.format.is_none() && !closed.bind);
        let desc = TemporalDesc {
            input: [1280, 720],
            output: [1920, 1080],
            color: MTLPixelFormat::RGBA16Float,
            depth: MTLPixelFormat::Depth32Float_Stencil8,
            motion: MTLPixelFormat::RG16Float,
            output_format: MTLPixelFormat::RGB9E5Float,
            auto_exposure: false,
            reactive_mask_format: closed.format,
        };
        assert_eq!(reactive_bind_count(&desc), 0);
        assert_eq!(TITLE_MOTION_SCALE, [1.0, 1.0]);
    }

    #[test]
    fn thin_edge_pixel_rejects_stale_history_and_jitter_set_is_fixed() {
        let cable = reactive_mask_texel(0.05, 0.80, true, 0.95, 0.95, false);
        assert_eq!(cable, 1.0);
        assert!(!thin_edge_history_kept(cable, false));
        // Reverting the hard cut to *0.05 alone would keep cable history.
        let reverted = ((0.75 - REACTIVE_LUMA_EDGE_FLOOR) * REACTIVE_LUMA_EDGE_GAIN)
            .clamp(0.0, 1.0)
            * REACTIVE_LUMA_SOFT_SCALE;
        assert!(thin_edge_history_kept(reverted, false));
        assert!(reactive_luma_thin(0.15) == 0.0);
        let seq: Vec<_> = (0..8).map(title_jitter_r2).collect();
        assert_eq!(seq, (0..8).map(title_jitter_r2).collect::<Vec<_>>());
    }

    #[test]
    fn prev_depth_ring_stays_at_two_slots() {
        let mut state = PrevDepthRingState::default();
        for _ in 0..64 {
            note_prev_depth_frame(&mut state, [1280, 720], 1);
            assert_eq!(state.slot_count, PREV_DEPTH_SLOTS);
        }
        note_prev_depth_frame(&mut state, [960, 540], 1);
        assert_eq!(state.slot_count, PREV_DEPTH_SLOTS);
        assert_eq!(state.frames, 1);
        let ring = PrevDepthRing::default();
        assert_eq!(ring.slot_count(), 0);
    }
}

#[cfg(test)]
#[path = "metalfx_upscale_tests.rs"]
mod tests;
