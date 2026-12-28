//! MetalFX temporal upscaling (E1.2, #745): Apple's `MTLFXTemporalScaler` made once for one
//! render size, output size and set of pixel formats, then encoded every frame with that
//! frame's colour, depth, motion and output textures, its jitter, motion-vector scale and reset
//! flag, an exposure (a 1x1 texture, or MetalFX's own auto exposure), and optionally a reactive
//! mask (`MTLFXTemporalScalerDescriptor` / `setReactiveMaskTexture:`).
//!
//! The replace upscale path (`gfx/metalfx_upscale`) produces an R8Unorm reactive mask at render
//! size when colour/depth inputs allow; `reactive_mask_format: None` / `reactive: None` keeps
//! today's byte-for-byte path (check mode and fail-closed frames stay there).
//!
//! Sky / cloud aliasing with the reactive mask on is a **motion** problem, not jitter: the title
//! clears unwritten motion to `-10000`, flat sky stays non-reactive, and those sentinels pull
//! history outside the render rect. [`motion_edge_clamp_texel`] zeroes them (same rule as the
//! frame-interpolator sanitize); the upscale path applies it fail-closed. Jitter is already the
//! title CBV as MetalFX wants it (render pixels, minus the sample offset).
//!
//! Thin geometry (overhead cables fragmenting against the sky) is a **reactive** problem: motion
//! scale is already `[1,1]` and sentinel motion is clamped, but a sub-pixel cable's hard luma
//! edge against the sky used to get only a 0.05 nudge — MetalFX kept history and broke the line
//! into disconnected pieces across jitter samples. [`reactive_luma_thin`] fully rejects hard
//! contrast; a reactive-mask dump along a cable row (or a near-zero `reactive` bind) would show
//! the miss. Soft edges keep the tiny nudge; fail-closed frames stay `reactive: None`.
//!
//! The checks here are the rules MetalFX states for its textures: each one must have the format
//! and size the scaler was made for and at least the usage the scaler asks for, and the output
//! must be private storage. A frame that breaks one is refused with the reason before anything
//! is encoded. MetalFX does not need the same texture objects every frame, only ones that match.
//!
//! Sharpness / camera: `objc2-metal-fx` 0.3.2's `MTLFXTemporalScaler` / `MTLFXTemporalScalerBase`
//! expose no `setSharpness:` or camera setters (those live on the frame interpolator). Omitted.

/// Pixel format of the reactive mask the upscale producer writes (render size, R8Unorm).
pub const REACTIVE_MASK_FORMAT: MTLPixelFormat = MTLPixelFormat::R8Unorm;

/// Luma-edge floor matching `REACTIVE_MSL` (centre vs cross-neighbour mean).
pub const REACTIVE_LUMA_EDGE_FLOOR: f32 = 0.2;
/// Gain applied above the floor before saturate (same as the MSL `* 2.0f`).
pub const REACTIVE_LUMA_EDGE_GAIN: f32 = 2.0;
/// Soft-edge scale kept for mild contrast; hard thin edges (`>` half after gain) go to 1.0.
pub const REACTIVE_LUMA_SOFT_SCALE: f32 = 0.05;
/// Above this post-gain value a thin edge fully rejects history (cables against sky).
pub const REACTIVE_LUMA_HARD_CUT: f32 = 0.5;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice, MTLFence, MTLPixelFormat, MTLResource,
    MTLStorageMode, MTLTexture, MTLTextureUsage,
};
use objc2_metal_fx::{MTLFXTemporalScaler, MTLFXTemporalScalerBase, MTLFXTemporalScalerDescriptor};

/// What a scaler is made for. MetalFX fixes all of it at creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalDesc {
    /// The render size: colour, depth and motion are this size (width, height).
    pub input: [usize; 2],
    /// The upscaled size (width, height).
    pub output: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
    pub output_format: MTLPixelFormat,
    /// MetalFX measures the exposure itself and ignores [`TemporalFrame::exposure`].
    pub auto_exposure: bool,
    /// When `Some`, MetalFX applies a reactive mask of this format; `None` is today's path.
    pub reactive_mask_format: Option<MTLPixelFormat>,
}

/// One frame's inputs to [`TemporalScaler::encode`].
pub struct TemporalFrame<'a> {
    pub color: &'a ProtocolObject<dyn MTLTexture>,
    pub depth: &'a ProtocolObject<dyn MTLTexture>,
    pub motion: &'a ProtocolObject<dyn MTLTexture>,
    /// Written by MetalFX; it must be private storage.
    pub output: &'a ProtocolObject<dyn MTLTexture>,
    /// A 1x1 R16Float texture whose red channel is the exposure MetalFX multiplies the colour by.
    /// Needed unless the scaler was made with auto exposure, which ignores it.
    pub exposure: Option<&'a ProtocolObject<dyn MTLTexture>>,
    /// Reactive mask; required when the scaler was made with [`TemporalDesc::reactive_mask_format`].
    pub reactive: Option<&'a ProtocolObject<dyn MTLTexture>>,
    /// MetalFX's jitter, in render pixels: minus the sample offset from the pixel centre, y down
    /// (`the_jitter_is_minus_the_sample_offset`). Title FidelityFX / TAAU CBVs already store that
    /// sign: callers pass them through (no second negation).
    pub jitter: [f32; 2],
    /// Multiplies the motion texture's values into render pixels; per Apple's header they point
    /// from this frame's position to last frame's. Not measured yet (#745).
    pub motion_scale: [f32; 2],
    /// Depth 0 is the far plane.
    pub depth_reversed: bool,
    /// Drop the history: the first frame, a camera cut.
    pub reset: bool,
    /// A fence for resources Metal does not track (through argument buffers or residency sets).
    /// The temporal scaler's header says only that it synchronizes them; that MetalFX waits for
    /// it before its work and updates it after is inferred from the other MetalFX scalers'
    /// headers, to be confirmed (#745).
    pub fence: Option<&'a ProtocolObject<dyn MTLFence>>,
}

/// How many times `apply_frame_and_encode` calls `setReactiveMaskTexture:` before encode.
/// Zero when the scaler was made without a mask format (byte-for-byte today's path).
#[cfg(test)]
pub(crate) fn reactive_bind_count(desc: &TemporalDesc) -> usize {
    usize::from(desc.reactive_mask_format.is_some())
}

/// Descriptor reactive-mask flags `build_descriptor` applies: `(enabled, format)`.
/// `(false, None)` means no reactive setters are called (today's defaults).
#[cfg(test)]
pub(crate) fn reactive_descriptor_plan(
    desc: &TemporalDesc,
) -> (bool, Option<MTLPixelFormat>) {
    match desc.reactive_mask_format {
        Some(format) => (true, Some(format)),
        None => (false, None),
    }
}

/// Maximum absolute motion (render pixels) treated as a written vector; beyond this (and the
/// title's `-10000` clear) is an unwritten / out-of-frame sample that must not drive history.
pub const MOTION_EDGE_MAX_ABS: f32 = 4096.0;

/// Whether the replace path should run the motion edge-clamp pre-pass.
/// Fail closed: any false gate keeps today's raw motion texture.
pub fn motion_edge_clamp_plan(configured: bool, pipeline_ok: bool, tex_ready: bool) -> bool {
    configured && pipeline_ok && tex_ready
}

/// Resolves MetalFX `inputContentWidth/Height`. An override outside `(0, input]` is ignored so
/// the scaler keeps today's full-input content rect.
pub fn input_content_size(input: [usize; 2], content: Option<[usize; 2]>) -> [usize; 2] {
    match content {
        Some([w, h]) if (1..=input[0]).contains(&w) && (1..=input[1]).contains(&h) => [w, h],
        _ => input,
    }
}

/// CPU mirror of the motion edge clamp: zero non-finite, sentinel (`-10000`), and out-of-frame
/// (`|mv| >= size`) vectors so history cannot sample outside the render rect.
pub fn motion_edge_clamp_texel(mv: [f32; 2], [w, h]: [usize; 2]) -> [f32; 2] {
    let bx = mv[0].to_bits() & 0x7fff_ffff;
    let by = mv[1].to_bits() & 0x7fff_ffff;
    let finite = bx < 0x7f80_0000 && by < 0x7f80_0000;
    let lim_x = (w as f32).min(MOTION_EDGE_MAX_ABS);
    let lim_y = (h as f32).min(MOTION_EDGE_MAX_ABS);
    if finite && mv[0].abs() < lim_x && mv[1].abs() < lim_y {
        mv
    } else {
        [0.0, 0.0]
    }
}

/// Sky-like low-motion history: after edge clamp, unwritten sky motion is zero and a steady
/// frame keeps history (`pass_reset` / `scaler_fresh` both false).
pub fn sky_like_history_kept(pass_reset: bool, scaler_fresh: bool, clamped_motion: [f32; 2]) -> bool {
    clamped_motion == [0.0, 0.0] && !pass_reset && !scaler_fresh
}

/// Title R2 jitter offsets in [-0.5, 0.5): fixed constants, independent of history resets.
pub fn title_jitter_r2(n: u32) -> [f32; 2] {
    const A1: f32 = 0.754_877_7;
    const A2: f32 = 0.569_840_3;
    [
        (n as f32 * A1).fract() - 0.5,
        (n as f32 * A2).fract() - 0.5,
    ]
}

/// Relative depth jump used by `REACTIVE_MSL` for temporal (and spatial) disocclusion.
pub fn reactive_depth_disoccluded(d0: f32, d1: f32) -> bool {
    let dd = (d0 - d1).abs();
    let refd = d0.abs().max(d1.abs()).max(1e-3);
    dd > 0.01 * refd + 1e-4
}

/// CPU mirror of the thin-feature luma branch in `REACTIVE_MSL`.
/// Soft edges stay at [`REACTIVE_LUMA_SOFT_SCALE`]; hard contrast (cables vs sky) returns 1.0.
pub fn reactive_luma_thin(edge: f32) -> f32 {
    if edge <= REACTIVE_LUMA_EDGE_FLOOR {
        return 0.0;
    }
    let hard = ((edge - REACTIVE_LUMA_EDGE_FLOOR) * REACTIVE_LUMA_EDGE_GAIN).clamp(0.0, 1.0);
    if hard > REACTIVE_LUMA_HARD_CUT {
        1.0
    } else {
        hard * REACTIVE_LUMA_SOFT_SCALE
    }
}

/// Combines temporal depth disocclusion + thin luma into one reactive texel (camera cut → 1).
pub fn reactive_mask_texel(
    centre_luma: f32,
    neighbour_mean_luma: f32,
    has_neighbours: bool,
    depth: f32,
    prev_depth: f32,
    camera_cut: bool,
) -> f32 {
    if camera_cut {
        return 1.0;
    }
    let mut reactive: f32 = if reactive_depth_disoccluded(depth, prev_depth) {
        1.0
    } else {
        0.0
    };
    if has_neighbours {
        let edge = (centre_luma - neighbour_mean_luma).abs();
        reactive = reactive.max(reactive_luma_thin(edge));
    }
    reactive
}

/// Thin/edge pixels with a strong rejection signal must not keep stale history.
pub fn thin_edge_history_kept(reactive: f32, pass_reset: bool) -> bool {
    !pass_reset && reactive < REACTIVE_LUMA_HARD_CUT
}

/// A MetalFX temporal scaler and what it was made for.
pub struct TemporalScaler {
    scaler: Retained<ProtocolObject<dyn MTLFXTemporalScaler>>,
    desc: TemporalDesc,
}

/// Builds a validated `MTLFXTemporalScalerDescriptor` for `desc` on `dev`.
fn build_descriptor(
    dev: &ProtocolObject<dyn MTLDevice>,
    desc: &TemporalDesc,
) -> Result<Retained<MTLFXTemporalScalerDescriptor>, String> {
    // SAFETY: class methods taking the device (the scale range: macOS 14.4 and later).
    let (supported, scales) = unsafe {
        (
            MTLFXTemporalScalerDescriptor::supportsDevice(dev),
            [
                MTLFXTemporalScalerDescriptor::supportedInputContentMinScaleForDevice(dev),
                MTLFXTemporalScalerDescriptor::supportedInputContentMaxScaleForDevice(dev),
            ],
        )
    };
    if !supported {
        return Err(format!(
            "MetalFX temporal scaling does not support {}",
            dev.name()
        ));
    }
    // MetalFX makes textures of these sizes and aborts the process (no nil) on a size
    // Metal refuses, so they are checked first.
    sizes(desc, scales)?;
    // SAFETY: the descriptor's own setters, on a fresh descriptor, with sizes Metal can make
    // textures of; MetalFX returns nil for formats it rejects.
    let d = unsafe {
        let d = MTLFXTemporalScalerDescriptor::new();
        d.setColorTextureFormat(desc.color);
        d.setDepthTextureFormat(desc.depth);
        d.setMotionTextureFormat(desc.motion);
        d.setOutputTextureFormat(desc.output_format);
        d.setInputWidth(desc.input[0]);
        d.setInputHeight(desc.input[1]);
        d.setOutputWidth(desc.output[0]);
        d.setOutputHeight(desc.output[1]);
        d.setAutoExposureEnabled(desc.auto_exposure);
        // Only touch reactive setters when a mask format is given; otherwise leave MetalFX's
        // defaults so a `None` scaler matches today's descriptor byte-for-byte.
        if let Some(format) = desc.reactive_mask_format {
            d.setReactiveMaskTextureEnabled(true);
            d.setReactiveMaskTextureFormat(format);
        }
        // Compile the upscaler now rather than in the background. A world run aborted
        // making a scaler on a title thread (MPSGraph: "device may not be nil") while
        // MetalFX's background prewarm for an earlier scaler ran on a GCD thread: a race
        // between the two is the lead (#745). Apple's header says the output is the same
        // either way; the cost is a one-off wait here.
        d.setRequiresSynchronousInitialization(true);
        d
    };
    Ok(d)
}

/// Validates every texture of `frame` against `desc` and `usage`.
/// `reactive_usage` is MetalFX's `reactiveTextureUsage` when a mask format is set.
fn check_frame(
    d: &TemporalDesc,
    usage: [MTLTextureUsage; 4],
    reactive_usage: MTLTextureUsage,
    frame: &TemporalFrame<'_>,
) -> Result<(), String> {
    let [color, depth, motion, output] = usage;
    fits("colour", d.color, d.input, color, frame.color)?;
    fits("depth", d.depth, d.input, depth, frame.depth)?;
    fits("motion", d.motion, d.input, motion, frame.motion)?;
    fits("output", d.output_format, d.output, output, frame.output)?;
    if frame.output.storageMode() != MTLStorageMode::Private {
        return Err(format!(
            "the output is {:?} storage; MetalFX writes private only",
            frame.output.storageMode()
        ));
    }
    if !d.auto_exposure {
        let exposure = frame
            .exposure
            .ok_or("no exposure texture and no auto exposure")?;
        fits(
            "exposure",
            MTLPixelFormat::R16Float,
            [1, 1],
            MTLTextureUsage::ShaderRead,
            exposure,
        )?;
    }
    if let Some(format) = d.reactive_mask_format {
        let reactive = frame
            .reactive
            .ok_or("no reactive mask texture and reactive mask enabled")?;
        fits("reactive", format, d.input, reactive_usage, reactive)?;
    }
    Ok(())
}

/// Configures `s` for `frame`, runs `encode_cb`, then releases texture/fence properties.
///
/// # Safety
/// `frame` must already have passed [`check_frame`] and `encode_cb` must encode onto a valid
/// open command buffer with no active encoder.
unsafe fn apply_frame_and_encode(
    s: &ProtocolObject<dyn MTLFXTemporalScalerBase>,
    desc: &TemporalDesc,
    frame: &TemporalFrame<'_>,
    encode_cb: impl FnOnce(),
) {
    // SAFETY: caller validated `frame` and command buffer state.
    unsafe {
        s.setColorTexture(Some(frame.color));
        s.setDepthTexture(Some(frame.depth));
        s.setMotionTexture(Some(frame.motion));
        s.setOutputTexture(Some(frame.output));
        s.setExposureTexture(if desc.auto_exposure {
            None
        } else {
            frame.exposure
        });
        // Bind next to exposure; skip entirely when the scaler has no mask format.
        if desc.reactive_mask_format.is_some() {
            s.setReactiveMaskTexture(frame.reactive);
        }
        // No per-frame content override on TemporalFrame yet: fail closed to full input (today).
        let [cw, ch] = input_content_size(desc.input, None);
        s.setInputContentWidth(cw);
        s.setInputContentHeight(ch);
        s.setJitterOffsetX(frame.jitter[0]);
        s.setJitterOffsetY(frame.jitter[1]);
        s.setMotionVectorScaleX(frame.motion_scale[0]);
        s.setMotionVectorScaleY(frame.motion_scale[1]);
        s.setDepthReversed(frame.depth_reversed);
        s.setReset(frame.reset);
        s.setFence(frame.fence);
        encode_cb();
        // The texture properties retain what they are set to: let the title's textures go
        // (the command buffer / Metal 4 slot retains what the encoded work uses).
        s.setColorTexture(None);
        s.setDepthTexture(None);
        s.setMotionTexture(None);
        s.setOutputTexture(None);
        s.setExposureTexture(None);
        if desc.reactive_mask_format.is_some() {
            s.setReactiveMaskTexture(None);
        }
        s.setFence(None);
    }
}

impl TemporalScaler {
    /// Makes a scaler for `desc` on `dev`. Fails with the reason when the GPU has no MetalFX
    /// temporal scaling, a size is 0 or over 16384, the output-to-input scale is outside what the
    /// GPU supports, or MetalFX would not make one for these formats.
    pub fn new(dev: &ProtocolObject<dyn MTLDevice>, desc: TemporalDesc) -> Result<Self, String> {
        let d = build_descriptor(dev, &desc)?;
        // SAFETY: validated descriptor on live device; MetalFX returns nil for rejected formats.
        let scaler = unsafe { d.newTemporalScalerWithDevice(dev) }
            .ok_or_else(|| format!("MetalFX made no temporal scaler for {desc:?}"))?;
        Ok(Self { scaler, desc })
    }

    pub fn desc(&self) -> &TemporalDesc {
        &self.desc
    }

    /// The least usage MetalFX needs of the colour, depth, motion and output textures.
    pub fn usage(&self) -> [MTLTextureUsage; 4] {
        let s = &self.scaler;
        // SAFETY: plain properties of a live scaler.
        unsafe {
            [
                s.colorTextureUsage(),
                s.depthTextureUsage(),
                s.motionTextureUsage(),
                s.outputTextureUsage(),
            ]
        }
    }

    /// Encodes one frame's upscale into `cb`, or says why `frame` or `cb` does not fit (then
    /// nothing is encoded). A committed `cb` is refused. The caller must have ended every
    /// encoder on `cb` first: Metal cannot be asked, and MetalFX aborts the process on one open.
    pub fn encode(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &TemporalFrame<'_>,
    ) -> Result<(), String> {
        let status = cb.status();
        if status != MTLCommandBufferStatus::NotEnqueued
            && status != MTLCommandBufferStatus::Enqueued
        {
            return Err(format!(
                "the command buffer is already committed ({status:?})"
            ));
        }
        let s = &self.scaler;
        // SAFETY: plain property of a live scaler (used only when a mask format is set).
        let reactive_usage = unsafe { s.reactiveTextureUsage() };
        check_frame(&self.desc, self.usage(), reactive_usage, frame)?;
        // SAFETY: `cb` is not committed (checked above), has no open encoder (caller precondition),
        // and `frame` passed `check_frame`.
        unsafe {
            apply_frame_and_encode(ProtocolObject::from_ref(&**s), &self.desc, frame, || {
                s.encodeToCommandBuffer(cb);
            });
        }
        Ok(())
    }
}

/// Native Metal 4 (`MTL4FXTemporalScaler`) temporal upscaler encoding directly into
/// `id<MTL4CommandBuffer>` with zero Metal 3 fallbacks.
pub struct Mtl4TemporalScaler {
    scaler: Retained<ProtocolObject<dyn MTLFXTemporalScalerBase>>,
    desc: TemporalDesc,
}

// SAFETY: `Mtl4TemporalScaler` is externally synchronized under `Mutex` before configuring/encoding.
unsafe impl Send for Mtl4TemporalScaler {}

impl Mtl4TemporalScaler {
    /// Creates an `MTL4FXTemporalScaler` for `desc` using `compiler` (`MTL4Compiler`).
    pub fn new(
        dev: &ProtocolObject<dyn MTLDevice>,
        compiler: &crate::mtl4::Mtl4Compiler,
        desc: TemporalDesc,
    ) -> Result<Self, String> {
        if !crate::mtl4::fx_temporal_supported(dev) {
            return Err(format!(
                "Metal 4 MetalFX temporal scaling not supported on {}",
                dev.name()
            ));
        }
        let d = build_descriptor(dev, &desc)?;
        let raw = crate::mtl4::new_temporal_scaler_raw(dev, compiler, &d);
        // SAFETY: non-null pointer came from `__bridge_retained` and conforms to `MTL4FXTemporalScaler : MTLFXTemporalScalerBase`.
        let scaler = unsafe {
            Retained::from_raw(raw.cast::<ProtocolObject<dyn MTLFXTemporalScalerBase>>())
        }
        .ok_or_else(|| format!("Metal 4 MetalFX made no temporal scaler for {desc:?}"))?;
        Ok(Self { scaler, desc })
    }

    pub fn desc(&self) -> &TemporalDesc {
        &self.desc
    }

    /// The least usage MetalFX needs of the colour, depth, motion and output textures.
    pub fn usage(&self) -> [MTLTextureUsage; 4] {
        let s = &self.scaler;
        // SAFETY: plain properties of a live scaler.
        unsafe {
            [
                s.colorTextureUsage(),
                s.depthTextureUsage(),
                s.motionTextureUsage(),
                s.outputTextureUsage(),
            ]
        }
    }

    /// Retained `AnyObject` handle for Metal 4 allocator-slot lifetime retention.
    pub fn as_any_object(&self) -> Retained<AnyObject> {
        // SAFETY: every Objective-C protocol object is an `AnyObject`.
        unsafe { Retained::cast_unchecked(self.scaler.clone()) }
    }

    /// Encodes one frame's upscale directly into an open `MTL4CommandBuffer` (`cb_raw`, with no
    /// active encoder). Callers must emit Metal 4 queue/producer barriers around this encode and
    /// keep all referenced textures + the scaler retained and resident until GPU completion.
    pub fn encode_on_mtl4_cb(
        &self,
        cb_raw: *mut std::ffi::c_void,
        frame: &TemporalFrame<'_>,
    ) -> Result<(), String> {
        if cb_raw.is_null() {
            return Err("null MTL4CommandBuffer".into());
        }
        // SAFETY: plain property of a live scaler (used only when a mask format is set).
        let reactive_usage = unsafe { self.scaler.reactiveTextureUsage() };
        check_frame(&self.desc, self.usage(), reactive_usage, frame)?;
        let scaler_raw = Retained::as_ptr(&self.scaler) as *mut std::ffi::c_void;
        // SAFETY: `frame` passed `check_frame`; `cb_raw` is an open `MTL4CommandBuffer` with no encoder.
        unsafe {
            apply_frame_and_encode(&self.scaler, &self.desc, frame, || {
                crate::mtl4::encode_temporal_scaler_on_cb(scaler_raw, cb_raw);
            });
        }
        Ok(())
    }
}

/// The largest 2D texture side Metal makes on Apple silicon.
const MAX_SIDE: usize = 16384;

/// Whether `desc`'s sizes are ones Metal makes textures of, with an output-to-input scale on each
/// axis within `[min, max]` (what the GPU supports).
fn sizes(desc: &TemporalDesc, [min, max]: [f32; 2]) -> Result<(), String> {
    side("input", desc.input)?;
    side("output", desc.output)?;
    for axis in 0..2 {
        let scale = desc.output[axis] as f32 / desc.input[axis] as f32;
        if scale < min - 1e-3 || scale > max + 1e-3 {
            return Err(format!(
                "the scale {scale} ({:?} to {:?}) is outside the {min} to {max} this GPU supports",
                desc.input, desc.output
            ));
        }
    }
    Ok(())
}

/// Whether `[w, h]`, the `what` size, is one Metal makes textures of.
pub(crate) fn side(what: &str, [w, h]: [usize; 2]) -> Result<(), String> {
    if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) {
        return Err(format!(
            "the {what} size {w}x{h} is not 1 to {MAX_SIDE} on each side"
        ));
    }
    Ok(())
}

/// Whether texture `t`, the scaler's `role` input or output, has `format`, `size` and at least
/// `usage`.
pub(crate) fn fits(
    role: &str,
    format: MTLPixelFormat,
    size: [usize; 2],
    usage: MTLTextureUsage,
    t: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    mismatch(
        role,
        (format, size, usage),
        (t.pixelFormat(), [t.width(), t.height()], t.usage()),
    )
}

type Shape = (MTLPixelFormat, [usize; 2], MTLTextureUsage);

/// `got` against what the scaler wants of its `role` texture: the first difference, if any.
fn mismatch(role: &str, want: Shape, got: Shape) -> Result<(), String> {
    if got.0 != want.0 {
        return Err(format!(
            "the {role} texture is {:?}; the scaler was made for {:?}",
            got.0, want.0
        ));
    }
    if got.1 != want.1 {
        return Err(format!(
            "the {role} texture is {:?}; the scaler was made for {:?}",
            got.1, want.1
        ));
    }
    if !got.2.contains(want.2) {
        return Err(format!(
            "the {role} texture's usage {:?} lacks {:?}",
            got.2,
            want.2 - got.2
        ));
    }
    Ok(())
}

#[cfg(test)]
mod edge_clamp_tests {
    use super::*;

    #[test]
    fn motion_edge_clamp_plan_is_noop_unless_fully_configured() {
        assert!(!motion_edge_clamp_plan(false, true, true));
        assert!(!motion_edge_clamp_plan(true, false, true));
        assert!(!motion_edge_clamp_plan(true, true, false));
        assert!(motion_edge_clamp_plan(true, true, true));
    }

    #[test]
    fn input_content_size_fails_closed_to_full_input() {
        let input = [1280, 720];
        assert_eq!(input_content_size(input, None), input);
        assert_eq!(input_content_size(input, Some([0, 720])), input);
        assert_eq!(input_content_size(input, Some([1280, 0])), input);
        assert_eq!(input_content_size(input, Some([1920, 720])), input);
        assert_eq!(input_content_size(input, Some([960, 540])), [960, 540]);
    }

    #[test]
    fn motion_edge_clamp_zeroes_sentinel_and_keeps_sky_history() {
        let size = [1280, 720];
        assert_eq!(
            motion_edge_clamp_texel([-10000.0, -10000.0], size),
            [0.0, 0.0],
            "title clear sentinel must not drive history"
        );
        assert_eq!(
            motion_edge_clamp_texel([1280.0, 0.0], size),
            [0.0, 0.0],
            "out-of-frame x"
        );
        assert_eq!(
            motion_edge_clamp_texel([0.0, -720.0], size),
            [0.0, 0.0],
            "out-of-frame y"
        );
        assert_eq!(
            motion_edge_clamp_texel([f32::NAN, 1.0], size),
            [0.0, 0.0]
        );
        assert_eq!(
            motion_edge_clamp_texel([-24.5, 18.25], size),
            [-24.5, 18.25],
            "in-frame motion passes through"
        );
        let clamped = motion_edge_clamp_texel([-10000.0, -10000.0], size);
        assert!(
            sky_like_history_kept(false, false, clamped),
            "sky-like zero motion keeps history on a steady frame"
        );
        assert!(!sky_like_history_kept(true, false, clamped));
        assert!(!sky_like_history_kept(false, true, clamped));
    }

    #[test]
    fn thin_cable_luma_rejects_stale_history_soft_edge_stays_weak() {
        // Dark cable vs bright sky neighbours: edge 0.75 → hard=1 → full reject.
        let cable = reactive_mask_texel(0.05, 0.80, true, 0.9, 0.9, false);
        assert_eq!(cable, 1.0);
        assert!(!thin_edge_history_kept(cable, false));
        // Mild contrast stays at the soft nudge (today's * 0.05 path).
        let soft = reactive_luma_thin(0.25);
        assert!((soft - 0.05 * 0.1).abs() < 1e-6, "{soft}");
        assert!(thin_edge_history_kept(soft, false));
        // Temporal disocclusion still fully reactive.
        assert_eq!(
            reactive_mask_texel(0.5, 0.5, true, 0.9, 0.0, false),
            1.0
        );
        assert!(reactive_depth_disoccluded(0.9, 0.0));
        assert!(!reactive_depth_disoccluded(0.5, 0.5));
        // Camera cut and pass reset both drop history.
        assert_eq!(reactive_mask_texel(0.5, 0.5, true, 0.5, 0.5, true), 1.0);
        assert!(!thin_edge_history_kept(0.0, true));
        // Old soft-only scale would have kept cable history — prove the hard cut matters.
        let old_soft_only = ((0.75 - REACTIVE_LUMA_EDGE_FLOOR) * REACTIVE_LUMA_EDGE_GAIN)
            .clamp(0.0, 1.0)
            * REACTIVE_LUMA_SOFT_SCALE;
        assert!(
            thin_edge_history_kept(old_soft_only, false),
            "reverting to *0.05 would keep stale cable history"
        );
    }

    #[test]
    fn title_jitter_r2_is_constant_across_resets() {
        let before: Vec<_> = (0..16).map(title_jitter_r2).collect();
        // A history reset must not retarget the sequence: same index → same offset.
        let after_reset: Vec<_> = (0..16).map(title_jitter_r2).collect();
        assert_eq!(before, after_reset);
        assert_ne!(before[0], before[1], "sequence advances");
        assert_eq!(title_jitter_r2(0), [-0.5, -0.5]);
        for j in &before {
            assert!(j[0] >= -0.5 && j[0] < 0.5, "{j:?}");
            assert!(j[1] >= -0.5 && j[1] < 0.5, "{j:?}");
        }
    }
}

#[cfg(test)]
#[path = "metalfx_temporal_tests.rs"]
mod tests;
