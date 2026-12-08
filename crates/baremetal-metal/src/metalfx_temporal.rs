//! MetalFX temporal upscaling (E1.2, #745): Apple's `MTLFXTemporalScaler` made once for one
//! render size, output size and set of pixel formats, then encoded every frame with that
//! frame's colour, depth, motion and output textures, its jitter, motion-vector scale and reset
//! flag, and an exposure (a 1x1 texture, or MetalFX's own auto exposure).
//!
//! Nothing in the frame calls this yet, so the title's picture does not change. The next step
//! of #745 feeds it from the title's FidelityFX dispatch, behind `BAREMETAL_UPSCALER`.
//!
//! The checks here are the rules MetalFX states for its textures: each one must have the format
//! and size the scaler was made for and at least the usage the scaler asks for, and the output
//! must be private storage. A frame that breaks one is refused with the reason before anything
//! is encoded. MetalFX does not need the same texture objects every frame, only ones that match.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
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
    /// MetalFX's jitter, in render pixels: minus the offset from the pixel centre the colour was
    /// sampled at, y down (the tests measure it). How the title's own jitter maps onto it is
    /// settled where it is wired (#745).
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

/// A MetalFX temporal scaler and what it was made for.
pub struct TemporalScaler {
    scaler: Retained<ProtocolObject<dyn MTLFXTemporalScaler>>,
    desc: TemporalDesc,
}

// SAFETY: `MTLFXTemporalScaler` is an immutable retained Metal object transferred exclusively
// from its background warmup thread to the render thread once warmup has completed.
unsafe impl Send for TemporalScaler {}

impl TemporalScaler {
    /// Makes a scaler for `desc` on `dev`. Fails with the reason when the GPU has no MetalFX
    /// temporal scaling, a size is 0 or over 16384, the output-to-input scale is outside what the
    /// GPU supports, or MetalFX would not make one for these formats.
    pub fn new(dev: &ProtocolObject<dyn MTLDevice>, desc: TemporalDesc) -> Result<Self, String> {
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
        sizes(&desc, scales)?;
        // SAFETY: the descriptor's own setters, on a fresh descriptor, with sizes Metal can make
        // textures of; MetalFX returns nil for formats it rejects.
        let scaler = unsafe {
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
            // Compile the upscaler now rather than in the background. A world run aborted
            // making a scaler on a title thread (MPSGraph: "device may not be nil") while
            // MetalFX's background prewarm for an earlier scaler ran on a GCD thread: a race
            // between the two is the lead (#745). Apple's header says the output is the same
            // either way; the cost is a one-off wait here.
            d.setRequiresSynchronousInitialization(true);
            d.newTemporalScalerWithDevice(dev)
        };
        let scaler =
            scaler.ok_or_else(|| format!("MetalFX made no temporal scaler for {desc:?}"))?;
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
        self.check(frame)?;
        let s = &self.scaler;
        // SAFETY: `cb` is not committed (checked above) and has no open encoder (the caller's
        // precondition). Every texture matches the format, size, usage and storage the scaler
        // asks for (checked above), and all of them outlive the encode: `frame` borrows them,
        // and the command buffer retains what the encoded work uses.
        unsafe {
            s.setColorTexture(Some(frame.color));
            s.setDepthTexture(Some(frame.depth));
            s.setMotionTexture(Some(frame.motion));
            s.setOutputTexture(Some(frame.output));
            s.setExposureTexture(if self.desc.auto_exposure {
                None
            } else {
                frame.exposure
            });
            s.setInputContentWidth(self.desc.input[0]);
            s.setInputContentHeight(self.desc.input[1]);
            s.setJitterOffsetX(frame.jitter[0]);
            s.setJitterOffsetY(frame.jitter[1]);
            s.setMotionVectorScaleX(frame.motion_scale[0]);
            s.setMotionVectorScaleY(frame.motion_scale[1]);
            s.setDepthReversed(frame.depth_reversed);
            s.setReset(frame.reset);
            s.setFence(frame.fence);
            s.encodeToCommandBuffer(cb);
            // The texture properties retain what they are set to: let the title's textures go
            // (the command buffer holds what the encoded work uses).
            s.setColorTexture(None);
            s.setDepthTexture(None);
            s.setMotionTexture(None);
            s.setOutputTexture(None);
            s.setExposureTexture(None);
            s.setFence(None);
        }
        Ok(())
    }

    /// Whether every texture of `frame` is one this scaler takes.
    fn check(&self, frame: &TemporalFrame<'_>) -> Result<(), String> {
        let d = &self.desc;
        let [color, depth, motion, output] = self.usage();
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
        Ok(())
    }
}

/// The largest 2D texture side Metal makes on Apple silicon.
const MAX_SIDE: usize = 16384;

/// Whether `desc`'s sizes are ones Metal makes textures of, with an output-to-input scale on each
/// axis within `[min, max]` (what the GPU supports).
fn sizes(desc: &TemporalDesc, [min, max]: [f32; 2]) -> Result<(), String> {
    for (what, [w, h]) in [("input", desc.input), ("output", desc.output)] {
        if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) {
            return Err(format!(
                "the {what} size {w}x{h} is not 1 to {MAX_SIDE} on each side"
            ));
        }
    }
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

/// Whether texture `t`, the scaler's `role` input or output, has `format`, `size` and at least
/// `usage`.
fn fits(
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
#[path = "metalfx_temporal_tests.rs"]
mod tests;
