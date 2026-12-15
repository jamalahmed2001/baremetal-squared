//! MetalFX frame interpolation: Apple's `MTLFXFrameInterpolator` (macOS 26 and later) made once
//! for one depth-and-motion size, one colour size and one set of pixel formats, then encoded with
//! two finished pictures (this frame's and the previous one's), this frame's depth and motion, and
//! the camera, to make the picture halfway between the two.
//!
//! Nothing in the frame calls this yet, so the title's picture does not change. It is the first
//! slice of generating frames at present time, modelled on [`crate::metalfx_temporal`].
//!
//! No temporal scaler is attached: the title's own upscaler has already run when the picture is
//! presented. The tests show MetalFX makes an interpolator without one.
//!
//! The checks are the rules MetalFX states for its textures: colour, previous colour and output
//! are the output size, depth and motion the input size, each has the format the interpolator was
//! made for and at least the usage it asks for, and the output is private storage. A frame that
//! breaks one is refused with the reason before anything is encoded: MetalFX aborts the process on
//! some misfits rather than failing.

use crate::metalfx_temporal::{fits, side};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice, MTLFence, MTLPixelFormat, MTLResource,
    MTLStorageMode, MTLTexture, MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};

/// What an interpolator is made for. MetalFX fixes all of it at creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolateDesc {
    /// The depth and motion size (width, height): the title's render size.
    pub input: [usize; 2],
    /// The colour, previous colour and output size (width, height): the presented picture.
    pub output: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
    pub output_format: MTLPixelFormat,
}

/// One frame's inputs to [`Interpolator::encode`].
pub struct InterpolateFrame<'a> {
    /// This frame's finished picture.
    pub color: &'a ProtocolObject<dyn MTLTexture>,
    /// The picture passed as `color` the time before; ignored on a reset, but still required.
    pub prev_color: &'a ProtocolObject<dyn MTLTexture>,
    pub depth: &'a ProtocolObject<dyn MTLTexture>,
    /// Per pixel of this frame, where it was in the previous one, times `motion_scale` in
    /// pixels: a thing that moved 16 pixels right has -16 (the tests measure it).
    pub motion: &'a ProtocolObject<dyn MTLTexture>,
    /// Written by MetalFX; it must be private storage.
    pub output: &'a ProtocolObject<dyn MTLTexture>,
    /// The sub-pixel offset this frame was rendered at, in input pixels.
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    /// Depth 0 is the far plane.
    pub depth_reversed: bool,
    /// Seconds between the previous picture and this one.
    pub delta_seconds: f32,
    /// The camera's near and far plane and vertical field of view. The title's are not known
    /// yet; the tests measure how much a wrong guess matters.
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    /// Drop the history: the first frame, a camera cut, a size change.
    pub reset: bool,
    /// A fence for resources Metal does not track; MetalFX waits for it and updates it.
    pub fence: Option<&'a ProtocolObject<dyn MTLFence>>,
}

/// A MetalFX frame interpolator and what it was made for.
pub struct Interpolator {
    it: Retained<ProtocolObject<dyn MTLFXFrameInterpolator>>,
    desc: InterpolateDesc,
}

impl Interpolator {
    /// Makes an interpolator for `desc` on `dev`. Fails with the reason when the GPU has no
    /// MetalFX frame interpolation, a size is 0 or over 16384, or MetalFX would not make one for
    /// these formats.
    pub fn new(dev: &ProtocolObject<dyn MTLDevice>, desc: InterpolateDesc) -> Result<Self, String> {
        // SAFETY: a class method taking the device.
        if !unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(dev) } {
            return Err(format!(
                "MetalFX frame interpolation does not support {}",
                dev.name()
            ));
        }
        interpolate_sizes(&desc)?;
        // SAFETY: the descriptor's own setters, on a fresh descriptor, with sizes Metal can make
        // textures of; MetalFX returns nil for formats it rejects. No scaler is set.
        let it = unsafe {
            let d = MTLFXFrameInterpolatorDescriptor::new();
            d.setColorTextureFormat(desc.color);
            d.setDepthTextureFormat(desc.depth);
            d.setMotionTextureFormat(desc.motion);
            d.setOutputTextureFormat(desc.output_format);
            d.setInputWidth(desc.input[0]);
            d.setInputHeight(desc.input[1]);
            d.setOutputWidth(desc.output[0]);
            d.setOutputHeight(desc.output[1]);
            d.newFrameInterpolatorWithDevice(dev)
        };
        let it = it.ok_or_else(|| format!("MetalFX made no frame interpolator for {desc:?}"))?;
        Ok(Self { it, desc })
    }

    pub fn desc(&self) -> &InterpolateDesc {
        &self.desc
    }

    /// The least usage MetalFX needs of the colour (and previous colour), depth, motion and
    /// output textures.
    pub fn usage(&self) -> [MTLTextureUsage; 4] {
        let s = &self.it;
        // SAFETY: plain properties of a live interpolator.
        unsafe {
            [
                s.colorTextureUsage(),
                s.depthTextureUsage(),
                s.motionTextureUsage(),
                s.outputTextureUsage(),
            ]
        }
    }

    /// Encodes the picture between `frame.prev_color` and `frame.color` into `cb`, or says why
    /// `frame` or `cb` does not fit (then nothing is encoded). A committed `cb` is refused. The
    /// caller must have ended every encoder on `cb` first: Metal cannot be asked.
    pub fn encode(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &InterpolateFrame<'_>,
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
        let s = &self.it;
        let [w, h] = self.desc.output;
        // SAFETY: `cb` is not committed (checked above) and has no open encoder (the caller's
        // precondition). Every texture matches the format, size, usage and storage the
        // interpolator asks for (checked above), and all of them outlive the encode: `frame`
        // borrows them, and the command buffer retains what the encoded work uses.
        unsafe {
            s.setColorTexture(Some(frame.color));
            s.setPrevColorTexture(Some(frame.prev_color));
            s.setDepthTexture(Some(frame.depth));
            s.setMotionTexture(Some(frame.motion));
            s.setOutputTexture(Some(frame.output));
            s.setJitterOffsetX(frame.jitter[0]);
            s.setJitterOffsetY(frame.jitter[1]);
            s.setMotionVectorScaleX(frame.motion_scale[0]);
            s.setMotionVectorScaleY(frame.motion_scale[1]);
            s.setDepthReversed(frame.depth_reversed);
            s.setDeltaTime(frame.delta_seconds);
            s.setNearPlane(frame.near);
            s.setFarPlane(frame.far);
            s.setFieldOfView(frame.fov_degrees);
            s.setAspectRatio(w as f32 / h as f32);
            s.setShouldResetHistory(frame.reset);
            s.setFence(frame.fence);
            s.encodeToCommandBuffer(cb);
            // The texture properties retain what they are set to: let the textures go (the
            // command buffer holds what the encoded work uses).
            s.setColorTexture(None);
            s.setPrevColorTexture(None);
            s.setDepthTexture(None);
            s.setMotionTexture(None);
            s.setOutputTexture(None);
            s.setFence(None);
        }
        Ok(())
    }

    /// Whether every texture of `frame` is one this interpolator takes.
    fn check(&self, frame: &InterpolateFrame<'_>) -> Result<(), String> {
        let d = &self.desc;
        let [color, depth, motion, output] = self.usage();
        fits("colour", d.color, d.output, color, frame.color)?;
        fits(
            "previous colour",
            d.color,
            d.output,
            color,
            frame.prev_color,
        )?;
        fits("depth", d.depth, d.input, depth, frame.depth)?;
        fits("motion", d.motion, d.input, motion, frame.motion)?;
        fits("output", d.output_format, d.output, output, frame.output)?;
        if frame.output.storageMode() != MTLStorageMode::Private {
            return Err(format!(
                "the output is {:?} storage; MetalFX writes private only",
                frame.output.storageMode()
            ));
        }
        Ok(())
    }
}

/// Whether `desc`'s sizes are ones Metal makes textures of.
fn interpolate_sizes(desc: &InterpolateDesc) -> Result<(), String> {
    side("input", desc.input)?;
    side("output", desc.output)
}

#[cfg(test)]
#[path = "metalfx_interpolate_tests.rs"]
pub(crate) mod tests;
