//! Opt-in interpolation for a future present caller (#745, E2.1).
//!
//! A caller supplies consecutive real frames with aligned depth and motion, and reserves a
//! drawable for the midpoint. Existing present paths do not submit interpolated frames.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLPixelFormat, MTLResource,
    MTLStorageMode, MTLTexture, MTLTextureType, MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};
use std::time::{Duration, Instant};

type Texture = ProtocolObject<dyn MTLTexture>;

/// Only intervals between real frames count toward the base frame rate.
const MAX_BASE_INTERVAL: Duration = Duration::from_millis(40);
/// Maximum time to hold a ready real frame in the interpolation presentation window.
const MAX_REAL_HOLD: Duration = Duration::from_millis(24);

pub struct Cadence {
    pub previous_real_ready: Instant,
    pub real_ready: Instant,
    pub previous_real_present: Instant,
    /// Keep this deadline even when interpolation falls back.
    pub real_deadline: Instant,
    /// Measured upper estimate for interpolation, including queued work and drawable encoding.
    pub work_budget: Duration,
}

#[derive(Debug, PartialEq, Eq)]
pub struct PresentPlan {
    pub midpoint: Instant,
    pub real_deadline: Instant,
    delta: Duration,
}

impl Cadence {
    /// Drop the synthetic frame if it cannot meet the midpoint or the real frame's latency cap.
    fn plan(&self, now: Instant) -> Option<PresentPlan> {
        let delta = self
            .real_ready
            .checked_duration_since(self.previous_real_ready)?;
        let interval = self
            .real_deadline
            .checked_duration_since(self.previous_real_present)?;
        let hold = self.real_deadline.checked_duration_since(self.real_ready)?;
        if delta.is_zero()
            || delta > MAX_BASE_INTERVAL
            || interval.is_zero()
            || interval > MAX_BASE_INTERVAL
            || hold > MAX_REAL_HOLD
            || self.work_budget.is_zero()
            || now < self.real_ready
        {
            return None;
        }
        let midpoint = self.previous_real_present + interval / 2;
        (now.checked_add(self.work_budget)? <= midpoint).then_some(PresentPlan {
            midpoint,
            real_deadline: self.real_deadline,
            delta,
        })
    }
}

pub struct InterpolationDesc {
    /// This scaffold uses the same size for depth, motion, colour and output.
    pub size: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
}

pub struct InterpolationFrame<'a> {
    pub previous: &'a Texture,
    pub current: &'a Texture,
    pub depth: &'a Texture,
    pub motion: &'a Texture,
    pub output: &'a Texture,
    pub motion_scale: [f32; 2],
    pub near: f32,
    pub far: f32,
    pub vertical_fov_degrees: f32,
    pub depth_reversed: bool,
    /// Reset the next encode after a skipped frame, command-buffer failure or discontinuity.
    pub reset_history: bool,
}

pub struct FrameInterpolator {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    inner: Retained<ProtocolObject<dyn MTLFXFrameInterpolator>>,
    desc: InterpolationDesc,
}

impl FrameInterpolator {
    /// Returns no interpolator on the default path or on an unsupported OS or GPU.
    pub fn new(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        desc: InterpolationDesc,
    ) -> Result<Option<Self>, &'static str> {
        if !baremetal_core::switch_on!(baremetal_core::switches::METALFX_FRAME_INTERPOLATION) {
            return Ok(None);
        }
        Self::create(queue, desc)
    }

    fn create(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        desc: InterpolationDesc,
    ) -> Result<Option<Self>, &'static str> {
        if AnyClass::get(c"MTLFXFrameInterpolatorDescriptor").is_none() {
            return Ok(None);
        }
        let dev = queue.device();
        // SAFETY: The class is present on this OS and the device is live.
        if !unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(&dev) } {
            return Ok(None);
        }
        let [width, height] = desc.size;
        if !desc.size.iter().all(|n| (1..=16384).contains(n)) {
            return Err("invalid MetalFX interpolation dimensions");
        }
        // SAFETY: This is a fresh descriptor with valid sizes. MetalFX can reject formats.
        let inner = unsafe {
            let d = MTLFXFrameInterpolatorDescriptor::new();
            d.setInputWidth(width);
            d.setInputHeight(height);
            d.setOutputWidth(width);
            d.setOutputHeight(height);
            d.setColorTextureFormat(desc.color);
            d.setOutputTextureFormat(desc.color);
            d.setDepthTextureFormat(desc.depth);
            d.setMotionTextureFormat(desc.motion);
            d.newFrameInterpolatorWithDevice(&dev)
        }
        .ok_or("MetalFX could not create the frame interpolator")?;
        Ok(Some(Self {
            queue: queue.retain(),
            inner,
            desc,
        }))
    }

    pub fn usage(&self) -> [MTLTextureUsage; 4] {
        // SAFETY: These are read-only properties of the live interpolator.
        unsafe {
            [
                self.inner.colorTextureUsage(),
                self.inner.depthTextureUsage(),
                self.inner.motionTextureUsage(),
                self.inner.outputTextureUsage(),
            ]
        }
    }

    /// Encode a synthetic frame only if the caller can meet its presentation deadline.
    ///
    /// # Safety
    ///
    /// End any open encoder before calling. Order accesses to the textures and preserve the
    /// previous real colour until its read completes.
    /// The output must not alias any input, including through a texture view or heap alias.
    pub unsafe fn encode(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &InterpolationFrame<'_>,
        cadence: &Cadence,
    ) -> Result<Option<PresentPlan>, &'static str> {
        let Some(plan) = cadence.plan(Instant::now()) else {
            return Ok(None);
        };
        if !matches!(
            cb.status(),
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
        ) || !cb.retainedReferences()
            || !std::ptr::eq(&*cb.commandQueue(), &*self.queue)
        {
            return Err("invalid interpolator command buffer");
        }
        let [color, depth, motion, output] = self.usage();
        let dev = self.queue.device();
        for (texture, format, usage) in [
            (frame.previous, self.desc.color, color),
            (frame.current, self.desc.color, color),
            (frame.depth, self.desc.depth, depth),
            (frame.motion, self.desc.motion, motion),
            (frame.output, self.desc.color, output),
        ] {
            if !std::ptr::eq(&*texture.device(), &*dev)
                || texture.storageMode() == MTLStorageMode::Memoryless
                || texture.textureType() != MTLTextureType::Type2D
                || [texture.width(), texture.height()] != self.desc.size
                || texture.pixelFormat() != format
                || !texture.usage().contains(usage)
            {
                return Err("incompatible interpolation texture");
            }
        }
        if frame.output.storageMode() != MTLStorageMode::Private
            || [frame.previous, frame.current, frame.depth, frame.motion]
                .iter()
                .any(|input| std::ptr::eq(*input, frame.output))
        {
            return Err("interpolation requires a separate private output");
        }
        if !frame.motion_scale.iter().all(|scale| scale.is_finite())
            || !(frame.near > 0.0 && frame.far > frame.near && frame.far.is_finite())
            || !(frame.vertical_fov_degrees > 0.0 && frame.vertical_fov_degrees < 180.0)
        {
            return Err("invalid interpolation camera or motion parameters");
        }

        let s = &self.inner;
        // SAFETY: Texture shape and device were checked above. The caller owns synchronization,
        // the encoder state and resource lifetimes.
        unsafe {
            s.setPrevColorTexture(Some(frame.previous));
            s.setColorTexture(Some(frame.current));
            s.setDepthTexture(Some(frame.depth));
            s.setMotionTexture(Some(frame.motion));
            s.setOutputTexture(Some(frame.output));
            s.setMotionVectorScaleX(frame.motion_scale[0]);
            s.setMotionVectorScaleY(frame.motion_scale[1]);
            s.setDeltaTime(plan.delta.as_secs_f32());
            s.setNearPlane(frame.near);
            s.setFarPlane(frame.far);
            s.setFieldOfView(frame.vertical_fov_degrees);
            s.setAspectRatio(self.desc.size[0] as f32 / self.desc.size[1] as f32);
            s.setDepthReversed(frame.depth_reversed);
            s.setShouldResetHistory(frame.reset_history);
            s.encodeToCommandBuffer(cb);
            s.setPrevColorTexture(None);
            s.setColorTexture(None);
            s.setDepthTexture(None);
            s.setMotionTexture(None);
            s.setOutputTexture(None);
        }
        Ok(Some(plan))
    }
}

#[cfg(test)]
#[path = "metalfx_interpolation_tests.rs"]
mod tests;
