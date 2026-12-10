//! Opt-in MetalFX frame interpolation on the present path (#745, E2.1).
//!
//! When `BAREMETAL_METALFX_FRAME_INTERPOLATION=1`, the upscale pass feeds colour + depth + motion
//! into [`PresentInterpolation`], and present encodes a midpoint frame at ≥10 real fps before the
//! real drawable. Off by default: one `OnceLock` load and no retains, borrows, or encodes.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLDevice, MTLPixelFormat,
    MTLResource, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// In-flight real + interpolated drawables committed but not yet completed.
/// macOS caps CAMetalLayer at 3; past 1 in flight, midpoint encode risks a 90–560 ms stall.
static INFLIGHT_DRAWABLES: AtomicU32 = AtomicU32::new(0);

pub fn inflight_drawables() -> u32 {
    INFLIGHT_DRAWABLES.load(Ordering::Acquire)
}

/// True when a midpoint drawable is safe to acquire (`inflight <= 1`; else `nextDrawable` stalls).
pub fn drawable_budget_allows_interpolation() -> bool {
    inflight_drawables() <= 1
}

pub fn begin_drawable() {
    INFLIGHT_DRAWABLES.fetch_add(1, Ordering::AcqRel);
}

pub fn end_drawable() {
    INFLIGHT_DRAWABLES.fetch_sub(1, Ordering::AcqRel);
}

type Texture = ProtocolObject<dyn MTLTexture>;
type RawTexture = Retained<Texture>;

/// Only intervals between real frames count toward the base frame rate (≥10 real fps).
/// Heavy scenes at 10–19 real fps still get a midpoint (20–38 on screen) instead of falling back.
const MAX_BASE_INTERVAL: Duration = Duration::from_millis(100);
/// Cap on holding a ready real frame for a midpoint. At least half the base window plus the
/// default encode budget so a 100 ms (10 fps) pair can still meet its midpoint deadline.
const MAX_REAL_HOLD: Duration = Duration::from_millis(55);
/// Upper estimate for encode + drawable work when none has been measured yet.
const DEFAULT_WORK_BUDGET: Duration = Duration::from_millis(4);

/// Cached once: the switch is off on the default path.
pub fn enabled() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::METALFX_FRAME_INTERPOLATION)
}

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
    /// This path uses the same size for depth, motion, colour and output.
    pub size: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
}

impl PartialEq for InterpolationDesc {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size
            && self.color == other.color
            && self.depth == other.depth
            && self.motion == other.motion
    }
}
impl Eq for InterpolationDesc {}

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
        if !enabled() {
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

    pub fn desc(&self) -> &InterpolationDesc {
        &self.desc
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

/// What the wired present path does for one real frame (#745 E2.1).
#[derive(Debug, PartialEq, Eq)]
pub enum MidpointDecision {
    /// Switch off or inputs incomplete: present the real frame only.
    PassThrough,
    /// History exists but cadence or textures refuse a synthetic frame.
    Skip,
    /// Encode and present a midpoint before the real frame.
    Encode(PresentPlan),
}

#[derive(Clone)]
struct FrameInputs {
    color: RawTexture,
    depth: RawTexture,
    motion: RawTexture,
    desc: InterpolationDesc,
}

/// Live presentation controller held on [`crate::metal::Metal`]. Empty and untouched when off.
#[derive(Default)]
pub struct PresentInterpolation {
    previous: Option<FrameInputs>,
    current: Option<FrameInputs>,
    interpolator: Option<FrameInterpolator>,
    output: Option<RawTexture>,
    previous_real_ready: Option<Instant>,
    real_ready: Option<Instant>,
    previous_real_present: Option<Instant>,
    /// Midpoint already shown for the pending real present.
    midpoint_done: bool,
    reset_history: bool,
    work_budget: Duration,
    encoded: u64,
    skipped: u64,
    refused: bool,
}

impl PresentInterpolation {
    /// Upscale (or a test) supplies aligned colour + depth + motion for the next real present.
    pub fn note_inputs(
        &mut self,
        color: &Texture,
        depth: &Texture,
        motion: &Texture,
        reset: bool,
    ) {
        if !enabled() {
            return;
        }
        self.note_inputs_unchecked(color, depth, motion, reset, Instant::now());
    }

    fn note_inputs_unchecked(
        &mut self,
        color: &Texture,
        depth: &Texture,
        motion: &Texture,
        reset: bool,
        ready: Instant,
    ) {
        let desc = InterpolationDesc {
            size: [color.width(), color.height()],
            color: color.pixelFormat(),
            depth: depth.pixelFormat(),
            motion: motion.pixelFormat(),
        };
        if [depth.width(), depth.height()] != desc.size
            || [motion.width(), motion.height()] != desc.size
        {
            self.reset_history = true;
            return;
        }
        if reset {
            self.reset_history = true;
            self.previous = None;
        }
        if let Some(current) = self.current.take() {
            self.previous = Some(current);
            self.previous_real_ready = self.real_ready;
        }
        self.current = Some(FrameInputs {
            color: color.retain(),
            depth: depth.retain(),
            motion: motion.retain(),
            desc,
        });
        self.real_ready = Some(ready);
        self.midpoint_done = false;
    }

    /// Decide whether the present path should encode a midpoint before the real drawable.
    pub fn decide(&self, now: Instant) -> MidpointDecision {
        if !enabled() {
            return MidpointDecision::PassThrough;
        }
        self.decide_unchecked(now)
    }

    fn decide_unchecked(&self, now: Instant) -> MidpointDecision {
        if self.midpoint_done {
            return MidpointDecision::PassThrough;
        }
        // Keep a free drawable slot: never race the 3-drawable CAMetalLayer cap.
        if !drawable_budget_allows_interpolation() {
            return MidpointDecision::PassThrough;
        }
        let (Some(previous), Some(current)) = (&self.previous, &self.current) else {
            return MidpointDecision::PassThrough;
        };
        if previous.desc != current.desc {
            return MidpointDecision::Skip;
        }
        let (Some(previous_ready), Some(real_ready), Some(previous_present)) = (
            self.previous_real_ready,
            self.real_ready,
            self.previous_real_present,
        ) else {
            return MidpointDecision::PassThrough;
        };
        let Some(delta) = real_ready.checked_duration_since(previous_ready) else {
            return MidpointDecision::Skip;
        };
        // Keep the prior present interval: midpoint sits between the last present and this deadline.
        let real_deadline = previous_present + delta;
        let budget = if self.work_budget.is_zero() {
            DEFAULT_WORK_BUDGET
        } else {
            self.work_budget
        };
        let cadence = Cadence {
            previous_real_ready: previous_ready,
            real_ready,
            previous_real_present: previous_present,
            real_deadline,
            work_budget: budget,
        };
        match cadence.plan(now) {
            Some(plan) => MidpointDecision::Encode(plan),
            None => MidpointDecision::Skip,
        }
    }

    /// Encode the midpoint into a private output texture. Returns the plan and output on success.
    ///
    /// # Safety
    ///
    /// Same as [`FrameInterpolator::encode`]: no open encoder; output does not alias inputs.
    pub unsafe fn encode_midpoint(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        now: Instant,
    ) -> Result<Option<(PresentPlan, RawTexture)>, &'static str> {
        match self.decide_unchecked(now) {
            MidpointDecision::PassThrough => return Ok(None),
            MidpointDecision::Skip => {
                self.skipped += 1;
                self.reset_history = true;
                return Ok(None);
            }
            MidpointDecision::Encode(_) => {}
        }
        let (previous, current) = match (&self.previous, &self.current) {
            (Some(p), Some(c)) => (p, c),
            _ => return Ok(None),
        };
        let desc = current.desc.clone();
        if self
            .interpolator
            .as_ref()
            .is_none_or(|fx| fx.desc() != &desc)
        {
            self.interpolator = FrameInterpolator::create(queue, desc.clone())?;
            self.output = None;
        }
        let Some(fx) = self.interpolator.as_mut() else {
            self.skipped += 1;
            return Ok(None);
        };
        if self.output.as_ref().is_none_or(|t| {
            [t.width(), t.height()] != desc.size || t.pixelFormat() != desc.color
        }) {
            let usage = fx.usage()[3] | MTLTextureUsage::ShaderRead;
            self.output = Some(private_output(&queue.device(), desc.size, desc.color, usage)?);
        }
        let output = self.output.as_ref().expect("made above").clone();
        let previous_ready = self.previous_real_ready.expect("decide");
        let real_ready = self.real_ready.expect("decide");
        let previous_present = self.previous_real_present.expect("decide");
        let delta = real_ready
            .checked_duration_since(previous_ready)
            .ok_or("interpolation cadence")?;
        let budget = if self.work_budget.is_zero() {
            DEFAULT_WORK_BUDGET
        } else {
            self.work_budget
        };
        let cadence = Cadence {
            previous_real_ready: previous_ready,
            real_ready,
            previous_real_present: previous_present,
            real_deadline: previous_present + delta,
            work_budget: budget,
        };
        let frame = InterpolationFrame {
            previous: &previous.color,
            current: &current.color,
            depth: &current.depth,
            motion: &current.motion,
            output: &output,
            motion_scale: [1.0, 1.0],
            near: 0.1,
            far: 10_000.0,
            vertical_fov_degrees: 70.0,
            // Title clears depth to 0, the far plane (#745).
            depth_reversed: true,
            reset_history: self.reset_history,
        };
        // SAFETY: Caller closed encoders; textures checked inside encode.
        let plan = match unsafe { fx.encode(cb, &frame, &cadence) }? {
            Some(plan) => plan,
            None => {
                self.skipped += 1;
                self.reset_history = true;
                return Ok(None);
            }
        };
        self.reset_history = false;
        self.midpoint_done = true;
        self.encoded += 1;
        Ok(Some((plan, output)))
    }

    /// Real frame reached the display: advance cadence clocks for the next midpoint.
    pub fn note_real_presented(&mut self, presented: Instant) {
        if !enabled() && self.current.is_none() {
            return;
        }
        self.previous_real_present = Some(presented);
        self.midpoint_done = false;
        if let Some(ready) = self.real_ready {
            let hold = presented.saturating_duration_since(ready);
            if !hold.is_zero() {
                // Keep a small smoothed encode budget from observed holds.
                let sample = hold.min(DEFAULT_WORK_BUDGET);
                self.work_budget = if self.work_budget.is_zero() {
                    sample
                } else {
                    (self.work_budget * 3 + sample) / 4
                };
            }
        }
    }

    pub fn encoded(&self) -> u64 {
        self.encoded
    }

    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    pub fn note_skip(&mut self) {
        self.skipped += 1;
        self.reset_history = true;
    }

    pub fn note_refused(&mut self, error: &str) {
        if !self.refused {
            self.refused = true;
            tracing::warn!(%error, "metalfx: frame interpolation refused; presenting real frames only");
        }
        self.reset_history = true;
        self.skipped += 1;
    }
}

fn private_output(
    dev: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    [w, h]: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<RawTexture, &'static str> {
    // SAFETY: plain 2D private texture descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    dev.newTextureWithDescriptor(&td)
        .ok_or("no MetalFX interpolation output texture")
}

impl Clone for InterpolationDesc {
    fn clone(&self) -> Self {
        Self {
            size: self.size,
            color: self.color,
            depth: self.depth,
            motion: self.motion,
        }
    }
}

#[cfg(test)]
#[path = "metalfx_interpolation_tests.rs"]
mod tests;
