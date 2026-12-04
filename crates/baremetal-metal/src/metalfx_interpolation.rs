//! `BAREMETAL_INTERP` (s346): one generated mid frame between consecutive real presents.
//!
//! `=1` uses MetalFX from the FidelityFX/MetalFX upscale bindings; `=blend` is a 50/50 colour
//! blend. Mid then real are spaced by half the measured real-frame interval; the mid is skipped
//! when the next real frame is late by more than one interval. Fail closed if MetalFX cannot be
//! created. Input/sim stay at the base rate.

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLResource, MTLStorageMode,
    MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};
use std::rc::Rc;
use std::sync::Once;
use std::time::{Duration, Instant};

use crate::frame_time::{self, Metric, Timer};
use crate::gfx::Texture;
use crate::metal::{Metal, Queue};

type RawTexture = ProtocolObject<dyn MTLTexture>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// MetalFX when upscale bindings exist; otherwise colour blend.
    MetalFx,
    Blend,
}

pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::INTERP
            .var()
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") => Mode::MetalFx,
            Some("blend") => Mode::Blend,
            Some("0") | Some("off") | Some("") | None => {
                if baremetal_core::switches::METALFX_FRAME_INTERPOLATION.on() {
                    Mode::MetalFx
                } else {
                    Mode::Off
                }
            }
            Some(_) => Mode::Off,
        }
    })
}

pub mod pace {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub struct Sample {
        pub previous_real_present: Instant,
        pub real_ready: Instant,
        pub interval: Duration,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Decision {
        Pair { mid: Instant, real: Instant },
        RealOnly,
    }

    pub fn real_late_by_more_than_one_interval(sample: Sample) -> bool {
        let Some(expected) = sample.previous_real_present.checked_add(sample.interval) else {
            return true;
        };
        sample
            .real_ready
            .checked_duration_since(expected)
            .is_some_and(|late| late > sample.interval)
    }

    pub fn plan(sample: Sample) -> Decision {
        if sample.interval.is_zero() || real_late_by_more_than_one_interval(sample) {
            return Decision::RealOnly;
        }
        let Some(mid) = sample
            .previous_real_present
            .checked_add(sample.interval / 2)
        else {
            return Decision::RealOnly;
        };
        let Some(real) = sample.previous_real_present.checked_add(sample.interval) else {
            return Decision::RealOnly;
        };
        Decision::Pair { mid, real }
    }

    pub fn sleep_until(now: Instant, deadline: Instant, cap: Duration) -> Duration {
        deadline
            .checked_duration_since(now)
            .map(|d| d.min(cap))
            .unwrap_or(Duration::ZERO)
    }
}

#[derive(Clone)]
pub struct UpscaleBindings {
    pub color: Rc<Texture>,
    pub depth: Rc<Texture>,
    pub motion: Rc<Texture>,
    pub jitter: [f32; 2],
    pub reset: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolationDesc {
    pub size: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
}

pub struct InterpolationFrame<'a> {
    pub previous: &'a RawTexture,
    pub current: &'a RawTexture,
    pub depth: &'a RawTexture,
    pub motion: &'a RawTexture,
    pub output: &'a RawTexture,
    pub motion_scale: [f32; 2],
    pub near: f32,
    pub far: f32,
    pub vertical_fov_degrees: f32,
    pub depth_reversed: bool,
    pub jitter: [f32; 2],
    pub reset_history: bool,
    pub delta_secs: f32,
}

pub struct FrameInterpolator {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    inner: Retained<ProtocolObject<dyn MTLFXFrameInterpolator>>,
    desc: InterpolationDesc,
}

impl FrameInterpolator {
    pub fn create(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        desc: InterpolationDesc,
    ) -> Result<Option<Self>, &'static str> {
        if AnyClass::get(c"MTLFXFrameInterpolatorDescriptor").is_none() {
            return Ok(None);
        }
        let dev = queue.device();
        // SAFETY: class present; device live.
        if !unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(&dev) } {
            return Ok(None);
        }
        if !desc.size.iter().all(|n| (1..=16384).contains(n)) {
            return Err("invalid MetalFX interpolation dimensions");
        }
        let [width, height] = desc.size;
        // SAFETY: fresh descriptor; MetalFX may return nil for unsupported formats.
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
        // SAFETY: read-only properties of the live interpolator.
        unsafe {
            [
                self.inner.colorTextureUsage(),
                self.inner.depthTextureUsage(),
                self.inner.motionTextureUsage(),
                self.inner.outputTextureUsage(),
            ]
        }
    }

    /// # Safety
    /// End any open encoder first. Output must not alias any input.
    pub unsafe fn encode(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &InterpolationFrame<'_>,
    ) -> Result<(), &'static str> {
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
            || !frame.delta_secs.is_finite()
            || frame.delta_secs <= 0.0
        {
            return Err("invalid interpolation camera or motion parameters");
        }

        let s = &self.inner;
        // SAFETY: shape/device checked; caller owns sync and lifetimes.
        unsafe {
            s.setPrevColorTexture(Some(frame.previous));
            s.setColorTexture(Some(frame.current));
            s.setDepthTexture(Some(frame.depth));
            s.setMotionTexture(Some(frame.motion));
            s.setOutputTexture(Some(frame.output));
            s.setMotionVectorScaleX(frame.motion_scale[0]);
            s.setMotionVectorScaleY(frame.motion_scale[1]);
            s.setDeltaTime(frame.delta_secs);
            s.setNearPlane(frame.near);
            s.setFarPlane(frame.far);
            s.setFieldOfView(frame.vertical_fov_degrees);
            s.setAspectRatio(self.desc.size[0] as f32 / self.desc.size[1] as f32);
            s.setDepthReversed(frame.depth_reversed);
            s.setJitterOffsetX(frame.jitter[0]);
            s.setJitterOffsetY(frame.jitter[1]);
            s.setShouldResetHistory(frame.reset_history);
            s.encodeToCommandBuffer(cb);
            s.setPrevColorTexture(None);
            s.setColorTexture(None);
            s.setDepthTexture(None);
            s.setMotionTexture(None);
            s.setOutputTexture(None);
        }
        Ok(())
    }
}

// Guess: near/far/FOV are not in the upscaler constants (s338).
const DEFAULT_NEAR: f32 = 0.1;
const DEFAULT_FAR: f32 = 10_000.0;
const DEFAULT_FOV_DEG: f32 = 70.0;

const BLEND_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out v(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 f(Out in [[stage_in]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return 0.5 * (a.sample(s, in.uv) + b.sample(s, in.uv));
}
"#;

fn encode_blend_sample(
    metal: &Metal,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    previous: &RawTexture,
    current: &RawTexture,
    output: &RawTexture,
) -> Result<(), String> {
    let lib = metal
        .dev
        .newLibraryWithSource_options_error(&NSString::from_str(BLEND_SHADER), None)
        .map_err(|e| format!("interp blend library: {e}"))?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
    desc.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
    // SAFETY: colour attachment 0 exists on a fresh descriptor.
    unsafe {
        desc.colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(output.pixelFormat());
    }
    let pipe = metal
        .dev
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| format!("interp blend pipeline: {e}"))?;
    let pass = MTLRenderPassDescriptor::new();
    let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    a.setTexture(Some(output));
    a.setLoadAction(MTLLoadAction::DontCare);
    a.setStoreAction(MTLStoreAction::Store);
    let e = cb
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or("no blend encoder")?;
    e.setRenderPipelineState(&pipe);
    // SAFETY: fragment slots 0/1 take the two colours.
    unsafe {
        e.setFragmentTexture_atIndex(Some(previous), 0);
        e.setFragmentTexture_atIndex(Some(current), 1);
        e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    e.endEncoding();
    Ok(())
}

#[derive(Default)]
pub struct PresentInterp {
    mode: Option<Mode>,
    prev_upscale: Option<UpscaleBindings>,
    upscale: Option<UpscaleBindings>,
    prev_present: Option<Retained<RawTexture>>,
    fx: Option<FrameInterpolator>,
    fx_output: Option<Retained<RawTexture>>,
    blend_output: Option<Retained<RawTexture>>,
    previous_real_present: Option<Instant>,
    previous_real_ready: Option<Instant>,
    interval: Option<Duration>,
    mid_shown: bool,
    mid_texture: Option<Retained<RawTexture>>,
    real_deadline: Option<Instant>,
    disabled: bool,
    creation_logged: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentPhase {
    Mid,
    Real,
}

impl PresentInterp {
    fn mode(&mut self) -> Mode {
        *self.mode.get_or_insert_with(mode)
    }

    pub fn enabled(&mut self) -> bool {
        self.mode() != Mode::Off && !self.disabled
    }

    pub fn note_upscale(&mut self, pass: &baremetal_backend::resources::UpscalePass<Rc<Texture>>) {
        if !self.enabled() {
            return;
        }
        self.prev_upscale = self.upscale.take();
        self.upscale = Some(UpscaleBindings {
            color: Rc::clone(&pass.color),
            depth: Rc::clone(&pass.depth),
            motion: Rc::clone(&pass.motion),
            jitter: pass.jitter,
            reset: pass.reset,
        });
    }

    pub fn note_real_presented(&mut self, ready: Instant, presented: Instant) {
        if let Some(prev_ready) = self.previous_real_ready {
            self.interval = presented
                .checked_duration_since(self.previous_real_present.unwrap_or(prev_ready))
                .or_else(|| ready.checked_duration_since(prev_ready));
        }
        self.previous_real_ready = Some(ready);
        self.previous_real_present = Some(presented);
        self.mid_shown = false;
        self.mid_texture = None;
        self.real_deadline = None;
    }

    pub fn note_present_color(&mut self, color: Retained<RawTexture>) {
        if self.enabled() {
            self.prev_present = Some(color);
        }
    }

    pub fn begin_present(
        &mut self,
        metal: &Metal,
        queue: &Queue,
        ready: Instant,
        first_color: &RawTexture,
    ) -> Option<PresentPhase> {
        if !self.enabled() {
            return None;
        }
        if self.mid_shown {
            if let Some(deadline) = self.real_deadline {
                let cap = self.interval.unwrap_or(Duration::from_millis(50)) / 2;
                let wait = pace::sleep_until(Instant::now(), deadline, cap);
                if !wait.is_zero() {
                    std::thread::sleep(wait);
                }
            }
            return Some(PresentPhase::Real);
        }
        let Some(prev_present_at) = self.previous_real_present else {
            return Some(PresentPhase::Real);
        };
        let interval = self.interval.unwrap_or(Duration::from_millis(32));
        let sample = pace::Sample {
            previous_real_present: prev_present_at,
            real_ready: ready,
            interval,
        };
        match pace::plan(sample) {
            pace::Decision::RealOnly => {
                frame_time::count(Metric::InterpSkipped, 1);
                Some(PresentPhase::Real)
            }
            pace::Decision::Pair { .. } => {
                let _t = Timer::new(Metric::Interp);
                match self.encode_mid(metal, queue, first_color, interval) {
                    Ok(tex) => {
                        self.mid_shown = true;
                        self.mid_texture = Some(tex);
                        // Space real by half the measured interval after this mid present.
                        self.real_deadline = Some(Instant::now() + interval / 2);
                        frame_time::count(Metric::InterpPresented, 1);
                        Some(PresentPhase::Mid)
                    }
                    Err(reason) => {
                        frame_time::count(Metric::InterpSkipped, 1);
                        self.fail_closed_once(&reason);
                        Some(PresentPhase::Real)
                    }
                }
            }
        }
    }

    pub fn take_mid_texture(&mut self) -> Option<Retained<RawTexture>> {
        self.mid_texture.clone()
    }

    fn fail_closed_once(&mut self, reason: &str) {
        let fatal = reason.contains("could not create") || reason.contains("unavailable");
        if fatal && !self.creation_logged {
            self.creation_logged = true;
            self.disabled = true;
            tracing::warn!(%reason, "BAREMETAL_INTERP: interpolator unavailable; presenting normally");
        }
    }

    fn encode_mid(
        &mut self,
        metal: &Metal,
        queue: &Queue,
        present_color: &RawTexture,
        interval: Duration,
    ) -> Result<Retained<RawTexture>, String> {
        let mode = self.mode();
        let use_metalfx =
            mode == Mode::MetalFx && self.prev_upscale.is_some() && self.upscale.is_some();
        if use_metalfx {
            self.encode_metalfx(metal, queue, interval)
        } else if mode == Mode::Blend || mode == Mode::MetalFx {
            self.encode_blend_mid(metal, queue, present_color)
        } else {
            Err("interp off".into())
        }
    }

    fn encode_metalfx(
        &mut self,
        metal: &Metal,
        queue: &Queue,
        interval: Duration,
    ) -> Result<Retained<RawTexture>, String> {
        let (prev, cur) = match (&self.prev_upscale, &self.upscale) {
            (Some(p), Some(c)) => (p.clone(), c.clone()),
            _ => return Err("no upscale bindings".into()),
        };
        let desc = InterpolationDesc {
            size: [cur.color.tex.width(), cur.color.tex.height()],
            color: cur.color.tex.pixelFormat(),
            depth: cur.depth.tex.pixelFormat(),
            motion: cur.motion.tex.pixelFormat(),
        };
        if self.fx.as_ref().is_some_and(|f| {
            f.desc.size != desc.size
                || f.desc.color != desc.color
                || f.desc.depth != desc.depth
                || f.desc.motion != desc.motion
        }) {
            self.fx = None;
            self.fx_output = None;
        }
        if self.fx.is_none() {
            match FrameInterpolator::create(&queue.0, desc) {
                Ok(Some(fx)) => {
                    let out = private_color(metal, desc.size, desc.color, fx.usage()[3])?;
                    self.fx_output = Some(out);
                    self.fx = Some(fx);
                    tracing::info!("BAREMETAL_INTERP: MetalFX frame interpolator ready");
                }
                Ok(None) => {
                    self.fail_closed_once("unavailable");
                    return Err("MetalFX frame interpolation unavailable".into());
                }
                Err(e) => {
                    self.fail_closed_once(e);
                    return Err(e.into());
                }
            }
        }
        let output = self
            .fx_output
            .as_ref()
            .ok_or("no interpolator output")?
            .clone();
        let fx = self.fx.as_mut().ok_or("no interpolator")?;
        let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
        let frame = InterpolationFrame {
            previous: &prev.color.tex,
            current: &cur.color.tex,
            depth: &cur.depth.tex,
            motion: &cur.motion.tex,
            output: &output,
            motion_scale: [1.0, 1.0],
            near: DEFAULT_NEAR,
            far: DEFAULT_FAR,
            vertical_fov_degrees: DEFAULT_FOV_DEG,
            depth_reversed: true,
            jitter: cur.jitter,
            reset_history: cur.reset || prev.reset,
            delta_secs: interval.as_secs_f32().max(1e-4),
        };
        // SAFETY: no encoder open; output is distinct private storage.
        unsafe { fx.encode(&cb, &frame) }.map_err(|e| e.to_string())?;
        cb.commit();
        Ok(output)
    }

    fn encode_blend_mid(
        &mut self,
        metal: &Metal,
        queue: &Queue,
        present_color: &RawTexture,
    ) -> Result<Retained<RawTexture>, String> {
        let Some(prev) = self.prev_present.as_ref() else {
            return Err("no previous present colour".into());
        };
        let size = [present_color.width(), present_color.height()];
        let format = present_color.pixelFormat();
        let output = match &self.blend_output {
            Some(o) if [o.width(), o.height()] == size && o.pixelFormat() == format => o.clone(),
            _ => {
                let o = private_color(
                    metal,
                    size,
                    format,
                    MTLTextureUsage::ShaderWrite | MTLTextureUsage::ShaderRead,
                )?;
                self.blend_output = Some(o.clone());
                o
            }
        };
        let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
        encode_blend_sample(metal, &cb, prev, present_color, &output)?;
        cb.commit();
        Ok(output)
    }
}

fn private_color(
    metal: &Metal,
    [w, h]: [usize; 2],
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<Retained<RawTexture>, String> {
    // SAFETY: plain 2D descriptor; Metal validates at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage | MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
    metal
        .dev
        .newTextureWithDescriptor(&td)
        .ok_or_else(|| "no interp output texture".into())
}

static SAID: Once = Once::new();

pub fn log_enabled() {
    let m = mode();
    if m != Mode::Off {
        SAID.call_once(|| tracing::info!(?m, "BAREMETAL_INTERP enabled"));
    }
}

#[cfg(test)]
#[path = "metalfx_interpolation_tests.rs"]
mod tests;
