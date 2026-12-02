//! Present: the title's back buffer into the next drawable of a `CAMetalLayer` the app owns.
//!
//! The app creates the layer (a window's view layer, or [`Metal::create_layer`] for one that is
//! shown by something else, or by nothing, in tests) and hands it over by its address
//! ([`Metal::create_surface`]); the backend draws the title's texture over the drawable with a
//! full-screen triangle, so that any size and channel order (the title's RGBA, the layer's BGRA) works,
//! and presents it after the work already submitted to the queue.

use crate::metal::{Metal, Queue};
use crate::frame_time::{Metric, Timer};
use crate::gfx::Texture;
use crate::resources::{PresentBackend};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceITUR_2100_PQ};
use objc2_foundation::NSSize as CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::cell::RefCell;
use std::collections::HashMap;

/// Draws a texture over the whole target. Compiled by Metal's own compiler at run time (this is
/// the one shader of the backend that is not converted DXIL).
const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out present_vertex(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 present_fragment(Out in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return source.sample(s, in.uv);
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// Whether the window showing the surfaces is miniaturised (its event loop says,
/// [`set_window_hidden`]). macOS then hands out few drawables or none, and a present that waited
/// for one held the title's presents back until the title stopped (#333). A hidden window's
/// presents count as shown with nothing drawn, as a headless run's do. Occlusion alone is not
/// used: AppKit can clear the Visible bit while the window is still on screen.
static HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the presents whether their window can be seen (see [`HIDDEN`]).
pub fn set_window_hidden(hidden: bool) {
    if HIDDEN.swap(hidden, std::sync::atomic::Ordering::Relaxed) != hidden {
        tracing::info!(hidden, "present: the window's visibility changed");
    }
}

// CAMetalLayer supports drawable acquisition on a background rendering thread. Only the
// worker calls nextDrawable; ownership of each retained drawable crosses the channel once.
struct AcquisitionLayer(Retained<CAMetalLayer>);
// SAFETY: the retained layer is used only for thread-safe drawable acquisition on the worker.
unsafe impl Send for AcquisitionLayer {}
struct Drawable(Retained<ProtocolObject<dyn CAMetalDrawable>>);
// SAFETY: Metal drawables may cross rendering threads; the channel transfers ownership.
unsafe impl Send for Drawable {}

impl AcquisitionLayer {
    fn next(&self) -> Option<Drawable> {
        let _drawable = Timer::new(Metric::Drawable);
        self.0.nextDrawable().map(Drawable)
    }
}

/// R10G10B10A2 carries display-encoded PQ when HDR reporting is enabled.
fn hdr_source(enabled: bool, format: MTLPixelFormat) -> bool {
    enabled && format == MTLPixelFormat::RGB10A2Unorm
}

fn reporting_hdr() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_REPORT_HDR").as_deref() == Ok("1"))
}

/// `VICTORY_PRESENT_PACING`: off (default), `30` (1/30 s min duration + display sync), `vsync`, `check`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresentPacing {
    Off,
    Fps30,
    Vsync,
    Check,
}

pub const PRESENT_PACE_30_HZ: f64 = 1.0 / 30.0;

pub fn parse_present_pacing(raw: Option<&str>) -> PresentPacing {
    match raw.map(str::trim).unwrap_or("") {
        "" | "0" | "off" | "Off" | "OFF" => PresentPacing::Off,
        "30" | "fps30" | "FPS30" => PresentPacing::Fps30,
        "vsync" | "Vsync" | "VSYNC" => PresentPacing::Vsync,
        "check" | "Check" | "CHECK" => PresentPacing::Check,
        other => {
            tracing::warn!(other, "VICTORY_PRESENT_PACING: unknown mode, using off");
            PresentPacing::Off
        }
    }
}

fn present_pacing() -> PresentPacing {
    static MODE: std::sync::OnceLock<PresentPacing> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_present_pacing(std::env::var("VICTORY_PRESENT_PACING").ok().as_deref()))
}

/// Live schedule: `check` matches Off so the on-screen path stays unchanged.
pub fn present_schedule(mode: PresentPacing) -> PresentSchedule {
    match mode {
        PresentPacing::Off | PresentPacing::Check | PresentPacing::Vsync => PresentSchedule::Plain,
        PresentPacing::Fps30 => PresentSchedule::AfterMinimum(PRESENT_PACE_30_HZ),
    }
}

pub fn present_display_sync(mode: PresentPacing) -> bool {
    matches!(mode, PresentPacing::Fps30 | PresentPacing::Vsync)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresentSchedule {
    Plain,
    AfterMinimum(f64),
}

fn present_drawable(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    schedule: PresentSchedule,
) {
    let drawable = ProtocolObject::from_ref(drawable);
    match schedule {
        PresentSchedule::Plain => cb.presentDrawable(drawable),
        PresentSchedule::AfterMinimum(secs) => {
            cb.presentDrawable_afterMinimumDuration(drawable, secs)
        }
    }
}

/// Apple's direct PQ presentation path: preserve encoded values in a 10-bit
/// drawable and let Core Animation interpret their BT.2020 primaries and PQ transfer.
fn enable_hdr(layer: &CAMetalLayer) -> Result<(), String> {
    // SAFETY: Core Graphics' immutable system color-space name (macOS 10.15+).
    let colorspace = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceITUR_2100_PQ }))
        .ok_or("PQ/BT.2020 color space unavailable")?;
    layer.setPixelFormat(MTLPixelFormat::BGR10A2Unorm);
    layer.setColorspace(Some(&colorspace));
    layer.setWantsExtendedDynamicRangeContent(true);
    Ok(())
}

/// A `CAMetalLayer` presented to.
pub struct Surface {
    acquisition: std::sync::mpsc::Sender<bool>,
    drawables: std::sync::mpsc::Receiver<Result<(bool, Option<Drawable>), String>>,
    acquiring: std::cell::Cell<bool>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The copy pipeline for each drawable format seen, and whether it blends.
    pipelines: RefCell<HashMap<(usize, bool), Pipeline>>,
    /// Drawable texture of the last present (invalid for CPU after `presentDrawable`).
    last: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    /// Shared-buffer copy of that drawable, filled in the present CB before `presentDrawable`.
    last_readback: RefCell<Option<StagedReadback>>,
    /// Frames presented.
    frames: std::cell::Cell<u64>,
    /// `VICTORY_COUNT_GREEN` state: pixel probes of frames the GPU has not finished, and pacing.
    green: RefCell<GreenCount>,
    spatial_out: RefCell<Option<SpatialOut>>,
    spatial_check: RefCell<Option<SpatialOut>>,
}

struct SpatialOut {
    width: usize,
    height: usize,
    format: MTLPixelFormat,
    tex: Retained<ProtocolObject<dyn MTLTexture>>,
}

struct StagedReadback {
    width: usize,
    height: usize,
    format: MTLPixelFormat,
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

/// `VICTORY_COUNT_GREEN=1`: each presented frame has nine pixels (a 3 by 3 grid at a quarter, a
/// half and three quarters of its size) copied out after it is drawn, and is counted green when
/// most are pure green (what a YCbCr-to-RGB pass makes of zero planes: a movie frame sampled
/// blank). Once a second stderr gets a `present pacing` line: presents, the longest gap between
/// two, and the green frames in that second and so far. Costs one small blit per frame.
fn counting_green() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COUNT_GREEN").is_some())
}

type Probe = (Retained<ProtocolObject<dyn MTLCommandBuffer>>, Retained<ProtocolObject<dyn MTLBuffer>>, bool);

#[derive(Default)]
struct GreenCount {
    probes: std::collections::VecDeque<Probe>,
    start: Option<std::time::Instant>,
    second: u64,
    last: Option<std::time::Instant>,
    presents: u32,
    longest: std::time::Duration,
    green: u32,
    partly: u32,
    total: u64,
}

/// Whether nine probed pixels (`r, g, b, a` or `b, g, r, a`) are a green frame (five or more pure
/// green), and how many of them are.
pub(crate) fn green_pixels(px: &[u8], bgra: bool) -> (bool, usize) {
    let n = px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| {
            let (r, g, b) = if bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
            g >= 64 && r < 32 && b < 32
        })
        .count();
    (n >= 5, n)
}

impl GreenCount {
    /// A frame was presented: pacing, and the probes the GPU finished.
    fn presented(&mut self) {
        let now = std::time::Instant::now();
        let start = *self.start.get_or_insert(now);
        if let Some(last) = self.last.replace(now) {
            self.longest = self.longest.max(now - last);
        }
        self.presents += 1;
        while let Some((cb, _, _)) = self.probes.front() {
            let status = cb.status();
            if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
                break;
            }
            let Some((_, buf, bgra)) = self.probes.pop_front() else { break };
            if status == MTLCommandBufferStatus::Completed {
                // SAFETY: the buffer holds the 36 bytes the finished blit wrote.
                let px = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), 36) };
                match green_pixels(px, bgra) {
                    (true, _) => self.green += 1,
                    (false, n) if n > 0 => self.partly += 1,
                    _ => {}
                }
            }
        }
        let second = (now - start).as_secs();
        if second != self.second {
            self.total += u64::from(self.green);
            eprintln!(
                "present pacing t={} presents={} longest_ms={:.1} green={} partly_green={} green_total={}",
                self.second, self.presents, self.longest.as_secs_f64() * 1e3, self.green, self.partly, self.total
            );
            *self = GreenCount { probes: std::mem::take(&mut self.probes), start: self.start, second, last: self.last, total: self.total, ..Default::default() };
        }
    }
}

impl Surface {
    pub fn frames(&self) -> u64 {
        self.frames.get()
    }

    /// Last present as BGRA8 from the staged shared copy (sRGB/10-bit converted).
    pub fn read_last(&self) -> Option<(usize, usize, Vec<u8>)> {
        let staged = self.last_readback.borrow();
        let s = staged.as_ref()?;
        s.cb.waitUntilCompleted();
        let kind = readback_kind(s.format)?;
        let bytes = s.width * s.height * 4;
        // SAFETY: shared buffer of `bytes` filled by the present CB blit.
        let raw = unsafe { std::slice::from_raw_parts(s.buf.contents().as_ptr().cast::<u8>(), bytes) };
        Some((s.width, s.height, convert_raw_to_bgra8(raw, kind)))
    }

    /// The last presented drawable's texture (not for CPU read after present).
    pub fn last_texture(&self) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.last.borrow().clone()
    }
}

/// A layer made by [`Metal::create_layer`]: its address is what [`Metal::create_surface`] takes,
/// and what an app puts into a view (`NSView.layer`).
pub struct Layer(pub Retained<CAMetalLayer>);

impl Layer {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        Retained::as_ptr(&self.0).cast_mut().cast()
    }
}

impl Metal {
    /// Layer: `width`×`height` BGRA drawables, readable. Display sync follows `VICTORY_PRESENT_PACING`.
    pub fn create_layer(&self, width: usize, height: usize) -> Layer {
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.dev));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });
        // Off (default): sync false so a slow frame does not pace nextDrawable on the worker.
        layer.setDisplaySyncEnabled(present_display_sync(present_pacing()));
        Layer(layer)
    }
}

fn pipeline(
    m: &Metal,
    surface: &Surface,
    format: MTLPixelFormat,
    blend: bool,
) -> Result<Pipeline, String> {
    if let Some(p) = surface.pipelines.borrow().get(&(format.0, blend)) {
        return Ok(p.clone());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let name = |s: &str| NSString::from_str(s);
    d.setVertexFunction(surface.library.newFunctionWithName(&name("present_vertex")).as_deref());
    d.setFragmentFunction(
        surface
            .library
            .newFunctionWithName(&name("present_fragment"))
            .as_deref(),
    );
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
    a.setPixelFormat(format);
    if blend {
        // Straight alpha: an overlay plane over the planes under it.
        a.setBlendingEnabled(true);
        a.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        a.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        a.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        a.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }
    let p = m
        .dev
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| e.localizedDescription().to_string())?;
    surface.pipelines.borrow_mut().insert((format.0, blend), p.clone());
    Ok(p)
}

impl PresentBackend for Metal {
    type Surface = Surface;

    fn create_surface(&self, layer: *mut std::ffi::c_void) -> Result<Surface, String> {
        // SAFETY: the caller passes a live CAMetalLayer (retained here).
        let layer = unsafe { Retained::retain(layer.cast::<CAMetalLayer>()) }
            .ok_or("a null CAMetalLayer")?;
        if layer.device().is_none() {
            layer.setDevice(Some(&self.dev));
        }
        // Drawn into, so the layer cannot be frame-buffer only for reading back; presenting
        // works either way.
        let library = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let (acquisition, requests) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::sync_channel(1);
        let layer = AcquisitionLayer(layer);
        std::thread::Builder::new().name("victory drawables".into()).spawn(move || {
            victory_platform::thread::apply_named_host_role("victory drawables");
            let sdr_format = layer.0.pixelFormat();
            let sdr_colorspace = layer.0.colorspace();
            let sdr_extended = layer.0.wantsExtendedDynamicRangeContent();
            let mut hdr = false;
            while let Ok(wanted) = requests.recv() {
                let drawable = objc2::rc::autoreleasepool(|_| {
                    // Serialized with nextDrawable: no drawable is acquired with
                    // a half-updated format/color space, including SDR/HDR transitions.
                    if wanted != hdr {
                        if wanted {
                            enable_hdr(&layer.0)?;
                        } else {
                            layer.0.setPixelFormat(sdr_format);
                            layer.0.setColorspace(sdr_colorspace.as_deref());
                            layer.0.setWantsExtendedDynamicRangeContent(sdr_extended);
                        }
                        hdr = wanted;
                        tracing::info!(hdr, "Metal presentation color mode changed");
                    }
                    Ok((hdr, layer.next()))
                });
                if results.send(drawable).is_err() {
                    break;
                }
            }
        }).map_err(|e| e.to_string())?;
        Ok(Surface {
            acquisition,
            drawables,
            acquiring: std::cell::Cell::new(false),
            library,
            pipelines: RefCell::default(),
            last: RefCell::default(),
            last_readback: RefCell::default(),
            frames: Default::default(),
            green: Default::default(),
            spatial_out: RefCell::default(),
            spatial_check: RefCell::default(),
        })
    }

    fn present(
        &self,
        queue: &Queue,
        surface: &Surface,
        sources: &[&Texture],
    ) -> Result<(), String> {
        // Standalone backend callers may block, but an unavailable drawable must not keep
        // them here forever. The title pump uses try_present instead and never sleeps.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if self.try_present(queue, surface, sources)? {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err("timed out waiting for a drawable".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn try_present(&self, queue: &Queue, surface: &Surface, sources: &[&Texture]) -> Result<bool, String> {
        let Some(first) = sources.first() else { return Err("nothing to present".into()) };
        // Miniaturised: count as shown with nothing drawn. Drain a pending drawable if it has
        // arrived; never wait on one (#333 held the title when nextDrawable stalled).
        if HIDDEN.load(std::sync::atomic::Ordering::Relaxed) {
            if surface.acquiring.get() {
                match surface.drawables.try_recv() {
                    Ok(result) => {
                        surface.acquiring.set(false);
                        let _ = result;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                    Err(_) => return Err("drawable worker stopped".into()),
                }
            }
            surface.frames.set(surface.frames.get() + 1);
            self.present_frames.set(self.present_frames.get() + 1);
            self.flush_deferred_residency(false);
            if counting_green() {
                surface.green.borrow_mut().presented();
            }
            return Ok(true);
        }
        let hdr = hdr_source(reporting_hdr(), first.view_without_srgb(self).pixelFormat());
        if !surface.acquiring.replace(true) {
            surface.acquisition.send(hdr).map_err(|_| "drawable worker stopped")?;
        }
        let drawable = match surface.drawables.try_recv() {
            Ok(result) => {
                surface.acquiring.set(false);
                let (acquired_hdr, drawable) = result?;
                if acquired_hdr != hdr {
                    // The source changed while acquisition was pending. Drop the stale
                    // drawable; the next poll requests the source's current color mode.
                    return Ok(false);
                }
                drawable.ok_or("no drawable")?.0
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(false),
            Err(_) => return Err("drawable worker stopped".into()),
        };
        objc2::rc::autoreleasepool(|_| {
            let target = drawable.texture();
            // An sRGB source is shown as the bytes it holds when the layer is not sRGB (the title's
            // swap chain holds display values).
            let src = first.view_without_srgb(self);
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            let picture = spatial_present_source(self, surface, &cb, &src, &target)?;
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: colour attachment 0 always exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&target));
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::Store);
            let e = cb
                .renderCommandEncoderWithDescriptor(&pass)
                .ok_or("no render encoder")?;
            for (i, source) in sources.iter().enumerate() {
                let view = if i == 0 {
                    picture.clone()
                } else {
                    source.view_without_srgb(self)
                };
                let state = pipeline(self, surface, target.pixelFormat(), i > 0)?;
                e.setRenderPipelineState(&state);
                // SAFETY: slot 0 of the fragment stage takes the source texture.
                unsafe { e.setFragmentTexture_atIndex(Some(&view), 0) };
                // SAFETY: three vertices, no buffers.
                unsafe {
                    e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3)
                };
            }
            e.endEncoding();
            let probe = if counting_green() { probe_pixels(self, &cb, &picture) } else { None };
            // Stage before presentDrawable when a dump may read it (CA owns the drawable after).
            let (rw, rh, rfmt) = (target.width(), target.height(), target.pixelFormat());
            let staged = if staging_readback() {
                stage_drawable(self, &cb, &target)
            } else {
                None
            };
            present_drawable(&cb, &drawable, present_schedule(present_pacing()));
            cb.commit();
            self.present_frames.set(self.present_frames.get() + 1);
            self.flush_deferred_residency(false);
            if counting_green() {
                let mut g = surface.green.borrow_mut();
                if let Some((buf, bgra)) = probe {
                    g.probes.push_back((cb.clone(), buf, bgra));
                }
                g.presented();
            }
            *surface.last_readback.borrow_mut() = staged.map(|buf| StagedReadback {
                width: rw,
                height: rh,
                format: rfmt,
                buf,
                cb: cb.clone(),
            });
            *surface.last.borrow_mut() = Some(target);
            surface.frames.set(surface.frames.get() + 1);
            Ok(true)
        })
    }
}

/// `VICTORY_METALFX` present hook: spatial upscale or check-mode side encode; fail → bilinear.
fn spatial_present_source(
    metal: &Metal,
    surface: &Surface,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &Retained<ProtocolObject<dyn MTLTexture>>,
    target: &ProtocolObject<dyn MTLTexture>,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    let mode = crate::metalfx::present_scale();
    if matches!(mode, crate::metalfx::PresentScale::Off) || crate::metalfx::spatial_disabled() {
        return Ok(src.clone());
    }
    let (iw, ih) = (src.width(), src.height());
    let (ow, oh) = (target.width(), target.height());
    if iw == 0 || ih == 0 || (iw >= ow && ih >= oh) {
        return Ok(src.clone());
    }
    let color_fmt = src.pixelFormat();
    let out_fmt = target.pixelFormat();
    if let Err(why) = crate::metalfx::spatial_ensure(
        &metal.dev,
        color_fmt,
        out_fmt,
        [iw as u32, ih as u32],
        [ow as u32, oh as u32],
    ) {
        tracing::debug!(error = %why, "VICTORY_METALFX: using bilinear present");
        return Ok(src.clone());
    }
    let Some((_color_usage, out_usage)) = crate::metalfx::spatial_texture_usage() else {
        return Ok(src.clone());
    };
    let out = ensure_spatial_tex(&surface.spatial_out, &metal.dev, ow, oh, out_fmt, out_usage)?;
    if let Err(why) = crate::metalfx::spatial_encode(cb, src, &out) {
        tracing::warn!(error = %why, "VICTORY_METALFX: spatial encode failed; bilinear present");
        return Ok(src.clone());
    }
    if matches!(mode, crate::metalfx::PresentScale::Check { .. }) {
        let check = ensure_spatial_tex(
            &surface.spatial_check,
            &metal.dev,
            ow,
            oh,
            out_fmt,
            MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderWrite,
        )?;
        blit_fullscreen(metal, surface, cb, src, &check)?;
        let (sw, sh) = (out.width(), out.height());
        let (cw, ch) = (check.width(), check.height());
        if (sw, sh) != (cw, ch) || (sw, sh) != (ow, oh) {
            let why = format!("spatial check size mismatch out={sw}x{sh} check={cw}x{ch} drawable={ow}x{oh}");
            tracing::warn!(error = %why, "VICTORY_METALFX=check: size difference; bilinear present");
            return Ok(src.clone());
        }
        static CHECKED: std::sync::Once = std::sync::Once::new();
        CHECKED.call_once(|| {
            tracing::info!(
                input = %format!("{iw}x{ih}"),
                output = %format!("{ow}x{oh}"),
                "VICTORY_METALFX=check: spatial scaler sizes match; live present stays bilinear"
            );
        });
        return Ok(src.clone());
    }
    Ok(out)
}

fn ensure_spatial_tex(
    slot: &RefCell<Option<SpatialOut>>,
    device: &ProtocolObject<dyn MTLDevice>,
    width: usize,
    height: usize,
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    {
        let borrow = slot.borrow();
        if let Some(s) = borrow.as_ref()
            && s.width == width
            && s.height == height
            && s.format == format
        {
            return Ok(s.tex.clone());
        }
    }
    let td = MTLTextureDescriptor::new();
    td.setTextureType(MTLTextureType::Type2D);
    td.setPixelFormat(format);
    // SAFETY: size properties on a fresh descriptor.
    unsafe {
        td.setWidth(width);
        td.setHeight(height);
    }
    td.setUsage(usage | MTLTextureUsage::ShaderRead);
    td.setStorageMode(MTLStorageMode::Private);
    let tex = device
        .newTextureWithDescriptor(&td)
        .ok_or("VICTORY_METALFX: no spatial output texture")?;
    *slot.borrow_mut() = Some(SpatialOut {
        width,
        height,
        format,
        tex: tex.clone(),
    });
    Ok(tex)
}

fn blit_fullscreen(
    metal: &Metal,
    surface: &Surface,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    a.setTexture(Some(dst));
    a.setLoadAction(MTLLoadAction::DontCare);
    a.setStoreAction(MTLStoreAction::Store);
    let e = cb
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or("VICTORY_METALFX: no check encoder")?;
    let state = pipeline(metal, surface, dst.pixelFormat(), false)?;
    e.setRenderPipelineState(&state);
    // SAFETY: fragment slot 0.
    unsafe { e.setFragmentTexture_atIndex(Some(src), 0) };
    // SAFETY: fullscreen triangle.
    unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
    e.endEncoding();
    Ok(())
}

/// Full-frame staging blit: on for FRAME_DUMP / TRACE_RUN_PRESENT, or always in tests (cfg).
fn staging_readback() -> bool {
    #[cfg(test)]
    {
        return true;
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_FRAME_DUMP").is_some()
                || std::env::var_os("VICTORY_TRACE_RUN_PRESENT").is_some()
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadbackKind {
    Bgra8,
    Rgba8,
    Bgr10A2,
    Rgb10A2,
}

fn readback_kind(format: MTLPixelFormat) -> Option<ReadbackKind> {
    match format {
        MTLPixelFormat::BGRA8Unorm | MTLPixelFormat::BGRA8Unorm_sRGB => Some(ReadbackKind::Bgra8),
        MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::RGBA8Unorm_sRGB => Some(ReadbackKind::Rgba8),
        MTLPixelFormat::BGR10A2Unorm => Some(ReadbackKind::Bgr10A2),
        MTLPixelFormat::RGB10A2Unorm => Some(ReadbackKind::Rgb10A2),
        _ => None,
    }
}

pub(crate) fn tone_map_10(v: u32) -> u8 {
    let x = (v & 0x3ff) as f32 / 1023.0;
    ((x / (1.0 + x)).sqrt() * 255.0) as u8
}

pub(crate) fn unpack_10a2_bgra(word: u32, bgr: bool) -> [u8; 4] {
    let (c0, c1, c2) = (word & 0x3ff, (word >> 10) & 0x3ff, (word >> 20) & 0x3ff);
    let a = (((word >> 30) & 0x3) * 85) as u8; // 0,1,2,3 → 0,85,170,255
    let (b, g, r) = if bgr {
        (tone_map_10(c0), tone_map_10(c1), tone_map_10(c2))
    } else {
        (tone_map_10(c2), tone_map_10(c1), tone_map_10(c0))
    };
    [b, g, r, a]
}

fn convert_raw_to_bgra8(raw: &[u8], kind: ReadbackKind) -> Vec<u8> {
    match kind {
        ReadbackKind::Bgra8 => raw.to_vec(),
        ReadbackKind::Rgba8 => raw
            .chunks_exact(4)
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect(),
        ReadbackKind::Bgr10A2 | ReadbackKind::Rgb10A2 => {
            let bgr = kind == ReadbackKind::Bgr10A2;
            raw.chunks_exact(4)
                .flat_map(|p| unpack_10a2_bgra(u32::from_le_bytes([p[0], p[1], p[2], p[3]]), bgr))
                .collect()
        }
    }
}

/// Blit drawable → shared buffer in `cb` (call before `presentDrawable`).
fn stage_drawable(
    m: &Metal,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    t: &ProtocolObject<dyn MTLTexture>,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    let format = t.pixelFormat();
    static SEEN: std::sync::OnceLock<std::sync::atomic::AtomicUsize> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| std::sync::atomic::AtomicUsize::new(usize::MAX));
    let prev = seen.swap(format.0, std::sync::atomic::Ordering::Relaxed);
    if prev != format.0 {
        tracing::info!(format = format.0, "present readback: drawable format");
    }
    if readback_kind(format).is_none() {
        if prev != format.0 {
            tracing::warn!(
                format = format.0,
                "present readback: unsupported drawable format (need 8-bit BGRA/RGBA or 10-bit A2)"
            );
        }
        return None;
    }
    let (w, h) = (t.width(), t.height());
    if w == 0 || h == 0 || w.saturating_mul(h) > 16 << 20 {
        return None;
    }
    let bytes = w * h * 4;
    let buf = m.dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)?;
    let blit = cb.blitCommandEncoder()?;
    // SAFETY: whole level-0 into `bytes` of shared storage, row pitch w*4.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            t,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: w, height: h, depth: 1 },
            &buf,
            0,
            w * 4,
            bytes,
        );
    }
    blit.endEncoding();
    Some(buf)
}

/// Copies the nine probe pixels of `src` (8-bit RGBA or BGRA) into a new shared buffer, in `cb`.
fn probe_pixels(
    m: &Metal,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, bool)> {
    let bgra = match src.pixelFormat() {
        MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::RGBA8Unorm_sRGB => false,
        MTLPixelFormat::BGRA8Unorm | MTLPixelFormat::BGRA8Unorm_sRGB => true,
        _ => return None,
    };
    let buf = m.dev.newBufferWithLength_options(36, MTLResourceOptions::StorageModeShared)?;
    let blit = cb.blitCommandEncoder()?;
    let (w, h) = (src.width(), src.height());
    for (i, (fy, fx)) in [1, 2, 3].iter().flat_map(|y| [1, 2, 3].map(|x| (*y, x))).enumerate() {
        // SAFETY: a 1 by 1 region inside the texture into 4 bytes inside the 36-byte buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                src, 0, 0,
                MTLOrigin { x: w * fx / 4, y: h * fy / 4, z: 0 },
                MTLSize { width: 1, height: 1, depth: 1 },
                &buf, i * 4, 4, 4,
            )
        };
    }
    blit.endEncoding();
    Some((buf, bgra))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};

    #[test]
    fn present_pacing_parse_and_check_matches_off() {
        assert_eq!(parse_present_pacing(None), PresentPacing::Off);
        assert_eq!(parse_present_pacing(Some("")), PresentPacing::Off);
        assert_eq!(parse_present_pacing(Some("off")), PresentPacing::Off);
        assert_eq!(parse_present_pacing(Some("30")), PresentPacing::Fps30);
        assert_eq!(parse_present_pacing(Some("fps30")), PresentPacing::Fps30);
        assert_eq!(parse_present_pacing(Some("vsync")), PresentPacing::Vsync);
        assert_eq!(parse_present_pacing(Some("check")), PresentPacing::Check);
        assert_eq!(parse_present_pacing(Some("nope")), PresentPacing::Off);
        assert_eq!(present_schedule(PresentPacing::Check), present_schedule(PresentPacing::Off));
        assert_eq!(present_schedule(PresentPacing::Off), PresentSchedule::Plain);
        assert_eq!(
            present_schedule(PresentPacing::Fps30),
            PresentSchedule::AfterMinimum(PRESENT_PACE_30_HZ)
        );
        assert!(!present_display_sync(PresentPacing::Off));
        assert!(!present_display_sync(PresentPacing::Check));
        assert!(present_display_sync(PresentPacing::Fps30));
        assert!(present_display_sync(PresentPacing::Vsync));
    }

    #[test]
    fn create_layer_defaults_match_audit() {
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        assert_eq!(layer.0.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        assert!(!layer.0.framebufferOnly());
        assert!(!layer.0.displaySyncEnabled());
        assert!(!layer.0.presentsWithTransaction());
        assert!(layer.0.allowsNextDrawableTimeout());
        assert_eq!(layer.0.maximumDrawableCount(), 3);
        // Colour space is whatever Core Animation defaulted; HDR path alone sets PQ explicitly.
        layer.0.setDisplaySyncEnabled(present_display_sync(PresentPacing::Fps30));
        assert!(layer.0.displaySyncEnabled());
    }

    #[test]
    fn paced_present_after_minimum_duration_commits() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        layer.0.setDisplaySyncEnabled(true);
        let queue = metal.create_queue().unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[0, 255, 0, 255].repeat(16), 16, 64);
        let drawable = layer.0.nextDrawable().expect("drawable");
        let target = drawable.texture();
        let pass = MTLRenderPassDescriptor::new();
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&target));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        let cb = queue.0.commandBuffer().unwrap();
        let lib = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .unwrap();
        let d = MTLRenderPipelineDescriptor::new();
        d.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("present_vertex")).as_deref());
        d.setFragmentFunction(
            lib.newFunctionWithName(&NSString::from_str("present_fragment"))
                .as_deref(),
        );
        let att = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
        att.setPixelFormat(target.pixelFormat());
        let state = metal.dev.newRenderPipelineStateWithDescriptor_error(&d).unwrap();
        let e = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
        e.setRenderPipelineState(&state);
        let src = picture.view_without_srgb(&metal);
        unsafe { e.setFragmentTexture_atIndex(Some(&src), 0) };
        unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        e.endEncoding();
        present_drawable(&cb, &*drawable, PresentSchedule::AfterMinimum(PRESENT_PACE_30_HZ));
        cb.commit();
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit(
                &queue,
                &Submission {
                    waits: &[],
                    dispatches: &[],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));
    }

    #[test]
    fn hdr_requires_opt_in_and_a_ten_bit_source() {
        assert!(hdr_source(true, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(false, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::BGRA8Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::RGBA16Float));
        let layer = CAMetalLayer::new();
        enable_hdr(&layer).unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGR10A2Unorm);
        assert!(layer.wantsExtendedDynamicRangeContent());
        let colorspace = layer.colorspace().unwrap();
        // SAFETY: Core Graphics' immutable system color-space name.
        let expected = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceITUR_2100_PQ })).unwrap();
        assert_eq!(
            CGColorSpace::name(Some(&colorspace)),
            CGColorSpace::name(Some(&expected))
        );
    }

    #[test]
    fn ten_bit_unpack_maps_full_scale_near_white() {
        assert_eq!(tone_map_10(0), 0);
        assert!(tone_map_10(1023) > 170); // Reinhard+sqrt of 1.0
        // BGR10A2 full white, opaque: B=G=R=1023, A=3
        let word = 0x3ff | (0x3ff << 10) | (0x3ff << 20) | (0x3 << 30);
        let px = unpack_10a2_bgra(word, true);
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
        assert_eq!(px[3], 255);
        assert!(px[0] > 170);
        // RGB10A2 pure red (R=1023 in low bits) → BGRA with high R
        let red = unpack_10a2_bgra(0x3ff | (0x3 << 30), false);
        assert!(red[2] > 170 && red[0] == 0 && red[1] == 0);
    }

    #[test]
    fn readback_accepts_srgb_and_ten_bit_kinds() {
        assert_eq!(readback_kind(MTLPixelFormat::BGRA8Unorm), Some(ReadbackKind::Bgra8));
        assert_eq!(readback_kind(MTLPixelFormat::BGRA8Unorm_sRGB), Some(ReadbackKind::Bgra8));
        assert_eq!(readback_kind(MTLPixelFormat::RGBA8Unorm_sRGB), Some(ReadbackKind::Rgba8));
        assert_eq!(readback_kind(MTLPixelFormat::BGR10A2Unorm), Some(ReadbackKind::Bgr10A2));
        assert_eq!(readback_kind(MTLPixelFormat::RGB10A2Unorm), Some(ReadbackKind::Rgb10A2));
        assert_eq!(readback_kind(MTLPixelFormat::RGBA16Float), None);
    }

    #[test]
    fn srgb_layer_solid_red_readback() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        layer.0.setPixelFormat(MTLPixelFormat::BGRA8Unorm_sRGB);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[255, 0, 0, 255].repeat(16), 16, 64);
        metal.present(&queue, &surface, &[&picture]).unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 1)] }).unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        let (w, h, bgra) = surface.read_last().unwrap();
        assert_eq!((w, h), (4, 4));
        assert_eq!(&bgra[..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn ten_bit_layer_solid_blue_readback() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        layer.0.setPixelFormat(MTLPixelFormat::BGR10A2Unorm);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[0, 0, 255, 255].repeat(16), 16, 64);
        metal.present(&queue, &surface, &[&picture]).unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 1)] }).unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        let (w, h, bgra) = surface.read_last().unwrap();
        assert_eq!((w, h), (4, 4));
        let px = &bgra[..4];
        assert!(px[0] > 100, "blue channel after tone-map, got {px:?}");
        assert!(px[1] < 40 && px[2] < 40, "G/R should stay low, got {px:?}");
    }

    #[test]
    fn zero_planes_through_ycbcr_count_as_green() {
        let green = [10u8, 135, 0, 255];
        let grey = [90u8, 90, 90, 255];
        let frame = |n: usize| -> Vec<u8> { (0..9).flat_map(|i| if i < n { green } else { grey }).collect() };
        assert_eq!(green_pixels(&frame(9), false), (true, 9));
        assert_eq!(green_pixels(&frame(4), false), (false, 4));
        assert_eq!(green_pixels(&frame(0), false), (false, 0));
        // BGRA order.
        let bgra: Vec<u8> = (0..9).flat_map(|_| [0u8, 135, 10, 255]).collect();
        assert_eq!(green_pixels(&bgra, true), (true, 9));
    }

    /// Two planes: the first (a smaller picture) scaled to the drawable, the second blended over
    /// it by its alpha: clear where alpha is 0, its own colour where alpha is 1.
    #[test]
    fn a_second_plane_is_blended_over_the_first_by_its_alpha() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[255, 0, 0, 255].repeat(4), 8, 16);
        // The overlay: transparent on the left half, opaque blue on the right half.
        let overlay = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let row: Vec<u8> = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 255, 255], [0, 0, 255, 255]].concat();
        metal.upload_texture(&overlay, 0, 0, &row.repeat(4), 16, 64);
        metal.present(&queue, &surface, &[&picture, &overlay]).unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 1)] }).unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        let (w, h, bgra) = surface.read_last().unwrap();
        assert_eq!((w, h), (4, 4));
        for y in 0..4 {
            let px = |x: usize| &bgra[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
            assert_eq!(px(0), [0, 0, 255, 255], "red picture at x 0, row {y}");
            assert_eq!(px(3), [255, 0, 0, 255], "blue overlay at x 3, row {y}");
        }
    }

    /// [`HIDDEN`] is the process's: the tests that present take turns.
    static PRESENTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_hidden_window_presents_without_a_drawable() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // A worker that never hands out a drawable, as macOS does for a minimised window.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (_results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        set_window_hidden(true);
        let shown = (0..3).map(|_| metal.try_present(&queue, &surface, &[&source])).collect::<Vec<_>>();
        set_window_hidden(false);
        assert_eq!(shown, vec![Ok(true), Ok(true), Ok(true)]);
        assert_eq!(surface.frames(), 3);
        // Seen again: the present waits for a drawable as before.
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 3);
    }

    #[test]
    fn a_hidden_window_does_not_wait_on_a_pending_drawable() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (_results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        // Mid-acquire when the window becomes hidden: must not hold the title.
        surface.acquiring.set(true);
        set_window_hidden(true);
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(true));
        assert!(surface.acquiring.get(), "still waiting to drain the late drawable");
        assert_eq!(surface.frames(), 1);
        set_window_hidden(false);
    }

    #[test]
    fn blocking_present_times_out_when_acquisition_never_returns() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // A connected acquisition worker that never produces a drawable. Disconnect after
        // four seconds as a test watchdog, so removing the deadline fails rather than hangs.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(4));
            drop(results);
        });
        let started = std::time::Instant::now();
        assert_eq!(metal.present(&queue, &surface, &[&source]).unwrap_err(), "timed out waiting for a drawable");
        assert!(started.elapsed() >= std::time::Duration::from_secs(2));
        assert_eq!(surface.frames(), 0);
    }
}
