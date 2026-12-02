//! Present: the title's back buffer into the next drawable of a `CAMetalLayer` the app owns.
//!
//! The app creates the layer (a window's view layer, or [`Metal::create_layer`] for one that is
//! shown by something else, or by nothing, in tests) and hands it over by its address
//! ([`Metal::create_surface`]); the backend draws the title's texture over the drawable with a
//! full-screen triangle, so that any size and channel order (the title's RGBA, the layer's BGRA) works,
//! and presents it after the work already submitted to the queue.

use crate::metal::{Metal, Queue};
use crate::frame_time::{self, Metric, Timer};
use crate::gfx::{Encoding, Texture};
use crate::resources::{PresentBackend};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::msg_send;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceITUR_2100_PQ};
use objc2_foundation::NSSize as CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::cell::RefCell;
use baremetal_core::fast_hash::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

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
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

#[derive(Default)]
struct GpuCadence {
    last: Option<(u64, f64)>,
    period: Option<f64>,
}

impl GpuCadence {
    fn record(&mut self, frame: u64, end: f64) {
        if !end.is_finite() || end <= 0.0 {
            return;
        }
        if let Some((previous_frame, previous_end)) = self.last {
            if frame <= previous_frame || end <= previous_end {
                return;
            }
            // Present blits mark the end of frames. Their spacing covers all work
            // between presents, rather than timing only the copy into the drawable.
            let elapsed = end - previous_end;
            self.period = if frame == previous_frame + 1 && elapsed < 1.0 {
                let sample = elapsed.clamp(1.0 / 240.0, 0.250);
                Some(self.period.map_or(sample, |period| period * 0.75 + sample * 0.25))
            } else {
                // Skip a hidden, failed or paused frame as a cadence sample.
                None
            };
        }
        self.last = Some((frame, end));
    }
}

#[derive(Default)]
enum Pacing {
    #[default]
    Off,
    Gpu(Arc<Mutex<GpuCadence>>),
    Complete {
        previous: RefCell<Option<CommandBuffer>>,
        deferred: std::cell::Cell<Option<Instant>>,
    },
}

impl Pacing {
    fn from_switch(value: &str) -> Self {
        match value.trim() {
            "gpu" => Self::Gpu(Default::default()),
            "complete" => Self::Complete { previous: Default::default(), deferred: Default::default() },
            _ => Self::Off,
        }
    }

    fn ready(&self) -> bool {
        let Self::Complete { previous, deferred } = self else { return true };
        let mut previous = previous.borrow_mut();
        if previous.as_ref().is_some_and(|cb| {
            !matches!(cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
        }) {
            let started = deferred.get().unwrap_or_else(Instant::now);
            deferred.set(Some(started));
            // Metal can fail to report a lost buffer. Keep the hold bounded.
            if started.elapsed() < std::time::Duration::from_secs(1) {
                return false;
            }
        }
        previous.take();
        if let Some(started) = deferred.take() {
            frame_time::count(Metric::PresentCompletionWait, started.elapsed().as_nanos() as u64);
        }
        true
    }
}

/// Whether the window showing the surfaces is minimised or wholly covered (its event loop says,
/// [`set_window_hidden`]). macOS then hands out few drawables or none, and a present that waited
/// for one held the title's presents back until the title stopped (#333). A hidden window's
/// presents count as shown with nothing drawn, as a headless run's do.
static HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const AWAITING_DRAWABLE: u8 = 1;
const DRAWABLE_PRESENTED: u8 = 2;
static FIRST_WINDOW_DRAWABLE: AtomicU8 = AtomicU8::new(0);

/// Arm the one-shot presentation flag for a windowed title before it starts.
pub fn watch_first_window_drawable() {
    FIRST_WINDOW_DRAWABLE.store(AWAITING_DRAWABLE, Ordering::Relaxed);
}

/// A drawable has reached the window. Hidden-window presents do not count.
pub fn first_window_drawable_presented() -> bool {
    FIRST_WINDOW_DRAWABLE.load(Ordering::Relaxed) == DRAWABLE_PRESENTED
}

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
    *ON.get_or_init(|| std::env::var("BAREMETAL_REPORT_HDR").as_deref() == Ok("1"))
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
    /// The texture of the last drawable presented, readable when the layer is not frame-buffer
    /// only (the tests read their pixels from it).
    last: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    /// Frames presented.
    frames: std::cell::Cell<u64>,
    pacing: Pacing,
    /// `BAREMETAL_COUNT_GREEN` state: pixel probes of frames the GPU has not finished, and pacing.
    green: RefCell<GreenCount>,
}

/// `BAREMETAL_COUNT_GREEN=1`: each presented frame has nine pixels (a 3 by 3 grid at a quarter, a
/// half and three quarters of its size) copied out after it is drawn, and is counted green when
/// most are pure green (what a YCbCr-to-RGB pass makes of zero planes: a movie frame sampled
/// blank). Once a second stderr gets a `present pacing` line: presents, the longest gap between
/// two, and the green frames in that second and so far. Costs one small blit per frame.
fn counting_green() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_COUNT_GREEN").is_some())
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

    /// The pixels of the last presented drawable (width, height, BGRA rows), read back from its
    /// texture: complete once the GPU has drawn the frame (a fence signalled after the present).
    /// HDR drawables return None; this diagnostic has no HDR-to-SDR tone mapper.
    pub fn read_last(&self) -> Option<(usize, usize, Vec<u8>)> {
        let t = self.last.borrow().clone()?;
        // This diagnostic promises SDR BGRA8. HDR needs a tone-mapped readback,
        // not packed 10-bit words misreported as 8-bit pixels.
        if t.pixelFormat() != MTLPixelFormat::BGRA8Unorm {
            return None;
        }
        let (w, h) = (t.width(), t.height());
        let mut out = vec![0u8; w * h * 4];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: `out` holds `h` rows of `w * 4` bytes, the region's size.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                std::ptr::NonNull::new(out.as_mut_ptr().cast())?,
                w * 4,
                region,
                0,
            )
        };
        Some((w, h, out))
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
    /// A layer drawing to this device: `width` by `height` drawables in BGRA, readable (not
    /// frame-buffer only), vsync off.
    pub fn create_layer(&self, width: usize, height: usize) -> Layer {
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.dev));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });
        // SAFETY: a plain BOOL property of CAMetalLayer.
        let _: () = unsafe { msg_send![&*layer, setDisplaySyncEnabled: false] };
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
        std::thread::Builder::new().name("baremetal drawables".into()).spawn(move || {
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                }
                const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                // SAFETY: sets QoS class on the current drawable-acquisition thread only.
                unsafe {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                }
            }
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
            frames: Default::default(),
            pacing: Pacing::from_switch(
                &baremetal_core::switches::PRESENT_PACING.var().unwrap_or_default(),
            ),
            green: Default::default(),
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
        // A hidden window shows nothing; a drawable asked for already is still taken below.
        if HIDDEN.load(std::sync::atomic::Ordering::Relaxed) && !surface.acquiring.get() {
            surface.frames.set(surface.frames.get() + 1);
            if counting_green() {
                surface.green.borrow_mut().presented();
            }
            return Ok(true);
        }
        // The title pump can retry a held present without sleeping under the title lock
        // or asking for another drawable while the previous blit is still in flight.
        if !surface.pacing.ready() {
            return Ok(false);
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
        let _cpu = crate::frame_time::CpuScope::new();
        objc2::rc::autoreleasepool(|_| {
            let _ordered = crate::gfx::encode_worker::ordered();
            for source in sources {
                self.wait_texture_uploads(source);
            }
            let target = drawable.texture();
            // An sRGB source is shown as the bytes it holds when the layer is not sRGB (the title's
            // swap chain holds display values).
            let src = first.view_without_srgb(self);
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: colour attachment 0 always exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&target));
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::Store);
            // The pipelines are made before the encoder: one that fails returns with no encoder
            // open (#477). The guard ends the encoder on any other way out.
            let states = (0..sources.len())
                .map(|i| pipeline(self, surface, target.pixelFormat(), i > 0))
                .collect::<Result<Vec<_>, _>>()?;
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            let e = Encoding::new(
                cb.renderCommandEncoderWithDescriptor(&pass)
                    .ok_or("no render encoder")?,
            );
            for (i, (source, state)) in sources.iter().zip(&states).enumerate() {
                let view = if i == 0 { src.clone() } else { source.view_without_srgb(self) };
                e.setRenderPipelineState(state);
                // SAFETY: slot 0 of the fragment stage takes the source texture.
                unsafe { e.setFragmentTexture_atIndex(Some(&view), 0) };
                // SAFETY: three vertices, no buffers.
                unsafe {
                    e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3)
                };
            }
            e.end();
            let probe = if counting_green() { probe_pixels(self, &cb, &src) } else { None };
            let presentable = ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable);
            if FIRST_WINDOW_DRAWABLE.load(Ordering::Relaxed) == AWAITING_DRAWABLE {
                let presented = block2::RcBlock::new(move |shown: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal gives the callback the drawable it just presented.
                    if unsafe { shown.as_ref() }.presentedTime() > 0.0 {
                        FIRST_WINDOW_DRAWABLE.store(DRAWABLE_PRESENTED, Ordering::Relaxed);
                    }
                });
                // SAFETY: Metal copies the block before returning.
                unsafe { presentable.addPresentedHandler(&*presented as *const _ as *mut _) };
            }
            let cadence = if let Pacing::Gpu(cadence) = &surface.pacing {
                Some(Arc::clone(cadence))
            } else {
                None
            };
            let period = cadence.as_ref().and_then(|cadence| cadence.lock().unwrap().period);
            if let Some(period) = period {
                cb.presentDrawable_afterMinimumDuration(presentable, period);
                frame_time::count(Metric::PacedDelay, (period * 1e9).round() as u64);
            } else {
                cb.presentDrawable(presentable);
            }
            let timing = frame_time::start().map(frame_time::GpuSubmission::begin);
            if timing.is_some() || cadence.is_some() {
                let frame = surface.frames.get() + 1;
                let completed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    // SAFETY: Metal passes the command buffer that completed.
                    let done = unsafe { done.as_ref() };
                    let end = done.GPUEndTime();
                    if let Some(timing) = &timing {
                        timing.present_completed(done.GPUStartTime(), end);
                    }
                    if let Some(cadence) = &cadence
                        && done.status() == MTLCommandBufferStatus::Completed
                    {
                        cadence.lock().unwrap().record(frame, end);
                    }
                });
                // SAFETY: Metal retains the completion block until the callback runs.
                unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
            }
            self.track_texture_present(&cb, sources);
            cb.commit();
            if let Pacing::Complete { previous, .. } = &surface.pacing {
                *previous.borrow_mut() = Some(cb.clone());
            }
            if counting_green() {
                let mut g = surface.green.borrow_mut();
                if let Some((buf, bgra)) = probe {
                    g.probes.push_back((cb.clone(), buf, bgra));
                }
                g.presented();
            }
            *surface.last.borrow_mut() = Some(target);
            surface.frames.set(surface.frames.get() + 1);
            Ok(true)
        })
    }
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
    fn gpu_cadence_smooths_and_bounds_consecutive_completions() {
        let mut cadence = GpuCadence::default();
        cadence.record(1, 1.0);
        assert_eq!(cadence.period, None);
        cadence.record(2, 1.125);
        assert_eq!(cadence.period, Some(0.125));
        cadence.record(3, 1.625);
        assert_eq!(cadence.period, Some(0.15625));
        cadence.record(4, f64::NAN);
        cadence.record(2, 1.75);
        cadence.record(4, 1.5);
        assert_eq!(cadence.last, Some((3, 1.625)));
        cadence.record(5, 1.75);
        assert_eq!(cadence.period, None);
        cadence.record(6, 1.751);
        assert_eq!(cadence.period, Some(1.0 / 240.0));
        cadence.record(7, 3.0);
        assert_eq!(cadence.period, None);
    }

    #[test]
    fn pacing_requires_an_explicit_mode() {
        for value in ["", "off", "0", "1", "unknown"] {
            assert!(matches!(Pacing::from_switch(value), Pacing::Off));
        }
        assert!(matches!(Pacing::from_switch("gpu"), Pacing::Gpu(_)));
        assert!(matches!(Pacing::from_switch("complete"), Pacing::Complete { .. }));
    }

    #[test]
    fn gpu_pacing_measures_blit_completion_and_presents_with_a_period() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let cadence = Arc::new(Mutex::new(GpuCadence::default()));
        surface.pacing = Pacing::Gpu(Arc::clone(&cadence));
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        metal.upload_texture(&source, 0, 0, &[255, 0, 0, 255].repeat(16), 16, 64);

        for frame in 1..=3 {
            metal.present(&queue, &surface, &[&source]).unwrap();
            let deadline = Instant::now() + std::time::Duration::from_secs(2);
            while cadence.lock().unwrap().last.map(|(n, _)| n) != Some(frame) {
                assert!(Instant::now() < deadline, "present {frame} never completed");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if frame >= 2 {
                assert!(cadence.lock().unwrap().period.is_some());
            }
        }
        // The third frame used Metal's minimum-duration path.
        let (_, _, bgra) = surface.read_last().unwrap();
        assert_eq!(&bgra[..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn completion_pacing_defers_until_the_previous_blit_finishes() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        surface.pacing = Pacing::from_switch("complete");
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let gate = metal.dev.newSharedEvent().unwrap();
        let first = queue.0.commandBuffer().unwrap();
        first.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
        first.commit();
        let presented = metal.present(&queue, &surface, &[&source]);
        let deferred = metal.try_present(&queue, &surface, &[&source]);
        let acquiring = surface.acquiring.get();
        gate.setSignaledValue(1);

        presented.unwrap();
        assert_eq!(deferred, Ok(false));
        assert!(!acquiring);
        assert_eq!(surface.frames(), 1);
        metal.present(&queue, &surface, &[&source]).unwrap();
        assert_eq!(surface.frames(), 2);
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
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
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

    /// A present whose copy pipeline cannot be made returns the error and leaves no open encoder
    /// behind: Metal aborts the process when it releases an encoder that was never ended (#477).
    #[test]
    fn a_present_whose_pipeline_fails_returns_the_error() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        // A fragment function that reads an input the vertex function never writes: the
        // pipeline fails to link, as one for a drawable format Metal cannot render to would.
        let broken = SHADER
            .replace(
                "fragment float4 present_fragment(Out in [[stage_in]]",
                "struct In { float4 position [[position]]; float2 uv; float4 missing [[user(missing)]]; };\n\
                 fragment float4 present_fragment(In in [[stage_in]]",
            )
            .replace("source.sample(s, in.uv);", "source.sample(s, in.uv) + in.missing;");
        assert!(broken.contains("fragment float4 present_fragment(In in [[stage_in]]"));
        assert!(broken.contains("source.sample(s, in.uv) + in.missing;"));
        let library = std::mem::replace(
            &mut surface.library,
            metal
                .dev
                .newLibraryWithSource_options_error(&NSString::from_str(&broken), None)
                .unwrap(),
        );
        // Before the fix the process aborted here, as the present's autorelease pool drained:
        // "Command encoder released without endEncoding".
        let err = metal.present(&queue, &surface, &[&source]).unwrap_err();
        // Metal's link error names the input the vertex function never writes.
        assert!(err.contains("user(missing)"), "{err}");
        assert_eq!(surface.frames(), 0);
        // The failure left the queue and the surface usable: the next present shows a frame.
        surface.library = library;
        metal.present(&queue, &surface, &[&source]).unwrap();
        assert_eq!(surface.frames(), 1);
    }

    /// [`HIDDEN`] is the process's: the tests that present take turns.
    static PRESENTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_hidden_window_presents_without_a_drawable() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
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
    fn blocking_present_times_out_when_acquisition_never_returns() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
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
