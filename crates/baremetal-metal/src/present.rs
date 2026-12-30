//! Present: the title's back buffer into the next drawable of a `CAMetalLayer` the app owns.
//!
//! The app creates the layer (a window's view layer, or [`Metal::create_layer`] for one that is
//! shown by something else, or by nothing, in tests) and hands it over by its address
//! ([`Metal::create_surface`]); the backend draws the title's texture over the drawable with a
//! full-screen triangle, so that any size and channel order (the title's RGBA, the layer's BGRA) works,
//! and presents it after the work already submitted to the queue.

use crate::metal::{Metal, Queue};
use crate::frame_time::{Metric, Timer};
use crate::gfx::{Encoding, Texture};
use crate::resources::{PresentBackend};
use crate::present_defer::{Deferred, Delivery, Inbox, Request, Spares};
pub use crate::present_interp::{dump_next_generated, generated_shown, set_movie_plane_active};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::msg_send;
use objc2_core_graphics::{
    CGColorSpace, kCGColorSpaceExtendedLinearITUR_2020, kCGColorSpaceExtendedLinearSRGB,
};
use objc2_foundation::NSSize as CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAEDRMetadata, CAMetalDrawable, CAMetalLayer};
use std::cell::RefCell;
use baremetal_core::fast_hash::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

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
// HDR: PQ-encoded R10G10B10A2 (0..1) into linear EDR (1.0 = white_nits).
constant float M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;
float3 pq_to_nits(float3 e) {
    float3 p = pow(max(e, 0.0), 1.0 / M2);
    return 10000.0 * pow(max(p - C1, 0.0) / (C2 - C3 * p), 1.0 / M1);
}
fragment float4 present_pq_to_edr(Out in [[stage_in]], texture2d<float> source [[texture(0)]],
                                  constant float& white_nits [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 c = source.sample(s, in.uv);
    return float4(pq_to_nits(c.rgb) / max(white_nits, 1.0), 1.0);
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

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

/// Prefer the last complete present on screen over encoding a frame that dropped a put-off draw.
const HOLD_PREVIOUS_ON_PUT_OFF: bool = true;

/// Armed when this tick dropped a put-off draw; cleared by the next [`Metal::try_present`].
static HOLD_PREVIOUS_COMPLETE: AtomicBool = AtomicBool::new(false);

/// One-shot: the next present should keep the previous complete frame on screen (no re-encode).
pub fn hold_previous_complete_frame() {
    HOLD_PREVIOUS_COMPLETE.store(true, Ordering::Relaxed);
}

/// Whether a put-off hole may hold the previous complete present (fail closed otherwise).
fn should_hold_previous_complete(armed: bool, frames: u64, pending: u8) -> bool {
    HOLD_PREVIOUS_ON_PUT_OFF && armed && frames > 0 && pending == 0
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
    baremetal_core::switches::REPORT_HDR.on()
}

/// How a plane is drawn into the drawable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Mode {
    Copy,
    /// Straight alpha over what is there.
    Over,
    /// PQ-encoded 10-bit picture into linear EDR float (1.0 = [`EDR_WHITE_NITS`]).
    PqToEdr,
}

/// Optical output scale / EDR 1.0: Apple's HDR10 metadata convention (100 nits = SDR white).
const EDR_WHITE_NITS: f32 = 100.0;
/// Peak the title was told (`display.rs` reports 1600); Core Animation tone-maps above the panel.
const EDR_PEAK_NITS: f32 = 1600.0;

/// Native macOS EDR swapchain: RGBA16Float + extended linear Rec.2020 (or sRGB) + EDR content.
/// The present shader expands the title's PQ R10G10B10A2 into linear light relative to
/// [`EDR_WHITE_NITS`]. Flag-off restores the layer via [`restore_sdr`].
fn enable_hdr(layer: &CAMetalLayer) -> Result<(), String> {
    // SAFETY: Core Graphics' immutable system color-space names (macOS 10.15+ / 11.0+).
    let colorspace = unsafe {
        CGColorSpace::with_name(Some(kCGColorSpaceExtendedLinearITUR_2020)).or_else(|| {
            CGColorSpace::with_name(Some(kCGColorSpaceExtendedLinearSRGB))
        })
    }
    .ok_or("extended linear color space unavailable")?;
    layer.setPixelFormat(MTLPixelFormat::RGBA16Float);
    layer.setColorspace(Some(&colorspace));
    layer.setWantsExtendedDynamicRangeContent(true);
    if CAEDRMetadata::isAvailable() {
        let metadata = CAEDRMetadata::HDR10MetadataWithMinLuminance_maxLuminance_opticalOutputScale(
            0.005,
            EDR_PEAK_NITS,
            EDR_WHITE_NITS,
        );
        layer.setEDRMetadata(Some(&metadata));
    }
    Ok(())
}

/// Exact SDR flag-off parity: BGRA8, no EDR content, no HDR10 metadata, prior color space.
fn restore_sdr(
    layer: &CAMetalLayer,
    format: MTLPixelFormat,
    colorspace: Option<&CGColorSpace>,
    extended: bool,
) {
    layer.setPixelFormat(format);
    layer.setColorspace(colorspace);
    layer.setWantsExtendedDynamicRangeContent(extended);
    if CAEDRMetadata::isAvailable() {
        layer.setEDRMetadata(None);
    }
}

/// A `CAMetalLayer` presented to.
pub struct Surface {
    acquisition: std::sync::mpsc::Sender<Request<Deferred>>,
    drawables: std::sync::mpsc::Receiver<Result<(bool, Option<Drawable>), String>>,
    /// Drawables asked of the worker and not yet taken.
    pending: std::cell::Cell<u8>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The copy pipeline for each drawable format seen, and how it draws.
    pipelines: RefCell<HashMap<(usize, Mode), Pipeline>>,
    /// The texture of the last drawable presented, readable when the layer is not frame-buffer
    /// only (the tests read their pixels from it).
    last: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    /// Frames presented.
    frames: std::cell::Cell<u64>,
    /// `BAREMETAL_COUNT_GREEN` state: pixel probes of frames the GPU has not finished, and pacing.
    green: RefCell<GreenCount>,
    /// `BAREMETAL_PRESENT_INTERPOLATION` state.
    pub(crate) interp: RefCell<crate::present_interp::FrameInterp>,
    /// Textures for real pictures the drawable worker presents (`on`, [`crate::present_defer`]).
    spares: RefCell<Spares>,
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
    mode: Mode,
) -> Result<Pipeline, String> {
    if let Some(p) = surface.pipelines.borrow().get(&(format.0, mode)) {
        return Ok(p.clone());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let name = |s: &str| NSString::from_str(s);
    d.setVertexFunction(surface.library.newFunctionWithName(&name("present_vertex")).as_deref());
    let frag = match mode {
        Mode::PqToEdr => "present_pq_to_edr",
        Mode::Copy | Mode::Over => "present_fragment",
    };
    d.setFragmentFunction(surface.library.newFunctionWithName(&name(frag)).as_deref());
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
    a.setPixelFormat(format);
    if mode == Mode::Over {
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
    surface.pipelines.borrow_mut().insert((format.0, mode), p.clone());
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
        let interp = crate::present_interp::FrameInterp::from_switch();
        if interp.mode() != crate::present_pair::Mode::Off {
            self.interp_capture.set(true);
        }
        if interp.mode() == crate::present_pair::Mode::On {
            // Three, the most a layer takes (also its default): `on` shows two pictures a frame.
            layer.setMaximumDrawableCount(3);
            tracing::info!(drawables = layer.maximumDrawableCount(), "present interpolation: layer");
        }
        let (acquisition, requests) = std::sync::mpsc::channel::<Request<Deferred>>();
        // Two: `on` takes two drawables a frame.
        let (results, drawables) = std::sync::mpsc::sync_channel(2);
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
            let mut inbox = Inbox::default();
            loop {
                if inbox.is_empty() {
                    match requests.recv() {
                        Ok(r) => inbox.push(r),
                        Err(_) => break,
                    }
                }
                inbox.extend(requests.try_iter());
                let Some(wanted) = inbox.wanted() else { continue };
                let drawable = objc2::rc::autoreleasepool(|_| {
                    // Serialized with nextDrawable: no drawable is acquired with
                    // a half-updated format/color space, including SDR/HDR transitions.
                    if wanted != hdr {
                        if wanted {
                            enable_hdr(&layer.0)?;
                        } else {
                            restore_sdr(
                                &layer.0,
                                sdr_format,
                                sdr_colorspace.as_deref(),
                                sdr_extended,
                            );
                        }
                        hdr = wanted;
                        tracing::info!(hdr, "Metal presentation color mode changed");
                    }
                    Ok(layer.next())
                });
                // A job that came while the worker waited takes this drawable (see Inbox).
                inbox.extend(requests.try_iter());
                match inbox.deliver(hdr) {
                    Some(Delivery::Job(job)) => job.present(drawable.ok().flatten().as_ref().map(|d| &*d.0)),
                    Some(Delivery::Caller(_)) if results.send(drawable.map(|d| (hdr, d))).is_err() => break,
                    Some(Delivery::Caller(_)) | None => {}
                }
            }
        }).map_err(|e| e.to_string())?;
        Ok(Surface {
            acquisition,
            drawables,
            pending: std::cell::Cell::new(0),
            library,
            pipelines: RefCell::default(),
            last: RefCell::default(),
            frames: Default::default(),
            green: Default::default(),
            interp: RefCell::new(interp),
            spares: RefCell::default(),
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
        crate::gfx::async_encode::drain();
        const MAX_ORDERED_PRESENT_BACKLOG: u64 = 64;
        const MAX_GLOBAL_PRESENT_FLIGHTS: u64 = 48;
        let Some(first) = sources.first() else { return Err("nothing to present".into()) };
        if queue.is_ordered() {
            let (done, committed) = queue.order_state();
            if committed.saturating_sub(done) >= MAX_ORDERED_PRESENT_BACKLOG
                || crate::gfx::global_flights_in_flight() >= MAX_GLOBAL_PRESENT_FLIGHTS
            {
                return Ok(false);
            }
        }
        // A hidden window shows nothing; a drawable asked for already is still taken below.
        if HIDDEN.load(std::sync::atomic::Ordering::Relaxed) && surface.pending.get() == 0 {
            surface.frames.set(surface.frames.get() + 1);
            crate::wire_overlay::presented();
            if counting_green() {
                surface.green.borrow_mut().presented();
            }
            return Ok(true);
        }
        // Put-off drop this tick: leave the last complete drawable on screen (same shape as hidden).
        let hold = HOLD_PREVIOUS_COMPLETE.swap(false, Ordering::Relaxed);
        if should_hold_previous_complete(hold, surface.frames.get(), surface.pending.get()) {
            surface.frames.set(surface.frames.get() + 1);
            crate::wire_overlay::presented();
            if counting_green() {
                surface.green.borrow_mut().presented();
            }
            return Ok(true);
        }
        if crate::gfx::RESIDENCY.changes().is_none() {
            return Ok(false);
        }
        let hdr = hdr_source(reporting_hdr(), first.view_without_srgb(self).pixelFormat());
        let Some(drawable) = next_drawable(surface, hdr)? else { return Ok(false) };
        let _cpu = crate::frame_time::CpuScope::new();
        objc2::rc::autoreleasepool(|_| {
            // Flush any open batched Metal 4 CB before interpolation or present reads `src`.
            crate::gfx::flush_mtl4_open_batch_on_queue_counted(self, queue);
            let other_flushed = crate::gfx::flush_other_mtl4_open_batches(queue);
            self.note_mtl4_committed_cbs(other_flushed as u64);
            // An sRGB source is shown as the bytes it holds when the layer is not sRGB (the title's
            // swap chain holds display values).
            let src = first.view_without_srgb(self);
            let Some((drawable, real_at)) = self.generated(queue, surface, hdr, &src, &sources[1..], drawable)? else {
                // The drawable worker presents the real picture.
                if counting_green() {
                    surface.green.borrow_mut().presented();
                }
                surface.frames.set(surface.frames.get() + 1);
                crate::wire_overlay::presented();
                return Ok(true);
            };
            let target = drawable.texture();
            crate::gfx::async_encode::drain();
            crate::gfx::async_encode::sync_queue_fence_state(queue);
            crate::gfx::flush_mtl4_open_batch_on_queue_counted(self, queue);
            if crate::mtl4::mtl4_enabled()
                && crate::mtl4::mtl4_render_enabled()
                && !counting_green()
                && surface.interp.borrow().mode() == crate::present_pair::Mode::Off
                && !queue.fence_started()
            {
                if let Some(presented) = self.try_present_mtl4(
                    queue,
                    surface,
                    &drawable,
                    &target,
                    &src,
                    &sources[1..],
                    hdr,
                    real_at,
                )? {
                    return Ok(presented);
                }
            }
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            relay_queue_fence_into_cb(self, queue, &cb);
            self.draw_planes(surface, &cb, &target, &src, &sources[1..], hdr)?;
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
            match real_at {
                Some(at) => cb.presentDrawable_atTime(presentable, at),
                None => cb.presentDrawable(presentable),
            }
            if let Some(started) = crate::frame_time::start() {
                let timing = crate::frame_time::GpuSubmission::begin_present(started);
                let completed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    // SAFETY: Metal passes the command buffer that completed.
                    let done = unsafe { done.as_ref() };
                    timing.execution(done.GPUStartTime(), done.GPUEndTime());
                });
                // SAFETY: Metal retains the completion block until the callback runs.
                unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
            }
            let Some(commit_gate) = crate::gfx::RESIDENCY.changes() else {
                return Ok(false);
            };
            if !queue.fence_started() && queue.pending_event_seq() > 0 {
                let seq = queue.next_event_seq();
                cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*queue.2), seq);
            }
            cb.commit();
            queue.bump_m3_submit_epoch();
            drop(commit_gate);
            if counting_green() {
                let mut g = surface.green.borrow_mut();
                if let Some((buf, bgra)) = probe {
                    g.probes.push_back((cb.clone(), buf, bgra));
                }
                g.presented();
            }
            *surface.last.borrow_mut() = Some(target);
            surface.frames.set(surface.frames.get() + 1);
            crate::wire_overlay::presented();
            Ok(true)
        })
    }
}

type MetalDrawable = Retained<ProtocolObject<dyn CAMetalDrawable>>;

/// A drawable of the colour mode `hdr` if the worker has one ready; asks for one if none is
/// asked for. A drawable of the other mode (the source changed while it was asked for) is dropped.
fn next_drawable(surface: &Surface, hdr: bool) -> Result<Option<MetalDrawable>, String> {
    if surface.pending.get() == 0 {
        surface.acquisition.send(Request::Acquire(hdr)).map_err(|_| "drawable worker stopped")?;
        surface.pending.set(1);
    }
    match surface.drawables.try_recv() {
        Ok(result) => {
            surface.pending.set(surface.pending.get() - 1);
            let (acquired_hdr, drawable) = result?;
            // A stale one is dropped; the next poll asks for the current mode.
            if acquired_hdr != hdr {
                return Ok(None);
            }
            Ok(Some(drawable.ok_or("no drawable")?.0))
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
        Err(_) => Err("drawable worker stopped".into()),
    }
}

impl Metal {
    /// Native Metal 4 presentation directly on `queue.5` (`MTL4CommandQueue`), touching neither
    /// `queue.0` nor `m3_submit_epoch`. Returns `Ok(None)` to fall back cleanly to Metal 3.
    #[allow(clippy::too_many_arguments)]
    fn try_present_mtl4(
        &self,
        queue: &Queue,
        surface: &Surface,
        drawable: &MetalDrawable,
        target: &Retained<ProtocolObject<dyn MTLTexture>>,
        src: &Retained<ProtocolObject<dyn MTLTexture>>,
        rest: &[&Texture],
        hdr: bool,
        real_at: Option<f64>,
    ) -> Result<Option<bool>, String> {
        let modes: Vec<Mode> = (0..=rest.len())
            .map(|i| match (hdr, i) {
                (true, 0) => Mode::PqToEdr,
                (_, 0) => Mode::Copy,
                _ => Mode::Over,
            })
            .collect();
        let states = modes
            .iter()
            .map(|&mode| pipeline(self, surface, target.pixelFormat(), mode))
            .collect::<Result<Vec<_>, _>>()?;
        let rest_views: Vec<Retained<ProtocolObject<dyn MTLTexture>>> =
            rest.iter().map(|t| t.view_without_srgb(self)).collect();

        let pass = MTL4RenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&**target));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        pass.setRenderTargetWidth(target.width());
        pass.setRenderTargetHeight(target.height());

        let Some(mut mtl4_slot) = queue.ensure_mtl4(self) else {
            return Ok(None);
        };
        let Some(mtl4_q) = mtl4_slot.as_mut() else {
            return Ok(None);
        };
        let mut mtl4 = mtl4_q.lock();
        if let Some((qid, serial)) = mtl4.open_batch.as_ref().map(|b| (b.queue_id, b.serial)) {
            let _ = crate::gfx::flush_mtl4_batch_commit(&mut mtl4);
            crate::mtl4::unregister_open_batch_queue(qid, serial);
            let n = mtl4.take_unaccounted_commits();
            self.note_mtl4_committed_cbs(n);
        }
        let prior_order_seq = queue.3.get();
        let same_mtl4_prev = !queue.fence_started()
            && prior_order_seq > 0
            && prior_order_seq == mtl4.last_order_seq()
            && mtl4.last_m3_epoch() == queue.m3_submit_epoch();
        if !same_mtl4_prev
            && !queue.1.get()
            && queue.m3_submit_epoch() != mtl4.last_m3_epoch()
        {
            return Ok(None);
        }

        let mut extra_allocs: Vec<crate::mtl4::ExtraAlloc> = Vec::new();
        let mut seen: baremetal_core::fast_hash::HashSet<usize> = Default::default();
        let mut retained: Vec<Retained<objc2::runtime::AnyObject>> = Vec::new();
        {
            let pool_ids = self.pool_set_ids.borrow();
            let mut push_tex = |tex: &Retained<ProtocolObject<dyn MTLTexture>>| {
                // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
                retained.push(unsafe { Retained::cast_unchecked(tex.clone()) });
                let mut push_alloc = |alloc: &ProtocolObject<dyn MTLAllocation>,
                                      obj: Retained<objc2::runtime::AnyObject>| {
                    let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
                    if seen.insert(key) {
                        extra_allocs.push((NonNull::from(alloc), obj, None));
                    }
                };
                if let Some(h) = MTLResource::heap(&**tex) {
                    // SAFETY: `MTLHeap` protocol object is an `AnyObject`.
                    let obj: Retained<objc2::runtime::AnyObject> =
                        unsafe { Retained::cast_unchecked(h.clone()) };
                    push_alloc(ProtocolObject::from_ref(&*h), obj);
                    retained.push(unsafe { Retained::cast_unchecked(h) });
                    return;
                }
                if let Some(b) = tex.buffer() {
                    let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*b);
                    let key = alloc as *const ProtocolObject<dyn MTLAllocation> as *const () as usize;
                    if !pool_ids.contains(&key) {
                        // SAFETY: `MTLBuffer` protocol object is an `AnyObject`.
                        let obj: Retained<objc2::runtime::AnyObject> =
                            unsafe { Retained::cast_unchecked(b.clone()) };
                        push_alloc(alloc, obj);
                    }
                    retained.push(unsafe { Retained::cast_unchecked(b) });
                    return;
                }
                let mut root = tex.clone();
                while let Some(p) = root.parentTexture() {
                    root = p;
                }
                // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
                let obj: Retained<objc2::runtime::AnyObject> =
                    unsafe { Retained::cast_unchecked(root.clone()) };
                push_alloc(ProtocolObject::from_ref(&*root), obj);
                retained.push(unsafe { Retained::cast_unchecked(root) });
            };
            push_tex(src);
            for v in &rest_views {
                push_tex(v);
            }
        }
        // Keep the swapchain drawable's texture (`target`) per-CB in `transient_set` rather than
        // pinning it in sticky `extra_retained`, so CoreAnimation can recycle drawables immediately.
        // SAFETY: `MTLTexture` protocol object is an `AnyObject`.
        retained.push(unsafe { Retained::cast_unchecked(target.clone()) });
        let target_transient = [NonNull::from(ProtocolObject::<dyn MTLAllocation>::from_ref(&**target))];
        for p in &states {
            // SAFETY: `MTLRenderPipelineState` protocol object is an `AnyObject`.
            retained.push(unsafe { Retained::cast_unchecked(p.clone()) });
        }
        // SAFETY: `CAMetalDrawable` protocol object is an `AnyObject`.
        retained.push(unsafe { Retained::cast_unchecked(drawable.clone()) });

        let Some(mark) = mtl4.begin_cb() else {
            return Ok(None);
        };
        let Some(renc) = mtl4.open_render_encoder(&pass) else {
            mtl4.abort_cb(mark);
            return Ok(None);
        };
        if same_mtl4_prev {
            let (prev_stages, _) = mtl4.last_queue_stages();
            let after = if prev_stages != 0 {
                prev_stages
            } else {
                crate::mtl4::STAGE_ALL_UNIFIED_RENDER
            };
            crate::mtl4::Mtl4Queue::barrier_after_queue(
                renc,
                after,
                crate::mtl4::STAGE_FRAGMENT,
            );
        }
        let fs_table = mtl4.present_fs_args_raw();
        let mut edr_gpu: Option<u64> = None;
        for (i, state) in states.iter().enumerate() {
            let source: &ProtocolObject<dyn MTLTexture> = if i == 0 {
                &**src
            } else {
                &*rest_views[i - 1]
            };
            crate::mtl4::Mtl4Queue::renc_set_pipeline(renc, state);
            crate::mtl4::Mtl4Queue::arg_set_texture(fs_table, source, 0);
            if modes[i] == Mode::PqToEdr {
                let gpu = match edr_gpu {
                    Some(g) => g,
                    None => {
                        let Some(g) = mtl4.tlab_copy_or_overflow(&EDR_WHITE_NITS.to_le_bytes())
                        else {
                            mtl4.close_encoder(renc);
                            mtl4.abort_cb(mark);
                            return Ok(None);
                        };
                        edr_gpu = Some(g);
                        g
                    }
                };
                crate::mtl4::Mtl4Queue::arg_set_address(fs_table, gpu, 0);
            }
            crate::mtl4::Mtl4Queue::renc_set_argument_table(
                renc,
                fs_table,
                MTLRenderStages::Fragment,
            );
            crate::mtl4::Mtl4Queue::renc_draw_primitives(
                renc,
                MTLPrimitiveType::Triangle,
                0,
                3,
                1,
                0,
            );
        }
        mtl4.close_encoder(renc);
        let Some(commit_gate) = crate::gfx::RESIDENCY.changes() else {
            mtl4.abort_cb(mark);
            return Ok(Some(false));
        };
        mtl4.ensure_extra_allocations_with_gate(&extra_allocs, &commit_gate);
        if !mtl4.prepare_transient_residency(&target_transient) {
            mtl4.abort_cb(mark);
            return Ok(None);
        }
        mtl4.retain_batch_for_active_slot(retained);
        crate::gfx::upload_rounds::wait(crate::gfx::upload_rounds::started());
        let presentable = ProtocolObject::<dyn MTLDrawable>::from_ref(&**drawable);
        if FIRST_WINDOW_DRAWABLE.load(Ordering::Relaxed) == AWAITING_DRAWABLE {
            let presented = block2::RcBlock::new(
                move |shown: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal gives the callback the drawable it just presented.
                    if unsafe { shown.as_ref() }.presentedTime() > 0.0 {
                        FIRST_WINDOW_DRAWABLE.store(DRAWABLE_PRESENTED, Ordering::Relaxed);
                    }
                },
            );
            // SAFETY: Metal copies the block before returning.
            unsafe { presentable.addPresentedHandler(&*presented as *const _ as *mut _) };
        }
        if prior_order_seq > 0 && !same_mtl4_prev && queue.2.signaledValue() < prior_order_seq {
            mtl4.wait_event(&queue.2, prior_order_seq);
        }
        let new_order_seq = queue.next_event_seq();
        let m3_epoch = queue.m3_submit_epoch();
        let timing = crate::frame_time::start().map(crate::frame_time::GpuSubmission::begin_present);
        let order_ev = crate::encode_parallel::SendObj(queue.2.clone());
        let trace_fails = self.trace_fails;
        let submit_t = std::time::Instant::now();
        mtl4.end_cb();
        mtl4.wait_drawable(presentable);
        mtl4.commit_with_feedback(move |failed, gpu_start, gpu_end| {
            if let Some(timing) = timing {
                timing.execution(gpu_start, gpu_end);
            }
            let gpu_ms = if gpu_start > 0.0 && gpu_end >= gpu_start {
                (gpu_end - gpu_start) * 1000.0
            } else {
                0.0
            };
            let wall_ms = submit_t.elapsed().as_secs_f64() * 1000.0;
            if failed || (trace_fails && (gpu_ms > 500.0 || wall_ms > 500.0)) {
                tracing::warn!(
                    new_order_seq,
                    failed,
                    gpu_ms = format_args!("{gpu_ms:.1}"),
                    wall_ms = format_args!("{wall_ms:.1}"),
                    "metal4: present command buffer {}",
                    if failed { "failed" } else { "slow (>500ms)" }
                );
            }
            if failed && order_ev.0.signaledValue() < new_order_seq {
                order_ev.0.setSignaledValue(new_order_seq);
            }
        });
        mtl4.signal_drawable(presentable);
        mtl4.signal_event(&queue.2, new_order_seq);
        mtl4.set_last_order_seq(new_order_seq);
        mtl4.set_last_m3_epoch(m3_epoch);
        mtl4.set_last_queue_stages(crate::mtl4::STAGE_FRAGMENT, true);
        queue.clear_last_enc_render();
        mtl4.signal_completion(mark);
        drop(mtl4);
        mtl4_q.set_queued_order(new_order_seq, m3_epoch);
        match real_at {
            Some(at) => crate::mtl4::Mtl4Queue::drawable_present_at_time(presentable, at),
            None => crate::mtl4::Mtl4Queue::drawable_present(presentable),
        }
        drop(commit_gate);
        crate::mtl4::note_mtl4_commit_count();
        *surface.last.borrow_mut() = Some(target.clone());
        surface.frames.set(surface.frames.get() + 1);
        crate::wire_overlay::presented();
        Ok(Some(true))
    }

    /// Draws `first` and then each of `rest`, blended by its alpha, over `target`, in `cb`.
    /// When `hdr`, the first plane is PQ→EDR into an RGBA16Float drawable.
    fn draw_planes(
        &self,
        surface: &Surface,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
        first: &ProtocolObject<dyn MTLTexture>,
        rest: &[&Texture],
        hdr: bool,
    ) -> Result<(), String> {
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(target));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        // The pipelines are made before the encoder: one that fails returns with no encoder
        // open (#477). The guard ends the encoder on any other way out.
        let modes: Vec<Mode> = (0..=rest.len())
            .map(|i| match (hdr, i) {
                (true, 0) => Mode::PqToEdr,
                (_, 0) => Mode::Copy,
                _ => Mode::Over,
            })
            .collect();
        let states = modes
            .iter()
            .map(|&mode| pipeline(self, surface, target.pixelFormat(), mode))
            .collect::<Result<Vec<_>, _>>()?;
        let e = Encoding::new(cb.renderCommandEncoderWithDescriptor(&pass).ok_or("no render encoder")?);
        for (i, state) in states.iter().enumerate() {
            let view;
            let source = match i {
                0 => first,
                _ => {
                    view = rest[i - 1].view_without_srgb(self);
                    &*view
                }
            };
            e.setRenderPipelineState(state);
            // SAFETY: slot 0 of the fragment stage takes the source texture.
            unsafe { e.setFragmentTexture_atIndex(Some(source), 0) };
            if modes[i] == Mode::PqToEdr {
                // SAFETY: present_pq_to_edr reads one float at buffer(0).
                unsafe {
                    e.setFragmentBytes_length_atIndex(
                        NonNull::from(&EDR_WHITE_NITS).cast(),
                        4,
                        0,
                    )
                };
            }
            // SAFETY: three vertices, no buffers.
            unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        }
        e.end();
        Ok(())
    }

    /// `BAREMETAL_PRESENT_INTERPOLATION`: `check` and `on` encode the interpolation of `src` in a
    /// command buffer of their own. When `on` has a midpoint and a second drawable, the generated
    /// picture with the planes over it is presented now on `drawable`, and the drawable for the
    /// real picture is returned with the time to show it (half the frame interval from now).
    /// Without a second drawable the generated picture goes on `drawable` and the drawable
    /// worker presents the real one ([`crate::present_defer`]): `None`, all is presented.
    /// Otherwise `drawable` comes back for the real picture, shown at once.
    fn generated(
        &self,
        queue: &Queue,
        surface: &Surface,
        hdr: bool,
        src: &ProtocolObject<dyn MTLTexture>,
        rest: &[&Texture],
        drawable: MetalDrawable,
    ) -> Result<Option<(MetalDrawable, Option<f64>)>, String> {
        let mut interp = surface.interp.borrow_mut();
        if interp.mode() == crate::present_pair::Mode::Off {
            return Ok(Some((drawable, None)));
        }
        crate::gfx::async_encode::sync_queue_fence_state(queue);
        let qf = queue
            .fence_started()
            .then(|| queue.queue_fence(&self.dev))
            .flatten();
        let queue_event = (!queue.fence_started()).then(|| {
            let pending = queue.pending_event_seq();
            (pending > 0).then_some((&*queue.2, pending))
        }).flatten();
        let inputs = self.interp_inputs.borrow_mut().take_latest();
        // Bump only after the interp CB commits (bypasses leave the epoch alone).
        let bump_epoch = || queue.bump_m3_submit_epoch();
        let half = interp.real_frame_with_fence(
            &self.dev,
            &queue.0,
            src,
            inputs,
            std::time::Instant::now(),
            qf.as_deref(),
            queue_event,
            Some(&bump_epoch),
        );
        let out = match (half, interp.output()) {
            (Some(half), Some(output)) => match next_drawable(surface, hdr)? {
                Some(real) => {
                    crate::gfx::async_encode::drain();
                    crate::gfx::async_encode::sync_queue_fence_state(queue);
                    let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
                    relay_queue_fence_into_cb(self, queue, &cb);
                    match self.draw_planes(surface, &cb, &drawable.texture(), output, rest, hdr) {
                        Ok(()) => {
                            cb.presentDrawable(ProtocolObject::from_ref(&*drawable));
                            cb.commit();
                            interp.shown();
                            Some((real, Some(objc2_quartz_core::CACurrentMediaTime() + half.as_secs_f64())))
                        }
                        Err(e) => {
                            tracing::warn!("present interpolation: generated picture not drawn: {e}");
                            interp.failed();
                            Some((drawable, None))
                        }
                    }
                }
                None => match self.defer_real(queue, surface, hdr, src, rest, &drawable, output, half) {
                    Ok(true) => {
                        interp.shown();
                        interp.deferred();
                        None
                    }
                    Ok(false) => {
                        interp.no_drawable();
                        Some((drawable, None))
                    }
                    Err(e) => {
                        tracing::warn!("present interpolation: real picture not deferred: {e}");
                        interp.failed();
                        Some((drawable, None))
                    }
                },
            },
            _ => Some((drawable, None)),
        };
        // `on` asks for two drawables ahead, so both are there at the next present.
        if interp.mode() == crate::present_pair::Mode::On {
            while surface.pending.get() < 2 {
                surface.acquisition.send(Request::Acquire(hdr)).map_err(|_| "drawable worker stopped")?;
                surface.pending.set(surface.pending.get() + 1);
            }
        }
        Ok(out)
    }

    /// The generated picture (`output`, planes over it) on `drawable` now, and the real one
    /// (`src`, planes over it) into a spare texture the drawable worker puts on its next drawable
    /// `half` from now. `false`: no spare texture free, nothing done.
    #[allow(clippy::too_many_arguments)]
    fn defer_real(
        &self,
        queue: &Queue,
        surface: &Surface,
        hdr: bool,
        src: &ProtocolObject<dyn MTLTexture>,
        rest: &[&Texture],
        drawable: &MetalDrawable,
        output: &ProtocolObject<dyn MTLTexture>,
        half: std::time::Duration,
    ) -> Result<bool, String> {
        let target = drawable.texture();
        let format = target.pixelFormat();
        let size = [target.width(), target.height()];
        let Some(spare) = surface.spares.borrow_mut().take(&self.dev, size, format) else { return Ok(false) };
        let back = surface.spares.borrow().back();
        let drawn = (|| {
            // Spare already holds linear EDR when hdr; the worker copies it as-is.
            let pipeline = pipeline(self, surface, format, Mode::Copy)?;
            crate::gfx::async_encode::drain();
            crate::gfx::async_encode::sync_queue_fence_state(queue);
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            relay_queue_fence_into_cb(self, queue, &cb);
            self.draw_planes(surface, &cb, &spare, src, rest, hdr)?;
            self.draw_planes(surface, &cb, &target, output, rest, hdr)?;
            cb.presentDrawable(ProtocolObject::from_ref(&**drawable));
            cb.commit();
            Ok::<_, String>(pipeline)
        })();
        let pipeline = match drawn {
            Ok(p) => p,
            Err(e) => {
                let _ = back.send(spare);
                return Err(e);
            }
        };
        let at = objc2_quartz_core::CACurrentMediaTime() + half.as_secs_f64();
        *surface.last.borrow_mut() = Some(spare.clone());
        let job = Deferred { queue: queue.0.clone(), pipeline, picture: spare, at, back };
        surface.acquisition.send(Request::Present(hdr, job)).map_err(|_| "drawable worker stopped")?;
        Ok(true)
    }
}

/// QFO / Metal 4 present CB: wait on either the persistent queue fence or pending `queue.2` event
/// before draw_planes (fail-closed) so `present` never races a preceding Metal 3 QFO or Metal 4 pass.
fn relay_queue_fence_into_cb(
    m: &Metal,
    queue: &Queue,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
) {
    if queue.fence_started()
        && let Some(qf) = queue.queue_fence(&m.dev)
    {
        if let Some(blit) = cb.blitCommandEncoder() {
            blit.waitForFence(&qf);
            blit.updateFence(&qf);
            blit.endEncoding();
        }
        queue.clear_last_enc_render();
        queue.bump_m3_submit_epoch();
    } else if !queue.fence_started() {
        let pending = queue.pending_event_seq();
        if pending > 0 {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*queue.2), pending);
            // Do NOT mark `pending` drained here: `cb` neither enters QFO nor signals a new
            // `queue.2` value, so subsequent Metal 3 submits must still wait on `pending`.
            queue.clear_last_enc_render();
            queue.bump_m3_submit_epoch();
        }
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
    fn hdr_requires_opt_in_and_a_ten_bit_source() {
        assert!(hdr_source(true, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(false, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::BGRA8Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::RGBA16Float));
    }

    #[test]
    fn edr_hdr_swapchain_uses_rgba16_float_and_extended_linear() {
        let layer = CAMetalLayer::new();
        enable_hdr(&layer).unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::RGBA16Float);
        assert!(layer.wantsExtendedDynamicRangeContent());
        let colorspace = layer.colorspace().unwrap();
        // SAFETY: Core Graphics' immutable system color-space names.
        let expected = unsafe {
            CGColorSpace::with_name(Some(kCGColorSpaceExtendedLinearITUR_2020)).or_else(|| {
                CGColorSpace::with_name(Some(kCGColorSpaceExtendedLinearSRGB))
            })
        }
        .unwrap();
        assert_eq!(
            CGColorSpace::name(Some(&colorspace)),
            CGColorSpace::name(Some(&expected))
        );
        if CAEDRMetadata::isAvailable() {
            assert!(layer.EDRMetadata().is_some());
        }
    }

    #[test]
    fn sdr_flag_off_restores_bgra8_without_edr() {
        let layer = CAMetalLayer::new();
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setWantsExtendedDynamicRangeContent(false);
        let sdr_format = layer.pixelFormat();
        let sdr_colorspace = layer.colorspace();
        let sdr_extended = layer.wantsExtendedDynamicRangeContent();
        enable_hdr(&layer).unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::RGBA16Float);
        assert!(layer.wantsExtendedDynamicRangeContent());
        restore_sdr(
            &layer,
            sdr_format,
            sdr_colorspace.as_deref(),
            sdr_extended,
        );
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        assert!(!layer.wantsExtendedDynamicRangeContent());
        if CAEDRMetadata::isAvailable() {
            assert!(layer.EDRMetadata().is_none());
        }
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
            .replace(
                "return source.sample(s, in.uv);",
                "return source.sample(s, in.uv) + in.missing;",
            );
        assert!(broken.contains("fragment float4 present_fragment(In in [[stage_in]]"));
        assert!(broken.contains("return source.sample(s, in.uv) + in.missing;"));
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

    /// Pre-allocated synthetic depth (R32Float) and motion (RG16Float) textures for present tests
    /// so debug-mode pixel generation does not inflate wall-clock frame deltas past 45 ms.
    struct TestUpscale {
        color: std::rc::Rc<Texture>,
        depth: std::rc::Rc<Texture>,
        motion: std::rc::Rc<Texture>,
        output: std::rc::Rc<Texture>,
    }

    impl TestUpscale {
        fn new(metal: &Metal, w: usize, h: usize, motion_x: f32) -> Self {
            use std::rc::Rc;
            let color = Rc::new(metal.create_texture(&TextureDesc::d2(Format::Rgba16Float, w, h)).unwrap());
            let depth = Rc::new(metal.create_texture(&TextureDesc::d2(Format::R32Float, w, h)).unwrap());
            let motion = Rc::new(metal.create_texture(&TextureDesc::d2(Format::Rg16Float, w, h)).unwrap());
            let output = Rc::new(metal.create_texture(&TextureDesc::d2(Format::Rgba16Float, w, h)).unwrap());
            metal.upload_texture(&depth, 0, 0, &0.5f32.to_le_bytes().repeat(w * h), w * 4, w * h * 4);
            let f16 = |v: f32| -> u16 {
                if v == 0.0 {
                    return 0;
                }
                let b = v.to_bits();
                let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
                (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
            };
            let texel = [f16(motion_x).to_le_bytes(), 0u16.to_le_bytes()].concat();
            metal.upload_texture(&motion, 0, 0, &texel.repeat(w * h), w * 4, w * h * 4);
            Self { color, depth, motion, output }
        }

        fn capture(&self, metal: &Metal, queue: &Queue, reset: bool) {
            let pass = crate::resources::UpscalePass {
                color: self.color.clone(),
                depth: self.depth.clone(),
                motion: self.motion.clone(),
                output: self.output.clone(),
                output2: None,
                jitter: [0.25, -0.25],
                exposure: 1.0,
                reset,
                replace: false,
                left_out: false,
                capture_only: true,
            };
            let cb = queue.0.commandBuffer().unwrap();
            metal.encode_upscale(&cb, &pass, None);
            cb.commit();
        }
    }

    /// `check` encodes the interpolation at each present but shows exactly what `off` shows.
    #[test]
    fn check_mode_presents_the_same_picture_as_off() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layers = [metal.create_layer(w, h), metal.create_layer(w, h)];
        let off = metal.create_surface(layers[0].as_ptr()).unwrap();
        let check = metal.create_surface(layers[1].as_ptr()).unwrap();
        *check.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::Check);
        metal.interp_capture.set(true);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let upscale = TestUpscale::new(&metal, w, h, -16.0);
        let pictures: Vec<_> = (0..5usize)
            .map(|n| {
                let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
                let x0 = 16 + 16 * n;
                let px: Vec<u8> = (0..w * h)
                    .flat_map(|i| if (x0..x0 + 16).contains(&(i % w)) { [255u8; 4] } else { [0, 0, 0, 255] })
                    .collect();
                metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
                picture
            })
            .collect();
        for (n, picture) in pictures.iter().enumerate() {
            let n = n as u64;
            upscale.capture(&metal, &queue, false);
            let shown: Vec<_> = [(&off, 2 * n + 1), (&check, 2 * n + 2)]
                .map(|(s, value)| {
                    metal.present(&queue, s, &[picture]).unwrap();
                    metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
                    assert!(metal.wait(&fence, value, 5000));
                    s.read_last().unwrap()
                })
                .into();
            assert!(shown[0] == shown[1], "frame {n}: check shows another picture than off");
        }
        let c = check.interp.borrow().counters();
        assert_eq!((c.real, c.failed), (5, 0), "{c:?}");
        assert!(c.encodes >= 2, "expected encodes: {c:?}");
        assert_eq!(off.interp.borrow().counters().real, 0);
    }

    /// `on` with no window (as a headless run): once warm, each real present is preceded by the
    /// generated picture on a second drawable; the real one still lands last and is what
    /// `read_last` (the frame dump) reads.
    #[test]
    fn on_shows_a_generated_picture_before_each_real_one_without_a_window() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let bar = |n: usize| 16 + 4 * n; // 4 pixels a frame: 8 is a cut on this small picture (see present_cut)
        let upscale = TestUpscale::new(&metal, w, h, -4.0);
        let pictures: Vec<_> = (0..10usize)
            .map(|n| {
                let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
                let px: Vec<u8> = (0..w * h)
                    .flat_map(|i| if (bar(n)..bar(n) + 16).contains(&(i % w)) { [255u8; 4] } else { [0, 0, 0, 255] })
                    .collect();
                metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
                picture
            })
            .collect();
        for (n, picture) in pictures.iter().enumerate() {
            upscale.capture(&metal, &queue, false);
            metal.present(&queue, &surface, &[picture]).unwrap();
            let value = n as u64 + 1;
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
            assert!(metal.wait(&fence, value, 5000));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let c = surface.interp.borrow().counters();
        eprintln!("{c:?}");
        assert_eq!((c.real, c.failed), (10, 0), "{c:?}");
        assert!(c.ready >= 5, "expected >= 5 ready midpoints: {c:?}");
        assert_eq!(c.shown + c.skipped_no_drawable, c.ready, "{c:?}");
        assert!(c.shown >= 3, "generated pictures shown: {c:?}");
        assert_eq!(surface.frames(), 10, "real presents");
        let (_, _, bgra) = surface.read_last().unwrap();
        let at = |x: usize| bgra[(45 * w + x) * 4];
        assert_eq!((at(bar(9) + 8), at(bar(3) + 8)), (255, 0), "the last drawable is the real frame");
    }

    /// `on` in a window, where the second drawable often is not back at the present: the
    /// generated picture goes on the one drawable there is, and the real one to the drawable
    /// worker, which draws it on the next drawable it gets. The test is the worker here and hands
    /// out one drawable per present.
    #[test]
    fn on_without_a_second_drawable_defers_the_real_picture_to_the_worker() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let (requests, inbox) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::sync_channel(4);
        surface.acquisition = requests;
        surface.drawables = drawables;
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let bar = |n: usize| 16 + 4 * n; // 4 pixels a frame: 8 is a cut on this small picture (see present_cut)
        let upscale = TestUpscale::new(&metal, w, h, -4.0);
        let pictures: Vec<_> = (0..10usize)
            .map(|n| {
                let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
                let px: Vec<u8> = (0..w * h)
                    .flat_map(|i| if (bar(n)..bar(n) + 16).contains(&(i % w)) { [255u8; 4] } else { [0, 0, 0, 255] })
                    .collect();
                metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
                picture
            })
            .collect();
        let mut jobs = 0;
        let mut last = None;
        for (n, picture) in pictures.iter().enumerate() {
            upscale.capture(&metal, &queue, false);
            results.send(Ok((false, layer.0.nextDrawable().map(Drawable)))).unwrap();
            metal.present(&queue, &surface, &[picture]).unwrap();
            let value = n as u64 + 1;
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
            assert!(metal.wait(&fence, value, 5000));
            for r in inbox.try_iter() {
                if let Request::Present(false, job) = r {
                    let d = layer.0.nextDrawable().unwrap();
                    job.present(Some(&d));
                    jobs += 1;
                    last = Some(d);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let c = surface.interp.borrow().counters();
        assert_eq!((c.real, c.skipped_no_drawable, c.failed), (10, 0, 0), "{c:?}");
        assert!(c.ready >= 5, "expected >= 5 ready midpoints: {c:?}");
        assert_eq!((c.shown, c.deferred, jobs), (c.ready, c.ready, c.ready), "{c:?}");
        assert_eq!(surface.frames(), 10, "real presents");
        let cb = queue.0.commandBuffer().unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        let real = last.unwrap().texture();
        let mut bgra = vec![0u8; w * h * 4];
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } };
        // SAFETY: `bgra` holds the drawable's rows; the layer is not frame-buffer only.
        unsafe { real.getBytes_bytesPerRow_fromRegion_mipmapLevel(NonNull::new(bgra.as_mut_ptr().cast()).unwrap(), w * 4, region, 0) };
        let at = |x: usize| bgra[(45 * w + x) * 4];
        assert_eq!((at(bar(9) + 8), at(bar(3) + 8)), (255, 0), "the worker's drawable shows the real frame");
        let (_, _, bgra) = surface.read_last().unwrap();
        let at = |x: usize| bgra[(45 * w + x) * 4];
        assert_eq!((at(bar(9) + 8), at(bar(3) + 8)), (255, 0), "read_last reads the real frame");
    }

    /// Without an `UpscalePass` (e.g. menu/loading/non-3D frame), present fails closed:
    /// bypasses interpolation cleanly without ever using flat depth or zero motion.
    #[test]
    fn present_without_upscale_pass_fails_closed_and_bypasses() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[64, 64, 64, 255].repeat(w * h), w * 4, w * h * 4);
        for n in 0..4u64 {
            metal.present(&queue, &surface, &[&picture]).unwrap();
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, n + 1)] }).unwrap();
            assert!(metal.wait(&fence, n + 1, 5000));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let c = surface.interp.borrow().counters();
        assert_eq!((c.real, c.encodes, c.shown, c.skipped_no_inputs, c.failed), (4, 0, 0, 4, 0), "{c:?}");
        assert_eq!(surface.frames(), 4);
    }

    /// Interp bypass with a pending shared-event must not phantom-bump `m3_submit_epoch`
    /// (that desync stalls MTL4). Relay + present-commit still bump once each.
    #[test]
    fn interp_bypass_with_pending_event_does_not_phantom_bump_m3_epoch() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let queue = metal.create_queue().unwrap();
        if queue.fence_started() {
            return;
        }
        // Pending > 0 makes `queue_event` Some (old bug bumped on that alone). Signal it so the
        // present CB's relay wait does not hang the GPU.
        let seq = queue.next_event_seq();
        queue.2.setSignaledValue(seq);
        assert!(queue.pending_event_seq() > 0);
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[64, 64, 64, 255].repeat(w * h), w * 4, w * h * 4);
        let before = queue.m3_submit_epoch();
        metal.present(&queue, &surface, &[&picture]).unwrap();
        let delta = queue.m3_submit_epoch().wrapping_sub(before);
        // relay_queue_fence_into_cb (+1) + present cb.commit (+1); no interp bypass bump.
        assert_eq!(
            delta, 2,
            "no-input bypass must not bump m3_submit_epoch beyond relay+present"
        );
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
        assert_eq!(surface.interp.borrow().counters().skipped_no_inputs, 1);
    }

    /// Movie-plane bypass with a pending shared-event likewise leaves the interp epoch alone.
    #[test]
    fn interp_movie_bypass_with_pending_event_does_not_phantom_bump_m3_epoch() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let queue = metal.create_queue().unwrap();
        if queue.fence_started() {
            return;
        }
        let seq = queue.next_event_seq();
        queue.2.setSignaledValue(seq);
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[64, 64, 64, 255].repeat(w * h), w * 4, w * h * 4);
        crate::present_interp::set_movie_plane_active(true);
        let before = queue.m3_submit_epoch();
        let presented = metal.present(&queue, &surface, &[&picture]);
        crate::present_interp::set_movie_plane_active(false);
        presented.unwrap();
        let delta = queue.m3_submit_epoch().wrapping_sub(before);
        assert_eq!(
            delta, 2,
            "movie bypass must not bump m3_submit_epoch beyond relay+present"
        );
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

    /// Plane-1 HUD overlay stays excluded from `MTLFXFrameInterpolator` and is composited crisp
    /// on top of both the interpolated plane-0 drawable and the real drawable.
    #[test]
    fn plane_1_hud_is_preserved_over_interpolated_plane_0() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        metal.interp_capture.set(true);
        let (requests, inbox) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::sync_channel(4);
        surface.acquisition = requests;
        surface.drawables = drawables;
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        // Plane 1 HUD: transparent on the left, opaque solid blue on x >= 120.
        let hud = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        let hud_px: Vec<u8> = (0..w * h)
            .flat_map(|i| if i % w >= 120 { [0, 0, 255, 255] } else { [0, 0, 0, 0] })
            .collect();
        metal.upload_texture(&hud, 0, 0, &hud_px, w * 4, w * h * 4);
        let bar = |n: usize| 16 + 4 * n;
        let upscale = TestUpscale::new(&metal, w, h, -4.0);
        let pictures: Vec<_> = (0..8usize)
            .map(|n| {
                let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
                let px: Vec<u8> = (0..w * h)
                    .flat_map(|i| if (bar(n)..bar(n) + 16).contains(&(i % w)) { [255, 0, 0, 255] } else { [0, 0, 0, 255] })
                    .collect();
                metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
                picture
            })
            .collect();
        let mut gen_drawable = None;
        for (n, picture) in pictures.iter().enumerate() {
            upscale.capture(&metal, &queue, false);
            let shown_before = surface.interp.borrow().counters().shown;
            let d = layer.0.nextDrawable().unwrap();
            let d_probe = d.clone();
            results.send(Ok((false, Some(Drawable(d))))).unwrap();
            metal.present(&queue, &surface, &[picture, &hud]).unwrap();
            let value = n as u64 + 1;
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
            assert!(metal.wait(&fence, value, 5000));
            if surface.interp.borrow().counters().shown > shown_before {
                gen_drawable = Some(d_probe);
            }
            for r in inbox.try_iter() {
                if let Request::Present(false, job) = r {
                    let rd = layer.0.nextDrawable().unwrap();
                    job.present(Some(&rd));
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(surface.interp.borrow().counters().shown >= 1);
        let cb = queue.0.commandBuffer().unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        // Check the interpolated drawable directly: HUD region (x >= 120) is pure opaque blue (BGRA: 255,0,0,255).
        let tex = gen_drawable.expect("a generated drawable").texture();
        let mut bgra = vec![0u8; w * h * 4];
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } };
        // SAFETY: `bgra` holds `h` rows of `w * 4` bytes.
        unsafe { tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(NonNull::new(bgra.as_mut_ptr().cast()).unwrap(), w * 4, region, 0) };
        let hud_px_out = &bgra[(45 * w + 140) * 4..(45 * w + 140) * 4 + 4];
        assert_eq!(hud_px_out, [255, 0, 0, 255], "plane-1 HUD must be composited crisp over interpolated plane 0");
    }

    /// [`HIDDEN`] is the process's: the tests that present take turns.
    static PRESENTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn put_off_hold_decision_fails_closed_without_a_prior_complete_frame() {
        assert!(should_hold_previous_complete(true, 1, 0));
        assert!(!should_hold_previous_complete(true, 0, 0), "first present must keep today's path");
        assert!(!should_hold_previous_complete(true, 1, 1), "a drawable already asked for must keep today's path");
        assert!(!should_hold_previous_complete(false, 1, 0), "a complete frame is unchanged when hold is not armed");
    }

    #[test]
    fn put_off_incomplete_frame_holds_previous_complete_without_reencoding() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // One complete present first (hidden path: counts a frame without a drawable).
        set_window_hidden(true);
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(true));
        set_window_hidden(false);
        assert_eq!(surface.frames(), 1);
        // No drawable available: without hold this would wait; with hold the previous stays on screen.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (_results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        hold_previous_complete_frame();
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(true));
        assert_eq!(surface.frames(), 2);
        assert!(surface.last.borrow().is_none(), "hold must not re-encode into a new drawable");
        // Disarmed: same missing drawable waits as today.
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 2);
    }

    #[test]
    fn put_off_hold_on_first_present_fails_closed_to_todays_wait() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (_results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        hold_previous_complete_frame();
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 0);
    }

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

    #[test]
    fn ordered_present_paces_only_when_queue_backlog_reaches_cap() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let metal = metal.with_heap_sets();
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        assert!(queue.is_ordered());
        let src = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();

        set_window_hidden(true);
        // Normal multi-frame backlog below the cap (63 < 64) proceeds without stalling.
        queue.3.set(63);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(true));
        // Backlog at the cap (64 - 0 >= 64) holds until GPU progress frees room.
        queue.3.set(64);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(false));
        queue.2.setSignaledValue(1);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(true));
        set_window_hidden(false);
        assert_eq!(surface.frames(), 2);
    }

    /// P0 #1: `relay_queue_fence_into_cb` after Metal 4 (`!fence_started()`) must wait on
    /// `queue.2` WITHOUT clearing `pending_event_seq()`, so a subsequent Metal 3 submit still
    /// waits on `queue.2` instead of racing in-flight Metal 4 work.
    #[test]
    fn relay_queue_fence_into_cb_after_mtl4_preserves_pending_event_seq() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let metal = metal.with_heap_sets();
        let queue = metal.create_queue().unwrap();
        if !queue.is_ordered() {
            return;
        }
        assert!(!queue.fence_started());

        // Simulate an in-flight Metal 4 commit that raised `queue.3` without entering QFO.
        let seq = queue.next_event_seq();
        assert_eq!(queue.pending_event_seq(), seq);
        let m3_epoch_before = queue.m3_submit_epoch();

        let cb = queue.0.commandBuffer().unwrap();
        relay_queue_fence_into_cb(&metal, &queue, &cb);

        assert_eq!(
            queue.pending_event_seq(),
            seq,
            "relay_queue_fence_into_cb without QFO or new queue.2 signal must not clear pending_event_seq"
        );
        assert!(
            queue.m3_submit_epoch() > m3_epoch_before,
            "M3 present CB must bump m3_submit_epoch"
        );
        // Satisfy `queue.2` and commit `cb` so no uncommitted CB is leaked.
        queue.2.setSignaledValue(seq);
        cb.commit();
        cb.waitUntilCompleted();
    }
}
