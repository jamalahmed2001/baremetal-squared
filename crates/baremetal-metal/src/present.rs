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
use objc2_quartz_core::{CAEDRMetadata, CAMetalDrawable, CAMetalLayer};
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
// HDR (#951): an 8-bit sRGB interface plane over the PQ picture already in the drawable, blended
// in linear light (programmable blending reads the picture back as `below`).
constant float M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;
float3 pq_to_nits(float3 e) {
    float3 p = pow(max(e, 0.0), 1.0 / M2);
    return 10000.0 * pow(max(p - C1, 0.0) / (C2 - C3 * p), 1.0 / M1);
}
float3 nits_to_pq(float3 n) {
    float3 y = pow(clamp(n / 10000.0, 0.0, 1.0), M1);
    return pow((C1 + C2 * y) / (1.0 + C3 * y), M2);
}
float3 srgb_to_linear(float3 c) {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}
fragment float4 present_ui_over_pq(Out in [[stage_in]], texture2d<float> source [[texture(0)]],
                                   constant float& white_nits [[buffer(0)]], float4 below [[color(0)]]) {
    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);
    // BT.709 to BT.2020 primaries (ITU-R BT.2087), columns.
    const float3x3 to2020 = float3x3(float3(0.6274, 0.0691, 0.0164), float3(0.3293, 0.9195, 0.0880),
                                     float3(0.0433, 0.0114, 0.8956));
    float4 ui = source.sample(bilinear, in.uv);
    float3 ui_nits = to2020 * srgb_to_linear(ui.rgb) * white_nits;
    return float4(nits_to_pq(mix(pq_to_nits(below.rgb), ui_nits, ui.a)), 1.0);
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

/// Cap for `overlap`: two present blits may be in flight (CPU feeds the next while the GPU
/// finishes the previous) without filling CAMetalLayer's three-drawable pool.
const OVERLAP_MAX_IN_FLIGHT: usize = 2;

#[derive(Default)]
enum Pacing {
    #[default]
    Off,
    Gpu(Arc<Mutex<GpuCadence>>),
    Complete {
        previous: RefCell<Option<CommandBuffer>>,
        deferred: std::cell::Cell<Option<Instant>>,
    },
    /// Up to [`OVERLAP_MAX_IN_FLIGHT`] present blits may be outstanding; further presents wait.
    Overlap {
        in_flight: RefCell<Vec<CommandBuffer>>,
        deferred: std::cell::Cell<Option<Instant>>,
    },
}

impl Pacing {
    fn from_switch(value: &str) -> Self {
        match value.trim() {
            "gpu" => Self::Gpu(Default::default()),
            "complete" => Self::Complete { previous: Default::default(), deferred: Default::default() },
            "overlap" => Self::Overlap { in_flight: Default::default(), deferred: Default::default() },
            _ => Self::Off,
        }
    }

    fn ready(&self) -> bool {
        match self {
            Self::Off | Self::Gpu(_) => true,
            Self::Complete { previous, deferred } => {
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
            Self::Overlap { in_flight, deferred } => {
                let mut flight = in_flight.borrow_mut();
                flight.retain(|cb| {
                    !matches!(cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
                });
                if flight.len() < OVERLAP_MAX_IN_FLIGHT {
                    if let Some(started) = deferred.take() {
                        frame_time::count(Metric::PresentCompletionWait, started.elapsed().as_nanos() as u64);
                    }
                    return true;
                }
                let started = deferred.get().unwrap_or_else(Instant::now);
                deferred.set(Some(started));
                if started.elapsed() >= std::time::Duration::from_secs(1) {
                    flight.clear();
                    deferred.take();
                    return true;
                }
                false
            }
        }
    }

    fn track_commit(&self, cb: &CommandBuffer) {
        match self {
            Self::Complete { previous, .. } => {
                *previous.borrow_mut() = Some(cb.clone());
            }
            Self::Overlap { in_flight, .. } => {
                in_flight.borrow_mut().push(cb.clone());
            }
            Self::Off | Self::Gpu(_) => {}
        }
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

/// The plane that holds the PQ picture, if any. With HDR on, the title presents its 4K interface
/// as 8-bit sRGB in plane 0 and its picture as R10G10B10A2 in plane 1 (#951, measured on
/// Series S); the interface goes over the picture.
fn hdr_plane(enabled: bool, formats: &[MTLPixelFormat]) -> Option<usize> {
    formats.iter().position(|&f| hdr_source(enabled, f))
}

/// The order and way the planes are drawn: SDR in the title's order, each over the ones before;
/// HDR the picture first, then every other plane converted to PQ over it.
fn draw_order(planes: usize, hdr: Option<usize>) -> Vec<(usize, Mode)> {
    match hdr {
        Some(picture) => std::iter::once((picture, Mode::Copy))
            .chain((0..planes).filter(|&i| i != picture).map(|i| (i, Mode::UiOverPq)))
            .collect(),
        None => (0..planes).map(|i| (i, if i == 0 { Mode::Copy } else { Mode::Over })).collect(),
    }
}

/// How a plane is drawn into the drawable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Mode {
    Copy,
    /// Straight alpha over what is there.
    Over,
    /// sRGB over a PQ picture, in linear light (#951).
    UiOverPq,
}

/// The interface's white in nits over an HDR picture. Guess (#951): ITU-R BT.2408's reference
/// white; the title's own UI brightness setting is not read.
const UI_WHITE_NITS: f32 = 203.0;

/// The switch is on and the window's screen shows HDR (#951): the title was told HDR is on
/// only then, so only then is its 10-bit output PQ.
fn reporting_hdr() -> Option<baremetal_core::display::HdrLuminance> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| baremetal_core::switches::REPORT_HDR.on());
    if on { baremetal_core::display::screen_hdr() } else { None }
}

/// Apple's direct PQ presentation path: preserve encoded values in a 10-bit
/// drawable and let Core Animation interpret their BT.2020 primaries and PQ transfer.
/// The HDR10 metadata says the content peaks at what the title was told (`peak_nits`), so
/// Core Animation tone-maps anything above the screen's own peak instead of clipping it (#951).
fn enable_hdr(layer: &CAMetalLayer, peak_nits: f32) -> Result<(), String> {
    // SAFETY: Core Graphics' immutable system color-space name (macOS 10.15+).
    let colorspace = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceITUR_2100_PQ }))
        .ok_or("PQ/BT.2020 color space unavailable")?;
    layer.setPixelFormat(MTLPixelFormat::BGR10A2Unorm);
    layer.setColorspace(Some(&colorspace));
    layer.setWantsExtendedDynamicRangeContent(true);
    if CAEDRMetadata::isAvailable() {
        // 0.005 nits is HDR10's usual mastering black; 100 makes PQ's 100 nits SDR white.
        let metadata = CAEDRMetadata::HDR10MetadataWithMinLuminance_maxLuminance_opticalOutputScale(0.005, peak_nits, 100.0);
        layer.setEDRMetadata(Some(&metadata));
    }
    Ok(())
}

/// A `CAMetalLayer` presented to.
pub struct Surface {
    acquisition: std::sync::mpsc::Sender<Option<f32>>,
    drawables: std::sync::mpsc::Receiver<Result<(bool, Option<Drawable>), String>>,
    acquiring: std::cell::Cell<bool>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The copy pipeline for each drawable format seen, and how it draws.
    pipelines: RefCell<HashMap<(usize, Mode), Pipeline>>,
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

    /// The last presented drawable's texture, with its size.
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
    /// A layer drawing to this device: `width` by `height` drawables in BGRA, readable (not
    /// frame-buffer only). Vsync off unless MetalFX FG is on (`afterMinimumDuration` needs sync).
    pub fn create_layer(&self, width: usize, height: usize) -> Layer {
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.dev));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });
        configure_layer_for_present(&layer);
        Layer(layer)
    }
}

/// FG needs `displaySyncEnabled` and a 3-drawable pool; without FG, keep vsync off.
fn configure_layer_for_present(layer: &CAMetalLayer) {
    let fg = crate::metalfx_interpolation::enabled();
    // SAFETY: plain CAMetalLayer BOOL / NSUInteger properties.
    unsafe {
        if fg {
            let _: () = msg_send![layer, setDisplaySyncEnabled: true];
            let max: usize = msg_send![layer, maximumDrawableCount];
            if max < 3 {
                let _: () = msg_send![layer, setMaximumDrawableCount: 3usize];
            }
        } else {
            let _: () = msg_send![layer, setDisplaySyncEnabled: false];
        }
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
    d.setFragmentFunction(
        surface
            .library
            .newFunctionWithName(&name(if mode == Mode::UiOverPq { "present_ui_over_pq" } else { "present_fragment" }))
            .as_deref(),
    );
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
        configure_layer_for_present(&layer);
        // Drawn into, so the layer cannot be frame-buffer only for reading back; presenting
        // works either way.
        let library = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let (acquisition, requests) = std::sync::mpsc::channel::<Option<f32>>();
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
            let sdr_metadata = layer.0.EDRMetadata();
            let mut hdr = false;
            while let Ok(wanted) = requests.recv() {
                let drawable = objc2::rc::autoreleasepool(|_| {
                    // Serialized with nextDrawable: no drawable is acquired with
                    // a half-updated format/color space, including SDR/HDR transitions.
                    if wanted.is_some() != hdr {
                        if let Some(peak) = wanted {
                            enable_hdr(&layer.0, peak)?;
                        } else {
                            layer.0.setPixelFormat(sdr_format);
                            layer.0.setColorspace(sdr_colorspace.as_deref());
                            layer.0.setWantsExtendedDynamicRangeContent(sdr_extended);
                            layer.0.setEDRMetadata(sdr_metadata.as_deref());
                        }
                        hdr = wanted.is_some();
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
        // Midpoint before the real drawable when the opt-in path has colour+depth+motion (#745 E2.1).
        if crate::metalfx_interpolation::enabled()
            && !self.try_present_midpoint(queue, surface)?
        {
            return Ok(false);
        }
        let plane_formats: Vec<MTLPixelFormat> = sources.iter().map(|t| t.view_without_srgb(self).pixelFormat()).collect();
        let screen = reporting_hdr();
        let picture = screen.and_then(|_| hdr_plane(true, &plane_formats));
        let peak = picture.and(screen).map(|l| l.peak);
        let hdr = peak.is_some();
        // Once per change: the planes the title presents, and which is shown as the HDR picture (#951).
        static LAST_PLANES: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());
        let planes: Vec<(usize, usize, usize)> = sources
            .iter()
            .map(|t| {
                let v = t.view_without_srgb(self);
                (v.pixelFormat().0, v.width(), v.height())
            })
            .collect();
        let mut last = LAST_PLANES.lock().unwrap_or_else(|e| e.into_inner());
        if *last != planes {
            tracing::info!(?planes, hdr_picture = ?picture.filter(|_| hdr), "present: the title's planes (format, width, height)");
            *last = planes;
        }
        drop(last);
        if !surface.acquiring.replace(true) {
            surface.acquisition.send(peak).map_err(|_| "drawable worker stopped")?;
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
            let order = draw_order(sources.len(), picture.filter(|_| hdr));
            let states = order
                .iter()
                .map(|&(_, mode)| pipeline(self, surface, target.pixelFormat(), mode))
                .collect::<Result<Vec<_>, _>>()?;
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            let e = Encoding::new(
                cb.renderCommandEncoderWithDescriptor(&pass)
                    .ok_or("no render encoder")?,
            );
            for (&(i, mode), state) in order.iter().zip(&states) {
                let view = if i == 0 { src.clone() } else { sources[i].view_without_srgb(self) };
                e.setRenderPipelineState(state);
                // SAFETY: slot 0 of the fragment stage takes the source texture.
                unsafe { e.setFragmentTexture_atIndex(Some(&view), 0) };
                if mode == Mode::UiOverPq {
                    // SAFETY: four bytes, the shader's `white_nits`.
                    unsafe { e.setFragmentBytes_length_atIndex(NonNull::from(&UI_WHITE_NITS).cast(), 4, 0) };
                }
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
            let track_drawable = crate::metalfx_interpolation::enabled();
            if track_drawable {
                crate::metalfx_interpolation::begin_drawable();
            }
            {
                let frame = surface.frames.get() + 1;
                let need_timing = timing.is_some() || cadence.is_some();
                if need_timing || track_drawable {
                    let completed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                        objc2::rc::autoreleasepool(|_| {
                        if track_drawable {
                            crate::metalfx_interpolation::end_drawable();
                        }
                        // SAFETY: Metal passes the command buffer that completed.
                        let done = unsafe { done.as_ref() };
                        if need_timing {
                            let end = done.GPUEndTime();
                            if let Some(timing) = &timing {
                                timing.present_completed(done.GPUStartTime(), end);
                            }
                            if let Some(cadence) = &cadence
                                && done.status() == MTLCommandBufferStatus::Completed
                            {
                                cadence.lock().unwrap().record(frame, end);
                            }
                        }
                        });
                    });
                    // SAFETY: Metal retains the completion block until the callback runs.
                    unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
                }
            }
            self.track_texture_present(&cb, sources);
            queue.4.invalidate();
            crate::frame_time::count(Metric::GraphicsCbs, 1);
            cb.commit();
            surface.pacing.track_commit(&cb);
            if counting_green() {
                let mut g = surface.green.borrow_mut();
                if let Some((buf, bgra)) = probe {
                    g.probes.push_back((cb.clone(), buf, bgra));
                }
                g.presented();
            }
            *surface.last.borrow_mut() = Some(target);
            surface.frames.set(surface.frames.get() + 1);
            if crate::metalfx_interpolation::enabled() {
                self.frame_interpolation
                    .borrow_mut()
                    .note_real_presented(Instant::now());
            }
            Ok(true)
        })
    }
}

impl Metal {
    /// Acquire a drawable for the interpolated midpoint, or skip when there is no plan.
    /// Returns false only while waiting on a drawable (same contract as [`Self::try_present`]).
    fn try_present_midpoint(&self, queue: &Queue, surface: &Surface) -> Result<bool, String> {
        use crate::metalfx_interpolation::MidpointDecision;
        let decision = self.frame_interpolation.borrow().decide(Instant::now());
        match decision {
            MidpointDecision::PassThrough | MidpointDecision::Skip => {
                if matches!(decision, MidpointDecision::Skip) {
                    self.frame_interpolation.borrow_mut().note_skip();
                }
                return Ok(true);
            }
            MidpointDecision::Encode(_) => {}
        }
        if !surface.acquiring.replace(true) {
            surface
                .acquisition
                .send(None)
                .map_err(|_| "drawable worker stopped")?;
        }
        let drawable = match surface.drawables.try_recv() {
            Ok(result) => {
                surface.acquiring.set(false);
                let (_hdr, drawable) = result?;
                drawable.ok_or("no drawable")?.0
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(false),
            Err(_) => return Err("drawable worker stopped".into()),
        };
        objc2::rc::autoreleasepool(|_| {
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            let mut interp = self.frame_interpolation.borrow_mut();
            // SAFETY: no encoder is open on `cb` yet.
            let encoded = unsafe { interp.encode_midpoint(&queue.0, &cb, Instant::now()) };
            let output = match encoded {
                Ok(Some((_plan, output))) => output,
                Ok(None) => return Ok(true),
                Err(error) => {
                    interp.note_refused(error);
                    return Ok(true);
                }
            };
            drop(interp);
            let target = drawable.texture();
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: colour attachment 0 always exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&target));
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::Store);
            let state = pipeline(self, surface, target.pixelFormat(), Mode::Copy)?;
            let e = Encoding::new(
                cb.renderCommandEncoderWithDescriptor(&pass)
                    .ok_or("no render encoder")?,
            );
            e.setRenderPipelineState(&state);
            // SAFETY: slot 0 takes the interpolated colour.
            unsafe { e.setFragmentTexture_atIndex(Some(&output), 0) };
            // SAFETY: three vertices, no buffers.
            unsafe {
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3)
            };
            e.end();
            let presentable = ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable);
            cb.presentDrawable(presentable);
            crate::metalfx_interpolation::begin_drawable();
            let completed = block2::RcBlock::new(move |_done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                objc2::rc::autoreleasepool(|_| {
                    crate::metalfx_interpolation::end_drawable();
                });
            });
            // SAFETY: Metal retains the completion block until the callback runs.
            unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
            cb.commit();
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
    #[test]
    fn frame_interpolation_present_path_is_off_by_default() {
        assert!(!crate::metalfx_interpolation::enabled());
        let ctrl = crate::metalfx_interpolation::PresentInterpolation::default();
        assert_eq!(
            ctrl.decide(Instant::now()),
            crate::metalfx_interpolation::MidpointDecision::PassThrough
        );
        assert_eq!(ctrl.encoded(), 0);
    }

    #[test]
    fn create_layer_keeps_display_sync_off_when_frame_interpolation_is_off() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        assert!(!crate::metalfx_interpolation::enabled());
        let layer = metal.create_layer(4, 4);
        // SAFETY: plain CAMetalLayer BOOL getter.
        let sync: bool = unsafe { msg_send![&*layer.0, displaySyncEnabled] };
        assert!(!sync);
    }

    #[test]
    fn pacing_requires_an_explicit_mode() {
        for value in ["", "off", "0", "1", "unknown"] {
            assert!(matches!(Pacing::from_switch(value), Pacing::Off));
        }
        assert!(matches!(Pacing::from_switch("gpu"), Pacing::Gpu(_)));
        assert!(matches!(Pacing::from_switch("complete"), Pacing::Complete { .. }));
        assert!(matches!(Pacing::from_switch("overlap"), Pacing::Overlap { .. }));
    }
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

    /// With `BAREMETAL_PRESENT_PACING=overlap`, a full in-flight budget blocks the whole present
    /// entry (midpoint and real) so interpolated and real blits never race the 3-drawable pool.
    /// `try_present` always runs [`Metal::try_present_midpoint`] before the real drawable.
    #[test]
    fn overlap_pacing_holds_before_midpoint_and_real_and_preserves_order() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        while crate::metalfx_interpolation::inflight_drawables() > 0 {
            crate::metalfx_interpolation::end_drawable();
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        surface.pacing = Pacing::from_switch("overlap");
        let queue = metal.create_queue().unwrap();
        let source = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();

        let gate = metal.dev.newSharedEvent().unwrap();
        let hold = |value: u64| {
            let cb = queue.0.commandBuffer().unwrap();
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), value);
            cb.commit();
            cb
        };
        if let Pacing::Overlap { in_flight, .. } = &surface.pacing {
            in_flight.borrow_mut().extend([hold(1), hold(2)]);
        } else {
            panic!("expected overlap pacing");
        }
        assert!(!surface.pacing.ready());
        // Shared entry gate: try_present runs midpoint before the real drawable, and both stay
        // blocked while overlap is full — no interpolated/real starve or reorder under the cap.
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 0);

        gate.setSignaledValue(1);
        gate.setSignaledValue(2);
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while !surface.pacing.ready() {
            assert!(Instant::now() < deadline, "overlap blits never completed");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// `overlap` allows two present blits in flight (CPU/GPU pipelining) and holds a third so
    /// CAMetalLayer's three-drawable pool is never exhausted.
    #[test]
    fn overlap_pacing_allows_two_frames_in_flight_but_not_three() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        surface.pacing = Pacing::from_switch("overlap");
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();

        let gate = metal.dev.newSharedEvent().unwrap();
        let hold = |value: u64| {
            let cb = queue.0.commandBuffer().unwrap();
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), value);
            cb.commit();
            cb
        };
        // Seed two unfinished present blits (the overlap cap).
        if let Pacing::Overlap { in_flight, .. } = &surface.pacing {
            in_flight.borrow_mut().extend([hold(1), hold(2)]);
        } else {
            panic!("expected overlap pacing");
        }
        assert!(!surface.pacing.ready(), "two in flight: hold the third");
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 0);

        gate.setSignaledValue(1);
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while !surface.pacing.ready() {
            assert!(Instant::now() < deadline, "first gated blit never completed");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // One slot free: a present may proceed while the second blit is still in flight.
        metal.present(&queue, &surface, &[&source]).unwrap();
        assert_eq!(surface.frames(), 1);
        if let Pacing::Overlap { in_flight, .. } = &surface.pacing {
            assert!(
                in_flight.borrow().len() <= OVERLAP_MAX_IN_FLIGHT,
                "overlap must never exceed two drawables in flight"
            );
        }
        gate.setSignaledValue(2);
    }
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};

    #[test]
    fn the_ten_bit_plane_is_the_hdr_picture_and_the_interface_goes_over_it() {
        use MTLPixelFormat as F;
        // As measured with HDR on (#951): the 4K interface in 8-bit, then the picture in 10-bit.
        assert_eq!(hdr_plane(true, &[F::RGBA8Unorm, F::RGB10A2Unorm]), Some(1));
        assert_eq!(hdr_plane(false, &[F::RGBA8Unorm, F::RGB10A2Unorm]), None);
        assert_eq!(hdr_plane(true, &[F::RGBA8Unorm, F::RGBA8Unorm]), None);
        assert_eq!(draw_order(2, Some(1)), [(1, Mode::Copy), (0, Mode::UiOverPq)]);
        assert_eq!(draw_order(2, None), [(0, Mode::Copy), (1, Mode::Over)]);
        assert_eq!(draw_order(1, Some(0)), [(0, Mode::Copy)]);
    }

    /// SMPTE ST 2084, for the expected values.
    fn nits_to_pq(n: f64) -> f64 {
        let (m1, m2, c1, c2, c3) = (0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875);
        let y = (n / 10000.0).powf(m1);
        ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
    }

    /// The interface over an HDR picture (#951): where it is transparent the picture's PQ values
    /// stay; where it is opaque white it shows at `UI_WHITE_NITS`, encoded as PQ.
    #[test]
    fn an_interface_plane_goes_over_the_pq_picture_in_linear_light() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let texture = |format, usage| {
            // SAFETY: a 2 by 1 texture of a valid format, no mipmaps.
            let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(format, 2, 1, false) };
            d.setUsage(usage);
            d.setStorageMode(MTLStorageMode::Shared);
            metal.dev.newTextureWithDescriptor(&d).unwrap()
        };
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 2, height: 1, depth: 1 } };
        // The picture: 100 nits grey, as PQ in RGB10A2 (red in the low bits), opaque.
        let grey = (nits_to_pq(100.0) * 1023.0).round() as u32;
        let picture_px = (3u32 << 30) | (grey << 20) | (grey << 10) | grey;
        let picture = texture(MTLPixelFormat::RGB10A2Unorm, MTLTextureUsage::ShaderRead);
        // The interface: transparent on the left, opaque white on the right.
        let ui = texture(MTLPixelFormat::RGBA8Unorm, MTLTextureUsage::ShaderRead);
        let target = texture(MTLPixelFormat::BGR10A2Unorm, MTLTextureUsage::RenderTarget);
        // SAFETY: each upload is one row of two 4-byte pixels.
        unsafe {
            picture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::from(&[picture_px; 2]).cast(), 8);
            ui.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::from(&[0u8, 0, 0, 0, 255, 255, 255, 255]).cast(), 8);
        }
        let queue = metal.dev.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&target));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        let e = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
        for (source, mode) in [(&picture, Mode::Copy), (&ui, Mode::UiOverPq)] {
            e.setRenderPipelineState(&pipeline(&metal, &surface, MTLPixelFormat::BGR10A2Unorm, mode).unwrap());
            // SAFETY: the texture and the four bytes of `white_nits` outlive the encoder.
            unsafe {
                e.setFragmentTexture_atIndex(Some(source), 0);
                e.setFragmentBytes_length_atIndex(NonNull::from(&UI_WHITE_NITS).cast(), 4, 0);
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
        }
        e.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let mut out = [0u32; 2];
        // SAFETY: two 4-byte pixels into `out`.
        unsafe { target.getBytes_bytesPerRow_fromRegion_mipmapLevel(NonNull::from(&mut out).cast(), 8, region, 0) };
        // BGR10A2: blue in the low bits.
        let channels = |px: u32| [(px >> 20) & 1023, (px >> 10) & 1023, px & 1023];
        let white = (nits_to_pq(f64::from(UI_WHITE_NITS)) * 1023.0).round() as i64;
        for (x, want) in [(0, grey as i64), (1, white)] {
            for c in channels(out[x]) {
                assert!((c as i64 - want).abs() <= 2, "pixel {x}: {c} against {want} ({out:x?})");
            }
        }
    }

    #[test]
    fn hdr_requires_opt_in_and_a_ten_bit_source() {
        assert!(hdr_source(true, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(false, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::BGRA8Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::RGBA16Float));
        let layer = CAMetalLayer::new();
        enable_hdr(&layer, 400.0).unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGR10A2Unorm);
        assert!(layer.wantsExtendedDynamicRangeContent());
        assert_eq!(layer.EDRMetadata().is_some(), CAEDRMetadata::isAvailable());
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
        let (requests, _requests_rx) = std::sync::mpsc::channel::<Option<f32>>();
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
        let (requests, _requests_rx) = std::sync::mpsc::channel::<Option<f32>>();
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
