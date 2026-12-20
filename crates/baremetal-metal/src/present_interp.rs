//! MetalFX frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, an experiment,
//! #153): each real frame's picture (plane 0, the scene without the UI) is copied into one of two
//! host textures, and the picture halfway between it and the one before is encoded into a private
//! output in a command buffer of its own, before the present.
//!
//! The title's depth and motion are not located under the reference command (kind 6), so the
//! interpolator gets a constant depth and zero motion: the tests of [`crate::metalfx_interpolate`]
//! show MetalFX then finds the motion of the pictures itself. When to encode and whether the
//! result can be shown is [`crate::present_pair`]'s; `check` encodes and counts but never shows.
//!
//! A hard cut between the two pictures is found on the GPU ([`crate::present_cut`]): the real
//! picture is copied over the generated one in the same command buffer, and the history is dropped
//! at the next frame.
//!
//! Every 64 real frames one `present interpolation:` line is logged with the counters of that
//! window and the largest cut metric seen; the `frame time:` line has `interp_encodes`,
//! `interp_shown` and `interp_gpu`.

use crate::frame_time::{Metric, count};
use crate::metalfx_interpolate::{InterpolateDesc, InterpolateFrame, Interpolator};
use crate::present_cut::CutDetector;
use crate::present_pair::{Counters, Mode, Picture, PresentPair, Step, is_cut};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

/// The colour formats the interpolator was measured to take (`metalfx_interpolate_tests`). Others
/// are not offered to MetalFX, which aborts the process on some misfits.
const FORMATS: [MTLPixelFormat; 7] = [
    MTLPixelFormat::RGBA8Unorm,
    MTLPixelFormat::RGBA8Unorm_sRGB,
    MTLPixelFormat::BGRA8Unorm,
    MTLPixelFormat::BGRA8Unorm_sRGB,
    MTLPixelFormat::RGB10A2Unorm,
    MTLPixelFormat::BGR10A2Unorm,
    MTLPixelFormat::RGBA16Float,
];

/// Generated pictures put on screen by every surface, for the window title; counted once a
/// surface took `on` from the switch ([`generated_shown`]).
static SHOWN: AtomicU64 = AtomicU64::new(0);
static SHOWING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOVIE_PLANE_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Automatically bypass frame interpolation while a movie/video plane is decoding on the CPU
/// (prevents intro splash stuttering and optical-flow warping on video frames).
pub fn set_movie_plane_active(active: bool) {
    MOVIE_PLANE_ACTIVE.store(active, Relaxed);
}

#[cfg(test)]
pub(crate) fn movie_plane_active() -> bool {
    MOVIE_PLANE_ACTIVE.load(Relaxed)
}

/// Generated pictures put on screen so far, or `None` when no surface is in `on` (the title
/// then says real frames only, as before). Lock-free: the window's main thread reads it.
pub fn generated_shown() -> Option<u64> {
    SHOWING.load(Relaxed).then(|| SHOWN.load(Relaxed))
}

/// Real frames per log line.
const LOG_EVERY: u64 = 64;

/// The title's camera is not known; on flat depth the tests found guessed values change nothing.
const CAMERA: [f32; 3] = [0.1, 1000.0, 60.0];

/// The constant depth (reversed: 0 is far).
const DEPTH: f64 = 0.5;

/// What the interpolator needs for one picture size and format.
struct Gpu {
    it: Interpolator,
    /// The last two pictures: `pictures[cur]` is written this frame, the other is the previous.
    pictures: [Tex; 2],
    cur: usize,
    depth: Tex,
    motion: Tex,
    output: Tex,
    cut: CutDetector,
    /// The command buffer of the last compare and its slot, until the CPU read the difference.
    compared: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, usize)>,
}

/// GPU time of the interpolation command buffers, summed by their completion handlers.
#[derive(Default)]
struct GpuTime {
    ns: AtomicU64,
    n: AtomicU64,
}

/// Frame interpolation state of one surface.
pub(crate) struct FrameInterp {
    pair: PresentPair,
    gpu: Option<Gpu>,
    time: Arc<GpuTime>,
    /// Start of the log window: when, and the counters then.
    window: Option<(Instant, Counters)>,
    /// The largest cut metric read in the log window.
    diff_max: f32,
}

impl FrameInterp {
    pub(crate) fn new(mode: Mode) -> Self {
        Self {
            pair: PresentPair::new(mode),
            gpu: None,
            time: Arc::default(),
            window: None,
            diff_max: 0.0,
        }
    }

    /// The mode `BAREMETAL_PRESENT_INTERPOLATION` asks for; a value it does not take is off.
    pub(crate) fn from_switch() -> Self {
        let raw = baremetal_core::switches::PRESENT_INTERPOLATION.var().ok();
        let mode = Mode::parse(raw.as_deref()).unwrap_or_else(|e| {
            tracing::warn!("BAREMETAL_PRESENT_INTERPOLATION ignored: {e}");
            Mode::Off
        });
        if mode != Mode::Off {
            tracing::info!(?mode, "present: MetalFX frame interpolation");
        }
        if mode == Mode::On {
            SHOWING.store(true, Relaxed);
        }
        Self::new(mode)
    }

    /// The real frame showing `src` is presented at `now`: keep it, and encode the picture between
    /// the previous one and it. Returns how long after the generated picture the real one is to be
    /// shown, when the output holds a midpoint and the mode is `on`.
    pub(crate) fn real_frame(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        now: Instant,
    ) -> Option<Duration> {
        if MOVIE_PLANE_ACTIVE.load(Relaxed) {
            self.pair.reset();
            return None;
        }
        let picture = Picture {
            size: [src.width(), src.height()],
            format: src.pixelFormat().0,
        };
        if self.pair.mode() != Mode::Off
            && let Some(diff) = self.gpu.as_mut().and_then(Gpu::last_diff)
        {
            self.diff_max = self.diff_max.max(diff);
            if is_cut(diff) {
                self.pair.cut();
            }
        }
        let step = self.pair.real_frame(now, picture);
        if step == Step::Off {
            return None;
        }
        if step == Step::Keep {
            self.gpu = Gpu::new(dev, queue, src)
                .inspect_err(|e| tracing::warn!("present interpolation: no interpolator: {e}"))
                .ok();
        }
        let shown = self.encode(queue, src, step);
        self.log(now);
        shown
    }

    /// Copies `src` into the next picture and, for an encode step, encodes the interpolation.
    fn encode(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        step: Step,
    ) -> Option<Duration> {
        let Some(g) = &mut self.gpu else {
            self.pair.failed();
            return None;
        };
        let cb = queue.commandBuffer()?;
        let blit = cb.blitCommandEncoder()?;
        // SAFETY: the same format, size and sample count (the picture was made from `src`).
        unsafe { blit.copyFromTexture_toTexture(src, &g.pictures[g.cur]) };
        blit.endEncoding();
        g.cut.luma(&cb, &g.pictures[g.cur], g.cur)?;
        let mut shown = None;
        if let Step::Encode {
            reset,
            delta,
            ready,
        } = step
        {
            let frame = InterpolateFrame {
                color: &g.pictures[g.cur],
                prev_color: &g.pictures[g.cur ^ 1],
                depth: &g.depth,
                motion: &g.motion,
                output: &g.output,
                jitter: [0.0; 2],
                motion_scale: [1.0; 2],
                depth_reversed: true,
                delta_seconds: delta.as_secs_f32(),
                near: CAMERA[0],
                far: CAMERA[1],
                fov_degrees: CAMERA[2],
                reset,
                fence: None,
            };
            g.cut.compare(&cb, g.cur)?;
            let encoded = g.it.encode(&cb, &frame).and_then(|()| {
                g.compared = Some((cb.clone(), g.cur));
                g.cut.hold(&cb, &g.pictures[g.cur], &g.output)
            });
            match encoded {
                Ok(()) => {
                    count(Metric::InterpEncodes, 1);
                    shown = ready.filter(|_| self.pair.mode() == Mode::On);
                    if ready.is_some()
                        && let Some(path) = DUMP.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        dump(
                            &cb,
                            [&g.pictures[g.cur ^ 1], &g.output, &g.pictures[g.cur]],
                            path,
                        );
                    }
                }
                Err(e) => {
                    if self.pair.counters.failed < 4 {
                        tracing::warn!("present interpolation: frame refused: {e}");
                    }
                    self.pair.failed();
                    self.pair.reset();
                }
            }
        }
        let time = self.time.clone();
        let done =
            block2::RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal passes the command buffer that completed.
                let cb = unsafe { cb.as_ref() };
                let (start, end) = (cb.GPUStartTime(), cb.GPUEndTime());
                if start > 0.0 && end >= start {
                    let ns = ((end - start) * 1e9) as u64;
                    time.ns.fetch_add(ns, Relaxed);
                    time.n.fetch_add(1, Relaxed);
                    count(Metric::InterpGpu, ns);
                }
            });
        // SAFETY: Metal retains the completion block until the callback runs.
        unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
        cb.commit();
        g.cur ^= 1;
        shown
    }

    /// Every [`LOG_EVERY`] real frames, the counters of the window since the last line.
    fn log(&mut self, now: Instant) {
        let c = self.pair.counters;
        let (at, before) = *self.window.get_or_insert((now, c));
        if c.real % LOG_EVERY != 0 || c.real == before.real {
            return;
        }
        let n = self.time.n.swap(0, Relaxed);
        let ns = self.time.ns.swap(0, Relaxed);
        let gpu_ms = (n > 0).then(|| ns as f64 / n as f64 / 1e6);
        let secs = now.saturating_duration_since(at).as_secs_f64();
        let window = since(&c, &before);
        tracing::info!(
            "{}",
            log_line(self.pair.mode(), &window, secs, gpu_ms, self.diff_max)
        );
        self.window = Some((now, c));
        self.diff_max = 0.0;
    }

    /// The texture the generated pictures are written to, once there is an interpolator.
    pub(crate) fn output(&self) -> Option<&Tex> {
        self.gpu.as_ref().map(|g| &g.output)
    }

    pub(crate) fn counters(&self) -> Counters {
        self.pair.counters
    }

    pub(crate) fn mode(&self) -> Mode {
        self.pair.mode()
    }

    /// The generated picture was put on screen.
    pub(crate) fn shown(&mut self) {
        count(Metric::InterpShown, 1);
        SHOWN.fetch_add(1, Relaxed);
        self.pair.shown();
    }

    /// The real picture of a shown pair went to the drawable worker.
    pub(crate) fn deferred(&mut self) {
        self.pair.deferred();
    }

    /// A midpoint was not shown: no second drawable.
    pub(crate) fn no_drawable(&mut self) {
        self.pair.no_drawable();
    }

    /// A midpoint was not shown: drawing it failed.
    pub(crate) fn failed(&mut self) {
        self.pair.failed();
    }
}

impl Gpu {
    /// An interpolator for pictures like `src`, its textures, and the depth and motion cleared
    /// (in a command buffer on `queue`, ahead of the first encode).
    fn new(
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Self, String> {
        let format = src.pixelFormat();
        if !FORMATS.contains(&format) {
            return Err(format!(
                "{format:?} is not a colour format the interpolator was measured with"
            ));
        }
        let output = [src.width(), src.height()];
        // The reference command's render scale (0.6667): depth and motion are constant anyway.
        let input = output.map(|n| (n * 2).div_ceil(3).max(1));
        let desc = InterpolateDesc {
            input,
            output,
            color: format,
            depth: MTLPixelFormat::Depth32Float,
            motion: MTLPixelFormat::RG16Float,
            output_format: format,
        };
        let it = Interpolator::new(dev, desc)?;
        let [color, depth, motion, out] = it.usage();
        let read = MTLTextureUsage::ShaderRead;
        let target = MTLTextureUsage::RenderTarget;
        let tex = |f, size: [usize; 2], usage| -> Result<Tex, String> {
            // SAFETY: sizes Interpolator::new accepted; Metal validates them at creation.
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    f, size[0], size[1], false,
                )
            };
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(usage);
            dev.newTextureWithDescriptor(&td)
                .ok_or_else(|| format!("no {f:?} texture"))
        };
        let g = Gpu {
            pictures: [
                tex(format, output, color | read)?,
                tex(format, output, color | read)?,
            ],
            cur: 0,
            depth: tex(desc.depth, input, depth | target)?,
            motion: tex(desc.motion, input, motion | target)?,
            // A render target too: the hold copies the real picture over it at a cut.
            output: tex(format, output, out | read | target)?,
            it,
            cut: CutDetector::new(dev)?,
            compared: None,
        };
        g.clear(queue)
            .ok_or("the depth and motion were not cleared")?;
        Ok(g)
    }

    /// The cut metric of the last compare, once its command buffer completed (it is read once).
    fn last_diff(&mut self) -> Option<f32> {
        let (cb, _) = self.compared.as_ref()?;
        match cb.status() {
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => {
                self.compared = None;
                return None;
            }
            _ => return None,
        }
        let (_, slot) = self.compared.take()?;
        Some(self.cut.diff(slot))
    }

    /// Clears the depth to [`DEPTH`] and the motion to zero.
    fn clear(&self, queue: &ProtocolObject<dyn MTLCommandQueue>) -> Option<()> {
        let cb = queue.commandBuffer()?;
        let rp = MTLRenderPassDescriptor::renderPassDescriptor();
        let d = rp.depthAttachment();
        d.setTexture(Some(&self.depth));
        d.setLoadAction(MTLLoadAction::Clear);
        d.setStoreAction(MTLStoreAction::Store);
        d.setClearDepth(DEPTH);
        cb.renderCommandEncoderWithDescriptor(&rp)?.endEncoding();
        let rp = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: colour attachment 0 always exists.
        let c = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
        c.setTexture(Some(&self.motion));
        c.setLoadAction(MTLLoadAction::Clear);
        c.setStoreAction(MTLStoreAction::Store);
        c.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        cb.renderCommandEncoderWithDescriptor(&rp)?.endEncoding();
        cb.commit();
        Some(())
    }
}

/// Where the next midpoint is saved: the frame dump's file ([`dump_next_generated`]).
static DUMP: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Saves the next generated picture that is a midpoint (in `check` or `on`) as
/// `<stem>.interp.ppm` beside `frame_dump`, with the two real pictures it lies between as
/// `<stem>.interp-prev.ppm` and `<stem>.interp-next.ppm`. `BAREMETAL_FRAME_DUMP` asks for it when
/// it saves the last real frame; with the interpolation off nothing is saved.
pub fn dump_next_generated(frame_dump: PathBuf) {
    *DUMP.lock().unwrap_or_else(|e| e.into_inner()) = Some(frame_dump);
}

/// Copies `pictures` (previous, generated, next; one size and format) into a shared buffer in
/// `cb`, and writes them as PPM files once `cb` has completed.
fn dump(cb: &ProtocolObject<dyn MTLCommandBuffer>, pictures: [&Tex; 3], path: PathBuf) {
    let (w, h, format) = (
        pictures[0].width(),
        pictures[0].height(),
        pictures[0].pixelFormat(),
    );
    if rgb8(format, &[0; 4]).is_none() {
        tracing::warn!(?format, "present interpolation: this format is not dumped");
        return;
    }
    let size = w * h * 4;
    let buf = cb
        .device()
        .newBufferWithLength_options(size * 3, MTLResourceOptions::StorageModeShared);
    let (Some(buf), Some(blit)) = (buf, cb.blitCommandEncoder()) else {
        return;
    };
    for (i, t) in pictures.into_iter().enumerate() {
        // SAFETY: the buffer holds three pictures of `h` rows of `w` 4-byte pixels.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
                &buf, i * size, w * 4, size,
            )
        };
    }
    blit.endEncoding();
    let stem = path.with_extension("");
    let done = block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: the completed copy wrote all three pictures into the shared buffer.
        let px =
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), size * 3) };
        for (bytes, name) in px
            .chunks(size)
            .zip(["interp-prev", "interp", "interp-next"])
        {
            let mut file = stem.clone().into_os_string();
            file.push(format!(".{name}.ppm"));
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(rgb8(format, bytes).unwrap_or_default());
            match std::fs::write(&file, out) {
                Ok(()) => tracing::warn!(w, h, path = ?file, "interpolated frame saved"),
                Err(e) => tracing::warn!(path = ?file, "interpolated frame not saved: {e}"),
            }
        }
    });
    // SAFETY: Metal retains the completion block until the callback runs.
    unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
}

/// The RGB bytes of 4-byte pixels of `format`: 8-bit RGBA or BGRA, or the top 8 bits of 10-bit
/// RGB or BGR; `None` for other formats.
fn rgb8(format: MTLPixelFormat, px: &[u8]) -> Option<Vec<u8>> {
    use MTLPixelFormat as F;
    let words = px.as_chunks::<4>().0.iter();
    Some(match format {
        F::RGBA8Unorm | F::RGBA8Unorm_sRGB => words.flat_map(|p| [p[0], p[1], p[2]]).collect(),
        F::BGRA8Unorm | F::BGRA8Unorm_sRGB => words.flat_map(|p| [p[2], p[1], p[0]]).collect(),
        F::RGB10A2Unorm | F::BGR10A2Unorm => words
            .flat_map(|p| {
                let v = u32::from_le_bytes(*p);
                let [a, b, c] = [0, 10, 20].map(|s| ((v >> s >> 2) & 0xff) as u8);
                if format == F::RGB10A2Unorm {
                    [a, b, c]
                } else {
                    [c, b, a]
                }
            })
            .collect(),
        _ => return None,
    })
}

/// `now - before`, field by field.
fn since(now: &Counters, before: &Counters) -> Counters {
    Counters {
        real: now.real - before.real,
        encodes: now.encodes - before.encodes,
        ready: now.ready - before.ready,
        shown: now.shown - before.shown,
        resets: now.resets - before.resets,
        cuts: now.cuts - before.cuts,
        stalls: now.stalls - before.stalls,
        warm_up: now.warm_up - before.warm_up,
        skipped_pace: now.skipped_pace - before.skipped_pace,
        skipped_no_drawable: now.skipped_no_drawable - before.skipped_no_drawable,
        deferred: now.deferred - before.deferred,
        failed: now.failed - before.failed,
    }
}

/// One log line for a window of `secs` seconds: real frames, generated ones shown, both per
/// second, each counter, the largest cut metric, and the mean GPU time of one interpolation (with
/// its copy).
fn log_line(mode: Mode, c: &Counters, secs: f64, gpu_ms: Option<f64>, diff_max: f32) -> String {
    let per_s = |n: u64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
    let presented = c.real + c.shown;
    let gpu = gpu_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}"));
    format!(
        "present interpolation: mode={mode:?} real={} real_fps={:.1} shown={} presented={presented} \
         presented_fps={:.1} encodes={} ready={} warm_up={} resets={} stalls={} cuts={} \
         cut_diff_max={diff_max:.3} skipped_pace={} skipped_no_drawable={} deferred={} failed={} \
         interp_gpu_ms={gpu}",
        c.real,
        per_s(c.real),
        c.shown,
        per_s(presented),
        c.encodes,
        c.ready,
        c.warm_up,
        c.resets,
        c.stalls,
        c.cuts,
        c.skipped_pace,
        c.skipped_no_drawable,
        c.deferred,
        c.failed,
    )
}

#[cfg(test)]
mod movie_bypass_tests {
    use super::{movie_plane_active, set_movie_plane_active};

    #[test]
    fn movie_plane_active_flag_toggles_cleanly() {
        set_movie_plane_active(false);
        assert!(!movie_plane_active());
        set_movie_plane_active(true);
        assert!(movie_plane_active());
        set_movie_plane_active(false);
        assert!(!movie_plane_active());
    }
}

#[cfg(test)]
#[path = "present_interp_tests.rs"]
mod tests;
