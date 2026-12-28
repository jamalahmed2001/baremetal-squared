//! MetalFX frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, an experiment,
//! #153): each real frame's picture (plane 0, the scene without the UI / HUD / phone) is copied
//! into one of two host textures, and the picture halfway between it and the one before is encoded
//! into a private output in a command buffer of its own, after UpscalePass depth/motion capture and
//! before the present (same queue: serialised after the real frame's work; overlapping encode with
//! the frame's own UpscalePass CB is outside this module).
//!
//! Real depth, per-pixel motion vectors, `depth_reversed`, `motion_scale`, `jitter` and camera-cut
//! `reset` are snapshotted into a completion-owned private texture ring directly inside the
//! frame's `UpscalePass` command buffer ([`InterpInputsCapture`]), so the next frame's rendering
//! cannot overwrite them before present runs. Frames without an `UpscalePass` (menus, loading
//! screens, 2D frames), movie frames (`MOVIE_PLANE_ACTIVE`), or raw frame intervals over
//! [`crate::present_pair::SLOW_FRAME`] (default 42 ms, overridable via `BAREMETAL_INTERP_MAX_MS`,
//! with 2-frame re-arm hysteresis) fail closed and bypass midpoint generation. A mere slow hitch
//! keeps history when the surface is unchanged; only a gap over [`crate::present_pair::STALL`]
//! (and movie / cut / size / missing-input holes) drops it.
//!
//! A hard cut between two pictures is also caught on the GPU ([`crate::present_cut`]): the real
//! picture is copied over the generated one in the same command buffer, and the history is dropped
//! at the next frame.
//!
//! Every 64 real frames one `present interpolation:` line is logged with the counters of that
//! window and the largest cut metric seen; the `frame time:` line has `interp_encodes`,
//! `interp_shown` and `interp_gpu`.

use crate::frame_time::{Metric, count};
use crate::metalfx_interpolate::{InterpolateDesc, InterpolateFrame, Interpolator};
use crate::present_cut::CutDetector;
use crate::present_pair::{
    Counters, Mode, Picture, PresentPair, ResetReason, Step, is_cut, native_fps,
};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::RefCell;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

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

/// Depth formats verified with `MTLFXFrameInterpolator` (`depth_and_motion_formats_supported_by_interpolator`).
pub(crate) const DEPTH_FORMATS: [MTLPixelFormat; 4] = [
    MTLPixelFormat::R32Float,
    MTLPixelFormat::R16Float,
    MTLPixelFormat::Depth32Float,
    MTLPixelFormat::Depth32Float_Stencil8,
];

/// Motion vector formats verified with `MTLFXFrameInterpolator` (`depth_and_motion_formats_supported_by_interpolator`).
pub(crate) const MOTION_FORMATS: [MTLPixelFormat; 3] = [
    MTLPixelFormat::RG16Float,
    MTLPixelFormat::RGBA16Float,
    MTLPixelFormat::RG32Float,
];

/// Completion-owned snapshot ring capacity for depth/motion captured at `UpscalePass`.
const SNAPSHOT_RING: usize = 4;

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

/// Whether `BAREMETAL_PRESENT_INTERPOLATION` is configured to `check` or `on`.
pub(crate) fn switch_enabled() -> bool {
    let raw = baremetal_core::switches::PRESENT_INTERPOLATION.var().ok();
    Mode::parse(raw.as_deref()).is_ok_and(|m| m != Mode::Off)
}

/// Generated pictures put on screen so far, or `None` when no surface is in `on` (the title
/// then says real frames only, as before). Lock-free: the window's main thread reads it.
pub fn generated_shown() -> Option<u64> {
    SHOWING.load(Relaxed).then(|| SHOWN.load(Relaxed))
}

/// Real frames per log line.
const LOG_EVERY: u64 = 64;

/// Fallback camera frustum (near, far, vertical FOV degrees) for MetalFX.
const CAMERA: [f32; 3] = [0.1, 1000.0, 60.0];

/// Per-frame upscaler metadata captured alongside depth and motion at `UpscalePass`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CaptureMeta {
    pub depth_reversed: bool,
    pub motion_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub reset: bool,
}

/// Sanitize a 2D float vector; non-finite values fall back to `default`.
fn sanitize_vec2(v: [f32; 2], default: [f32; 2]) -> [f32; 2] {
    if v[0].is_finite() && v[1].is_finite() {
        v
    } else {
        default
    }
}

/// Real depth, motion vectors, and temporal metadata captured for one frame's interpolation.
pub(crate) struct InterpFrameInputs {
    pub depth: Tex,
    pub motion: Tex,
    pub input: [usize; 2],
    pub depth_reversed: bool,
    pub motion_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub reset: bool,
    /// Ring capture sequence (`None` for test-built textures that skip hole checks).
    capture_seq: Option<u64>,
    /// Shared slot consumer CB handle so [`InterpInputsCapture`] keeps the snapshot textures
    /// untouched until the interpolation command buffer finishes on the GPU.
    consumer_cb: Option<Rc<RefCell<Option<Cb>>>>,
}

impl InterpFrameInputs {
    /// Construct inputs directly from already-owned private textures (for unit tests).
    #[cfg(test)]
    pub(crate) fn from_textures(
        depth: Tex,
        motion: Tex,
        meta: CaptureMeta,
    ) -> Self {
        let input = [depth.width(), depth.height()];
        Self {
            depth,
            motion,
            input,
            depth_reversed: meta.depth_reversed,
            motion_scale: sanitize_vec2(meta.motion_scale, [1.0, 1.0]),
            jitter: sanitize_vec2(meta.jitter, [0.0, 0.0]),
            reset: meta.reset,
            capture_seq: None,
            consumer_cb: None,
        }
    }

    fn note_consumer(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        if let Some(slot) = &self.consumer_cb {
            *slot.borrow_mut() = Some(cb.retain());
        }
    }
}

struct SnapshotSlot {
    depth: Tex,
    motion: Tex,
    producer_cb: Option<Cb>,
    producer_mtl4: Option<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>,
    consumer_cb: Rc<RefCell<Option<Cb>>>,
}

impl SnapshotSlot {
    fn is_free(&self) -> bool {
        let done = |cb: &Option<Cb>| cb.as_ref().is_none_or(|c| c.status().0 >= 4);
        let mtl4_done = self
            .producer_mtl4
            .as_ref()
            .is_none_or(|(ev, mark)| ev.signaledValue() >= *mark);
        done(&self.producer_cb) && mtl4_done && done(&self.consumer_cb.borrow())
    }

    fn reclaim(&mut self) {
        if self.producer_cb.as_ref().is_some_and(|c| c.status().0 >= 4) {
            self.producer_cb = None;
        }
        if self
            .producer_mtl4
            .as_ref()
            .is_some_and(|(ev, mark)| ev.signaledValue() >= *mark)
        {
            self.producer_mtl4 = None;
        }
        let mut consumer = self.consumer_cb.borrow_mut();
        if consumer.as_ref().is_some_and(|c| c.status().0 >= 4) {
            *consumer = None;
        }
    }
}

struct PendingCapture {
    slot: usize,
    input: [usize; 2],
    meta: CaptureMeta,
    seq: u64,
}

/// Completion-owned ring of private depth/motion snapshots populated during `UpscalePass` and
/// consumed once at the matching `present`.
#[derive(Default)]
pub(crate) struct InterpInputsCapture {
    key: Option<([usize; 2], MTLPixelFormat, MTLPixelFormat)>,
    slots: Vec<SnapshotSlot>,
    next: usize,
    latest: Option<PendingCapture>,
    /// Monotonic id stamped on each successful capture; untaken overwrites skip an id (a hole).
    next_seq: u64,
    warned_invalid: bool,
    warned_exhausted: bool,
}

/// Next capture sequence id; an untaken prior snapshot burns one id (forward gaps are not holes).
fn next_capture_seq(next_seq: &mut u64, had_untaken: bool) -> u64 {
    if had_untaken {
        *next_seq = next_seq.saturating_add(1);
    }
    *next_seq = next_seq.saturating_add(1);
    *next_seq
}

/// Stale or duplicate capture only: forward gaps from multi-`UpscalePass` overwrites are not holes.
fn capture_seq_is_stale(prev: u64, cur: u64) -> bool {
    cur <= prev
}

/// Whether `on` may show a midpoint this frame.
fn presentable_midpoint(mode: Mode, ready: Option<Duration>) -> Option<Duration> {
    ready.filter(|_| mode == Mode::On)
}

fn valid_capture_textures(
    depth: &ProtocolObject<dyn MTLTexture>,
    motion: &ProtocolObject<dyn MTLTexture>,
) -> Result<([usize; 2], MTLPixelFormat, MTLPixelFormat), String> {
    if depth.textureType() != MTLTextureType::Type2D
        || motion.textureType() != MTLTextureType::Type2D
    {
        return Err("depth/motion texture is not Type2D".into());
    }
    if depth.sampleCount() != 1 || motion.sampleCount() != 1 {
        return Err("depth/motion texture is multisampled".into());
    }
    let (dw, dh) = (depth.width(), depth.height());
    let (mw, mh) = (motion.width(), motion.height());
    if dw == 0 || dh == 0 || dw != mw || dh != mh {
        return Err(format!("depth ({dw}x{dh}) and motion ({mw}x{mh}) size mismatch"));
    }
    let (df, mf) = (depth.pixelFormat(), motion.pixelFormat());
    if !DEPTH_FORMATS.contains(&df) {
        return Err(format!("unsupported depth format {df:?} for frame interpolation"));
    }
    if !MOTION_FORMATS.contains(&mf) {
        return Err(format!("unsupported motion format {mf:?} for frame interpolation"));
    }
    Ok(([dw, dh], df, mf))
}

fn alloc_snapshot_tex(
    dev: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
    [w, h]: [usize; 2],
) -> Result<Tex, String> {
    // SAFETY: positive 2D dimensions validated above; Metal validates the descriptor.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(MTLTextureUsage::ShaderRead);
    dev.newTextureWithDescriptor(&td)
        .ok_or_else(|| format!("no {format:?} snapshot texture ({w}x{h})"))
}

impl InterpInputsCapture {
    /// Snapshot `depth` and `motion` into a private ring slot inside `cb` right at `UpscalePass`,
    /// ordering the copy through `wait` and `update`. Fails closed (clears `latest`) if formats
    /// or dimensions are unsupported or the ring is exhausted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_with_order(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        depth: &ProtocolObject<dyn MTLTexture>,
        motion: &ProtocolObject<dyn MTLTexture>,
        meta: CaptureMeta,
        wait: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>),
        update: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>),
    ) -> bool {
        let key = match valid_capture_textures(depth, motion) {
            Ok(k) => k,
            Err(e) => {
                self.latest = None;
                if !std::mem::replace(&mut self.warned_invalid, true) {
                    tracing::warn!("present interpolation: skipping depth/motion capture: {e}");
                }
                return false;
            }
        };
        let (input, df, mf) = key;
        if self.key != Some(key) {
            self.slots.clear();
            self.next = 0;
            self.latest = None;
            self.key = Some(key);
        }
        for slot in &mut self.slots {
            slot.reclaim();
        }
        let prev_reset = self.latest.as_ref().is_some_and(|p| p.meta.reset);
        let pinned = self.latest.as_ref().map(|p| p.slot);
        let n = self.slots.len();
        let mut chosen = None;
        for i in 0..n {
            let idx = (self.next + i) % n;
            if Some(idx) != pinned && self.slots[idx].is_free() {
                chosen = Some(idx);
                break;
            }
        }
        let slot_idx = match chosen {
            Some(idx) => idx,
            None if n < SNAPSHOT_RING => {
                let (Ok(d), Ok(m)) = (
                    alloc_snapshot_tex(dev, df, input),
                    alloc_snapshot_tex(dev, mf, input),
                ) else {
                    self.latest = None;
                    return false;
                };
                self.slots.push(SnapshotSlot {
                    depth: d,
                    motion: m,
                    producer_cb: None,
                    producer_mtl4: None,
                    consumer_cb: Rc::new(RefCell::new(None)),
                });
                self.slots.len() - 1
            }
            None => {
                self.latest = None;
                if !std::mem::replace(&mut self.warned_exhausted, true) {
                    tracing::warn!("present interpolation: depth/motion snapshot ring exhausted");
                }
                return false;
            }
        };
        let Some(blit) = cb.blitCommandEncoder() else {
            self.latest = None;
            return false;
        };
        wait(&blit);
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        let size = MTLSize {
            width: input[0],
            height: input[1],
            depth: 1,
        };
        let slot = &mut self.slots[slot_idx];
        // SAFETY: slice 0, mip 0 of `input` matches both source and private 2D snapshot formats.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                depth, 0, 0, origin, size, &slot.depth, 0, 0, origin,
            );
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                motion, 0, 0, origin, size, &slot.motion, 0, 0, origin,
            );
        }
        update(&blit);
        blit.endEncoding();
        slot.producer_cb = Some(cb.retain());
        slot.producer_mtl4 = None;
        self.next = slot_idx.wrapping_add(1);
        let seq = next_capture_seq(&mut self.next_seq, self.latest.is_some());
        self.latest = Some(PendingCapture {
            slot: slot_idx,
            input,
            meta: CaptureMeta {
                depth_reversed: meta.depth_reversed,
                motion_scale: sanitize_vec2(meta.motion_scale, [1.0, 1.0]),
                jitter: sanitize_vec2(meta.jitter, [0.0, 0.0]),
                reset: meta.reset || prev_reset,
            },
            seq,
        });
        true
    }

    /// Snapshot `depth` and `motion` into a private ring slot using an open
    /// `MTL4ComputeCommandEncoder`. Returns `Some((depth_dst, motion_dst))` on success so the
    /// caller registers both snapshot textures in Metal 4 transient residency and retains them
    /// until `completion_event >= completion_mark`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_on_mtl4(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        completion_event: &Retained<ProtocolObject<dyn MTLSharedEvent>>,
        completion_mark: u64,
        depth: &ProtocolObject<dyn MTLTexture>,
        motion: &ProtocolObject<dyn MTLTexture>,
        meta: CaptureMeta,
    ) -> Option<(Tex, Tex)> {
        let key = match valid_capture_textures(depth, motion) {
            Ok(k) => k,
            Err(e) => {
                self.latest = None;
                if !std::mem::replace(&mut self.warned_invalid, true) {
                    tracing::warn!("present interpolation: skipping depth/motion capture: {e}");
                }
                return None;
            }
        };
        let (input, df, mf) = key;
        if self.key != Some(key) {
            self.slots.clear();
            self.next = 0;
            self.latest = None;
            self.key = Some(key);
        }
        for slot in &mut self.slots {
            slot.reclaim();
        }
        let prev_reset = self.latest.as_ref().is_some_and(|p| p.meta.reset);
        let pinned = self.latest.as_ref().map(|p| p.slot);
        let n = self.slots.len();
        let mut chosen = None;
        for i in 0..n {
            let idx = (self.next + i) % n;
            if Some(idx) != pinned && self.slots[idx].is_free() {
                chosen = Some(idx);
                break;
            }
        }
        let slot_idx = match chosen {
            Some(idx) => idx,
            None if n < SNAPSHOT_RING => {
                let (Ok(d), Ok(m)) = (
                    alloc_snapshot_tex(dev, df, input),
                    alloc_snapshot_tex(dev, mf, input),
                ) else {
                    self.latest = None;
                    return None;
                };
                self.slots.push(SnapshotSlot {
                    depth: d,
                    motion: m,
                    producer_cb: None,
                    producer_mtl4: None,
                    consumer_cb: Rc::new(RefCell::new(None)),
                });
                self.slots.len() - 1
            }
            None => {
                self.latest = None;
                if !std::mem::replace(&mut self.warned_exhausted, true) {
                    tracing::warn!("present interpolation: depth/motion snapshot ring exhausted");
                }
                return None;
            }
        };
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        let size = MTLSize {
            width: input[0],
            height: input[1],
            depth: 1,
        };
        let slot = &mut self.slots[slot_idx];
        // SAFETY: slice 0, mip 0 of `input` matches both source and private 2D snapshot formats.
        unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                depth, 0, 0, origin, size, &slot.depth, 0, 0, origin,
            );
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                motion, 0, 0, origin, size, &slot.motion, 0, 0, origin,
            );
        }
        slot.producer_cb = None;
        slot.producer_mtl4 = Some((completion_event.clone(), completion_mark));
        let out = (slot.depth.clone(), slot.motion.clone());
        self.next = slot_idx.wrapping_add(1);
        let seq = next_capture_seq(&mut self.next_seq, self.latest.is_some());
        self.latest = Some(PendingCapture {
            slot: slot_idx,
            input,
            meta: CaptureMeta {
                depth_reversed: meta.depth_reversed,
                motion_scale: sanitize_vec2(meta.motion_scale, [1.0, 1.0]),
                jitter: sanitize_vec2(meta.jitter, [0.0, 0.0]),
                reset: meta.reset || prev_reset,
            },
            seq,
        });
        Some(out)
    }

    /// Consume the most recent frame's captured depth/motion inputs, if an `UpscalePass` ran
    /// since the previous present. Returns `None` on non-3D/menu/loading frames (fail closed).
    pub(crate) fn take_latest(&mut self) -> Option<InterpFrameInputs> {
        let pending = self.latest.take()?;
        let slot = self.slots.get(pending.slot)?;
        Some(InterpFrameInputs {
            depth: slot.depth.clone(),
            motion: slot.motion.clone(),
            input: pending.input,
            depth_reversed: pending.meta.depth_reversed,
            motion_scale: pending.meta.motion_scale,
            jitter: pending.meta.jitter,
            reset: pending.meta.reset,
            capture_seq: Some(pending.seq),
            consumer_cb: Some(slot.consumer_cb.clone()),
        })
    }

    #[cfg(test)]
    pub(crate) fn has_latest(&self) -> bool {
        self.latest.is_some()
    }

}

/// Maximum valid absolute motion magnitude (render pixels) before treating a texel as an unwritten
/// sentinel (the title clears unwritten motion texels to `-10000.0`).
#[cfg(test)]
const MOTION_MAX_ABS: f32 = 4096.0;

/// Compute pre-pass that zeroes non-finite, sentinel (`-10000.0`), and out-of-frame (`>= width` or
/// `>= height`) motion vectors before `MTLFXFrameInterpolator` runs so unwritten edge/corner texels
/// fall back to MetalFX's optical flow instead of clamping warps to `(0, 0)` and smearing dark
/// top-left border pixels onto the bottom corners.
const MOTION_SANITIZE_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void sanitize_motion(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = src.get_width();
    uint h = src.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float4 v = src.read(gid);
    uint bx = as_type<uint>(v.x) & 0x7fffffffu;
    uint by = as_type<uint>(v.y) & 0x7fffffffu;
    bool finite = (bx < 0x7f800000u) && (by < 0x7f800000u);
    float lim_x = min(float(w), 4096.0f);
    float lim_y = min(float(h), 4096.0f);
    bool valid = finite && (fabs(v.x) < lim_x) && (fabs(v.y) < lim_y);
    float2 clean = valid ? v.xy : float2(0.0f, 0.0f);
    dst.write(float4(clean, 0.0f, 0.0f), gid);
}"#;

/// CPU mirror of `sanitize_motion` for unit tests.
#[cfg(test)]
pub(crate) fn sanitize_motion_texel(mv: [f32; 2], [w, h]: [usize; 2]) -> [f32; 2] {
    let bx = mv[0].to_bits() & 0x7fff_ffff;
    let by = mv[1].to_bits() & 0x7fff_ffff;
    let finite = bx < 0x7f80_0000 && by < 0x7f80_0000;
    let lim_x = (w as f32).min(MOTION_MAX_ABS);
    let lim_y = (h as f32).min(MOTION_MAX_ABS);
    if finite && mv[0].abs() < lim_x && mv[1].abs() < lim_y {
        mv
    } else {
        [0.0, 0.0]
    }
}

/// What the interpolator needs for one picture and render-input size/format set.
struct Gpu {
    it: Interpolator,
    /// The last two pictures: `pictures[cur]` is written this frame, the other is the previous.
    pictures: [Tex; 2],
    cur: usize,
    /// Sanitized per-frame motion texture (sentinel/NaN/out-of-frame texels zeroed).
    motion_clean: Tex,
    motion_sanitize: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    output: Tex,
    cut: CutDetector,
    /// The command buffer of the last compare and its slot, until the CPU read the difference.
    compared: Option<(Cb, usize)>,
}

/// GPU time of the interpolation command buffers, summed by their completion handlers.
#[derive(Default)]
struct GpuTime {
    ns: AtomicU64,
    n: AtomicU64,
}

/// Filters noisy/phantom `inputs.reset` storms from submission-time TAAU CBV races (e.g.
/// overwritten ring-buffer CBV header returning `jitter=[0,0], reset=true` or non-monotonic
/// frame-counter / disocclusion flags firing repeatedly without GPU-measured scene cuts),
/// while honoring genuine isolated camera-cut resets and always keeping GPU `CutDetector` active.
#[derive(Default)]
struct UpscaleResetFilter {
    /// True once any frame has carried nonzero subpixel jitter (real TAAU/FSR stream).
    saw_nonzero_jitter: bool,
    /// Sliding 16-frame window of `inputs.reset` bits (LSB = newest frame).
    recent_resets: u16,
    /// Latched true when `>= 3` `inputs.reset` fire within 16 frames; clears after 16 quiet frames.
    suppressed: bool,
}

impl UpscaleResetFilter {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn accept(&mut self, reset: bool, jitter: [f32; 2]) -> bool {
        let nonzero_jitter = jitter[0] != 0.0 || jitter[1] != 0.0;
        let zero_jitter_cbv_fallback = reset && !nonzero_jitter && self.saw_nonzero_jitter;
        if nonzero_jitter {
            self.saw_nonzero_jitter = true;
        }
        // Only track non-fallback resets in the storm window so recurring zero-jitter CBV
        // overwrites never latch `suppressed` and swallow genuine jittered camera cuts.
        let candidate = reset && !zero_jitter_cbv_fallback;
        self.recent_resets = (self.recent_resets << 1) | u16::from(candidate);
        if self.recent_resets == 0 {
            self.suppressed = false;
        } else if self.recent_resets.count_ones() >= 3 {
            self.suppressed = true;
        }
        candidate && !self.suppressed
    }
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
    /// Guards against phantom upscaler reset storms without suppressing isolated cuts or GPU CutDetector.
    reset_filter: UpscaleResetFilter,
    /// Last ring `capture_seq` consumed with a real colour; a gap means depth/motion skipped a real.
    last_capture_seq: Option<u64>,
    /// Output holds a midpoint that `on` may present; cleared on any hole.
    ready_picture: bool,
}

impl FrameInterp {
    pub(crate) fn new(mode: Mode) -> Self {
        Self {
            pair: PresentPair::new(mode),
            gpu: None,
            time: Arc::default(),
            window: None,
            diff_max: 0.0,
            reset_filter: UpscaleResetFilter::default(),
            last_capture_seq: None,
            ready_picture: false,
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

    /// The real frame showing `src` is presented at `now` with `inputs` captured from the frame's
    /// `UpscalePass`: keep it, and encode the picture between the previous one and it. Returns how
    /// long after the generated picture the real one is to be shown, when the output holds a
    /// midpoint and the mode is `on`.
    #[cfg(test)]
    pub(crate) fn real_frame(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        inputs: Option<InterpFrameInputs>,
        now: Instant,
    ) -> Option<Duration> {
        self.real_frame_with_fence(dev, queue, src, inputs, now, None, None, None)
    }

    /// Like [`Self::real_frame`], optionally relaying an ordered queue's persistent fence or
    /// pending shared-event wait into the copy blit that reads `src`.
    /// `on_commit` runs only after that CB is really committed — never on bypass early-returns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn real_frame_with_fence(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        inputs: Option<InterpFrameInputs>,
        now: Instant,
        queue_fence: Option<&ProtocolObject<dyn MTLFence>>,
        queue_event: Option<(&ProtocolObject<dyn MTLSharedEvent>, u64)>,
        on_commit: Option<&dyn Fn()>,
    ) -> Option<Duration> {
        if self.pair.mode() == Mode::Off {
            return None;
        }
        if MOVIE_PLANE_ACTIVE.load(Relaxed) {
            if let Some(g) = &mut self.gpu {
                g.compared = None;
            }
            self.reset_filter.reset();
            self.ready_picture = false;
            self.last_capture_seq = None;
            self.pair.bypass_movie(now);
            return None;
        }
        let Some(inputs) = inputs else {
            if let Some(g) = &mut self.gpu {
                g.compared = None;
            }
            self.reset_filter.reset();
            self.ready_picture = false;
            self.last_capture_seq = None;
            self.pair.bypass_no_inputs(now);
            self.log(now);
            return None;
        };
        if valid_capture_textures(&inputs.depth, &inputs.motion).is_err()
            || [inputs.depth.width(), inputs.depth.height()] != inputs.input
        {
            if let Some(g) = &mut self.gpu {
                g.compared = None;
            }
            self.reset_filter.reset();
            self.ready_picture = false;
            self.last_capture_seq = None;
            self.pair.bypass_no_inputs(now);
            self.log(now);
            return None;
        }
        // Stale/duplicate seq only: multi-UpscalePass overwrites burn ids (forward gaps) on purpose.
        if let (Some(prev), Some(cur)) = (self.last_capture_seq, inputs.capture_seq) {
            if capture_seq_is_stale(prev, cur) {
                if let Some(g) = &mut self.gpu {
                    g.compared = None;
                }
                self.reset_filter.reset();
                self.ready_picture = false;
                self.pair.note_capture_hole();
            }
        }
        if let Some(seq) = inputs.capture_seq {
            self.last_capture_seq = Some(seq);
        }
        let picture = Picture {
            size: [src.width(), src.height()],
            format: src.pixelFormat().0,
            input: inputs.input,
            depth_format: inputs.depth.pixelFormat().0,
            motion_format: inputs.motion.pixelFormat().0,
        };
        if let Some(diff) = self.gpu.as_mut().and_then(Gpu::last_diff) {
            self.diff_max = self.diff_max.max(diff);
            if is_cut(diff) {
                self.pair.cut();
            }
        }
        if self.reset_filter.accept(inputs.reset, inputs.jitter) {
            self.pair.arm_reset(ResetReason::Upscale);
            self.ready_picture = false;
        }
        let step = self.pair.real_frame(now, picture);
        match step {
            Step::Off => return None,
            Step::Bypass => {
                // Advance colour history without a midpoint so a mere hitch need not MetalFX-reset.
                self.advance_colour_history(queue, src, queue_fence, queue_event);
                self.ready_picture = false;
                self.log(now);
                return None;
            }
            Step::Keep => {
                self.gpu = Gpu::new(dev, src, &inputs)
                    .inspect_err(|e| tracing::warn!("present interpolation: no interpolator: {e}"))
                    .ok();
                self.ready_picture = false;
            }
            Step::Encode { .. } => {}
        }
        let shown = self.encode(queue, src, &inputs, step, queue_fence, queue_event, on_commit);
        self.log(now);
        shown
    }

    /// Copy `src` into the picture ring and flip the slot (no interpolate, no `on_commit`).
    fn advance_colour_history(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        queue_fence: Option<&ProtocolObject<dyn MTLFence>>,
        queue_event: Option<(&ProtocolObject<dyn MTLSharedEvent>, u64)>,
    ) {
        let Some(g) = &mut self.gpu else {
            return;
        };
        g.compared = None;
        let Some(cb) = queue.commandBuffer() else {
            return;
        };
        if let Some((ev, val)) = queue_event
            && val > 0
            && ev.signaledValue() < val
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(ev), val);
        }
        let Some(blit) = cb.blitCommandEncoder() else {
            return;
        };
        if let Some(qf) = queue_fence {
            blit.waitForFence(qf);
        }
        // SAFETY: same format/size/sample count as when the picture slot was allocated from `src`.
        unsafe { blit.copyFromTexture_toTexture(src, &g.pictures[g.cur]) };
        if let Some(qf) = queue_fence {
            blit.updateFence(qf);
        }
        blit.endEncoding();
        cb.commit();
        g.cur ^= 1;
    }

    /// Copies `src` into the next picture and, for an encode step, encodes the interpolation with
    /// real depth, motion vectors, jitter, motion scale, and history reset.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        inputs: &InterpFrameInputs,
        step: Step,
        queue_fence: Option<&ProtocolObject<dyn MTLFence>>,
        queue_event: Option<(&ProtocolObject<dyn MTLSharedEvent>, u64)>,
        on_commit: Option<&dyn Fn()>,
    ) -> Option<Duration> {
        self.ready_picture = false;
        let Some(g) = &mut self.gpu else {
            self.pair.failed();
            return None;
        };
        let cb = queue.commandBuffer()?;
        if let Some((ev, val)) = queue_event
            && val > 0
            && ev.signaledValue() < val
        {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(ev), val);
        }
        let blit = cb.blitCommandEncoder()?;
        if let Some(qf) = queue_fence {
            blit.waitForFence(qf);
        }
        // SAFETY: the same format, size and sample count (the picture was made from `src`).
        unsafe { blit.copyFromTexture_toTexture(src, &g.pictures[g.cur]) };
        if let Some(qf) = queue_fence {
            blit.updateFence(qf);
        }
        blit.endEncoding();
        g.cut.luma(&cb, &g.pictures[g.cur], g.cur)?;
        let mut shown = None;
        if let Step::Encode {
            reset,
            delta,
            ready,
        } = step
        {
            g.sanitize_motion(&cb, &inputs.motion)?;
            let frame = InterpolateFrame {
                color: &g.pictures[g.cur],
                prev_color: &g.pictures[g.cur ^ 1],
                depth: &inputs.depth,
                motion: &g.motion_clean,
                output: &g.output,
                jitter: inputs.jitter,
                motion_scale: inputs.motion_scale,
                depth_reversed: inputs.depth_reversed,
                delta_seconds: delta.as_secs_f32(),
                near: CAMERA[0],
                far: CAMERA[1],
                fov_degrees: CAMERA[2],
                reset,
                fence: None,
            };
            if !reset {
                g.cut.compare(&cb, g.cur)?;
            }
            let encoded = g.it.encode(&cb, &frame).and_then(|()| {
                if !reset {
                    g.compared = Some((cb.clone(), g.cur));
                    g.cut.hold(&cb, &g.pictures[g.cur], &g.output)
                } else {
                    g.compared = None;
                    Ok(())
                }
            });
            match encoded {
                Ok(()) => {
                    count(Metric::InterpEncodes, 1);
                    shown = presentable_midpoint(self.pair.mode(), ready);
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
                    g.compared = None;
                    self.pair.failed();
                    self.pair.arm_reset(ResetReason::Failed);
                }
            }
            inputs.note_consumer(&cb);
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
        // m3_submit_epoch advances only for a really committed CB (not bypass paths).
        if let Some(on_commit) = on_commit {
            on_commit();
        }
        g.cur ^= 1;
        self.ready_picture = shown.is_some();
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

    #[cfg(test)]
    pub(crate) fn counters(&self) -> Counters {
        self.pair.counters
    }

    #[cfg(test)]
    pub(crate) fn ready_picture(&self) -> bool {
        self.ready_picture
    }

    #[cfg(test)]
    pub(crate) fn set_ready_picture_for_test(&mut self, ready: bool) {
        self.ready_picture = ready;
    }

    #[cfg(test)]
    pub(crate) fn last_capture_seq(&self) -> Option<u64> {
        self.last_capture_seq
    }

    #[cfg(test)]
    pub(crate) fn set_last_capture_seq_for_test(&mut self, seq: Option<u64>) {
        self.last_capture_seq = seq;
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

    /// Put-off / held present: drop history so the next real frame cannot blend a stale pair.
    #[allow(dead_code)] // wired from present put-off hold outside this module
    pub(crate) fn bypass_put_off(&mut self, now: Instant) {
        if self.pair.mode() == Mode::Off {
            return;
        }
        if let Some(g) = &mut self.gpu {
            g.compared = None;
        }
        self.reset_filter.reset();
        self.ready_picture = false;
        self.last_capture_seq = None;
        self.pair.bypass_put_off(now);
    }
}

fn compile_motion_sanitize(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(MOTION_SANITIZE_MSL), None)
        .map_err(|e| format!("motion sanitize MSL compile failed: {}", e.localizedDescription()))?;
    let func = lib
        .newFunctionWithName(&NSString::from_str("sanitize_motion"))
        .ok_or_else(|| "sanitize_motion kernel missing".to_string())?;
    dev.newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| format!("motion sanitize PSO failed: {}", e.localizedDescription()))
}

impl Gpu {
    /// An interpolator for pictures like `src` and real depth/motion inputs matching `inputs`.
    fn new(
        dev: &ProtocolObject<dyn MTLDevice>,
        src: &ProtocolObject<dyn MTLTexture>,
        inputs: &InterpFrameInputs,
    ) -> Result<Self, String> {
        let format = src.pixelFormat();
        if !FORMATS.contains(&format) {
            return Err(format!(
                "{format:?} is not a colour format the interpolator was measured with"
            ));
        }
        let output = [src.width(), src.height()];
        let desc = InterpolateDesc {
            input: inputs.input,
            output,
            color: format,
            depth: inputs.depth.pixelFormat(),
            motion: inputs.motion.pixelFormat(),
            output_format: format,
        };
        let it = Interpolator::new(dev, desc)?;
        let [color, _, motion_usage, out] = it.usage();
        let read = MTLTextureUsage::ShaderRead;
        let write = MTLTextureUsage::ShaderWrite;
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
        let motion_sanitize = compile_motion_sanitize(dev)?;
        Ok(Gpu {
            pictures: [
                tex(format, output, color | read)?,
                tex(format, output, color | read)?,
            ],
            cur: 0,
            motion_clean: tex(desc.motion, desc.input, motion_usage | read | write)?,
            motion_sanitize,
            // A render target too: the hold copies the real picture over it at a cut.
            output: tex(format, output, out | read | target)?,
            it,
            cut: CutDetector::new(dev)?,
            compared: None,
        })
    }

    /// Sanitizes `src` into `self.motion_clean` on `cb` before `MTLFXFrameInterpolator` reads it.
    fn sanitize_motion(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        src: &ProtocolObject<dyn MTLTexture>,
    ) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.motion_sanitize);
        // SAFETY: `src` (ShaderRead) and `self.motion_clean` (ShaderWrite) match the kernel bindings.
        unsafe {
            e.setTexture_atIndex(Some(src), 0);
            e.setTexture_atIndex(Some(&self.motion_clean), 1);
        }
        let w = src.width();
        let h = src.height();
        let groups = MTLSize {
            width: w.div_ceil(16),
            height: h.div_ceil(16),
            depth: 1,
        };
        let threads = MTLSize {
            width: 16,
            height: 16,
            depth: 1,
        };
        e.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        e.endEncoding();
        Some(())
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
        skipped_cadence: now.skipped_cadence - before.skipped_cadence,
        skipped_slow: now.skipped_slow - before.skipped_slow,
        skipped_no_inputs: now.skipped_no_inputs - before.skipped_no_inputs,
        skipped_put_off: now.skipped_put_off - before.skipped_put_off,
        skipped_no_drawable: now.skipped_no_drawable - before.skipped_no_drawable,
        deferred: now.deferred - before.deferred,
        failed: now.failed - before.failed,
        reset_picture: now.reset_picture - before.reset_picture,
        reset_slow: now.reset_slow - before.reset_slow,
        reset_no_inputs: now.reset_no_inputs - before.reset_no_inputs,
        reset_movie: now.reset_movie - before.reset_movie,
        reset_put_off: now.reset_put_off - before.reset_put_off,
        reset_capture_hole: now.reset_capture_hole - before.reset_capture_hole,
        reset_cut: now.reset_cut - before.reset_cut,
        reset_upscale: now.reset_upscale - before.reset_upscale,
        reset_failed: now.reset_failed - before.reset_failed,
        reset_caller: now.reset_caller - before.reset_caller,
    }
}

/// One log line for a window of `secs` seconds: real frames, generated ones shown, both per
/// second, each counter, the largest cut metric, and the mean GPU time of one interpolation (with
/// its copy). `real_fps` is native only ([`native_fps`]); `presented_fps` adds generated frames.
fn log_line(mode: Mode, c: &Counters, secs: f64, gpu_ms: Option<f64>, diff_max: f32) -> String {
    let presented = c.real + c.shown;
    let presented_fps = if secs > 0.0 {
        presented as f64 / secs
    } else {
        0.0
    };
    let gpu = gpu_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}"));
    let mut line = format!(
        "present interpolation: mode={mode:?} real={} real_fps={:.1} shown={} presented={presented} \
         presented_fps={:.1} encodes={} ready={} warm_up={} resets={} stalls={} cuts={} \
         cut_diff_max={diff_max:.3} skipped_pace={} skipped_slow={} skipped_no_inputs={} \
         skipped_no_drawable={} deferred={} failed={} interp_gpu_ms={gpu}",
        c.real,
        native_fps(c.real, secs),
        c.shown,
        presented_fps,
        c.encodes,
        c.ready,
        c.warm_up,
        c.resets,
        c.stalls,
        c.cuts,
        c.skipped_pace,
        c.skipped_slow,
        c.skipped_no_inputs,
        c.skipped_no_drawable,
        c.deferred,
        c.failed,
    );
    // Append only when a site fired so older exact log-line asserts stay stable at all-zero.
    if let Some(reasons) = c.reset_reasons_tag() {
        line.push_str(" reset_by=");
        line.push_str(&reasons);
    }
    line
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

/// Pacing, put-off bypass, motion-scale contract, plane-0/HUD separation, native-FPS log.
#[cfg(test)]
mod pacing_cost_tests {
    use super::*;
    use crate::present_pair::{PresentPair, READY_MAX, Step, native_fps};

    #[test]
    fn log_line_real_fps_is_native_only() {
        let window = Counters {
            real: 64,
            shown: 56,
            encodes: 64,
            ready: 60,
            ..Default::default()
        };
        let line = log_line(Mode::On, &window, 8.0, None, 0.0);
        assert!(line.contains("real_fps=8.0"), "{line}");
        assert!(line.contains("presented_fps=15.0"), "{line}");
        assert_eq!(native_fps(window.real, 8.0), 8.0);
        assert_ne!(native_fps(window.real, 8.0), native_fps(window.real + window.shown, 8.0));
    }

    #[test]
    fn motion_scale_defaults_to_render_pixels_and_preserves_sign() {
        // MetalFX: displacement in render pixels; +X right, +Y down with scale [1,1].
        assert_eq!(sanitize_vec2([1.0, 1.0], [1.0, 1.0]), [1.0, 1.0]);
        assert_eq!(sanitize_vec2([-16.0, 12.0], [1.0, 1.0]), [-16.0, 12.0]);
        assert_eq!(
            sanitize_motion_texel([-16.0, 12.0], [1280, 720]),
            [-16.0, 12.0],
            "in-frame signed render-pixel motion must pass through"
        );
        assert_eq!(
            sanitize_vec2([f32::NAN, 1.0], [1.0, 1.0]),
            [1.0, 1.0],
            "non-finite scale falls back to identity render pixels"
        );
    }

    #[test]
    fn put_off_bypass_clears_history_without_showing() {
        let mut fi = FrameInterp::new(Mode::On);
        let before = fi.counters();
        fi.bypass_put_off(Instant::now());
        let c = fi.counters();
        assert_eq!(c.skipped_put_off, before.skipped_put_off + 1);
        assert_eq!(c.shown, 0);
        assert_eq!(c.deferred, 0);
        assert!(c.resets >= before.resets);
    }

    #[test]
    fn ready_max_is_at_most_twenty_ms() {
        assert_eq!(READY_MAX, Duration::from_millis(20));
    }

    #[test]
    fn ui_and_movie_paths_bypass_so_hud_is_not_scene_interpolated() {
        // Plane-0 only reaches encode; missing UpscalePass (menus/HUD-only) and movie planes
        // fail closed via bypass — they must not feed MetalFX as scene content.
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        pair.bypass_no_inputs(t);
        pair.bypass_movie(t);
        assert_eq!(pair.counters.skipped_no_inputs, 1);
        assert_eq!(pair.counters.shown, 0);
        assert_eq!(pair.counters.ready, 0);
    }

    /// Cadence: a real gap over 1.5× paced skips the midpoint (ready stays unset).
    #[test]
    fn cadence_skip_leaves_ready_none_so_real_is_not_deferred() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, Duration::from_millis(80));
        let t = Instant::now();
        let pic = crate::present_pair::Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120, 160, 200] {
            let _ = pair.real_frame(t + Duration::from_millis(at), pic);
        }
        let step = pair.real_frame(t + Duration::from_millis(270), pic);
        assert!(
            matches!(step, Step::Encode { ready: None, .. }),
            "over-interval real must not return a deferral, got {step:?}"
        );
        assert_eq!(pair.counters.skipped_cadence, 1);
    }

    /// Phone / HUD overlays are never the interpolated colour: only bypass paths, no encodes.
    #[test]
    fn phone_and_hud_bypass_never_encodes_a_midpoint() {
        let mut fi = FrameInterp::new(Mode::On);
        fi.bypass_put_off(Instant::now()); // put-off hole (held draw) also fails closed
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        pair.bypass_no_inputs(t); // HUD-only / no UpscalePass
        pair.bypass_movie(t); // phone / movie plane
        assert_eq!(fi.counters().skipped_put_off, 1);
        assert_eq!(pair.counters.skipped_no_inputs, 1);
        assert_eq!(pair.counters.encodes, 0);
        assert_eq!(pair.counters.ready, 0);
    }

    /// Untaken overwrite still burns a seq id; forward gaps are not stale.
    #[test]
    fn untaken_capture_seq_skips_an_id_but_forward_gap_is_not_stale() {
        let mut seq = 0u64;
        assert_eq!(next_capture_seq(&mut seq, false), 1);
        assert_eq!(next_capture_seq(&mut seq, false), 2);
        // Put-off / multi-UpscalePass left latest untaken; next capture burns id 3 and stamps 4.
        assert_eq!(next_capture_seq(&mut seq, true), 4);
        assert!(
            !capture_seq_is_stale(2, 4),
            "forward gap from overwrite must not reset steady presents"
        );
        assert!(capture_seq_is_stale(4, 4), "duplicate seq is stale");
        assert!(capture_seq_is_stale(4, 3), "rewound seq is stale");
        let wait = Some(Duration::from_millis(20));
        assert_eq!(presentable_midpoint(Mode::On, wait), wait);
        assert_eq!(presentable_midpoint(Mode::Check, wait), None);
    }

    /// Stale capture seq still resets; forward multi-capture gaps and put-off bypass clear ready.
    #[test]
    fn stale_capture_seq_resets_forward_gap_does_not() {
        let mut pair = PresentPair::new(Mode::On);
        let t = Instant::now();
        let pic = crate::present_pair::Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 40, 80, 120] {
            let _ = pair.real_frame(t + Duration::from_millis(at), pic);
        }
        let ready_before = pair.counters.ready;
        pair.note_capture_hole();
        assert_eq!(pair.counters.skipped_put_off, 1);
        assert_eq!(pair.counters.ready, ready_before);
        assert_eq!(pair.counters.reset_capture_hole, 1);
        match pair.real_frame(t + Duration::from_millis(160), pic) {
            Step::Encode {
                reset: true,
                ready: None,
                ..
            } => {}
            other => panic!("after capture hole, generated must not be ready, got {other:?}"),
        }
        let mut fi = FrameInterp::new(Mode::On);
        fi.set_last_capture_seq_for_test(Some(2));
        fi.set_ready_picture_for_test(true);
        // Multi-UpscalePass overwrite: seq jumps 2 → 4; must not look stale.
        assert!(!capture_seq_is_stale(2, 4));
        assert!(capture_seq_is_stale(
            fi.last_capture_seq().unwrap(),
            fi.last_capture_seq().unwrap()
        ));
        fi.bypass_put_off(Instant::now());
        assert!(!fi.ready_picture(), "bypass must clear ready picture");
        assert_eq!(fi.last_capture_seq(), None);
        assert_eq!(fi.counters().skipped_put_off, 1);
        assert_eq!(fi.counters().reset_put_off, 1);
    }

    /// Log line names the dominant reset site when reasons are non-zero.
    #[test]
    fn log_line_surfaces_reset_reason_breakdown() {
        let window = Counters {
            real: 64,
            encodes: 64,
            warm_up: 60,
            resets: 51,
            reset_capture_hole: 48,
            reset_upscale: 3,
            ..Default::default()
        };
        let line = log_line(Mode::On, &window, 8.0, None, 0.0);
        assert!(line.contains("reset_by=capture_hole:48,upscale:3"), "{line}");
        assert!(line.contains("resets=51"), "{line}");
    }

    /// Mere slow hitch: skipped_slow only; reset_slow stays 0 (stalls still use reset_slow).
    #[test]
    fn mere_slow_bypass_is_not_counted_as_a_history_reset() {
        let mut pair = PresentPair::with_slow_frame(Mode::On, Duration::from_millis(42));
        let t = Instant::now();
        let pic = crate::present_pair::Picture {
            size: [1920, 1080],
            format: 70,
            input: [1280, 720],
            depth_format: 252,
            motion_format: 65,
        };
        for at in [0u64, 33, 66, 99] {
            let _ = pair.real_frame(t + Duration::from_millis(at), pic);
        }
        let resets_before = pair.counters.resets;
        assert!(matches!(
            pair.real_frame(t + Duration::from_millis(142), pic),
            Step::Bypass
        ));
        assert_eq!(pair.counters.skipped_slow, 1);
        assert_eq!(pair.counters.reset_slow, 0);
        assert_eq!(pair.counters.resets, resets_before);
    }
}

/// `m3_submit_epoch` must advance only when an interp CB is committed (not on bypass).
#[cfg(test)]
mod m3_epoch_tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::metalfx_interpolate::tests::{SIZE, gpu, square, square_x};
    use crate::present_pair::Mode;
    use std::time::{Duration, Instant};

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn half_bits(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&exp), "{v} is not a normal half");
        (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
    }

    fn square_inputs(
        m: &crate::metal::Metal,
        q: &ProtocolObject<dyn MTLCommandQueue>,
        x: usize,
        motion_x: f32,
    ) -> InterpFrameInputs {
        let [w, h] = SIZE;
        let mut depth_bytes = Vec::with_capacity(w * h * 4);
        let mut mv_bytes = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for px in 0..w {
                let mv = if (x..x + 16).contains(&px) && (37..53).contains(&y) {
                    [motion_x, 0.0]
                } else {
                    [0.0, 0.0]
                };
                let d: f32 = if mv != [0.0, 0.0] { 0.75 } else { 0.0 };
                depth_bytes.extend_from_slice(&d.to_le_bytes());
                mv_bytes.extend_from_slice(&half_bits(mv[0]).to_le_bytes());
                mv_bytes.extend_from_slice(&half_bits(mv[1]).to_le_bytes());
            }
        }
        // SAFETY: positive 2D dimensions; Metal validates at creation.
        let mk = |format, bytes: &[u8]| {
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format, w, h, false,
                )
            };
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(MTLTextureUsage::ShaderRead);
            let t = m.dev.newTextureWithDescriptor(&td).expect("texture");
            let row = bytes.len() / h;
            let ptr = NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap();
            // SAFETY: `bytes` outlives the copy into a new shared staging buffer.
            let src = unsafe {
                m.dev.newBufferWithBytes_length_options(
                    ptr,
                    bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .expect("staging");
            let cb = q.commandBuffer().unwrap();
            let blit = cb.blitCommandEncoder().unwrap();
            // SAFETY: buffer holds `h` rows of `row` bytes matching `w x h`.
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &src, 0, row, row * h,
                    MTLSize { width: w, height: h, depth: 1 },
                    &t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            blit.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            t
        };
        InterpFrameInputs::from_textures(
            mk(MTLPixelFormat::R32Float, &depth_bytes),
            mk(MTLPixelFormat::RG16Float, &mv_bytes),
            CaptureMeta {
                depth_reversed: true,
                motion_scale: [1.0, 1.0],
                jitter: [0.125, -0.25],
                reset: false,
            },
        )
    }

    #[test]
    fn bypass_no_inputs_leaves_m3_submit_epoch_unchanged() {
        let Some((m, _)) = gpu() else { return };
        let queue = m.create_queue().unwrap();
        let mut fi = FrameInterp::new(Mode::On);
        let frame = square(&m, &queue.0, square_x(0));
        let before = queue.m3_submit_epoch();
        let bump = || queue.bump_m3_submit_epoch();
        assert_eq!(
            fi.real_frame_with_fence(
                &m.dev,
                &queue.0,
                &frame,
                None,
                Instant::now(),
                None,
                None,
                Some(&bump),
            ),
            None,
            "no-input bypass must not defer a real frame"
        );
        assert_eq!(
            queue.m3_submit_epoch(),
            before,
            "no-input bypass must not bump m3_submit_epoch"
        );
        let c = fi.counters();
        assert_eq!(c.skipped_no_inputs, 1);
        assert_eq!(c.deferred, 0);
        assert_eq!(c.shown, 0);
    }

    #[test]
    fn bypass_movie_leaves_m3_submit_epoch_unchanged() {
        let Some((m, _)) = gpu() else { return };
        let queue = m.create_queue().unwrap();
        set_movie_plane_active(false);
        let mut fi = FrameInterp::new(Mode::On);
        let frame = square(&m, &queue.0, square_x(0));
        let inputs = square_inputs(&m, &queue.0, square_x(0), 0.0);
        set_movie_plane_active(true);
        let before = queue.m3_submit_epoch();
        let bump = || queue.bump_m3_submit_epoch();
        assert_eq!(
            fi.real_frame_with_fence(
                &m.dev,
                &queue.0,
                &frame,
                Some(inputs),
                Instant::now(),
                None,
                None,
                Some(&bump),
            ),
            None,
            "movie bypass must not defer a real frame"
        );
        set_movie_plane_active(false);
        assert_eq!(
            queue.m3_submit_epoch(),
            before,
            "movie bypass must not bump m3_submit_epoch"
        );
        let c = fi.counters();
        assert_eq!(c.deferred, 0);
        assert_eq!(c.shown, 0);
    }

    #[test]
    fn real_generated_frame_advances_m3_submit_epoch_once() {
        let Some((m, _)) = gpu() else { return };
        let queue = m.create_queue().unwrap();
        let mut fi = FrameInterp::new(Mode::On);
        let start = Instant::now();
        let bump = || queue.bump_m3_submit_epoch();
        let mut saw_shown = false;
        for n in 0..5u64 {
            let frame = square(&m, &queue.0, square_x(n as usize));
            let inputs = square_inputs(&m, &queue.0, square_x(n as usize), -16.0);
            let before = queue.m3_submit_epoch();
            let shown = fi.real_frame_with_fence(
                &m.dev,
                &queue.0,
                &frame,
                Some(inputs),
                start + ms(40 * n),
                None,
                None,
                Some(&bump),
            );
            let after = queue.m3_submit_epoch();
            assert_eq!(after, before + 1, "each encode commit bumps epoch once (n={n})");
            if shown.is_some() {
                saw_shown = true;
                assert_eq!(after - before, 1, "generated frame advances epoch exactly once");
            }
        }
        let cb = queue.0.commandBuffer().unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(saw_shown, "expected a ready midpoint");
    }
}

#[cfg(test)]
#[path = "present_interp_tests.rs"]
mod tests;
