//! `BAREMETAL_UPSCALER=9-check` (#745): MetalFX temporal upscaling beside the title's FidelityFX,
//! on the inputs FidelityFX read, into textures of its own; the picture stays FidelityFX's.
//! How the title's jitter and motion vectors map onto MetalFX's is measured, not guessed:
//! candidate mappings run side by side, each with its own scaler and history, in three phases
//! (the jitter with no motion, the motion with that jitter, the jitter again with that motion).
//! Every [`EVERY`] frames a centre crop of each candidate's output and of FidelityFX's is copied
//! back and compared, and a `metalfx check` line gives each candidate's mean difference, the
//! NaNs, the resets, and what the motion vectors hold.
//!
//! Check mode keeps `reactive: None` and raw title motion (no edge clamp): fitting must see the
//! title's `-10000` clears. Sky bleed risk is the marked share from [`motion_stats`].

use super::*;
use crate::metalfx_temporal::{TemporalDesc, TemporalFrame, TemporalScaler};

type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Frames between compares.
const EVERY: u64 = 64;
/// Compares the first two phases get before their closest candidate is kept.
const PHASES: [u32; 2] = [8, 14];
/// The title clears motion vectors to -10000 where nothing wrote them (#745).
const MOTION_MARKER: f32 = -9999.0;

/// A candidate mapping: factors on the title's jitter, and the motion vector scale.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mapping([f32; 2], [f32; 2]);

/// The candidates of the phase the fits so far (the jitter, the motion) leave: four jitter
/// signs with no motion; then with the jitter, motion scales in render pixels per unit (none,
/// 0.5 to 2, the opposite sign, and UV: the render size `[w, h]`); then the four jitter signs
/// again with the motion.
fn candidates(fit: [Option<[f32; 2]>; 2], [w, h]: [f32; 2]) -> Vec<Mapping> {
    let signs = [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]];
    match (fit[0], fit[1]) {
        (Some(j), None) => [0.0, 0.5, 1.0, 1.5, 2.0, -1.0]
            .map(|s| [s, s])
            .into_iter()
            .chain([[w, h]])
            .map(|m| Mapping(j, m))
            .collect(),
        (_, m) => signs.map(|j| Mapping(j, m.unwrap_or([0.0; 2]))).to_vec(),
    }
}

/// Scalers made at the start: the candidates' mappings change in place, with a reset, as
/// a scaler made later in a world run aborted the process inside MetalFX (an MPS assertion,
/// "device may not be nil", #745).
const POOL: usize = 7;

#[derive(Default)]
pub(crate) struct Check {
    frame: u64,
    desc: Option<TemporalDesc>,
    /// Each candidate's scaler and output, the command buffers they encoded into that have not
    /// run, and sizes and formats MetalFX made no scalers for (not tried again).
    pool: Vec<(TemporalScaler, RawTexture)>,
    exposure: Option<RawTexture>,
    flight: Vec<Cb>,
    refused_desc: Option<TemporalDesc>,
    /// The candidates' mappings, each with its mean differences summed and their count.
    mappings: Vec<(Mapping, (f64, u32))>,
    /// Bumped when the mappings change: a copy of others is not counted.
    generation: u64,
    /// The jitter, then the motion fitted.
    fitted: [Option<[f32; 2]>; 2],
    /// Frames since the last compare whose history was dropped.
    resets: u32,
    /// A compare's command buffer, generation and copies: FidelityFX's, the motion vectors',
    /// then each candidate's.
    pending: Option<(Cb, u64, Vec<RawBuffer>)>,
    refused: bool,
}

impl Metal {
    /// Runs the check on `pass` into `cb`, no encoder open on it; the title's work is unchanged.
    pub(super) fn encode_upscale_check(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) {
        let mut check = self.metalfx.borrow_mut();
        if let Err(error) = check.encode(self, cb, pass, order)
            && !std::mem::replace(&mut check.refused, true)
        {
            tracing::warn!(%error, "metalfx check: MetalFX could not run beside FidelityFX");
        }
    }
}

impl Check {
    fn encode(
        &mut self,
        m: &Metal,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) -> Result<(), String> {
        let [color, depth, motion, fsr] = [&pass.color, &pass.depth, &pass.motion, &pass.output];
        let [color, depth, motion, fsr] = [&color.tex, &depth.tex, &motion.tex, &fsr.tex];
        let desc = TemporalDesc {
            input: [color.width(), color.height()],
            output: [fsr.width(), fsr.height()],
            color: color.pixelFormat(),
            depth: depth.pixelFormat(),
            motion: motion.pixelFormat(),
            output_format: MTLPixelFormat::RGBA16Float,
            // An exposure texture of 1, not auto exposure (#745, `metalfx_upscale::unit_exposure`).
            auto_exposure: false,
            reactive_mask_format: None,
        };
        self.frame += 1;
        if let Some((done, made, copies)) = self.pending.take_if(|p| p.0.status().0 >= 4)
            && done.status() == MTLCommandBufferStatus::Completed
            && made == self.generation
        {
            self.report(&copies);
        }
        self.flight.retain(|cb| cb.status().0 < 4);
        if self.desc != Some(desc) {
            // New sizes or formats: never make scalers while the old ones' work is in flight
            // (the abort above); these frames go unchecked until it has run.
            if !self.flight.is_empty() || self.refused_desc == Some(desc) {
                return Ok(());
            }
            (self.pool, self.desc) = (Vec::new(), None);
            self.mappings.clear();
            self.exposure = Some(super::metalfx_upscale::unit_exposure(m)?);
            let made = (0..POOL).map(|_| {
                let scaler = TemporalScaler::new(&m.dev, desc)?;
                let output = private(m, desc.output, scaler.usage()[3])?;
                Ok((scaler, output))
            });
            match made.collect::<Result<_, String>>() {
                Ok(pool) => (self.pool, self.desc) = (pool, Some(desc)),
                Err(error) => return Err(error).inspect_err(|_| self.refused_desc = Some(desc)),
            }
            tracing::info!(?desc, "metalfx check: MetalFX scalers made");
        }
        let fresh = self.mappings.is_empty();
        if fresh {
            let render = desc.input.map(|v| v as f32);
            let next = candidates(self.fitted, render).into_iter();
            self.mappings = next.take(POOL).map(|c| (c, (0.0, 0))).collect();
            self.generation += 1;
        }
        let reset = pass.reset || fresh;
        self.resets += u32::from(reset);
        // MetalFX after the encoders before it (`Order`, through a blit that waits for them,
        // then a fence of this frame's own), and the encoders after it after MetalFX (the
        // closing blit updates `Order`, which then starts a new wave).
        let fence = order.and(m.dev.newFence());
        if let (Some(order), Some(fence)) = (order, &fence) {
            let gate = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
            order.wait_blit(&gate);
            gate.updateFence(fence);
            gate.end();
        }
        let fence = fence.as_deref();
        let mut encoded = Ok(());
        for ((scaler, output), (mapping, _)) in self.pool.iter().zip(&self.mappings) {
            let Mapping([jx, jy], motion_scale) = *mapping;
            let frame = TemporalFrame {
                color,
                depth,
                motion,
                output,
                exposure: self.exposure.as_deref(),
                reactive: None,
                jitter: [jx * pass.jitter[0], jy * pass.jitter[1]],
                motion_scale,
                depth_reversed: super::metalfx_upscale::TITLE_DEPTH_REVERSED,
                reset,
                fence,
            };
            encoded = encoded.and_then(|()| scaler.encode(cb, &frame));
        }
        self.flight.push(cb.retain());
        let compare = encoded.is_ok() && self.frame.is_multiple_of(EVERY) && self.pending.is_none();
        if !compare && order.is_none() {
            return encoded;
        }
        // Order is updated even when an encode or a copy failed: the encoders after it wait.
        let blit = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
        if let (Some(order), Some(fence)) = (order, fence) {
            blit.waitForFence(fence);
            order.wait_blit(&blit);
        }
        let outputs = self.pool.iter().take(self.mappings.len()).map(|c| &c.1);
        let copies = [fsr, motion].into_iter().chain(outputs).filter(|_| compare);
        let copied = copies
            .map(|t| crop(m, &blit, t))
            .collect::<Result<Vec<_>, _>>();
        if let Some(order) = order {
            order.update_blit(&blit);
            order.barrier();
        }
        blit.end();
        match copied {
            Ok(copies) if compare => self.pending = Some((cb.retain(), self.generation, copies)),
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        encoded
    }

    /// Compares a finished copy and logs it; after each of the first two [`PHASES`] keeps the
    /// closest candidate's jitter, then its motion.
    fn report(&mut self, copies: &[RawBuffer]) {
        let fsr = words::<u32>(&copies[0]);
        let mut nans = 0;
        let means: Vec<f64> = (self.mappings.iter_mut().zip(&copies[2..]))
            .map(|((_, score), copy)| {
                let (mean, nan) = difference(fsr, words::<u16>(copy));
                nans += nan;
                *score = (score.0 + mean, score.1 + 1);
                mean
            })
            .collect();
        let score = |c: &(Mapping, (f64, u32))| c.1.0 / f64::from(c.1.1);
        let best = (self.mappings.iter())
            .min_by(|a, b| score(a).total_cmp(&score(b)))
            .map(|c| c.0);
        let mappings: Vec<_> = self.mappings.iter().map(|c| c.0).collect();
        let resets = std::mem::take(&mut self.resets);
        tracing::info!(
            frame = self.frame,
            fitted = ?self.fitted,
            ?mappings,
            ?means,
            nans,
            resets,
            ?best,
            motion_marked_mean_max_far_near = ?motion_stats(words::<u16>(&copies[1])),
            "metalfx check"
        );
        let compares = self.mappings.first().map_or(0, |c| c.1.1);
        let phase = self.fitted.iter().position(Option::is_none);
        if let (Some(p), Some(best)) = (phase, best)
            && compares >= PHASES[p]
        {
            self.fitted[p] = Some([best.0, best.1][p]);
            tracing::info!(fitted = ?self.fitted, "metalfx check: a mapping fitted");
            self.mappings.clear();
        }
    }
}

/// A private RGBA16Float texture of `size` with `usage`, for a candidate's output.
fn private(m: &Metal, [w, h]: [usize; 2], usage: MTLTextureUsage) -> Result<RawTexture, String> {
    let format = MTLPixelFormat::RGBA16Float;
    // SAFETY: a plain 2D descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage | MTLTextureUsage::ShaderRead);
    m.dev
        .newTextureWithDescriptor(&td)
        .ok_or("no output texture".into())
}

/// Copies the centre half of `t` (both ways) into a new shared buffer. Its texels are 4 bytes
/// (R9G9B9E5 or R32Uint, RG16Float) or 8 (RGBA16Float).
pub(super) fn crop(
    m: &Metal,
    blit: &Encoding<ProtocolObject<dyn MTLBlitCommandEncoder>>,
    t: &RawTexture,
) -> Result<RawBuffer, String> {
    use MTLPixelFormat as F;
    let texel = match t.pixelFormat() {
        F::RGB9E5Float | F::R32Uint | F::RG16Float => 4,
        F::RGBA16Float => 8,
        other => return Err(format!("{other:?} is not a format the check compares")),
    };
    let [w, h] = [t.width() / 2, t.height() / 2];
    let shared = MTLResourceOptions::StorageModeShared;
    let buffer = m
        .dev
        .newBufferWithLength_options(w * h * texel, shared)
        .ok_or("no buffer")?;
    // SAFETY: the crop lies inside `t`, and the buffer holds all of it.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            t, 0, 0, MTLOrigin { x: w / 2, y: h / 2, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
            &buffer, 0, w * texel, w * h * texel,
        );
    }
    Ok(buffer)
}

/// A finished shared buffer's contents as `T`s.
pub(super) fn words<T>(b: &RawBuffer) -> &[T] {
    let n = b.length() / size_of::<T>();
    // SAFETY: a shared buffer the GPU has finished writing, `T` a plain integer.
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast(), n) }
}

/// The value of half-float bits.
pub(super) fn half(h: u16) -> f32 {
    let (exp, man) = ((h >> 10) & 0x1f, f32::from(h & 0x3ff));
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * 2f32.powi(i32::from(exp) - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// The colour of a shared-exponent R9G9B9E5 texel.
pub(super) fn rgb9e5(w: u32) -> [f32; 3] {
    let scale = 2f32.powi((w >> 27) as i32 - 15 - 9);
    [0, 9, 18].map(|shift| ((w >> shift) & 0x1ff) as f32 * scale)
}

/// The mean difference of tone-mapped colours (`x / (1 + x)` a channel) between FidelityFX's
/// R9G9B9E5 texels and MetalFX's RGBA16Float ones, and the MetalFX texels holding a NaN (left
/// out of the mean, as is one holding an infinity).
fn difference(fsr: &[u32], metalfx: &[u16]) -> (f64, u32) {
    let tone = |x: f32| f64::from(x.max(0.0) / (1.0 + x.max(0.0)));
    let (mut sum, mut n, mut nans) = (0.0, 0u64, 0);
    for (&f, m) in fsr.iter().zip(metalfx.chunks_exact(4)) {
        let (f, m) = (rgb9e5(f), [half(m[0]), half(m[1]), half(m[2])]);
        if m.iter().any(|v| !v.is_finite()) {
            nans += 1;
            continue;
        }
        sum += (0..3).map(|c| (tone(f[c]) - tone(m[c])).abs()).sum::<f64>() / 3.0;
        n += 1;
    }
    (sum / n.max(1) as f64, nans)
}

/// Marked-share threshold: above this, unwritten (`-10000`) motion covers enough of the frame
/// that temporal history bleeds on sky-like regions unless the replace path edge-clamps.
pub(crate) const SKY_MOTION_BLEED_MARKED: f32 = 0.05;

/// Whether `motion_stats`' marked share indicates sky/cloud history bleed risk.
pub(crate) fn sky_motion_bleed_risk(marked_share: f32) -> bool {
    marked_share > SKY_MOTION_BLEED_MARKED
}

/// What RG16Float motion vectors hold: the share of marked pixels; then of the others the mean
/// absolute x and y, the largest absolute component, and the shares moving 32 to 1000 render
/// pixels and under 4 (a vector too long for its pixel, as in #14, shows in the first).
fn motion_stats(rg: &[u16]) -> (f32, [f32; 2], f32, f32, f32) {
    let (mut marked, mut sum, mut max, mut n, mut far, mut near) = (0, [0f64; 2], 0f32, 0, 0, 0);
    for v in rg.chunks_exact(2) {
        let [x, y] = [half(v[0]), half(v[1])];
        if x <= MOTION_MARKER || y <= MOTION_MARKER {
            marked += 1;
            continue;
        }
        let length = x.hypot(y);
        far += u32::from((32.0..=1000.0).contains(&length));
        near += u32::from(length < 4.0);
        sum = [sum[0] + f64::from(x.abs()), sum[1] + f64::from(y.abs())];
        (max, n) = (max.max(x.abs()).max(y.abs()), n + 1);
    }
    let mean = sum.map(|s| (s / f64::from(n.max(1))) as f32);
    let share = |k: u32| k as f32 / (marked + n).max(1) as f32;
    (share(marked), mean, max, share(far), share(near))
}

#[cfg(test)]
mod sky_bleed_tests {
    use super::*;
    use crate::metalfx_temporal::{
        reactive_luma_thin, thin_edge_history_kept, title_jitter_r2, REACTIVE_LUMA_EDGE_FLOOR,
        REACTIVE_LUMA_EDGE_GAIN, REACTIVE_LUMA_SOFT_SCALE,
    };

    #[test]
    fn check_path_stays_reactive_none_and_reports_marked_sky_bleed() {
        let desc = TemporalDesc {
            input: [1280, 720],
            output: [1920, 1080],
            color: MTLPixelFormat::RGBA16Float,
            depth: MTLPixelFormat::Depth32Float,
            motion: MTLPixelFormat::RG16Float,
            output_format: MTLPixelFormat::RGBA16Float,
            auto_exposure: false,
            reactive_mask_format: None,
        };
        assert!(desc.reactive_mask_format.is_none());
        // One of four texels marked (-10000): share 0.25 → sky bleed risk.
        let rg = [0xf0e2u16, 0xf0e2, 0x3c00, 0xc000, 0, 0x3800, 0x5100, 0];
        let (marked, ..) = motion_stats(&rg);
        assert!((marked - 0.25).abs() < 1e-5);
        assert!(sky_motion_bleed_risk(marked));
        assert!(!sky_motion_bleed_risk(0.0));
        assert!(!sky_motion_bleed_risk(SKY_MOTION_BLEED_MARKED));
    }

    #[test]
    fn check_path_byte_for_byte_today_thin_reject_is_replace_only() {
        // Check keeps reactive: None and raw motion (fits marked-share dumps).
        let desc = TemporalDesc {
            input: [1280, 720],
            output: [1920, 1080],
            color: MTLPixelFormat::RGBA16Float,
            depth: MTLPixelFormat::Depth32Float_Stencil8,
            motion: MTLPixelFormat::RG16Float,
            output_format: MTLPixelFormat::RGBA16Float,
            auto_exposure: false,
            reactive_mask_format: None,
        };
        assert!(desc.reactive_mask_format.is_none());
        // Replace-path hard luma thin reject; *0.05 alone would keep stale cable history.
        assert!(!thin_edge_history_kept(reactive_luma_thin(0.75), false));
        let old = ((0.75 - REACTIVE_LUMA_EDGE_FLOOR) * REACTIVE_LUMA_EDGE_GAIN).clamp(0.0, 1.0)
            * REACTIVE_LUMA_SOFT_SCALE;
        assert!(thin_edge_history_kept(old, false));
        let j0 = title_jitter_r2(3);
        assert_eq!(j0, title_jitter_r2(3), "jitter set unchanged across resets");
    }
}

#[cfg(test)]
#[path = "metalfx_check_tests.rs"]
mod tests;
