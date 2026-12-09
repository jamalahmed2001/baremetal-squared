//! `BAREMETAL_UPSCALER=9` (#745): MetalFX temporal upscaling replaces the title's FidelityFX
//! output. FidelityFX still runs; after its output pass, one MetalFX scaler upscales the inputs
//! FidelityFX read into a private RGB9E5Float texture, and a blit copies it over FidelityFX's
//! R9G9B9E5 output, which post-processing then reads. The mapping is the one `9-check` fitted
//! in world runs (#745): the title's jitter as it is, motion vectors in render pixels (scale 1).
//! If anything fails, the output is left as it was and the host's encoder order is still kept.
//! The native host leaves FidelityFX's own dispatches out only while MetalFX writes the output
//! ([`running`], #745), so a frame MetalFX does not write keeps FidelityFX's; only a frame already
//! recorded when MetalFX stops keeps last frame's composited output (counted, [`missed`]). Every
//! 64 frames a line compares the colour going in, the output before the copy and after it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Whether MetalFX wrote the output last time: the native host leaves FidelityFX's dispatches out
/// only then.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// Frames whose FidelityFX dispatches were left out but MetalFX did not write the output.
static MISSED: AtomicU64 = AtomicU64::new(0);

/// Whether MetalFX wrote the output last time.
pub fn running() -> bool {
    RUNNING.load(Relaxed)
}

/// MetalFX does not write the output (its inputs are not bound): FidelityFX's dispatches run.
pub fn stop() {
    RUNNING.store(false, Relaxed);
}

/// A frame whose FidelityFX dispatches were left out got no output from MetalFX.
pub fn missed() {
    MISSED.fetch_add(1, Relaxed);
}

pub fn missed_so_far() -> u64 {
    MISSED.load(Relaxed)
}

use super::*;
use crate::metalfx_temporal::{TemporalDesc, TemporalFrame, TemporalScaler};

type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct WarmedScaler(TemporalScaler, RawTexture, RawTexture);
// SAFETY: Metal textures and scaler are owned exclusively and only sent after warmup CB completion.
unsafe impl Send for WarmedScaler {}

struct SendDev(Retained<ProtocolObject<dyn MTLDevice>>);
// SAFETY: `MTLDevice` is thread-safe per Apple Metal documentation.
unsafe impl Send for SendDev {}

#[derive(Default)]
pub(crate) struct Upscale {
    /// The scaler and its output and exposure textures; FidelityFX's output seen as RGB9E5Float
    /// (by its address); command buffers the scaler encoded into that have not run; sizes and
    /// formats MetalFX made no scaler for (not tried again).
    scaler: Option<(TemporalScaler, RawTexture, RawTexture)>,
    /// Background `MTLFXTemporalScaler` creation + 1-dummy-frame warmup so first-frame kernel
    /// compilation never stalls the `TITLE` lock (#trap-metalfx-first-frame).
    warming: Option<(TemporalDesc, std::sync::mpsc::Receiver<Result<WarmedScaler, String>>)>,
    view: Option<(usize, RawTexture)>,
    flight: Vec<Cb>,
    refused_desc: Option<TemporalDesc>,
    refused: bool,
    /// Every 64 frames, centre crops of the colour, the output before the copy (FidelityFX's, or
    /// with its dispatches left out last frame's composited output), MetalFX's output and the
    /// output after the copy, read once their command buffer has run.
    frame: u64,
    probe: Option<(Cb, [RawBuffer; 4])>,
}

fn spawn_warmup(
    dev: &ProtocolObject<dyn MTLDevice>,
    desc: TemporalDesc,
) -> std::sync::mpsc::Receiver<Result<WarmedScaler, String>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let dev = SendDev(dev.retain());
    let _ = std::thread::Builder::new()
        .name("metalfx-warmup".into())
        .spawn(move || {
            let res = objc2::rc::autoreleasepool(|_| {
                let dev = &dev.0;
                let scaler = TemporalScaler::new(dev, desc)?;
                let usage = scaler.usage();
                let make_priv = |fmt: MTLPixelFormat, [w, h]: [usize; 2], u: MTLTextureUsage| -> Result<RawTexture, String> {
                    // SAFETY: plain 2D private texture descriptor validated by Metal.
                    let td = unsafe {
                        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w, h, false)
                    };
                    td.setStorageMode(MTLStorageMode::Private);
                    td.setUsage(u | MTLTextureUsage::ShaderRead);
                    dev.newTextureWithDescriptor(&td).ok_or_else(|| "no metalfx warmup texture".into())
                };
                let out_tex = make_priv(desc.output_format, desc.output, usage[3] | MTLTextureUsage::RenderTarget)?;
                // 1x1 R16Float exposure = 1.0
                let exp_td = unsafe {
                    MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                        MTLPixelFormat::R16Float,
                        1,
                        1,
                        false,
                    )
                };
                exp_td.setStorageMode(MTLStorageMode::Shared);
                exp_td.setUsage(MTLTextureUsage::ShaderRead);
                let exp_tex = dev.newTextureWithDescriptor(&exp_td).ok_or("no warmup exposure")?;
                let one = 0x3c00u16;
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: 1, height: 1, depth: 1 },
                };
                unsafe {
                    exp_tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::from(&one).cast(), 2);
                }
                // Encode 1 dummy frame on a private queue to pre-compile all MetalFX internal kernels off-lock.
                if let (Ok(c), Ok(d), Ok(mv), Some(q)) = (
                    make_priv(desc.color, desc.input, usage[0]),
                    make_priv(desc.depth, desc.input, usage[1]),
                    make_priv(desc.motion, desc.input, usage[2]),
                    dev.newCommandQueue(),
                ) && let Some(cb) = q.commandBuffer()
                {
                    let frame = TemporalFrame {
                        color: &c,
                        depth: &d,
                        motion: &mv,
                        output: &out_tex,
                        exposure: Some(&exp_tex),
                        jitter: [0.0, 0.0],
                        motion_scale: [1.0, 1.0],
                        depth_reversed: true,
                        reset: true,
                        fence: None,
                    };
                    if scaler.encode(&cb, &frame).is_ok() {
                        cb.commit();
                        cb.waitUntilCompleted();
                    }
                }
                Ok(WarmedScaler(scaler, out_tex, exp_tex))
            });
            let _ = tx.send(res);
        });
    rx
}

impl Metal {
    /// Encodes `pass` into `cb` (no encoder open on it): `9-check`'s compare, or `9`'s upscale.
    pub(super) fn encode_upscale(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) {
        if !pass.replace {
            return self.encode_upscale_check(cb, pass, order);
        }
        let mut upscale = self.metalfx_upscale.borrow_mut();
        let wrote = upscale.encode(self, cb, pass, order);
        RUNNING.store(wrote == Ok(true), Relaxed);
        if pass.left_out && wrote != Ok(true) {
            missed();
        }
        if let Err(error) = wrote
            && !std::mem::replace(&mut upscale.refused, true)
        {
            tracing::warn!(%error, "metalfx: MetalFX could not run; FidelityFX's output is used");
        }
    }
}

/// A 1x1 R16Float exposure of 1. MetalFX's auto exposure wrote an all-zero output on a frame
/// whose colour held any +Inf texel, which the title's colour does at times (#745); an exposure
/// texture does not. 1 leaves the colour as it is; FidelityFX's own exposure is not read yet.
pub(super) fn unit_exposure(m: &Metal) -> Result<RawTexture, String> {
    // SAFETY: a plain 1x1 descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R16Float,
            1,
            1,
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    let t = m
        .dev
        .newTextureWithDescriptor(&td)
        .ok_or("no exposure texture")?;
    let one = 0x3c00u16;
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    // SAFETY: two bytes, one R16Float texel, into a shared 1x1 texture.
    unsafe {
        t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::from(&one).cast(), 2);
    }
    Ok(t)
}

impl Upscale {
    fn encode(
        &mut self,
        m: &Metal,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &UpscalePass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) -> Result<bool, String> {
        let [color, depth, motion, fsr] = [&pass.color, &pass.depth, &pass.motion, &pass.output];
        let [color, depth, motion, fsr] = [&color.tex, &depth.tex, &motion.tex, &fsr.tex];
        let desc = TemporalDesc {
            input: [color.width(), color.height()],
            output: [fsr.width(), fsr.height()],
            color: color.pixelFormat(),
            depth: depth.pixelFormat(),
            motion: motion.pixelFormat(),
            output_format: MTLPixelFormat::RGB9E5Float,
            // An exposure texture of 1, not auto exposure (#745, `unit_exposure`).
            auto_exposure: false,
        };
        self.frame += 1;
        if let Some((cb, crops)) = self.probe.take_if(|p| p.0.status().0 >= 4)
            && cb.status() == MTLCommandBufferStatus::Completed
        {
            report(self.frame, &crops);
        }
        self.flight.retain(|cb| cb.status().0 < 4);
        let made = self.scaler.as_ref().map(|s| *s.0.desc());
        if made != Some(desc) {
            // Never make a scaler while the old one's work is in flight (a scaler made then
            // aborted the process, #745): MetalFX writes nothing until it has run, and the native
            // host runs FidelityFX's dispatches again meanwhile.
            if !self.flight.is_empty() || self.refused_desc == Some(desc) {
                return Ok(false);
            }
            self.scaler = None;
            #[cfg(not(test))]
            {
                if self.warming.as_ref().is_none_or(|(d, _)| *d != desc) {
                    tracing::info!(?desc, "metalfx: warming temporal scaler off-lock");
                    self.warming = Some((desc, spawn_warmup(&m.dev, desc)));
                }
                match self.warming.as_ref().expect("warming").1.try_recv() {
                    Ok(Ok(WarmedScaler(scaler, out_tex, exp_tex))) => {
                        self.warming = None;
                        self.scaler = Some((scaler, out_tex, exp_tex));
                        tracing::info!(
                            ?desc,
                            "metalfx: warmed MetalFX temporal upscaling replaces FidelityFX's"
                        );
                    }
                    Ok(Err(e)) => {
                        self.warming = None;
                        self.refused_desc = Some(desc);
                        return Err(e);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(false),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.warming = None;
                        self.refused_desc = Some(desc);
                        return Err("metalfx warmup thread exited".into());
                    }
                }
            }
            #[cfg(test)]
            {
                let made = TemporalScaler::new(&m.dev, desc).and_then(|scaler| {
                    let output = output(m, desc.output, scaler.usage()[3])?;
                    Ok((scaler, output, unit_exposure(m)?))
                });
                self.scaler = Some(made.inspect_err(|_| self.refused_desc = Some(desc))?);
                tracing::info!(
                    ?desc,
                    "metalfx: MetalFX temporal upscaling replaces FidelityFX's"
                );
            }
        }
        let fresh = made != Some(desc);
        // FidelityFX's output seen in MetalFX's format (the host binds it as R32Uint over the same
        // memory), for the copy; made once per output texture.
        let key = Retained::as_ptr(fsr) as usize;
        if self.view.as_ref().is_none_or(|v| v.0 != key) {
            let view = match fsr.pixelFormat() {
                MTLPixelFormat::RGB9E5Float => fsr.clone(),
                MTLPixelFormat::R32Uint => fsr
                    .newTextureViewWithPixelFormat(MTLPixelFormat::RGB9E5Float)
                    .ok_or("no R9G9B9E5 view of FidelityFX's output")?,
                other => return Err(format!("FidelityFX's output is {other:?}, not R9G9B9E5")),
            };
            self.view = Some((key, view));
        }
        let target = &self.view.as_ref().expect("made above").1;
        let (scaler, output, exposure) = self.scaler.as_ref().expect("made above");
        // Metal orders MetalFX's write of the (tracked) output before the copy's read. The fence
        // covers what Metal does not track: the gate waits for the encoders before (`Order`) and
        // opens it; the closing blit waits for it, copies, and updates `Order`, whose next wave
        // then waits for it.
        let fence = m.dev.newFence().ok_or("no fence")?;
        let gate = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
        if let Some(order) = order {
            order.wait_blit(&gate);
        }
        gate.updateFence(&fence);
        gate.end();
        let frame = TemporalFrame {
            color,
            depth,
            motion,
            output,
            exposure: Some(exposure),
            jitter: pass.jitter,
            motion_scale: [1.0, 1.0],
            // The title clears depth to 0, the far plane (#745, E1.1).
            depth_reversed: true,
            reset: pass.reset || fresh,
            fence: Some(&fence),
        };
        let encoded = scaler.encode(cb, &frame);
        self.flight.push(cb.retain());
        let Some(blit) = cb.blitCommandEncoder().map(Encoding::new) else {
            // Without a blit, a compute encoder still orders what follows after MetalFX.
            if let (Some(order), Some(e)) = (order, cb.computeCommandEncoder()) {
                e.waitForFence(&fence);
                order.update_compute(&e);
                order.barrier();
                e.endEncoding();
            }
            return encoded
                .and(Err("no blit encoder for the copy".into()))
                .map(|()| false);
        };
        blit.waitForFence(&fence);
        if let Some(order) = order {
            order.wait_blit(&blit);
        }
        let probe = encoded.is_ok() && self.frame.is_multiple_of(64) && self.probe.is_none();
        let crops = |t: &RawTexture| probe.then(|| super::metalfx_check::crop(m, &blit, t));
        let before = [crops(color), crops(target), crops(output)];
        if encoded.is_ok() {
            let size = MTLSize {
                width: desc.output[0],
                height: desc.output[1],
                depth: 1,
            };
            // SAFETY: both textures are `desc.output` in size, of one format, one mip, one slice.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    output, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size,
                    target, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
        }
        if let ([Some(Ok(c)), Some(Ok(f)), Some(Ok(o))], Some(Ok(a))) = (before, crops(target)) {
            self.probe = Some((cb.retain(), [c, f, o, a]));
        }
        if let Some(order) = order {
            order.update_blit(&blit);
            order.barrier();
        }
        blit.end();
        let wrote = encoded.map(|()| true)?;
        if wrote && crate::metalfx_interpolation::enabled() {
            m.frame_interpolation.borrow_mut().note_inputs(
                color,
                depth,
                motion,
                pass.reset || fresh,
            );
        }
        Ok(wrote)
    }
}

/// Logs the colour's non-finite texels, and the mean colour and black share of FidelityFX's
/// output, MetalFX's and the title's after the copy: what `9` gives post-processing against what
/// FidelityFX did.
fn report(frame: u64, crops: &[RawBuffer; 4]) {
    let colour = super::metalfx_check::words::<u16>(&crops[0]);
    let non_finite = colour
        .chunks_exact(4)
        .filter(|p| p[..3].iter().any(|&h| h & 0x7c00 == 0x7c00));
    let non_finite = non_finite.count();
    let summary = |b: &RawBuffer| {
        let texels = super::metalfx_check::words::<u32>(b);
        let (mut sum, mut black) = ([0f64; 3], 0usize);
        for &t in texels {
            let c = super::metalfx_check::rgb9e5(t);
            (0..3).for_each(|i| sum[i] += f64::from(c[i]));
            black += usize::from(c == [0.0; 3]);
        }
        let n = texels.len().max(1) as f64;
        (sum.map(|s| (s / n) as f32), (black as f64 / n) as f32)
    };
    let [fsr, metalfx, after] = [&crops[1], &crops[2], &crops[3]].map(summary);
    tracing::info!(
        frame,
        non_finite,
        ?fsr,
        ?metalfx,
        ?after,
        "metalfx: colour's non-finite texels; mean RGB and black share of the outputs"
    );
}

/// MetalFX's output: private, RGB9E5Float, `usage`.
fn output(m: &Metal, [w, h]: [usize; 2], usage: MTLTextureUsage) -> Result<RawTexture, String> {
    let format = MTLPixelFormat::RGB9E5Float;
    // SAFETY: a plain 2D descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    m.dev
        .newTextureWithDescriptor(&td)
        .ok_or("no MetalFX output texture".into())
}

#[cfg(test)]
#[path = "metalfx_upscale_tests.rs"]
mod tests;
