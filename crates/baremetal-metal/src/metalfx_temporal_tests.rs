//! MetalFX temporal scaler tests (#745) on synthetic inputs: no title data.

use super::*;
use crate::metal::Metal;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLLoadAction, MTLOrigin, MTLRenderPassDescriptor, MTLResourceOptions, MTLSize, MTLStoreAction,
    MTLTextureDescriptor,
};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// The render and output sizes of the tests: 1.5x, the title's FidelityFX ratio (1280x720 to
/// 1920x1080) at a small size.
const IN: [usize; 2] = [64, 36];
const OUT: [usize; 2] = [96, 54];

fn desc(auto_exposure: bool) -> TemporalDesc {
    TemporalDesc {
        input: IN,
        output: OUT,
        color: MTLPixelFormat::RGBA16Float,
        depth: MTLPixelFormat::Depth32Float,
        motion: MTLPixelFormat::RG16Float,
        output_format: MTLPixelFormat::RGBA16Float,
        auto_exposure,
        reactive_mask_format: None,
    }
}

/// The device and a queue, or `None` (said why) without a GPU or MetalFX temporal scaling.
fn gpu() -> Option<(Metal, Queue)> {
    let m = crate::msc::test_resource(Metal::new())?;
    // SAFETY: a class method taking the device.
    if !unsafe { MTLFXTemporalScalerDescriptor::supportsDevice(&m.dev) } {
        crate::msc::skip_or_fail("this GPU has no MetalFX temporal scaling");
        return None;
    }
    let queue = m.dev.newCommandQueue()?;
    Some((m, queue))
}

fn texture(
    m: &Metal,
    format: MTLPixelFormat,
    [w, h]: [usize; 2],
    usage: MTLTextureUsage,
    storage: MTLStorageMode,
) -> Tex {
    // SAFETY: plain sizes; Metal validates them at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(storage);
    td.setUsage(usage);
    m.dev.newTextureWithDescriptor(&td).expect("texture")
}

/// A texture holding `bytes` (rows of `row` bytes), with the shared storage and the usage the
/// native host gives the title's textures (`create_texture`).
fn input(
    m: &Metal,
    q: &Queue,
    format: MTLPixelFormat,
    size: [usize; 2],
    bytes: &[u8],
    row: usize,
) -> Tex {
    let usage = MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView;
    let t = texture(m, format, size, usage, MTLStorageMode::Shared);
    let ptr = std::ptr::NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap();
    // SAFETY: the bytes outlive the call, which copies them into a new shared buffer.
    let src = unsafe {
        m.dev.newBufferWithBytes_length_options(
            ptr,
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .unwrap();
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds `size` rows of `row` bytes and the texture is that size.
    unsafe {
        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &src, 0, row, row * size[1], MTLSize { width: size[0], height: size[1], depth: 1 },
            &t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    t
}

/// A private depth texture of `format`, cleared to `value` by a render pass.
fn depth(m: &Metal, q: &Queue, format: MTLPixelFormat, size: [usize; 2], value: f64) -> Tex {
    let t = texture(
        m,
        format,
        size,
        MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget,
        MTLStorageMode::Private,
    );
    let rp = MTLRenderPassDescriptor::renderPassDescriptor();
    let a = rp.depthAttachment();
    a.setTexture(Some(&t));
    a.setLoadAction(MTLLoadAction::Clear);
    a.setStoreAction(MTLStoreAction::Store);
    a.setClearDepth(value);
    if format == MTLPixelFormat::Depth32Float_Stencil8 {
        let s = rp.stencilAttachment();
        s.setTexture(Some(&t));
        s.setLoadAction(MTLLoadAction::Clear);
        s.setStoreAction(MTLStoreAction::Store);
    }
    let cb = q.commandBuffer().unwrap();
    cb.renderCommandEncoderWithDescriptor(&rp)
        .unwrap()
        .endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    t
}

/// Half-float bits of `v`, for 0 and normal halves (all the tests use).
fn half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "{v} is not a normal half");
    (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
}

fn float(h: u16) -> f32 {
    let (sign, exp, man) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as u32,
        (h & 0x3ff) as u32,
    );
    let bits = match exp {
        0 if man == 0 => sign << 31,
        0 => return (if sign == 1 { -1.0 } else { 1.0 }) * man as f32 * 2f32.powi(-24),
        31 => (sign << 31) | 0x7f80_0000 | (man << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

fn halves(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| half(v).to_le_bytes())
        .collect()
}

/// The RGBA16Float pixels of private texture `t`, row by row.
fn read(m: &Metal, q: &Queue, t: &Tex) -> Vec<[f32; 4]> {
    let (w, h) = (t.width(), t.height());
    let dst = m
        .dev
        .newBufferWithLength_options(w * h * 8, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds every row of the texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
            &dst, 0, w * 8, w * h * 8,
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: a completed shared buffer of w * h RGBA16Float pixels.
    let px =
        unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u16>(), w * h * 4) };
    px.chunks(4)
        .map(|p| [float(p[0]), float(p[1]), float(p[2]), float(p[3])])
        .collect()
}

/// The frame's textures: colour from `rgb(x, y)`, reversed-Z depth at 0.5, zero motion, a 1x1
/// exposure of 1, and a private RGBA16Float output.
struct Frame {
    color: Tex,
    depth: Tex,
    motion: Tex,
    exposure: Tex,
    output: Tex,
}

fn frame(m: &Metal, q: &Queue, rgb: impl Fn(usize, usize) -> [f32; 3]) -> Frame {
    let rgb = &rgb;
    let color =
        (0..IN[1]).flat_map(|y| (0..IN[0]).flat_map(move |x| rgb(x, y).into_iter().chain([1.0])));
    let color = halves(color.collect::<Vec<_>>());
    Frame {
        color: input(m, q, MTLPixelFormat::RGBA16Float, IN, &color, IN[0] * 8),
        depth: depth(m, q, MTLPixelFormat::Depth32Float, IN, 0.5),
        motion: input(
            m,
            q,
            MTLPixelFormat::RG16Float,
            IN,
            &vec![0; IN[0] * IN[1] * 4],
            IN[0] * 4,
        ),
        exposure: input(m, q, MTLPixelFormat::R16Float, [1, 1], &halves([1.0]), 2),
        output: texture(
            m,
            MTLPixelFormat::RGBA16Float,
            OUT,
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget,
            MTLStorageMode::Private,
        ),
    }
}

impl Frame {
    fn inputs(&self, jitter: [f32; 2], reset: bool) -> TemporalFrame<'_> {
        TemporalFrame {
            color: &self.color,
            depth: &self.depth,
            motion: &self.motion,
            output: &self.output,
            exposure: Some(&self.exposure),
            reactive: None,
            jitter,
            motion_scale: crate::gfx::metalfx_upscale::TITLE_MOTION_SCALE,
            depth_reversed: crate::gfx::metalfx_upscale::TITLE_DEPTH_REVERSED,
            reset,
            fence: None,
        }
    }
}

/// Title path: motion scale `[1,1]` and reversed-Z (depth clear 0 = far).
#[test]
fn title_motion_scale_is_identity_and_depth_is_reversed() {
    assert_eq!(crate::gfx::metalfx_upscale::TITLE_MOTION_SCALE, [1.0, 1.0]);
    assert!(crate::gfx::metalfx_upscale::TITLE_DEPTH_REVERSED);
    let Some((m, q)) = gpu() else {
        return;
    };
    let f = frame(&m, &q, |_, _| [0.5, 0.5, 0.5]);
    let inputs = f.inputs([0.1, -0.2], true);
    assert_eq!(inputs.motion_scale, [1.0, 1.0]);
    assert!(inputs.depth_reversed);
    assert_eq!(inputs.jitter, [0.1, -0.2]);
    assert!(inputs.reset);
}

/// Frame `n`'s sub-pixel offset in [-0.5, 0.5): the wrapped R2 sequence, the title's own kind of
/// jitter (#745).
fn r2(n: usize) -> [f32; 2] {
    let (a1, a2) = (0.754_877_7_f32, 0.569_840_3_f32);
    [(n as f32 * a1).fract() - 0.5, (n as f32 * a2).fract() - 0.5]
}

/// Encodes `frames` frames of a static picture with the R2 jitter, resetting the history at
/// frames 0 and 4, each frame its own command buffer; every one must complete without an error.
fn run(scaler: &TemporalScaler, q: &Queue, f: &Frame, frames: usize) {
    for n in 0..frames {
        let cb = q.commandBuffer().unwrap();
        scaler
            .encode(&cb, &f.inputs(r2(n), n % 4 == 0))
            .expect("a fitting frame encodes");
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "frame {n}: {:?}",
            cb.error()
        );
    }
}

/// A flat picture stays flat: every output pixel is the input colour, through resets and jitter.
#[test]
fn a_flat_picture_upscales_to_the_same_flat_picture() {
    let Some((m, q)) = gpu() else { return };
    let scaler = TemporalScaler::new(&m.dev, desc(false)).expect("scaler");
    let f = frame(&m, &q, |_, _| [0.25, 0.5, 0.75]);
    run(&scaler, &q, &f, 8);
    let out = read(&m, &q, &f.output);
    assert_eq!((f.output.width(), f.output.height()), (OUT[0], OUT[1]));
    assert_eq!(out.len(), OUT[0] * OUT[1]);
    for (n, p) in out.iter().enumerate() {
        for (c, want) in [0.25, 0.5, 0.75].into_iter().enumerate() {
            assert!(
                (p[c] - want).abs() < 0.02,
                "pixel {n} channel {c}: {} against {want}",
                p[c]
            );
        }
    }
}

/// A horizontal ramp, with MetalFX's auto exposure: each output pixel is near the ramp's value
/// at the same place in the picture, and the ramp still rises from left to right.
#[test]
fn a_ramp_upscales_in_place_with_auto_exposure() {
    let Some((m, q)) = gpu() else { return };
    let scaler = TemporalScaler::new(&m.dev, desc(true)).expect("scaler");
    let ramp = |x: f32| 0.1 + 0.8 * x / (IN[0] - 1) as f32;
    let f = frame(&m, &q, |x, _| [ramp(x as f32); 3]);
    run(&scaler, &q, &f, 8);
    let out = read(&m, &q, &f.output);
    for y in 0..OUT[1] {
        let row = &out[y * OUT[0]..(y + 1) * OUT[0]];
        for (x, p) in row.iter().enumerate() {
            // The output pixel's centre in input pixels, clamped to the ramp's ends.
            let at = ((x as f32 + 0.5) * IN[0] as f32 / OUT[0] as f32 - 0.5)
                .clamp(0.0, (IN[0] - 1) as f32);
            assert!(
                (p[0] - ramp(at)).abs() < 0.05,
                "({x}, {y}): {} against {}",
                p[0],
                ramp(at)
            );
        }
        assert!(
            row[OUT[0] - 1][0] - row[0][0] > 0.7,
            "row {y} lost its ramp"
        );
    }
}

/// A frame that does not fit the scaler is refused with the reason, before MetalFX sees it.
#[test]
fn a_frame_that_does_not_fit_is_refused() {
    let Some((m, q)) = gpu() else { return };
    let scaler = TemporalScaler::new(&m.dev, desc(false)).expect("scaler");
    let f = frame(&m, &q, |_, _| [0.5; 3]);
    let usage =
        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget;
    let shared = texture(
        &m,
        MTLPixelFormat::RGBA16Float,
        OUT,
        usage,
        MTLStorageMode::Shared,
    );
    let big = texture(
        &m,
        MTLPixelFormat::RGBA16Float,
        OUT,
        usage,
        MTLStorageMode::Private,
    );
    let cb = q.commandBuffer().unwrap();
    let err = |frame: TemporalFrame<'_>| scaler.encode(&cb, &frame).unwrap_err();
    assert!(
        err(TemporalFrame {
            output: &shared,
            ..f.inputs([0.0; 2], true)
        })
        .contains("private")
    );
    assert!(
        err(TemporalFrame {
            color: &big,
            ..f.inputs([0.0; 2], true)
        })
        .contains("[96, 54]")
    );
    assert!(
        err(TemporalFrame {
            output: &f.color,
            ..f.inputs([0.0; 2], true)
        })
        .contains("output")
    );
    assert!(
        err(TemporalFrame {
            exposure: None,
            ..f.inputs([0.0; 2], true)
        })
        .contains("exposure")
    );
    assert!(
        err(TemporalFrame {
            depth: &f.motion,
            ..f.inputs([0.0; 2], true)
        })
        .contains("MTLPixelFormat(65)")
    );
    // The right format and size, but a usage MetalFX cannot read it with.
    let target = MTLTextureUsage::RenderTarget;
    let unreadable = texture(
        &m,
        MTLPixelFormat::RGBA16Float,
        IN,
        target,
        MTLStorageMode::Private,
    );
    let e = err(TemporalFrame {
        color: &unreadable,
        ..f.inputs([0.0; 2], true)
    });
    assert!(e.contains("colour") && e.contains("lacks"), "{e}");
    cb.commit();
    cb.waitUntilCompleted();
    // A committed command buffer: MetalFX would crash encoding into it.
    let e = scaler.encode(&cb, &f.inputs([0.0; 2], true)).unwrap_err();
    assert!(e.contains("committed"), "{e}");
}

/// Sizes Metal makes no texture of, and scales outside the GPU's range, are refused before
/// MetalFX makes the scaler (it aborts the process on them).
#[test]
fn sizes_metal_cannot_make_are_refused() {
    let range = [1.0, 3.0];
    let with = |input, output| TemporalDesc {
        input,
        output,
        ..desc(false)
    };
    assert_eq!(sizes(&with(IN, OUT), range), Ok(()));
    assert_eq!(sizes(&with([1280, 720], [1280, 720]), range), Ok(()));
    assert_eq!(sizes(&with([1280, 720], [3840, 2160]), range), Ok(()));
    for (input, output, says) in [
        (IN, [0, 54], "0x54"),
        ([0, 36], OUT, "0x36"),
        ([8192, 4608], [16385, 9216], "16385x9216"),
        ([20000, 36], [20000, 54], "20000x36"),
        ([640, 360], [2560, 1440], "scale 4"),
        ([1920, 1080], [1280, 720], "scale 0.6"),
    ] {
        let e = sizes(&with(input, output), range).unwrap_err();
        assert!(e.contains(says), "{input:?} to {output:?}: {e}");
    }
}

/// What the title's FidelityFX dispatch has (#745): RGBA16Float colour, its R32G8X24 depth as
/// Metal's Depth32Float_Stencil8, RG16Float motion at 1280x720, upscaled to 1920x1080.
#[test]
fn the_title_formats_and_sizes_make_a_scaler() {
    let Some((m, _q)) = gpu() else { return };
    let title = TemporalDesc {
        input: [1280, 720],
        output: [1920, 1080],
        depth: MTLPixelFormat::Depth32Float_Stencil8,
        ..desc(true)
    };
    let scaler = TemporalScaler::new(&m.dev, title).expect("MetalFX takes the title's formats");
    assert_eq!(scaler.desc(), &title);
    // The scaler MetalFX made is the one asked for.
    let s = &scaler.scaler;
    // SAFETY: plain properties of a live scaler.
    let made = unsafe {
        (
            [s.inputWidth(), s.inputHeight()],
            [s.outputWidth(), s.outputHeight()],
            [
                s.colorTextureFormat(),
                s.depthTextureFormat(),
                s.motionTextureFormat(),
            ],
            s.outputTextureFormat(),
        )
    };
    let formats = [title.color, title.depth, title.motion];
    assert_eq!(
        made,
        (title.input, title.output, formats, title.output_format)
    );
    // MetalFX reads its inputs as shader resources and writes the output.
    let [color, depth, motion, output] = scaler.usage();
    for read in [color, depth, motion] {
        assert!(read.contains(MTLTextureUsage::ShaderRead), "{read:?}");
    }
    assert!(!output.is_empty(), "{output:?}");
    // A size MetalFX would abort on is refused instead.
    for output in [[0, 1080], [16385, 9216]] {
        let e = TemporalScaler::new(&m.dev, TemporalDesc { output, ..title }).err();
        assert!(e.is_some_and(|e| e.contains("size")), "{output:?}");
    }
}

/// Detail between the render pixels: two sine waves of 0.4 cycles per render pixel, one across and
/// one down, at `(u, v)` in [0, 1] over the picture.
fn detail(u: f32, v: f32) -> f32 {
    use std::f32::consts::TAU;
    let k = [IN[0] as f32 * 0.4, IN[1] as f32 * 0.4];
    0.5 + 0.2 * (TAU * u * k[0]).sin() + 0.2 * (TAU * v * k[1]).sin()
}

/// The colour as a renderer jittered by `j` makes it: render pixel `(x, y)` holds [`detail`] at
/// `(x + 0.5 + j.x, y + 0.5 + j.y)` render pixels from the top left.
fn rendered(m: &Metal, q: &Queue, j: [f32; 2]) -> Tex {
    let at = |x: usize, y: usize| {
        let g = detail(
            (x as f32 + 0.5 + j[0]) / IN[0] as f32,
            (y as f32 + 0.5 + j[1]) / IN[1] as f32,
        );
        [g, g, g, 1.0]
    };
    let px: Vec<f32> = (0..IN[1])
        .flat_map(|y| (0..IN[0]).flat_map(move |x| at(x, y)))
        .collect();
    input(
        m,
        q,
        MTLPixelFormat::RGBA16Float,
        IN,
        &halves(px),
        IN[0] * 8,
    )
}

/// How far the output is from [`detail`] at the output pixels' centres: the root mean square
/// over all but a 4-pixel border.
fn detail_error(out: &[[f32; 4]]) -> f32 {
    let (mut sum, mut n) = (0.0, 0.0);
    for y in 4..OUT[1] - 4 {
        for x in 4..OUT[0] - 4 {
            let want = detail(
                (x as f32 + 0.5) / OUT[0] as f32,
                (y as f32 + 0.5) / OUT[1] as f32,
            );
            sum += (out[y * OUT[0] + x][0] - want).powi(2);
            n += 1.0;
        }
    }
    (sum / n).sqrt()
}

/// Upscales 40 jittered renders of [`detail`] with a fresh scaler, telling MetalFX `sign` times
/// each frame's sample offset as its jitter; returns the detail error then and the scaler and
/// frame to go on with.
fn converge(m: &Metal, q: &Queue, sign: [f32; 2]) -> (f32, TemporalScaler, Frame) {
    let scaler = TemporalScaler::new(&m.dev, desc(false)).expect("scaler");
    let f = frame(m, q, |_, _| [0.5; 3]);
    for n in 0..40 {
        let j = r2(n);
        let color = rendered(m, q, j);
        let cb = q.commandBuffer().unwrap();
        let jitter = [sign[0] * j[0], sign[1] * j[1]];
        let inputs = TemporalFrame {
            color: &color,
            ..f.inputs(jitter, n == 0)
        };
        scaler.encode(&cb, &inputs).unwrap();
        cb.commit();
        cb.waitUntilCompleted();
    }
    (detail_error(&read(m, q, &f.output)), scaler, f)
}

/// MetalFX's jitter is minus the sample's offset from the pixel centre, in render pixels with y
/// down, on both axes: a render sampled at `(x + 0.5 + j.x, y + 0.5 + j.y)` is told `-j`. With that
/// sign the detail between the render pixels builds up over the frames; with either axis the
/// other way round it does not. Title FidelityFX / TAAU CBVs already store this sign — wire them
/// through without a second negation (#745).
#[test]
fn the_jitter_is_minus_the_sample_offset() {
    let Some((m, q)) = gpu() else { return };
    let (right, ..) = converge(&m, &q, [-1.0, -1.0]);
    assert!(right < 0.07, "detail error {right} with the jitter negated");
    for sign in [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]] {
        let (wrong, ..) = converge(&m, &q, sign);
        assert!(
            right < 0.5 * wrong,
            "sign {sign:?}: {wrong} against {right} negated"
        );
    }
    // The units are render pixels: the offset in output pixels (x1.5) or scaled down to 2/3 of it
    // builds up less of the detail.
    for scale in [-1.5, -0.667] {
        let (wrong, ..) = converge(&m, &q, [scale; 2]);
        assert!(
            right < 0.9 * wrong,
            "scale {scale}: {wrong} against {right} at -1"
        );
    }
}

/// A reset drops the history: the frame after it has only its own samples, so the detail the
/// frames before it built up is gone.
#[test]
fn a_reset_drops_the_history() {
    let Some((m, q)) = gpu() else { return };
    let (_, scaler, f) = converge(&m, &q, [-1.0, -1.0]);
    let j = r2(40);
    let color = rendered(&m, &q, j);
    let mut after = [0.0; 2];
    for (n, reset) in [false, true].into_iter().enumerate() {
        let cb = q.commandBuffer().unwrap();
        let inputs = TemporalFrame {
            color: &color,
            ..f.inputs([-j[0], -j[1]], reset)
        };
        scaler.encode(&cb, &inputs).unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        after[n] = detail_error(&read(&m, &q, &f.output));
    }
    let [kept, reset] = after;
    assert!(
        reset > 1.8 * kept,
        "detail error {reset} after a reset, {kept} without"
    );
}

#[test]
fn mismatches_are_named() {
    let read = MTLTextureUsage::ShaderRead;
    let rw = read | MTLTextureUsage::ShaderWrite;
    let want = (MTLPixelFormat::RGBA16Float, [4, 2], read);
    assert_eq!(
        mismatch("colour", want, (MTLPixelFormat::RGBA16Float, [4, 2], rw)),
        Ok(())
    );
    let e = mismatch("colour", want, (MTLPixelFormat::RG16Float, [4, 2], read)).unwrap_err();
    assert!(
        e.contains("colour") && e.contains("MTLPixelFormat(65)"),
        "{e}"
    );
    let e = mismatch("depth", want, (MTLPixelFormat::RGBA16Float, [2, 4], read)).unwrap_err();
    assert!(e.contains("depth") && e.contains("[2, 4]"), "{e}");
    let e = mismatch("output", (MTLPixelFormat::RGBA16Float, [4, 2], rw), want).unwrap_err();
    assert!(e.contains("output") && e.contains("lacks"), "{e}");
}

/// `reactive_mask_format: None` leaves today's descriptor flags and issues no reactive bind.
#[test]
fn reactive_none_is_a_noop() {
    let d = desc(false);
    assert_eq!(reactive_descriptor_plan(&d), (false, None));
    assert_eq!(reactive_bind_count(&d), 0);
    let Some((m, _q)) = gpu() else { return };
    let built = build_descriptor(&m.dev, &d).expect("descriptor");
    // SAFETY: fresh descriptor; reactive setters were not called.
    unsafe {
        assert!(!built.isReactiveMaskTextureEnabled());
    }
}

/// A mask format enables the descriptor flag, sets the format, and binds exactly once.
#[test]
fn reactive_format_enables_and_binds_once() {
    let format = MTLPixelFormat::R8Unorm;
    let d = TemporalDesc {
        reactive_mask_format: Some(format),
        ..desc(false)
    };
    assert_eq!(reactive_descriptor_plan(&d), (true, Some(format)));
    assert_eq!(reactive_bind_count(&d), 1);
    let Some((m, q)) = gpu() else { return };
    let built = build_descriptor(&m.dev, &d).expect("descriptor");
    // SAFETY: descriptor configured with reactive mask enabled.
    unsafe {
        assert!(built.isReactiveMaskTextureEnabled());
        assert_eq!(built.reactiveMaskTextureFormat(), format);
    }
    let scaler = TemporalScaler::new(&m.dev, d).expect("scaler with reactive mask");
    assert_eq!(scaler.desc().reactive_mask_format, Some(format));
    let f = frame(&m, &q, |_, _| [0.5; 3]);
    let mask = input(
        &m,
        &q,
        format,
        IN,
        &vec![0u8; IN[0] * IN[1]],
        IN[0],
    );
    let cb = q.commandBuffer().unwrap();
    let missing = TemporalFrame {
        reactive: None,
        ..f.inputs([0.0; 2], true)
    };
    let e = scaler.encode(&cb, &missing).unwrap_err();
    assert!(e.contains("reactive"), "{e}");
    let with_mask = TemporalFrame {
        reactive: Some(&mask),
        ..f.inputs([0.0; 2], true)
    };
    scaler.encode(&cb, &with_mask).expect("encode with reactive mask");
    cb.commit();
    cb.waitUntilCompleted();
}
