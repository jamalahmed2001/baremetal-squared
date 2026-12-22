//! MetalFX frame interpolator tests on synthetic pictures: no title data. Several of them are
//! probes of what MetalFX does (formats, motion sign, camera values, cost); each says what it
//! found in its doc comment.

use super::*;
use crate::metal::Metal;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLLoadAction, MTLOrigin, MTLRenderPassDescriptor, MTLResourceOptions, MTLSize, MTLStoreAction,
    MTLTextureDescriptor,
};

pub(crate) type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
pub(crate) type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// The size of the small pictures: colour, depth and motion all this size, so a motion vector of
/// one is one pixel of every texture.
pub(crate) const SIZE: [usize; 2] = [160, 90];

fn desc(color: MTLPixelFormat) -> InterpolateDesc {
    InterpolateDesc {
        input: SIZE,
        output: SIZE,
        color,
        depth: MTLPixelFormat::Depth32Float,
        motion: MTLPixelFormat::RG16Float,
        output_format: color,
    }
}

/// The device and a queue, or `None` (said why) without a GPU or MetalFX frame interpolation.
pub(crate) fn gpu() -> Option<(Metal, Queue)> {
    let m = crate::msc::test_resource(Metal::new())?;
    // SAFETY: a class method taking the device.
    if !unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(&m.dev) } {
        crate::msc::skip_or_fail("this GPU has no MetalFX frame interpolation");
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

/// What the tests give every input: read, write and render, more than MetalFX asks for.
fn all_usage() -> MTLTextureUsage {
    MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget
}

/// A private texture holding `bytes` (rows of `row` bytes).
fn filled(m: &Metal, q: &Queue, format: MTLPixelFormat, size: [usize; 2], bytes: &[u8]) -> Tex {
    let t = texture(m, format, size, all_usage(), MTLStorageMode::Private);
    let row = bytes.len() / size[1];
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

/// An RGBA8Unorm picture from `grey(x, y)` in [0, 255].
pub(crate) fn picture(m: &Metal, q: &Queue, size: [usize; 2], grey: impl Fn(usize, usize) -> u8) -> Tex {
    let px: Vec<u8> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let g = grey(x, y);
            [g, g, g, 255]
        })
        .collect();
    filled(m, q, MTLPixelFormat::RGBA8Unorm, size, &px)
}

/// An RG16Float motion texture from `v(x, y)`, in pixels.
fn motion(m: &Metal, q: &Queue, size: [usize; 2], v: impl Fn(usize, usize) -> [f32; 2]) -> Tex {
    let px: Vec<u8> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| v(x, y))
        .flat_map(|c| half(c).to_le_bytes())
        .collect();
    filled(m, q, MTLPixelFormat::RG16Float, size, &px)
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

/// The red channel of RGBA8 texture `t`, row by row.
pub(crate) fn read(m: &Metal, q: &Queue, t: &Tex) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let dst = m
        .dev
        .newBufferWithLength_options(w * h * 4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds every row of the texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
            &dst, 0, w * 4, w * h * 4,
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: a completed shared buffer of w * h RGBA8 pixels.
    let px = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), w * h * 4) };
    px.chunks(4).map(|p| p[0]).collect()
}

/// The camera of the tests unless one says otherwise: near 0.1, far 1000, 60 degrees.
const CAMERA: [f32; 3] = [0.1, 1000.0, 60.0];

/// The textures that stay the same from frame to frame: depth, a private output.
struct Fixed {
    depth: Tex,
    output: Tex,
}

fn fixed(m: &Metal, q: &Queue, size: [usize; 2], out: [usize; 2]) -> Fixed {
    Fixed {
        depth: depth(m, q, MTLPixelFormat::Depth32Float, size, 0.5),
        output: texture(
            m,
            MTLPixelFormat::RGBA8Unorm,
            out,
            all_usage(),
            MTLStorageMode::Private,
        ),
    }
}

impl Fixed {
    fn frame<'a>(
        &'a self,
        color: &'a Tex,
        prev_color: &'a Tex,
        motion: &'a Tex,
        camera: [f32; 3],
        reset: bool,
    ) -> InterpolateFrame<'a> {
        InterpolateFrame {
            color,
            prev_color,
            depth: &self.depth,
            motion,
            output: &self.output,
            jitter: [0.0; 2],
            motion_scale: [1.0, 1.0],
            depth_reversed: true,
            delta_seconds: 1.0 / 30.0,
            near: camera[0],
            far: camera[1],
            fov_degrees: camera[2],
            reset,
            fence: None,
        }
    }
}

/// Encodes `frame` into its own command buffer and waits; it must complete without an error.
fn interpolate(it: &Interpolator, q: &Queue, frame: &InterpolateFrame<'_>) {
    let cb = q.commandBuffer().unwrap();
    it.encode(&cb, frame).expect("a fitting frame encodes");
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
}

/// The device this Mac has supports the Metal 3 interpolator (and says whether Metal 4's too).
#[test]
fn the_gpu_supports_frame_interpolation() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    // SAFETY: class methods taking the device.
    let (metal3, metal4) = unsafe {
        (
            MTLFXFrameInterpolatorDescriptor::supportsDevice(&m.dev),
            MTLFXFrameInterpolatorDescriptor::supportsMetal4FX(&m.dev),
        )
    };
    eprintln!(
        "{}: frame interpolation {metal3}, Metal 4 frame interpolation {metal4}",
        m.dev.name()
    );
    assert!(
        metal3,
        "{} has no MetalFX frame interpolation",
        m.dev.name()
    );
}

/// The title's sizes (1280x720 depth and motion, 1920x1080 colour and output) and formats, with
/// no temporal scaler attached: which colour formats MetalFX makes an interpolator for, with the
/// title's Depth32Float_Stencil8 and plain Depth32Float depth and RG16Float motion.
///
/// Measured on an M5 Max (macOS 27.2): every one of them, 8-bit, sRGB, 10-bit and half float,
/// with either depth. MetalFX asks for shader read of colour, depth and motion, and only render
/// target of the output.
#[test]
fn the_title_formats_and_sizes_make_an_interpolator() {
    let Some((m, _q)) = gpu() else { return };
    let colors = [
        MTLPixelFormat::RGBA8Unorm,
        MTLPixelFormat::RGBA8Unorm_sRGB,
        MTLPixelFormat::BGRA8Unorm,
        MTLPixelFormat::BGRA8Unorm_sRGB,
        MTLPixelFormat::RGB10A2Unorm,
        MTLPixelFormat::BGR10A2Unorm,
        MTLPixelFormat::RGBA16Float,
    ];
    let mut made = Vec::new();
    for color in colors {
        for depth in [
            MTLPixelFormat::Depth32Float_Stencil8,
            MTLPixelFormat::Depth32Float,
        ] {
            let title = InterpolateDesc {
                input: [1280, 720],
                output: [1920, 1080],
                depth,
                ..desc(color)
            };
            match Interpolator::new(&m.dev, title) {
                Ok(it) => {
                    assert_eq!(it.desc(), &title);
                    let [c, d, mo, o] = it.usage();
                    eprintln!("{color:?} {depth:?}: made; usage {c:?} {d:?} {mo:?} {o:?}");
                    made.push((color, depth));
                }
                Err(e) => eprintln!("{color:?} {depth:?}: {e}"),
            }
        }
    }
    let want: Vec<_> = colors
        .into_iter()
        .flat_map(|c| {
            [
                (c, MTLPixelFormat::Depth32Float_Stencil8),
                (c, MTLPixelFormat::Depth32Float),
            ]
        })
        .collect();
    assert_eq!(made, want);
}

/// A still picture (the same colour twice, no motion) interpolates to itself.
#[test]
fn a_still_picture_interpolates_to_itself() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let grey = |x: usize, y: usize| (40 + x + y) as u8;
    let color = picture(&m, &q, SIZE, grey);
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    for n in 0..3 {
        interpolate(&it, &q, &f.frame(&color, &color, &still, CAMERA, n == 0));
    }
    let out = read(&m, &q, &f.output);
    let worst = (0..SIZE[0] * SIZE[1])
        .map(|i| (out[i] as i32 - grey(i % SIZE[0], i / SIZE[0]) as i32).abs())
        .max()
        .unwrap();
    assert!(worst <= 1, "a pixel moved {worst}/255");
}

/// How many pictures of the moving square the tests make.
pub(crate) const FRAMES: usize = 6;

/// Where a 16-pixel square stands in frame `n`: its left edge.
pub(crate) fn square_x(n: usize) -> usize {
    16 + 16 * n
}

/// A white 16x16 square on black at `x`, rows 37 to 52.
pub(crate) fn square(m: &Metal, q: &Queue, x: usize) -> Tex {
    picture(m, q, SIZE, |px, py| {
        if (x..x + 16).contains(&px) && (37..53).contains(&py) {
            255
        } else {
            0
        }
    })
}

/// The centre of brightness on x of a picture's red channel (pixels over half white).
pub(crate) fn centre(px: &[u8]) -> f32 {
    let (mut sum, mut n) = (0.0, 0.0);
    for (i, &v) in px.iter().enumerate() {
        if v > 127 {
            sum += (i % SIZE[0]) as f32 + 0.5;
            n += 1.0;
        }
    }
    sum / n
}

/// Moves the square 16 pixels right per frame over 6 frames, the motion on the square in each
/// frame `motion_x`, everything else still; returns each output's square centre and the last
/// output.
fn moving(m: &Metal, q: &Queue, camera: [f32; 3], motion_x: f32) -> (Vec<f32>, Vec<u8>) {
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(m, q, SIZE, SIZE);
    let frames: Vec<Tex> = (0..FRAMES).map(|n| square(m, q, square_x(n))).collect();
    let mut centres = Vec::new();
    let mut last = Vec::new();
    for n in 1..FRAMES {
        let x = square_x(n);
        let mv = motion(m, q, SIZE, |px, py| {
            if (x..x + 16).contains(&px) && (37..53).contains(&py) {
                [motion_x, 0.0]
            } else {
                [0.0; 2]
            }
        });
        interpolate(
            &it,
            q,
            &f.frame(&frames[n], &frames[n - 1], &mv, camera, n == 1),
        );
        last = read(m, q, &f.output);
        centres.push(centre(&last));
    }
    (centres, last)
}

/// The motion texture points from where a pixel is now to where it was: a square that moved 16
/// pixels right has motion -16, as Apple's header says, and the generated picture puts it halfway.
///
/// Measured on an M5 Max (macOS 27.2): the first two encodes after a reset return the current
/// picture unchanged (the reset one and the one after it); from the third on the square lands
/// exactly halfway with motion -16. With motion 0 it also lands exactly halfway (MetalFX finds the
/// motion of a plain square from the two colours itself); with the sign the wrong way round, +16,
/// it lands about 3 pixels short. So -16 is the sign, and wrong vectors hurt more than none.
#[test]
fn a_moved_square_lands_halfway() {
    let Some((m, q)) = gpu() else { return };
    // The current frame's square centre is square_x(n) + 8; halfway to the one before is
    // square_x(n).
    let current: Vec<f32> = (1..FRAMES).map(|n| square_x(n) as f32 + 8.0).collect();
    let halfway: Vec<f32> = (1..FRAMES).map(|n| square_x(n) as f32).collect();
    let runs: Vec<(f32, Vec<f32>)> = [-16.0, 16.0, 0.0]
        .into_iter()
        .map(|v| (v, moving(&m, &q, CAMERA, v).0))
        .collect();
    for (v, centres) in &runs {
        eprintln!("motion {v}: centres {centres:?}; current {current:?}, halfway {halfway:?}");
    }
    for (v, centres) in &runs {
        assert_eq!(centres[..2], current[..2], "motion {v}: warm-up");
    }
    for (v, centres) in &runs[..2] {
        let off = centres[2..]
            .iter()
            .zip(&halfway[2..])
            .map(|(c, h)| (c - h).abs());
        let off = off.fold(0.0, f32::max);
        match v {
            -16.0 => assert!(off <= 0.5, "motion {v}: {centres:?} against {halfway:?}"),
            _ => assert!(off > 2.0, "motion {v} lands halfway too: {centres:?}"),
        }
    }
    assert_eq!(runs[2].1[2..], halfway[2..], "motion 0");
}

/// Near, far and field of view: the moved square with (0.1, 1000, 60) and with (1, 100, 90).
/// Both still land halfway; the message says how far the two pictures differ.
///
/// Measured on an M5 Max (macOS 27.2): not one pixel differs. With flat depth and a plain square
/// that says only that guessed values do no harm here; a scene with depth edges may differ.
#[test]
fn the_camera_values_change_the_output_or_do_not() {
    let Some((m, q)) = gpu() else { return };
    let (a, pa) = moving(&m, &q, CAMERA, -16.0);
    let (b, pb) = moving(&m, &q, [1.0, 100.0, 90.0], -16.0);
    let diff = pa
        .iter()
        .zip(&pb)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .max()
        .unwrap();
    eprintln!("camera 0.1/1000/60 {a:?}, 1/100/90 {b:?}, largest pixel difference {diff}/255");
    let want = square_x(FRAMES - 1) as f32;
    for c in [a[FRAMES - 2], b[FRAMES - 2]] {
        assert!((c - want).abs() <= 2.0, "{c} against {want} (diff {diff})");
    }
}

/// A frame that does not fit the interpolator is refused with the reason, before MetalFX sees it.
#[test]
fn a_frame_that_does_not_fit_is_refused() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let color = picture(&m, &q, SIZE, |_, _| 128);
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    let small = picture(&m, &q, [80, 45], |_, _| 128);
    let bgra = texture(
        &m,
        MTLPixelFormat::BGRA8Unorm,
        SIZE,
        all_usage(),
        MTLStorageMode::Private,
    );
    let unreadable = texture(
        &m,
        MTLPixelFormat::RGBA8Unorm,
        SIZE,
        MTLTextureUsage::RenderTarget,
        MTLStorageMode::Private,
    );
    let shared = texture(
        &m,
        MTLPixelFormat::RGBA8Unorm,
        SIZE,
        all_usage(),
        MTLStorageMode::Shared,
    );
    let good = || f.frame(&color, &color, &still, CAMERA, true);
    let cb = q.commandBuffer().unwrap();
    let err = |frame: InterpolateFrame<'_>| it.encode(&cb, &frame).unwrap_err();
    let e = err(InterpolateFrame {
        color: &small,
        ..good()
    });
    assert!(e.contains("colour") && e.contains("[80, 45]"), "{e}");
    let e = err(InterpolateFrame {
        prev_color: &bgra,
        ..good()
    });
    assert!(
        e.contains("previous colour") && e.contains("MTLPixelFormat(80)"),
        "{e}"
    );
    let e = err(InterpolateFrame {
        motion: &color,
        ..good()
    });
    assert!(e.contains("motion"), "{e}");
    let e = err(InterpolateFrame {
        depth: &still,
        ..good()
    });
    assert!(e.contains("depth"), "{e}");
    let e = err(InterpolateFrame {
        color: &unreadable,
        ..good()
    });
    assert!(e.contains("colour") && e.contains("lacks"), "{e}");
    let e = err(InterpolateFrame {
        output: &shared,
        ..good()
    });
    assert!(e.contains("private"), "{e}");
    // Nothing was encoded: the command buffer runs empty.
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    // A committed command buffer: MetalFX would crash encoding into it.
    let e = it.encode(&cb, &good()).unwrap_err();
    assert!(e.contains("committed"), "{e}");
}

/// Sizes Metal makes no texture of are refused before MetalFX makes the interpolator (it aborts
/// the process on them).
#[test]
fn sizes_metal_cannot_make_are_refused() {
    let with = |input, output| InterpolateDesc {
        input,
        output,
        ..desc(MTLPixelFormat::RGBA8Unorm)
    };
    assert_eq!(interpolate_sizes(&with(SIZE, SIZE)), Ok(()));
    assert_eq!(interpolate_sizes(&with([1280, 720], [1920, 1080])), Ok(()));
    for (input, output, says) in [
        ([0, 90], SIZE, "0x90"),
        (SIZE, [160, 0], "160x0"),
        ([16385, 90], SIZE, "16385x90"),
        (SIZE, [16385, 9216], "16385x9216"),
    ] {
        let e = interpolate_sizes(&with(input, output)).unwrap_err();
        assert!(e.contains(says), "{input:?} to {output:?}: {e}");
    }
    let Some((m, _q)) = gpu() else { return };
    let e = Interpolator::new(&m.dev, with(SIZE, [0, 90])).err();
    assert!(e.is_some_and(|e| e.contains("size")));
}

/// With a reset, a previous picture that has nothing to do with the current one does not show:
/// the output is the current picture.
#[test]
fn a_reset_ignores_the_previous_picture() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let grey = |x: usize, _| (60 + x) as u8;
    let color = picture(&m, &q, SIZE, grey);
    let garbage = picture(
        &m,
        &q,
        SIZE,
        |x, y| if (x / 4 + y / 4) % 2 == 0 { 255 } else { 0 },
    );
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    interpolate(&it, &q, &f.frame(&color, &garbage, &still, CAMERA, true));
    let out = read(&m, &q, &f.output);
    let worst = (0..SIZE[0] * SIZE[1])
        .map(|i| (out[i] as i32 - grey(i % SIZE[0], i / SIZE[0]) as i32).abs())
        .max()
        .unwrap();
    assert!(
        worst <= 2,
        "the reset output is {worst}/255 off the current picture"
    );
}

/// What one interpolated 1080p frame costs on the GPU: 32 frames at the title's sizes (1280x720
/// depth and motion, 1920x1080 colour), the median of each command buffer's GPU time.
///
/// Measured on an M5 Max (macOS 27.2), idle GPU: median 0.83 ms, 0.23 to 3.89 ms.
#[test]
fn one_frame_costs_this_long() {
    let Some((m, q)) = gpu() else { return };
    let (input, output) = ([1280, 720], [1920, 1080]);
    let it = Interpolator::new(
        &m.dev,
        InterpolateDesc {
            input,
            output,
            depth: MTLPixelFormat::Depth32Float_Stencil8,
            ..desc(MTLPixelFormat::RGBA8Unorm)
        },
    )
    .expect("interpolator");
    let f = Fixed {
        depth: depth(&m, &q, MTLPixelFormat::Depth32Float_Stencil8, input, 0.5),
        output: texture(
            &m,
            MTLPixelFormat::RGBA8Unorm,
            output,
            all_usage(),
            MTLStorageMode::Private,
        ),
    };
    let frames = [
        picture(&m, &q, output, |x, y| ((x + y) % 256) as u8),
        picture(&m, &q, output, |x, y| ((x + y + 8) % 256) as u8),
    ];
    let mv = motion(&m, &q, input, |_, _| [-4.0, 0.0]);
    let mut ms = Vec::new();
    for n in 0..32 {
        let frame = f.frame(&frames[n % 2], &frames[(n + 1) % 2], &mv, CAMERA, n == 0);
        let cb = q.commandBuffer().unwrap();
        it.encode(&cb, &frame).expect("a fitting frame encodes");
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        ms.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
    }
    let first = ms[0];
    ms.sort_by(f64::total_cmp);
    let median = ms[ms.len() / 2];
    eprintln!(
        "1080p interpolation: median {median:.2} ms, min {:.2}, max {:.2}, first {first:.2}",
        ms[0],
        ms[ms.len() - 1]
    );
    assert!(median < 16.0, "median {median} ms");
}

/// All depth (`R32Float`, `R16Float`, `Depth32Float`, `Depth32Float_Stencil8`) and motion
/// (`RG16Float`, `RGBA16Float`, `RG32Float`) formats the title's upscaler may bind are accepted
/// natively by `MTLFXFrameInterpolator` at `[1280, 720]` -> `[1920, 1080]`.
#[test]
fn depth_and_motion_formats_supported_by_interpolator() {
    let Some((m, q)) = gpu() else { return };
    for d in [
        MTLPixelFormat::R32Float,
        MTLPixelFormat::R16Float,
        MTLPixelFormat::Depth32Float,
        MTLPixelFormat::Depth32Float_Stencil8,
    ] {
        Interpolator::new(
            &m.dev,
            InterpolateDesc {
                input: [1280, 720],
                output: [1920, 1080],
                depth: d,
                ..desc(MTLPixelFormat::RGBA8Unorm)
            },
        )
        .unwrap_or_else(|e| panic!("depth {d:?} rejected: {e}"));
    }
    for mo in [
        MTLPixelFormat::RG16Float,
        MTLPixelFormat::RGBA16Float,
        MTLPixelFormat::RG32Float,
    ] {
        Interpolator::new(
            &m.dev,
            InterpolateDesc {
                input: [1280, 720],
                output: [1920, 1080],
                motion: mo,
                ..desc(MTLPixelFormat::RGBA8Unorm)
            },
        )
        .unwrap_or_else(|e| panic!("motion {mo:?} rejected: {e}"));
    }
    // Verify encoding completes cleanly with R32Float depth (as bound by the title's SRV).
    let it = Interpolator::new(
        &m.dev,
        InterpolateDesc {
            input: SIZE,
            output: SIZE,
            depth: MTLPixelFormat::R32Float,
            ..desc(MTLPixelFormat::RGBA8Unorm)
        },
    )
    .expect("R32Float depth interpolator");
    let depth_r32 = filled(
        &m,
        &q,
        MTLPixelFormat::R32Float,
        SIZE,
        &0.5f32.to_le_bytes().repeat(SIZE[0] * SIZE[1]),
    );
    let color = picture(&m, &q, SIZE, |x, y| (40 + x + y) as u8);
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    let out = texture(
        &m,
        MTLPixelFormat::RGBA8Unorm,
        SIZE,
        all_usage(),
        MTLStorageMode::Private,
    );
    let frame = InterpolateFrame {
        color: &color,
        prev_color: &color,
        depth: &depth_r32,
        motion: &still,
        output: &out,
        jitter: [0.0; 2],
        motion_scale: [1.0, 1.0],
        depth_reversed: true,
        delta_seconds: 1.0 / 30.0,
        near: CAMERA[0],
        far: CAMERA[1],
        fov_degrees: CAMERA[2],
        reset: true,
        fence: None,
    };
    interpolate(&it, &q, &frame);
}

/// When `input` (`[80, 45]`) is half of `output` (`[160, 90]`), `MTLFXFrameInterpolator`
/// interprets `motion * motion_scale` in **input (render) pixels** — matching `MTLFXTemporalScaler`
/// (`TITLE_MOTION_SCALE = [1.0, 1.0]`). A 24-output-px (= 12-input-px) jump per frame lands at
/// the exact midpoint on frame 3 and 4 with `motion_scale = [1.0, 1.0]`, whereas `[2.0, 2.0]`
/// (output-pixel scaling) and `[0.0, 0.0]` (zero motion) both miss frame 3 by >= 8 px.
#[test]
fn motion_scale_is_in_input_pixels_when_input_differs_from_output() {
    let Some((m, q)) = gpu() else { return };
    let input = [80, 45];
    let output = SIZE;
    let it = Interpolator::new(
        &m.dev,
        InterpolateDesc {
            input,
            output,
            depth: MTLPixelFormat::Depth32Float,
            motion: MTLPixelFormat::RG16Float,
            color: MTLPixelFormat::RGBA8Unorm,
            output_format: MTLPixelFormat::RGBA8Unorm,
        },
    )
    .expect("interpolator");
    let f = fixed(&m, &q, input, output);
    let sq_x = |n: usize| 8 + 24 * n;
    let frames: Vec<Tex> = (0..5).map(|n| square(&m, &q, sq_x(n))).collect();
    let run_scale = |scale: f32| -> Vec<f32> {
        let mut centres = Vec::new();
        for n in 1..5 {
            let x_out = sq_x(n);
            let mv = motion(&m, &q, input, |px, py| {
                let (ox, oy) = (px * 2, py * 2);
                if (x_out..x_out + 16).contains(&ox) && (37..53).contains(&oy) {
                    [-12.0, 0.0]
                } else {
                    [0.0, 0.0]
                }
            });
            let mut fr = f.frame(&frames[n], &frames[n - 1], &mv, CAMERA, n == 1);
            fr.motion_scale = [scale, scale];
            interpolate(&it, &q, &fr);
            centres.push(centre(&read(&m, &q, &f.output)));
        }
        centres
    };
    let want: Vec<f32> = (1..5).map(|n| sq_x(n) as f32 - 4.0).collect();
    let s1 = run_scale(1.0);
    let s2 = run_scale(2.0);
    let s0 = run_scale(0.0);
    for i in 2..4 {
        assert!(
            (s1[i] - want[i]).abs() <= 0.5,
            "motion_scale=1.0 frame {}: got {} want {}",
            i + 1,
            s1[i],
            want[i]
        );
    }
    assert!(
        (s2[2] - want[2]).abs() >= 6.0,
        "motion_scale=2.0 should overshoot frame 3: got {s2:?} want {want:?}"
    );
    assert!(
        (s0[2] - want[2]).abs() >= 6.0,
        "zero motion should fail frame 3 on fast 24px jump: got {s0:?} want {want:?}"
    );
}
