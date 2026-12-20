//! Frame interpolation at present on synthetic pictures (no title data): the moving square of
//! `metalfx_interpolate_tests`, fed in as real frames 100 ms apart.

use super::*;
use crate::metalfx_interpolate::tests::{
    FRAMES, SIZE, Tex, centre, gpu, picture, read, square, square_x,
};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// Waits for the work queued so far on `q`.
fn finish(q: &ProtocolObject<dyn MTLCommandQueue>) {
    let cb = q.commandBuffer().unwrap();
    cb.commit();
    cb.waitUntilCompleted();
}

/// `check` encodes every frame after the first and shows nothing; from the third encode the
/// output holds the square halfway between the last two pictures (zero motion, flat depth: what
/// the reference command gives).
#[test]
fn check_encodes_every_frame_and_the_output_lands_halfway() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let frames: Vec<Tex> = (0..FRAMES).map(|n| square(&m, &q, square_x(n))).collect();
    let mut centres = Vec::new();
    for (n, frame) in frames.iter().enumerate() {
        let shown = fi.real_frame(&m.dev, &q, frame, start + ms(100 * n as u64));
        assert_eq!(shown, None, "check never shows a generated picture");
        finish(&q);
        if n > 0 {
            centres.push(centre(&read(&m, &q, fi.output().expect("an output"))));
        }
    }
    let halfway: Vec<f32> = (3..FRAMES).map(|n| square_x(n) as f32).collect();
    assert_eq!(
        centres[2..],
        halfway[..],
        "centres from the third encode: {centres:?}"
    );
    let c = fi.counters();
    assert_eq!(
        (c.real, c.encodes, c.warm_up, c.ready, c.shown, c.failed),
        (6, 5, 2, 3, 0, 0)
    );
}

/// `on` returns the half interval once the output is a real midpoint.
#[test]
fn on_returns_the_half_interval_once_warm() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    let shown: Vec<Option<Duration>> = (0..5)
        .map(|n| {
            let frame = square(&m, &q, square_x(n));
            fi.real_frame(&m.dev, &q, &frame, start + ms(100 * n as u64))
        })
        .collect();
    finish(&q);
    assert_eq!(shown, vec![None, None, None, Some(ms(50)), Some(ms(50))]);
}

/// A picture of a new size makes a new interpolator and drops the history.
#[test]
fn a_new_size_makes_a_new_interpolator() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let big = picture(&m, &q, SIZE, |x, _| x as u8);
    let small = picture(&m, &q, [128, 72], |x, _| x as u8);
    for (n, frame) in [&big, &big, &small, &small].into_iter().enumerate() {
        fi.real_frame(&m.dev, &q, frame, start + ms(100 * n as u64));
    }
    finish(&q);
    let out = fi.output().expect("an output");
    assert_eq!((out.width(), out.height()), (128, 72));
    let c = fi.counters();
    assert_eq!((c.resets, c.encodes, c.failed), (2, 2, 0));
}

/// A colour format the interpolator was not measured with is not offered to MetalFX (which aborts
/// on some misfits): the frames are counted as failed and nothing is encoded.
#[test]
fn an_unmeasured_format_is_counted_and_not_encoded() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    // SAFETY: plain sizes; Metal validates them at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R8Unorm,
            SIZE[0],
            SIZE[1],
            false,
        )
    };
    td.setUsage(MTLTextureUsage::ShaderRead);
    let odd = m.dev.newTextureWithDescriptor(&td).unwrap();
    let start = Instant::now();
    for n in 0..4 {
        assert_eq!(fi.real_frame(&m.dev, &q, &odd, start + ms(100 * n)), None);
    }
    finish(&q);
    let c = fi.counters();
    assert_eq!((c.encodes, c.failed), (3, 4));
    assert!(fi.output().is_none());
}

/// A hard cut (another scene) between two real frames: that frame's generated picture is the real
/// one, not a double image; the cut is counted a frame later and the history dropped.
#[test]
fn a_hard_cut_shows_the_real_picture_and_resets() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    for n in 0..4 {
        fi.real_frame(&m.dev, &q, &square(&m, &q, square_x(n)), start + ms(100 * n as u64));
        finish(&q);
    }
    assert_eq!(fi.counters().cuts, 0, "a moving square is no cut");
    let other = picture(&m, &q, SIZE, |x, y| if (x / 20 + y / 15) % 2 == 0 { 30 } else { 230 });
    let shown = fi.real_frame(&m.dev, &q, &other, start + ms(400));
    finish(&q);
    assert!(shown.is_some(), "ready as before: the GPU decides");
    assert_eq!(read(&m, &q, fi.output().unwrap()), read(&m, &q, &other), "the real picture");
    let resets = fi.counters().resets;
    let shown = fi.real_frame(&m.dev, &q, &other, start + ms(500));
    finish(&q);
    assert_eq!(shown, None, "the history was dropped");
    let c = fi.counters();
    assert_eq!((c.cuts, c.resets), (1, resets + 1));
}

#[test]
fn the_log_line_says_real_and_presented_fps() {
    let window = Counters {
        real: 64,
        encodes: 64,
        ready: 60,
        shown: 56,
        warm_up: 2,
        resets: 1,
        skipped_no_drawable: 4,
        deferred: 30,
        cuts: 1,
        ..Default::default()
    };
    let line = log_line(Mode::On, &window, 8.0, Some(0.84), 0.0412);
    assert_eq!(
        line,
        "present interpolation: mode=On real=64 real_fps=8.0 shown=56 presented=120 \
         presented_fps=15.0 encodes=64 ready=60 warm_up=2 resets=1 stalls=0 cuts=1 \
         cut_diff_max=0.041 skipped_pace=0 skipped_no_drawable=4 deferred=30 failed=0 \
         interp_gpu_ms=0.84"
    );
    let line = log_line(Mode::Check, &Counters::default(), 1.0, None, 0.0);
    assert!(line.ends_with("interp_gpu_ms=-"), "{line}");
}

#[test]
fn counters_subtract_field_by_field() {
    let a = Counters {
        real: 10,
        encodes: 9,
        shown: 3,
        failed: 1,
        ..Default::default()
    };
    let b = Counters {
        real: 74,
        encodes: 73,
        shown: 50,
        failed: 1,
        ..Default::default()
    };
    let d = since(&b, &a);
    assert_eq!((d.real, d.encodes, d.shown, d.failed), (64, 64, 47, 0));
}

/// Reads a P6 PPM: width, height, RGB bytes.
fn ppm_file(path: &std::path::Path) -> (usize, usize, Vec<u8>) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !path.exists() && Instant::now() < deadline {
        std::thread::sleep(ms(10));
    }
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let header: Vec<&[u8]> = data.splitn(4, |b| b.is_ascii_whitespace()).collect();
    assert_eq!(header[0], b"P6");
    let num = |b: &[u8]| std::str::from_utf8(b).unwrap().parse::<usize>().unwrap();
    let (w, h) = (num(header[1]), num(header[2]));
    let rgb = data[data.len() - w * h * 3..].to_vec();
    (w, h, rgb)
}

/// The square's centre on x in an RGB picture of [`SIZE`] (red channel).
fn rgb_centre(rgb: &[u8]) -> f32 {
    centre(&rgb.chunks(3).map(|p| p[0]).collect::<Vec<_>>())
}

/// A dump asked for (by `BAREMETAL_FRAME_DUMP`) writes the next real midpoint with the two
/// pictures it lies between, beside the frame dump's file.
#[test]
fn a_requested_dump_writes_the_generated_picture_and_its_neighbours() {
    let Some((m, q)) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    dump_next_generated(dir.path().join("frame.ppm"));
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    for n in 0..5 {
        let frame = square(&m, &q, square_x(n));
        fi.real_frame(&m.dev, &q, &frame, start + ms(100 * n as u64));
    }
    finish(&q);
    // The first midpoint is the third encode: between frames 2 and 3.
    let (w, h, interp) = ppm_file(&dir.path().join("frame.interp.ppm"));
    assert_eq!([w, h], SIZE);
    assert_eq!(rgb_centre(&interp), square_x(3) as f32);
    let (_, _, prev) = ppm_file(&dir.path().join("frame.interp-prev.ppm"));
    assert_eq!(rgb_centre(&prev), square_x(2) as f32 + 8.0);
    let (_, _, next) = ppm_file(&dir.path().join("frame.interp-next.ppm"));
    assert_eq!(rgb_centre(&next), square_x(3) as f32 + 8.0);
}

/// HDR / EDR colour: MetalFX keeps RGBA16Float through the interpolator (no demotion to 8-bit).
#[test]
fn rgba16_float_hdr_format_is_preserved_by_the_interpolator() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    // SAFETY: plain sizes; Metal validates them at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA16Float,
            SIZE[0],
            SIZE[1],
            false,
        )
    };
    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    let frame = m.dev.newTextureWithDescriptor(&td).unwrap();
    for n in 0..3 {
        fi.real_frame(&m.dev, &q, &frame, start + ms(100 * n));
    }
    finish(&q);
    let out = fi.output().expect("an RGBA16Float output");
    assert_eq!(out.pixelFormat(), MTLPixelFormat::RGBA16Float);
    assert_eq!((out.width(), out.height()), (SIZE[0], SIZE[1]));
    let c = fi.counters();
    assert_eq!((c.failed, c.encodes), (0, 2), "{c:?}");
}

#[test]
fn eight_and_ten_bit_pixels_become_rgb() {
    let px = [10u8, 20, 30, 255];
    assert_eq!(
        rgb8(MTLPixelFormat::RGBA8Unorm, &px),
        Some(vec![10, 20, 30])
    );
    assert_eq!(
        rgb8(MTLPixelFormat::BGRA8Unorm_sRGB, &px),
        Some(vec![30, 20, 10])
    );
    // 10-bit red 1023, green 512, blue 4: the top 8 bits.
    let word: u32 = 1023 | (512 << 10) | (4 << 20) | (3 << 30);
    assert_eq!(
        rgb8(MTLPixelFormat::RGB10A2Unorm, &word.to_le_bytes()),
        Some(vec![255, 128, 1])
    );
    assert_eq!(
        rgb8(MTLPixelFormat::BGR10A2Unorm, &word.to_le_bytes()),
        Some(vec![1, 128, 255])
    );
    assert_eq!(rgb8(MTLPixelFormat::RGBA16Float, &[0; 8]), None);
}
