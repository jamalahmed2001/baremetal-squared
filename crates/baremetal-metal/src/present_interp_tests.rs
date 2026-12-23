//! Frame interpolation at present on synthetic pictures (no title data): tests real depth,
//! motion vector, jitter, motion_scale and reset propagation, snapshot-ring isolation, fail-closed
//! bypasses (missing UpscalePass, unsupported formats, movie plane, > 45 ms slow frames with
//! 2-frame re-arm hysteresis), hard cuts, HDR colour preservation, and frame dumps.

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

fn half_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "{v} is not a normal half");
    (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
}

fn make_private_tex(
    m: &crate::metal::Metal,
    q: &ProtocolObject<dyn MTLCommandQueue>,
    format: MTLPixelFormat,
    [w, h]: [usize; 2],
    bytes: &[u8],
) -> Tex {
    // SAFETY: positive 2D dimensions; Metal validates at creation.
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
    .expect("staging buffer");
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: buffer holds `h` rows of `row` bytes matching `w x h`.
    unsafe {
        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &src,
            0,
            row,
            row * h,
            MTLSize { width: w, height: h, depth: 1 },
            &t,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    t
}

/// Real R32Float depth (reversed-Z: 0.75 on foreground, 0.0 far) and RG16Float motion inputs.
fn real_inputs(
    m: &crate::metal::Metal,
    q: &ProtocolObject<dyn MTLCommandQueue>,
    size: [usize; 2],
    mv_fn: impl Fn(usize, usize) -> [f32; 2],
    jitter: [f32; 2],
    reset: bool,
) -> InterpFrameInputs {
    let [w, h] = size;
    let mut depth_bytes = Vec::with_capacity(w * h * 4);
    let mut mv_bytes = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let mv = mv_fn(x, y);
            let d: f32 = if mv != [0.0, 0.0] { 0.75 } else { 0.0 };
            depth_bytes.extend_from_slice(&d.to_le_bytes());
            mv_bytes.extend_from_slice(&half_bits(mv[0]).to_le_bytes());
            mv_bytes.extend_from_slice(&half_bits(mv[1]).to_le_bytes());
        }
    }
    let depth = make_private_tex(m, q, MTLPixelFormat::R32Float, size, &depth_bytes);
    let motion = make_private_tex(m, q, MTLPixelFormat::RG16Float, size, &mv_bytes);
    InterpFrameInputs::from_textures(
        depth,
        motion,
        CaptureMeta {
            depth_reversed: true,
            motion_scale: [1.0, 1.0],
            jitter,
            reset,
        },
    )
}

fn square_inputs(
    m: &crate::metal::Metal,
    q: &ProtocolObject<dyn MTLCommandQueue>,
    x: usize,
    motion_x: f32,
) -> InterpFrameInputs {
    real_inputs(
        m,
        q,
        SIZE,
        |px, py| {
            if (x..x + 16).contains(&px) && (37..53).contains(&py) {
                [motion_x, 0.0]
            } else {
                [0.0, 0.0]
            }
        },
        [0.125, -0.25],
        false,
    )
}

/// `check` encodes every frame after the first with real depth and motion and shows nothing;
/// from the third encode the output holds the square halfway between the last two pictures.
#[test]
fn check_encodes_every_frame_and_the_output_lands_halfway() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let frames: Vec<Tex> = (0..FRAMES).map(|n| square(&m, &q, square_x(n))).collect();
    let mut centres = Vec::new();
    for (n, frame) in frames.iter().enumerate() {
        let inputs = square_inputs(&m, &q, square_x(n), -16.0);
        let shown = fi.real_frame(&m.dev, &q, frame, Some(inputs), start + ms(40 * n as u64));
        assert_eq!(shown, None, "check never shows a generated picture");
        finish(&q);
        if n > 0 {
            centres.push(centre(&read(&m, &q, fi.output().expect("an output"))));
        }
    }
    let halfway: Vec<f32> = (3..FRAMES).map(|n| square_x(n) as f32).collect();
    for (got, want) in centres[2..].iter().zip(&halfway) {
        assert!(
            (got - want).abs() <= 0.5,
            "centres from the third encode: {centres:?} vs {halfway:?}"
        );
    }
    let c = fi.counters();
    assert_eq!(
        (c.real, c.encodes, c.warm_up, c.ready, c.shown, c.failed),
        (6, 5, 2, 3, 0, 0)
    );
}

/// Real non-zero render-res motion vectors (`80x45` depth/motion -> `160x90` color/output)
/// captured through `InterpInputsCapture` move a fast 24-output-px (= 12-input-px) square
/// smoothly to the exact midpoint on frame 3 and 4 (where zero-motion fails frame 3 by 12 px).
#[test]
fn real_nonzero_motion_captured_at_render_res_lands_exact_midpoint() {
    let Some((m, q)) = gpu() else { return };
    let input = [80, 45];
    let mut capture = InterpInputsCapture::default();
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    let sq_x = |n: usize| 8 + 24 * n;
    let frames: Vec<Tex> = (0..5).map(|n| square(&m, &q, sq_x(n))).collect();
    let mut centres = Vec::new();
    for n in 0..5 {
        let x_out = sq_x(n);
        let raw = real_inputs(
            &m,
            &q,
            input,
            |px, py| {
                let (ox, oy) = (px * 2, py * 2);
                if (x_out..x_out + 16).contains(&ox) && (37..53).contains(&oy) {
                    [-12.0, 0.0]
                } else {
                    [0.0, 0.0]
                }
            },
            [0.25, -0.25],
            false,
        );
        let cb = q.commandBuffer().unwrap();
        assert!(capture.capture_with_order(
            &m.dev,
            &cb,
            &raw.depth,
            &raw.motion,
            CaptureMeta {
                depth_reversed: true,
                motion_scale: [1.0, 1.0],
                jitter: [0.25, -0.25],
                reset: false,
            },
            |_| {},
            |_| {},
        ));
        cb.commit();
        let captured = capture.take_latest().expect("captured inputs");
        assert_eq!(captured.input, input);
        assert_eq!(captured.motion_scale, [1.0, 1.0]);
        assert_eq!(captured.jitter, [0.25, -0.25]);
        assert!(captured.depth_reversed);
        let shown = fi.real_frame(&m.dev, &q, &frames[n], Some(captured), start + ms(33 * n as u64));
        finish(&q);
        if n > 0 {
            centres.push(centre(&read(&m, &q, fi.output().expect("output"))));
        }
        if n >= 3 {
            assert!(shown.is_some(), "frame {n} should be ready");
        }
    }
    let want: Vec<f32> = (1..5).map(|n| sq_x(n) as f32 - 4.0).collect();
    for i in 2..4 {
        assert!(
            (centres[i] - want[i]).abs() <= 0.5,
            "frame {}: got {} want {} (all: {centres:?})",
            i + 1,
            centres[i],
            want[i]
        );
    }
}

/// Snapshot ring isolates captured depth/motion from immediate overwrite of the title's source
/// textures on the next command buffer before present runs.
#[test]
fn snapshot_ring_isolates_captured_inputs_from_source_overwrite() {
    let Some((m, q)) = gpu() else { return };
    let size = [32, 18];
    let mut capture = InterpInputsCapture::default();
    let d_src = make_private_tex(
        &m,
        &q,
        MTLPixelFormat::R32Float,
        size,
        &0.75f32.to_le_bytes().repeat(size[0] * size[1]),
    );
    let mv_src = make_private_tex(
        &m,
        &q,
        MTLPixelFormat::RG16Float,
        size,
        &[half_bits(-12.0).to_le_bytes(), half_bits(4.0).to_le_bytes()]
            .concat()
            .repeat(size[0] * size[1]),
    );
    let cb = q.commandBuffer().unwrap();
    assert!(capture.capture_with_order(
        &m.dev,
        &cb,
        &d_src,
        &mv_src,
        CaptureMeta {
            depth_reversed: true,
            motion_scale: [1.0, 1.0],
            jitter: [0.1, -0.2],
            reset: false,
        },
        |_| {},
        |_| {},
    ));
    cb.commit();

    // Immediately overwrite the source textures with zero before consuming the snapshot.
    let zero_mv = make_private_tex(
        &m,
        &q,
        MTLPixelFormat::RG16Float,
        size,
        &vec![0u8; size[0] * size[1] * 4],
    );
    let cb2 = q.commandBuffer().unwrap();
    let blit = cb2.blitCommandEncoder().unwrap();
    // SAFETY: identical format and dimensions.
    unsafe { blit.copyFromTexture_toTexture(&zero_mv, &mv_src) };
    blit.endEncoding();
    cb2.commit();
    cb2.waitUntilCompleted();

    let got = capture.take_latest().expect("snapshot still present");
    // Read back the first texel of the snapshot motion texture: must still hold (-12.0, 4.0).
    let buf = m
        .dev
        .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb3 = q.commandBuffer().unwrap();
    let blit = cb3.blitCommandEncoder().unwrap();
    // SAFETY: 1x1 RG16Float texel is 4 bytes.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &got.motion,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: 1, height: 1, depth: 1 },
            &buf,
            0,
            4,
            4,
        );
    }
    blit.endEncoding();
    cb3.commit();
    cb3.waitUntilCompleted();
    // SAFETY: completed 4-byte shared buffer holding two f16 values.
    let words = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u16>(), 2) };
    assert_eq!(words, [half_bits(-12.0), half_bits(4.0)]);
    // Taking again without a new UpscalePass returns None (fail closed).
    assert!(capture.take_latest().is_none());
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
            let inputs = square_inputs(&m, &q, square_x(n), -16.0);
            fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(40 * n as u64))
        })
        .collect();
    finish(&q);
    assert_eq!(shown, vec![None, None, None, Some(ms(20)), Some(ms(20))]);
}

/// `UpscalePass` cut `reset = true` propagates to `FrameInterp`, suppressing midpoint emission
/// on the cut frame and re-entering warm-up cleanly.
#[test]
fn upscale_reset_propagates_and_suppresses_midpoint() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    for n in 0..4 {
        let frame = square(&m, &q, square_x(n));
        let inputs = square_inputs(&m, &q, square_x(n), -16.0);
        let shown = fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n as u64));
        if n == 3 {
            assert!(shown.is_some());
        }
    }
    let resets_before = fi.counters().resets;
    let frame = square(&m, &q, square_x(4));
    let mut cut_inputs = square_inputs(&m, &q, square_x(4), -16.0);
    cut_inputs.reset = true;
    let shown = fi.real_frame(&m.dev, &q, &frame, Some(cut_inputs), start + ms(33 * 4));
    finish(&q);
    assert_eq!(shown, None, "cut reset must suppress emitting a midpoint");
    assert_eq!(fi.counters().resets, resets_before + 1);
}

/// Missing `UpscalePass` inputs (`None`) fail closed: bypasses without encoding and forces a
/// reset on the next real 3D frame.
#[test]
fn missing_inputs_bypasses_fail_closed_and_resets_next_frame() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    for n in 0..4 {
        let frame = square(&m, &q, square_x(n));
        let inputs = square_inputs(&m, &q, square_x(n), -16.0);
        fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n as u64));
    }
    let encodes_before = fi.counters().encodes;
    // Menu / loading frame: no UpscalePass ran.
    let menu = square(&m, &q, square_x(0));
    assert_eq!(
        fi.real_frame(&m.dev, &q, &menu, None, start + ms(33 * 4)),
        None
    );
    assert_eq!(fi.counters().encodes, encodes_before, "no encode without real inputs");
    assert_eq!(fi.counters().skipped_no_inputs, 1);
    // Next 3D frame must reset history (not ready immediately).
    let f5 = square(&m, &q, square_x(1));
    let inp5 = square_inputs(&m, &q, square_x(1), -16.0);
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f5, Some(inp5), start + ms(33 * 5)),
        None
    );
    finish(&q);
}

/// Unsupported depth/motion formats fail closed in `InterpInputsCapture` and clear `latest`.
#[test]
fn unsupported_depth_or_motion_format_fails_closed() {
    let Some((m, q)) = gpu() else { return };
    let mut capture = InterpInputsCapture::default();
    let bad = picture(&m, &q, [32, 18], |_, _| 128); // RGBA8Unorm: not a depth or motion format
    let good_mv = make_private_tex(
        &m,
        &q,
        MTLPixelFormat::RG16Float,
        [32, 18],
        &vec![0u8; 32 * 18 * 4],
    );
    let cb = q.commandBuffer().unwrap();
    let ok = capture.capture_with_order(
        &m.dev,
        &cb,
        &bad,
        &good_mv,
        CaptureMeta {
            depth_reversed: true,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            reset: false,
        },
        |_| {},
        |_| {},
    );
    cb.commit();
    cb.waitUntilCompleted();
    assert!(!ok);
    assert!(!capture.has_latest());
    assert!(capture.take_latest().is_none());
}

/// Raw frame time > 42 ms auto-bypasses in `FrameInterp` and requires 2 consecutive <= 42 ms
/// frames to re-arm with `reset = true` (plus warm-up before returning `Some(half)`).
#[test]
fn slow_frame_over_42ms_bypasses_and_rearms_with_hysteresis() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    // Warm up at 33 ms (ready on frame 3).
    for n in 0..4 {
        let frame = square(&m, &q, square_x(n % 4));
        let inputs = square_inputs(&m, &q, square_x(n % 4), -4.0);
        let shown = fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n as u64));
        if n == 3 {
            assert!(shown.is_some());
        }
    }
    let encodes_before = fi.counters().encodes;
    let f = square(&m, &q, square_x(1));
    // +48 ms (> 42 ms): auto-bypass.
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(99 + 48)),
        None
    );
    // +33 ms (1st good frame): still bypassed by hysteresis.
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(99 + 81)),
        None
    );
    assert_eq!(fi.counters().encodes, encodes_before, "slow frames do not encode");
    assert_eq!(fi.counters().skipped_slow, 2);
    // +33 ms (2nd good frame): re-arms with reset (warm-up 1), then warm-up 2, then ready!
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(99 + 114)),
        None
    );
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(99 + 147)),
        None
    );
    let ready = fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(99 + 180));
    finish(&q);
    assert!(ready.is_some(), "re-armed and warmed up after 2 good frames");
}

/// `MOVIE_PLANE_ACTIVE` bypasses `FrameInterp` and forces reset when the movie ends.
#[test]
fn movie_plane_active_bypasses_and_resets_on_recovery() {
    let Some((m, q)) = gpu() else { return };
    set_movie_plane_active(false);
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    for n in 0..4 {
        let f = square(&m, &q, square_x(n % 4));
        let inp = square_inputs(&m, &q, square_x(n % 4), -4.0);
        fi.real_frame(&m.dev, &q, &f, Some(inp), start + ms(33 * n as u64));
    }
    let encodes_before = fi.counters().encodes;
    set_movie_plane_active(true);
    let f = square(&m, &q, square_x(1));
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(33 * 4)),
        None
    );
    set_movie_plane_active(false);
    assert_eq!(fi.counters().encodes, encodes_before);
    // First frame after movie resets history (not immediately ready).
    assert_eq!(
        fi.real_frame(&m.dev, &q, &f, Some(square_inputs(&m, &q, square_x(1), 0.0)), start + ms(33 * 5)),
        None
    );
    finish(&q);
}

/// A picture of a new size (or a new render-input size) makes a new interpolator and drops history.
#[test]
fn a_new_size_makes_a_new_interpolator() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let big = picture(&m, &q, SIZE, |x, _| x as u8);
    let small = picture(&m, &q, [128, 72], |x, _| x as u8);
    for (n, (frame, in_sz)) in [
        (&big, SIZE),
        (&big, SIZE),
        (&small, [128, 72]),
        (&small, [128, 72]),
    ]
    .into_iter()
    .enumerate()
    {
        let inputs = real_inputs(&m, &q, in_sz, |_, _| [0.0, 0.0], [0.0, 0.0], false);
        fi.real_frame(&m.dev, &q, frame, Some(inputs), start + ms(33 * n as u64));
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
        let inputs = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.0, 0.0], false);
        assert_eq!(
            fi.real_frame(&m.dev, &q, &odd, Some(inputs), start + ms(33 * n)),
            None
        );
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
        let inputs = square_inputs(&m, &q, square_x(n), -16.0);
        fi.real_frame(
            &m.dev,
            &q,
            &square(&m, &q, square_x(n)),
            Some(inputs),
            start + ms(33 * n as u64),
        );
        finish(&q);
    }
    assert_eq!(fi.counters().cuts, 0, "a moving square is no cut");
    let other = picture(&m, &q, SIZE, |x, y| if (x / 20 + y / 15) % 2 == 0 { 30 } else { 230 });
    let inputs = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.0, 0.0], false);
    let shown = fi.real_frame(&m.dev, &q, &other, Some(inputs), start + ms(33 * 4));
    finish(&q);
    assert!(shown.is_some(), "ready as before: the GPU decides");
    assert_eq!(read(&m, &q, fi.output().unwrap()), read(&m, &q, &other), "the real picture");
    let resets = fi.counters().resets;
    let inputs2 = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.0, 0.0], false);
    let shown = fi.real_frame(&m.dev, &q, &other, Some(inputs2), start + ms(33 * 5));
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
        skipped_slow: 2,
        skipped_no_inputs: 1,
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
         cut_diff_max=0.041 skipped_pace=0 skipped_slow=2 skipped_no_inputs=1 \
         skipped_no_drawable=4 deferred=30 failed=0 interp_gpu_ms=0.84"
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
        skipped_slow: 1,
        skipped_no_inputs: 2,
        failed: 1,
        ..Default::default()
    };
    let b = Counters {
        real: 74,
        encodes: 73,
        shown: 50,
        skipped_slow: 4,
        skipped_no_inputs: 5,
        failed: 1,
        ..Default::default()
    };
    let d = since(&b, &a);
    assert_eq!(
        (d.real, d.encodes, d.shown, d.skipped_slow, d.skipped_no_inputs, d.failed),
        (64, 64, 47, 3, 3, 0)
    );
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
        let inputs = square_inputs(&m, &q, square_x(n), -16.0);
        fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n as u64));
    }
    finish(&q);
    // The first midpoint is the third encode: between frames 2 and 3.
    let (w, h, interp) = ppm_file(&dir.path().join("frame.interp.ppm"));
    assert_eq!([w, h], SIZE);
    assert!((rgb_centre(&interp) - square_x(3) as f32).abs() <= 0.5);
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
        let inputs = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.0, 0.0], false);
        fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n));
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

/// Pure filter test: CBV-overwrite zero-jitter resets after jittered frames are rejected immediately,
/// repeated phantom reset storms (>=3 in 16 frames) are suppressed, and isolated cuts re-arm cleanly.
#[test]
fn upscale_reset_filter_suppresses_phantom_storms_and_rearms_after_quiet_window() {
    let mut f = UpscaleResetFilter::default();
    // Normal jittered stream: zero-jitter fallback reset (`!taau_cbv_header_ok`) is dropped immediately.
    assert!(!f.accept(false, [0.25, -0.125]));
    assert!(
        !f.accept(true, [0.0, 0.0]),
        "zero-jitter CBV-overwrite reset after jittered frame must be rejected"
    );
    // Genuine isolated camera cuts with valid jitter are honored (rejected zero-jitter
    // CBV-overwrite fallbacks above must not poison the storm window).
    assert!(f.accept(true, [-0.25, 0.125]));
    assert!(f.accept(true, [0.15, -0.15]));
    // Reset storm (3rd non-fallback reset within 16 frames) latches suppression.
    assert!(!f.accept(true, [0.1, -0.1]));
    for _ in 0..30 {
        assert!(!f.accept(true, [0.1, -0.1]), "storm must remain suppressed");
    }
    // 16 consecutive quiet frames re-arm isolated cut detection.
    for _ in 0..16 {
        assert!(!f.accept(false, [0.25, 0.25]));
    }
    assert!(
        f.accept(true, [-0.1, 0.2]),
        "isolated camera cut must be honored again after 16 quiet frames"
    );
}

/// Steady gameplay under a phantom `inputs.reset` storm (like TAAU CBV races firing every 2nd frame)
/// must not throw away 85% of interpolated frames, while real GPU hard cuts still hold and reset.
#[test]
fn steady_gameplay_suppresses_phantom_upscale_reset_storm_while_gpu_cuts_hold() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    let mut ready_count = 0u64;
    for n in 0..32u64 {
        let frame = square(&m, &q, square_x((n % 4) as usize));
        let mut inputs = square_inputs(&m, &q, square_x((n % 4) as usize), -4.0);
        // Alternate nonzero jitter + phantom `reset = true` every 2nd frame.
        inputs.jitter = if n % 2 == 0 { [0.25, -0.125] } else { [0.0, 0.0] };
        inputs.reset = n > 0 && n % 2 == 1;
        if fi
            .real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n))
            .is_some()
        {
            ready_count += 1;
        }
        finish(&q);
    }
    let c = fi.counters();
    assert_eq!(
        c.resets, 1,
        "only the initial Keep should reset during steady gameplay with zero-jitter CBV resets: {c:?}"
    );
    assert!(
        ready_count >= 28,
        "steady gameplay must emit >= 28/32 interpolated frames, got {ready_count} ({c:?})"
    );
    // Real GPU hard cut still triggers CutDetector and resets cleanly.
    let other = picture(&m, &q, SIZE, |x, y| if (x / 20 + y / 15) % 2 == 0 { 30 } else { 230 });
    let inp_cut = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.25, 0.25], false);
    let _ = fi.real_frame(&m.dev, &q, &other, Some(inp_cut), start + ms(33 * 32));
    finish(&q);
    let inp_after = real_inputs(&m, &q, SIZE, |_, _| [0.0, 0.0], [0.25, 0.25], false);
    assert_eq!(
        fi.real_frame(&m.dev, &q, &other, Some(inp_after), start + ms(33 * 33)),
        None,
        "real GPU hard cut must still drop history and suppress midpoint"
    );
    finish(&q);
    assert_eq!(fi.counters().cuts, 1);
}

#[test]
fn sanitize_motion_texel_zeroes_sentinels_nonfinite_and_out_of_frame_displacements() {
    let size = [1280, 720];
    // Genuine in-frame motion vectors pass through unchanged.
    assert_eq!(sanitize_motion_texel([-24.5, 18.25], size), [-24.5, 18.25]);
    assert_eq!(sanitize_motion_texel([0.0, 0.0], size), [0.0, 0.0]);
    assert_eq!(sanitize_motion_texel([1279.0, -719.0], size), [1279.0, -719.0]);
    // Title's cleared motion sentinel (-10000.0) and out-of-frame jumps are zeroed.
    assert_eq!(sanitize_motion_texel([-10000.0, -10000.0], size), [0.0, 0.0]);
    assert_eq!(sanitize_motion_texel([1280.0, 0.0], size), [0.0, 0.0]);
    assert_eq!(sanitize_motion_texel([0.0, -720.0], size), [0.0, 0.0]);
    // Non-finite IEEE-754 values are zeroed.
    assert_eq!(sanitize_motion_texel([f32::NAN, 1.0], size), [0.0, 0.0]);
    assert_eq!(sanitize_motion_texel([1.0, f32::INFINITY], size), [0.0, 0.0]);
    assert_eq!(sanitize_motion_texel([f32::NEG_INFINITY, 0.0], size), [0.0, 0.0]);
}

/// Real Metal GPU regression test: the title clears unwritten motion texels to `-10000.0`.
/// Without `sanitize_motion`, `MTLFXFrameInterpolator` clamps warps to `(0, 0)` and smears dark
/// top-left border pixels across the bottom-left and bottom-right corners (dark corner vignette).
/// With `sanitize_motion`, sentinel/NaN/out-of-frame corner vectors produce zero dark border pixels.
#[test]
fn sentinel_and_nonfinite_corner_motion_vectors_produce_zero_dark_corner_borders() {
    let Some((m, q)) = gpu() else { return };
    let (in_sz, out_sz) = ([80, 45], [160, 90]);
    let [iw, ih] = in_sz;
    let [ow, oh] = out_sz;

    let encode_half = |v: f32| -> u16 {
        if v.is_nan() {
            return 0x7e00;
        }
        if v.is_infinite() {
            return if v.is_sign_negative() { 0xfc00 } else { 0x7c00 };
        }
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        if exp <= 0 {
            return 0;
        }
        if exp >= 31 {
            return if v.is_sign_negative() { 0xfbff } else { 0x7bff };
        }
        (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
    };

    for &(label, corner_mv) in &[
        ("sentinel -10000", [-10000.0f32, -10000.0]),
        ("out-of-frame -120", [-120.0, -90.0]),
        ("NaN", [f32::NAN, f32::NAN]),
        ("-Inf", [f32::NEG_INFINITY, f32::NEG_INFINITY]),
    ] {
        let mut fi = FrameInterp::new(Mode::Check);
        let start = Instant::now();
        for n in 0..5 {
            // Dark 2-pixel top-left border (grey = 10); bright scene (grey = 200) everywhere else.
            let frame = picture(&m, &q, out_sz, |x, y| if x < 2 || y < 2 { 10 } else { 200 });
            let mut d_bytes = Vec::with_capacity(iw * ih * 4);
            let mut mv_bytes = Vec::with_capacity(iw * ih * 4);
            for y in 0..ih {
                for x in 0..iw {
                    let is_bottom_corner = y >= 35 && (x < 15 || x >= 65);
                    let mv = if is_bottom_corner { corner_mv } else { [0.0, 0.0] };
                    d_bytes.extend_from_slice(&0.5f32.to_le_bytes());
                    mv_bytes.extend_from_slice(&encode_half(mv[0]).to_le_bytes());
                    mv_bytes.extend_from_slice(&encode_half(mv[1]).to_le_bytes());
                }
            }
            let depth = make_private_tex(&m, &q, MTLPixelFormat::R32Float, in_sz, &d_bytes);
            let motion = make_private_tex(&m, &q, MTLPixelFormat::RG16Float, in_sz, &mv_bytes);
            let inp = InterpFrameInputs::from_textures(
                depth,
                motion,
                CaptureMeta {
                    depth_reversed: true,
                    motion_scale: [1.0, 1.0],
                    jitter: [0.0, 0.0],
                    reset: false,
                },
            );
            fi.real_frame(&m.dev, &q, &frame, Some(inp), start + ms(33 * n as u64));
            finish(&q);
        }
        let px = read(&m, &q, fi.output().unwrap());
        let mut bl_dark = 0usize;
        let mut br_dark = 0usize;
        for y in 70..oh {
            for x in 2..30 {
                if px[y * ow + x] < 150 {
                    bl_dark += 1;
                }
            }
            for x in 130..ow {
                if px[y * ow + x] < 150 {
                    br_dark += 1;
                }
            }
        }
        assert_eq!(
            (bl_dark, br_dark),
            (0, 0),
            "{label}: bottom corners must have zero dark border pixels (got BL={bl_dark}, BR={br_dark})"
        );
    }
}

/// Real Metal GPU test: verifies Y-axis motion sign (`motion_scale = [1.0, 1.0]`, Y-down render
/// pixels) lands a vertically moving square at the exact midpoint and fast diagonal panning leaves
/// zero dark pixels at bottom corners across RGBA8Unorm, BGRA8Unorm_sRGB, and RGB10A2Unorm.
#[test]
fn fast_diagonal_panning_and_y_axis_motion_preserve_corners_and_exact_midpoint() {
    let Some((m, q)) = gpu() else { return };

    // 1. Vertical motion sign: square moving DOWN (+12 px/frame) uses mv = [0, -12].
    let sq_y = |n: usize| 8 + 12 * n;
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    for n in 0..5 {
        let y0 = sq_y(n);
        let frame = picture(&m, &q, SIZE, |px, py| {
            if (60..76).contains(&px) && (y0..y0 + 16).contains(&py) {
                255
            } else {
                0
            }
        });
        let inputs = real_inputs(
            &m,
            &q,
            SIZE,
            |px, py| {
                if (60..76).contains(&px) && (y0..y0 + 16).contains(&py) {
                    [0.0, -12.0]
                } else {
                    [0.0, 0.0]
                }
            },
            [0.0, 0.0],
            false,
        );
        fi.real_frame(&m.dev, &q, &frame, Some(inputs), start + ms(33 * n as u64));
        finish(&q);
    }
    let px = read(&m, &q, fi.output().unwrap());
    let (mut sum, mut cnt) = (0.0f32, 0.0f32);
    for (i, &v) in px.iter().enumerate() {
        if v > 127 {
            sum += (i / SIZE[0]) as f32 + 0.5;
            cnt += 1.0;
        }
    }
    let cy = sum / cnt;
    // Frame 4 square sits at y=56..72 (center 64), frame 3 at y=44..60 (center 52) -> midpoint 58.
    assert!(
        (cy - 58.0).abs() <= 0.5,
        "Y-axis motion [-12] must land at midpoint 58.0, got {cy}"
    );

    // 2. Fast diagonal panning at upscaled render res (80x45 -> 160x90) across title formats.
    let (in_sz, out_sz) = ([80, 45], SIZE);
    let [w, h] = out_sz;
    for fmt in [
        MTLPixelFormat::RGBA8Unorm,
        MTLPixelFormat::BGRA8Unorm_sRGB,
        MTLPixelFormat::RGB10A2Unorm,
    ] {
        let mut fi = FrameInterp::new(Mode::Check);
        let start = Instant::now();
        for n in 0..5 {
            let mut bytes = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                for x in 0..w {
                    let sx = (x as i32 - n as i32 * 24).rem_euclid(32);
                    let sy = (y as i32 - n as i32 * 18).rem_euclid(32);
                    let v = if (sx < 16) ^ (sy < 16) { 210u8 } else { 180u8 };
                    if fmt == MTLPixelFormat::RGB10A2Unorm {
                        let c10 = (v as u32) << 2;
                        let word = c10 | (c10 << 10) | (c10 << 20);
                        bytes.extend_from_slice(&word.to_le_bytes());
                    } else {
                        bytes.extend_from_slice(&[v, v, v, 0]);
                    }
                }
            }
            let frame = make_private_tex(&m, &q, fmt, out_sz, &bytes);
            let inp = real_inputs(&m, &q, in_sz, |_, _| [-12.0, -9.0], [0.25, -0.25], false);
            fi.real_frame(&m.dev, &q, &frame, Some(inp), start + ms(33 * n as u64));
            finish(&q);
        }
        let out = fi.output().unwrap();
        let dst = m
            .dev
            .newBufferWithLength_options(w * h * 4, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cb = q.commandBuffer().unwrap();
        let blit = cb.blitCommandEncoder().unwrap();
        // SAFETY: `dst` holds `w * h * 4` bytes matching `out`.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                out,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: w, height: h, depth: 1 },
                &dst,
                0,
                w * 4,
                w * h * 4,
            );
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        // SAFETY: completed GPU readback buffer.
        let raw = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), w * h * 4) };
        let rgb = rgb8(fmt, raw).unwrap();
        let min_r = rgb.chunks(3).map(|p| p[0]).min().unwrap();
        assert!(
            min_r >= 165,
            "{fmt:?}: fast diagonal panning must produce zero dark border/corner pixels (min_r={min_r})"
        );
    }
}
