//! `BAREMETAL_UPSCALER=9` (#745) on synthetic inputs at the title's sizes: no title data.

use super::*;
use crate::backend::ComputeBackend;

#[test]
fn parse_metalfx_sanitize_enabled() {
    // Default (None / non-zero) is ON; only an explicit "0" disables.
    assert!(sanitize_enabled_from_env(None));
    assert!(sanitize_enabled_from_env(Some("1")));
    assert!(sanitize_enabled_from_env(Some("")));
    assert!(sanitize_enabled_from_env(Some("true")));
    assert!(!sanitize_enabled_from_env(Some("0")));
    assert!(!sanitize_enabled_from_env(Some(" 0 ")));
}

#[test]
fn sanitize_rgb9e5_channel_clamps_correctly() {
    assert_eq!(65408.0f32.to_bits(), 0x477f_8000, "MSL bit constant matches 65408.0f");
    assert_eq!(sanitize_rgb9e5_channel(f32::NAN), 0.0, "NaN → 0");
    assert_eq!(sanitize_rgb9e5_channel(-f32::NAN), 0.0, "-NaN → 0");
    assert_eq!(sanitize_rgb9e5_channel(f32::NEG_INFINITY), 0.0, "-Inf → 0");
    assert_eq!(sanitize_rgb9e5_channel(-1.0), 0.0, "negative → 0");
    assert_eq!(sanitize_rgb9e5_channel(f32::INFINITY), 65408.0, "+Inf → max");
    assert_eq!(sanitize_rgb9e5_channel(100_000.0), 65408.0, "over max → max");
    assert_eq!(sanitize_rgb9e5_channel(0.5), 0.5, "in-range passthrough");
    assert_eq!(sanitize_rgb9e5_channel(0.0), 0.0, "zero passthrough");
    assert_eq!(sanitize_rgb9e5_channel(65408.0), 65408.0, "exact max passthrough");
    assert_eq!(sanitize_rgb9e5_channel(65409.0), 65408.0, "just over max → max");
}

#[test]
fn sanitize_threadgroup_grid_covers_all_pixels() {
    let (groups, gs) = sanitize_threadgroup_grid(960, 540);
    assert_eq!(groups, [60, 34, 1]);
    assert_eq!(gs, [16, 16, 1]);
    let (groups, _) = sanitize_threadgroup_grid(1280, 720);
    assert_eq!(groups, [80, 45, 1]);
    // Odd sizes: ceil(961/16)=61, ceil(541/16)=34
    let (groups, _) = sanitize_threadgroup_grid(961, 541);
    assert_eq!(groups, [61, 34, 1]);
    // Positive control: total covered >= texture size for all tested sizes.
    for (w, h) in [(960usize, 540usize), (1280, 720), (961, 541), (1, 1), (15, 15), (17, 17)] {
        let (groups, gs) = sanitize_threadgroup_grid(w, h);
        assert!(groups[0] * gs[0] >= w, "{w}x{h}");
        assert!(groups[1] * gs[1] >= h, "{w}x{h}");
    }
}

#[test]
fn first_frame_after_create_or_resize_forces_reset() {
    assert!(should_reset_history(false, true), "fresh scaler");
    assert!(should_reset_history(true, false), "pass reset");
    assert!(should_reset_history(true, true));
    assert!(!should_reset_history(false, false), "steady frame keeps history");
}

#[test]
fn probe_crops_off_unless_env_is_one() {
    assert!(!probe_crops_from_env(None));
    assert!(!probe_crops_from_env(Some("")));
    assert!(!probe_crops_from_env(Some("0")));
    assert!(!probe_crops_from_env(Some("true")));
    assert!(!probe_crops_from_env(Some("yes")));
    assert!(probe_crops_from_env(Some("1")));
    assert!(probe_crops_from_env(Some(" 1 ")));
}

#[test]
fn out2_accepts_copy_requires_matching_size_and_format() {
    let fmt = MTLPixelFormat::RGBA16Float;
    assert!(out2_accepts_copy(1920, 1080, fmt, 1920, 1080, fmt));
    assert!(!out2_accepts_copy(1280, 720, fmt, 1920, 1080, fmt));
    assert!(!out2_accepts_copy(
        1920,
        1080,
        MTLPixelFormat::RGB9E5Float,
        1920,
        1080,
        fmt
    ));
    assert!(out2_accepts_copy(
        1920,
        1080,
        MTLPixelFormat::R32Uint,
        1920,
        1080,
        MTLPixelFormat::RGB9E5Float
    ));
}

#[test]
fn title_motion_scale_and_reversed_depth_match_probe() {
    assert_eq!(TITLE_MOTION_SCALE, [1.0, 1.0]);
    assert!(TITLE_DEPTH_REVERSED);
}

#[test]
fn exposure_f16_unit_and_rejects_garbage() {
    assert_eq!(exposure_f16_bits(1.0), 0x3c00);
    assert_eq!(exposure_f16_bits(0.0), 0x3c00, "non-positive → unit");
    assert_eq!(exposure_f16_bits(-2.0), 0x3c00);
    assert_eq!(exposure_f16_bits(f32::NAN), 0x3c00);
    assert_eq!(exposure_f16_bits(f32::INFINITY), 0x3c00);
    // Positive control: 0.5 is a finite half (exact in binary16).
    assert_eq!(exposure_f16_bits(0.5), 0x3800);
}

#[test]
fn sanitize_exposure_rejects_garbage() {
    assert_eq!(sanitize_exposure(0.5), 0.5);
    assert_eq!(sanitize_exposure(2.0), 2.0);
    assert_eq!(sanitize_exposure(0.0), 1.0);
    assert_eq!(sanitize_exposure(-2.0), 1.0);
    assert_eq!(sanitize_exposure(f32::NAN), 1.0);
    assert_eq!(sanitize_exposure(f32::INFINITY), 1.0);
}

#[test]
fn gate_required_outputs_rejects_incompatible_secondary() {
    let want = (1920, 1080, MTLPixelFormat::RGB9E5Float);
    assert_eq!(
        gate_required_outputs(None, want.0, want.1, want.2),
        RequiredOutputGate::Ready,
        "no secondary → ready"
    );
    assert_eq!(
        gate_required_outputs(
            Some((1920, 1080, MTLPixelFormat::R32Uint)),
            want.0,
            want.1,
            want.2
        ),
        RequiredOutputGate::Ready
    );
    assert_eq!(
        gate_required_outputs(
            Some((1280, 720, MTLPixelFormat::R32Uint)),
            want.0,
            want.1,
            want.2
        ),
        RequiredOutputGate::Out2Incompatible
    );
    assert_eq!(
        gate_required_outputs(
            Some((1920, 1080, MTLPixelFormat::RGBA16Float)),
            want.0,
            want.1,
            want.2
        ),
        RequiredOutputGate::Out2Incompatible
    );
}

#[test]
fn camera_cut_reset_and_fresh_scaler_both_force_history_reset() {
    assert!(should_reset_history(true, false), "camera cut on pass");
    assert!(should_reset_history(false, true), "descriptor / scaler change");
    assert!(!should_reset_history(false, false));
}

const IN: [usize; 2] = [1280, 720];
const OUT: [usize; 2] = [1920, 1080];

/// R9G9B9E5 bits of a grey `v` in [0, 1): exponent 15, so a mantissa of `v * 512`.
fn grey9e5(v: f32) -> u32 {
    let m = (v * 512.0).round().min(511.0) as u32;
    m | (m << 9) | (m << 18) | (15 << 27)
}

/// The red channel of each R9G9B9E5 texel.
fn red(w: u32) -> f32 {
    (w & 0x1ff) as f32 * 2f32.powi((w >> 27) as i32 - 24)
}

fn texture(m: &Metal, format: Format, [w, h]: [usize; 2], bytes: &[u8]) -> Rc<Texture> {
    let t = m
        .create_texture(&TextureDesc::d2(format, w, h))
        .expect("texture");
    m.upload_texture(&t, 0, 0, bytes, bytes.len() / h, bytes.len());
    Rc::new(t)
}

/// A frame like the title's at FidelityFX: grey colour 0.5 (RGBA16Float), depth at the far plane,
/// no motion, and FidelityFX's output (R32Uint, as the host binds it) grey 0.125.
fn pass(m: &Metal, depth: [usize; 2]) -> UpscalePass<Rc<Texture>> {
    pass_with(m, depth, 0)
}

/// [`pass`] with `infinite` colour texels set to +Inf, spread over the picture, as the title's
/// colour has at times (#745).
fn pass_with(m: &Metal, depth: [usize; 2], infinite: usize) -> UpscalePass<Rc<Texture>> {
    let grey = [0x3800u16, 0x3800, 0x3800, 0x3c00]
        .map(u16::to_le_bytes)
        .concat();
    let mut colour = grey.repeat(IN[0] * IN[1]);
    for k in 0..infinite {
        let at = (k * 7919 * 8) % colour.len();
        colour[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
    }
    UpscalePass {
        color: texture(m, Format::Rgba16Float, IN, &colour),
        depth: texture(
            m,
            Format::R32Float,
            depth,
            &vec![0; depth[0] * depth[1] * 4],
        ),
        motion: texture(m, Format::Rg16Float, IN, &vec![0; IN[0] * IN[1] * 4]),
        output: texture(
            m,
            Format::R32Uint,
            OUT,
            &grey9e5(0.125).to_le_bytes().repeat(OUT[0] * OUT[1]),
        ),
        output2: None,
        jitter: [0.25, -0.25],
        exposure: 1.0,
        // The scaler's first frame resets its history itself.
        reset: false,
        replace: true,
        left_out: false,
        capture_only: false,
    }
}

/// FidelityFX's output as it is after `cb`.
fn reds(m: &Metal, queue: &crate::metal::Queue, t: &Texture) -> Vec<f32> {
    let len = OUT[0] * OUT[1] * 4;
    let shared = MTLResourceOptions::StorageModeShared;
    let buffer = m
        .dev
        .newBufferWithLength_options(len, shared)
        .expect("buffer");
    let cb = queue.0.commandBuffer().expect("command buffer");
    let blit = Encoding::new(cb.blitCommandEncoder().expect("blit"));
    let size = MTLSize {
        width: OUT[0],
        height: OUT[1],
        depth: 1,
    };
    // SAFETY: the buffer holds the whole texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &t.tex, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size, &buffer, 0, OUT[0] * 4, len,
        );
    }
    blit.end();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: a completed shared buffer of `len` bytes.
    let words =
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u32>(), len / 4) };
    words.iter().map(|&w| red(w)).collect()
}

/// MetalFX's upscale is copied over FidelityFX's output, in the host's encoder order, from the
/// first frame: MetalFX's output is untracked, so only its fence orders the copy after it. Each
/// round is a new scaler's first frame, whose output held nothing before.
#[test]
fn metalfx_replaces_fidelityfx_output() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    for round in 0..4 {
        let mut upscale = Upscale::default();
        let pass = pass(&m, IN);
        let order = Order::new(&m.dev, round % 2 == 1);
        let cb = queue.0.commandBuffer().expect("command buffer");
        upscale
            .encode(&m, &cb, &pass, Some(&order))
            .expect("MetalFX runs");
        // The copy ends its wave: every encoder after it waits for it, even one the title put
        // no barrier before (after reading what MetalFX reads, or before reading the output).
        if order.single.is_none() {
            let waves = (
                order.prev_wave.borrow().len(),
                order.curr_wave.borrow().len(),
            );
            assert_eq!(waves, (1, 0), "round {round}");
        }
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
        let out = reds(&m, &queue, &pass.output);
        let off = out.iter().filter(|&&r| (r - 0.5).abs() > 0.01).count();
        assert_eq!(
            off,
            0,
            "round {round}: texels not MetalFX's 0.5, e.g. {:?}",
            &out[..4]
        );
    }
}

/// A frame MetalFX refuses (its depth is not the render size) leaves FidelityFX's output as it
/// was, and the encoders after it are still ordered after the check's.
#[test]
fn a_refused_frame_keeps_fidelityfx_output_and_the_order() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let mut upscale = Upscale::default();
    let pass = pass(&m, [640, 360]);
    let order = Order::new(&m.dev, false);
    let cb = queue.0.commandBuffer().expect("command buffer");
    let error = upscale.encode(&m, &cb, &pass, Some(&order)).unwrap_err();
    assert!(error.contains("depth"), "{error}");
    let started = order.single.as_ref().is_some_and(|(_, s)| s.get());
    assert!(started, "Order is updated after the failed encode");
    cb.commit();
    cb.waitUntilCompleted();
    let out = reds(&m, &queue, &pass.output);
    assert!(
        out.iter().all(|&r| r == 0.125),
        "FidelityFX's output was written"
    );
}

/// The title's jitter goes to MetalFX as it is (the mapping `9-check` fitted, #745): with renders
/// sampled at the pixel centre minus the title's jitter, the detail between the render pixels
/// builds up to the true picture. Sending no jitter, or its negation, does not.
#[test]
fn the_titles_jitter_builds_up_the_detail() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let ([iw, ih], [ow, oh]) = ([64usize, 36usize], [96usize, 54usize]);
    let detail = |u: f32, v: f32| {
        use std::f32::consts::TAU;
        0.5 + 0.2 * (TAU * u * iw as f32 * 0.4).sin() + 0.2 * (TAU * v * ih as f32 * 0.4).sin()
    };
    let half = |v: f32| {
        let b = v.to_bits();
        (((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff)) as u16
    };
    let zeros = |n: usize| vec![0u8; n];
    let mut upscale = Upscale::default();
    let output = texture(&m, Format::R32Uint, [ow, oh], &zeros(ow * oh * 4));
    let (depth, motion) = (
        texture(&m, Format::R32Float, [iw, ih], &zeros(iw * ih * 4)),
        texture(&m, Format::Rg16Float, [iw, ih], &zeros(iw * ih * 4)),
    );
    for n in 0..40 {
        // The title's jitter, and its render sampled at the pixel centre minus it.
        let j = [
            (n as f32 * 0.754_877_7).fract() - 0.5,
            (n as f32 * 0.569_840_3).fract() - 0.5,
        ];
        let colour: Vec<u8> = (0..ih)
            .flat_map(|y| (0..iw).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                let u = (x as f32 + 0.5 - j[0]) / iw as f32;
                let g = half(detail(u, (y as f32 + 0.5 - j[1]) / ih as f32));
                [g, g, g, half(1.0)].into_iter().flat_map(u16::to_le_bytes)
            })
            .collect();
        let pass = UpscalePass {
            color: texture(&m, Format::Rgba16Float, [iw, ih], &colour),
            depth: depth.clone(),
            motion: motion.clone(),
            output: output.clone(),
            output2: None,
            jitter: j,
            exposure: 1.0,
            reset: n == 0,
            replace: true,
            left_out: false,
            capture_only: false,
        };
        let cb = queue.0.commandBuffer().expect("command buffer");
        upscale.encode(&m, &cb, &pass, None).expect("MetalFX runs");
        cb.commit();
        cb.waitUntilCompleted();
    }
    let len = ow * oh * 4;
    let buffer = m
        .dev
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .expect("buffer");
    let cb = queue.0.commandBuffer().expect("command buffer");
    let blit = Encoding::new(cb.blitCommandEncoder().expect("blit"));
    // SAFETY: the buffer holds the whole texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &output.tex, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: ow, height: oh, depth: 1 },
            &buffer, 0, ow * 4, len,
        );
    }
    blit.end();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: a completed shared buffer of `len` bytes.
    let texels =
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u32>(), len / 4) };
    let (mut sum, mut count) = (0.0f32, 0.0f32);
    for y in 4..oh - 4 {
        for x in 4..ow - 4 {
            let want = detail((x as f32 + 0.5) / ow as f32, (y as f32 + 0.5) / oh as f32);
            sum += (red(texels[y * ow + x]) - want).powi(2);
            count += 1.0;
        }
    }
    let error = (sum / count).sqrt();
    assert!(error < 0.07, "detail error {error}");
}

/// The title's colour has +Inf texels at times (#745). MetalFX's auto exposure turned a whole
/// frame black on them; with the exposure texture the output is the picture, Inf texels aside.
#[test]
fn infinite_colour_texels_do_not_black_out_the_picture() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let mut upscale = Upscale::default();
    let pass = pass_with(&m, IN, 93);
    let cb = queue.0.commandBuffer().expect("command buffer");
    upscale.encode(&m, &cb, &pass, None).expect("MetalFX runs");
    cb.commit();
    cb.waitUntilCompleted();
    let out = reds(&m, &queue, &pass.output);
    let grey = out.iter().filter(|&&r| (r - 0.5).abs() <= 0.01).count();
    assert!(
        grey * 100 > out.len() * 99,
        "{grey} of {} texels are the picture",
        out.len()
    );
}

/// Replace-mode encode reuses one `MTLFence` across frames when `Order` is present, and does not
/// queue 64-frame probe crops unless `BAREMETAL_METALFX_PROBE=1`.
#[test]
fn fence_is_reused_and_probe_stays_off_in_replace_mode() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let mut upscale = Upscale::default();
    assert!(upscale.fence.is_none());
    assert!(upscale.probe.is_none());
    for n in 0..3 {
        let order = Order::new(&m.dev, false);
        let cb = queue.0.commandBuffer().expect("command buffer");
        upscale
            .encode(&m, &cb, &pass(&m, IN), Some(&order))
            .expect("MetalFX runs");
        cb.commit();
        cb.waitUntilCompleted();
        assert!(upscale.fence.is_some(), "frame {n}: fence kept");
        assert!(upscale.probe.is_none(), "frame {n}: probe off without env");
    }
    let first = Retained::as_ptr(upscale.fence.as_ref().unwrap()) as usize;
    let order = Order::new(&m.dev, false);
    let cb = queue.0.commandBuffer().expect("command buffer");
    upscale
        .encode(&m, &cb, &pass(&m, IN), Some(&order))
        .expect("MetalFX runs");
    cb.commit();
    cb.waitUntilCompleted();
    let again = Retained::as_ptr(upscale.fence.as_ref().unwrap()) as usize;
    assert_eq!(first, again, "same fence object across frames");
    // Force the 64-frame probe slot without the env: still skipped.
    upscale.frame = 63;
    let order = Order::new(&m.dev, false);
    let cb = queue.0.commandBuffer().expect("command buffer");
    upscale
        .encode(&m, &cb, &pass(&m, IN), Some(&order))
        .expect("MetalFX runs");
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(upscale.frame, 64);
    assert!(
        upscale.probe.is_none(),
        "frame 64 still skips crops when probe env is off"
    );
}

/// `6-mfx` companion UAV (1.20) receives MetalFX's output when size/format match OUT1.
#[test]
fn taau_out2_receives_metalfx_copy_when_formats_match() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let mut upscale = Upscale::default();
    let mut p = pass(&m, IN);
    let out2 = texture(
        &m,
        Format::R32Uint,
        OUT,
        &grey9e5(0.0).to_le_bytes().repeat(OUT[0] * OUT[1]),
    );
    p.output2 = Some(out2.clone());
    let cb = queue.0.commandBuffer().expect("command buffer");
    upscale.encode(&m, &cb, &p, None).expect("MetalFX runs");
    cb.commit();
    cb.waitUntilCompleted();
    let out = reds(&m, &queue, &p.output);
    let out2_reds = reds(&m, &queue, &out2);
    let off = out2_reds
        .iter()
        .zip(&out)
        .filter(|(a, b)| (*a - *b).abs() > 0.01)
        .count();
    assert_eq!(off, 0, "OUT2 matches OUT1 after MetalFX copy");
}

/// The native host leaves FidelityFX's dispatches out only while MetalFX writes the output: a
/// frame MetalFX writes sets that, a frame it refuses clears it, and a refused frame whose
/// FidelityFX dispatches were left out is counted.
#[test]
fn fidelityfx_is_left_out_only_while_metalfx_writes_the_output() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let encode = |pass: &UpscalePass<Rc<Texture>>| {
        let cb = queue.0.commandBuffer().expect("command buffer");
        m.encode_upscale(&cb, pass, None);
        cb.commit();
        cb.waitUntilCompleted();
    };
    stop();
    encode(&pass(&m, IN));
    assert!(running(), "MetalFX wrote the output");
    let before = missed_so_far();
    let refused = UpscalePass {
        left_out: true,
        ..pass(&m, [640, 360])
    };
    encode(&refused);
    assert!(!running(), "a refused frame stops it");
    assert_eq!(
        missed_so_far(),
        before + 1,
        "and is counted when FidelityFX was left out"
    );
    stop();
    assert!(!running());
}

/// Incompatible secondary TAAU UAV must fall back (not report success) and bump the counter.
#[test]
fn incompatible_secondary_output_falls_back_and_counts() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        // CPU gate still holds without a GPU.
        assert_eq!(
            gate_required_outputs(
                Some((64, 64, MTLPixelFormat::RGBA16Float)),
                1920,
                1080,
                MTLPixelFormat::RGB9E5Float
            ),
            RequiredOutputGate::Out2Incompatible
        );
        return;
    };
    let queue = m.create_queue().expect("queue");
    let mut upscale = Upscale::default();
    let mut p = pass(&m, IN);
    p.output2 = Some(texture(
        &m,
        Format::Rgba16Float,
        [64, 64],
        &vec![0u8; 64 * 64 * 8],
    ));
    let before = out2_fallback_so_far();
    let cb = queue.0.commandBuffer().expect("command buffer");
    let wrote = upscale.encode(&m, &cb, &p, None).expect("gate is Ok(false)");
    assert!(!wrote, "must not commit MetalFX replacement");
    assert_eq!(out2_fallback_so_far(), before + 1);
    cb.commit();
    cb.waitUntilCompleted();
    let out = reds(&m, &queue, &p.output);
    assert!(
        out.iter().all(|&r| r == 0.125),
        "primary left untouched on fallback"
    );
}
