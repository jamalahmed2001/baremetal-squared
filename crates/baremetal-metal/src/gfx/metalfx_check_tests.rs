//! `BAREMETAL_UPSCALER=9-check` (#745) on synthetic inputs: no title data.

use super::*;
use crate::backend::ComputeBackend;

/// R9G9B9E5 bits of a grey `v` in [0, 1): exponent 15, so a mantissa of `v * 512`.
fn grey9e5(v: f32) -> u32 {
    let m = (v * 512.0).round().min(511.0) as u32;
    m | (m << 9) | (m << 18) | (15 << 27)
}

#[test]
fn texels_decode() {
    assert_eq!(rgb9e5(grey9e5(0.5)), [0.5; 3]);
    let mixed = 1 | (256 << 9) | (511 << 18) | (16 << 27);
    assert_eq!(rgb9e5(mixed), [1.0 / 256.0, 1.0, 511.0 / 256.0]);
    assert_eq!(half(0x3c00), 1.0);
    assert_eq!(half(0xc000), -2.0);
    assert_eq!(half(0x0001), 2f32.powi(-24));
    assert_eq!(half(0xf0e2), -10000.0);
    assert!(half(0x7e00).is_nan());
}

#[test]
fn the_difference_is_tone_mapped_and_leaves_nans_and_infinities_out() {
    let fsr = [grey9e5(0.5), grey9e5(0.5), grey9e5(0.25), grey9e5(0.25)];
    // 0.5, 1.0 (tone-mapped 1/3 against 1/2), a NaN and an infinity.
    let metalfx = [
        0x3800, 0x3800, 0x3800, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0, 0x7e00, 0, 0, 0, 0x7c00, 0, 0, 0,
    ];
    let (mean, nans) = difference(&fsr, &metalfx);
    assert_eq!(nans, 2);
    assert!(
        (mean - (0.0 + (0.5 - 1.0 / 3.0)) / 2.0).abs() < 1e-6,
        "{mean}"
    );
    // Same comparison when the reference output is RGBA16Float (`6-mfx-check`).
    let reference = [
        0x3800, 0x3800, 0x3800, 0x3c00, 0x3800, 0x3800, 0x3800, 0x3c00, 0x3400, 0x3400, 0x3400,
        0x3c00, 0x3400, 0x3400, 0x3400, 0x3c00,
    ];
    let (mean16, nans16) = difference_rgba16f(&reference, &metalfx);
    assert_eq!(nans16, 2);
    assert!((mean16 - mean).abs() < 1e-6, "{mean16} vs {mean}");
}

#[test]
fn motion_stats_count_the_marker_apart() {
    // (-10000, -10000) marks a pixel nothing wrote; then (1, -2), (0, 0.5) and (40, 0).
    let rg = [0xf0e2, 0xf0e2, 0x3c00, 0xc000, 0, 0x3800, 0x5100, 0];
    let (marked, mean, max, far, near) = motion_stats(&rg);
    assert_eq!((marked, far, near), (0.25, 0.25, 0.5));
    assert!((mean[0] - 41.0 / 3.0).abs() < 1e-5 && (mean[1] - 2.5 / 3.0).abs() < 1e-5);
    assert_eq!(max, 40.0);
}

#[test]
fn the_phases_try_the_jitter_then_the_motion_then_the_jitter_again() {
    let render = [1280.0, 720.0];
    let first = candidates([None, None], render);
    assert_eq!(first.len(), 4);
    assert!(first.iter().all(|c| c.1 == [0.0; 2]));
    let then = candidates([Some([-1.0, 1.0]), None], render);
    assert_eq!(then.len(), POOL);
    assert!(then.iter().all(|c| c.0 == [-1.0, 1.0]));
    for scale in [
        [0.0; 2], [0.5; 2], [1.0; 2], [1.5; 2], [2.0; 2], [-1.0; 2], render,
    ] {
        assert!(then.iter().any(|c| c.1 == scale), "{scale:?}");
    }
    let last = candidates([Some([-1.0, 1.0]), Some([1.5; 2])], render);
    assert_eq!(last.len(), 4);
    assert!(last.iter().all(|c| c.1 == [1.5; 2]));
    assert_eq!(last.iter().filter(|c| c.0 == [1.0, -1.0]).count(), 1);
}

/// The compare copies the centre half: an 8x4 texture's columns 2 to 5 of rows 1 and 2.
#[test]
fn the_crop_is_the_centre() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let texels: Vec<u8> = (0..4u32)
        .flat_map(|y| (0..8u32).map(move |x| 100 * y + x))
        .flat_map(u32::to_le_bytes)
        .collect();
    let t = texture(&m, Format::R32Uint, [8, 4], &texels);
    let cb = queue.0.commandBuffer().expect("command buffer");
    let blit = Encoding::new(cb.blitCommandEncoder().expect("blit"));
    let copy = crop(&m, &blit, &t.tex).expect("crop");
    blit.end();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        words::<u32>(&copy),
        [102, 103, 104, 105, 202, 203, 204, 205]
    );
}

const IN: [usize; 2] = [64, 36];
const OUT: [usize; 2] = [96, 54];

/// Detail between the render pixels at `(u, v)` in [0, 1]: two sine waves of 0.4 cycles a pixel.
fn detail(u: f32, v: f32) -> f32 {
    use std::f32::consts::TAU;
    0.5 + 0.2 * (TAU * u * IN[0] as f32 * 0.4).sin() + 0.2 * (TAU * v * IN[1] as f32 * 0.4).sin()
}

fn texture(m: &Metal, format: Format, [w, h]: [usize; 2], bytes: &[u8]) -> Rc<Texture> {
    let t = m
        .create_texture(&TextureDesc::d2(format, w, h))
        .expect("texture");
    m.upload_texture(&t, 0, 0, bytes, bytes.len() / h, bytes.len());
    Rc::new(t)
}

/// The colour a renderer jittered by `j` (render pixels) makes of [`detail`], RGBA16Float.
fn rendered(m: &Metal, j: [f32; 2]) -> Rc<Texture> {
    let h = |v: f32| {
        let b = v.to_bits();
        (((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff)) as u16
    };
    let bytes: Vec<u8> = (0..IN[1])
        .flat_map(|y| (0..IN[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let at = [
                (x as f32 + 0.5 + j[0]) / IN[0] as f32,
                (y as f32 + 0.5 + j[1]) / IN[1] as f32,
            ];
            let g = h(detail(at[0], at[1]));
            [g, g, g, h(1.0)].into_iter().flat_map(u16::to_le_bytes)
        })
        .collect();
    texture(m, Format::Rgba16Float, IN, &bytes)
}

/// FidelityFX's output as the true picture: [`detail`] at the output pixels' centres.
fn truth(m: &Metal) -> Rc<Texture> {
    let truth: Vec<u8> = (0..OUT[1])
        .flat_map(|y| (0..OUT[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let at = [
                (x as f32 + 0.5) / OUT[0] as f32,
                (y as f32 + 0.5) / OUT[1] as f32,
            ];
            grey9e5(detail(at[0], at[1])).to_le_bytes()
        })
        .collect();
    texture(m, Format::R32Uint, OUT, &truth)
}

/// Frame `n`'s pass: a render of [`detail`] sampled at the pixel centre plus the R2 jitter,
/// no motion, reversed depth at the far plane, a reset at frame 0.
fn pass(m: &Metal, n: u64, output: &Rc<Texture>) -> UpscalePass<Rc<Texture>> {
    let j = [
        (n as f32 * 0.754_877_7).fract() - 0.5,
        (n as f32 * 0.569_840_3).fract() - 0.5,
    ];
    UpscalePass {
        color: rendered(m, j),
        depth: texture(m, Format::R32Float, IN, &vec![0; IN[0] * IN[1] * 4]),
        motion: texture(m, Format::Rg16Float, IN, &vec![0; IN[0] * IN[1] * 4]),
        output: output.clone(),
        output2: None,
        jitter: j,
        reset: n == 0,
        replace: false,
        left_out: false,
    }
}

/// The check, given FidelityFX's output as the true picture and renders sampled at the pixel
/// centre plus the title's jitter, settles on the mapping MetalFX needs: the jitter negated on
/// both axes (as `metalfx_temporal`'s tests measured). Then the motion candidates take over the
/// same scalers, their history dropped, and each is compared from then on.
#[test]
fn the_check_fits_the_jitter_metalfx_needs() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let output = truth(&m);
    let mut check = Check::default();
    for n in 0..(u64::from(PHASES[0]) + 3) * EVERY {
        let cb = queue.0.commandBuffer().expect("command buffer");
        check
            .encode(&m, &cb, &pass(&m, n, &output), None)
            .expect("the check runs");
        cb.commit();
        cb.waitUntilCompleted();
        // The jitter is fitted at the compare read at frame 513: the next frame starts the
        // motion phase with every history dropped (and frame 1 with the title's reset).
        if [1, u64::from(PHASES[0]) * EVERY + 2].contains(&check.frame) {
            assert_eq!(check.resets, 1, "frame {}", check.frame);
        }
    }
    assert_eq!(check.fitted, [Some([-1.0, -1.0]), None]);
    assert_eq!(check.mappings.len(), POOL, "the motion candidates follow");
    assert!(check.mappings.iter().all(|c| c.0.0 == [-1.0, -1.0]));
    // Read at frames 577 and 641: each candidate's count started again at the phase change.
    assert!(
        check.mappings.iter().all(|c| c.1.1 == 2),
        "{:?}",
        check.mappings
    );
    assert_eq!(check.pool.len(), POOL, "with the scalers made at the start");
}

/// With the host's encoder ordering (`Order`), in its one-fence mode and in its two-wave mode
/// (`BAREMETAL_FENCE_ON_BARRIER=1`), the check's work is ordered after the encoders before it and
/// orders the ones after it: the fence is marked updated, or its fence is the wave the next
/// encoders wait for.
#[test]
fn the_check_takes_part_in_the_encoder_order() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let output = truth(&m);
    let mut check = Check::default();
    for (n, waves) in [(0, false), (1, true), (2, false)] {
        let order = Order::new(&m.dev, waves);
        let cb = queue.0.commandBuffer().expect("command buffer");
        check
            .encode(&m, &cb, &pass(&m, n, &output), Some(&order))
            .expect("the check runs");
        match &order.single {
            Some((_, started)) => assert!(started.get(), "frame {n}: the fence is updated"),
            // The check's fence ends its wave: every encoder after it waits for it, even one
            // the title put no barrier before.
            None => {
                let waves = (
                    order.prev_wave.borrow().len(),
                    order.curr_wave.borrow().len(),
                );
                assert_eq!(waves, (1, 0), "frame {n}: the wave");
            }
        }
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
    }
}

/// New sizes do not make scalers while the old ones' work has not run (the abort, #745): that
/// frame goes unchecked, and the scalers are made at the next one after.
#[test]
fn scalers_are_not_remade_while_their_work_is_in_flight() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let queue = m.create_queue().expect("queue");
    let (output, larger) = (
        truth(&m),
        texture(&m, Format::R32Uint, [128, 72], &[0; 128 * 72 * 4]),
    );
    let mut check = Check::default();
    // The first frame's command buffer is committed but cannot run until the event is signalled.
    let gate = m.dev.newSharedEvent().expect("shared event");
    let first = queue.0.commandBuffer().expect("command buffer");
    first.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
    check
        .encode(&m, &first, &pass(&m, 0, &output), None)
        .expect("the check runs");
    first.commit();
    let second = queue.0.commandBuffer().expect("command buffer");
    check
        .encode(&m, &second, &pass(&m, 1, &larger), None)
        .expect("skipped, not refused");
    assert_eq!(
        check.desc.map(|d| d.output),
        Some(OUT),
        "kept while the first, committed, has not run"
    );
    gate.setSignaledValue(1);
    first.waitUntilCompleted();
    check
        .encode(&m, &second, &pass(&m, 2, &larger), None)
        .expect("the check runs");
    assert_eq!(
        check.desc.map(|d| d.output),
        Some([128, 72]),
        "made once it has run"
    );
    second.commit();
    second.waitUntilCompleted();
}
