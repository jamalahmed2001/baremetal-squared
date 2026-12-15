//! The difference metric on synthetic pictures: the same picture, a small pan, another scene;
//! and the hold, which puts the real picture over the output only at a cut.

use super::*;
use crate::metal::Metal;
use crate::metalfx_interpolate::tests::{Tex, gpu, picture, read};
use crate::present_pair::CUT;

type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// 1080p shrunk by six: a pan of 8 pixels here is one of 48 at 1080p. The blobs are a worst case
/// for pans: full-contrast light and dark the size of a few grid cells.
const SIZE: [usize; 2] = [320, 180];

/// Smooth light and dark blobs, moved `dx` pixels right.
fn blobs(m: &Metal, q: &Queue, dx: f32) -> Tex {
    picture(m, q, SIZE, |x, y| {
        let x = x as f32 - dx;
        (128.0 + 100.0 * (x / 25.0).sin() * (y as f32 / 20.0).cos()) as u8
    })
}

/// Another scene: large blocks of dark and light.
fn blocks(m: &Metal, q: &Queue) -> Tex {
    picture(m, q, SIZE, |x, y| if (x / 40 + y / 30) % 2 == 0 { 40 } else { 220 })
}

/// The difference of `cur` from `prev`, with the hold of `cur` over `output` encoded after it.
fn difference(m: &Metal, q: &Queue, det: &mut CutDetector, prev: &Tex, cur: &Tex, output: &Tex) -> f32 {
    let _ = m;
    let cb = q.commandBuffer().unwrap();
    det.luma(&cb, prev, 1).unwrap();
    det.luma(&cb, cur, 0).unwrap();
    det.compare(&cb, 0).unwrap();
    det.hold(&cb, cur, output).unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    det.diff(0)
}

#[test]
fn the_same_picture_differs_by_nothing() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let a = blobs(&m, &q, 0.0);
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let d = difference(&m, &q, &mut det, &a, &a, &out);
    assert!(d < 0.002, "{d}");
    assert!(read(&m, &q, &out).iter().all(|&p| p == 7), "no cut: the output is left alone");
}

/// The intro measured 0.12 to 0.14 between frames that showed double images; a pan that fast
/// gives no usable midpoint at a low real frame rate, so it counts as a cut.
#[test]
fn a_fast_pan_counts_as_a_cut() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    let b = blobs(&m, &q, 24.0);
    let d = difference(&m, &q, &mut det, &a, &b, &out);
    eprintln!("pan 24 px: difference {d:.4}");
    assert!(d > CUT, "pan 24: {d}");
}

#[test]
fn a_small_pan_stays_below_the_threshold() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    for dx in [4.0, 8.0, 16.0] {
        let b = blobs(&m, &q, dx);
        let d = difference(&m, &q, &mut det, &a, &b, &out);
        eprintln!("pan {dx} px: difference {d:.4}");
        assert!(d > 0.0 && d < CUT, "pan {dx}: {d}");
    }
    assert!(read(&m, &q, &out).iter().all(|&p| p == 7), "no cut: the output is left alone");
}

#[test]
fn another_scene_is_a_cut_and_the_real_picture_is_held() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    let b = blocks(&m, &q);
    let d = difference(&m, &q, &mut det, &a, &b, &out);
    eprintln!("cut: difference {d:.4}");
    assert!(d > 2.0 * CUT, "{d}");
    assert_eq!(read(&m, &q, &out), read(&m, &q, &b), "the output is the real picture");
    // Back to the same scene: the hold of the frame before does not stick.
    let out2 = picture(&m, &q, SIZE, |_, _| 7);
    let d = difference(&m, &q, &mut det, &b, &b, &out2);
    assert!(d < 0.002, "{d}");
    assert!(read(&m, &q, &out2).iter().all(|&p| p == 7));
}

/// The two slots: each frame writes its own luminance and difference, so the one read a frame
/// later is still there.
#[test]
fn each_slot_keeps_its_own_difference() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let (a, b) = (blobs(&m, &q, 0.0), blocks(&m, &q));
    let cb = q.commandBuffer().unwrap();
    det.luma(&cb, &a, 0).unwrap();
    det.luma(&cb, &b, 1).unwrap();
    det.compare(&cb, 1).unwrap();
    det.hold(&cb, &b, &out).unwrap();
    det.luma(&cb, &b, 0).unwrap();
    det.compare(&cb, 0).unwrap();
    det.hold(&cb, &b, &out).unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(det.diff(1) > CUT && det.diff(0) < 0.002, "{} {}", det.diff(1), det.diff(0));
}
