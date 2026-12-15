//! A submission leaves nothing in its caller's autorelease pool. The title's threads have none
//! (only the pipeline-compile threads and the window loop do), so whatever Metal autoreleases
//! there (command buffers, encoders) would live until the thread exits.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use baremetal_metal::backend::ComputeBackend;
use baremetal_metal::metal::Metal;
use baremetal_metal::resources::*;

unsafe extern "C" {
    fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
    fn objc_autoreleasePoolPop(token: *mut std::ffi::c_void);
}

/// How far the top of the current autorelease pool moved while `f` ran, in bytes. Relies on the
/// runtime's pool layout: a push returns the address of the boundary it writes on the pool's
/// page, so two pushes around `f` are one slot apart when `f` autoreleased nothing (and further
/// apart, or on another page, when it did). Compared with an empty bracket's distance, not a
/// constant.
fn pool_growth(f: impl FnOnce()) -> isize {
    // SAFETY: pushes and pops are paired, innermost first.
    unsafe {
        let before = objc_autoreleasePoolPush();
        f();
        let after = objc_autoreleasePoolPush();
        objc_autoreleasePoolPop(after);
        objc_autoreleasePoolPop(before);
        (after as isize) - (before as isize)
    }
}

#[test]
fn a_submission_drains_what_metal_autoreleases() {
    let Some(m) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let q = m.create_queue().unwrap();
    let f = m.create_fence(0).unwrap();
    let a = Arena::new(&m, 1);
    objc2::rc::autoreleasepool(|_| {
        let empty = pool_growth(|| {});
        for n in 1..=3u64 {
            let passes = [Pass::Blit(vec![BlitOp::Fill { dst: (&a.buf, a.at(0) as *const u8), len: 64, value: n as u8 }])];
            let grown = pool_growth(|| {
                m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&f, n)] })
                    .unwrap();
            });
            assert!(m.wait(&f, n, 5000));
            assert_eq!(
                grown,
                empty,
                "submission {n} left {} objects in the caller's autorelease pool",
                (grown - empty) / std::mem::size_of::<usize>() as isize
            );
        }
        assert_eq!(a.read::<u8>(0, 64), vec![3u8; 64]);
    });
}
