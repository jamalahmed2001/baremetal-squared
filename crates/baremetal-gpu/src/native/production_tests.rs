//! The shipped submission paths, which other tests leave off: the "baremetal submit" thread, the
//! probe worker and the probes and uploads off the title lock (`glue::production_paths`). Through
//! the title's own queue, list and fence calls, with a deadline on every wait. Skipped without Metal.

use super::texture_tests::{pool, read_mip, texel, tile};
use crate::native::glue;
use crate::object::{This, slot};
use baremetal_formats::texture::Swizzle;
use std::time::{Duration, Instant};

/// Runs `body` on its own thread and aborts the test binary if it has not returned within 30 seconds:
/// the hung body still holds `production_paths`, which would fail every later test.
fn within(body: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        body();
        let _ = done.send(());
    });
    match finished.recv_timeout(Duration::from_secs(30)) {
        Ok(()) => worker.join().unwrap(),
        // The body panicked: its own message.
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(worker.join().unwrap_err())
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            eprintln!("a production path test hung for 30 s: aborting");
            std::process::abort()
        }
    }
}

fn fence() -> This {
    let mut f = std::ptr::null();
    crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f);
    f
}

fn completed(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
}

/// Polls `f` until it reaches `value`, for 10 seconds at most.
fn reach(f: This, value: u64) {
    let started = Instant::now();
    while completed(f) < value {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "fence at {} of {value}",
            completed(f)
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn execute(q: This, list: This) {
    slot::<extern "system" fn(This, u32, *const This)>(q, 0x50)(q, 1, &list);
}

fn signal(q: This, f: This, value: u64) {
    assert_eq!(
        slot::<extern "system" fn(This, This, u64) -> i32>(q, 0x70)(q, f, value),
        0
    );
}

fn release(object: This) {
    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
}

/// A closed list that clears the render target at `handle` to `color`.
fn clear_list(handle: u64, color: [f32; 4]) -> This {
    let list = crate::list::test_list(false, std::ptr::null());
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        1,
        &handle,
        0,
        std::ptr::null(),
    );
    slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const u8)>(list, 0x1a0)(
        list,
        handle,
        &color,
        0,
        std::ptr::null(),
    );
    assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
    list
}

/// A 16x16 RGBA8 render target in pool `id` and its view's handle.
fn target(id: usize) -> Option<(super::Pool, This, u64)> {
    let pool = pool(id, 4)?;
    let rt =
        crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    Some((pool, rt, handle))
}

fn filled(rt: This, rgba: [u8; 4]) -> bool {
    read_mip(rt as usize, 0, 16, 16)
        .chunks(4)
        .all(|p| p == rgba)
}

/// Submissions queued on the submit thread behind a queue wait run in the order they came, and the
/// fence signalled after them is reached only once they ran. The title's thread is not held: it
/// releases the wait itself, after those calls returned.
#[test]
fn the_submit_thread_keeps_submission_order_behind_a_queue_wait() {
    within(|| {
        let Some((_pool, rt, handle)) = target(9600) else {
            return;
        };
        let paths = glue::production_paths();
        assert!(paths.workers().0, "the submit thread runs");
        let (q, gate, f) = (crate::queue::test_queue(false), fence(), fence());
        glue::queue_wait(q, gate, 1);
        for color in [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ] {
            let list = clear_list(handle, color);
            execute(q, list);
            // Only the submit thread's path hands the recording over (`glue::submit`).
            let taken = crate::list::native(list).lock().unwrap().fast.taken;
            assert!(taken, "the list was not handed to the submit thread");
        }
        signal(q, f, 1);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(completed(f), 0, "the signal overtook the queue wait");
        assert!(glue::fence_signal(gate, 1));
        reach(f, 1);
        assert!(
            filled(rt, [0, 0, 255, 255]),
            "the last clear is not the one left: {:?}",
            &read_mip(rt as usize, 0, 16, 16)[..8]
        );
        drop(paths);
    });
}

/// A list executed again without `Reset` is run again from the recording the submit thread kept.
#[test]
fn the_submit_thread_runs_a_list_executed_again() {
    within(|| {
        let Some((_pool, rt, handle)) = target(9601) else {
            return;
        };
        let paths = glue::production_paths();
        assert!(paths.workers().0, "the submit thread runs");
        let (q, f) = (crate::queue::test_queue(false), fence());
        let red = clear_list(handle, [1.0, 0.0, 0.0, 1.0]);
        execute(q, red);
        signal(q, f, 1);
        execute(q, clear_list(handle, [0.0, 1.0, 0.0, 1.0]));
        execute(q, red);
        signal(q, f, 2);
        reach(f, 2);
        assert!(
            filled(rt, [255, 0, 0, 255]),
            "the kept recording did not run again"
        );
        drop(paths);
    });
}

/// A copy of a blank title texture (probed at every submission), then a CPU write to its memory the
/// title does not report, then copies until the write reaches the copy (64 at most): what the first
/// copy holds.
fn copy_then_rewrite(id: usize) -> Vec<u8> {
    let pool = pool(id, 8).expect("a device");
    let src = crate::resource::test_texture_at(pool.va(0), (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let dst =
        crate::resource::test_texture_at(pool.va(65536), (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
    let (q, f) = (crate::queue::test_queue(false), fence());
    let mut submissions = 0;
    let mut copy = || {
        let list = crate::list::test_list(false, std::ptr::null());
        slot::<extern "system" fn(This, This, This)>(list, 0x88)(list, dst, src);
        assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        execute(q, list);
        submissions += 1;
        signal(q, f, submissions);
        reach(f, submissions);
        read_mip(dst as usize, 0, 16, 16)
    };
    let first = copy();
    tile(
        &pool,
        0,
        &crate::resource::texture_info(src).unwrap().layout,
    );
    let want: Vec<u8> = (0..16)
        .flat_map(|y| (0..16).flat_map(move |x| texel(0, x, y)))
        .collect();
    // The probes find the write within a few submissions (the probe worker's a round later).
    let seen = std::iter::repeat_with(&mut copy)
        .take(64)
        .any(|out| out == want);
    for object in [src, dst, q, f] {
        release(object);
    }
    assert!(seen, "the CPU write never reached the copy");
    first
}

/// With the probe worker and the probes and uploads off the lock, as with the lock held throughout,
/// the first copy is blank and a texture the CPU rewrote is found and reaches a later copy.
#[test]
fn the_unlocked_path_and_probe_worker_see_what_the_locked_path_does() {
    within(|| {
        if glue::with_title(|_| ()).is_none() {
            return;
        }
        let locked = copy_then_rewrite(9602);
        let paths = glue::production_paths();
        assert_eq!(
            paths.workers(),
            (true, true),
            "the submit thread and the probe worker run"
        );
        let unlocked = copy_then_rewrite(9603);
        drop(paths);
        assert!(
            locked.iter().all(|&b| b == 0),
            "the locked path's first copy is not blank"
        );
        assert!(
            unlocked.iter().all(|&b| b == 0),
            "the unlocked path's first copy is not blank"
        );
    });
}

/// More queue jobs than the submit thread's bounded queue holds all run; releasing the fence
/// and the queue drains the thread first, and nothing waits forever.
#[test]
fn the_submit_thread_drains_more_jobs_than_its_queue_holds() {
    within(|| {
        if glue::with_title(|_| ()).is_none() {
            return;
        }
        let paths = glue::production_paths();
        assert!(paths.workers().0, "the submit thread runs");
        let (q, f) = (crate::queue::test_queue(false), fence());
        for value in 1..=300 {
            signal(q, f, value);
        }
        reach(f, 300);
        // `fence_released` flushes the queue before the fence is forgotten.
        release(f);
        release(q);
        drop(paths);
    });
}
