use super::*;
use baremetal_backend::backend::ComputeBackend;
use std::sync::mpsc;
use std::time::Duration;

fn new_fence(initial: u64) -> This {
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(
            std::ptr::null(),
            initial,
            0,
            &crate::fence::FENCE_IIDS[0],
            &mut fence,
        ),
        crate::object::S_OK
    );
    fence
}

fn release(fence: This) {
    let release = crate::object::slot::<extern "system" fn(This) -> u32>(fence, 0x10);
    assert_eq!(release(fence), 0);
}

fn metal_available() -> bool {
    let available = with_title(|_| ()).is_some();
    if !available {
        assert!(
            !baremetal_core::switches::REQUIRE_GPU.on(),
            "no Metal device"
        );
        eprintln!("skipping fence contention test: no Metal device");
    }
    available
}

#[test]
fn idle_fence_calls_complete_during_title_contention() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap();
    if !metal_available() {
        return;
    }
    let _enabled = Enable::new();
    let fence = new_fence(0);
    let untouched = new_fence(3);
    let key = fence as usize;
    let untouched_key = untouched as usize;
    std::thread::scope(|scope| {
        let mut guard = lock(Metric::HoldOther);
        let title = &mut guard.as_mut().unwrap().0;
        assert!(!title.holds());
        let backend_fence = title.fence(key, 0).unwrap();
        title.host.backend.signal(&backend_fence, 4);

        let (poll_tx, poll_rx) = mpsc::channel();
        scope.spawn(move || {
            let completed =
                crate::object::slot::<extern "system" fn(This) -> u64>(key as This, 0x40);
            let initial_poll = completed(key as This);
            fence_poll(untouched_key as This);
            poll_tx
                .send((initial_poll, crate::fence::value(untouched_key as This)))
                .unwrap();
        });
        let (wait_tx, wait_rx) = mpsc::channel();
        let (started_tx, started_rx) = mpsc::channel();
        scope.spawn(move || {
            started_tx.send(()).unwrap();
            wait_tx
                .send(fence_wait(key as This, 9, Duration::from_secs(3)))
                .unwrap();
        });
        let polled = poll_rx.recv_timeout(Duration::from_secs(1));
        let started = started_rx.recv_timeout(Duration::from_secs(1));
        let before_signal = wait_rx.recv_timeout(Duration::from_millis(20));

        let (signal_tx, signal_rx) = mpsc::channel();
        scope.spawn(move || signal_tx.send(fence_signal(key as This, 9)).unwrap());
        let signalled = signal_rx.recv_timeout(Duration::from_secs(1));
        let waited = wait_rx.recv_timeout(Duration::from_secs(1));
        drop(guard);

        assert_eq!(polled, Ok((4, 3)));
        assert_eq!(started, Ok(()));
        assert_eq!(before_signal, Err(mpsc::RecvTimeoutError::Timeout));
        assert_eq!(signalled, Ok(true));
        assert_eq!(waited, Ok(true));
    });
    release(untouched);
    release(fence);
}

#[test]
fn held_work_routes_fence_calls_through_title() {
    let _serial = TITLE_TEST_LOCK.lock().unwrap();
    if !metal_available() {
        return;
    }
    let _enabled = Enable::new();
    let fence = new_fence(0);
    let done = new_fence(0);
    let key = fence as usize;
    let queue = done as usize;
    with_title(|title| {
        title.wait_queue(queue, key, 0, 1);
        title.signal_queue(queue, done as usize, 0, 1);
        assert!(title.holds());
    });

    let started = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        let guard = lock(Metric::HoldOther);
        let (finished_tx, finished_rx) = mpsc::channel();
        for operation in [
            fence_poll as fn(This),
            |fence| assert!(fence_wait(fence, 0, Duration::from_secs(3))),
            |fence| assert!(fence_signal(fence, 1)),
        ] {
            let finished = finished_tx.clone();
            let started = &started;
            scope.spawn(move || {
                started.wait();
                operation(key as This);
                finished.send(()).unwrap();
            });
        }
        started.wait();
        let early = finished_rx.recv_timeout(Duration::from_millis(100));
        drop(guard);

        assert_eq!(early, Err(mpsc::RecvTimeoutError::Timeout));
        for _ in 0..3 {
            assert_eq!(finished_rx.recv_timeout(Duration::from_secs(3)), Ok(()));
        }
    });

    assert!(fence_wait(done, 1, Duration::from_secs(3)));
    queue_released(queue as This);
    release(done);
    release(fence);
}

struct Enable;

impl Enable {
    fn new() -> Self {
        fence_access::TEST_ON.store(true, Ordering::Relaxed);
        Self
    }
}

impl Drop for Enable {
    fn drop(&mut self) {
        fence_access::TEST_ON.store(false, Ordering::Relaxed);
    }
}
