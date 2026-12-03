//! CPU fence recovery and Metal retirement on one thread (`VICTORY_METAL_COMPLETION_THREAD`).

use super::{Owed, Res, TextureObject, landed, notify_completion};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Duration;

type Job = Box<dyn FnOnce() + Send>;

/// Autorelease pool for one completion job (Metal retains may land on this thread).
struct SubmitPool(*mut std::ffi::c_void);

impl SubmitPool {
    fn push() -> SubmitPool {
        // SAFETY: popped once by `drop` on this thread; the guard is not `Send`.
        SubmitPool(unsafe { objc2::ffi::objc_autoreleasePoolPush() })
    }
}

impl Drop for SubmitPool {
    fn drop(&mut self) {
        // SAFETY: the token `push` returned, popped once.
        unsafe { objc2::ffi::objc_autoreleasePoolPop(self.0) }
    }
}

fn start() -> std::io::Result<mpsc::Sender<Job>> {
    let (send, receive) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("victory completion".into())
        .spawn(move || {
            for job in receive {
                let _pool = SubmitPool::push();
                job();
            }
        })?;
    Ok(send)
}

pub(super) fn worker() -> Option<&'static mpsc::Sender<Job>> {
    static WORKER: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            if !std::env::var("VICTORY_METAL_COMPLETION_THREAD").is_ok_and(|v| v.trim() == "1") {
                return None;
            }
            match start() {
                Ok(worker) => Some(worker),
                Err(error) => {
                    tracing::warn!(%error, "Metal completion thread could not start");
                    None
                }
            }
        })
        .as_ref()
}

fn send(worker: &mpsc::Sender<Job>, work: impl FnOnce() + Send + 'static) {
    if let Err(mpsc::SendError(work)) = worker.send(Box::new(work)) {
        // Fence progress still has an owner if the worker stopped.
        work();
    }
}

pub(crate) fn dispatch(work: impl FnOnce() + Send + 'static) {
    match worker() {
        Some(worker) => send(worker, work),
        None => work(),
    }
}

/// A delayed payment is already reported to Metal. The lost-work watchdog leaves it queued.
pub(super) fn reported(owed: &Owed, serial: u64, queue: usize, failed: bool) {
    if worker().is_some() {
        owed.reported.store(true, Ordering::Release);
    } else {
        landed(serial, queue, failed);
    }
}

pub(super) fn finish(owed: &Arc<Owed>, serial: u64, queue: usize, failed: bool) {
    finish_on(worker(), owed, serial, queue, failed);
}

fn finish_on(
    worker: Option<&mpsc::Sender<Job>>,
    owed: &Arc<Owed>,
    serial: u64,
    queue: usize,
    failed: bool,
) {
    // Flag off must match the old completion handler: recover on failure, then always
    // mark completed and pay any piece-boundary refund.
    fn pay(owed: &Owed, failed: bool) {
        if failed {
            owed.recover();
        }
        owed.completed.store(true, Ordering::Release);
        owed.pay_refund();
    }

    if let Some(worker) = worker {
        let owed = owed.clone();
        send(worker, move || {
            pay(&owed, failed);
            landed(serial, queue, failed);
            drop(owed);
            notify_completion();
        });
    } else {
        pay(owed, failed);
        notify_completion();
    }
}

struct Retired {
    _resources: Vec<Res>,
    _views: Vec<TextureObject>,
}

// SAFETY: These are detached Metal retains. No heap Rust state enters this record.
unsafe impl Send for Retired {}

pub(super) fn retire(resources: Vec<Res>, views: Vec<TextureObject>) {
    if !resources.is_empty() || !views.is_empty() {
        let retired = Retired {
            _resources: resources,
            _views: views,
        };
        dispatch(move || drop(retired));
    }
}

pub(super) fn drain(timeout: Duration) {
    if let Some(worker) = worker() {
        let (done, wait) = mpsc::channel();
        send(worker, move || {
            let _ = done.send(());
        });
        if wait.recv_timeout(timeout).is_err() {
            tracing::warn!("Metal completion thread did not drain before shutdown");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::metal::Metal;
    use crate::resources::{BlitOp, Pass};
    use objc2::Message;
    use objc2::rc::Retained;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLSharedEvent};
    use std::time::Instant;

    #[test]
    fn reported_failure_waits_for_the_worker_and_pays_the_fill_before_the_fence() {
        let _flight = super::super::FLIGHTS_IN_TESTS
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let worker = start().unwrap();
        let (release, held) = mpsc::channel();
        send(&worker, move || {
            let _ = held.recv_timeout(Duration::from_secs(5));
        });

        let metal = Metal::new().unwrap();
        let event = metal.dev.newSharedEvent().unwrap();
        let (buffer, address) = metal.host_buffer(4096).unwrap();
        let passes = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&buffer, address),
            len: 4,
            value: 0x71,
        }])];
        let owed = Arc::new(Owed::of(vec![(event.clone(), 1)], &passes, 1));
        let serial = super::super::SERIAL.fetch_add(1, Ordering::Relaxed);
        super::super::flights().push_back(super::super::Flight {
            serial,
            queue: 0,
            since: Instant::now(),
            owed: owed.clone(),
        });
        owed.reported.store(true, Ordering::Release);
        finish_on(Some(&worker), &owed, serial, 0, true);
        let recovered = super::super::recover_lost_after(Duration::ZERO, Duration::ZERO);
        let pending = !super::super::work_done(serial + 1);
        let value = event.signaledValue();
        release.send(()).unwrap();
        let (done, completion) = mpsc::channel();
        send(&worker, move || {
            done.send(std::thread::current().name().map(str::to_owned))
                .unwrap();
        });
        let thread = completion.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(recovered, 0);
        assert!(pending);
        assert_eq!(value, 0);
        assert_eq!(thread.as_deref(), Some("victory completion"));
        assert_eq!(event.signaledValue(), 1);
        assert!(super::super::work_done(serial + 1));
        // SAFETY: the worker published completion after writing these four buffer bytes.
        assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, [0x71; 4]);
    }

    #[test]
    fn a_closed_completion_queue_pays_work_on_the_current_thread() {
        let (send_job, receive) = mpsc::channel();
        drop(receive);
        let (sent, received) = mpsc::channel();
        send(&send_job, move || {
            sent.send(std::thread::current().id()).unwrap();
        });
        assert_eq!(received.recv().unwrap(), std::thread::current().id());
    }

    #[test]
    fn real_metal_completion_delivers_a_late_refund() {
        let _flight = super::super::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let queue = metal.create_queue().unwrap();
        let command = queue.0.commandBuffer().unwrap();
        let wait = Retained::clone(&command);
        let submitted = metal.commit_piece(
            &queue,
            command,
            Arc::new(Owed::of(vec![], &[], 0)),
            1,
            None,
            Vec::new(),
        );
        wait.waitUntilCompleted();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !submitted.completed.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "completion did not finish");
            std::thread::yield_now();
        }
        let (buffer, address) = metal.host_buffer(4096).unwrap();
        submitted.attach_refund(vec![BlitOp::Fill {
            dst: (&buffer, address),
            len: 4,
            value: 0x36,
        }]);
        while unsafe { std::slice::from_raw_parts(address, 4) } != [0x36; 4] {
            assert!(
                Instant::now() < deadline,
                "worker did not publish the refund"
            );
            std::thread::yield_now();
        }
        // SAFETY: the refund writes these bytes before this assert.
        assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, [0x36; 4]);
    }

    #[test]
    fn drain_releases_retired_metal_allocations() {
        let metal = Metal::new().unwrap();
        let (buffer, _) = metal.host_buffer(4096).unwrap();
        let weak = objc2::rc::Weak::from_retained(&buffer.buf);
        let resource: Res = objc2::runtime::ProtocolObject::from_ref(&*buffer.buf).retain();
        drop(buffer);
        assert!(weak.load().is_some());
        retire(vec![resource], vec![]);
        drain(Duration::from_secs(5));
        assert!(weak.load().is_none());
    }
}
