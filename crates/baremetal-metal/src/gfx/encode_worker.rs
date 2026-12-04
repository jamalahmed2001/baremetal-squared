//! One FIFO owner for immutable, ready Metal packets (#745).

use super::OwnedPassPacket;
use crate::encode_stats::{Fallback, Sample};
use crate::frame_time::{self, Metric, Timer};
use crate::metal::{Metal, Queue};
use crate::resources::SubmitFailure;
use baremetal_core::frame_overlap::{self, Lease};
use std::cell::Cell;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, mpsc};

const CAPACITY: usize = 4;

static ADMISSION: Mutex<()> = Mutex::new(());
static PENDING: Mutex<usize> = Mutex::new(0);
static IDLE: Condvar = Condvar::new();
static WORKER: OnceLock<Option<mpsc::SyncSender<Job>>> = OnceLock::new();
/// Optional TITLE unlock around encode-ack wait (`BAREMETAL_OFFLOCK_PREP`, installed by gpu glue).
static TITLE_UNLOCK: OnceLock<fn(&dyn Fn())> = OnceLock::new();

pub fn install_title_unlock(hook: fn(&dyn Fn())) {
    let _ = TITLE_UNLOCK.set(hook);
}

fn with_title_unlocked(f: impl FnOnce()) {
    if let Some(hook) = TITLE_UNLOCK.get() {
        let cell = std::cell::RefCell::new(Some(f));
        hook(&|| {
            if let Some(f) = cell.borrow_mut().take() {
                f();
            }
        });
    } else {
        f();
    }
}

thread_local! {
    static ORDERED_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
static FORCE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Nested acquires on the owning thread are no-ops (ADMISSION is not reentrant).
pub(crate) struct OrderedGuard {
    held: Option<MutexGuard<'static, ()>>,
}

impl Drop for OrderedGuard {
    fn drop(&mut self) {
        ORDERED_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
        drop(self.held.take());
    }
}

struct Pending;

impl Pending {
    fn reserve() -> (Self, usize) {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        *pending += 1;
        (Self, *pending)
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        *pending -= 1;
        if *pending == 0 {
            IDLE.notify_all();
        }
    }
}

struct Job {
    packet: OwnedPassPacket,
    queue: Queue,
    cut: usize,
    commands: u64,
    frame_leases: Vec<Lease>,
    reply: Option<mpsc::SyncSender<Result<(), SubmitFailure>>>,
    #[cfg(test)]
    refuse_command_buffer: bool,
    _pending: Pending,
}

fn start() -> Option<mpsc::SyncSender<Job>> {
    let (send, receive) = mpsc::sync_channel::<Job>(CAPACITY);
    let (started, wait) = mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name("baremetal encode".into())
        .spawn(move || {
            let Ok(mut metal) = Metal::new() else {
                let _ = started.send(false);
                return;
            };
            if started.send(true).is_err() {
                return;
            }
            for job in receive {
                let result = {
                    let _timer = Timer::new(Metric::EncodeWorker);
                    let _sample = Sample::new(None, || job.commands);
                    metal.passes_per_buffer = job.cut;
                    #[cfg(test)]
                    super::REFUSE_COMMAND_BUFFER.with(|flag| flag.set(job.refuse_command_buffer));
                    frame_overlap::encode(job.frame_leases, || {
                        job.packet.submit_on_worker(&metal, &job.queue)
                    })
                };
                if let Err(error) = &result {
                    frame_time::count(Metric::EncodeWorkerRefused, 1);
                    tracing::warn!(%error, "a ready encode packet was refused");
                }
                if let Some(reply) = job.reply {
                    let _ = reply.send(result);
                }
            }
        })
        .ok()?;
    wait.recv().ok()?.then_some(send)
}

pub(super) fn enqueue(
    metal: &Metal,
    queue: &Queue,
    packet: OwnedPassPacket,
    commands: u64,
    acknowledge_commit: bool,
) -> Result<Result<(), SubmitFailure>, Fallback> {
    let admission = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(worker) = WORKER.get_or_init(start) else {
        return Err(Fallback::WorkerStopped);
    };
    let (reply, receive) = if acknowledge_commit {
        let (reply, receive) = mpsc::sync_channel(1);
        (Some(reply), Some(receive))
    } else {
        (None, None)
    };
    let (pending, depth) = Pending::reserve();
    let frame_leases = frame_overlap::capture_encoding_leases();
    let has_frame = !frame_leases.is_empty();
    let job = Job {
        packet,
        queue: queue.clone(),
        cut: metal.passes_per_buffer,
        commands,
        frame_leases,
        reply,
        #[cfg(test)]
        refuse_command_buffer: super::REFUSE_COMMAND_BUFFER.with(|flag| flag.replace(false)),
        _pending: pending,
    };
    worker.try_send(job).map_err(|error| match error {
        mpsc::TrySendError::Full(_) => Fallback::QueueFull,
        mpsc::TrySendError::Disconnected(_) => Fallback::WorkerStopped,
    })?;
    frame_time::maximum(Metric::EncodeWorkerDepth, depth as u64);
    if has_frame {
        frame_time::count(Metric::EncodeWorkerFramePackets, 1);
    }
    // The FIFO and the pending count prevent other submissions from overtaking this packet.
    // Release admission before waiting so unrelated callers can keep making progress.
    drop(admission);
    Ok(if let Some(receive) = receive {
        let _timer = Timer::counted(Metric::EncodeWorkerStall, Metric::EncodeWorkerStalls);
        let mut result = None;
        with_title_unlocked(|| {
            result = Some(
                receive
                    .recv()
                    .expect("the encode worker lost a packet with an unknown commit result"),
            );
        });
        result.expect("encode ack wait")
    } else {
        Ok(())
    })
}

pub(crate) fn active() -> bool {
    #[cfg(test)]
    if FORCE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    super::ready_packet::worker_enabled() || WORKER.get().is_some_and(Option::is_some)
}

/// Keep fallback, ordered signals, and present behind admitted packets. This waits for CPU
/// submission only. The GPU can still be working when the guard is returned.
pub(crate) fn ordered() -> Option<OrderedGuard> {
    if !active() {
        return None;
    }
    let nested = ORDERED_DEPTH.with(|depth| {
        let n = depth.get();
        if n > 0 {
            depth.set(n + 1);
            true
        } else {
            false
        }
    });
    if nested {
        return Some(OrderedGuard { held: None });
    }
    let guard = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    let pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if *pending != 0 {
        let _timer = Timer::counted(Metric::EncodeWorkerStall, Metric::EncodeWorkerStalls);
        drop(
            IDLE.wait_while(pending, |n| *n != 0)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
    ORDERED_DEPTH.with(|depth| depth.set(1));
    Some(OrderedGuard { held: Some(guard) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{BlitOp, Pass, PassSubmission};
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLSharedEvent};
    use std::time::{Duration, Instant};

    #[test]
    fn encode_worker_keeps_frame_leases_until_gpu_completion() {
        if frame_overlap::mode() != frame_overlap::Mode::Check {
            return;
        }
        let Ok(metal) = Metal::new() else {
            crate::msc::skip_or_fail("the encode-worker frame lease test requires Metal");
            return;
        };
        let queue = metal.create_queue().unwrap();
        let (source, source_at) = metal.host_buffer(4096).unwrap();
        let (buffer, address) = metal.host_buffer(4096).unwrap();
        // SAFETY: both shared allocations are idle and their first words are mapped.
        unsafe {
            source_at.cast::<u32>().write(0x6a6a_6a6a);
            address.cast::<u32>().write(0);
        }
        let passes = [Pass::Blit(vec![BlitOp::Copy {
            src: (&source, source_at),
            dst: (&buffer, address),
            len: 4,
        }])];
        let work = PassSubmission {
            passes: &passes,
            waits: &[],
            signals: &[],
        };
        let packet = OwnedPassPacket::capture(&work, vec![vec![]]).unwrap();
        let release = metal.dev.newSharedEvent().unwrap();
        let blocker = queue.0.commandBuffer().unwrap();
        assert_eq!(frame_overlap::admit(6001).lead, Some(0));
        let first = frame_overlap::present_lease(6001).unwrap();
        blocker.encodeWaitForEvent_value(ProtocolObject::from_ref(&*release), 1);
        blocker.commit();

        let enqueued = frame_overlap::encode(vec![first.clone()], || {
            enqueue(&metal, &queue, packet, 1, false)
        });
        first.seal();
        drop(first);
        drop(ordered());
        let second = frame_overlap::admit(6002);
        frame_overlap::present_lease(6002).unwrap().seal();
        let third = frame_overlap::admit(6003);
        release.setSignaledValue(1);
        blocker.waitUntilCompleted();
        enqueued.unwrap().unwrap();
        assert_eq!(second.lead, Some(1));
        assert!(
            third.full,
            "the worker command buffer must hold the first slot"
        );

        let until = Instant::now() + Duration::from_secs(3);
        loop {
            if frame_overlap::admit(6003).lead.is_some() {
                break;
            }
            assert!(
                Instant::now() < until,
                "actual Metal completion must retire the slot"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        frame_overlap::present_lease(6003).unwrap().seal();
        // SAFETY: the retained buffer is mapped and the worker's GPU command has completed.
        assert_eq!(unsafe { address.cast::<u32>().read() }, 0x6a6a_6a6a);
    }

    #[test]
    fn encode_signal_ack_completes_before_cpu_wait() {
        let Ok(metal) = Metal::new() else {
            crate::msc::skip_or_fail("encode signal ack test requires Metal");
            return;
        };
        let queue = metal.create_queue().unwrap();
        let done = metal.create_fence(0).unwrap();
        let work = PassSubmission {
            passes: &[],
            waits: &[],
            signals: &[(&done, 1)],
        };
        let packet = OwnedPassPacket::capture(&work, vec![]).unwrap();
        enqueue(&metal, &queue, packet, 0, true)
            .expect("worker")
            .expect("signal packet");
        assert!(
            metal.wait(&done, 1, 5_000),
            "acknowledge_commit must encode the Signal before a CPU wait blocks on it"
        );
    }

    struct ForceActive;
    impl Drop for ForceActive {
        fn drop(&mut self) {
            FORCE_ACTIVE.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn ordered_nested_same_thread_does_not_deadlock() {
        FORCE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        let _force = ForceActive;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _outer = ordered();
            let _inner = ordered();
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(2)).is_ok(),
            "nested ordered() on one thread must return (old code self-deadlocks on ADMISSION)"
        );
    }

    #[test]
    fn ordered_excludes_other_threads() {
        FORCE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        let _force = ForceActive;
        let hold = std::sync::Arc::new(std::sync::Barrier::new(2));
        let release = std::sync::Arc::new(std::sync::Barrier::new(2));
        let (tx, rx) = mpsc::channel();
        let hold_b = hold.clone();
        let release_b = release.clone();
        let child = std::thread::spawn(move || {
            hold_b.wait();
            let started = Instant::now();
            let _guard = ordered();
            let _ = tx.send(started.elapsed());
            release_b.wait();
        });
        let _outer = ordered();
        hold.wait();
        std::thread::sleep(Duration::from_millis(150));
        drop(_outer);
        let waited = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("other thread must acquire after release");
        assert!(
            waited >= Duration::from_millis(100),
            "cross-thread ordered() must wait for the holder, waited {waited:?}"
        );
        release.wait();
        child.join().unwrap();
    }
}
