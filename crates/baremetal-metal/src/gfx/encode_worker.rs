//! One FIFO owner for immutable, ready Metal packets (#745).

use super::OwnedPassPacket;
use crate::encode_stats::{Fallback, Sample};
use crate::frame_time::{self, Metric, Timer};
use crate::metal::{Metal, Queue};
use crate::resources::SubmitFailure;
use crate::texture_upload::UploadPrefix;
use baremetal_core::frame_overlap::{self, Lease};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, mpsc};

const CAPACITY: usize = 32;

static ADMISSION: Mutex<()> = Mutex::new(());
static PENDING: Mutex<usize> = Mutex::new(0);
static IDLE: Condvar = Condvar::new();
static WORKER: OnceLock<Option<mpsc::SyncSender<Job>>> = OnceLock::new();
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static SEQ_SERIALS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

thread_local! {
    /// True only on the `"baremetal encode"` worker thread so internal `work_mark()` calls never
    /// self-deadlock waiting for `*PENDING == 0` while the worker itself holds `Pending`.
    static IN_ENCODE_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Re-entrancy depth of `ADMISSION` held by the current thread so `submit_ordered` ->
    /// `encode_guest`/`keep_until_done` -> `work_mark()` -> `ordered()` never self-deadlocks.
    static ORDERED_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) struct OrderedGuard(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Drop for OrderedGuard {
    fn drop(&mut self) {
        ORDERED_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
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
    seq: u64,
    packet: OwnedPassPacket,
    guest_pending: Vec<super::guest::Pending>,
    uploads: Option<UploadPrefix>,
    queue: Queue,
    cut: usize,
    commands: u64,
    frame_leases: Vec<Lease>,
    reply: Option<mpsc::SyncSender<Result<(), SubmitFailure>>>,
    #[cfg(test)]
    refuse_command_buffer: bool,
    _pending: Pending,
}

const SEQ_SERIAL_RING_CAP: usize = 4096;

fn record_committed(seq: u64) {
    let serial = super::SERIAL.load(Ordering::Acquire);
    {
        let mut ring = SEQ_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
        ring.push_back((seq, serial));
        while ring.len() > SEQ_SERIAL_RING_CAP {
            ring.pop_front();
        }
    }
    COMMITTED_SEQ.store(seq, Ordering::Release);
}

pub(super) fn enqueued_seq() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

pub(super) fn committed_seq() -> u64 {
    COMMITTED_SEQ.load(Ordering::Acquire)
}

pub(super) fn serial_after(seq: u64) -> u64 {
    let ring = SEQ_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
    match ring.binary_search_by_key(&seq, |&(s, _)| s) {
        Ok(idx) => ring[idx].1,
        Err(idx) => {
            if let Some(&(_, upper_serial)) = ring.get(idx) {
                // `seq` committed before `ring[idx].0`, so its completion serial is <= `upper_serial`.
                // Never fall back to current `SERIAL` for evicted old sequences or `work_done()`
                // stalls forever and deadlocks every FIFO reclaimer (`kept_until_done`, pools, spans).
                upper_serial
            } else {
                super::SERIAL.load(Ordering::Acquire)
            }
        }
    }
}

pub(super) fn is_idle() -> bool {
    *PENDING.lock().unwrap_or_else(|e| e.into_inner()) == 0
}

fn start() -> Option<mpsc::SyncSender<Job>> {
    let (send, receive) = mpsc::sync_channel::<Job>(CAPACITY);
    let (started, wait) = mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name("baremetal encode".into())
        .spawn(move || {
            IN_ENCODE_WORKER.set(true);
            // Match macOS interactive GPU QoS so AGX/BSTGPUPH does not demote worker-committed
            // command buffers from P13 (1,380 MHz) to P1 (338 MHz) after ~20s of >65% GPU duty.
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                }
                const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                // SAFETY: sets QoS class on the current worker thread only.
                unsafe {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                }
            }
            let Ok(mut metal) = Metal::new() else {
                let _ = started.send(false);
                return;
            };
            if started.send(true).is_err() {
                return;
            }
            for job in receive {
                objc2::rc::autoreleasepool(|_| {
                    let result = {
                        let _timer = Timer::new(Metric::EncodeWorker);
                        let _sample = Sample::new(None, || job.commands);
                        metal.passes_per_buffer = Some(job.cut);
                        #[cfg(test)]
                        super::REFUSE_COMMAND_BUFFER.with(|flag| flag.set(job.refuse_command_buffer));
                        frame_overlap::encode(job.frame_leases, || {
                            job.packet.submit_on_worker(
                                &metal,
                                &job.queue,
                                job.guest_pending,
                                job.uploads,
                            )
                        })
                    };
                    // Drain the worker Metal's kept_until_done every packet (submit_passes_inner
                    // already does; this catches packets that bail before encode).
                    metal.let_go_of_done();
                    record_committed(job.seq);
                    if let Err(error) = &result {
                        frame_time::count(Metric::EncodeWorkerRefused, 1);
                        tracing::warn!(%error, "a ready encode packet was refused");
                    }
                    if let Some(reply) = job.reply {
                        let _ = reply.send(result);
                    }
                });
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
    enqueue_with_guest(metal, queue, packet, Vec::new(), commands, acknowledge_commit)
}

pub(super) fn enqueue_with_guest(
    metal: &Metal,
    queue: &Queue,
    packet: OwnedPassPacket,
    guest_pending: Vec<super::guest::Pending>,
    commands: u64,
    acknowledge_commit: bool,
) -> Result<Result<(), SubmitFailure>, Fallback> {
    let admission = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(worker) = WORKER.get_or_init(start) else {
        return Err(Fallback::WorkerStopped);
    };
    let uploads = packet
        .has_passes()
        .then(|| metal.capture_upload_prefix())
        .flatten();
    let (reply, receive) = if acknowledge_commit {
        let (reply, receive) = mpsc::sync_channel(1);
        (Some(reply), Some(receive))
    } else {
        (None, None)
    };
    let (pending, depth) = Pending::reserve();
    let frame_leases = frame_overlap::capture_encoding_leases();
    let has_frame = !frame_leases.is_empty();
    let seq = ENQUEUED_SEQ.load(Ordering::Acquire) + 1;
    let job = Job {
        seq,
        packet,
        guest_pending,
        uploads,
        queue: queue.clone(),
        cut: metal.passes_per_buffer.unwrap_or(0),
        commands,
        frame_leases,
        reply,
        #[cfg(test)]
        refuse_command_buffer: super::REFUSE_COMMAND_BUFFER.with(|flag| flag.replace(false)),
        _pending: pending,
    };
    if let Err(error) = worker.try_send(job) {
        // Restore guest_pending to caller Metal if queue rejected the packet.
        let (returned, fallback) = match error {
            mpsc::TrySendError::Full(job) => (job.guest_pending, Fallback::QueueFull),
            mpsc::TrySendError::Disconnected(job) => (job.guest_pending, Fallback::WorkerStopped),
        };
        if !returned.is_empty() {
            metal.guest.pending.borrow_mut().extend(returned);
        }
        return Err(fallback);
    }
    ENQUEUED_SEQ.store(seq, Ordering::Release);
    frame_time::maximum(Metric::EncodeWorkerDepth, depth as u64);
    if has_frame {
        frame_time::count(Metric::EncodeWorkerFramePackets, 1);
    }
    // The FIFO and the pending count prevent other submissions from overtaking this packet.
    // Release admission before waiting so unrelated callers can keep making progress.
    drop(admission);
    Ok(if let Some(receive) = receive {
        let _timer = Timer::counted(Metric::EncodeWorkerStall, Metric::EncodeWorkerStalls);
        receive
            .recv()
            .expect("the encode worker lost a packet with an unknown commit result")
    } else {
        Ok(())
    })
}

pub(crate) fn active() -> bool {
    super::ready_packet::worker_enabled() || WORKER.get().is_some_and(Option::is_some)
}

/// Keep fallback, ordered signals, and present behind admitted packets. This waits for CPU
/// submission only. The GPU can still be working when the guard is returned.
pub(crate) fn ordered() -> Option<OrderedGuard> {
    if !active() || IN_ENCODE_WORKER.get() || ORDERED_DEPTH.get() > 0 {
        return None;
    }
    let guard = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    ORDERED_DEPTH.with(|d| d.set(d.get() + 1));
    let pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if *pending != 0 {
        let _timer = Timer::counted(Metric::EncodeWorkerStall, Metric::EncodeWorkerStalls);
        drop(
            IDLE.wait_while(pending, |n| *n != 0)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
    Some(OrderedGuard(guard))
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
    fn serial_after_evicted_sequence_uses_oldest_retained_upper_bound() {
        let mut ring = SEQ_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
        let saved = std::mem::take(&mut *ring);
        for i in 0..SEQ_SERIAL_RING_CAP {
            ring.push_back((1000 + i as u64, 5000 + i as u64));
        }
        drop(ring);
        let live_serial = super::super::SERIAL.fetch_add(100_000, Ordering::AcqRel) + 100_000;
        let evicted = serial_after(42);
        let exact = serial_after(1005);
        *SEQ_SERIALS.lock().unwrap_or_else(|e| e.into_inner()) = saved;
        assert_eq!(exact, 5005);
        assert_eq!(evicted, 5000);
        assert!(evicted < live_serial);
    }
}
