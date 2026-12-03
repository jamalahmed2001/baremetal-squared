//! Offline ARCH-V2 S1→S2→S3 frame-pipeline harness (default-off; live host never calls it).

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub fn clamp_depth(n: usize) -> usize {
    n.clamp(1, 3)
}

/// Opaque resource-lifetime token; released only after its frame fence completes.
#[derive(Debug)]
pub struct ResourceToken {
    frame_id: u64,
    token_id: u64,
    released: Arc<AtomicBool>,
    release_log: Arc<Mutex<Vec<ReleaseRecord>>>,
    fence: Arc<CompletionFence>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseRecord {
    pub frame_id: u64,
    pub token_id: u64,
    /// Fence completed-count observed at release (must be > frame_id on the happy path).
    pub fence_count_at_release: u64,
}

impl ResourceToken {
    fn new(
        frame_id: u64,
        token_id: u64,
        release_log: Arc<Mutex<Vec<ReleaseRecord>>>,
        fence: Arc<CompletionFence>,
    ) -> Self {
        Self {
            frame_id,
            token_id,
            released: Arc::new(AtomicBool::new(false)),
            release_log,
            fence,
        }
    }

    pub fn frame_id(&self) -> u64 {
        self.frame_id
    }

    pub fn token_id(&self) -> u64 {
        self.token_id
    }

    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    pub fn release(self) {
        self.mark_released();
    }

    fn mark_released(&self) {
        if self
            .released
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let fence_count_at_release = self.fence.completed_count();
            self.release_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ReleaseRecord {
                    frame_id: self.frame_id,
                    token_id: self.token_id,
                    fence_count_at_release,
                });
        }
    }
}

/// Owned immutable frame packet: opaque payload + frame id + lifetime tokens.
#[derive(Debug)]
pub struct FramePacket {
    frame_id: u64,
    payload: Vec<u8>,
    tokens: Vec<ResourceToken>,
}

impl FramePacket {
    pub fn new(frame_id: u64, payload: Vec<u8>, tokens: Vec<ResourceToken>) -> Self {
        Self {
            frame_id,
            payload,
            tokens,
        }
    }

    pub fn frame_id(&self) -> u64 {
        self.frame_id
    }

    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    pub fn tokens(&self) -> &[ResourceToken] {
        &self.tokens
    }

    fn into_parts(self) -> (u64, Vec<u8>, Vec<ResourceToken>) {
        (self.frame_id, self.payload, self.tokens)
    }
}

/// Ordered completion fence: frame N publishes only after 0..N-1.
#[derive(Debug, Default)]
pub struct CompletionFence {
    completed_through: AtomicU64,
}

impl CompletionFence {
    pub fn new() -> Self {
        Self {
            completed_through: AtomicU64::new(0),
        }
    }

    pub fn completed_count(&self) -> u64 {
        self.completed_through.load(Ordering::Acquire)
    }

    pub fn has_completed(&self, frame_id: u64) -> bool {
        self.completed_count() > frame_id
    }

    fn complete(&self, frame_id: u64) {
        let expect = frame_id;
        let prev = self.completed_through.compare_exchange(
            expect,
            expect + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        assert_eq!(
            prev,
            Ok(expect),
            "fence ordering broken: completing {frame_id}, have {}",
            self.completed_count()
        );
    }
}

struct FlightSlots {
    depth: usize,
    in_flight: Mutex<usize>,
    cv: Condvar,
}

impl FlightSlots {
    fn new(depth: usize) -> Self {
        Self {
            depth: clamp_depth(depth),
            in_flight: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self) {
        let mut n = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= self.depth {
            n = self.cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
    }

    fn release(&self) {
        let mut n = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        assert!(*n > 0, "flight underflow");
        *n -= 1;
        self.cv.notify_one();
    }

    fn in_flight(&self) -> usize {
        *self.in_flight.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageEvent {
    Recorded(u64),
    SubmitStarted(u64),
    Completed(u64),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mutation {
    pub break_ordering: bool,
    pub release_tokens_early: bool,
}

pub trait Backend: Send {
    fn submit(&mut self, frame_id: u64, payload: &[u8]);
}

pub struct FakeBackend {
    gates: Option<Arc<Mutex<VecDeque<Receiver<()>>>>>,
}

impl FakeBackend {
    pub fn new() -> Self {
        Self { gates: None }
    }

    pub fn with_gates(gates: Arc<Mutex<VecDeque<Receiver<()>>>>) -> Self {
        Self { gates: Some(gates) }
    }
}

impl Default for FakeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for FakeBackend {
    fn submit(&mut self, _frame_id: u64, _payload: &[u8]) {
        if let Some(gates) = &self.gates {
            let rx = gates
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .expect("missing submit gate for frame");
            let _ = rx.recv();
        }
    }
}

struct WorkerCfg {
    rx: Receiver<FramePacket>,
    fence: Arc<CompletionFence>,
    slots: Arc<FlightSlots>,
    events: Arc<Mutex<Vec<StageEvent>>>,
    completed: Arc<Mutex<Vec<u64>>>,
    mutation: Mutation,
    held: Option<(u64, Vec<ResourceToken>)>,
}

fn publish_completion(
    frame_id: u64,
    tokens: Vec<ResourceToken>,
    fence: &CompletionFence,
    events: &Mutex<Vec<StageEvent>>,
    completed: &Mutex<Vec<u64>>,
    slots: &FlightSlots,
    mutation: Mutation,
) {
    if mutation.release_tokens_early {
        for t in tokens {
            t.release();
        }
        fence.complete(frame_id);
    } else {
        fence.complete(frame_id);
        for t in tokens {
            assert!(
                fence.has_completed(frame_id),
                "token release before fence for frame {frame_id}"
            );
            t.release();
        }
    }
    events
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(StageEvent::Completed(frame_id));
    completed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(frame_id);
    slots.release();
}

fn worker_loop(mut cfg: WorkerCfg, mut backend: impl Backend) {
    let mut expect = 0u64;
    while let Ok(packet) = cfg.rx.recv() {
        let (frame_id, payload, tokens) = packet.into_parts();
        assert_eq!(frame_id, expect, "worker saw out-of-order packet");
        expect += 1;
        cfg.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(StageEvent::SubmitStarted(frame_id));
        backend.submit(frame_id, &payload);

        if cfg.mutation.break_ordering {
            if let Some((held_id, held_tokens)) = cfg.held.take() {
                publish_completion(
                    frame_id,
                    tokens,
                    &cfg.fence,
                    &cfg.events,
                    &cfg.completed,
                    &cfg.slots,
                    cfg.mutation,
                );
                publish_completion(
                    held_id,
                    held_tokens,
                    &cfg.fence,
                    &cfg.events,
                    &cfg.completed,
                    &cfg.slots,
                    cfg.mutation,
                );
            } else {
                cfg.held = Some((frame_id, tokens));
            }
            continue;
        }

        publish_completion(
            frame_id,
            tokens,
            &cfg.fence,
            &cfg.events,
            &cfg.completed,
            &cfg.slots,
            cfg.mutation,
        );
    }
    if let Some((held_id, held_tokens)) = cfg.held.take() {
        publish_completion(
            held_id,
            held_tokens,
            &cfg.fence,
            &cfg.events,
            &cfg.completed,
            &cfg.slots,
            cfg.mutation,
        );
    }
}

/// S1→S2→S3 pipeline: bounded depth, in-order worker, fence + token lifetime.
pub struct FramePipeline {
    depth: usize,
    tx: Option<SyncSender<FramePacket>>,
    fence: Arc<CompletionFence>,
    slots: Arc<FlightSlots>,
    events: Arc<Mutex<Vec<StageEvent>>>,
    release_log: Arc<Mutex<Vec<ReleaseRecord>>>,
    completed: Arc<Mutex<Vec<u64>>>,
    next_frame: u64,
    next_token: AtomicU64,
    worker: Option<JoinHandle<()>>,
}

impl FramePipeline {
    pub fn start(depth: usize, backend: impl Backend + 'static) -> Self {
        Self::start_with_mutation(depth, backend, Mutation::default())
    }

    pub fn start_with_mutation(
        depth: usize,
        backend: impl Backend + 'static,
        mutation: Mutation,
    ) -> Self {
        let depth = clamp_depth(depth);
        let (tx, rx) = mpsc::sync_channel::<FramePacket>(depth);
        let fence = Arc::new(CompletionFence::new());
        let slots = Arc::new(FlightSlots::new(depth));
        let events = Arc::new(Mutex::new(Vec::new()));
        let release_log = Arc::new(Mutex::new(Vec::new()));
        let completed = Arc::new(Mutex::new(Vec::new()));
        let cfg = WorkerCfg {
            rx,
            fence: Arc::clone(&fence),
            slots: Arc::clone(&slots),
            events: Arc::clone(&events),
            completed: Arc::clone(&completed),
            mutation,
            held: None,
        };
        let worker = thread::Builder::new()
            .name("victory frame pipeline".into())
            .spawn(move || worker_loop(cfg, backend))
            .expect("spawn frame pipeline worker");
        Self {
            depth,
            tx: Some(tx),
            fence,
            slots,
            events,
            release_log,
            completed,
            next_frame: 0,
            next_token: AtomicU64::new(1),
            worker: Some(worker),
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn fence(&self) -> &CompletionFence {
        &self.fence
    }

    pub fn events(&self) -> Vec<StageEvent> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn events_handle(&self) -> Arc<Mutex<Vec<StageEvent>>> {
        Arc::clone(&self.events)
    }

    pub fn completed_frames(&self) -> Vec<u64> {
        self.completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn release_log(&self) -> Vec<ReleaseRecord> {
        self.release_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn in_flight(&self) -> usize {
        self.slots.in_flight()
    }

    pub fn record(&mut self, payload: Vec<u8>) -> u64 {
        let frame_id = self.next_frame;
        self.next_frame += 1;
        let token_id = self.next_token.fetch_add(1, Ordering::Relaxed);
        let token = ResourceToken::new(
            frame_id,
            token_id,
            Arc::clone(&self.release_log),
            Arc::clone(&self.fence),
        );
        let packet = FramePacket::new(frame_id, payload, vec![token]);
        self.slots.acquire();
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(StageEvent::Recorded(frame_id));
        self.tx
            .as_ref()
            .expect("pipeline closed")
            .send(packet)
            .expect("worker gone");
        frame_id
    }

    pub fn wait_completed(&self, frame_id: u64) {
        while !self.fence.has_completed(frame_id) {
            thread::yield_now();
        }
    }

    pub fn join(mut self) -> PipelineReport {
        drop(self.tx.take());
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        PipelineReport {
            completed: self.completed_frames(),
            events: self.events(),
            releases: self.release_log(),
            fence_count: self.fence.completed_count(),
        }
    }
}

impl Drop for FramePipeline {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[derive(Debug)]
pub struct PipelineReport {
    pub completed: Vec<u64>,
    pub events: Vec<StageEvent>,
    pub releases: Vec<ReleaseRecord>,
    pub fence_count: u64,
}

impl PipelineReport {
    pub fn check_invariants(&self, expected_frames: u64) -> Result<(), String> {
        if self.fence_count != expected_frames {
            return Err(format!(
                "fence count {} != expected {expected_frames}",
                self.fence_count
            ));
        }
        if self.completed.len() as u64 != expected_frames {
            return Err(format!(
                "completed len {} != {expected_frames}",
                self.completed.len()
            ));
        }
        for (i, &id) in self.completed.iter().enumerate() {
            if id != i as u64 {
                return Err(format!("ordering broken at {i}: saw {id}"));
            }
        }
        let mut seen = BTreeSet::new();
        for &id in &self.completed {
            if !seen.insert(id) {
                return Err(format!("duplicated frame {id}"));
            }
        }
        for missing in 0..expected_frames {
            if !seen.contains(&missing) {
                return Err(format!("lost frame {missing}"));
            }
        }
        if self.releases.len() as u64 != expected_frames {
            return Err(format!(
                "expected {expected_frames} token releases, got {}",
                self.releases.len()
            ));
        }
        for r in &self.releases {
            if r.fence_count_at_release <= r.frame_id {
                return Err(format!(
                    "token for frame {} released early (fence_count {})",
                    r.frame_id, r.fence_count_at_release
                ));
            }
            if !seen.contains(&r.frame_id) {
                return Err(format!(
                    "token for frame {} released but frame never completed",
                    r.frame_id
                ));
            }
        }
        Ok(())
    }
}

pub struct Lcg(u64);

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x1234_5678_90ab_cdef);
        (self.0 >> 32) as u32
    }

    pub fn gen_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u32() as usize % (hi - lo).max(1))
    }
}

pub fn record_overlaps_submit(events: &[StageEvent], n: u64) -> bool {
    let mut submit_n = false;
    let mut completed_n = false;
    for ev in events {
        match *ev {
            StageEvent::SubmitStarted(id) if id == n => submit_n = true,
            StageEvent::Completed(id) if id == n => completed_n = true,
            StageEvent::Recorded(id) if id == n + 1 => {
                return submit_n && !completed_n;
            }
            _ => {}
        }
    }
    false
}

pub fn scan_lifetime_and_order(report: &PipelineReport) -> Result<(), String> {
    let mut next = 0u64;
    for ev in &report.events {
        if let StageEvent::Completed(id) = *ev {
            if id != next {
                return Err(format!("out-of-order completion: got {id}, want {next}"));
            }
            next += 1;
        }
    }
    for r in &report.releases {
        if r.fence_count_at_release <= r.frame_id {
            return Err(format!(
                "token released early for frame {} (fence_count {})",
                r.frame_id, r.fence_count_at_release
            ));
        }
    }
    let mut completed_at = BTreeMap::new();
    for (i, ev) in report.events.iter().enumerate() {
        if let StageEvent::Completed(id) = *ev {
            completed_at.insert(id, i);
        }
    }
    for r in &report.releases {
        if !completed_at.contains_key(&r.frame_id) {
            return Err(format!(
                "token for frame {} released without Completed event",
                r.frame_id
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::sync_channel;

    #[test]
    fn depth_clamps_to_one_through_three() {
        assert_eq!(clamp_depth(0), 1);
        assert_eq!(clamp_depth(1), 1);
        assert_eq!(clamp_depth(2), 2);
        assert_eq!(clamp_depth(3), 3);
        assert_eq!(clamp_depth(9), 3);
    }

    #[test]
    fn record_n1_overlaps_submit_n_at_depth_two() {
        let gates: Arc<Mutex<VecDeque<Receiver<()>>>> = Arc::new(Mutex::new(VecDeque::new()));
        let (gate0_tx, gate0_rx) = sync_channel::<()>(0);
        let (gate1_tx, gate1_rx) = sync_channel::<()>(0);
        {
            let mut g = gates.lock().unwrap_or_else(|e| e.into_inner());
            g.push_back(gate0_rx);
            g.push_back(gate1_rx);
        }

        let mut pipe = FramePipeline::start(2, FakeBackend::with_gates(gates));

        pipe.record(vec![0]);
        loop {
            if pipe
                .events()
                .iter()
                .any(|e| *e == StageEvent::SubmitStarted(0))
            {
                break;
            }
            thread::yield_now();
        }

        pipe.record(vec![1]);
        assert!(
            pipe.events()
                .iter()
                .any(|e| *e == StageEvent::Recorded(1)),
            "frame 1 must record while frame 0 submit is in flight"
        );
        assert!(!pipe.fence().has_completed(0));

        gate0_tx.send(()).unwrap();
        gate1_tx.send(()).unwrap();
        let report = pipe.join();
        assert!(
            record_overlaps_submit(&report.events, 0),
            "expected Recorded(1) between SubmitStarted(0) and Completed(0), got {:?}",
            report.events
        );
        report.check_invariants(2).unwrap();
    }

    #[test]
    fn depth_one_back_pressure_prevents_overlap() {
        let gates: Arc<Mutex<VecDeque<Receiver<()>>>> = Arc::new(Mutex::new(VecDeque::new()));
        let (gate0_tx, gate0_rx) = sync_channel::<()>(0);
        let (gate1_tx, gate1_rx) = sync_channel::<()>(0);
        {
            let mut g = gates.lock().unwrap_or_else(|e| e.into_inner());
            g.push_back(gate0_rx);
            g.push_back(gate1_rx);
        }

        let mut pipe = FramePipeline::start(1, FakeBackend::with_gates(gates));
        pipe.record(vec![0]);

        loop {
            if pipe
                .events()
                .iter()
                .any(|e| *e == StageEvent::SubmitStarted(0))
            {
                break;
            }
            thread::yield_now();
        }
        assert_eq!(pipe.in_flight(), 1);
        assert!(!pipe
            .events()
            .iter()
            .any(|e| *e == StageEvent::Recorded(1)));

        gate0_tx.send(()).unwrap();
        pipe.wait_completed(0);
        pipe.record(vec![1]);
        gate1_tx.send(()).unwrap();
        let report = pipe.join();
        assert!(
            !record_overlaps_submit(&report.events, 0),
            "depth 1 must not overlap record(1) with submit(0): {:?}",
            report.events
        );
        report.check_invariants(2).unwrap();
    }

    #[test]
    fn ordered_no_loss_under_seeded_schedule() {
        let mut rng = Lcg::new(0xC0FFEE);
        let frames = 32u64;
        let gates: Arc<Mutex<VecDeque<Receiver<()>>>> = Arc::new(Mutex::new(VecDeque::new()));
        let mut unlocks = Vec::new();
        for _ in 0..frames {
            let (tx, rx) = sync_channel::<()>(0);
            unlocks.push(tx);
            gates
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_back(rx);
        }
        let depth = 1 + rng.gen_range(0, 3);
        let mut pipe = FramePipeline::start(depth, FakeBackend::with_gates(gates));
        let events_u = pipe.events_handle();

        // Unlocker advances submits in order with a seeded number of yields between unlocks.
        let unlocker = thread::spawn(move || {
            let mut rng = Lcg::new(0xBAD5EED);
            for i in 0..frames {
                loop {
                    let ready = events_u
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                        .any(|e| *e == StageEvent::SubmitStarted(i));
                    if ready {
                        break;
                    }
                    thread::yield_now();
                }
                for _ in 0..rng.gen_range(0, 8) {
                    thread::yield_now();
                }
                unlocks[i as usize].send(()).unwrap();
            }
        });

        for f in 0..frames {
            for _ in 0..rng.gen_range(0, 4) {
                thread::yield_now();
            }
            pipe.record(vec![f as u8, rng.next_u32() as u8]);
        }
        unlocker.join().unwrap();
        let report = pipe.join();
        report.check_invariants(frames).unwrap();
        assert_eq!(report.completed, (0..frames).collect::<Vec<_>>());
    }

    #[test]
    fn token_not_released_before_frame_completes() {
        let gates: Arc<Mutex<VecDeque<Receiver<()>>>> = Arc::new(Mutex::new(VecDeque::new()));
        let (gate0_tx, gate0_rx) = sync_channel::<()>(0);
        gates
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(gate0_rx);
        let mut pipe = FramePipeline::start(2, FakeBackend::with_gates(gates));
        pipe.record(vec![42]);

        loop {
            if pipe
                .events()
                .iter()
                .any(|e| *e == StageEvent::SubmitStarted(0))
            {
                break;
            }
            thread::yield_now();
        }
        assert!(pipe.release_log().is_empty());
        assert!(!pipe.fence().has_completed(0));

        gate0_tx.send(()).unwrap();
        let report = pipe.join();
        assert!(report.events.contains(&StageEvent::Completed(0)));
        assert_eq!(report.releases.len(), 1);
        assert_eq!(report.releases[0].frame_id, 0);
        assert!(report.releases[0].fence_count_at_release > 0);
        scan_lifetime_and_order(&report).unwrap();
        report.check_invariants(1).unwrap();
    }

    #[test]
    fn mutation_fails_when_ordering_or_lifetime_broken() {
        {
            let mut pipe = FramePipeline::start_with_mutation(
                2,
                FakeBackend::new(),
                Mutation {
                    break_ordering: true,
                    release_tokens_early: false,
                },
            );
            pipe.record(vec![0]);
            pipe.record(vec![1]);
            let report = pipe.join();
            let order = scan_lifetime_and_order(&report);
            let inv = report.check_invariants(2);
            assert!(
                order.is_err() || inv.is_err(),
                "broken ordering must fail, order={order:?} inv={inv:?} completed={:?}",
                report.completed
            );
        }

        {
            let mut pipe = FramePipeline::start_with_mutation(
                2,
                FakeBackend::new(),
                Mutation {
                    break_ordering: false,
                    release_tokens_early: true,
                },
            );
            pipe.record(vec![0]);
            pipe.record(vec![1]);
            let report = pipe.join();
            let life = scan_lifetime_and_order(&report);
            let inv = report.check_invariants(2);
            assert!(
                life.is_err() || inv.is_err(),
                "early token release must fail, life={life:?} inv={inv:?} releases={:?}",
                report.releases
            );
        }
    }
}
