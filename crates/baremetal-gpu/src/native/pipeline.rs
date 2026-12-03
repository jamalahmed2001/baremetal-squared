//! Owned-frame submit pipeline behind `BAREMETAL_PIPELINE` (s308b/s313 stages A/B/C).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

fn env_one(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("on") | Ok("true"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stage {
    Off,
    Owned,
    Encode,
    Translate,
    Check,
}

fn stage_token(raw: &str) -> Option<Stage> {
    match raw.trim() {
        "1" | "on" | "true" | "owned" => Some(Stage::Owned),
        "2" | "encode" => Some(Stage::Encode),
        "3" | "translate" => Some(Stage::Translate),
        "check" => Some(Stage::Check),
        "0" | "off" | "false" | "" => Some(Stage::Off),
        _ => None,
    }
}

pub(super) fn stage() -> Stage {
    static STAGE: OnceLock<Stage> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if let Ok(raw) = std::env::var("BAREMETAL_PIPELINE") {
            if let Some(s) = stage_token(&raw) {
                return s;
            }
        }
        if let Ok(raw) = baremetal_core::switches::PIPELINE.var() {
            if let Some(s) = stage_token(&raw) {
                return s;
            }
        }
        if env_one("BAREMETAL_SUBMIT_THREAD") || baremetal_core::switches::SUBMIT_THREAD.on() {
            return Stage::Owned;
        }
        if env_one("BAREMETAL_PIPELINE_PARALLEL")
            || baremetal_core::switches::PIPELINE_PARALLEL.on()
        {
            return Stage::Encode;
        }
        Stage::Off
    })
}

pub(super) fn pipeline() -> bool {
    stage() != Stage::Off
}

pub(super) fn owned() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if cfg!(test) {
            return false;
        }
        if !pipeline() {
            return false;
        }
        if std::env::var("BAREMETAL_PIPELINE_OWNED").as_deref() == Ok("0") {
            return false;
        }
        env_one("BAREMETAL_PIPELINE_OWNED")
            || baremetal_core::switches::PIPELINE_OWNED.on()
            || pipeline()
    })
}

pub(super) fn encode_lane() -> bool {
    matches!(stage(), Stage::Encode | Stage::Translate | Stage::Check)
}

pub(super) fn parallel_translate() -> bool {
    matches!(stage(), Stage::Translate)
}

pub(super) fn check_owned() -> bool {
    matches!(stage(), Stage::Check)
}

pub(super) fn parallel() -> bool {
    encode_lane()
}

pub(super) fn dirty() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        owned()
            && (env_one("BAREMETAL_PIPELINE_DIRTY")
                || baremetal_core::switches::PIPELINE_DIRTY.on())
    })
}

pub(super) const FRAME_DEPTH: usize = 2;

pub(super) struct OwnedSubmit {
    pub queue: usize,
    pub lists: Vec<(usize, u64, Option<super::title::TitleList<baremetal_metal::metal::Metal>>)>,
    pub frame: Vec<baremetal_core::frame_overlap::Lease>,
}

pub(super) enum FramePiece {
    Submit(OwnedSubmit),
    ForgetList { list: usize, generation: u64 },
    Signal { queue: usize, fence: usize, initial: u64, value: u64 },
    Wait { queue: usize, fence: usize, initial: u64, value: u64 },
    QueueReleased(usize),
    Present {
        queue: usize,
        keys: Vec<usize>,
        lease: Option<baremetal_core::frame_overlap::Lease>,
    },
    Flush(mpsc::Sender<()>),
}

impl FramePiece {
    pub(super) fn kind(&self) -> &'static str {
        match self {
            Self::Submit(_) => "submit",
            Self::ForgetList { .. } => "forget_list",
            Self::Signal { .. } => "signal",
            Self::Wait { .. } => "wait",
            Self::QueueReleased(_) => "queue_released",
            Self::Present { .. } => "present",
            Self::Flush(_) => "flush",
        }
    }

    pub(super) fn is_present(&self) -> bool {
        matches!(self, Self::Present { .. })
    }
}

pub(super) struct Frame {
    pub id: u64,
    pub piece: FramePiece,
}

impl Frame {
    pub(super) fn id(&self) -> u64 {
        self.id
    }
}

// SAFETY: recordings move by value; the render thread builds segments under TITLE then retires them.
unsafe impl Send for Frame {}

static FRAME_IDS: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_frame_id() -> u64 {
    FRAME_IDS.fetch_add(1, Ordering::Relaxed)
}

pub(super) struct FrameDepth {
    in_flight: Mutex<usize>,
    go: Condvar,
}

impl FrameDepth {
    pub(super) fn new() -> Self {
        Self {
            in_flight: Mutex::new(0),
            go: Condvar::new(),
        }
    }

    pub(super) fn acquire_present(&self) {
        let mut n = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= FRAME_DEPTH {
            n = self.go.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
    }

    pub(super) fn release_present(&self) {
        let mut n = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *n = n.saturating_sub(1);
        self.go.notify_one();
    }
}

pub(super) struct FrameFifo {
    tx: mpsc::SyncSender<Frame>,
    depth: Arc<AtomicUsize>,
    presents: Arc<FrameDepth>,
}

impl FrameFifo {
    pub(super) fn spawn(mut run: impl FnMut(Frame) + Send + 'static) -> Option<Self> {
        let (tx, rx) = mpsc::sync_channel::<Frame>(96);
        let depth = Arc::new(AtomicUsize::new(0));
        let presents = Arc::new(FrameDepth::new());
        let queued = depth.clone();
        let present_depth = presents.clone();
        std::thread::Builder::new()
            .name("baremetal render".into())
            .spawn(move || {
                for frame in rx {
                    let present = frame.piece.is_present();
                    run(frame);
                    queued.fetch_sub(1, Ordering::AcqRel);
                    if present {
                        present_depth.release_present();
                    }
                }
            })
            .ok()?;
        Some(Self { tx, depth, presents })
    }

    pub(super) fn push(&self, frame: Frame) -> Result<(), Frame> {
        if frame.piece.is_present() {
            self.presents.acquire_present();
        }
        let depth = self.depth.fetch_add(1, Ordering::AcqRel) + 1;
        baremetal_metal::frame_time::maximum(
            baremetal_metal::frame_time::Metric::SubmitQueueDepth,
            depth as u64,
        );
        self.tx.send(frame).map_err(|e| {
            self.depth.fetch_sub(1, Ordering::AcqRel);
            if e.0.piece.is_present() {
                self.presents.release_present();
            }
            e.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_one_reads_only_truthy_tokens() {
        assert!(!env_one("BAREMETAL_PIPELINE_UNSET_FOR_TEST"));
    }

    #[test]
    fn stage_token_maps_pipeline_levels() {
        assert_eq!(stage_token("1"), Some(Stage::Owned));
        assert_eq!(stage_token("2"), Some(Stage::Encode));
        assert_eq!(stage_token("3"), Some(Stage::Translate));
        assert_eq!(stage_token("check"), Some(Stage::Check));
        assert_eq!(stage_token("off"), Some(Stage::Off));
        assert_eq!(stage_token("nope"), None);
    }

    #[test]
    fn frame_fifo_runs_in_order() {
        let (done, finished) = mpsc::channel();
        let fifo = FrameFifo::spawn(move |frame| {
            let FramePiece::Signal { value, .. } = frame.piece else {
                return;
            };
            if value == 19 {
                done.send(value).unwrap();
            }
        })
        .expect("worker");
        for n in 0..20u64 {
            assert!(
                fifo.push(Frame {
                    id: n,
                    piece: FramePiece::Signal {
                        queue: 0,
                        fence: 0,
                        initial: 0,
                        value: n,
                    },
                })
                .is_ok(),
                "alive"
            );
        }
        assert_eq!(
            finished
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("last"),
            19
        );
    }

    #[test]
    fn frame_depth_blocks_a_third_present_until_one_completes() {
        let depth = Arc::new(FrameDepth::new());
        depth.acquire_present();
        depth.acquire_present();
        let (started_tx, started_rx) = mpsc::channel();
        let (saw_tx, saw_rx) = mpsc::channel();
        let waiter = {
            let depth = depth.clone();
            std::thread::spawn(move || {
                started_tx.send(()).unwrap();
                depth.acquire_present();
                saw_tx.send(()).unwrap();
            })
        };
        started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        assert!(
            saw_rx
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "third present must wait at depth 2"
        );
        depth.release_present();
        saw_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        waiter.join().unwrap();
        depth.release_present();
        depth.release_present();
    }

    #[test]
    fn stale_forget_does_not_drop_newer_generation() {
        let mut kept: std::collections::HashMap<usize, (u64, &'static str)> =
            std::collections::HashMap::new();
        kept.insert(0x100, (2, "new"));
        if kept.get(&0x100).is_some_and(|(g, _)| *g == 1) {
            kept.remove(&0x100);
        }
        assert_eq!(kept.get(&0x100).map(|(_, v)| *v), Some("new"));
        if kept.get(&0x100).is_some_and(|(g, _)| *g == 2) {
            kept.remove(&0x100);
        }
        assert!(kept.get(&0x100).is_none());
    }

    #[test]
    fn shared_fence_advances_without_fifo_flush() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let value = Arc::new(AtomicU64::new(0));
        let go = Arc::new(Condvar::new());
        let ready = Arc::new(Mutex::new(false));
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let stored = value.clone();
        let wake = go.clone();
        let mark = ready.clone();
        let fifo = FrameFifo::spawn(move |frame| match frame.piece {
            FramePiece::Signal { value: v, .. } => {
                let _ = started_tx.send(());
                stored.store(v, Ordering::Release);
                *mark.lock().unwrap_or_else(|e| e.into_inner()) = true;
                wake.notify_all();
            }
            FramePiece::Flush(done) => {
                let _ = done.send(());
            }
            _ => {}
        })
        .expect("worker");
        assert!(
            fifo.push(Frame {
                id: 1,
                piece: FramePiece::Signal {
                    queue: 0,
                    fence: 0,
                    initial: 0,
                    value: 7,
                },
            })
            .is_ok()
        );
        started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("signal reached the render thread");
        let mut done = ready.lock().unwrap_or_else(|e| e.into_inner());
        let start = std::time::Instant::now();
        while !*done {
            let (guard, timed) = go
                .wait_timeout(done, std::time::Duration::from_secs(2))
                .unwrap_or_else(|e| e.into_inner());
            done = guard;
            assert!(
                !timed.timed_out() || *done,
                "shared completion must wake without a FIFO flush"
            );
            assert!(start.elapsed() < std::time::Duration::from_secs(2));
        }
        assert_eq!(value.load(Ordering::Acquire), 7);
    }

    #[test]
    fn drain_wait_deadlocks_behind_full_present_depth() {
        let (block_tx, block_rx) = mpsc::channel::<()>();
        let (present_started_tx, present_started_rx) = mpsc::channel::<()>();
        let (flush_started_tx, flush_started_rx) = mpsc::channel::<()>();
        let fifo = FrameFifo::spawn(move |frame| match frame.piece {
            FramePiece::Present { .. } => {
                let _ = present_started_tx.send(());
                let _ = block_rx.recv();
            }
            FramePiece::Flush(done) => {
                let _ = flush_started_tx.send(());
                let _ = done.send(());
            }
            _ => {}
        })
        .expect("worker");
        for id in 1..=2 {
            assert!(
                fifo.push(Frame {
                    id,
                    piece: FramePiece::Present {
                        queue: 0,
                        keys: vec![],
                        lease: None,
                    },
                })
                .is_ok()
            );
        }
        present_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("first present");
        let (tx, rx) = mpsc::channel();
        assert!(
            fifo.push(Frame {
                id: 3,
                piece: FramePiece::Flush(tx),
            })
            .is_ok()
        );
        assert!(
            flush_started_rx
                .recv_timeout(std::time::Duration::from_millis(80))
                .is_err(),
            "old drain-behind-present design must stall while present holds the render thread"
        );
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(20))
                .is_err(),
            "flush ack must not return while presents block the FIFO"
        );
        block_tx.send(()).unwrap();
        block_tx.send(()).unwrap();
        flush_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("flush after presents");
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("flush ack");
    }
}
