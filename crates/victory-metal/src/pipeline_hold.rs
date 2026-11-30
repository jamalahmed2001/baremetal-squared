//! Title-thread hold while Metal builds a pipeline (`VICTORY_TRACE_PIPELINE_HOLD=1`, #643).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// Whether a title thread is inside a Metal pipeline build / wait.
static HELD: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Compute,
    Render,
    Mesh,
}

impl Kind {
    fn index(self) -> usize {
        match self {
            Self::Compute => 0,
            Self::Render => 1,
            Self::Mesh => 2,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Render => "render",
            Self::Mesh => "mesh",
        }
    }
}

struct Totals {
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
    count: AtomicU64,
}

impl Totals {
    const ZERO: Self = Self {
        sum_ns: AtomicU64::new(0),
        max_ns: AtomicU64::new(0),
        count: AtomicU64::new(0),
    };

    fn add(&self, ns: u64) {
        self.sum_ns.fetch_add(ns, Relaxed);
        self.count.fetch_add(1, Relaxed);
        let mut cur = self.max_ns.load(Relaxed);
        while ns > cur {
            match self.max_ns.compare_exchange_weak(cur, ns, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.sum_ns.load(Relaxed),
            self.max_ns.load(Relaxed),
            self.count.load(Relaxed),
        )
    }
}

static TOTALS: [Totals; 3] = [Totals::ZERO, Totals::ZERO, Totals::ZERO];
static LAST_LOG: AtomicU64 = AtomicU64::new(0);
static ORIGIN: OnceLock<Instant> = OnceLock::new();

/// Whether `VICTORY_TRACE_PIPELINE_HOLD=1` is on (read once).
pub fn tracing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_PIPELINE_HOLD").is_some_and(|v| v == "1"))
}

/// Whether any title thread is held in a pipeline build.
#[inline]
pub fn held() -> bool {
    HELD.load(Relaxed) != 0
}

/// Marks the calling title thread as held for a pipeline build of `kind` until dropped.
pub struct Guard {
    kind: Kind,
    started: Instant,
    trace: bool,
}

impl Guard {
    pub fn enter(kind: Kind) -> Self {
        HELD.fetch_add(1, Relaxed);
        let trace = tracing();
        if trace {
            let _ = ORIGIN.set(Instant::now());
        }
        Self {
            kind,
            started: Instant::now(),
            trace,
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        HELD.fetch_sub(1, Relaxed);
        if !self.trace {
            return;
        }
        TOTALS[self.kind.index()].add(ns);
        maybe_log();
    }
}

fn maybe_log() {
    let origin = ORIGIN.get().copied().unwrap_or_else(Instant::now);
    let now_ms = origin.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
    let prev = LAST_LOG.load(Relaxed);
    if now_ms.saturating_sub(prev) < 1_000 {
        return;
    }
    if LAST_LOG
        .compare_exchange(prev, now_ms, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    log_totals(now_ms);
}

fn log_totals(t_ms: u64) {
    let fmt = |k: Kind| {
        let (sum_ns, max_ns, count) = TOTALS[k.index()].snapshot();
        format!(
            "{} sum_ms={:.1} max_ms={:.1} count={}",
            k.name(),
            sum_ns as f64 / 1e6,
            max_ns as f64 / 1e6,
            count
        )
    };
    tracing::warn!(
        "pipeline hold: t={:.1}s {} {} {}",
        t_ms as f64 / 1e3,
        fmt(Kind::Compute),
        fmt(Kind::Render),
        fmt(Kind::Mesh),
    );
}

/// Cumulative totals (sum_ns, max_ns, count) for tests and the report path.
pub fn totals(kind: Kind) -> (u64, u64, u64) {
    TOTALS[kind.index()].snapshot()
}
