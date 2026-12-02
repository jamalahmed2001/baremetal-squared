//! `VICTORY_FILL_ORDER=before-signal|check|check-strict` — title signals after fills.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillOrder {
    Off,
    BeforeSignal,
    Check,
    CheckStrict,
}

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<FillOrder>> = const { std::cell::Cell::new(None) };
}

fn parse(raw: &str) -> FillOrder {
    match raw.trim() {
        "before-signal" => FillOrder::BeforeSignal,
        "check" => FillOrder::Check,
        "check-strict" => FillOrder::CheckStrict,
        _ => FillOrder::Off,
    }
}

pub fn mode() -> FillOrder {
    #[cfg(test)]
    if let Some(m) = FORCE.with(|c| c.get()) {
        return m;
    }
    static MODE: OnceLock<FillOrder> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_FILL_ORDER") {
        Ok(v) => parse(&v),
        Err(_) => FillOrder::Off,
    })
}

pub fn before_signal() -> bool {
    mode() == FillOrder::BeforeSignal
}

pub fn checking() -> bool {
    matches!(mode(), FillOrder::Check | FillOrder::CheckStrict)
}

static SIGNAL_WHILE_OWED: AtomicU64 = AtomicU64::new(0);

pub fn signal_while_owed_count() -> u64 {
    SIGNAL_WHILE_OWED.load(Ordering::Relaxed)
}

pub fn note_signal_while_owed(site: &'static str, work_id: u64, owed: usize) {
    if owed == 0 || !checking() {
        return;
    }
    SIGNAL_WHILE_OWED.fetch_add(1, Ordering::Relaxed);
    tracing::warn!(
        site,
        work_id,
        owed,
        "fill-order check: title-visible signal while fills still owed"
    );
    if mode() == FillOrder::CheckStrict {
        panic!(
            "VICTORY_FILL_ORDER=check-strict: signal while {owed} fills owed at {site} work={work_id}"
        );
    }
}

#[cfg(test)]
pub fn force(mode: FillOrder) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    FORCE.with(|c| c.set(Some(mode)));
    SIGNAL_WHILE_OWED.store(0, Ordering::Relaxed);
    Guard
}
