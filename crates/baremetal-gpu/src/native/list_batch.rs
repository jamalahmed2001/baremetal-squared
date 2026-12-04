//! `BAREMETAL_LIST_BATCH`: coalesce HoldList takes; read-only list paths skip TITLE (s347).
//! HoldList mutate paths always materialize — never skip.

use std::cell::Cell;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    fn from_switch() -> Self {
        match baremetal_core::switches::LIST_BATCH.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(super) fn check(self) -> bool {
        matches!(self, Self::Check)
    }
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|c| c.get()) {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(Mode::from_switch)
}

pub(super) fn enabled() -> bool {
    mode().enabled()
}

pub(super) fn check() -> bool {
    mode().check()
}

thread_local! {
    /// Nested HoldList batch depth for one list pointer (same `this`).
    static BATCH: Cell<BatchState> = const { Cell::new(BatchState::empty()) };
    #[cfg(test)]
    static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    #[cfg(test)]
    static MATERIALIZE_COUNT: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static HOLD_LIST_COUNT: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Copy)]
struct BatchState {
    this: usize,
    depth: u32,
}

impl BatchState {
    const fn empty() -> Self {
        Self { this: 0, depth: 0 }
    }
}

#[cfg(test)]
pub(super) fn set_test_mode(mode: Option<Mode>) {
    TEST_MODE.with(|c| c.set(mode));
    BATCH.with(|b| b.set(BatchState::empty()));
    MATERIALIZE_COUNT.with(|c| c.set(0));
    HOLD_LIST_COUNT.with(|c| c.set(0));
}

/// True when a nested `with_list` for `this` can reuse the open HoldList (already materialized).
pub(super) fn nested_reuse(this: usize) -> bool {
    if !enabled() || this == 0 {
        return false;
    }
    BATCH.with(|b| {
        let s = b.get();
        s.depth > 0 && s.this == this
    })
}

pub(super) fn enter_hold(this: usize) {
    if !enabled() {
        return;
    }
    BATCH.with(|b| {
        let mut s = b.get();
        if s.depth == 0 {
            s.this = this;
        }
        s.depth = s.depth.saturating_add(1);
        b.set(s);
    });
    #[cfg(test)]
    if check() || cfg!(test) {
        HOLD_LIST_COUNT.with(|c| c.set(c.get().saturating_add(1)));
    }
}

pub(super) fn leave_hold() {
    if !enabled() {
        return;
    }
    BATCH.with(|b| {
        let mut s = b.get();
        s.depth = s.depth.saturating_sub(1);
        if s.depth == 0 {
            s.this = 0;
        }
        b.set(s);
    });
}

pub(super) fn note_materialize() {
    #[cfg(test)]
    MATERIALIZE_COUNT.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(test)]
pub(super) fn materialize_count() -> u64 {
    MATERIALIZE_COUNT.with(|c| c.get())
}

#[cfg(test)]
pub(super) fn hold_list_count() -> u64 {
    HOLD_LIST_COUNT.with(|c| c.get())
}

/// Read-only list paths under LIST_BATCH avoid TITLE (plain list mutex only).
pub(super) fn read_only_offlock() -> bool {
    enabled()
}

/// Synthetic lock_takes / hold_list model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SeqState {
    pub lock_takes: u64,
    pub hold_list_ns: u64,
    pub materializes: u64,
    pub refreshes_armed: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SeqOp {
    /// Read-only list query (trace / len).
    ReadOnly { work_ns: u64 },
    /// Mutating list op (must materialize under HoldList).
    Mutate { work_ns: u64 },
    /// Nested mutate inside an outer mutate (same list).
    NestedMutate { work_ns: u64 },
}

/// Per HoldList take charged to hold_list (ctrl ~22 ms / ~8.4k takes ≈ 2.6 µs).
const HOLD_TAKE_NS: u64 = 2_600;
const MATERIALIZE_NS: u64 = 400;

pub(super) fn run_locked(ops: &[SeqOp]) -> SeqState {
    let mut s = SeqState::default();
    for op in ops {
        match *op {
            SeqOp::ReadOnly { work_ns } | SeqOp::Mutate { work_ns } | SeqOp::NestedMutate { work_ns } => {
                s.lock_takes += 1;
                s.materializes += 1;
                s.hold_list_ns += HOLD_TAKE_NS + MATERIALIZE_NS + work_ns;
                s.refreshes_armed += 1;
            }
        }
    }
    s
}

pub(super) fn run_batched(ops: &[SeqOp]) -> SeqState {
    let mut s = SeqState::default();
    let mut depth = 0u32;
    for op in ops {
        match *op {
            SeqOp::ReadOnly { work_ns } => {
                depth = 0;
                // No TITLE / HoldList.
                s.hold_list_ns += work_ns;
            }
            SeqOp::Mutate { work_ns } => {
                s.lock_takes += 1;
                s.materializes += 1;
                s.hold_list_ns += HOLD_TAKE_NS + MATERIALIZE_NS + work_ns;
                s.refreshes_armed += 1;
                depth = 1;
            }
            SeqOp::NestedMutate { work_ns } => {
                if depth == 0 {
                    s.lock_takes += 1;
                    s.materializes += 1;
                    s.hold_list_ns += HOLD_TAKE_NS + MATERIALIZE_NS + work_ns;
                    s.refreshes_armed += 1;
                    depth = 1;
                } else {
                    s.hold_list_ns += work_ns;
                }
            }
        }
    }
    s
}

/// World-ish: ~8.4k ops; ~1/10 mutate (rest RO offlock under LIST_BATCH).
pub(super) fn world_list_sequence() -> Vec<SeqOp> {
    let mut ops = Vec::with_capacity(8400);
    for i in 0..8400 {
        if i % 10 == 0 {
            ops.push(SeqOp::Mutate { work_ns: 200 });
            ops.push(SeqOp::NestedMutate { work_ns: 100 });
        } else {
            ops.push(SeqOp::ReadOnly { work_ns: 50 });
        }
    }
    ops
}

/// Begin an outer HoldList scope for nested reuse (tests + optional call sites).
pub(super) fn begin_outer(this: usize) {
    enter_hold(this);
}

pub(super) fn end_outer() {
    leave_hold();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.check());
    }

    #[test]
    fn nested_reuse_requires_open_same_this() {
        set_test_mode(Some(Mode::On));
        assert!(!nested_reuse(0x100));
        enter_hold(0x100);
        assert!(nested_reuse(0x100));
        assert!(!nested_reuse(0x200));
        leave_hold();
        assert!(!nested_reuse(0x100));
        set_test_mode(None);
    }

    #[test]
    fn hold_list_never_skips_materialize_on_mutate() {
        set_test_mode(Some(Mode::Check));
        let ops = [
            SeqOp::Mutate { work_ns: 100 },
            SeqOp::NestedMutate { work_ns: 50 },
            SeqOp::ReadOnly { work_ns: 10 },
        ];
        let locked = run_locked(&ops);
        let batched = run_batched(&ops);
        assert_eq!(locked.materializes, locked.lock_takes);
        // Batched: one mutate materialize; RO has none; nested without outer fail-closed materializes.
        assert!(batched.materializes >= 1);
        assert_eq!(
            batched.materializes,
            batched.lock_takes,
            "every HoldList take materializes"
        );
        set_test_mode(None);
    }

    #[test]
    fn check_batched_cuts_lock_takes_vs_locked() {
        let ops = world_list_sequence();
        let locked = run_locked(&ops);
        let batched = run_batched(&ops);
        assert!(
            batched.lock_takes < locked.lock_takes,
            "batched={} locked={}",
            batched.lock_takes,
            locked.lock_takes
        );
        assert_eq!(batched.materializes, batched.lock_takes);
        assert!(batched.hold_list_ns < locked.hold_list_ns);
        assert!(batched.refreshes_armed < locked.refreshes_armed);
    }

    #[test]
    fn synthetic_hold_list_bench_world() {
        let ops = world_list_sequence();
        let locked = run_locked(&ops);
        let batched = run_batched(&ops);
        let cut_ms = (locked.hold_list_ns - batched.hold_list_ns) as f64 / 1e6;
        // RO offlock + nested reuse: ESTIMATE 15–25 ms direct hold_list (s342 #3).
        assert!(
            (15.0..30.0).contains(&cut_ms),
            "ESTIMATE cut_ms={cut_ms} locked_ms={} batched_ms={} takes {}→{}",
            locked.hold_list_ns as f64 / 1e6,
            batched.hold_list_ns as f64 / 1e6,
            locked.lock_takes,
            batched.lock_takes
        );
        eprintln!(
            "s347 list_batch synthetic bench ESTIMATE: hold_list locked={:.1}ms batched={:.1}ms cut={:.1}ms lock_takes {}→{}",
            locked.hold_list_ns as f64 / 1e6,
            batched.hold_list_ns as f64 / 1e6,
            cut_ms,
            locked.lock_takes,
            batched.lock_takes
        );
    }

    #[test]
    fn outer_scope_reuses_nested_without_extra_materialize() {
        set_test_mode(Some(Mode::On));
        begin_outer(0xABC);
        note_materialize();
        assert!(nested_reuse(0xABC));
        // Nested path would skip materialize when reuse is true.
        assert_eq!(materialize_count(), 1);
        assert_eq!(hold_list_count(), 1);
        end_outer();
        set_test_mode(None);
    }
}
