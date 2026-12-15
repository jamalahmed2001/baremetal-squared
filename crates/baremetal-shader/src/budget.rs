//! A translation's work guard.
//!
//! A host that cannot wait for a runaway translation sets a budget
//! ([`set_translation_budget`], the Metal backend does): each outermost
//! translation (`emit`'s `contain_translation`) then runs against a
//! wall-clock deadline. The translator's busiest steps call [`tick`] (an
//! instruction made, a structure node made, a liveness step, one lowered
//! instruction); every [`TICKS_PER_CHECK`] ticks it reads the clock, and past
//! the deadline, or once [`cancel_translations`] was called, or at
//! [`MAX_INSTS`] instructions in a module, or before one table of more than
//! [`MAX_ALLOC_BYTES`] is built, it unwinds with [`Exceeded`]
//! (`resume_unwind`: no panic hook runs, nothing is reported as a crash).
//! Unwinding frees everything the attempt built.
//!
//! The outermost translation then tries once more with the optional clean-up
//! passes off ([`degraded`]): the same program, less optimised. When that
//! attempt runs out too, the translation fails with `ShaderError::Budget`.
//!
//! What a host keeps of such a translation ([`observe`] tells it):
//! - a degraded result is never kept as the full-quality translation of its
//!   program. The host may keep it apart (the Metal backend's disk caches do,
//!   under a key of their own) and use it only while a budget is set and no
//!   full-quality entry exists: a repeated boot under the budget is fast, a
//!   boot without one (`BAREMETAL_SHADER_BUDGET_MS=0`, an offline warm)
//!   translates in full and its entry wins from then on;
//! - a translation stopped (past its budget twice, or cancelled) failed for
//!   now, not for good: nothing about it is kept beyond the process.
//!
//! Without a budget (the default: tests, offline tools) nothing changes but
//! the instruction and table caps and [`cancel_translations`]; outside a
//! translation [`tick`] is one thread-local read.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The unwind payload of a translation past its budget.
pub(crate) struct Exceeded;

/// Ticks between clock reads.
pub(crate) const TICKS_PER_CHECK: u32 = 1024;
/// Instructions one module may hold in a guarded translation (no title
/// program comes near: a few hundred thousand at most).
pub(crate) const MAX_INSTS: usize = 1 << 24;
/// The bytes of one analysis table (a liveness matrix, a conflict graph) a
/// guarded translation may build: ordinary programs need a few megabytes.
pub(crate) const MAX_ALLOC_BYTES: usize = 512 << 20;
/// The deadline of a translation without a budget.
const NO_LIMIT: Duration = Duration::from_secs(365 * 24 * 3600);

/// The budget in milliseconds (0: none).
static LIMIT_MS: AtomicU64 = AtomicU64::new(0);
/// Set once by [`cancel_translations`]: every budgeted translation stops.
static CANCELLED: AtomicBool = AtomicBool::new(false);
/// Translations that ran past their budget, and of those how many the
/// degraded attempt saved.
static EXCEEDED: AtomicU64 = AtomicU64::new(0);
static DEGRADED: AtomicU64 = AtomicU64::new(0);
/// Optional analysis passes soft-skipped because a table would exceed [`MAX_ALLOC_BYTES`].
static SOFT_SKIPPED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    static TICKS: Cell<u32> = const { Cell::new(0) };
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static DEGRADED_NOW: Cell<bool> = const { Cell::new(false) };
    static LAST: Cell<Attempt> = const { Cell::new(Attempt::Full) };
    static SEEN: Cell<Observed> = const { Cell::new(Observed { degraded: false, stopped: false, soft_skips: 0 }) };
    static FORM: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_LIMIT: Cell<Option<Option<Duration>>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_CANCELLED: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static TEST_MAX_ALLOC_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
    #[cfg(test)]
    static THREAD_SOFT_SKIPPED: Cell<u64> = const { Cell::new(0) };
}

/// How the last outermost translation on this thread ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attempt {
    /// Within its budget (or none).
    Full,
    /// Past its budget, then translated with the optional passes off (what
    /// that attempt returned, a translation or an error, is the result).
    Degraded,
    /// Past its budget twice: failed.
    Exceeded,
}

/// What the outermost translations inside one [`observe`] came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    /// One returned the result of its degraded attempt.
    pub degraded: bool,
    /// One was stopped (past its budget twice, or cancelled), or its degraded
    /// attempt failed: whatever it returned says nothing for good.
    pub stopped: bool,
    /// Optional analysis passes soft-skipped due to [`MAX_ALLOC_BYTES`] during
    /// this [`observe`] scope.
    pub soft_skips: u64,
}

impl Observed {
    /// Every translation ran in full: the result is the program's
    /// full-quality translation (or its error, for good).
    pub fn full(self) -> bool {
        !self.degraded && !self.stopped
    }
}

/// Runs `f` and says what the outermost translations it made on this thread
/// came to (see the module's documentation for what a host keeps of them).
/// Nested ones also report to the enclosing one.
pub fn observe<R>(f: impl FnOnce() -> R) -> (R, Observed) {
    struct Restore(Observed);
    impl Drop for Restore {
        fn drop(&mut self) {
            let mine = SEEN.get();
            SEEN.set(Observed {
                degraded: self.0.degraded || mine.degraded,
                stopped: self.0.stopped || mine.stopped,
                soft_skips: self.0.soft_skips.saturating_add(mine.soft_skips),
            });
        }
    }
    let restore = Restore(SEEN.replace(Observed::default()));
    let r = f();
    let seen = SEEN.get();
    drop(restore);
    (r, seen)
}

fn saw(degraded: bool, stopped: bool) {
    let seen = SEEN.get();
    SEEN.set(Observed {
        degraded: seen.degraded || degraded,
        stopped: seen.stopped || stopped,
        soft_skips: seen.soft_skips,
    });
}

/// Sets the budget of each outermost translation (`None` or zero: none).
pub fn set_translation_budget(limit: Option<Duration>) {
    let ms = limit.map_or(0, |l| u64::try_from(l.as_millis()).unwrap_or(u64::MAX));
    LIMIT_MS.store(ms, Ordering::Relaxed);
}

/// See [`set_translation_budget`].
pub fn translation_budget() -> Option<Duration> {
    #[cfg(test)]
    if let Some(limit) = TEST_LIMIT.get() {
        return limit;
    }
    match LIMIT_MS.load(Ordering::Relaxed) {
        0 => None,
        ms => Some(Duration::from_millis(ms)),
    }
}

/// Stops every budgeted translation at its next clock read, for good (host
/// shutdown: no worker is left translating a runaway program).
pub fn cancel_translations() {
    CANCELLED.store(true, Ordering::Relaxed);
}

/// Whether [`cancel_translations`] was called.
pub fn translations_cancelled() -> bool {
    #[cfg(test)]
    if TEST_CANCELLED.get() {
        return true;
    }
    CANCELLED.load(Ordering::Relaxed)
}

/// Translations past their budget so far, and how many of those the degraded
/// attempt translated.
pub fn budget_counts() -> (u64, u64) {
    (EXCEEDED.load(Ordering::Relaxed), DEGRADED.load(Ordering::Relaxed))
}

/// Optional analysis passes soft-skipped so far because a table would have
/// exceeded [`MAX_ALLOC_BYTES`].
pub fn budget_soft_skips() -> u64 {
    SOFT_SKIPPED.load(Ordering::Relaxed)
}

/// Notes that an optional analysis pass was soft-skipped due to [`MAX_ALLOC_BYTES`].
#[inline]
pub(crate) fn note_pass_skipped() {
    SOFT_SKIPPED.fetch_add(1, Ordering::Relaxed);
    let seen = SEEN.get();
    SEEN.set(Observed { soft_skips: seen.soft_skips.saturating_add(1), ..seen });
    #[cfg(test)]
    THREAD_SOFT_SKIPPED.set(THREAD_SOFT_SKIPPED.get() + 1);
}

/// How the last outermost translation on this thread ended.
pub fn last_attempt() -> Attempt {
    LAST.get()
}

/// [`last_attempt`], forgotten ([`Attempt::Full`] until the next translation
/// says otherwise): for a caller that may also hit a cache.
pub fn take_last_attempt() -> Attempt {
    LAST.replace(Attempt::Full)
}

/// Whether the current attempt runs with the optional clean-up passes off.
pub(crate) fn degraded() -> bool {
    DEGRADED_NOW.get()
}

/// Whether a translation is already running on this thread (an inner
/// `contain_translation`).
pub(crate) fn nested() -> bool {
    DEPTH.get() > 0
}

/// One unit of translation work (see the module's documentation).
#[inline]
pub(crate) fn tick() {
    let Some(deadline) = DEADLINE.get() else { return };
    let n = TICKS.get().wrapping_add(1);
    TICKS.set(n);
    if n.is_multiple_of(TICKS_PER_CHECK) && (translations_cancelled() || Instant::now() >= deadline) {
        exceed();
    }
}

/// [`tick`] before one more instruction goes into a module that holds
/// `insts`: at [`MAX_INSTS`] it is not appended (nor the vector grown).
#[inline]
pub(crate) fn tick_insts(insts: usize) {
    if insts >= MAX_INSTS && DEADLINE.get().is_some() {
        exceed();
    }
    tick();
}

#[inline]
fn max_alloc_bytes() -> usize {
    #[cfg(test)]
    if let Some(limit) = TEST_MAX_ALLOC_BYTES.get() {
        return limit;
    }
    MAX_ALLOC_BYTES
}

/// Whether a table of `bytes` fits within [`MAX_ALLOC_BYTES`] (or this thread
/// is not inside a guarded translation).
#[inline]
pub(crate) fn fits_alloc_bytes(bytes: usize) -> bool {
    bytes <= max_alloc_bytes() || DEADLINE.get().is_none()
}

/// Before a table of `bytes` is built (or grown to them): past
/// [`MAX_ALLOC_BYTES`] a guarded translation stops instead.
#[inline]
pub(crate) fn check_alloc_bytes(bytes: usize) {
    if !fits_alloc_bytes(bytes) {
        exceed();
    }
}

/// Reads the clock now (between passes).
pub(crate) fn check() {
    if let Some(deadline) = DEADLINE.get()
        && (translations_cancelled() || Instant::now() >= deadline)
    {
        exceed();
    }
}

#[cold]
fn exceed() -> ! {
    // (no deadline while unwinding: a drop that ticks must not unwind again)
    DEADLINE.set(None);
    std::panic::resume_unwind(Box::new(Exceeded))
}

/// What one attempt came to.
pub(crate) enum Outcome<R> {
    Done(R),
    Panicked(Box<dyn std::any::Any + Send>),
    Exceeded,
}

/// The state of one attempt on this thread, restored when it ends.
struct Scope {
    deadline: Option<Instant>,
    degraded: bool,
}

impl Scope {
    fn enter(limit: Option<Duration>, degraded: bool) -> Self {
        let scope = Self { deadline: DEADLINE.get(), degraded: DEGRADED_NOW.get() };
        DEPTH.set(DEPTH.get() + 1);
        // (without a budget, a deadline nobody meets: cancellation still stops it)
        DEADLINE.set(Instant::now().checked_add(limit.unwrap_or(NO_LIMIT)));
        TICKS.set(0);
        DEGRADED_NOW.set(degraded);
        scope
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
        DEADLINE.set(self.deadline);
        DEGRADED_NOW.set(self.degraded);
    }
}

/// Runs `f` as one outermost attempt within `limit`, the optional passes off
/// when `degraded`.
fn attempt<R>(limit: Option<Duration>, degraded: bool, f: impl FnOnce() -> R + std::panic::UnwindSafe) -> Outcome<R> {
    let _scope = Scope::enter(limit, degraded);
    match std::panic::catch_unwind(f) {
        Ok(r) => Outcome::Done(r),
        Err(payload) if payload.is::<Exceeded>() => Outcome::Exceeded,
        Err(payload) => Outcome::Panicked(payload),
    }
}

/// Runs a translation `f` under the budget: as it is, then, past the budget,
/// once more degraded ([`degraded`]). Inside another translation it only
/// catches panics; a budget unwind goes on to the outermost one.
pub(crate) fn guarded<T, E>(
    f: impl Fn() -> Result<T, E> + std::panic::RefUnwindSafe,
) -> Outcome<Result<T, E>> {
    if nested() {
        return match std::panic::catch_unwind(&f) {
            Ok(r) => Outcome::Done(r),
            Err(payload) if payload.is::<Exceeded>() => std::panic::resume_unwind(payload),
            Err(payload) => Outcome::Panicked(payload),
        };
    }
    if let Some(degraded) = FORM.get() {
        // One attempt in the form asked for, with no deadline ([`with_form`]); counted in
        // neither [`budget_counts`] total.
        let outcome = attempt(None, degraded, &f);
        // As the budgeted attempts report: a stop says nothing for good, nor does a degraded
        // attempt that failed.
        let exceeded = matches!(&outcome, Outcome::Exceeded);
        let made = matches!(&outcome, Outcome::Done(Ok(_)));
        LAST.set(if exceeded {
            Attempt::Exceeded
        } else if degraded {
            Attempt::Degraded
        } else {
            Attempt::Full
        });
        saw(degraded && !exceeded, exceeded || (degraded && !made));
        return outcome;
    }
    let limit = translation_budget().filter(|l| !l.is_zero());
    let first = attempt(limit, false, &f);
    let outcome = match first {
        Outcome::Exceeded if !translations_cancelled() => {
            EXCEEDED.fetch_add(1, Ordering::Relaxed);
            let second = attempt(limit, true, &f);
            match &second {
                // (only a translation the degraded attempt made counts as rescued)
                Outcome::Done(Ok(_)) => {
                    DEGRADED.fetch_add(1, Ordering::Relaxed);
                    LAST.set(Attempt::Degraded);
                    saw(true, false);
                }
                Outcome::Done(Err(_)) | Outcome::Panicked(_) => {
                    LAST.set(Attempt::Degraded);
                    saw(true, true);
                }
                Outcome::Exceeded => {
                    LAST.set(Attempt::Exceeded);
                    saw(false, true);
                }
            }
            return second;
        }
        other => other,
    };
    let stopped = matches!(outcome, Outcome::Exceeded);
    LAST.set(if stopped { Attempt::Exceeded } else { Attempt::Full });
    saw(false, stopped);
    outcome
}

/// Runs `f` with each outermost translation it makes on this thread as one attempt with no
/// deadline (a cancellation still stops it), its optional passes off exactly when `degraded`.
/// The direct MSL printer reprints a program in the other form this way when its reprint
/// under the budget did not end as the DXIL the host holds (`msl::kernel_for_program`): a
/// degraded translation the host kept, or a full one (made without a budget) the budget
/// degraded on the reprint.
pub(crate) fn with_form<R>(degraded: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORM.set(self.0);
        }
    }
    let _restore = Restore(FORM.replace(Some(degraded)));
    f()
}

#[cfg(test)]
pub(crate) fn with_test_limit<R>(limit: Option<Duration>, f: impl FnOnce() -> R) -> R {
    let was = TEST_LIMIT.replace(Some(limit));
    let r = f();
    TEST_LIMIT.set(was);
    r
}

/// Runs `f` on this thread as a degraded attempt does ([`degraded`]: optional work off).
#[cfg(test)]
pub(crate) fn with_test_degraded<R>(f: impl FnOnce() -> R) -> R {
    let was = DEGRADED_NOW.replace(true);
    let r = f();
    DEGRADED_NOW.set(was);
    r
}

/// Runs `f` on this thread with a custom per-table allocation cap (in bytes)
/// for [`fits_alloc_bytes`] and [`check_alloc_bytes`].
#[cfg(test)]
pub(crate) fn with_test_max_alloc_bytes<R>(limit: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_MAX_ALLOC_BYTES.set(self.0);
        }
    }
    let _restore = Restore(TEST_MAX_ALLOC_BYTES.replace(limit));
    f()
}

/// Soft-skipped optional passes recorded on this thread (for parallel tests).
#[cfg(test)]
pub(crate) fn thread_soft_skips() -> u64 {
    THREAD_SOFT_SKIPPED.get()
}

/// Resets this thread's soft-skip counter (for parallel tests).
#[cfg(test)]
pub(crate) fn reset_thread_soft_skips() {
    THREAD_SOFT_SKIPPED.set(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    type Made<T> = Result<T, ()>;

    #[test]
    fn cancelling_stops_a_translation_without_a_budget_and_does_not_retry() {
        with_test_limit(None, || {
            let (done, seen) = observe(|| {
                guarded(|| -> Made<()> {
                    TEST_CANCELLED.set(true);
                    loop {
                        tick();
                    }
                })
            });
            TEST_CANCELLED.set(false);
            assert!(matches!(done, Outcome::Exceeded));
            assert_eq!(seen, Observed { degraded: false, stopped: true, soft_skips: 0 });
            assert_eq!(take_last_attempt(), Attempt::Exceeded);
            assert_eq!(last_attempt(), Attempt::Full);
        });
    }

    /// A runaway: ticks for ever unless it is degraded, then 11 times.
    fn runaway() -> Made<u64> {
        let mut ticks = 0u64;
        loop {
            tick();
            ticks += 1;
            if degraded() && ticks > 10 {
                return Ok(ticks);
            }
        }
    }

    /// A reprint in a form asked for ([`with_form`]): one attempt in that form, with no
    /// deadline under a budget, counted in neither total; the form ends with it.
    #[test]
    fn a_form_asked_for_is_one_attempt_without_a_deadline() {
        with_test_limit(Some(Duration::from_millis(1)), || {
            let (done, seen) = observe(|| {
                with_form(true, || {
                    guarded(|| {
                        assert!(degraded());
                        // (past the 1 ms budget: no deadline stops it)
                        std::thread::sleep(Duration::from_millis(5));
                        for _ in 0..4 * TICKS_PER_CHECK {
                            tick();
                        }
                        Made::Ok(3)
                    })
                })
            });
            assert!(matches!(done, Outcome::Done(Ok(3))));
            assert_eq!(seen, Observed { degraded: true, stopped: false, soft_skips: 0 });
            assert_eq!(last_attempt(), Attempt::Degraded);
            let (done, seen) = observe(|| {
                with_form(false, || guarded(|| {
                    assert!(!degraded());
                    std::thread::sleep(Duration::from_millis(5));
                    for _ in 0..4 * TICKS_PER_CHECK {
                        tick();
                    }
                    Made::Ok(4)
                }))
            });
            assert!(matches!(done, Outcome::Done(Ok(4))));
            assert!(seen.full());
            assert_eq!(last_attempt(), Attempt::Full);
            assert!(FORM.get().is_none() && !degraded() && !nested());
        });
    }

    #[test]
    fn without_a_budget_nothing_changes() {
        with_test_limit(None, || {
            let (done, seen) = observe(|| {
                guarded(|| {
                    for _ in 0..10 * TICKS_PER_CHECK {
                        tick();
                    }
                    assert!(!degraded());
                    Made::Ok(7)
                })
            });
            assert!(matches!(done, Outcome::Done(Ok(7))));
            assert!(seen.full());
            assert_eq!(last_attempt(), Attempt::Full);
        });
    }

    #[test]
    fn a_runaway_is_stopped_and_translated_again_degraded() {
        with_test_limit(Some(Duration::from_millis(50)), || {
            let start = Instant::now();
            let (_, rescued) = budget_counts();
            let (done, seen) = observe(|| guarded(runaway));
            assert!(matches!(done, Outcome::Done(Ok(11))));
            assert_eq!(seen, Observed { degraded: true, stopped: false, soft_skips: 0 });
            assert_eq!(last_attempt(), Attempt::Degraded);
            assert!(budget_counts().1 > rescued);
            assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
            // (the deadline and the degraded mode end with the translation)
            assert!(!degraded() && !nested());
            assert!(DEADLINE.get().is_none());
        });
    }

    /// A degraded attempt that fails is not a rescue, and its error says
    /// nothing for good (the full translation never finished).
    #[test]
    fn a_failed_degraded_attempt_is_not_counted_as_rescued() {
        with_test_limit(Some(Duration::from_millis(20)), || {
            // (other tests run in parallel and may add rescues: none of them is this one's)
            let (done, seen) = observe(|| {
                guarded(|| -> Made<u32> {
                    if degraded() {
                        return Err(());
                    }
                    loop {
                        tick();
                    }
                })
            });
            assert!(matches!(done, Outcome::Done(Err(()))));
            assert_eq!(seen, Observed { degraded: true, stopped: true, soft_skips: 0 });
            assert!(!seen.full());
            assert_eq!(last_attempt(), Attempt::Degraded);
        });
    }

    #[test]
    fn a_runaway_even_degraded_fails_in_bounded_time() {
        with_test_limit(Some(Duration::from_millis(20)), || {
            let start = Instant::now();
            let (done, seen) = observe(|| guarded(|| -> Made<()> { loop { tick(); } }));
            assert!(matches!(done, Outcome::Exceeded));
            assert_eq!(seen, Observed { degraded: false, stopped: true, soft_skips: 0 });
            assert_eq!(last_attempt(), Attempt::Exceeded);
            assert!(start.elapsed() < Duration::from_secs(5));
        });
    }

    #[test]
    fn a_module_at_its_instruction_cap_is_a_runaway() {
        with_test_limit(Some(Duration::from_secs(3600)), || {
            // (`MAX_INSTS` held: the next instruction is not appended)
            let done = guarded(|| {
                tick_insts(if degraded() { MAX_INSTS - 1 } else { MAX_INSTS });
                Made::Ok(())
            });
            assert!(matches!(done, Outcome::Done(Ok(()))));
            assert_eq!(last_attempt(), Attempt::Degraded);
            let full = guarded(|| {
                tick_insts(MAX_INSTS);
                Made::Ok(())
            });
            assert!(matches!(full, Outcome::Exceeded));
        });
    }

    #[test]
    fn a_table_past_its_byte_cap_is_a_runaway() {
        with_test_limit(None, || {
            let done = guarded(|| {
                check_alloc_bytes(if degraded() { MAX_ALLOC_BYTES } else { MAX_ALLOC_BYTES + 1 });
                Made::Ok(())
            });
            assert!(matches!(done, Outcome::Done(Ok(()))));
            assert_eq!(last_attempt(), Attempt::Degraded);
        });
        // (outside a translation nothing is stopped)
        check_alloc_bytes(usize::MAX);
    }

    #[test]
    fn an_inner_translation_passes_the_budget_unwind_on() {
        with_test_limit(Some(Duration::from_millis(20)), || {
            let (done, seen) = observe(|| {
                guarded(|| {
                    let (inner, _) = observe(|| {
                        guarded(|| {
                            if !degraded() {
                                loop {
                                    tick();
                                }
                            }
                            Made::Ok(1)
                        })
                    });
                    match inner {
                        Outcome::Done(Ok(n)) => Made::Ok(n + 1),
                        _ => Made::Ok(0),
                    }
                })
            });
            assert!(matches!(done, Outcome::Done(Ok(2))));
            assert_eq!(seen, Observed { degraded: true, stopped: false, soft_skips: 0 });
        });
    }

    #[test]
    fn panics_stay_panics() {
        with_test_limit(Some(Duration::from_secs(3600)), || {
            let done = guarded(|| -> Made<u32> { panic!("ordinary") });
            assert!(matches!(done, Outcome::Panicked(_)));
            assert_eq!(last_attempt(), Attempt::Full);
        });
    }

    #[test]
    fn observe_tracks_soft_skips_per_scope_and_nests() {
        let ((), outer) = observe(|| {
            note_pass_skipped();
            let ((), inner) = observe(|| {
                note_pass_skipped();
                note_pass_skipped();
            });
            assert!(inner.full());
            assert_eq!(inner.soft_skips, 2);
        });
        assert!(outer.full());
        assert_eq!(outer.soft_skips, 3);
    }
}
