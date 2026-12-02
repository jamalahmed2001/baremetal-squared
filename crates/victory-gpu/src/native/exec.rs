//! `VICTORY_EXEC`: per-title-queue execute without TITLE across pump/Metal.
//! `=parallel` pumps queues concurrently (step 3); `=check` fail-closes unfenced shared touches.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use super::title::Title;
use victory_metal::metal::Metal;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    Parallel,
}

thread_local! {
    static OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
    static CURRENT_QUEUE: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) fn mode() -> Mode {
    if let Some(m) = OVERRIDE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_EXEC").ok().as_deref().map(str::trim) {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("parallel" | "1") => Mode::Parallel,
            Some(_) => Mode::Parallel,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "VICTORY_EXEC: per-queue pending FIFOs; parallel multi-queue replay; check fail-closes unfenced shared touches"
            );
        }
        m
    })
}

pub(crate) fn parallel() -> bool {
    matches!(mode(), Mode::Parallel)
}

pub(crate) fn checking() -> bool {
    matches!(mode(), Mode::Check)
}

#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    let prev = OVERRIDE.replace(Some(m));
    let r = f();
    OVERRIDE.set(prev);
    r
}

/// Mutable sites. Per-queue encode_replay is not listed (sharded by CURRENT_QUEUE).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Site {
    /// Descriptor remirror / heap entry table for this heap start (`host.rs` remirror / heaps).
    RemirrorHeap(u64),
    /// Backend residency set commits (`host.rs` make_resident / Metal heap sets).
    Residency,
}

thread_local! {
    static CHECK_QUEUE: Cell<Option<usize>> = const { Cell::new(None) };
}

static CHECK_ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TOUCHES: Cell<Option<*mut HashMap<usize, HashSet<Site>>>> = const { Cell::new(None) };
    static FENCED: Cell<*mut HashSet<(usize, usize)>> = const { Cell::new(std::ptr::null_mut()) };
}

static CONFLICTS: AtomicU64 = AtomicU64::new(0);
static PUMPS_RELEASED: AtomicU64 = AtomicU64::new(0);
static ACTIVE_ENCODES: AtomicU32 = AtomicU32::new(0);
static MAX_CONCURRENT: AtomicUsize = AtomicUsize::new(0);
static RESIDENCY_BUSY: AtomicBool = AtomicBool::new(false);

/// Coarse slots to keep order on the same remirror heap without a process mutex.
static HEAP_BUSY: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];
static QUEUE_BUSY: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];

fn heap_slot(start: u64) -> usize {
    (start as usize).wrapping_mul(0x9E3779B1) % HEAP_BUSY.len()
}

fn queue_slot(queue: usize) -> usize {
    queue.wrapping_mul(0x9E3779B1) % QUEUE_BUSY.len()
}

pub(crate) fn note_check_queue(queue: usize) {
    CURRENT_QUEUE.set(Some(queue));
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    CHECK_QUEUE.set(Some(queue));
}

pub(crate) fn note_remirror_heaps(starts: &[u64]) {
    for &s in starts {
        touch(Site::RemirrorHeap(s));
    }
}

pub(crate) fn note_residency() {
    touch(Site::Residency);
}

pub(crate) fn clear_check_queue() {
    CHECK_QUEUE.set(None);
    CURRENT_QUEUE.set(None);
}

pub(crate) fn touch(site: Site) {
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    let Some(q) = CHECK_QUEUE.get() else { return };
    TOUCHES.with(|cell| {
        let Some(ptr) = cell.get() else { return };
        // SAFETY: pointer live only for `check_around_pump` on this thread.
        let map = unsafe { &mut *ptr };
        map.entry(q).or_default().insert(site);
    });
}

pub(crate) fn note_fence_edge(producer: usize, waiter: usize) {
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) || producer == waiter {
        return;
    }
    let ptr = FENCED.get();
    if ptr.is_null() {
        return;
    }
    // SAFETY: pointer live only for `check_around_pump` on this thread.
    unsafe { (*ptr).insert((producer, waiter)) };
}

fn ordered(fenced: &HashSet<(usize, usize)>, a: usize, b: usize) -> bool {
    fenced.contains(&(a, b)) || fenced.contains(&(b, a))
}

fn report_conflicts(
    touches: &HashMap<usize, HashSet<Site>>,
    fenced: &HashSet<(usize, usize)>,
) -> u64 {
    let queues: Vec<usize> = touches.keys().copied().collect();
    let mut n = 0u64;
    for i in 0..queues.len() {
        for j in (i + 1)..queues.len() {
            let a = queues[i];
            let b = queues[j];
            if ordered(fenced, a, b) {
                continue;
            }
            let Some(sa) = touches.get(&a) else { continue };
            let Some(sb) = touches.get(&b) else { continue };
            for site in sa.intersection(sb) {
                n += 1;
                CONFLICTS.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    queue_a = a,
                    queue_b = b,
                    ?site,
                    "VICTORY_EXEC=check conflict: two queues touched the same mutable state without a title fence"
                );
            }
        }
    }
    n
}

pub(crate) fn check_around_pump(pump: impl FnOnce()) -> u64 {
    let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
    let mut fenced: HashSet<(usize, usize)> = HashSet::new();
    CHECK_ON.store(true, Ordering::Release);
    TOUCHES.set(Some((&mut touches) as *mut _));
    FENCED.set((&mut fenced) as *mut _);
    pump();
    FENCED.set(std::ptr::null_mut());
    TOUCHES.set(None);
    CHECK_ON.store(false, Ordering::Release);
    clear_check_queue();
    let n = report_conflicts(&touches, &fenced);
    if n > 0 {
        panic!(
            "VICTORY_EXEC=check: {n} unfenced shared mutable touch(es) between title queues (fail closed)"
        );
    }
    n
}

/// Keep order on the same remirror heap(s) only (task: order exactly the shared thing).
pub(crate) fn with_remirror_order<R>(starts: &[u64], f: impl FnOnce() -> R) -> R {
    let mut slots: Vec<usize> = starts.iter().map(|s| heap_slot(*s)).collect();
    slots.sort_unstable();
    slots.dedup();
    for &s in &slots {
        while HEAP_BUSY[s].swap(true, Ordering::AcqRel) {
            std::thread::yield_now();
        }
    }
    let r = f();
    for &s in slots.iter().rev() {
        HEAP_BUSY[s].store(false, Ordering::Release);
    }
    r
}

/// Keep order on residency set commits only.
pub(crate) fn with_residency_order<R>(f: impl FnOnce() -> R) -> R {
    note_residency();
    while RESIDENCY_BUSY.swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let r = f();
    RESIDENCY_BUSY.store(false, Ordering::Release);
    r
}

fn enter_queue(queue: usize) {
    let slot = queue_slot(queue);
    while QUEUE_BUSY[slot].swap(true, Ordering::AcqRel) {
        std::thread::yield_now();
    }
    let n = ACTIVE_ENCODES.fetch_add(1, Ordering::AcqRel) + 1;
    MAX_CONCURRENT.fetch_max(n as usize, Ordering::Relaxed);
}

fn leave_queue(queue: usize) {
    ACTIVE_ENCODES.fetch_sub(1, Ordering::AcqRel);
    QUEUE_BUSY[queue_slot(queue)].store(false, Ordering::Release);
}

/// True while any per-queue encode is in pump_title_free.
pub(crate) fn encoding_active() -> bool {
    ACTIVE_ENCODES.load(Ordering::Acquire) > 0
}

pub(crate) fn active_encodes() -> u32 {
    ACTIVE_ENCODES.load(Ordering::Acquire)
}

/// Step 2/3: drain one queue with TITLE released. No process SUBMIT — queues overlap.
pub(crate) fn pump_title_free(title: &mut Title<Metal>, queue: usize) {
    enter_queue(queue);
    CURRENT_QUEUE.set(Some(queue));
    let _ = title.pump_queue(queue);
    CURRENT_QUEUE.set(None);
    leave_queue(queue);
    PUMPS_RELEASED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn pumps_released() -> u64 {
    PUMPS_RELEASED.load(Ordering::Relaxed)
}

pub(crate) fn max_concurrent() -> usize {
    MAX_CONCURRENT.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn conflicts() -> u64 {
    CONFLICTS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_counters() {
    CONFLICTS.store(0, Ordering::Relaxed);
    PUMPS_RELEASED.store(0, Ordering::Relaxed);
    MAX_CONCURRENT.store(0, Ordering::Relaxed);
    ACTIVE_ENCODES.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn env_values_parse() {
        let parse = |v: Option<&str>| match v {
            None | Some("" | "0") => Mode::Off,
            Some("check") => Mode::Check,
            Some("parallel" | "1") => Mode::Parallel,
            Some(_) => Mode::Parallel,
        };
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some("parallel")), Mode::Parallel);
    }

    #[test]
    fn check_fail_closes_on_unfenced_shared_remirror_heap() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::RemirrorHeap(0x1000)]));
        touches.insert(2, HashSet::from([Site::RemirrorHeap(0x1000)]));
        assert_eq!(report_conflicts(&touches, &HashSet::new()), 1);
        reset_counters();
    }

    #[test]
    fn check_allows_disjoint_remirror_heaps() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::RemirrorHeap(0x1000)]));
        touches.insert(2, HashSet::from([Site::RemirrorHeap(0x2000)]));
        assert_eq!(report_conflicts(&touches, &HashSet::new()), 0);
        reset_counters();
    }

    #[test]
    fn check_allows_fenced_queues() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(10, HashSet::from([Site::Residency]));
        touches.insert(20, HashSet::from([Site::Residency]));
        let fenced = HashSet::from([(10, 20)]);
        assert_eq!(report_conflicts(&touches, &fenced), 0);
        reset_counters();
    }

    #[test]
    fn check_around_pump_honours_note_fence_edge() {
        reset_counters();
        with_mode(Mode::Check, || {
            let n = check_around_pump(|| {
                note_check_queue(3);
                note_residency();
                clear_check_queue();
                note_check_queue(4);
                note_residency();
                clear_check_queue();
                note_fence_edge(3, 4);
            });
            assert_eq!(n, 0);
        });
        reset_counters();
    }

    #[test]
    fn two_queues_replay_concurrently() {
        reset_counters();
        let in_replay = AtomicUsize::new(0);
        let overlap = AtomicUsize::new(0);
        let finished = AtomicUsize::new(0);
        let queues = [11usize, 22];
        std::thread::scope(|scope| {
            for &q in &queues {
                let in_replay = &in_replay;
                let overlap = &overlap;
                let finished = &finished;
                scope.spawn(move || {
                    enter_queue(q);
                    let c = in_replay.fetch_add(1, Ordering::SeqCst) + 1;
                    overlap.fetch_max(c, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(30));
                    in_replay.fetch_sub(1, Ordering::SeqCst);
                    leave_queue(q);
                    finished.fetch_add(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(finished.load(Ordering::SeqCst), 2);
        assert!(
            overlap.load(Ordering::SeqCst) >= 2,
            "expected 2 queues concurrent, overlap={}",
            overlap.load(Ordering::SeqCst)
        );
        assert!(
            max_concurrent() >= 2,
            "ACTIVE_ENCODES peak {}, want >= 2",
            max_concurrent()
        );
        reset_counters();
    }
}
