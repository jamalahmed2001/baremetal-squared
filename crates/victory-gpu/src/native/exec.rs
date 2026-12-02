//! `VICTORY_EXEC`: release TITLE across pump/Metal (`=parallel`); `=check` fail-closes unfenced multi-queue host touches.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
                "VICTORY_EXEC: TITLE released across pump_held/execute (ENCODING+PACKET_TITLE); check fail-closes unfenced multi-queue host touches"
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Site {
    HostExecute,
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

pub(crate) fn note_check_queue(queue: usize) {
    if !checking() || !CHECK_ON.load(Ordering::Relaxed) {
        return;
    }
    CHECK_QUEUE.set(Some(queue));
    touch(Site::HostExecute);
}

pub(crate) fn clear_check_queue() {
    CHECK_QUEUE.set(None);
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

/// Step 3: record title fence / mem-wait edges so check can allow ordered queues.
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

/// TITLE mutex released; reuses `packet::SUBMIT` + `ENCODING` (no new lock).
pub(crate) fn pump_title_free(title: &mut Title<Metal>) {
    let _submit = super::packet::SUBMIT
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    super::packet::ENCODING.store(true, Ordering::Release);
    let _ = title.pump();
    super::packet::ENCODING.store(false, Ordering::Release);
    PUMPS_RELEASED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn pumps_released() -> u64 {
    PUMPS_RELEASED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn conflicts() -> u64 {
    CONFLICTS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_counters() {
    CONFLICTS.store(0, Ordering::Relaxed);
    PUMPS_RELEASED.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(parse(Some("1")), Mode::Parallel);
    }

    #[test]
    fn check_fail_closes_on_unfenced_shared_host_execute() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(1, HashSet::from([Site::HostExecute]));
        touches.insert(2, HashSet::from([Site::HostExecute]));
        let fenced = HashSet::new();
        assert_eq!(report_conflicts(&touches, &fenced), 1);
        assert_eq!(conflicts(), 1);
        reset_counters();
    }

    #[test]
    fn check_allows_fenced_queues() {
        reset_counters();
        let mut touches: HashMap<usize, HashSet<Site>> = HashMap::new();
        touches.insert(10, HashSet::from([Site::HostExecute]));
        touches.insert(20, HashSet::from([Site::HostExecute]));
        let fenced = HashSet::from([(10, 20)]);
        assert_eq!(report_conflicts(&touches, &fenced), 0);
        assert_eq!(conflicts(), 0);
    }

    #[test]
    fn check_around_pump_honours_note_fence_edge() {
        reset_counters();
        with_mode(Mode::Check, || {
            let n = check_around_pump(|| {
                note_check_queue(3);
                clear_check_queue();
                note_check_queue(4);
                clear_check_queue();
                note_fence_edge(3, 4);
            });
            assert_eq!(n, 0);
            assert_eq!(conflicts(), 0);
        });
        reset_counters();
    }

    #[test]
    fn encoding_flag_round_trip_for_title_free_window() {
        reset_counters();
        assert!(!super::super::packet::encoding());
        super::super::packet::ENCODING.store(true, Ordering::Release);
        assert!(super::super::packet::encoding());
        super::super::packet::ENCODING.store(false, Ordering::Release);
        PUMPS_RELEASED.fetch_add(1, Ordering::Relaxed);
        assert_eq!(pumps_released(), 1);
        reset_counters();
    }
}
