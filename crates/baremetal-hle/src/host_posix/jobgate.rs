//! `BAREMETAL_TRACE_JOBGATE=1`: per-presented-frame job Event / wake / body counters.
//! Off by default; when unset every hook returns immediately (identical path).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use baremetal_platform::thread;

/// Wake→repark under this → empty (no body). JOBWAKE empty p50 ≈ 0.007 ms.
const EMPTY_BODY_NS: u128 = 50_000;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("BAREMETAL_TRACE_JOBGATE") {
        Ok(v) => v != "0",
        Err(_) => false,
    })
}

/// True only when the diagnostic is on (callers skip peeks when false).
pub fn tracing() -> bool {
    on()
}

#[derive(Default)]
struct TidStats {
    sets: u64,
    wakes: u64,
    empty_wakes: u64,
    bodies: u64,
}

#[derive(Default)]
struct HandleStats {
    sets: u64,
    wakes: u64,
    coalesce: u64,
}

struct Gate {
    tids: HashMap<u32, TidStats>,
    handles: HashMap<usize, HandleStats>,
    last_frame: u64,
    last_wall_sec: u64,
    started: Instant,
}

static GATE: OnceLock<Mutex<Gate>> = OnceLock::new();
static SAMPLER: AtomicBool = AtomicBool::new(false);

fn gate() -> &'static Mutex<Gate> {
    GATE.get_or_init(|| {
        Mutex::new(Gate {
            tids: HashMap::new(),
            handles: HashMap::new(),
            last_frame: 0,
            last_wall_sec: 0,
            started: Instant::now(),
        })
    })
}

fn ensure_sampler() {
    if SAMPLER.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("baremetal-jobgate".into())
        .spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            flush_if_due();
        });
}

#[cfg(target_os = "macos")]
fn presented() -> u64 {
    baremetal_gpu::native::frames_presented()
}

#[cfg(not(target_os = "macos"))]
fn presented() -> u64 {
    0
}

fn flush_if_due() {
    if !on() {
        return;
    }
    let frame = presented();
    let Ok(mut g) = gate().lock() else {
        return;
    };
    if frame > g.last_frame {
        if !g.tids.is_empty() || !g.handles.is_empty() {
            log_summary(frame, &g);
            g.tids.clear();
            g.handles.clear();
        }
        g.last_frame = frame;
        return;
    }
    let sec = g.started.elapsed().as_secs();
    if sec > g.last_wall_sec && (!g.tids.is_empty() || !g.handles.is_empty()) {
        log_summary(frame, &g);
        g.tids.clear();
        g.handles.clear();
        g.last_wall_sec = sec;
    }
}

fn log_summary(frame: u64, g: &Gate) {
    let mut tid_rows: Vec<(u32, &TidStats)> = g.tids.iter().map(|(t, s)| (*t, s)).collect();
    tid_rows.sort_by(|a, b| b.1.wakes.cmp(&a.1.wakes).then(b.1.sets.cmp(&a.1.sets)));
    let helper_wakes: u64 = tid_rows.iter().map(|(_, s)| s.wakes).sum();
    let helper_empty: u64 = tid_rows.iter().map(|(_, s)| s.empty_wakes).sum();
    let helper_bodies: u64 = tid_rows.iter().map(|(_, s)| s.bodies).sum();
    let sets: u64 = g.handles.values().map(|h| h.sets).sum();
    let coalesce: u64 = g.handles.values().map(|h| h.coalesce).sum();
    let game = tid_rows
        .iter()
        .max_by_key(|(_, s)| s.sets.saturating_sub(s.wakes))
        .map(|(t, s)| (*t, s.sets, s.wakes, s.empty_wakes, s.bodies));
    let detail: String = tid_rows
        .iter()
        .take(16)
        .map(|(t, s)| {
            format!(
                "{t:#x}:s{}/w{}/e{}/b{}",
                s.sets, s.wakes, s.empty_wakes, s.bodies
            )
        })
        .collect::<Vec<_>>()
        .join(";");
    let (game_tid, game_sets, game_wakes, game_empty, game_bodies) =
        game.unwrap_or((0, 0, 0, 0, 0));
    tracing::warn!(
        frame,
        sets,
        wakes = helper_wakes,
        empty_wakes = helper_empty,
        helper_bodies,
        game_tid = format_args!("{game_tid:#x}"),
        game_sets,
        game_wakes,
        game_empty,
        game_bodies,
        coalesce,
        helpers = tid_rows.len(),
        detail = detail.as_str(),
        "jobgate"
    );
}

thread_local! {
    static OPEN_WAKE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

fn close_wake_stretch(g: &mut Gate, tid: u32) {
    OPEN_WAKE.with(|c| {
        let Some(at) = c.take() else {
            return;
        };
        let ns = at.elapsed().as_nanos();
        let e = g.tids.entry(tid).or_default();
        if ns < EMPTY_BODY_NS {
            e.empty_wakes += 1;
        } else {
            e.bodies += 1;
        }
    });
}

pub fn note_set(handle: usize, manual: bool, already: bool) {
    if !on() || manual {
        return;
    }
    ensure_sampler();
    let tid = thread::current_id();
    let Ok(mut g) = gate().lock() else {
        return;
    };
    close_wake_stretch(&mut g, tid);
    g.tids.entry(tid).or_default().sets += 1;
    let h = g.handles.entry(handle).or_default();
    h.sets += 1;
    if already {
        h.coalesce += 1;
    }
}

pub fn note_wait_enter(manual: bool, blocking: bool) {
    if !on() || manual || !blocking {
        return;
    }
    ensure_sampler();
    let tid = thread::current_id();
    let Ok(mut g) = gate().lock() else {
        return;
    };
    close_wake_stretch(&mut g, tid);
}

pub fn note_wait_got(handle: usize, manual: bool, blocking: bool, got: bool) {
    if !on() || manual || !blocking || !got {
        return;
    }
    ensure_sampler();
    let tid = thread::current_id();
    let Ok(mut g) = gate().lock() else {
        return;
    };
    g.tids.entry(tid).or_default().wakes += 1;
    g.handles.entry(handle).or_default().wakes += 1;
    OPEN_WAKE.with(|c| c.set(Some(Instant::now())));
}

pub fn note_sysinfo(n: u32, mask: u64, site: &str) {
    if !on() {
        return;
    }
    static SYS: AtomicBool = AtomicBool::new(false);
    static LOGI: AtomicBool = AtomicBool::new(false);
    let once = match site {
        "GetSystemInfo" => &SYS,
        "GetLogicalProcessorInformation" => &LOGI,
        _ => {
            tracing::warn!(site, n, mask = format_args!("{mask:#x}"), "jobgate sysinfo");
            return;
        }
    };
    if once.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::warn!(site, n, mask = format_args!("{mask:#x}"), "jobgate sysinfo");
}

pub fn note_affinity(site: &str, tid: u32, mask: u64) {
    if !on() {
        return;
    }
    tracing::warn!(site, tid, mask = format_args!("{mask:#x}"), "jobgate affinity");
}

pub fn note_priority(tid: u32, priority: i32, apply: bool) {
    if !on() {
        return;
    }
    tracing::warn!(tid, priority, apply, "jobgate priority");
}

pub fn note_semaphore(site: &str, handle: usize, initial: i32, count: i32, max: i32) {
    if !on() {
        return;
    }
    tracing::warn!(
        site,
        handle = format_args!("{handle:#x}"),
        initial,
        count,
        max,
        "jobgate sem"
    );
}

pub fn note_ideal(tid: u32, number: u8) {
    if !on() {
        return;
    }
    tracing::warn!(tid, number, "jobgate ideal");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobgate_hooks_are_safe_when_flag_off() {
        note_set(0x47c, false, true);
        note_wait_enter(false, true);
        note_wait_got(0x47c, false, true, true);
        note_sysinfo(16, 0xffff, "GetSystemInfo");
        note_affinity("test", 1, 0x1);
        note_priority(1, 0, true);
        note_semaphore("create", 1, 0, 0, 1);
        note_ideal(1, 0);
    }
}
