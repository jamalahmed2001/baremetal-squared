//! Mach `HOST_CPU_LOAD_INFO` ticks, `getrusage(RUSAGE_SELF)` process CPU time, `getloadavg`,
//! and per-thread `thread_info(THREAD_BASIC_INFO)` CPU time for title threads.

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

type KernReturn = i32;
type MachPort = u32;

const KERN_SUCCESS: KernReturn = 0;
const HOST_CPU_LOAD_INFO: i32 = 3;
const THREAD_BASIC_INFO: i32 = 3;
const THREAD_BASIC_INFO_COUNT: u32 = 10;
const CPU_STATE_USER: usize = 0;
const CPU_STATE_SYSTEM: usize = 1;
const CPU_STATE_IDLE: usize = 2;
const CPU_STATE_NICE: usize = 3;
const CPU_STATE_MAX: usize = 4;
const HOST_CPU_LOAD_INFO_COUNT: u32 = CPU_STATE_MAX as u32;
const RUSAGE_SELF: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_opaque: [i64; 14],
}

const _: () = assert!(std::mem::size_of::<Rusage>() == 144);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeValue {
    seconds: i32,
    microseconds: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ThreadBasicInfo {
    user_time: TimeValue,
    system_time: TimeValue,
    cpu_usage: i32,
    policy: i32,
    run_state: i32,
    flags: i32,
    suspend_count: i32,
    sleep_time: i32,
}

const _: () = assert!(std::mem::size_of::<ThreadBasicInfo>() == 40);

unsafe extern "C" {
    fn mach_host_self() -> MachPort;
    #[cfg(test)]
    fn mach_thread_self() -> MachPort;
    fn host_statistics(
        host: MachPort,
        flavor: i32,
        info: *mut u32,
        count: *mut u32,
    ) -> KernReturn;
    fn thread_info(
        target: MachPort,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
    ) -> KernReturn;
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

/// Cached host port: `mach_host_self` allocates a send right on each call, so querying it once
/// avoids leaking a port reference per sample.
fn host_port() -> MachPort {
    static PORT: OnceLock<MachPort> = OnceLock::new();
    // SAFETY: plain Mach trap with no preconditions.
    *PORT.get_or_init(|| unsafe { mach_host_self() })
}

/// Cumulative Mach host CPU tick counters (`HOST_CPU_LOAD_INFO`: user, system, idle, nice).
/// Each kernel counter is a 32-bit `natural_t` that wraps after `2^32` ticks (~27 days of uptime
/// on an 18-core Mac), so [`Self::delta_since`] wraps each state in 32-bit arithmetic before
/// summing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTicks {
    ticks: [u32; CPU_STATE_MAX],
}

impl HostTicks {
    pub const fn from_raw(ticks: [u32; CPU_STATE_MAX]) -> Self {
        Self { ticks }
    }

    /// `(busy_ticks, total_ticks)` elapsed between `earlier` and `self`.
    pub fn delta_since(self, earlier: Self) -> (u64, u64) {
        let d = |i: usize| u64::from(self.ticks[i].wrapping_sub(earlier.ticks[i]));
        let busy = d(CPU_STATE_USER) + d(CPU_STATE_SYSTEM) + d(CPU_STATE_NICE);
        let total = busy + d(CPU_STATE_IDLE);
        (busy, total)
    }
}

/// System-wide cumulative CPU ticks across all logical cores (`HOST_CPU_LOAD_INFO`).
pub fn host_ticks() -> Option<HostTicks> {
    let mut ticks = [0u32; CPU_STATE_MAX];
    let mut count = HOST_CPU_LOAD_INFO_COUNT;
    // SAFETY: `ticks` holds `HOST_CPU_LOAD_INFO_COUNT` 32-bit words as `HOST_CPU_LOAD_INFO` expects.
    let kr = unsafe {
        host_statistics(
            host_port(),
            HOST_CPU_LOAD_INFO,
            ticks.as_mut_ptr(),
            &mut count,
        )
    };
    (kr == KERN_SUCCESS && count == HOST_CPU_LOAD_INFO_COUNT).then_some(HostTicks { ticks })
}

fn duration_of(tv: Timeval) -> Option<Duration> {
    let secs = u64::try_from(tv.tv_sec).ok()?;
    let usecs = u64::try_from(tv.tv_usec).ok()?;
    Some(Duration::from_secs(secs) + Duration::from_micros(usecs))
}

/// Cumulative user + system CPU time consumed by all threads of this process (`RUSAGE_SELF`).
pub fn process_cpu_time() -> Option<Duration> {
    let mut usage = Rusage::default();
    // SAFETY: `usage` is a valid writable `struct rusage` for `RUSAGE_SELF`.
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return None;
    }
    Some(duration_of(usage.ru_utime)? + duration_of(usage.ru_stime)?)
}

/// The 1-minute system run-queue load average (`getloadavg`).
pub fn load_average_1m() -> Option<f64> {
    let mut avg = 0.0f64;
    // SAFETY: `avg` is writable for 1 `f64` element.
    let got = unsafe { getloadavg(&mut avg, 1) };
    (got == 1 && avg.is_finite() && avg >= 0.0).then_some(avg)
}

/// Logical CPU count available on this Mac.
pub fn logical_cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn time_value_duration(tv: TimeValue) -> Option<Duration> {
    let secs = u64::try_from(tv.seconds).ok()?;
    let usecs = u64::try_from(tv.microseconds).ok()?;
    Some(Duration::from_secs(secs) + Duration::from_micros(usecs))
}

/// Cumulative user + system CPU time of Mach thread `port` (`thread_info` / `THREAD_BASIC_INFO`).
pub fn thread_cpu_time(port: MachPort) -> Option<Duration> {
    let mut info = ThreadBasicInfo::default();
    let mut count = THREAD_BASIC_INFO_COUNT;
    // SAFETY: `info` is a writable `thread_basic_info` of `THREAD_BASIC_INFO_COUNT` ints.
    let kr = unsafe {
        thread_info(
            port,
            THREAD_BASIC_INFO,
            (&raw mut info).cast::<i32>(),
            &mut count,
        )
    };
    if kr != KERN_SUCCESS || count < THREAD_BASIC_INFO_COUNT {
        return None;
    }
    Some(time_value_duration(info.user_time)? + time_value_duration(info.system_time)?)
}

static TITLE_THREADS: Mutex<Vec<(u32, MachPort)>> = Mutex::new(Vec::new());

/// Record a title (TEB-bearing) thread so frame-time can sample its CPU.
pub fn register_title_thread(tid: u32, port: MachPort) {
    let mut live = TITLE_THREADS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = live.iter_mut().find(|(t, _)| *t == tid) {
        slot.1 = port;
    } else {
        live.push((tid, port));
    }
}

/// Drop a title thread from the sample set when its TEB goes away.
pub fn unregister_title_thread(tid: u32) {
    TITLE_THREADS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|(t, _)| *t != tid);
}

/// `(tid, cumulative CPU)` for each live title thread that still answers `thread_info`.
pub fn title_thread_cpu_times() -> Vec<(u32, Duration)> {
    let ports: Vec<(u32, MachPort)> = TITLE_THREADS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    ports
        .into_iter()
        .filter_map(|(tid, port)| thread_cpu_time(port).map(|cpu| (tid, cpu)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn host_ticks_handle_u32_counter_wraparound() {
        let earlier = HostTicks::from_raw([u32::MAX - 9, 100, u32::MAX - 29, 5]);
        let later = HostTicks::from_raw([20, 115, 10, 7]);
        // user: 30, system: 15, nice: 2 => busy = 47; idle: 40 => total = 87.
        assert_eq!(later.delta_since(earlier), (47, 87));
    }

    #[test]
    fn host_and_process_cpu_queries_advance_across_busy_work() {
        assert!(logical_cores() >= 1);
        assert!(load_average_1m().is_some());

        let t0 = host_ticks().expect("HOST_CPU_LOAD_INFO");
        let p0 = process_cpu_time().expect("getrusage(RUSAGE_SELF)");
        let start = Instant::now();
        let mut acc = 1u64;
        // XNU rolls up `HOST_CPU_LOAD_INFO` roughly once a second on Apple Silicon, so spin until
        // both process `rusage` and host ticks advance (bounded by a 5 s ceiling).
        let (t1, p1) = loop {
            for i in 1..10_000u64 {
                acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(i));
            }
            let t1 = host_ticks().expect("HOST_CPU_LOAD_INFO");
            let p1 = process_cpu_time().expect("getrusage(RUSAGE_SELF)");
            if (t1 != t0 && p1.saturating_sub(p0) >= Duration::from_millis(15))
                || start.elapsed() >= Duration::from_secs(5)
            {
                break (t1, p1);
            }
        };
        std::hint::black_box(acc);

        let (busy, total) = t1.delta_since(t0);
        assert!(total > 0 && busy <= total, "unexpected tick delta ({busy}, {total})");
        let self_delta = p1.saturating_sub(p0);
        assert!(
            self_delta >= Duration::from_millis(15) && self_delta < Duration::from_secs(10),
            "unexpected process CPU delta {self_delta:?}"
        );
    }

    #[test]
    fn thread_info_cpu_advances_on_this_thread() {
        // SAFETY: mach_thread_self names the calling thread.
        let self_port = unsafe { mach_thread_self() };
        let t0 = thread_cpu_time(self_port).expect("THREAD_BASIC_INFO");
        let start = Instant::now();
        let mut acc = 1u64;
        let t1 = loop {
            for i in 1..50_000u64 {
                acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(i));
            }
            let t1 = thread_cpu_time(self_port).expect("THREAD_BASIC_INFO");
            if t1.saturating_sub(t0) >= Duration::from_millis(5) || start.elapsed() >= Duration::from_secs(2)
            {
                break t1;
            }
        };
        std::hint::black_box(acc);
        assert!(
            t1 > t0,
            "thread CPU did not advance: before={t0:?} after={t1:?}"
        );
        register_title_thread(1, self_port);
        let samples = title_thread_cpu_times();
        assert!(samples.iter().any(|(tid, _)| *tid == 1));
        unregister_title_thread(1);
    }
}
