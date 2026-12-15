//! Logs a warning when the Mac's CPU is busy with work outside `baremetal` (#19).
//!
//! Runs slow down sharply when another build, test suite, corpus sweep or game slot contends for
//! the same cores, and nothing in the log used to say so. Simply checking total host CPU load
//! would misfire whenever `baremetal` itself saturates cores during `warm::before_title`,
//! `shader-prewarm`, title job threads or out-of-process `MTLCompilerService` XPC compiles. Over
//! each sampling window we therefore subtract this process's own `getrusage(RUSAGE_SELF)` CPU time
//! and in-flight Metal XPC compile time (`baremetal_metal::compile_cpu_time`) from the system-wide
//! Mach `HOST_CPU_LOAD_INFO` busy cores:
//!
//!   `other_cores = max(0, host_busy_cores - self_cores - metal_compile_cores)`
//!
//! Warning is on by default; `BAREMETAL_NO_CPU_WARN=1` silences it (an empty value or `0` leaves
//! it on).

#[cfg(any(target_os = "macos", test))]
use std::ffi::OsStr;
#[cfg(any(target_os = "macos", test))]
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
const FIRST_WINDOW: Duration = Duration::from_secs(3);
#[cfg(target_os = "macos")]
const SAMPLE_EVERY: Duration = Duration::from_secs(10);
#[cfg(any(target_os = "macos", test))]
const WARN_COOLDOWN: Duration = Duration::from_secs(60);

/// Minimum fraction of logical cores consumed by external work before warning, floored at 2 cores
/// so normal desktop background noise (~0.2-1.0 core) stays quiet.
#[cfg(any(target_os = "macos", test))]
const MIN_OTHER_CORE_FRACTION: f64 = 0.25;
#[cfg(any(target_os = "macos", test))]
const MIN_OTHER_CORES: f64 = 2.0;

/// Minimum fraction of total logical cores busy overall before warning: if more than half the Mac
/// is idle, external work on a couple of cores leaves headroom.
#[cfg(any(target_os = "macos", test))]
const MIN_HOST_BUSY_FRACTION: f64 = 0.50;

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug)]
struct WindowInput {
    wall: Duration,
    host_busy_ticks: u64,
    host_total_ticks: u64,
    self_cpu: Duration,
    metal_compile: Duration,
    logical_cores: usize,
}

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct BusyReport {
    other_cores: f64,
    self_cores: f64,
    metal_compile_cores: f64,
    host_busy_pct: u32,
    logical_cores: usize,
}

#[cfg(any(target_os = "macos", test))]
fn disabled_by_env(val: Option<&OsStr>) -> bool {
    val.is_some_and(|v| !v.is_empty() && v != "0")
}

#[cfg(any(target_os = "macos", test))]
fn evaluate_window(w: WindowInput) -> Option<BusyReport> {
    if w.logical_cores == 0 || w.host_total_ticks == 0 || w.wall < Duration::from_secs(1) {
        return None;
    }
    let secs = w.wall.as_secs_f64();
    let cores = w.logical_cores as f64;
    let busy_frac = (w.host_busy_ticks as f64 / w.host_total_ticks as f64).clamp(0.0, 1.0);
    let host_busy_cores = cores * busy_frac;
    let self_cores = (w.self_cpu.as_secs_f64() / secs).min(cores);
    let metal_compile_cores = (w.metal_compile.as_secs_f64() / secs).min(cores);
    let other_cores = (host_busy_cores - self_cores - metal_compile_cores).max(0.0);
    let min_other = (cores * MIN_OTHER_CORE_FRACTION).max(MIN_OTHER_CORES);
    if host_busy_cores < cores * MIN_HOST_BUSY_FRACTION || other_cores < min_other {
        return None;
    }
    Some(BusyReport {
        other_cores,
        self_cores,
        metal_compile_cores,
        host_busy_pct: (busy_frac * 100.0).round() as u32,
        logical_cores: w.logical_cores,
    })
}

#[cfg(any(target_os = "macos", test))]
#[derive(Default)]
struct Cooldown {
    last_warned: Option<Instant>,
}

#[cfg(any(target_os = "macos", test))]
impl Cooldown {
    fn allow(&mut self, now: Instant) -> bool {
        if self
            .last_warned
            .is_some_and(|prev| now.saturating_duration_since(prev) < WARN_COOLDOWN)
        {
            return false;
        }
        self.last_warned = Some(now);
        true
    }
}

/// Starts the background host-CPU contention monitor once per process when executing the title.
/// Does nothing when `BAREMETAL_NO_CPU_WARN=1` is set.
#[cfg(target_os = "macos")]
pub fn start() {
    if disabled_by_env(std::env::var_os("BAREMETAL_NO_CPU_WARN").as_deref()) {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let logical_cores = baremetal_platform::cpu::logical_cores();
        let _ = std::thread::Builder::new()
            .name("cpu-load-watch".into())
            .spawn(move || watch_loop(logical_cores));
    });
}

#[cfg(not(target_os = "macos"))]
pub fn start() {}

#[cfg(target_os = "macos")]
fn watch_loop(logical_cores: usize) {
    use baremetal_platform::cpu::{host_ticks, load_average_1m, process_cpu_time};

    let sample = || {
        Some((
            Instant::now(),
            host_ticks()?,
            process_cpu_time()?,
            baremetal_metal::compile_cpu_time(),
        ))
    };
    let Some(mut prev) = sample() else { return };
    let mut cooldown = Cooldown::default();
    let mut wait = FIRST_WINDOW;
    loop {
        std::thread::sleep(wait);
        wait = SAMPLE_EVERY;
        let Some(curr) = sample() else { continue };
        let (host_busy_ticks, host_total_ticks) = curr.1.delta_since(prev.1);
        let input = WindowInput {
            wall: curr.0.saturating_duration_since(prev.0),
            host_busy_ticks,
            host_total_ticks,
            self_cpu: curr.2.saturating_sub(prev.2),
            metal_compile: curr.3.saturating_sub(prev.3),
            logical_cores,
        };
        prev = curr;
        if let Some(v) = evaluate_window(input)
            && cooldown.allow(curr.0)
        {
            let load_1m = load_average_1m().unwrap_or(0.0);
            tracing::warn!(
                frame = super::frames_presented(),
                other_cores = format_args!("{:.1}", v.other_cores),
                self_cores = format_args!("{:.1}", v.self_cores),
                metal_compile_cores = format_args!("{:.1}", v.metal_compile_cores),
                host_busy_pct = v.host_busy_pct,
                logical_cores = v.logical_cores,
                load_1m = format_args!("{load_1m:.1}"),
                "host CPU is busy with other work; loading and frame rate will be slower"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_switch_matches_repo_convention() {
        assert!(!disabled_by_env(None));
        assert!(!disabled_by_env(Some(OsStr::new(""))));
        assert!(!disabled_by_env(Some(OsStr::new("0"))));
        assert!(disabled_by_env(Some(OsStr::new("1"))));
        assert!(disabled_by_env(Some(OsStr::new("true"))));
    }

    #[test]
    fn own_prewarm_and_metal_compiles_do_not_trigger_busy_warning() {
        // 18-core Mac, 98% busy for 10s, all accounted for by baremetal's own threads (17.5 cores).
        assert_eq!(
            evaluate_window(WindowInput {
                wall: Duration::from_secs(10),
                host_busy_ticks: 980,
                host_total_ticks: 1_000,
                self_cpu: Duration::from_secs(175),
                metal_compile: Duration::ZERO,
                logical_cores: 18,
            }),
            None
        );

        // 18-core Mac, 75% busy (13.5 cores) while 12 Metal XPC compiles run out-of-process and
        // baremetal itself uses 1.2 cores => other_cores = 0.3, no warning.
        assert_eq!(
            evaluate_window(WindowInput {
                wall: Duration::from_secs(10),
                host_busy_ticks: 750,
                host_total_ticks: 1_000,
                self_cpu: Duration::from_secs(12),
                metal_compile: Duration::from_secs(120),
                logical_cores: 18,
            }),
            None
        );
    }

    #[test]
    fn external_contention_triggers_warning_only_when_host_lacks_headroom() {
        // 18-core Mac: baremetal uses 8 cores and external work uses 6.4 cores (80% total busy).
        let report = evaluate_window(WindowInput {
            wall: Duration::from_secs(10),
            host_busy_ticks: 800,
            host_total_ticks: 1_000,
            self_cpu: Duration::from_secs(80),
            metal_compile: Duration::ZERO,
            logical_cores: 18,
        })
        .expect("6.4 external cores at 80% host busy should warn");
        assert!((report.other_cores - 6.4).abs() < 1e-6);
        assert!((report.self_cores - 8.0).abs() < 1e-6);
        assert_eq!(report.host_busy_pct, 80);
        assert_eq!(report.logical_cores, 18);

        // Same 5.0 external cores on an otherwise idle 18-core Mac (only 30% total busy): plenty
        // of idle cores remain, so no warning.
        assert_eq!(
            evaluate_window(WindowInput {
                wall: Duration::from_secs(10),
                host_busy_ticks: 300,
                host_total_ticks: 1_000,
                self_cpu: Duration::from_millis(4_000),
                metal_compile: Duration::ZERO,
                logical_cores: 18,
            }),
            None
        );

        // Desktop noise (1.0 external core while baremetal uses 10 cores on 18-core Mac): quiet.
        assert_eq!(
            evaluate_window(WindowInput {
                wall: Duration::from_secs(10),
                host_busy_ticks: 611,
                host_total_ticks: 1_000,
                self_cpu: Duration::from_secs(100),
                metal_compile: Duration::ZERO,
                logical_cores: 18,
            }),
            None
        );
    }

    #[test]
    fn cooldown_suppresses_repeats_within_a_minute_and_allows_later_ones() {
        let t0 = Instant::now();
        let mut cd = Cooldown::default();
        assert!(cd.allow(t0));
        assert!(!cd.allow(t0 + Duration::from_secs(10)));
        assert!(!cd.allow(t0 + Duration::from_secs(59)));
        assert!(cd.allow(t0 + Duration::from_secs(60)));
    }
}
