//! Threads: start with a chosen stack size, join for an exit code, identify.

#[cfg(target_os = "macos")]
#[path = "macos/thread.rs"]
mod imp;

pub use imp::*;

/// Which title threads are promoted to `QOS_CLASS_USER_INTERACTIVE` on macOS
/// (`BAREMETAL_TITLE_QOS`, #29).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleQos {
    /// Default (`0`, `off`, or unset): leave title threads at the OS default QoS class.
    Off,
    /// `frame`: promote `title-main` and the thread that presents frames.
    Frame,
    /// `all` / `1`: also promote every `CreateThread` worker.
    All,
}

impl TitleQos {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("frame") => Self::Frame,
            Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => Self::All,
            _ => Self::Off,
        }
    }

    pub fn configured() -> Self {
        static MODE: std::sync::OnceLock<TitleQos> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(baremetal_core::switches::TITLE_QOS.var().ok().as_deref())
        })
    }
}

/// Workers in a pool of background host threads (shader prewarm, pipeline compiles): the performance cores but two (the title's render thread and one more),
/// at least two; `cores` (all of them) where the kinds of core are not known. On a cold cache a
/// pool of all cores but two (16 on an 18-core M5 Max) took the cores the title's frames need: the
/// boot movie and menus dropped about 216 frames in 50 s, against about 54 with 4 workers, and the
/// world still loaded (late shaders are put off, `glue::put_off`).
pub fn pool_size(cores: usize) -> usize {
    pool_for(cores, performance_cores())
}

/// [`pool_size`] given the core counts.
fn pool_for(cores: usize, performance: Option<usize>) -> usize {
    let fast = performance.unwrap_or(cores).min(cores);
    fast.saturating_sub(2).max(2).min(cores).max(1)
}

/// The performance cores (`hw.perflevel0.physicalcpu`), on macOS.
fn performance_cores() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *mut std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        let mut n: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: a documented sysctl name and an int-sized output.
        let ok = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&raw mut n).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        (ok && n > 0).then_some(n as usize)
    }
    #[cfg(not(target_os = "macos"))]
    None
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn the_pool_is_the_performance_cores_but_two() {
        // The performance cores but two, at least two: 4 of an M5 Max's 6, 2 of an M1's 4.
        assert_eq!(pool_for(18, Some(6)), 4);
        assert_eq!(pool_for(8, Some(4)), 2);
        // Kinds of core unknown: all cores but two.
        assert_eq!(pool_for(8, None), 6);
        assert_eq!(pool_for(2, None), 2);
        assert_eq!(pool_for(1, None), 1);
    }
}
