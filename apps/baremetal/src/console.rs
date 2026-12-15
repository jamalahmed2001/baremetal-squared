use clap::ValueEnum;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Console {
    SeriesX,
    SeriesS,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ConsoleRequest {
    Automatic,
    SeriesX,
    SeriesS,
}

#[cfg(any(target_os = "macos", test))]
const GIB: u64 = 1 << 30;
#[cfg(any(target_os = "macos", test))]
const MIN_SERIES_X_MEMORY: u64 = 24 * GIB;
#[cfg(any(target_os = "macos", test))]
const MIN_AUTOMATIC_SERIES_X_MEMORY: u64 = 32 * GIB;
#[cfg(any(target_os = "macos", test))]
const MIN_AUTOMATIC_SERIES_X_GPU_CORES: u32 = 14;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn bm_console_gpu(name: *mut std::ffi::c_char, capacity: usize) -> u32;
}

impl ConsoleRequest {
    pub(crate) fn resolve(self) -> Console {
        #[cfg(target_os = "macos")]
        {
            use baremetal_core::switches::ALLOW_SERIES_X_LOW_MEMORY;

            // Foundation reads the Mac's physical memory (hw.memsize), including under Rosetta.
            let bytes = objc2_foundation::NSProcessInfo::processInfo().physicalMemory();
            let mut name = [0u8; 128];
            // The bridge writes at most name.len() bytes and always supplies a trailing NUL.
            let cores = unsafe { bm_console_gpu(name.as_mut_ptr().cast(), name.len()) };
            let name = std::ffi::CStr::from_bytes_until_nul(&name)
                .ok()
                .filter(|name| !name.is_empty())
                .map_or_else(|| "unknown".into(), |name| name.to_string_lossy());
            let gpu_cores = std::num::NonZeroU32::new(cores).map(std::num::NonZeroU32::get);
            let console = self.for_mac(bytes, gpu_cores, ALLOW_SERIES_X_LOW_MEMORY.on());
            let core_count =
                gpu_cores.map_or_else(|| "unknown".to_owned(), |count| count.to_string());
            let profile = match console {
                Console::SeriesX => "Series X",
                Console::SeriesS => "Series S",
            };
            eprintln!("Console profile: {profile} (GPU: {name}, GPU cores: {core_count})");
            if matches!(self, Self::SeriesX) && console == Console::SeriesS {
                if bytes == 0 {
                    eprintln!(
                        "Using Series S because the Mac's physical memory could not be read."
                    );
                } else {
                    eprintln!(
                        "Using Series S because Series X requires at least 24 GB of physical memory on this Mac."
                    );
                }
            }
            console
        }
        #[cfg(not(target_os = "macos"))]
        match self {
            Self::SeriesS => Console::SeriesS,
            Self::Automatic | Self::SeriesX => Console::SeriesX,
        }
    }

    #[cfg(any(target_os = "macos", test))]
    fn for_mac(self, bytes: u64, gpu_cores: Option<u32>, allow_low_memory: bool) -> Console {
        match self {
            Self::Automatic
                if bytes >= MIN_AUTOMATIC_SERIES_X_MEMORY
                    && gpu_cores.is_some_and(|cores| cores >= MIN_AUTOMATIC_SERIES_X_GPU_CORES) =>
            {
                Console::SeriesX
            }
            Self::SeriesX if bytes >= MIN_SERIES_X_MEMORY || allow_low_memory => Console::SeriesX,
            _ => Console::SeriesS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_core::switches::ALLOW_SERIES_X_LOW_MEMORY;
    use std::ffi::OsStr;

    #[test]
    fn automatic_requires_32_gib_and_at_least_14_gpu_cores() {
        use Console::{SeriesS, SeriesX};

        for (gib, cores, expected) in [
            (16, Some(7), SeriesS),
            (24, Some(8), SeriesS),
            (32, Some(10), SeriesS),
            (64, Some(10), SeriesS),
            (24, Some(14), SeriesS),
            (31, Some(14), SeriesS),
            (32, Some(13), SeriesS),
            (32, Some(14), SeriesX),
            (48, Some(20), SeriesX),
            (36, Some(30), SeriesX),
            (64, Some(38), SeriesX),
            (128, Some(40), SeriesX),
            (128, Some(80), SeriesX),
            (64, None, SeriesS),
        ] {
            assert_eq!(
                ConsoleRequest::Automatic.for_mac(gib * GIB, cores, false),
                expected,
                "{gib} GiB, {cores:?} GPU cores"
            );
        }
    }

    #[test]
    fn explicit_series_x_requires_24_gib_or_the_tester_override() {
        for gib in [0, 8, 16, 18, 23] {
            assert_eq!(
                ConsoleRequest::SeriesX.for_mac(gib * GIB, Some(10), false),
                Console::SeriesS,
                "{gib} GiB"
            );
        }
        for gib in [24, 32, 36, 48] {
            assert_eq!(
                ConsoleRequest::SeriesX.for_mac(gib * GIB, Some(10), false),
                Console::SeriesX,
                "{gib} GiB"
            );
            assert_eq!(
                ConsoleRequest::SeriesS.for_mac(gib * GIB, Some(10), false),
                Console::SeriesS,
                "{gib} GiB"
            );
        }
        for value in [None, Some("0"), Some("true"), Some("1")] {
            let allow = ALLOW_SERIES_X_LOW_MEMORY.on_for(value.map(OsStr::new));
            let expected = if value == Some("1") {
                Console::SeriesX
            } else {
                Console::SeriesS
            };
            assert_eq!(
                ConsoleRequest::SeriesX.for_mac(18 * GIB, Some(20), allow),
                expected,
                "{value:?}"
            );
            assert_eq!(
                ConsoleRequest::SeriesS.for_mac(18 * GIB, Some(20), allow),
                Console::SeriesS
            );
            for (gib, cores) in [(18, Some(20)), (64, Some(10)), (64, None)] {
                assert_eq!(
                    ConsoleRequest::Automatic.for_mac(gib * GIB, cores, allow),
                    Console::SeriesS
                );
            }
        }
    }
}
