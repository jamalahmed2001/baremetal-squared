//! Pass-through to the host's own implementation of shared APIs.

use baremetal_pe::ImportSymbol;

/// Which DLLs may be satisfied by the host's own implementation.
///
/// Console titles link mostly against Windows API sets that behave the same
/// on PC. Passing those through lets bring-up focus on what really differs.
/// Anything whose semantics differ on console (memory, files, threads) is
/// overridden in `modules`, which always wins over the host.
#[derive(Debug, Clone)]
pub struct HostPolicy {
    /// Lower-case patterns; a trailing `*` matches a prefix.
    pub allow: Vec<String>,
}

impl Default for HostPolicy {
    fn default() -> Self {
        let allow = [
            "api-ms-win-core-*",
            "api-ms-win-eventing-*",
            "api-ms-win-security-*",
            "api-ms-win-crt-*",
            "kernel32.dll",
            "kernelbase.dll",
            "ntdll.dll",
            "ucrtbase.dll",
            "vcruntime140*",
            "msvcp140*",
            // Off-machine traffic is refused in `modules::net`.
            "ws2_32.dll",
            "bcrypt.dll",
            "crypt32.dll",
            "ncrypt.dll",
            "winhttp.dll",
            "sspicli.dll",
            "cabinet.dll",
            "avrt.dll",
            // Window, message and shell APIs: the host's desktop window
            // stands in for the console's single core window.
            "ext-ms-win-rtcore-ntuser-*",
            "api-ms-win-shcore-*",
            "msvcp_win.dll",
            "ole32.dll",
            "advapi32.dll",
            "iphlpapi.dll",
            // The title's crash handler writes minidumps with it (loaded by name).
            "dbghelp.dll",
            // Same APIs as the console's (XAudio2 ordinal 1 is XAudio2Create
            // on both); Media Foundation reads local media files.
            "xaudio2_9.dll",
            "mfplat.dll",
            "mfreadwrite.dll",
        ];
        HostPolicy {
            allow: allow.iter().map(|s| s.to_string()).collect(),
        }
    }
}

impl HostPolicy {
    /// No pass-through at all: shows the full surface a title needs.
    pub fn none() -> Self {
        HostPolicy { allow: Vec::new() }
    }

    pub fn allows(&self, dll: &str) -> bool {
        let dll = dll.to_ascii_lowercase();
        self.allow
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => dll.starts_with(prefix),
                None => dll == *pattern,
            })
    }

    pub(crate) fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        if !self.allows(dll) {
            return None;
        }
        imp::resolve(dll, symbol)
    }
}

/// No Windows underneath: on macOS (x86-64 hosts) the shared APIs are
/// `host_posix`'s, elsewhere there is no pass-through.
mod imp {
    /// `dbghelp!MiniDumpWriteDump`: writes the small minidump of [`crate::minidump`] to `file`
    /// (the system information, the exception and its thread's context, the caller's streams).
    /// `dump_type` goes in the header's flags. `process`, `pid` and `callback` are not used: the
    /// dump is always of this process, and nothing asks the callback what to include.
    ///
    /// It used to fail with `ERROR_NOT_SUPPORTED`. Issue #10: after the title's watchdog, its
    /// crash reporter faulted again at `image+0x55e56f8`, in the report path. Whether a dump that
    /// succeeds avoids that is not known yet (docs/native-host.md, "MiniDumpWriteDump").
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    extern "system" fn mini_dump_write_dump(
        _process: *mut std::ffi::c_void,
        _pid: u32,
        file: *mut std::ffi::c_void,
        dump_type: u32,
        exception: *const std::ffi::c_void,
        user_streams: *const std::ffi::c_void,
        _callback: *const std::ffi::c_void,
    ) -> i32 {
        let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as u32);
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        let read = |at: usize, out: &mut [u8]| baremetal_gpu::native::safe_read(at as *const u8, out);
        let dump = crate::minidump::build(dump_type, exception as usize, user_streams as usize, time, cpus, &read);
        let Ok(len) = u32::try_from(dump.len()) else {
            const ERROR_INVALID_PARAMETER: u32 = 87;
            crate::host_posix::SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let mut written = 0u32;
        // `WriteFile` sets the last error (an invalid handle, say) when it fails.
        let ok = crate::host_posix::files::WriteFile(file, dump.as_ptr(), len, &mut written, std::ptr::null_mut());
        if ok == 0 || written != len {
            return 0;
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!(bytes = len, "MiniDumpWriteDump: wrote a minidump for the title's crash reporter"));
        1
    }

    pub(super) fn resolve(_dll: &str, _symbol: &baremetal_pe::ImportSymbol) -> Option<usize> {
        // Ordinals look up `#n`, as in the HLE registry.
        #[cfg(target_os = "macos")]
        {
            if _dll.eq_ignore_ascii_case("dbghelp.dll")
                && matches!(_symbol, baremetal_pe::ImportSymbol::Name { name, .. } if name == "MiniDumpWriteDump")
            {
                return Some(crate::fn_addr!(mini_dump_write_dump));
            }
            crate::host_posix::lookup(_dll, &_symbol.to_string())
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}
