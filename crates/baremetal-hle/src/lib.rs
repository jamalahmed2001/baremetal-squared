//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

pub mod abi;
mod host;
mod minidump;
#[cfg(target_os = "macos")]
mod host_posix;
pub mod modules;
pub(crate) mod title;
/// The arm64 host's side: threads, imports, objects and callbacks for recompiled title code.
#[cfg(target_os = "macos")]
pub use title::arm64;
/// What the native macOS run path needs of the POSIX host: the drive table.
#[cfg(target_os = "macos")]
pub mod posix {
    pub use crate::host_posix::files::{mount, mount_at};
    pub use crate::host_posix::set_windowed_mute;
    pub use crate::host_posix::ucrt::set_command_line;

    /// Signals a title event handle (what a fence completion does for `SetEventOnCompletion`).
    pub fn set_event(handle: usize) {
        crate::host_posix::SetEvent(handle as *mut std::ffi::c_void);
    }
}
mod registry;
pub mod runtime;
// shortcut: macOS x86_64 only while `host_posix` is its one user; dstorage's own table (#130)
// can call it once both land, with the gate widened to `not(windows)`.
#[cfg(target_os = "macos")]
mod win32_errors;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use baremetal_gpu::console;

static PRE_EXIT_HOOK: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
static PRE_EXIT_RAN: std::sync::Once = std::sync::Once::new();

/// Registers a one-shot callback invoked right before title-initiated process termination
/// (`ExitProcess`, `TerminateProcess`, UCRT `exit`/`_exit`/`quick_exit`), so the host can drain
/// GPU work and release Metal residency sets before exiting.
pub fn set_pre_exit_hook(hook: fn()) {
    let _ = PRE_EXIT_HOOK.set(hook);
}

#[cfg(target_os = "macos")]
pub use host_posix::set_wait_flush_hook;

pub(crate) fn run_pre_exit_hook() {
    run_pre_exit_hook_once(&PRE_EXIT_HOOK, &PRE_EXIT_RAN);
}

fn run_pre_exit_hook_once(hook: &std::sync::OnceLock<fn()>, ran: &std::sync::Once) {
    if let Some(&f) = hook.get() {
        ran.call_once(f);
    }
}

use baremetal_loader::{ImportResolver, Provenance, Resolution};
use baremetal_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("Sleep")),
            None
        );
    }

    // #510: the RPC runtime's GUID calls are ours, so the DLL itself stays
    // outside the host policy (its own `ws2_32` imports would be a network
    // path `modules::net` never sees).
    #[test]
    fn the_rpc_runtime_is_implemented_here() {
        let r = HleResolver::new(HostPolicy::none());
        for call in [
            "UuidCreate",
            "UuidCreateSequential",
            "UuidFromStringA",
            "UuidFromStringW",
            "UuidToStringA",
            "UuidToStringW",
            "RpcStringFreeA",
            "RpcStringFreeW",
        ] {
            assert_eq!(
                r.classify("rpcrt4.dll", &name(call)),
                Some(Provenance::Hle),
                "{call}"
            );
        }
        // A call we do not implement is not passed to the host either.
        assert_eq!(r.classify("rpcrt4.dll", &name("RpcServerRegisterIf")), None);
    }

    #[test]
    fn pre_exit_hook_runs_idempotently() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static OTHER: AtomicUsize = AtomicUsize::new(0);
        fn first() {
            CALLS.fetch_add(1, Ordering::SeqCst);
        }
        fn second() {
            OTHER.fetch_add(1, Ordering::SeqCst);
        }

        // Running before registration must be a no-op and not burn the Once gate.
        let local_hook = std::sync::OnceLock::new();
        let local_ran = std::sync::Once::new();
        run_pre_exit_hook_once(&local_hook, &local_ran);
        assert_eq!(CALLS.load(Ordering::SeqCst), 0);

        let _ = local_hook.set(first as fn());
        let _ = local_hook.set(second as fn());
        run_pre_exit_hook_once(&local_hook, &local_ran);
        run_pre_exit_hook_once(&local_hook, &local_ran);
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(OTHER.load(Ordering::SeqCst), 0);

        // Public global API: set_pre_exit_hook + run_pre_exit_hook also run at most once.
        static GLOBAL_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn global_first() {
            GLOBAL_CALLS.fetch_add(1, Ordering::SeqCst);
        }
        fn global_second() {
            GLOBAL_CALLS.fetch_add(100, Ordering::SeqCst);
        }
        set_pre_exit_hook(global_first);
        set_pre_exit_hook(global_second);
        run_pre_exit_hook();
        run_pre_exit_hook();
        assert_eq!(GLOBAL_CALLS.load(Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
mod switch_rules_tests;
