//! The platform seam: what `baremetal-loader` and `baremetal-hle` need from the
//! host OS, behind one API. `macos/` uses Mach VM, pthreads and `os_sync`.
//!
//! `docs/native-host.md` lists the Win32 APIs the title's calls still reach
//! directly and the order in which they move here. Memory, threads and
//! synchronisation have landed, plus macOS-only `cpu` and `watch` helpers.
//! On any other OS the crate is empty.

#[cfg(target_os = "macos")]
pub mod cpu;
#[cfg(target_os = "macos")]
pub mod mem;
#[cfg(target_os = "macos")]
pub mod sync;
#[cfg(target_os = "macos")]
pub mod thread;
#[cfg(target_os = "macos")]
pub mod watch;
