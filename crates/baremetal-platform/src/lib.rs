//! The platform seam: what `baremetal-loader` and `baremetal-hle` need from the
//! host OS, behind one API with two implementations.
//!
//! * `win32/` calls the Windows API exactly as the loader and runtime did
//!   before (Wine and Windows hosts);
//! * `macos/` uses Mach VM, pthreads and `os_sync` (native macOS host).
//!
//! `docs/native-host.md` lists every Win32 API still called directly and the
//! order in which they move here. Memory, threads and synchronisation have
//! landed on Windows and macOS, plus macOS-only `cpu` and `watch` helpers.
//! On any other OS the crate is empty.

#[cfg(target_os = "macos")]
pub mod cpu;
#[cfg(any(windows, target_os = "macos"))]
pub mod mem;
#[cfg(any(windows, target_os = "macos"))]
pub mod sync;
#[cfg(any(windows, target_os = "macos"))]
pub mod thread;
#[cfg(target_os = "macos")]
pub mod tex_trap;
#[cfg(target_os = "macos")]
pub mod watch;
