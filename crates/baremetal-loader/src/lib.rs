//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure, portable): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it); this step is Windows-only;
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`baremetal-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.
//!
//! On macOS there is no Windows loader: [`native`] maps, relocates and binds
//! the image itself and runs its recompiled arm64 code, with no Wine.

pub mod frame_delta;
#[cfg(target_os = "macos")]
pub mod native;
pub mod prepare;
pub mod resolve;
pub mod resolution;

pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{
    BindReport, ImportResolver, MissingImport, Provenance, Resolution, UnimplementedPolicy,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
/// `DLL_THREAD_ATTACH`.
pub const DLL_THREAD_ATTACH: u32 = 2;
/// `DLL_THREAD_DETACH`.
pub const DLL_THREAD_DETACH: u32 = 3;

#[cfg(test)]
mod switch_rules_tests;
