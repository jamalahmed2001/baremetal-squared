//! Native Metal backend for baremetal-gpu (macOS only; empty on other targets).
//!
//! `backend` is the platform-neutral seam, `metal` its Metal implementation, `msc` the Metal Shader
//! Converter loaded at run time, `mem` page-aligned host reservations for tests and probes.

pub use baremetal_backend::{backend, resources};
#[cfg(target_os = "macos")]
mod archive;
#[cfg(target_os = "macos")]
pub use archive::{archive_counts, compile_cpu_time, is_compiler_crash, save_pipeline_archives};
#[cfg(any(target_os = "macos", test))]
mod residency;
#[cfg(any(target_os = "macos", test))]
mod dense;
#[cfg(target_os = "macos")]
pub(crate) mod conservative_dilate;
#[cfg(target_os = "macos")]
pub(crate) mod detile;
#[cfg(target_os = "macos")]
pub(crate) mod encode_parallel;
pub mod disk;
pub mod present_pair;
#[cfg(target_os = "macos")]
mod bvh_decode;
#[cfg(target_os = "macos")]
pub mod bvh_metal;
#[cfg(target_os = "macos")]
pub(crate) mod rt_gpu_sanitize;
#[cfg(target_os = "macos")]
pub mod frame_time;
#[cfg(target_os = "macos")]
pub mod gfx;
#[cfg(target_os = "macos")]
pub mod guest_reject;
#[cfg(target_os = "macos")]
pub mod mem;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub(crate) mod mtl4;
#[cfg(target_os = "macos")]
pub use mtl4::{
    flush_mtl4_open_batches_now, flush_mtl4_open_batches_with_fills_now,
    flush_mtl4_open_batches_with_signals_or_fills_now,
    has_any_open_batch as has_any_mtl4_open_batch,
};
#[cfg(target_os = "macos")]
pub mod metalfx_temporal;
#[cfg(target_os = "macos")]
pub mod metalfx_interpolate;
#[cfg(target_os = "macos")]
pub mod memory_trace;
#[cfg(target_os = "macos")]
pub mod msc;
#[cfg(target_os = "macos")]
mod pass_timing;
#[cfg(target_os = "macos")]
pub mod present;
#[cfg(target_os = "macos")]
mod present_cut;
#[cfg(target_os = "macos")]
mod present_defer;
#[cfg(target_os = "macos")]
mod present_interp;
