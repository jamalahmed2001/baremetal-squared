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
pub mod disk;
#[cfg(target_os = "macos")]
mod encode_stats;
#[cfg(target_os = "macos")]
mod frame_completion;
#[cfg(target_os = "macos")]
pub mod frame_replay;
#[cfg(target_os = "macos")]
mod bvh_decode;
#[cfg(target_os = "macos")]
pub mod bvh_metal;
#[cfg(target_os = "macos")]
pub mod frame_time;
#[cfg(target_os = "macos")]
pub mod gfx;
#[cfg(target_os = "macos")]
pub mod mem;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub use metal::low_memory_host;
#[cfg(target_os = "macos")]
mod packet_backing;
#[cfg(target_os = "macos")]
pub mod metalfx_interpolation;
#[cfg(target_os = "macos")]
pub mod metalfx_temporal;
#[cfg(target_os = "macos")]
pub mod memory_trace;
#[cfg(target_os = "macos")]
pub mod msc;
#[cfg(target_os = "macos")]
mod pass_timing;
#[cfg(target_os = "macos")]
pub mod present;
#[cfg(target_os = "macos")]
pub mod texture_upload;
