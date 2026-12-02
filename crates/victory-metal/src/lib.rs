//! Native Metal backend for victory-gpu (macOS only; empty on other targets).
//!
//! `backend` is the platform-neutral seam, `metal` its Metal implementation, `msc` the Metal Shader
//! Converter loaded at run time, `mem` page-aligned host reservations for tests and probes.

pub use victory_backend::{backend, resources};
#[cfg(target_os = "macos")]
mod archive;
#[cfg(target_os = "macos")]
pub use archive::{
    counts as pipeline_archive_counts, is_compiler_crash, pipe_async, PipeAsync,
};
#[cfg(any(target_os = "macos", test))]
mod residency;
#[cfg(any(target_os = "macos", test))]
mod dense;
pub mod disk;
#[cfg(target_os = "macos")]
pub mod frame_time;
#[cfg(target_os = "macos")]
pub mod encode;
#[cfg(target_os = "macos")]
pub mod efficiency;
#[cfg(target_os = "macos")]
pub mod frame_replay;
#[cfg(target_os = "macos")]
pub mod gpu_passes;
#[cfg(target_os = "macos")]
pub mod wave_gap;
#[cfg(target_os = "macos")]
pub mod gfx;
#[cfg(target_os = "macos")]
pub mod order_wait;
#[cfg(target_os = "macos")]
pub mod guest_write;
#[cfg(target_os = "macos")]
pub mod fill_order;
#[cfg(target_os = "macos")]
pub use gfx::{device_failed, note_command_buffer_failed, with_gate_count};
#[cfg(target_os = "macos")]
pub use order_wait::{
    HeldMemWait, OrderWaitCb, OrderWaitMode, TitleOrderState, encode_queue_order_event,
    format_order_wait_join, order_wait_mode, order_wait_traced,
};
#[cfg(target_os = "macos")]
pub mod icb;
#[cfg(target_os = "macos")]
pub mod mem;
#[cfg(target_os = "macos")]
pub mod physical;
#[cfg(target_os = "macos")]
pub use physical::{MetalPhysicalHeap, metal_detach_view, metal_physical_heaps};
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub mod metalfx;
#[cfg(target_os = "macos")]
pub mod msc;
#[cfg(target_os = "macos")]
pub mod pipeline_hold;
#[cfg(target_os = "macos")]
pub mod present;
