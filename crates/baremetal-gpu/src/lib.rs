//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

pub mod clock;
pub mod console;
pub mod descriptor;
pub mod device;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod hold;
pub mod kit;
mod linked_cache;
pub mod list;
pub mod object;
pub mod pipeline;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(test)]
mod ranges;
pub mod resource;
pub mod root;
pub mod root_trace;
mod rootser;
mod sampler;
#[cfg(target_os = "macos")]
pub mod shader_cache;
#[cfg(target_os = "macos")]
mod prewarm;
pub mod signature;
mod switch;
#[cfg(target_os = "macos")]
mod variant;
pub mod native;

/// Stops the background texture scanner, then wakes and drains the GPU's queued work before the
/// process exits (`baremetal_metal::gfx::stop_gpu`).
#[cfg(target_os = "macos")]
pub fn stop_gpu(wait: std::time::Duration, longest: std::time::Duration) -> (usize, usize) {
    native::textures::stop_scanner();
    baremetal_metal::gfx::stop_gpu(wait, longest)
}
/// Writes the pipelines still queued for the archives before the process exits
/// (`baremetal_metal::save_pipeline_archives`, #217).
#[cfg(target_os = "macos")]
pub use baremetal_metal::save_pipeline_archives;
/// Immediately commits open batched Metal 4 command buffers across queues (unconditionally or
/// filtered to queues carrying fills/signals).
#[cfg(target_os = "macos")]
pub use baremetal_metal::{
    flush_mtl4_open_batches_now, flush_mtl4_open_batches_with_fills_now,
    flush_mtl4_open_batches_with_signals_or_fills_now,
};

/// Window presentation signals shared with the native AppKit host.
#[cfg(target_os = "macos")]
pub use baremetal_metal::present::{
    dump_next_generated, first_window_drawable_presented, set_window_hidden,
    watch_first_window_drawable,
};
