//! The native host: baremetal-gpu's work for a host GPU API reached through `baremetal_backend`'s
//! traits instead of `windows::Win32::Graphics::Direct3D12`. Platform neutral and generic over the
//! backend, so it builds (and is linted) on the Windows target too; on macOS it is instantiated with
//! `baremetal_metal::metal::Metal` ([`Host`]). The D3D12 host (`host.rs`, `draw.rs`, ...) is untouched.
//!
//! Module selection is by `cfg`, not at run time: `crate::host` and everything under it exist only
//! with `cfg(windows)`, and this module is what a macOS build links the title-facing objects
//! (`list.rs`, `queue.rs`, `fence.rs`) to.
//!
//! [`memory`] title memory as zero-copy pools (no shadow, watch or copy-back), [`descriptors`]
//! the title's views for the backend, [`list`] a command list, [`host`] queues, pipelines, heaps and
//! submission, [`title`] the title's queues, fences and lists on top of them; `glue` (macOS) is
//! the one instance the title-facing objects call, and its [`pool_observer`] is what the runtime's
//! physical-memory observer forwards to.

/// Whether environment variable `$name` is set, read once per call site (draws ask per draw).
/// For an on/off switch use `baremetal_core::env_on!` instead: it reads `1` (any non-zero number)
/// as on, `0`, empty and unset as off, and warns once on any other value (#276).
macro_rules! env_set {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

/// Whether the pass trace's window is open (`BAREMETAL_TRACE_PASSES`, see `glue::pass_present`):
/// false unless that variable is set, so every pass-trace line costs one relaxed load otherwise.
static PASS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn pass_on() -> bool {
    PASS_ON.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(target_os = "macos")]
mod ab;
pub mod addr;
pub mod console_state;
mod command_verify;
pub(crate) mod content_hash;
pub mod cpu_kind;
pub mod cpu_watch;
pub(crate) mod descriptor_trace;
mod fast_trace;
pub mod descriptors;
pub(crate) mod dropped_work;
mod slab_trace;
mod span_mru;
pub mod freed;
mod entries;
mod fence_access;
pub(super) mod exposure;
pub(super) mod rcp_fast;
pub(super) mod selective_isa;
#[cfg(target_os = "macos")]
pub(crate) mod ambient;
#[cfg(target_os = "macos")]
pub(crate) mod bvh_copy_trace;
#[cfg(target_os = "macos")]
pub mod hw_rt;
#[cfg(target_os = "macos")]
pub mod hw_rt_decode;
#[cfg(target_os = "macos")]
mod hw_rt_feed;
#[cfg(target_os = "macos")]
mod packet_prep;
#[cfg(target_os = "macos")]
mod dispatch_how;
#[cfg(target_os = "macos")]
pub(crate) mod glue;
#[cfg(target_os = "macos")]
pub(crate) mod offlock_prep;
#[cfg(target_os = "macos")]
mod pump_offlock;
#[cfg(target_os = "macos")]
pub(crate) mod rec_trace;
#[cfg(target_os = "macos")]
mod present_dump;
#[cfg(target_os = "macos")]
mod metalfx;
pub mod prep_error;
#[cfg(target_os = "macos")]
mod root_words;
pub mod host;
pub(super) mod interval_index;
#[cfg(target_os = "macos")]
pub(crate) use command_verify::PrepMode as GuestMode;
#[cfg(target_os = "macos")]
pub(crate) mod ic_trace;
pub mod list;
#[cfg(target_os = "macos")]
pub(crate) mod list_local;
pub(super) mod value_writes;
pub mod memory;
pub use memory::set_pool_release_hook;
#[cfg(target_os = "macos")]
pub mod offline;
#[cfg(target_os = "macos")]
pub mod pipeline_manifest;
#[cfg(target_os = "macos")]
mod pipeline_trace;
pub(super) mod pool_chunks;
mod prep_slot;
pub mod shaders;
pub mod silent;
pub mod state;
pub mod textures;
pub use textures::{scanner_stopped, stop_scanner};
#[cfg(target_os = "macos")]
mod timer_wake;
#[cfg(target_os = "macos")] // textures.rs only builds the write watch on macOS
pub use textures::{note_texture_copy, note_texture_write};
#[cfg(target_os = "macos")]
pub use glue::note_descriptor_copy;
pub mod title;
pub(crate) mod twin;
#[cfg(target_os = "macos")]
pub(crate) mod uav_clear;
#[cfg(target_os = "macos")]
mod uav_clear_regions;

#[cfg(target_os = "macos")]
pub type Host = host::NativeHost<baremetal_metal::metal::Metal>;

#[cfg(target_os = "macos")]
pub use glue::{
    PreparedCompute, create_layer, frame_stats, frames_presented, last_frame, pass_key,
    pool_observer, pools, prepare_compute, set_event_hook, set_layer, shader_stats,
};
/// For the window title: generated pictures shown, with `BAREMETAL_PRESENT_INTERPOLATION=on`.
#[cfg(target_os = "macos")]
pub use baremetal_metal::present::generated_shown;

#[cfg(target_os = "macos")]
fn fence_offlock() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::FENCE_OFFLOCK)
}

/// Whether small reads of pool-backed title memory skip the kernel call
/// (`BAREMETAL_PLAIN_READS`, off by default; [`memory::PoolTable::read_plain`]).
#[cfg(target_os = "macos")]
fn plain_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ab::Switch::PlainReads.enabled(*ON.get_or_init(|| baremetal_core::switches::PLAIN_READS.on()))
}

/// Whether reads that one title pool shows, of any length, copy from the pool's own mapping
/// without the table's lock ([`memory::PoolTable::read_pool`]). On by default since 10.12.: reading
/// fell from 15–20 % to 5–7 % of the submit thread (7 profiles); `BAREMETAL_POOL_READS=0` turns it off.
#[cfg(target_os = "macos")]
fn pool_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // shortcut: off in unit tests, whose pools free their memory without `pool_released` (the
    // runtime never does); `read_pool` has tests of its own. Upgrade if tests release their pools.
    *ON.get_or_init(|| match std::env::var("BAREMETAL_POOL_READS").as_deref() {
        Ok(v) => v != "0",
        Err(_) => !cfg!(test),
    })
}

/// Reads `out.len()` bytes at `at` from this process, false if they cannot be read (unmapped
/// memory: the kernel checks, nothing faults).
///
/// With `BAREMETAL_PLAIN_READS=1` a read of at most [`memory::PLAIN_READ_MAX`] bytes that one
/// title pool shows is copied from the pool's own mapping instead (no kernel call; a
/// `mach_vm_read_overwrite` of 256 bytes cost about 0.8 us against 0.08 us for the copy when
/// measured). Texture probes and descriptor record loads make tens of thousands of these reads a
/// frame. The frame-time line counts both kinds (`plain_reads`, `kernel_reads`).
pub fn safe_read(at: *const u8, out: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        use baremetal_metal::frame_time::{Metric, count};
        if pool_reads() && glue::pools().read_pool(at as usize, out) {
            count(Metric::PlainReads, 1);
            return true;
        }
        if plain_reads() && glue::pools().read_plain(at as usize, out) {
            count(Metric::PlainReads, 1);
            return true;
        }
        count(Metric::KernelReads, 1);
        kernel_read(at, out)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, out);
        false
    }
}

/// [`safe_read`] by the kernel: `mach_vm_read_overwrite` checks the source range, nothing faults.
#[cfg(target_os = "macos")]
fn kernel_read(at: *const u8, out: &mut [u8]) -> bool {
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(
                task: u32,
                address: u64,
                size: u64,
                data: u64,
                out_size: *mut u64,
            ) -> i32;
        }
        let mut got = 0u64;
        // SAFETY: `out` is writable for its length; the kernel validates the source range.
        let r = unsafe {
            mach_vm_read_overwrite(
                mach_task_self_,
                at as u64,
                out.len() as u64,
                out.as_mut_ptr() as u64,
                &mut got,
            )
        };
        r == 0 && got == out.len() as u64
    }
}

/// Whether all of `[at, at + len)` is mapped readable in this process now (one kernel query a
/// region; nothing is read). `false` where the host cannot ask.
pub fn readable(at: u64, len: u64) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_region(
                task: u32,
                address: *mut u64,
                size: *mut u64,
                flavor: i32,
                info: *mut i32,
                count: *mut u32,
                object_name: *mut u32,
            ) -> i32;
        }
        /// `VM_REGION_BASIC_INFO_64` and its count of 32-bit words; `VM_PROT_READ`.
        const BASIC_INFO_64: i32 = 9;
        const BASIC_INFO_COUNT_64: u32 = 9;
        const PROT_READ: i32 = 1;
        let Some(end) = at.checked_add(len) else { return false };
        let mut next = at;
        while next < end {
            let (mut address, mut size, mut info, mut count, mut name) = (next, 0u64, [0i32; 16], BASIC_INFO_COUNT_64, 0u32);
            // SAFETY: out-parameters of the sizes the call writes; the kernel validates the address.
            let r = unsafe {
                mach_vm_region(mach_task_self_, &mut address, &mut size, BASIC_INFO_64, info.as_mut_ptr(), &mut count, &mut name)
            };
            // The region at or after `next`: a later start is a hole. `info[0]` is `protection`.
            if r != 0 || address > next || info[0] & PROT_READ == 0 || size == 0 {
                return false;
            }
            let Some(region_end) = address.checked_add(size) else { return true };
            next = region_end;
        }
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, len);
        false
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;

#[cfg(test)]
mod vertex_tests;

#[cfg(all(test, target_os = "macos"))]
mod refusal_tests;
