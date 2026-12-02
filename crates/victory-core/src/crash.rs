//! Crash-time help from crates the loader does not depend on.

use std::sync::OnceLock;

/// Describes a title address at a crash: whether GPU memory holds it and which buffer views
/// name it (set by the app from the GPU crate). Must not block.
pub static DESCRIBE_ADDRESS: OnceLock<fn(u64) -> Option<String>> = OnceLock::new();

/// Who owns title memory at `at` for `av-trace` (try-lock only; set by the app).
pub static OWNERS_AT: OnceLock<fn(u64) -> String> = OnceLock::new();

/// Live title-span cover for `av-trace` (`VICTORY_TRACE_TITLE_WRITE`; set by the app).
pub static SPAN_COVER_AT: OnceLock<fn(u64) -> String> = OnceLock::new();

/// Freed-allocator cover for `av-trace` (`VICTORY_TRACE_FREED`; set by the app).
pub static FREED_AT: OnceLock<fn(u64) -> String> = OnceLock::new();

/// [`DESCRIBE_ADDRESS`]'s text for `at`, if it is set and has something to say.
pub fn describe(at: u64) -> Option<String> {
    DESCRIBE_ADDRESS.get().and_then(|f| f(at))
}

/// [`OWNERS_AT`] for `at`, or `owners=none-checked:unset` when unwired.
pub fn owners_at(at: u64) -> String {
    OWNERS_AT
        .get()
        .map(|f| f(at))
        .unwrap_or_else(|| "owners=none-checked:unset".into())
}

/// [`SPAN_COVER_AT`] for `at`, or `none` when unwired.
pub fn span_cover_at(at: u64) -> String {
    SPAN_COVER_AT
        .get()
        .map(|f| f(at))
        .unwrap_or_else(|| "none".into())
}

/// [`FREED_AT`] for `at`, or `off` when unwired.
pub fn freed_at(at: u64) -> String {
    FREED_AT
        .get()
        .map(|f| f(at))
        .unwrap_or_else(|| "off".into())
}

/// Reads `out.len()` bytes at `at`, false if they cannot be read (the kernel checks; nothing
/// faults).
pub fn read(at: u64, out: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
        }
        let mut got = 0u64;
        // SAFETY: the kernel copies at most `out.len()` bytes into `out`.
        let kr = unsafe {
            mach_vm_read_overwrite(mach_task_self_, at, out.len() as u64, out.as_mut_ptr() as u64, &mut got)
        };
        kr == 0 && got == out.len() as u64
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, out);
        false
    }
}
