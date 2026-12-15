//! Host Rust allocator: system by default, mimalloc when `BAREMETAL_MIMALLOC=1` (#1083).
//! Choice is fixed at first alloc (via getenv; switch registry allocates).

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU8, Ordering};

const UNDECIDED: u8 = 0;
const SYSTEM: u8 = 1;
const MIMALLOC: u8 = 2;

static CHOICE: AtomicU8 = AtomicU8::new(UNDECIDED);

unsafe extern "C" {
    fn getenv(name: *const c_char) -> *const c_char;
}

fn wants_mimalloc(value: Option<&[u8]>) -> bool {
    value == Some(b"1".as_slice())
}

#[inline]
fn mimalloc_on() -> bool {
    match CHOICE.load(Ordering::Relaxed) {
        SYSTEM => false,
        MIMALLOC => true,
        _ => choose(),
    }
}

#[cold]
fn choose() -> bool {
    // SAFETY: getenv returns null or a NUL-terminated string; allocates nothing.
    let value = unsafe {
        let p = getenv(c"BAREMETAL_MIMALLOC".as_ptr());
        (!p.is_null()).then(|| CStr::from_ptr(p).to_bytes())
    };
    let want = if wants_mimalloc(value) {
        MIMALLOC
    } else {
        SYSTEM
    };
    match CHOICE.compare_exchange(UNDECIDED, want, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => want == MIMALLOC,
        Err(chosen) => chosen == MIMALLOC,
    }
}

pub(crate) fn uses_mimalloc() -> bool {
    mimalloc_on()
}

pub(crate) struct HostAlloc;

// SAFETY: one allocator chosen before first block and never changed.
unsafe impl GlobalAlloc for HostAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.alloc(layout)
            } else {
                System.alloc(layout)
            }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.alloc_zeroed(layout)
            } else {
                System.alloc_zeroed(layout)
            }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.dealloc(ptr, layout)
            } else {
                System.dealloc(ptr, layout)
            }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.realloc(ptr, layout, new_size)
            } else {
                System.realloc(ptr, layout, new_size)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::wants_mimalloc;

    #[test]
    fn only_exactly_one_turns_mimalloc_on() {
        assert!(wants_mimalloc(Some(b"1")));
        for value in [
            None,
            Some(&b""[..]),
            Some(b"0"),
            Some(b"on"),
            Some(b"true"),
            Some(b"11"),
            Some(b" 1"),
        ] {
            assert!(!wants_mimalloc(value), "{value:?}");
        }
    }
}
