#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use baremetal_loader::native::teb::{self, OFF_STACK_BASE, OFF_STACK_LIMIT};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// Observe the exact allocation published in a real thread's TEB. An RSS check
// would depend on how many pages the allocator touches or keeps after free.
static STACK_LIMIT: AtomicUsize = AtomicUsize::new(0);
static STACK_FREED: AtomicBool = AtomicBool::new(false);

struct ObserveStackFree;

// SAFETY: all allocation and deallocation requests are forwarded to System.
unsafe impl GlobalAlloc for ObserveStackFree {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller supplies a valid nonzero layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr as usize == STACK_LIMIT.load(Ordering::Relaxed) {
            STACK_FREED.store(true, Ordering::Relaxed);
        }
        // SAFETY: ptr and layout came from the same allocator.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: ObserveStackFree = ObserveStackFree;

#[test]
fn exiting_thread_frees_its_lifted_guest_stack() {
    std::thread::spawn(|| {
        let teb = teb::current();
        // SAFETY: both fields are initialized and aligned in this thread's live TEB.
        let (limit, base) = unsafe {
            (
                teb.add(OFF_STACK_LIMIT).cast::<usize>().read(),
                teb.add(OFF_STACK_BASE).cast::<usize>().read(),
            )
        };
        assert_ne!(limit, 0);
        assert_eq!(limit % 0x4000, 0);
        assert_eq!(base - limit, 16 << 20);
        STACK_LIMIT.store(limit, Ordering::Relaxed);
        assert!(!STACK_FREED.load(Ordering::Relaxed));
    })
    .join()
    .unwrap();
    assert!(
        STACK_FREED.load(Ordering::Relaxed),
        "thread exit leaked the guest stack"
    );
}
