//! Title-tex NO_ACCESS trap: loader SIGSEGV/SIGBUS → [`on_fault`]; gpu registers the restore hook.

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static HOOK: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

pub type FaultHook = fn(addr: usize, is_write: bool) -> bool;

pub fn set_hook(hook: Option<FaultHook>) {
    match hook {
        Some(h) => {
            HOOK.store(h as *mut (), Ordering::Release);
            ACTIVE.store(true, Ordering::Release);
        }
        None => {
            ACTIVE.store(false, Ordering::Release);
            HOOK.store(std::ptr::null_mut(), Ordering::Release);
        }
    }
}

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub fn on_fault(addr: usize, is_write: bool) -> bool {
    if !active() {
        return false;
    }
    let p = HOOK.load(Ordering::Acquire);
    if p.is_null() {
        return false;
    }
    // SAFETY: set_hook stores only FaultHook or null.
    let hook: FaultHook = unsafe { std::mem::transmute(p) };
    hook(addr, is_write)
}
