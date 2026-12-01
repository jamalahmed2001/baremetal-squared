//! pthread implementation of `thread` (through `std::thread`, which wraps
//! them and takes the stack size).

use std::io;
use std::os::unix::thread::JoinHandleExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::qos::{self, HostQosRole, QosClass, ThreadQosMode};

unsafe extern "C" {
    fn pthread_threadid_np(thread: usize, id: *mut u64) -> i32;
    fn pthread_self() -> usize;
    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
    fn pthread_get_qos_class_np(thread: usize, qos: *mut u32, relative_priority: *mut i32) -> i32;
}

/// A thread started by [`spawn`].
#[derive(Debug)]
pub struct Thread {
    handle: std::thread::JoinHandle<u32>,
    id: u32,
}

/// Starts a thread named `name` with a stack of `stack_size` bytes that
/// runs `f`; `f`'s result is the thread's exit code.
pub fn spawn(
    name: &str,
    stack_size: usize,
    f: impl FnOnce() -> u32 + Send + 'static,
) -> io::Result<Thread> {
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(stack_size)
        .spawn(f)?;
    let mut id = 0;
    // SAFETY: a live thread's pthread_t and a local out-pointer.
    unsafe { pthread_threadid_np(handle.as_pthread_t(), &mut id) };
    Ok(Thread {
        handle,
        id: id as u32,
    })
}

impl Thread {
    /// The OS thread id, as `current_id` returns on that thread.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Waits for the thread and returns its exit code (`u32::MAX` if it panicked).
    pub fn join(self) -> u32 {
        self.handle.join().unwrap_or(u32::MAX)
    }
}

/// The calling thread's OS id.
pub fn current_id() -> u32 {
    let mut id = 0;
    // SAFETY: 0 names the calling thread; local out-pointer.
    unsafe { pthread_threadid_np(0, &mut id) };
    id as u32
}

pub fn sleep(time: Duration) {
    std::thread::sleep(time);
}

/// The calling thread's macOS QoS class and relative priority.
pub fn current_qos() -> (u32, i32) {
    let (mut qos, mut rel) = (0u32, 0i32);
    // SAFETY: `pthread_self()` names the calling thread; local out-pointers.
    unsafe {
        pthread_get_qos_class_np(pthread_self(), &mut qos, &mut rel);
    }
    (qos, rel)
}

fn set_self_qos(qos: QosClass) -> i32 {
    // SAFETY: libSystem call for the calling thread only.
    unsafe { pthread_set_qos_class_self_np(qos.class, qos.relative) }
}

/// Apply `want` on this thread. In `check` mode, revert to default on mismatch.
pub fn apply_self_qos(want: QosClass, mode: ThreadQosMode) -> bool {
    if !mode.applies() {
        return false;
    }
    let rc = set_self_qos(want);
    if rc != 0 {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "victory: pthread_set_qos_class_self_np({:#x}, {}) returned {rc}",
                want.class, want.relative
            );
        }
        return false;
    }
    if mode != ThreadQosMode::Check {
        return true;
    }
    let (got, _) = current_qos();
    if got == want.class {
        return true;
    }
    let _ = set_self_qos(QosClass::new(qos::QOS_CLASS_DEFAULT, 0));
    static CHECK_WARNED: AtomicBool = AtomicBool::new(false);
    if !CHECK_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "victory: VICTORY_THREAD_QOS=check mismatch want={:#x} got={got:#x}; reverted",
            want.class
        );
    }
    false
}

/// Apply a Win32 priority mapping on the calling thread when the switch is on.
pub fn apply_win_priority(priority: i32) -> bool {
    let mode = ThreadQosMode::configured();
    apply_self_qos(qos::qos_for_win_priority(priority), mode)
}

/// Apply a host role mapping once per calling thread when the switch is on.
pub fn apply_host_role(role: HostQosRole) {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let mode = ThreadQosMode::configured();
    if !mode.applies() {
        return;
    }
    DONE.with(|done| {
        if !done.replace(true) {
            apply_self_qos(qos::qos_for_host_role(role), mode);
        }
    });
}
