//! pthread implementation of `thread` (through `std::thread`, which wraps
//! them and takes the stack size).

use std::ffi::c_void;
use std::io;
use std::os::unix::thread::JoinHandleExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use crate::qos::{self, HostQosRole, QosClass, ThreadQosMode};

unsafe extern "C" {
    fn pthread_threadid_np(thread: usize, id: *mut u64) -> i32;
    fn pthread_self() -> usize;
    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
    fn pthread_get_qos_class_np(thread: usize, qos: *mut u32, relative_priority: *mut i32) -> i32;
    fn os_workgroup_parallel_create(name: *const u8, attr: *mut c_void) -> *mut c_void;
    fn os_workgroup_join(wg: *mut c_void, token_out: *mut JoinToken) -> i32;
    fn os_workgroup_leave(wg: *mut c_void, token: *mut JoinToken);
}

/// `os_workgroup_join_token_opaque_s` on LP64 (`os/workgroup_base.h`).
#[repr(C)]
struct JoinToken {
    sig: u32,
    opaque: [u8; 36],
}

struct WorkgroupMembership {
    wg: usize,
    token: JoinToken,
}

impl Drop for WorkgroupMembership {
    fn drop(&mut self) {
        // SAFETY: token from a matching join on this thread; leave before thread exit.
        unsafe { os_workgroup_leave(self.wg as *mut c_void, &mut self.token) };
    }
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

fn frame_workgroup() -> Option<usize> {
    static WG: OnceLock<usize> = OnceLock::new();
    let p = *WG.get_or_init(|| {
        // SAFETY: null attr → default; name is a static C string.
        let wg = unsafe {
            os_workgroup_parallel_create(c"victory.frame".as_ptr().cast(), std::ptr::null_mut())
        };
        if wg.is_null() {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("victory: os_workgroup_parallel_create(victory.frame) failed");
            }
            0
        } else {
            wg as usize
        }
    });
    (p != 0).then_some(p)
}

fn join_frame_workgroup_once() {
    thread_local! {
        static MEMBER: std::cell::RefCell<Option<WorkgroupMembership>> =
            const { std::cell::RefCell::new(None) };
    }
    MEMBER.with(|slot| {
        if slot.borrow().is_some() {
            return;
        }
        let Some(wg) = frame_workgroup() else {
            return;
        };
        let mut token = JoinToken {
            sig: 0,
            opaque: [0; 36],
        };
        // SAFETY: process-owned workgroup; token filled for a later leave on this thread.
        let rc = unsafe { os_workgroup_join(wg as *mut c_void, &mut token) };
        if rc != 0 {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("victory: os_workgroup_join(victory.frame) returned {rc}");
            }
            return;
        }
        *slot.borrow_mut() = Some(WorkgroupMembership { wg, token });
    });
}

/// Apply `want` on this thread when `=map`. `=check` only logs (no mutation).
pub fn apply_self_qos(want: QosClass, mode: ThreadQosMode) -> bool {
    if !mode.applies() {
        return false;
    }
    if !mode.mutates() {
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
    true
}

/// Apply a Win32 priority mapping on the calling thread when the switch is on.
pub fn apply_win_priority(priority: i32) -> bool {
    let mode = ThreadQosMode::configured();
    if !mode.applies() {
        return false;
    }
    if mode == ThreadQosMode::Check {
        eprintln!("{}", qos::format_win_plan(priority));
        return false;
    }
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
        if done.replace(true) {
            return;
        }
        if mode == ThreadQosMode::Check {
            let name = std::thread::current()
                .name()
                .unwrap_or(role.as_str())
                .to_owned();
            eprintln!("{}", qos::format_host_plan(&name, role));
            return;
        }
        if apply_self_qos(qos::qos_for_host_role(role), mode)
            && matches!(role, HostQosRole::Interactive | HostQosRole::Worker)
        {
            join_frame_workgroup_once();
        }
    });
}

/// Look up the fixed host table by thread name and apply (or log under `=check`).
pub fn apply_named_host_role(name: &str) {
    if let Some(role) = qos::host_role_for_thread_name(name) {
        apply_host_role(role);
    }
}
