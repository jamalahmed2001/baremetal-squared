//! pthread implementation of `thread` (through `std::thread`, which wraps
//! them and takes the stack size).

use std::io;
use std::os::unix::thread::JoinHandleExt;
use std::time::Duration;

unsafe extern "C" {
    fn pthread_threadid_np(thread: usize, id: *mut u64) -> i32;
    fn pthread_self() -> usize;
    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
    fn pthread_get_qos_class_np(thread: usize, qos: *mut u32, relative_priority: *mut i32) -> i32;
}

/// `QOS_CLASS_USER_INTERACTIVE` in `<sys/qos.h>`.
pub const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
/// `QOS_CLASS_DEFAULT` in `<sys/qos.h>`.
pub const QOS_CLASS_DEFAULT: u32 = 0x15;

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

/// The calling thread's OS id (cached per thread since OS thread IDs are invariant for a thread's lifetime).
pub fn current_id() -> u32 {
    thread_local! {
        static TID: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    TID.with(|cached| {
        let tid = cached.get();
        if tid != 0 {
            return tid;
        }
        let mut id = 0;
        // SAFETY: 0 names the calling thread; local out-pointer.
        unsafe { pthread_threadid_np(0, &mut id) };
        let tid = id as u32;
        if tid != 0 {
            cached.set(tid);
        }
        tid
    })
}

pub fn sleep(time: Duration) {
    std::thread::sleep(time);
}

/// Schedules the calling thread at `QOS_CLASS_USER_INTERACTIVE` so macOS treats
/// frame-driving title threads as interactive work (#29).
pub fn set_user_interactive() {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // SAFETY: documented libSystem call for the calling thread only.
    let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    if rc != 0 && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "baremetal: pthread_set_qos_class_self_np({QOS_CLASS_USER_INTERACTIVE:#x}) returned {rc}"
        );
    }
}

/// The calling thread's macOS QoS class (`<sys/qos.h>`).
pub fn current_qos_class() -> u32 {
    current_qos().0
}

/// The calling thread's macOS QoS class and its relative priority (0 to -15).
pub fn current_qos() -> (u32, i32) {
    let (mut qos, mut rel) = (0u32, 0i32);
    // SAFETY: `pthread_self()` names the calling thread; local out-pointers.
    unsafe {
        pthread_get_qos_class_np(pthread_self(), &mut qos, &mut rel);
    }
    (qos, rel)
}

/// Runs the calling thread at the lowest priority of the default QoS class: below the title's
/// threads, so its frame work goes first when cores are short. Not the utility class, which
/// keeps a thread on the efficiency cores: there a pool of 16 shader prewarm threads translated each shader about twice
/// as slowly as six at the default (220 against 100 ms in a run), with the title's thread waiting
/// on the shaders it needed.
pub fn lower_priority() {
    // -15 is the lowest relative priority the class allows.
    // SAFETY: libSystem's documented call, for the calling thread only.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, -15) };
}

/// Applies `mode` to a frame-driving thread (`title-main` or the presenting thread).
pub fn apply_frame_thread_qos_for(mode: super::TitleQos) {
    if matches!(mode, super::TitleQos::Frame | super::TitleQos::All) {
        set_user_interactive();
    }
}

/// Promotes the calling frame-driving thread (`title-main` or the presenting thread) once
/// according to `BAREMETAL_TITLE_QOS` (#29).
pub fn promote_frame_thread() {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    DONE.with(|done| {
        if !done.replace(true) {
            apply_frame_thread_qos_for(super::TitleQos::configured());
        }
    });
}

/// Applies `mode` to a general `CreateThread` worker.
pub fn apply_worker_thread_qos_for(mode: super::TitleQos) {
    if mode == super::TitleQos::All {
        set_user_interactive();
    }
}

/// Promotes the calling `CreateThread` worker when `BAREMETAL_TITLE_QOS=all` (#29).
pub fn promote_worker_thread() {
    apply_worker_thread_qos_for(super::TitleQos::configured());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_id_caches_distinct_nonzero_thread_ids() {
        let main1 = current_id();
        let main2 = current_id();
        assert_ne!(main1, 0);
        assert_eq!(main1, main2);
        let child = std::thread::spawn(|| {
            let a = current_id();
            let b = current_id();
            assert_ne!(a, 0);
            assert_eq!(a, b);
            a
        })
        .join()
        .unwrap();
        assert_ne!(child, main1);
    }
}
