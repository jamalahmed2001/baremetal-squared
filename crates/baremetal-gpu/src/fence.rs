//! Fences: a 64-bit value and the events waiting for it, moved by the
//! title's Signals and its queues' (once the work before them has run).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address. Shared completion: render/encode advance this; game waits on it.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and since when. Also the mutex for [`go`].
    waiters: Mutex<Vec<(u64, usize, Instant)>>,
    /// Wakes CPU waits when [`value`] advances (owned by neither game nor render).
    go: Condvar,
    /// The value it was made with: the native host's fence starts there.
    #[cfg(target_os = "macos")]
    initial: u64,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        go: Condvar::new(),
        #[cfg(target_os = "macos")]
        initial,
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(target_os = "macos")]
    crate::native::glue::signal_event(event);
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Fence>(this, |_| {
        #[cfg(target_os = "macos")]
        crate::native::glue::fence_released(this);
    })
}

/// The value the fence was made with.
#[cfg(target_os = "macos")]
pub(crate) fn initial(this: This) -> u64 {
    fence(this).initial
}

/// Synchronises the title's copy of the fence with the native host's current value (called under
/// the title lock, so CPU `Signal`s and GPU completions apply in order, including rewinds).
#[cfg(target_os = "macos")]
pub(crate) fn sync_host(this: This, value: u64) {
    set_if(this, |now| now != value, value);
}

extern "system" fn completed(this: This) -> u64 {
    #[cfg(target_os = "macos")]
    crate::native::glue::fence_poll(this);
    // A title polling for a value: held work that may run now does first.
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    #[cfg(target_os = "macos")]
    crate::native::glue::fence_poll(this);
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(target_os = "macos")]
    if event.is_null() {
        // Block until reached; held work keeps moving meanwhile. shortcut: gives up after a
        // minute (the title's own watchdog is 30 s).
        drop(waiters);
        let reached =
            crate::native::glue::fence_wait(this, value, std::time::Duration::from_secs(60));
        crate::native::glue::fence_poll(this);
        return if reached { S_OK } else { E_NOTIMPL };
    }
    if event.is_null() {
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize, std::time::Instant::now()));
    S_OK
}
/// The title's Signal from the CPU: what queues hold behind a Wait for it
/// may run now (`crate::hold`).
extern "system" fn signal(this: This, value: u64) -> HRESULT {
    #[cfg(target_os = "macos")]
    let hr = if crate::native::glue::fence_signal(this, value) {
        S_OK
    } else {
        set(this, value)
    };
    #[cfg(not(target_os = "macos"))]
    let hr = set(this, value);
    crate::queue::pump_held(crate::queue::Why::Fence);
    hr
}

/// Moves a fence to `value` and wakes the events waiting for it (a queue's
/// Signal, when the work before it has run).
pub(crate) fn set(this: This, value: u64) -> HRESULT {
    set_if(this, |_| true, value)
}

fn set_if(this: This, wanted: impl Fn(u64) -> bool, value: u64) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if !wanted(fence.value.load(Ordering::Acquire)) {
        return S_OK;
    }
    fence.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event, since)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
            #[cfg(windows)]
            {
                WAITED.0.fetch_add(1, Ordering::Relaxed);
                WAITED.1.fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            let _ = since;
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::waited(baremetal_metal::frame_time::Wait::Event, since.elapsed());
        }
        !reached
    });
    fence.go.notify_all();
    S_OK
}

/// Blocks until the shared completed value reaches `want`, without draining render/encode.
#[cfg(target_os = "macos")]
pub(crate) fn wait_until(this: This, want: u64, timeout: Duration) -> bool {
    let fence = fence(this);
    let start = Instant::now();
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if fence.value.load(Ordering::Acquire) >= want {
            return true;
        }
        let left = timeout.saturating_sub(start.elapsed());
        if left.is_zero() {
            return false;
        }
        let (guard, timed) = fence
            .go
            .wait_timeout(waiters, left)
            .unwrap_or_else(|e| e.into_inner());
        waiters = guard;
        if timed.timed_out() && fence.value.load(Ordering::Acquire) < want {
            return false;
        }
    }
}

/// Current shared completed value (no TITLE, no FIFO drain).
#[cfg(target_os = "macos")]
pub(crate) fn completed_value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}

/// Events the title waited on for a fence value, and their summed waits in
/// microseconds (the held-work frame line: work held back shows here as the
/// title's own waits).
#[cfg(windows)]
static WAITED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Events set since the last call and how long they waited, summed.
#[cfg(windows)]
pub(crate) fn take_waited() -> (u64, std::time::Duration) {
    let n = WAITED.0.swap(0, Ordering::Relaxed);
    (n, std::time::Duration::from_micros(WAITED.1.swap(0, Ordering::Relaxed)))
}

/// A fence's value.
#[cfg(any(windows, all(target_os = "macos", test)))]
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}

/// Keeps a fence alive while a queue holds a Signal of it, until
/// [`let_go`].
#[cfg(windows)]
pub(crate) fn keep(this: This) {
    object::add_ref(this);
}
#[cfg(windows)]
pub(crate) fn let_go(this: This) {
    release(this);
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table::new("fence", f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
