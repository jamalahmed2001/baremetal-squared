//! Calls into title code on the arm64 host. The title is recompiled (`baremetal-rt`), not run by the CPU, so
//! there is no bridge: a call is `rt_call_guest`. The runtime lives in a crate this one cannot depend on
//! (it would pull the recompiler in), so the host installs the caller once, before any title code runs.

use std::sync::OnceLock;

/// Calls the Windows x64 function at `f` with up to 12 integer or pointer arguments, returning `rax`.
pub type GuestCall = unsafe fn(f: usize, args: &[u64]) -> u64;

static CALL: OnceLock<GuestCall> = OnceLock::new();

/// Installs the function that enters recompiled code. The first call wins.
pub fn install(call: GuestCall) {
    let _ = CALL.set(call);
}

/// Continues title code at a context (the registers an unwinder computed), dropping the frames of whatever was
/// running below it. The arm64 host's runtime does it (`baremetal_rt::resume`). `ret` is the return address to give
/// the function when the context's `rip` is a function entry (an unwind to a target that is a function), else 0.
pub type GuestResume = unsafe fn(&super::seh::context::Context, ret: u64) -> !;

static RESUME: OnceLock<GuestResume> = OnceLock::new();

/// Installs the function that continues title code at a context. The first call wins.
pub fn install_resume(resume: GuestResume) {
    let _ = RESUME.set(resume);
}

/// Continues at `ctx`.
///
/// # Safety
/// `ctx` is an unwound context of this thread's guest stack, at a landing pad.
pub(crate) unsafe fn resume(ctx: *const super::seh::context::Context, ret: u64) -> ! {
    let resume = RESUME
        .get()
        .expect("no guest resume installed (`native::guest::install_resume`)");
    // SAFETY: forwarded.
    unsafe { resume(&*ctx, ret) }
}

/// The guest frame a callback (`rt_call_guest`, from a host function) was made from: registers, and the return address
/// and stack pointer after the host call. The unwinder continues there when it reaches the bottom of a callback.
pub struct CallbackFrame {
    pub gpr: [u64; 16],
    pub xmm: [[u8; 16]; 16],
    pub rip: u64,
    pub rsp: u64,
}

/// Looks the frame up by the stack slot of the callback's (zero) return address; `None` at the bottom of the thread.
pub type GuestCallbackFrame = fn(slot: u64) -> Option<CallbackFrame>;

static CALLBACK_FRAME: OnceLock<GuestCallbackFrame> = OnceLock::new();

/// Installs the lookup of the frame a callback was made from. The first call wins.
pub fn install_callback_frame(f: GuestCallbackFrame) {
    let _ = CALLBACK_FRAME.set(f);
}

pub(crate) fn callback_frame(slot: u64) -> Option<CallbackFrame> {
    CALLBACK_FRAME.get().and_then(|f| f(slot))
}

/// Calls the Windows-ABI function `f` of a title image.
///
/// # Safety
/// `f` is a function of the title taking `args.len()` integer or pointer arguments, in an image whose
/// imports are bound.
pub unsafe fn call_win64(f: usize, args: &[u64]) -> u64 {
    let call = CALL
        .get()
        .expect("no guest runtime installed (`native::guest::install`)");
    // SAFETY: forwarded.
    unsafe { call(f, args) }
}

/// Calls a thread entry point. A thread that ends itself parks instead ([`exit_title_thread`]).
///
/// # Safety
/// As for [`call_win64`], with one argument.
pub(super) unsafe fn call_thread_entry(f: usize, param: usize) -> u32 {
    // SAFETY: forwarded.
    unsafe { call_win64(f, &[param as u64]) as u32 }
}

/// Whether `address` is code of a mapped title image, as opposed to a function of ours.
pub fn is_title_code(address: usize) -> bool {
    super::seh::unwind::image_base_of(address).is_some()
}

/// `_endthreadex`: ends the calling title thread. The arm64 host cannot yet abandon the guest and host frames
/// below it, so the thread parks for good instead: its
/// thread-detach notices do not run and its result is not delivered.
///
/// # Safety
/// Called from a title thread entry point through a host stub.
pub unsafe fn exit_title_thread(code: u32) -> ! {
    // shortcut: a parked thread never runs DLL_THREAD_DETACH and never signals its handle, so a WaitForSingleObject
    // on it would hang; upgrade to a real unwind (rt_resume to the thread entry frame) if the title waits on threads
    // that called _endthreadex.
    tracing::warn!(code, "a title thread ended itself (_endthreadex): parked, not unwound");
    loop {
        std::thread::park();
    }
}
