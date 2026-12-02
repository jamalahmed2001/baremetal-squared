//! The exception dispatcher: vectored handlers, structured handling over
//! the mapped images' unwind data, the unhandled-exception filter, and the
//! jump back into title code with a `CONTEXT`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::context::*;
use super::unwind::{self, Bounds, RuntimeFunction, UNW_FLAG_EHANDLER, UNW_FLAG_UHANDLER};
use crate::native::call_win64;
use crate::native::teb::{self, OFF_STACK_BASE, OFF_STACK_LIMIT};
#[cfg(target_arch = "x86_64")]
use crate::native::{bridge::SET_GS_BASE, teb::OFF_HOST_TSD};

/// A handler: a title's function (Windows ABI, run with the TEB) or ours.
#[derive(Clone, Copy)]
pub enum Handler {
    Title(usize),
    Host(extern "C" fn(*mut ExceptionPointers) -> i32),
}

impl Handler {
    /// # Safety
    /// `ptrs` must be valid for the call.
    unsafe fn call(self, ptrs: *mut ExceptionPointers) -> i32 {
        match self {
            // SAFETY: a title function of one pointer argument.
            Handler::Title(f) => unsafe { call_win64(f, &[ptrs as u64]) as u32 as i32 },
            Handler::Host(f) => f(ptrs),
        }
    }
}

struct Vectored {
    id: usize,
    handler: Handler,
}

static VECTORED: Mutex<Vec<Vectored>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
static UNHANDLED: Mutex<Option<Handler>> = Mutex::new(None);

/// `AddVectoredExceptionHandler`: `first` puts it ahead of the others.
/// Returns the handle to remove it with.
pub fn add_vectored_handler(first: bool, handler: Handler) -> usize {
    #[cfg(target_arch = "x86_64")]
    super::install();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed) << 4;
    let mut list = VECTORED.lock().unwrap_or_else(|e| e.into_inner());
    let entry = Vectored { id, handler };
    if first {
        list.insert(0, entry);
    } else {
        list.push(entry);
    }
    id
}

pub fn remove_vectored_handler(id: usize) -> bool {
    let mut list = VECTORED.lock().unwrap_or_else(|e| e.into_inner());
    let before = list.len();
    list.retain(|v| v.id != id);
    list.len() != before
}

/// `SetUnhandledExceptionFilter`; returns the previous filter.
pub fn set_unhandled_filter(handler: Option<Handler>) -> Option<Handler> {
    std::mem::replace(
        &mut *UNHANDLED.lock().unwrap_or_else(|e| e.into_inner()),
        handler,
    )
}

/// One exception being dispatched on this thread. The dispatcher's own
/// frame address tells when the dispatch has been unwound past.
struct Active {
    ctx: *mut Context,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    frame_addr: usize,
}

thread_local! {
    static ACTIVE: RefCell<Vec<Active>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    // Where a faulting thread is sent: rdi = CONTEXT, rsi = EXCEPTION_RECORD,
    // GS is the TEB, rsp is 16-byte aligned.
    ".p2align 4",
    ".globl _victory_exception_entry",
    "_victory_exception_entry:",
    "mov rbx, rdi",
    "mov r12, rsi",
    "mov r13, gs:[0x30]",
    "mov rdi, [r13 + {host_tsd}]",
    "mov eax, {set_gs}",
    "syscall",
    "mov rdi, rbx",
    "mov rsi, r12",
    "mov rdx, r13",
    "call {dispatch}",
    "ud2",
    // victory_restore_context(ctx: rdi, teb: rsi) -> !: GS to the TEB, then
    // every register of the CONTEXT, and on to its rip.
    ".p2align 4",
    ".globl _victory_restore_context",
    "_victory_restore_context:",
    "mov rbx, rdi",
    "mov rdi, rsi",
    "mov eax, {set_gs}",
    "syscall",
    "ldmxcsr dword ptr [rbx + 0x34]",
    "movaps xmm0, [rbx + 0x1A0]",
    "movaps xmm1, [rbx + 0x1B0]",
    "movaps xmm2, [rbx + 0x1C0]",
    "movaps xmm3, [rbx + 0x1D0]",
    "movaps xmm4, [rbx + 0x1E0]",
    "movaps xmm5, [rbx + 0x1F0]",
    "movaps xmm6, [rbx + 0x200]",
    "movaps xmm7, [rbx + 0x210]",
    "movaps xmm8, [rbx + 0x220]",
    "movaps xmm9, [rbx + 0x230]",
    "movaps xmm10, [rbx + 0x240]",
    "movaps xmm11, [rbx + 0x250]",
    "movaps xmm12, [rbx + 0x260]",
    "movaps xmm13, [rbx + 0x270]",
    "movaps xmm14, [rbx + 0x280]",
    "movaps xmm15, [rbx + 0x290]",
    // The target's rip and flags go on its stack, below its rsp.
    "mov rax, [rbx + 0x98]",
    "mov r10, [rbx + 0xF8]",
    "mov r11d, [rbx + 0x44]",
    "mov [rax - 8], r10",
    "mov [rax - 16], r11",
    "lea rsp, [rax - 16]",
    "mov rax, [rbx + 0x78]",
    "mov rcx, [rbx + 0x80]",
    "mov rdx, [rbx + 0x88]",
    "mov rbp, [rbx + 0xA0]",
    "mov rsi, [rbx + 0xA8]",
    "mov rdi, [rbx + 0xB0]",
    "mov r8, [rbx + 0xB8]",
    "mov r9, [rbx + 0xC0]",
    "mov r12, [rbx + 0xD8]",
    "mov r13, [rbx + 0xE0]",
    "mov r14, [rbx + 0xE8]",
    "mov r15, [rbx + 0xF0]",
    "mov r10, [rbx + 0xC8]",
    "mov r11, [rbx + 0xD0]",
    "mov rbx, [rbx + 0x90]",
    "popfq",
    "ret",
    // RtlCaptureContext(rcx: CONTEXT*), Windows ABI, called by title code.
    ".p2align 4",
    ".globl _victory_RtlCaptureContext",
    "_victory_RtlCaptureContext:",
    "mov [rcx + 0x78], rax",
    "mov [rcx + 0x80], rcx",
    "mov [rcx + 0x88], rdx",
    "mov [rcx + 0x90], rbx",
    "lea rax, [rsp + 8]",
    "mov [rcx + 0x98], rax",
    "mov [rcx + 0xA0], rbp",
    "mov [rcx + 0xA8], rsi",
    "mov [rcx + 0xB0], rdi",
    "mov [rcx + 0xB8], r8",
    "mov [rcx + 0xC0], r9",
    "mov [rcx + 0xC8], r10",
    "mov [rcx + 0xD0], r11",
    "mov [rcx + 0xD8], r12",
    "mov [rcx + 0xE0], r13",
    "mov [rcx + 0xE8], r14",
    "mov [rcx + 0xF0], r15",
    "mov rax, [rsp]",
    "mov [rcx + 0xF8], rax",
    "pushfq",
    "pop rax",
    "mov [rcx + 0x44], eax",
    "stmxcsr dword ptr [rcx + 0x34]",
    "stmxcsr dword ptr [rcx + 0x118]",
    "movaps [rcx + 0x1A0], xmm0",
    "movaps [rcx + 0x1B0], xmm1",
    "movaps [rcx + 0x1C0], xmm2",
    "movaps [rcx + 0x1D0], xmm3",
    "movaps [rcx + 0x1E0], xmm4",
    "movaps [rcx + 0x1F0], xmm5",
    "movaps [rcx + 0x200], xmm6",
    "movaps [rcx + 0x210], xmm7",
    "movaps [rcx + 0x220], xmm8",
    "movaps [rcx + 0x230], xmm9",
    "movaps [rcx + 0x240], xmm10",
    "movaps [rcx + 0x250], xmm11",
    "movaps [rcx + 0x260], xmm12",
    "movaps [rcx + 0x270], xmm13",
    "movaps [rcx + 0x280], xmm14",
    "movaps [rcx + 0x290], xmm15",
    "mov dword ptr [rcx + 0x30], {flags}",
    "mov word ptr [rcx + 0x38], 0x33",
    "mov word ptr [rcx + 0x3A], 0x2B",
    "mov word ptr [rcx + 0x3C], 0x2B",
    "mov word ptr [rcx + 0x3E], 0x53",
    "mov word ptr [rcx + 0x40], 0x2B",
    "mov word ptr [rcx + 0x42], 0x2B",
    "ret",
    // RaiseException(rcx: code, edx: flags, r8d: count, r9: arguments),
    // Windows ABI, called by title code: captures the caller's context and
    // dispatches it.
    ".p2align 4",
    ".globl _victory_RaiseException",
    "_victory_RaiseException:",
    "sub rsp, 0x4F8",
    "mov [rsp], rcx",
    "mov [rsp + 8], rdx",
    "mov [rsp + 0x10], r8",
    "mov [rsp + 0x18], r9",
    "lea rcx, [rsp + 0x20]",
    "call _victory_RtlCaptureContext",
    "lea rax, [rsp + 0x500]",
    "mov [rsp + 0xB8], rax",
    "mov rax, [rsp + 0x4F8]",
    "mov [rsp + 0x118], rax",
    "mov r13, gs:[0x30]",
    "mov rdi, [r13 + {host_tsd}]",
    "mov eax, {set_gs}",
    "syscall",
    "lea rdi, [rsp + 0x20]",
    "mov rsi, [rsp]",
    "mov rdx, [rsp + 8]",
    "mov rcx, [rsp + 0x10]",
    "mov r8, [rsp + 0x18]",
    "mov r9, r13",
    "call {raise}",
    "ud2",
    // DebugBreak(), Windows ABI: RaiseException(EXCEPTION_BREAKPOINT, 0, 0, NULL), a tail call
    // so the context captured is the caller's, at the return address.
    ".p2align 4",
    ".globl _victory_DebugBreak",
    "_victory_DebugBreak:",
    "mov ecx, 0x80000003",
    "xor edx, edx",
    "xor r8d, r8d",
    "xor r9d, r9d",
    "jmp _victory_RaiseException",
    host_tsd = const OFF_HOST_TSD,
    set_gs = const SET_GS_BASE,
    flags = const CONTEXT_FULL,
    dispatch = sym dispatch_exception,
    raise = sym raise_exception,
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn victory_exception_entry();
    fn victory_restore_context(ctx: *const Context, teb: *mut u8) -> !;
    fn victory_RtlCaptureContext();
    fn victory_RaiseException();
    fn victory_DebugBreak();
}

/// Where a faulting thread is redirected.
#[cfg(target_arch = "x86_64")]
pub(super) fn entry_address() -> usize {
    victory_exception_entry as *const () as usize
}

/// `RtlCaptureContext` and `RaiseException` for the title: the functions
/// that read the caller's registers, in the Windows ABI, bound with no
/// bridge.
#[cfg(target_arch = "x86_64")]
pub fn capture_context_address() -> usize {
    victory_RtlCaptureContext as *const () as usize
}

#[cfg(target_arch = "x86_64")]
pub fn raise_exception_address() -> usize {
    victory_RaiseException as *const () as usize
}

/// `DebugBreak` for the title: `EXCEPTION_BREAKPOINT` through `RaiseException`, so a vectored
/// handler or `__except` takes it and, with none, it is unhandled, as on Windows.
///
/// Guess (`docs/native-host.md`): Windows runs an `int3` inside `DbgBreakPoint`, so its record
/// names that address and has one parameter (0); here the address is the caller's return
/// address, there are none, and a handler that continues resumes after the call.
#[cfg(target_arch = "x86_64")]
#[cfg(target_arch = "x86_64")]
pub fn debug_break_address() -> usize {
    victory_DebugBreak as *const () as usize
}
#[cfg(not(target_arch = "x86_64"))]
pub fn debug_break_address() -> usize { 0 }


pub(crate) fn stack_bounds() -> Bounds {
    let teb = teb::current();
    // SAFETY: inside this thread's TEB block.
    unsafe {
        Some((
            teb.add(OFF_STACK_LIMIT).cast::<usize>().read(),
            teb.add(OFF_STACK_BASE).cast::<usize>().read(),
        ))
    }
}

/// The return addresses up the stack from `start` by the unwind tables (the
/// first entry is its `rip`), ending at the first frame they cannot follow.
pub fn backtrace(start: Context, bounds: Bounds) -> Vec<usize> {
    let mut u = start;
    let mut chain = vec![u.rip as usize];
    for _ in 0..24 {
        let pc = if chain.len() == 1 { u.rip } else { u.rip.wrapping_sub(1) } as usize;
        if !stack_ok(&u, bounds) {
            break;
        }
        match unwind::lookup(pc) {
            Some((b, entry)) => {
                // SAFETY: an entry of an image we mapped.
                if unsafe { unwind::virtual_unwind(0, b, pc, entry, &mut u, bounds) }.is_none() {
                    break;
                }
            }
            None => {
                if unwind::image_base_of(pc).is_none() {
                    break;
                }
                let rsp = u.gpr[RSP];
                u.rip = read_stack(rsp, bounds);
                u.gpr[RSP] = rsp + 8;
            }
        }
        if u.rip == 0 {
            break;
        }
        chain.push(u.rip as usize);
    }
    chain
}

/// Continues at `ctx`: sets the TEB as GS and every register, and leaves
/// the dispatch (and any nested above it) behind.
///
/// # Safety
/// `ctx` must describe code to run on this thread's stack.
unsafe fn resume(ctx: *const Context) -> ! {
    // SAFETY: forwarded from the caller.
    unsafe { resume_with(ctx, 0) }
}

/// [`resume`], for a context whose `rip` may be the entry of a function that `ret` is the return address of.
///
/// # Safety
/// As [`resume`].
unsafe fn resume_with(ctx: *const Context, _ret: u64) -> ! {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: a valid context, per the caller.
        let rsp = unsafe { (*ctx).gpr[RSP] } as usize;
        ACTIVE.with(|a| a.borrow_mut().retain(|x| x.frame_addr > rsp));
        // SAFETY: as above.
        unsafe { victory_restore_context(ctx, teb::current()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // The dispatches in progress are on host frames the resume drops; their `frame_addr`s are not
        // comparable with a guest rsp, so all go (a dispatch begun inside a handler is forgotten).
        ACTIVE.with(|a| a.borrow_mut().clear());
        // A `RaiseException` the handler continued: back out of the dispatch to the call.
        // SAFETY: valid, per the caller.
        let at = unsafe { (*ctx).rip };
        if _ret == 0 && at != 0 && CONTINUE_AT.get() == at {
            std::panic::resume_unwind(Box::new(Continued));
        }
        // SAFETY: forwarded from the caller.
        unsafe { crate::native::guest::resume(ctx, _ret) }
    }
}

/// An unwind that reached the bottom of a callback (a zero return address: the guest function was called by a host
/// function, which a guest function called) continues in the guest frame that made the host call, as if the host
/// function were an ordinary frame. Returns false at the bottom of the thread.
#[cfg(target_arch = "aarch64")]
fn cross_callback(c: &mut Context) -> bool {
    let Some(frame) = crate::native::guest::callback_frame(c.gpr[RSP].wrapping_sub(8)) else {
        return false;
    };
    c.gpr = frame.gpr;
    c.rip = frame.rip;
    c.gpr[RSP] = frame.rsp;
    for (i, x) in frame.xmm.iter().enumerate() {
        *c.xmm_mut(i) = *x;
    }
    true
}

#[cfg(not(target_arch = "aarch64"))]
fn cross_callback(_: &mut Context) -> bool {
    false
}

/// Dispatches an exception raised at `ctx` (the context of the raise, or of the fault): vectored handlers,
/// structured handling, the unhandled filter. Does not return: it continues at a handler's landing pad,
/// at `ctx` when a handler says so, or ends the process. The arm64 host calls it from its fault hook and
/// from `RaiseException`.
///
/// # Safety
/// `ctx` and `rec` stay valid until the thread is resumed, and `ctx` is a context on this thread's guest stack.
pub unsafe fn raise_record(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    dispatch_exception(ctx, rec, 0)
}

/// What a continued `RaiseException` unwinds the dispatch's host frames with.
#[cfg(target_arch = "aarch64")]
struct Continued;

#[cfg(target_arch = "aarch64")]
thread_local! {
    /// The `rip` a `RaiseException` made by guest code returns to (0 outside one).
    static CONTINUE_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`raise_record`] for `RaiseException` called from guest code: returns true when a handler (a vectored one, say,
/// as for the debugger-name exception `0x406D1388`) continued execution at the instruction after the call, so the
/// caller can return from the import; every other end is as for [`raise_record`]. A handler's changes to the
/// registers are not carried back.
///
/// # Safety
/// As [`raise_record`]; `ctx.rip` is the return address of the guest call that is being served.
#[cfg(target_arch = "aarch64")]
pub unsafe fn raise_record_continuable(ctx: *mut Context, rec: *mut ExceptionRecord) -> bool {
    // SAFETY: valid, per the caller.
    let rip = unsafe { (*ctx).rip };
    let saved = CONTINUE_AT.replace(rip);
    // SAFETY: forwarded.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { raise_record(ctx, rec) }));
    CONTINUE_AT.set(saved);
    match result {
        Err(payload) if payload.is::<Continued>() => true,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Runs on the host's GS base, entered from `victory_exception_entry`.
extern "C-unwind" fn dispatch_exception(ctx: *mut Context, rec: *mut ExceptionRecord, _teb: usize) -> ! {
    let marker = 0u8;
    let frame_addr = std::ptr::from_ref(&marker) as usize;
    ACTIVE.with(|a| a.borrow_mut().push(Active { ctx, frame_addr }));
    // SAFETY: a context and record the entry stub was given.
    unsafe { dispatch(ctx, rec) }
}

/// `RaiseException`'s dispatch, with the caller's captured `ctx`.
#[cfg(target_arch = "x86_64")]
extern "C" fn raise_exception(
    ctx: *mut Context,
    code: u64,
    flags: u64,
    count: u64,
    args: *const usize,
    _teb: usize,
) -> ! {
    // SAFETY: the context was just captured on this thread's stack.
    let rip = unsafe { (*ctx).rip } as usize;
    let mut record = ExceptionRecord::new(code as u32, flags as u32, rip);
    let count = (count as usize).min(15);
    record.number_parameters = count as u32;
    if !args.is_null() {
        // SAFETY: the title gives `count` arguments.
        unsafe { std::ptr::copy_nonoverlapping(args, record.information.as_mut_ptr(), count) };
    }
    dispatch_exception(ctx, &mut record, 0)
}

/// ROADMAP #15 empty AABB ±inf packing misread as a pointer.
fn empty_bbox_ptr(addr: u64) -> bool {
    let mut infs = 0;
    for i in 0..4 {
        let h = ((addr >> (16 * i)) as u16) & 0x7fff;
        if h == 0x7c00 {
            infs += 1;
        }
    }
    if infs >= 2 {
        return true;
    }
    let lo = addr as u32;
    let hi = (addr >> 32) as u32;
    (lo & 0x7fff_ffff) == 0x7f80_0000 && (hi & 0x7fff_ffff) == 0x7f80_0000
}

/// Soft-skip AV at null / empty-bbox / non-canonical / smashed guest addresses.
fn soft_av_target(addr: u64) -> bool {
    if addr == 0 || addr < 0x1000 {
        return true;
    }
    if empty_bbox_ptr(addr) {
        return true;
    }
    if addr >= 0x0000_8000_0000_0000 {
        return true;
    }
    let lo = addr as u32;
    let hi = (addr >> 32) as u32;
    if hi != 0 && lo < 0x100_000 {
        return true;
    }
    if hi != 0 && lo != 0 && (addr & 0xffff) == ((addr >> 32) & 0xffff) && lo < 0x8000_0000 {
        return true;
    }
    false
}

/// `VICTORY_SKIP_NULL_WRITE=1` (default on): soft-skip title AV to null / near-null /
/// smashed targets — Wine LKG equivalent. Host spill RIP is often wrong; prefer title PC.
unsafe fn skip_null_write(ctx: *mut Context, rec: *mut ExceptionRecord) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let null_on = match std::env::var("VICTORY_SKIP_NULL_WRITE") {
            Ok(v) => !matches!(v.as_str(), "0" | "false" | "no" | "off"),
            Err(_) => true,
        };
        let bad_on = match std::env::var("VICTORY_SKIP_BAD_ADDR") {
            Ok(v) => !matches!(v.as_str(), "0" | "false" | "no" | "off"),
            Err(_) => true,
        };
        null_on || bad_on
    });
    if !on {
        return false;
    }
    // SAFETY: valid for this dispatch.
    let (c, r) = unsafe { (&mut *ctx, &*rec) };
    if r.code != EXCEPTION_ACCESS_VIOLATION || r.number_parameters < 2 {
        return false;
    }
    let addr = r.information[1] as u64;
    // 261: host spill RIP=0 after empty-bbox — soft-return if addr or PC is soft.
    if !soft_av_target(addr) && !soft_av_target(c.rip) {
        return false;
    }
    if empty_bbox_ptr(addr) {
        for g in &mut c.gpr {
            if *g == addr {
                *g = 0;
            }
        }
    }
    // image_base_of (not .pdata-only): mid-fn / watchdog PCs often lack unwind rows.
    let title = |pc: u64| pc >= 0x10000 && unwind::image_base_of(pc as usize).is_some();
    let skip_at = |pc: u64| -> Option<u64> {
        #[cfg(target_arch = "aarch64")]
        {
            // Fixed +4: iced-x86 on mapped x86 PE .text advanced mid-insn (+0xa) → rt_resume death.
            let mut buf = [0u8; 4];
            if !victory_core::crash::read(pc, &mut buf) {
                return None;
            }
            Some(pc.wrapping_add(4))
        }
        #[cfg(target_arch = "x86_64")]
        {
            use iced_x86::{Decoder, DecoderOptions};
            let mut buf = [0u8; 16];
            if !victory_core::crash::read(pc, &mut buf) {
                return None;
            }
            let mut dec = Decoder::with_ip(64, &buf, pc, DecoderOptions::NONE);
            let insn = dec.decode();
            if insn.is_invalid() || insn.len() == 0 {
                return None;
            }
            Some(pc.wrapping_add(insn.len() as u64))
        }
    };
    // Title RIP: decode and skip the faulting insn (any form that touched addr 0).
    if title(c.rip)
        && let Some(next) = skip_at(c.rip)
    {
        eprintln!("VIctory: SKIP_NULL_WRITE skip at {:#x} -> {next:#x}", c.rip);
        c.rip = next;
        return true;
    }
    // Host/spill RIP (e.g. 0x104c43a85): RAX often holds guest watchdog PC (f_55e56d0).
    if title(c.gpr[0])
        && let Some(next) = skip_at(c.gpr[0])
    {
        eprintln!(
            "VIctory: SKIP_NULL_WRITE via rax {:#x} -> {next:#x}",
            c.gpr[0]
        );
        c.rip = next;
        return true;
    }
    // Title PC on stack: skip insn, keep rsp (bumping past the word → rt_resume no frame).
    let rsp = c.gpr[4];
    if rsp >= 8 {
        for i in 0..32u64 {
            let at = rsp + 8 * i;
            // SAFETY: guest stack.
            let word = unsafe { (at as *const u64).read_unaligned() };
            if title(word) {
                if let Some(next) = skip_at(word) {
                    c.rip = next;
                    eprintln!(
                        "VIctory: SKIP_NULL_WRITE stack skip {word:#x} -> {next:#x} depth={i} rsp_keep={rsp:#x}"
                    );
                    return true;
                }
                c.rip = word;
                c.gpr[4] = at + 8;
                eprintln!("VIctory: SKIP_NULL_WRITE resume title ret={word:#x} depth={i}");
                return true;
            }
        }
    }
    eprintln!(
        "VIctory: SKIP_NULL_WRITE miss rip={:#x} rax={:#x} rsp={:#x}",
        c.rip, c.gpr[0], rsp
    );
    false
}

/// `VICTORY_SKIP_DIV0=1` (default on): soft-skip title INT_DIVIDE_BY_ZERO / INT_OVERFLOW
/// (Wine LKG). Zeros quot/rem (rax/rdx) and advances RIP past the faulting insn.
unsafe fn skip_div0(ctx: *mut Context, rec: *mut ExceptionRecord) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| match std::env::var("VICTORY_SKIP_DIV0") {
        Ok(v) => !matches!(v.as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    });
    if !on {
        return false;
    }
    // SAFETY: valid for this dispatch.
    let (c, r) = unsafe { (&mut *ctx, &*rec) };
    if r.code != EXCEPTION_INT_DIVIDE_BY_ZERO && r.code != EXCEPTION_INT_OVERFLOW {
        return false;
    }
    c.gpr[0] = 0; // rax / quot
    c.gpr[2] = 0; // rdx / rem
    #[cfg(target_arch = "aarch64")]
    {
        c.rip = c.rip.wrapping_add(4);
    }
    #[cfg(target_arch = "x86_64")]
    {
        use iced_x86::{Decoder, DecoderOptions};
        let mut buf = [0u8; 16];
        if victory_core::crash::read(c.rip, &mut buf) {
            let mut dec = Decoder::with_ip(64, &buf, c.rip, DecoderOptions::NONE);
            let insn = dec.decode();
            if !insn.is_invalid() && insn.len() > 0 {
                c.rip = c.rip.wrapping_add(insn.len() as u64);
            } else {
                c.rip = c.rip.wrapping_add(1);
            }
        } else {
            c.rip = c.rip.wrapping_add(1);
        }
    }
    eprintln!(
        "VIctory: SKIP_DIV0 code={:#010x} -> rip={:#x} rax=rdx=0",
        r.code, c.rip
    );
    true
}

/// # Safety
/// `ctx` and `rec` stay valid until the thread is resumed.
unsafe fn dispatch(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    // Recover the opt-in, byte-checked pool trap before title handlers (including breakpad).
    // SAFETY: both are valid for this dispatch, and the faulting image is mapped.
    #[cfg(target_arch = "x86_64")]
    if unsafe { super::step_over::step_over(&mut *ctx, &*rec) } {
        // SAFETY: only RIP advanced past the verified int3.
        unsafe { resume(ctx) };
    }
    // SAFETY: both are ours for this dispatch.
    #[cfg(target_arch = "x86_64")]
    if unsafe { super::super::dump::write_trap(&*ctx, &*rec) } {
        // SAFETY: forwarded from the caller.
        unsafe { resume(ctx) };
    }
    if unsafe { skip_null_write(ctx, rec) } {
        // SAFETY: forwarded from the caller.
        unsafe { resume(ctx) };
    }
    if unsafe { skip_div0(ctx, rec) } {
        // SAFETY: forwarded from the caller.
        unsafe { resume(ctx) };
    }
            // First-chance log: the title's own handlers may hide where a fault started.
    // SAFETY: both are ours for this dispatch.
    unsafe {
        let (c, r) = (&*ctx, &*rec);
        if r.code == 0xc000_0005 && super::av_postmortem::enabled() {
            let fault = r.information.get(1).copied().unwrap_or(0) as u64;
            let write = r.information.first().copied().unwrap_or(0) as u64;
            super::av_postmortem::capture(c, fault, write);
        }
        if r.code != 0x406d_1388 && r.code != 0xe06d_7363 {
            let g = &c.gpr;
            tracing::warn!(
                code = format_args!("{:#010x}", r.code),
                at = format_args!("{:#x}", c.rip),
                image = format_args!("{:#x?}", unwind::image_base_of(c.rip as usize).map(|b| c.rip as usize - b)),
                info = format_args!("{:x?}", &r.information[..2]),
                rax = format_args!("{:#x}", g[0]), rcx = format_args!("{:#x}", g[1]),
                rdx = format_args!("{:#x}", g[2]), rsp = format_args!("{:#x}", g[4]),
                r8 = format_args!("{:#x}", g[8]), r10 = format_args!("{:#x}", g[10]),
                "first-chance exception"
            );
            // Every register, and what the GPU host knows of those that look like title
            // addresses (a crash on data a GPU write may have overwritten). The first few.
            static FULL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if r.code == 0xc000_0005 && FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                const NAMES: [&str; 16] = [
                    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10",
                    "r11", "r12", "r13", "r14", "r15",
                ];
                let regs: Vec<String> = NAMES.iter().zip(g.iter()).map(|(n, v)| format!("{n}={v:#x}")).collect();
                tracing::warn!("registers: {}", regs.join(" "));
                for (n, &v) in NAMES.iter().zip(g.iter()) {
                    if !(0x1_0000_0000..0x7f_0000_0000).contains(&v) {
                        continue;
                    }
                    let mut bytes = [0u8; 64];
                    let read = victory_core::crash::read(v, &mut bytes);
                    let words: Vec<String> = bytes
                        .chunks(8)
                        .map(|w| format!("{:x}", u64::from_le_bytes(w.try_into().unwrap())))
                        .collect();
                    tracing::warn!(
                        "  {n}={v:#x}: {} gpu: {}",
                        if read { words.join(" ") } else { "(unreadable)".into() },
                        victory_core::crash::describe(v).unwrap_or_else(|| "-".into())
                    );
                }
            }
            // VICTORY_DUMP_THREADS=0: at a breakpoint (the title's asserts), or at a write to
            // address 0 (its watchdog's deliberate crash, fatal by design: dumped before the
            // crash reporter runs). Other access violations wait for `unhandled`: the title's
            // handlers take some and go on.
            #[cfg(target_arch = "x86_64")]
            {
                let watchdog =
                    r.code == 0xc000_0005 && r.information[0] == 1 && r.information[1] == 0;
                super::super::dump::report_at_fault(r.code, watchdog);
            }
            // Debugging aid: VICTORY_PEEK=rva,rva,... prints those qwords of
            // the faulting image.
            if let (Ok(list), Some(base)) = (
                std::env::var("VICTORY_PEEK"),
                unwind::image_base_of(c.rip as usize),
            ) {
                for rva in list.split(',').filter_map(|v| usize::from_str_radix(v.trim(), 16).ok()) {
                    // Beyond the image: an absolute address.
                    let at = if rva > 0x1000_0000 { rva } else { base + rva };
                    let v = (at as *const u64).read_unaligned();
                    tracing::warn!("peek {at:#x} = {v:#x}");
                }
                // The qwords rcx points at, when it looks like a pointer.
                if (0x10000..0x7fff_ffff_0000).contains(&c.gpr[1]) {
                    let words: Vec<u64> = (0..8)
                        .map(|i| ((c.gpr[1] + 8 * i) as *const u64).read_unaligned())
                        .collect();
                    tracing::warn!("[rcx] {words:x?}");
                }
                let chain: Vec<usize> = backtrace(*c, stack_bounds())
                    .into_iter()
                    .map(|pc| pc.wrapping_sub(base))
                    .collect();
                tracing::warn!("call chain image+ {chain:x?}");
            }
            // VICTORY_TRACE_AV=1: on ACCESS_VIOLATION, classify the bad pointer and print the
            // call chain (no RVA list needed). Decides cross-queue order (GPU VA in a CPU
            // register) vs title-side garbage (4 GiB sentinel / near-null / image base).
            if r.code == 0xc000_0005 && trace_av_enabled() {
                static AV_TRACE: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if AV_TRACE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    let base = unwind::image_base_of(c.rip as usize);
                    let fault = r.information.get(1).copied().unwrap_or(0) as u64;
                    let write = r.information.first().copied().unwrap_or(0);
                    let rcx = c.gpr[1];
                    let rip_rva = base.map(|b| c.rip as usize - b);
                    let meta = take_av_fault_meta();
                    let kind = meta
                        .map(|m| classify_av_fault_kind(m.signo, m.si_code))
                        .unwrap_or("unknown");
                    let (si_code, esr, host_pc) =
                        meta.map_or((0, 0, 0), |m| (m.si_code, m.esr, m.host_pc));
                    let prot = {
                        #[cfg(target_os = "macos")]
                        {
                            use victory_platform::mem::Protect;
                            victory_platform::mem::query(fault as usize).map_or(
                                "unmapped",
                                |reg| {
                                    let p = reg.protect;
                                    if p == Protect::NO_ACCESS {
                                        "NO_ACCESS"
                                    } else if p == Protect::READ {
                                        "READ"
                                    } else if p == Protect::READ_WRITE {
                                        "READ_WRITE"
                                    } else if p == Protect::READ_EXECUTE {
                                        "READ_EXECUTE"
                                    } else if p == Protect::READ_WRITE_EXECUTE {
                                        "READ_WRITE_EXECUTE"
                                    } else {
                                        "other_prot"
                                    }
                                },
                            )
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            "n/a"
                        }
                    };
                    let mem = {
                        let fmt = |addr: u64| {
                            victory_platform::mem::last_mem_event_covering(addr as usize).map_or_else(
                                || "none".to_string(),
                                |(e, age_ms)| {
                                    format!("{}:{:#x}+{:#x}:tid{}:{age_ms}ms", e.op, e.base, e.len, e.tid)
                                },
                            )
                        };
                        format!("fault={} rcx={}", fmt(fault), fmt(rcx))
                    };
                    let r11 = c.gpr[11];
                    let r15 = c.gpr[15];
                    let title_write = {
                        let fmt = |addr: u64| {
                            victory_platform::mem::last_title_write_covering(addr as usize)
                                .map_or_else(
                                    || "none".to_string(),
                                    |(e, age_ms)| {
                                        format!(
                                            "{}:{:#x}+{:#x}:tid{}:{age_ms}ms",
                                            e.op, e.base, e.len, e.tid
                                        )
                                    },
                                )
                        };
                        format!("r15={} r11={}", fmt(r15), fmt(r11))
                    };
                    let span = format!(
                        "r15={} r11={}",
                        victory_core::crash::span_cover_at(r15),
                        victory_core::crash::span_cover_at(r11)
                    );
                    let freed = format!(
                        "r15={} r11={}",
                        victory_core::crash::freed_at(r15),
                        victory_core::crash::freed_at(r11)
                    );
                    // Prefer the live list block (rcx); fall back to the fault VA.
                    let owners_addr = if (0x10000..0x7fff_ffff_0000).contains(&rcx) {
                        rcx
                    } else {
                        fault
                    };
                    let owners = victory_core::crash::owners_at(owners_addr);
                    tracing::warn!(
                        "av-trace image+{:#x} rcx={:#x} rcx_class={} fault={:#x} fault_class={} rcx_plus={:#x} write={} kind={} si_code={} esr={:#x} host_pc={:#x} align4={} prot={} mem={} title_write={} span={} freed={} {}",
                        rip_rva.unwrap_or(c.rip as usize),
                        rcx,
                        classify_av_ptr(rcx, base.map(|b| b as u64)),
                        fault,
                        classify_av_ptr(fault, base.map(|b| b as u64)),
                        fault.wrapping_sub(rcx),
                        write,
                        kind,
                        si_code,
                        esr,
                        host_pc,
                        fault & 3,
                        prot,
                        mem,
                        title_write,
                        span,
                        freed,
                        owners,
                    );
                    // Soft-list node is r15 (s64/s95); dump host→title writes on its page ±4.
                    if victory_platform::host_writes::host_writes_on() {
                        let node = r15 as usize;
                        let (lo, hi) = victory_platform::host_writes::av_window(node);
                        let (hits, lasts) =
                            victory_platform::host_writes::collect_for_av(node);
                        let now = std::time::Instant::now();
                        tracing::warn!(
                            "av-trace host_writes node={:#x} window={:#x}..{:#x} hits={} lasts={}",
                            node,
                            lo,
                            hi,
                            hits.len(),
                            lasts.len()
                        );
                        for ev in &hits {
                            tracing::warn!(
                                "host-write hit {}",
                                victory_platform::host_writes::format_event(ev, now)
                            );
                        }
                        for ev in &lasts {
                            tracing::warn!(
                                "host-write last {}",
                                victory_platform::host_writes::format_event(ev, now)
                            );
                        }
                    }
                    if let Some(base) = base {
                        let chain: Vec<usize> = backtrace(*c, stack_bounds())
                            .into_iter()
                            .map(|pc| pc.wrapping_sub(base))
                            .collect();
                        tracing::warn!("av-trace call chain image+ {chain:x?}");
                    }
                }
            }
        }
    }
    let mut ptrs = ExceptionPointers {
        record: rec,
        context: ctx,
    };
    let list: Vec<Handler> = VECTORED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|v| v.handler)
        .collect();
    for handler in list {
        // SAFETY: `ptrs` is ours and valid for the call.
        if unsafe { handler.call(&mut ptrs) } == EXCEPTION_CONTINUE_EXECUTION {
            // SAFETY: forwarded from the caller.
            unsafe { resume(ctx) };
        }
    }
    // SAFETY: forwarded from the caller.
    unsafe { walk_frames(ctx, rec) };
    // SAFETY: forwarded from the caller.
    unsafe { unhandled(ctx, rec) }
}

/// The first pass: asks each frame's language handler, from the faulting
/// frame out, to take the exception. Returns if nobody does.
unsafe fn walk_frames(ctx: *mut Context, rec: *mut ExceptionRecord) {
    let bounds = stack_bounds();
    // SAFETY: a valid context.
    let mut c = unsafe { *ctx };
    let mut first = true;
    for _ in 0..4096 {
        let pc = if first { c.rip } else { c.rip.wrapping_sub(1) } as usize;
        if !stack_ok(&c, bounds) {
            return;
        }
        let mut frame_ctx = c;
        let found = unwind::lookup(pc);
        let handler = match found {
            Some((base, entry)) => {
                // SAFETY: an entry of an image we mapped.
                let Some(u) = (unsafe {
                    unwind::virtual_unwind(UNW_FLAG_EHANDLER, base, pc, entry, &mut c, bounds)
                }) else {
                    return;
                };
                Some((base, entry, u))
            }
            None => {
                // A leaf function has no table entry: its return address is
                // at rsp. Anywhere but in one of our images (host code,
                // a thunk) the walk ends.
                if unwind::image_base_of(pc).is_none() {
                    return;
                }
                let rsp = c.gpr[RSP];
                c.rip = read_stack(rsp, bounds);
                c.gpr[RSP] = rsp + 8;
                None
            }
        };
        if let Some((base, entry, u)) = handler
            && u.handler != 0
        {
            let mut dc = dispatcher_context(base, frame_ctx.rip as usize, entry, u, std::ptr::null_mut());
            let pass: *mut Context = if first { ctx } else { &mut frame_ctx };
            dc.context_record = pass;
            // SAFETY: a title language handler: four pointer arguments.
            let disposition = unsafe {
                call_win64(
                    u.handler,
                    &[rec as u64, u.frame, pass as u64, &raw mut dc as u64],
                ) as u32
            };
            if disposition == EXCEPTION_CONTINUE_EXECUTION_DISPOSITION {
                // SAFETY: valid for the whole dispatch.
                if unsafe { (*rec).flags } & EXCEPTION_NONCONTINUABLE != 0 {
                    // SAFETY: as above.
                    unsafe { noncontinuable(ctx, rec) };
                }
                // SAFETY: as above.
                unsafe { resume(ctx) };
            }
        }
        c.context_flags |= CONTEXT_UNWOUND_TO_CALL;
        first = false;
        if c.rip == 0 && !cross_callback(&mut c) {
            return;
        }
    }
}

fn dispatcher_context(
    base: usize,
    pc: usize,
    entry: *const RuntimeFunction,
    u: unwind::Unwound,
    context: *mut Context,
) -> DispatcherContext {
    DispatcherContext {
        control_pc: pc as u64,
        image_base: base as u64,
        function_entry: entry,
        establisher_frame: u.frame,
        target_ip: 0,
        context_record: context,
        language_handler: u.handler,
        handler_data: u.handler_data,
        history_table: std::ptr::null_mut(),
        scope_index: 0,
        fill: 0,
    }
}

fn stack_ok(c: &Context, bounds: Bounds) -> bool {
    let rsp = c.gpr[RSP] as usize;
    bounds.is_none_or(|(low, high)| rsp >= low && rsp + 8 <= high)
}

fn read_stack(addr: u64, _bounds: Bounds) -> u64 {
    // SAFETY: the caller checked `addr` against the stack bounds.
    unsafe { (addr as *const u64).read_unaligned() }
}

/// A handler asked to continue an exception that cannot be.
unsafe fn noncontinuable(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    let mut record = ExceptionRecord::new(
        EXCEPTION_NONCONTINUABLE_EXCEPTION,
        EXCEPTION_NONCONTINUABLE,
        // SAFETY: valid for the whole dispatch.
        unsafe { (*ctx).rip } as usize,
    );
    record.record = rec;
    dispatch_exception(ctx, &mut record, 0)
}

/// Nobody took the exception: the unhandled-exception filter, then the end.
unsafe fn unhandled(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    let filter = *UNHANDLED.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: valid for the whole dispatch.
    let (code, address) = unsafe { ((*rec).code, (*rec).address) };
    // Before the filter, which may end the process.
    #[cfg(target_arch = "x86_64")]
    super::super::dump::report_at_fault(code, true);
    if let Some(handler) = filter {
        let mut ptrs = ExceptionPointers {
            record: rec,
            context: ctx,
        };
        // SAFETY: `ptrs` is ours.
        match unsafe { handler.call(&mut ptrs) } {
            EXCEPTION_CONTINUE_EXECUTION => {
                // SAFETY: as above.
                unsafe { resume(ctx) }
            }
            EXCEPTION_EXECUTE_HANDLER => std::process::exit(code as i32),
            _ => {}
        }
    }
    let place = match unwind::image_base_of(address) {
        Some(base) => format!("image+{:#x}", address - base),
        None => format!("{address:#x}"),
    };
    // SAFETY: valid for the whole dispatch.
    let information = unsafe { (*rec).information };
    // Soft-continue unhandled ACCESS_VIOLATION (title Breakpad often can't recover).
    {
        use std::sync::OnceLock;
        static SKIP_UH: OnceLock<bool> = OnceLock::new();
        let on = *SKIP_UH.get_or_init(|| match std::env::var("VICTORY_SKIP_UNHANDLED") {
            Ok(v) => !matches!(v.as_str(), "0" | "false" | "no" | "off"),
            Err(_) => true,
        });
        if on && code == EXCEPTION_ACCESS_VIOLATION {
            // SAFETY: valid for this dispatch.
            let c = unsafe { &mut *ctx };
            #[cfg(target_arch = "aarch64")]
            {
                c.rip = c.rip.wrapping_add(4);
            }
            #[cfg(target_arch = "x86_64")]
            {
                c.rip = c.rip.wrapping_add(1);
            }
            eprintln!(
                "VIctory: SKIP_UNHANDLED AV at {place} info={information:x?} -> rip={:#x}",
                c.rip
            );
            // SAFETY: forwarded from the caller.
            unsafe { resume(ctx) };
        }
    }
    eprintln!("VIctory: unhandled exception {code:#010x} at {place} {information:x?}");
    std::process::abort();
}

/// What a language handler calls to unwind: `RtlUnwindEx`. Runs the
/// termination (`__finally`) handlers of the frames between the exception
/// and `target_frame`, then continues at `target_ip` in that frame with
/// `retval` in `rax`. Unwinds from the exception being dispatched on this
/// thread (a call outside a dispatch has no stack to start from and
/// returns).
unsafe extern "C" fn unwind_ex(
    target_frame: u64,
    target_ip: usize,
    rec: *mut ExceptionRecord,
    retval: u64,
    _orig: *mut Context,
    _history: *mut c_void,
) {
    let Some(start) = ACTIVE.with(|a| a.borrow().last().map(|x| x.ctx)) else {
        return;
    };
    let mut local = ExceptionRecord::new(STATUS_UNWIND, 0, 0);
    let rec = if rec.is_null() { &raw mut local } else { rec };
    // SAFETY: a record the caller or this function owns.
    unsafe {
        (*rec).flags |= EXCEPTION_UNWINDING;
        if target_frame == 0 {
            (*rec).flags |= EXCEPTION_EXIT_UNWIND;
        }
    }
    let bounds = stack_bounds();
    // SAFETY: the context of the dispatch in progress.
    let mut c = unsafe { *start };
    let mut first = true;
    for _ in 0..4096 {
        let pc = if first { c.rip } else { c.rip.wrapping_sub(1) } as usize;
        if !stack_ok(&c, bounds) {
            break;
        }
        let mut frame_ctx = c;
        let mut frame = 0;
        match unwind::lookup(pc) {
            Some((base, entry)) => {
                // SAFETY: an entry of an image we mapped.
                let Some(u) = (unsafe {
                    unwind::virtual_unwind(UNW_FLAG_UHANDLER, base, pc, entry, &mut c, bounds)
                }) else {
                    break;
                };
                frame = u.frame;
                if target_frame != 0 && frame > target_frame {
                    break;
                }
                if u.handler != 0 {
                    // SAFETY: valid, per above.
                    unsafe {
                        if frame == target_frame {
                            (*rec).flags |= EXCEPTION_TARGET_UNWIND;
                        }
                    }
                    let mut dc = dispatcher_context(base, frame_ctx.rip as usize, entry, u, &raw mut frame_ctx);
                    dc.target_ip = target_ip as u64;
                    // SAFETY: a title language handler.
                    unsafe {
                        call_win64(
                            u.handler,
                            &[rec as u64, u.frame, &raw mut frame_ctx as u64, &raw mut dc as u64],
                        );
                        (*rec).flags &= !(EXCEPTION_COLLIDED_UNWIND | EXCEPTION_TARGET_UNWIND);
                    }
                }
            }
            None => {
                if unwind::image_base_of(pc).is_none() {
                    break;
                }
                let rsp = c.gpr[RSP];
                c.rip = read_stack(rsp, bounds);
                c.gpr[RSP] = rsp + 8;
            }
        }
        if frame == target_frame && target_frame != 0 {
            // Where this frame was in its call: if the target is a function, it is entered as if the frame called
            // it from there.
            let ret = frame_ctx.rip;
            frame_ctx.gpr[RAX] = retval;
            frame_ctx.rip = target_ip as u64;
            frame_ctx.context_flags &= !CONTEXT_UNWOUND_TO_CALL;
            // SAFETY: the context of a live frame of this thread's stack.
            unsafe { resume_with(&frame_ctx, ret) };
        }
        c.context_flags |= CONTEXT_UNWOUND_TO_CALL;
        first = false;
        if c.rip == 0 && !cross_callback(&mut c) {
            break;
        }
    }
    eprintln!("VIctory: RtlUnwindEx found no frame {target_frame:#x}");
    std::process::abort();
}

const RAX: usize = super::context::RAX;

/// The functions title code calls, as the host's System V ABI sees them
/// (through the bridge), except the two that read the caller's registers.
pub mod api {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    pub use super::{capture_context_address, debug_break_address, raise_exception_address};

    pub extern "C" fn lookup_function_entry(
        pc: usize,
        image_base: *mut usize,
        _history: *mut c_void,
    ) -> *const RuntimeFunction {
        let Some((base, entry)) = unwind::lookup(pc) else {
            if !image_base.is_null() {
                // SAFETY: the title's out-pointer.
                unsafe { image_base.write(0) };
            }
            return std::ptr::null();
        };
        if !image_base.is_null() {
            // SAFETY: the title's out-pointer.
            unsafe { image_base.write(base) };
        }
        entry
    }

    /// `RtlVirtualUnwind`.
    ///
    /// # Safety
    /// `ctx` and the out-pointers are the title's own.
    pub unsafe extern "C" fn virtual_unwind(
        kind: u32,
        base: usize,
        pc: usize,
        entry: *const RuntimeFunction,
        ctx: *mut Context,
        handler_data: *mut usize,
        frame: *mut u64,
        _pointers: *mut c_void,
    ) -> usize {
        // SAFETY: the title's context for this thread's stack.
        let ctx = unsafe { &mut *ctx };
        // SAFETY: an entry the title got from the lookup.
        let Some(u) = (unsafe { unwind::virtual_unwind(kind, base, pc, entry, ctx, None) }) else {
            return 0;
        };
        // SAFETY: the title's out-pointers, or null.
        unsafe {
            if !handler_data.is_null() {
                handler_data.write(u.handler_data);
            }
            if !frame.is_null() {
                frame.write(u.frame);
            }
        }
        u.handler
    }

    pub extern "C" fn add_function_table(entries: usize, count: u32, base: usize) -> i32 {
        unwind::add_function_table(entries, count, base);
        1
    }

    pub extern "C" fn delete_function_table(entries: usize) -> i32 {
        i32::from(unwind::delete_function_table(entries))
    }

    pub extern "C" fn pc_to_file_header(pc: usize, base: *mut usize) -> usize {
        let found = unwind::image_base_of(pc).unwrap_or(0);
        if !base.is_null() {
            // SAFETY: the title's out-pointer.
            unsafe { base.write(found) };
        }
        found
    }

    pub extern "C" fn add_vectored(first: u32, handler: usize) -> usize {
        add_vectored_handler(first != 0, Handler::Title(handler))
    }

    pub extern "C" fn remove_vectored(handle: usize) -> u32 {
        u32::from(remove_vectored_handler(handle))
    }

    /// Returns the previous filter's address (0 if none or ours).
    pub extern "C" fn set_unhandled(filter: usize) -> usize {
        let new = (filter != 0).then_some(Handler::Title(filter));
        match set_unhandled_filter(new) {
            Some(Handler::Title(f)) => f,
            _ => 0,
        }
    }

    /// `RtlRestoreContext`: continues at the context.
    ///
    /// # Safety
    /// `ctx` must describe code to run on this thread's stack.
    pub unsafe extern "C" fn restore_context(ctx: *const Context, _rec: *mut ExceptionRecord) {
        // SAFETY: forwarded from the caller.
        unsafe { resume(ctx) }
    }

    /// `RtlUnwindEx`.
    ///
    /// # Safety
    /// Called with a record and context of the title's.
    pub unsafe extern "C" fn unwind_ex(
        target_frame: u64,
        target_ip: usize,
        rec: *mut ExceptionRecord,
        retval: u64,
        orig: *mut Context,
        history: *mut c_void,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { super::unwind_ex(target_frame, target_ip, rec, retval, orig, history) }
    }

    /// `__C_specific_handler`: the language handler of `__try`/`__except`
    /// and `__try`/`__finally` (the scope table is the handler data).
    ///
    /// # Safety
    /// Called by the dispatcher (or the unwinder) with their records.
    pub unsafe extern "C" fn c_specific_handler(
        rec: *mut ExceptionRecord,
        frame: u64,
        ctx: *mut Context,
        dc: *mut DispatcherContext,
    ) -> u32 {
        // SAFETY: records the dispatcher built.
        let (flags, dc) = unsafe { ((*rec).flags, &mut *dc) };
        let table = dc.handler_data as *const u32;
        // SAFETY: the scope table: a count, then 16 bytes per scope.
        let count = unsafe { table.read_unaligned() } as usize;
        let scope = |i: usize| -> [u32; 4] {
            // SAFETY: `i < count`.
            unsafe { (table.add(1 + i * 4) as *const [u32; 4]).read_unaligned() }
        };
        let base = dc.image_base;
        let pc = dc.control_pc;
        if flags & (EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND) != 0 {
            for i in dc.scope_index as usize..count {
                let [begin, end, handler, jump] = scope(i);
                if pc < base + u64::from(begin) || pc >= base + u64::from(end) || jump != 0 {
                    continue;
                }
                if flags & EXCEPTION_TARGET_UNWIND != 0
                    && dc.target_ip >= base + u64::from(begin)
                    && dc.target_ip < base + u64::from(end)
                {
                    break;
                }
                dc.scope_index = i as u32 + 1;
                // The termination handler: `__finally`.
                // SAFETY: title code, (abnormal termination, frame).
                unsafe { call_win64((base + u64::from(handler)) as usize, &[1, frame]) };
            }
            return EXCEPTION_CONTINUE_SEARCH_DISPOSITION;
        }
        for i in dc.scope_index as usize..count {
            let [begin, end, handler, jump] = scope(i);
            if pc < base + u64::from(begin) || pc >= base + u64::from(end) || jump == 0 {
                continue;
            }
            if handler != 1 {
                let mut ptrs = ExceptionPointers {
                    record: rec,
                    context: ctx,
                };
                // SAFETY: title filter (EXCEPTION_POINTERS*, frame).
                let verdict = unsafe {
                    call_win64(
                        (base + u64::from(handler)) as usize,
                        &[&raw mut ptrs as u64, frame],
                    ) as u32 as i32
                };
                match verdict {
                    EXCEPTION_CONTINUE_SEARCH => continue,
                    EXCEPTION_CONTINUE_EXECUTION => return EXCEPTION_CONTINUE_EXECUTION_DISPOSITION,
                    _ => {}
                }
            }
            // SAFETY: the target is the scope's landing pad; this unwinds
            // and does not return.
            unsafe {
                super::unwind_ex(
                    frame,
                    (base + u64::from(jump)) as usize,
                    rec,
                    0,
                    dc.context_record,
                    dc.history_table,
                )
            };
        }
        EXCEPTION_CONTINUE_SEARCH_DISPOSITION
    }
}

/// `VICTORY_TRACE_AV=1`: classify ACCESS_VIOLATION pointers and dump a call chain.
pub(crate) fn trace_av_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_AV").is_ok_and(|v| v.trim() == "1"))
}

/// Host-side fault facts from `victory_rt::Fault`, for the next `av-trace` line.
#[derive(Clone, Copy, Debug, Default)]
pub struct AvFaultMeta {
    pub signo: u32,
    pub si_code: u32,
    pub esr: u32,
    pub host_pc: u64,
}

std::thread_local! {
    static AV_FAULT_META: std::cell::Cell<Option<AvFaultMeta>> = const { std::cell::Cell::new(None) };
}

/// Arm64 lift path: stash `RtFault` fields so the SEH `av-trace` line can name maperr/accerr/adraln.
pub fn note_av_fault_meta(signo: u32, si_code: u32, esr: u32, host_pc: u64) {
    if !trace_av_enabled() {
        return;
    }
    AV_FAULT_META.with(|c| {
        c.set(Some(AvFaultMeta {
            signo,
            si_code,
            esr,
            host_pc,
        }))
    });
}

fn take_av_fault_meta() -> Option<AvFaultMeta> {
    AV_FAULT_META.with(|c| c.take())
}

/// Darwin `si_code` (+ signo) → why the CPU refused the access (testable; no guest bytes).
/// `maperr`/`accerr` ⇒ unmapped or protected (UAF / decommit face); `adraln` ⇒ unaligned atomic/access (lift face).
pub(crate) fn classify_av_fault_kind(signo: u32, si_code: u32) -> &'static str {
    match (signo, si_code) {
        // SIGSEGV: SEGV_MAPERR=1, SEGV_ACCERR=2 (macOS).
        (11, 1) => "maperr",
        (11, 2) => "accerr",
        // SIGBUS: BUS_ADRALN=1, BUS_ADRERR=2 (macOS).
        (10, 1) => "adraln",
        (10, 2) => "adrerr",
        (10, _) => "bus",
        (11, _) => "segv",
        _ => "other",
    }
}

/// What kind of bad pointer an AV hit (testable; no guest bytes).
pub(crate) fn classify_av_ptr(ptr: u64, image_base: Option<u64>) -> &'static str {
    if ptr == 0 {
        return "null";
    }
    if ptr < 0x1_0000 {
        return "near_null";
    }
    // macOS aarch64 XMem/title VA window low bound (`xmem::address_range`, PAGEZERO end).
    if ptr == 0x1_0000_0000 {
        return "xmem_window_lo";
    }
    if let Some(base) = image_base {
        if ptr == base {
            return "image_base";
        }
        if ptr > base && ptr - base < 0x1000 {
            return "image_base_plus";
        }
    }
    // Console GPU VAs seen in title structs (e.g. 0x244e_0000_0010).
    if (ptr >> 40) >= 0x20 && (ptr >> 40) <= 0x2f {
        return "gpu_va_like";
    }
    "other"
}

#[cfg(test)]
mod empty_bbox_tests {
    use super::{classify_av_ptr, empty_bbox_ptr, soft_av_target};

    #[test]
    fn roadmap_empty_bbox_patterns_are_soft_targets() {
        assert!(empty_bbox_ptr(0xfc00_fc00_fc00_7c00));
        assert!(empty_bbox_ptr(0xfc00_7c00_7c00_7cb0));
        assert!(empty_bbox_ptr(0x7f80_0000_7f80_0000));
        assert!(soft_av_target(0xfc00_fc00_fc00_7c00));
        assert!(soft_av_target(0x10)); // null+0x10
        assert!(!empty_bbox_ptr(0x185c_ed80));
        assert!(!soft_av_target(0x185c_ed80));
        assert!(soft_av_target(0)); // null RIP soft path
    }

    #[test]
    fn av_ptr_classes_separate_sentinel_from_gpu_va() {
        assert_eq!(classify_av_ptr(0x1_0000_0000, Some(0x14000_0000)), "xmem_window_lo");
        assert_eq!(classify_av_ptr(0x244e_0000_0010, None), "gpu_va_like");
        assert_eq!(classify_av_ptr(0x14000_0000, Some(0x14000_0000)), "image_base");
        assert_eq!(classify_av_ptr(0x14000_000c, Some(0x14000_0000)), "image_base_plus");
        assert_eq!(classify_av_ptr(0x10, None), "near_null");
        assert_eq!(classify_av_ptr(0x3041_890b8, Some(0x14000_0000)), "other");
    }

    #[test]
    fn av_fault_kind_separates_maperr_accerr_adraln() {
        use super::classify_av_fault_kind;
        assert_eq!(classify_av_fault_kind(11, 1), "maperr");
        assert_eq!(classify_av_fault_kind(11, 2), "accerr");
        assert_eq!(classify_av_fault_kind(10, 1), "adraln");
        assert_eq!(classify_av_fault_kind(10, 2), "adrerr");
    }
}
