//! The exception dispatcher: vectored handlers, structured handling over
//! the mapped images' unwind data, the unhandled-exception filter, and the
//! jump back into title code with a `CONTEXT`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::context::*;
use super::fault_stack::location;
use super::unwind::{self, Bounds, RuntimeFunction, UNW_FLAG_EHANDLER, UNW_FLAG_UHANDLER};
use crate::native::call_win64;
use crate::native::teb::{self, OFF_STACK_BASE, OFF_STACK_LIMIT};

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

/// How many first-chance faults are kept. A fatal fault is often the second one, a fraction of a
/// millisecond after a first one on another thread that a title handler took: the fault that
/// started it must still be readable when the process gives up.
const RECENT_FAULTS: usize = 8;

/// A first-chance fault as it was seen, for the fatal report.
struct RecentFault {
    tid: std::thread::ThreadId,
    line: String,
}

static RECENT: Mutex<VecDeque<RecentFault>> = Mutex::new(VecDeque::new());

/// Up to 16 bytes at `pc`, hex, and nothing outside an image: the instruction that faulted stays
/// readable after the fact, without the binary.
fn code_bytes(pc: usize) -> String {
    if unwind::image_base_of(pc).is_none() {
        return String::new();
    }
    let mut out = String::with_capacity(32);
    for i in 0..16 {
        // Two 8-byte reads: a read that runs past the image stops the copy.
        let Some(word) = super::super::dump::read_checked(pc + (i & !7)) else { break };
        let byte = (word >> (8 * (i & 7))) as u8;
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// One line on a fault: where, what it named, and the bytes it tried to run.
fn fault_line(c: &Context, r: &ExceptionRecord) -> String {
    let g = &c.gpr;
    let words = if (0x10000..0x7fff_ffff_0000).contains(&g[1]) {
        let mut w = Vec::with_capacity(8);
        for i in 0..8 {
            let word = super::super::dump::read_checked(g[1] as usize + 8 * i);
            w.push(word.map_or_else(|| "-".to_string(), |v| format!("{v:x}")));
        }
        format!(" [rcx]={w:?}")
    } else {
        String::new()
    };
    format!(
        "code={:#010x} at={} info={:x?} rax={:#x} rcx={:#x} rdx={:#x} rsp={:#x} r8={:#x} r10={:#x} bytes={}{words}",
        r.code,
        location(c.rip as usize),
        &r.information[..2],
        g[0],
        g[1],
        g[2],
        g[4],
        g[8],
        g[10],
        code_bytes(c.rip as usize),
    )
}

fn remember(line: String) {
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    if recent.len() == RECENT_FAULTS {
        recent.pop_front();
    }
    recent.push_back(RecentFault {
        tid: std::thread::current().id(),
        line,
    });
}

/// The faults kept, oldest first. Empties the list.
fn recent_faults() -> Vec<RecentFault> {
    std::mem::take(&mut *RECENT.lock().unwrap_or_else(|e| e.into_inner())).into()
}

/// `AddVectoredExceptionHandler`: `first` puts it ahead of the others.
/// Returns the handle to remove it with.
pub fn add_vectored_handler(first: bool, handler: Handler) -> usize {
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
}

thread_local! {
    static ACTIVE: RefCell<Vec<Active>> = const { RefCell::new(Vec::new()) };
}

fn stack_bounds() -> Bounds {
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
    backtrace_where(start, bounds, &|_| true)
}

/// [`backtrace`], ending also at the first frame whose code `readable` says cannot be read: an
/// unwind step reads the code at its `pc` (looking for an epilogue) with plain reads.
pub(super) fn backtrace_where(start: Context, bounds: Bounds, readable: &dyn Fn(usize) -> bool) -> Vec<usize> {
    let mut u = start;
    let mut chain = vec![u.rip as usize];
    for _ in 0..24 {
        let pc = if chain.len() == 1 { u.rip } else { u.rip.wrapping_sub(1) } as usize;
        if !stack_ok(&u, bounds) || !readable(pc) {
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
    {
        // A software continuation returns through its own import. Let that import remove the
        // dispatch frames it started, keeping an outer handler active when the calls are nested.
        // SAFETY: valid, per the caller.
        let at = unsafe { (*ctx).rip };
        if _ret == 0 && at != 0 && CONTINUE_AT.get() == at {
            std::panic::resume_unwind(Box::new(Continued));
        }
        // A guest jump drops the host dispatch frames. Their addresses cannot be compared to guest RSP.
        ACTIVE.with(|a| a.borrow_mut().clear());
        // SAFETY: forwarded from the caller.
        unsafe { crate::native::guest::resume(ctx, _ret) }
    }
}

/// An unwind that reached the bottom of a callback (a zero return address: the guest function was called by a host
/// function, which a guest function called) continues in the guest frame that made the host call, as if the host
/// function were an ordinary frame. Returns false at the bottom of the thread.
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
struct Continued;

thread_local! {
    /// The `rip` a `RaiseException` made by guest code returns to (0 outside one).
    static CONTINUE_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`raise_record`] for `RaiseException` called from guest code: returns true when a handler (a vectored one, say,
/// as for the debugger-name exception `0x406D1388`) continued execution at the instruction after the call, so the
/// caller can return from the import with the handler's changes to the context. Every other end is as for
/// [`raise_record`].
///
/// # Safety
/// As [`raise_record`]; `ctx.rip` is the return address of the guest call that is being served.
pub unsafe fn raise_record_continuable(ctx: *mut Context, rec: *mut ExceptionRecord) -> bool {
    // SAFETY: valid, per the caller.
    let rip = unsafe { (*ctx).rip };
    let saved = CONTINUE_AT.replace(rip);
    let depth = ACTIVE.with(|a| a.borrow().len());
    // SAFETY: forwarded.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { raise_record(ctx, rec) }));
    CONTINUE_AT.set(saved);
    ACTIVE.with(|a| a.borrow_mut().truncate(depth));
    match result {
        Err(payload) if payload.is::<Continued>() => true,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Starts the dispatch of an exception raised by guest code (`raise_record`) or by the host for it.
extern "C-unwind" fn dispatch_exception(ctx: *mut Context, rec: *mut ExceptionRecord, _teb: usize) -> ! {
    ACTIVE.with(|a| {
        a.borrow_mut().push(Active {
            ctx,
        });
    });
    // SAFETY: a context and record the entry stub was given.
    unsafe { dispatch(ctx, rec) }
}

/// # Safety
/// `ctx` and `rec` stay valid until the thread is resumed.
unsafe fn dispatch(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    // First-chance log: the title's own handlers may hide where a fault started.
    // SAFETY: both are ours for this dispatch.
    unsafe {
        let (c, r) = (&*ctx, &*rec);
        if r.code != 0x406d_1388 && r.code != 0xe06d_7363 {
            let line = fault_line(c, r);
            remember(line.clone());
            let g = &c.gpr;
            tracing::warn!(
                tid = format_args!("{:?}", std::thread::current().id()),
                code = format_args!("{:#010x}", r.code),
                at = format_args!("{:#x}", c.rip),
                image = format_args!("{:#x?}", unwind::image_base_of(c.rip as usize).map(|b| c.rip as usize - b)),
                info = format_args!("{:x?}", &r.information[..2]),
                rax = format_args!("{:#x}", g[0]), rcx = format_args!("{:#x}", g[1]),
                rdx = format_args!("{:#x}", g[2]), rsp = format_args!("{:#x}", g[4]),
                r8 = format_args!("{:#x}", g[8]), r10 = format_args!("{:#x}", g[10]),
                "first-chance exception"
            );
            // Where, what it named, and the bytes, without the summary's abbreviations.
            tracing::warn!("fault {line}");
            // BAREMETAL_FAULT_STACK: how the thread got here and what the address it touched is.
            if super::fault_stack::on() {
                tracing::warn!("fault stack {}", super::fault_stack::line(c, r, stack_bounds()));
            }
            // Debugging aid: BAREMETAL_PEEK=rva,rva,... prints those qwords of
            // the faulting image.
            if let (Ok(list), Some(base)) = (
                baremetal_core::switches::PEEK.var(),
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

/// What runs once before the process ends on an exception nobody took ([`set_fatal_hook`]).
static FATAL_HOOK: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs once, on the faulting thread, before the process ends on an unhandled
/// exception: after the title's filter has answered, before the exit it asks for or the abort
/// that follows, and not when it resumes the title ([`after_filter`]). The app stops the GPU's
/// work there, as it does on a signal, so a fatal fault does not leave the GPU's memory allocated.
pub fn set_fatal_hook(hook: fn()) {
    let _ = FATAL_HOOK.set(hook);
}

fn run_fatal_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some(hook) = FATAL_HOOK.get() {
            hook();
        }
    });
}

/// What follows the unhandled-exception filter's answer (`None`: no filter).
#[derive(Debug, PartialEq)]
enum AfterFilter {
    /// `EXCEPTION_CONTINUE_EXECUTION`: the title goes on.
    Resume,
    /// `EXCEPTION_EXECUTE_HANDLER`: the process exits with the code.
    Exit,
    /// Anything else, or no filter: the process aborts.
    Abort,
}

/// The step after the filter's answer, running `ending` (the fatal hook) first when the process
/// is about to end, and only then: a title that resumes keeps its GPU work, which the hook stops
/// (it raises every event and empties the residency sets).
fn after_filter(answer: Option<i32>, ending: impl FnOnce()) -> AfterFilter {
    let next = match answer {
        Some(EXCEPTION_CONTINUE_EXECUTION) => AfterFilter::Resume,
        Some(EXCEPTION_EXECUTE_HANDLER) => AfterFilter::Exit,
        _ => AfterFilter::Abort,
    };
    if next != AfterFilter::Resume {
        ending();
    }
    next
}

/// Nobody took the exception: the unhandled-exception filter, then the end.
unsafe fn unhandled(ctx: *mut Context, rec: *mut ExceptionRecord) -> ! {
    let filter = *UNHANDLED.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: valid for the whole dispatch.
    let (code, address) = unsafe { ((*rec).code, (*rec).address) };
    let information = unsafe { (*rec).information };
    // SAFETY: as above.
    let line = unsafe { fault_line(&*ctx, &*rec) };
    let tid = std::thread::current().id();
    let answer = filter.map(|handler| {
        let mut ptrs = ExceptionPointers {
            record: rec,
            context: ctx,
        };
        // SAFETY: `ptrs` is ours.
        unsafe { handler.call(&mut ptrs) }
    });
    match after_filter(answer, run_fatal_hook) {
        AfterFilter::Resume => {
            // SAFETY: as above.
            unsafe { resume(ctx) }
        }
        AfterFilter::Exit => std::process::exit(code as i32),
        AfterFilter::Abort => {}
    }
    let place = location(address);
    // SAFETY: valid for the whole dispatch.
    eprintln!("baremetal: unhandled exception {code:#010x} at {place} {information:x?}");
    // The fatal path is often a later fault of its own (a null read in the title's error path):
    // the one that started it is in the line here and in the faults kept before it.
    eprintln!("baremetal: fault on {tid:?}: {line}");
    for f in recent_faults() {
        eprintln!("baremetal: earlier fault on {:?}: {}", f.tid, f.line);
    }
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
    eprintln!("baremetal: RtlUnwindEx found no frame {target_frame:#x}");
    std::process::abort();
}

const RAX: usize = super::context::RAX;

/// The functions title code calls, as the host's System V ABI sees them
/// (through the bridge), except the two that read the caller's registers.
pub mod api {
    use super::*;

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

#[cfg(test)]
mod continued_exception_tests {
    use super::*;
    use std::cell::Cell;

    const OUTER: usize = 0x1000;
    const INNER: usize = 0x2000;

    thread_local! {
        static OUTER_FRAME_SURVIVED: Cell<bool> = const { Cell::new(false) };
    }

    extern "C" fn continue_nested(ptrs: *mut ExceptionPointers) -> i32 {
        // SAFETY: called by the dispatcher with live pointers.
        let ptrs = unsafe { &*ptrs };
        let address = unsafe { (*ptrs.record).address };
        if address == OUTER {
            let mut inner = Context::zeroed();
            inner.rip = INNER as u64;
            let mut rec = ExceptionRecord::new(0x406d_1388, 0, INNER);
            // SAFETY: the synthetic context and record are kept live through dispatch.
            unsafe { raise_record_continuable(&raw mut inner, &raw mut rec) };
            let outer_is_active = ACTIVE.with(|active| {
                active.borrow().last().is_some_and(|frame| frame.ctx == ptrs.context)
            });
            OUTER_FRAME_SURVIVED.set(outer_is_active);
        }
        if matches!(address, OUTER | INNER) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }

    #[test]
    fn continuing_a_nested_exception_keeps_the_outer_dispatch() {
        let handler = add_vectored_handler(true, Handler::Host(continue_nested));
        let mut outer = Context::zeroed();
        outer.rip = OUTER as u64;
        let mut record = ExceptionRecord::new(0x406d_1388, 0, OUTER);
        // SAFETY: as in the nested handler.
        let continued = unsafe { raise_record_continuable(&raw mut outer, &raw mut record) };
        assert!(remove_vectored_handler(handler));
        assert!(continued);
        assert!(OUTER_FRAME_SURVIVED.get());
        assert!(ACTIVE.with(|active| active.borrow().is_empty()));
    }
}

#[cfg(test)]
mod fatal_hook_tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    static RUNS: AtomicU32 = AtomicU32::new(0);

    /// The fatal hook runs only when the process ends after the filter: not when the filter
    /// resumes the title (its GPU work must go on), and before an exit or an abort.
    #[test]
    fn the_fatal_hook_runs_only_when_the_filter_ends_the_process() {
        use super::{AfterFilter, after_filter};
        let runs = std::cell::Cell::new(0);
        let count = || runs.set(runs.get() + 1);
        assert_eq!(after_filter(Some(super::EXCEPTION_CONTINUE_EXECUTION), count), AfterFilter::Resume);
        assert_eq!(runs.get(), 0, "a filter that resumes the title does not stop the GPU");
        assert_eq!(after_filter(Some(super::EXCEPTION_EXECUTE_HANDLER), count), AfterFilter::Exit);
        assert_eq!(after_filter(Some(0), count), AfterFilter::Abort);
        assert_eq!(after_filter(None, count), AfterFilter::Abort);
        assert_eq!(runs.get(), 3);
    }

    /// The hook a fatal fault runs (the app's GPU stop) runs once, however many threads fault.
    #[test]
    fn the_fatal_hook_runs_once() {
        super::set_fatal_hook(|| {
            RUNS.fetch_add(1, Ordering::Relaxed);
        });
        let threads: Vec<_> = (0..4).map(|_| std::thread::spawn(super::run_fatal_hook)).collect();
        for t in threads {
            t.join().unwrap();
        }
        super::run_fatal_hook();
        assert_eq!(RUNS.load(Ordering::Relaxed), 1);
    }
}

#[cfg(test)]
mod recent_fault_tests {
    /// The faults kept are the last ones, oldest first, and reading them empties the list: a fault
    /// that comes right after another one must be in the fatal report, and only once.
    #[test]
    fn the_fatal_report_keeps_the_last_faults_in_order() {
        for i in 0..super::RECENT_FAULTS + 2 {
            super::remember(format!("fault {i}"));
        }
        let kept: Vec<String> = super::recent_faults().into_iter().map(|f| f.line).collect();
        let want: Vec<String> =
            (2..super::RECENT_FAULTS + 2).map(|i| format!("fault {i}")).collect();
        assert_eq!(kept, want);
        assert!(super::recent_faults().is_empty());
    }

    /// An address in no image is printed as it is, not as an offset from a base it has not got.
    #[test]
    fn an_address_outside_the_images_is_printed_as_it_is() {
        assert_eq!(super::location(0x1234_5678), "0x12345678");
    }

    /// Code bytes are read where the image keeps them, and nothing is read outside an image.
    #[test]
    fn code_bytes_are_read_from_the_faulting_image() {
        let mem = vec![0x55u8, 0x48, 0x89, 0xe5, 0xe8, 0xc6, 0x2f, 0x40, 0x09, 0x90];
        let base = mem.as_ptr() as usize;
        super::unwind::add_image(base, 0x1000, None);
        let got = super::code_bytes(base);
        assert!(got.starts_with("554889e5e8c62f400990"), "got {got:?} at {base:#x}");
        assert_eq!(super::code_bytes(0x1000_0000_0000), "");
        super::unwind::remove_image(base);
    }
}
