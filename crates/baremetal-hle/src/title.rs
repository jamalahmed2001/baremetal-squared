//! The two crossings between our runtime and title code that need care on
//! the native macOS path (title code is recompiled Windows x64 code; ours is
//! native arm64). On Windows and Wine both are plain calls and nothing here
//! does anything.
//!
//! * [`expose`]: an object (first word = method table) is being handed to
//!   the title. On macOS its table word is replaced by a copy whose slots
//!   lifted code can call. `this` stays the object's address, so our methods
//!   find their state as before. Rust unit tests that call methods directly
//!   through their tables run without a mapped title.
//! * [`call`]: calls a callback pointer the title gave us. If it points into
//!   a mapped title image it goes through `call_win64`; a function of ours
//!   (a Rust callback, as tests and internal completions use) is called
//!   directly.
//!
//! On macOS the `arm64` module below implements them: title code is lifted C
//! (`baremetal-rt`) and a crossing is a runtime import thunk or `rt_call_guest`.

/// Gives the object at `this`, whose first word is a method table of `len`
/// slots, a table the title can call. Idempotent.
///
/// # Safety
/// `this` is a live object of ours whose first word is such a table pointer, kept in an
/// `AtomicPtr` (or inside an `UnsafeCell`): the store goes through a shared pointer and may race
/// other threads' reads.
#[inline]
pub unsafe fn expose<T>(this: *const T, len: usize, area: &'static str) -> *const T {
    #[cfg(target_os = "macos")]
    // SAFETY: forwarded.
    unsafe {
        arm64::expose_object(this.cast(), len, area)
    };
    #[cfg(not(target_os = "macos"))]
    let _ = (len, area);
    this
}

/// Calls the `extern "system"` function at `f` with integer or pointer
/// `args` (up to 6), returning `rax`. Narrow results (`HRESULT`, `bool`)
/// are the caller's to truncate.
///
/// # Safety
/// `f` is a function of that signature, ours or the title's.
pub unsafe fn call(f: usize, args: &[u64]) -> u64 {
    #[cfg(target_os = "macos")]
    if is_title_code(f) {
        // SAFETY: forwarded.
        return unsafe { call_win64(f, args) };
    }
    let a = |i: usize| args.get(i).copied().unwrap_or(0);
    // SAFETY: forwarded; unused trailing arguments are ignored by the callee.
    unsafe {
        let f: unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64 = std::mem::transmute::<
            usize,
            unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64,
        >(f);
        f(a(0), a(1), a(2), a(3), a(4), a(5))
    }
}

#[cfg(target_os = "macos")]
pub(crate) use arm64::{call_win64, host_callbacks, is_title_code, stub_for};

/// The arm64 host: title code is recompiled (`baremetal-rt`) and runs in this process. There is no GS
/// to swap and no argument remapping in a bridge stub: the runtime marshals a lifted call into one of
/// our functions from its signature string ([`crate::abi`]), and enters lifted code with `rt_call_guest`.
#[cfg(target_os = "macos")]
pub mod arm64 {
    use std::cell::Cell;
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;

    use baremetal_loader::native::teb;

    use crate::abi;

    fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Makes the calling thread's TEB (the loader's, with its static TLS) the one `gs:` reads in lifted
    /// code, and the thread's guest stack the TEB's. Runs once per thread, before its first guest call.
    pub fn attach_thread() {
        thread_local!(static ATTACHED: Cell<bool> = const { Cell::new(false) });
        if ATTACHED.get() {
            return;
        }
        let block = teb::current();
        // SAFETY: the TEB block, whose stack base and limit the loader set.
        let (hi, lo) = unsafe {
            (
                block.add(teb::OFF_STACK_BASE).cast::<usize>().read(),
                block.add(teb::OFF_STACK_LIMIT).cast::<usize>().read(),
            )
        };
        // SAFETY: the loader owns both the TEB and the guest stack until thread teardown.
        unsafe { baremetal_rt::thread_init(block, lo as *mut u8, hi as *mut u8) };
        ATTACHED.set(true);
    }

    /// Calls the Windows x64 function `f` of the title.
    ///
    /// # Safety
    /// `f` is a lifted function taking `args.len()` integer or pointer arguments.
    pub unsafe fn call_win64(f: usize, args: &[u64]) -> u64 {
        attach_thread();
        baremetal_rt::call_guest(f as u64, args, 0).0
    }

    /// Lets the loader (thread starts, TLS callbacks, `DllMain`) enter recompiled code. Call once, after the
    /// runtime is loaded.
    pub fn install() {
        baremetal_loader::native::guest::install(call_win64);
        baremetal_loader::native::guest::install_resume(resume_context);
        baremetal_loader::native::guest::install_callback_frame(callback_frame);
        baremetal_rt::install_fault_hook(on_fault);
        // `BAREMETAL_DESC_SITES` (#536): the bulk-copy wrappers the import resolver serves when the
        // instrument is on (`descriptor_sites::interposed`). Lifted code calls them through thunks,
        // which marshal by the signature recorded here: `i` is the signature letter for an integer
        // or a pointer (there is no `p`), so all three wrappers are three integers and an integer
        // result.
        for (f, sig) in [
            (baremetal_loader::native::descriptor_sites::memcpy_wrapped as *const () as usize, "iii>i"),
            (baremetal_loader::native::descriptor_sites::memmove_wrapped as *const () as usize, "iii>i"),
            (baremetal_loader::native::descriptor_sites::memset_wrapped as *const () as usize, "iii>i"),
        ] {
            abi::record(f, sig);
        }
    }

    // ---- exceptions: the Windows CONTEXT over the lifted `Cpu`, faults, and the two raw imports ----

    use baremetal_loader::native::seh::context::{self as seh_context, Context, ExceptionRecord};
    use baremetal_rt::{Cpu, reg};

    /// Raw thunks (functions of the lifted `Cpu`): their addresses, to tell `stub_for`.
    static RAW: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

    /// The address to serve for an import that reads the caller's registers: `stub_for` makes it a `Raw` thunk.
    pub fn raw_export(f: unsafe extern "C" fn(*mut Cpu)) -> usize {
        let address = f as usize;
        lock(&RAW).get_or_insert_default().insert(address);
        address
    }

    /// A context from the lifted registers, with the `rip` and `rsp` the caller gives.
    fn context_of(cpu: &Cpu, rip: u64, rsp: u64) -> Context {
        let mut c = Context::zeroed();
        c.context_flags = seh_context::CONTEXT_FULL;
        c.gpr = cpu.r;
        c.gpr[seh_context::RSP] = rsp;
        c.rip = rip;
        for (i, x) in cpu.x.iter().enumerate() {
            *c.xmm_mut(i) = *x;
        }
        c.set_mxcsr(0x1F80);
        c.eflags = 0x246;
        (c.seg_cs, c.seg_ds, c.seg_es, c.seg_fs, c.seg_gs, c.seg_ss) = (0x33, 0x2B, 0x2B, 0x53, 0x2B, 0x2B);
        c
    }

    /// `RtlCaptureContext(rcx: CONTEXT *)`: the caller's registers as of the call (lifted code spills at
    /// every call), `rip` the return address and `rsp` as after the return.
    ///
    /// # Safety
    /// Called by the runtime with the `Cpu` of a lifted call.
    pub unsafe extern "C" fn capture_context(cpu: *mut Cpu) {
        // SAFETY: the Cpu of the call; `rcx` is the title's CONTEXT.
        unsafe {
            let c = &*cpu;
            let rsp = c.r[reg::RSP];
            let ctx = context_of(c, (rsp as *const u64).read_unaligned(), rsp + 8);
            (c.r[reg::RCX] as *mut Context).write_unaligned(ctx);
        }
    }

    /// Dispatch a software exception from a raw import. If a handler continues at the
    /// return address, reload the edited registers when the lifted caller returns.
    ///
    /// # Safety
    /// `cpu` points to the live state of a lifted import call.
    unsafe fn dispatch_software_exception(cpu: *mut Cpu, mut ctx: Context, mut rec: ExceptionRecord) {
        // SAFETY: the context and record live through dispatch. Handlers can call back into the guest.
        if unsafe { baremetal_loader::native::seh::raise_record_continuable(&raw mut ctx, &raw mut rec) } {
            // SAFETY: the handler returned, and the raw import still owns this Cpu.
            let cpu = unsafe { &mut *cpu };
            cpu.r = ctx.gpr;
            // The import bridge adds eight bytes when it returns to the caller.
            cpu.r[reg::RSP] = cpu.r[reg::RSP].wrapping_sub(8);
            for (i, x) in cpu.x.iter_mut().enumerate() {
                *x = *ctx.xmm(i);
            }
        }
    }

    /// `RaiseException(rcx: code, edx: flags, r8d: count, r9: arguments)`: dispatches the exception
    /// from the caller's context. A handler can continue at the return address.
    ///
    /// # Safety
    /// Called by the runtime with the `Cpu` of a lifted call.
    pub unsafe extern "C" fn raise_exception(cpu: *mut Cpu) {
        // SAFETY: the Cpu of the call; the arguments are the title's.
        unsafe {
            let c = &*cpu;
            let rsp = c.r[reg::RSP];
            let ret = (rsp as *const u64).read_unaligned();
            let ctx = context_of(c, ret, rsp + 8);
            let mut rec = ExceptionRecord::new(c.r[reg::RCX] as u32, c.r[reg::RDX] as u32, ret as usize);
            let count = (c.r[reg::R8] as usize).min(15);
            rec.number_parameters = count as u32;
            let args = c.r[reg::R9] as *const usize;
            if !args.is_null() {
                std::ptr::copy_nonoverlapping(args, rec.information.as_mut_ptr(), count);
            }
            dispatch_software_exception(cpu, ctx, rec);
        }
    }

    /// `DebugBreak()`: `EXCEPTION_BREAKPOINT` from the caller's context, as Windows raises it (a
    /// handler that continues resumes after the call; see `debug_break_address` in the loader).
    ///
    /// # Safety
    /// Called by the runtime with the `Cpu` of a lifted call.
    pub unsafe extern "C" fn debug_break(cpu: *mut Cpu) {
        // SAFETY: the Cpu of the call.
        unsafe {
            let c = &*cpu;
            let rsp = c.r[reg::RSP];
            let ret = (rsp as *const u64).read_unaligned();
            let ctx = context_of(c, ret, rsp + 8);
            let rec = ExceptionRecord::new(seh_context::EXCEPTION_BREAKPOINT, 0, ret as usize);
            dispatch_software_exception(cpu, ctx, rec);
        }
    }

    /// Continues at an unwound context: its registers into the runtime's frame for the landing pad.
    unsafe fn resume_context(ctx: &Context, ret: u64) -> ! {
        let mut xmm = [[0u8; 16]; 16];
        for (i, x) in xmm.iter_mut().enumerate() {
            *x = *ctx.xmm(i);
        }
        if baremetal_core::switches::TRACE_RESUME.on() {
            eprintln!("resume rip {:#x} ret {:#x} rsp {:#x}", ctx.rip, ret, ctx.gpr[4]);
        }
        // SAFETY: an unwound context at a landing pad, per the loader.
        unsafe { baremetal_rt::resume(&ctx.gpr, &xmm, ctx.rip, ret) }
    }

    /// The guest frame a callback was made from (`rt_callback_context`), for the unwinder.
    fn callback_frame(slot: u64) -> Option<baremetal_loader::native::guest::CallbackFrame> {
        let f = baremetal_rt::callback_frame(slot)?;
        Some(baremetal_loader::native::guest::CallbackFrame { gpr: f.gpr, xmm: f.xmm, rip: f.rip, rsp: f.rsp })
    }

    #[repr(C)]
    struct DlInfo {
        file: *const std::ffi::c_char,
        base: *mut std::ffi::c_void,
        symbol: *const std::ffi::c_char,
        address: *mut std::ffi::c_void,
    }

    unsafe extern "C" {
        fn dladdr(address: *const std::ffi::c_void, info: *mut DlInfo) -> i32;
    }

    /// The RVA of the lifted function (`f_<rva>`, or the body `fb_<rva>` of one with landing pads) holding
    /// the host instruction at `pc`.
    fn lifted_function_at(pc: u64) -> Option<u32> {
        let mut info = DlInfo {
            file: std::ptr::null(),
            base: std::ptr::null_mut(),
            symbol: std::ptr::null(),
            address: std::ptr::null_mut(),
        };
        // SAFETY: a valid out pointer; the name is a NUL-terminated string owned by dyld.
        let name = unsafe {
            if dladdr(pc as *const _, &mut info) == 0 || info.symbol.is_null() {
                return None;
            }
            std::ffi::CStr::from_ptr(info.symbol).to_str().ok()?
        };
        let name = name.trim_start_matches('_');
        let hex = name.strip_prefix("fb_").or_else(|| name.strip_prefix("f_"))?;
        u32::from_str_radix(hex, 16).ok()
    }

    /// A fault in lifted code (`baremetal_rt::install_fault_hook`): an exception in the faulting function.
    ///
    /// Lifted code keeps its registers in host registers between calls, so what is exact at a fault is the
    /// last spill: the function's state at entry, or at its latest call (the return address on its stack is
    /// in the function), or, in a function with landing pads, at the last instruction that could fault
    /// (the lifter records it in `Cpu::rip`). The context is that state. A function that faults after its
    /// prologue and before any call unwinds as if at entry.
    unsafe extern "C" fn on_fault(f: *const baremetal_rt::Fault) {
        // SAFETY: the runtime's record, and the Cpu it names.
        let (fault, run) = unsafe { (&*f, &*(*f).run) };
        // An integer divide error the lifted code found itself (`rt_de`: SIGFPE with FPE_INTDIV or FPE_INTOVF): the
        // registers were spilled right before and `addr` is the instruction, so the context is exact.
        let divide = fault.signo == 8 && matches!(fault.code, 1 | 2);
        let (rip, sp) = if divide {
            (fault.addr, run.r[reg::RSP])
        } else {
            let Some((base, begin)) = baremetal_rt::image_of_pc(fault.pc)
                .and_then(|base| Some((base, base + lifted_function_at(fault.pc)? as usize)))
            else {
                eprintln!("baremetal: fault at host {:#x} outside any lifted function", fault.pc);
                std::process::abort();
            };
            let end = baremetal_loader::native::seh::unwind::lookup(begin).map_or(begin, |(_, e)| {
                // SAFETY: an entry of an image we mapped.
                base + unsafe { (*e).end } as usize
            });
            let rsp = run.r[reg::RSP];
            // SAFETY: the guest stack as of the last spill: the return address (or entry state) is at rsp.
            let word = unsafe { (rsp as *const u64).read_unaligned() } as usize;
            if (begin..end).contains(&(run.rip as usize)) {
                (run.rip, rsp)
            } else if (begin..end).contains(&word) {
                (word as u64, rsp + 8)
            } else {
                (begin as u64, rsp)
            }
        };
        let mut ctx = context_of(run, rip, sp);
        let (code, write) = match fault.signo {
            4 => (seh_context::EXCEPTION_ILLEGAL_INSTRUCTION, 0),
            5 => (seh_context::EXCEPTION_BREAKPOINT, 0),
            8 if fault.code == 1 => (seh_context::EXCEPTION_INT_DIVIDE_BY_ZERO, 0),
            8 if fault.code == 2 => (seh_context::EXCEPTION_INT_OVERFLOW, 0),
            8 => (seh_context::EXCEPTION_FLT_DIVIDE_BY_ZERO, 0),
            // A data abort says in bit 6 of its syndrome whether it was a write.
            _ => (seh_context::EXCEPTION_ACCESS_VIOLATION, usize::from(fault.esr & 0x40 != 0)),
        };
        let mut rec = ExceptionRecord::new(code, 0, rip as usize);
        if code == seh_context::EXCEPTION_ACCESS_VIOLATION {
            rec.number_parameters = 2;
            rec.information[..2].copy_from_slice(&[write, fault.addr as usize]);
        }
        // SAFETY: a context on this thread's guest stack, valid until the thread resumes.
        unsafe { baremetal_loader::native::seh::raise_record(&raw mut ctx, &raw mut rec) }
    }

    /// Whether `address` is code of the title (the recompiled image, or an image the loader mapped).
    pub fn is_title_code(address: usize) -> bool {
        baremetal_rt::contains(address as u64)
            || baremetal_loader::native::guest::is_title_code(address)
    }

    /// The default signature of a host function with none recorded or declared: the Windows integer arguments.
    const DEFAULT_SIG: &str = abi::METHOD_SIG;

    /// The thunk by which lifted code calls the host function at `address`, made on first use and kept for
    /// the life of the process: the same stub for every caller. The signature is [`known_sig`]'s, else sixteen
    /// integers (with a warning: a float argument would be wrong).
    pub fn stub_for(address: usize) -> Option<usize> {
        stub_named(address, None)
    }

    /// [`stub_for`], the thunk named `name` (what `BAREMETAL_TRACE_IMPORTS` prints) when this call makes it.
    fn stub_named(address: usize, name: Option<String>) -> Option<usize> {
        // Nothing to hand it to (unit tests of the runtime call functions directly).
        if !baremetal_rt::is_loaded() {
            return Some(address);
        }
        static THUNKS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
        if let Some(&t) = lock(&THUNKS).get_or_insert_default().get(&address) {
            return Some(t);
        }
        let raw = lock(&RAW).get_or_insert_default().contains(&address);
        let sig = known_sig(address).unwrap_or_else(|| {
            if !raw {
                tracing::warn!(
                    address = format_args!("{address:#x}"),
                    function = abi::symbol_at(address).as_deref().unwrap_or("?"),
                    "host function with no signature: lifted code calls it with integer arguments only"
                );
            }
            DEFAULT_SIG
        });
        let name = name.unwrap_or_else(|| format!("host@{address:#x}"));
        let binding = if raw {
            // SAFETY: registered by `raw_export` as a function of the lifted `Cpu`.
            baremetal_rt::Binding::Raw(unsafe {
                std::mem::transmute::<usize, unsafe extern "C" fn(*mut baremetal_rt::Cpu)>(address)
            })
        } else {
            baremetal_rt::Binding::Typed(address as *const _, sig)
        };
        let thunk = match baremetal_rt::import_thunk(&name, binding) {
            Ok(t) => t as usize,
            Err(e) => {
                tracing::error!(
                    address = format_args!("{address:#x}"),
                    sig,
                    "cannot make an import thunk: {e:#}"
                );
                return None;
            }
        };
        lock(&THUNKS).get_or_insert_default().insert(address, thunk);
        Some(thunk)
    }

    /// The imports of a title image as `baremetal_rt::Host::load` takes them: each (DLL, name) resolved as
    /// the loader's `HleResolver` does (our registry, then the POSIX host), bound to the
    /// function's address and its signature string. With the names nobody serves, as `dll!name`. Imports
    /// by ordinal are reported unserved (the runtime binds by name).
    pub fn rt_imports<'a>(
        resolver: &crate::HleResolver,
        modules: impl IntoIterator<Item = &'a baremetal_pe::ImportModule>,
    ) -> (Vec<baremetal_rt::Import>, Vec<String>) {
        use baremetal_loader::{ImportResolver, Resolution};
        let (mut found, mut missing) = (Vec::<baremetal_rt::Import>::new(), vec![]);
        for module in modules {
            for entry in &module.entries {
                let baremetal_pe::ImportSymbol::Name { name, .. } = &entry.symbol else {
                    missing.push(format!("{}!{}", module.dll, entry.symbol));
                    continue;
                };
                if found.iter().any(|i| i.name == name) {
                    continue;
                }
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found { address, .. } => found.push(baremetal_rt::Import {
                        name: Box::leak(name.clone().into_boxed_str()),
                        binding: baremetal_rt::Binding::Typed(
                            address as *const _,
                            known_sig(address).unwrap_or(DEFAULT_SIG),
                        ),
                    }),
                    Resolution::Missing => missing.push(format!("{}!{name}", module.dll)),
                }
            }
        }
        (found, missing)
    }

    /// What an unbound import's thunk does, per `dll!symbol`: the policy and a call count.
    static UNSERVED: Mutex<Option<HashMap<String, (baremetal_loader::UnimplementedPolicy, u64)>>> =
        Mutex::new(None);

    /// The `Raw` handler behind every unserved import: it asks the runtime which import it is in.
    unsafe extern "C" fn unserved(cpu: *mut baremetal_rt::Cpu) {
        let name = baremetal_rt::current_import().unwrap_or_default();
        let (policy, calls) = {
            let mut sites = lock(&UNSERVED);
            let site = sites
                .get_or_insert_default()
                .entry(name.clone())
                .or_insert((baremetal_loader::UnimplementedPolicy::ReturnZero, 0));
            site.1 += 1;
            *site
        };
        match policy {
            baremetal_loader::UnimplementedPolicy::ReturnZero => {
                baremetal_core::trace_counters::UNIMPLEMENTED_ZEROS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if calls == 1 {
                    tracing::warn!(import = %name, "unimplemented import called, returning 0");
                }
                // SAFETY: the Cpu of the call, handed to us by the runtime.
                unsafe { (*cpu).r[baremetal_rt::reg::RAX] = 0 };
            }
            baremetal_loader::UnimplementedPolicy::Trap => {
                eprintln!("baremetal: unimplemented import {name} called");
                std::process::abort();
            }
        }
    }

    /// Fills every IAT slot of `image` (delay-load slots too), as the Windows loader does:
    /// what `resolver` serves gets the runtime's thunk for it (our functions, by their signatures; a title
    /// DLL's export is the lifted function's own address), and what it cannot, by name or by ordinal, a
    /// thunk that logs and acts on `policy` (`ReturnZero`: `rax = 0`; `Trap`: abort). Needs the runtime
    /// loaded and the image attached (`baremetal_rt::open`, `attach_image`).
    pub fn bind_imports(
        image: &baremetal_loader::native::NativeImage,
        resolver: &dyn baremetal_loader::ImportResolver,
        policy: baremetal_loader::UnimplementedPolicy,
    ) -> anyhow::Result<baremetal_loader::BindReport> {
        use baremetal_loader::{MissingImport, Provenance, Resolution};
        let info = image.info();
        let mut report = baremetal_loader::BindReport::default();
        let mut slots = Vec::with_capacity(info.import_count());
        for module in info.imports.iter().chain(&info.delay_imports) {
            for entry in &module.entries {
                let address = match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance: Provenance::Title,
                    } => {
                        report.title += 1;
                        address
                    }
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            _ => report.host += 1,
                        }
                        stub_named(address, Some(format!("{}!{}", module.dll, entry.symbol))).ok_or_else(|| {
                            anyhow::anyhow!("no thunk for {}!{}", module.dll, entry.symbol)
                        })?
                    }
                    Resolution::Missing => {
                        let name = format!("{}!{}", module.dll, entry.symbol);
                        lock(&UNSERVED)
                            .get_or_insert_default()
                            .insert(name.clone(), (policy, 0));
                        report.missing.push(MissingImport {
                            dll: module.dll.clone(),
                            symbol: entry.symbol.to_string(),
                        });
                        baremetal_rt::import_thunk(&name, baremetal_rt::Binding::Raw(unserved))? as usize
                    }
                };
                slots.push((entry.iat_slot_rva, address));
            }
        }
        image.write_slots(&slots)?;
        tracing::info!(
            hle = report.hle,
            host = report.host,
            missing = report.missing.len(),
            "native imports bound"
        );
        Ok(report)
    }

    /// Entry points for host functions the title calls through pointers it was handed (the methods of a
    /// COM object), one per target in the same order. Same thunks as everywhere else.
    pub fn host_callbacks(targets: &[(usize, bool)]) -> std::io::Result<Vec<usize>> {
        targets
            .iter()
            .map(|&(target, _)| {
                stub_for(target)
                    .ok_or_else(|| std::io::Error::other("no import thunk for a method"))
            })
            .collect()
    }

    /// The signature of the function at `address`: the one recorded for it (`fn_addr!`, and the methods their
    /// owners note), else its declaration, found by its symbol ([`abi::declared_at`]). Method-table slots taken with
    /// a plain cast have only the second.
    fn known_sig(address: usize) -> Option<&'static str> {
        static NOTED: std::sync::Once = std::sync::Once::new();
        NOTED.call_once(|| {
            crate::modules::note_methods();
            for (address, sig) in baremetal_gpu::object::method_sigs() {
                abi::record(address, sig);
            }
        });
        abi::sig_of(address).or_else(|| abi::declared_at(address))
    }

    /// Extra slots after the last real one of an exposed table: a title that calls a method we never listed
    /// would read past the table. These answer `E_NOTIMPL` and log.
    const SPARE_SLOTS: usize = 64;

    extern "system" fn spare_slot() -> i32 {
        tracing::warn!("title called a method past the end of one of our tables");
        0x8000_4001_u32 as i32 // E_NOTIMPL
    }

    /// Raw table to its copy, and the set of copies.
    static TABLES: Mutex<Option<(HashMap<usize, usize>, HashSet<usize>)>> = Mutex::new(None);

    /// The copy of the method table at `raw` that has thunks for slots, made on first use: `len` slots then
    /// [`SPARE_SLOTS`] spare ones. The copy is leaked.
    ///
    /// # Safety
    /// `raw` is a table of `len` function addresses.
    pub unsafe fn exposed_table(raw: *const *const (), len: usize) -> Option<*const *const ()> {
        if let Some(&c) = lock(&TABLES).get_or_insert_default().0.get(&(raw as usize)) {
            return Some(c as *const *const ());
        }
        let spare = stub_for(crate::fn_addr!(spare_slot))?;
        let mut copy = Vec::with_capacity(len + SPARE_SLOTS);
        for i in 0..len {
            // SAFETY: slot `i` of a table of `len`.
            let method = unsafe { raw.add(i).read() } as usize;
            copy.push(stub_for(method)?);
        }
        copy.resize(len + SPARE_SLOTS, spare);
        let copy = Box::leak(copy.into_boxed_slice())
            .as_ptr()
            .cast::<*const ()>();
        let mut tables = lock(&TABLES);
        let (by_raw, copies) = tables.get_or_insert_default();
        by_raw.insert(raw as usize, copy as usize);
        copies.insert(copy as usize);
        Some(copy)
    }

    /// Whether the method table at `table` is one of our copies.
    pub fn is_bridged(table: *const *const ()) -> bool {
        lock(&TABLES)
            .get_or_insert_default()
            .1
            .contains(&(table as usize))
    }

    /// The copy of the method table at `raw`, if it has one.
    pub fn bridged_copy_of(raw: *const *const ()) -> Option<*const *const ()> {
        lock(&TABLES)
            .get_or_insert_default()
            .0
            .get(&(raw as usize))
            .map(|&c| c as *const *const ())
    }

    /// Gives the object at `this` (first word: its method table of `len` slots) a table the title can call,
    /// in place. `this` stays the object's address, so our methods find their state as before. Idempotent;
    /// does nothing before an image is loaded.
    ///
    /// # Safety
    /// `this` is a live object of ours whose first word is such a table pointer, kept in an `AtomicPtr`
    /// (or inside an `UnsafeCell`): the store here goes through a shared pointer and may race other
    /// threads' reads.
    pub unsafe fn expose_object(this: *const (), len: usize, area: &'static str) {
        use std::sync::atomic::{AtomicPtr, Ordering};
        if !baremetal_rt::is_loaded() {
            return;
        }
        // SAFETY: the caller's word is an `AtomicPtr<*const ()>` by contract (all exposed objects:
        // `baremetal_gpu::object::Object`, `xgameruntime::Object`, GameInput's `Object`/`Device`/
        // `Reading`, `xg::Computer` and `audio::Acp`).
        let word = unsafe { &*this.cast::<AtomicPtr<*const ()>>() };
        let raw = word.load(Ordering::Acquire).cast_const();
        if is_bridged(raw) {
            return;
        }
        // SAFETY: forwarded.
        match unsafe { exposed_table(raw, len) } {
            Some(copy) => word.store(copy.cast_mut(), Ordering::Release),
            None => tracing::error!(area, "cannot make a method table callable"),
        }
    }

    /// The GPU crate's hooks into the above, for `baremetal_gpu::object::set_bridge`.
    pub fn gpu_bridge() -> baremetal_gpu::object::Bridge {
        baremetal_gpu::object::Bridge {
            is_bridged,
            copy_of: bridged_copy_of,
            expose: expose_object,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn continued_raise_exception_applies_register_edits() {
            use baremetal_loader::native::seh::{self, Handler};
            use seh_context::{
                EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, ExceptionPointers,
            };

            const CODE: u32 = 0x406d_1388;
            const SIMD: [u8; 16] = [0x26; 16];
            extern "C" fn edit(ptrs: *mut ExceptionPointers) -> i32 {
                // SAFETY: the test registers this as a vectored handler, which gets live pointers.
                let ptrs = unsafe { &mut *ptrs };
                if unsafe { (*ptrs.record).code } != CODE {
                    return EXCEPTION_CONTINUE_SEARCH;
                }
                // SAFETY: the context belongs to the active exception.
                let ctx = unsafe { &mut *ptrs.context };
                ctx.gpr[reg::RAX] = 42;
                ctx.gpr[reg::RSP] += 8;
                *ctx.xmm_mut(7) = SIMD;
                EXCEPTION_CONTINUE_EXECUTION
            }

            let return_slot = [0x1234u64, 0, 0];
            let stack = return_slot.as_ptr() as u64;
            let mut cpu = Cpu { r: [0; 16], x: [[0; 16]; 16], xh: [[0; 16]; 16], gs_base: 0, rip: 0 };
            cpu.r[reg::RCX] = u64::from(CODE);
            cpu.r[reg::RSP] = stack;
            let handler = seh::add_vectored_handler(true, Handler::Host(edit));
            // SAFETY: the synthetic call has a readable return slot and no arguments to copy.
            unsafe { raise_exception(&raw mut cpu) };
            assert!(seh::remove_vectored_handler(handler));
            assert_eq!(cpu.r[reg::RAX], 42);
            assert_eq!(cpu.x[7], SIMD);
            // The import bridge still adds 8 for the implicit return.
            assert_eq!(cpu.r[reg::RSP] + 8, stack + 16);
        }

        /// An unserved import's call returns 0 and is counted for the gate (#17).
        #[test]
        fn an_unserved_import_returning_zero_is_counted() {
            use std::sync::atomic::Ordering::Relaxed;
            let zeros = &baremetal_core::trace_counters::UNIMPLEMENTED_ZEROS;
            let before = zeros.load(Relaxed);
            let mut cpu = Cpu {
                r: [7; 16],
                x: [[0; 16]; 16],
                xh: [[0; 16]; 16],
                gs_base: 0,
                rip: 0,
            };
            // SAFETY: a live Cpu; with no runtime loaded the import has no name and returns 0.
            unsafe { unserved(&raw mut cpu) };
            assert_eq!(cpu.r[reg::RAX], 0);
            assert!(zeros.load(Relaxed) > before);
        }

        /// A method that takes a float by value, in a table built with a plain cast (no `fn_addr!`).
        extern "system" fn probe_volume(_this: *mut u8, volume: f32, set: u32) -> u32 {
            (volume * 2.0) as u32 + set
        }

        #[test]
        fn a_float_method_in_a_plain_table_is_called_by_its_declaration() {
            let address = probe_volume as *const () as usize;
            assert_eq!(abi::sig_of(address), None, "the test needs a function no table recorded");
            // With sixteen integers instead, `volume` would be 0.0 and `set` whatever the caller left in `rdx`.
            assert_eq!(known_sig(address), Some("ifi>w"));
        }

        /// The GPU crate keeps its float methods' signatures by hand (it cannot use `fn_addr!`): they must be what
        /// the declarations say. `clear_dsv`'s stencil is a `u8`, which the callee may assume zero-extended.
        #[test]
        fn the_gpu_methods_kept_by_hand_match_their_declarations() {
            let sigs = baremetal_gpu::object::method_sigs();
            assert!(!sigs.is_empty());
            for (address, sig) in sigs {
                let name = abi::symbol_at(address);
                match abi::declared_at(address) {
                    Some(declared) => assert_eq!(sig, declared, "{name:?}"),
                    // The linker folded the body into a function that is not one of ours (`object::ignore`).
                    None => assert!(
                        name.as_deref()
                            .and_then(abi::symbol_path)
                            .is_none_or(|path| !matches!(
                                path[0].as_str(),
                                "baremetal_hle" | "baremetal_gpu"
                            )),
                        "{name:?}"
                    ),
                }
            }
            // `object::ignore` is kept by address because its body folds; its string is checked by name.
            assert_eq!(abi::declared("gpu/object.rs", "ignore"), Some(">w"));
        }

        /// `state::draw` and `state::dispatch` (list slots 12 and 14) have one-argument stubs for other targets
        /// later in the same file, in another `mod state`; the macOS ones take their counts.
        #[test]
        fn the_list_draw_and_dispatch_slots_take_their_counts() {
            let slots = baremetal_gpu::object::list_slots();
            let at = |slot: usize| slots.iter().find(|s| s.0 == slot).map(|s| s.1).unwrap();
            assert_eq!(known_sig(at(12)), Some("iiiii>v"), "draw(this, vertices, instances, first, first_instance)");
            assert_eq!(known_sig(at(14)), Some("iiii>v"), "dispatch(this, x, y, z)");
        }

        #[test]
        fn symbols_give_the_path_of_a_function() {
            let path = |s: &str| abi::symbol_path(s).map(|p| p.join("::"));
            assert_eq!(
                path("_RNvNtNtCsk3P6ijkY8Wm_13baremetal_hle10host_posix7xaudio210set_volume").as_deref(),
                Some("baremetal_hle::host_posix::xaudio2::set_volume")
            );
            // A name that starts with `_`, and a crate-root function.
            assert_eq!(path("_RNvCs1a_13baremetal_hle3__j0").as_deref(), Some("baremetal_hle::_j0"));
            assert_eq!(
                path("_ZN13baremetal_gpu4list9clear_dsv17h0123456789abcdefE").as_deref(),
                Some("baremetal_gpu::list::clear_dsv")
            );
            // A method of an impl and a closure are not plain paths.
            assert_eq!(path("_RNvMNtCs1a_13baremetal_gpu4listNtB2_4List5close"), None);
            assert_eq!(path("_RNCNvCs1a_13baremetal_hle4main0"), None);
        }
    }
}

#[cfg(test)]
mod tests {
    /// Before loading a title, an object keeps the host table that Rust callers use directly.
    #[cfg(target_os = "macos")]
    #[test]
    fn objects_keep_their_table_without_a_loaded_title() {
        use std::sync::atomic::{AtomicPtr, Ordering};

        type Method = extern "system" fn(*const Object) -> u32;
        #[repr(C)]
        struct Object {
            table: AtomicPtr<[Method; 1]>,
        }
        extern "system" fn answer(_: *const Object) -> u32 {
            42
        }
        static TABLE: [Method; 1] = [answer];
        let object = Object { table: AtomicPtr::new(std::ptr::from_ref(&TABLE).cast_mut()) };
        // SAFETY: the live object starts with an AtomicPtr to the one-slot method table.
        unsafe { super::expose(&raw const object, 1, "test object") };
        let table = object.table.load(Ordering::Acquire);
        assert!(std::ptr::eq(table, &TABLE), "the host table must be kept before loading a title");
        // SAFETY: the pointer matches the live one-slot host table.
        assert_eq!(unsafe { (*table)[0] }(&object), 42);
    }
}
