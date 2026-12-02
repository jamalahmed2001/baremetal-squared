//! A minimal native arm64 host for statically recompiled title code (`victory-recomp`).
//!
//! The lifted C units plus the runtime (`rt_host.c`) are built into a dylib. This crate loads that dylib
//! into the current process, maps the PE image where the lifted code expects it (`IMG`), applies the base
//! relocations, writes an import thunk into every IAT slot, and runs exports natively on the calling
//! thread. There is no Rosetta, no `gs:` segment and no calling-convention bridge: a lifted call through an
//! IAT slot lands in the runtime's dispatcher, which marshals the Windows x64 arguments out of the lifted
//! `Cpu` struct and calls an ordinary `extern "C"` Rust function. See `docs/recompiler.md`, "Native arm64 host".
//!
//! One host per process: the runtime keeps its state in the dylib's globals, and import functions reach
//! the callback entry point through [`call_guest`]. A process can hold several lifted images (the exe and the
//! DLLs it ships): build the runtime alone with `-DRT_MULTI`, each image as a dylib with `rt_unit.c`, and attach
//! each with [`attach_unit`]; with one dylib holding the runtime and the lifted code, [`attach_image`] is the call.

use std::alloc::{Layout, alloc_zeroed};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use anyhow::{Context, Result, bail};
use victory_recomp::image::Image;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// Mirror of the runtime's `Cpu` (rt.h): the architectural state lifted functions share.
#[repr(C)]
#[derive(Clone)]
pub struct Cpu {
    pub r: [u64; 16],
    pub x: [[u8; 16]; 16],
    pub xh: [[u8; 16]; 16],
    /// What `gs:` addresses: the thread's TEB.
    pub gs_base: u64,
    /// The guest address of the last instruction that may fault, in functions with landing pads.
    pub rip: u64,
}

/// Index of a general register in `Cpu::r`.
pub mod reg {
    pub const RAX: usize = 0;
    pub const RCX: usize = 1;
    pub const RDX: usize = 2;
    pub const RSP: usize = 4;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
}

type RtFn = Option<unsafe extern "C" fn(*mut Cpu)>;

/// Mirror of `RtImport` (rt.h).
#[repr(C)]
struct RtImport {
    name: *const c_char,
    func: *const c_void,
    raw: RtFn,
    argc: u8,
    fmask: u16,
    smask: u16,
    ret: u8,
    bmask: u16,
    hmask: u16,
}

/// How an import is called.
#[derive(Clone, Copy)]
pub enum Binding {
    /// A native function with arguments by the native (AAPCS64) rules, described by a signature string:
    /// one letter per argument (`i` integer or pointer, `d` double, `f` float), then `>` and the result
    /// (`i` 64-bit, `w` 32-bit, `d`, `f`, `v` none). `"iid>d"` is `f64 (u64, u64, f64)`.
    Typed(*const c_void, &'static str),
    /// A function that takes the lifted `Cpu` and reads its own arguments.
    Raw(unsafe extern "C" fn(*mut Cpu)),
}

/// An import the host provides, by name (the DLL name is not checked in this prototype).
pub struct Import {
    pub name: &'static str,
    pub binding: Binding,
}

fn parse_sig(sig: &str) -> Result<(u8, u16, u16, u8, u16, u16)> {
    let (args, ret) = sig
        .split_once('>')
        .with_context(|| format!("signature {sig:?} has no `>`"))?;
    let (mut fmask, mut smask, mut bmask, mut hmask) = (0u16, 0u16, 0u16, 0u16);
    for (i, c) in args.chars().enumerate() {
        match c {
            'i' => {}
            'd' => fmask |= 1 << i,
            'f' => smask |= 1 << i,
            'b' => bmask |= 1 << i,
            'h' => hmask |= 1 << i,
            _ => bail!("bad argument letter {c:?} in {sig:?}"),
        }
    }
    let ret = match ret {
        "i" => 0,
        "w" => 1,
        "d" => 2,
        "f" => 3,
        "v" => 4,
        _ => bail!("bad result {ret:?} in {sig:?}"),
    };
    Ok((args.len() as u8, fmask, smask, ret, bmask, hmask))
}

/// Entry points of the runtime inside the dylib.
#[derive(Clone, Copy)]
struct Rt {
    call_guest: CallGuest,
    thread_init: ThreadInit,
    set_fallback: SetFallback,
    set_guest_import_hooks: SetGuestImportHooks,
    unresolved_count: UnresolvedCount,
    cpuid: Cpuid,
    bind: Bind,
    init: Init,
    cur_import: CurImport,
    fault_install: FaultInstall,
    watch_install: WatchInstall,
    store_hook_install: StoreHookInstall,
    store_hook_install_slot: Option<StoreHookInstallSlot>,
    store_hook_arm: StoreHookArm,
    store_hook_clear: StoreHookClear,
    store_hook_armed: StoreHookArmed,
    store_hook_overflowed: StoreHookOverflowed,
    resume: Resume,
    image_add: ImageAdd,
    image_of_pc: ImageOfPc,
    callback_context: CallbackContext,
}
type ImageAdd = unsafe extern "C" fn(*mut u8, u64, *const c_void);
type ImageOfPc = unsafe extern "C" fn(u64) -> u64;
type FaultInstall = unsafe extern "C" fn(unsafe extern "C" fn(*const Fault));
type WatchInstall = unsafe extern "C" fn(unsafe extern "C" fn(u64, u64) -> i32);
type StoreHookInstall = unsafe extern "C" fn(unsafe extern "C" fn(u64));
type StoreHookInstallSlot = unsafe extern "C" fn(unsafe extern "C" fn(u64, u64));
type StoreHookArm = unsafe extern "C" fn(*const u64, *const u64, u32, u64) -> i32;
type StoreHookClear = unsafe extern "C" fn();
type StoreHookArmed = unsafe extern "C" fn() -> i32;
type StoreHookOverflowed = unsafe extern "C" fn() -> i32;
type Resume = unsafe extern "C" fn(*const u64, *const [u8; 16], u64, u64) -> !;
type CallbackContext = unsafe extern "C" fn(u64, *mut Cpu, *mut u64, *mut u64) -> i32;
type Init = unsafe extern "C" fn(*mut u8, u64);
type CurImport = unsafe extern "C" fn() -> *const c_char;
type Bind = unsafe extern "C" fn(*const RtImport) -> u64;
type CallGuest = unsafe extern "C" fn(u64, *const u64, u32, u32, *mut u64) -> u64;
type ThreadInit = unsafe extern "C" fn(*mut u8, *mut u8, *mut u8);
type SetFallback = unsafe extern "C" fn(unsafe extern "C" fn(*mut Cpu, u64));
type SetGuestImportHooks =
    unsafe extern "C" fn(Option<unsafe extern "C" fn()>, Option<unsafe extern "C" fn()>);
type UnresolvedCount = unsafe extern "C" fn() -> u64;
type Cpuid = unsafe extern "C" fn(u32, u32, *mut u32, *mut u32, *mut u32, *mut u32);
type SetVcpu = unsafe extern "C" fn(u32);
type GetVcpu = unsafe extern "C" fn() -> u32;
type ClearVcpu = unsafe extern "C" fn();
type VcpuCensus = unsafe extern "C" fn(*mut u32, *mut u32);

static RT: OnceLock<Rt> = OnceLock::new();
static SET_VCPU: OnceLock<Option<SetVcpu>> = OnceLock::new();
static CLEAR_VCPU: OnceLock<Option<ClearVcpu>> = OnceLock::new();
static VCPU_CENSUS: OnceLock<Option<VcpuCensus>> = OnceLock::new();

/// Sets this thread's virtual APIC id for `rt_cpuid` under `VICTORY_CPU_TOPOLOGY=1|unique`.
pub fn set_vcpu(id: u32) {
    if let Some(Some(f)) = SET_VCPU.get() {
        // SAFETY: optional symbol from librt; same process TLS the lifted CPUID reads.
        unsafe { f(id) };
    }
}

/// Drops this thread's virtual APIC id from the runtime census (thread exit).
pub fn clear_vcpu() {
    if let Some(Some(f)) = CLEAR_VCPU.get() {
        // SAFETY: optional symbol from librt.
        unsafe { f() };
    }
}

/// `VICTORY_CPU_TOPOLOGY=1|on|unique` needs `rt_set_vcpu` in the lift's librt.
fn refuse_stale_librt_topology(topo: Option<&str>, has_set_vcpu: bool) -> Result<()> {
    if matches!(topo, Some("1" | "on" | "unique")) && !has_set_vcpu {
        bail!(
            "VICTORY_CPU_TOPOLOGY={} but librt lacks rt_set_vcpu; refusing to start (rebuild the lift runtime)",
            topo.unwrap_or("1")
        );
    }
    Ok(())
}

/// Fail-closed probe for `VICTORY_CPU_TOPOLOGY=unique`: set then get must round-trip the probe id.
pub(crate) fn unique_runtime_gate_ok(
    has_set: bool,
    has_get: bool,
    got_after_set: u32,
    probe: u32,
) -> Result<(), &'static str> {
    if !has_set || !has_get {
        return Err("librt lacks rt_set_vcpu/rt_get_vcpu");
    }
    if got_after_set != probe {
        return Err("librt unique gate missing (rt_get_vcpu ignores unique; CPUID APIC stays 0)");
    }
    Ok(())
}

/// Calls a lifted guest function (a callback pointer the title gave us) with Windows x64 arguments; bit `i`
/// of `fmask` says argument `i` is a double given as its bit pattern. Returns `rax` and the low qword of `xmm0`.
/// Usable from import functions: the call runs below the lifted frame that called the import.
pub fn call_guest(target: u64, args: &[u64], fmask: u32) -> (u64, u64) {
    let rt = RT.get().expect("no host loaded");
    let mut x0 = 0u64;
    // SAFETY: `target` is a guest function address; the runtime resolves it or reports it unresolved.
    let rax = unsafe { (rt.call_guest)(target, args.as_ptr(), args.len() as u32, fmask, &mut x0) };
    (rax, x0)
}

static IMAGE: AtomicUsize = AtomicUsize::new(0);
/// Every attached image, `(base, end)`; the first is the main one.
static RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

fn note_image(base: usize, len: usize) {
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    if ranges.is_empty() {
        IMAGE.store(base, Ordering::Release);
    }
    ranges.push((base, base + len));
}

/// Whether an image is loaded: until then there is no guest to hand a function or an object to.
pub fn is_loaded() -> bool {
    IMAGE.load(Ordering::Acquire) != 0
}

/// Where the first image (the main one) is (0 before one is attached).
pub fn image_base() -> usize {
    IMAGE.load(Ordering::Acquire)
}

/// Whether `addr` is inside an attached guest image: a callback pointer there is lifted code and must be
/// called through [`call_guest`]; any other address is a function of ours.
pub fn contains(addr: u64) -> bool {
    let addr = addr as usize;
    RANGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(b, e)| (b..e).contains(&addr))
}

/// The base of the attached image whose lifted code holds the host instruction `pc`.
pub fn image_of_pc(pc: u64) -> Option<usize> {
    let rt = RT.get()?;
    // SAFETY: plain lookup.
    match unsafe { (rt.image_of_pc)(pc) } {
        0 => None,
        base => Some(base as usize),
    }
}

/// The runtime's thunk for a host function: the address lifted code calls (through an IAT slot, or from a
/// pointer the title got from `GetProcAddress` or a method table). Needs a loaded host.
pub fn import_thunk(name: &str, binding: Binding) -> Result<u64> {
    let rt = RT.get().context("no host loaded")?;
    let cname = CString::new(name)?;
    let (func, raw, sig) = match binding {
        Binding::Typed(f, s) => (f, None, parse_sig(s)?),
        Binding::Raw(f) => (std::ptr::null(), Some(f), (0, 0, 0, 4, 0, 0)),
    };
    let desc = RtImport {
        name: cname.as_ptr(),
        func,
        raw,
        argc: sig.0,
        fmask: sig.1,
        smask: sig.2,
        ret: sig.3,
        bmask: sig.4,
        hmask: sig.5,
    };
    // SAFETY: desc is valid for the call; the runtime copies it and the name.
    Ok(unsafe { (rt.bind)(&desc) })
}

/// Gives the calling thread its TEB and guest stack (`stack_lo..stack_hi`): what `gs:` reads in lifted code.
/// A thread that never calls it gets a private TEB on its first guest call. Needs a loaded host.
///
/// # Safety
/// `teb` is a TEB block (self pointer at 0x30) and `stack_lo..stack_hi` a stack, both outliving the thread's
/// guest calls.
pub unsafe fn thread_init(teb: *mut u8, stack_lo: *mut u8, stack_hi: *mut u8) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.thread_init)(teb, stack_lo, stack_hi) };
}

/// A mapped image with its runtime.
pub struct Host {
    rt: Rt,
    img: *mut u8,
    size: usize,
    exports: HashMap<String, u32>,
    /// The thread environment block the calling thread's `gs:` accesses read.
    pub teb: *mut u8,
}

/// Loads `dylib` (lifted units and runtime, built by the caller) into the process and finds the runtime's
/// entry points. Once per process; the image is attached separately ([`attach_image`]).
pub fn open(dylib: &Path) -> Result<()> {
    let path = CString::new(dylib.to_str().context("dylib path")?)?;
    // SAFETY: plain dlopen of a library we just built.
    // RTLD_NOW | RTLD_GLOBAL: lifted images built as dylibs of their own bind the runtime's symbols from here.
    let lib = unsafe { dlopen(path.as_ptr(), 2 | 8) };
    if lib.is_null() {
        // SAFETY: dlerror returns a NUL-terminated string after a failed dlopen.
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        bail!("dlopen {}: {}", dylib.display(), e.to_string_lossy());
    }
    // SAFETY (for every use): each symbol is declared with exactly this signature in rt.h, and a function
    // pointer is the size of the `*mut c_void` dlsym returns.
    let sym = |n: &str| -> Result<*mut c_void> {
        let c = CString::new(n)?;
        // SAFETY: lib is a live handle.
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            bail!("{n} not found in {}", dylib.display());
        }
        Ok(p)
    };
    // SAFETY: see above.
    let rt = unsafe {
        Rt {
            call_guest: std::mem::transmute::<*mut c_void, CallGuest>(sym("rt_call_guest")?),
            thread_init: std::mem::transmute::<*mut c_void, ThreadInit>(sym("rt_thread_init")?),
            set_fallback: std::mem::transmute::<*mut c_void, SetFallback>(sym("rt_set_fallback")?),
            set_guest_import_hooks: std::mem::transmute::<*mut c_void, SetGuestImportHooks>(sym(
                "rt_set_guest_import_hooks",
            )?),
            unresolved_count: std::mem::transmute::<*mut c_void, UnresolvedCount>(sym(
                "rt_unresolved_count",
            )?),
            cpuid: std::mem::transmute::<*mut c_void, Cpuid>(sym("rt_cpuid")?),
            bind: std::mem::transmute::<*mut c_void, Bind>(sym("rt_import_bind")?),
            init: std::mem::transmute::<*mut c_void, Init>(sym("rt_init")?),
            cur_import: std::mem::transmute::<*mut c_void, CurImport>(sym("rt_current_import")?),
            fault_install: std::mem::transmute::<*mut c_void, FaultInstall>(sym("rt_fault_install")?),
            watch_install: std::mem::transmute::<*mut c_void, WatchInstall>(sym("rt_watch_install")?),
            store_hook_install: std::mem::transmute::<*mut c_void, StoreHookInstall>(sym(
                "rt_store_hook_install",
            )?),
            store_hook_install_slot: {
                let c = CString::new("rt_store_hook_install_slot")?;
                let p = dlsym(lib, c.as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, StoreHookInstallSlot>(p))
                }
            },
            store_hook_arm: std::mem::transmute::<*mut c_void, StoreHookArm>(sym("rt_store_hook_arm")?),
            store_hook_clear: std::mem::transmute::<*mut c_void, StoreHookClear>(sym(
                "rt_store_hook_clear",
            )?),
            store_hook_armed: std::mem::transmute::<*mut c_void, StoreHookArmed>(sym(
                "rt_store_hook_armed",
            )?),
            store_hook_overflowed: std::mem::transmute::<*mut c_void, StoreHookOverflowed>(sym(
                "rt_store_hook_overflowed",
            )?),
            resume: std::mem::transmute::<*mut c_void, Resume>(sym("rt_resume")?),
            image_add: std::mem::transmute::<*mut c_void, ImageAdd>(sym("rt_image_add")?),
            image_of_pc: std::mem::transmute::<*mut c_void, ImageOfPc>(sym("rt_image_of_pc")?),
            callback_context: std::mem::transmute::<*mut c_void, CallbackContext>(sym("rt_callback_context")?),
        }
    };
    let set_vcpu = {
        let c = CString::new("rt_set_vcpu")?;
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute::<*mut c_void, SetVcpu>(p) })
        }
    };
    let get_vcpu = {
        let c = CString::new("rt_get_vcpu")?;
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute::<*mut c_void, GetVcpu>(p) })
        }
    };
    let clear_vcpu = {
        let c = CString::new("rt_clear_vcpu")?;
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute::<*mut c_void, ClearVcpu>(p) })
        }
    };
    let vcpu_census = {
        let c = CString::new("rt_vcpu_census")?;
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute::<*mut c_void, VcpuCensus>(p) })
        }
    };
    let topo = std::env::var("VICTORY_CPU_TOPOLOGY").ok();
    // Fail closed: a stale lift without rt_set_vcpu must not limp to a mid-run trap.
    refuse_stale_librt_topology(topo.as_deref(), set_vcpu.is_some())?;
    if matches!(topo.as_deref(), Some("unique")) {
        const PROBE: u32 = 0x5a;
        let got = match (set_vcpu, get_vcpu) {
            (Some(set), Some(get)) => {
                // SAFETY: librt TLS probe on the loading thread before guest code runs.
                unsafe {
                    set(PROBE);
                    let g = get();
                    if let Some(clear) = clear_vcpu {
                        clear();
                    } else {
                        set(0);
                    }
                    g
                }
            }
            _ => u32::MAX,
        };
        if let Err(msg) = unique_runtime_gate_ok(set_vcpu.is_some(), get_vcpu.is_some(), got, PROBE)
        {
            bail!("VICTORY_CPU_TOPOLOGY=unique: {msg}; refusing to start");
        }
        if let Some(census) = vcpu_census {
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let mut live = 0u32;
                let mut distinct = 0u32;
                // SAFETY: optional librt census over the runtime's own id table.
                unsafe { census(&mut live, &mut distinct) };
                eprintln!(
                    "VICTORY_CPU_TOPOLOGY=unique self-check: live_guest_vcpus={live} distinct_cpuid_ids={distinct}"
                );
            });
        } else {
            eprintln!(
                "VICTORY_CPU_TOPOLOGY=unique: librt lacks rt_vcpu_census; self-check line skipped"
            );
        }
    }
    let _ = SET_VCPU.set(set_vcpu);
    let _ = CLEAR_VCPU.set(clear_vcpu);
    let _ = VCPU_CENSUS.set(vcpu_census);
    if RT.set(rt).is_err() {
        bail!("a host is already loaded in this process");
    }
    Ok(())
}

/// Tells the runtime where the image is (`base`, `len` bytes, relocations applied: what
/// `NativeImage::map` leaves) and builds its dispatch table. After it, guest calls and import thunks work.
///
/// # Safety
/// `base..base+len` is the mapped image the lifted code was made from, and stays mapped.
pub unsafe fn attach_image(base: *mut u8, len: usize) -> Result<()> {
    let rt = RT.get().context("no host loaded")?;
    // SAFETY: forwarded.
    unsafe { (rt.init)(base, len as u64) };
    note_image(base as usize, len);
    Ok(())
}

/// Attaches one more lifted image, built as a dylib of its own (`rt_unit.c`, the runtime built with `-DRT_MULTI`):
/// loads `unit`, registers its dispatch table for the image mapped at `base`, and from then on a call or a jump to
/// any of its functions, from any image, finds it. Once per image, in any order; the first is the main image.
///
/// # Safety
/// `base..base+len` is the mapped image the unit was lifted from (relocations applied), and stays mapped.
pub unsafe fn attach_unit(unit: &Path, base: *mut u8, len: usize) -> Result<()> {
    let rt = RT.get().context("no host loaded")?;
    let path = CString::new(unit.to_str().context("unit path")?)?;
    // SAFETY: plain dlopen of a library we just built; local, so its function names stay its own.
    let lib = unsafe { dlopen(path.as_ptr(), 2 | 4) };
    if lib.is_null() {
        // SAFETY: dlerror returns a NUL-terminated string after a failed dlopen.
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        bail!("dlopen {}: {}", unit.display(), e.to_string_lossy());
    }
    // SAFETY: lib is a live handle.
    let record = unsafe { dlsym(lib, c"rt_unit".as_ptr()) };
    if record.is_null() {
        bail!("rt_unit not found in {} (built without rt_unit.c?)", unit.display());
    }
    // SAFETY: `rt_unit` is the RtUnit record of rt_unit.c.
    unsafe { (rt.image_add)(base, len as u64, record) };
    note_image(base as usize, len);
    Ok(())
}

/// A fault in lifted code, as the runtime's signal handler saw it (`RtFault`).
#[repr(C)]
pub struct Fault {
    pub signo: u32,
    pub code: u32,
    /// `ESR_EL1`: the syndrome (class in bits 26..32, write-not-read in bit 6 of a data abort).
    pub esr: u32,
    /// The host instruction that faulted, and the address it touched.
    pub pc: u64,
    pub addr: u64,
    /// The Cpu lifted code was running on: its state as of the last spill.
    pub run: *mut Cpu,
}

/// Has the runtime catch faults in lifted code (SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP) and run `hook` on the
/// faulting thread, below the fault. The hook must not return: it ends in [`resume`] or aborts. Needs a loaded host.
pub fn install_fault_hook(hook: unsafe extern "C" fn(*const Fault)) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.fault_install)(hook) };
}

/// Registers the write-watch reopen hook: return non-zero when the fault was a watched page that is now writable
/// again and the store should retry. Called from the signal handler before the SEH fault path. Needs a loaded host.
pub fn install_watch_hook(hook: unsafe extern "C" fn(u64, u64) -> i32) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.watch_install)(hook) };
}

/// Installs the store-hook dirty callback (`page` base). Needs a loaded host.
pub fn install_store_hook(dirty: unsafe extern "C" fn(u64)) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.store_hook_install)(dirty) };
}

/// Installs the per-store slot note (`addr`, byte count) for descriptor store-site marks (#43).
/// No-op when the loaded `librt` lacks `rt_store_hook_install_slot`.
pub fn install_store_hook_slot(slot: unsafe extern "C" fn(u64, u64)) {
    let Some(rt) = RT.get() else {
        return;
    };
    if let Some(install) = rt.store_hook_install_slot {
        // SAFETY: forwarded; optional symbol from a rebuilt librt.
        unsafe { install(slot) };
    }
}

/// Whether the loaded runtime exposes per-store slot notes.
pub fn store_hook_slot_ready() -> bool {
    RT.get().is_some_and(|rt| rt.store_hook_install_slot.is_some())
}

/// Pauses the host pure-guest frame-time clock around each `import_call`. Needs a loaded host.
pub fn install_guest_import_hooks(
    enter: unsafe extern "C" fn(),
    leave: unsafe extern "C" fn(),
) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.set_guest_import_hooks)(Some(enter), Some(leave)) };
}

/// Name of the import this thread is inside (`rt_current_import`), or null.
pub unsafe extern "C" fn current_import_ptr() -> *const c_char {
    let Some(rt) = RT.get() else {
        return std::ptr::null();
    };
    // SAFETY: runtime returns a permanent strdup or null.
    unsafe { (rt.cur_import)() }
}


/// Publishes watched `[start, end)` ranges to the lift store hook (no `mprotect`). `page` is the OS page size.
/// Returns false when the runtime refused the arm (empty after filter, bad page, or capacity).
pub fn store_hook_arm(ranges: &[(usize, usize)], page: usize) -> bool {
    let Some(rt) = RT.get() else {
        return false;
    };
    if page == 0 || ranges.len() > 64 {
        return false;
    }
    let starts: Vec<u64> = ranges.iter().map(|&(s, _)| s as u64).collect();
    let ends: Vec<u64> = ranges.iter().map(|&(_, e)| e as u64).collect();
    // SAFETY: pointers live for the call; runtime copies them.
    unsafe {
        (rt.store_hook_arm)(starts.as_ptr(), ends.as_ptr(), ranges.len() as u32, page as u64) != 0
    }
}

pub fn store_hook_clear() {
    if let Some(rt) = RT.get() {
        // SAFETY: forwarded.
        unsafe { (rt.store_hook_clear)() };
    }
}

pub fn store_hook_armed() -> bool {
    RT.get()
        .is_some_and(|rt| unsafe { (rt.store_hook_armed)() != 0 })
}

pub fn store_hook_overflowed() -> bool {
    RT.get()
        .is_some_and(|rt| unsafe { (rt.store_hook_overflowed)() != 0 })
}

/// Whether this process loaded a runtime that exposes the store-hook API.
pub fn store_hook_ready() -> bool {
    RT.get().is_some()
}

/// Continues lifted code at `rip`: the innermost handler frame above `gpr[4]` (rsp) gets the registers (`gpr` in
/// Windows CONTEXT order, `xmm0..15`) and runs on from there, dropping the host frames of everything below it.
/// `rip` is a landing pad (or, in a function that has some, the address of an instruction that can fault) of the
/// frame's function; or the start of a function, which the frame's function then calls with `ret` as the return
/// address (what an unwind to a target that is a function does). Does not return.
///
/// # Safety
/// `rip` is one of those, in a lifted function with a live frame above `gpr[4]` on this thread.
pub unsafe fn resume(gpr: &[u64; 16], xmm: &[[u8; 16]; 16], rip: u64, ret: u64) -> ! {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.resume)(gpr.as_ptr(), xmm.as_ptr(), rip, ret) }
}

/// The guest frame a callback was made from: where an unwind that reaches the bottom of the callback (a zero return
/// address at `slot`, which is the stack pointer before it is popped) continues. `None` if the callback was not
/// made from guest code (the bottom of the thread).
pub struct CallbackFrame {
    pub gpr: [u64; 16],
    pub xmm: [[u8; 16]; 16],
    /// The return address of the host call (in the guest frame that made it) and the stack pointer after it.
    pub rip: u64,
    pub rsp: u64,
}

pub fn callback_frame(slot: u64) -> Option<CallbackFrame> {
    let rt = RT.get()?;
    // SAFETY: Cpu is plain data.
    let mut cpu: Cpu = unsafe { std::mem::zeroed() };
    let (mut rip, mut rsp) = (0u64, 0u64);
    // SAFETY: valid out pointers.
    (unsafe { (rt.callback_context)(slot, &mut cpu, &mut rip, &mut rsp) } != 0).then(|| CallbackFrame {
        gpr: cpu.r,
        xmm: cpu.x,
        rip,
        rsp,
    })
}

/// Name of the import the calling thread's lifted code is inside (the runtime's `rt_current_import`), for a
/// `Binding::Raw` function shared by several imports. `None` outside an import.
pub fn current_import() -> Option<String> {
    let rt = RT.get()?;
    // SAFETY: returns a NUL-terminated name owned by the runtime, or null.
    let p = unsafe { (rt.cur_import)() };
    // SAFETY: as above.
    (!p.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

impl Host {
    /// Loads `dylib` (lifted units and runtime, built by the caller), maps `pe` into it and binds `imports`.
    /// Fails if the image imports something not in `imports`.
    pub fn load(dylib: &Path, pe: &[u8], imports: &[Import]) -> Result<Host> {
        open(dylib)?;
        let rt = *RT.get().expect("just opened");
        // Map the image: sections at their RVAs, then base relocations.
        let image = Image::parse(pe)?;
        let size = (image.info.size_of_image as usize).next_multiple_of(0x4000);
        // SAFETY: non-zero size, 16 KiB alignment (the arm64 page size).
        let img = unsafe { alloc_zeroed(Layout::from_size_align(size, 0x4000)?) };
        if img.is_null() {
            bail!("cannot allocate {size} bytes for the image");
        }
        for s in &image.info.sections {
            let raw = pe
                .get(s.file_offset as usize..(s.file_offset + s.file_size) as usize)
                .context("section outside the file")?;
            // SAFETY: the section lies inside size_of_image.
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), img.add(s.rva as usize), raw.len())
            };
        }
        let delta = (img as u64).wrapping_sub(image.info.image_base);
        for rva in image.dir64_relocs() {
            // SAFETY: a relocation slot inside the image.
            unsafe {
                let p = img.add(rva as usize).cast::<u64>();
                p.write_unaligned(p.read_unaligned().wrapping_add(delta));
            }
        }
        // SAFETY: img/size describe the mapping just made.
        unsafe { attach_image(img, size)? };

        // Imports: one runtime thunk per host function, written into the IAT slots.
        let by_name: HashMap<&str, &Import> = imports.iter().map(|i| (i.name, i)).collect();
        let mut thunks: HashMap<&str, u64> = HashMap::new();
        let mut missing = vec![];
        for m in &image.info.imports {
            for e in &m.entries {
                let name = match &e.symbol {
                    victory_pe::ImportSymbol::Name { name, .. } => name.as_str(),
                    victory_pe::ImportSymbol::Ordinal(_) => {
                        missing.push(format!("{}!{}", m.dll, e.symbol));
                        continue;
                    }
                };
                let Some(imp) = by_name.get(name) else {
                    missing.push(format!("{}!{name}", m.dll));
                    continue;
                };
                let thunk = match thunks.get(name) {
                    Some(t) => *t,
                    None => {
                        let t = import_thunk(name, imp.binding)?;
                        thunks.insert(name, t);
                        t
                    }
                };
                // SAFETY: the IAT slot lies inside the image.
                unsafe {
                    img.add(e.iat_slot_rva as usize)
                        .cast::<u64>()
                        .write_unaligned(thunk)
                };
            }
        }
        if !missing.is_empty() {
            bail!("unbound imports: {}", missing.join(", "));
        }
        let exports = image
            .info
            .exports
            .iter()
            .filter_map(|e| Some((e.name.clone()?, e.rva?)))
            .collect();
        let mut host = Host {
            rt,
            img,
            size,
            exports,
            teb: std::ptr::null_mut(),
        };
        host.init_thread();
        Ok(host)
    }

    /// Gives the calling thread a TEB (self pointer at 0x30, stack bounds at 0x08/0x10) and a 1 MiB guest stack.
    /// The memory is leaked: a prototype has no thread teardown.
    pub fn init_thread(&mut self) {
        const STACK: usize = 1 << 20;
        // SAFETY: fresh zeroed allocations of non-zero size.
        let (teb, lo) = unsafe {
            (
                alloc_zeroed(Layout::from_size_align(0x2000, 0x1000).unwrap()),
                alloc_zeroed(Layout::from_size_align(STACK, 0x1000).unwrap()),
            )
        };
        // SAFETY: both allocations are large enough for these fields.
        unsafe {
            let hi = lo.add(STACK);
            teb.add(0x30).cast::<u64>().write(teb as u64);
            teb.add(0x08).cast::<u64>().write(hi as u64);
            teb.add(0x10).cast::<u64>().write(lo as u64);
            (self.rt.thread_init)(teb, lo, hi);
        }
        self.teb = teb;
    }

    /// Guest address of an export.
    pub fn export(&self, name: &str) -> Result<u64> {
        let rva = *self
            .exports
            .get(name)
            .with_context(|| format!("no export {name}"))?;
        Ok(self.img as u64 + rva as u64)
    }

    /// Calls an export with integer arguments; returns `rax`.
    pub fn call(&self, name: &str, args: &[u64]) -> Result<u64> {
        Ok(call_guest(self.export(name)?, args, 0).0)
    }

    /// Calls an export with floating-point arguments (bit `i` of `fmask`); returns `rax` and `xmm0`'s low qword.
    pub fn call_ex(&self, name: &str, args: &[u64], fmask: u32) -> Result<(u64, u64)> {
        Ok(call_guest(self.export(name)?, args, fmask))
    }

    /// Installs the handler for dispatch targets the lifter has no function for. It must behave like the
    /// callee: set `rax` and pop the return address (`rsp += 8`).
    pub fn set_fallback(&self, f: unsafe extern "C" fn(*mut Cpu, u64)) {
        // SAFETY: f has the RtFallback signature.
        unsafe { (self.rt.set_fallback)(f) };
    }

    pub fn unresolved_count(&self) -> u64 {
        // SAFETY: plain getter.
        unsafe { (self.rt.unresolved_count)() }
    }

    /// The runtime's CPUID answer.
    pub fn cpuid(&self, leaf: u32, sub: u32) -> [u32; 4] {
        let mut r = [0u32; 4];
        let [a, b, c, d] = &mut r;
        // SAFETY: four valid out pointers.
        unsafe { (self.rt.cpuid)(leaf, sub, a, b, c, d) };
        r
    }

    pub fn image(&self) -> (*mut u8, usize) {
        (self.img, self.size)
    }
}

#[cfg(test)]
mod topology_guard_tests {
    use super::refuse_stale_librt_topology;

    #[test]
    fn refuses_when_topology_on_without_symbol() {
        assert!(refuse_stale_librt_topology(Some("1"), false).is_err());
        assert!(refuse_stale_librt_topology(Some("on"), false).is_err());
        assert!(refuse_stale_librt_topology(Some("unique"), false).is_err());
    }

    #[test]
    fn allows_when_symbol_present_or_topology_off() {
        assert!(refuse_stale_librt_topology(Some("1"), true).is_ok());
        assert!(refuse_stale_librt_topology(Some("unique"), true).is_ok());
        assert!(refuse_stale_librt_topology(Some("0"), false).is_ok());
        assert!(refuse_stale_librt_topology(None, false).is_ok());
        assert!(refuse_stale_librt_topology(Some("check"), false).is_ok());
    }
}

#[cfg(test)]
mod tests {
    use super::unique_runtime_gate_ok;

    #[test]
    fn unique_runtime_gate_fail_closed_without_symbols_or_unique_accept() {
        assert!(unique_runtime_gate_ok(false, true, 0x5a, 0x5a).is_err());
        assert!(unique_runtime_gate_ok(true, false, 0x5a, 0x5a).is_err());
        // Frozen librt: set stores id but get returns 0 when env is unique (no unique gate).
        assert!(unique_runtime_gate_ok(true, true, 0, 0x5a).is_err());
        assert!(unique_runtime_gate_ok(true, true, 0x5a, 0x5a).is_ok());
    }
}
