//! `BAREMETAL_TEXDROP_PROBE=1`: NO_ACCESS static CPU-written pages after upload; first fault restores.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use baremetal_platform::mem::{page_size, protect, Protect};
use baremetal_platform::tex_trap;

use super::{TextureInfo, DEPTH_STENCIL, RENDER_TARGET, UNORDERED_ACCESS};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TexClass {
    StaticBc,
    StaticOther,
}

impl TexClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::StaticBc => "static_bc",
            Self::StaticOther => "static_other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ThreadClass {
    Title,
    Scan,
    Prepare,
    Probe,
    Host,
}

impl ThreadClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Scan => "scan",
            Self::Prepare => "prepare",
            Self::Probe => "probe",
            Self::Host => "host",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FaultKind {
    Read,
    Write,
}

impl FaultKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
        }
    }
}

struct Entry {
    start: usize,
    len: usize,
    class: TexClass,
}

struct State {
    by_key: HashMap<usize, Entry>,
    pages: HashMap<usize, usize>,
    armed_mib: u64,
    armed_n: u64,
    faults: HashMap<(TexClass, ThreadClass, FaultKind), u64>,
    last_report: Instant,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(State {
            by_key: HashMap::new(),
            pages: HashMap::new(),
            armed_mib: 0,
            armed_n: 0,
            faults: HashMap::new(),
            last_report: Instant::now(),
        })
    })
}

static INSTALLED: AtomicBool = AtomicBool::new(false);
static ARMED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TEXDROP_PROBE)
}

fn is_bc(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

pub(crate) fn classify_static(info: &TextureInfo) -> Option<TexClass> {
    if info.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0 {
        return None;
    }
    Some(if is_bc(info.format) {
        TexClass::StaticBc
    } else {
        TexClass::StaticOther
    })
}

/// Pages wholly inside `[payload_at, payload_at+payload)`; edge bytes skipped.
pub(crate) fn owned_pages(payload_at: usize, payload: usize) -> (usize, usize, usize) {
    let p = page_size();
    if payload == 0 || p == 0 {
        return (0, 0, 0);
    }
    let end = payload_at.saturating_add(payload);
    let first = payload_at.wrapping_add(p - 1) & !(p - 1);
    let last_end = end & !(p - 1);
    if first >= last_end {
        return (0, 0, end - payload_at);
    }
    let owned = last_end - first;
    let edge = (end - payload_at).saturating_sub(owned);
    (first, owned, edge)
}

fn thread_class_from_name(name: &str) -> ThreadClass {
    if name == "baremetal texture scan" {
        ThreadClass::Scan
    } else if name.starts_with("baremetal texture read")
        || name.starts_with("baremetal texture helper")
    {
        ThreadClass::Prepare
    } else if name == "baremetal probes" {
        ThreadClass::Probe
    } else if name.is_empty() || name.starts_with("baremetal") {
        ThreadClass::Host
    } else {
        ThreadClass::Title
    }
}

fn thread_name_from_mach(mach_thread: u32) -> String {
    if mach_thread == 0 {
        return std::thread::current().name().unwrap_or("").to_string();
    }
    unsafe extern "C" {
        fn pthread_from_mach_thread_np(thread: u32) -> *mut std::ffi::c_void;
        fn pthread_getname_np(thread: *mut std::ffi::c_void, buf: *mut std::ffi::c_char, len: usize)
            -> i32;
    }
    // SAFETY: mach port from the exception message; name buffer is ours.
    let pt = unsafe { pthread_from_mach_thread_np(mach_thread) };
    if pt.is_null() {
        return String::new();
    }
    let mut buf = [0i8; 64];
    let _ = unsafe { pthread_getname_np(pt, buf.as_mut_ptr(), buf.len()) };
    let bytes = buf.iter().map(|&c| c as u8).take_while(|&b| b != 0).collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn ensure_trap() {
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    // Unit tests restore via note_host_read / disarm; skip task_set_exception_ports.
    if cfg!(test) {
        return;
    }
    tex_trap::install(on_mach_fault);
}

fn on_mach_fault(addr: usize, is_write: bool, mach_thread: u32) -> bool {
    let name = thread_name_from_mach(mach_thread);
    disarm_addr(
        addr,
        if is_write {
            FaultKind::Write
        } else {
            FaultKind::Read
        },
        thread_class_from_name(&name),
    )
}

fn page_base(addr: usize) -> usize {
    let p = page_size();
    addr & !(p - 1)
}

fn disarm_addr(addr: usize, kind: FaultKind, thread: ThreadClass) -> bool {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    let Some(&key) = st.pages.get(&page_base(addr)) else {
        return false;
    };
    finish_disarm(&mut st, key, Some((kind, thread)))
}

fn finish_disarm(
    st: &mut State,
    key: usize,
    fault: Option<(FaultKind, ThreadClass)>,
) -> bool {
    let Some(entry) = st.by_key.remove(&key) else {
        return false;
    };
    for off in (0..entry.len).step_by(page_size()) {
        st.pages.remove(&page_base(entry.start + off));
    }
    // SAFETY: pages we armed; restore RW before dropping the map entry.
    let _ = unsafe { protect(entry.start as *mut u8, entry.len, Protect::READ_WRITE) };
    if let Some((kind, thread)) = fault {
        *st.faults.entry((entry.class, thread, kind)).or_default() += 1;
        eprintln!(
            "texdrop_probe: fault kind={} thread={} class={} key={:#x} at={:#x} len={:#x}",
            kind.as_str(),
            thread.as_str(),
            entry.class.as_str(),
            key,
            entry.start,
            entry.len
        );
    }
    ARMED_BYTES.fetch_sub(entry.len as u64, Ordering::Relaxed);
    maybe_report(st);
    true
}

fn maybe_report(st: &mut State) {
    if st.last_report.elapsed().as_secs() < 30 {
        return;
    }
    st.last_report = Instant::now();
    let armed = ARMED_BYTES.load(Ordering::Relaxed) >> 20;
    let mut parts: Vec<String> = st
        .faults
        .iter()
        .map(|(&(c, t, k), &n)| format!("{}:{}:{}={}", c.as_str(), t.as_str(), k.as_str(), n))
        .collect();
    parts.sort();
    eprintln!(
        "texdrop_probe: totals armed_now={}MiB armed_ever_mib={} n={} faults=[{}]",
        armed,
        st.armed_mib,
        st.armed_n,
        parts.join(" ")
    );
}

/// Soft-read path: host scan/prepare use `mach_vm_read_overwrite` (no EXC), so restore here.
pub(crate) fn note_host_read(key: usize) {
    if ARMED_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    let thread = thread_class_from_name(std::thread::current().name().unwrap_or(""));
    let _ = finish_disarm(&mut st, key, Some((FaultKind::Read, thread)));
}

pub(crate) fn disarm_key(key: usize) {
    if ARMED_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    let _ = finish_disarm(&mut st, key, None);
}

/// After a successful non-blank upload of a static CPU-written texture.
pub(crate) fn after_upload(
    key: usize,
    info: &TextureInfo,
    gpu_written: bool,
    barrier_owned: bool,
    blank: bool,
    partial: bool,
) {
    if !enabled() || blank || partial || gpu_written || barrier_owned {
        return;
    }
    arm(key, info);
}

fn arm(key: usize, info: &TextureInfo) {
    let Some(class) = classify_static(info) else {
        return;
    };
    let payload_at = info.memory as usize;
    let payload = info.size;
    let (start, len, _edge) = owned_pages(payload_at, payload);
    if len == 0 {
        return;
    }
    ensure_trap();
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if st.by_key.contains_key(&key) {
        return;
    }
    // SAFETY: wholly-owned interior guest pages of this texture mapping.
    if unsafe { protect(start as *mut u8, len, Protect::NO_ACCESS) }.is_err() {
        return;
    }
    let entry = Entry { start, len, class };
    for off in (0..len).step_by(page_size()) {
        st.pages.insert(page_base(start + off), key);
    }
    st.by_key.insert(key, entry);
    st.armed_n += 1;
    st.armed_mib += (len as u64) >> 20;
    ARMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    maybe_report(&mut st);
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};

    fn info(format: u32, flags: u32, size: usize, memory: *const u8) -> TextureInfo {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 4,
            height: 4,
            depth: 1,
            mips: 1,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        };
        let layout = Layout::new(&desc).unwrap();
        TextureInfo {
            memory,
            size,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            format,
            flags,
            dimension: Dimension::Tex2d,
            layout,
        }
    }

    #[test]
    fn owned_pages_skip_edges() {
        let p = page_size();
        let at = p + 16;
        let (s, l, edge) = owned_pages(at, p * 3);
        assert_eq!(s, p * 2);
        assert_eq!(l, p * 2);
        assert!(edge > 0);
        let (s2, l2, _) = owned_pages(p, p);
        assert_eq!((s2, l2), (p, p));
        let (s3, l3, e3) = owned_pages(p + 1, p - 2);
        assert_eq!((s3, l3), (0, 0));
        assert_eq!(e3, p - 2);
    }

    #[test]
    fn classify_rejects_rt_uav_accepts_bc() {
        let null = std::ptr::null();
        assert_eq!(classify_static(&info(71, 0, 4096, null)), Some(TexClass::StaticBc));
        assert_eq!(
            classify_static(&info(28, 0, 4096, null)),
            Some(TexClass::StaticOther)
        );
        assert!(classify_static(&info(71, RENDER_TARGET, 4096, null)).is_none());
        assert!(classify_static(&info(71, UNORDERED_ACCESS, 4096, null)).is_none());
        assert!(classify_static(&info(71, DEPTH_STENCIL, 4096, null)).is_none());
    }

    #[test]
    fn disarm_unknown_key_is_noop_when_nothing_armed() {
        disarm_key(0xdead);
        note_host_read(0xbeef);
        assert_eq!(ARMED_BYTES.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn arm_soft_read_restores_and_counts() {
        use baremetal_metal::mem::Region;

        let _guard = test_lock();
        let page = page_size();
        let memory = Region::new(page * 3, None).unwrap();
        // SAFETY: test owns the mapping.
        unsafe { memory.ptr.write_bytes(0x5a, page * 3) };
        let key = 0x101;
        let tex = info(71, 0, page * 3, memory.ptr);
        arm(key, &tex);
        {
            let st = state().lock().unwrap();
            assert!(st.by_key.contains_key(&key));
        }
        note_host_read(key);
        {
            let st = state().lock().unwrap();
            assert!(!st.by_key.contains_key(&key));
            assert!(st.faults.values().copied().sum::<u64>() >= 1);
        }
        // SAFETY: restored RW.
        unsafe {
            assert_eq!(*memory.ptr.add(page), 0x5a);
        }
    }

    #[test]
    fn flag_off_skips_after_upload() {
        // Default env: TEXDROP_PROBE off → after_upload must not arm.
        let page = page_size();
        let mut buf = vec![0u8; page * 2];
        let tex = info(71, 0, buf.len(), buf.as_ptr());
        let before = ARMED_BYTES.load(Ordering::Relaxed);
        after_upload(0x202, &tex, false, false, false, false);
        if !enabled() {
            assert_eq!(ARMED_BYTES.load(Ordering::Relaxed), before);
        }
        let _ = &mut buf;
    }

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
    }
}
