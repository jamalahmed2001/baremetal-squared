//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use baremetal_core::trace_counters::{Totals, totals_clock};
use baremetal_formats::bcpack::{self, Tables};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// A request whose run panicked (a bug of ours; logged). No other failure uses it.
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => put(out, FACTORY_OBJECT.expose()),
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        let instance = Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }));
        // SAFETY: just allocated.
        unsafe { (*instance).base.expose() }
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// The Win32 error a POSIX one stands for, as an `HRESULT`: the inverse of the UCRT's
/// `_dosmaperr` table (Win32 error to `errno`), with `ERROR_READ_FAULT` for `EIO` and the rest.
fn from_win32(error: &std::io::Error) -> HRESULT {
    use std::io::ErrorKind;
    // `errno` values below 35 are the same on every Unix.
    let code: u32 = match (error.raw_os_error(), error.kind()) {
        (Some(9), _) => 6,                     // EBADF: ERROR_INVALID_HANDLE
        (Some(23 | 24), _) => 4,               // ENFILE, EMFILE: ERROR_TOO_MANY_OPEN_FILES
        (Some(28), _) => 112,                  // ENOSPC: ERROR_DISK_FULL
        (_, ErrorKind::NotFound) => 2,         // ENOENT: ERROR_FILE_NOT_FOUND
        (_, ErrorKind::PermissionDenied) => 5, // EACCES, EPERM: ERROR_ACCESS_DENIED
        (_, ErrorKind::OutOfMemory) => 8,      // ENOMEM: ERROR_NOT_ENOUGH_MEMORY
        (_, ErrorKind::InvalidInput) => 87,    // EINVAL: ERROR_INVALID_PARAMETER
        _ => 30,                               // EIO and the rest: ERROR_READ_FAULT
    };
    (0x8007_0000 | code) as i32
}

/// The `HRESULT` of a failed read: `END_OF_FILE` past the end, else the host's error.
fn read_hresult(error: &std::io::Error) -> HRESULT {
    if error.kind() == std::io::ErrorKind::UnexpectedEof {
        END_OF_FILE
    } else {
        from_win32(error)
    }
}

/// A host error for the log: its text (with the OS error number) and kind.
fn host_error(error: &std::io::Error) -> String {
    format!("{error} ({:?})", error.kind())
}

/// Reads at `offset` without moving a file position (`ReadFile` with an
/// offset on Windows, `pread` elsewhere).
fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    {
        std::os::unix::fs::FileExt::read_at(file, buf, offset)
    }
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    if path.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    let file = match open_for_reading(path, &name) {
        Ok(file) => file,
        Err(error) => {
            tracing::warn!(path = name, %error, "dstorage: opening a file failed");
            return from_win32(&error);
        }
    };
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    #[cfg(target_os = "macos")]
    // SAFETY: `path` is the title's NUL-terminated wide string, read above.
    let cache = crate::host_posix::files::translate(unsafe {
        std::slice::from_raw_parts(path, (0..).take_while(|&i| *path.add(i) != 0).count())
    })
    .and_then(|host| super::read_cache::open(&host));
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File {
            file,
            path: name,
            #[cfg(target_os = "macos")]
            cache,
        },
    );
    put(out, file)
}

/// Goes through the POSIX host's drive table, so virtual drives work too.
#[cfg(target_os = "macos")]
fn open_for_reading(path: *const u16, _name: &str) -> std::io::Result<std::fs::File> {
    // SAFETY: the title passes a NUL-terminated path.
    let wide = unsafe {
        std::slice::from_raw_parts(path, (0..).take_while(|&i| *path.add(i) != 0).count())
    };
    let host = crate::host_posix::files::translate(wide)
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
    std::fs::File::open(host)
}

#[cfg(not(target_os = "macos"))]
fn open_for_reading(_path: *const u16, name: &str) -> std::io::Result<std::fs::File> {
    std::fs::File::open(name)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
    /// As the title named it (diagnostics).
    path: String,
    #[cfg(target_os = "macos")]
    cache: Option<super::read_cache::BlockCache>,
}

impl File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        #[cfg(target_os = "macos")]
        if let Some(cache) = &self.cache {
            return cache.read_at(&self.file, buf, offset);
        }
        read_at(&self.file, buf, offset)
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this in a tight loop and never reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    let pending = status_result(this, index) == E_PENDING;
    if pending {
        std::hint::spin_loop();
        // Debugging: log at most once every 5 s of wall time (never per-5000 tight spin polls,
        // which starved the dstorage scheduler mutex and flooded logs once lifted calls got fast).
        static POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = POLLS.fetch_add(1, Ordering::Relaxed) + 1;
        if (n & 0xFFFF) == 0 {
            static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            static LAST_LOG_MS: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let now_ms = ORIGIN
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_millis() as u64;
            let last = LAST_LOG_MS.load(Ordering::Relaxed);
            if now_ms.saturating_sub(last) >= 5_000
                && LAST_LOG_MS
                    .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                log_pending(this, index, n);
            }
        }
    }
    !pending
}

/// Logs the state of every lane (the scheduler's queue) for a status entry still pending.
#[inline(never)]
fn log_pending(this: Array, index: u32, polls: u64) {
    let Some(s) = scheduler() else { return };
    let lanes = s.lock();
    let state: Vec<String> = lanes
        .lanes
        .iter()
        .filter(|(_, l)| l.entries() > 0)
        .map(|(id, l)| {
            format!(
                "lane {id}: unsubmitted {} held {} reads {} statuses {} running {} failures {} capacity {}",
                l.unsubmitted.len(),
                l.held.len(),
                l.reads.len(),
                l.statuses.len(),
                l.running.len(),
                l.failures.len(),
                l.capacity
            )
        })
        .collect();
    let running = running_reads(&lanes);
    tracing::warn!(array = ?this, index, polls, staged = lanes.staged, ?state, ?running, "dstorage: a status entry is still pending");
}

/// The reads running longest (at most 8), oldest first: for how long, on which worker, and what
/// they read. One that has run for seconds is stuck in its worker (a read that does not return).
fn running_reads(lanes: &Lanes) -> Vec<String> {
    let mut running: Vec<_> = lanes
        .lanes
        .iter()
        .flat_map(|(id, l)| l.running.iter().map(move |(seq, r)| (id, seq, r)))
        .collect();
    running.sort_by_key(|(_, _, r)| r.started);
    running
        .iter()
        .take(8)
        .map(|(id, seq, r)| {
            format!(
                "lane {id} seq {seq}: {:.1} s on {} {} at {:#x} options {:#x} source {} destination {}",
                r.started.elapsed().as_secs_f64(),
                r.thread.name().unwrap_or("?"),
                source_name(&r.request),
                r.request.offset,
                r.request.options,
                r.request.source_size,
                r.request.destination_size
            )
        })
        .collect()
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

/// Maximum same-class status batches that may finish ahead of an older waiting
/// status batch before that batch is promoted to prevent starvation.
const MAX_BATCH_BYPASS: u64 = 8;

/// Byte weight of a single request for scheduling and batch sizing.
fn request_size(request: &Request) -> u64 {
    u64::from(request.destination_size.max(request.source_size)).max(1)
}

/// Opt-in short-batch / status-free aging (`BAREMETAL_DSTORAGE_BATCH_AGING=1`).
/// Default off: preserves the byte-fair same-class round robin.
fn batch_aging() -> bool {
    #[cfg(test)]
    if let Some(v) = BATCH_AGING_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("BAREMETAL_DSTORAGE_BATCH_AGING").as_deref() == Ok("1");
        if on {
            tracing::info!(
                "dstorage: short status batches age with status-free lanes (BAREMETAL_DSTORAGE_BATCH_AGING=1)"
            );
        }
        on
    })
}

#[cfg(test)]
std::thread_local! {
    static BATCH_AGING_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_batch_aging_for_test(on: Option<bool>) {
    BATCH_AGING_OVERRIDE.with(|c| c.set(on));
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Completed same-class status batches (aging epoch for `MAX_BATCH_BYPASS`).
    batch_completions: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    /// Requests into physical pages.
    pages: u64,
    since: Option<std::time::Instant>,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Left out when the queue submitted itself, until the title's Submit:
    /// reads into physical pages and the status entries behind them, keeping
    /// the sequence numbers assigned in enqueue order (#550).
    held: Vec<(u64, Command)>,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: BTreeMap<u64, Request>,
    statuses: BTreeMap<u64, Status>,
    running: BTreeMap<u64, Running>,
    failures: BTreeMap<u64, HRESULT>,
    /// Earliest submitted status ahead of `reads.first_key_value()`, unstarted
    /// bytes before it, and class completion epoch when it became the head batch.
    head_batch_status: Option<u64>,
    head_batch_remaining: u64,
    head_batch_epoch: u64,
    closed: bool,
}

/// A read a worker runs, for the pending warning: since when, on which thread.
struct Running {
    started: std::time::Instant,
    thread: std::thread::Thread,
    request: Request,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    starved: false,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    batch_completions: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    pages: 0,
                    since: None,
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let workers = worker_count();
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
        if baremetal_core::switches::DSTORAGE_LOG.on() {
            let _ = std::thread::Builder::new().name("dstorage log".into()).spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    let g = scheduler.lock();
                    let lanes: Vec<String> = g
                        .lanes
                        .iter()
                        .filter(|(_, l)| l.entries() > 0)
                        .map(|(id, l)| {
                            format!(
                                "lane {id}: unsubmitted {} held {} reads {} statuses {} running {} cap {}",
                                l.unsubmitted.len(), l.held.len(), l.reads.len(), l.statuses.len(), l.running.len(), l.capacity
                            )
                        })
                        .collect();
                    tracing::warn!(staged = g.staged, staging = g.staging, ?lanes, "dstorage state");
                }
            });
        }
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// `BAREMETAL_DSTORAGE_WORKERS=<n>`, else macOS P-cores, else `available_parallelism`.
fn worker_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let env = std::env::var("BAREMETAL_DSTORAGE_WORKERS").ok();
        let n = resolve_worker_count(
            env.as_deref(),
            #[cfg(target_os = "macos")]
            performance_core_count(),
            #[cfg(not(target_os = "macos"))]
            None,
            std::thread::available_parallelism().map_or(4, |c| c.get()),
        );
        if env.as_deref().is_some_and(|v| parse_worker_override(v).is_some()) {
            tracing::info!(workers = n, "dstorage: BAREMETAL_DSTORAGE_WORKERS");
        }
        n
    })
}

fn parse_worker_override(raw: &str) -> Option<usize> {
    raw.parse().ok().filter(|&n| n > 0)
}

fn resolve_worker_count(env: Option<&str>, perf_cores: Option<usize>, available: usize) -> usize {
    if let Some(n) = env.and_then(parse_worker_override) {
        return n;
    }
    perf_cores.unwrap_or(available).max(1)
}

/// `hw.perflevel0.physicalcpu` (P-cores); decompress stays off the E-cores.
#[cfg(target_os = "macos")]
fn performance_core_count() -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> i32;
    }
    let mut n: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: documented sysctl name and an int-sized output.
    let ok = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&raw mut n).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    (ok && n > 0).then_some(n as usize)
}

struct WorkerScratch {
    file_input: Vec<u8>,
    intermediate: Vec<u8>,
    page_dest: Vec<u8>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            file_input: Vec::new(),
            intermediate: Vec::new(),
            page_dest: Vec::new(),
        }
    }
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut scratch = WorkerScratch::new();
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            lanes = scheduler
                .work
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes); // pread + decompress outside the scheduler lock
        let started = std::time::Instant::now();
        // A panic killed the worker and left its read running for good, so the status entries
        // behind it never completed (#446). The request is plain data, and what a failed one
        // leaves in its destination is undefined anyway.
        // A later request overwrites every byte it uses, even if a previous read panicked.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute(&job.request, &mut scratch)
        }))
        .unwrap_or_else(|panic| Err(panicked(&job.request, panic.as_ref())));
        lanes = scheduler.lock();
        lanes.finish(&job, result);
        lanes.count(&job, started);
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        if job.request.options & PAGE_DESTINATION != 0 {
            self.pages += 1;
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            tracing::info!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers =
                    format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                page_destinations = std::mem::take(&mut self.pages),
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time. With
    /// `BAREMETAL_DSTORAGE_BATCH_AGING=1`, same-class lanes with a pending
    /// status drain batch-by-batch (shortest remaining first, aging cap) and
    /// status-free lanes get a turn under the same cap; otherwise byte-fair
    /// round robin (`l.clock`) as before.
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, class) = busy().map(|(_, l)| (self.clock[l.class], l.class)).min()?;
        let id = if batch_aging() {
            let completions = self.batch_completions[class];
            busy()
                .filter(|(_, l)| l.class == class)
                .filter_map(|(&id, l)| {
                    let first_seq = *l.reads.keys().next()?;
                    let key = match l.head_batch_status {
                        Some(status_seq) => {
                            let waited = completions.saturating_sub(l.head_batch_epoch);
                            if waited >= MAX_BATCH_BYPASS {
                                (0u8, status_seq, l.head_batch_remaining, first_seq, id)
                            } else {
                                (1u8, l.head_batch_remaining, status_seq, first_seq, id)
                            }
                        }
                        None if completions.saturating_sub(l.head_batch_epoch) >= MAX_BATCH_BYPASS => {
                            (0u8, first_seq, 0, first_seq, id)
                        }
                        None => (2u8, l.clock, first_seq, first_seq, id),
                    };
                    Some((key, id))
                })
                .min_by_key(|&(k, _)| k)?
                .1
        } else {
            busy()
                .filter(|(_, l)| l.class == class)
                .filter_map(|(&id, l)| Some((l.clock, *l.reads.keys().next()?, id)))
                .min()
                .map(|(_, _, id)| id)?
        };
        let lane = self.lanes.get_mut(&id)?;
        let (&seq, &request) = lane.reads.first_key_value()?;
        let staging = staging_bytes(&request);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.starved = true;
            self.refused += 1;
            return None;
        }
        lane.reads.pop_first();
        let started = std::time::Instant::now();
        let thread = std::thread::current();
        lane.running.insert(
            seq,
            Running {
                started,
                thread,
                request,
            },
        );
        self.staged += staging;
        let size = request_size(&request);
        if batch_aging() {
            let completions = self.batch_completions[class];
            let mut completed_batch = false;
            if let Some(status_seq) = lane.head_batch_status
                && seq < status_seq
            {
                lane.head_batch_remaining = lane.head_batch_remaining.saturating_sub(size);
                if lane
                    .reads
                    .first_key_value()
                    .is_none_or(|(&next_seq, _)| next_seq > status_seq)
                {
                    completed_batch = true;
                    lane.recompute_head_batch(completions + 1);
                }
            }
            if completed_batch {
                self.batch_completions[class] += 1;
            }
            if lane.head_batch_status.is_none() {
                lane.head_batch_epoch = self.batch_completions[class];
            }
        }
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
        })
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers (the title's
    /// Submit).
    fn submit(&mut self, id: u64) {
        self.submit_as(id, true);
    }

    /// As [`Lanes::submit`]; `explicit` false when a half-full queue submits
    /// itself, which leaves reads into physical pages for the title's
    /// Submit: their page lists point into the title's page table, which
    /// The title fills for the batch in its own submit path, right
    /// before Submit (`sub_1400e88f0`), so until then they name no page or a
    /// page that now holds something else. A status entry behind a held
    /// read waits with it.
    fn submit_as(&mut self, id: u64, explicit: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let before = lane.reads.len();
        let unsubmitted = std::mem::take(&mut lane.unsubmitted);
        let mut sequenced = if explicit {
            std::mem::take(&mut lane.held)
        } else {
            Vec::new()
        };
        for command in unsubmitted {
            let seq = self.next_seq;
            self.next_seq += 1;
            sequenced.push((seq, command));
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        for (seq, command) in sequenced {
            let hold = !explicit
                && match &command {
                    Command::Read(r) => r.options & PAGE_DESTINATION != 0,
                    Command::Status(_) => lane
                        .held
                        .iter()
                        .any(|&(s, ref c)| s < seq && matches!(c, Command::Read(_))),
                };
            if hold {
                lane.held.push((seq, command));
                continue;
            }
            match command {
                Command::Read(request) => {
                    lane.reads.insert(seq, request);
                }
                Command::Status(status) => {
                    lane.statuses.insert(seq, status);
                }
            }
        }
        lane.flush();
        if batch_aging() {
            if before == 0 {
                lane.head_batch_epoch = self.batch_completions[class];
            }
            lane.recompute_head_batch(self.batch_completions[class]);
        }
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            held: Vec::new(),
            reads: BTreeMap::new(),
            statuses: BTreeMap::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            head_batch_status: None,
            head_batch_remaining: 0,
            head_batch_epoch: 0,
            closed: false,
        }
    }

    /// Recomputes the earliest status that still has unstarted reads ahead of
    /// it and the bytes of those reads. Keeps the aging epoch when the same
    /// status stays at the head.
    fn recompute_head_batch(&mut self, epoch: u64) {
        let Some((&first_read, _)) = self.reads.first_key_value() else {
            self.head_batch_status = None;
            self.head_batch_remaining = 0;
            return;
        };
        let Some((&status_seq, _)) = self.statuses.range((first_read + 1)..).next() else {
            self.head_batch_status = None;
            self.head_batch_remaining = 0;
            return;
        };
        if self.head_batch_status != Some(status_seq) {
            self.head_batch_status = Some(status_seq);
            self.head_batch_epoch = epoch;
        }
        self.head_batch_remaining = self
            .reads
            .range(..status_seq)
            .map(|(_, r)| request_size(r))
            .sum();
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len()
            + self.held.len()
            + self.reads.len()
            + self.statuses.len()
            + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some((&seq, _)) = self.statuses.first_key_value() {
            let held_read = self
                .held
                .iter()
                .find_map(|&(s, ref c)| matches!(c, Command::Read(_)).then_some(s));
            let waiting = self.reads.keys().next().copied();
            if held_read
                .into_iter()
                .chain(waiting)
                .chain(self.running.keys().next().copied())
                .any(|s| s < seq)
            {
                return;
            }
            let Some((_, status)) = self.statuses.pop_first() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    lane.unsubmitted.clear();
    lane.held.clear();
    lane.reads.clear();
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.
const SUPPORTED: u64 = ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE;

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Request),
    Status(Status),
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    queue(this, Command::Read(request));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(this, Command::Status(Status { array, index }));
}

/// Adds a command to the queue; blocks while the queue is full, and
/// submits on its own once half of it is enqueued, as the console does.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with reads held for a Submit the title cannot make while it
        // waits here: they go now, page lists as they are.
        if !lane.held.is_empty() {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "dstorage: a full queue's reads into physical pages start before the title's Submit"
                );
            }
            lanes.submit(id);
            scheduler.work.notify_all();
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    if lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        let capacity = lane.capacity;
        lanes.submit_as(id, false);
        scheduler.work.notify_all();
        let held = lanes.lanes.get(&id).map_or(0, |l| l.held.len());
        let n = AUTO_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                capacity,
                held,
                "dstorage: a queue half full submitted itself; reads into physical pages wait for the title's Submit"
            );
        }
    }
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes
        .lanes
        .get(&id)
        .map_or(0, |l| l.unsubmitted.len() + l.held.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request.
/// Logs a failed request and returns `hr`.
fn failed(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        file = source_name(request),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// A request whose run panicked fails with `E_FAIL`, so its status entry completes and the worker
/// goes on. The panic hook has already printed where.
fn panicked(request: &Request, panic: &(dyn std::any::Any + Send)) -> HRESULT {
    let why = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("?");
    failed(request, E_FAIL, &format!("panicked: {why}"))
}

/// Tests make a request panic with this tag (the title leaves tags 0).
#[cfg(test)]
const PANIC_TAG: u64 = u64::MAX;

/// `BAREMETAL_TRACE_FRAME_TIME`: what requests read and decompressed over the run, logged once
/// at exit (#2). Plain requests are copies; packed ones are zlib, BCPack or both. `read_cpu_ms`
/// reads sources (a plain copy is all read), `decode_cpu_ms` decompresses into destinations; both
/// are summed over the pool's workers, which run at once, so they are not wall time.
pub static TOTALS: Totals<5> = Totals::new(
    "dstorage totals",
    [
        "plain_bytes",
        "packed_bytes",
        "decoded_bytes",
        "read_cpu_ms",
        "decode_cpu_ms",
    ],
);
const PLAIN_BYTES: usize = 0;
const PACKED_BYTES: usize = 1;
const DECODED_BYTES: usize = 2;
const READ_MS: usize = 3;
const DECODE_MS: usize = 4;

fn execute(request: &Request, scratch: &mut WorkerScratch) -> Result<(), HRESULT> {
    #[cfg(test)]
    if request.tag == PANIC_TAG {
        panic!("dstorage: a test request panics");
    }
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| failed(request, hr, why);
    if options & !SUPPORTED != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    if baremetal_core::switches::TRACE_DSTORAGE_FILES.on() {
        static SEEN: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());
        let name = source_name(request).to_owned();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.entry(name.clone()).or_default();
        e.0 += 1;
        e.1 += u64::from(request.source_size);
        if e.0 == 1 || e.0.is_power_of_two() {
            tracing::info!(file = name, requests = e.0, bytes = e.1, "dstorage: reads of a file so far");
        }
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        let mut read = None;
        let reading = totals_clock();
        return into_destination(request, size, Some(&mut scratch.page_dest), |out| {
            read_into(request, out).map(|()| size).map_err(|error| {
                let hr = read_hresult(&error);
                read = Some(error);
                hr
            })
        })
        .inspect(|()| {
            TOTALS.add_since(READ_MS, reading);
            TOTALS.add(PLAIN_BYTES, size as u64);
        })
        .map_err(|hr| match &read {
            Some(error) => fail(hr, &format!("copying: {}", host_error(error))),
            None => fail(hr, "copying"),
        });
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    let WorkerScratch {
        file_input,
        intermediate,
        page_dest,
    } = scratch;
    let reading = totals_clock();
    let source = read_source(request, Some(file_input)).map_err(|error| {
        let why = format!("reading the source: {}", host_error(&error));
        fail(read_hresult(&error), &why)
    })?;
    TOTALS.add_since(READ_MS, reading);
    let decoding = totals_clock();
    // Console order: zlib first, then BCPack.
    if bc != 0 && options & ZLIB != 0 {
        let need = request.intermediate_size as usize;
        let n = inflate_into(intermediate, &source, need).map_err(|hr| fail(hr, "zlib"))?;
        drop(source);
        let packed = &intermediate[..n];
        into_destination(request, size, Some(page_dest), |out| {
            let tables = tables.expect("bc != 0");
            bcpack::decode(bc, packed, out, tables)
                .inspect(|()| dump_bcpack(bc, packed, out))
                .map(|()| out.len())
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))
        })?;
    } else {
        into_destination(request, size, Some(page_dest), |out| match tables {
            Some(tables) => bcpack::decode(bc, &source, out, tables)
                .inspect(|()| dump_bcpack(bc, &source, out))
                .map(|()| out.len())
                .map_err(|e| fail(INVALID_DATA, &e.to_string())),
            None => inflate(&source, out).map_err(|hr| fail(hr, "zlib")),
        })?;
    }
    TOTALS.add_since(DECODE_MS, decoding);
    TOTALS.add(PACKED_BYTES, u64::from(request.source_size));
    TOTALS.add(DECODED_BYTES, size as u64);
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

fn inflate_into(intermediate: &mut Vec<u8>, source: &[u8], need: usize) -> Result<usize, HRESULT> {
    if need <= MAX_REUSED_SCRATCH {
        ensure_scratch(intermediate, need);
        inflate(source, &mut intermediate[..need])
    } else {
        let mut packed = vec![0; need];
        let n = inflate(source, &mut packed)?;
        packed.truncate(n);
        *intermediate = packed;
        Ok(n)
    }
}

fn ensure_scratch(buf: &mut Vec<u8>, need: usize) {
    if need > buf.len() {
        let new_len = need.next_power_of_two().min(MAX_REUSED_SCRATCH).max(need);
        buf.resize(new_len, 0);
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    miniz_oxide::inflate::decompress_slice_iter_to_slice(out, std::iter::once(source), true, false)
        .map_err(|status| {
            tracing::debug!(?status, "dstorage: zlib stream");
            INVALID_DATA
        })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
/// `BAREMETAL_DUMP_BCPACK=<dir>` (diagnostics, off by default): the first 400 BCPack chunks of
/// BC1, BC3, BC4 and BC5 as `<n>.bc<k>` (packed, after zlib) and `<n>.out` (this decoder's
/// output), the layout `bcpack::reference_chunks` reads. Game data: keep `<dir>` outside the
/// repository.
fn dump_bcpack(bc: u8, packed: &[u8], out: &[u8]) {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(dir) = DIR.get_or_init(|| baremetal_core::switches::DUMP_BCPACK.var_os().map(Into::into)) else {
        return;
    };
    if !matches!(bc, 1 | 3 | 4 | 5) {
        return;
    }
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 400 {
        let _ = std::fs::write(dir.join(format!("{n}.bc{bc}")), packed);
        let _ = std::fs::write(dir.join(format!("{n}.out")), out);
    }
}

fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables baremetal ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR
        .get()
        .ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// Max retained per worker scratch buffer (compressed input, zlib→BCPack, page dest).
const MAX_REUSED_SCRATCH: usize = 4 << 20;
/// Alias kept for tests that name the file-input reuse cap.
const MAX_REUSED_FILE_INPUT: usize = MAX_REUSED_SCRATCH;

/// Reads a compressed request's source. File reads ≤ `MAX_REUSED_SCRATCH` reuse the worker buffer.
fn read_source<'a>(
    request: &Request,
    file_input: Option<&'a mut Vec<u8>>,
) -> std::io::Result<Cow<'a, [u8]>> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Cow::Borrowed(bytes));
    }
    if let Some(buffer) = file_input.filter(|_| size <= MAX_REUSED_SCRATCH) {
        ensure_scratch(buffer, size);
        let bytes = &mut buffer[..size];
        read_into(request, bytes)?;
        return Ok(Cow::Borrowed(bytes));
    }
    let mut bytes = vec![0; size];
    read_into(request, &mut bytes)?;
    Ok(Cow::Owned(bytes))
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> std::io::Result<()> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe {
            std::slice::from_raw_parts(request.source.cast(), out.len())
        });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let started = std::time::Instant::now();
    let result = fill_at(out, request.offset, |buf, at| file.read_at(buf, at));
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Fills `out` with `read(buf, offset)` from `offset` on, as `read_exact` does: short reads go
/// on, `Interrupted` (EINTR: this process takes many signals) is tried again, and the end of
/// the file is `UnexpectedEof`.
fn fill_at(
    out: &mut [u8],
    offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
) -> std::io::Result<()> {
    let mut done = 0;
    while done < out.len() {
        let Some(at) = offset.checked_add(done as u64) else {
            return Err(std::io::ErrorKind::InvalidInput.into());
        };
        match read(&mut out[done..], at) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    page_dest: Option<&mut Vec<u8>>,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        let written = fill(out);
        #[cfg(target_os = "macos")]
        baremetal_gpu::native::note_texture_write(
            request.destination as usize, written.as_ref().copied().unwrap_or(len),
        );
        return written.map(drop);
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    // The title's page list, copied: the title may still be filling it
    // (below), so each attempt is judged by the list it wrote through, not
    // by a later read of it.
    let list = || {
        // SAFETY: the title passes a page number per 64 KiB of destination,
        // which holds at least `len` bytes from `offset`.
        unsafe { std::slice::from_raw_parts(request.destination.cast::<usize>(), count) }.to_vec()
    };
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(&list(), offset, len) {
        return fill(window.bytes()).map(drop);
    }
    if let Some(buf) = page_dest.filter(|_| len <= MAX_REUSED_SCRATCH) {
        ensure_scratch(buf, len);
        let n = fill(&mut buf[..len])?;
        return write_page_dest(request, offset, &buf[..n], list);
    }
    let mut data = vec![0; len];
    let n = fill(&mut data)?;
    write_page_dest(request, offset, &data[..n], list)
}

fn write_page_dest(
    request: &Request,
    offset: usize,
    data: &[u8],
    mut list: impl FnMut() -> Vec<usize>,
) -> Result<(), HRESULT> {
    let mut pages = list();
    if super::xmem::write_physical(&pages, offset, data) {
        return Ok(());
    }
    // Page 0 means unfilled; retry briefly before failing (title fills after enqueue).
    let mut rereads = 0;
    while pages.contains(&0) && rereads < LATE_LIST_TRIES {
        rereads += 1;
        std::thread::sleep(std::time::Duration::from_millis(1));
        pages = list();
        if !pages.contains(&0) && super::xmem::write_physical(&pages, offset, data) {
            let late = LATE_LISTS.fetch_add(1, Ordering::Relaxed) + 1;
            if late.is_power_of_two() {
                tracing::info!(
                    late,
                    rereads,
                    "dstorage: a page list filled after its request started: written late"
                );
            }
            return Ok(());
        }
    }
    tracing::warn!(
        offset,
        len = data.len(),
        pages = pages.len(),
        still_empty = pages.contains(&0),
        rereads,
        unknown = super::xmem::unknown_pages(&pages),
        list = format_args!("{:x?}", &pages[..pages.len().min(8)]),
        options = format_args!("{:#x}", request.options),
        file = source_name(request),
        file_offset = request.offset,
        "dstorage: a destination's physical pages could not be written; its request fails"
    );
    Err(E_INVALIDARG)
}

/// The file a request reads, as the title named it, or "memory".
fn source_name(request: &Request) -> &str {
    // With an option `execute` refuses, `source` need not be one of our files (bit 23: pages).
    if request.options & !SUPPORTED != 0 {
        return "<unsupported source>";
    }
    if request.options & MEMORY_SOURCE != 0 {
        return "memory";
    }
    if request.source.is_null() {
        return "<null>";
    }
    // SAFETY: a file object we created; the title keeps it open.
    &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .path
}

/// Queues that submitted themselves, half full (diagnostics).
static AUTO_SUBMITS: AtomicU32 = AtomicU32::new(0);

/// Milliseconds a page list naming page 0 is read again for.
const LATE_LIST_TRIES: u32 = 8;
/// Page lists filled after their request started (written late).
static LATE_LISTS: AtomicU32 = AtomicU32::new(0);

/// Slots by the 2020 order, which the argument shapes at the
/// title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    /// A read interrupted by a signal is tried again, and short reads go on, until `out` is full.
    #[test]
    fn reads_go_on_past_signals_and_short_reads() {
        let file: Vec<u8> = (0..10).collect();
        let mut calls = Vec::new();
        let mut out = [0; 6];
        let result = fill_at(&mut out, 3, |buf, at| {
            calls.push(at);
            if calls.len() == 1 {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            let n = buf.len().min(2);
            buf[..n].copy_from_slice(&file[at as usize..at as usize + n]);
            Ok(n)
        });
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(out, [3, 4, 5, 6, 7, 8]);
        assert_eq!(calls, [3, 3, 5, 7]);
        let short = fill_at(&mut [0; 4], 0, |_, _| Ok(0)).unwrap_err();
        assert_eq!(read_hresult(&short), END_OF_FILE);
    }

    /// Host errors reach the title as the Win32 errors Windows would give (`_dosmaperr`).
    #[test]
    fn host_errors_map_to_their_win32_codes() {
        let hr = |errno| from_win32(&std::io::Error::from_raw_os_error(errno)) as u32;
        for (errno, win32) in [
            (2, 2),    // ENOENT: ERROR_FILE_NOT_FOUND
            (1, 5),    // EPERM: ERROR_ACCESS_DENIED
            (13, 5),   // EACCES
            (12, 8),   // ENOMEM: ERROR_NOT_ENOUGH_MEMORY
            (9, 6),    // EBADF: ERROR_INVALID_HANDLE
            (24, 4),   // EMFILE: ERROR_TOO_MANY_OPEN_FILES
            (23, 4),   // ENFILE
            (22, 87),  // EINVAL: ERROR_INVALID_PARAMETER
            (28, 112), // ENOSPC: ERROR_DISK_FULL
            (5, 30),   // EIO: ERROR_READ_FAULT
            (35, 30),  // anything else
        ] {
            assert_eq!(hr(errno), 0x8007_0000 | win32, "errno {errno}");
        }
        let eof = std::io::Error::from(std::io::ErrorKind::UnexpectedEof);
        assert_eq!(read_hresult(&eof), END_OF_FILE);
    }

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn compressed_file_input_reuses_storage_with_exact_read_lengths() {
        let contents = pattern(MAX_REUSED_FILE_INPUT + 1);
        let (_dir, file) = file_with(&contents);
        let req = |offset, size| request(ZLIB, std::ptr::null_mut(), 0, file, offset, size);
        let mut buffer = Vec::new();

        let first = read_source(&req(0, MAX_REUSED_FILE_INPUT), Some(&mut buffer)).unwrap();
        assert!(matches!(first, Cow::Borrowed(_)));
        assert_eq!(&*first, &contents[..MAX_REUSED_FILE_INPUT]);
        let address = first.as_ptr();

        let short = read_source(&req(7, 3), Some(&mut buffer)).unwrap();
        assert_eq!(&*short, &contents[7..10]);
        assert_eq!(short.as_ptr(), address);
        let uncached = read_source(&req(0, contents.len()), Some(&mut buffer)).unwrap();
        assert!(matches!(uncached, Cow::Owned(_)));
        assert_eq!(&*uncached, &contents);
        assert_eq!(buffer.len(), MAX_REUSED_FILE_INPUT);
        assert_eq!(buffer.as_ptr(), address);
    }

    #[test]
    fn short_compressed_file_read_cannot_reuse_stale_bytes() {
        let plain = pattern(4096);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (_dir, file) = file_with(&packed);
        let mut out = vec![0; plain.len()];
        let mut request = request(ZLIB, out.as_mut_ptr().cast(), out.len(), file, 0, packed.len());
        let mut scratch = WorkerScratch::new();
        execute(&request, &mut scratch).unwrap();
        assert_eq!(out, plain);

        out.fill(0x5a);
        request.offset = 1;
        assert_eq!(execute(&request, &mut scratch), Err(END_OF_FILE));
        assert!(out.iter().all(|&byte| byte == 0x5a));

        request.offset = 0;
        execute(&request, &mut scratch).unwrap();
        assert_eq!(out, plain);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] =
            buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn half_a_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four: no submit needed
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            batch_completions: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            pages: 0,
            since: None,
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::Read(r));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    /// A request that panics fails its status entry, and the queue's later reads and statuses go
    /// on (#446). Before, the panic killed its worker and the entry stayed pending for good.
    #[test]
    fn a_panicking_request_fails_its_status_and_the_queue_goes_on() {
        let contents = pattern(64);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(2));
        let mut buffers = [[0u8; 16]; 2];
        let [panics, out] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());
        let mut bad = request(ZLIB, panics, 16, file, 0, 16);
        bad.tag = PANIC_TAG;
        enqueue(queue, &bad);
        enqueue_status(queue, array, 0);
        enqueue(queue, &request(0, out, 16, file, 8, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), E_FAIL);
        assert_eq!(wait(array, 1), S_OK);
        assert_eq!(buffers[1], contents[8..24]);
    }

    /// With one worker: the read after one that panicked runs on the same worker, and the panicked
    /// read's staging is given back.
    #[test]
    fn a_worker_survives_a_panic() {
        let contents = pattern(64);
        let (_dir, file) = file_with(&contents);
        let s: &'static Scheduler = Box::leak(Box::new(Scheduler {
            lanes: Mutex::new(lanes(STAGING)),
            work: Condvar::new(),
            finished: Condvar::new(),
        }));
        s.lock().lanes.insert(0, Lane::new(0, 64));
        std::thread::Builder::new()
            .name("dstorage test".into())
            .spawn(move || work(s))
            .unwrap();
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        let mut buffers = [[0u8; 16]; 2];
        let [panics, out] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());
        let mut bad = request(ZLIB, panics, 16, file, 0, 16);
        bad.tag = PANIC_TAG;
        let good = request(0, out, 16, file, 8, 16);
        {
            let mut l = s.lock();
            let lane = l.lanes.get_mut(&0).unwrap();
            lane.unsubmitted.extend([
                Command::Read(bad),
                status(0),
                Command::Read(good),
                status(1),
            ]);
            l.submit(0);
        }
        s.work.notify_all();
        assert_eq!(wait(array.cast(), 0), E_FAIL);
        assert_eq!(wait(array.cast(), 1), S_OK);
        assert_eq!(buffers[1], contents[8..24]);
        let l = s.lock();
        assert_eq!(l.staged, 0, "the panicked read's staging is given back");
        assert!(l.lanes[&0].running.is_empty());
    }

    /// The pending warning names each running read: its file, offset, options and worker.
    #[test]
    fn running_reads_name_what_they_read() {
        let (_dir, file) = file_with(&pattern(64));
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let r = request(ZLIB, std::ptr::null_mut(), 16, file, 0x1234, 16);
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Read(r));
        l.submit(0);
        let job = l.start().unwrap();
        let running = running_reads(&l);
        assert_eq!(running.len(), 1, "{running:?}");
        let thread = std::thread::current();
        for part in [
            "lane 0 seq 0: ",
            "data.bin",
            " at 0x1234 ",
            "options 0x1 ",
            thread.name().unwrap(),
        ] {
            assert!(running[0].contains(part), "{part:?} in {running:?}");
        }
        l.finish(&job, Ok(()));
        assert!(running_reads(&l).is_empty());
    }

    /// A request with an option `execute` refuses is named without reading its source, which need
    /// not be one of our files (bit 23: a source in physical pages).
    #[test]
    fn an_unsupported_source_is_not_read_for_its_name() {
        let pages = 0x10 as *const c_void;
        let r = request(1 << 23, std::ptr::null_mut(), 16, pages, 0, 16);
        assert_eq!(source_name(&r), "<unsupported source>");
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&BC4_STREAM, 6);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
        );
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    /// File reads (`pread` on the workers) into plain memory and into
    /// physical pages (a page boundary crossed, in place through the pool's
    /// view), several at once on two queues, each signalling its own status.
    #[test]
    fn file_reads_land_in_memory_and_in_physical_pages() {
        use crate::modules::xmem;
        let plain = pattern(3 * PAGE + 1234);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain[..100_000], 6);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);

        let (mut pages, mut n) = ([0usize; 3], 3);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
            mapped
        );

        let (q_pages, q_memory) = (new_queue(1), new_queue(1));
        let (a_pages, a_memory) = (status_array(1), status_array(2));

        // Raw bytes from the middle of the file, across the first page edge.
        let mut r = request(
            PAGE_DESTINATION,
            pages.as_mut_ptr().cast(),
            120_000,
            file,
            1000,
            120_000,
        );
        r.page_offset = (PAGE - 500) as u64;
        enqueue(q_pages, &r);
        enqueue_status(q_pages, a_pages, 0);
        // The compressed tail into plain memory, and a raw read of the end.
        let mut inflated = vec![0u8; 100_000];
        let mut tail = vec![0u8; 1234];
        enqueue(
            q_memory,
            &request(
                ZLIB,
                inflated.as_mut_ptr().cast(),
                inflated.len(),
                file,
                plain.len() as u64,
                packed.len(),
            ),
        );
        enqueue_status(q_memory, a_memory, 0);
        enqueue(
            q_memory,
            &request(
                0,
                tail.as_mut_ptr().cast(),
                1234,
                file,
                3 * PAGE as u64,
                1234,
            ),
        );
        // Past the end of the file: fails with end-of-file.
        let mut beyond = vec![0u8; 64];
        enqueue(
            q_memory,
            &request(
                0,
                beyond.as_mut_ptr().cast(),
                64,
                file,
                contents.len() as u64,
                64,
            ),
        );
        enqueue_status(q_memory, a_memory, 1);
        void(q_pages, 0x30);
        void(q_memory, 0x30);

        assert_eq!(wait(a_pages, 0), S_OK);
        assert_eq!(wait(a_memory, 0), S_OK);
        assert_eq!(wait(a_memory, 1), END_OF_FILE);
        // SAFETY: all three pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
        assert_eq!(
            &seen[PAGE - 500..PAGE - 500 + 120_000],
            &plain[1000..121_000]
        );
        assert_eq!(seen[PAGE - 501], 0, "nothing before the offset is written");
        assert_eq!(inflated, plain[..100_000]);
        assert_eq!(tail, plain[3 * PAGE..]);
    }

    #[test]
    fn opening_a_missing_file_reports_not_found() {
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nothing.bin");
        let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain([0]).collect();
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            0x8007_0002_u32 as i32
        );
        assert!(file.is_null());
    }

    #[test]
    fn a_page_list_filled_after_its_request_starts() {
        use crate::modules::xmem;
        let (mut given, mut page) = (1usize, [0usize; 1]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, page.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(xmem::XMemMapPhysicalPages(mapped, 1, page.as_ptr()), mapped);

        // The title's list, still empty when the request is submitted.
        let list = Box::leak(Box::new([0usize; 1]));
        let at = std::ptr::from_mut(list) as usize;
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        let number = page[0];
        let filler = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            // SAFETY: the leaked list, alive for the whole test.
            unsafe { std::ptr::write_volatile(at as *mut usize, number) };
        });
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        filler.join().unwrap();
        // SAFETY: the page is mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()) };
        assert_eq!(seen, plain);
    }

    #[test]
    fn a_page_list_never_filled_fails_its_request() {
        let list = [0usize; 1];
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_ptr().cast_mut().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), E_INVALIDARG);
    }
    #[test]
    fn a_queue_that_submits_itself_holds_reads_into_pages() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        add_ref_instance(array);
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Status(Status { array, index: 0 }));
        l.submit_as(0, false);
        // Only the plain read starts; the status waits behind the held one.
        let plain = l.start().unwrap();
        assert_eq!(plain.request.options, 0);
        assert!(l.start().is_none());
        l.finish(&plain, Ok(()));
        assert_eq!(l.lanes[&0].held.len(), 2);
        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!(paged.request.options, PAGE_DESTINATION);
        assert!(l.lanes[&0].held.is_empty());
        assert!(!l.lanes[&0].statuses.is_empty());
        l.finish(&paged, Ok(()));
        assert!(l.lanes[&0].statuses.is_empty());
    }

    #[test]
    fn held_auto_submits_keep_sequence_order_status_boundaries_and_errors() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            // SAFETY: an array we created.
            unsafe { (*array).state.entries[index as usize].store(E_PENDING, Ordering::Release) };
            Command::Status(Status { array, index })
        };

        // Batch 1 auto-submits: a page read (seq 0) and status 0 (seq 2) are held, while plain
        // read A (seq 1) runs immediately.
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        l.submit_as(0, false);

        let plain_a = l.start().unwrap();
        assert_eq!(plain_a.seq, 1);
        l.finish(&plain_a, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);

        // Batch 2 auto-submits before `Submit()`: plain read B (seq 3) runs and fails, status 1
        // (seq 4) is held, and plain read C (seq 5) stays unstarted in `reads`.
        read(&mut l, 0, 0, 32);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        read(&mut l, 0, 0, 64);
        l.submit_as(0, false);

        let plain_b = l.start().unwrap();
        assert_eq!((plain_b.seq, plain_b.request.destination_size), (3, 32));
        l.finish(&plain_b, Err(INVALID_DATA));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));

        // Explicit `Submit()` releases the held page read (seq 0) ahead of unstarted plain read C
        // (seq 5), and keeps status 0 (seq 2) isolated from plain read B's failure (seq 3).
        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!((paged.seq, paged.request.options), (0, PAGE_DESTINATION));
        assert_eq!(results(), (E_PENDING, E_PENDING));

        l.finish(&paged, Ok(()));
        // Even while plain read C (seq 5) has not started, both status 0 and status 1 complete
        // with their own segment's outcome.
        assert_eq!(
            results(),
            (S_OK, INVALID_DATA),
            "status 0 must not steal segment 1's failure"
        );

        let plain_c = l.start().unwrap();
        assert_eq!((plain_c.seq, plain_c.request.destination_size), (5, 64));
        l.finish(&plain_c, Ok(()));
    }

    #[test]
    fn a_page_list_the_title_changes_before_its_submit() {
        use crate::modules::xmem;
        let (mut given, mut pages) = (2usize, [0usize; 2]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );
        // The title's page table: still the page's previous owner when the
        // request is enqueued, the right page by its Submit.
        let mut list = [pages[0]];
        let plain = pattern(4096);
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"pages".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(
                MEMORY_SOURCE,
                out.as_mut_ptr().cast(),
                16,
                plain.as_ptr().cast(),
                0,
                16,
            ),
        );
        // Half of four: the queue submitted itself. Time for a read started
        // then to land in the old page.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: the list outlives the request, which reads it when it runs.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), pages[1]) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain[..16]);
        // SAFETY: both pages are mapped read-write.
        let (first, second) = unsafe {
            (
                std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()),
                std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE), plain.len()),
            )
        };
        assert_eq!(second, plain);
        assert!(first.iter().all(|&b| b == 0), "the old page was written");
    }

    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn null_out_pointers_fail_without_leaking_lanes_or_handles() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, b"abc").unwrap();
        let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain([0]).collect();

        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        assert_eq!(
            open(
                factory(),
                wide.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );

        let create_array: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        assert_eq!(
            create_array(
                factory(),
                4,
                c"null-out".as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );

        let before = scheduler().unwrap().lock().next_id;
        let create_q: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 8,
            priority: 0,
            name: c"null-out".as_ptr(),
            unknown: 1,
        };
        assert_eq!(
            create_q(factory(), &desc, std::ptr::null(), std::ptr::null_mut()),
            E_INVALIDARG
        );
        assert_eq!(scheduler().unwrap().lock().next_id, before);
    }

    #[test]
    fn null_source_and_overflowing_file_offset_fail_safely() {
        let mut dst = [0u8; 4];
        let req = request(0, dst.as_mut_ptr().cast(), 4, std::ptr::null(), 0, 4);
        assert_eq!(source_name(&req), "<null>");
        assert_eq!(execute(&req, &mut WorkerScratch::new()), Err(E_INVALIDARG));

        let err = fill_at(&mut dst, u64::MAX - 1, |buf, _| {
            buf[0] = 1;
            Ok(2)
        })
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn same_class_status_batches_drain_to_completion_without_interleaving() {
        set_batch_aging_for_test(Some(true));
        let mut l = lanes(STAGING);
        let mut arrays = Vec::new();
        for id in 0..8u64 {
            l.lanes.insert(id, Lane::new(2, 64));
            let array = status_array(1).cast::<Instance<StatusArray>>();
            add_ref_instance(array);
            // SAFETY: an array we created.
            unsafe { (*array).state.entries[0].store(E_PENDING, Ordering::Release) };
            for _ in 0..4 {
                read(&mut l, id, 0, 4096);
            }
            l.lanes
                .get_mut(&id)
                .unwrap()
                .unsubmitted
                .push(Command::Status(Status { array, index: 0 }));
            l.submit(id);
            arrays.push(array);
        }
        for step in 1..=32usize {
            let job = l.start().unwrap();
            l.finish(&job, Ok(()));
            let completed = arrays
                .iter()
                .filter(|&&a| result(a.cast(), 0) == S_OK)
                .count();
            assert_eq!(completed, step / 4, "step {step}");
        }
        for array in arrays {
            release(array);
        }
        set_batch_aging_for_test(None);
    }

    #[test]
    fn smaller_status_batch_preempts_larger_without_starving_it() {
        set_batch_aging_for_test(Some(true));
        let mut l = lanes(STAGING);
        let add_batch = |l: &mut Lanes, id: u64, count: usize, size: u32| {
            l.lanes.insert(id, Lane::new(2, 64));
            let array = status_array(1).cast::<Instance<StatusArray>>();
            add_ref_instance(array);
            // SAFETY: an array we created.
            unsafe { (*array).state.entries[0].store(E_PENDING, Ordering::Release) };
            for _ in 0..count {
                read(l, id, 0, size);
            }
            l.lanes
                .get_mut(&id)
                .unwrap()
                .unsubmitted
                .push(Command::Status(Status { array, index: 0 }));
            l.submit(id);
            array
        };
        let large = add_batch(&mut l, 0, 16, 4096);
        let mut smalls = Vec::new();
        for i in 1..=(MAX_BATCH_BYPASS + 2) {
            smalls.push(add_batch(&mut l, i, 2, 1024));
        }
        let mut completion_order = Vec::new();
        let mut seen_large = false;
        let mut seen_small = vec![false; smalls.len()];
        while let Some(job) = l.start() {
            l.finish(&job, Ok(()));
            if !seen_large && result(large.cast(), 0) == S_OK {
                seen_large = true;
                completion_order.push(0u64);
            }
            for (idx, &a) in smalls.iter().enumerate() {
                if !seen_small[idx] && result(a.cast(), 0) == S_OK {
                    seen_small[idx] = true;
                    completion_order.push((idx + 1) as u64);
                }
            }
        }
        assert_eq!(
            completion_order.iter().position(|&id| id == 0),
            Some(MAX_BATCH_BYPASS as usize),
            "completion order: {completion_order:?}"
        );
        release(large);
        for array in smalls {
            release(array);
        }
        set_batch_aging_for_test(None);
    }

    #[test]
    fn status_free_lane_gets_a_turn_even_when_batches_keep_arriving() {
        set_batch_aging_for_test(Some(true));
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(1, 64));
        l.lanes.insert(1, Lane::new(1, 64));
        read(&mut l, 0, 0, 4096);
        l.submit(0);
        for _ in 0..=MAX_BATCH_BYPASS {
            let array = status_array(1).cast::<Instance<StatusArray>>();
            read(&mut l, 1, 0, 64);
            l.lanes
                .get_mut(&1)
                .unwrap()
                .unsubmitted
                .push(Command::Status(Status { array, index: 0 }));
            l.submit(1);
        }
        for i in 0..=MAX_BATCH_BYPASS {
            let job = l.start().unwrap();
            assert_eq!(job.lane, u64::from(i < MAX_BATCH_BYPASS));
            l.finish(&job, Ok(()));
        }
        while let Some(job) = l.start() {
            l.finish(&job, Ok(()));
        }
        set_batch_aging_for_test(None);
    }

    #[test]
    fn worker_count_prefers_env_then_perf_cores() {
        assert_eq!(resolve_worker_count(Some("8"), Some(10), 14), 8);
        assert_eq!(resolve_worker_count(Some("0"), Some(10), 14), 10);
        assert_eq!(resolve_worker_count(Some("nope"), Some(10), 14), 10);
        assert_eq!(resolve_worker_count(None, Some(10), 14), 10);
        assert_eq!(resolve_worker_count(None, None, 14), 14);
        assert_eq!(resolve_worker_count(None, None, 0), 1);
        assert_eq!(parse_worker_override("4"), Some(4));
        assert_eq!(parse_worker_override("0"), None);
    }

    #[test]
    fn out_of_order_finishes_never_complete_a_status_early() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..4).map(|_| l.start().unwrap()).collect();
        let snap = || (result(array.cast(), 0), result(array.cast(), 1));

        l.finish(&jobs[3], Ok(()));
        l.finish(&jobs[2], Err(INVALID_DATA));
        assert_eq!(snap(), (E_PENDING, E_PENDING), "later finishes cannot retire early statuses");

        l.finish(&jobs[1], Ok(()));
        assert_eq!(snap(), (E_PENDING, E_PENDING), "status 0 still waits on seq 0");

        l.finish(&jobs[0], Ok(()));
        assert_eq!(snap(), (S_OK, INVALID_DATA));
    }

    #[test]
    fn concurrent_workers_preserve_status_order_and_first_failure() {
        let contents = pattern(256);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        let mut buffers = [[0u8; 32]; 6];
        let ptrs = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        enqueue(queue, &request(0, ptrs[0], 32, file, 0, 32));
        enqueue(queue, &request(0, ptrs[1], 32, file, 32, 32));
        enqueue_status(queue, array, 0);
        enqueue(queue, &request(0, ptrs[2], 32, file, 240, 32)); // past EOF
        enqueue(queue, &request(0, ptrs[3], 32, file, 64, 32));
        enqueue_status(queue, array, 1);
        enqueue(queue, &request(0, ptrs[4], 32, file, 96, 32));
        enqueue(queue, &request(0, ptrs[5], 32, file, 128, 32));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(wait(array, 1), END_OF_FILE);
        assert_eq!(wait(array, 2), S_OK);
        assert_eq!(buffers[0], contents[0..32]);
        assert_eq!(buffers[1], contents[32..64]);
        assert_eq!(buffers[4], contents[96..128]);
        assert_eq!(buffers[5], contents[128..160]);
    }

    #[test]
    fn zlib_then_bcpack_reuses_intermediate_scratch() {
        with_test_tables();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&BC4_STREAM, 6);
        let (_dir, file) = file_with(&packed);
        let mut scratch = WorkerScratch::new();
        let mut out = [0u8; 16];
        let mut r = request(
            ZLIB | 4 << 1,
            out.as_mut_ptr().cast(),
            16,
            file,
            0,
            packed.len(),
        );
        r.intermediate_size = BC4_STREAM.len() as u32;
        execute(&r, &mut scratch).unwrap();
        assert_eq!(out, bc4_blocks());
        let intermediate_ptr = scratch.intermediate.as_ptr();
        let intermediate_cap = scratch.intermediate.capacity();
        out.fill(0);
        execute(&r, &mut scratch).unwrap();
        assert_eq!(out, bc4_blocks());
        assert_eq!(scratch.intermediate.as_ptr(), intermediate_ptr);
        assert_eq!(scratch.intermediate.capacity(), intermediate_cap);
    }
}
