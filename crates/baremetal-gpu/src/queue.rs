//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

#[cfg(not(target_os = "macos"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::clock;
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let hr = new_queue(crate::device::newer(), desc, iid, out);
    tracing::info!(?desc, hr = format_args!("{:#010x}", hr as u32), "command queue");
    hr
}

fn new_queue(newer: bool, desc: QueueDesc, iid: *const Iid, out: *mut This) -> HRESULT {
    let queue = Box::new(Queue {
        object: if newer {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// A compute queue with the older titles' layout, or the newer ones'.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_queue(newer: bool) -> This {
    let desc = QueueDesc {
        kind: 2,
        priority: 0,
        flags: 0,
        nodes: 1,
    };
    let mut out = std::ptr::null();
    assert_eq!(new_queue(newer, desc, &QUEUE_IIDS[0], &mut out), S_OK);
    out
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Queue>(this, |_| {
        #[cfg(target_os = "macos")]
        crate::native::glue::queue_released(this);
    })
}

/// Queues the lists' host lists behind what the queue holds, and runs what
/// may run (`crate::hold`; decision 0007).
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        crate::native::glue::submit(this, lists);
    }
    #[cfg(not(target_os = "macos"))]
    {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            tracing::warn!(count, "command lists submitted; no host GPU runs them");
        }
    }
}

/// What ran held work: the title's submission, a queue's Signal or Wait, a
/// CPU fence call, PresentX, or our timer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Fence,
    Present,
}

/// Runs held work that may run now (`why` for the frame line).
pub(crate) fn pump_held(why: Why) {
    let _ = why;
}

/// The same unless another thread is at it (calls that poll: a fence's
/// value, our timer).
pub(crate) fn pump_held_if_free(why: Why) {
    let _ = why;
}

/// How long a queue's head may wait before it runs anyway.
// shortcut: a safety valve against a wait nothing satisfies (a write we do
// not make), which would hold the title's fences until its 30 s watchdog
// ends the run; counted and logged, remove once runs show it never fires.

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they run, so it signals as Signal does.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// At once, or behind the work the queue holds (its fence, and the memory
/// the title reads it at, move only once that work has run).
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(target_os = "macos")]
    // The GPU signals it after the queue's work; the title's copy of the value follows.
    crate::native::glue::queue_signal(this, fence, value);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = this;
        crate::fence::set(fence, value);
    }
    S_OK
}
/// The queue's later work waits until the fence reaches `value`.
///
/// shortcut: the fence is not kept alive while the queue waits for it;
/// The title makes no queue wait for a fence.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(target_os = "macos")]
    crate::native::glue::queue_wait(this, fence, value);
    #[cfg(not(target_os = "macos"))]
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

extern "system" fn clock_calibration(_: This, gpu: *mut u64, cpu: *mut u64) -> HRESULT {
    if gpu.is_null() || cpu.is_null() {
        return E_INVALIDARG;
    }
    let count = clock::counter();
    // SAFETY: both out pointers were checked for null.
    unsafe {
        gpu.write(clock::ticks_from_counter(count, TIMESTAMP_FREQUENCY));
        cpu.write(count);
    }
    S_OK
}

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The guest clock in [`TIMESTAMP_FREQUENCY`] ticks per second.
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = self.value();
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }

    /// The value as of now.
    pub(crate) fn value(self) -> u64 {
        match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => clock::ticks(TIMESTAMP_FREQUENCY),
            Written::SystemTimestamp => clock::counter(),
        }
    }
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far ([`FRAMES`]).
#[cfg(target_os = "macos")]
pub(crate) fn frames() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Bytes of this process's memory, false if they cannot be read.
#[cfg(target_os = "macos")]
pub(crate) fn read_bytes(at: usize, out: &mut [u8]) -> bool {
    crate::native::safe_read(at as *const u8, out)
}

/// The planes to show on the native host, bottom first: the one `BAREMETAL_PRESENT_PLANE` names, or
/// all of them in the title's order. Guess (docs/macos.md, "Present planes"): the title lists its
/// planes bottom first (on Series S the 1080p picture, then the 4K interface over it); their
/// placement and alpha modes are not decoded, so each fills the window, blended by straight alpha.
#[cfg(any(test, target_os = "macos"))]
fn planes_shown(want: Option<usize>, planes: usize) -> Vec<usize> {
    match want {
        Some(w) if w < planes => vec![w],
        _ => (0..planes).collect(),
    }
}

/// Every plane's resources. Only the start of a plane description is
/// known (token, count, resources), so the planes after the first are
/// found by their stride: the first offset past the first plane where the
/// same frame token is followed by a count of 1 to 16 and a list whose
/// first entry is one of our resources. All reads there are checked.
#[cfg(target_os = "macos")]
fn plane_resources(planes: u32, plane: *const Plane) -> Vec<Vec<This>> {
    let read_u64 = |at: usize| {
        let mut b = [0u8; 8];
        read_bytes(at, &mut b).then(|| u64::from_le_bytes(b))
    };
    let list = |at: usize| -> Option<Vec<This>> {
        let count = read_u64(at + 8)? as u32;
        let resources = read_u64(at + 16)? as usize;
        if !(1..=16).contains(&count) || resources == 0 {
            return None;
        }
        let all: Option<Vec<This>> = (0..count as usize)
            .map(|i| read_u64(resources + 8 * i).map(|r| r as This))
            .collect();
        all.filter(|r| r.iter().all(|&r| crate::resource::is_resource(r)))
    };
    let base = plane as usize;
    if planes == 0 || base == 0 {
        return Vec::new();
    }
    let Some(first) = list(base) else {
        return Vec::new();
    };
    let mut all = vec![first];
    if planes > 1
        && let Some(token) = read_u64(base)
        && let Some(stride) = (24..=256)
            .step_by(8)
            .find(|&o| read_u64(base + o) == Some(token) && list(base + o).is_some())
    {
        for k in 1..planes.min(4) as usize {
            match list(base + k * stride) {
                Some(r) => all.push(r),
                None => break,
            }
        }
    }
    all
}

/// The plane to show given an override and each plane's first resource
/// area (0 when unknown): the override when in range, else the largest.
#[cfg(test)]
fn pick_plane(want: Option<usize>, areas: &[u64]) -> usize {
    if let Some(w) = want
        && w < areas.len()
    {
        return w;
    }
    let mut best = 0;
    for (i, &a) in areas.iter().enumerate() {
        if a > areas.get(best).copied().unwrap_or(0) {
            best = i;
        }
    }
    best
}

/// Shows each native picture plane in order, with later planes blended over earlier ones,
/// unless `BAREMETAL_PRESENT_PLANE` selects a single plane. Windows keeps its own compositor.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(not(target_os = "macos"))]
    let _ = this;
    // What may run before the frame is shown does.
    // shortcut: PresentX does not wait behind work the queue still holds (it
    // shows the frame as far as it ran); the frame line names such work.
    pump_held(Why::Present);
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frame <= 4 {
        tracing::info!(frame, "PresentX");
    }
    #[cfg(target_os = "macos")]
    if frame % 64 == 0 {
        crate::native::glue::log_draw_counts(frame);
        crate::native::dropped_work::log(frame);
    }
    #[cfg(feature = "diagnostics")]
    crate::frame::presented();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
    }
    // The native display path scales the picture and UI planes into the app's layer.
    #[cfg(target_os = "macos")]
    {
        baremetal_platform::thread::promote_frame_thread();
        let found = plane_resources(planes, plane_parameters);
        static WANT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let want = *WANT.get_or_init(|| baremetal_core::switches::PRESENT_PLANE.var().ok().and_then(|v| v.parse().ok()));
        let shown: Vec<This> =
            planes_shown(want, found.len()).into_iter().filter_map(|i| found[i].first().copied()).collect();
        crate::native::glue::present(this, &shown);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (planes, plane_parameters);
    S_OK
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once.
///
/// shortcut: done ahead of work the queue still holds (counted in the frame
/// line); queue it as an item like Signal if that count is not 0.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _ = this;
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 16] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (17, clock_calibration as *const ()),    // 0x88
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table::new("queue", queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table::new("queue", queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Which plane gets shown: the one `BAREMETAL_PRESENT_PLANE` names when
    /// it names one, else the plane whose first resource has the most
    /// pixels. It only weighs the areas it is handed, so it runs on every
    /// host.
    #[test]
    fn the_largest_plane_is_shown_unless_one_is_named() {
        // Series S: a 1080p overlay, then the 4K picture.
        let series_s = [1920 * 1080, 3840 * 2160];
        assert_eq!(pick_plane(None, &series_s), 1);
        assert_eq!(pick_plane(Some(0), &series_s), 0);
        // An override past the planes found falls back to the largest.
        assert_eq!(pick_plane(Some(5), &series_s), 1);
        // Series X: one plane. Ties and unknown sizes keep the first.
        assert_eq!(pick_plane(None, &[3840 * 2160]), 0);
        assert_eq!(pick_plane(None, &[0, 0]), 0);
        assert_eq!(pick_plane(None, &[100, 100]), 0);
        assert_eq!(pick_plane(None, &[]), 0);
    }

    /// The native host shows every plane, bottom first, unless `BAREMETAL_PRESENT_PLANE` names one.
    #[test]
    fn every_plane_is_shown_in_order_unless_one_is_named() {
        assert_eq!(planes_shown(None, 2), [0, 1]);
        assert_eq!(planes_shown(Some(1), 2), [1]);
        assert_eq!(planes_shown(Some(0), 2), [0]);
        // An override past the planes found shows them all.
        assert_eq!(planes_shown(Some(5), 2), [0, 1]);
        assert_eq!(planes_shown(None, 1), [0]);
        assert!(planes_shown(None, 0).is_empty());
    }

    /// Queue methods are traced and profiled as `queue!<slot>`, apart from the device's.
    #[test]
    fn queue_tables_are_named_queue() {
        for table in [&FUNCTIONS, &NEWER_FUNCTIONS] {
            // SAFETY: a `Table`'s slots.
            assert_eq!(unsafe { crate::object::table_header(table.f.as_ptr()) }, (36, "queue"));
        }
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues.
        let table = unsafe { (*q).functions() };
        if table == NEWER_FUNCTIONS.f.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        // On the native host the GPU signals it, a moment after the queue's (here no) work.
        let completed = slot::<extern "system" fn(This) -> u64>(fence, 0x40);
        let start = std::time::Instant::now();
        while completed(fence) != 7 && start.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(completed(fence), 7);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn clock_calibration_matches_gpu_and_system_timestamps() {
        let null = std::ptr::null();
        for (newer, offset) in [(false, 0x80), (true, 0x90)] {
            let mut q = null;
            let desc = QueueDesc {
                kind: 0,
                priority: 0,
                flags: 0,
                nodes: 1,
            };
            assert_eq!(new_queue(newer, desc, &QUEUE_IIDS[0], &mut q), S_OK);
            let frequency: extern "system" fn(This, *mut u64) -> HRESULT = slot(q, offset);
            let calibrate: extern "system" fn(This, *mut u64, *mut u64) -> HRESULT =
                slot(q, offset + 8);
            let mut hz = 0;
            assert_eq!(frequency(q, &mut hz), S_OK);
            assert_eq!(hz, 100_000_000);
            let cpu_hz = u128::from(clock::counter_frequency());
            let pair = || {
                let (mut gpu, mut cpu) = (0, 0);
                assert_eq!(calibrate(q, &mut gpu, &mut cpu), S_OK);
                assert_eq!(u128::from(gpu), u128::from(cpu) * u128::from(hz) / cpu_hz);
                (gpu, cpu)
            };
            let before = pair();
            let gpu = Written::GpuTimestamp.value();
            let cpu = Written::SystemTimestamp.value();
            let after = pair();
            assert!((before.0..=after.0).contains(&gpu));
            assert!((before.1..=after.1).contains(&cpu));
            assert_eq!(calibrate(q, std::ptr::null_mut(), &mut hz), E_INVALIDARG);
            release(q);
        }
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
