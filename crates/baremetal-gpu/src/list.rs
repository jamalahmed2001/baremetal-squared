//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us. At 0x140 four bytes of
    /// flags (shader memory dirty, wave32 pipeline, last draw indexed, predication used), then
    /// the root packet headers of each root parameter for graphics (0x144) and compute (0x344),
    /// then a copy of the bound pipeline's 32-byte packet (0x544), whose second word (0x548)
    /// says whether it uses the hardware GS or HS stage: what the title's state flush
    /// (title+0x32786) writes and tests.
    cpu_state: [u8; 4],
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Room past the console's fields, which end at 0x564 in the kit we read; kept so that a
    /// later layout's additions do not reach our fields.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    /// The command allocator the list records with: its upload memory is freed with that
    /// allocator's reset ([`give_to_allocator`]).
    allocator: std::sync::atomic::AtomicUsize,
    /// The native host's recording of this list (macOS); taken after the host's lock.
    #[cfg(target_os = "macos")]
    native: std::sync::Mutex<crate::native::glue::MetalList>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);

/// A title list's recording on the native host.
#[cfg(target_os = "macos")]
pub(crate) fn native<'a>(this: This) -> &'a std::sync::Mutex<crate::native::glue::MetalList> {
    // SAFETY: the title passes one of our lists.
    unsafe { &(*this.cast::<List>()).native }
}
const _: () = assert!(offset_of!(List, pipeline_shadow) == 0x544);

/// `Wait32BitValueX(address, comparison, reference, mask, flags)` and
/// `Wait64BitValueX(address, comparison, reference, flags)`: the GPU waits
/// until the value compares true. Recorded at the start of the current host
/// list, or, after commands, at the start of a new one the rest of the
/// title list records into (the queue runs each once its waits hold,
/// `crate::hold`); bottom-of-pipe writes recorded before it land when the
/// part before it has run.
extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, crate::hold::ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}
pub(crate) extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, crate::hold::ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

fn wait(this: This, wait: crate::hold::ValueWait) {
    #[cfg(target_os = "macos")]
    crate::native::glue::wait_value(
        this,
        crate::native::title::Wait {
            address: wait.address,
            bytes: wait.bytes,
            comparison: wait.comparison,
            reference: wait.reference,
            mask: wait.mask,
        },
    );
    #[cfg(not(target_os = "macos"))]
    let _ = (this, wait);
}

/// Upload memory (list 0x4a0) of lists reset or released, by the command allocator they recorded
/// with: freed at that allocator's reset or release, as D3D12 frees a list's memory, which the
/// title does only once the GPU has run what was recorded (the work may still be held for a fence
/// or running at the list's own reset; Windows keeps it with the host list that runs it, [`leave`]).
static GIVEN: std::sync::Mutex<Vec<(usize, Vec<Upload>)>> = std::sync::Mutex::new(Vec::new());

fn give_to_allocator(allocator: usize, uploads: Vec<Upload>) {
    if uploads.is_empty() {
        return;
    }
    let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    match given.iter_mut().find(|(a, _)| *a == allocator) {
        Some((_, kept)) => kept.extend(uploads),
        None => given.push((allocator, uploads)),
    }
}

/// Frees the upload memory given to `allocator` ([`give_to_allocator`]).
fn allocator_frees(allocator: usize) {
    let freed = {
        let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
        given.iter().position(|(a, _)| *a == allocator).map(|i| given.swap_remove(i))
    };
    drop(freed);
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list_as(crate::device::newer(), kind, allocator, pipeline, iid, out)
}

/// A list with the older titles' layout, or the newer ones'.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_list(newer: bool, pipeline: This) -> This {
    let mut allocator = std::ptr::null();
    assert_eq!(
        create_allocator(std::ptr::null(), 2, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let mut list = std::ptr::null();
    assert_eq!(
        new_list_as(newer, 2, allocator, pipeline, &LIST_IIDS[0], &mut list),
        S_OK
    );
    list
}

fn new_list_as(
    newer: bool,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if newer {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        cpu_state: [0; 4],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        allocator: std::sync::atomic::AtomicUsize::new(allocator as usize),
        #[cfg(target_os = "macos")]
        native: Default::default(),
    });
    let hr = object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    if hr == S_OK {
        crate::pipeline::bound(pipeline);
        #[cfg(target_os = "macos")]
        {
            // SAFETY: handed out just now.
            let made = unsafe { *out };
            crate::native::glue::set_pipeline(made, pipeline);
        }
    }
    hr
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed_with::<Allocator>(this, |_| {
        allocator_frees(this as usize);
    })
}
/// Commands are recorded elsewhere; what lists recorded with it handed out (upload memory) goes.
extern "system" fn allocator_reset(this: This) -> HRESULT {
    allocator_frees(this as usize);
    S_OK
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn new_for_native_test() -> This {
    let mut out = std::ptr::null();
    assert_eq!(new_list_as(false, 0, 1usize as This, std::ptr::null(), &LIST_IIDS[0], &mut out), S_OK);
    out
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn free_for_native_test(this: This) {
    let _ = list_release(this);
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed_with::<List>(this, |list| {
        // A queue may still hold some of its host lists; they are its own, and
        // the last of them takes what the list owned.
        {
            let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
            give_to_allocator(list.allocator.load(std::sync::atomic::Ordering::Relaxed), uploads);
        }
        // Its recording holds `Rc`s of the native host: dropped under the host's lock.
        // Uploads were moved out above so `Upload::drop` never runs under `TITLE`.
        #[cfg(target_os = "macos")]
        crate::native::glue::forget_list(this);
        #[cfg(target_os = "macos")]
        crate::native::glue::locked(|| {
            let recording = std::mem::take(&mut *list.native.lock().unwrap_or_else(|e| e.into_inner()));
            drop(recording);
        });
    })
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // A queue may still hold what the list recorded (`restart`, `leave`).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let uploads = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &*this.cast::<List>() };
        let recorded_with = list.allocator.swap(allocator as usize, std::sync::atomic::Ordering::Relaxed);
        give_to_allocator(recorded_with, uploads);
    }
    crate::pipeline::bound(pipeline);
    #[cfg(target_os = "macos")]
    {
        crate::native::glue::reset_list(this);
        crate::native::glue::set_pipeline(this, pipeline);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

#[cfg(target_os = "macos")]
fn native_barrier_orders(b: &Barrier, elide_read_only: bool) -> bool {
    const BEGIN_ONLY: u32 = 1;
    // D3D12_RESOURCE_STATES: vertex/constant, index, depth, shader resource,
    // indirect argument, copy source and resolve source.
    const READ_ONLY: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;
    if b.kind != 0 {
        return true;
    }
    if b.flags & BEGIN_ONLY != 0 {
        return false;
    }
    let read_only = |state: u32| state != 0 && state & !READ_ONLY == 0;
    !elide_read_only || b.flags != 0 || !read_only((b.second >> 32) as u32) || !read_only(b.last as u32)
}

#[cfg(target_os = "macos")]
fn legacy_barriers_buffer_only(
    barriers: &[Barrier],
    elide_read_only: bool,
    is_buffer: impl Fn(This) -> bool,
) -> bool {
    let mut saw_ordering = false;
    for b in barriers {
        if !native_barrier_orders(b, elide_read_only) {
            continue;
        }
        saw_ordering = true;
        // Only Transition (0) and UAV (2) barriers naming a known non-null D3D12 buffer can
        // narrow to `TitleBuffers`; aliasing (1), global UAV (`first == null`), and texture
        // barriers keep a full barrier.
        if !matches!(b.kind, 0 | 2) || b.first.is_null() || !is_buffer(b.first) {
            return false;
        }
    }
    saw_ordering
}

#[cfg(target_os = "macos")]
fn native_barrier_counts(barriers: &[Barrier], elide: bool) -> [[u64; 2]; 4] {
    let mut counts = [[0; 2]; 4];
    for b in barriers {
        let [seen, kept] = &mut counts[b.kind.min(3) as usize];
        *seen += 1;
        *kept += u64::from(native_barrier_orders(b, elide));
    }
    counts
}

#[cfg(target_os = "macos")]
fn trace_native_barriers(barriers: &[Barrier], elide: bool) -> bool {
    use baremetal_metal::frame_time::{self, Metric::*};
    let counts = native_barrier_counts(barriers, elide);
    let metrics = [
        (BarrierTransitionCalls, BarrierTransition, BarrierTransitionKept),
        (BarrierAliasingCalls, BarrierAliasing, BarrierAliasingKept),
        (BarrierUavCalls, BarrierUav, BarrierUavKept),
        (BarrierOtherCalls, BarrierOther, BarrierOtherKept),
    ];
    for ((calls, entries, ordered), [seen, kept]) in metrics.into_iter().zip(counts) {
        if seen != 0 {
            frame_time::count(calls, 1);
            frame_time::count(entries, seen);
        }
        if kept != 0 {
            frame_time::count(ordered, kept);
        }
    }
    let orders = counts.iter().any(|[_, kept]| *kept != 0);
    if orders {
        frame_time::count(BarrierCallsKept, 1);
    }
    orders
}

/// The most items one list call takes from the title (#19): far above what any call passes
/// (barriers, rectangles, handles, root constants), low enough that a corrupt count is refused
/// instead of read as a huge array.
const MAX_TITLE_ITEMS: u32 = 1 << 16;

/// Title calls refused so far for an implausible count (#19), counted apart from dropped draws.
static IMPLAUSIBLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `count` title items is plausible. If not, the read is refused: counted in
/// [`IMPLAUSIBLE`] and logged the first time for each `what`.
fn plausible(count: u32, what: &'static str) -> bool {
    if count <= MAX_TITLE_ITEMS {
        return true;
    }
    IMPLAUSIBLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        seen.push(what);
        tracing::warn!(count, "refused: {what} (first time)");
    }
    false
}

/// The `count` items the title passes at `items` (none when null or zero), or `None` when the
/// count is not [`plausible`] and the call is refused.
fn title_items<'a, T>(items: *const T, count: u32, what: &'static str) -> Option<&'a [T]> {
    if items.is_null() || count == 0 {
        return Some(&[]);
    }
    // SAFETY: the title passes `count` items, a bounded number.
    plausible(count, what).then(|| unsafe { std::slice::from_raw_parts(items, count as usize) })
}

/// What a refused barrier call is counted as: its array is not read, a full barrier is recorded.
const BARRIERS_REFUSED: &str = "a barrier call with an implausible count (a full barrier instead)";
/// What a refused render target clear is counted as.
const CLEAR_REFUSED: &str = "a render target clear with an implausible count";

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(target_os = "macos")]
    {
        use baremetal_metal::frame_time::{self, Metric};
        let trace = frame_time::enabled();
        if trace {
            frame_time::count(Metric::BarrierCalls, 1);
        }
        let Some(slice) = title_items(barriers, count, BARRIERS_REFUSED) else {
            // A full barrier needs nothing from the title: order on every write before it.
            crate::native::glue::barrier(this);
            return 0;
        };
        if !slice.is_empty() {
            static ELIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let elide = *ELIDE.get_or_init(|| baremetal_core::switches::BARRIER_LEGACY_READ_ONLY.on());
            let orders = if trace {
                trace_native_barriers(slice, elide)
            } else {
                slice.iter().any(|b| native_barrier_orders(b, elide))
            };
            if crate::native::pass_on() {
                crate::native::glue::pass_note_barrier(this, &describe_barriers(slice, orders));
            }
            if orders {
                if slice.iter().any(|b| b.kind == 1) {
                    crate::native::glue::with_list(this, |_, l| l.list.note_aliasing_barrier());
                    crate::native::glue::barrier(this);
                } else if legacy_barriers_buffer_only(slice, elide, |r| {
                    crate::resource::buffer_bytes(r).is_some()
                }) {
                    crate::native::glue::barrier_buffers(this);
                } else {
                    crate::native::glue::barrier(this);
                }
            }
        }
    }
    0
}

/// `ResourceBarrier` as the pass trace writes it: each barrier's kind (`t` transition with its
/// states, `alias`, `uav`), flags and resource (0 for all), and whether the host orders on it.
#[cfg(target_os = "macos")]
fn describe_barriers(barriers: &[Barrier], kept: bool) -> String {
    let each: Vec<String> = barriers
        .iter()
        .map(|b| {
            let what = match b.kind {
                0 => format!("t{:#x}>{:#x}", b.second >> 32, b.last as u32),
                1 => "alias".into(),
                2 => "uav".into(),
                k => format!("k{k}"),
            };
            format!("{what}:f{}:{:#x}", b.flags, b.first as usize)
        })
        .collect();
    format!("api=ResourceBarrier kept={kept} b=[{}]", each.join(" "))
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(target_os = "macos")]
    crate::native::glue::copy_buffer(this, (dst, dst_offset), (src, src_offset), len);
    #[cfg(not(target_os = "macos"))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(target_os = "macos")]
    if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) {
        crate::native::glue::copy_memory(this, to as u64, from as u64, a.min(b));
    } else if !crate::native::glue::copy_texture_resource(this, dst, src) {
        crate::native::glue::dropped_op("CopyResource", dst, src);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    pub(crate) resource: This,
    pub(crate) kind: u32,
    pub(crate) footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission; texture to buffer through readback memory
/// ([`read_back`]).
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(target_os = "macos")]
    // SAFETY: the title passes both locations and an optional box (null is tolerated).
    if let (Some(&d), Some(&s)) = unsafe { (dst.as_ref(), src.as_ref()) } {
        let b = unsafe { source_box.as_ref().copied() };
        if !crate::native::glue::copy_texture_region(this, d, [x, y, z], s, b) {
            crate::native::glue::dropped_op("CopyTextureRegion", d.resource, s.resource);
        }
    }
    let _ = (this, dst, x, y, z, src, source_box);
}

#[cfg(test)]
impl CopyLocation {
    /// A placed footprint in `resource` (tests).
    pub(crate) fn placed(resource: This, footprint: crate::resource::PlacedFootprint) -> Self {
        Self { resource, kind: 1, footprint }
    }
    /// Subresource 0 of `resource` (tests).
    pub(crate) fn whole(resource: This) -> Self {
        Self { resource, kind: 0, footprint: crate::resource::PlacedFootprint::new(0, 0, 0, 0, 0) }
    }
}

#[cfg(target_os = "macos")]
impl CopyLocation {
    /// Subresource `index` of `resource` (the index shares the footprint's first dword).
    pub(crate) fn sub(resource: This, index: u32) -> Self {
        let footprint = crate::resource::PlacedFootprint { offset: index.into(), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 };
        Self { resource, kind: 0, footprint }
    }
}

/// Texture read backs since the last frame-rate line: how many, bytes
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static READ_BACKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// (texture, buffer) pairs read back so far, each logged once (diagnostics).
#[cfg(feature = "diagnostics")]
static READ_BACK_PAIRS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(target_os = "macos")]
    if !crate::native::glue::resolve(this, dst, dst_sub, src, src_sub) {
        crate::native::glue::dropped_op("ResolveSubresource", dst, src);
    }
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

pub(crate) use baremetal_backend::resources::ClearRect as Rect;

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the title passes four floats (null is tolerated).
        if let Some(&color) = unsafe { color.as_ref() }
            && let Some(rects) = title_items(rects, count, CLEAR_REFUSED)
        {
            crate::native::glue::clear_rtv(this, handle, color, rects);
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
/// The title calls this with the depth in `xmm3` (Windows x64); the arm64 host reads it through the
/// method's signature ([`method_sigs`]).
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    clear_dsv_impl(this, handle, flags, depth, stencil, count, rects);
}

/// See [`crate::object::list_slots`].
pub(crate) fn list_slots() -> Vec<(usize, usize)> {
    METHODS.iter().chain(&MORE_METHODS).map(|&(slot, f)| (slot, f as usize)).collect()
}

/// See [`crate::object::method_sigs`].
pub(crate) fn method_sigs() -> Vec<(usize, &'static str)> {
    // `clear_dsv(this, handle, flags, depth, stencil, count, rects)`.
    vec![(clear_dsv as *const () as usize, "iiifbii>v")]
}

fn clear_dsv_impl(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(target_os = "macos")]
    {
        let _ = rects;
        // Dropped in `glue::clear_dsv`: the native host has no partial depth clear (#17).
        if count != 0 && flags & 3 != 0 {
            crate::native::dropped_work::DEPTH_RECT_CLEARS
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        crate::native::glue::clear_dsv(this, handle, flags, depth, stencil, count);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (`copy_mapped`:
/// an unmapped source page reads as zeros). Ranges that overlap are moved
/// with `memmove`, which the kernel's copy does not promise to do, once
/// both are known to be committed, as work that writes the destination.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(target_os = "macos")]
    if dst != 0 && src != 0 {
        crate::native::glue::copy_memory(this, dst, src, len);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX` flag `USE_THREAD_DIMENSIONS` (GDK reference, `D3D12XBOX_DISPATCH_FLAGS`): the
/// counts are threads, not groups, so the last group in a dimension is partial.
const DISPATCH_THREADS: u32 = 0x20;
/// `DispatchX` flag `W32` (same reference): the program runs in 32-lane waves, which its own
/// header says too.
const DISPATCH_WAVE32: u32 = 0x8000;

/// `BAREMETAL_TRACE_DISPATCH_FLAGS=1`: the flags of dispatches are logged,
/// each value once, so one the host does not honour shows.
pub(crate) fn trace_dispatch_flags() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_DISPATCH_FLAGS").is_some())
}

/// Whether a dispatch with these `DispatchX` flags gives thread counts.
fn thread_counts(flags: u32) -> bool {
    flags & DISPATCH_THREADS != 0
}

/// Under [`trace_dispatch_flags`]: the first `DispatchX` with each flags
/// value, and its bits the host does not know.
fn trace_dispatch_x(flags: u32, counts: [u32; 3]) {
    static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    if !trace_dispatch_flags() {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&flags) {
        seen.push(flags);
        let unknown = flags & !(DISPATCH_THREADS | DISPATCH_WAVE32);
        tracing::warn!(
            flags = format!("{flags:#x}"),
            unknown = format!("{unknown:#x}"),
            ?counts,
            "DispatchX: the first dispatch with these flags"
        );
    }
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags (the
/// ray-tracing builder dispatches this way). With [`DISPATCH_THREADS`] the
/// host runs whole groups, rounded up, of a translation whose threads past
/// the counts start with EXEC off (`native::glue::dispatch_threads`).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    trace_dispatch_x(flags, [x, y, z]);
    let threads = thread_counts(flags);
    #[cfg(target_os = "macos")]
    {
        count_dispatch();
        if threads {
            crate::native::glue::dispatch_threads(this, [x, y, z]);
        } else {
            crate::native::glue::dispatch(this, x, y, z);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (this, x, y, z, threads);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: query results are synthesized on the CPU, use host query samples when a title needs measured GPU results.
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table::new("allocator", f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(target_os = "macos")]
    crate::native::glue::set_pipeline(this, pipeline);
    #[cfg(not(target_os = "macos"))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`.
/// Guess (`docs/native-host-2.md`): console list slots `0x418` and `0x420`
/// order prior GPU work before subsequent dispatches, so on Metal (where
/// compute dispatches in a pass run concurrently up to a barrier) they record
/// a barrier.
extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    #[cfg(target_os = "macos")]
    {
        use baremetal_metal::frame_time::{self, Metric};
        if crate::native::pass_on() {
            crate::native::glue::pass_note_barrier(this, &format!("api=Sync kept=true flags={_flags:#x} control={_control:#x}"));
        }
        frame_time::count(Metric::BarrierSyncCalls, 1);
        crate::native::glue::barrier(this);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = this;
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(align))
    else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Memory [`allocate_upload`] hands out, zeroed, freed when the list is
/// reset. On Windows it lies in [4 GiB, 2^40), where translated shaders
/// find title memory by address (`crate::memory`; the console's GPU
/// addresses have 40 bits), and is a buffer of its own to the host copies
/// (`crate::shadow`), so its copy is exactly it.
struct Upload {
    /// The host's heap, when there are no graphics blocks (`resource::use_graphics_blocks`).
    block: Vec<u8>,
    /// A graphics block and the routine that frees it.
    graphics: Option<(*mut u8, crate::resource::GraphicsFree)>,
}

impl Upload {

    /// Graphics memory the native host's GPU reaches at the same address, else the host's heap.
    fn new(len: usize) -> Option<Upload> {
        if let Some((alloc, free)) = crate::resource::graphics_blocks() {
            let at = alloc(len, 16);
            if !at.is_null() {
                // SAFETY: a block of `len` bytes, reused, so zeroed here.
                unsafe { at.write_bytes(0, len) };
                return Some(Upload { block: Vec::new(), graphics: Some((at, free)) });
            }
        }
        let block = vec![0; len];
        if crate::native::silent::on() {
            // On the host heap the GPU reads this memory as zeros (#138).
            let at = block.as_ptr() as u64;
            crate::native::silent::note("upload", "list 0x4a0", 0, at, crate::native::silent::class(at, false));
        }
        Some(Upload { block, graphics: None })
    }

    fn start(&self) -> *mut u8 {
        match self.graphics {
            Some((at, _)) => at,
            None => self.block.as_ptr().cast_mut(),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        if let Some((at, free)) = self.graphics {
            free(at);
        }
    }
}

// SAFETY: plain memory, handed out once.
unsafe impl Send for Upload {}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth bounds, depth order and shading rate hints): any
/// arguments, nothing returned.
extern "system" fn ignored_state(_: This) {}

/// `DiscardResource(resource, region)`: whole-resource (`region == null`) marks the texture so the
/// next render-pass attachment load may use `MTLLoadAction::DontCare` (`BAREMETAL_DISCARD_DONTCARE`).
#[inline(never)]
extern "system" fn discard_resource(this: This, resource: This, region: *const u32) {
    #[cfg(target_os = "macos")]
    if region.is_null() && !resource.is_null() {
        crate::native::glue::with_list(this, |t, l| {
            if let Some(tex) = t.texture_of(resource as usize) {
                l.list.discard_resource(&tex);
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (this, resource, region);
}

/// On the native host: the calls it runs are recorded, the rest is ignored.
#[cfg(target_os = "macos")]
mod state {
    use super::{Rect, This};
    use crate::native::glue;

    /// `count` items at `items` (none when null or zero), or `None`: a refused count.
    fn items<'a, T>(items: *const T, count: u32) -> Option<&'a [T]> {
        super::title_items(items, count, "a draw state call with an implausible count")
    }

    pub(super) use super::native_mesh as dispatch_mesh;
    pub(super) use super::native_mesh_x as dispatch_mesh_x;

    /// `ClearUnorderedAccessViewUint(GPU handle, CPU handle, resource, values, rectangle
    /// count, rectangles)`: the view the title made at the CPU handle, cleared to the values.
    pub(super) extern "system" fn clear_unordered_uint(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const Rect,
    ) {
        // SAFETY: the title passes four values (null is tolerated).
        if let Some(&values) = unsafe { values.as_ref() }
            && let Some(rects) = items(rects, count)
        {
            crate::native::glue::clear_unordered(this, cpu, values, false, rects);
        }
    }

    /// `ClearUnorderedAccessViewFloat`, the same with four floats.
    pub(super) extern "system" fn clear_unordered_float(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const Rect,
    ) {
        // SAFETY: as above.
        if let Some(&values) = unsafe { values.as_ref() }
            && let Some(rects) = items(rects, count)
        {
            crate::native::glue::clear_unordered(this, cpu, values, true, rects);
        }
    }

    /// `(count, handles, one range, depth)`: with one range, the handles follow the first at the
    /// render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        if !super::plausible(count, "a render target call with an implausible count") {
            return;
        }
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).unwrap_or_default().to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        glue::targets(this, &handles, depth);
    }

    pub(super) extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        super::count_draw();
        glue::draw(this, vertices, instances, first, first_instance);
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        glue::draw_indexed(this, indices, instances, first, base, first_instance);
    }
    pub(super) extern "system" fn topology(this: This, topology: u32) {
        glue::topology(this, topology);
    }
    /// `D3D12_VIEWPORT`: top left, size, depth range.
    pub(super) extern "system" fn viewports(this: This, count: u32, viewports: *const [f32; 6]) {
        // Only the first is used: never more is read.
        glue::viewports(this, items(viewports, count.min(1)).and_then(|v| v.first().copied()));
    }
    /// `D3D12_RECT`: left, top, right, bottom.
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const [i32; 4]) {
        glue::scissors(this, items(rects, count.min(1)).and_then(|r| r.first().copied()));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        // SAFETY: the title passes four floats or null.
        glue::blend_factor(this, unsafe { factor.as_ref() }.copied());
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        glue::stencil_ref(this, reference);
    }
    /// `D3D12_INDEX_BUFFER_VIEW`: address, size, format (DXGI `R32_UINT` is 42).
    pub(super) extern "system" fn index_buffer(this: This, view: *const (u64, u32, u32)) {
        // SAFETY: the title passes a view or null.
        glue::index_buffer(
            this,
            unsafe { view.as_ref() }
                .filter(|v| v.0 != 0 && v.1 != 0)
                .map(|v| (v.0, v.1, v.2 == 42)),
        );
    }
    /// `D3D12_VERTEX_BUFFER_VIEW`: address, size, stride.
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const glue::VertexBufferView,
    ) {
        // D3D12 has 32 input slots. A null views pointer unbinds the requested range.
        let count = count.min(32u32.saturating_sub(start));
        if let Some(views) = items(views, count) {
            glue::vertex_buffers(this, start, count, views);
        }
    }

    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        glue::dispatch(this, x, y, z);
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        if let Some(heaps) = items(heaps, count) {
            glue::set_heaps(this, heaps);
        }
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        glue::root_table(this, true, slot, handle);
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        glue::root_table(this, false, slot, handle);
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        glue::root_constants(this, true, slot, offset, &[value]);
    }
    pub(super) extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
        glue::root_constants(this, false, slot, offset, &[value]);
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        if let Some(values) = items(values, count) {
            glue::root_constants(this, true, slot, offset, values);
        }
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        if let Some(values) = items(values, count) {
            glue::root_constants(this, false, slot, offset, values);
        }
    }
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        glue::root_view(this, true, slot, address);
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        glue::root_view(this, false, slot, address);
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(target_os = "macos"))]
mod state {
    use super::This;
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) extern "system" fn dispatch_mesh(_: This, _: u32, _: u32, _: u32) {}
    pub(super) extern "system" fn dispatch_mesh_x(_: This, _: u32, _: u64, _: u64, _: u64) {}
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as clear_unordered_float;
    pub(super) use super::ignored_state as clear_unordered_uint;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws counted on hosts without a graphics backend.
#[cfg(not(target_os = "macos"))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// Indirect executions dropped so far.
#[cfg(target_os = "macos")]
pub(crate) fn indirect_dropped() -> u64 {
    INDIRECT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(target_os = "macos")]
extern "system" fn native_mesh(this: This, x: u32, y: u32, z: u32) {
    count_draw();
    crate::native::glue::dispatch_mesh(this, [x, y, z], None);
}

/// What a `DispatchMeshX(x, flags, indirect, payload)` launches. From the GDK reference
/// (`docs/native-host.md`, "Indirect mesh dispatches"): every console mesh launch is
/// one-dimensional, `x` groups; flags 1 launches the bound pipeline's amplification stage
/// instead of its mesh stage; `indirect` is where an amplification launch WRITES its
/// `DISPATCH_MESH_X` records (a later `ExecuteIndirect` runs them) and is 0 for a mesh launch;
/// `payload` is where an amplification launch writes its payload, or where a mesh launch reads one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum MeshX {
    /// `x` groups of the mesh stage, nothing else.
    Mesh,
    /// The mesh stage with a payload the title wrote at that address.
    MeshWithPayload,
    /// The amplification stage, writing records and payloads for a later `ExecuteIndirect`.
    Amplification,
    /// Flags the reference does not name, or an argument address without an amplification launch.
    Malformed,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn mesh_x(flags: u64, indirect: u64, payload: u64) -> MeshX {
    const AMPLIFICATION: u64 = 1;
    match (flags, indirect, payload) {
        (AMPLIFICATION, _, _) => MeshX::Amplification,
        (0, 0, 0) => MeshX::Mesh,
        (0, 0, _) => MeshX::MeshWithPayload,
        _ => MeshX::Malformed,
    }
}

#[cfg(target_os = "macos")]
extern "system" fn native_mesh_x(this: This, x: u32, flags: u64, indirect: u64, payload: u64) {
    count_draw();
    // The console payload ABI is not a D3D amplification shader. Never discard a payload
    // silently, read an amplification stage's output address as group counts, or reinterpret
    // unknown flags as ordinary group counts.
    let (why, short) = match mesh_x(flags, indirect, payload) {
        MeshX::Mesh => return crate::native::glue::dispatch_mesh(this, [x, 1, 1], None),
        MeshX::MeshWithPayload => ("a mesh dispatch with a console payload (DispatchMeshX payload address)", "NoPipeline (DispatchMeshX payload)"),
        MeshX::Amplification => ("an amplification launch (DispatchMeshX flags 1)", "NoPipeline (DispatchMeshX amplification)"),
        MeshX::Malformed => (
            "a DispatchMeshX with unknown flags, or an argument address and no amplification launch",
            "NoPipeline (DispatchMeshX flags)",
        ),
    };
    crate::kit::note("DispatchMeshX refused:", || format!("flags {flags:#x} payload {payload:#x} indirect {}", indirect != 0));
    crate::native::glue::warn_once(why);
    crate::native::glue::trace_mesh_refused_on(this, short);
    crate::native::glue::refuse_mesh(crate::native::title::MeshRefusal::NoPipeline, indirect != 0);
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`), and
/// on the native host as Metal indirect draws and dispatches that read the
/// records in title memory (`native::glue::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    // The call has no flags and a type-105 record is three counts: whether
    // the console takes them as threads anywhere is not known.
    if let [[105, words @ ..]] = args
        && trace_dispatch_flags()
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(?words, "an indirect dispatch of type 105 runs its counts as group counts"));
    }
    if crate::signature::command(stride, args).is_none() {
        let types: Vec<u32> = args.iter().map(|a| a[0]).collect();
        crate::kit::note("indirect signature not run:", || format!("stride {stride} argument types {types:?}"));
    }
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    // A count buffer (D3D12 runs min(count, max) records) is read on the GPU too: each record
    // past it is turned into one that does nothing first (`baremetal_metal` gates them).
    #[cfg(target_os = "macos")]
    if let (Some(command), Some(address), true) = (
        crate::signature::command(stride, args),
        address,
        count.is_null() || counter.is_some(),
    ) {
        ran = crate::native::glue::execute_indirect(this, command, stride, max, address, counter);
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_os = "macos")]
    crate::native::glue::trace_reason("an indirect execution of a signature the host does not run");
    #[cfg(target_os = "macos")]
    if crate::native::glue::tracing_targets() {
        crate::native::glue::trace_drop_pipe(format!("indirect {args:?} under {:?}", bound_pipeline(this)), 1);
    }
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            bound = ?bound_pipeline(this),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// The shaders of the pipeline list `this` has bound (native host), for the drop warning.
#[cfg(target_os = "macos")]
fn bound_pipeline(this: This) -> Option<Vec<String>> {
    let p = crate::native::glue::with_list(this, |_, l| l.pipeline)?;
    crate::pipeline::native_stages(p as This).map(|(s, g)| {
        let mut v: Vec<String> = s.iter().map(|(st, sh)| format!("{st} {}", sh.hash)).collect();
        v.push(format!("graphics state: {}", g.is_some()));
        v
    })
}

#[cfg(not(target_os = "macos"))]
fn bound_pipeline(_: This) -> Option<Vec<String>> {
    None
}

static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(target_os = "macos"))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct BarrierGroup {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct TextureBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    subresources: [u32; 6],
    flags: u32,
}

#[cfg(target_os = "macos")]
const _: () = assert!(size_of::<BarrierGroup>() == 16);
#[cfg(target_os = "macos")]
const _: () = assert!(size_of::<TextureBarrier>() == 64);

/// `Barrier` as the pass trace writes it: each group's kind (`global`, `texture`, `buffer`) and
/// each barrier's sync and access before and after (texture: layouts too) and resource, and
/// whether the host orders on it.
#[cfg(target_os = "macos")]
fn describe_groups(groups: &[BarrierGroup], orders: bool) -> String {
    let mut out = format!("api=Barrier kept={orders} g=[");
    for g in groups {
        let (name, stride) = match g.kind {
            0 => ("global", 16),
            1 => ("texture", 64),
            2 => ("buffer", 40),
            _ => ("other", 0),
        };
        out.push_str(&format!("{name}:{}{{", g.count));
        let listed = stride != 0 && !g.barriers.is_null() && g.count <= MAX_TITLE_ITEMS;
        for i in 0..if listed { g.count as usize } else { 0 } {
            // SAFETY: the title passes `g.count` barriers of the group's size; each starts with
            // four u32 (sync and access before and after), a texture's layouts follow them, and
            // a buffer's or texture's resource is at 16 or 24.
            let (w, layouts, res) = unsafe {
                let b = g.barriers.add(i * stride);
                let w: [u32; 4] = std::ptr::read_unaligned(b.cast());
                let (layouts, res) = match g.kind {
                    1 => (Some(std::ptr::read_unaligned(b.add(16).cast::<[u32; 2]>())), std::ptr::read_unaligned(b.add(24).cast::<usize>())),
                    2 => (None, std::ptr::read_unaligned(b.add(16).cast::<usize>())),
                    _ => (None, 0),
                };
                (w, layouts, res)
            };
            out.push_str(&format!("s{:#x}>{:#x} a{:#x}>{:#x}", w[0], w[1], w[2], w[3]));
            if let Some([before, after]) = layouts {
                out.push_str(&format!(" l{before:#x}>{after:#x}"));
            }
            out.push_str(&format!(" {res:#x};"));
        }
        out.push_str("} ");
    }
    out.push(']');
    out
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct GlobalBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

#[cfg(target_os = "macos")]
const _: () = assert!(size_of::<GlobalBarrier>() == 16);

#[cfg(all(target_os = "macos", test))]
#[inline]
fn global_barriers_order(gbs: &[GlobalBarrier]) -> bool {
    gbs.iter()
        .any(|g| enhanced_access_orders(g.sync_before, g.sync_after, g.access_before, g.access_after))
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferBarrierHeader {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: usize,
    offset: u64,
    size: u64,
}

#[cfg(target_os = "macos")]
const _: () = assert!(size_of::<BufferBarrierHeader>() == 40);

/// Pure read-only `D3D12_BARRIER_ACCESS` bits (excludes `COMMON = 0`, `NO_ACCESS`, and all writes).
#[cfg(target_os = "macos")]
const READ_ONLY_BARRIER_ACCESS: u32 = 0x1 | 0x2 | 0x4 | 0x40 | 0x80 | 0x200 | 0x400 | 0x1000 | 0x4000 | 0x1_0000;

/// Strictly non-compute `D3D12_BARRIER_SYNC` bits: graphics (`DRAW = 0x2`, `INDEX_INPUT = 0x4`,
/// `VERTEX_SHADING = 0x8`, `PIXEL_SHADING = 0x10`, `DEPTH_STENCIL = 0x20`, `RENDER_TARGET = 0x40`)
/// and blit/resolve (`COPY = 0x200`, `RESOLVE = 0x400`).
///
/// Excludes `ALL = 0x1`, `COMPUTE_SHADING = 0x80`, `RAYTRACING = 0x100`,
/// `EXECUTE_INDIRECT = 0x800`, `ALL_SHADING = 0x1000`, `NON_PIXEL_SHADING = 0x2000`,
/// `EMIT_RAYTRACING_... = 0x4000`, `CLEAR_UNORDERED_ACCESS_VIEW = 0x8000`,
/// `BUILD/COPY_RAYTRACING_AS`, `SPLIT = 0x8000_0000`, and every unknown bit (fail closed).
#[cfg(target_os = "macos")]
const NON_COMPUTE_BARRIER_SYNC: u32 = 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x200 | 0x400;

/// Returns `true` when an enhanced barrier entry requires GPU ordering on Metal.
///
/// Only strictly pure read-to-read transitions (both sides non-zero subsets of read-only access
/// bits, excluding `COMMON = 0`, `NO_ACCESS`, and every write access), layout/discard-only
/// `sync_before == 0 && sync_after == 0`, or `SYNC_NONE` with no prior writes (`NO_ACCESS` or
/// pure read) are elided. Write-release barriers (`sync_before != 0`, `sync_after == 0` with
/// non-read `access_before`) keep ordering so caches flush before cross-queue signals/readbacks.
#[cfg(target_os = "macos")]
#[inline]
fn enhanced_access_orders(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> bool {
    const NO_ACCESS: u32 = 0x8000_0000;
    let pure_read = |a: u32| a != 0 && (a & !READ_ONLY_BARRIER_ACCESS) == 0;
    if sync_before == 0 && sync_after == 0 {
        return false;
    }
    if (sync_before == 0 || sync_after == 0)
        && (access_before == NO_ACCESS || pure_read(access_before))
    {
        return false;
    }
    !(pure_read(access_before) && pure_read(access_after))
}

/// Returns `true` when BOTH `sync_before` and `sync_after` include a compute-capable (or unknown)
/// stage, so the barrier may order two consecutive compute dispatches inside one compute pass.
/// Returns `false` when either side is strictly non-compute graphics/copy stages.
#[cfg(target_os = "macos")]
#[inline]
fn enhanced_sync_orders_compute(sync_before: u32, sync_after: u32) -> bool {
    (sync_before & !NON_COMPUTE_BARRIER_SYNC) != 0
        && (sync_after & !NON_COMPUTE_BARRIER_SYNC) != 0
}

#[cfg(target_os = "macos")]
#[inline]
fn buffer_barrier_va_interval(base: u64, len: u64, offset: u64, size: u64) -> Option<(u64, u64)> {
    if base == 0 || len == 0 || offset >= len {
        return None;
    }
    let avail = len - offset;
    let eff_len = if size == u64::MAX { avail } else { size.min(avail) };
    if eff_len == 0 {
        return None;
    }
    let start = base.checked_add(offset)?;
    let end = start.checked_add(eff_len)?;
    Some((start, end))
}

#[cfg(target_os = "macos")]
#[inline]
fn resolve_buffer_barrier_interval(b: &BufferBarrierHeader) -> Option<(u64, u64)> {
    let res = b.resource as This;
    if res.is_null() || !crate::resource::is_resource(res) {
        return None;
    }
    let (ptr, len) = crate::resource::buffer_bytes(res)?;
    buffer_barrier_va_interval(ptr as u64, len, b.offset, b.size)
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    #[cfg(target_os = "macos")]
    if count > 0 && !_groups.is_null() {
        use crate::native::list::MAX_BUFFER_BARRIER_TARGETS;
        use baremetal_metal::frame_time::{self, Metric};
        frame_time::count(Metric::BarrierEnhancedCalls, 1);
        const GLOBAL_GROUP: u32 = 0;
        const TEXTURE_GROUP: u32 = 1;
        const BUFFER_GROUP: u32 = 2;
        const LAYOUT_UNDEFINED: u32 = u32::MAX;
        const FLAG_DISCARD: u32 = 0x1;
        // The title passes `count` 16-byte barrier groups. Refused: a full barrier instead.
        let Some(groups) = title_items(_groups.cast::<BarrierGroup>(), count, BARRIERS_REFUSED)
        else {
            crate::native::glue::barrier(this);
            return;
        };
        let ownership = crate::native::textures::barrier_ownership();
        let mut compute_full_orders = false;
        let mut compute_buf_orders = false;
        let mut non_compute_orders = false;
        let mut has_aliasing = false;
        let mut targets = [(0u64, 0u64); MAX_BUFFER_BARRIER_TARGETS];
        let mut target_count = 0usize;
        let mut targets_exact = true;
        for g in groups {
            if g.count == 0 || g.barriers.is_null() {
                continue;
            }
            match g.kind {
                GLOBAL_GROUP => {
                    let Some(gbs) = title_items(g.barriers.cast::<GlobalBarrier>(), g.count, BARRIERS_REFUSED)
                    else {
                        compute_full_orders = true;
                        continue;
                    };
                    for gb in gbs {
                        if enhanced_access_orders(
                            gb.sync_before,
                            gb.sync_after,
                            gb.access_before,
                            gb.access_after,
                        ) {
                            if enhanced_sync_orders_compute(gb.sync_before, gb.sync_after) {
                                compute_full_orders = true;
                            } else {
                                non_compute_orders = true;
                            }
                        }
                    }
                }
                BUFFER_GROUP => {
                    let Some(bbs) = title_items(g.barriers.cast::<[u8; 40]>(), g.count, BARRIERS_REFUSED)
                    else {
                        compute_full_orders = true;
                        continue;
                    };
                    for raw in bbs {
                        // SAFETY: `raw` holds 40 bytes of `D3D12_BUFFER_BARRIER` with arbitrary alignment.
                        let b = unsafe {
                            std::ptr::read_unaligned(raw.as_ptr().cast::<BufferBarrierHeader>())
                        };
                        if !enhanced_access_orders(
                            b.sync_before,
                            b.sync_after,
                            b.access_before,
                            b.access_after,
                        ) {
                            continue;
                        }
                        if enhanced_sync_orders_compute(b.sync_before, b.sync_after) {
                            compute_buf_orders = true;
                            if targets_exact {
                                match resolve_buffer_barrier_interval(&b) {
                                    Some(interval) if target_count < MAX_BUFFER_BARRIER_TARGETS => {
                                        targets[target_count] = interval;
                                        target_count += 1;
                                    }
                                    _ => {
                                        targets_exact = false;
                                    }
                                }
                            }
                        } else {
                            non_compute_orders = true;
                        }
                    }
                }
                TEXTURE_GROUP => {
                    // Its entries unread when refused: ordered on all of them.
                    let Some(tbs) = title_items(g.barriers.cast::<TextureBarrier>(), g.count, BARRIERS_REFUSED)
                    else {
                        compute_full_orders = true;
                        continue;
                    };
                    for tb in tbs {
                        if (tb.flags & FLAG_DISCARD) != 0 {
                            has_aliasing = true;
                        }
                        if tb.sync_before != 0 && (tb.flags & FLAG_DISCARD) != 0 {
                            compute_full_orders = true;
                        } else if enhanced_access_orders(
                            tb.sync_before,
                            tb.sync_after,
                            tb.access_before,
                            tb.access_after,
                        ) {
                            if enhanced_sync_orders_compute(tb.sync_before, tb.sync_after) {
                                compute_full_orders = true;
                            } else {
                                non_compute_orders = true;
                            }
                        }
                        if ownership && (tb.layout_before == LAYOUT_UNDEFINED || (tb.flags & FLAG_DISCARD) != 0) {
                            crate::native::glue::barrier_gpu_owned(tb.resource);
                        }
                    }
                }
                _ => compute_full_orders = true,
            }
        }
        let orders = compute_full_orders || compute_buf_orders || non_compute_orders;
        if crate::native::pass_on() {
            crate::native::glue::pass_note_barrier(this, &describe_groups(groups, orders));
        }
        if has_aliasing {
            crate::native::glue::with_list(this, |_, l| l.list.note_aliasing_barrier());
        }
        if compute_full_orders {
            crate::native::glue::barrier(this);
        } else if compute_buf_orders {
            if targets_exact && target_count > 0 {
                crate::native::glue::barrier_buffers_targeted(this, &targets[..target_count]);
            } else {
                crate::native::glue::barrier_buffers(this);
            }
            if non_compute_orders {
                crate::native::glue::non_compute_barrier(this);
            }
        } else if non_compute_orders {
            crate::native::glue::non_compute_barrier(this);
        }
    }
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}
pub(crate) extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    // shortcut: native timestamps are sampled while recording, use calibrated Metal counter samples for GPU completion timing.
    if crate::native::glue::write_value(this, address, what.value(), bytes) {
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, ignored_state as *const ()),             // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait32 as *const ()),                    // 0x238 (newer 0x248)
    (72, wait64 as *const ()),                    // 0x240 (newer 0x250)
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 12] = [
    (53, state::clear_unordered_uint as *const ()), // 0x1a8
    (54, state::clear_unordered_float as *const ()), // 0x1b0
    (55, discard_resource as *const ()),            // 0x1b8 DiscardResource
    (28, query_mark as *const ()),                  // 0xe0 BeginQuery
    (29, query_mark as *const ()),                  // 0xe8 EndQuery
    (30, resolve_queries as *const ()),             // 0xf0
    (78, dispatch_x as *const ()),                  // 0x270
    (98, state::dispatch_mesh_x as *const ()),      // 0x310
    (99, driver_hint as *const ()),                 // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). The GDK reference (#40) names the
/// two: InsertGpuMarker and InsertTimingMarker, after EndEvent; its 2026.10 list table is this
/// newer layout, and every slot bound here has the method it names there. Inferred first from
/// the title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

extern "system" fn sample_mask_x(_this: This, _mask: u64) {
    #[cfg(target_os = "macos")]
    crate::native::glue::sample_mask(_this, _mask);
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused: the GDK reference's
/// OMSetSampleMaskX, a quad sample mask.
/// Guess: in the 2026.10 reference Barrier is 0x488 and AllocateFromCommandAllocatorX 0x498, one
/// slot before where the title calls them (0x490, 0x4a0). So the title's layout has one method
/// more between OMSetSampleMaskX (0x470) and Barrier, and its OMSetFrontAndBackStencilRef would
/// be 0x498 (not bound: a call to it logs as a missing method).
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table::new("list", list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table::new("list", list_table(true));

#[cfg(test)]
mod layout_tests {
    /// The offsets the console's inline code uses (the kit's command-list class).
    #[test]
    fn the_inline_state_sits_where_the_console_keeps_it() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(super::List, cpu_state), 0x140);
        assert_eq!(offset_of!(super::List, graphics_root_headers), 0x144);
        assert_eq!(offset_of!(super::List, compute_root_headers), 0x344);
        assert_eq!(offset_of!(super::List, pipeline_shadow), 0x544);
        assert_eq!(offset_of!(super::List, newer), 0x564);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tracing::{Event, Metadata, Subscriber, span};

    /// A list's upload memory is a graphics block when the runtime gives them: the native host's
    /// GPU reads it at its CPU address (the ray-tracing structure builder's geometry descriptions;
    /// from the host heap they lay above 2^40, where it read zeros). Zeroed, and given back with
    /// the upload.
    #[test]
    fn upload_memory_is_a_graphics_block_and_is_zeroed() {
        use std::sync::Mutex;
        static HANDED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        // A block with its length in the 16 bytes before it, dirty, as a reused one is.
        fn alloc(len: usize, _align: usize) -> *mut u8 {
            let layout = std::alloc::Layout::from_size_align(len + 16, 16).unwrap();
            // SAFETY: a non-zero layout.
            let at = unsafe { std::alloc::alloc(layout) };
            // SAFETY: `len + 16` bytes.
            unsafe {
                at.cast::<usize>().write(len);
                at.add(16).write_bytes(0xAB, len);
            }
            HANDED.lock().unwrap().push(at as usize + 16);
            // SAFETY: inside the block.
            unsafe { at.add(16) }
        }
        fn free(at: *mut u8) {
            FREED.lock().unwrap().push(at as usize);
            // SAFETY: as `alloc` made it.
            unsafe {
                let start = at.sub(16);
                let len = start.cast::<usize>().read();
                std::alloc::dealloc(start, std::alloc::Layout::from_size_align(len + 16, 16).unwrap());
            }
        }
        // Whether `at` was pushed to `list` after its first `mark` entries. The allocator hands
        // a freed block straight back, so an address can be there already from earlier.
        fn since(list: &Mutex<Vec<usize>>, mark: usize, at: usize) -> bool {
            list.lock().unwrap()[mark..].contains(&at)
        }
        let len = |list: &Mutex<Vec<usize>>| list.lock().unwrap().len();
        crate::resource::use_graphics_blocks(alloc, free);
        let handed = len(&HANDED);
        let upload = Upload::new(100).unwrap();
        let at = upload.start();
        assert!(since(&HANDED, handed, at as usize), "not a graphics block: {at:p}");
        // SAFETY: 100 bytes of the upload.
        assert!(unsafe { std::slice::from_raw_parts(at, 100) }.iter().all(|&b| b == 0));
        let freed = len(&FREED);
        drop(upload);
        assert!(since(&FREED, freed, at as usize), "given back with the upload");
        // A list's reset gives it to the allocator it recorded with, whose reset frees it.
        let kept = Upload::new(64).unwrap();
        let at = kept.start() as usize;
        let freed = len(&FREED);
        give_to_allocator(0x1234_5000, vec![kept]);
        assert!(!since(&FREED, freed, at), "freed at the list's reset");
        allocator_frees(0x1234_5000);
        assert!(since(&FREED, freed, at), "kept past the allocator's reset");
    }

    /// A count past any plausible array is refused, not read (#19).
    #[test]
    fn implausible_title_counts_are_refused_not_read() {
        let items = vec![0u8; MAX_TITLE_ITEMS as usize];
        let len = |s: Option<&[u8]>| s.map(<[u8]>::len);
        assert_eq!(len(title_items(std::ptr::null(), u32::MAX, "test")), Some(0));
        assert_eq!(len(title_items(items.as_ptr(), MAX_TITLE_ITEMS, "test")), Some(items.len()));
        assert_eq!(len(title_items(items.as_ptr(), MAX_TITLE_ITEMS + 1, "test")), None);
        // A barrier group that claims u32::MAX barriers, and a call that claims u32::MAX groups:
        // without the bound, each walks off its array.
        #[cfg(target_os = "macos")]
        {
            let groups = [BarrierGroup { kind: 1, count: u32::MAX, barriers: items.as_ptr() }];
            barrier_groups(std::ptr::null(), 1, groups.as_ptr().cast());
            barrier_groups(std::ptr::null(), u32::MAX, groups.as_ptr().cast());
            assert_eq!(barrier(std::ptr::null(), u32::MAX, items.as_ptr().cast()), 0);
        }
    }

    #[test]
    fn dispatch_x_flags_say_when_the_counts_are_threads() {
        // The ray-tracing node writers' flags, with and without the 32-lane wave bit.
        assert!(thread_counts(0x20));
        assert!(thread_counts(0x8020));
        assert!(!thread_counts(0));
        assert!(!thread_counts(0x8000));
    }

    /// The GDK reference's `DispatchMeshX` launches (#40): flags 1 is an amplification launch
    /// whose argument address is an output, and a mesh launch has no argument address.
    #[test]
    fn dispatch_mesh_x_launches_follow_the_reference() {
        assert_eq!(mesh_x(0, 0, 0), MeshX::Mesh);
        assert_eq!(mesh_x(0, 0, 0x1_0000), MeshX::MeshWithPayload);
        assert_eq!(mesh_x(1, 0x2_0000, 0x3_0000), MeshX::Amplification);
        assert_eq!(mesh_x(1, 0, 0), MeshX::Amplification);
        // An argument address on a mesh launch is not records to read.
        assert_eq!(mesh_x(0, 0x2_0000, 0), MeshX::Malformed);
        assert_eq!(mesh_x(2, 0, 0), MeshX::Malformed);
    }

    /// Exercise the title-facing ABI and real descriptor lookup.
    #[cfg(target_os = "macos")]
    #[test]
    fn native_dsv_clear_rejects_rectangles_and_unrepresented_views() {
        if baremetal_metal::msc::converter_for_test().is_none() {
            return;
        }
        use crate::resource::{HeapProperties, ResourceDesc, create_committed};
        let null = std::ptr::null();
        let heap = [1u32, 0, 0, 0, 0];
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[0], &mut list), S_OK);
        let mut storage = [0u64; 14];
        let handle = storage.as_mut_ptr() as u64;
        let rect = Rect { left: 1, top: 1, right: 2, bottom: 2 };
        let release = |o| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        // Resource dimension, height, samples, mips, DSV dimension, full-clear support.
        for (dimension, height, samples, mips, view_dimension, supported) in [
            (3u64, 16, 1, 2, 3, true),
            (2, 1, 1, 2, 1, true),
            (3, 16, 4, 1, 5, false),
        ] {
            // Public D3D12_RESOURCE_DESC ABI: one layer, D32_FLOAT_S8X24_UINT,
            // ALLOW_DEPTH_STENCIL. Multisampled resources have just one mip.
            let desc = [dimension, 0, 16, height | (1 << 32) | (mips << 48),
                20 | (samples << 32), 0, 2];
            let mut resource = null;
            assert_eq!(create_committed(null, heap.as_ptr().cast::<HeapProperties>(), 0,
                desc.as_ptr().cast::<ResourceDesc>(), 0x10, null.cast(),
                &PAGEABLE_IIDS[0], &mut resource), S_OK);
            for flags in [1, 2, 3] {
                for (view, count, rectangles, expected) in [
                    (Some([20, view_dimension, 0, 0, 0, 0]), 1, &rect as *const Rect, false),
                    (Some([20, view_dimension, 0, 0, 0, 0]), 1, null.cast(), false),
                    (Some([20, view_dimension, 0, 1, 0, 0]), 0, null.cast(), supported),
                    (Some([20, view_dimension + 1, 0, 0, 1, 1]), 0, null.cast(), false),
                    (Some([20, 0, 0, 0, 0, 0]), 0, null.cast(), false),
                    (Some([20, view_dimension, 0, 0, 0, 0]), 0, &rect as *const Rect, supported),
                    (None, 0, null.cast(), supported),
                ] {
                    crate::native::glue::with_list(list, |_, l| l.list.reset()).expect("Metal device");
                    crate::descriptor::create_dsv(null, resource,
                        view.as_ref().map_or(null.cast(), std::ptr::from_ref), handle);
                    clear_dsv(list, handle, flags, 0.25, 173, count, rectangles);
                    let recorded = crate::native::glue::with_list(list, |_, l| !l.list.is_empty()).unwrap();
                    assert_eq!(recorded, expected, "dimension={dimension}, samples={samples}, flags={flags}, view={view:?}, count={count}");
                }
            }
            release(resource);
        }
        release(list);
        release(allocator);
    }

    /// A rectangle depth clear is still dropped, and counted for the gate (#17).
    #[cfg(target_os = "macos")]
    #[test]
    fn a_dropped_rectangle_depth_clear_is_counted() {
        let clears = &crate::native::dropped_work::DEPTH_RECT_CLEARS;
        let rect = Rect {
            left: 1,
            top: 1,
            right: 2,
            bottom: 2,
        };
        let before = clears.load(Ordering::Relaxed);
        // No list nor view: the rectangles alone have it dropped before either is looked up.
        clear_dsv(std::ptr::null(), 0, 1, 0.25, 0, 1, &rect);
        assert_eq!(clears.load(Ordering::Relaxed), before + 1);
        // Neither plane asked: nothing to clear, so nothing dropped.
        clear_dsv(std::ptr::null(), 0, 0, 0.25, 0, 1, &rect);
        assert_eq!(clears.load(Ordering::Relaxed), before + 1);
    }

    struct PipelineBinds(Arc<AtomicUsize>);

    impl Subscriber for PipelineBinds {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "baremetal_gpu::pipeline"
                && metadata.fields().field("pipeline").is_some()
                && metadata.fields().field("frame").is_some()
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            unreachable!()
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            if self.enabled(event.metadata()) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn lists_bind_the_initial_pipeline_on_creation() {
        use crate::pipeline::{ComputeHead, create_compute};

        // A synthetic compute description matching the public ABI.
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let desc = ListDesc {
            kind: 0,
            flags: 0,
            nodes: 0,
            barrier_batch: 0,
        };
        let bytes = [0xa5, 0xb6, 0xc7];
        let compute = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let compute = std::ptr::from_ref(&compute).cast::<ComputeHead>();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let binds = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing::Dispatch::new(PipelineBinds(binds.clone()));

        tracing::dispatcher::with_default(&subscriber, || {
            for console in [false, true] {
                let create = |pipeline, out| {
                    if console {
                        create_list_x(null, &desc, allocator, pipeline, &LIST_IIDS[1], out)
                    } else {
                        create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[1], out)
                    }
                };
                let mut pipeline = null;
                let mut list = null;
                assert_eq!(
                    create_compute(null, compute, &PAGEABLE_IIDS[0], &mut pipeline),
                    S_OK
                );
                let before = binds.load(Ordering::Relaxed);

                assert_eq!(create(null, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before);
                assert_eq!(release(list), 0);

                assert_eq!(create(pipeline, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before + 1);
                assert_eq!(release(list), 0);
                assert_eq!(release(pipeline), 0);
            }
        });
        assert_eq!(release(allocator), 0);
    }

    /// List methods are traced and profiled as `list!<slot>`, apart from the device's.
    #[test]
    fn list_tables_are_named_list() {
        for table in [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS] {
            // SAFETY: a `Table`'s slots.
            assert_eq!(unsafe { crate::object::table_header(table.f.as_ptr()) }, (160, "list"));
        }
    }

    /// ClearUnorderedAccessViewUint/Float and DiscardResource come before
    /// the methods newer lists insert: the AMD upscaler calls them there.
    #[test]
    fn unordered_access_clears_have_the_same_slots_in_both_layouts() {
        for table in [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS] {
            assert_eq!(table.f[0x1a8 / 8], state::clear_unordered_uint as *const ());
            assert_eq!(
                table.f[0x1b0 / 8],
                state::clear_unordered_float as *const ()
            );
            assert_eq!(table.f[0x1b8 / 8], discard_resource as *const ());
        }
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, below 2^40 (where
        // shaders find title memory), gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        assert!(
            // SAFETY: the list is ours.
            unsafe { &(*list.cast::<List>()).uploads }
                .lock()
                .unwrap()
                .is_empty()
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn optional_legacy_barrier_elision_keeps_hazards_and_split_ends() {
        let read = Barrier { kind: 0, flags: 0, first: std::ptr::null(), second: 0x82u64 << 32, last: 0x200 };
        assert!(native_barrier_orders(&read, false));
        assert!(!native_barrier_orders(&read, true));
        for flags in [1, 2, 4] {
            assert_eq!(native_barrier_orders(&Barrier { flags, ..read }, true), flags != 1);
        }
        for state in [0, 4, 8, 0x10, 0x100, 0x400, 0x1000, 0x400000, 0x80000000] {
            assert!(native_barrier_orders(&Barrier { last: state, ..read }, true));
            assert!(native_barrier_orders(&Barrier { second: state << 32, ..read }, true));
        }
        assert!(native_barrier_orders(&Barrier { kind: 1, ..read }, true));
        assert!(native_barrier_orders(&UAV_BARRIER, true));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn legacy_buffer_only_barriers_narrow_to_buffer_barrier() {
        let buf_ptr = 0x1000usize as This;
        let tex_ptr = 0x2000usize as This;
        let is_buf = |p: This| p == buf_ptr;
        let read_tex = Barrier { kind: 0, flags: 0, first: tex_ptr, second: 0x80u64 << 32, last: 0x40 };
        let uav_buf = Barrier { kind: 2, flags: 0, first: buf_ptr, second: 0, last: 0 };
        let trans_buf = Barrier { kind: 0, flags: 0, first: buf_ptr, second: 0x8u64 << 32, last: 0x40 };
        let trans_tex = Barrier { kind: 0, flags: 0, first: tex_ptr, second: 0x8u64 << 32, last: 0x40 };
        let alias_buf = Barrier { kind: 1, flags: 0, first: buf_ptr, second: 0, last: 0 };

        // Pure buffer UAV + ignored READ->READ texture transition narrows to buffer barrier.
        assert!(legacy_barriers_buffer_only(&[uav_buf, read_tex], true, is_buf));
        assert!(legacy_barriers_buffer_only(&[trans_buf], true, is_buf));
        // Any ordering texture barrier, global UAV (null), or aliasing barrier stays full.
        assert!(!legacy_barriers_buffer_only(&[uav_buf, trans_tex], true, is_buf));
        assert!(!legacy_barriers_buffer_only(&[UAV_BARRIER], true, is_buf));
        assert!(!legacy_barriers_buffer_only(&[alias_buf], true, is_buf));
        // Pure READ->READ without any ordering barrier returns false.
        assert!(!legacy_barriers_buffer_only(&[read_tex], true, is_buf));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn legacy_barrier_counts_include_all_entries_in_mixed_calls() {
        let read = Barrier {
            kind: 0,
            second: 0x80u64 << 32,
            last: 0x200,
            ..UAV_BARRIER
        };
        let barriers = [
            UAV_BARRIER,
            read,
            Barrier { flags: 1, ..read },
            Barrier { flags: 2, ..read },
            Barrier { kind: 1, ..read },
            Barrier { kind: u32::MAX, ..read },
        ];
        assert_eq!(native_barrier_counts(&barriers, true), [[3, 1], [1, 1], [1, 1], [1, 1]]);
        assert_eq!(native_barrier_counts(&barriers, false), [[3, 2], [1, 1], [1, 1], [1, 1]]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn barriers_and_syncs_mark_the_native_list_while_discard_and_split_begin_do_not() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let cmds_len = || {
            crate::native::glue::with_list(list, |_, l| l.list.cmd_count()).expect("Metal device")
        };
        let reset_cmds = || {
            crate::native::glue::with_list(list, |_, l| l.list.reset()).expect("Metal device");
        };

        // Split-barrier BEGIN_ONLY does not order yet; UAV / transition completion does, and deduplicates.
        reset_cmds();
        let split_begin = Barrier { kind: 0, flags: 1, first: null, second: 0, last: 0 };
        barrier(list, 1, &split_begin);
        assert_eq!(cmds_len(), 0);
        barrier(list, 1, &UAV_BARRIER);
        barrier(list, 1, &UAV_BARRIER);
        assert_eq!(cmds_len(), 1);

        // Enhanced barriers: `sync_before == 0` texture init does not order; `sync_before != 0` and buffer/global do.
        reset_cmds();
        let tex_init = TextureBarrier {
            sync_before: 0,
            sync_after: 4,
            access_before: 0,
            access_after: 2,
            layout_before: u32::MAX,
            layout_after: 1,
            resource: null,
            subresources: [0; 6],
            flags: 0,
        };
        let g_init = BarrierGroup { kind: 1, count: 1, barriers: (&raw const tex_init).cast() };
        barrier_groups(list, 1, (&raw const g_init).cast());
        assert_eq!(cmds_len(), 0);

        let tex_sync = TextureBarrier { sync_before: 8, ..tex_init };
        let g_sync = BarrierGroup { kind: 1, count: 1, barriers: (&raw const tex_sync).cast() };
        barrier_groups(list, 1, (&raw const g_sync).cast());
        assert_eq!(cmds_len(), 1);

        reset_cmds();
        let buf_init = [0u8; 40];
        let g_buf_init = BarrierGroup { kind: 2, count: 1, barriers: buf_init.as_ptr() };
        barrier_groups(list, 1, (&raw const g_buf_init).cast());
        assert_eq!(cmds_len(), 0);

        let mut buf_sync_none_after = [0u8; 40];
        buf_sync_none_after[..4].copy_from_slice(&8u32.to_le_bytes());
        let g_buf_none_after = BarrierGroup { kind: 2, count: 1, barriers: buf_sync_none_after.as_ptr() };
        barrier_groups(list, 1, (&raw const g_buf_none_after).cast());
        assert_eq!(cmds_len(), 0, "sync_after == 0 (SYNC_NONE) must not emit a barrier");

        let mut buf_sync = [0u8; 40];
        buf_sync[..4].copy_from_slice(&8u32.to_le_bytes());
        buf_sync[4..8].copy_from_slice(&8u32.to_le_bytes());
        let g_buf = BarrierGroup { kind: 2, count: 1, barriers: buf_sync.as_ptr() };
        barrier_groups(list, 1, (&raw const g_buf).cast());
        assert_eq!(cmds_len(), 1);

        // Console pipeline syncs (`0x418` / `0x420`) record a barrier.
        reset_cmds();
        sync(list, 1, 0, 0, 0);
        assert_eq!(cmds_len(), 1);

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// A barrier call refused for its count still orders (#19): its array is not read, and the
    /// full barrier it records instead needs nothing from the title. A buffer or global group's
    /// entries are never read, so its count is not checked.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_refused_barrier_call_still_records_a_full_barrier() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let recorded = |f: &dyn Fn()| {
            crate::native::glue::with_list(list, |_, l| l.list.reset()).expect("Metal device");
            f();
            crate::native::glue::with_list(list, |_, l| l.list.cmd_count()).expect("Metal device")
        };
        let items = [0u8; 64];
        let refused = IMPLAUSIBLE.load(Relaxed);
        assert_eq!(recorded(&|| assert_eq!(barrier(list, u32::MAX, items.as_ptr().cast()), 0)), 1);
        assert_eq!(recorded(&|| barrier_groups(list, u32::MAX, items.as_ptr())), 1);
        let texture = BarrierGroup { kind: 1, count: u32::MAX, barriers: items.as_ptr() };
        assert_eq!(recorded(&|| barrier_groups(list, 1, (&raw const texture).cast())), 1);
        assert_eq!(IMPLAUSIBLE.load(Relaxed), refused + 3);
        let buffer = BarrierGroup { kind: 2, count: u32::MAX, barriers: items.as_ptr() };
        assert_eq!(recorded(&|| barrier_groups(list, 1, (&raw const buffer).cast())), 1);
        assert_eq!(IMPLAUSIBLE.load(Relaxed), refused + 4, "a buffer group's count is checked now that its entries are read");
        let global = BarrierGroup { kind: 0, count: u32::MAX, barriers: items.as_ptr() };
        assert_eq!(recorded(&|| barrier_groups(list, 1, (&raw const global).cast())), 1);
        assert_eq!(IMPLAUSIBLE.load(Relaxed), refused + 5, "a global group's count is checked now that its entries are read");
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// Teardown on `Release` must run only after the atomic `1 -> 0` decrement,
    /// never while `refs` is still live (otherwise a racing `AddRef` keeps a
    /// torn-down object alive).
    #[test]
    fn allocator_release_tears_down_only_after_last_ref_decrement() {
        use std::sync::atomic::{AtomicU32, Ordering};

        static SEEN_REFS: AtomicU32 = AtomicU32::new(u32::MAX);
        fn probe_free(at: *mut u8) {
            let allocator: This = at.cast();
            let current = crate::object::refs(allocator);
            SEEN_REFS.store(current, Ordering::SeqCst);
            if current != 0 {
                // The object is still alive: a concurrent `AddRef` keeps it
                // alive past the teardown that already freed its uploads.
                crate::object::add_ref(allocator);
            }
        }

        SEEN_REFS.store(u32::MAX, Ordering::SeqCst);
        let mut allocator = std::ptr::null();
        assert_eq!(
            create_allocator(std::ptr::null(), 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        give_to_allocator(
            allocator as usize,
            vec![Upload {
                block: Vec::new(),
                graphics: Some((allocator.cast_mut().cast(), probe_free)),
            }],
        );
        let release = slot::<extern "system" fn(This) -> u32>(allocator, 0x10);
        let remaining = release(allocator);
        let seen = SEEN_REFS.load(Ordering::SeqCst);
        if remaining > 0 {
            // Release the extra reference taken during the buggy teardown so the
            // allocator box is not leaked if the assertion below fails.
            assert_eq!(release(allocator), 0);
        }
        assert_eq!(
            seen, 0,
            "allocator teardown ran while refs was still {seen} (remaining after Release: {remaining})"
        );
        assert_eq!(remaining, 0);
    }

    /// Two threads concurrently releasing the last two references of a list or
    /// allocator must still run teardown once on the `1 -> 0` transition
    /// (neither skipping teardown when both observe `refs == 2`).
    #[test]
    fn concurrent_list_and_allocator_release_always_runs_teardown() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        static FREED: AtomicUsize = AtomicUsize::new(0);
        fn count_free(_: *mut u8) {
            FREED.fetch_add(1, Ordering::SeqCst);
        }

        const ROUNDS: usize = 500;
        let start = Barrier::new(2);
        let done = Barrier::new(2);
        let target = AtomicUsize::new(0);
        let worker_ret = AtomicU32::new(u32::MAX);
        let mut failure: Option<String> = None;

        std::thread::scope(|s| {
            s.spawn(|| loop {
                start.wait();
                let ptr = target.load(Ordering::Acquire);
                if ptr == 0 {
                    break;
                }
                let obj = ptr as This;
                let release = slot::<extern "system" fn(This) -> u32>(obj, 0x10);
                worker_ret.store(release(obj), Ordering::Release);
                done.wait();
            });

            for round in 0..ROUNDS {
                FREED.store(0, Ordering::SeqCst);
                let null = std::ptr::null();
                let mut allocator = null;
                assert_eq!(
                    create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
                    S_OK
                );
                let mut list = null;
                assert_eq!(
                    create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                    S_OK
                );
                // SAFETY: `list` is one of our lists.
                unsafe { &(*list.cast::<List>()).uploads }
                    .lock()
                    .unwrap()
                    .push(Upload {
                        block: Vec::new(),
                        graphics: Some((std::ptr::null_mut(), count_free)),
                    });
                assert_eq!(crate::object::add_ref(list), 2);
                assert_eq!(crate::object::add_ref(allocator), 2);

                // Race the final two `Release` calls on `list`.
                target.store(list as usize, Ordering::Release);
                let list_release_fn = slot::<extern "system" fn(This) -> u32>(list, 0x10);
                start.wait();
                let main_ret = list_release_fn(list);
                done.wait();
                let mut rets = [main_ret, worker_ret.load(Ordering::Acquire)];
                rets.sort_unstable();
                assert_eq!(rets, [0, 1]);
                let freed_after_list = FREED.load(Ordering::SeqCst);
                if freed_after_list != 0 {
                    // Clean up the allocator before failing.
                    let alloc_rel = slot::<extern "system" fn(This) -> u32>(allocator, 0x10);
                    assert_eq!(alloc_rel(allocator), 1);
                    assert_eq!(alloc_rel(allocator), 0);
                    failure = Some(format!(
                        "round {round}: list upload was dropped on list Release instead of handed to allocator (freed={freed_after_list})"
                    ));
                    break;
                }

                // Race the final two `Release` calls on `allocator`.
                target.store(allocator as usize, Ordering::Release);
                let alloc_release_fn = slot::<extern "system" fn(This) -> u32>(allocator, 0x10);
                start.wait();
                let main_ret = alloc_release_fn(allocator);
                done.wait();
                let mut rets = [main_ret, worker_ret.load(Ordering::Acquire)];
                rets.sort_unstable();
                assert_eq!(rets, [0, 1]);
                let freed_after_alloc = FREED.load(Ordering::SeqCst);
                if freed_after_alloc != 1 {
                    allocator_frees(allocator as usize);
                    failure = Some(format!(
                        "round {round}: allocator teardown was skipped on concurrent Release (freed={freed_after_alloc})"
                    ));
                    break;
                }
            }

            target.store(0, Ordering::Release);
            start.wait();
        });

        if let Some(msg) = failure {
            panic!("{msg}");
        }
    }

    /// The pass trace's `kind=title-barrier` line says which title barrier was called, on what,
    /// and whether the host kept it (#329: is there a barrier between two dispatches?).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_pass_trace_describes_each_title_barrier_and_whether_it_is_kept() {
        let uav = Barrier { kind: 2, flags: 0, first: std::ptr::null(), second: 0, last: 0 };
        let begin = Barrier { kind: 0, flags: 1, first: 0x1000 as This, second: 0x8 << 32, last: 0x800 };
        assert_eq!(
            describe_barriers(&[uav, begin], true),
            "api=ResourceBarrier kept=true b=[uav:f0:0x0 t0x8>0x800:f1:0x1000]"
        );
        let mut buffer = [0u8; 40];
        buffer[..16].copy_from_slice(&[0x10u32, 0x10, 0x8, 0x8].map(u32::to_le_bytes).concat());
        buffer[16..24].copy_from_slice(&0x2000usize.to_le_bytes());
        let global = [0u32, 0x10, 0, 0x8];
        let groups = [
            BarrierGroup { kind: 2, count: 1, barriers: buffer.as_ptr() },
            BarrierGroup { kind: 0, count: 1, barriers: global.as_ptr().cast() },
        ];
        assert_eq!(
            describe_groups(&groups, true),
            "api=Barrier kept=true g=[buffer:1{s0x10>0x10 a0x8>0x8 0x2000;} global:1{s0x0>0x10 a0x0>0x8 0x0;} ]"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn enhanced_access_orders_elides_only_pure_read_to_read_transitions() {
        const SRV: u32 = 0x80;
        const COPY_SRC: u32 = 0x400;
        const DSV_READ: u32 = 0x40;
        const UAV: u32 = 0x10;
        const RT: u32 = 0x8;
        const COPY_DST: u32 = 0x800;
        const COMMON: u32 = 0;
        const NO_ACCESS: u32 = 0x8000_0000;

        // Pure read -> read transitions, layout/discard-only SYNC_NONE->SYNC_NONE, and
        // SYNC_NONE with no prior writes (NO_ACCESS or pure read) need no Metal barrier.
        assert!(!enhanced_access_orders(0x10, 0x10, SRV, COPY_SRC));
        assert!(!enhanced_access_orders(0x10, 0x10, DSV_READ, SRV));
        assert!(!enhanced_access_orders(0, 0, UAV, SRV), "sync_before=0 && sync_after=0 is discard/layout only");
        assert!(!enhanced_access_orders(0, 0x10, NO_ACCESS, SRV), "acquire from NO_ACCESS never orders");
        assert!(!enhanced_access_orders(0x10, 0, SRV, NO_ACCESS), "release of pure read never orders");
        assert!(!enhanced_access_orders(0x10, 0, NO_ACCESS, COMMON), "release of NO_ACCESS never orders");

        // Write-release barriers (sync_after=0 after a write/COMMON) must keep ordering so
        // caches flush before cross-queue signals/readbacks.
        assert!(enhanced_access_orders(0x10, 0, UAV, NO_ACCESS), "write-release sync_after=0 must order");
        assert!(enhanced_access_orders(0x10, 0, RT, COMMON), "RT write-release sync_after=0 must order");
        assert!(enhanced_access_orders(0, 0x10, UAV, SRV), "sync_before=0 with UAV access_before fails closed");

        // RAW, WAR, WAW, COMMON, and NO_ACCESS with non-zero sync on both sides must keep ordering.
        assert!(enhanced_access_orders(0x10, 0x10, UAV, SRV), "RAW must order");
        assert!(enhanced_access_orders(0x10, 0x10, SRV, UAV), "WAR must order");
        assert!(enhanced_access_orders(0x10, 0x10, RT, COPY_DST), "WAW must order");
        assert!(enhanced_access_orders(0x10, 0x10, COMMON, SRV), "COMMON before must order");
        assert!(enhanced_access_orders(0x10, 0x10, SRV, COMMON), "COMMON after must order");
        assert!(enhanced_access_orders(0x10, 0x10, NO_ACCESS, SRV), "NO_ACCESS must order");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn global_barriers_order_narrows_sync_none_and_pure_read_to_read() {
        const SRV: u32 = 0x80;
        const COPY_SRC: u32 = 0x400;
        const DSV_READ: u32 = 0x40;
        const UAV: u32 = 0x10;
        const COMMON: u32 = 0;
        const NO_ACCESS: u32 = 0x8000_0000;
        let gb = |sync_before, sync_after, access_before, access_after| GlobalBarrier {
            sync_before,
            sync_after,
            access_before,
            access_after,
        };

        assert!(!global_barriers_order(&[]));
        assert!(
            !global_barriers_order(&[gb(0, 0, UAV, SRV)]),
            "sync_before == 0 && sync_after == 0 discard/layout global barrier must not force full_orders"
        );
        assert!(
            !global_barriers_order(&[gb(0, 0x10, NO_ACCESS, SRV)]),
            "acquire from NO_ACCESS global barrier must not force full_orders"
        );
        assert!(
            !global_barriers_order(&[gb(0x10, 0, SRV, NO_ACCESS)]),
            "pure-read release global barrier must not force full_orders"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0, UAV, NO_ACCESS)]),
            "write-release sync_after == 0 global barrier must keep full_orders"
        );
        assert!(
            !global_barriers_order(&[gb(0x10, 0x10, SRV, COPY_SRC), gb(0x10, 0x10, DSV_READ, SRV)]),
            "pure read-to-read global barriers must not force full_orders"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0x10, SRV, COPY_SRC), gb(0x10, 0x10, UAV, SRV)]),
            "RAW global barrier must keep full_orders"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0x10, SRV, UAV)]),
            "WAR global barrier must keep full_orders"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0x10, UAV, UAV)]),
            "WAW global barrier must keep full_orders"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0x10, COMMON, SRV)]),
            "COMMON access global barrier must fail closed"
        );
        assert!(
            global_barriers_order(&[gb(0x10, 0x10, NO_ACCESS, SRV)]),
            "NO_ACCESS global barrier must fail closed"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn enhanced_sync_orders_compute_distinguishes_non_compute_from_compute_stages() {
        const ALL: u32 = 0x1;
        const DRAW: u32 = 0x2;
        const VERTEX_SHADING: u32 = 0x8;
        const PIXEL_SHADING: u32 = 0x10;
        const DEPTH_STENCIL: u32 = 0x20;
        const RENDER_TARGET: u32 = 0x40;
        const COMPUTE_SHADING: u32 = 0x80;
        const RAYTRACING: u32 = 0x100;
        const COPY: u32 = 0x200;
        const RESOLVE: u32 = 0x400;
        const EXECUTE_INDIRECT: u32 = 0x800;
        const ALL_SHADING: u32 = 0x1000;
        const NON_PIXEL_SHADING: u32 = 0x2000;
        const CLEAR_UAV: u32 = 0x8000;
        const SPLIT: u32 = 0x8000_0000;

        // Non-compute on either side: must NOT order consecutive compute dispatches.
        assert!(!enhanced_sync_orders_compute(COMPUTE_SHADING, PIXEL_SHADING));
        assert!(!enhanced_sync_orders_compute(COMPUTE_SHADING, PIXEL_SHADING | RENDER_TARGET));
        assert!(!enhanced_sync_orders_compute(RENDER_TARGET, COMPUTE_SHADING));
        assert!(!enhanced_sync_orders_compute(DEPTH_STENCIL, COMPUTE_SHADING));
        assert!(!enhanced_sync_orders_compute(COPY, COMPUTE_SHADING));
        assert!(!enhanced_sync_orders_compute(COMPUTE_SHADING, COPY | RESOLVE));
        assert!(!enhanced_sync_orders_compute(VERTEX_SHADING, DRAW));

        // Compute-capable or unknown/fail-closed bits on BOTH sides: must keep compute ordering.
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(ALL, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING, ALL));
        assert!(enhanced_sync_orders_compute(ALL_SHADING, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(NON_PIXEL_SHADING, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING, EXECUTE_INDIRECT));
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING, CLEAR_UAV));
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING, RAYTRACING));
        assert!(enhanced_sync_orders_compute(SPLIT, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(COMPUTE_SHADING | PIXEL_SHADING, COMPUTE_SHADING));
        assert!(enhanced_sync_orders_compute(1 << 29, 1 << 29), "unknown sync bits must fail closed");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn buffer_barrier_va_interval_validates_bounds_and_whole_buffer_sentinel() {
        assert_eq!(
            buffer_barrier_va_interval(0x1000_0000, 0x4000, 0x100, u64::MAX),
            Some((0x1000_0100, 0x1000_4000))
        );
        assert_eq!(
            buffer_barrier_va_interval(0x1000_0000, 0x4000, 0x100, 0x200),
            Some((0x1000_0100, 0x1000_0300))
        );
        // Oversized length clamps to remaining buffer bytes.
        assert_eq!(
            buffer_barrier_va_interval(0x1000_0000, 0x4000, 0x3f00, 0x500),
            Some((0x1000_3f00, 0x1000_4000))
        );
        // Fail closed on invalid/empty/overflow inputs.
        assert_eq!(buffer_barrier_va_interval(0, 0x1000, 0, u64::MAX), None);
        assert_eq!(buffer_barrier_va_interval(0x1000, 0, 0, u64::MAX), None);
        assert_eq!(buffer_barrier_va_interval(0x1000, 0x100, 0x100, u64::MAX), None);
        assert_eq!(buffer_barrier_va_interval(0x1000, 0x100, 0, 0), None);
        assert_eq!(buffer_barrier_va_interval(u64::MAX - 8, 16, 0, u64::MAX), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn barrier_groups_records_non_compute_and_targeted_buffer_markers() {
        use crate::native::list::Cmd;
        const PIXEL_SHADING: u32 = 0x10;
        const RENDER_TARGET: u32 = 0x40;
        const COMPUTE_SHADING: u32 = 0x80;
        const UAV: u32 = 0x10;
        const SRV: u32 = 0x80;

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        if crate::native::glue::with_list(list, |_, _| ()).is_none() {
            let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            assert_eq!(release(list), 0);
            assert_eq!(release(allocator), 0);
            return;
        }
        let reset_cmds = || {
            crate::native::glue::with_list(list, |_, l| l.list.reset()).expect("Metal device");
        };
        let snapshot_cmds = || {
            crate::native::glue::with_list(list, |_, l| l.list.snapshot_cmds()).unwrap()
        };

        // 1. COMPUTE -> PIXEL_SHADING buffer barrier records ONLY NonComputeBarrier.
        reset_cmds();
        let non_comp = BufferBarrierHeader {
            sync_before: COMPUTE_SHADING,
            sync_after: PIXEL_SHADING,
            access_before: UAV,
            access_after: SRV,
            resource: 0,
            offset: 0,
            size: u64::MAX,
        };
        let g = BarrierGroup { kind: 2, count: 1, barriers: (&raw const non_comp).cast() };
        barrier_groups(list, 1, (&raw const g).cast());
        let cmds = snapshot_cmds();
        assert_eq!(cmds.len(), 1);
        assert!(matches!(cmds[0], Cmd::NonComputeBarrier));

        // 2. COMPUTE -> COMPUTE with null resource fails closed to wildcard BufferBarrier.
        reset_cmds();
        let comp_null = BufferBarrierHeader {
            sync_before: COMPUTE_SHADING,
            sync_after: COMPUTE_SHADING,
            access_before: UAV,
            access_after: SRV,
            resource: 0,
            offset: 0,
            size: u64::MAX,
        };
        let g = BarrierGroup { kind: 2, count: 1, barriers: (&raw const comp_null).cast() };
        barrier_groups(list, 1, (&raw const g).cast());
        let cmds = snapshot_cmds();
        assert_eq!(cmds.len(), 1);
        assert!(matches!(cmds[0], Cmd::BufferBarrier));

        // 3. COMPUTE -> COMPUTE with a real buffer resource records BufferBarrierTargeted with exact VA.
        let buf = crate::resource::test_buffer(4096);
        let (base_ptr, buf_len) = crate::resource::buffer_bytes(buf).expect("test_buffer is a buffer");
        assert_eq!(buf_len, 4096);
        let base = base_ptr as u64;

        reset_cmds();
        let comp_buf = BufferBarrierHeader {
            sync_before: COMPUTE_SHADING,
            sync_after: COMPUTE_SHADING,
            access_before: UAV,
            access_after: SRV,
            resource: buf as usize,
            offset: 256,
            size: 512,
        };
        let g = BarrierGroup { kind: 2, count: 1, barriers: (&raw const comp_buf).cast() };
        barrier_groups(list, 1, (&raw const g).cast());
        let cmds = snapshot_cmds();
        assert_eq!(cmds.len(), 1);
        match cmds[0] {
            Cmd::BufferBarrierTargeted { targets, count } => {
                assert_eq!(count, 1);
                assert_eq!(targets[0], (base + 256, base + 768));
            }
            _ => panic!("expected BufferBarrierTargeted"),
        }

        // 4. Mixed call (COMPUTE->COMPUTE buffer + COMPUTE->RENDER_TARGET texture) records BOTH
        //    BufferBarrierTargeted AND NonComputeBarrier.
        reset_cmds();
        let tex_non_comp = TextureBarrier {
            sync_before: COMPUTE_SHADING,
            sync_after: RENDER_TARGET,
            access_before: UAV,
            access_after: 0x8, // RENDER_TARGET
            layout_before: 1,
            layout_after: 2,
            resource: null,
            subresources: [0; 6],
            flags: 0,
        };
        let groups = [
            BarrierGroup { kind: 2, count: 1, barriers: (&raw const comp_buf).cast() },
            BarrierGroup { kind: 1, count: 1, barriers: (&raw const tex_non_comp).cast() },
        ];
        barrier_groups(list, groups.len() as u32, groups.as_ptr().cast());
        let cmds = snapshot_cmds();
        assert_eq!(cmds.len(), 2);
        assert!(matches!(cmds[0], Cmd::BufferBarrierTargeted { count: 1, .. }));
        assert!(matches!(cmds[1], Cmd::NonComputeBarrier));

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(buf), 0);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }
}
