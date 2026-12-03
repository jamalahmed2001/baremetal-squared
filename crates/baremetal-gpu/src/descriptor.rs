//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
// Also built for tests, which run where `host` cannot.
pub(crate) mod paged;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// A shader-visible heap in the title's memory, tracked: the title also
    /// copies descriptors into it itself, as bytes (`sync_heaps`).
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // Submissions held off while a view heap is made and filled
        // (`Host::quiet`), from before `pending` is taken: `mirror` waits
        // for that with `SHADER_HEAPS` read-held.
        let _quiet = (self.desc.kind == VIEWS_KIND)
            .then(|| crate::host::host()?.quiet())
            .flatten();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap. Read-locked by everything but making and dropping a
/// heap: title threads writing views (`mirror`) no longer wait for a
/// submission's heap sync or the views it makes (45-140 ms a frame in the
/// world); the host heaps serialize their slots themselves.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    #[cfg(feature = "diagnostics")]
    let waited = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MirrorWaitUs);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(waited);
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors what the title wrote into its shader-visible heaps without a
/// call: the title copies descriptors (our records) into its heap
/// as bytes, so only a change of its memory shows them. Each slot of a page
/// written since the last sync is made again if its record changed (in the
/// world 1,300-14,400 slots a frame, against a few hundred views made by
/// calls). Called before each submission: shaders take descriptors from the
/// heap at indices in their data, where a slot never mirrored reads nothing.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    // Held throughout: a heap is not dropped while its slots are made.
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        for (from, to) in written.take(start as usize, usize::MAX) {
            // By page: one with nothing mapped (the title unmaps heap pages
            // too) holds no records.
            let page_size = crate::watch::PAGE;
            for page in (from & !(page_size - 1)..to).step_by(page_size) {
                let (page, end) = (page.max(from), (page + page_size).min(to));
                if !crate::host::read_into(page as *const u8, &mut [0u8; 4]) {
                    continue;
                }
                let (first, last) = ((page as u64 - start) / step, (end as u64 - start).div_ceil(step));
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::SyncSlots,
                    last.min(u64::from(heap.desc.count)).saturating_sub(first),
                );
                host.sync_slots(first as u32, last.min(u64::from(heap.desc.count)) as u32, start, step);
            }
        }
    }
}

/// Makes the views of slots `slots` that were left null (textures the title
/// placed itself, textures given up) in every shader-visible view heap, now
/// that shaders read them (`crate::shadow::take_reads`), and stamps what
/// they view as used (`crate::resource::evict`).
#[cfg(windows)]
pub(crate) fn make_read(slots: &[u32]) {
    // The placed textures those slots view are made first, without the
    // heaps' lock, which every title thread writing a view waits on (making
    // a texture takes up to milliseconds; title threads waited 1-6 s a frame,
    // runs evict2, noevict1). They are never released, so they outlive it;
    // the lock is held only to look the slots up and to make the views.
    let placed: Vec<View> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
            .filter(|heap| heap.desc.kind == VIEWS_KIND)
            .filter_map(|heap| heap.host.get()?.as_ref().map(|host| (heap, host)))
            .flat_map(|(heap, host)| slots.iter().filter(|&&i| i < heap.desc.count).filter_map(|&i| host.unmade_placed(i)))
            .collect()
    };
    #[cfg(test)]
    tests::while_making(slots);
    // Several at a time (each a committed texture; hundreds in a new shot,
    // 7 % of the submitting thread when made one by one, run evict5).
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = host::placed_texture(&placed[i]);
    });
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
            host.mirror(i, start + u64::from(i) * u64::from(step), true);
            host.stamp_read(i);
        }
    }
}

/// The host textures (raw pointers) that slots `slots` of the
/// shader-visible view heaps view.
#[cfg(windows)]
pub(crate) fn read_textures(slots: &[u32]) -> std::collections::HashSet<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut textures = std::collections::HashSet::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            textures.extend(host.textures_at(slots));
        }
    }
    textures
}

/// Every shader-visible view heap's slots viewing one of the host textures
/// `textures` (raw pointers) are left null, made again when read
/// (`crate::resource::evict` gives those textures up).
#[cfg(windows)]
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            host.evict(textures);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap` while that
/// heap cannot be released; None if it is gone or has no host heap.
#[cfg(windows)]
pub(crate) fn with_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, which waits
    // for the lock we hold).
    let host = unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()?;
    Some(f(host))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
pub(crate) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The native clear command addresses mip 0 of a single-sampled 1D or 2D texture.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_base_view(&self) -> bool {
        self.described == 0 || (matches!(self.desc[1], 1 | 3) && self.desc[3] == 0)
    }

    /// The mip and array range named by a single-sampled depth attachment.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_subresource(
        &self,
        dimension: baremetal_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize, usize)> {
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d};
        if samples != 1 || !matches!(dimension, Tex1d | Tex2d) {
            return None;
        }
        if self.described == 0 {
            return Some((0, 0, 1));
        }
        let (mip, first, count) = match (dimension, self.desc) {
            (Tex1d, [_, 1, _, mip, ..]) | (Tex2d, [_, 3, _, mip, ..]) => (mip, 0, 1),
            (Tex1d, [_, 2, _, mip, first, count]) | (Tex2d, [_, 4, _, mip, first, count]) => (mip, first, count),
            _ => return None,
        };
        let available = layers.checked_sub(first)?;
        let count = if count == u32::MAX { available } else { count };
        (count > 0 && count <= available && (mip as usize) < mips)
            .then_some((mip as usize, first as usize, count as usize))
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn writable_dsv_planes(&self) -> u32 {
        if self.described == 0 { 3 } else { !self.desc[2] & 3 }
    }

    /// The format the view names (0: the resource's own).
    #[cfg(target_os = "macos")]
    pub(crate) fn format(&self) -> u32 {
        if self.described == 0 { 0 } else { self.desc[0] }
    }

    /// The mip and slice range a native color attachment can represent. A null description keeps
    /// the existing base attachment. Explicit views must select supported subresources.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_rtv_subresource(
        &self,
        dimension: baremetal_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize, usize)> {
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        if self.described == 0 {
            return Some((0, 0, 1));
        }
        if samples != 1 {
            return None;
        }
        let (mip, slice, count) = match self.desc {
            // D3D12_RTV_DIMENSION_TEXTURE1D / TEXTURE1DARRAY.
            [_, 2, mip, ..] if dimension == Tex1d => (mip, 0, 1),
            [_, 3, mip, slice, 1, _] if dimension == Tex1d => (mip, slice, 1),
            // TEXTURE2D / TEXTURE2DARRAY. The native attachment uses plane zero.
            [_, 4, mip, 0, ..] if dimension == Tex2d => (mip, 0, 1),
            [_, 5, mip, slice, 1, 0] if dimension == Tex2d => (mip, slice, 1),
            [_, 5, mip, slice, count, 0]
                if dimension == Tex2d && baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS) =>
            {
                let available = layers.checked_sub(slice)?;
                let count = if count == u32::MAX { available } else { count };
                if count == 0 || count > available {
                    return None;
                }
                (mip, slice, count)
            }
            // A 3D RTV based at mip 0 and W slice 0 keeps the existing base-plane attachment.
            [_, 8, 0, 0, size, _]
                if dimension == Tex3d && (size == u32::MAX || (1..=layers).contains(&size)) =>
            {
                (0, 0, 1)
            }
            _ => return None,
        };
        (slice < layers && (mip as usize) < mips).then_some((mip as usize, slice as usize, count as usize))
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        words[0] = crate::resource::pc_format(words[0]);
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

pub(crate) type Record = [u8; 12];
pub(crate) type PlacedShape = (bool, [u32; 14], [u32; 16]);

/// Every distinct view in use; a descriptor holds a 12-byte record (`[u32; 3]`),
/// which fits inside both 32-byte view slots and 16-byte sampler slots without
/// touching dword 3, so titles copying descriptors as bytes preserve it.
///
/// - `VIEW_TAG` (`[tag, index, generation]`): `Shader`, `Unordered`, `Sampler`,
///   `ConsoleSampler`, and >48-bit fallback views. A view of a resource lives as
///   long as the resource: when the title releases it, its entries are freed for
///   reuse under a new generation.
/// - `CBV_TAG_16` (`[tag | (addr_hi16 << 16), addr_lo, size]`): 48-bit
///   `View::Constant`, stored inline in the 12-byte record with no table entry
///   and no `VIEWS` lock.
/// - `PLACED_TAG_16` (`[tag | (addr_hi16 << 16), addr_lo, shape_index]`):
///   48-bit `View::Placed`, interned by its immutable shape (`d[10] = d[11] = 0`)
///   with the address kept inline in the record.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Reusable shapes for `View::Placed` (with `desc[10..=11]` zeroed).
    placed_shapes: Vec<PlacedShape>,
    placed_index: std::collections::BTreeMap<PlacedShape, u32>,
}

static VIEWS: std::sync::Mutex<Views> = std::sync::Mutex::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    placed_shapes: Vec::new(),
    placed_index: std::collections::BTreeMap::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
const CBV_TAG_16: u16 = u16::from_le_bytes(*b"vC");
const PLACED_TAG_16: u16 = u16::from_le_bytes(*b"vP");

#[cfg(target_os = "macos")]
pub(crate) fn is_view_record(record: Record) -> bool {
    &record[..4] == b"vVIE" || matches!(&record[..2], b"vC" | b"vP")
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

/// What [`record`] captured of a newly created view for the native host to realize before
/// mirroring it, without re-reading the descriptor slot (which the title may reuse as a staging
/// slot before a deferred queue is drained).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(crate) enum CreatedRealize {
    Nothing,
    Placed(u64, [u32; 14]),
    Object(usize),
}

#[cfg(target_os = "macos")]
pub(crate) fn view_realize(view: &View) -> CreatedRealize {
    match view {
        View::Placed(_, res, d) if res[0] > 1 => {
            CreatedRealize::Placed(u64::from(d[10]) | u64::from(d[11]) << 32, *res)
        }
        View::Shader(r, _) | View::Unordered(r, ..) => CreatedRealize::Object(*r),
        _ => CreatedRealize::Nothing,
    }
}

pub(crate) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    if crate::kit::on() {
        kit_view(&view);
    }
    #[cfg(target_os = "macos")]
    let realize = view_realize(&view);
    let words: [u32; 3] = match view {
        View::Constant(address, size) if address >> 48 == 0 => {
            [
                u32::from(CBV_TAG_16) | (((address >> 32) as u32) << 16),
                address as u32,
                size,
            ]
        }
        View::Placed(unordered, resource, mut desc) if desc[11] >> 16 == 0 => {
            let (addr_lo, addr_hi) = (desc[10], desc[11]);
            (desc[10], desc[11]) = (0, 0);
            let shape = (unordered, resource, desc);
            let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let shape_idx = match views.placed_index.get(&shape) {
                Some(&i) => i,
                None => {
                    let i = views.placed_shapes.len() as u32;
                    views.placed_shapes.push(shape);
                    views.placed_index.insert(shape, i);
                    i
                }
            };
            [u32::from(PLACED_TAG_16) | (addr_hi << 16), addr_lo, shape_idx]
        }
        view => {
            let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let i = match views.index.get(&view) {
                Some(&i) => i,
                None => {
                    let i = match views.free.pop() {
                        Some(i) => {
                            views.list[i as usize].0 = view.clone();
                            i
                        }
                        None => {
                            views.list.push((view.clone(), 1));
                            views.list.len() as u32 - 1
                        }
                    };
                    for r in view.resources().into_iter().filter(|&r| r != 0) {
                        views.by_resource.entry(r).or_default().push(i);
                    }
                    views.index.insert(view, i);
                    i
                }
            };
            let generation = views.list[i as usize].1;
            [VIEW_TAG, i, generation]
        }
    };
    // SAFETY: the handle is a descriptor slot, at least 12 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
    #[cfg(windows)]
    mirror(handle);
    #[cfg(target_os = "macos")]
    {
        let mut record = [0u8; 12];
        for (n, word) in words.iter().enumerate() {
            record[n * 4..][..4].copy_from_slice(&word.to_ne_bytes());
        }
        crate::native::glue::mirror_created(handle, record, realize);
    }
}

/// A shader-visible heap's descriptor memory: its start, whether it holds samplers, and its
/// descriptor count (`None` for other heap types).
#[cfg(target_os = "macos")]
pub(crate) fn span(this: This) -> Option<(u64, bool, usize)> {
    let h = heap(this);
    matches!(h.desc.kind, VIEWS_KIND | SAMPLERS).then(|| (h.start, h.samplers(), h.desc.count as usize))
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        views.list[i as usize].1 = generation.wrapping_add(1).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// `f` over the view table's entries, its count of free ones, and its placed shapes, under its
/// lock (the memory trace, `native::textures::memory_trace`).
#[cfg(target_os = "macos")]
pub(crate) fn with_views<R>(f: impl FnOnce(&[(View, u32)], usize, &[PlacedShape]) -> R) -> R {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    f(&views.list, views.free.len(), &views.placed_shapes)
}

fn record_words(record: Record) -> [u32; 3] {
    std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    })
}

fn decode_inline_cbv(record: Record) -> Option<View> {
    let w = record_words(record);
    (w[0] as u16 == CBV_TAG_16).then(|| {
        View::Constant(
            u64::from(w[1]) | (u64::from(w[0] >> 16) << 32),
            w[2],
        )
    })
}

/// The view of `words` (`[tag, ..]`) if it is current.
#[cfg(windows)]
pub(super) fn view_from_words(words: [u32; 3]) -> Option<View> {
    if words[0] == VIEW_TAG {
        let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let (view, current) = views.list.get(words[1] as usize)?;
        (*current == words[2]).then(|| view.clone())
    } else if words[0] as u16 == CBV_TAG_16 {
        Some(View::Constant(
            u64::from(words[1]) | (u64::from(words[0] >> 16) << 32),
            words[2],
        ))
    } else if words[0] as u16 == PLACED_TAG_16 {
        let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let &(unordered, resource, mut desc) = views.placed_shapes.get(words[2] as usize)?;
        (desc[10], desc[11]) = (words[1], words[0] >> 16);
        Some(View::Placed(unordered, resource, desc))
    } else {
        None
    }
}

/// For each record (`[tag, ..]`): whether it names a view that is current (one lock for them all).
#[cfg(windows)]
fn views_current(records: &[[u32; 3]]) -> Vec<bool> {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    records
        .iter()
        .map(|&[w0, w1, w2]| {
            if w0 == VIEW_TAG {
                views.list.get(w1 as usize).is_some_and(|(_, current)| *current == w2)
            } else if w0 as u16 == CBV_TAG_16 {
                true
            } else if w0 as u16 == PLACED_TAG_16 {
                (w2 as usize) < views.placed_shapes.len()
            } else {
                false
            }
        })
        .collect()
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const Record).read_unaligned() };
    view_record(record)
}

/// [`view`] without a copy of the view: `f` reads it in place, under the view table's lock, so
/// it must not record, forget or look up views itself. Inline CBVs do not lock `VIEWS`.
#[cfg(target_os = "macos")]
pub(crate) fn with_view<R>(handle: u64, f: impl FnOnce(Option<&View>) -> R) -> R {
    if handle == 0 {
        return f(None);
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const Record).read_unaligned() };
    if let Some(cbv) = decode_inline_cbv(record) {
        return f(Some(&cbv));
    }
    f(view_records().get(record).ok().as_deref())
}

/// The view table, locked: the views of many records (a bound table's) are read in place under
/// one lock. Held only to decode: dropped before anything that can record or forget a view.
pub(crate) struct ViewRecords(std::sync::MutexGuard<'static, Views>);

/// Why a record names no view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordError {
    /// Twelve zero bytes.
    Empty,
    /// Not a view record.
    Foreign,
    /// A record of a view whose resource was released since.
    Stale,
}

pub(crate) fn view_records() -> ViewRecords {
    #[cfg(test)]
    VIEW_LOCKS.with(|n| n.set(n.get() + 1));
    ViewRecords(VIEWS.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
thread_local! {
    /// Locks of the view table this thread took to decode records ([`view_records`]).
    pub(crate) static VIEW_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl ViewRecords {
    /// The view `record` names, if it is current.
    pub(crate) fn get(&self, record: Record) -> Result<std::borrow::Cow<'_, View>, RecordError> {
        let [w0, w1, w2] = record_words(record);
        if w0 == VIEW_TAG {
            let (view, current) = self.0.list.get(w1 as usize).ok_or(RecordError::Stale)?;
            if *current != w2 {
                return Err(RecordError::Stale);
            }
            Ok(std::borrow::Cow::Borrowed(view))
        } else if w0 as u16 == CBV_TAG_16 {
            Ok(std::borrow::Cow::Owned(View::Constant(
                u64::from(w1) | (u64::from(w0 >> 16) << 32),
                w2,
            )))
        } else if w0 as u16 == PLACED_TAG_16 {
            let &(unordered, resource, mut desc) =
                self.0.placed_shapes.get(w2 as usize).ok_or(RecordError::Stale)?;
            (desc[10], desc[11]) = (w1, w0 >> 16);
            Ok(std::borrow::Cow::Owned(View::Placed(unordered, resource, desc)))
        } else {
            Err(if record == [0; 12] {
                RecordError::Empty
            } else {
                RecordError::Foreign
            })
        }
    }
}

/// Decode the exact record already read by a native table scan. Re-reading the title's slot
/// here could pair a newer view with the older bytes saved in its mirror stamp.
pub(crate) fn view_record(record: Record) -> Option<View> {
    if let Some(cbv) = decode_inline_cbv(record) {
        return Some(cbv);
    }
    view_records().get(record).ok().map(std::borrow::Cow::into_owned)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// `BAREMETAL_TRACE_KIT`: a buffer view with the console's strided-typed flag (2), whose element
/// count the kit says is a byte offset there; a placed shader-resource view with an image format
/// (word 12) of its own.
fn kit_view(view: &View) {
    const BUFFER: u32 = 1;
    const STRIDED_TYPED: u32 = 2;
    // Format, first element, count, stride, flags.
    let srv = |d: &[u32]| (d[0], u64::from(d[4]) | u64::from(d[5]) << 32, d[6], d[7], d[8]);
    let uav = |d: &[u32]| (d[0], u64::from(d[2]) | u64::from(d[3]) << 32, d[4], d[5], d[8]);
    let buffer = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => Some(srv(d)),
        View::Placed(false, _, d) if d[1] == BUFFER => Some(srv(d)),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => Some(uav(d)),
        View::Placed(true, _, d) if d[1] == BUFFER => Some(uav(d)),
        _ => None,
    };
    if let Some((format, first, count, stride, flags)) = buffer
        && flags & STRIDED_TYPED != 0
    {
        let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        crate::kit::note("strided typed buffer view:", || {
            format!("uav {unordered} format {format} stride {stride} elements {count} first {first} flags {flags:#x}")
        });
    }
    if let View::Placed(false, _, d) = view
        && d[12] != 0
    {
        crate::kit::note("placed view image format:", || format!("format {} dimension {} image format {:#x}", d[0], d[1], d[12]));
    }
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    if let Some(range) = copy_range(count, dst, src, kind) {
        #[cfg(target_os = "macos")]
        if matches!(kind, VIEWS_KIND | SAMPLERS) {
            crate::native::glue::mirror_copied_ranges(&[range]);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = range;
    }
}

/// Copy title bytes immediately; callers batch native mirrors after all their ranges are copied.
fn copy_range(count: u32, dst: u64, src: u64, kind: u32) -> Option<(u64, u32, u64)> {
    let step = increment(kind).map(u64::from)?;
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return Some((dst, count, step));
    }
    None
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    let mut mirrored = Vec::new();
    'ranges: for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { break 'ranges };
                (to, room) = next;
            }
            let n = left.min(room);
            if let Some(range) = copy_range(n, to, from, kind) { mirrored.push(range); }
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
    #[cfg(target_os = "macos")]
    if matches!(kind, VIEWS_KIND | SAMPLERS) {
        crate::native::glue::mirror_copied_ranges(&mirrored);
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(target_os = "macos")]
    if visible {
        crate::native::glue::heap_created(start, desc.kind == SAMPLERS, desc.count as usize, !placed);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

/// A shader-visible view (or sampler) heap of `count` descriptors the heap allocates.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_heap(samplers: bool, count: u32) -> This {
    /// What newer titles pass: the description, then (no) memory of their own.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let extended = Extended(
        HeapDesc {
            kind: u32::from(samplers),
            count,
            flags: SHADER_VISIBLE,
            nodes: 0,
        },
        Placement {
            address: 0,
            size: 0,
        },
    );
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut out),
        crate::object::S_OK
    );
    out
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Heap>(this, |_| {
        #[cfg(target_os = "macos")]
        if let Some((start, ..)) = span(this) {
            crate::native::glue::heap_released(start);
        }
    })
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table::new("descriptor_heap", f)
};

/// A texture view's console image descriptor dwords 0-3 as far as its size
/// goes: width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the
/// view's first and last level (bits 12-15, 16-19) and the image type (bits
/// 28-31). `None` for buffers and samplers.
// shortcut: the format and tiling fields read 0 (no translated shader
// reads them: the shader refuses such reads where it can tell), the address
// is the view's in title memory, and the swizzle is the identity whatever
// the view's component mapping.
pub(crate) fn texture_words(view: &View) -> Option<[u32; 8]> {
    let (resource, desc, unordered, at) = match view {
        View::Shader(r, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            false,
            texture_memory(*r as crate::object::This)?,
        ),
        View::Unordered(r, _, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            true,
            texture_memory(*r as crate::object::This)?,
        ),
        View::Placed(unordered, resource, desc) if resource[0] != 1 => (
            *resource,
            desc[..10].try_into().ok(),
            *unordered,
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
        ),
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered, at))
}

/// A texture's title address: where the view's bytes are.
pub(crate) fn texture_memory(at: crate::object::This) -> Option<u64> {
    Some(crate::resource::texture_memory(at)?.0 as u64)
}

/// [`texture_words`] of a texture of resource description `resource` (as
/// words) at title address `at` through a view of description `desc` (none:
/// the resource's own).
pub(crate) fn image_words(
    resource: &[u32; 14],
    desc: Option<&[u32; 10]>,
    unordered: bool,
    at: u64,
) -> [u32; 8] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11].get(d[1] as usize).copied().unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                // In `D3D12_UNORDERED_ACCESS_VIEW_DESC`, `MipSlice` is at word 2 (`d[4]` holds
                // `ArraySize` / `WSize` / 0).
                (true, _) => (ty, d[2], 1),
                (false, _) => (ty, d[4], if d[5] == u32::MAX { mips.saturating_sub(d[4]) } else { d[5] }),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        at as u32,
        // A host encoding, not the console's word (see the translator's "View addresses"): bit 0
        // says the entry holds a texture, the address high starts one bit up, and bits 30-31 keep
        // the low two bits of the width less one, which the size queries read out of dword 1.
        ((at >> 32) as u32 & 0x7FFF) << 1 | 1 | (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
        // The array's fields (the translator's "View addresses"): a writable view's array
        // pitch, the last level relative to the first (MAX_MIP) and the tuning value 4.
        0,
        u32::from(unordered) | (count.max(1) - 1) << 4 | 4 << 20,
        0,
        0,
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(target_os = "macos")]
    #[test]
    fn native_rtv_preserves_base_3d_views_and_checks_explicit_shapes() {
        use super::{RTV_TAG, RtvRecord};
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        let explicit = |desc| RtvRecord {
            tag: RTV_TAG,
            described: 1,
            resource: std::ptr::null(),
            desc,
        };
        let whole_volume = explicit([28, 8, 0, 0, u32::MAX, 0]);
        assert_eq!(whole_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0, 1)));
        let base_volume = explicit([28, 8, 0, 0, 4, 0]);
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0, 1)));
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 3, 2, 1), None);
        let nonbase_volume = explicit([28, 8, 0, 1, 1, 0]);
        assert_eq!(nonbase_volume.native_rtv_subresource(Tex3d, 4, 2, 1), None);
        let array_1d = explicit([28, 3, 1, 1, 1, 0]);
        assert_eq!(array_1d.native_rtv_subresource(Tex1d, 2, 2, 1), Some((1, 1, 1)));
        assert_eq!(array_1d.native_rtv_subresource(Tex2d, 2, 2, 1), None);
        let texture_2d = explicit([28, 4, 1, 0, 0, 0]);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 1, 2, 4), None);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 2, 2, 1), Some((1, 0, 1)));
    }

    /// Work to run while `make_read` makes the textures of a read slot (the
    /// slot), outside the heaps' lock.
    pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(u32, Work)>> = std::sync::Mutex::new(None);

    /// The work [`WHILE_MAKING`] runs.
    pub(crate) type Work = Box<dyn FnOnce() + Send>;

    pub(crate) fn while_making(slots: &[u32]) {
        let mut hook = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if hook.as_ref().is_some_and(|(slot, _)| slots.contains(slot))
            && let Some((_, work)) = hook.take()
        {
            drop(hook);
            work();
        }
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// A record the title copies into its shader-visible heap as bytes (no
    /// call) is made on the host at the next sync, and only then.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        let memory = crate::watch::tests::pool(1);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // Our record, written where no heap sees it, then copied in.
            let mut elsewhere = [0u64; 2];
            let at = elsewhere.as_mut_ptr() as u64;
            create_sampler(std::ptr::null(), &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], at);
            let slot = memory as u64 + 5 * 16;
            // SAFETY: 16 bytes of each, ours; the heap's page is guarded
            // (our handler opens it).
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, slot as *mut u8, 16) };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5), "made at the sync");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Unregister the placed heap while its backing memory is still live.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);

        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
    }

    #[test]
    fn image_words_encode_uav_mip_slice_from_word_two() {
        let mut res2d = [0u32; 14];
        res2d[0] = 3; // TEXTURE2D
        res2d[4] = 64;
        res2d[6] = 64;
        res2d[7] = 6 | (7 << 16);

        // RWTexture2D: d[2] = MipSlice (3), d[3] = PlaneSlice (0), d[4] = 0.
        let mut uav2d = [0u32; 10];
        (uav2d[0], uav2d[1], uav2d[2]) = (28, 4, 3);
        let w2d = super::image_words(&res2d, Some(&uav2d), true, 0);
        assert_eq!(((w2d[3] >> 12) & 0xF, (w2d[3] >> 16) & 0xF), (3, 3));

        // RWTexture2DArray: d[2] = MipSlice (2), d[3] = FirstArraySlice (0), d[4] = ArraySize (6).
        let mut uav2d_arr = [0u32; 10];
        (uav2d_arr[0], uav2d_arr[1], uav2d_arr[2], uav2d_arr[4]) = (28, 5, 2, 6);
        let w_arr = super::image_words(&res2d, Some(&uav2d_arr), true, 0);
        assert_eq!(((w_arr[3] >> 12) & 0xF, (w_arr[3] >> 16) & 0xF), (2, 2));

        // RWTexture3D: d[2] = MipSlice (1), d[3] = FirstWSlice (0), d[4] = WSize (u32::MAX).
        let mut res3d = res2d;
        res3d[0] = 4; // TEXTURE3D
        let mut uav3d = [0u32; 10];
        (uav3d[0], uav3d[1], uav3d[2], uav3d[4]) = (28, 8, 1, u32::MAX);
        let w3d = super::image_words(&res3d, Some(&uav3d), true, 0);
        assert_eq!(((w3d[3] >> 12) & 0xF, (w3d[3] >> 16) & 0xF), (1, 1));
    }

    #[test]
    fn inline_cbv_uses_no_table_entries_and_no_view_lock() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8];
        let mut at = |i: usize| heap.as_mut_ptr() as u64 + 32 * i as u64;

        let cbvs = [
            (0x1_0000_1000u64, 256u32),
            (0x0000_7fff_dead_beefu64, 4096u32),
            (0u64, 64u32),
        ];
        for (i, &(addr, size)) in cbvs.iter().enumerate() {
            // SAFETY: `at(i)` points to an initialized 32-byte slot in `heap`.
            unsafe { *((at(i) + 12) as *mut u32) = 0xdead_0000 | i as u32 };
            create_cbv(null, &[addr as u32, (addr >> 32) as u32, size, 0], at(i));
            // SAFETY: `at(i) + 12` is dword 3 of the 32-byte slot in `heap`.
            let dword3 = unsafe { *((at(i) + 12) as *const u32) };
            assert_eq!(
                dword3,
                0xdead_0000 | i as u32,
                "create_cbv must not touch dword 3"
            );
        }

        {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                views
                    .list
                    .iter()
                    .filter(|(v, _)| matches!(v, View::Constant(a, s) if cbvs.contains(&(*a, *s))))
                    .count(),
                0,
                "48-bit CBVs must not be stored in VIEWS.list"
            );
        }

        let locks_before = VIEW_LOCKS.with(std::cell::Cell::get);
        for (i, &(addr, size)) in cbvs.iter().enumerate() {
            // SAFETY: `at(i) + 12` is dword 3 of the 32-byte slot in `heap`.
            unsafe { *((at(i) + 12) as *mut u32) = 0x3000_dead };
            assert_eq!(view(at(i)), Some(View::Constant(addr, size)));
            // SAFETY: `at(i)` points to an initialized 32-byte slot in `heap`, and `Record` is `[u8; 12]`.
            let rec = unsafe { *(at(i) as *const Record) };
            assert_eq!(view_record(rec), Some(View::Constant(addr, size)));
            #[cfg(target_os = "macos")]
            with_view(at(i), |v| assert_eq!(v, Some(&View::Constant(addr, size))));
        }
        assert_eq!(
            VIEW_LOCKS.with(std::cell::Cell::get),
            locks_before,
            "decoding inline CBVs must not lock VIEWS"
        );

        // Byte-copying the slot preserves the inline CBV.
        copy_simple(null, 1, at(3), at(1), 0);
        assert_eq!(view(at(3)), Some(View::Constant(cbvs[1].0, cbvs[1].1)));
        heap[0] = 0;
    }

    #[test]
    fn placed_views_intern_by_shape_not_address() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 5 * 8];
        let mut at = |i: usize| heap.as_mut_ptr() as u64 + 32 * i as u64;

        let mut res = [0u32; 14];
        res[0] = 1; // BUFFER
        res[4] = 0xdead_beef; // unique width so concurrent tests don't collide
        let mut desc = [0u32; 16];
        desc[0] = 28;
        desc[1] = 1;

        let addrs = [0x1_0000_1000u64, 0x2_0000_2000, 0x3_0000_3000, 0x4_0000_4000];
        for (i, &addr) in addrs.iter().enumerate() {
            let mut d = desc;
            (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
            // SAFETY: `at(i)` points to an initialized 32-byte slot in `heap`.
            unsafe { *((at(i) + 12) as *mut u32) = 0xbeef_0000 | i as u32 };
            create_placed_srv(null, &res, &d, at(i));
            // SAFETY: `at(i) + 12` is dword 3 of the 32-byte slot in `heap`.
            let dword3 = unsafe { *((at(i) + 12) as *const u32) };
            assert_eq!(
                dword3,
                0xbeef_0000 | i as u32,
                "create_placed_srv must not touch dword 3"
            );
        }

        {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                views.list.iter().filter(|(v, _)| matches!(v, View::Placed(_, r, _) if *r == res)).count(),
                0,
                "48-bit placed views must not be stored in VIEWS.list"
            );
            assert_eq!(
                views.placed_shapes.iter().filter(|(_, r, _)| *r == res).count(),
                1,
                "same shape with 4 addresses shares 1 placed_shapes entry"
            );
        }

        for (i, &addr) in addrs.iter().enumerate() {
            let mut want = desc;
            (want[10], want[11]) = (addr as u32, (addr >> 32) as u32);
            // SAFETY: `at(i) + 12` is dword 3 of the 32-byte slot in `heap`.
            unsafe { *((at(i) + 12) as *mut u32) = 0x3000_dead };
            assert_eq!(view(at(i)), Some(View::Placed(false, res, want)));
        }

        // Different shape (UAV instead of SRV) adds one more shape.
        let mut d_uav = desc;
        (d_uav[10], d_uav[11]) = (0x5000_5000, 5);
        create_placed_uav(null, &res, &d_uav, at(4));
        {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                views.placed_shapes.iter().filter(|(_, r, _)| *r == res).count(),
                2
            );
        }
        assert_eq!(view(at(4)), Some(View::Placed(true, res, d_uav)));
        heap[0] = 0;
    }

    #[test]
    fn non_48_bit_addresses_fall_back_to_view_table() {
        let null = std::ptr::null();
        let heap = [0u64; 2 * 8];
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;

        let addr = 0x7fff_dead_beef_0000u64;
        create_cbv(null, &[addr as u32, (addr >> 32) as u32, 4096, 0], at(0));
        assert_eq!(view(at(0)), Some(View::Constant(addr, 4096)));

        let mut res = [0u32; 14];
        res[0] = 1;
        res[4] = 0xcafe_babe;
        let mut desc = [0u32; 16];
        desc[0] = 28;
        desc[1] = 1;
        (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
        create_placed_srv(null, &res, &desc, at(1));
        assert_eq!(view(at(1)), Some(View::Placed(false, res, desc)));
    }
}
