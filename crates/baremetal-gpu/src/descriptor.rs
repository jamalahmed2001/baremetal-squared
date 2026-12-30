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
use baremetal_backend::guest_descriptor::VIEW_TAG;

// Also built for tests, which run where `host` cannot.
pub(crate) mod paged;
pub(crate) mod reclaim;
/// `BAREMETAL_VIEW_INLINE` gate (owns path name kept for the swarm plan).
#[path = "selective_isa.rs"]
mod selective_isa;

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

}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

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
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Buffer view decoded from an inline V# record.
    #[cfg(target_os = "macos")]
    DirectBuffer([u32; 4], bool),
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

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
/// shortcut: views without a resource object (constant buffers, memory
/// views, samplers) are kept for the run. Memory views and constant buffers
/// at moving addresses grow it without bound (#53); `reclaim` frees them
/// when no view heap names them, behind `BAREMETAL_VIEWS_RECLAIM`.
/// With `BAREMETAL_VIEW_INLINE`, fitting CBVs (and with `=all` placed SRV/UAV) are named whole in
/// the record instead ([`try_record_view_inline`]); other kinds stay here.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: baremetal_core::fast_hash::HashMap<View, u32>,
    /// Entries naming each resource.
    by_resource: baremetal_core::fast_hash::HashMap<usize, Vec<u32>>,
    free: Vec<u32>,
    reclaim: reclaim::Marks,
}

static VIEWS: std::sync::LazyLock<std::sync::Mutex<Views>> = std::sync::LazyLock::new(|| {
    std::sync::Mutex::new(Views {
        list: Vec::new(),
        index: Default::default(),
        by_resource: Default::default(),
        free: Vec::new(),
        reclaim: reclaim::Marks::new(),
    })
});

/// Kind bits in a record's generation word (WinMac `descriptor/inline.rs`).
const VIEW_INLINE_KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits.
const VIEW_INLINE_GENERATIONS: u32 = (1 << VIEW_INLINE_KIND_SHIFT) - 1;
/// Constant buffer view named whole in its record (no `VIEWS` entry).
const VIEW_INLINE_CONSTANT: u32 = 1;
/// Placed SRV/UAV/typed-buffer named whole (`BAREMETAL_VIEW_INLINE=all` only).
const VIEW_INLINE_PLACED: u32 = 2;
/// Bits of a constant view's address in the 62-bit payload.
const VIEW_INLINE_CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address (title memory below 1 TiB); the rest number its shape.
const VIEW_INLINE_PLACED_ADDRESS_BITS: u32 = 40;
const VIEW_INLINE_SHAPES: usize = 1 << (62 - VIEW_INLINE_PLACED_ADDRESS_BITS);

/// Views recorded whole in their slot (`try_record_view_inline`).
static VIEW_INLINE_RECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Resolves that still took the `VIEWS` lock (only counted when the switch is on).
static VIEW_LOCKED_RESOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Resolves satisfied from an inline record without needing table contents.
static VIEW_INLINE_RESOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A placed view without its address: unordered?, resource words, view words minus address.
type ViewInlineShape = (bool, [u32; 14], [u32; 14]);

const VIEW_INLINE_SHAPE_SLAB_SHIFT: usize = 10;
const VIEW_INLINE_SHAPE_SLAB_SIZE: usize = 1 << VIEW_INLINE_SHAPE_SLAB_SHIFT;
const VIEW_INLINE_SHAPE_SLAB_MASK: usize = VIEW_INLINE_SHAPE_SLAB_SIZE - 1;
const VIEW_INLINE_SHAPE_SLAB_COUNT: usize = VIEW_INLINE_SHAPES >> VIEW_INLINE_SHAPE_SLAB_SHIFT;
const VIEW_INLINE_SHAPE_SHARD_COUNT: usize = 64;

static VIEW_INLINE_SHAPE_SLABS: [std::sync::OnceLock<Box<[std::sync::OnceLock<ViewInlineShape>]>>;
    VIEW_INLINE_SHAPE_SLAB_COUNT] = [const { std::sync::OnceLock::new() }; VIEW_INLINE_SHAPE_SLAB_COUNT];
static VIEW_INLINE_SHAPE_NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[repr(align(64))]
struct ViewInlineShapeShard(std::sync::RwLock<baremetal_core::fast_hash::FxHashMap<ViewInlineShape, u32>>);

static VIEW_INLINE_SHAPE_SHARDS: std::sync::LazyLock<Box<[ViewInlineShapeShard]>> =
    std::sync::LazyLock::new(|| {
        (0..VIEW_INLINE_SHAPE_SHARD_COUNT)
            .map(|_| {
                ViewInlineShapeShard(std::sync::RwLock::new(baremetal_core::fast_hash::FxHashMap::default()))
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });

#[inline]
pub(crate) fn view_inline_recorded() -> u64 {
    VIEW_INLINE_RECORDED.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub(crate) fn view_locked_resolves() -> u64 {
    VIEW_LOCKED_RESOLVES.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub(crate) fn view_inline_resolves() -> u64 {
    VIEW_INLINE_RESOLVES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static VIEW_INLINE_FORCED: std::cell::Cell<Option<selective_isa::ViewInline>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn view_inline_forced() -> Option<selective_isa::ViewInline> {
    VIEW_INLINE_FORCED.with(std::cell::Cell::get)
}

/// Forces [`selective_isa::view_inline`] on this thread until the guard drops (unit tests).
#[cfg(test)]
fn force_view_inline(mode: selective_isa::ViewInline) -> impl Drop {
    struct Restore(Option<selective_isa::ViewInline>);
    impl Drop for Restore {
        fn drop(&mut self) {
            VIEW_INLINE_FORCED.with(|f| f.set(self.0));
        }
    }
    Restore(VIEW_INLINE_FORCED.with(|f| f.replace(Some(mode))))
}

#[inline]
fn view_inline_kind(generation: u32) -> u32 {
    generation >> VIEW_INLINE_KIND_SHIFT
}

#[inline]
fn view_inline_kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << VIEW_INLINE_KIND_SHIFT | (payload >> 32) as u32]
}

#[inline]
fn view_inline_payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & VIEW_INLINE_GENERATIONS) << 32 | u64::from(i)
}

/// Record words naming the constant buffer of `size` bytes at `address` whole; `None` if it
/// cannot fit (address past 47 bits, or a size of 16 KiB+ that is not a multiple of 256 / past 4 MiB).
fn view_inline_constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> VIEW_INLINE_CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(view_inline_kind_words(
        VIEW_INLINE_CONSTANT,
        code << VIEW_INLINE_CONSTANT_ADDRESS_BITS | address,
    ))
}

fn view_inline_constant_of(i: u32, generation: u32) -> View {
    let payload = view_inline_payload(i, generation);
    let code = (payload >> VIEW_INLINE_CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << VIEW_INLINE_CONSTANT_ADDRESS_BITS) - 1), size)
}

/// Canonical placed shape + address (padding / unread union tails cleared so stack garbage is one shape).
fn view_inline_shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (ViewInlineShape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let mut resource = *resource;
    if resource[0] == 1 {
        let (w_lo, w_hi) = (resource[4], resource[5]);
        resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = w_lo;
        resource[5] = w_hi;
    } else {
        (resource[1], resource[13]) = (0, 0);
    }
    rest[10..14].fill(0);
    if !unordered {
        rest[3] = 0;
        match rest[1] {
            1 | 3 | 10 => rest[9] = 0,
            2 | 8 | 9 => rest[7..10].fill(0),
            4 => rest[8..10].fill(0),
            5 => {}
            6 => rest[4..10].fill(0),
            7 | 11 => rest[6..10].fill(0),
            _ => {}
        }
    } else {
        match rest[1] {
            1 => rest[9] = 0,
            2 => rest[3..10].fill(0),
            3 | 8 => rest[5..10].fill(0),
            4 | 7 => rest[4..10].fill(0),
            5 => rest[6..10].fill(0),
            6 => rest[2..10].fill(0),
            _ => {}
        }
    }
    ((unordered, resource, rest), u64::from(desc[10]) | u64::from(desc[11]) << 32)
}

#[inline]
fn view_inline_shape_shard(shape: &ViewInlineShape) -> &'static ViewInlineShapeShard {
    use std::hash::{Hash, Hasher};
    let mut h = baremetal_core::fast_hash::FxHasher::default();
    shape.hash(&mut h);
    let x = h.finish();
    &VIEW_INLINE_SHAPE_SHARDS[((x ^ (x >> 32)) as usize) & (VIEW_INLINE_SHAPE_SHARD_COUNT - 1)]
}

#[inline]
fn view_inline_shape_get(id: usize) -> Option<&'static ViewInlineShape> {
    if id >= VIEW_INLINE_SHAPES {
        return None;
    }
    VIEW_INLINE_SHAPE_SLABS[id >> VIEW_INLINE_SHAPE_SLAB_SHIFT]
        .get()?
        .get(id & VIEW_INLINE_SHAPE_SLAB_MASK)?
        .get()
}

fn view_inline_claim_shape_id() -> Option<u32> {
    use std::sync::atomic::Ordering;
    let mut cur = VIEW_INLINE_SHAPE_NEXT.load(Ordering::Relaxed);
    loop {
        if cur as usize >= VIEW_INLINE_SHAPES {
            return None;
        }
        match VIEW_INLINE_SHAPE_NEXT.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(cur),
            Err(next) => cur = next,
        }
    }
}

fn view_inline_shape_number(shape: ViewInlineShape) -> Option<u32> {
    let shard = view_inline_shape_shard(&shape);
    if let Some(&at) = shard.0.read().unwrap_or_else(|e| e.into_inner()).get(&shape) {
        return Some(at);
    }
    let mut map = shard.0.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&at) = map.get(&shape) {
        return Some(at);
    }
    let at = view_inline_claim_shape_id()?;
    let id = at as usize;
    let slab = VIEW_INLINE_SHAPE_SLABS[id >> VIEW_INLINE_SHAPE_SLAB_SHIFT].get_or_init(|| {
        (0..VIEW_INLINE_SHAPE_SLAB_SIZE)
            .map(|_| std::sync::OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    let _ = slab[id & VIEW_INLINE_SHAPE_SLAB_MASK].set(shape);
    map.insert(shape, at);
    Some(at)
}

/// Record words naming `view` whole when the mode allows its kind and it fits; else `None` (table).
fn view_inline_words(view: &View, placed: bool) -> Option<[u32; 2]> {
    match view {
        View::Constant(address, size) => view_inline_constant_words(*address, *size),
        View::Placed(unordered, resource, desc) if placed => {
            let (shape, address) = view_inline_shape_of(*unordered, resource, desc);
            if address >> VIEW_INLINE_PLACED_ADDRESS_BITS != 0 {
                return None;
            }
            let shape = view_inline_shape_number(shape)?;
            Some(view_inline_kind_words(
                VIEW_INLINE_PLACED,
                u64::from(shape) << VIEW_INLINE_PLACED_ADDRESS_BITS | address,
            ))
        }
        _ => None,
    }
}

fn view_inline_placed_of(i: u32, generation: u32) -> Option<View> {
    let payload = view_inline_payload(i, generation);
    let address = payload & ((1 << VIEW_INLINE_PLACED_ADDRESS_BITS) - 1);
    let &(unordered, resource, rest) =
        view_inline_shape_get((payload >> VIEW_INLINE_PLACED_ADDRESS_BITS) as usize)?;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    Some(View::Placed(unordered, resource, desc))
}

/// The view a record names whole without the table, if it is an inline kind with a known shape.
#[inline]
pub(crate) fn view_inline_of_record(record: [u8; 12]) -> Option<View> {
    let [tag, i, generation] = std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    });
    if tag != VIEW_TAG {
        return None;
    }
    // Direct-guest sentinels use index u32::MAX / MAX-1; never collide with a packed address.
    #[cfg(target_os = "macos")]
    if i == DIRECT_GUEST_INDEX || i == DIRECT_GUEST_UAV_INDEX {
        return None;
    }
    let view = match view_inline_kind(generation) {
        VIEW_INLINE_CONSTANT => view_inline_constant_of(i, generation),
        VIEW_INLINE_PLACED => view_inline_placed_of(i, generation)?,
        _ => return None,
    };
    VIEW_INLINE_RESOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(view)
}

/// Next table generation, kept below the inline kind bits.
#[inline]
fn next_table_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1).max(1);
    if next <= VIEW_INLINE_GENERATIONS {
        next
    } else {
        1
    }
}

/// Names a fitting view whole in its record when `BAREMETAL_VIEW_INLINE` allows: no `VIEWS` lock.
/// Fail closed to the locked table path when the kind does not fit or the switch is off.
fn try_record_view_inline(handle: u64, view: &View, guest: bool) -> bool {
    #[cfg(not(target_os = "macos"))]
    let _ = guest;
    let mode = selective_isa::view_inline();
    if matches!(mode, selective_isa::ViewInline::Off) {
        return false;
    }
    let placed = matches!(mode, selective_isa::ViewInline::All);
    let Some([i, generation]) = view_inline_words(view, placed) else {
        return false;
    };
    let words = [VIEW_TAG, i, generation];
    #[cfg(target_os = "macos")]
    {
        let (sampler, vsharp) = guest_vsharp(view, guest);
        let realize = view_realize(view);
        write_slot_ordered(handle, words, guest, sampler, vsharp);
        let mut record = [0u8; 12];
        record[..4].copy_from_slice(&words[0].to_ne_bytes());
        record[4..8].copy_from_slice(&words[1].to_ne_bytes());
        record[8..12].copy_from_slice(&words[2].to_ne_bytes());
        crate::native::glue::mirror_created(handle, record, realize);
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe {
        (handle as *mut [u32; 3]).write_unaligned(words)
    };
    VIEW_INLINE_RECORDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

/// Sentinel index in bytes 4..8 of a 32-byte descriptor slot for a lock-free single-pool guest
/// buffer view that bypassed `VIEWS` and `DEFERRED`. The view table never grows to `u32::MAX - 1`
/// entries, so neither sentinel collides with a live view-table record.
#[cfg(target_os = "macos")]
pub(crate) const DIRECT_GUEST_INDEX: u32 = u32::MAX;

/// Sentinel index for a lock-free direct-guest placed buffer UAV (`View::Placed(true, res, _)`
/// with `res[0] == 1`). Distinguishes writable placed UAVs from read-only CBVs/SRVs so
/// `materialize_typed_buffers` creates writable `texture_buffer` views and `bake` skips UAVs.
#[cfg(target_os = "macos")]
pub(crate) const DIRECT_GUEST_UAV_INDEX: u32 = u32::MAX - 1;

/// The generation word (bytes 8..12) fingerprints the V# for record-level readers.
/// Its 32 bits are only a hint. A coherent mirror compares the full payload before reuse.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn direct_guest_gen(v: [u32; 4]) -> u32 {
    let mut bytes = [0u8; 16];
    for (i, w) in v.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    baremetal_backend::guest_descriptor::fnv32(&bytes)
}

#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn is_direct_guest_record(record: &[u8; 12]) -> bool {
    let tag = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
    let idx = u32::from_le_bytes([record[4], record[5], record[6], record[7]]);
    tag == VIEW_TAG && (idx == DIRECT_GUEST_INDEX || idx == DIRECT_GUEST_UAV_INDEX)
}

#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn is_direct_guest_uav_record(record: &[u8; 12]) -> bool {
    u32::from_le_bytes([record[0], record[1], record[2], record[3]]) == VIEW_TAG
        && u32::from_le_bytes([record[4], record[5], record[6], record[7]]) == DIRECT_GUEST_UAV_INDEX
}

/// Set when any shader-visible view heap exceeds `addr::fits(count)` so `host.guest_heap` is
/// false for that heap and direct-guest records cannot be used safely.
#[cfg(target_os = "macos")]
static HAS_NON_GUEST_VIEW_HEAP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Decodes a published direct buffer without reconstructing a D3D12 view description.
#[cfg(target_os = "macos")]
pub(crate) fn direct_guest_view(slot: &[u8; 32]) -> Option<View> {
    use baremetal_backend::guest_descriptor::{is_null_vsharp, valid_slot, vsharp_range};

    let record = slot[..12].try_into().ok()?;
    if !is_direct_guest_record(&record) || !valid_slot(slot) {
        return None;
    }
    let v = std::array::from_fn(|i| u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap()));
    let (addr, size, _) = vsharp_range(v);
    (is_null_vsharp(v) || (addr != 0 && size != 0 && u32::try_from(size).is_ok()))
        .then_some(View::DirectBuffer(v, is_direct_guest_uav_record(&record)))
}

#[cfg(target_os = "macos")]
fn read_direct_guest_view_at(handle: u64) -> Option<View> {
    let ptr = handle as *const [u8; 16];
    // Pair Acquire fence between header and payload reads with Release fence in
    // `try_record_direct_guest_in` so ARM64 never observes a torn header/V# pair.
    // SAFETY: `handle` is a 32-byte resource descriptor slot passed back by the title.
    let head = unsafe { ptr.read_volatile() };
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    // SAFETY: bytes 16..32 lie in the same 32-byte resource descriptor slot.
    let tail = unsafe { ptr.add(1).read_volatile() };
    let mut slot = [0u8; 32];
    slot[..16].copy_from_slice(&head);
    slot[16..].copy_from_slice(&tail);
    direct_guest_view(&slot)
}

/// Lock-free address hull covering every shader-visible view heap created so far.
/// Writes outside this hull target CPU-only staging heaps and need no direct-dirty notification.
#[cfg(target_os = "macos")]
static VIEW_HEAP_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
#[cfg(target_os = "macos")]
static VIEW_HEAP_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Monotonic count of views removed from [`VIEWS`] (by resource release or reclaim sweep),
/// incremented under the `VIEWS` lock before release so readers pairing with `Acquire` see any
/// invalidation before observing a freed ticket.
static FREED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn freed_views() -> u64 {
    FREED_VIEWS.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
pub(super) fn note_freed_views(n: u64) {
    if n > 0 {
        FREED_VIEWS.fetch_add(n, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn note_shader_visible_view_heap(start: u64, size: u64) {
    use std::sync::atomic::Ordering::Release;
    VIEW_HEAP_MIN.fetch_min(start, Release);
    VIEW_HEAP_MAX.fetch_max(start.saturating_add(size), Release);
}

#[cfg(target_os = "macos")]
const DIRECT_RING_LEN: usize = 32_768;
#[cfg(target_os = "macos")]
const DIRECT_RING_MASK: usize = DIRECT_RING_LEN - 1;

/// Lock-free bounded MPSC ring notifying `guest_descriptors` of lock-free single-pool buffer view
/// writes into shader-visible view heaps (so bindless / heap-indexed slots are discovered without
/// pushing a `DeferredOp` or acquiring `VIEWS`). Uses only Acquire/Release atomics (no `SeqCst`).
#[cfg(target_os = "macos")]
struct DirectGuestRing {
    head: std::sync::atomic::AtomicUsize,
    tail: std::sync::atomic::AtomicUsize,
    slots: Box<[std::sync::atomic::AtomicU64]>,
}

#[cfg(target_os = "macos")]
impl DirectGuestRing {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(DIRECT_RING_LEN);
        slots.resize_with(DIRECT_RING_LEN, || std::sync::atomic::AtomicU64::new(0));
        Self {
            head: std::sync::atomic::AtomicUsize::new(0),
            tail: std::sync::atomic::AtomicUsize::new(0),
            slots: slots.into_boxed_slice(),
        }
    }

    /// Enqueues `handle` if it lies within any shader-visible view heap's address hull.
    /// Returns `false` only if the ring is full, signaling the caller to fall back to `VIEWS`/`DEFERRED`.
    #[inline]
    fn push(&self, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if handle < VIEW_HEAP_MIN.load(Acquire) || handle >= VIEW_HEAP_MAX.load(Acquire) {
            return true;
        }
        self.push_unfiltered(handle)
    }

    #[inline]
    fn push_unfiltered(&self, handle: u64) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let mut tail = self.tail.load(Relaxed);
        loop {
            let head = self.head.load(Acquire);
            if tail.wrapping_sub(head) >= DIRECT_RING_LEN {
                return false;
            }
            match self.tail.compare_exchange_weak(tail, tail.wrapping_add(1), Relaxed, Relaxed) {
                Ok(_) => break,
                Err(actual) => tail = actual,
            }
        }
        self.slots[tail & DIRECT_RING_MASK].store(handle, Release);
        true
    }

    /// Drains all currently queued direct-guest handles on the single submit consumer thread.
    fn drain(&self, mut f: impl FnMut(u64)) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let mut head = self.head.load(Relaxed);
        let tail = self.tail.load(Acquire);
        if head == tail {
            return;
        }
        while head != tail {
            let slot = &self.slots[head & DIRECT_RING_MASK];
            let mut handle = slot.load(Acquire);
            if handle == 0 {
                // Producer reserved `head` and is one instruction away from storing `handle`.
                for _ in 0..64 {
                    std::hint::spin_loop();
                    handle = slot.load(Acquire);
                    if handle != 0 {
                        break;
                    }
                }
                while handle == 0 {
                    std::thread::yield_now();
                    handle = slot.load(Acquire);
                }
            }
            slot.store(0, Relaxed);
            head = head.wrapping_add(1);
            f(handle);
        }
        self.head.store(head, Release);
    }
}

#[cfg(target_os = "macos")]
static DIRECT_GUEST_RING: std::sync::LazyLock<DirectGuestRing> =
    std::sync::LazyLock::new(DirectGuestRing::new);

/// Drains handles written by the lock-free single-pool guest buffer fast path since the last call.
#[cfg(target_os = "macos")]
pub(crate) fn drain_direct_guest_handles(f: impl FnMut(u64)) {
    DIRECT_GUEST_RING.drain(f);
}

/// Validates that `[addr, addr + size)` satisfies every invariant of the GPU `translate_v` kernel:
/// non-zero 40-bit address, non-zero u32 byte length, fewer than 2048 64 KiB pages, and the full
/// 64 KiB page-aligned span maps linearly inside a single pool and a single 2 GiB view chunk.
///
/// Guarantees zero 1-frame-late GPU fallbacks for views accepted on the lock-free fast path.
#[cfg(target_os = "macos")]
pub(crate) fn single_pool_guest_resident(
    pools: &crate::native::memory::PoolTable,
    addr: u64,
    size: u64,
) -> bool {
    const PAGE: u64 = crate::native::addr::PAGE;
    const CHUNK: u64 = crate::native::addr::CHUNK;
    const MAX_PAGES: u64 = 2048;
    if addr == 0 || size == 0 || size > u64::from(u32::MAX) {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    if end > (1u64 << 40) {
        return false;
    }
    let first_page = addr >> 16;
    let last_page = (end - 1) >> 16;
    if last_page - first_page >= MAX_PAGES {
        return false;
    }
    let aligned_start = first_page << 16;
    let aligned_len = (last_page - first_page + 1) << 16;
    let Some((pool, ptr)) = pools.resolve(aligned_start, aligned_len) else {
        return false;
    };
    let pool_offset = (ptr as usize).wrapping_sub(pool.base) as u64;
    let Some(pool_end) = pool_offset.checked_add(aligned_len) else {
        return false;
    };
    if pool_end > pool.len as u64 {
        return false;
    }
    let first_chunk = pool_offset / CHUNK;
    let last_chunk = (pool_end - PAGE) / CHUNK;
    first_chunk == last_chunk
}

/// Decodes `(addr, size)` directly from the four console V# buffer words.
#[cfg(target_os = "macos")]
#[inline]
fn guest_v_range(v: [u32; 4]) -> (u64, u64) {
    let unit = if v[3] == baremetal_backend::guest_descriptor::CONSTANT_DWORD3 {
        16
    } else if (v[3] >> 28) & 3 == 3 {
        1
    } else {
        (v[1] >> 16) & 0x3fff
    };
    (
        u64::from(v[1] & 0xffff) << 32 | u64::from(v[0]),
        u64::from(v[2]) * u64::from(unit),
    )
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// Direct guest records this thread wrote and handed to `DIRECT_GUEST_RING`.
    static DIRECT_RECORDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The kinds of view the lock-free direct guest path takes.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectKind {
    /// A constant buffer view.
    Constant,
    /// A raw or structured buffer shader resource view of a resource object.
    ShaderBuffer,
    /// A raw or structured non-counter buffer unordered access view of a resource object
    /// (`note_written` and `uav_clear_regions` only track textures, never buffers).
    BufferUav,
    /// A read-only view of placed buffer memory (no resource object; never realized).
    Placed,
    /// An unordered access view of placed buffer memory (`res[0] == 1`; `note_written` and
    /// `uav_clear_regions` only track placed textures with `res[0] > 1`).
    PlacedUav,
}

/// Whether `view` is an explicit null view (zero address, zero count, or null resource object)
/// that always mirrors to an all-zero entry with no Metal resource ownership.
/// Excludes `ViewDimension::RaytracingAccelerationStructure` (11), which passes `r == 0` with the
/// BVH address in the descriptor words.
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn is_null_direct_view(view: &View) -> bool {
    match view {
        View::Constant(0, _) | View::Constant(_, 0) => true,
        View::Shader(0, d) => d.as_ref().is_none_or(|d| d[1] != 11),
        View::Shader(_, Some(d)) if d[1] == 1 && d[6] == 0 => true,
        View::Unordered(0, 0, _) => true,
        View::Unordered(_, 0, Some(d)) if d[1] == 1 && d[4] == 0 => true,
        View::Placed(false, res, d) if res[0] == 1 && d[1] != 11 => {
            (u64::from(d[10]) | u64::from(d[11]) << 32) == 0 || d[6] == 0
        }
        View::Placed(true, res, d) if res[0] == 1 => {
            (u64::from(d[10]) | u64::from(d[11]) << 32) == 0 || d[4] == 0
        }
        _ => false,
    }
}

/// The direct-path kind of `view`, if its kind may take the path at all. Texture UAVs, counter
/// UAVs (`counter != 0`), and placed texture UAVs (`res[0] > 1`) stay on `VIEWS` so `note_written`
/// can name the written texture. Single-pool non-counter raw/structured buffer UAVs (both
/// `View::Unordered` and placed `res[0] == 1`) take the direct path with `DIRECT_GUEST_UAV_INDEX`
/// because `note_written` and `uav_clear_regions` only track textures (`Res::Texture`).
#[cfg(target_os = "macos")]
pub(crate) fn direct_kind(view: &View) -> Option<DirectKind> {
    match view {
        View::Constant(..) => Some(DirectKind::Constant),
        View::Shader(0, d) if d.as_ref().is_none_or(|d| d[1] != 11) => Some(DirectKind::ShaderBuffer),
        View::Unordered(0, 0, _) => Some(DirectKind::ShaderBuffer),
        View::Unordered(_, 0, Some(d)) if d[1] == 1 && d[4] == 0 => Some(DirectKind::ShaderBuffer),
        View::Shader(_, d) if d.as_ref().is_none_or(|d| d[1] == 1) => Some(DirectKind::ShaderBuffer),
        View::Unordered(_, 0, d) if d.as_ref().is_none_or(|d| d[1] == 1) => {
            Some(DirectKind::BufferUav)
        }
        View::Placed(false, res, _) if res[0] == 1 => Some(DirectKind::Placed),
        View::Placed(true, res, d)
            if res[0] == 1
                && ((u64::from(d[10]) | u64::from(d[11]) << 32) == 0 || d[4] == 0) =>
        {
            Some(DirectKind::Placed)
        }
        View::Placed(true, res, _) if res[0] == 1 => Some(DirectKind::PlacedUav),
        _ => None,
    }
}

/// Lock-free fast path for single-pool buffer views (CBV / SRV / non-counter buffer UAV / placed
/// buffer SRV & UAV).
///
/// Validates GPU guest-descriptor eligibility and single-pool 64 KiB page residency via a
/// read-only range check against `pools`, then writes `[VIEW_TAG, sentinel, gen, check,
/// v0, v1, v2, v3]` (`gen`: [`direct_guest_gen`]) directly into `handle` without acquiring
/// `VIEWS` or issuing `fence(SeqCst)`. Returns `false` for texture/counter UAVs
/// ([`direct_kind`]), textures, samplers, explicit typed buffers, host-owned buffers, multi-pool
/// spans, cross-chunk buffers, and unmapped ranges so they stay on `VIEWS`/`DEFERRED`.
#[cfg(target_os = "macos")]
pub(crate) fn try_record_direct_guest_in(
    handle: u64,
    view: &View,
    pools: &crate::native::memory::PoolTable,
) -> bool {
    let Some(kind) = direct_kind(view) else {
        return false;
    };
    if handle == 0 {
        return true;
    }
    if HAS_NON_GUEST_VIEW_HEAP.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let v = if is_null_direct_view(view) {
        baremetal_backend::guest_descriptor::NULL_VSHARP
    } else {
        let Some(v) = crate::native::descriptors::guest_words(
            view,
            |r| crate::resource::buffer_base(r as This),
            crate::resource::owned_buffer_address,
        ) else {
            return false;
        };
        let (addr, size) = guest_v_range(v);
        if !single_pool_guest_resident(pools, addr, size) {
            return false;
        }
        v
    };
    let sentinel = if matches!(kind, DirectKind::PlacedUav | DirectKind::BufferUav) {
        DIRECT_GUEST_UAV_INDEX
    } else {
        DIRECT_GUEST_INDEX
    };
    let generation = direct_guest_gen(v);
    let [check, ..] =
        baremetal_backend::guest_descriptor::checked_words([sentinel, generation], v);
    // Same order as `write_slot_ordered` (#151): clear the check word, write the record and the
    // V#, then publish the check, so a reader pairing with Acquire never takes a torn slot.
    // SAFETY: `handle` is a 32-byte resource descriptor slot (samplers have no V#).
    unsafe {
        use std::sync::atomic::{Ordering, fence};
        let base = handle as *mut u32;
        base.add(3).write_unaligned(0);
        fence(Ordering::Release);
        base.cast::<[u32; 3]>()
            .write_unaligned([VIEW_TAG, sentinel, generation]);
        base.add(4).cast::<[u32; 4]>().write_unaligned(v);
        fence(Ordering::Release);
        base.add(3).write_unaligned(check);
    }
    #[cfg(test)]
    DIRECT_RECORDS.with(|n| n.set(n.get() + 1));
    {
        use baremetal_metal::frame_time::{Metric, count};
        count(
            match kind {
                DirectKind::Constant => Metric::GdDirectConstant,
                DirectKind::ShaderBuffer | DirectKind::BufferUav => Metric::GdDirectShader,
                DirectKind::Placed | DirectKind::PlacedUav => Metric::GdDirectPlaced,
            },
            1,
        );
    }
    DIRECT_GUEST_RING.push(handle)
}

impl Views {
    /// The entry of `view`, made if it is new: its index, its generation and whether it was
    /// made. `swept` marks the entry written, for `reclaim`.
    fn intern(&mut self, view: View, swept: bool) -> (u32, u32, bool) {
        let (i, new) = match self.index.get(&view) {
            Some(&i) => (i, false),
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.reclaim.reused(i);
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                (i, true)
            }
        };
        if swept {
            self.reclaim.touch(i);
        }
        (i, self.list[i as usize].1, new)
    }

    /// The view `record` (tag, index, generation) names, if it is current.
    #[inline]
    fn get(&self, record: [u8; 12]) -> Result<&View, RecordError> {
        let [tag, i, generation] = std::array::from_fn(|n| {
            u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
        });
        if tag != VIEW_TAG {
            return Err(if record == [0; 12] { RecordError::Empty } else { RecordError::Foreign });
        }
        // Counters only when the switch is on (zero-cost off: no fetch_add).
        if selective_isa::view_inline_counts() {
            VIEW_LOCKED_RESOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (view, current) = self.list.get(i as usize).ok_or(RecordError::Stale)?;
        if *current != generation {
            self.reclaim.stale(i, generation, *current);
            return Err(RecordError::Stale);
        }
        Ok(view)
    }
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

#[cfg(target_os = "macos")]
pub(crate) fn guest_mode() -> crate::native::GuestMode {
    static MODE: std::sync::OnceLock<crate::native::GuestMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let switch = &baremetal_core::switches::GUEST_DESCRIPTORS;
        // Unit tests keep main's default (Off) unless the switch is set: their mirror checks
        // assume CPU-mirrored views. Tests of the guest paths pick their mode themselves.
        if cfg!(test) && std::env::var_os(switch.name).is_none() {
            return crate::native::GuestMode::Off;
        }
        crate::native::GuestMode::read(switch)
    })
}

#[cfg(target_os = "macos")]
fn guest_vsharp(view: &View, enabled: bool) -> (bool, Option<[u32; 4]>) {
    if !enabled {
        return (false, None);
    }
    let sampler = matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let vsharp = if sampler {
        None
    } else {
        crate::native::descriptors::guest_words(
            view,
            |r| crate::resource::buffer_base(r as This),
            crate::resource::owned_buffer_address,
        )
    };
    (sampler, vsharp)
}

#[cfg(target_os = "macos")]
fn write_slot_ordered(handle: u64, words: [u32; 3], guest: bool, sampler: bool, vsharp: Option<[u32; 4]>) {
    if !guest {
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
        return;
    }
    use std::sync::atomic::{Ordering, fence};
    // Clear check word first so a concurrent scanner never pairs old record[0..12] with new V#.
    // SAFETY: the caller's slot holds 32 bytes for views and 16 bytes for samplers.
    unsafe {
        (handle as *mut u8).add(12).cast::<u32>().write_unaligned(0);
        fence(Ordering::Release);
        (handle as *mut [u32; 3]).write_unaligned(words);
        if sampler {
            return;
        }
        let v = vsharp.unwrap_or([0; 4]);
        (handle as *mut u8).add(16).cast::<[u32; 4]>().write_unaligned(v);
        if vsharp.is_some() {
            let [check, ..] = baremetal_backend::guest_descriptor::checked_words([words[1], words[2]], v);
            fence(Ordering::Release);
            (handle as *mut u8).add(12).cast::<u32>().write_unaligned(check);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// [`gd_direct`] forced on or off on this thread by a test ([`force_gd_direct`]).
    static GD_DIRECT_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces [`gd_direct`] on this thread until the guard drops (unit tests).
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn force_gd_direct(on: bool) -> impl Drop {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            GD_DIRECT_FORCED.with(|f| f.set(self.0));
        }
    }
    Restore(GD_DIRECT_FORCED.with(|f| f.replace(Some(on))))
}

/// `BAREMETAL_GD_DIRECT`: with the guest mode On, buffer views take the lock-free direct guest
/// path ([`try_record_direct_guest_in`], #148) and the submission claims them from
/// `DIRECT_GUEST_RING`. Off: `record_with_guest` as on main (`VIEWS` entries, deferred mirrors).
#[cfg(target_os = "macos")]
pub(crate) fn gd_direct() -> bool {
    #[cfg(test)]
    if let Some(on) = GD_DIRECT_FORCED.with(std::cell::Cell::get) {
        return on;
    }
    baremetal_core::switch_on!(baremetal_core::switches::GD_DIRECT)
}

pub(crate) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    record_in_mode(handle, view, guest_mode(), crate::native::glue::pools());
    #[cfg(not(target_os = "macos"))]
    record_with_guest(handle, view, false);
}

/// [`record`] under guest mode `mode`, resolving direct guest views against `pools`.
#[cfg(target_os = "macos")]
pub(crate) fn record_in_mode(
    handle: u64,
    view: View,
    mode: crate::native::GuestMode,
    pools: &crate::native::memory::PoolTable,
) {
    if mode == crate::native::GuestMode::On && gd_direct() {
        if crate::kit::on() {
            kit_view(&view);
        }
        if direct_kind(&view).is_none() {
            // Unordered access views, textures and samplers: exactly as with the switch off, so
            // a UAV keeps its `VIEWS` record (`note_written`) and its V#.
            if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                baremetal_metal::frame_time::count(
                    baremetal_metal::frame_time::Metric::GdDirectUavKept,
                    1,
                );
            }
            record_in_views(handle, view, true);
            return;
        }
        if try_record_direct_guest_in(handle, &view, pools) {
            return;
        }
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::GdDirectRejected, 1);
        // The regular guest path owns validation and fallback for rejected direct ranges.
        record_in_views(handle, view, true);
        return;
    }
    record_with_guest(handle, view, mode != crate::native::GuestMode::Off);
}

pub(crate) fn record_with_guest(handle: u64, view: View, guest: bool) {
    #[cfg(not(target_os = "macos"))]
    let _ = guest;
    if handle == 0 {
        return;
    }
    if crate::kit::on() {
        kit_view(&view);
    }
    record_in_views(handle, view, guest);
}

/// [`record_with_guest`] without the kit hook: interns `view` and writes the slot's record (and,
/// with `guest`, its console V#). With `BAREMETAL_VIEW_INLINE`, fitting views are named whole first.
fn record_in_views(handle: u64, view: View, guest: bool) {
    #[cfg(not(target_os = "macos"))]
    let _ = guest;
    if try_record_view_inline(handle, &view, guest) {
        return;
    }
    #[cfg(target_os = "macos")]
    let (realize, guest_sampler, guest_vsharp) = {
        let (sampler, vsharp) = guest_vsharp(&view, guest);
        (view_realize(&view), sampler, vsharp)
    };
    let swept = reclaim::on() && reclaim::reclaimable(&view);
    if swept {
        reclaim::note_handle(handle);
    }
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let (i, generation, new) = views.intern(view, swept);
    let due = new && swept && reclaim::made();
    let words = [VIEW_TAG, i, generation];
    #[cfg(target_os = "macos")]
    write_slot_ordered(handle, words, guest, guest_sampler, guest_vsharp);
    #[cfg(not(target_os = "macos"))]
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
    drop(views);
    #[cfg(target_os = "macos")]
    {
        let mut record = [0u8; 12];
        record[..4].copy_from_slice(&words[0].to_ne_bytes());
        record[4..8].copy_from_slice(&words[1].to_ne_bytes());
        record[8..12].copy_from_slice(&words[2].to_ne_bytes());
        crate::native::glue::mirror_created(handle, record, realize);
    }
    if due {
        reclaim::request();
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
    let mut freed = 0u64;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        views.list[i as usize].1 = next_table_generation(generation);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        freed += 1;
    }
    note_freed_views(freed);
}

/// `f` over the view table's entries and its count of free ones, under its lock (the memory
/// trace, `native::textures::memory_trace`).
#[cfg(target_os = "macos")]
pub(crate) fn with_views<R>(f: impl FnOnce(&[(View, u32)], usize) -> R) -> R {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    f(&views.list, views.free.len())
}

/// The view recorded at `handle`, if one is (and its resource is alive). The host uses
/// [`view_used`].
#[cfg(test)]
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    #[cfg(target_os = "macos")]
    if is_direct_guest_record(&record) {
        return read_direct_guest_view_at(handle);
    }
    view_record(record)
}

/// [`view`] of a slot a clear uses: a stale record is counted at `site` ([`ViewRecords::used`]).
#[cfg(target_os = "macos")]
pub(crate) fn view_used(handle: u64, site: &str) -> Option<View> {
    if handle == 0 {
        return None;
    }
    let (heap, entry) = reclaim::locate(handle);
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    if is_direct_guest_record(&record) {
        return read_direct_guest_view_at(handle);
    }
    if let Some(v) = view_inline_of_record(record) {
        return Some(v);
    }
    view_records().used(record, heap, entry, site).ok().cloned()
}

/// [`view`] without a copy of the view: `f` reads it in place, under the view table's lock, so
/// it must not record, forget or look up views itself. Inline constants skip the lock.
#[cfg(target_os = "macos")]
pub(crate) fn with_view<R>(handle: u64, f: impl FnOnce(Option<&View>) -> R) -> R {
    if handle == 0 {
        return f(None);
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    if is_direct_guest_record(&record) {
        let decoded = read_direct_guest_view_at(handle);
        return f(decoded.as_ref());
    }
    if let Some(v) = view_inline_of_record(record) {
        return f(Some(&v));
    }
    f(view_records().get(record).ok())
}

/// The view table, locked: the views of many records (a bound table's) are read in place under
/// one lock. Held only to decode: dropped before anything that can record or forget a view.
/// Inline constants decode into `inline` without reading the list.
pub(crate) struct ViewRecords {
    views: std::sync::MutexGuard<'static, Views>,
    inline: std::cell::UnsafeCell<Option<View>>,
}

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
    ViewRecords {
        views: VIEWS.lock().unwrap_or_else(|e| e.into_inner()),
        inline: std::cell::UnsafeCell::new(None),
    }
}

#[cfg(test)]
thread_local! {
    /// Locks of the view table this thread took to decode records ([`view_records`]).
    pub(crate) static VIEW_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl ViewRecords {
    /// The view `record` (tag, index, generation) names, if it is current.
    pub(crate) fn get(&self, record: [u8; 12]) -> Result<&View, RecordError> {
        if let Some(view) = view_inline_of_record(record) {
            // SAFETY: `ViewRecords` is not `Sync`; callers keep at most one `get` borrow live.
            unsafe {
                *self.inline.get() = Some(view);
                return Ok((*self.inline.get()).as_ref().unwrap());
            }
        }
        self.views.get(record)
    }

    /// [`get`](Self::get) of a record a draw or clear uses, entry `entry` of the heap at `heap`
    /// (0: not known): a stale one is counted and the first ones logged at `site` (#53).
    #[cfg(target_os = "macos")]
    pub(crate) fn used(&self, record: [u8; 12], heap: u64, entry: u64, site: &str) -> Result<&View, RecordError> {
        let got = self.get(record);
        // A direct guest record (#148) is never in the table: not a dead view.
        if got == Err(RecordError::Stale) && !is_direct_guest_record(&record) {
            reclaim::dead_view_used(&self.views, record, heap, entry, site);
        }
        got
    }
}

/// Decode the exact record already read by a native table scan. Re-reading the title's slot
/// here could pair a newer view with the older bytes saved in its mirror stamp. Inline
/// constants decode without the table lock.
pub(crate) fn view_record(record: [u8; 12]) -> Option<View> {
    if let Some(v) = view_inline_of_record(record) {
        return Some(v);
    }
    view_records().get(record).ok().cloned()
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
    });
    #[cfg(target_os = "macos")]
    if visible {
        if desc.kind == VIEWS_KIND {
            if !crate::native::addr::fits(desc.count as usize) {
                HAS_NON_GUEST_VIEW_HEAP.store(true, std::sync::atomic::Ordering::Release);
            }
            note_shader_visible_view_heap(start, size);
        }
        crate::native::glue::heap_created(start, desc.kind == SAMPLERS, desc.count as usize, !placed);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = visible;
    let hr = object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out);
    if hr == object::S_OK && desc.kind == VIEWS_KIND {
        reclaim::heap_made(start, size, placed);
    }
    hr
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
    object::release_boxed_with::<Heap>(this, |h| {
        if h.desc.kind == VIEWS_KIND {
            reclaim::heap_released(h.start, u64::from(increment(VIEWS_KIND).unwrap_or(0)) * u64::from(h.desc.count.max(1)));
        }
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

    /// One 1 MiB pool mapped at title address 0x7100_0000 and a single-pool CBV inside it, which
    /// the direct guest path accepts.
    #[cfg(target_os = "macos")]
    fn gd_direct_pools() -> (crate::native::memory::PoolTable, View) {
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        let pools = PoolTable::default();
        let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 0x10_0000, memory_entry: None };
        pools.pool_created(&pool);
        pools.mapped(0x7100_0000, 0x2_0000, &pool, 0);
        (pools, View::Constant(0x7100_0100, 256))
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gd_direct_off_records_an_eligible_buffer_view_with_guest_in_views() {
        use baremetal_backend::guest_descriptor::valid_slot;
        let _off = force_gd_direct(false);
        let (pools, cbv) = gd_direct_pools();
        assert!(try_record_direct_guest_in(0, &cbv, &pools), "the view is eligible for the direct path");
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let pushes = DIRECT_RECORDS.with(std::cell::Cell::get);
        record_in_mode(handle, cbv.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&record), "no direct record with BAREMETAL_GD_DIRECT off");
        assert_eq!(DIRECT_RECORDS.with(std::cell::Cell::get), pushes, "no direct ring push");
        assert_eq!(view_records().get(record), Ok(&cbv), "record_with_guest made a VIEWS entry");
        assert!(valid_slot(&slot), "record_with_guest wrote the V# for the GPU pass");
        assert_eq!(view(handle), Some(cbv));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gd_direct_on_records_an_eligible_buffer_view_on_the_direct_path() {
        let _on = force_gd_direct(true);
        let (pools, cbv) = gd_direct_pools();
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let pushes = DIRECT_RECORDS.with(std::cell::Cell::get);
        record_in_mode(handle, cbv.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(is_direct_guest_record(&record), "BAREMETAL_GD_DIRECT on takes the direct path");
        assert_eq!(DIRECT_RECORDS.with(std::cell::Cell::get), pushes + 1, "one direct ring push");
        assert_eq!(view_records().get(record), Err(RecordError::Stale), "no VIEWS entry");
        assert_eq!(direct_guest_view(&slot), Some(View::DirectBuffer([0x7100_0100, 16 << 16, 16, 0x2403c], false)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gd_direct_rejected_range_keeps_the_interned_guest_payload() {
        use baremetal_backend::guest_descriptor::valid_slot;
        let (pools, _) = gd_direct_pools();
        let view = View::Constant(0x7101_ff00, 512);
        let mut fallback = [0u8; 32];
        let mut reference = [0u8; 32];
        record_with_guest(reference.as_mut_ptr() as u64, view.clone(), true);
        let _on = force_gd_direct(true);
        record_in_mode(fallback.as_mut_ptr() as u64, view, crate::native::GuestMode::On, &pools);
        assert!(valid_slot(&fallback));
        assert_eq!(fallback, reference);
    }

    /// Single-pool non-counter raw/structured buffer UAVs (`View::Unordered(buf, 0, ...)`) take
    /// `gd_direct` with `DIRECT_GUEST_UAV_INDEX` (because `note_written` only tracks textures),
    /// while counter UAVs, explicit typed buffer UAVs, host-owned buffer UAVs, and texture UAVs
    /// remain on `VIEWS`.
    #[cfg(target_os = "macos")]
    #[test]
    fn gd_direct_routes_non_counter_buffer_uavs_and_keeps_counter_typed_and_texture_uavs_in_views() {
        use baremetal_backend::guest_descriptor::{valid_slot, view_range};
        let _on = force_gd_direct(true);
        let (pools, _) = gd_direct_pools();
        let buffer = crate::resource::test_buffer_at(0x7100_0000, 0x1000) as usize;
        let own_buffer = crate::resource::test_buffer(0x1000) as usize;
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;

        // 1. Structured single-pool buffer UAV (counter == 0) takes gd_direct with UAV sentinel.
        let mut desc = [0u32; 10];
        (desc[0], desc[1], desc[4], desc[5]) = (0, 1, 8, 32);
        let uav = View::Unordered(buffer, 0, Some(desc));
        let views_before = with_views(|list, _| list.len());
        let locks_before = VIEW_LOCKS.with(std::cell::Cell::get);
        let pushes_before = DIRECT_RECORDS.with(std::cell::Cell::get);
        record_in_mode(handle, uav, crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(is_direct_guest_record(&record), "non-counter structured buffer UAV takes direct path");
        assert!(is_direct_guest_uav_record(&record), "buffer UAV must carry DIRECT_GUEST_UAV_INDEX");
        assert!(valid_slot(&slot));
        assert_eq!(view_range(&slot), (0x7100_0000, 256));
        assert_eq!(DIRECT_RECORDS.with(std::cell::Cell::get), pushes_before + 1);
        assert_eq!(VIEW_LOCKS.with(std::cell::Cell::get), locks_before);
        assert_eq!(with_views(|list, _| list.len()), views_before);

        // 2. Raw single-pool buffer UAV (counter == 0) also takes gd_direct with UAV sentinel.
        let mut raw_desc = [0u32; 10];
        (raw_desc[0], raw_desc[1], raw_desc[4], raw_desc[8]) = (39, 1, 64, 1); // R32_TYPELESS, RAW
        let raw_uav = View::Unordered(buffer, 0, Some(raw_desc));
        record_in_mode(handle, raw_uav, crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(is_direct_guest_record(&record));
        assert!(is_direct_guest_uav_record(&record));
        assert_eq!(view_range(&slot), (0x7100_0000, 256));

        // 3. Whole-buffer UAV (`desc == None`, counter == 0) takes gd_direct with UAV sentinel.
        record_in_mode(handle, View::Unordered(buffer, 0, None), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(is_direct_guest_record(&record));
        assert!(is_direct_guest_uav_record(&record));
        assert_eq!(view_range(&slot), (0x7100_0000, 0x1000));
        assert_eq!(VIEW_LOCKS.with(std::cell::Cell::get), locks_before);

        // 4. Counter UAV (`counter != 0`) MUST stay on VIEWS.
        let counter_uav = View::Unordered(buffer, 0xBEEF, Some(desc));
        let pushes = DIRECT_RECORDS.with(std::cell::Cell::get);
        record_in_mode(handle, counter_uav.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&record), "counter UAV stays on VIEWS");
        assert_eq!(DIRECT_RECORDS.with(std::cell::Cell::get), pushes);
        assert_eq!(view_records().get(record), Ok(&counter_uav));

        // 5. Explicit typed buffer UAV (`stride == 0`, non-raw) MUST stay on VIEWS.
        let mut typed_desc = [0u32; 10];
        (typed_desc[0], typed_desc[1], typed_desc[4]) = (42, 1, 16); // R32_UINT, BUFFER
        let typed_uav = View::Unordered(buffer, 0, Some(typed_desc));
        record_in_mode(handle, typed_uav.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&record), "explicit typed buffer UAV stays on VIEWS");
        assert_eq!(view_records().get(record), Ok(&typed_uav));

        // 6. Texture UAV (`d[1] == 4`, TEXTURE2D) MUST stay on VIEWS (for note_written).
        let mut tex_desc = [0u32; 10];
        (tex_desc[0], tex_desc[1]) = (28, 4);
        let tex_uav = View::Unordered(0x5555_0000, 0, Some(tex_desc));
        record_in_mode(handle, tex_uav.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&record), "texture UAV stays on VIEWS");
        assert_eq!(view_records().get(record), Ok(&tex_uav));

        // 7. Host-owned buffer UAV MUST stay on VIEWS.
        let own_uav = View::Unordered(own_buffer, 0, Some(desc));
        record_in_mode(handle, own_uav.clone(), crate::native::GuestMode::On, &pools);
        let record: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&record), "host-owned buffer UAV stays on VIEWS");
        assert_eq!(view_records().get(record), Ok(&own_uav));

        drain_direct_guest_handles(|_| {});
        for r in [buffer as This, own_buffer as This] {
            let release: extern "system" fn(This) -> u32 = crate::object::slot(r, 0x10);
            assert_eq!(release(r), 0);
        }
    }

    /// Two direct records of different views differ in their 12 bytes, so checks that compare
    /// only the record see a rewritten slot; the same view gives the same record.
    #[cfg(target_os = "macos")]
    #[test]
    fn direct_guest_records_differ_per_view() {
        let (pools, _) = gd_direct_pools();
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        let mut c = [0u8; 32];
        assert!(try_record_direct_guest_in(a.as_mut_ptr() as u64, &View::Constant(0x7100_0100, 256), &pools));
        assert!(try_record_direct_guest_in(b.as_mut_ptr() as u64, &View::Constant(0x7100_0200, 256), &pools));
        assert!(try_record_direct_guest_in(c.as_mut_ptr() as u64, &View::Constant(0x7100_0100, 256), &pools));
        drain_direct_guest_handles(|_| {});
        let rec = |s: &[u8; 32]| -> [u8; 12] { s[..12].try_into().unwrap() };
        assert!(is_direct_guest_record(&rec(&a)) && is_direct_guest_record(&rec(&b)));
        assert_ne!(rec(&a), rec(&b), "another V#, another record");
        assert_eq!(rec(&a), rec(&c), "the same V#, the same record");
        assert!(baremetal_backend::guest_descriptor::valid_slot(&b));
        assert_eq!(direct_guest_view(&b), Some(View::DirectBuffer([0x7100_0200, 16 << 16, 16, 0x2403c], false)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn lock_free_single_pool_guest_view_bypasses_views_mutex_and_rejects_spans_and_textures() {
        use crate::native::addr::CHUNK;
        use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
        use baremetal_backend::guest_descriptor::{valid_slot, view_range};

        let pools = PoolTable::default();
        let p1 = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x10_0000, // 1 MiB
            memory_entry: None,
        };
        let p2 = PoolInfo {
            id: 2,
            base: 0x4000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        let p_big = PoolInfo {
            id: 3,
            base: 0x5000_0000,
            len: (2 * CHUNK) as usize, // 4 GiB
            memory_entry: None,
        };
        pools.pool_created(&p1);
        pools.pool_created(&p2);
        pools.pool_created(&p_big);
        // Contiguous 128 KiB single-pool mapping at 0x7000_0000 (two adjacent 64 KiB mappings).
        pools.mapped(0x7000_0000, 0x1_0000, &p1, 0);
        pools.mapped(0x7001_0000, 0x1_0000, &p1, 0x1_0000);
        // Second pool immediately after: [0x7001_8000..0x7002_8000) crosses p1 -> p2!
        pools.mapped(0x7002_0000, 0x1_0000, &p2, 0);
        // Partial 64 KiB page mapping (16 KiB aligned, not covering a full 64 KiB page).
        pools.mapped(0x7003_4000, 0x4000, &p1, 0x2_0000);
        // Mapping crossing a 2 GiB chunk boundary in p_big.
        pools.mapped(0x8000_0000, 0x2_0000, &p_big, (CHUNK - 0x1_0000) as usize);
        // Mapping spanning 2048 64 KiB pages (128 MiB) inside one chunk of p_big.
        pools.mapped(0x9000_0000, 2049 * 0x1_0000, &p_big, 0);

        let views_before = with_views(|list, _| list.len());
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;

        // 1. Single-pool CBV (16-byte aligned size) takes lock-free fast path without touching VIEWS.
        let cbv = View::Constant(0x7000_0100, 256);
        assert!(try_record_direct_guest_in(handle, &cbv, &pools));
        assert_eq!(with_views(|list, _| list.len()), views_before, "VIEWS not touched");
        assert!(valid_slot(&slot));
        assert!(is_direct_guest_record(&slot[..12].try_into().unwrap()));
        assert_eq!(view_range(&slot), (0x7000_0100, 256));
        assert_eq!(direct_guest_view(&slot), Some(View::DirectBuffer([0x7000_0100, 16 << 16, 16, 0x2403c], false)));
        assert_eq!(view(handle), Some(View::DirectBuffer([0x7000_0100, 16 << 16, 16, 0x2403c], false)));
        assert_eq!(with_view(handle, |v| v.cloned()), Some(View::DirectBuffer([0x7000_0100, 16 << 16, 16, 0x2403c], false)));
        assert_eq!(
            view_records().get(slot[..12].try_into().unwrap()),
            Err(RecordError::Stale),
            "the sentinel index never collides with VIEWS"
        );

        // 2. Single-pool placed raw SRV and structured UAV across adjacent linear pages of p1.
        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        let mut srv_desc = [0u32; 16];
        (srv_desc[0], srv_desc[1], srv_desc[6], srv_desc[8]) = (39, 1, 64, 1); // raw 64*4=256B
        (srv_desc[10], srv_desc[11]) = (0x7000_FF80, 0);
        let placed_srv = View::Placed(false, res_buf, srv_desc);
        assert!(try_record_direct_guest_in(handle, &placed_srv, &pools));
        assert!(valid_slot(&slot));
        assert_eq!(view_range(&slot), (0x7000_FF80, 256));
        assert_eq!(view(handle), Some(View::DirectBuffer([0x7000_FF80, 0, 256, baremetal_backend::guest_descriptor::buffer_dword3(true)], false)));

        let mut uav_desc = [0u32; 16];
        // Placed buffer UAV: format=0, dim=1 (BUFFER), count=8, stride=32.
        (uav_desc[0], uav_desc[1], uav_desc[4], uav_desc[5]) = (0, 1, 8, 32);
        (uav_desc[10], uav_desc[11]) = (0x7000_0200, 0);
        let placed_uav = View::Placed(true, res_buf, uav_desc);
        assert!(
            try_record_direct_guest_in(handle, &placed_uav, &pools),
            "placed buffer UAV (res[0] == 1) takes the direct-guest path"
        );
        assert!(valid_slot(&slot));
        let uav_rec: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(is_direct_guest_record(&uav_rec));
        assert!(is_direct_guest_uav_record(&uav_rec));
        assert_eq!(view_range(&slot), (0x7000_0200, 256));
        assert_eq!(view(handle), Some(View::DirectBuffer([0x7000_0200, 32 << 16, 8, baremetal_backend::guest_descriptor::buffer_dword3(false)], true)));
        assert_eq!(with_views(|list, _| list.len()), views_before);

        // Placed texture UAV (res[0] > 1) must still stay on VIEWS (note_written tracks it).
        let mut res_tex_uav = [0u32; 14];
        res_tex_uav[0] = 3; // TEXTURE2D
        let before_tex_uav = slot;
        assert!(
            !try_record_direct_guest_in(handle, &View::Placed(true, res_tex_uav, uav_desc), &pools),
            "placed texture UAVs stay on VIEWS (note_written)"
        );
        assert_eq!(slot, before_tex_uav, "a refused view leaves the slot alone");
        assert_eq!(with_views(|list, _| list.len()), views_before);

        // Corrupted direct-guest check word must return None from view()/direct_guest_view().
        let mut corrupted = slot;
        corrupted[12] ^= 0x10;
        assert_eq!(direct_guest_view(&corrupted), None);
        assert_eq!(view(corrupted.as_ptr() as u64), None);

        // Oversized non-guest view heap guard disables the direct-guest fast path cleanly.
        HAS_NON_GUEST_VIEW_HEAP.store(true, std::sync::atomic::Ordering::Release);
        assert!(!try_record_direct_guest_in(handle, &cbv, &pools));
        HAS_NON_GUEST_VIEW_HEAP.store(false, std::sync::atomic::Ordering::Release);

        // 3. Multi-pool span (p1 -> p2) must be rejected so it stays on VIEWS/DEFERRED.
        assert!(!try_record_direct_guest_in(handle, &View::Constant(0x7001_FF00, 512), &pools));
        // 4. Unmapped address must be rejected.
        assert!(!try_record_direct_guest_in(handle, &View::Constant(0x6000_0000, 256), &pools));
        // 5. Partial 64 KiB page mapping must be rejected (page table omits partial pages).
        assert!(!try_record_direct_guest_in(handle, &View::Constant(0x7003_4000, 256), &pools));
        // 6. Cross-2GiB-chunk range must be rejected.
        assert!(!try_record_direct_guest_in(handle, &View::Constant(0x8000_FF00, 512), &pools));
        // 7. Range spanning >= 2048 64 KiB pages (shader.rs limit) must be rejected.
        assert!(!try_record_direct_guest_in(
            handle,
            &View::Constant(0x9000_0000, 2049 * 0x1_0000),
            &pools,
        ));
        // 8. Non-16B-aligned CBV must be rejected.
        assert!(!try_record_direct_guest_in(handle, &View::Constant(0x7000_0100, 20), &pools));
        // 9. Samplers and textures must be rejected.
        assert!(!try_record_direct_guest_in(handle, &View::Sampler([0; 13]), &pools));
        let mut res_tex = [0u32; 14];
        res_tex[0] = 3; // TEXTURE2D
        assert!(!try_record_direct_guest_in(
            handle,
            &View::Placed(false, res_tex, srv_desc),
            &pools,
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_guest_ring_handles_concurrent_producers_without_loss() {
        let ring = DirectGuestRing::new();
        let producers = 4usize;
        let per_thread = 1000usize;
        std::thread::scope(|s| {
            for t in 0..producers {
                let ring = &ring;
                s.spawn(move || {
                    for i in 0..per_thread {
                        let h = 0x1_0000_0000 + ((t * per_thread + i) as u64) * 32;
                        assert!(ring.push_unfiltered(h));
                    }
                });
            }
        });
        let mut got = Vec::new();
        ring.drain(|h| got.push(h));
        assert_eq!(got.len(), producers * per_thread);
        got.sort_unstable();
        got.dedup();
        assert_eq!(got.len(), producers * per_thread);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_guest_accepts_structured_4_8_16_and_placed_uav_and_keeps_explicit_typed_in_views() {
        use baremetal_backend::guest_descriptor::{valid_slot, view_range};
        let _on = force_gd_direct(true);
        let (pools, _) = gd_direct_pools();
        let buffer = crate::resource::test_buffer_at(0x7100_0000, 0x2000) as usize;
        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let views_before = with_views(|list, _| list.len());
        let locks_before = VIEW_LOCKS.with(std::cell::Cell::get);

        for stride in [4u32, 8, 16] {
            // Structured SRV on a buffer object.
            let mut srv_desc = [0u32; 10];
            (srv_desc[0], srv_desc[1], srv_desc[4], srv_desc[6], srv_desc[7]) = (0, 1, 2, 16, stride);
            let srv = View::Shader(buffer, Some(srv_desc));
            record_in_mode(handle, srv, crate::native::GuestMode::On, &pools);
            let rec: [u8; 12] = slot[..12].try_into().unwrap();
            assert!(is_direct_guest_record(&rec), "stride {stride} SRV must take direct-guest");
            assert!(!is_direct_guest_uav_record(&rec));
            assert!(valid_slot(&slot));
            assert_eq!(view_range(&slot), (0x7100_0000 + 2 * u64::from(stride), 16 * u64::from(stride)));

            // Placed structured SRV.
            let mut placed_srv_desc = [0u32; 16];
            (placed_srv_desc[0], placed_srv_desc[1], placed_srv_desc[6], placed_srv_desc[7]) = (0, 1, 8, stride);
            (placed_srv_desc[10], placed_srv_desc[11]) = (0x7100_0400, 0);
            let placed_srv = View::Placed(false, res_buf, placed_srv_desc);
            record_in_mode(handle, placed_srv, crate::native::GuestMode::On, &pools);
            let rec: [u8; 12] = slot[..12].try_into().unwrap();
            assert!(is_direct_guest_record(&rec), "stride {stride} placed SRV must take direct-guest");
            assert!(!is_direct_guest_uav_record(&rec));
            assert_eq!(view_range(&slot), (0x7100_0400, 8 * u64::from(stride)));

            // Placed structured UAV.
            let mut placed_uav_desc = [0u32; 16];
            (placed_uav_desc[0], placed_uav_desc[1], placed_uav_desc[4], placed_uav_desc[5]) = (0, 1, 12, stride);
            (placed_uav_desc[10], placed_uav_desc[11]) = (0x7100_0800, 0);
            let placed_uav = View::Placed(true, res_buf, placed_uav_desc);
            record_in_mode(handle, placed_uav, crate::native::GuestMode::On, &pools);
            let rec: [u8; 12] = slot[..12].try_into().unwrap();
            assert!(is_direct_guest_record(&rec), "stride {stride} placed UAV must take direct-guest");
            assert!(is_direct_guest_uav_record(&rec), "placed UAV must carry UAV sentinel");
            assert_eq!(view_range(&slot), (0x7100_0800, 12 * u64::from(stride)));
        }

        assert_eq!(
            VIEW_LOCKS.with(std::cell::Cell::get),
            locks_before,
            "stride 4/8/16 SRV, placed SRV, and placed UAV must take 0 VIEW_LOCKS"
        );
        assert_eq!(with_views(|list, _| list.len()), views_before);

        // Explicit typed buffers (stride == 0, non-raw) must remain on VIEWS for bindless heap_typed_buffers.
        let mut typed_srv_desc = [0u32; 10];
        // R32G32B32A32_FLOAT (2), BUFFER (1), count=8, stride=0, flags=0.
        (typed_srv_desc[0], typed_srv_desc[1], typed_srv_desc[6]) = (2, 1, 8);
        let typed_srv = View::Shader(buffer, Some(typed_srv_desc));
        record_in_mode(handle, typed_srv.clone(), crate::native::GuestMode::On, &pools);
        let rec: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&rec), "explicit typed SRV must stay on VIEWS");
        assert_eq!(view_records().get(rec), Ok(&typed_srv));

        let mut typed_placed_uav_desc = [0u32; 16];
        // R32_UINT (42), BUFFER (1), count=16, stride=0, flags=0.
        (typed_placed_uav_desc[0], typed_placed_uav_desc[1], typed_placed_uav_desc[4]) = (42, 1, 16);
        (typed_placed_uav_desc[10], typed_placed_uav_desc[11]) = (0x7100_0C00, 0);
        let typed_placed_uav = View::Placed(true, res_buf, typed_placed_uav_desc);
        record_in_mode(handle, typed_placed_uav.clone(), crate::native::GuestMode::On, &pools);
        let rec: [u8; 12] = slot[..12].try_into().unwrap();
        assert!(!is_direct_guest_record(&rec), "explicit typed placed UAV must stay on VIEWS");
        assert_eq!(view_records().get(rec), Ok(&typed_placed_uav));

        drain_direct_guest_handles(|_| {});
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_guest_handles_explicit_null_views_without_touching_views_table() {
        let pools = crate::native::memory::PoolTable::default();
        let mut slot = [0xAAu8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let views_before = with_views(|list, _| list.len());

        let mut null_placed_desc = [0u32; 16];
        null_placed_desc[1] = 1; // BUFFER
        let mut zero_count_srv = [0u32; 10];
        zero_count_srv[1] = 1; // BUFFER, d[6] == 0
        let mut zero_count_uav = [0u32; 10];
        zero_count_uav[1] = 1; // BUFFER, d[4] == 0
        let mut res_buf = [0u32; 14];
        res_buf[0] = 1; // BUFFER
        for null_view in [
            View::Constant(0, 0),
            View::Constant(0, 256),
            View::Constant(0x7000_0000, 0),
            View::Shader(0, None),
            View::Shader(0x1234, Some(zero_count_srv)),
            View::Unordered(0, 0, None),
            View::Unordered(0x1234, 0, Some(zero_count_uav)),
            View::Placed(false, res_buf, null_placed_desc),
            View::Placed(true, res_buf, null_placed_desc),
        ] {
            slot.fill(0xAA);
            assert!(
                try_record_direct_guest_in(handle, &null_view, &pools),
                "null view {null_view:?} must take direct-guest fast path"
            );
            assert_eq!(
                direct_guest_view(&slot),
                Some(View::DirectBuffer(baremetal_backend::guest_descriptor::NULL_VSHARP, false)),
                "CPU fallback preserves the explicit null V#"
            );
            let v: [u32; 4] = std::array::from_fn(|i| {
                u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
            });
            assert!(baremetal_backend::guest_descriptor::is_null_vsharp(v));
        }
        assert_eq!(with_views(|list, _| list.len()), views_before);

        // Acceleration structure SRV passes r == 0 with BVH address in d[4..6]: must NOT be treated as null.
        let mut bvh_desc = [0u32; 10];
        bvh_desc[1] = 11; // ACCELERATION_STRUCTURE
        bvh_desc[4] = 0x1000;
        assert!(!is_null_direct_view(&View::Shader(0, Some(bvh_desc))));
        assert!(!try_record_direct_guest_in(handle, &View::Shader(0, Some(bvh_desc)), &pools));
    }

    /// Constant views are named whole in the record: create and resolve take no `VIEWS` lock, the
    /// resolved value matches the inputs, and `VIEW_INLINE_RECORDED` / `VIEW_INLINE_RESOLVES` move.
    #[test]
    fn view_inline_constant_resolves_without_table_lock() {
        let _mode = force_view_inline(selective_isa::ViewInline::Cbv);
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let want = View::Constant(0x1_0000_1000, 256);
        let views_before = with_views(|list, _| list.len());
        let recorded_before = view_inline_recorded();
        let resolves_before = view_inline_resolves();
        VIEW_LOCKS.set(0);

        record(handle, want.clone());
        assert_eq!(view_inline_recorded(), recorded_before + 1);
        assert_eq!(with_views(|list, _| list.len()), views_before, "inline CBV adds no table entry");

        VIEW_LOCKS.set(0);
        let locked_before = view_locked_resolves();
        assert_eq!(view(handle), Some(want.clone()));
        assert_eq!(VIEW_LOCKS.get(), 0, "view() of an inline CBV must not lock VIEWS");
        assert_eq!(view_locked_resolves(), locked_before, "inline resolve skips locked path");
        assert!(view_inline_resolves() > resolves_before);

        // SAFETY: `slot` is a 32-byte descriptor.
        let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
        VIEW_LOCKS.set(0);
        assert_eq!(view_record(record), Some(want));
        assert_eq!(VIEW_LOCKS.get(), 0, "view_record of an inline CBV must not lock VIEWS");
        assert_eq!(view_inline_kind(u32::from_le_bytes(record[8..12].try_into().unwrap())), VIEW_INLINE_CONSTANT);
    }

    /// Shader views still intern in `VIEWS` and resolve under the table lock (fail-closed).
    #[test]
    fn view_inline_shader_still_resolves_under_lock() {
        let _mode = force_view_inline(selective_isa::ViewInline::All);
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let want = View::Shader(0xABCD_0001, None);
        let views_before = with_views(|list, _| list.len());
        let recorded_before = view_inline_recorded();
        let locked_before = view_locked_resolves();

        record(handle, want.clone());
        assert_eq!(view_inline_recorded(), recorded_before, "shader must not take the inline path");
        assert!(with_views(|list, _| list.len()) > views_before);

        // SAFETY: `slot` is a 32-byte descriptor.
        let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
        assert!(view_inline_of_record(record).is_none());
        VIEW_LOCKS.set(0);
        assert_eq!(view_record(record), Some(want));
        assert_eq!(VIEW_LOCKS.get(), 1, "shader resolve must take the VIEWS lock");
        assert_eq!(view_locked_resolves(), locked_before + 1);
    }

    /// Inline constant decode matches what a table-backed Constant of the same address/size is.
    #[test]
    fn view_inline_constant_matches_locked_path_value() {
        let _mode = force_view_inline(selective_isa::ViewInline::Cbv);
        let address = 0x2_6000_0040u64;
        let size = 512u32;
        let [i, generation] = view_inline_constant_words(address, size).expect("fits");
        assert_eq!(view_inline_constant_of(i, generation), View::Constant(address, size));

        // A size that cannot be packed stays on the locked table path and still reads back equal.
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let oversized = View::Constant(0x1000, (1 << 14) + 1);
        assert!(view_inline_constant_words(0x1000, (1 << 14) + 1).is_none());
        let views_before = with_views(|list, _| list.len());
        record(handle, oversized.clone());
        assert!(with_views(|list, _| list.len()) > views_before, "unpacked CBV stays a table entry");
        assert_eq!(view(handle), Some(oversized));
    }

    /// Default off: a fitting CBV stays a table entry (the CBV path is inert unless gated on).
    #[test]
    fn viewinline_off_keeps_fitting_cbv_on_locked_path() {
        let _mode = force_view_inline(selective_isa::ViewInline::Off);
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let want = View::Constant(0x1_0000_2000, 256);
        let views_before = with_views(|list, _| list.len());
        let recorded_before = view_inline_recorded();
        record(handle, want.clone());
        assert_eq!(view_inline_recorded(), recorded_before, "off must not inline");
        assert!(with_views(|list, _| list.len()) > views_before);
        assert_eq!(view(handle), Some(want));
    }

    /// `=all`: a fitting placed buffer SRV shares one shape across addresses and resolves without `VIEWS`.
    #[test]
    fn viewinline_all_placed_srv_resolves_without_table_lock() {
        let _mode = force_view_inline(selective_isa::ViewInline::All);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 0x1000;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[6], desc[7]) = (0x27, 1, 0x11, 1);
        (desc[10], desc[11]) = (0x4940_0000, 0xd);
        let want = View::Placed(false, resource, desc);
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let views_before = with_views(|list, _| list.len());
        let recorded_before = view_inline_recorded();
        let resolves_before = view_inline_resolves();
        VIEW_LOCKS.set(0);

        record(handle, want.clone());
        assert_eq!(view_inline_recorded(), recorded_before + 1);
        assert_eq!(with_views(|list, _| list.len()), views_before, "inline placed adds no table entry");

        VIEW_LOCKS.set(0);
        let locked_before = view_locked_resolves();
        assert_eq!(view(handle), Some(want.clone()));
        assert_eq!(VIEW_LOCKS.get(), 0, "view() of inline placed must not lock VIEWS");
        assert_eq!(view_locked_resolves(), locked_before);
        assert!(view_inline_resolves() > resolves_before);

        let [i, generation] = view_inline_words(&want, true).expect("fits");
        assert_eq!(view_inline_kind(generation), VIEW_INLINE_PLACED);
        assert_eq!(view_inline_placed_of(i, generation), Some(want));
    }

    /// `=cbv` must not inline placed views (fail closed to the locked path).
    #[test]
    fn viewinline_cbv_leaves_placed_on_locked_path() {
        let _mode = force_view_inline(selective_isa::ViewInline::Cbv);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 0x2000;
        let mut desc = [0u32; 16];
        (desc[0], desc[1]) = (0x27, 1);
        (desc[10], desc[11]) = (0x4950_0000, 0xd);
        let want = View::Placed(false, resource, desc);
        assert!(view_inline_words(&want, false).is_none(), "cbv mode: placed words denied");
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let views_before = with_views(|list, _| list.len());
        let recorded_before = view_inline_recorded();
        record(handle, want.clone());
        assert_eq!(view_inline_recorded(), recorded_before);
        assert!(with_views(|list, _| list.len()) > views_before);
        assert_eq!(view(handle), Some(want));
    }

    /// Placed UAV past 1 TiB cannot pack: stays a table entry under `=all`.
    #[test]
    fn viewinline_all_rejects_placed_past_address_bits() {
        let _mode = force_view_inline(selective_isa::ViewInline::All);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut desc = [0u32; 16];
        (desc[0], desc[1]) = (28, 1);
        (desc[10], desc[11]) = (0, 0x100); // 1 TiB
        let want = View::Placed(true, resource, desc);
        assert!(view_inline_words(&want, true).is_none());
        let mut slot = [0u8; 32];
        let handle = slot.as_mut_ptr() as u64;
        let views_before = with_views(|list, _| list.len());
        record(handle, want.clone());
        assert!(with_views(|list, _| list.len()) > views_before);
        assert_eq!(view(handle), Some(want));
    }

    /// Two placed SRVs that differ only in unread padding share one shape under `=all`.
    #[test]
    fn viewinline_all_placed_padding_shares_shape() {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 0x3000;
        let mut clean = [0u32; 16];
        (clean[0], clean[1], clean[6], clean[7]) = (0x27, 1, 0x11, 1);
        (clean[10], clean[11]) = (0x4960_0000, 0xd);
        let mut dirty = clean;
        (dirty[3], dirty[9], dirty[12], dirty[15]) = (0x3b80_0000, 0x3d5c_9fff, 0x16, 0xdead_beef);
        let a = view_inline_words(&View::Placed(false, resource, clean), true).expect("fits");
        let b = view_inline_words(&View::Placed(false, resource, dirty), true).expect("fits");
        let shape = |words: [u32; 2]| {
            view_inline_payload(words[0], words[1]) >> VIEW_INLINE_PLACED_ADDRESS_BITS
        };
        assert_eq!(shape(a), shape(b), "padding must not mint a second shape");
        assert_eq!(
            view_inline_placed_of(a[0], a[1]),
            Some(View::Placed(false, resource, clean))
        );
    }
}
