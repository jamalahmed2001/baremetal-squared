//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use baremetal_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// `BAREMETAL_TRACE_KIT`: a texture layout with a bank rotation (bits 12-15) or of class 2 or 3
/// (D3D12's 64 KiB undefined and standard swizzles, used for tiled resources), which we refuse.
pub fn kit_layout(layout: u32) {
    if layout & 0xf000 != 0 || matches!(layout, 2 | 3) {
        crate::kit::note("texture layout:", || format!("{layout:#x}"));
    }
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`baremetal-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    #[cfg(test)]
    LAYOUTS_BUILT.with(|n| n.set(n.get() + 1));
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    kit_layout(desc.layout);
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new_for(
        &TextureDesc {
            dimension,
            width: u32::try_from(desc.width).ok()?,
            height: desc.height,
            depth_or_array: u32::from(desc.depth_or_array_size),
            mips: u32::from(desc.mip_levels),
            format: desc.format,
            samples: desc.sample_count.max(1),
            swizzle,
        },
        crate::console::current().texture_pipes(),
    )
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB). The
        // title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 32-bit float ones stand
/// in, so that depth its shaders write through unordered views
/// (`crate::twin`) arrives as the very float a draw rasterises; copied into
/// 24-bit depth it never tested EQUAL against a draw on the RX 6700 XT.
/// shortcut: a depth bias on such a target counts in float steps, not
/// 1/65535; scale it if a title's 16-bit depth biased draws show acne.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 20,
        119 => 21,
        120 => 22,
        other => other,
    }
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

impl PlacedFootprint {
    /// A footprint at `offset` (tests).
    #[cfg(test)]
    pub(crate) fn new(offset: u64, format: u32, width: u32, height: u32, row_pitch: u32) -> Self {
        Self { offset, format, width, height, depth: 1, row_pitch }
    }

    /// Block coordinates and extents used by both row enumeration and span calculation.
    fn block_region(&self, at: [u32; 3], size: [u32; 3], block: u64) -> Option<([u64; 3], [u64; 3])> {
        let blocks = |texels: u32| u64::from(texels).div_ceil(block);
        let [x, y, z] = at.map(u64::from);
        let (x, y) = (x / block, y / block);
        let (w, h, d) = (blocks(size[0]), blocks(size[1]), u64::from(size[2]));
        if x + w > blocks(self.width) || y + h > blocks(self.height) || z + d > u64::from(self.depth) {
            return None;
        }
        Some(([x, y, z], [w, h, d]))
    }

    /// The first row start and exclusive last row end, relative to the footprint offset.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn span(&self, at: [u32; 3], size: [u32; 3]) -> Option<(u64, u64)> {
        let (element, block) = element(self.format)?;
        let ([x, y, z], [w, h, d]) = self.block_region(at, size, block)?;
        let pitch = u64::from(self.row_pitch);
        let slice = pitch * u64::from(self.height).div_ceil(block);
        let row_start = |slice_index: u64, row: u64| {
            slice_index.checked_mul(slice)?.checked_add(row * pitch)?.checked_add(x * element)
        };
        let last_slice = z + d.checked_sub(1)?;
        let last_row = y + h.checked_sub(1)?;
        Some((row_start(z, y)?, row_start(last_slice, last_row)?.checked_add(w * element)?))
    }

    /// The byte ranges (from the footprint's start) that a `size` texel
    /// region at texel `at` covers: one per row of blocks; `None` if the
    /// format has no size or the region leaves the footprint.
    #[cfg(test)]
    pub(crate) fn rows(&self, at: [u32; 3], size: [u32; 3]) -> Option<Vec<(u64, u64)>> {
        let (element, block) = element(self.format)?;
        let ([x, y, z], [w, h, d]) = self.block_region(at, size, block)?;
        let pitch = u64::from(self.row_pitch);
        let slice = pitch * u64::from(self.height).div_ceil(block);
        Some(
            (z..z + d)
                .flat_map(|k| (y..y + h).map(move |r| (k * slice + r * pitch + x * element, w * element)))
                .collect(),
        )
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory; its [`Drop`] performs the actual release
/// (either directly or after [`Memory::drop`] hands it to the native host to outlive GPU work).
pub(crate) struct RawMemory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
    /// Set when the memory came from the runtime's graphics memory
    /// ([`use_graphics_memory`]; it goes back there).
    graphics: bool,
    #[cfg(all(test, target_os = "macos"))]
    on_drop: Option<Box<dyn FnOnce() + Send>>,
}

// SAFETY: `RawMemory` uniquely owns its allocation; on macOS, title-allocator frees are only
// drained on title threads outside `TITLE`.
unsafe impl Send for RawMemory {}

impl RawMemory {
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn len(&self) -> u64 {
        self.layout.size() as u64
    }

    #[cfg(feature = "diagnostics")]
    fn attributes(&self) -> Option<u64> {
        self.attributes
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn zeroed_with_drop(size: usize, align: usize, on_drop: impl FnOnce() + Send + 'static) -> Self {
        let layout = Layout::from_size_align(size, align).expect("valid test layout");
        // SAFETY: tests pass non-zero page-aligned sizes.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).expect("test alloc_zeroed");
        Self {
            ptr,
            layout,
            attributes: None,
            graphics: false,
            on_drop: Some(Box::new(on_drop)),
        }
    }
}

impl Drop for RawMemory {
    fn drop(&mut self) {
        #[cfg(all(test, target_os = "macos"))]
        if let Some(hook) = self.on_drop.take() {
            hook();
        }
        if self.graphics {
            if let Some(&(_, free)) = GRAPHICS_MEMORY.get() {
                free(self.ptr.as_ptr());
            }
            return;
        }
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

/// Zeroed host memory standing in for GPU memory. On macOS, [`Drop`] hands the allocation to the
/// native host if any live or pending no-copy `own_buffer` wrap overlaps it, so GPU work in
/// flight never reads unmapped or recycled pages.
pub(crate) struct Memory(Option<RawMemory>);

/// `(size, alignment)` to zeroed memory the host GPU reaches at its own
/// address, null if it cannot give that.
pub type GraphicsAlloc = fn(usize, usize) -> *mut u8;
pub type GraphicsFree = fn(*mut u8);
static GRAPHICS_MEMORY: std::sync::OnceLock<(GraphicsAlloc, GraphicsFree)> =
    std::sync::OnceLock::new();

/// Where heaps, and committed resources of a title without an allocator,
/// get their memory when the host GPU only reaches the runtime's graphics
/// memory (the native host: a title address is a place in a physical-page
/// pool). Without it they are in the host's heap, which that host cannot
/// show the GPU: every copy from or into a buffer placed there, and every
/// value write into one, was dropped ("is not in a mapped pool"; the
/// title reads its exposure back through such buffers and uploads
/// three textures a frame from them).
pub fn use_graphics_memory(alloc: GraphicsAlloc, free: GraphicsFree) {
    let _ = GRAPHICS_MEMORY.set((alloc, free));
}

static GRAPHICS_BLOCKS: std::sync::OnceLock<(GraphicsAlloc, GraphicsFree)> = std::sync::OnceLock::new();

/// Where small blocks the GPU reads at their CPU address come from (a list's upload memory,
/// `list::allocate_upload`): the runtime's graphics memory, a few bytes at a time, not zeroed.
/// Without it they are in the host's heap, above 2^40 and outside every pool, where the native
/// host's GPU reads zeros.
pub fn use_graphics_blocks(alloc: GraphicsAlloc, free: GraphicsFree) {
    let _ = GRAPHICS_BLOCKS.set((alloc, free));
}

pub(crate) fn graphics_blocks() -> Option<(GraphicsAlloc, GraphicsFree)> {
    GRAPHICS_BLOCKS.get().copied()
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

/// Logs at debug level where resource memory came from (the first 48 of each origin): the native host drops
/// every command on memory its GPU does not reach, so the origin of a dropped address matters.
fn note_origin(origin: &'static str, at: *const u8, size: usize) {
    static SEEN: [std::sync::atomic::AtomicU32; 3] = [const { std::sync::atomic::AtomicU32::new(0) }; 3];
    let slot = match origin {
        "graphics memory" => 0,
        "the title's allocator" => 1,
        _ => 2,
    };
    if SEEN[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
        tracing::debug!(origin, at = format_args!("{at:p}"), size, "resource memory");
    }
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        note_origin("the title's allocator", ptr.as_ptr(), layout.size());
        Ok(Memory(Some(RawMemory {
            ptr,
            layout,
            attributes: Some(attributes),
            graphics: false,
            #[cfg(all(test, target_os = "macos"))]
            on_drop: None,
        })))
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.as_ptr() as u64
    }

    fn as_ptr(&self) -> *mut u8 {
        self.0.as_ref().expect("live memory").as_ptr()
    }

    #[cfg(feature = "diagnostics")]
    fn attributes(&self) -> Option<u64> {
        self.0.as_ref().expect("live memory").attributes()
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        if let Some(&(alloc, _)) = GRAPHICS_MEMORY.get()
            && let Some(ptr) = NonNull::new(alloc(layout.size(), layout.align()))
        {
            note_origin("graphics memory", ptr.as_ptr(), layout.size());
            return Ok(Memory(Some(RawMemory {
                ptr,
                layout,
                attributes: None,
                graphics: true,
                #[cfg(all(test, target_os = "macos"))]
                on_drop: None,
            })));
        }
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        note_origin("the host heap", ptr.as_ptr(), layout.size());
        Ok(Memory(Some(RawMemory {
            ptr,
            layout,
            attributes: None,
            graphics: false,
            #[cfg(all(test, target_os = "macos"))]
            on_drop: None,
        })))
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let Some(raw) = self.0.take() else { return };
        #[cfg(target_os = "macos")]
        crate::native::glue::release_memory(raw);
        #[cfg(not(target_os = "macos"))]
        drop(raw);
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A texture's description as words (the layout of placed views'
/// resource descriptions); `None` for buffers.
pub(crate) fn texture_desc(this: This) -> Option<[u32; 14]> {
    let (_, desc) = texture_memory(this)?;
    let mut words = [0u32; 14];
    // SAFETY: 56 bytes in the description's layout.
    unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(desc) };
    Some(words)
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {

    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

static RESOURCE_OBJECT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResourceRegistryMode {
    Off,
    On,
    Verify,
}

#[cfg(target_os = "macos")]
fn resource_registry_mode() -> ResourceRegistryMode {
    static MODE: std::sync::OnceLock<ResourceRegistryMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::RESOURCE_REGISTRY.value().as_str() {
        "1" => ResourceRegistryMode::On,
        "verify" => ResourceRegistryMode::Verify,
        _ => ResourceRegistryMode::Off,
    })
}

type LiveShard = std::sync::RwLock<baremetal_core::fast_hash::HashSet<usize>>;
static LIVE_RESOURCES: std::sync::OnceLock<[LiveShard; 16]> = std::sync::OnceLock::new();

fn live_resources() -> &'static [LiveShard; 16] {
    LIVE_RESOURCES.get_or_init(|| std::array::from_fn(|_| Default::default()))
}

#[inline]
fn live_shard(addr: usize) -> &'static LiveShard {
    &live_resources()[(addr >> 6) & 15]
}

fn register_live_resource(addr: usize) {
    live_shard(addr).write().unwrap_or_else(|e| e.into_inner()).insert(addr);
}

fn unregister_live_resource(addr: usize) {
    live_shard(addr).write().unwrap_or_else(|e| e.into_inner()).remove(&addr);
}

/// Monotonic epoch bumped whenever a [`Resource`] COM object is created or released.
#[cfg(target_os = "macos")]
pub(crate) fn object_epoch() -> u64 {
    RESOURCE_OBJECT_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(target_os = "macos")]
#[inline]
fn is_resource_legacy(p: This) -> bool {
    let mut word = [0u8; 8];
    !p.is_null()
        && crate::queue::read_bytes(p as usize, &mut word)
        && crate::object::is_table(usize::from_le_bytes(word), RESOURCE_FUNCTIONS.f.as_ptr())
}

#[cfg(any(target_os = "macos", test))]
fn is_resource_in_mode(p: This, mode: ResourceRegistryMode) -> bool {
    if p.is_null() {
        return false;
    }
    let addr = p as usize;
    match mode {
        ResourceRegistryMode::Off => is_resource_legacy(p),
        ResourceRegistryMode::On => {
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::count(
                baremetal_metal::frame_time::Metric::ResourceRegistryHits,
                1,
            );
            live_shard(addr).read().unwrap_or_else(|e| e.into_inner()).contains(&addr)
        }
        ResourceRegistryMode::Verify => {
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::count(
                baremetal_metal::frame_time::Metric::ResourceRegistryHits,
                1,
            );
            let reg = live_shard(addr).read().unwrap_or_else(|e| e.into_inner()).contains(&addr);
            let legacy = is_resource_legacy(p);
            if reg != legacy {
                #[cfg(target_os = "macos")]
                baremetal_metal::frame_time::count(
                    baremetal_metal::frame_time::Metric::ResourceRegistryMismatch,
                    1,
                );
                tracing::warn!(
                    ptr = addr,
                    reg,
                    legacy,
                    "BAREMETAL_RESOURCE_REGISTRY=verify: registry disagreed with safe_read"
                );
            }
            legacy
        }
    }
}

/// Whether `p` points at one of our resource objects: checked via the live registry when
/// `BAREMETAL_RESOURCE_REGISTRY=1`, else by reading its method table without faulting.
#[cfg(target_os = "macos")]
pub(crate) fn is_resource(p: This) -> bool {
    is_resource_in_mode(p, resource_registry_mode())
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _ = (state, clear);
    RESOURCE_OBJECT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        // The clear value names the format too: format, then color or
        // depth and stencil (5 words), kept for when the texture is made.
    });
    // The native host names a buffer by its object, to decode views of it, and keeps a texture
    // of its own for each title texture.
    #[cfg(target_os = "macos")]
    let made = (desc.dimension == BUFFER).then(|| {
        let own = !matches!(resource.backing, Backing::Address(_));
        (resource.data() as u64, desc.width, own)
    });
    let res_addr = std::ptr::from_ref::<Resource>(&resource) as usize;
    register_live_resource(res_addr);
    let hr = object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out);
    if hr != S_OK || out.is_null() {
        unregister_live_resource(res_addr);
    }
    #[cfg(target_os = "macos")]
    if hr == S_OK && !out.is_null() {
        // SAFETY: handed out just now.
        let this = unsafe { *out };
        // SAFETY: the just-published object is a Resource.
        unsafe { &*this.cast::<Resource>() }.track_guest_buffer(true);
        match made {
            Some((address, width, own)) => crate::native::glue::buffer_created(this, address, width, own),
            None => crate::native::glue::texture_created(this),
        }
    }
    hr
}

// Placed buffers can overlap, so index their shared backing allocation.
#[cfg(target_os = "macos")]
static GUEST_OWN_BUFFERS: std::sync::RwLock<std::collections::BTreeMap<u64, (u64, usize)>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());
#[cfg(target_os = "macos")]
static GUEST_OWN_BUFFERS_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(target_os = "macos")]
impl Resource {
    fn track_guest_buffer(&self, added: bool) {
        if self.desc.dimension != BUFFER
            || (!cfg!(test) && crate::descriptor::guest_mode() == crate::native::GuestMode::Off)
        {
            return;
        }
        let (base, size) = match &self.backing {
            Backing::Committed(memory) => (memory.address(), self.desc.width),
            Backing::Placed { heap, .. } => {
                // SAFETY: the resource retains its backing heap.
                let heap = unsafe { &*heap.cast::<Heap>() };
                (heap.memory.address(), heap.desc.size)
            }
            Backing::Address(_) => return,
        };
        let mut buffers = GUEST_OWN_BUFFERS.write().unwrap_or_else(|e| e.into_inner());
        if added {
            buffers.entry(base).or_insert((base.saturating_add(size), 0)).1 += 1;
        } else if let Some((_, refs)) = buffers.get_mut(&base) {
            *refs -= 1;
            if *refs == 0 {
                buffers.remove(&base);
            }
        }
        GUEST_OWN_BUFFERS_COUNT.store(buffers.len(), std::sync::atomic::Ordering::Release);
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn owned_buffer_address(address: u64) -> bool {
    if GUEST_OWN_BUFFERS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    GUEST_OWN_BUFFERS.read().unwrap_or_else(|e| e.into_inner())
        .range(..=address).next_back().is_some_and(|(_, &(end, _))| address < end)
}

/// Address, width and ownership of a live buffer, without the native host lock.
#[cfg(target_os = "macos")]
pub(crate) fn buffer_base(this: This) -> Option<(u64, u64, bool)> {
    let shard = live_shard(this as usize).read().unwrap_or_else(|e| e.into_inner());
    if !shard.contains(&(this as usize)) {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| {
        (r.data() as u64, r.desc.width, !matches!(r.backing, Backing::Address(_)))
    })
}

/// A title texture's description and memory for the native host.
#[cfg(target_os = "macos")]
fn native_info(desc: &ResourceDesc, memory: *const u8) -> Option<crate::native::textures::TextureInfo> {
    use baremetal_formats::texture::Dimension;
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let layout = texture_layout(desc)?;
    Some(crate::native::textures::TextureInfo {
        dimension,
        format: desc.format,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_layers: u32::from(desc.depth_or_array_size),
        flags: desc.flags,
        layout: layout.planes.first()?.layout.clone(),
        memory,
        size: usize::try_from(layout.size).ok()?,
    })
}

/// Native clear attachments represent single-layer, single-sampled 1D/2D resources.
/// Check the original sample count: the native texture description drops it.
#[cfg(target_os = "macos")]
pub(crate) fn native_dsv_clear_supported(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let desc = &resource(this).desc;
    matches!(desc.dimension, 2 | 3) && desc.depth_or_array_size == 1 && desc.sample_count == 1
}

/// A title texture object's description and memory; `None` for buffers and layouts not known.
#[cfg(target_os = "macos")]
pub(crate) fn texture_info(this: This) -> Option<crate::native::textures::TextureInfo> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    native_info(&r.desc, r.data())
}

/// Whether [`texture_info`] is `Some` for title resource object `this`, without building the
/// layout it would build each time. The answer depends on the description alone, which never
/// changes, so it is kept per description: the bindless draw-source scan asks it of every
/// shader-resource view a heap-indexed draw's words name, a few hundred a world frame, and the
/// layout took about 80 us each under Rosetta (#345).
#[cfg(target_os = "macos")]
pub(crate) fn is_texture_described(this: This) -> bool {
    /// Descriptions answered; cleared when full (they are a few thousand in a world run).
    static DESCRIBED: std::sync::Mutex<std::collections::BTreeMap<ResourceDesc, bool>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    const KEPT: usize = 1 << 16;
    if this.is_null() {
        return false;
    }
    let desc = resource(this).desc;
    if let Some(&known) = DESCRIBED.lock().unwrap_or_else(|e| e.into_inner()).get(&desc) {
        return known;
    }
    // Outside the lock: the layout is the slow part.
    let known = native_info(&desc, std::ptr::null()).is_some();
    let mut described = DESCRIBED.lock().unwrap_or_else(|e| e.into_inner());
    if described.len() >= KEPT {
        described.clear();
    }
    described.insert(desc, known);
    known
}

#[cfg(test)]
thread_local! {
    /// Layouts [`texture_layout`] built on this thread (tests: what a cache saves).
    pub(crate) static LAYOUTS_BUILT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The texture of resource description `words` placed at `address` (a view of memory the title
/// laid out itself).
#[cfg(target_os = "macos")]
pub(crate) fn placed_info(address: u64, words: &[u32; 14]) -> Option<crate::native::textures::TextureInfo> {
    // Words 1 and 13 are padding (stack bytes in the title's records).
    let mut words = *words;
    (words[1], words[13]) = (0, 0);
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe { words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    native_info(&desc, address as *const u8)
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let hr = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    );
    // Made in layout `UNDEFINED`: its memory holds nothing yet, the GPU writes it first.
    #[cfg(target_os = "macos")]
    if hr == S_OK && layout == u32::MAX && desc.dimension != BUFFER && !out.is_null() && crate::native::textures::barrier_ownership() {
        // SAFETY: handed out just now.
        crate::native::glue::created_gpu_owned(unsafe { *out });
    }
    hr
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed_with::<Resource>(this, |_resource| {
        #[cfg(target_os = "macos")]
        _resource.track_guest_buffer(false);
        unregister_live_resource(this as usize);
        crate::descriptor::forget(this as usize);
        RESOURCE_OBJECT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        #[cfg(target_os = "macos")]
        crate::native::glue::resource_released(this);
    })
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    let _ = read;
    if !out.is_null() {
        #[cfg(target_os = "macos")]
        if !this.is_null() && crate::native::textures::barrier_ownership() {
            let r = resource(this);
            const READBACK_HEAP: u32 = 3;
            if r.desc.dimension != BUFFER && r.heap.kind != READBACK_HEAP {
                crate::native::glue::texture_cpu_written(this, false);
            }
        }
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(this: This, _sub: u32, written: *const c_void) {
    #[cfg(not(target_os = "macos"))]
    let _ = (this, written);
    #[cfg(target_os = "macos")]
    if !this.is_null() && crate::native::textures::barrier_ownership() {
        let r = resource(this);
        const READBACK_HEAP: u32 = 3;
        if r.desc.dimension != BUFFER && r.heap.kind != READBACK_HEAP {
            let cpu_wrote = written.is_null() || {
                // SAFETY: `pWrittenRange` is a `D3D12_RANGE { Begin: u64, End: u64 }`.
                let [begin, end] = unsafe { written.cast::<[u64; 2]>().read_unaligned() };
                end > begin
            };
            if cpu_wrote {
                crate::native::glue::texture_cpu_written(this, true);
            }
        }
    }
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes()),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table::new("heap", f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table::new("resource", f)
};

/// A 2D texture in the title memory at `address`, in the console layout `swizzle`.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_texture_at(address: u64, size: (u64, u32), mips: u16, format: u32, swizzle: u32, flags: u32) -> This {
    test_texture_array_at(address, size, mips, 1, format, swizzle, flags)
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_texture_array_at(address: u64, (width, height): (u64, u32), mips: u16, layers: u16, format: u32, swizzle: u32, flags: u32) -> This {
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: layers,
        mip_levels: mips,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0x100 | swizzle,
        flags,
    };
    test_texture_desc_at(address, &desc)
}

/// A title 3D texture, using the same object creation path as the 2D fixtures.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_volume_at(address: u64, [width, height, depth]: [u32; 3], mips: u16, format: u32) -> This {
    test_texture_desc_at(address, &ResourceDesc {
        dimension: 4,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: depth.try_into().unwrap(),
        mip_levels: mips,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0x100 | baremetal_formats::texture::Swizzle::LINEAR.0,
        flags: 4, // ALLOW_UNORDERED_ACCESS
    })
}

#[cfg(all(test, target_os = "macos"))]
fn test_texture_desc_at(address: u64, desc: &ResourceDesc) -> This {
    test_texture_desc_at_layout(address, desc, 0)
}

/// A title 2D texture made by `create_at_address` in initial barrier layout `layout`.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_texture_at_layout(address: u64, (width, height): (u64, u32), format: u32, flags: u32, layout: u32) -> This {
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0x100 | baremetal_formats::texture::Swizzle::LINEAR.0,
        flags,
    };
    test_texture_desc_at_layout(address, &desc, layout)
}

#[cfg(all(test, target_os = "macos"))]
fn test_texture_desc_at_layout(address: u64, desc: &ResourceDesc, layout: u32) -> This {
    let mut out = std::ptr::null();
    let hr = create_at_address(
        std::ptr::null(),
        address,
        desc,
        layout,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

/// A buffer of `width` bytes in the title memory at `address`.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_buffer_at(address: u64, width: u64) -> This {
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_at_address(
        std::ptr::null(),
        address,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `is_texture_described` answers as `texture_info(..).is_some()` does: a 2D texture with
    /// mips, an array, a volume, a buffer and a texture whose layout field the host does not know
    /// (#345).
    #[cfg(target_os = "macos")]
    #[test]
    fn is_texture_described_agrees_with_texture_info() {
        let memory = vec![0u8; 1 << 20];
        let at = memory.as_ptr() as u64;
        let unknown = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x700,
            flags: 0,
        };
        let objects = [
            test_texture_at(at, (256, 128), 9, 28, texture::Swizzle::SW_64KB_D.0, 0),
            test_texture_array_at(at, (64, 64), 1, 6, 71, texture::Swizzle::SW_4KB_S.0, 0),
            test_volume_at(at, [32, 32, 8], 1, 28),
            test_buffer_at(at, 4096),
            test_texture_desc_at(at, &unknown),
        ];
        let answers: Vec<bool> = objects.iter().map(|&o| is_texture_described(o)).collect();
        assert_eq!(answers, objects.iter().map(|&o| texture_info(o).is_some()).collect::<Vec<_>>());
        assert_eq!(answers, [true, true, true, false, false], "both kinds are covered");
        // Asked again (the kept answer): the same.
        assert_eq!(answers, objects.iter().map(|&o| is_texture_described(o)).collect::<Vec<_>>());
        for o in objects {
            crate::native::glue::resource_released(o);
        }
        drop(memory);
    }

    /// The texture budget counts a copy by its layout's size (`texture_layout(..).size`); what the
    /// title is told to allocate (`footprint`) is never less, so the count never runs past the
    /// memory the title gave textures: mips, arrays, block-compressed formats and mip tails.
    #[test]
    fn a_textures_counted_size_is_never_more_than_its_footprint() {
        for (width, height, mips, layers, format, layout) in [
            (1920u64, 1080u32, 1u16, 1u16, 28u32, 0x100 | 9),
            (2048, 2048, 12, 1, 71, 0x100 | 9),
            (1024, 512, 11, 6, 98, 0x100 | 9),
            (64, 64, 7, 1, 28, 0),
            (100, 37, 6, 3, 28, 1),
            (8, 8, 4, 1, 77, 0x100 | 5),
        ] {
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width,
                height,
                depth_or_array_size: layers,
                mip_levels: mips,
                format,
                sample_count: 1,
                sample_quality: 0,
                layout,
                flags: 0,
            };
            let counted = texture_layout(&desc).expect("a layout").size;
            let allocated = footprint(&desc).expect("a footprint").size;
            assert!(counted <= allocated, "{desc:?}: {counted} > {allocated}");
        }
    }

    #[test]
    fn a_regions_rows_in_a_footprint() {
        // R32_FLOAT (41) 100x8x1, pitch 512.
        let f = PlacedFootprint { offset: 4096, format: 41, width: 100, height: 8, depth: 1, row_pitch: 512 };
        assert_eq!(f.rows([2, 3, 0], [10, 2, 1]), Some(vec![(3 * 512 + 8, 40), (4 * 512 + 8, 40)]));
        assert_eq!(f.rows([95, 0, 0], [10, 1, 1]), None, "past the width");
        // BC1 (71) 16x16, 8 bytes a 4x4 block, pitch 256: a block row per 4 texel rows.
        let bc = PlacedFootprint { offset: 0, format: 71, width: 16, height: 16, depth: 1, row_pitch: 256 };
        assert_eq!(bc.rows([4, 4, 0], [8, 8, 1]), Some(vec![(256 + 8, 16), (2 * 256 + 8, 16)]));
    }

    #[test]
    fn footprint_span_matches_enumerated_rows() {
        let rgba = PlacedFootprint { depth: 5, ..PlacedFootprint::new(4096, 28, 13, 9, 256) };
        let bc1 = PlacedFootprint { format: 71, ..rgba };
        let bc7 = PlacedFootprint { format: 98, width: 3, height: 2, ..rgba };

        for (fp, at, size) in [
            (rgba, [0; 3], [13, 9, 5]),
            (rgba, [3, 2, 1], [7, 4, 3]),
            (rgba, [12, 8, 4], [1, 1, 1]),
            (bc1, [4, 4, 2], [9, 5, 3]),
            (bc1, [13, 8, 4], [1, 1, 1]),
            (bc7, [0; 3], [3, 2, 5]),
            (rgba, [13, 2, 1], [0, 4, 2]),
            (rgba, [2, 9, 1], [4, 0, 2]),
            (rgba, [2, 1, 5], [4, 2, 0]),
            (rgba, [12, 8, 4], [2, 1, 1]),
            (bc1, [4, 8, 1], [1, 5, 1]),
            (rgba, [0, 0, 4], [1, 1, 2]),
            (PlacedFootprint { format: 0, ..rgba }, [0; 3], [1; 3]),
        ] {
            let expected = fp.rows(at, size).and_then(|rows| {
                let (last, bytes) = *rows.last()?;
                Some((rows.first()?.0, last.checked_add(bytes)?))
            });
            assert_eq!(fp.span(at, size), expected, "{fp:?} at {at:?} size {size:?}");
        }
    }

    #[test]
    fn footprint_span_checks_slice_offsets_and_exclusive_end() {
        let max = u32::MAX;
        let fp = PlacedFootprint { depth: 3, ..PlacedFootprint::new(0, 61, max, max, max) };
        // One slice and two row pitches reach u64::MAX exactly.
        assert_eq!(fp.span([max - 1, 1, 1], [1; 3]), Some((u64::MAX - 1, u64::MAX)));
        assert_eq!(fp.span([0, 2, 1], [1; 3]), None); // last byte end
        assert_eq!(fp.span([1, 2, 1], [0, 1, 1]), None); // x offset
        assert_eq!(fp.span([0, 1, 1], [1, 3, 1]), None); // last row offset
        assert_eq!(fp.span([0; 3], [1, 1, 3]), None); // last slice offset
    }

    #[test]
    fn footprint_span_for_a_512_by_512_by_64_copy() {
        let fp = PlacedFootprint { depth: 64, ..PlacedFootprint::new(512, 28, 512, 512, 2048) };
        assert_eq!(fp.span([0; 3], [512, 512, 64]), Some((0, 64 * 1024 * 1024)));
    }

    use crate::object::slot;

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.address() % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as it asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn resource_layout_uses_series_x_pipes_by_default() {
        let desc = ResourceDesc {
            layout: 0x11b, // SW_64KB_R_X
            ..texture(256, 256, 41, 1)
        };
        let texture = texture_layout(&desc).unwrap();
        assert_eq!(texture.planes[0].layout.offset(0, 21, 57, 0), Ok(0x4554));
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.address() };
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resource_registry_tracks_live_resources_across_create_and_release() {
        let null = std::ptr::null();
        let mut res = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut res,
        );
        assert_eq!(hr, S_OK);
        assert!(!res.is_null());

        let stack_dummy = [0u64; 4];
        let dummy_ptr = stack_dummy.as_ptr().cast::<crate::object::Object>();

        for mode in [
            ResourceRegistryMode::Off,
            ResourceRegistryMode::On,
            ResourceRegistryMode::Verify,
        ] {
            assert!(is_resource_in_mode(res, mode));
            assert!(!is_resource_in_mode(null.cast(), mode));
            assert!(!is_resource_in_mode(dummy_ptr, mode));
        }

        assert_eq!(slot::<Release>(res, 0x10)(res), 0);
        assert!(!is_resource_in_mode(res, ResourceRegistryMode::On));
    }

    #[test]
    fn resource_release_forgets_descriptor_views_before_address_reuse() {
        let null = std::ptr::null();
        let mut res = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &texture(16, 16, 28, 1),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut res,
        );
        assert_eq!(hr, S_OK);
        assert!(!res.is_null());

        let mut slots = [[0u32; 8]; 2];
        let srv_handle = slots[0].as_mut_ptr() as u64;
        let uav_handle = slots[1].as_mut_ptr() as u64;
        let key = res as usize;
        crate::descriptor::record(srv_handle, crate::descriptor::View::Shader(key, None));
        crate::descriptor::record(uav_handle, crate::descriptor::View::Unordered(key, 0, None));
        assert!(crate::descriptor::view(srv_handle).is_some());
        assert!(crate::descriptor::view(uav_handle).is_some());

        assert_eq!(slot::<Release>(res, 0x10)(res), 0);
        assert!(
            crate::descriptor::view(srv_handle).is_none(),
            "resource_release must immediately invalidate View::Shader in VIEWS"
        );
        assert!(
            crate::descriptor::view(uav_handle).is_none(),
            "resource_release must immediately invalidate View::Unordered in VIEWS"
        );
    }
}
