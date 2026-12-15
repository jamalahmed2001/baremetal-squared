//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::xmem_posix::{BOOL, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, find_export};
pub use super::xmem_posix::{BasicInformation, XMemVirtualAlloc, XMemVirtualQuery};
#[cfg(target_os = "macos")]
pub(crate) use super::xmem_posix::{commit_if_reserved, forget_physical};

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
pub(super) const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
pub(super) const PAGES_64K_BIT: u32 = 0x40_0000;
pub(super) const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
pub(super) const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
pub(super) const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (the
/// title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
pub(super) fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        // An arm64 macOS process cannot map below 4 GiB (its `__PAGEZERO` is that size and the kernel insists): the
        // request is served from above, and a title that keeps the address in 32 bits fails where it truncates it.
        _ if cfg!(all(target_os = "macos", target_arch = "aarch64")) => return (1 << 32, (1 << 40) - 1),
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
/// The allocator id (8 bits at 16); 128 is the GPU's own (`baremetal_gpu::resource`).
const ALLOCATOR_SHIFT: u64 = 16;
const GRAPHICS_ALLOCATOR: u64 = 128;

/// Blocks [`XMemAllocDefault`] took from graphics memory: a free gives them back there.
fn graphics_blocks() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    static BLOCKS: std::sync::Mutex<std::collections::BTreeSet<usize>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                let at = export(base, c"__XMemAllocationHooks__");
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// Address of a named export of the mapped image at `base`, 0 if none.
fn export(base: usize, name: &std::ffi::CStr) -> usize {
    {
        // SAFETY: a mapped image.
        unsafe { find_export(base, name) }.unwrap_or(0)
    }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            unsafe { crate::title::call(hook, &[size as u64, attributes]) as usize as *mut c_void }
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            unsafe { crate::title::call(hook, &[address as u64, attributes]) };
        }
    }
}

/// Zeroed graphics memory for what the GPU side allocates itself (heaps, committed resources of a
/// title without an allocator): committed `XMemVirtualAlloc` graphics memory, which has a
/// physical-page pool behind it, so the native host's GPU reaches it at its title address. Null
/// for an alignment such memory cannot give (the caller falls back to the host heap).
pub fn graphics_alloc(size: usize, align: usize) -> *mut u8 {
    const KIB_64: usize = 64 << 10;
    const MIB_2: usize = 2 << 20;
    let pages = match align {
        0..=KIB_64 => 0,
        a if a <= MIB_2 => PAGES_2M,
        _ => return std::ptr::null_mut(),
    };
    XMemVirtualAlloc(
        std::ptr::null_mut(),
        size,
        MEM_RESERVE | MEM_COMMIT | pages,
        GRAPHICS,
        PAGE_READWRITE,
    )
    .cast()
}

/// Gives back what [`graphics_alloc`] returned.
pub fn graphics_free(address: *mut u8) {
    super::xmem_posix::release_reservation(address as usize);
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    // The GPU's own allocator id (what `baremetal_gpu::resource` asks committed resources' memory
    // with, and a title's hook hands on to this routine): graphics memory, which the native
    // host's GPU reaches. From the host heap it was memory no pool backs, and every copy from or
    // into such a buffer was dropped (the title's exposure read-back and the three
    // textures it uploads each frame).
    if attributes >> ALLOCATOR_SHIFT & 0xFF == GRAPHICS_ALLOCATOR {
        let block = graphics_alloc(size, 1 << (attributes >> ALIGNMENT_SHIFT & 0x1f));
        if !block.is_null() {
            graphics_blocks().insert(block as usize);
            use baremetal_gpu::native::cpu_kind::{self, Kind, Said};
            cpu_kind::record(block as u64, size as u64, Kind::from_attributes(attributes), Said::MemType((attributes >> 29 & 0xf) as u8));
            return block.cast();
        }
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        baremetal_gpu::native::freed::record_alloc(user as u64, size as u64);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if graphics_blocks().remove(&(address as usize)) {
            graphics_free(address.cast());
            return;
        }
        if attributes & ALLOC_32BIT != 0 {
            super::xmem_posix::release_reservation(address as usize);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        // The layout's size includes the alignment prefix before `user`; the freed payload is the rest.
        baremetal_gpu::native::freed::record_free(user as u64, (size - align) as u64);
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages are in `xmem_physical` (also served on macOS).
pub use super::xmem_physical::*;

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let used = baremetal_platform::mem::footprint();
    let (gpu_optimal, standard) = baremetal_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: used,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = baremetal_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    // BAREMETAL_FAULT_STACK: a fault on title memory the host gave back names the release.
    #[cfg(target_os = "macos")]
    super::xmem_released::install();
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        // An arm64 macOS process cannot reach the low 4 GiB: the request is served from above it.
        if !p.is_null() && (p as usize) < 1 << 32 {
            assert!(!p.is_null() && (p as usize) < 1 << 32);
            XMemFree(p, ALLOC_32BIT);
        }
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = baremetal_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

}
