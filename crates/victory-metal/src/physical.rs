//! Shared-MTLBuffer physical heaps: title VA remapped onto the buffer's pages
//! (`mach_vm_remap`), detached with `mmap(MAP_FIXED|MAP_ANON)` — Johnny
//! `MetalPhysicalHeap` / `metal_detach_view`, with libc FFI (arm64 + x86).

use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};
use objc2::runtime::ProtocolObject;

/// XMem physical page (64 KiB). Remap itself needs only the kernel page (16 KiB).
const PAGE: usize = 64 << 10;
const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_SHARE: u32 = 0;

fn kernel_page() -> usize {
    super::mem::page_size()
}

fn page_aligned(n: usize) -> bool {
    let p = kernel_page();
    p != 0 && n.is_multiple_of(p)
}

unsafe extern "C" {
    fn mach_task_self() -> u32;
    #[allow(clippy::too_many_arguments)]
    fn mach_vm_remap(
        target: u32,
        addr: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_task: u32,
        src_addr: u64,
        copy: i32,
        cur: *mut i32,
        max: *mut i32,
        inherit: u32,
    ) -> i32;
}

/// Shared Metal buffer backing a physical section of `len` bytes (64 KiB aligned).
pub struct MetalPhysicalHeap {
    _buf: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    address: usize,
    len: usize,
    gpu: u64,
}

// SAFETY: the buffer is process-owned Metal state; XMem shares the heap across title threads
// the same way `PagePool` is shared (CPU pointer + length only on the hot path).
unsafe impl Send for MetalPhysicalHeap {}
unsafe impl Sync for MetalPhysicalHeap {}

impl MetalPhysicalHeap {
    pub fn new(len: usize) -> Option<Self> {
        if len == 0 || !len.is_multiple_of(PAGE) {
            return None;
        }
        let dev = MTLCreateSystemDefaultDevice()?;
        let buf = dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
        let address = buf.contents().as_ptr() as usize;
        if address == 0 || !page_aligned(address) {
            return None;
        }
        let gpu = buf.gpuAddress();
        Some(Self {
            _buf: buf,
            address,
            len,
            gpu,
        })
    }

    pub fn cpu_address(&self) -> usize {
        self.address
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn gpu_address(&self) -> u64 {
        self.gpu
    }

    pub fn slice(&self, offset: usize) -> (usize, u64) {
        (self.address + offset, self.gpu + offset as u64)
    }

    /// # Safety
    /// Caller owns `[at, at+len)` and keeps this heap alive while the view is mapped.
    pub unsafe fn alias_view(&self, at: usize, offset: usize, len: usize) -> bool {
        // XMem units are 64 KiB; mach_vm_remap needs kernel-page alignment only.
        if at == 0
            || len == 0
            || !len.is_multiple_of(PAGE)
            || !offset.is_multiple_of(PAGE)
            || !page_aligned(at)
            || !page_aligned(self.address + offset)
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        let mut to = at as u64;
        let (mut cur, mut max) = (0i32, 0i32);
        // SAFETY: caller owns the destination; source is in this live shared buffer.
        let r = unsafe {
            mach_vm_remap(
                mach_task_self(),
                &mut to,
                len as u64,
                0,
                VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                mach_task_self(),
                (self.address + offset) as u64,
                0,
                &mut cur,
                &mut max,
                VM_INHERIT_SHARE,
            )
        };
        r == 0 && to == at as u64
    }
}

/// # Safety
/// Caller owns the committed reservation covering `[at, at+len)`.
pub unsafe fn metal_detach_view(at: usize, len: usize) -> bool {
    if at == 0 || len == 0 || !page_aligned(at) || !len.is_multiple_of(PAGE) {
        return false;
    }
    let flags = libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_ANON;
    // SAFETY: caller owns the range; MAP_FIXED|ANON replaces it with fresh private pages.
    let p = unsafe {
        libc::mmap(
            at as *mut libc::c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            -1,
            0,
        )
    };
    p != libc::MAP_FAILED && p as usize == at
}

/// `VICTORY_METAL_PHYSICAL_HEAPS=1` (off by default): XMem physical sections as shared MTLBuffers.
pub fn metal_physical_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("VICTORY_METAL_PHYSICAL_HEAPS").as_deref(),
            Ok("1") | Ok("on") | Ok("true")
        ) && MTLCreateSystemDefaultDevice().is_some();
        if on {
            tracing::info!(
                "VICTORY_METAL_PHYSICAL_HEAPS: physical-section heaps are shared MTLBuffers \
                 (mach_vm_remap onto buffer pages; mmap detach)"
            );
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_and_detach_roundtrip() {
        let Some(heap) = MetalPhysicalHeap::new(PAGE) else {
            eprintln!("skipped: no Metal device");
            return;
        };
        // 64 KiB-aligned destination (XMem page); mmap alone is only kernel-page aligned.
        let dest = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                PAGE * 2,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(dest, libc::MAP_FAILED);
        let at = (dest as usize + PAGE - 1) & !(PAGE - 1);
        // SAFETY: `at` is our mmap; heap stays alive.
        assert!(unsafe { heap.alias_view(at, 0, PAGE) });
        // SAFETY: write through the aliased view into the Metal buffer pages.
        unsafe {
            *(at as *mut u32) = 0xA1B2_C3D4;
            assert_eq!(*(heap.cpu_address() as *const u32), 0xA1B2_C3D4);
        }
        // SAFETY: we own `at`.
        assert!(unsafe { metal_detach_view(at, PAGE) });
        // SAFETY: detached pages are private; heap pages unchanged.
        unsafe {
            assert_eq!(*(heap.cpu_address() as *const u32), 0xA1B2_C3D4);
            libc::munmap(dest, PAGE * 2);
        }
    }

    #[test]
    fn rejects_misaligned() {
        let Some(heap) = MetalPhysicalHeap::new(PAGE) else {
            return;
        };
        // SAFETY: deliberately invalid args; must not remap.
        assert!(!unsafe { heap.alias_view(1, 0, PAGE) });
        assert!(!unsafe { metal_detach_view(0, PAGE) });
    }
}
