//! Small blocks of graphics memory: memory below 2^40 that the native host's GPU reaches (a
//! physical-page pool behind it), handed out a few bytes at a time.
//!
//! What a command list hands the title for the CPU to write and the GPU to read at the same
//! address (`ID3D12GraphicsCommandList` method 0x4a0, `baremetal_gpu::list`) comes from here. The
//! ray-tracing structure builder builds its geometry descriptions there, and its update pass
//! (compute `5062bc7a48e842f8`) reads them through a root view. From the host heap those blocks lay
//! above 2^40 (`0x7f…`) in memory no pool backs: the GPU read zeros, the update left every
//! structure's counts and box wrong, the later passes wrote over neighbouring structures, and a
//! copy pass looped to its limit on the wrong counts (#23, #54).
//!
//! Memory comes from [`graphics_alloc`] (committed `XMemVirtualAlloc` graphics memory) in chunks
//! of [`CHUNK`]. Blocks up to [`LARGE`] are size-classed: a class carves spans of whole 64 KiB
//! granules into blocks kept on a free list of its own (outside the blocks: a late write into a
//! freed block spoils only its bytes); each granule records its span's class and
//! start, so a pointer anywhere in a block finds the block (an aligned block is handed out inside
//! a larger one). Larger blocks get graphics memory of their own. One lock for all of it.
//!
//! shortcut: spans are never given back to their chunk, so a class keeps the most it ever held;
//! return empty spans if these blocks are seen to grow without bound.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use super::xmem::{graphics_alloc, graphics_free};

const GRANULE: usize = 64 << 10;
/// Graphics memory asked for at once for the size-classed blocks.
const CHUNK: usize = 64 << 20;
/// Blocks larger than this have graphics memory of their own.
const LARGE: usize = 1 << 20;
/// The alignment every block has, as the host heap's.
const MIN_ALIGN: usize = 16;

/// The block sizes: 16 to 256 by 16, then four a power of two up to [`LARGE`].
fn classes() -> &'static [usize] {
    static CLASSES: OnceLock<Vec<usize>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        let mut c: Vec<usize> = (1..=16).map(|k| k * 16).collect();
        let mut base = 256;
        while base < LARGE {
            c.extend((1..=4).map(|k| base + k * base / 4));
            base *= 2;
        }
        c
    })
}

struct Chunk {
    base: usize,
    /// Bytes handed to spans so far.
    used: usize,
    /// Per granule: its span's class index plus one (0: not in a span yet).
    class: Vec<u16>,
    /// Per granule: the first granule of its span.
    start: Vec<u16>,
}

#[derive(Default)]
struct Heap {
    chunks: Vec<Chunk>,
    /// Per class: its free blocks.
    free: Vec<Vec<usize>>,
    /// Blocks with memory of their own: base and length.
    large: BTreeMap<usize, usize>,
}

static HEAP: Mutex<Option<Heap>> = Mutex::new(None);

fn heap() -> std::sync::MutexGuard<'static, Option<Heap>> {
    HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

impl Heap {
    /// The chunk holding `p`, and the block of a size-classed span that does: its start and size.
    fn block(&self, p: usize) -> Option<(usize, usize)> {
        let c = self.chunks.iter().find(|c| p >= c.base && p < c.base + CHUNK)?;
        let g = (p - c.base) / GRANULE;
        let class = usize::from(c.class[g]).checked_sub(1)?;
        let size = classes()[class];
        let span = c.base + usize::from(c.start[g]) * GRANULE;
        Some((span + (p - span) / size * size, size))
    }

    /// A block of class `k`, carving a new span when its list is empty.
    fn take(&mut self, k: usize) -> Option<usize> {
        if self.free.len() < classes().len() {
            self.free.resize_with(classes().len(), Vec::new);
        }
        if self.free[k].is_empty() {
            self.carve(k)?;
        }
        self.free[k].pop()
    }

    fn carve(&mut self, k: usize) -> Option<()> {
        let size = classes()[k];
        let span = (size * 4).next_multiple_of(GRANULE).max(GRANULE);
        if self.chunks.last().is_none_or(|c| c.used + span > CHUNK) {
            let base = graphics_alloc(CHUNK, GRANULE);
            if base.is_null() {
                return None;
            }
            let n = CHUNK / GRANULE;
            self.chunks.push(Chunk { base: base as usize, used: 0, class: vec![0; n], start: vec![0; n] });
        }
        let c = self.chunks.last_mut().expect("made above");
        let first = c.used / GRANULE;
        for g in first..first + span / GRANULE {
            c.class[g] = k as u16 + 1;
            c.start[g] = first as u16;
        }
        let at = c.base + c.used;
        c.used += span;
        // Pushed last to first, so blocks go out in address order.
        self.free[k].extend((0..span / size).rev().map(|i| at + i * size));
        Some(())
    }
}

/// [`alloc`] for `baremetal_gpu::resource::use_graphics_blocks`: null when graphics memory cannot
/// give the block. Not zeroed (a block is reused).
pub fn block_alloc(size: usize, align: usize) -> *mut u8 {
    alloc(size.max(1), align).map_or(std::ptr::null_mut(), |p| p as *mut u8)
}

/// Gives back what [`block_alloc`] returned.
pub fn block_free(p: *mut u8) {
    let ours = free(p as usize);
    debug_assert!(ours, "{p:p} is no graphics block");
}

/// `size` bytes aligned to `align` (a power of two), or `None` when graphics memory cannot give
/// them.
fn alloc(size: usize, align: usize) -> Option<usize> {
    let align = align.max(MIN_ALIGN);
    let mut guard = heap();
    let h = guard.get_or_insert_with(Heap::default);
    // An over-aligned block is a larger one, handed out at its first aligned address.
    let need = if align > MIN_ALIGN { size.checked_add(align - MIN_ALIGN)? } else { size };
    if need <= LARGE {
        let k = classes().partition_point(|&c| c < need);
        let b = h.take(k)?;
        return Some(b.next_multiple_of(align));
    }
    let len = size.checked_next_multiple_of(GRANULE)?;
    let base = graphics_alloc(len, align.max(GRANULE));
    if base.is_null() {
        return None;
    }
    h.large.insert(base as usize, len);
    Some(base as usize)
}

/// Gives `p` back if it is ours (false: not one of these blocks).
fn free(p: usize) -> bool {
    let mut guard = heap();
    let Some(h) = guard.as_mut() else { return false };
    if let Some((b, size)) = h.block(p) {
        let k = classes().partition_point(|&c| c < size);
        h.free[k].push(b);
        return true;
    }
    if h.large.remove(&p).is_some() {
        drop(guard);
        graphics_free(p as *mut u8);
        return true;
    }
    false
}

/// The bytes usable from `p` on, if `p` is ours.
#[cfg(test)]
fn usable(p: usize) -> Option<usize> {
    let guard = heap();
    let h = guard.as_ref()?;
    if let Some((b, size)) = h.block(p) {
        return Some(b + size - p);
    }
    h.large.get(&p).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heap is the process's: one test at a time, so none takes another's freed block.
    static ONE: Mutex<()> = Mutex::new(());

    #[test]
    fn blocks_lie_below_2_to_the_40_and_are_found_from_inside() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = Vec::new();
        for (i, size) in [1, 16, 17, 100, 256, 257, 4000, 70_000, 300_000, LARGE, LARGE + 1, 3 << 20].into_iter().enumerate() {
            let p = alloc(size, 16).expect("graphics memory");
            assert!(p < 1 << 40, "{size}: {p:#x}");
            assert_eq!(p % 16, 0);
            let n = usable(p).expect("ours");
            assert!(n >= size, "{size}: {n}");
            // SAFETY: `n` usable bytes from `p`.
            unsafe { std::ptr::write_bytes(p as *mut u8, i as u8, n) };
            held.push((p, n, i as u8));
        }
        // Blocks do not overlap: each still holds its own byte.
        for &(p, n, v) in &held {
            // SAFETY: as written above.
            assert!(unsafe { std::slice::from_raw_parts(p as *const u8, n) }.iter().all(|&b| b == v));
        }
        for &(p, ..) in &held {
            assert!(free(p));
        }
        assert!(!free(0x1000), "not ours");
        assert_eq!(usable(0x1000), None);
    }

    #[test]
    fn an_aligned_block_is_freed_by_its_own_address_and_reused() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let p = alloc(100, 4096).expect("graphics memory");
        assert_eq!(p % 4096, 0);
        assert!(usable(p).unwrap() >= 100);
        assert!(free(p));
        let a = alloc(48, 16).unwrap();
        assert!(free(a));
        assert_eq!(alloc(48, 16).unwrap(), a, "a freed block is handed out again");
        assert!(free(a));
    }
}
