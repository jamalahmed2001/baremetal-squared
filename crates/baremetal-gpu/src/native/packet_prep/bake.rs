//! Read recorded bake inputs before the submission enters HoldSync.
use super::{MetalList, segments};
use crate::descriptor::View;
use crate::native::descriptors::{Decoded, Res, decode};
use crate::native::glue::{Lists, MetalTitle, with_title};
use crate::native::list::{Cmd, NativeList};
use crate::native::memory::PoolTable;
use crate::native::textures::{bake::*, helpers};
use crate::object::This;
use baremetal_metal::metal::Metal;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

struct Snapshot {
    memory: Arc<PoolTable>,
    memory_epoch: u64,
    resource_epoch: u64,
    buffers: Arc<HashMap<usize, Res<()>>>,
}

struct Input<'a> {
    snap: &'a Snapshot,
    tables: RefCell<HashSet<HeapRead>>,
    block: RefCell<Vec<u8>>,
    observations: RefCell<Observations>,
}

type ObservedKey = (u64, usize, Option<usize>);

#[derive(Default)]
struct Observations {
    ranges: Vec<Observed>,
    seen: baremetal_core::fast_hash::HashMap<ObservedKey, Option<u64>>,
    conflict: bool,
}

#[derive(Clone, Copy)]
struct Observed {
    address: u64,
    len: usize,
    hash: Option<u64>,
    descriptor_stride: Option<usize>,
}

trait ByteSource {
    fn len(&self) -> usize;
    fn read_u64(&self, off: usize) -> u64;
    fn read_u32(&self, off: usize) -> u32;
    fn read_u8(&self, off: usize) -> u8;
}

struct SliceSource<'a>(&'a [u8]);

impl ByteSource for SliceSource<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn read_u64(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().expect("8 bytes"))
    }

    #[inline(always)]
    fn read_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().expect("4 bytes"))
    }

    #[inline(always)]
    fn read_u8(&self, off: usize) -> u8 {
        self.0[off]
    }
}

struct VolatilePtrSource {
    ptr: *const u8,
    len: usize,
    aligned8: bool,
    aligned4: bool,
}

impl VolatilePtrSource {
    #[inline(always)]
    unsafe fn new(ptr: *const u8, len: usize) -> Self {
        let addr = ptr as usize;
        Self {
            ptr,
            len,
            aligned8: (addr & 7) == 0,
            aligned4: (addr & 3) == 0,
        }
    }
}

impl ByteSource for VolatilePtrSource {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn read_u64(&self, off: usize) -> u64 {
        if self.aligned8 && (off & 7) == 0 {
            // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable; aligned to 8 bytes.
            u64::from_le(unsafe { self.ptr.add(off).cast::<u64>().read_volatile() })
        } else {
            // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable; `[u8; 8]` has align 1.
            u64::from_le_bytes(unsafe { self.ptr.add(off).cast::<[u8; 8]>().read_volatile() })
        }
    }

    #[inline(always)]
    fn read_u32(&self, off: usize) -> u32 {
        if self.aligned4 && (off & 3) == 0 {
            // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable; aligned to 4 bytes.
            u32::from_le(unsafe { self.ptr.add(off).cast::<u32>().read_volatile() })
        } else {
            // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable; `[u8; 4]` has align 1.
            u32::from_le_bytes(unsafe { self.ptr.add(off).cast::<[u8; 4]>().read_volatile() })
        }
    }

    #[inline(always)]
    fn read_u8(&self, off: usize) -> u8 {
        // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable.
        unsafe { self.ptr.add(off).read_volatile() }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_crc() -> bool {
    #[cfg(target_feature = "crc")]
    {
        true
    }
    #[cfg(not(target_feature = "crc"))]
    {
        static CRC: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        match CRC.load(Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let ok = std::arch::is_aarch64_feature_detected!("crc");
                CRC.store(if ok { 1 } else { 2 }, Relaxed);
                ok
            }
        }
    }
}

/// True when bytes `0..8` of a 32-byte resource slot hold a lock-free direct-guest V# header
/// (`VIEW_TAG` + `DIRECT_GUEST_INDEX` / `DIRECT_GUEST_UAV_INDEX`). Direct-guest slots carry their
/// check word and 16-byte V# payload in bytes `12..32`, so strided hashing must cover all 32 bytes.
#[inline(always)]
fn is_direct_guest_lo(lo: u64) -> bool {
    #[cfg(target_os = "macos")]
    {
        const VIEW_TAG: u64 = baremetal_backend::guest_descriptor::VIEW_TAG as u64;
        const DIRECT_SRV_LO: u64 =
            VIEW_TAG | ((crate::descriptor::DIRECT_GUEST_INDEX as u64) << 32);
        const DIRECT_UAV_LO: u64 =
            VIEW_TAG | ((crate::descriptor::DIRECT_GUEST_UAV_INDEX as u64) << 32);
        lo == DIRECT_SRV_LO || lo == DIRECT_UAV_LO
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = lo;
        false
    }
}

/// Dual-polynomial hardware CRC32 (Castagnoli + IEEE) giving a 64-bit digest.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn hash_source_crc<S: ByteSource>(src: &S, descriptor_stride: Option<usize>) -> u64 {
    use std::arch::aarch64::{__crc32b, __crc32cb, __crc32cd, __crc32cw, __crc32d, __crc32w};
    let len = src.len();
    let (mut c0, mut c1) = (0u32, 0x9e37_79b9u32);
    let (mut d0, mut d1) = (0x85eb_ca6bu32, 0xc2b2_ae35u32);
    if let Some(stride) = descriptor_stride.filter(|&s| s > 0) {
        let mut off = 0usize;
        let step2 = stride.saturating_mul(2);
        while off.saturating_add(stride).saturating_add(12) <= len {
            let lo0 = src.read_u64(off);
            let hi0 = src.read_u32(off + 8);
            c0 = __crc32cd(c0, lo0);
            c1 = __crc32d(c1, lo0);
            c0 = __crc32cw(c0, hi0);
            c1 = __crc32w(c1, hi0);
            if is_direct_guest_lo(lo0) && off + 32 <= len {
                let chk0 = src.read_u32(off + 12);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let t0 = src.read_u64(off + 16);
                let t1 = src.read_u64(off + 24);
                c0 = __crc32cw(c0, chk0);
                c1 = __crc32w(c1, chk0);
                c0 = __crc32cd(c0, t0);
                c1 = __crc32d(c1, t0);
                c0 = __crc32cd(c0, t1);
                c1 = __crc32d(c1, t1);
            }

            let s1 = off + stride;
            let lo1 = src.read_u64(s1);
            let hi1 = src.read_u32(s1 + 8);
            d0 = __crc32cd(d0, lo1);
            d1 = __crc32d(d1, lo1);
            d0 = __crc32cw(d0, hi1);
            d1 = __crc32w(d1, hi1);
            if is_direct_guest_lo(lo1) && s1 + 32 <= len {
                let chk1 = src.read_u32(s1 + 12);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let t0 = src.read_u64(s1 + 16);
                let t1 = src.read_u64(s1 + 24);
                d0 = __crc32cw(d0, chk1);
                d1 = __crc32w(d1, chk1);
                d0 = __crc32cd(d0, t0);
                d1 = __crc32d(d1, t0);
                d0 = __crc32cd(d0, t1);
                d1 = __crc32d(d1, t1);
            }

            off += step2;
        }
        if off + 12 <= len {
            let lo = src.read_u64(off);
            let hi = src.read_u32(off + 8);
            c0 = __crc32cd(c0, lo);
            c1 = __crc32d(c1, lo);
            c0 = __crc32cw(c0, hi);
            c1 = __crc32w(c1, hi);
            if is_direct_guest_lo(lo) && off + 32 <= len {
                let chk = src.read_u32(off + 12);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let t0 = src.read_u64(off + 16);
                let t1 = src.read_u64(off + 24);
                c0 = __crc32cw(c0, chk);
                c1 = __crc32w(c1, chk);
                c0 = __crc32cd(c0, t0);
                c1 = __crc32d(c1, t0);
                c0 = __crc32cd(c0, t1);
                c1 = __crc32d(c1, t1);
            }
            off += stride;
        }
        if off < len {
            let mut p = off;
            let end = (off + 12).min(len);
            if p + 8 <= end {
                let q = src.read_u64(p);
                c0 = __crc32cd(c0, q);
                c1 = __crc32d(c1, q);
                p += 8;
            }
            if p + 4 <= end {
                let w = src.read_u32(p);
                c0 = __crc32cw(c0, w);
                c1 = __crc32w(c1, w);
                p += 4;
            }
            while p < end {
                let b = src.read_u8(p);
                c0 = __crc32cb(c0, b);
                c1 = __crc32b(c1, b);
                p += 1;
            }
        }
    } else {
        let mut off = 0usize;
        while off + 16 <= len {
            let q0 = src.read_u64(off);
            let q1 = src.read_u64(off + 8);
            c0 = __crc32cd(c0, q0);
            c1 = __crc32d(c1, q0);
            d0 = __crc32cd(d0, q1);
            d1 = __crc32d(d1, q1);
            off += 16;
        }
        if off + 8 <= len {
            let q = src.read_u64(off);
            c0 = __crc32cd(c0, q);
            c1 = __crc32d(c1, q);
            off += 8;
        }
        if off + 4 <= len {
            let w = src.read_u32(off);
            c0 = __crc32cw(c0, w);
            c1 = __crc32w(c1, w);
            off += 4;
        }
        while off < len {
            let b = src.read_u8(off);
            c0 = __crc32cb(c0, b);
            c1 = __crc32b(c1, b);
            off += 1;
        }
    }
    c0 = __crc32cw(c0, d0);
    c1 = __crc32w(c1, d1);
    c0 = __crc32cd(c0, len as u64);
    c1 = __crc32d(c1, len as u64);
    (u64::from(c1) << 32) | u64::from(c0)
}

#[inline(always)]
fn fx_fold(h: u64, w: u64) -> u64 {
    const MUL: u64 = 0x517c_c1b7_2722_0a95;
    (h.rotate_left(5) ^ w).wrapping_mul(MUL)
}

fn hash_source_fx<S: ByteSource>(src: &S, descriptor_stride: Option<usize>) -> u64 {
    let len = src.len();
    let (mut h0, mut h1) = (0u64, 0x9e37_79b9_7f4a_7c15u64);
    if let Some(stride) = descriptor_stride.filter(|&s| s > 0) {
        let mut off = 0usize;
        let step2 = stride.saturating_mul(2);
        while off.saturating_add(stride).saturating_add(12) <= len {
            let lo0 = src.read_u64(off);
            let hi0 = u64::from(src.read_u32(off + 8));
            h0 = fx_fold(h0, lo0);
            h0 = fx_fold(h0, hi0);
            if is_direct_guest_lo(lo0) && off + 32 <= len {
                let chk0 = u64::from(src.read_u32(off + 12));
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                h0 = fx_fold(h0, chk0);
                h0 = fx_fold(h0, src.read_u64(off + 16));
                h0 = fx_fold(h0, src.read_u64(off + 24));
            }

            let s1 = off + stride;
            let lo1 = src.read_u64(s1);
            let hi1 = u64::from(src.read_u32(s1 + 8));
            h1 = fx_fold(h1, lo1);
            h1 = fx_fold(h1, hi1);
            if is_direct_guest_lo(lo1) && s1 + 32 <= len {
                let chk1 = u64::from(src.read_u32(s1 + 12));
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                h1 = fx_fold(h1, chk1);
                h1 = fx_fold(h1, src.read_u64(s1 + 16));
                h1 = fx_fold(h1, src.read_u64(s1 + 24));
            }

            off += step2;
        }
        if off + 12 <= len {
            let lo = src.read_u64(off);
            h0 = fx_fold(h0, lo);
            h0 = fx_fold(h0, u64::from(src.read_u32(off + 8)));
            if is_direct_guest_lo(lo) && off + 32 <= len {
                let chk = u64::from(src.read_u32(off + 12));
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                h0 = fx_fold(h0, chk);
                h0 = fx_fold(h0, src.read_u64(off + 16));
                h0 = fx_fold(h0, src.read_u64(off + 24));
            }
            off += stride;
        }
        if off < len {
            let mut p = off;
            let end = (off + 12).min(len);
            if p + 8 <= end {
                h0 = fx_fold(h0, src.read_u64(p));
                p += 8;
            }
            if p + 4 <= end {
                h0 = fx_fold(h0, u64::from(src.read_u32(p)));
                p += 4;
            }
            while p < end {
                h0 = fx_fold(h0, u64::from(src.read_u8(p)));
                p += 1;
            }
        }
    } else {
        let mut off = 0usize;
        while off + 16 <= len {
            h0 = fx_fold(h0, src.read_u64(off));
            h1 = fx_fold(h1, src.read_u64(off + 8));
            off += 16;
        }
        if off + 8 <= len {
            h0 = fx_fold(h0, src.read_u64(off));
            off += 8;
        }
        if off + 4 <= len {
            h0 = fx_fold(h0, u64::from(src.read_u32(off)));
            off += 4;
        }
        while off < len {
            h0 = fx_fold(h0, u64::from(src.read_u8(off)));
            off += 1;
        }
    }
    fx_fold(fx_fold(h0, h1), len as u64)
}

#[inline]
fn hash_observed_source<S: ByteSource>(src: &S, descriptor_stride: Option<usize>) -> u64 {
    #[cfg(target_arch = "aarch64")]
    if has_crc() {
        // SAFETY: `has_crc()` confirmed ARMv8 CRC32 support on this CPU.
        return unsafe { hash_source_crc(src, descriptor_stride) };
    }
    hash_source_fx(src, descriptor_stride)
}

#[inline]
fn hash_observed_slice(bytes: &[u8], descriptor_stride: Option<usize>) -> u64 {
    hash_observed_source(&SliceSource(bytes), descriptor_stride)
}

#[inline]
unsafe fn hash_observed_ptr(
    ptr: *const u8,
    len: usize,
    descriptor_stride: Option<usize>,
) -> u64 {
    // SAFETY: caller guarantees `ptr..ptr+len` is mapped readable.
    let src = unsafe { VolatilePtrSource::new(ptr, len) };
    hash_observed_source(&src, descriptor_stride)
}

fn hash_title_range(
    memory: &PoolTable,
    address: u64,
    len: usize,
    descriptor_stride: Option<usize>,
    scratch: &mut Vec<u8>,
) -> Option<u64> {
    if len == 0 || address == 0 {
        return None;
    }
    if let Some(hash) = memory.with_linear_mapping(address, len as u64, |_, ptr, _| {
        // SAFETY: `with_linear_mapping` holds `PoolTable`'s read lock over a linear mapping
        // covering `ptr..ptr + len`; volatile reads handle concurrent title stores safely.
        unsafe { hash_observed_ptr(ptr, len, descriptor_stride) }
    }) {
        return Some(hash);
    }
    scratch.resize(len, 0);
    #[cfg(target_os = "macos")]
    let _read = baremetal_metal::frame_time::Timer::counted(
        baremetal_metal::frame_time::Metric::SafeRead,
        baremetal_metal::frame_time::Metric::SafeReads,
    );
    crate::native::safe_read(address as *const u8, scratch)
        .then(|| hash_observed_slice(scratch, descriptor_stride))
}

impl Observations {
    fn record(
        &mut self,
        address: u64,
        bytes: &[u8],
        readable: bool,
        descriptor_stride: Option<usize>,
    ) {
        let len = bytes.len();
        let hash = readable.then(|| hash_observed_slice(bytes, descriptor_stride));
        let key = (address, len, descriptor_stride);
        match self.seen.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                if *entry.get() != hash {
                    self.conflict = true;
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(hash);
                self.ranges.push(Observed {
                    address,
                    len,
                    hash,
                    descriptor_stride,
                });
            }
        }
    }

    fn validate_one(
        range: &Observed,
        memory: &PoolTable,
        scratch: &mut Vec<u8>,
    ) -> Option<Option<u64>> {
        #[cfg(test)]
        TEST_READS.with(|reads| reads.set(reads.get() + 1));
        let current = hash_title_range(
            memory,
            range.address,
            range.len,
            range.descriptor_stride,
            scratch,
        );
        (current != range.hash).then_some(current)
    }

    fn unchanged(
        &self,
        memory: &PoolTable,
        generation: u64,
        buffer_generation: u64,
        scratch: &mut Vec<u8>,
        check: bool,
    ) -> bool {
        if self.conflict && !check {
            return false;
        }
        if !check && self.ranges.len() >= 64 {
            let next = AtomicUsize::new(0);
            let mismatch = std::sync::atomic::AtomicBool::new(false);
            let ranges = &self.ranges;
            let work = || {
                let mut local_scratch = Vec::new();
                loop {
                    if mismatch.load(Relaxed) {
                        break;
                    }
                    let idx = next.fetch_add(1, Relaxed);
                    let Some(range) = ranges.get(idx) else { break };
                    if Self::validate_one(range, memory, &mut local_scratch).is_some() {
                        mismatch.store(true, Relaxed);
                        break;
                    }
                }
            };
            if !helpers::run(&work) {
                work();
            }
            return !mismatch.load(Relaxed);
        }
        let mut unchanged = !self.conflict;
        for range in &self.ranges {
            if let Some(current) = Self::validate_one(range, memory, scratch) {
                if !check {
                    return false;
                }
                unchanged = false;
                tracing::info!(
                    source = if range.descriptor_stride.is_some() { "descriptor" } else { "buffer" },
                    address = range.address,
                    source_len = range.len,
                    old_hash = ?range.hash,
                    new_hash = ?current,
                    memory_generation = generation,
                    buffer_generation,
                    frame = crate::frame::current(),
                    "off-lock bake source changed"
                );
            }
        }
        unchanged
    }
}

fn merge_observations(pieces: &mut [Piece]) -> Observations {
    if pieces.len() == 1 {
        return std::mem::take(&mut pieces[0].observations);
    }
    let total: usize = pieces.iter().map(|p| p.observations.ranges.len()).sum();
    let mut merged = Observations {
        ranges: Vec::with_capacity(total),
        seen: baremetal_core::fast_hash::HashMap::with_capacity_and_hasher(
            total,
            Default::default(),
        ),
        conflict: false,
    };
    for piece in pieces {
        let obs = std::mem::take(&mut piece.observations);
        if obs.conflict {
            merged.conflict = true;
        }
        for range in obs.ranges {
            let key = (range.address, range.len, range.descriptor_stride);
            match merged.seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    if *entry.get() != range.hash {
                        merged.conflict = true;
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(range.hash);
                    merged.ranges.push(range);
                }
            }
        }
    }
    merged
}

impl ReadViews for Input<'_> {
    fn record(&self, table: HeapRead, index: usize) -> [u8; 12] {
        self.record_and_direct(table, index).0
    }

    fn slot(&self, table: HeapRead, index: usize) -> Option<[u8; 32]> {
        self.tables.borrow_mut().insert(table);
        if index >= table.count {
            return None;
        }
        let address = table.start + index as u64 * 32;
        let mut slot = [0u8; 32];
        let readable = read_title_bytes(&self.snap.memory, address, &mut slot);
        self.observations
            .borrow_mut()
            .record(address, &slot, readable, Some(32));
        readable.then_some(slot)
    }

    fn record_and_direct(&self, table: HeapRead, index: usize) -> ([u8; 12], Option<(u64, u32, bool)>) {
        self.tables.borrow_mut().insert(table);
        let mut slot = [0u8; 32];
        let mut direct = None;
        if index < table.count {
            let address = table.start + index as u64 * 32;
            let readable = read_title_bytes(&self.snap.memory, address, &mut slot);
            self.observations
                .borrow_mut()
                .record(address, &slot, readable, Some(32));
            let rec: [u8; 12] = slot[..12].try_into().expect("12 bytes");
            if readable && is_direct_guest_rec(&rec) {
                direct = decode_direct_guest_buf(&slot);
            }
            return (rec, direct);
        }
        ([0; 12], None)
    }

    fn records(&self, table: HeapRead, start: usize, end: usize, out: &mut Vec<[u8; 12]>) {
        let mut direct = Vec::new();
        self.records_with_direct(table, start, end, out, &mut direct);
    }

    fn records_with_direct(
        &self,
        table: HeapRead,
        start: usize,
        end: usize,
        out: &mut Vec<[u8; 12]>,
        direct: &mut Vec<(usize, (u64, u32, bool))>,
    ) {
        if start >= end {
            return;
        }
        self.tables.borrow_mut().insert(table);
        let mut block = self.block.borrow_mut();
        block.resize((end - start) * 32, 0);
        let address = table.start + start as u64 * 32;
        if read_title_bytes(&self.snap.memory, address, &mut block) {
            self.observations
                .borrow_mut()
                .record(address, &block, true, Some(32));
            for (k, raw_slot) in block.chunks_exact(32).enumerate() {
                let rec: [u8; 12] = raw_slot[..12].try_into().expect("12 bytes");
                if is_direct_guest_rec(&rec) {
                    let slot32: &[u8; 32] = raw_slot.try_into().expect("32 bytes");
                    if let Some(buf) = decode_direct_guest_buf(slot32) {
                        direct.push((k, buf));
                    }
                }
                out.push(rec);
            }
        } else {
            for (k, index) in (start..end).enumerate() {
                let (rec, buf) = self.record_and_direct(table, index);
                if let Some(buf) = buf {
                    direct.push((k, buf));
                }
                out.push(rec);
            }
        }
    }

    fn bytes(&self, memory: &PoolTable, address: u64, out: &mut [u8]) -> bool {
        let readable = read_title_bytes(memory, address, out);
        self.observations
            .borrow_mut()
            .record(address, out, readable, None);
        readable
    }

    fn buffer(&self, view: &View) -> Option<(u64, u32)> {
        match decode(view, &self.snap.buffers)? {
            Decoded::Buffer { addr, size } if addr != 0 && size != 0 => Some((addr, size)),
            _ => None,
        }
    }
}

type Shape = (u64, Vec<usize>, usize);
fn shape(list: &MetalList) -> Shape {
    (
        list.packet_epoch,
        segments(list)
            .map(|(segment, _)| segment.cmds.len())
            .collect(),
        list.fast.bake_draw_count(),
    )
}

struct Piece {
    shape: Shape,
    sources: DrawSources,
    dispatches: DrawSources,
    observations: Observations,
    tables: HashSet<HeapRead>,
}

pub(in crate::native) struct PreparedBake {
    snapshot: Snapshot,
    pieces: Vec<Piece>,
    observations: Observations,
    started: std::time::Instant,
}

impl PreparedBake {
    fn new(snapshot: Snapshot, mut pieces: Vec<Piece>, started: std::time::Instant) -> Self {
        let observations = merge_observations(&mut pieces);
        Self {
            snapshot,
            pieces,
            observations,
            started,
        }
    }
}

#[cfg(test)]
pub(in crate::native) fn test_scan(
    title: &mut MetalTitle,
    segment: &NativeList<Metal>,
    count: usize,
) -> (Vec<usize>, Vec<(u64, usize)>) {
    let memory = title.host.memory();
    let memory_epoch = memory.generation();
    let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
    let snap = Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
    };
    let reads = Input {
        snap: &snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    let first_read = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    let mut actual = Default::default();
    for _ in 0..count {
        let mut scan = ReadScan::new(snap.memory.clone());
        visit_segment(
            segment,
            &mut scan,
            &mut ReadScan::new(snap.memory.clone()),
            &reads,
        );
        *reads.observations.borrow_mut() = Observations::default();
        actual = std::hint::black_box(scan.found());
    }
    let prepared = began.elapsed();
    assert!(TEST_READS.with(std::cell::Cell::get) > first_read);
    let _lock = crate::native::glue::lock_for_test();
    let began = std::time::Instant::now();
    let mut expected = Default::default();
    for _ in 0..count {
        let mut scan = HeapDrawScan::new(snap.memory.clone());
        scan.visit_native_list(title, segment);
        expected = std::hint::black_box(scan.found());
    }
    let ordered = began.elapsed();
    drop(_lock);
    assert_eq!(actual, expected);

    let mut scan = ReadScan::new(snap.memory.clone());
    visit_segment(
        segment,
        &mut scan,
        &mut ReadScan::new(snap.memory.clone()),
        &reads,
    );
    let observations = reads.observations.into_inner();
    let tables = reads.tables.into_inner();
    let pieces = vec![Piece {
        shape: (0, vec![], 0),
        sources: scan.by_heap,
        tables,
        dispatches: Default::default(),
        observations,
    }];
    let _lock = crate::native::glue::lock_for_test();
    let initial = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    assert!(pieces[0].observations.unchanged(
        &snap.memory,
        snap.memory_epoch,
        snap.resource_epoch,
        &mut Vec::new(),
        false,
    ));
    let (draws, dispatches, heaps) = combine(title, pieces).expect("validated heap");
    finish_prepared_sources(title, draws, dispatches, &heaps, began);
    let apply = began.elapsed();
    let validation_reads = TEST_READS.with(std::cell::Cell::get) - initial;
    assert!(validation_reads > 0);
    eprintln!(
        "bake fixture: {count} one-draw scans, ordered {ordered:?}, prepared {prepared:?}, one validated locked apply {apply:?}, {validation_reads} validation reads"
    );
    actual
}

fn capture(list: &MetalList, snap: &Snapshot) -> Piece {
    let mut scan = ReadScan::new(snap.memory.clone());
    let mut dispatches = ReadScan::new(snap.memory.clone());
    let reads = Input {
        snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    for (segment, _) in segments(list) {
        visit_segment(segment, &mut scan, &mut dispatches, &reads);
    }
    list.fast
        .visit_bake_draws(&mut scan, &mut dispatches, &reads);
    Piece {
        shape: shape(list),
        sources: scan.by_heap,
        dispatches: dispatches.by_heap,
        observations: reads.observations.into_inner(),
        tables: reads.tables.into_inner(),
    }
}

fn visit_segment(
    segment: &NativeList<Metal>,
    draws: &mut ReadScan,
    dispatches: &mut ReadScan,
    reads: &Input<'_>,
) {
    for command in &segment.cmds {
        let (scan, binding, root, heap) = match command {
            Cmd::Draw {
                binding: Some(binding),
                root,
                heaps: (Some(heap), _),
                ..
            } if segment.may_bake => (&mut *draws, &**binding, root, heap),
            Cmd::Dispatch {
                pso,
                root,
                heaps: (Some(heap), _),
                ..
            } => {
                let Some(binding) = &pso.binding else {
                    continue;
                };
                (&mut *dispatches, binding, root, heap)
            }
            _ => continue,
        };
        scan.visit(
            reads,
            binding,
            HeapRead::new(heap.as_ref()),
            root.iter()
                .enumerate()
                .filter_map(|(i, root)| Some((i, ReadRoot::of(root.as_ref()?)?))),
            |_, _| {},
            false,
        );
    }
}

fn snapshot(title: &MetalTitle) -> Snapshot {
    let memory = title.host.memory();
    let memory_epoch = memory.generation();
    let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
    Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
    }
}

#[cfg(test)]
pub(in crate::native) fn test_write_between_bake_capture_and_apply(
    title: &mut MetalTitle,
    segment: NativeList<Metal>,
    write: impl FnOnce(),
) -> Vec<usize> {
    let list = crate::list::new_for_native_test();
    crate::list::native(list).lock().unwrap().list = segment;
    let make_packet = |title: &MetalTitle| {
        let snapshot = snapshot(title);
        let piece = capture(&crate::list::native(list).lock().unwrap(), &snapshot);
        PreparedBake::new(snapshot, vec![piece], std::time::Instant::now())
    };
    let lists = [list];
    let good = make_packet(title);
    let stale = make_packet(title);
    let check = make_packet(title);
    {
        let _lock = crate::native::glue::lock_for_test();
        assert!(apply_mode(title, &Lists::Live(&lists), Some(good), RecordMode::On));
    }
    write();
    let found = {
        let _lock = crate::native::glue::lock_for_test();
        assert!(!apply_mode(title, &Lists::Live(&lists), Some(stale), RecordMode::On));
        assert!(apply_mode(title, &Lists::Live(&lists), Some(check), RecordMode::Check));
        let mut ordered = HeapDrawScan::new(title.host.memory());
        super::super::list_local::scan_heap_draw_sources(title, &Lists::Live(&lists), &mut ordered, None);
        let found = ordered.found().0;
        title.finish_heap_draw_scan(ordered);
        found
    };
    crate::list::free_for_native_test(list);
    found
}

pub(in crate::native) fn prepare(lists: &Lists<'_>) -> Option<PreparedBake> {
    if !prepare_enabled() {
        return None;
    }
    match lists {
        Lists::Live(live) if live.iter().all(|list| list.is_null()) => return None,
        Lists::Owned(owned) if owned.is_empty() => return None,
        _ => {}
    }
    // Held segments are scanned under TITLE after apply; do not skip list capture for them.
    let snapshot = with_title(|title| snapshot(title))?;
    let started = std::time::Instant::now();
    match lists {
        Lists::Live(live) => {
            let ids: Vec<usize> = live
                .iter()
                .copied()
                .filter(|list| !list.is_null())
                .map(|list| list as usize)
                .collect();
            let pieces: Vec<OnceLock<Piece>> = (0..ids.len()).map(|_| OnceLock::new()).collect();
            let next = AtomicUsize::new(0);
            let work = || loop {
                let index = next.fetch_add(1, Relaxed);
                let Some(&raw) = ids.get(index) else { break };
                let list = crate::list::native(raw as This)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let _ = pieces[index].set(capture(&list, &snapshot));
            };
            if ids.len() < 2 || !helpers::run(&work) {
                work();
            }
            Some(PreparedBake::new(
                snapshot,
                pieces
                    .into_iter()
                    .map(|piece| piece.into_inner().unwrap())
                    .collect(),
                started,
            ))
        }
        Lists::Owned(owned) => {
            let pieces = owned.iter().map(|list| capture(list, &snapshot)).collect();
            Some(PreparedBake::new(snapshot, pieces, started))
        }
    }
}

fn normalize(sources: &mut DrawSources) {
    for (indices, _, _) in sources.values_mut() {
        indices.sort_unstable();
        indices.dedup();
    }
}

pub(in crate::native) fn apply(
    title: &mut MetalTitle,
    lists: &Lists<'_>,
    packet: Option<PreparedBake>,
) -> bool {
    apply_mode(title, lists, packet, record_mode())
}

fn list_shapes_match(lists: &Lists<'_>, pieces: &[Piece]) -> bool {
    let mut i = 0;
    let mut ok = true;
    lists.each(|list| {
        if ok {
            if pieces.get(i).is_none_or(|piece| shape(list) != piece.shape) {
                ok = false;
            }
            i += 1;
        }
    });
    ok && i == pieces.len()
}

fn apply_mode(
    title: &mut MetalTitle,
    lists: &Lists<'_>,
    packet: Option<PreparedBake>,
    mode: RecordMode,
) -> bool {
    let Some(packet) = packet else { return false };
    let _lock = lock_timer();
    // Held is not a reject; caller still scans held after a hit.
    if title.host.bake_buffer_epoch() != Some(packet.snapshot.resource_epoch)
        || packet.snapshot.memory.generation() != packet.snapshot.memory_epoch
        || !list_shapes_match(lists, &packet.pieces)
    {
        return false;
    }
    let check = mode == RecordMode::Check;
    let mut scratch = Vec::new();
    let unchanged = packet.observations.unchanged(
        &packet.snapshot.memory,
        packet.snapshot.memory_epoch,
        packet.snapshot.resource_epoch,
        &mut scratch,
        check,
    );
    if !unchanged && !check {
        // The caller runs the ordered scan while it still owns TITLE.
        return false;
    }
    // Pool mappings can change outside TITLE. Do not publish a packet if they changed
    // while validation was reading its ranges.
    if packet.snapshot.memory.generation() != packet.snapshot.memory_epoch {
        return false;
    }
    let Some((mut draws, mut dispatches, heaps)) = combine(title, packet.pieces) else {
        return false;
    };
    if check {
        let mut expected = HeapDrawScan::new(title.host.memory());
        super::super::list_local::scan_heap_draw_sources(title, lists, &mut expected, None);
        normalize(&mut draws);
        normalize(&mut dispatches);
        let prepared: Vec<usize> = {
            let mut v: Vec<_> = draws
                .values()
                .flat_map(|e| e.0.iter().copied())
                .chain(dispatches.values().flat_map(|e| e.0.iter().copied()))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let ordered = {
            let parts = expected.found_sorted_by_work();
            let mut v: Vec<_> = parts[0]
                .iter()
                .chain(parts[1].iter())
                .flat_map(|(_, indices)| indices.iter().copied())
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        static COMPARED: AtomicU64 = AtomicU64::new(0);
        static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
        static STALE: AtomicU64 = AtomicU64::new(0);
        static SNAPSHOT_DIFFS: AtomicU64 = AtomicU64::new(0);
        let snapshot_diffs = u64::from(prepared != ordered);
        let previous = COMPARED.fetch_add(1, Relaxed);
        let total = previous + 1;
        let accepted_diffs = if unchanged { snapshot_diffs } else { 0 };
        let differences = DIFFERENCES.fetch_add(accepted_diffs, Relaxed) + accepted_diffs;
        let snapshot_differences =
            SNAPSHOT_DIFFS.fetch_add(snapshot_diffs, Relaxed) + snapshot_diffs;
        let stale_packets = STALE.fetch_add(u64::from(!unchanged), Relaxed) + u64::from(!unchanged);
        if (previous == 0 && total != 0)
            || previous / 1024 != total / 1024
            || snapshot_diffs != 0
            || !unchanged
        {
            tracing::info!(
                compared = total,
                differences,
                stale_packets,
                snapshot_diffs,
                snapshot_differences,
                "off-lock bake check"
            );
        }
        title.finish_heap_draw_scan(expected);
        return true;
    }
    finish_prepared_sources(title, draws, dispatches, &heaps, packet.started);
    true
}

fn combine(
    title: &MetalTitle,
    pieces: Vec<Piece>,
) -> Option<(
    DrawSources,
    DrawSources,
    HashMap<HeapRead, Rc<crate::native::list::NativeHeap<Metal>>, baremetal_core::fast_hash::FxBuildHasher>,
)> {
    let mut draws = DrawSources::default();
    let mut dispatches = DrawSources::default();
    let mut heaps = HashMap::default();
    for piece in pieces {
        for key in piece
            .tables
            .into_iter()
            .chain(piece.sources.keys().copied())
            .chain(piece.dispatches.keys().copied())
        {
            let (heap, index) = title.host.heap_at(key.start)?;
            if index != 0 || !key.matches(heap.as_ref()) {
                return None;
            }
            heaps.entry(key).or_insert(heap);
        }
        for (part, sources) in [(&mut draws, piece.sources), (&mut dispatches, piece.dispatches)] {
            for (heap, (indices, name, n)) in sources {
                let entry = part.entry(heap).or_insert_with(|| (Vec::new(), name, 0));
                entry.0.extend(indices);
                entry.2 += n;
            }
        }
    }
    normalize(&mut draws);
    normalize(&mut dispatches);
    Some((draws, dispatches, heaps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hold::Item;
    use crate::native::list::NativeList;
    use crate::native::list_local::KEEP_HELD_SCAN_RUNS;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    #[test]
    fn offlock_list_bake_applies_with_held_and_still_scans_held() {
        let Some(()) = with_title(|title| {
            title
                .held
                .push(1, Item::Segment(Rc::new(NativeList::default()), Vec::new()));
            assert!(!title.held.is_empty());

            let lists = Lists::Owned(&[]);
            let packet = PreparedBake::new(snapshot(title), vec![], std::time::Instant::now());
            assert!(
                apply_mode(title, &lists, Some(packet), RecordMode::On),
                "held nonempty must not discard a validated list bake packet"
            );

            let packet = PreparedBake::new(snapshot(title), vec![], std::time::Instant::now());
            let before = KEEP_HELD_SCAN_RUNS.load(Ordering::Relaxed);
            let _ = title.keep_submission_names(&lists, Some(packet), |_| Vec::new());
            assert_eq!(
                KEEP_HELD_SCAN_RUNS.load(Ordering::Relaxed).saturating_sub(before),
                1,
                "successful offlock list apply must still scan held under TITLE"
            );
        }) else {
            return;
        };
    }

    #[test]
    fn observations_hash_detects_descriptor_header_and_cbv_mutations() {
        use crate::native::memory::{PoolInfo, PoolObserver};

        let mut backing = vec![0u8; 4096];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
        }
        let va: u64 = 0x5000_0000;
        let pool = PoolInfo {
            id: 1,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        let mem = PoolTable::default();
        mem.pool_created(&pool);
        mem.mapped(va as usize, backing.len(), &pool, 0);

        // Descriptor range: 8 slots of 32 bytes at offset 0 (256 bytes).
        // CBV range: 263 bytes (odd tail length) at offset 512.
        let desc_off = 0usize;
        let desc_len = 8 * 32;
        let cbv_off = 512usize;
        let cbv_len = 263usize;

        let mut obs = Observations::default();
        obs.record(va + desc_off as u64, &backing[desc_off..desc_off + desc_len], true, Some(32));
        // Duplicate identical record must deduplicate cleanly.
        obs.record(va + desc_off as u64, &backing[desc_off..desc_off + desc_len], true, Some(32));
        obs.record(va + cbv_off as u64, &backing[cbv_off..cbv_off + cbv_len], true, None);
        obs.record(va + cbv_off as u64, &backing[cbv_off..cbv_off + cbv_len], true, None);
        assert_eq!(obs.ranges.len(), 2, "duplicate ranges should deduplicate");

        let mut scratch = Vec::new();
        assert!(obs.unchanged(&mem, 1, 1, &mut scratch, false));

        // Mutating descriptor bytes 12..32 must NOT trigger a mismatch.
        for slot in 0..8 {
            for b in 12..32 {
                backing[desc_off + slot * 32 + b] ^= 0xA5;
            }
        }
        assert!(
            obs.unchanged(&mem, 1, 1, &mut scratch, false),
            "bytes 12..32 of 32B descriptor slots must not trigger mismatch"
        );

        // Mutating ANY single byte in 0..12 of ANY descriptor slot MUST trigger mismatch.
        for slot in [0, 3, 7] {
            for b in 0..12 {
                let idx = desc_off + slot * 32 + b;
                backing[idx] ^= 0x01;
                assert!(
                    !obs.unchanged(&mem, 1, 1, &mut scratch, false),
                    "mutating descriptor slot {slot} byte {b} must trigger mismatch"
                );
                backing[idx] ^= 0x01;
                assert!(obs.unchanged(&mem, 1, 1, &mut scratch, false));
            }
        }

        // Mutating ANY byte in the CBV range (start, middle, unaligned tail) MUST trigger mismatch.
        for rel in [0, 7, 8, 128, cbv_len - 5, cbv_len - 1] {
            let idx = cbv_off + rel;
            backing[idx] ^= 0x80;
            assert!(
                !obs.unchanged(&mem, 1, 1, &mut scratch, false),
                "mutating CBV byte {rel} must trigger mismatch"
            );
            backing[idx] ^= 0x80;
            assert!(obs.unchanged(&mem, 1, 1, &mut scratch, false));
        }

        // Parallel validation path (>= 16 unique ranges).
        let mut par = Observations::default();
        for i in 0..20usize {
            let off = 1024 + i * 64;
            par.record(va + off as u64, &backing[off..off + 64], true, Some(32));
        }
        assert_eq!(par.ranges.len(), 20);
        assert!(par.unchanged(&mem, 1, 1, &mut scratch, false));
        // Tail byte 12..32 in parallel range does not invalidate.
        backing[1024 + 17 * 64 + 32 + 20] ^= 0xFF;
        assert!(par.unchanged(&mem, 1, 1, &mut scratch, false));
        // Header byte 0..12 in parallel range DOES invalidate.
        backing[1024 + 17 * 64 + 32 + 11] ^= 0x04;
        assert!(!par.unchanged(&mem, 1, 1, &mut scratch, false));
        backing[1024 + 17 * 64 + 32 + 11] ^= 0x04;
        assert!(par.unchanged(&mem, 1, 1, &mut scratch, false));

        // Mid-capture conflict on the same key must fail validation.
        let mut conflict = Observations::default();
        conflict.record(va + cbv_off as u64, &backing[cbv_off..cbv_off + 32], true, None);
        backing[cbv_off + 4] ^= 0x10;
        conflict.record(va + cbv_off as u64, &backing[cbv_off..cbv_off + 32], true, None);
        assert!(!conflict.unchanged(&mem, 1, 1, &mut scratch, false));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_guest_read_scan_and_observations_detect_tail_mutations() {
        use crate::descriptor::{DIRECT_GUEST_INDEX, direct_guest_gen};
        use crate::native::list::{Binding, StageHeapAccess, StageHeapElem};
        use crate::native::memory::{PoolInfo, PoolObserver};
        use baremetal_backend::guest_descriptor::{CONSTANT_DWORD3, VIEW_TAG, slot_check};

        let make_direct_slot = |v: [u32; 4]| -> [u8; 32] {
            let mut slot = [0u8; 32];
            slot[0..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            slot[4..8].copy_from_slice(&DIRECT_GUEST_INDEX.to_le_bytes());
            slot[8..12].copy_from_slice(&direct_guest_gen(v).to_le_bytes());
            for (i, w) in v.iter().enumerate() {
                slot[16 + i * 4..20 + i * 4].copy_from_slice(&w.to_le_bytes());
            }
            let check = slot_check(&slot[4..12], &slot[16..32]);
            slot[12..16].copy_from_slice(&check.to_le_bytes());
            slot
        };

        let mut backing = vec![0u8; 4096];
        let va: u64 = 0x6000_0000;
        // Layout inside `backing`:
        //   0..512:   16-slot descriptor heap (32B per slot)
        //   512..768: CBV buffer containing bindless index 5
        //   768..1024: raw SRV parameter buffer containing bindless index 11
        let cbv_va = va + 512;
        let sbuf_va = va + 768;
        backing[512..516].copy_from_slice(&5u32.to_le_bytes());
        backing[768..772].copy_from_slice(&11u32.to_le_bytes());

        // Slot 0: direct-guest CBV (256B = 16 * 16B).
        let cbv_v = [cbv_va as u32, ((cbv_va >> 32) as u32) & 0xffff, 16, CONSTANT_DWORD3];
        // Slot 1: direct-guest raw buffer SRV (256B, unit=1 via top bits 0x3000_0000).
        let sbuf_v = [sbuf_va as u32, ((sbuf_va >> 32) as u32) & 0xffff, 256, 0x3000_0000];
        // Slot 2: direct-guest CBV in trailing odd slot (exercises trailing slot branch).
        let odd_slot = make_direct_slot(cbv_v);
        backing[0..32].copy_from_slice(&make_direct_slot(cbv_v));
        backing[32..64].copy_from_slice(&make_direct_slot(sbuf_v));
        backing[64..96].copy_from_slice(&odd_slot);

        let pool = PoolInfo {
            id: 2,
            base: backing.as_ptr() as usize,
            len: backing.len(),
            memory_entry: None,
        };
        let mem = Arc::new(PoolTable::default());
        mem.pool_created(&pool);
        mem.mapped(va as usize, backing.len(), &pool, 0);

        let snap = Snapshot {
            memory: mem.clone(),
            memory_epoch: mem.generation(),
            resource_epoch: 1,
            buffers: Arc::new(HashMap::new()),
        };
        let reads = Input {
            snap: &snap,
            tables: RefCell::default(),
            block: RefCell::default(),
            observations: RefCell::default(),
        };
        let heap = HeapRead::for_test(va, 16);
        let binding = Binding {
            name: "direct_guest_packet_prep".into(),
            heap: true,
            table_entries: vec![(0, 3)],
            ps_heap_access: Some(StageHeapAccess {
                unbounded_textures: true,
                unbounded_buffers: true,
                bounded: vec![StageHeapElem::Table { slot: 0, offset: 1, writes: false }],
                unbounded: false,
                unbounded_writes: false,
            }),
            ..Default::default()
        };

        let mut scan = ReadScan::new(mem.clone());
        scan.visit(
            &reads,
            &binding,
            heap,
            std::iter::once((0usize, ReadRoot::Table(heap, 0))),
            |_, _| {},
            false,
        );
        let (indices, _) = scan.found();
        assert_eq!(
            indices,
            vec![5, 11],
            "ReadScan must decode both direct-guest CBV (5) and direct-guest parameter SRV (11)"
        );

        // Observations recorded by `Input` must detect mutations in bytes 12..32 of direct-guest slots!
        let obs = reads.observations.into_inner();
        let mut scratch = Vec::new();
        assert!(obs.unchanged(&mem, 1, 1, &mut scratch, false));

        // Mutate bytes 12..16 (check) and 16..32 (V# payload) in slot 0, slot 1, and odd slot 2.
        for slot in [0usize, 1, 2] {
            for b in [12usize, 15, 16, 20, 24, 31] {
                let idx = slot * 32 + b;
                backing[idx] ^= 0x01;
                assert!(
                    !obs.unchanged(&mem, 1, 1, &mut scratch, false),
                    "mutating direct-guest slot {slot} byte {b} must invalidate Observations"
                );
                // Also verify portable Fx hasher detects the exact same tail mutation.
                assert_ne!(
                    hash_source_fx(&SliceSource(&backing[0..96]), Some(32)),
                    {
                        backing[idx] ^= 0x01;
                        let orig = hash_source_fx(&SliceSource(&backing[0..96]), Some(32));
                        backing[idx] ^= 0x01;
                        orig
                    },
                    "hash_source_fx must detect direct-guest slot {slot} byte {b} mutation"
                );
                backing[idx] ^= 0x01;
                assert!(obs.unchanged(&mem, 1, 1, &mut scratch, false));
            }
        }
    }
}
