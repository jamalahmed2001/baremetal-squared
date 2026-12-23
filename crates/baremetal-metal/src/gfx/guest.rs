//! Submission prologue for GPU descriptor translation (#46).

use super::*;
use baremetal_backend::guest_descriptor::{
    CONSTANT_DWORD3, GuestCompactEntry, GuestCompactJob, GuestDifference, GuestDifferenceKind,
    GuestEntry, GuestFeedback, GuestJob, GuestReject, VIEW_TAG, check_vsharp, table_page, valid_slot, vsharp_range,
};
use baremetal_shader::emit::HEAP_VIEWS;
use objc2_foundation::NSString;
use std::cell::OnceCell;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex};

mod shader;

type MtlBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Sink = Arc<Mutex<GuestFeedback>>;
const DIFF_LIMIT: usize = 64;
const PAIR_ENTRIES: u32 = 512;
const CHUNKED_PAIR_ENTRIES: u32 = 4096;

fn pair_entries_for(val: Option<&str>) -> u32 {
    if matches!(val, Some("1" | "2" | "3")) { CHUNKED_PAIR_ENTRIES } else { PAIR_ENTRIES }
}

fn pair_entries() -> u32 {
    static ENTRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENTRIES.get_or_init(|| pair_entries_for(baremetal_core::switches::POOL_CHUNKS.var().ok().as_deref()))
}
const CHUNK_SHIFT: usize = 12;
const CHUNK_LEN: usize = 1 << CHUNK_SHIFT;
const CHUNK_MASK: usize = CHUNK_LEN - 1;
pub(super) const UNKNOWN_SLOT: (u64, u32) = (0, u32::MAX);

#[derive(Default)]
pub(crate) struct Translator {
    kernels: OnceCell<Result<[Pipeline; 3], String>>,
    pub(super) pending: RefCell<Vec<Pending>>,
    pool: Arc<BufferPool>,
}

#[derive(Clone, Copy)]
struct PageMru {
    page: u64,
    pair_y: u32,
    base_gpu: u64,
    base_size: u64,
}

impl Default for PageMru {
    fn default() -> Self {
        Self {
            page: u64::MAX,
            pair_y: 0,
            base_gpu: 0,
            base_size: 0,
        }
    }
}

#[derive(Default)]
struct GuestSlots {
    active: Vec<u64>,
    resolved: Vec<u64>,
    chunks: Vec<Option<Box<[[u32; 4]; CHUNK_LEN]>>>,
    table: Option<(MtlBuffer, u32, u32)>,
}

impl GuestSlots {
    fn ensure(&mut self, len: usize) {
        let words = len.div_ceil(64);
        if words > self.active.len() {
            self.active.resize(words, 0);
            self.resolved.resize(words, 0);
        }
        let chunks = len.div_ceil(CHUNK_LEN);
        if chunks > self.chunks.len() {
            self.chunks.resize_with(chunks, || None);
        }
    }

    fn resolve_index(
        &mut self,
        heap_buf: &MtlBuffer,
        index: usize,
        mru: &mut [PageMru; 4],
    ) -> Option<Option<(u64, u32)>> {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        if self.active.get(word).is_none_or(|&w| w & bit == 0) {
            return None;
        }
        if (self.resolved[word] & bit) != 0 {
            let [lo, hi, size, flag] =
                self.chunks[index >> CHUNK_SHIFT].as_ref()?[index & CHUNK_MASK];
            return if flag != 0 {
                Some(None)
            } else {
                Some(Some((u64::from(lo) | (u64::from(hi) << 32), size)))
            };
        }
        let v = self.chunks[index >> CHUNK_SHIFT].as_ref()?[index & CHUNK_MASK];
        if decode_vsharp_title_va(v).is_none() {
            self.resolved[word] |= bit;
            self.chunks[index >> CHUNK_SHIFT].as_mut().unwrap()[index & CHUNK_MASK] = [0, 0, 0, 0];
            return Some(Some((0, 0)));
        }
        let Some((table_buf, first_pair, pair_end)) = self.table.as_ref() else {
            return Some(None);
        };
        // SAFETY: `table_buf` holds `table_buf.length() / 4` dwords and `heap_buf` holds `heap.count` entries.
        let table_words = unsafe {
            std::slice::from_raw_parts(
                table_buf.contents().as_ptr().cast::<u32>(),
                table_buf.length() / 4,
            )
        };
        let heap_entries = heap_buf.contents().as_ptr().cast::<[u64; 3]>();
        let Some((gpu, size)) = resolve_guest_vsharp(
            v,
            table_words,
            heap_entries,
            *first_pair,
            *pair_end,
            mru,
        ) else {
            self.resolved[word] |= bit;
            self.chunks[index >> CHUNK_SHIFT].as_mut().unwrap()[index & CHUNK_MASK] = [0, 0, 0, 1];
            return Some(None);
        };
        self.resolved[word] |= bit;
        self.chunks[index >> CHUNK_SHIFT].as_mut().unwrap()[index & CHUNK_MASK] =
            [gpu as u32, (gpu >> 32) as u32, size, 0];
        Some(Some((gpu, size)))
    }
}

pub(super) struct HeapState {
    pub(super) pairs: Cell<Option<(usize, usize)>>,
    feedback: OnceCell<Sink>,
    has_active: Cell<bool>,
    /// Conservative default (`true`): set to `false` when `PoolTable::has_va_aliases == false`
    /// to enable zero-lookup raw-V# title-VA interval decoding for compute hazard planning.
    has_va_aliases: Cell<bool>,
    state: RefCell<GuestSlots>,
}

impl Default for HeapState {
    fn default() -> Self {
        Self {
            pairs: Cell::new(None),
            feedback: OnceCell::new(),
            has_active: Cell::new(false),
            has_va_aliases: Cell::new(true),
            state: RefCell::new(GuestSlots::default()),
        }
    }
}

impl HeapState {
    #[inline]
    pub(super) fn has_active(&self) -> bool {
        self.has_active.get()
    }

    #[inline]
    pub(super) fn is_active_slot(&self, index: usize) -> bool {
        if !self.has_active.get() {
            return false;
        }
        let state = self.state.borrow();
        state
            .active
            .get(index >> 6)
            .is_some_and(|&word| (word & (1u64 << (index & 63))) != 0)
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn has_va_aliases(&self) -> bool {
        self.has_va_aliases.get()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) fn set_va_aliases(&self, has_aliases: bool) {
        self.has_va_aliases.set(has_aliases);
    }

    #[inline]
    pub(super) fn clear_active(&self, index: usize) {
        if !self.has_active.get() {
            return;
        }
        let mut state = self.state.borrow_mut();
        if let Some(word) = state.active.get_mut(index >> 6) {
            *word &= !(1u64 << (index & 63));
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn set_resolved(&self, index: usize, gpu: u64, size: u32) {
        self.has_active.set(true);
        let mut state = self.state.borrow_mut();
        state.ensure(index + 1);
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        state.active[word] |= bit;
        state.resolved[word] |= bit;
        let flag = u32::from((gpu, size) == UNKNOWN_SLOT);
        let chunk = state.chunks[index >> CHUNK_SHIFT]
            .get_or_insert_with(|| Box::new([[0; 4]; CHUNK_LEN]));
        chunk[index & CHUNK_MASK] = [gpu as u32, (gpu >> 32) as u32, size, flag];
    }

    pub(super) fn stage_entries(
        &self,
        entries: &[GuestEntry],
        table: &MtlBuffer,
        first_pair: u32,
        pair_end: u32,
    ) {
        let Some(last) = entries.last() else {
            return;
        };
        self.has_active.set(true);
        let mut state = self.state.borrow_mut();
        state.ensure(last.index as usize + 1);
        state.table = Some((table.clone(), first_pair, pair_end));
        let view_tag = VIEW_TAG.to_le_bytes();
        for entry in entries {
            if entry.slot[..4] == view_tag && entry.slot[12..16] != [0; 4] {
                let index = entry.index as usize;
                let word = index >> 6;
                let bit = 1u64 << (index & 63);
                state.active[word] |= bit;
                state.resolved[word] &= !bit;
                let w = |i: usize| {
                    u32::from_le_bytes(entry.slot[i * 4..i * 4 + 4].try_into().unwrap())
                };
                let chunk = state.chunks[index >> CHUNK_SHIFT]
                    .get_or_insert_with(|| Box::new([[0; 4]; CHUNK_LEN]));
                chunk[index & CHUNK_MASK] = [w(4), w(5), w(6), w(7)];
            }
        }
    }

    pub(super) fn stage_entries_compact(
        &self,
        entries: &[GuestCompactEntry],
        max_index: u32,
        table: &MtlBuffer,
        first_pair: u32,
        pair_end: u32,
    ) {
        if entries.is_empty() {
            return;
        }
        self.has_active.set(true);
        let mut state = self.state.borrow_mut();
        state.ensure(max_index as usize + 1);
        state.table = Some((table.clone(), first_pair, pair_end));
        let mut cur_chunk_idx = usize::MAX;
        let mut cur_chunk: *mut [[u32; 4]; CHUNK_LEN] = std::ptr::null_mut();
        for entry in entries {
            let index = entry.index as usize;
            let word = index >> 6;
            let bit = 1u64 << (index & 63);
            state.active[word] |= bit;
            state.resolved[word] &= !bit;
            let chunk_idx = index >> CHUNK_SHIFT;
            if chunk_idx != cur_chunk_idx {
                cur_chunk_idx = chunk_idx;
                let chunk = state.chunks[chunk_idx]
                    .get_or_insert_with(|| Box::new([[0; 4]; CHUNK_LEN]));
                cur_chunk = std::ptr::from_mut(&mut **chunk);
            }
            // SAFETY: `chunk_idx == cur_chunk_idx` keeps `cur_chunk` valid within `state.chunks`.
            unsafe { (*cur_chunk)[index & CHUNK_MASK] = entry.v };
        }
    }

    #[inline]
    pub(super) fn lookup_or_resolve(
        &self,
        heap_buf: &MtlBuffer,
        index: usize,
    ) -> Option<Option<(u64, u32)>> {
        if !self.has_active.get() {
            return None;
        }
        let mut state = self.state.borrow_mut();
        let mut mru = [PageMru::default(); 4];
        state.resolve_index(heap_buf, index, &mut mru)
    }

    /// Returns `true` when `va_aliases == false` and every slot across `ranges` is an active
    /// raw-V# guest slot (not yet rewritten to GPU VA), so hazard planning can decode title-VA
    /// intervals directly with zero page-table lookups and zero Metal heap reads.
    pub(super) fn can_decode_title_va_ranges(
        &self,
        heap_count: usize,
        ranges: &[crate::backend::HeapRange],
        va_aliases: bool,
    ) -> bool {
        if va_aliases || !self.has_active.get() {
            return false;
        }
        let state = self.state.borrow();
        for range in ranges {
            for index in range.start..range.end.min(heap_count) {
                let word = index >> 6;
                let bit = 1u64 << (index & 63);
                let active = state.active.get(word).is_some_and(|&w| w & bit != 0);
                let resolved = state.resolved.get(word).is_some_and(|&w| w & bit != 0);
                if !active || resolved {
                    return false;
                }
            }
        }
        true
    }

    /// Decodes a single `HeapRange` directly into half-open `(title_va, title_va + size)` intervals
    /// from raw 16-byte V# words (2 shifts + 1 multiply; zero page-table lookups, zero heap reads).
    /// Returns `None` if any slot is not an active raw-V# guest slot or if `va_aliases == true`.
    pub(super) fn try_for_each_title_va_range(
        &self,
        heap_count: usize,
        range: crate::backend::HeapRange,
        va_aliases: bool,
        mut visit: impl FnMut(u64, u64, bool, bool),
    ) -> Option<bool> {
        if va_aliases || !self.has_active.get() {
            return None;
        }
        let state = self.state.borrow();
        let end = range.end.min(heap_count);
        for index in range.start..end {
            let word = index >> 6;
            let bit = 1u64 << (index & 63);
            let active = state.active.get(word).is_some_and(|&w| w & bit != 0);
            let resolved = state.resolved.get(word).is_some_and(|&w| w & bit != 0);
            if !active || resolved {
                return None;
            }
            let chunk = state.chunks.get(index >> CHUNK_SHIFT)?.as_ref()?;
            let v = chunk[index & CHUNK_MASK];
            if let Some((start, stop)) = decode_vsharp_title_va(v) {
                visit(start, stop, range.writes, range.pool_pairs);
            }
        }
        Some(true)
    }

    pub(super) fn for_each_effective_range_one(
        &self,
        heap_buf: &MtlBuffer,
        heap_count: usize,
        range: crate::backend::HeapRange,
        mut visit: impl FnMut(u64, u64, bool, bool),
        mut visit_tex: impl FnMut(usize, u64),
    ) -> bool {
        let mut state = self.state.borrow_mut();
        let mut mru = [PageMru::default(); 4];
        let entries = heap_buf.contents().as_ptr().cast::<[u64; 3]>();
        for index in range.start..range.end.min(heap_count) {
            let [start, texture, metadata] = match state.resolve_index(heap_buf, index, &mut mru) {
                Some(Some((gpu, size))) => [gpu, 0, u64::from(size)],
                Some(None) => return false,
                // SAFETY: `index < heap_count` is within the live coherent shared heap buffer.
                None => unsafe { entries.add(index).read() },
            };
            if texture != 0 {
                visit_tex(index, start);
            }
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                visit(
                    start,
                    start.saturating_add(size),
                    range.writes,
                    range.pool_pairs,
                );
            }
        }
        true
    }
}

/// Decodes a raw 16-byte GFX10 buffer descriptor (`V#`) directly into its half-open title
/// virtual-address interval `(title_va, title_va + size)` using 2 shifts + 1 multiply, with
/// zero page-table lookups and zero Metal heap reads.
///
/// Sound for buffer-hazard overlap checks when `PoolTable::has_va_aliases == false` and all
/// compared intervals are in title-VA space.
#[inline]
pub(super) fn decode_vsharp_title_va(v: [u32; 4]) -> Option<(u64, u64)> {
    let addr = (u64::from(v[1] & 0xffff) << 32) | u64::from(v[0]);
    let element = (v[1] >> 16) & 0x3fff;
    let cbv = v[3] == CONSTANT_DWORD3;
    let raw = ((v[3] >> 28) & 3) == 3;
    let unit = if raw {
        1
    } else if cbv {
        16
    } else {
        element
    };
    let size = u64::from(v[2]) * u64::from(unit);
    let end = addr.checked_add(size)?;
    if addr == 0 || size == 0 || size > u64::from(u32::MAX) || end > (1u64 << 40) {
        return None;
    }
    Some((addr, end))
}

fn resolve_guest_vsharp(
    v: [u32; 4],
    table: &[u32],
    heap_entries: *const [u64; 3],
    first_pair: u32,
    pair_end: u32,
    mru: &mut [PageMru; 4],
) -> Option<(u64, u32)> {
    let (addr, size, _) = vsharp_range(v);
    let first = addr >> 16;
    let one_page = addr != 0 && size != 0 && size <= u64::from(u32::MAX) && (addr + size - 1) >> 16 == first;
    if one_page && addr + size <= 1 << 40 {
        let slot = &mru[(first as usize) & 3];
        if slot.page == first {
            let offset = (addr as u32).wrapping_sub(slot.pair_y);
            if u64::from(offset) + size <= slot.base_size {
                return Some((slot.base_gpu + u64::from(offset), size as u32));
            }
            return None;
        }
    }
    let (mut pair_y, mut base) = (0, (0, 0));
    let page = |a: u64| {
        let entry = table_page(table, first_pair, a);
        pair_y = entry.1;
        entry
    };
    let read = |pair: u32| {
        // SAFETY: `pair < pair_end <= heap.count` is within the live shared heap buffer.
        let [gpu, _, size] = unsafe { heap_entries.add(pair as usize).read_volatile() };
        base = (gpu, size);
        base
    };
    let got = check_vsharp(v, first_pair, pair_end, page, read);
    if one_page && base.0 != 0 {
        mru[(first as usize) & 3] = PageMru {
            page: first,
            pair_y,
            base_gpu: base.0,
            base_size: base.1,
        };
    }
    got.ok().map(|(gpu, size)| (gpu, size as u32))
}

#[repr(C)]
struct Difference {
    id: u32,
    kind: u32,
    gpu: [u64; 3],
    cpu: [u64; 3],
}

#[repr(C)]
struct FeedbackHeader {
    counts: [u32; 5],
    logged: u32,
    differences: [MaybeUninit<Difference>; DIFF_LIMIT],
}

#[repr(C)]
pub(super) struct Params {
    table_words: u64,
    first_pair: u32,
    pair_end: u32,
    pub(super) flags: u32,
    count: u32,
}

// Completion hands the buffers back. Work marks keep reuse behind retirement of older submissions.
#[derive(Default)]
struct BufferPool {
    free: Mutex<Vec<(bool, Option<u64>, MtlBuffer)>>,
    #[cfg(test)]
    allocated: std::sync::atomic::AtomicUsize,
}

struct Lease {
    buffer: Option<MtlBuffer>,
    pool: Arc<BufferPool>,
    private: bool,
    mark: Option<u64>,
}

impl Lease {
    fn buffer(&self) -> &MtlBuffer {
        self.buffer.as_ref().unwrap()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.pool
                .free
                .lock()
                .unwrap()
                .push((self.private, self.mark, buffer));
        }
    }
}

impl BufferPool {
    fn take(
        self: &Arc<Self>,
        metal: &Metal,
        len: usize,
        private: bool,
    ) -> Result<Lease, &'static str> {
        let class = len.max(4096).next_power_of_two();
        let reused = {
            let mut free = self.free.lock().unwrap();
            free.iter()
                .position(|(p, mark, buffer)| {
                    *p == private && buffer.length() == class && mark.is_none_or(work_done)
                })
                .map(|i| free.swap_remove(i).2)
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            None => {
                let storage = if private {
                    MTLResourceOptions::StorageModePrivate
                } else {
                    MTLResourceOptions::StorageModeShared
                };
                let buffer = metal
                    .dev
                    .newBufferWithLength_options(class, metal.buffer_options(storage))
                    .ok_or("no guest descriptor buffer")?;
                #[cfg(test)]
                self.allocated
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                buffer
            }
        };
        Ok(Lease {
            buffer: Some(buffer),
            pool: self.clone(),
            private,
            mark: None,
        })
    }
}

pub(crate) struct Pending {
    entries: Lease,
    feedback: Lease,
    shadow: Option<Lease>,
    table: MtlBuffer,
    heap: MtlBuffer,
    addresses: Option<MtlBuffer>,
    strides: Option<MtlBuffer>,
    params: Params,
    sink: Sink,
    reported: bool,
    compact: bool,
}

impl Translator {
    fn kernels(&self, metal: &Metal) -> Result<&[Pipeline; 3], &str> {
        self.kernels.get_or_init(|| {
            let source = format!(
                "#define VIEW_TAG {VIEW_TAG}u\n#define CONSTANT_DWORD3 {CONSTANT_DWORD3}u\n#define HEAP_VIEWS {HEAP_VIEWS}u\n{}",
                shader::SOURCE
            );
            let lib = metal.dev.newLibraryWithSource_options_error(&NSString::from_str(&source), None)
                .map_err(|e| e.localizedDescription().to_string())?;
            let pipeline = |name| {
                let function = lib.newFunctionWithName(&NSString::from_str(name)).ok_or("missing guest kernel")?;
                metal.dev.newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| e.localizedDescription().to_string())
            };
            Ok([
                pipeline("translate_guest")?,
                pipeline("compare_guest")?,
                pipeline("translate_guest_compact")?,
            ])
        }).as_ref().map_err(String::as_str)
    }

    pub(super) fn kernels_for_mtl4(&self, metal: &Metal) -> Result<&[Pipeline; 3], &str> {
        self.kernels(metal)
    }
}

impl Metal {
    pub fn take_guest_feedback(&self, heap: &Heap) -> GuestFeedback {
        heap.guest
            .feedback
            .get()
            .map_or_else(GuestFeedback::default, |sink| {
                std::mem::take(&mut *sink.lock().unwrap())
            })
    }

    pub fn translate_guest(&self, heap: &Heap, job: &GuestJob<'_, Buffer>) -> Vec<u32> {
        if job.entries.is_empty() {
            return Vec::new();
        }
        let sink = heap.guest.feedback.get_or_init(Sink::default);
        match self.stage_guest(heap, job, sink.clone()) {
            Ok(pending) => {
                self.guest.pending.borrow_mut().push(pending);
                Vec::new()
            }
            Err(reason) => {
                tracing::warn!(reason, "Metal guest descriptor job fell back to CPU (#46)");
                frame_time::count(Metric::GuestFallback, job.entries.len() as u64);
                job.entries.iter().map(|entry| entry.index).collect()
            }
        }
    }

    pub fn translate_guest_compact(
        &self,
        heap: &Heap,
        job: &GuestCompactJob<'_, Buffer>,
    ) -> Vec<u32> {
        if job.entries.is_empty() {
            return Vec::new();
        }
        let sink = heap.guest.feedback.get_or_init(Sink::default);
        match self.stage_guest_compact(heap, job, sink.clone()) {
            Ok(pending) => {
                self.guest.pending.borrow_mut().push(pending);
                Vec::new()
            }
            Err(reason) => {
                tracing::warn!(reason, "Metal compact guest descriptor job fell back to CPU (#46)");
                frame_time::count(Metric::GuestFallback, job.entries.len() as u64);
                job.entries.iter().map(|entry| entry.index).collect()
            }
        }
    }

    fn stage_guest(
        &self,
        heap: &Heap,
        job: &GuestJob<'_, Buffer>,
        sink: Sink,
    ) -> Result<Pending, &str> {
        let first = job.pairs_first;
        let pair_end = first.saturating_add(pair_entries()).min(heap.count as u32);
        let end = u64::from(job.entries.last().expect("nonempty guest job").index) + 1;
        let stride_end = end.min(u64::from(HEAP_VIEWS));
        let table = job.table.ok_or("missing guest descriptor page table")?;
        if heap.kind != HeapKind::Resource
            || end > u64::from(first)
            || first >= pair_end
            || job.entries.windows(2).any(|w| w[0].index >= w[1].index)
            || table.buf.length() < 4096 * 4
            || (!job.verify
                && job
                    .addresses
                    .is_some_and(|b| (b.buf.length() as u64) < end * 32))
            || (!job.verify
                && job
                    .strides
                    .is_some_and(|b| (b.buf.length() as u64) < stride_end * 4))
        {
            return Err("invalid descriptor job bounds");
        }
        self.guest.kernels(self)?;
        let count = job.entries.len();
        if count >> GuestReject::SHIFT != 0 {
            return Err("guest descriptor job too long for its feedback ids");
        }
        let pool = &self.guest.pool;
        let entries = pool.take(self, std::mem::size_of_val(job.entries), false)?;
        let feedback = pool.take(
            self,
            size_of::<FeedbackHeader>() + count * size_of::<u32>(),
            false,
        )?;
        // Verify: translation writes shadow[0..count]; shadow[count + id] holds entry id's CPU
        // heap entry as staged now, the compare's reference. The live heap is no reference: the
        // mirror rewrites fixed slots for later submissions before the GPU runs this job (#46).
        // `execute` stages after this submission's mirrors, under the title lock that the
        // deferred mirrors also need.
        let shadow = job
            .verify
            .then(|| pool.take(self, 2 * count * ENTRY, false))
            .transpose()?;
        if let Some(shadow) = &shadow {
            let cpu = shadow.buffer().contents().cast::<[u64; 3]>().as_ptr();
            for (id, entry) in job.entries.iter().enumerate() {
                let words = heap.argument_words(entry.index as usize);
                // SAFETY: the shared shadow is exclusive until this job finishes and holds 2 * count.
                unsafe { cpu.add(count + id).write(words) };
            }
        }
        // SAFETY: both shared buffers are exclusive until this job finishes and hold the writes.
        unsafe {
            entries
                .buffer()
                .contents()
                .cast::<GuestEntry>()
                .as_ptr()
                .copy_from_nonoverlapping(job.entries.as_ptr(), count);
            feedback
                .buffer()
                .contents()
                .cast::<[u32; 6]>()
                .as_ptr()
                .write([0; 6]);
        }
        let flags = if job.verify {
            1
        } else {
            if let Some(old) = heap
                .guest
                .pairs
                .replace(Some((first as usize, pair_end as usize)))
            {
                debug_assert_eq!(old, (first as usize, pair_end as usize));
            }
            let image_words = job
                .strides
                .is_some_and(|b| b.buf.length() as u64 >= (u64::from(HEAP_VIEWS) + stride_end) * 4);
            heap.guest.stage_entries(job.entries, &table.buf, first, pair_end);
            2 * u32::from(job.addresses.is_some())
                + 4 * u32::from(job.strides.is_some())
                + 8 * u32::from(image_words)
        };
        Ok(Pending {
            entries,
            feedback,
            shadow,
            table: table.buf.clone(),
            heap: heap.buf().clone(),
            addresses: job.addresses.map(|b| b.buf.clone()),
            strides: job.strides.map(|b| b.buf.clone()),
            params: Params {
                table_words: table.buf.length() as u64 / 4,
                first_pair: first,
                pair_end,
                flags,
                count: count as u32,
            },
            sink,
            reported: false,
            compact: false,
        })
    }

    fn stage_guest_compact(
        &self,
        heap: &Heap,
        job: &GuestCompactJob<'_, Buffer>,
        sink: Sink,
    ) -> Result<Pending, &str> {
        let first = job.pairs_first;
        let pair_end = first.saturating_add(pair_entries()).min(heap.count as u32);
        let end = u64::from(job.max_index) + 1;
        let stride_end = end.min(u64::from(HEAP_VIEWS));
        let table = job.table.ok_or("missing guest descriptor page table")?;
        if heap.kind != HeapKind::Resource
            || end > u64::from(first)
            || first >= pair_end
            || table.buf.length() < 4096 * 4
            || job
                .addresses
                .is_some_and(|b| (b.buf.length() as u64) < end * 32)
            || job
                .strides
                .is_some_and(|b| (b.buf.length() as u64) < stride_end * 4)
        {
            return Err("invalid compact descriptor job bounds");
        }
        self.guest.kernels(self)?;
        let count = job.entries.len();
        if count >> GuestReject::SHIFT != 0 {
            return Err("guest descriptor job too long for its feedback ids");
        }
        let pool = &self.guest.pool;
        let entries = pool.take(self, std::mem::size_of_val(job.entries), false)?;
        let feedback = pool.take(
            self,
            size_of::<FeedbackHeader>() + count * size_of::<u32>(),
            false,
        )?;
        // SAFETY: both shared buffers are exclusive until this job finishes and hold the writes.
        unsafe {
            entries
                .buffer()
                .contents()
                .cast::<GuestCompactEntry>()
                .as_ptr()
                .copy_from_nonoverlapping(job.entries.as_ptr(), count);
            feedback
                .buffer()
                .contents()
                .cast::<[u32; 6]>()
                .as_ptr()
                .write([0; 6]);
        }
        if let Some(old) = heap
            .guest
            .pairs
            .replace(Some((first as usize, pair_end as usize)))
        {
            debug_assert_eq!(old, (first as usize, pair_end as usize));
        }
        let image_words = job
            .strides
            .is_some_and(|b| b.buf.length() as u64 >= (u64::from(HEAP_VIEWS) + stride_end) * 4);
        heap.guest
            .stage_entries_compact(job.entries, job.max_index, &table.buf, first, pair_end);
        let flags = 2 * u32::from(job.addresses.is_some())
            + 4 * u32::from(job.strides.is_some())
            + 8 * u32::from(image_words);
        Ok(Pending {
            entries,
            feedback,
            shadow: None,
            table: table.buf.clone(),
            heap: heap.buf().clone(),
            addresses: job.addresses.map(|b| b.buf.clone()),
            strides: job.strides.map(|b| b.buf.clone()),
            params: Params {
                table_words: table.buf.length() as u64 / 4,
                first_pair: first,
                pair_end,
                flags,
                count: count as u32,
            },
            sink,
            reported: false,
            compact: true,
        })
    }

    /// Clones the three guest compute pipelines for the async encode worker (`BAREMETAL_ASYNC_CB_BATCH`).
    pub(super) fn guest_kernels_owned(
        &self,
    ) -> Result<[crate::encode_parallel::SendObj<dyn MTLComputePipelineState>; 3], String> {
        let [a, b, c] = self.guest.kernels(self)?;
        Ok([
            crate::encode_parallel::SendObj(a.clone()),
            crate::encode_parallel::SendObj(b.clone()),
            crate::encode_parallel::SendObj(c.clone()),
        ])
    }

    /// Guest descriptor dispatches using pre-fetched kernels (no `&Metal` needed on the worker).
    pub(super) fn encode_guest_dispatches_with_kernels(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        mut pending: Vec<Pending>,
        kernels: &[&ProtocolObject<dyn MTLComputePipelineState>; 3],
    ) -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let [translate, compare, translate_compact] = *kernels;
        let mut prev_heap: Option<*const ProtocolObject<dyn MTLBuffer>> = None;
        for job in &mut pending {
            let heap_ptr = ProtocolObject::from_ref(&*job.heap) as *const ProtocolObject<dyn MTLBuffer>;
            if prev_heap == Some(heap_ptr) {
                e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            prev_heap = Some(heap_ptr);
            // SAFETY: the retained buffers match the kernel ABI and setBytes copies Params.
            unsafe {
                for (index, buf) in job.buffers().into_iter().enumerate() {
                    e.setBuffer_offset_atIndex(Some(buf), 0, index);
                }
                e.setBytes_length_atIndex(
                    NonNull::from(&job.params).cast(),
                    size_of::<Params>(),
                    7,
                );
            }
            let dispatch = |pipe: &ProtocolObject<dyn MTLComputePipelineState>| {
                let count = job.params.count as usize;
                let tg = count.min(pipe.threadExecutionWidth()).max(1);
                e.setComputePipelineState(pipe);
                e.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: count,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            };
            dispatch(if job.compact { translate_compact } else { translate });
            if job.params.flags & 1 != 0 {
                e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                dispatch(compare);
            }
        }
        let mark = work_mark();
        for job in &mut pending {
            job.entries.mark = Some(mark);
            job.feedback.mark = Some(mark);
            if let Some(shadow) = &mut job.shadow {
                shadow.mark = Some(mark);
            }
        }
        let pending = Mutex::new(pending);
        let complete =
            block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal supplies the command buffer after GPU writes have completed.
                let completed =
                    unsafe { done.as_ref() }.status() == MTLCommandBufferStatus::Completed;
                for mut job in std::mem::take(&mut *pending.lock().unwrap()) {
                    if completed {
                        job.read_feedback();
                    }
                    // Drop reports failed jobs and returns the buffers to their size classes.
                }
            });
        // SAFETY: Metal retains the block until it finishes with this command buffer.
        unsafe { cb.addCompletedHandler(&*complete as *const _ as *mut _) };
        Ok(())
    }

    pub(super) fn encode_guest_dispatches(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pending: Vec<Pending>,
    ) -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let [translate, compare, translate_compact] = self.guest.kernels(self)?;
        Self::encode_guest_dispatches_with_kernels(
            cb,
            e,
            pending,
            &[translate, compare, translate_compact],
        )
    }

    /// Guest encode for the async worker: same fence/barrier semantics as [`Self::encode_guest`].
    pub(super) fn encode_guest_with_kernels(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        order: Ordering<'_>,
        pending: Vec<Pending>,
        kernels: &[&ProtocolObject<dyn MTLComputePipelineState>; 3],
    ) -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let e = Encoding(
            cb.computeCommandEncoder()
                .ok_or("no guest descriptor encoder")?,
        );
        if let Some(order) = order {
            order.wait_compute(&e);
        }
        Self::encode_guest_dispatches_with_kernels(cb, &e, pending, kernels)?;
        if let Some(order) = order {
            if !order.update_compute(&e) {
                return Err("no guest descriptor fence".into());
            }
            order.barrier();
        }
        drop(e);
        Ok(())
    }

    pub(super) fn encode_guest(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        order: Ordering<'_>,
        pending: Vec<Pending>,
    ) -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let [translate, compare, translate_compact] = self.guest.kernels(self)?;
        Self::encode_guest_with_kernels(
            cb,
            order,
            pending,
            &[translate, compare, translate_compact],
        )
    }
}

// SAFETY: guest Pending only retains Metal buffers / Arc pools; completion may run on any thread.
unsafe impl Send for Pending {}

impl Pending {
    pub(super) fn buffers(&self) -> [&ProtocolObject<dyn MTLBuffer>; 7] {
        let feedback = &**self.feedback.buffer();
        [
            &**self.entries.buffer(),
            &*self.table,
            &*self.heap,
            self.shadow.as_ref().map_or(feedback, |l| &**l.buffer()),
            self.addresses.as_deref().unwrap_or(feedback),
            self.strides.as_deref().unwrap_or(feedback),
            feedback,
        ]
    }

    pub(super) fn params(&self) -> &Params {
        &self.params
    }

    pub(super) fn compact(&self) -> bool {
        self.compact
    }

    pub(super) fn count(&self) -> usize {
        self.params.count as usize
    }

    pub(super) fn heap_ptr(&self) -> usize {
        ProtocolObject::from_ref(&*self.heap) as *const ProtocolObject<dyn MTLBuffer> as *const u8
            as usize
    }

    pub(super) fn stamp_mark(&mut self, mark: u64) {
        self.entries.mark = Some(mark);
        self.feedback.mark = Some(mark);
        if let Some(shadow) = &mut self.shadow {
            shadow.mark = Some(mark);
        }
    }

    pub(super) fn finish_feedback(&mut self) {
        self.read_feedback();
    }

    fn entries(&self) -> &[GuestEntry] {
        // SAFETY: the job owns the shared input buffer and fully initialized these entries.
        unsafe {
            std::slice::from_raw_parts(
                self.entries
                    .buffer()
                    .contents()
                    .cast::<GuestEntry>()
                    .as_ptr(),
                self.params.count as usize,
            )
        }
    }

    fn compact_entries(&self) -> &[GuestCompactEntry] {
        // SAFETY: the job owns the shared input buffer and fully initialized these compact entries.
        unsafe {
            std::slice::from_raw_parts(
                self.entries
                    .buffer()
                    .contents()
                    .cast::<GuestCompactEntry>()
                    .as_ptr(),
                self.params.count as usize,
            )
        }
    }

    /// Job entry ids of the kernel's rejection list; counts and logs each reason.
    fn rejected_ids(&self, raw: &[u32], reasons: &mut [u64; 5]) -> Vec<usize> {
        raw.iter()
            .map(|&raw| {
                let (id, reason) = crate::guest_reject::split(raw);
                let (index, v) = if self.compact {
                    let e = self.compact_entries()[id as usize];
                    (e.index, e.v)
                } else {
                    let e = self.entries()[id as usize];
                    (e.index, std::array::from_fn(|i| {
                        u32::from_le_bytes(e.slot[16 + 4 * i..20 + 4 * i].try_into().unwrap())
                    }))
                };
                if let Some(reason) = reason {
                    reasons[reason as usize] += 1;
                }
                crate::guest_reject::note(index, v, reason, true);
                id as usize
            })
            .collect()
    }

    fn read_feedback(&mut self) {
        self.reported = true;
        let p = self
            .feedback
            .buffer()
            .contents()
            .cast::<FeedbackHeader>()
            .as_ptr();
        // SAFETY: Metal finished the dispatches. The header and thread IDs fit their allocation.
        let data = unsafe { &*p };
        let [matched, gpu, size, fallback, pending] = data.counts.map(u64::from);
        let count = self.params.count as usize;
        let ids = p.wrapping_add(1).cast::<u32>();
        // SAFETY: the kernel appends rejected IDs at the start and pending IDs at the end.
        // Each thread writes at most one ID, so the initialized ranges cannot overlap.
        let raw = unsafe { std::slice::from_raw_parts(ids, fallback as usize) };
        let mut reasons = [0; 5];
        let rejected = self.rejected_ids(raw, &mut reasons);
        if self.compact {
            let entries = self.compact_entries();
            if !rejected.is_empty() {
                let mut report = self.sink.lock().unwrap();
                report
                    .rejected_compact
                    .extend(rejected.iter().map(|&id| (entries[id].index, entries[id].v)));
                add_reasons(&mut report, reasons);
            }
            frame_time::count(Metric::GuestFallback, fallback);
            frame_time::count(Metric::GuestLateFallback, fallback);
            return;
        }
        let pending_ids = unsafe {
            std::slice::from_raw_parts(ids.add(count - pending as usize), pending as usize)
        };
        let entries = self.entries();
        let entry_at = |&id: &u32| entries[id as usize];
        let mut report = self.sink.lock().unwrap();
        report
            .rejected
            .extend(rejected.iter().map(|&id| (entries[id].index, entries[id].slot)));
        add_reasons(&mut report, reasons);
        report.matched += matched;
        report.gpu_differs += gpu;
        report.size_differs += size;
        report.cpu_pending.extend(pending_ids.iter().map(entry_at));
        let left = DIFF_LIMIT.saturating_sub(report.differences.len());
        for diff in data
            .differences
            .iter()
            .take((data.logged as usize).min(left))
        {
            // SAFETY: each of these records had a unique atomic index and was written on the GPU.
            let diff = unsafe { diff.assume_init_ref() };
            let kind = match diff.kind {
                1 => GuestDifferenceKind::GpuDiffers,
                2 => GuestDifferenceKind::SizeDiffers,
                4 => GuestDifferenceKind::CpuPending,
                _ => continue,
            };
            report.differences.push(GuestDifference {
                entry: entries[diff.id as usize],
                kind,
                gpu: diff.gpu,
                cpu: diff.cpu,
            });
        }
        drop(report);
        frame_time::count(Metric::GuestMatch, matched);
        frame_time::count(Metric::GuestGpuDiffers, gpu);
        frame_time::count(Metric::GuestSizeDiffers, size);
        frame_time::count(Metric::GuestCpuPending, pending);
        frame_time::count(Metric::GuestMismatch, gpu + size + pending);
        frame_time::count(Metric::GuestFallback, fallback);
        frame_time::count(Metric::GuestLateFallback, fallback);
    }
}

fn add_reasons(report: &mut GuestFeedback, reasons: [u64; 5]) {
    for (total, n) in report.reasons.iter_mut().zip(reasons) {
        *total += n;
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.reported {
            let mut report = self.sink.lock().unwrap();
            if self.compact {
                report
                    .rejected_compact
                    .extend(self.compact_entries().iter().map(|e| (e.index, e.v)));
            } else {
                report.rejected.extend(
                    self.entries()
                        .iter()
                        .filter(|e| valid_slot(&e.slot))
                        .map(|e| (e.index, e.slot)),
                );
            }
            drop(report);
            frame_time::count(Metric::GuestFallback, u64::from(self.params.count));
            frame_time::count(Metric::GuestLateFallback, u64::from(self.params.count));
        }
    }
}

#[cfg(test)]
mod tests;
