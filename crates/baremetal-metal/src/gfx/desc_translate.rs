//! GPU translate of inline-CBV / null title records into 24-byte Metal descriptor entries.

pub use baremetal_backend::guest_descriptor::PoolMapEntry;
use baremetal_backend::guest_descriptor::{GpuDescFeedback, GpuDescSlots};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

/// Cap CPU-side Pending payload (indices + shared pool map) across undrained stages.
/// Prevents multi-GB RSS when a 250k-slot heap remirrors many times before submit.
const PENDING_CPU_CEILING: usize = 4 * 1024 * 1024;

const CBV_TAG_16: u16 = u16::from_le_bytes(*b"vC");
const PLACED_TAG_16: u16 = u16::from_le_bytes(*b"vP");
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
const RAW_SLOT: usize = 32;
const ENTRY: usize = 24;
const THREADS: usize = 256;
/// Hard ceiling for each grow-only BufPool MTLBuffer (indices / pool / fallback).
/// Remirror batches stay well under this; a runaway append must not allocate multi-GB heaps.
const BUF_POOL_CEILING: usize = 1024 * 1024;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant ushort CBV_TAG_16    = 0x4376; // "vC"
constant ushort PLACED_TAG_16 = 0x5076; // "vP"
constant uint   VIEW_TAG      = 0x45495676; // "vVIE"

struct PoolMapEntry {
    ulong title_va;
    ulong len;
    ulong metal_gpu_va;
};

struct TranslateParams {
    uint count;
    uint base_slot;
    uint pool_count;
    uint use_indices;
    // Byte offset of heap.start inside the raw pool MTLBuffer, in u32 units.
    // Avoids Metal setBuffer offset alignment limits for arbitrary 4B-aligned heaps.
    uint raw_base_u32;
    // IR heap capacity in 24-byte entries. Reject OOB slot indices before any write.
    uint out_heap_slots;
};

struct IRDescriptorTableEntry {
    ulong gpuVA;
    ulong textureViewID;
    ulong metadata;
};

static bool find_pool(
    device const PoolMapEntry *pools,
    uint n,
    ulong title_va,
    ulong size,
    thread PoolMapEntry &out
) {
    ulong end = title_va + max(size, (ulong)1);
    int lo = 0;
    int hi = (int)n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (pools[mid].title_va <= title_va) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int i = lo - 1;
    if (i < 0) {
        return false;
    }
    PoolMapEntry e = pools[i];
    if (title_va < e.title_va || end > e.title_va + e.len) {
        return false;
    }
    out = e;
    return true;
}

kernel void translate_descriptor_slots(
    device const uint *raw_records [[buffer(0)]],
    device const uint *slot_indices [[buffer(1)]],
    device const PoolMapEntry *pool_table [[buffer(2)]],
    device IRDescriptorTableEntry *out_heap [[buffer(3)]],
    device uchar *fallback_mask [[buffer(4)]],
    constant TranslateParams &params [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.count) {
        return;
    }
    uint slot = params.use_indices != 0 ? slot_indices[tid] : (params.base_slot + tid);
    // Guard against a bad compact-index / base that would write past the IR heap
    // (and the matching raw_records read at raw_base + slot*32).
    if (slot >= params.out_heap_slots) {
        fallback_mask[tid] = 1;
        return;
    }
    // 32-byte title slot: 12-byte record at offset 0 → three u32 words, then padding.
    // raw_base_u32 shifts from pool.base to heap.start inside the same MTLBuffer.
    uint base = params.raw_base_u32 + slot * 8u; // 32 bytes / 4
    uint w0 = raw_records[base + 0];
    uint w1 = raw_records[base + 1];
    uint w2 = raw_records[base + 2];

    ushort tag16 = (ushort)(w0 & 0xFFFFu);

    if (tag16 == CBV_TAG_16) {
        ulong title_va = ((ulong)(w0 >> 16) << 32) | (ulong)w1;
        uint size = w2;
        if (title_va == 0u) {
            fallback_mask[tid] = 1;
            return;
        }
        PoolMapEntry found;
        if (!find_pool(pool_table, params.pool_count, title_va, (ulong)size, found)) {
            fallback_mask[tid] = 1;
            return;
        }
        ulong gpu_va = found.metal_gpu_va + (title_va - found.title_va);
        // Matches Metal::write_buffer / IRDescriptorTableSetBuffer(entry, gpu, size).
        out_heap[slot].gpuVA = gpu_va;
        out_heap[slot].textureViewID = 0;
        out_heap[slot].metadata = (ulong)size;
        fallback_mask[tid] = 0;
        return;
    }

    if (w0 == VIEW_TAG || tag16 == PLACED_TAG_16) {
        // Texture / sampler / placed / general view: CPU remirror owns these.
        fallback_mask[tid] = 1;
        return;
    }

    // Zero / foreign: exact cleared null entry, no CPU fallback.
    out_heap[slot].gpuVA = 0;
    out_heap[slot].textureViewID = 0;
    out_heap[slot].metadata = 0;
    fallback_mask[tid] = 0;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct TranslateParams {
    count: u32,
    base_slot: u32,
    pool_count: u32,
    use_indices: u32,
    raw_base_u32: u32,
    out_heap_slots: u32,
}

pub struct GpuDescTranslator {
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct Pending {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Byte offset of heap.start inside `raw` (multiple of 4).
    raw_byte_offset: u64,
    /// Compact slot indices kept on the CPU until encode so staging never grows MTLBuffers.
    indices: Option<Vec<u32>>,
    /// Ring MTLBuffer holding `indices` for this submission (set at encode; keeps GPU reads live).
    indices_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    indices_byte_offset: usize,
    /// Shared across Pending jobs in a remirror wave (Arc avoids N× full clones of a large map).
    pool_map: Arc<[PoolMapEntry]>,
    /// `pool_map.len()` captured so we can drop the Arc after upload.
    pool_count: u32,
    pool_table: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    out_heap: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Fallback mask uploaded at encode (one byte per tid).
    fallback: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    base_slot: u32,
    count: u32,
    verify: bool,
    /// CPU reference words for verify (count × 3 u64), or empty.
    cpu_words: Vec<u64>,
    sink: Arc<Mutex<GpuDescFeedback>>,
}

/// Grow-only BufPool MTLBuffers capped at [`BUF_POOL_CEILING`]; 4-slot rings avoid CPU/GPU races.
#[derive(Default)]
struct BufPool {
    pool_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; 4],
    pool_ring_i: usize,
    pool_fingerprint: [u64; 4],
    /// Fingerprint already written into the current pool slot this submission (multi-job encode).
    pool_written_fp: Option<u64>,
    indices_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; 4],
    indices_ring_i: usize,
    indices_offset: usize,
    ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; 4],
    ring_i: usize,
    /// Fallback ring slots consumed this submission; overflow uses a fresh shared buffer.
    fallback_in_submit: usize,
    coalesce_scratch: Vec<u32>,
}

impl BufPool {
    fn ensure(
        slot: &mut Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
        dev: &ProtocolObject<dyn MTLDevice>,
        len: usize,
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let need = len.max(1);
        debug_assert!(
            need <= BUF_POOL_CEILING,
            "desc_translate BufPool request {need} exceeds ceiling {BUF_POOL_CEILING}"
        );
        let need = need.min(BUF_POOL_CEILING);
        if let Some(buf) = slot.as_ref()
            && buf.length() >= need
        {
            return buf.clone();
        }
        let buf = make_shared(dev, need);
        *slot = Some(buf.clone());
        buf
    }

    fn fallback_for_job(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        len: usize,
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        // Stay inside the 4-slot ring across submits; within one encode with >4 jobs,
        // wrap the ring (coalesce keeps job count tiny) so we never allocate an orphan buffer.
        self.fallback_in_submit = self.fallback_in_submit.saturating_add(1);
        let i = self.ring_i % self.ring.len();
        self.ring_i = self.ring_i.wrapping_add(1);
        Self::ensure(&mut self.ring[i], dev, len)
    }

    fn write_indices(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        ix: &[u32],
    ) -> (Retained<ProtocolObject<dyn MTLBuffer>>, usize) {
        let bytes = ix.len() * 4;
        let start = self.indices_offset;
        let need = start.saturating_add(bytes).min(BUF_POOL_CEILING).max(1);
        let slot = self.indices_ring_i % self.indices_ring.len();
        let buf = Self::ensure(&mut self.indices_ring[slot], dev, need);
        let writable = (buf.length().saturating_sub(start)).min(bytes);
        if writable > 0 {
            // SAFETY: shared buffer grown to `need`; exclusive CPU write before encode.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ix.as_ptr().cast::<u8>(),
                    buf.contents().as_ptr().cast::<u8>().add(start),
                    writable,
                );
            }
        }
        self.indices_offset = start.saturating_add(writable);
        (buf, start)
    }

    fn write_pool_table(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        pool_map: &[PoolMapEntry],
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let pool_bytes = (pool_map.len() * std::mem::size_of::<PoolMapEntry>())
            .max(1)
            .min(BUF_POOL_CEILING);
        let fingerprint = pool_map
            .first()
            .map(|e| e.title_va ^ e.len ^ e.metal_gpu_va ^ (pool_map.len() as u64))
            .unwrap_or(0);
        // Same fingerprint already uploaded this submit: reuse without rewriting.
        if self.pool_written_fp == Some(fingerprint) {
            let i = self.pool_ring_i % self.pool_ring.len();
            if let Some(buf) = self.pool_ring[i].as_ref() {
                return buf.clone();
            }
        }
        // Different map in the same submit would clobber the ring slot the earlier job still
        // reads — advance to the next ring slot instead of allocating an orphan buffer.
        if self.pool_written_fp.is_some() && self.pool_written_fp != Some(fingerprint) {
            self.pool_ring_i = self.pool_ring_i.wrapping_add(1);
            self.pool_written_fp = None;
        }
        let i = self.pool_ring_i % self.pool_ring.len();
        let buf = Self::ensure(&mut self.pool_ring[i], dev, pool_bytes);
        if !pool_map.is_empty() && self.pool_fingerprint[i] != fingerprint {
            let nbytes = pool_map.len() * std::mem::size_of::<PoolMapEntry>();
            // SAFETY: shared buffer sized for `pool_map` (clamped to ceiling).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pool_map.as_ptr().cast::<u8>(),
                    buf.contents().as_ptr().cast::<u8>(),
                    nbytes.min(buf.length()),
                );
            }
            self.pool_fingerprint[i] = fingerprint;
        }
        self.pool_written_fp = Some(fingerprint);
        buf
    }

    fn rotate_submission(&mut self) {
        self.indices_ring_i = self.indices_ring_i.wrapping_add(1);
        self.indices_offset = 0;
        self.pool_ring_i = self.pool_ring_i.wrapping_add(1);
        self.pool_written_fp = None;
        self.fallback_in_submit = 0;
    }

    /// Total allocated bytes across every pooled MTLBuffer (for leak tests).
    fn total_allocated(&self) -> usize {
        let mut n = 0usize;
        for b in self.pool_ring.iter().flatten() {
            n = n.saturating_add(b.length());
        }
        for b in self.indices_ring.iter().flatten() {
            n = n.saturating_add(b.length());
        }
        for b in self.ring.iter().flatten() {
            n = n.saturating_add(b.length());
        }
        n
    }

    /// Distinct Retained pointers currently held in the indices ring (race test).
    fn indices_ring_ptrs(&self) -> [usize; 4] {
        let mut out = [0usize; 4];
        for (i, slot) in self.indices_ring.iter().enumerate() {
            out[i] = slot
                .as_ref()
                .map(|b| Retained::as_ptr(b) as usize)
                .unwrap_or(0);
        }
        out
    }
}

/// Lazily compiled translator + pending jobs encoded on the next submission CB.
#[derive(Default)]
pub(crate) struct Translator {
    pso: OnceLock<Result<GpuDescTranslator, String>>,
    pub(crate) pending: RefCell<Vec<Pending>>,
    feedback: OnceLock<Arc<Mutex<GpuDescFeedback>>>,
    bufs: RefCell<BufPool>,
    /// Last pool map staged this wave (fingerprint → Arc) so remirrors share one allocation.
    pool_map_cache: RefCell<Option<(u64, Arc<[PoolMapEntry]>)>>,
    /// Compute encoders opened by the last [`Metal::encode_desc_translate`] (tests / traces).
    pub(crate) last_encode_dispatches: Cell<u64>,
}

impl Translator {
    fn shared_pool_map(&self, pool_map: &[PoolMapEntry]) -> Arc<[PoolMapEntry]> {
        let fp = (pool_map.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ pool_map
                .first()
                .map(|e| e.title_va ^ e.len ^ e.metal_gpu_va)
                .unwrap_or(0)
            ^ pool_map
                .last()
                .map(|e| e.title_va ^ e.metal_gpu_va)
                .unwrap_or(0);
        let mut cache = self.pool_map_cache.borrow_mut();
        if let Some((cfp, arc)) = cache.as_ref()
            && *cfp == fp
            && arc.len() == pool_map.len()
        {
            return Arc::clone(arc);
        }
        let arc: Arc<[PoolMapEntry]> = Arc::from(pool_map);
        *cache = Some((fp, Arc::clone(&arc)));
        arc
    }

    fn pending_cpu_bytes(pending: &[Pending]) -> usize {
        let mut bytes = 0usize;
        let mut seen_maps = Vec::new();
        for j in pending {
            bytes = bytes.saturating_add(j.indices.as_ref().map(|v| v.len() * 4).unwrap_or(0));
            let ptr = j.pool_map.as_ptr() as usize;
            if !seen_maps.contains(&ptr) {
                seen_maps.push(ptr);
                bytes = bytes.saturating_add(j.pool_map.len() * std::mem::size_of::<PoolMapEntry>());
            }
        }
        bytes
    }

    fn translator(&self, device: &ProtocolObject<dyn MTLDevice>) -> Result<&GpuDescTranslator, String> {
        match self.pso.get_or_init(|| GpuDescTranslator::new(device)) {
            Ok(t) => Ok(t),
            Err(e) => Err(e.clone()),
        }
    }

    pub(crate) fn feedback_sink(&self) -> Arc<Mutex<GpuDescFeedback>> {
        self.feedback
            .get_or_init(|| Arc::new(Mutex::new(GpuDescFeedback::default())))
            .clone()
    }

    pub(crate) fn take_feedback(&self) -> GpuDescFeedback {
        self.feedback
            .get()
            .map(|s| std::mem::take(&mut *s.lock().unwrap_or_else(|e| e.into_inner())))
            .unwrap_or_default()
    }
}

impl GpuDescTranslator {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(MSL), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let f = lib
            .newFunctionWithName(&NSString::from_str("translate_descriptor_slots"))
            .ok_or_else(|| "no translate_descriptor_slots function".to_string())?;
        let pso = device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| e.localizedDescription().to_string())?;
        Ok(Self { pso })
    }

    /// Encode one translate dispatch onto `cb` (own compute encoder, then endEncoding).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_translate(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        raw_records: &ProtocolObject<dyn MTLBuffer>,
        raw_byte_offset: u64,
        slot_indices: Option<&ProtocolObject<dyn MTLBuffer>>,
        indices_byte_offset: usize,
        base_slot: u32,
        count: u32,
        pool_table: &ProtocolObject<dyn MTLBuffer>,
        pool_count: u32,
        out_heap: &ProtocolObject<dyn MTLBuffer>,
        fallback_mask: &ProtocolObject<dyn MTLBuffer>,
    ) {
        if count == 0 {
            return;
        }
        debug_assert_eq!(
            raw_byte_offset % 4,
            0,
            "raw_byte_offset must be 4-byte aligned"
        );
        let out_heap_slots = (out_heap.length() / ENTRY) as u32;
        let encoder = cb.computeCommandEncoder().expect("desc_translate encoder");
        encoder.setComputePipelineState(&self.pso);
        // SAFETY: buffers outlive the command buffer. Raw heap offset is applied via
        // `raw_base_u32` (alignment-proof); indices use a byte offset into the staging buffer.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(raw_records), 0, 0);
            // Placeholder bind when indices are unused keeps buffer(1) valid on all drivers.
            encoder.setBuffer_offset_atIndex(
                Some(slot_indices.unwrap_or(raw_records)),
                if slot_indices.is_some() {
                    indices_byte_offset
                } else {
                    0
                },
                1,
            );
            encoder.setBuffer_offset_atIndex(Some(pool_table), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(out_heap), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(fallback_mask), 0, 4);
        }
        let params = TranslateParams {
            count,
            base_slot,
            pool_count,
            use_indices: u32::from(slot_indices.is_some()),
            raw_base_u32: (raw_byte_offset / 4) as u32,
            out_heap_slots,
        };
        // SAFETY: setBytes copies `params` before returning.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::new((&params as *const TranslateParams).cast_mut().cast())
                    .expect("non-null"),
                std::mem::size_of::<TranslateParams>(),
                5,
            );
        }
        let tg = MTLSize {
            width: THREADS,
            height: 1,
            depth: 1,
        };
        let groups = MTLSize {
            width: (count as usize).div_ceil(THREADS),
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
        encoder.endEncoding();
    }
}

fn make_shared(dev: &ProtocolObject<dyn MTLDevice>, len: usize) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    dev.newBufferWithLength_options(len.max(1), MTLResourceOptions::StorageModeShared)
        .expect("shared buffer")
}

impl crate::metal::Metal {
    /// Stage/run GPU translate. `raw_byte_offset` = heap.start inside the pool MTLBuffer.
    pub fn gpu_translate_descriptors(
        &self,
        heap: &crate::gfx::Heap,
        raw_records: &crate::metal::Buffer,
        raw_byte_offset: u64,
        slots: GpuDescSlots<'_>,
        pool_map: &[PoolMapEntry],
        fallback_mask: &mut [u8],
        verify: bool,
        cpu_words: Option<&[[u64; 3]]>,
    ) -> bool {
        self.gpu_translate_descriptors_inner(
            heap,
            raw_records,
            raw_byte_offset,
            slots,
            pool_map,
            fallback_mask,
            verify,
            cpu_words,
        )
    }

    pub fn gpu_translate_descriptors_inner(
        &self,
        heap: &crate::gfx::Heap,
        raw_records: &crate::metal::Buffer,
        raw_byte_offset: u64,
        slots: GpuDescSlots<'_>,
        pool_map: &[PoolMapEntry],
        fallback_mask: &mut [u8],
        verify: bool,
        cpu_words: Option<&[[u64; 3]]>,
    ) -> bool {
        let count = slots.count();
        if count == 0 || heap.kind != crate::resources::HeapKind::Resource {
            return false;
        }
        // Verify needs a host mask; production On path may pass `&mut []` and skip writeback.
        if verify && fallback_mask.len() < count as usize {
            return false;
        }
        if raw_byte_offset % 4 != 0 {
            return false;
        }
        let Ok(translator) = self.desc_translate.translator(&self.dev) else {
            return false;
        };
        let (indices, base_slot) = match slots {
            GpuDescSlots::Range { base, .. } => (None, base),
            GpuDescSlots::Indices(ix) => (Some(ix.to_vec()), 0),
        };
        let sink = self.desc_translate.feedback_sink();
        let cpu_flat: Vec<u64> = cpu_words
            .map(|w| w.iter().flat_map(|e| e.iter().copied()).collect())
            .unwrap_or_default();
        let pool_arc = self.desc_translate.shared_pool_map(pool_map);
        let pool_count = pool_arc.len() as u32;
        let mut pending = Pending {
            raw: raw_records.buf.clone(),
            raw_byte_offset,
            indices,
            indices_buf: None,
            indices_byte_offset: 0,
            pool_map: pool_arc,
            pool_count,
            pool_table: None,
            out_heap: heap.buf().clone(),
            fallback: None,
            base_slot,
            count,
            verify,
            cpu_words: cpu_flat,
            sink,
        };
        if verify {
            // Verify needs the mask (and optional word compare) before remirror continues.
            let mut bufs = self.desc_translate.bufs.borrow_mut();
            upload_pending(&self.dev, &mut bufs, &mut pending);
            drop(bufs);
            let queue = self.dev.newCommandQueue().expect("desc_translate verify queue");
            let cb = queue.commandBuffer().expect("desc_translate verify cb");
            translator.encode_translate(
                &cb,
                &pending.raw,
                pending.raw_byte_offset,
                pending.indices_buf.as_deref(),
                pending.indices_byte_offset,
                pending.base_slot,
                pending.count,
                pending.pool_table.as_ref().expect("verify pool_table"),
                pending.pool_count,
                &pending.out_heap,
                pending.fallback.as_ref().expect("verify fallback"),
            );
            cb.commit();
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return false;
            }
            // SAFETY: GPU finished; shared fallback buffer.
            let mask = unsafe {
                std::slice::from_raw_parts(
                    pending
                        .fallback
                        .as_ref()
                        .expect("verify fallback")
                        .contents()
                        .as_ptr()
                        .cast::<u8>(),
                    count as usize,
                )
            };
            fallback_mask[..count as usize].copy_from_slice(mask);
            let mut feedback = GpuDescFeedback::default();
            for (tid, &bit) in mask.iter().enumerate() {
                if bit != 0 {
                    feedback.fallback.push(tid as u32);
                }
            }
            if !pending.cpu_words.is_empty() {
                // SAFETY: heap contents idle after wait.
                let got = unsafe {
                    std::slice::from_raw_parts(heap.contents_ptr().cast::<u64>(), heap.count * 3)
                };
                match slots {
                    GpuDescSlots::Range { base, count } => {
                        for tid in 0..count as usize {
                            if mask[tid] != 0 {
                                continue;
                            }
                            let slot = base as usize + tid;
                            let want = &pending.cpu_words[tid * 3..tid * 3 + 3];
                            let have = &got[slot * 3..slot * 3 + 3];
                            if have == want {
                                feedback.matched += 1;
                            } else {
                                feedback.differs += 1;
                            }
                        }
                    }
                    GpuDescSlots::Indices(ix) => {
                        for (tid, &slot) in ix.iter().enumerate() {
                            if mask[tid] != 0 {
                                continue;
                            }
                            let want = &pending.cpu_words[tid * 3..tid * 3 + 3];
                            let have = &got[slot as usize * 3..slot as usize * 3 + 3];
                            if have == want {
                                feedback.matched += 1;
                            } else {
                                feedback.differs += 1;
                            }
                        }
                    }
                }
                debug_assert_eq!(
                    feedback.differs, 0,
                    "GPU_DESC_TRANSLATE=verify: {} word mismatches",
                    feedback.differs
                );
            }
            *pending.sink.lock().unwrap_or_else(|e| e.into_inner()) = feedback;
            // Verify used the current ring slot synchronously; rotate so the next stage is clean.
            self.desc_translate.bufs.borrow_mut().rotate_submission();
            true
        } else {
            // Production path: encode on the next submission CB (no CPU wait).
            if !fallback_mask.is_empty() {
                let n = (count as usize).min(fallback_mask.len());
                fallback_mask[..n].fill(0);
            }
            let mut queue = self.desc_translate.pending.borrow_mut();
            // Bound CPU staging: coalesce same-heap jobs before exceeding the ceiling.
            let next_bytes = Translator::pending_cpu_bytes(std::slice::from_ref(&pending));
            if Translator::pending_cpu_bytes(&queue).saturating_add(next_bytes) > PENDING_CPU_CEILING
                && queue.len() > 1
            {
                let drained = std::mem::take(&mut *queue);
                let mut bufs = self.desc_translate.bufs.borrow_mut();
                *queue = coalesce_pending(&mut bufs, drained);
            }
            if Translator::pending_cpu_bytes(&queue).saturating_add(next_bytes) > PENDING_CPU_CEILING {
                // Still over budget after coalesce: drop this stage (CPU remirror keeps correctness).
                return false;
            }
            queue.push(pending);
            true
        }
    }

    pub fn take_gpu_desc_feedback(&self) -> GpuDescFeedback {
        self.desc_translate.take_feedback()
    }

    /// Compute encoders opened by the most recent [`Self::encode_desc_translate`].
    pub fn last_desc_translate_dispatches(&self) -> u64 {
        self.desc_translate.last_encode_dispatches.get()
    }

    pub(crate) fn encode_desc_translate(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), String> {
        objc2::rc::autoreleasepool(|_| self.encode_desc_translate_inner(cb))
    }

    fn encode_desc_translate_inner(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), String> {
        // Always drain: a submit with no draws/dispatches must not leave jobs across frames.
        let pending = self.desc_translate.pending.take();
        self.desc_translate.pool_map_cache.borrow_mut().take();
        if pending.is_empty() {
            self.desc_translate.last_encode_dispatches.set(0);
            return Ok(());
        }
        let translator = match self.desc_translate.translator(&self.dev) {
            Ok(t) => t,
            Err(e) => {
                // Put jobs back so a later submit can retry; do not grow rings on failure.
                *self.desc_translate.pending.borrow_mut() = pending;
                return Err(e);
            }
        };
        // Merge Pending jobs that share the same raw heap + IR heap + byte offset into one
        // contiguous indices list and one MTLComputeCommandEncoder (GTA VI's main resource heap).
        let mut pending = {
            let mut bufs = self.desc_translate.bufs.borrow_mut();
            coalesce_pending(&mut bufs, pending)
        };
        {
            let mut bufs = self.desc_translate.bufs.borrow_mut();
            for job in &mut pending {
                upload_pending(&self.dev, &mut bufs, job);
            }
        }
        let mut dispatches = 0u64;
        for job in &pending {
            translator.encode_translate(
                cb,
                &job.raw,
                job.raw_byte_offset,
                job.indices_buf.as_deref(),
                job.indices_byte_offset,
                job.base_slot,
                job.count,
                job.pool_table.as_ref().expect("pool_table"),
                job.pool_count,
                &job.out_heap,
                job.fallback.as_ref().expect("fallback"),
            );
            dispatches += 1;
        }
        self.desc_translate.last_encode_dispatches.set(dispatches);
        // Next stage batch appends into a fresh ring slot so in-flight CBs keep their indices.
        self.desc_translate.bufs.borrow_mut().rotate_submission();
        // On-path jobs do not accumulate fallback tids (that leaked multi-GB RSS). Retain
        // MTLBuffers until the CB completes so GPU reads stay live.
        let pending = Mutex::new(pending);
        let complete =
            block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                objc2::rc::autoreleasepool(|_| {
                    let _ = done;
                    // Drop retained MTLBuffers / empty CPU payloads once the GPU finished.
                    let _ = std::mem::take(&mut *pending.lock().unwrap_or_else(|e| e.into_inner()));
                });
            });
        // SAFETY: Metal retains the block until the CB finishes.
        unsafe { cb.addCompletedHandler(&*complete as *const _ as *mut _) };
        Ok(())
    }
}

/// Upload one Pending job's CPU payloads into BufPool ring slots for this submission.
fn upload_pending(dev: &ProtocolObject<dyn MTLDevice>, bufs: &mut BufPool, job: &mut Pending) {
    let pool_buf = bufs.write_pool_table(dev, &job.pool_map);
    let (idx_mtl, idx_off) = match job.indices.as_deref() {
        Some(ix) => {
            let (b, o) = bufs.write_indices(dev, ix);
            (Some(b), o)
        }
        None => (None, 0usize),
    };
    let mask_buf = bufs.fallback_for_job(dev, (job.count as usize).max(1));
    // SAFETY: exclusive shared buffer before encode.
    unsafe {
        std::slice::from_raw_parts_mut(
            mask_buf.contents().as_ptr().cast::<u8>(),
            job.count as usize,
        )
        .fill(0xFF);
    }
    job.pool_table = Some(pool_buf);
    job.indices_buf = idx_mtl;
    job.indices_byte_offset = idx_off;
    job.fallback = Some(mask_buf);
    // CPU payloads are on the GPU now — drop them so in-flight CBs do not pin multi-MB Vecs.
    job.indices = None;
    job.pool_map = Arc::from([]);
    if !job.verify {
        job.cpu_words.clear();
        job.cpu_words.shrink_to_fit();
    }
}

/// Identity of a Pending job that can share one compute dispatch.
fn coalesce_key(job: &Pending) -> (usize, usize, u64) {
    (
        Retained::as_ptr(&job.raw) as usize,
        Retained::as_ptr(&job.out_heap) as usize,
        job.raw_byte_offset,
    )
}

/// Fold Pending index-jobs that share `(raw, out_heap, raw_byte_offset)` into one dispatch each.
/// Concatenation is CPU-only (Pending holds `Vec<u32>`), so coalesce never grows MTLBuffers.
fn coalesce_pending(bufs: &mut BufPool, pending: Vec<Pending>) -> Vec<Pending> {
    if pending.len() <= 1 {
        return pending;
    }
    // Preserve first-seen key order so encode order stays deterministic.
    let mut order: Vec<(usize, usize, u64)> = Vec::new();
    let mut groups: baremetal_core::fast_hash::FxHashMap<(usize, usize, u64), Vec<Pending>> =
        baremetal_core::fast_hash::FxHashMap::default();
    for job in pending {
        let key = coalesce_key(&job);
        if !groups.contains_key(&key) {
            order.push(key);
        }
        groups.entry(key).or_default().push(job);
    }
    let mut out = Vec::with_capacity(order.len());
    for key in order {
        let jobs = groups.remove(&key).unwrap_or_default();
        if jobs.len() == 1 || jobs.iter().any(|j| j.indices.is_none()) {
            out.extend(jobs);
            continue;
        }
        let total: usize = jobs.iter().map(|j| j.count as usize).sum();
        let mut scratch = std::mem::take(&mut bufs.coalesce_scratch);
        scratch.clear();
        scratch.reserve(total);
        for job in &jobs {
            if let Some(ix) = job.indices.as_ref() {
                scratch.extend_from_slice(ix);
            }
        }
        debug_assert_eq!(scratch.len(), total);
        let first = &jobs[0];
        out.push(Pending {
            raw: first.raw.clone(),
            raw_byte_offset: first.raw_byte_offset,
            indices: Some(std::mem::take(&mut scratch)),
            indices_buf: None,
            indices_byte_offset: 0,
            pool_map: Arc::clone(&first.pool_map),
            pool_count: first.pool_count,
            pool_table: None,
            out_heap: first.out_heap.clone(),
            fallback: None,
            base_slot: 0,
            count: total as u32,
            verify: false,
            cpu_words: Vec::new(),
            sink: first.sink.clone(),
        });
        bufs.coalesce_scratch = scratch;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::metal::Metal;
    use crate::resources::{HeapKind, ResourceBackend};
    use baremetal_backend::guest_descriptor::GpuDescSlots;
    use std::time::Instant;

    fn encode_cbv(title_va: u64, size: u32) -> [u32; 3] {
        assert!(title_va < (1u64 << 48), "inline CBV address is 48-bit");
        [
            u32::from(CBV_TAG_16) | (((title_va >> 32) as u32) << 16),
            title_va as u32,
            size,
        ]
    }

    fn encode_view(index: u32, generation: u32) -> [u32; 3] {
        [VIEW_TAG, index, generation]
    }

    fn encode_placed(title_va: u64, shape_index: u32) -> [u32; 3] {
        [
            u32::from(PLACED_TAG_16) | (((title_va >> 32) as u32) << 16),
            title_va as u32,
            shape_index,
        ]
    }

    fn write_raw_slot(raw: &mut [u8], slot: usize, words: [u32; 3]) {
        let off = slot * RAW_SLOT;
        for (n, w) in words.iter().enumerate() {
            raw[off + n * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        // Leave the remaining 20 bytes as garbage / padding.
        for b in &mut raw[off + 12..off + RAW_SLOT] {
            *b = 0xA5;
        }
    }

    fn buf_words(buf: &ProtocolObject<dyn MTLBuffer>) -> &[u64] {
        let n = buf.length() / 8;
        // SAFETY: shared buffer, idle after waitUntilCompleted; length is a multiple of 8.
        unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u64>(), n) }
    }

    fn buf_bytes(buf: &ProtocolObject<dyn MTLBuffer>) -> &[u8] {
        // SAFETY: shared buffer contents are mapped for the buffer's lifetime.
        unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), buf.length()) }
    }

    fn buf_bytes_mut(buf: &ProtocolObject<dyn MTLBuffer>) -> &mut [u8] {
        // SAFETY: shared buffer, CPU-only before commit.
        unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<u8>(), buf.length()) }
    }

    fn make_shared(dev: &ProtocolObject<dyn MTLDevice>, len: usize) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .expect("shared buffer")
    }

    #[test]
    fn gpu_translates_4096_mixed_slots_matching_write_buffer_and_clear_entry() {
        let metal = Metal::new().expect("Metal device");
        let translator = GpuDescTranslator::new(&metal.dev).expect("compile translate kernel");
        let queue = metal.dev.newCommandQueue().expect("queue");

        const N: usize = 4096;
        // Three non-contiguous title pools backed by distinct Metal buffers.
        let pools_host = [
            (0x0000_1000_0000_u64, 64 * 1024u64),
            (0x0000_2000_1000_u64, 32 * 1024u64),
            (0x0000_3000_8000_u64, 48 * 1024u64),
        ];
        let metal_bufs: Vec<_> = pools_host
            .iter()
            .map(|&(_, len)| metal.host_buffer(len as usize).expect("pool buffer"))
            .collect();
        let mut pool_entries: Vec<PoolMapEntry> = pools_host
            .iter()
            .zip(&metal_bufs)
            .map(|(&(title_va, len), (buf, _))| PoolMapEntry {
                title_va,
                len,
                metal_gpu_va: buf.buf.gpuAddress(),
            })
            .collect();
        pool_entries.sort_by_key(|e| e.title_va);

        let raw = make_shared(&metal.dev, N * RAW_SLOT);
        let out = make_shared(&metal.dev, N * ENTRY);
        let mask = make_shared(&metal.dev, N);
        let pool_buf = make_shared(&metal.dev, pool_entries.len() * std::mem::size_of::<PoolMapEntry>());
        // SAFETY: pool_buf is large enough and idle.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pool_entries.as_ptr().cast::<u8>(),
                pool_buf.contents().as_ptr().cast::<u8>(),
                pool_entries.len() * std::mem::size_of::<PoolMapEntry>(),
            );
        }

        // Sentinel so Case-3 slots that must stay untouched are detectable.
        let sentinel = [0x1111_1111_1111_1111u64, 0x2222_2222_2222_2222, 0x3333_3333_3333_3333];
        {
            let words = unsafe {
                std::slice::from_raw_parts_mut(out.contents().as_ptr().cast::<u64>(), N * 3)
            };
            for i in 0..N {
                words[i * 3..i * 3 + 3].copy_from_slice(&sentinel);
            }
            buf_bytes_mut(&mask).fill(0xFF);
        }

        let raw_bytes = buf_bytes_mut(&raw);
        // Track expected outcomes per slot.
        #[derive(Clone, Copy)]
        enum Expect {
            Null,
            Cbv { pool: usize, offset: u64, size: u32 },
            Fallback, // leave out untouched
        }
        let mut expect = vec![Expect::Null; N];

        for slot in 0..N {
            match slot % 7 {
                0 => {
                    // Inline CBV in pool 0.
                    let offset = ((slot * 64) % 60_000) as u64;
                    let size = 64 + (slot as u32 % 8) * 16;
                    let title_va = pools_host[0].0 + offset;
                    write_raw_slot(raw_bytes, slot, encode_cbv(title_va, size));
                    expect[slot] = Expect::Cbv {
                        pool: 0,
                        offset,
                        size,
                    };
                }
                1 => {
                    // Inline CBV in pool 1 (non-contiguous mapping).
                    let offset = ((slot * 48) % 30_000) as u64;
                    let size = 128;
                    let title_va = pools_host[1].0 + offset;
                    write_raw_slot(raw_bytes, slot, encode_cbv(title_va, size));
                    expect[slot] = Expect::Cbv {
                        pool: 1,
                        offset,
                        size,
                    };
                }
                2 => {
                    // Inline CBV in pool 2.
                    let offset = ((slot * 32) % 40_000) as u64;
                    let size = 256;
                    let title_va = pools_host[2].0 + offset;
                    write_raw_slot(raw_bytes, slot, encode_cbv(title_va, size));
                    expect[slot] = Expect::Cbv {
                        pool: 2,
                        offset,
                        size,
                    };
                }
                3 => {
                    // Zero record → cleared null, no fallback.
                    write_raw_slot(raw_bytes, slot, [0, 0, 0]);
                    expect[slot] = Expect::Null;
                }
                4 => {
                    // Foreign garbage (not CBV / PLACED / VIEW).
                    write_raw_slot(raw_bytes, slot, [0xDEAD_BEEF, 0xCAFE_BABE, 0x1122_3344]);
                    expect[slot] = Expect::Null;
                }
                5 => {
                    // VIEW_TAG → CPU fallback, out untouched.
                    write_raw_slot(raw_bytes, slot, encode_view(slot as u32, 7));
                    expect[slot] = Expect::Fallback;
                }
                _ => {
                    // Mix of placed + unmapped CBV.
                    if slot % 2 == 0 {
                        write_raw_slot(raw_bytes, slot, encode_placed(0x0000_4000_0000, 3));
                        expect[slot] = Expect::Fallback;
                    } else {
                        // Unmapped title VA (no pool covers it).
                        write_raw_slot(raw_bytes, slot, encode_cbv(0x0000_DEAD_0000, 64));
                        expect[slot] = Expect::Fallback;
                    }
                }
            }
        }

        // CPU reference heap via write_buffer / clear_entry.
        let ref_heap = metal.create_heap(HeapKind::Resource, N).expect("ref heap");
        for (slot, e) in expect.iter().enumerate() {
            match *e {
                Expect::Null => metal.clear_entry(&ref_heap, slot),
                Expect::Cbv { pool, offset, size } => {
                    let (buf, base) = &metal_bufs[pool];
                    let title = unsafe { base.add(offset as usize) };
                    metal.write_buffer(&ref_heap, slot, buf, title, size);
                }
                Expect::Fallback => {}
            }
        }

        let cb = queue.commandBuffer().expect("cb");
        translator.encode_translate(
            &cb,
            &raw,
            0,
            None,
            0,
            0,
            N as u32,
            &pool_buf,
            pool_entries.len() as u32,
            &out,
            &mask,
        );
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());

        let out_words = buf_words(&out);
        let mask_bytes = buf_bytes(&mask);
        let mut fallback_only = 0usize;
        for slot in 0..N {
            match expect[slot] {
                Expect::Null | Expect::Cbv { .. } => {
                    assert_eq!(mask_bytes[slot], 0, "slot {slot} should not fallback");
                    let got = [
                        out_words[slot * 3],
                        out_words[slot * 3 + 1],
                        out_words[slot * 3 + 2],
                    ];
                    let want = ref_heap.capture_descriptor(slot).words;
                    assert_eq!(got, want, "slot {slot} entry words mismatch");
                    // Also compare raw 24 bytes against the Metal heap buffer.
                    let got_b = &buf_bytes(&out)[slot * ENTRY..][..ENTRY];
                    let want_b = unsafe {
                        std::slice::from_raw_parts(
                            ref_heap.contents_ptr().add(slot).cast::<u8>(),
                            ENTRY,
                        )
                    };
                    assert_eq!(got_b, want_b, "slot {slot} byte mismatch");
                }
                Expect::Fallback => {
                    assert_eq!(mask_bytes[slot], 1, "slot {slot} must fallback");
                    fallback_only += 1;
                    let got = [
                        out_words[slot * 3],
                        out_words[slot * 3 + 1],
                        out_words[slot * 3 + 2],
                    ];
                    assert_eq!(got, sentinel, "slot {slot} must leave out_heap untouched");
                }
            }
        }
        assert!(fallback_only > 0, "test must exercise fallback slots");
        println!(
            "desc_translate 4096-slot correctness: ok (fallback={fallback_only}, handled={})",
            N - fallback_only
        );
    }

    #[test]
    fn gpu_translates_16384_slots_under_2ms() {
        let metal = Metal::new().expect("Metal device");
        println!("device: {}", metal.dev.name());
        let translator = GpuDescTranslator::new(&metal.dev).expect("compile translate kernel");
        let queue = metal.dev.newCommandQueue().expect("queue");

        const N: usize = 16_384;
        let (pool_buf_host, pool_base) = metal.host_buffer(256 * 1024).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_1000_0000,
            len: 256 * 1024,
            metal_gpu_va: pool_buf_host.buf.gpuAddress(),
        };
        let pool_buf = make_shared(&metal.dev, std::mem::size_of::<PoolMapEntry>());
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&pool_entry as *const PoolMapEntry).cast::<u8>(),
                pool_buf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<PoolMapEntry>(),
            );
        }

        let raw = make_shared(&metal.dev, N * RAW_SLOT);
        let out = make_shared(&metal.dev, N * ENTRY);
        let mask = make_shared(&metal.dev, N);
        let raw_bytes = buf_bytes_mut(&raw);
        for slot in 0..N {
            let offset = (slot * 16) as u64 % (250 * 1024);
            let title_va = pool_entry.title_va + offset;
            write_raw_slot(raw_bytes, slot, encode_cbv(title_va, 64));
        }
        let _ = pool_base; // keep host mapping live via pool_buf_host

        // Warm-up (pipeline / residency).
        {
            let cb = queue.commandBuffer().expect("warmup cb");
            translator.encode_translate(
                &cb,
                &raw,
                0,
                None,
                0,
                0,
                N as u32,
                &pool_buf,
                1,
                &out,
                &mask,
            );
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        }

        let mut best_gpu_ms = f64::MAX;
        let mut best_wall_ms = f64::MAX;
        for _ in 0..5 {
            let wall = Instant::now();
            let cb = queue.commandBuffer().expect("cb");
            translator.encode_translate(
                &cb,
                &raw,
                0,
                None,
                0,
                0,
                N as u32,
                &pool_buf,
                1,
                &out,
                &mask,
            );
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
            let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
            let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            best_gpu_ms = best_gpu_ms.min(gpu_ms);
            best_wall_ms = best_wall_ms.min(wall_ms);
        }
        println!(
            "desc_translate 16384-slot timing: best GPU {best_gpu_ms:.3} ms, best wall {best_wall_ms:.3} ms"
        );
        assert!(
            best_gpu_ms < 2.0,
            "16,384-slot GPU translate took {best_gpu_ms:.3} ms (want < 2 ms)"
        );

        // Spot-check a few slots against write_buffer.
        let ref_heap = metal.create_heap(HeapKind::Resource, 8).expect("ref");
        let out_words = buf_words(&out);
        for slot in [0usize, 100, 4095, 16383] {
            let offset = (slot * 16) as u64 % (250 * 1024);
            let title = unsafe { pool_base.add(offset as usize) };
            metal.write_buffer(&ref_heap, 0, &pool_buf_host, title, 64);
            let want = ref_heap.capture_descriptor(0).words;
            let got = [
                out_words[slot * 3],
                out_words[slot * 3 + 1],
                out_words[slot * 3 + 2],
            ];
            assert_eq!(got, want, "spot-check slot {slot}");
            assert_eq!(buf_bytes(&mask)[slot], 0);
        }
    }

    #[test]
    fn gpu_translates_via_compact_slot_indices() {
        let metal = Metal::new().expect("Metal device");
        let translator = GpuDescTranslator::new(&metal.dev).expect("compile");
        let queue = metal.dev.newCommandQueue().expect("queue");

        const HEAP: usize = 64;
        let (pool_host, pool_base) = metal.host_buffer(4096).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_5000_0000,
            len: 4096,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        let pool_buf = make_shared(&metal.dev, std::mem::size_of::<PoolMapEntry>());
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&pool_entry as *const PoolMapEntry).cast::<u8>(),
                pool_buf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<PoolMapEntry>(),
            );
        }

        let raw = make_shared(&metal.dev, HEAP * RAW_SLOT);
        let out = make_shared(&metal.dev, HEAP * ENTRY);
        let indices: [u32; 4] = [3, 7, 11, 40];
        let idx_buf = make_shared(&metal.dev, indices.len() * 4);
        let mask = make_shared(&metal.dev, indices.len());
        unsafe {
            std::ptr::copy_nonoverlapping(
                indices.as_ptr().cast::<u8>(),
                idx_buf.contents().as_ptr().cast::<u8>(),
                indices.len() * 4,
            );
            std::slice::from_raw_parts_mut(out.contents().as_ptr().cast::<u64>(), HEAP * 3).fill(9);
        }
        let raw_bytes = buf_bytes_mut(&raw);
        for &slot in &indices {
            let title_va = pool_entry.title_va + u64::from(slot) * 16;
            write_raw_slot(raw_bytes, slot as usize, encode_cbv(title_va, 32));
        }

        let cb = queue.commandBuffer().expect("cb");
        translator.encode_translate(
            &cb,
            &raw,
            0,
            Some(&idx_buf),
            0,
            0,
            indices.len() as u32,
            &pool_buf,
            1,
            &out,
            &mask,
        );
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);

        let ref_heap = metal.create_heap(HeapKind::Resource, HEAP).expect("ref");
        let out_words = buf_words(&out);
        for (i, &slot) in indices.iter().enumerate() {
            let title = unsafe { pool_base.add(slot as usize * 16) };
            metal.write_buffer(&ref_heap, slot as usize, &pool_host, title, 32);
            assert_eq!(buf_bytes(&mask)[i], 0);
            let got = [
                out_words[slot as usize * 3],
                out_words[slot as usize * 3 + 1],
                out_words[slot as usize * 3 + 2],
            ];
            assert_eq!(got, ref_heap.capture_descriptor(slot as usize).words);
        }
    }

    #[test]
    fn gpu_translate_reuses_shared_buffers_across_calls() {
        let metal = Metal::new().expect("Metal device");
        let (pool_host, pool_base) = metal.host_buffer(4096).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_6000_0000,
            len: 4096,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        let heap = metal
            .create_heap(crate::resources::HeapKind::Resource, 64)
            .expect("heap");
        let raw = {
            let (buf, ptr) = metal.host_buffer(64 * RAW_SLOT).expect("raw");
            // SAFETY: host buffer mapped for the process.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, 64 * RAW_SLOT) };
            for slot in 0..8usize {
                let title_va = pool_entry.title_va + (slot as u64) * 16;
                write_raw_slot(bytes, slot, encode_cbv(title_va, 32));
            }
            let _ = pool_base;
            buf
        };
        let mut mask = vec![0u8; 8];
        assert!(metal.gpu_translate_descriptors(
            &heap,
            &raw,
            0,
            GpuDescSlots::Range { base: 0, count: 8 },
            &[pool_entry],
            &mut mask,
            false,
            None,
        ));
        // Staging is CPU-only: BufPool stays empty until encode.
        assert_eq!(metal.desc_translate.bufs.borrow().total_allocated(), 0);
        // Fill several pending jobs, then drain: lengths must stay flat (grow-only reuse).
        for _ in 0..6 {
            assert!(metal.gpu_translate_descriptors(
                &heap,
                &raw,
                0,
                GpuDescSlots::Range { base: 0, count: 8 },
                &[pool_entry],
                &mut mask,
                false,
                None,
            ));
        }
        let cb = metal
            .dev
            .newCommandQueue()
            .unwrap()
            .commandBuffer()
            .unwrap();
        metal.encode_desc_translate(&cb).unwrap();
        assert!(
            metal.desc_translate.pending.borrow().is_empty(),
            "encode_desc_translate must clear pending"
        );
        let allocated = metal.desc_translate.bufs.borrow().total_allocated();
        assert!(
            allocated > 0 && allocated < BUF_POOL_CEILING,
            "pooled MTLBuffers must stay under 1 MiB (got {allocated})"
        );
        metal.encode_desc_translate(&cb).unwrap();
        assert!(metal.desc_translate.pending.borrow().is_empty());
        println!("desc_translate buffer reuse: allocated={allocated}, pending drained");
    }

    #[test]
    fn gpu_translates_nonzero_raw_offset_and_multiple_pending_batches() {
        let metal = Metal::new().expect("Metal device");
        let (pool_host, pool_base) = metal.host_buffer(16 * 1024).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_7000_0000,
            len: 16 * 1024,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };

        // Raw pool buffer with heaps at non-zero offsets (0x300 and 0x1004).
        const RAW_LEN: usize = 0x1004 + 64 * RAW_SLOT;
        let (raw_buf, raw_ptr) = metal.host_buffer(RAW_LEN).expect("raw");
        // SAFETY: exclusive host buffer before encode.
        let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, RAW_LEN) };
        raw_bytes.fill(0xCD);

        let batches: [(u64, [u32; 4]); 3] = [
            (0x300, [0, 2, 5, 7]),
            (0x1004, [1, 3, 4, 6]),
            (0x300, [8, 9, 10, 11]),
        ];
        let heap = metal
            .create_heap(HeapKind::Resource, 64)
            .expect("heap");
        // Sentinel so untouched slots are detectable.
        {
            let words = unsafe {
                std::slice::from_raw_parts_mut(heap.contents_ptr().cast::<u64>(), 64 * 3)
            };
            words.fill(0xDEAD_BEEF_DEAD_BEEF);
        }

        for (raw_off, slots) in &batches {
            for &slot in slots {
                let title_va = pool_entry.title_va + u64::from(slot) * 64;
                write_raw_slot(
                    &mut raw_bytes[(*raw_off as usize)..],
                    slot as usize,
                    encode_cbv(title_va, 64),
                );
            }
        }

        let mut masks: Vec<Vec<u8>> = batches.iter().map(|(_, s)| vec![0xFFu8; s.len()]).collect();
        for (i, (raw_off, slots)) in batches.iter().enumerate() {
            assert!(
                metal.gpu_translate_descriptors(
                    &heap,
                    &raw_buf,
                    *raw_off,
                    GpuDescSlots::Indices(slots),
                    &[pool_entry],
                    &mut masks[i],
                    false,
                    None,
                ),
                "batch {i} must stage"
            );
        }
        // One CB encodes all three pending jobs — proves indices staging does not overwrite.
        let cb = metal
            .dev
            .newCommandQueue()
            .unwrap()
            .commandBuffer()
            .unwrap();
        metal.encode_desc_translate(&cb).unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());

        let ref_heap = metal.create_heap(HeapKind::Resource, 64).expect("ref");
        for (raw_off, slots) in &batches {
            for &slot in slots {
                let title = unsafe { pool_base.add(slot as usize * 64) };
                metal.write_buffer(&ref_heap, slot as usize, &pool_host, title, 64);
                let want = ref_heap.capture_descriptor(slot as usize).words;
                let got = unsafe {
                    let p = heap.contents_ptr().add(slot as usize).cast::<u64>();
                    [*p, *p.add(1), *p.add(2)]
                };
                assert_eq!(
                    got, want,
                    "raw_off={raw_off:#x} slot={slot}: GPU entry must match write_buffer"
                );
            }
        }
        // Also prove a misaligned-looking but 4B-aligned offset (0x1004) via verify path.
        let mut mask = vec![0xFFu8; 4];
        let cpu: Vec<[u64; 3]> = batches[1]
            .1
            .iter()
            .map(|&s| ref_heap.capture_descriptor(s as usize).words)
            .collect();
        // Clear GPU heap slots then re-verify at 0x1004.
        for &slot in &batches[1].1 {
            unsafe {
                let p = heap.contents_ptr().add(slot as usize).cast::<u64>();
                *p = 0;
                *p.add(1) = 0;
                *p.add(2) = 0;
            }
        }
        assert!(metal.gpu_translate_descriptors(
            &heap,
            &raw_buf,
            0x1004,
            GpuDescSlots::Indices(&batches[1].1),
            &[pool_entry],
            &mut mask,
            true,
            Some(&cpu),
        ));
        assert_eq!(metal.take_gpu_desc_feedback().differs, 0);
        let _ = pool_base;
        println!("desc_translate nonzero offset + 3 pending batches: ok");
    }

    /// 50 same-heap remirror stages → 1 compute encoder, < 0.5 ms GPU, bit-exact vs CPU.
    #[test]
    fn gpu_translates_50_batches_coalesce_to_one_encoder_under_0_5ms() {
        let metal = Metal::new().expect("Metal device");
        println!("device: {}", metal.dev.name());
        let queue = metal.dev.newCommandQueue().expect("queue");

        const N: usize = 16_384;
        const BATCHES: usize = 50;
        let (pool_host, pool_base) = metal.host_buffer(256 * 1024).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_8000_0000,
            len: 256 * 1024,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        let heap = metal
            .create_heap(HeapKind::Resource, N)
            .expect("heap");
        let (raw_buf, raw_ptr) = metal.host_buffer(N * RAW_SLOT).expect("raw");
        // SAFETY: exclusive host buffer before encode.
        let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, N * RAW_SLOT) };

        #[derive(Clone, Copy)]
        enum Expect {
            Null,
            Cbv { offset: u64, size: u32 },
        }
        let mut expect = vec![Expect::Null; N];
        for slot in 0..N {
            match slot % 5 {
                0 | 1 | 2 => {
                    let offset = ((slot * 16) % (250 * 1024)) as u64;
                    let size = 64 + (slot as u32 % 4) * 16;
                    write_raw_slot(raw_bytes, slot, encode_cbv(pool_entry.title_va + offset, size));
                    expect[slot] = Expect::Cbv { offset, size };
                }
                3 => {
                    write_raw_slot(raw_bytes, slot, [0, 0, 0]);
                    expect[slot] = Expect::Null;
                }
                _ => {
                    write_raw_slot(raw_bytes, slot, [0xDEAD_BEEF, 0xCAFE_BABE, 0x1122_3344]);
                    expect[slot] = Expect::Null;
                }
            }
        }

        // 50 remirror batches covering every slot exactly once (uneven last batch).
        let base = N / BATCHES;
        let rem = N % BATCHES;
        let mut slot = 0usize;
        for b in 0..BATCHES {
            let count = base + usize::from(b < rem);
            let indices: Vec<u32> = (slot..slot + count).map(|i| i as u32).collect();
            slot += count;
            let mut mask = Vec::new(); // production On path: no host mask allocation
            assert!(
                metal.gpu_translate_descriptors(
                    &heap,
                    &raw_buf,
                    0,
                    GpuDescSlots::Indices(&indices),
                    &[pool_entry],
                    &mut mask,
                    false,
                    None,
                ),
                "batch {b} must stage"
            );
        }
        assert_eq!(slot, N);
        assert_eq!(
            metal.desc_translate.pending.borrow().len(),
            BATCHES,
            "50 remirror stages must queue 50 Pending jobs before encode"
        );
        // Staging must not have allocated any MTLBuffer yet (CPU Vec only).
        assert_eq!(
            metal.desc_translate.bufs.borrow().total_allocated(),
            0,
            "staging must not grow BufPool MTLBuffers"
        );

        let stage_batches = |metal: &Metal| {
            let mut slot = 0usize;
            for b in 0..BATCHES {
                let count = base + usize::from(b < rem);
                let indices: Vec<u32> = (slot..slot + count).map(|i| i as u32).collect();
                slot += count;
                let mut mask = Vec::new();
                assert!(metal.gpu_translate_descriptors(
                    &heap,
                    &raw_buf,
                    0,
                    GpuDescSlots::Indices(&indices),
                    &[pool_entry],
                    &mut mask,
                    false,
                    None,
                ));
            }
        };

        // Warm-up: drain the first staging so PSO / residency is not billed to the timed runs.
        {
            let cb = queue.commandBuffer().expect("warmup");
            metal.encode_desc_translate(&cb).unwrap();
            assert_eq!(metal.last_desc_translate_dispatches(), 1);
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        }

        let mut best_gpu_ms = f64::MAX;
        let mut last_dispatches = 0u64;
        for _ in 0..5u32 {
            stage_batches(&metal);
            let cb = queue.commandBuffer().expect("cb");
            metal.encode_desc_translate(&cb).unwrap();
            last_dispatches = metal.last_desc_translate_dispatches();
            assert_eq!(
                last_dispatches, 1,
                "50 same-heap batches must coalesce to 1 compute encoder (got {last_dispatches})"
            );
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
            let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            best_gpu_ms = best_gpu_ms.min(gpu_ms);
        }
        println!(
            "desc_translate 50-batch coalesce: dispatches={last_dispatches}, best GPU {best_gpu_ms:.3} ms"
        );
        assert_eq!(last_dispatches, 1);
        assert!(
            best_gpu_ms < 0.5,
            "coalesced 16,384-slot translate took {best_gpu_ms:.3} ms (want < 0.5 ms)"
        );

        // Byte-for-byte vs CPU write_buffer / clear_entry.
        let ref_heap = metal.create_heap(HeapKind::Resource, N).expect("ref");
        for (slot, e) in expect.iter().enumerate() {
            match *e {
                Expect::Null => metal.clear_entry(&ref_heap, slot),
                Expect::Cbv { offset, size } => {
                    let title = unsafe { pool_base.add(offset as usize) };
                    metal.write_buffer(&ref_heap, slot, &pool_host, title, size);
                }
            }
        }
        for slot in 0..N {
            let got = unsafe {
                let p = heap.contents_ptr().add(slot).cast::<u64>();
                [*p, *p.add(1), *p.add(2)]
            };
            let want = ref_heap.capture_descriptor(slot).words;
            assert_eq!(got, want, "slot {slot} words mismatch");
            let got_b = unsafe {
                std::slice::from_raw_parts(heap.contents_ptr().add(slot).cast::<u8>(), ENTRY)
            };
            let want_b = unsafe {
                std::slice::from_raw_parts(ref_heap.contents_ptr().add(slot).cast::<u8>(), ENTRY)
            };
            assert_eq!(got_b, want_b, "slot {slot} byte mismatch");
        }
        let _ = pool_base;
        println!("desc_translate 50-batch coalesce: bit-exact ok");
    }

    /// 1,000 consecutive submits must keep BufPool under 1 MiB and use 4 distinct ring slots
    /// so GPU CB N-1 never shares an indices MTLBuffer with CPU writing CB N.
    #[test]
    fn gpu_translate_1000_submits_stay_under_1mib_and_ring_4() {
        let metal = Metal::new().expect("Metal device");
        let queue = metal.dev.newCommandQueue().expect("queue");
        let (pool_host, pool_base) = metal.host_buffer(4096).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_9000_0000,
            len: 4096,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        const HEAP: usize = 256;
        let heap = metal
            .create_heap(HeapKind::Resource, HEAP)
            .expect("heap");
        let (raw_buf, raw_ptr) = metal.host_buffer(HEAP * RAW_SLOT).expect("raw");
        // SAFETY: exclusive host buffer before encode.
        let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, HEAP * RAW_SLOT) };
        for slot in 0..HEAP {
            let title_va = pool_entry.title_va + (slot as u64) * 16;
            write_raw_slot(raw_bytes, slot, encode_cbv(title_va, 32));
        }
        let _ = (pool_host, pool_base);

        let mut peak = 0usize;
        let mut seen_ptrs = std::collections::HashSet::new();
        let mut in_flight: Vec<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, usize, usize)> =
            Vec::new();

        for n in 0..1000u32 {
            // Several remirror batches per submit (coalesce path), CPU-only staging.
            for b in 0..8u32 {
                let indices: Vec<u32> = (0..32).map(|i| (b * 32 + i) % HEAP as u32).collect();
                let mut mask = Vec::new();
                assert!(metal.gpu_translate_descriptors(
                    &heap,
                    &raw_buf,
                    0,
                    GpuDescSlots::Indices(&indices),
                    &[pool_entry],
                    &mut mask,
                    false,
                    None,
                ));
            }
            let before_encode = metal.desc_translate.bufs.borrow().total_allocated();
            if n > 0 {
                assert_eq!(
                    before_encode, peak,
                    "submit {n}: staging must not grow BufPool (peak={peak}, now={before_encode})"
                );
            }

            let cb = queue.commandBuffer().expect("cb");
            // Snapshot the indices ring slot about to be written (pre-rotate index).
            let write_slot = metal.desc_translate.bufs.borrow().indices_ring_i % 4;
            metal.encode_desc_translate(&cb).unwrap();
            assert!(metal.desc_translate.pending.borrow().is_empty());
            let ptrs = metal.desc_translate.bufs.borrow().indices_ring_ptrs();
            let allocated = metal.desc_translate.bufs.borrow().total_allocated();
            peak = peak.max(allocated);
            assert!(
                allocated < BUF_POOL_CEILING,
                "submit {n}: BufPool {allocated} bytes exceeds 1 MiB ceiling"
            );
            for &p in &ptrs {
                if p != 0 {
                    seen_ptrs.insert(p);
                }
            }
            // Across 4 in-flight CBs, the indices MTLBuffer written for each submission must
            // be a distinct ring slot so CPU writing CB N never races GPU reading CB N-1.
            if in_flight.len() >= 3 {
                let mut live_slots = Vec::new();
                for &(_, slot, ptr) in in_flight.iter().rev().take(3) {
                    live_slots.push((slot, ptr));
                }
                live_slots.push((write_slot, ptrs[write_slot]));
                let unique_ptrs: std::collections::HashSet<_> =
                    live_slots.iter().map(|&(_, p)| p).filter(|&p| p != 0).collect();
                let unique_slots: std::collections::HashSet<_> =
                    live_slots.iter().map(|&(s, _)| s).collect();
                assert_eq!(
                    unique_slots.len(),
                    live_slots.len(),
                    "submit {n}: in-flight writes must use distinct ring indices, got {live_slots:?}"
                );
                assert_eq!(
                    unique_ptrs.len(),
                    live_slots.len(),
                    "submit {n}: in-flight writes must use distinct MTLBuffers, got {live_slots:?}"
                );
            }
            cb.commit();
            in_flight.push((cb, write_slot, ptrs[write_slot]));
            while in_flight.len() > 4 {
                let (old, _, _) = in_flight.remove(0);
                old.waitUntilCompleted();
            }
        }
        for (cb, _, _) in in_flight {
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        }
        let final_alloc = metal.desc_translate.bufs.borrow().total_allocated();
        assert!(
            final_alloc < BUF_POOL_CEILING,
            "final BufPool {final_alloc} exceeds 1 MiB"
        );
        assert!(
            seen_ptrs.len() >= 4,
            "expected 4 distinct indices ring MTLBuffers over 1000 submits, got {}",
            seen_ptrs.len()
        );
        println!(
            "desc_translate 1000-submit ceiling: peak={peak} final={final_alloc} ring_bufs={}",
            seen_ptrs.len()
        );
    }

    /// An out-of-bounds compact slot index must set fallback and leave out_heap untouched.
    #[test]
    fn gpu_translate_rejects_out_of_bounds_slot_without_writing_past_heap() {
        let metal = Metal::new().expect("Metal device");
        let translator = GpuDescTranslator::new(&metal.dev).expect("compile");
        let queue = metal.dev.newCommandQueue().expect("queue");

        const HEAP: usize = 8;
        let (pool_host, pool_base) = metal.host_buffer(4096).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_A000_0000,
            len: 4096,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        let pool_buf = make_shared(&metal.dev, std::mem::size_of::<PoolMapEntry>());
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&pool_entry as *const PoolMapEntry).cast::<u8>(),
                pool_buf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<PoolMapEntry>(),
            );
        }
        let raw = make_shared(&metal.dev, HEAP * RAW_SLOT);
        let out = make_shared(&metal.dev, HEAP * ENTRY);
        // One in-range CBV and one OOB slot index (far past the 8-entry heap).
        let indices: [u32; 2] = [1, 0xFFFF_FF00];
        let idx_buf = make_shared(&metal.dev, indices.len() * 4);
        let mask = make_shared(&metal.dev, indices.len());
        let sentinel = [0x1111_1111_1111_1111u64, 0x2222_2222_2222_2222, 0x3333_3333_3333_3333];
        unsafe {
            std::ptr::copy_nonoverlapping(
                indices.as_ptr().cast::<u8>(),
                idx_buf.contents().as_ptr().cast::<u8>(),
                indices.len() * 4,
            );
            let words =
                std::slice::from_raw_parts_mut(out.contents().as_ptr().cast::<u64>(), HEAP * 3);
            for i in 0..HEAP {
                words[i * 3..i * 3 + 3].copy_from_slice(&sentinel);
            }
            // Poison a page past the heap so an OOB write would be detectable if the guard fails
            // and somehow the buffer were larger — here we only check in-heap sentinels stay put.
        }
        let raw_bytes = buf_bytes_mut(&raw);
        write_raw_slot(
            raw_bytes,
            1,
            encode_cbv(pool_entry.title_va + 16, 32),
        );

        let cb = queue.commandBuffer().expect("cb");
        translator.encode_translate(
            &cb,
            &raw,
            0,
            Some(&idx_buf),
            0,
            0,
            indices.len() as u32,
            &pool_buf,
            1,
            &out,
            &mask,
        );
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());

        let mask_bytes = buf_bytes(&mask);
        assert_eq!(mask_bytes[0], 0, "in-range slot must translate");
        assert_eq!(mask_bytes[1], 1, "OOB slot must fallback without writing");

        let ref_heap = metal.create_heap(HeapKind::Resource, HEAP).expect("ref");
        let title = unsafe { pool_base.add(16) };
        metal.write_buffer(&ref_heap, 1, &pool_host, title, 32);
        let out_words = buf_words(&out);
        let got = [out_words[1 * 3], out_words[1 * 3 + 1], out_words[1 * 3 + 2]];
        assert_eq!(got, ref_heap.capture_descriptor(1).words);
        // Every other heap slot must still hold the sentinel (no wild write).
        for slot in [0usize, 2, 3, 4, 5, 6, 7] {
            let got = [
                out_words[slot * 3],
                out_words[slot * 3 + 1],
                out_words[slot * 3 + 2],
            ];
            assert_eq!(got, sentinel, "slot {slot} must stay untouched");
        }
        let _ = pool_base;
        println!("desc_translate OOB slot guard: ok");
    }

    /// 1,000 stage/drain cycles with a large shared pool map must keep CPU Pending bytes bounded
    /// (no feedback-tid leak, no N× pool_map clones).
    #[test]
    fn gpu_translate_1000_stage_drain_cycles_cpu_bounded() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        const HEAP: usize = 256;
        let heap = metal.create_heap(HeapKind::Resource, HEAP).expect("heap");
        let (raw, _) = metal.host_buffer(HEAP * RAW_SLOT).expect("raw");
        // Simulate a fragmented title pool map (~8k entries × 24 B ≈ 192 KiB).
        let pool_map: Vec<PoolMapEntry> = (0..8192)
            .map(|i| {
                let i = i as u64;
                PoolMapEntry {
                    title_va: 0x0001_0000_0000 + i * 0x1_0000,
                    len: 0x1_0000,
                    metal_gpu_va: 0x7000_0000 + i * 0x1_0000,
                }
            })
            .collect();
        let indices: Vec<u32> = (0..64).collect();
        let queue = metal.dev.newCommandQueue().expect("queue");
        let mut peak = 0usize;
        for n in 0..1000 {
            let mut mask = Vec::new();
            assert!(
                metal.gpu_translate_descriptors(
                    &heap,
                    &raw,
                    0,
                    GpuDescSlots::Indices(&indices),
                    &pool_map,
                    &mut mask,
                    false,
                    None,
                ),
                "stage {n}"
            );
            let bytes = Translator::pending_cpu_bytes(&metal.desc_translate.pending.borrow());
            peak = peak.max(bytes);
            assert!(
                bytes <= PENDING_CPU_CEILING,
                "stage {n}: pending CPU {bytes} exceeds ceiling {PENDING_CPU_CEILING}"
            );
            // Drain every 8 stages so Arc sharing across Pending is exercised.
            if n % 8 == 7 {
                let maps: Vec<_> = metal
                    .desc_translate
                    .pending
                    .borrow()
                    .iter()
                    .map(|j| j.pool_map.as_ptr() as usize)
                    .collect();
                assert!(
                    maps.len() >= 2 && maps.windows(2).all(|w| w[0] == w[1]),
                    "stage {n}: pool_map Arc must be shared across Pending jobs ({maps:?})"
                );
                let cb = queue.commandBuffer().expect("cb");
                metal.encode_desc_translate(&cb).unwrap();
                cb.commit();
                assert!(
                    metal.desc_translate.pending.borrow().is_empty(),
                    "drain {n} must clear pending"
                );
                assert!(
                    metal.desc_translate.pool_map_cache.borrow().is_none(),
                    "drain {n} must drop pool_map cache"
                );
                let fb = metal.take_gpu_desc_feedback();
                assert!(
                    fb.fallback.is_empty(),
                    "On-path must not accumulate fallback tids (got {})",
                    fb.fallback.len()
                );
            }
        }
        // Final drain if the loop ended mid-burst.
        if !metal.desc_translate.pending.borrow().is_empty() {
            let cb = queue.commandBuffer().expect("cb");
            metal.encode_desc_translate(&cb).unwrap();
            cb.commit();
        }
        assert!(
            peak <= PENDING_CPU_CEILING,
            "peak pending CPU {peak} must stay ≤ {PENDING_CPU_CEILING}"
        );
        println!(
            "desc_translate 1000 stage/drain CPU bound: peak_pending={peak} ceiling={PENDING_CPU_CEILING}"
        );
    }

    /// 500 consecutive encode cycles must keep `MTLDevice::currentAllocatedSize` flat (< 2 MiB).
    #[test]
    fn gpu_translate_500_encodes_keep_current_allocated_size_flat() {
        let Some(metal) = crate::msc::test_resource(crate::metal::Metal::new()) else {
            return;
        };
        let queue = metal.dev.newCommandQueue().expect("queue");
        let (pool_host, pool_base) = metal.host_buffer(4096).expect("pool");
        let pool_entry = PoolMapEntry {
            title_va: 0x0000_B000_0000,
            len: 4096,
            metal_gpu_va: pool_host.buf.gpuAddress(),
        };
        const HEAP: usize = 256;
        let heap = metal
            .create_heap(HeapKind::Resource, HEAP)
            .expect("heap");
        let (raw_buf, raw_ptr) = metal.host_buffer(HEAP * RAW_SLOT).expect("raw");
        // SAFETY: exclusive host buffer before encode.
        let raw_bytes = unsafe { std::slice::from_raw_parts_mut(raw_ptr, HEAP * RAW_SLOT) };
        for slot in 0..HEAP {
            let title_va = pool_entry.title_va + (slot as u64) * 16;
            write_raw_slot(raw_bytes, slot, encode_cbv(title_va, 32));
        }
        let _ = (pool_host, pool_base);

        // Warm BufPool rings to steady state.
        for _ in 0..20 {
            let indices: Vec<u32> = (0..64).collect();
            let mut mask = Vec::new();
            assert!(metal.gpu_translate_descriptors(
                &heap,
                &raw_buf,
                0,
                GpuDescSlots::Indices(&indices),
                &[pool_entry],
                &mut mask,
                false,
                None,
            ));
            let cb = queue.commandBuffer().expect("cb");
            metal.encode_desc_translate(&cb).unwrap();
            cb.commit();
            cb.waitUntilCompleted();
        }
        let _ = objc2::rc::autoreleasepool(|_| metal.dev.currentAllocatedSize());
        let baseline = metal.dev.currentAllocatedSize();
        let mut peak_delta = 0usize;

        for n in 0..500u32 {
            for b in 0..4u32 {
                let indices: Vec<u32> = (0..32).map(|i| (b * 32 + i) % HEAP as u32).collect();
                let mut mask = Vec::new();
                assert!(metal.gpu_translate_descriptors(
                    &heap,
                    &raw_buf,
                    0,
                    GpuDescSlots::Indices(&indices),
                    &[pool_entry],
                    &mut mask,
                    false,
                    None,
                ));
            }
            let cb = queue.commandBuffer().expect("cb");
            metal.encode_desc_translate(&cb).unwrap();
            cb.commit();
            if n % 8 == 7 {
                cb.waitUntilCompleted();
                assert_eq!(
                    cb.status(),
                    MTLCommandBufferStatus::Completed,
                    "{:?}",
                    cb.error()
                );
            }
            if n >= 20 {
                let now = metal.dev.currentAllocatedSize();
                let delta = now.saturating_sub(baseline);
                peak_delta = peak_delta.max(delta);
                assert!(
                    delta < 2 * 1024 * 1024,
                    "encode {n}: currentAllocatedSize grew by {delta} (baseline={baseline}, now={now}); expected flat < 2 MiB"
                );
            }
        }
        // Drain in-flight CBs.
        let drain = queue.commandBuffer().expect("drain");
        drain.commit();
        drain.waitUntilCompleted();
        let final_delta = metal
            .dev
            .currentAllocatedSize()
            .saturating_sub(baseline);
        assert!(
            final_delta < 2 * 1024 * 1024,
            "final delta {final_delta} exceeds 2 MiB"
        );
        let pool = metal.desc_translate.bufs.borrow().total_allocated();
        assert!(
            pool < BUF_POOL_CEILING,
            "BufPool {pool} exceeds 1 MiB ceiling"
        );
        println!(
            "desc_translate 500-encode flat: peak_delta={peak_delta} final_delta={final_delta} bufpool={pool} baseline={baseline}"
        );
    }
}
