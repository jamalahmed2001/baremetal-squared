//! Opt-in Metal 4 (`MTL4`) unified compute+blit submission (`BAREMETAL_METAL4=1`, default off).
//!
//! When unset/`0`, the Metal 3 path is untouched. Creation fail-closes to Metal 3 after one warning.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::metal::{Metal, Queue};

/// Matches `bind_root_compute_into` buffer slots in `gfx.rs`.
const HEAP_SLOT: [usize; 2] = [0, 1];
const ARGUMENT_BUFFER: usize = 2;

const ALLOCATOR_RING: usize = 32;
/// Per-allocator-slot TLAB partition. Each slot exclusively owns this many bytes of `tlab`.
const SLOT_TLAB_BYTES: usize = 1024 * 1024;
/// `ALLOCATOR_RING` × `SLOT_TLAB_BYTES` — one partition per allocator slot (no wrap-around).
const TLAB_BYTES: usize = ALLOCATOR_RING * SLOT_TLAB_BYTES;
const TLAB_ALIGN: usize = 256;

/// `MTLStageDispatch | MTLStageBlit` — stages an MTL4 compute encoder can encode.
const STAGE_DISPATCH_BLIT: MTLStages = MTLStages(MTLStages::Dispatch.0 | MTLStages::Blit.0);
pub(crate) const STAGE_DISPATCH: u64 = MTLStages::Dispatch.0 as u64;
pub(crate) const STAGE_BLIT: u64 = MTLStages::Blit.0 as u64;
pub(crate) const STAGE_ALL_UNIFIED: u64 = STAGE_DISPATCH | STAGE_BLIT;

type FeedbackTrampoline = unsafe extern "C" fn(*mut c_void, bool, f64, f64);

static MTL4_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static MTL4_FIRST_LOG: AtomicBool = AtomicBool::new(false);
static MTL4_UNAVAILABLE_LOG: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static FORCE_MTL4: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_mtl4_for_test(on: Option<bool>) {
    FORCE_MTL4.with(|c| c.set(on));
}

#[link(name = "baremetal_mtl4_shim", kind = "static")]
unsafe extern "C" {
    fn bm_mtl4_available(device: *mut c_void) -> bool;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_command_queue(device: *mut c_void) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_command_allocator(device: *mut c_void) -> *mut c_void;
    #[allow(dead_code)]
    fn bm_mtl4_new_command_buffer(device: *mut c_void) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_new_argument_table(
        device: *mut c_void,
        max_buffers: u64,
        max_textures: u64,
    ) -> *mut c_void;
    #[cfg_attr(not(test), allow(dead_code))]
    fn bm_mtl4_release(obj: *mut c_void);
    fn bm_mtl4_allocator_reset(allocator: *mut c_void);
    fn bm_mtl4_queue_add_residency_set(mtl4_queue: *mut c_void, residency_set: *mut c_void);
    #[allow(dead_code)]
    fn bm_mtl4_queue_remove_residency_set(mtl4_queue: *mut c_void, residency_set: *mut c_void);
    fn bm_mtl4_queue_wait_event(mtl4_queue: *mut c_void, event: *mut c_void, value: u64);
    fn bm_mtl4_queue_signal_event(mtl4_queue: *mut c_void, event: *mut c_void, value: u64);
    fn bm_mtl4_cb_begin(command_buffer: *mut c_void, allocator: *mut c_void);
    fn bm_mtl4_cb_end(command_buffer: *mut c_void);
    fn bm_mtl4_cb_use_residency_set(command_buffer: *mut c_void, residency_set: *mut c_void);
    fn bm_mtl4_cb_compute_encoder(command_buffer: *mut c_void) -> *mut c_void;
    fn bm_mtl4_commit(mtl4_queue: *mut c_void, command_buffer: *mut c_void);
    fn bm_mtl4_commit_with_feedback(
        mtl4_queue: *mut c_void,
        command_buffer: *mut c_void,
        shared_event: *mut c_void,
        value: u64,
        on_complete: Option<FeedbackTrampoline>,
        ctx: *mut c_void,
    );
    fn bm_mtl4_commit_with_completion(
        mtl4_queue: *mut c_void,
        command_buffer: *mut c_void,
        shared_event: *mut c_void,
        value: u64,
    );
    fn bm_mtl4_enc_end(encoder: *mut c_void);
    fn bm_mtl4_enc_set_pipeline(encoder: *mut c_void, pso: *mut c_void);
    fn bm_mtl4_enc_set_argument_table(encoder: *mut c_void, table: *mut c_void);
    fn bm_mtl4_enc_dispatch_threadgroups(
        encoder: *mut c_void,
        gx: u64,
        gy: u64,
        gz: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    fn bm_mtl4_enc_dispatch_threadgroups_indirect(
        encoder: *mut c_void,
        indirect_gpu_address: u64,
        tx: u64,
        ty: u64,
        tz: u64,
    );
    fn bm_mtl4_enc_barrier(encoder: *mut c_void, after: u64, before: u64, visibility: u64);
    fn bm_mtl4_enc_queue_barrier(
        encoder: *mut c_void,
        after_queue_stages: u64,
        before_stages: u64,
        visibility: u64,
    );
    fn bm_mtl4_enc_fill_buffer(
        encoder: *mut c_void,
        buffer: *mut c_void,
        offset: u64,
        length: u64,
        value: u8,
    );
    fn bm_mtl4_enc_copy_buffer(
        encoder: *mut c_void,
        src: *mut c_void,
        src_off: u64,
        dst: *mut c_void,
        dst_off: u64,
        size: u64,
    );
    fn bm_mtl4_arg_set_address(table: *mut c_void, gpu_address: u64, index: u64);
    #[allow(dead_code)]
    fn bm_mtl_buffer_gpu_address(buffer: *mut c_void) -> u64;
}

/// `BAREMETAL_METAL4=1` opt-in (default off).
pub(crate) fn mtl4_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE_MTL4.with(|c| c.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_METAL4").as_deref() == Ok("1"))
}

#[allow(dead_code)]
pub(crate) fn submissions() -> u64 {
    MTL4_SUBMISSIONS.load(Ordering::Relaxed)
}

fn as_void<T: ?Sized>(obj: &T) -> *mut c_void {
    obj as *const T as *mut c_void
}

/// Runtime availability via the ObjC shim (`@available` + `respondsToSelector:`).
pub(crate) fn shim_available(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
    // SAFETY: `dev` is a live MTLDevice; the shim only messages it.
    unsafe { bm_mtl4_available(as_void(dev)) }
}

fn log_unavailable_once(why: &str) {
    if MTL4_UNAVAILABLE_LOG
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        tracing::warn!(why, "metal4: unavailable, falling back to Metal 3");
    }
}

/// Device-level Metal 4 state (fail-closed flag).
#[derive(Default)]
pub(crate) struct Mtl4State {
    /// After a failed create, stop retrying for this process/device handle.
    pub(crate) dead: Cell<bool>,
}

/// One pooled allocator slot: reset only after `completion_event` reaches `busy_until`.
/// Each slot owns its own `MTL4CommandBuffer` so recording on slot N+1 never mutates
/// a command buffer instance whose commit on slot N is still in flight.
struct AllocSlot {
    alloc: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    #[allow(dead_code)]
    cb: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    cb_raw: *mut c_void,
    /// 0 = free; else completion value that must land before reuse.
    /// Set only when the CB is actually committed (not while merely recording).
    busy_until: u64,
    /// Bytes allocated inside this slot's `SLOT_TLAB_BYTES` partition (reset on acquire).
    slot_tlab_off: usize,
    /// Per-slot transient residency set for non-pool buffers/textures touched by one submission.
    transient_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// True when `transient_set` has committed allocations that should be cleared on empty reuse.
    transient_populated: bool,
}

/// Per-queue Metal 4 infrastructure.
pub(crate) struct Mtl4Queue {
    /// Retained MTL4CommandQueue (raw alias `queue_raw` for the ObjC shim).
    #[allow(dead_code)]
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    queue_raw: *mut c_void,
    #[allow(dead_code)]
    args: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    args_raw: *mut c_void,
    allocators: Vec<AllocSlot>,
    alloc_cursor: usize,
    /// Active allocator ring index while encoding (`begin_unified` .. end/abort); drives TLAB partition.
    active_slot: Option<usize>,
    /// Slot reserved by `begin_unified` until `commit` / `abort_encode` (survives `end_encode`).
    pending_slot: Option<usize>,
    /// Completion mark for the open recording; applied as `busy_until` only at `commit`.
    pending_completion: Option<u64>,
    /// Encoder from the open begin (for orphan abort when the submitter skips `abort_encode`).
    pending_enc: *mut c_void,
    tlab: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Dedicated residency set containing `tlab`, attached to the MTL4 command queue.
    #[allow(dead_code)]
    tlab_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    pub(crate) completion_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    completion_value: u64,
    /// Last `queue.2` order sequence signaled by this `MTL4CommandQueue` so consecutive Metal 4
    /// submissions can order via `barrierAfterQueueStages` instead of a shared-event stall.
    last_order_seq: u64,
}

// SAFETY: Metal objects are usable across threads when externally synchronized per queue.
unsafe impl Send for Mtl4Queue {}

impl Drop for Mtl4Queue {
    fn drop(&mut self) {
        // Retained handles own the objects; raw copies are non-owning aliases for the shim.
        let _ = self.queue_raw;
        let _ = self.args_raw;
    }
}

impl Mtl4Queue {
    fn new_residency_set(
        dev: &ProtocolObject<dyn MTLDevice>,
        why: &str,
    ) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        match dev.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()) {
            Ok(s) => Some(s),
            Err(e) => {
                log_unavailable_once(&format!("{why}: {e}"));
                None
            }
        }
    }

    pub(crate) fn try_create(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        if !shim_available(dev) {
            log_unavailable_once("macOS 26 / newMTL4CommandQueue missing");
            return None;
        }
        let queue = dev.newMTL4CommandQueue().or_else(|| {
            log_unavailable_once("newMTL4CommandQueue returned nil");
            None
        })?;
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(31);
        desc.setMaxTextureBindCount(0);
        desc.setInitializeBindings(true);
        let args = match dev.newArgumentTableWithDescriptor_error(&desc) {
            Ok(t) => t,
            Err(e) => {
                log_unavailable_once(&format!("newArgumentTable failed: {e}"));
                return None;
            }
        };
        let mut allocators = Vec::with_capacity(ALLOCATOR_RING);
        for _ in 0..ALLOCATOR_RING {
            let Some(a) = dev.newCommandAllocator() else {
                log_unavailable_once("newCommandAllocator returned nil");
                return None;
            };
            let Some(cb) = dev.newCommandBuffer() else {
                log_unavailable_once("newCommandBuffer returned nil");
                return None;
            };
            let cb_raw = Retained::as_ptr(&cb) as *mut c_void;
            let transient_set = Self::new_residency_set(dev, "transient residency set failed")?;
            allocators.push(AllocSlot {
                alloc: a,
                cb,
                cb_raw,
                busy_until: 0,
                slot_tlab_off: 0,
                transient_set,
                transient_populated: false,
            });
        }
        let tlab = dev
            .newBufferWithLength_options(TLAB_BYTES, MTLResourceOptions::StorageModeShared)
            .or_else(|| {
                log_unavailable_once("TLAB buffer allocation failed");
                None
            })?;
        let tlab_set = Self::new_residency_set(dev, "TLAB residency set failed")?;
        tlab_set.addAllocation(ProtocolObject::from_ref(&*tlab));
        tlab_set.commit();
        let completion_event = dev.newSharedEvent().or_else(|| {
            log_unavailable_once("completion shared event failed");
            None
        })?;
        let queue_raw = Retained::as_ptr(&queue) as *mut c_void;
        let args_raw = Retained::as_ptr(&args) as *mut c_void;
        // TLAB is bound by GPU address; Metal 4 requires it in a queue-attached residency set.
        unsafe {
            bm_mtl4_queue_add_residency_set(queue_raw, as_void(&*tlab_set));
        }
        Some(Self {
            queue,
            queue_raw,
            args,
            args_raw,
            allocators,
            alloc_cursor: 0,
            active_slot: None,
            pending_slot: None,
            pending_completion: None,
            pending_enc: std::ptr::null_mut(),
            tlab,
            tlab_set,
            completion_event,
            completion_value: 0,
            last_order_seq: 0,
        })
    }

    #[inline]
    pub(crate) fn last_order_seq(&self) -> u64 {
        self.last_order_seq
    }

    #[inline]
    pub(crate) fn set_last_order_seq(&mut self, seq: u64) {
        self.last_order_seq = seq;
    }

    pub(crate) fn add_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        // SAFETY: both pointers are live Metal objects; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_add_residency_set(self.queue_raw, as_void(set));
        }
    }

    #[allow(dead_code)]
    pub(crate) fn remove_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        // SAFETY: both pointers are live Metal objects; selector verified in MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_remove_residency_set(self.queue_raw, as_void(set));
        }
    }

    fn reclaim_allocators(&mut self) {
        let landed = self.completion_event.signaledValue();
        for slot in &mut self.allocators {
            if slot.busy_until != 0 && landed >= slot.busy_until {
                // SAFETY: allocator is idle (completion value landed).
                unsafe {
                    bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
                }
                slot.busy_until = 0;
            }
        }
    }

    /// Drop an uncommitted recording left by an early-return path that skipped `abort_encode`.
    fn abort_orphan_recording(&mut self) {
        let Some(idx) = self.pending_slot.take() else {
            self.pending_completion = None;
            self.active_slot = None;
            self.pending_enc = std::ptr::null_mut();
            return;
        };
        let _mark = self.pending_completion.take();
        let enc = std::mem::replace(&mut self.pending_enc, std::ptr::null_mut());
        self.active_slot = None;
        let cb_raw = self.allocators[idx].cb_raw;
        if !enc.is_null() {
            // SAFETY: encoder retained from begin_unified; end without commit.
            unsafe {
                bm_mtl4_enc_end(enc);
                bm_mtl4_release(enc);
                bm_mtl4_cb_end(cb_raw);
            }
        } else {
            // end_encode already closed the CB; only the allocator reservation remains.
        }
        let slot = &mut self.allocators[idx];
        debug_assert_eq!(slot.busy_until, 0);
        unsafe {
            bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
        }
        slot.slot_tlab_off = 0;
        if slot.transient_populated {
            slot.transient_set.removeAllAllocations();
            slot.transient_set.commit();
            slot.transient_populated = false;
        }
    }

    /// Returns the ring index of a free allocator (reset only after prior GPU use landed).
    fn acquire_allocator_index(&mut self) -> Option<usize> {
        self.reclaim_allocators();
        for _ in 0..self.allocators.len() {
            let i = self.alloc_cursor % self.allocators.len();
            self.alloc_cursor = i + 1;
            if self.allocators[i].busy_until == 0 {
                return Some(i);
            }
        }
        let target = self
            .allocators
            .iter()
            .filter(|s| s.busy_until != 0)
            .map(|s| s.busy_until)
            .min()?;
        // Bounded wait: commit-feedback CPU-signals completion even on GPU Timeout; a hard
        // spin here previously hung the title thread when a mark never landed.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while self.completion_event.signaledValue() < target {
            if std::time::Instant::now() >= deadline {
                // Fail closed so the caller falls back to Metal 3 instead of wedging forever.
                return None;
            }
            std::thread::yield_now();
        }
        self.reclaim_allocators();
        self.allocators.iter().position(|s| s.busy_until == 0)
    }

    pub(crate) fn tlab_alloc(&mut self, len: usize) -> Option<(u64, *mut u8)> {
        let idx = self.active_slot?;
        let need = len.next_multiple_of(TLAB_ALIGN).max(TLAB_ALIGN);
        if need > SLOT_TLAB_BYTES {
            return None;
        }
        let slot = &mut self.allocators[idx];
        if slot.slot_tlab_off.saturating_add(need) > SLOT_TLAB_BYTES {
            // Slot partition exhausted — caller falls back to Metal 3 (no wrap-around).
            return None;
        }
        let off = idx * SLOT_TLAB_BYTES + slot.slot_tlab_off;
        slot.slot_tlab_off += need;
        let base = self.tlab.gpuAddress() + off as u64;
        let ptr = unsafe { self.tlab.contents().as_ptr().cast::<u8>().add(off) };
        Some((base, ptr))
    }

    /// Reset + populate the active slot's transient residency set and attach it to the CB.
    pub(crate) fn prepare_transient_residency(
        &mut self,
        allocations: &[std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>],
    ) -> bool {
        let Some(idx) = self.active_slot else {
            return allocations.is_empty();
        };
        let set = self.allocators[idx].transient_set.clone();
        set.removeAllAllocations();
        if allocations.is_empty() {
            if self.allocators[idx].transient_populated {
                set.commit();
                self.allocators[idx].transient_populated = false;
            }
            return true;
        }
        let mut ptrs: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>> =
            allocations.to_vec();
        if let Some(ptr) = std::ptr::NonNull::new(ptrs.as_mut_ptr()) {
            // SAFETY: ptrs hold live MTLAllocation pointers retained by the submission.
            unsafe {
                set.addAllocations_count(ptr, ptrs.len());
            }
        } else {
            return false;
        }
        set.commit();
        self.allocators[idx].transient_populated = true;
        self.use_residency_set_on_cb(&set);
        true
    }

    #[cfg(test)]
    fn tlab_slot_base(&self, idx: usize) -> u64 {
        self.tlab.gpuAddress() + (idx * SLOT_TLAB_BYTES) as u64
    }

    #[cfg(test)]
    fn tlab_set_allocated_size(&self) -> u64 {
        self.tlab_set.allocatedSize()
    }

    pub(crate) fn wait_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
        // SAFETY: live queue + event; selector from MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_wait_event(self.queue_raw, as_void(ev), value);
        }
    }

    pub(crate) fn signal_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
        // SAFETY: live queue + event; selector from MTL4CommandQueue.h.
        unsafe {
            bm_mtl4_queue_signal_event(self.queue_raw, as_void(ev), value);
        }
    }

    /// Signal the internal allocator-reclaim event after queue/title signals have been emitted.
    pub(crate) fn signal_completion(&self, mark: u64) {
        self.signal_event(&self.completion_event, mark);
    }

    /// Begin a recording session; returns `(completion_value, encoder_raw, args_raw)`.
    pub(crate) fn begin_unified(&mut self) -> Option<(u64, *mut c_void, *mut c_void)> {
        // Early-return paths in the submitter may skip `abort_encode`; reclaim before reuse.
        if self.pending_slot.is_some() || self.active_slot.is_some() {
            self.abort_orphan_recording();
        }
        let idx = self.acquire_allocator_index()?;
        // Slot is idle (`completion_event >= busy_until`); exclusive TLAB partition is free.
        self.allocators[idx].slot_tlab_off = 0;
        self.active_slot = Some(idx);
        self.pending_slot = Some(idx);
        let alloc_ptr = Retained::as_ptr(&self.allocators[idx].alloc) as *mut c_void;
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: allocator & slot CB are idle (GPU finished or never committed); reset before begin per MTL4.
        unsafe {
            bm_mtl4_allocator_reset(alloc_ptr);
            bm_mtl4_cb_begin(cb_raw, alloc_ptr);
        }
        let enc = unsafe { bm_mtl4_cb_compute_encoder(cb_raw) };
        if enc.is_null() {
            unsafe {
                bm_mtl4_cb_end(cb_raw);
            }
            self.active_slot = None;
            self.pending_slot = None;
            self.pending_completion = None;
            self.pending_enc = std::ptr::null_mut();
            return None;
        }
        self.completion_value = self.completion_value.saturating_add(1);
        let mark = self.completion_value;
        // Defer busy_until until `commit` so an uncommitted/error path cannot exhaust the ring.
        self.pending_completion = Some(mark);
        self.pending_enc = enc;
        Some((mark, enc, self.args_raw))
    }

    pub(crate) fn use_residency_set_on_cb(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        let Some(idx) = self.pending_slot else {
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        // SAFETY: live CB + set; selector from MTL4CommandBuffer.h.
        unsafe {
            bm_mtl4_cb_use_residency_set(cb_raw, as_void(set));
        }
    }

    pub(crate) fn end_encode(&mut self, enc: *mut c_void) {
        if !self.pending_enc.is_null() && self.pending_enc == enc {
            self.pending_enc = std::ptr::null_mut();
        }
        let cb_raw = self
            .pending_slot
            .map(|idx| self.allocators[idx].cb_raw)
            .unwrap_or(std::ptr::null_mut());
        // SAFETY: encoder from begin_unified; selectors from MTL4 headers.
        unsafe {
            bm_mtl4_enc_end(enc);
            bm_mtl4_release(enc);
            if !cb_raw.is_null() {
                bm_mtl4_cb_end(cb_raw);
            }
        }
        self.active_slot = None;
        // pending_slot / pending_completion survive until commit or abort.
    }

    /// Drop an in-flight encode without committing (Metal 3 fallback). Frees the allocator slot.
    pub(crate) fn abort_encode(&mut self, enc: *mut c_void, completion_mark: u64) {
        self.end_encode(enc);
        let slot_idx = self.pending_slot.take();
        let pending = self.pending_completion.take();
        debug_assert_eq!(pending, Some(completion_mark));
        let Some(idx) = slot_idx else {
            return;
        };
        let slot = &mut self.allocators[idx];
        // SAFETY: CB ended without commit; GPU never read this allocator.
        unsafe {
            bm_mtl4_allocator_reset(Retained::as_ptr(&slot.alloc) as *mut c_void);
        }
        slot.busy_until = 0;
        slot.slot_tlab_off = 0;
        if slot.transient_populated {
            slot.transient_set.removeAllAllocations();
            slot.transient_set.commit();
            slot.transient_populated = false;
        }
        let _ = completion_mark;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn commit(&mut self) {
        let mark = self.pending_completion.take();
        let slot_idx = self.pending_slot.take();
        let Some(idx) = slot_idx else {
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        if let Some(m) = mark {
            self.allocators[idx].busy_until = m;
            // SAFETY: CB ended; feedback CPU-signals completion even on GPU Timeout so the
            // allocator ring cannot wedge when queue-level signalEvent is skipped.
            unsafe {
                bm_mtl4_commit_with_completion(
                    self.queue_raw,
                    cb_raw,
                    as_void(&*self.completion_event),
                    m,
                );
            }
        } else {
            // SAFETY: CB ended; selector from MTL4CommandQueue.h.
            unsafe {
                bm_mtl4_commit(self.queue_raw, cb_raw);
            }
        }
    }

    /// Commit an already-ended recording with a Rust completion callback receiving
    /// `(failed, gpu_start, gpu_end)` from `MTL4CommitFeedback`.
    pub(crate) fn commit_with_feedback<F>(&mut self, on_complete: F)
    where
        F: FnOnce(bool, f64, f64) + Send + 'static,
    {
        unsafe extern "C" fn trampoline<F: FnOnce(bool, f64, f64) + Send + 'static>(
            ctx: *mut c_void,
            failed: bool,
            gpu_start: f64,
            gpu_end: f64,
        ) {
            if !ctx.is_null() {
                // SAFETY: ctx came from Box::into_raw below and Metal invokes feedback once.
                let cb = unsafe { Box::from_raw(ctx.cast::<F>()) };
                cb(failed, gpu_start, gpu_end);
            }
        }
        let mark = self.pending_completion.take();
        let slot_idx = self.pending_slot.take();
        let Some(idx) = slot_idx else {
            on_complete(true, 0.0, 0.0);
            return;
        };
        let cb_raw = self.allocators[idx].cb_raw;
        let m = mark.unwrap_or(0);
        if m != 0 {
            self.allocators[idx].busy_until = m;
        }
        let ctx = Box::into_raw(Box::new(on_complete)).cast::<c_void>();
        // SAFETY: CB ended; trampoline frees `ctx` on completion (success or GPU error).
        unsafe {
            bm_mtl4_commit_with_feedback(
                self.queue_raw,
                cb_raw,
                as_void(&*self.completion_event),
                m,
                Some(trampoline::<F>),
                ctx,
            );
        }
    }

    /// End encode, commit (feedback CPU-signals on finish/error), then GPU-signal the mark.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn end_and_commit(&mut self, enc: *mut c_void, completion_mark: u64) {
        debug_assert_eq!(self.pending_completion, Some(completion_mark));
        self.end_encode(enc);
        self.commit();
        self.signal_event(&self.completion_event, completion_mark);
    }

    pub(crate) fn set_pipeline(enc: *mut c_void, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        unsafe {
            bm_mtl4_enc_set_pipeline(enc, as_void(pso));
        }
    }

    pub(crate) fn set_argument_table(enc: *mut c_void, table: *mut c_void) {
        unsafe {
            bm_mtl4_enc_set_argument_table(enc, table);
        }
    }

    pub(crate) fn arg_set_address(table: *mut c_void, gpu_address: u64, index: usize) {
        unsafe {
            bm_mtl4_arg_set_address(table, gpu_address, index as u64);
        }
    }

    pub(crate) fn dispatch_direct(
        enc: *mut c_void,
        groups: [usize; 3],
        threads: [usize; 3],
    ) {
        unsafe {
            bm_mtl4_enc_dispatch_threadgroups(
                enc,
                groups[0] as u64,
                groups[1] as u64,
                groups[2] as u64,
                threads[0] as u64,
                threads[1] as u64,
                threads[2] as u64,
            );
        }
    }

    pub(crate) fn dispatch_indirect(enc: *mut c_void, gpu_address: u64, threads: [usize; 3]) {
        unsafe {
            bm_mtl4_enc_dispatch_threadgroups_indirect(
                enc,
                gpu_address,
                threads[0] as u64,
                threads[1] as u64,
                threads[2] as u64,
            );
        }
    }

    /// Consumer barrier against prior command buffers committed to the same `MTL4CommandQueue`.
    pub(crate) fn barrier_after_queue(
        enc: *mut c_void,
        after_queue_stages: u64,
        before_stages: u64,
    ) {
        unsafe {
            bm_mtl4_enc_queue_barrier(
                enc,
                after_queue_stages,
                before_stages,
                MTL4VisibilityOptions::Device.0 as u64,
            );
        }
    }

    /// Stage-accurate intra-encoder barrier (`barrierAfterEncoderStages` + Device visibility).
    pub(crate) fn barrier_stages(enc: *mut c_void, after_stages: u64, before_stages: u64) {
        unsafe {
            bm_mtl4_enc_barrier(
                enc,
                after_stages,
                before_stages,
                MTL4VisibilityOptions::Device.0 as u64,
            );
        }
    }

    /// Stage-accurate intra-encoder aliasing barrier (`Device | ResourceAlias` visibility).
    pub(crate) fn barrier_stages_aliasing(enc: *mut c_void, after_stages: u64, before_stages: u64) {
        let vis = (MTL4VisibilityOptions::Device.0 | MTL4VisibilityOptions::ResourceAlias.0) as u64;
        unsafe {
            bm_mtl4_enc_barrier(enc, after_stages, before_stages, vis);
        }
    }

    /// Intra-encoder barrier across Dispatch|Blit (`barrierAfterEncoderStages` + Device visibility).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn barrier_full(enc: *mut c_void, textures: bool) {
        let _ = textures; // call-site docs only; Device covers buffer/texture UAV flushes
        Self::barrier_stages(
            enc,
            STAGE_DISPATCH_BLIT.0 as u64,
            STAGE_DISPATCH_BLIT.0 as u64,
        );
    }

    pub(crate) fn fill_buffer(
        enc: *mut c_void,
        buf: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        length: usize,
        value: u8,
    ) {
        unsafe {
            bm_mtl4_enc_fill_buffer(enc, as_void(buf), offset as u64, length as u64, value);
        }
    }

    pub(crate) fn copy_buffer(
        enc: *mut c_void,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        size: usize,
    ) {
        unsafe {
            bm_mtl4_enc_copy_buffer(
                enc,
                as_void(src),
                src_off as u64,
                as_void(dst),
                dst_off as u64,
                size as u64,
            );
        }
    }

    /// Bind root (TLAB) + heaps into slots 0/1/2; always rewrite so dispatches cannot inherit stale binds.
    pub(crate) fn bind_root(
        &mut self,
        table: *mut c_void,
        root: &[u8],
        resource_heap: Option<&ProtocolObject<dyn MTLBuffer>>,
        sampler_heap: Option<&ProtocolObject<dyn MTLBuffer>>,
    ) -> bool {
        if root.is_empty() {
            Self::arg_set_address(table, 0, ARGUMENT_BUFFER);
        } else {
            let Some((gpu, ptr)) = self.tlab_alloc(root.len()) else {
                return false;
            };
            // SAFETY: TLAB slice is exclusively ours until GPU completion of this submit.
            unsafe {
                std::ptr::copy_nonoverlapping(root.as_ptr(), ptr, root.len());
            }
            Self::arg_set_address(table, gpu, ARGUMENT_BUFFER);
        }
        Self::arg_set_address(
            table,
            resource_heap.map(|h| h.gpuAddress()).unwrap_or(0),
            HEAP_SLOT[0],
        );
        Self::arg_set_address(
            table,
            sampler_heap.map(|h| h.gpuAddress()).unwrap_or(0),
            HEAP_SLOT[1],
        );
        true
    }
}

impl Queue {
    /// Lazily create the per-queue Metal 4 path when `BAREMETAL_METAL4=1`.
    pub(crate) fn ensure_mtl4(&self, metal: &Metal) -> Option<std::cell::RefMut<'_, Option<Mtl4Queue>>> {
        if !mtl4_enabled() || metal.mtl4.dead.get() {
            return None;
        }
        let mut slot = self.5.borrow_mut();
        if slot.is_none() {
            match Mtl4Queue::try_create(&metal.dev) {
                Some(q) => {
                    // Pool set may already sit on the Metal 3 queue from an earlier make_resident.
                    if let Some(set) = metal.pool_set.borrow().as_ref() {
                        q.add_residency_set(set);
                    }
                    *slot = Some(q);
                }
                None => {
                    metal.mtl4.dead.set(true);
                    return None;
                }
            }
        }
        Some(slot)
    }
}

impl Metal {
    pub(crate) fn note_mtl4_submission(&self) {
        let n = MTL4_SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1
            && MTL4_FIRST_LOG
                .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::info!("metal4: first unified compute+blit submission committed");
        }
        self.committed.set(self.committed.get() + 1);
    }
}

/// Mirror a residency set onto the queue's MTL4 command queue when present.
pub(crate) fn mirror_add_residency(queue: &Queue, set: &ProtocolObject<dyn MTLResidencySet>) {
    if let Some(mtl4) = queue.5.borrow().as_ref() {
        mtl4.add_residency_set(set);
    }
}

#[allow(dead_code)]
pub(crate) fn mirror_remove_residency(queue: &Queue, set: &ProtocolObject<dyn MTLResidencySet>) {
    if let Some(mtl4) = queue.5.borrow().as_ref() {
        mtl4.remove_residency_set(set);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::rc::Retained;
    use objc2_foundation::{NSRange, NSString};

    fn device() -> Retained<ProtocolObject<dyn MTLDevice>> {
        MTLCreateSystemDefaultDevice().expect("Metal device")
    }

    fn skip_if_unavailable(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
        if !shim_available(dev) {
            eprintln!("skip: Metal 4 unavailable on this device/OS");
            return true;
        }
        false
    }

    #[test]
    fn mtl4_available_creates_queue_allocator_and_arg_table() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        assert!(shim_available(&dev));
        let q = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        assert_eq!(q.completion_event.signaledValue(), 0);
        assert_eq!(q.allocators.len(), ALLOCATOR_RING);
        assert!(q.tlab.length() >= TLAB_BYTES);
        assert!(
            q.tlab_set_allocated_size() >= TLAB_BYTES as u64,
            "TLAB must sit in a dedicated residency set attached to the queue"
        );
        // Round-trip via shim factories too.
        let raw_q = unsafe { bm_mtl4_new_command_queue(as_void(&*dev)) };
        assert!(!raw_q.is_null());
        let raw_a = unsafe { bm_mtl4_new_command_allocator(as_void(&*dev)) };
        assert!(!raw_a.is_null());
        let raw_t = unsafe { bm_mtl4_new_argument_table(as_void(&*dev), 31, 0) };
        assert!(!raw_t.is_null());
        unsafe {
            bm_mtl4_release(raw_t);
            bm_mtl4_release(raw_a);
            bm_mtl4_release(raw_q);
        }
    }

    fn wait_mark(m4: &Mtl4Queue, mark: u64) {
        while m4.completion_event.signaledValue() < mark {
            std::thread::yield_now();
        }
    }

    fn add1_pso(
        dev: &ProtocolObject<dyn MTLDevice>,
    ) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void add1(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = buf[i] + 1;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("add1"))
            .expect("fn");
        dev.newComputePipelineStateWithFunction_error(&f)
            .expect("pso")
    }

    #[test]
    fn mtl4_tlab_residency_and_per_slot_isolation_across_ring() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        assert!(m4.tlab_set_allocated_size() >= TLAB_BYTES as u64);

        // Exceeding one slot's partition must fail closed (no wrap into another slot).
        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let slot = m4.active_slot.expect("active");
        let huge = SLOT_TLAB_BYTES + TLAB_ALIGN;
        assert!(m4.tlab_alloc(huge).is_none(), "oversize alloc must fail");
        // Fill the slot partition, then one more byte must fail.
        let chunk = 4 * 1024;
        let mut allocated = 0usize;
        while allocated + chunk <= SLOT_TLAB_BYTES {
            let (gpu, _) = m4.tlab_alloc(chunk).expect("in-slot alloc");
            let base = m4.tlab_slot_base(slot);
            assert!(
                gpu >= base && gpu < base + SLOT_TLAB_BYTES as u64,
                "alloc must stay inside slot {slot} partition"
            );
            allocated += chunk.next_multiple_of(TLAB_ALIGN).max(TLAB_ALIGN);
        }
        assert!(m4.tlab_alloc(chunk).is_none(), "exhausted slot must not wrap");
        m4.abort_encode(enc, mark);

        // > ALLOCATOR_RING submissions: each slot's TLAB partition is exclusive while busy.
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let mut bufs = Vec::new();
        for _ in 0..(ALLOCATOR_RING + 8) {
            let b = dev
                .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
                .expect("buf");
            unsafe {
                std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0x10, N);
            }
            bufs.push(b);
        }
        let mut marks = Vec::new();
        for (i, buf) in bufs.iter().enumerate() {
            let (mark, enc, args) = m4.begin_unified().expect("begin");
            let slot = m4.active_slot.expect("slot");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&**buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            // Stamp a unique root byte into this slot's TLAB; GPU add1 proves the slice stayed live.
            let root = [(i as u8).wrapping_add(1)];
            assert!(m4.bind_root(args, &root, Some(buf), None));
            let (gpu, _) = m4.tlab_alloc(16).expect("small tlab");
            let base = m4.tlab_slot_base(slot);
            assert!(gpu >= base && gpu < base + SLOT_TLAB_BYTES as u64);
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_and_commit(enc, mark);
            marks.push(mark);
        }
        for mark in marks {
            wait_mark(&m4, mark);
        }
        for buf in &bufs {
            let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
            assert!(out.iter().all(|&b| b == 0x11), "got {:?}", &out[..8]);
        }
    }

    #[test]
    fn mtl4_unified_blit_and_compute_roundtrip_single_encoder() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let src = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("src");
        let dst = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("dst");
        // SAFETY: new shared buffers of N bytes.
        unsafe {
            std::ptr::write_bytes(src.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(dst.contents().as_ptr().cast::<u8>(), 0, N);
        }
        let pso = add1_pso(&dev);

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*src)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*dst)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc, &src, 0, N, 0x10);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, src.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &src, 0, &dst, 0, N);
        m4.end_and_commit(enc, mark);

        wait_mark(&m4, mark);
        // SAFETY: GPU finished; shared buffer contents are stable.
        let out = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), N) };
        assert!(out.iter().all(|&b| b == 0x11), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_intra_blit_barriers_fill_copy_fill_copy_deterministic() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
        }

        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        // Concurrent blit ops without barriers would race on overlapping ranges.
        Mtl4Queue::fill_buffer(enc, &a, 0, N, 0xAA);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &a, 0, &b, 0, N);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::fill_buffer(enc, &a, 0, N / 2, 0x55);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &a, 0, &b, 0, N / 2);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out_a = unsafe { std::slice::from_raw_parts(a.contents().as_ptr().cast::<u8>(), N) };
        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_a[..N / 2].iter().all(|&x| x == 0x55), "a lo {:?}", &out_a[..8]);
        assert!(out_a[N / 2..].iter().all(|&x| x == 0xAA), "a hi {:?}", &out_a[N / 2..N / 2 + 8]);
        assert!(out_b[..N / 2].iter().all(|&x| x == 0x55), "b lo {:?}", &out_b[..8]);
        assert!(out_b[N / 2..].iter().all(|&x| x == 0xAA), "b hi {:?}", &out_b[N / 2..N / 2 + 8]);
    }

    #[test]
    fn mtl4_compute_write_barrier_compute_read_exact() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        let out = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("out");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(out.contents().as_ptr().cast::<u8>(), 0, N);
        }

        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void set7(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = 7;
                    }
                    kernel void dbl(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 64) buf[i] = buf[i] * 2;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let set7 = lib
            .newFunctionWithName(&NSString::from_str("set7"))
            .expect("set7");
        let dbl = lib
            .newFunctionWithName(&NSString::from_str("dbl"))
            .expect("dbl");
        let pso_set = dev
            .newComputePipelineStateWithFunction_error(&set7)
            .expect("pso_set");
        let pso_dbl = dev
            .newComputePipelineStateWithFunction_error(&dbl)
            .expect("pso_dbl");

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*out)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::set_pipeline(enc, &pso_set);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        // Without this barrier the second dispatch can race the first write.
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::set_pipeline(enc, &pso_dbl);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_full(enc, false);
        Mtl4Queue::copy_buffer(enc, &buf, 0, &out, 0, N);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), N) };
        assert!(bytes.iter().all(|&b| b == 14), "got {:?}", &bytes[..8]);
    }

    #[test]
    fn mtl4_interop_shared_event_with_metal3_queue() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m3 = dev.newCommandQueue().expect("m3 queue");
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let handshake = dev.newSharedEvent().expect("handshake");
        const N: usize = 32;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, N);
        }

        // Metal 3: fill 0x20, signal handshake=1.
        {
            let cb = m3.commandBuffer().expect("cb");
            let e = cb.blitCommandEncoder().expect("blit");
            e.fillBuffer_range_value(&buf, NSRange::new(0, N), 0x20);
            e.endEncoding();
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*handshake), 1);
            cb.commit();
        }

        // Metal 4: wait handshake=1, add 1 via compute, signal handshake=2.
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void add1(device uchar* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                        if (i < 32) buf[i] = buf[i] + 1;
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let f = lib
            .newFunctionWithName(&NSString::from_str("add1"))
            .expect("fn");
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .expect("pso");

        m4.wait_event(&handshake, 1);
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [32, 1, 1]);
        m4.end_and_commit(enc, mark);
        m4.signal_event(&handshake, 2);

        // Metal 3: wait handshake=2, copy to verify buffer.
        let out = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("out");
        {
            let cb = m3.commandBuffer().expect("cb2");
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*handshake), 2);
            let e = cb.blitCommandEncoder().expect("blit2");
            unsafe {
                e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&buf, 0, &out, 0, N);
            }
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "{:?}", cb.error());
        }
        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), N) };
        assert!(bytes.iter().all(|&b| b == 0x21), "got {:?}", &bytes[..8]);
    }

    #[test]
    fn mtl4_orphan_begin_without_commit_does_not_exhaust_allocator_ring() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        // Simulate submitter early-return: begin + end_encode, never commit/abort.
        // Previously busy_until was set at begin and never signaled → ring wedge / Timeout cascade.
        for _ in 0..(ALLOCATOR_RING * 2 + 4) {
            let (mark, enc, _args) = m4.begin_unified().expect("begin must not hang on orphans");
            assert!(mark > 0);
            m4.end_encode(enc);
            // Deliberately skip commit + abort — next begin must reclaim the orphan.
            assert!(
                m4.allocators.iter().all(|s| s.busy_until == 0),
                "uncommitted recording must not mark allocators busy"
            );
        }
        // A real commit after orphan storms must still complete.
        let (mark, enc, _args) = m4.begin_unified().expect("begin after orphans");
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);
        assert!(m4.completion_event.signaledValue() >= mark);
    }

    #[test]
    fn mtl4_commit_feedback_advances_completion_without_gpu_signal() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        m4.end_encode(enc);
        // commit() alone (no queue signalEvent) must still land the mark via feedback.
        m4.commit();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while m4.completion_event.signaledValue() < mark {
            assert!(
                std::time::Instant::now() < deadline,
                "commit feedback must CPU-signal completion_event mark={mark}"
            );
            std::thread::yield_now();
        }
        m4.reclaim_allocators();
        assert!(
            m4.allocators.iter().all(|s| s.busy_until == 0),
            "allocator slot must reclaim after feedback"
        );
    }

    #[test]
    fn mtl4_allocator_ring_wrap_waits_before_reset() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        // Keep a buffer alive so residency stays valid across the ring.
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x40, N);
        }

        let gate = dev.newSharedEvent().expect("gate");
        // Hold CB0..31 behind `gate=1` so all 32 ring slots are deterministically busy before wrap.
        m4.wait_event(&gate, 1);

        let mut first_marks = Vec::with_capacity(ALLOCATOR_RING);
        for i in 0..ALLOCATOR_RING {
            let (mark, enc, args) = m4.begin_unified().expect("begin fill");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            if i > 0 {
                Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
            }
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_and_commit(enc, mark);
            first_marks.push(mark);
        }
        assert!(
            m4.allocators.iter().all(|s| s.busy_until != 0),
            "every ring slot must be busy before wrap"
        );
        // Release the gate from another thread while `begin_unified()` waits on the oldest slot.
        let gate_send = crate::encode_parallel::SendObj(gate);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            gate_send.0.setSignaledValue(1);
        });
        // Wrap: acquire must wait until the oldest mark lands, then reset that allocator.
        let oldest = *first_marks.iter().min().unwrap();
        let (wrap_mark, enc, args) = m4.begin_unified().expect("begin wrap must not hang");
        releaser.join().expect("gate releaser");
        assert!(
            m4.completion_event.signaledValue() >= oldest,
            "wrap acquire must observe oldest completion before reuse"
        );
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        m4.end_and_commit(enc, wrap_mark);
        wait_mark(&m4, wrap_mark);
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        assert!(
            out.iter().all(|&b| b == 0x40 + (ALLOCATOR_RING as u8) + 1),
            "got {:?} after {} wraps",
            &out[..8],
            ALLOCATOR_RING + 1
        );
    }

    #[test]
    fn mtl4_bind_root_clears_stale_argument_slots_between_dispatches() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let heap_a = dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("heap_a");
        let heap_b = dev
            .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
            .expect("heap_b");
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        assert!(m4.bind_root(args, &[1, 2, 3, 4], Some(&heap_a), Some(&heap_b)));
        // Second dispatch drops sampler heap + empty root: slots must be rewritten to 0 / new heap.
        assert!(m4.bind_root(args, &[], Some(&heap_b), None));
        // Encode a trivial barrier so the CB is non-empty, then abort (no GPU dependency).
        Mtl4Queue::barrier_full(enc, false);
        m4.abort_encode(enc, mark);
        // Re-bind after abort on a fresh recording to prove TLAB partition reset + clear path.
        let (mark2, enc2, args2) = m4.begin_unified().expect("begin2");
        assert!(m4.bind_root(args2, &[9], None, None));
        m4.abort_encode(enc2, mark2);
    }

    #[test]
    fn mtl4_texture_uav_barrier_device_visibility_between_dispatches() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let td = MTLTextureDescriptor::new();
        td.setTextureType(MTLTextureType::Type2D);
        td.setPixelFormat(MTLPixelFormat::R8Unorm);
        // SAFETY: positive 2D texture dimensions for test texture descriptor.
        unsafe {
            td.setWidth(8);
            td.setHeight(8);
        }
        td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        td.setStorageMode(MTLStorageMode::Shared);
        let tex = dev.newTextureWithDescriptor(&td).expect("tex");
        let out = dev
            .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
            .expect("out");
        unsafe {
            std::ptr::write_bytes(out.contents().as_ptr().cast::<u8>(), 0, 4);
        }
        let lib = dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void paint(texture2d<float, access::write> tex [[texture(0)]],
                                      uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x < 8 && gid.y < 8) tex.write(float4(1.0), gid);
                    }
                    kernel void sample_sum(texture2d<float, access::read> tex [[texture(0)]],
                                           device uchar* out [[buffer(0)]],
                                           uint i [[thread_position_in_grid]]) {
                        if (i == 0) {
                            float s = 0;
                            for (uint y = 0; y < 8; y++)
                                for (uint x = 0; x < 8; x++)
                                    s += tex.read(uint2(x, y)).r;
                            out[0] = (uchar)clamp(s + 0.5, 0.0, 255.0);
                        }
                    }
                    "#,
                ),
                None,
            )
            .expect("msl");
        let pso_paint = dev
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("paint")).expect("paint"),
            )
            .expect("pso_paint");
        let pso_sample = dev
            .newComputePipelineStateWithFunction_error(
                &lib
                    .newFunctionWithName(&NSString::from_str("sample_sum"))
                    .expect("sample"),
            )
            .expect("pso_sample");
        // Shared queue table has maxTextureBindCount=0; build a 1-texture table for this test.
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(1);
        desc.setMaxTextureBindCount(1);
        desc.setInitializeBindings(true);
        let tex_args = match dev.newArgumentTableWithDescriptor_error(&desc) {
            Ok(t) => t,
            Err(_) => return,
        };
        let tex_args_raw = Retained::as_ptr(&tex_args) as *mut c_void;

        let (mark, enc, _args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*tex)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*out)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        unsafe {
            tex_args.setTexture_atIndex(tex.gpuResourceID(), 0);
        }
        Mtl4Queue::set_pipeline(enc, &pso_paint);
        Mtl4Queue::set_argument_table(enc, tex_args_raw);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [8, 8, 1]);
        // textures=true documents UAV write; Device visibility orders paint → sample.
        Mtl4Queue::barrier_full(enc, true);
        unsafe {
            tex_args.setTexture_atIndex(tex.gpuResourceID(), 0);
            tex_args.setAddress_atIndex(out.gpuAddress(), 0);
        }
        Mtl4Queue::set_pipeline(enc, &pso_sample);
        Mtl4Queue::set_argument_table(enc, tex_args_raw);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [1, 1, 1]);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);
        let bytes = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u8>(), 4) };
        assert_eq!(bytes[0], 64, "got {:?}", bytes);
    }

    #[test]
    fn mtl4_unified_compute_blit_compute_stage_barriers_exact() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        let c = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("c");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(c.contents().as_ptr().cast::<u8>(), 0, N);
        }
        let pso = add1_pso(&dev);

        // Single MTL4ComputeCommandEncoder: Fill(a=0x10) + Fill(b=0x20) [disjoint]
        // -> Blit->Dispatch -> Compute(a += 1 => 0x11)
        // -> Dispatch->Blit -> Copy(a -> c)
        // -> Blit->Dispatch -> Compute(c += 1 => 0x12)
        // -> Dispatch->Blit -> Copy(c -> b)
        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*c)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc, &a, 0, N, 0x10);
        Mtl4Queue::fill_buffer(enc, &b, 0, N, 0x20);
        Mtl4Queue::barrier_stages(enc, STAGE_BLIT, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, a.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc, &a, 0, &c, 0, N);
        Mtl4Queue::barrier_stages(enc, STAGE_BLIT, STAGE_DISPATCH);
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, c.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc, &c, 0, &b, 0, N);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out_a = unsafe { std::slice::from_raw_parts(a.contents().as_ptr().cast::<u8>(), N) };
        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        let out_c = unsafe { std::slice::from_raw_parts(c.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_a.iter().all(|&x| x == 0x11), "a {:?}", &out_a[..8]);
        assert!(out_c.iter().all(|&x| x == 0x12), "c {:?}", &out_c[..8]);
        assert!(out_b.iter().all(|&x| x == 0x12), "b {:?}", &out_b[..8]);
    }

    #[test]
    fn mtl4_allocator_and_cb_reuse_across_72_frames_with_feedback() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        const FRAMES: usize = 72; // > 2 full 32-slot allocator rings
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x05, N);
        }
        let completed = std::sync::Arc::new(AtomicU64::new(0));
        let failed = std::sync::Arc::new(AtomicU64::new(0));
        let mut last_mark = 0u64;
        for frame in 0..FRAMES {
            let (mark, enc, args) = m4.begin_unified().expect("begin must not hang over 72 frames");
            let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
            assert!(m4.prepare_transient_residency(&allocs));
            if frame > 0 {
                // Metal 4 CBs on one queue execute concurrently unless ordered via queue barrier or event.
                Mtl4Queue::barrier_after_queue(enc, STAGE_DISPATCH, STAGE_DISPATCH);
            }
            Mtl4Queue::set_pipeline(enc, &pso);
            Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
            Mtl4Queue::set_argument_table(enc, args);
            Mtl4Queue::dispatch_direct(enc, [1, 1, 1], [64, 1, 1]);
            m4.end_encode(enc);
            let c = completed.clone();
            let f = failed.clone();
            m4.commit_with_feedback(move |err, _start, _end| {
                if err {
                    f.fetch_add(1, Ordering::Relaxed);
                }
                c.fetch_add(1, Ordering::SeqCst);
            });
            m4.signal_completion(mark);
            last_mark = mark;
        }
        wait_mark(&m4, last_mark);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while completed.load(Ordering::SeqCst) < FRAMES as u64 {
            assert!(
                std::time::Instant::now() < deadline,
                "feedback callbacks stalled at {}/{FRAMES}",
                completed.load(Ordering::SeqCst)
            );
            std::thread::yield_now();
        }
        assert_eq!(failed.load(Ordering::Relaxed), 0, "zero GPU errors expected");
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        let expect = 0x05u8.wrapping_add(FRAMES as u8);
        assert!(
            out.iter().all(|&b| b == expect),
            "expected {expect:#x} after {FRAMES} frames, got {:?}",
            &out[..8]
        );
        // Empty transient reuse must clear `transient_populated` without error.
        let (mark, enc, _args) = m4.begin_unified().expect("empty reuse");
        assert!(m4.prepare_transient_residency(&[]));
        m4.abort_encode(enc, mark);
    }

    #[test]
    fn mtl4_indirect_dispatch_from_tlab_and_aliasing_barrier_roundtrip() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let buf = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("buf");
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0x30, N);
        }

        let (mark, enc, args) = m4.begin_unified().expect("begin");
        let allocs = [std::ptr::NonNull::from(ProtocolObject::from_ref(&*buf))];
        assert!(m4.prepare_transient_residency(&allocs));
        // Write indirect threadgroup count [1, 1, 1] into this slot's TLAB partition.
        let (ind_gpu, ind_ptr) = m4.tlab_alloc(12).expect("tlab indirect");
        let indirect_words: [u32; 3] = [1, 1, 1];
        unsafe {
            std::ptr::copy_nonoverlapping(indirect_words.as_ptr().cast::<u8>(), ind_ptr, 12);
        }
        Mtl4Queue::set_pipeline(enc, &pso);
        Mtl4Queue::arg_set_address(args, buf.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc, args);
        Mtl4Queue::dispatch_indirect(enc, ind_gpu, [64, 1, 1]);
        // Exercise ResourceAlias visibility barrier between two indirect dispatches.
        Mtl4Queue::barrier_stages_aliasing(enc, STAGE_DISPATCH, STAGE_DISPATCH);
        Mtl4Queue::dispatch_indirect(enc, ind_gpu, [64, 1, 1]);
        m4.end_and_commit(enc, mark);
        wait_mark(&m4, mark);

        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), N) };
        assert!(out.iter().all(|&b| b == 0x32), "got {:?}", &out[..8]);
    }

    #[test]
    fn mtl4_consecutive_cbs_queue_barrier_orders_blit_and_compute_without_shared_event() {
        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let mut m4 = Mtl4Queue::try_create(&dev).expect("Mtl4Queue");
        let pso = add1_pso(&dev);
        const N: usize = 64;
        let a = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("a");
        let b = dev
            .newBufferWithLength_options(N, MTLResourceOptions::StorageModeShared)
            .expect("b");
        unsafe {
            std::ptr::write_bytes(a.contents().as_ptr().cast::<u8>(), 0, N);
            std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, N);
        }

        // CB1: Blit fill `a = 0x20`.
        let (mark1, enc1, _args1) = m4.begin_unified().expect("begin1");
        let allocs = [
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*a)),
            std::ptr::NonNull::from(ProtocolObject::from_ref(&*b)),
        ];
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::fill_buffer(enc1, &a, 0, N, 0x20);
        m4.end_and_commit(enc1, mark1);
        m4.set_last_order_seq(1);
        assert_eq!(m4.last_order_seq(), 1);

        // CB2: No shared-event wait; `barrier_after_queue(STAGE_ALL_UNIFIED, STAGE_ALL_UNIFIED)`
        // orders CB2 compute (`a += 1`) and blit copy (`a -> b`) strictly after CB1.
        let (mark2, enc2, args2) = m4.begin_unified().expect("begin2");
        assert!(m4.prepare_transient_residency(&allocs));
        Mtl4Queue::barrier_after_queue(enc2, STAGE_ALL_UNIFIED, STAGE_ALL_UNIFIED);
        Mtl4Queue::set_pipeline(enc2, &pso);
        Mtl4Queue::arg_set_address(args2, a.gpuAddress(), 0);
        Mtl4Queue::set_argument_table(enc2, args2);
        Mtl4Queue::dispatch_direct(enc2, [1, 1, 1], [64, 1, 1]);
        Mtl4Queue::barrier_stages(enc2, STAGE_DISPATCH, STAGE_BLIT);
        Mtl4Queue::copy_buffer(enc2, &a, 0, &b, 0, N);
        m4.end_and_commit(enc2, mark2);
        m4.set_last_order_seq(2);
        wait_mark(&m4, mark2);

        let out_b = unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<u8>(), N) };
        assert!(out_b.iter().all(|&x| x == 0x21), "got {:?}", &out_b[..8]);
    }

    #[test]
    fn mtl4_qfo_bridge_with_pending_event_before_blit_encoder_roundtrip() {
        use crate::backend::ComputeBackend as _;
        use crate::resources::{BlitOp, GraphicsBackend as _, Pass, PassSubmission};

        let dev = device();
        if skip_if_unavailable(&dev) {
            return;
        }
        let m = Metal::new()
            .expect("Metal")
            .with_heap_sets()
            .with_queue_fence_order(true);
        let q = m.create_queue().expect("queue");
        let (src, src_base) = m.host_buffer(64).expect("src");
        let (dst, dst_base) = m.host_buffer(64).expect("dst");
        unsafe {
            std::ptr::write_bytes(src_base, 0x5A, 64);
            std::ptr::write_bytes(dst_base, 0, 64);
        }
        // Step 1: Seed QFO fence_started=true AND pending_event_seq() > 0 on Metal 3.
        let prev_force = FORCE_MTL4.with(|c| c.replace(Some(false)));
        let fill_pass = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&src, src_base),
            len: 64,
            value: 0x7B,
        }])];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &fill_pass,
                signals: &[],
            },
        )
        .expect("metal3 qfo fill");
        assert!(q.fence_started(), "prior Metal 3 submit must have started QFO fence");

        // Step 2: Switch to Metal 4 — exercises QFO -> Metal 4 bridge + unified blit copy.
        set_mtl4_for_test(Some(true));
        let copy_pass = [Pass::Blit(vec![BlitOp::Copy {
            src: (&src, src_base),
            dst: (&dst, dst_base),
            len: 64,
        }])];
        let res = m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &copy_pass,
                signals: &[],
            },
        );
        set_mtl4_for_test(prev_force);
        res.expect("metal4 submit after QFO must succeed without API violation");
        q.wait_idle();

        let out = unsafe { std::slice::from_raw_parts(dst_base, 64) };
        assert!(out.iter().all(|&b| b == 0x7B), "got {:?}", &out[..8]);
    }
}
