//! CPU-only host regressions: mirror stamps must follow precisely the resources and mappings
//! they resolved, without repeating backend writes for an unchanged entry.
use super::super::memory::{PoolInfo, PoolObserver};
use super::*;
use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
use baremetal_backend::guest_descriptor::GuestEntry;

impl<B: DescriptorBackend> NativeHost<B> {
    pub(in crate::native) fn evict_test_mirrors(&self) {
        self.mirror_cache.take();
        self.mirror_cache_index.take();
    }
}

#[derive(Default)]
pub(in crate::native) struct Recording {
    /// The value of every fence signal submitted (and not refused), in order (#486).
    pub(in crate::native) signalled: RefCell<Vec<u64>>,
    textures: std::cell::Cell<usize>,
    guest_calls: RefCell<Vec<(Vec<GuestEntry>, u32, bool)>>,
    /// Runs when the host wraps a pool: what a title thread does meanwhile.
    on_wrap: RefCell<Option<Box<dyn Fn()>>>,
    accept_guest: Cell<bool>,
    /// Translate guest jobs as the Metal kernel does (`guest_kernel`).
    kernel: Cell<bool>,
    /// With `kernel`: queue the jobs, run by `run_guest_jobs` (the GPU runs them later).
    kernel_late: Cell<bool>,
    late_jobs: RefCell<Vec<(Vec<GuestEntry>, Vec<u32>, u32)>>,
    guest_feedback: RefCell<Option<Vec<(u32, GuestSlot)>>>,
    host_buffers: Cell<usize>,
    writes: std::cell::Cell<u64>,
    replays: std::cell::Cell<u64>,
    views: RefCell<Vec<(usize, ViewDesc)>>,
    details: RefCell<HashMap<(usize, usize), EntryDetail>>,
    capture_details: Cell<bool>,
    wraps: RefCell<Vec<(usize, usize)>>,
    spans: RefCell<Vec<Vec<(usize, usize, usize)>>>,
    /// Work tracking, when set: the mark of the work submitted so far, and the mark below which
    /// all work has finished.
    work: Cell<Option<(u64, u64)>>,
    reclaims: Cell<u64>,
    flush_calls: Cell<u64>,
    flushed_heaps: RefCell<Option<Vec<(usize, usize)>>>,
    /// Per-heap tracked buffer ownership mirroring Metal's `dense` / `retired` / `kept_until_done`.
    heap_bufs: RefCell<HashMap<(usize, usize), Rc<ReleaseToken>>>,
    retired_bufs: RefCell<HashMap<usize, Vec<Rc<ReleaseToken>>>>,
    kept_until_done: RefCell<std::collections::VecDeque<(Option<u64>, Vec<Rc<ReleaseToken>>)>>,
    flushes: Cell<u64>,
    /// Texture uploads: host texture, level, slice, and whether every byte was zero.
    uploads: RefCell<Vec<(usize, usize, usize, bool)>>,
    /// When set, `create_queue` / `create_fence` / `submit_passes` fail (#532).
    pub(in crate::native) refuse_queues: Cell<bool>,
    pub(in crate::native) refuse_fences: Cell<bool>,
    pub(in crate::native) refuse_submits: Cell<bool>,
    /// When set, a submission commits without its blit passes (#20).
    pub(in crate::native) refuse_blits: Cell<bool>,
    /// When set, a submission's fence signals complete as it is submitted, and the submissions
    /// that carried passes are counted in `passes_submitted`.
    pub(in crate::native) complete_on_submit: Cell<bool>,
    pub(in crate::native) passes_submitted: Cell<usize>,
    /// Captured `HeapAccess` summaries from submitted compute dispatches and render draws.
    captured_heap_access: RefCell<Vec<CapturedHeapAccess>>,
    /// Captured full pass sequences when `capture_passes` is enabled (for arena parity tests).
    capture_passes: Cell<bool>,
    captured_passes: RefCell<Vec<CapturedPass>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum CapturedPass {
    Compute(Vec<CapturedDispatch>),
    Render {
        color: Vec<(usize, Option<[u64; 4]>)>,
        depth: Option<usize>,
        barrier_before: bool,
        draws: Vec<CapturedDraw>,
    },
    Blit(Vec<CapturedBlit>),
    ClearColorRects {
        target: usize,
        color: [u64; 4],
        rects: Vec<[i32; 4]>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedDispatch {
    root: Vec<u8>,
    resources_len: usize,
    groups: [usize; 3],
    threads_per_group: [usize; 3],
    indirect_ptr: Option<usize>,
    count: Option<(usize, u32)>,
    barrier_before: BarrierBefore,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedDraw {
    root: Vec<u8>,
    fragment_root: Option<Vec<u8>>,
    resources_len: usize,
    vertex_buffers: Vec<(usize, usize)>,
    index_ptr: Option<usize>,
    indirect_ptr: Option<usize>,
    count: Option<(usize, u32)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum CapturedBlit {
    Copy { src: usize, dst: usize, len: usize },
    Fill { dst: usize, len: usize, value: u8 },
    Other,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedHeapAccess {
    all_stages: u8,
    all_writes: bool,
    ranges: Vec<HeapRange>,
    ranges_complete: bool,
    guest_descriptors: bool,
    buffer_only: bool,
    unbounded_buffers: bool,
    va_aliases: bool,
}
struct ReleaseToken(Arc<AtomicBool>);
impl Drop for ReleaseToken {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
pub(in crate::native) struct RecordedBuffer {
    _memory: Option<Box<[u32]>>,
    release: Option<Rc<ReleaseToken>>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::native) enum EntryDetail {
    Buffer(Option<(Format, bool)>),
    Image(Option<ViewDesc>, u32),
    Sampler(SamplerDesc, u32),
    Clear,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::native) struct RecordedEntry(usize, u32, Option<Rc<EntryDetail>>);
impl PartialEq<(usize, u32)> for RecordedEntry {
    fn eq(&self, other: &(usize, u32)) -> bool { (self.0, self.1) == *other }
}
type Heap = RefCell<HashMap<usize, (usize, u32)>>;
impl Recording {
    /// The texture uploads recorded since the last call.
    pub(in crate::native) fn take_texture_uploads(&self) -> Vec<(usize, usize, usize, bool)> {
        self.uploads.take()
    }
    fn detail(&self, heap: &Heap, index: usize, detail: EntryDetail) {
        if self.capture_details.get() { self.details.borrow_mut().insert((heap as *const _ as usize, index), detail); }
    }
    fn replace_slot_buf(&self, heap: &Heap, index: usize, next: Option<Rc<ReleaseToken>>) {
        let hid = heap as *const Heap as usize;
        let old = match next {
            Some(tok) => self.heap_bufs.borrow_mut().insert((hid, index), tok),
            None => self.heap_bufs.borrow_mut().remove(&(hid, index)),
        };
        if let Some(old) = old {
            self.retired_bufs.borrow_mut().entry(hid).or_default().push(old);
        }
    }
}

impl Recording {
    /// Runs the queued guest jobs against the pair entries `heap` holds now, as the GPU does.
    fn run_guest_jobs(&self, heap: &Heap) {
        for (entries, table, first) in self.late_jobs.take() {
            let rejected = guest_kernel(heap, &entries, &table, first);
            self.guest_feedback.borrow_mut().get_or_insert_default().extend(rejected);
        }
    }
}

impl DescriptorBackend for Recording {
    type Descriptor = RecordedEntry;
    type HeapWriter<'a> = super::mirror_cache::DirectHeapWriter<'a, Self>;
    fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
        super::mirror_cache::DirectHeapWriter::new(self, heap)
    }
    fn take_guest_feedback(&self, _: &Heap) -> GuestFeedback {
        GuestFeedback {
            rejected: self.guest_feedback.borrow_mut().take().unwrap_or_default(),
            ..GuestFeedback::default()
        }
    }

    fn translate_guest(&self, heap: &Heap, job: &GuestJob<'_, RecordedBuffer>) -> Vec<u32> {
        self.guest_calls.borrow_mut().push((job.entries.to_vec(), job.pairs_first, job.verify));
        if self.kernel.get() && let Some(table) = job.table.and_then(|t| t._memory.as_deref()) {
            if self.kernel_late.get() {
                self.late_jobs.borrow_mut().push((job.entries.to_vec(), table.to_vec(), job.pairs_first));
                return Vec::new();
            }
            let rejected = guest_kernel(heap, job.entries, table, job.pairs_first);
            self.guest_feedback.borrow_mut().get_or_insert_default().extend(rejected);
            return Vec::new();
        }
        if self.accept_guest.get() {
            Vec::new()
        } else {
            job.entries.iter().map(|entry| entry.index).collect()
        }
    }

    fn contains_typed_view(
        &self, heap: &Heap, index: usize, _buf: &RecordedBuffer,
        ptr: *const u8, size: u32, ty: (Format, bool),
    ) -> bool {
        heap.borrow().get(&index) == Some(&(ptr as usize, size))
            && self.details.borrow().get(&(std::ptr::from_ref(heap) as usize, index))
                == Some(&EntryDetail::Buffer(Some(ty)))
    }
    fn argument_words(&self, heap: &Heap, index: usize) -> Option<[u64; 3]> {
        let (address, size) = heap.borrow().get(&index).copied().unwrap_or_default();
        if let Some(EntryDetail::Buffer(Some(_))) =
            self.details.borrow().get(&(heap as *const Heap as usize, index))
        {
            return Some([address as u64, 1, u64::from(size) | (1 << 32)]);
        }
        Some([address as u64, 0, u64::from(size)])
    }

    fn contains_descriptor(&self, heap: &Heap, index: usize, live: &Self::Descriptor) -> bool {
        self.capture_details.get() && heap.borrow().contains_key(&index)
            && self.capture_descriptor(heap, index) == *live
    }

    fn capture_descriptor(&self, heap: &Heap, index: usize) -> Self::Descriptor {
        let (a, b) = heap.borrow()[&index];
        let detail = self.capture_details.get().then(|| Rc::new(self.details.borrow()[&(heap as *const _ as usize, index)]));
        RecordedEntry(a, b, detail)
    }
    fn write_descriptor(&self, heap: &Heap, index: usize, entry: &Self::Descriptor) {
        self.writes.set(self.writes.get() + 1);
        self.replays.set(self.replays.get() + 1);
        heap.borrow_mut().insert(index, (entry.0, entry.1));
        self.replace_slot_buf(heap, index, None);
        if let Some(detail) = &entry.2 { self.detail(heap, index, **detail); }
    }
}

impl ComputeBackend for Recording {
    type Queue = ();
    type Fence = std::cell::Cell<u64>;
    type Buffer = RecordedBuffer;
    type Pipeline = ();
    type Heap = Heap;
    fn create_queue(&self) -> Result<(), String> {
        if self.refuse_queues.get() {
            return Err("no queue for the test".to_string());
        }
        Ok(())
    }
    fn create_fence(&self, v: u64) -> Result<Self::Fence, String> {
        if self.refuse_fences.get() {
            return Err("no fence for the test".to_string());
        }
        Ok(v.into())
    }
    fn wrap_title_memory(&self, p: *mut u8, n: usize) -> Result<RecordedBuffer, String> {
        if let Some(remap) = &*self.on_wrap.borrow() {
            remap();
        }
        self.wraps.borrow_mut().push((p as usize, n));
        Ok(RecordedBuffer { _memory: None, release: None })
    }
    fn wrap_title_memory_tracked(
        &self,
        p: *mut u8,
        n: usize,
        released: Arc<AtomicBool>,
    ) -> Result<RecordedBuffer, String> {
        self.wraps.borrow_mut().push((p as usize, n));
        Ok(RecordedBuffer { _memory: None, release: Some(Rc::new(ReleaseToken(released))) })
    }
    fn reclaim_completed(&self) {
        self.reclaims.set(self.reclaims.get() + 1);
        let mut kept = self.kept_until_done.borrow_mut();
        while kept.front().is_some_and(|(mark, _)| mark.is_none_or(|m| self.work_done(m))) {
            kept.pop_front();
        }
    }
    fn wrap_title_span(&self, n: usize, pieces: &[(usize, *mut u8, usize)]) -> Result<(RecordedBuffer, *mut u8), String> {
        self.spans.borrow_mut().push(pieces.iter().map(|&(at, p, len)| (at, p as usize, len)).collect());
        self.host_buffer(n)
    }
    fn work_mark(&self) -> Option<u64> {
        self.work.get().map(|(mark, _)| mark)
    }
    fn work_done(&self, mark: u64) -> bool {
        self.work.get().is_none_or(|(_, done)| mark <= done)
    }
    fn host_buffer(&self, len: usize) -> Result<(RecordedBuffer, *mut u8), String> {
        self.host_buffers.set(self.host_buffers.get() + 1);
        let mut memory = vec![0u32; len.div_ceil(4)].into_boxed_slice();
        let ptr = memory.as_mut_ptr().cast();
        Ok((
            RecordedBuffer {
                _memory: Some(memory),
                release: None,
            },
            ptr,
        ))
    }
    fn gpu_address(&self, _: &RecordedBuffer, p: *const u8) -> u64 {
        p as u64
    }
    fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> {
        unreachable!()
    }
    fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> {
        unreachable!()
    }
    fn submit(&self, _: &(), _: &Submission<'_, Self>) -> Result<(), String> {
        unreachable!()
    }
    fn signal(&self, f: &Self::Fence, v: u64) {
        f.set(v);
    }
    fn completed(&self, f: &Self::Fence) -> u64 {
        f.get()
    }
    fn wait(&self, f: &Self::Fence, v: u64, _: u64) -> bool {
        f.get() >= v
    }
}

impl ResourceBackend for Recording {
    type Texture = usize;
    type Sampler = SamplerDesc;
    fn create_heap(&self, _: HeapKind, _: usize) -> Result<Heap, String> {
        Ok(Heap::default())
    }
    fn heap_address(&self, h: &Heap, i: usize) -> u64 {
        h as *const Heap as u64 + i as u64 * 32
    }
    fn write_buffer(&self, h: &Heap, i: usize, b: &RecordedBuffer, p: *const u8, n: u32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (p as usize, n));
        self.replace_slot_buf(h, i, b.release.clone());
        self.detail(h, i, EntryDetail::Buffer(None));
    }
    fn buffer_words(&self, _: &RecordedBuffer, p: *const u8, n: u32) -> Option<[u64; 3]> {
        Some([p as u64, 0, u64::from(n)])
    }
    fn write_buffer_words(&self, h: &Heap, i: usize, b: &RecordedBuffer, w: [u64; 3], n: u32) {
        self.write_buffer(h, i, b, w[0] as *const u8, n);
    }
    fn write_typed_buffer(&self, h: &Heap, i: usize, b: &RecordedBuffer, p: *const u8, n: u32, f: Format, writable: bool) -> bool {
        self.write_buffer(h, i, b, p, n);
        self.detail(h, i, EntryDetail::Buffer(Some((f, writable))));
        true
    }
    fn write_texture(&self, h: &Heap, i: usize, t: &usize, lod: f32) {
        self.writes.set(self.writes.get() + 1);
        let (source, view) = if *t & (1usize << 63) != 0 {
            let (source, view) = self.views.borrow()[(*t & !(1usize << 63)) - 1];
            (source, Some(view))
        } else { (*t, None) };
        h.borrow_mut().insert(i, (source, u32::MAX));
        self.replace_slot_buf(h, i, None);
        self.detail(h, i, EntryDetail::Image(view, lod.to_bits()));
    }
    fn write_sampler(&self, h: &Heap, i: usize, s: &SamplerDesc, bias: f32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (0, u32::MAX - 1));
        self.replace_slot_buf(h, i, None);
        self.detail(h, i, EntryDetail::Sampler(*s, bias.to_bits()));
    }
    fn clear_entry(&self, h: &Heap, i: usize) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (0, 0));
        self.replace_slot_buf(h, i, None);
        self.detail(h, i, EntryDetail::Clear);
    }
    fn flush_heap(&self, h: &Heap) {
        self.flush_calls.set(self.flush_calls.get() + 1);
        let hid = h as *const Heap as usize;
        if let Some(flushed) = self.flushed_heaps.borrow_mut().as_mut() {
            let images = h.borrow().values().filter(|&&(_, kind)| kind == u32::MAX).count();
            flushed.push((hid, images));
        }
        if let Some(gone) = self.retired_bufs.borrow_mut().remove(&hid)
            && !gone.is_empty()
        {
            self.flushes.set(self.flushes.get() + 1);
            self.kept_until_done.borrow_mut().push_back((self.work_mark(), gone));
        }
    }
    fn create_texture(&self, _: &TextureDesc) -> Result<usize, String> {
        self.textures.set(self.textures.get() + 1);
        Ok(self.textures.get())
    }
    fn create_texture_view(&self, t: &usize, view: &ViewDesc) -> Result<usize, String> {
        let mut views = self.views.borrow_mut();
        let key = (*t, *view);
        let index = views.iter().position(|v| *v == key).unwrap_or_else(|| { views.push(key); views.len() - 1 });
        Ok((1usize << 63) | (index + 1))
    }
    fn create_texture_over_memory(
        &self,
        _: &RecordedBuffer,
        _: *const u8,
        _: &TextureDesc,
        _: usize,
    ) -> Result<usize, String> {
        unreachable!()
    }
    fn linear_alignment(&self, _: Format) -> usize {
        unreachable!()
    }
    fn upload_texture(&self, t: &usize, mip: usize, slice: usize, texels: &[u8], _: usize, _: usize) {
        self.uploads.borrow_mut().push((*t, mip, slice, texels.iter().all(|&b| b == 0)));
    }
    fn read_texture(&self, _: &usize, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {
        unreachable!()
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<SamplerDesc, String> {
        Ok(*desc)
    }
}

impl GraphicsBackend for Recording {
    type RenderPipeline = ();
    fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
        unreachable!()
    }
    fn submit_passes(&self, _: &(), work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
        if self.refuse_submits.get() {
            return Err(SubmitFailure::uncommitted("refused for the test"));
        }
        if self.refuse_blits.get() {
            let refused = (0..work.passes.len())
                .filter(|&n| matches!(work.passes[n], Pass::Blit(_)))
                .collect();
            return Err(SubmitFailure {
                committed: true,
                refused,
                error: "refused for the test".into(),
            });
        }
        for &(f, v) in work.signals {
            self.signalled.borrow_mut().push(v);
            if self.complete_on_submit.get() {
                f.set(f.get().max(v));
            }
        }
        if self.complete_on_submit.get() && !work.passes.is_empty() {
            self.passes_submitted.set(self.passes_submitted.get() + 1);
        }
        let mut captured = self.captured_heap_access.borrow_mut();
        for pass in work.passes {
            match pass {
                Pass::Compute(dispatches) => {
                    for d in *dispatches {
                        let ha = d.heap_access;
                        captured.push(CapturedHeapAccess {
                            all_stages: ha.all_stages,
                            all_writes: ha.all_writes,
                            ranges: ha.ranges.to_vec(),
                            ranges_complete: ha.ranges_complete,
                            guest_descriptors: ha.guest_descriptors,
                            buffer_only: ha.buffer_only,
                            unbounded_buffers: ha.unbounded_buffers,
                            va_aliases: ha.va_aliases,
                        });
                    }
                }
                Pass::Render(render) => {
                    for d in &render.draws {
                        let ha = d.heap_access;
                        captured.push(CapturedHeapAccess {
                            all_stages: ha.all_stages,
                            all_writes: ha.all_writes,
                            ranges: ha.ranges.to_vec(),
                            ranges_complete: ha.ranges_complete,
                            guest_descriptors: ha.guest_descriptors,
                            buffer_only: ha.buffer_only,
                            unbounded_buffers: ha.unbounded_buffers,
                            va_aliases: ha.va_aliases,
                        });
                    }
                }
                _ => {}
            }
        }
        if self.capture_passes.get() {
            let mut out = self.captured_passes.borrow_mut();
            for pass in work.passes {
                match pass {
                    Pass::Compute(dispatches) => {
                        out.push(CapturedPass::Compute(
                            dispatches
                                .iter()
                                .map(|d| CapturedDispatch {
                                    root: d.root.0.clone(),
                                    resources_len: d.resources.len(),
                                    groups: d.groups,
                                    threads_per_group: d.threads_per_group,
                                    indirect_ptr: d.indirect.map(|(_, p)| p as usize),
                                    count: d.count.map(|(_, p, idx)| (p as usize, idx)),
                                    barrier_before: d.barrier_before,
                                })
                                .collect(),
                        ));
                    }
                    Pass::Render(render) => {
                        out.push(CapturedPass::Render {
                            color: render
                                .color
                                .iter()
                                .map(|c| (*c.texture, c.clear.map(|a| a.map(f64::to_bits))))
                                .collect(),
                            depth: render.depth.as_ref().map(|d| *d.texture),
                            barrier_before: render.barrier_before,
                            draws: render
                                .draws
                                .iter()
                                .map(|d| CapturedDraw {
                                    root: d.root.0.clone(),
                                    fragment_root: d.fragment_root.as_ref().map(|r| r.0.clone()),
                                    resources_len: d.resources.len(),
                                    vertex_buffers: d
                                        .vertex_buffers
                                        .iter()
                                        .map(|&(slot, _, p)| (slot, p as usize))
                                        .collect(),
                                    index_ptr: d.index_buffer.map(|(_, p)| p as usize),
                                    indirect_ptr: d.indirect.map(|(_, p)| p as usize),
                                    count: d.count.map(|(_, p, idx)| (p as usize, idx)),
                                })
                                .collect(),
                        });
                    }
                    Pass::Blit(ops) => {
                        out.push(CapturedPass::Blit(
                            ops.iter()
                                .map(|op| match op {
                                    BlitOp::Copy { src, dst, len } => CapturedBlit::Copy {
                                        src: src.1 as usize,
                                        dst: dst.1 as usize,
                                        len: *len,
                                    },
                                    BlitOp::Fill { dst, len, value } => CapturedBlit::Fill {
                                        dst: dst.1 as usize,
                                        len: *len,
                                        value: *value,
                                    },
                                    _ => CapturedBlit::Other,
                                })
                                .collect(),
                        ));
                    }
                    Pass::ClearColorRects { target, color, rects } => {
                        out.push(CapturedPass::ClearColorRects {
                            target: **target,
                            color: color.map(f64::to_bits),
                            rects: rects.iter().map(|r| [r.left, r.top, r.right, r.bottom]).collect(),
                        });
                    }
                    #[cfg(target_os = "macos")]
                    Pass::Ambient(_) | Pass::Upscale(_) => {}
                }
            }
        }
        Ok(())
    }
}

impl PresentBackend for Recording {
    type Surface = ();
    fn create_surface(&self, _: *mut std::ffi::c_void) -> Result<(), String> { Ok(()) }
    fn present(&self, _: &(), _: &(), _: &[&usize]) -> Result<(), String> { Ok(()) }
}

/// Fresh descriptor slots, repeated view identities: the world's ring-heap workload.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn fresh_ring_mirror_benchmark() {
    use Recording as Capture;
    use mirror_cache::PrepMode;
    use std::hint::black_box;
    use std::time::Instant;
    const N: usize = 100_000;
    const M: usize = 2_000;
    let mut samples = [Vec::new(), Vec::new()];
    for _ in 0..7 {
        for (samples, mode) in samples.iter_mut().zip([PrepMode::Off, PrepMode::On]) {
            let mut h = NativeHost::new(Capture::default());
            h.quick_run = quick_run::Switch::new(mode);
            let mut bytes = vec![0u32; 32768];
            let pool = PoolInfo {
                id: 1,
                base: bytes.as_mut_ptr() as usize,
                len: bytes.len() * 4,
                memory_entry: None,
            };
            h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
            let mut records = vec![0u32; N * 8];
            let start = records.as_mut_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, N).unwrap();
            for i in 0..N {
                crate::descriptor::record(
                    start + (i * 32) as u64,
                    crate::descriptor::View::Constant(0x7000_0000 + ((i % M) * 32) as u64, 32),
                );
            }
            let before = Instant::now();
            for at in (0..N).step_by(NativeHost::<Capture>::TABLE_CHECK) {
                h.remirror_tables(black_box(&[Some(Root::Table(heap.clone(), at))]), None);
            }
            samples.push(before.elapsed().as_nanos() as f64 / N as f64);
            assert_eq!(h.backend.writes.get(), N as u64);
            for i in 0..N {
                assert_eq!(heap.heap.borrow()[&i], (pool.base + (i % M) * 32, 32));
            }
        }
    }
    for (name, mut samples) in ["off", "on"].into_iter().zip(samples) {
        samples.sort_by(f64::total_cmp);
        println!(
            "fresh ring {name} N={N} M={M}: median {:.1} ns/mirror; samples {samples:.1?}",
            samples[3]
        );
    }
}

#[test]
fn quick_run_matches_ordered_mirrors_on_a_mixed_ring() {
    use crate::descriptor::View;
    use mirror_cache::PrepMode;
    const N: usize = 300;
    const BASE: u64 = 0x7000_0000;
    const SECOND: u64 = BASE + 0x10000;
    let mut records = vec![0u32; N * 8];
    let start = records.as_mut_ptr() as u64;
    let key = start as usize;
    let pool = PoolInfo {
        id: 1,
        base: 0x3000_0000,
        len: 65536,
        memory_entry: None,
    };
    for entry_mode in [EntryMode::Off, EntryMode::On] {
        let hosts = [PrepMode::Off, PrepMode::On, PrepMode::Verify].map(|mode| {
            let mut h = NativeHost::new(Recording::default());
            h.quick_run = quick_run::Switch::new(mode);
            h.entry_mode.set(entry_mode);
            h.memory.mapped(BASE as usize, pool.len, &pool, 0);
            h.memory.mapped(SECOND as usize, pool.len, &pool, 0);
            h.register_buffer(key, BASE, pool.len as u64);
            let heap = h.heap(HeapKind::Resource, start, N).unwrap();
            h.view_addresses(&heap).unwrap();
            h.view_strides(&heap).unwrap();
            let root = [Some(Root::Table(heap.clone(), 0))];
            (h, heap, root)
        });
        let binding = Binding {
            table_entries: vec![(0, N)],
            ..Binding::default()
        };
        for pass in 0..3 {
            for i in 0..N {
                let at = start + i as u64 * 32;
                match (i + pass) % 6 {
                    0 => crate::descriptor::record(at, View::Shader(key, None)),
                    1 => {
                        crate::descriptor::record(at, View::Constant(BASE + i as u64 * 32, 32))
                    }
                    2 => {
                        crate::descriptor::record(at, View::Constant(SECOND + i as u64 * 32, 32))
                    }
                    3 => records[i * 8..][..3].copy_from_slice(&[0xdead_beef, 1, 2]),
                    4 => {
                        let mut res = [0; 14];
                        res[0] = 3;
                        crate::descriptor::record(at, View::Placed(false, res, [0; 16]));
                    }
                    _ => records[i * 8..][..3].fill(0),
                }
            }
            for (h, _, root) in &hosts {
                h.remirror_tables(root, Some(&binding));
            }
            let (reference, want, _) = &hosts[0];
            for (h, heap, _) in &hosts[1..] {
                assert_eq!(h.backend.writes.get(), reference.backend.writes.get());
                assert_eq!(h.quick_mirrored.get(), reference.quick_mirrored.get());
                assert_eq!(h.quick_run.differences(), 0);
                for index in 0..N {
                    assert_eq!(
                        heap.heap.borrow().get(&index),
                        want.heap.borrow().get(&index)
                    );
                    assert_eq!(
                        heap.mirrored.borrow().get(&index),
                        want.mirrored.borrow().get(&index)
                    );
                    assert_eq!(
                        heap.pending_mirror.borrow().get(&index),
                        want.pending_mirror.borrow().get(&index)
                    );
                    assert_eq!(
                        heap.title_views.borrow().get(&index),
                        want.title_views.borrow().get(&index)
                    );
                }
                for (a, b, count) in [
                    (&heap.addresses, &want.addresses, 8 * N),
                    (
                        &heap.strides,
                        &want.strides,
                        2 * baremetal_shader::emit::HEAP_VIEWS as usize,
                    ),
                ] {
                    let (a, b) = (a.borrow(), b.borrow());
                    // SAFETY: these are the initialized dwords allocated by view_addresses / view_strides.
                    let words = |p: &Pages<Recording>| unsafe {
                        std::slice::from_raw_parts(p.ptr().cast::<u32>(), count)
                    };
                    assert_eq!(words(a.as_deref().unwrap()), words(b.as_deref().unwrap()));
                }
            }
            // Foreign slots on an already-zeroed entry are skipped by `cleared_zero`, leaving the
            // unmapped `View::Placed` slots (~N/6) in `pending_mirror`.
            assert!(want.pending_mirror.borrow().len() >= 50);
            assert!(
                want.mirrored
                    .borrow()
                    .get(&(6 - pass))
                    .is_some_and(|s| s.quick_buffer())
            );
        }
    }
    crate::descriptor::forget(key);
}

/// Fresh ring entries while the title keeps mapping pages elsewhere, as streaming does in the
/// world: every table is checked under a new pool-table generation, among a few thousand
/// mappings.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn fresh_ring_while_streaming_benchmark() {
    use std::hint::black_box;
    use std::time::Instant;
    const N: usize = 20_000;
    const M: usize = 2_000;
    const MAPS: usize = 4_096;
    let mut samples = Vec::new();
    for _ in 0..7 {
        let h = NativeHost::new(Recording::default());
        let mut bytes = vec![0u32; 32768];
        let pool = PoolInfo { id: 1, base: bytes.as_mut_ptr() as usize, len: bytes.len() * 4, memory_entry: None };
        h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        // Streamed pages of another pool, one page each; never resolved here.
        let other = PoolInfo { id: 2, base: 0x2000_0000, len: (MAPS + 1) * 0x1000, memory_entry: None };
        for i in 0..MAPS {
            h.memory.mapped(0x9000_0000 + i * 0x2000, 0x1000, &other, i * 0x1000);
        }
        let mut records = vec![0u32; N * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        for i in 0..N {
            crate::descriptor::record(start + (i * 32) as u64,
                crate::descriptor::View::Constant(0x7000_0000 + ((i % M) * 32) as u64, 32));
        }
        let before = Instant::now();
        for at in (0..N).step_by(NativeHost::<Recording>::TABLE_CHECK) {
            // A streamed page mapped again between tables: a new generation each time.
            h.memory.mapped(0x8000_0000, 0x1000, &other, MAPS * 0x1000);
            h.remirror_tables(black_box(&[Some(Root::Table(heap.clone(), at))]), None);
        }
        samples.push(before.elapsed().as_nanos() as f64 / N as f64);
        assert_eq!(h.backend.writes.get(), N as u64);
    }
    samples.sort_by(f64::total_cmp);
    println!("fresh ring while streaming N={N} M={M} maps={MAPS}: median {:.1} ns/mirror; samples {samples:.1?}", samples[3]);
}

/// Stable bound tables between draws, with a first scan at each submission boundary.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn repeated_table_benchmark() {
    use std::{hint::black_box, time::Instant};
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 128];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    for i in 0..16 { crate::descriptor::record(start + i * 32, crate::descriptor::View::Constant(0, 256)); }
    let roots = [Some(Root::Table(heap, 0))];
    let _tables = h.clean_tables.begin(h.table_clean);
    let mut samples = Vec::new();
    for _ in 0..7 {
        let now = Instant::now();
        for _ in 0..100_000 { h.remirror_tables(black_box(&roots), None); }
        samples.push(now.elapsed().as_nanos() as f64 / 100_000.0);
    }
    samples.sort_by(f64::total_cmp);
    println!("repeated table 16 entries: median {:.1} ns/call; samples {samples:.1?}", samples[3]);
}

/// Same table scan for all passes; registration and validation are outside the timed region.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn dense_table_workloads_benchmark() {
    use std::{hint::black_box, time::Instant};
    const TABLES: usize = 2048;
    // What the recording backend's own entry write (a hash map insert) costs in these numbers.
    let mut alone = Vec::new();
    for _ in 0..7 {
        let (backend, heap, buffer) = (Recording::default(), Heap::default(), RecordedBuffer { _memory: None, release: None });
        let now = Instant::now();
        for i in 0..TABLES * 16 {
            backend.write_buffer(black_box(&heap), i, &buffer, (0x3000_0000 + i * 32) as *const u8, 32);
        }
        alone.push(now.elapsed().as_nanos() as f64 / (TABLES * 16) as f64);
    }
    alone.sort_by(f64::total_cmp);
    println!("recording backend write alone: {:.1} ns/entry", alone[3]);
    for (name, width, fresh, constant) in [("distinct raw", 16, 16, false), ("distinct CBV", 16, 16, true), ("mixed 12 fresh + 80 clean", 92, 12, true)] {
        let n = TABLES * width;
        let mut records = vec![0u32; n * 8];
        let start = records.as_mut_ptr() as u64;
        for i in 0..n {
            let address = 0x7000_0000 + (i * 32) as u64;
            let view = if constant { crate::descriptor::View::Constant(address, 32) } else {
                let mut res = [0; 14]; res[0] = 1;
                let mut d = [0; 16];
                d[1] = 1; d[6] = 8; d[8] = 1; d[10] = address as u32; d[11] = (address >> 32) as u32;
                crate::descriptor::View::Placed(false, res, d)
            };
            crate::descriptor::record(start + (i * 32) as u64, view);
        }
        let binding = Binding { table_entries: vec![(0, width)], ..Binding::default() };
        let mut samples = Vec::new();
        for _ in 0..7 {
            let h = NativeHost::new(Recording::default());
            h.memory.mapped(0x7000_0000, n * 32, &PoolInfo { id: 1, base: 0x3000_0000, len: n * 32, memory_entry: None }, 0);
            let heap = h.heap(HeapKind::Resource, start, n).unwrap();
            // Prime just the clean suffix; fresh prefixes have no stamp or backend entry.
            if fresh < width {
                for i in (0..n).filter(|i| i % width >= fresh) { h.mirror(start + (i * 32) as u64).unwrap(); }
            }
            let now = Instant::now();
            for at in (0..n).step_by(width) {
                h.remirror_tables(black_box(&[Some(Root::Table(heap.clone(), at))]), Some(&binding));
            }
            samples.push(now.elapsed().as_nanos() as f64 / (TABLES * fresh) as f64);
            assert_eq!(h.backend.writes.get(), n as u64);
            for i in 0..n { assert_eq!(heap.heap.borrow()[&i], (0x3000_0000 + i * 32, 32)); }
        }
        samples.sort_by(f64::total_cmp);
        println!("{name}: {:.1} ns/fresh entry ({:.1} ns/table); samples {samples:.1?}", samples[3], samples[3] * fresh as f64);
    }
}

/// `BAREMETAL_DENSE_ENTRIES`: a host with the dense state, the quick mirrors, the pool list and
/// plain record loads against the reference host, over the same title records: after every
/// step the same backend entries and writes, stamps, pending retries and per-entry notes.
#[test]
fn dense_quick_mirrors_match_the_reference_host_through_random_writes() {
    use crate::descriptor::View;
    const N: usize = 700; // three pages of entry state, the last one short
    const A: u64 = 0x7000_0000;
    const B: u64 = 0x7100_0000;
    const BUFFER: usize = 0x5000_0010;
    const TEXTURE: usize = 0x5000_0020;
    let mut records = vec![0u32; N * 8];
    let start = records.as_mut_ptr() as u64;
    let pools = [
        PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None },
        PoolInfo { id: 2, base: 0x3100_0000, len: 65536, memory_entry: None },
        PoolInfo { id: 3, base: 0x3200_0000, len: 65536, memory_entry: None },
    ];
    let hosts: Vec<_> = [true, false].into_iter().map(|dense| {
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.record_loads, h.fast_buffers, h.cache_mirrors, h.table_clean) = (dense, true, true, true, true);
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        h.memory.mapped(A as usize, 65536, &pools[0], 0);
        h.memory.mapped(B as usize, 65536, &pools[1], 0);
        h.register_buffer(BUFFER, A + 0x1000, 4096);
        let texture = h.texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8)).unwrap();
        h.register_texture(TEXTURE, &texture);
        (h, heap)
    }).collect();
    assert!(hosts[0].0.records_readable(&hosts[0].1) && !hosts[1].0.records_readable(&hosts[1].1));
    // Everything the host keeps of a heap, with host-made buffers (the null view) by one name.
    let state = |(h, heap): &(NativeHost<Recording>, Rc<NativeHeap<Recording>>)| {
        let entries: Vec<_> = (0..N).map(|i| heap.heap.borrow().get(&i).map(|&(p, n)| {
            let named = n >= u32::MAX - 1 || (0x3000_0000..0x3300_0000).contains(&p) || (0x7000_0000..0x8000_0000).contains(&p);
            (if named { p } else { 1 }, n)
        })).collect();
        let pending = heap.typed_pending.borrow();
        let notes: Vec<_> = (0..N).map(|i| (
            // The optimization hint describes how the stamp was written, not its dependencies.
            heap.mirrored.borrow().get(&i).map(|stamp| stamp.without_quick_buffer()),
            heap.pending_mirror.borrow().get(&i).copied(),
            heap.title_views.borrow().get(&i).copied(),
            heap.spanned.borrow().get(&i).copied(),
            heap.unmapped.borrow().contains_key(&i),
            (pending.contains(i), pending.is_explicit(i)),
            heap.shown(i),
        )).collect();
        // The stride and address tables once made (the second half of the run).
        let words = |pages: &Option<Rc<Pages<Recording>>>, n: usize| pages.as_ref().map(|pages| {
            // SAFETY: both tables hold at least a dword (four for addresses) an entry of the heap.
            unsafe { std::slice::from_raw_parts(pages.ptr().cast::<u32>(), n) }.to_vec()
        });
        let tables = (words(&heap.strides.borrow(), N), words(&heap.addresses.borrow(), 4 * N));
        (entries, notes, tables, h.backend.writes.get(), h.backend.replays.get(), h.resources_epoch.get())
    };
    let placed = |address: u64, raw: bool| {
        let mut res = [0; 14];
        res[0] = 1;
        let mut d = [0; 16];
        (d[1], d[6], d[10], d[11]) = (1, 8, address as u32, (address >> 32) as u32);
        if raw { d[8] = 1 } else { d[7] = 4 }
        View::Placed(false, res, d)
    };
    let mut seed = 0x243f6a8885a308d3u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    let mut dead = 0x6000_0000usize;
    for step in 0..1500 {
        // A few records rewritten, in a run or scattered (also across the page boundaries).
        let (first, run) = (next() % N, next() % 3 == 0);
        let written: Vec<usize> = (0..1 + next() % 24).map(|k| if run { (first + k) % N } else { next() % N }).collect();
        for &i in &written {
            let handle = start + (i * 32) as u64;
            let offset = (next() % 128 * 256) as u64;
            match next() % 13 {
                0 | 1 => crate::descriptor::record(handle, View::Constant(A + offset, 256)),
                2 => crate::descriptor::record(handle, View::Constant(B + offset, 64)),
                3 => crate::descriptor::record(handle, View::Constant(0, 256)),
                4 => crate::descriptor::record(handle, View::Constant(0x7f00_0000 + offset, 64)),
                5 => crate::descriptor::record(handle, placed(A + offset, true)),
                6 => crate::descriptor::record(handle, placed(B + offset, false)),
                7 => crate::descriptor::record(handle, View::Shader(BUFFER, None)),
                8 => crate::descriptor::record(handle, View::Shader(TEXTURE, None)),
                9 => crate::descriptor::record(handle, View::Shader(0x5000_0030, None)),
                // Bytes that are no record, an empty record, and a record of a released view.
                10 => records[i * 8..][..3].copy_from_slice(&[0xdead_beef, 1, 2]),
                11 => records[i * 8..][..3].fill(0),
                _ => {
                    dead += 16;
                    crate::descriptor::record(handle, View::Shader(dead, None));
                    crate::descriptor::forget(dead);
                }
            }
        }
        // The title's world changes now and then: a pool remapped or unmapped, a buffer gone
        // and back, a new submission (its clean marks and readability scope).
        let change = next() % 40;
        let (table, width, device) = (next() % N, 1 + next() % 92, next() % 3 == 0);
        for (h, heap) in &hosts {
            match change {
                0 => h.memory.unmapped(B as usize, 65536),
                1 => h.memory.mapped(B as usize, 65536, &pools[1 + step % 2], 0),
                2 => h.forget_resource(BUFFER),
                3 => h.register_buffer(BUFFER, A + 0x1000 + (step as u64 % 4) * 256, 4096),
                _ => {}
            }
            if step == 700 {
                h.view_strides(heap).unwrap();
                h.view_addresses(heap).unwrap();
            }
            h.prep_scope.set(h.prep_scope.get() + 1);
            let _scope = h.clean_tables.begin(step % 5 != 0);
            if device {
                for &i in &written {
                    let _ = h.mirror(start + (i * 32) as u64);
                }
            }
            let binding = Binding { table_entries: vec![(0, width)], ..Binding::default() };
            let roots = [Some(Root::Table(heap.clone(), table))];
            for _ in 0..2 {
                h.remirror_tables(&roots, Some(&binding));
            }
        }
        assert!(state(&hosts[0]) == state(&hosts[1]), "step {step}: the dense host differs from the reference");
    }
    let (quick, reference) = (hosts[0].0.quick_mirrored.get(), hosts[1].0.quick_mirrored.get());
    assert!(quick > 5_000 && reference == 0, "the quick path must carry the buffer and no-view records: {quick}, {reference}");
    assert!(hosts[0].0.backend.writes.get() > 5_000);
}

/// Tables that overlap within one preparation, with the title writing between preparations: the
/// host that keeps clean entries as ranges ends as the one that reads every table whole.
#[test]
fn overlapping_tables_in_a_preparation_match_whole_table_reads() {
    use crate::descriptor::View;
    const N: usize = 300;
    const A: u64 = 0x7000_0000;
    let mut records = vec![0u32; N * 8];
    let start = records.as_mut_ptr() as u64;
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    let hosts: Vec<_> = [true, false].into_iter().map(|clean| {
        let mut h = NativeHost::new(Recording::default());
        (h.record_loads, h.cache_mirrors, h.table_clean) = (true, true, clean);
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        h.memory.mapped(A as usize, 65536, &pool, 0);
        (h, heap)
    }).collect();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    for step in 0..400 {
        for _ in 0..1 + next() % 12 {
            let i = next() % N;
            let handle = start + (i * 32) as u64;
            if next() % 6 == 0 {
                records[i * 8..][..3].fill(0);
            } else {
                crate::descriptor::record(handle, View::Constant(A + (next() % 128 * 256) as u64, 256));
            }
        }
        let tables: Vec<_> = (0..2 + next() % 8).map(|_| (next() % N, 1 + next() % 40)).collect();
        for (h, heap) in &hosts {
            h.prep_scope.set(h.prep_scope.get() + 1);
            let _scope = h.clean_tables.begin(h.table_clean);
            for &(at, width) in &tables {
                let binding = Binding { table_entries: vec![(0, width)], ..Binding::default() };
                h.remirror_tables(&[Some(Root::Table(heap.clone(), at))], Some(&binding));
            }
        }
        let state = |(h, heap): &(NativeHost<Recording>, Rc<NativeHeap<Recording>>)| {
            let entries: Vec<_> = (0..N).map(|i| (heap.heap.borrow().get(&i).copied(), heap.mirrored.borrow().get(&i).map(|s| s.record))).collect();
            (entries, h.backend.writes.get())
        };
        assert!(state(&hosts[0]) == state(&hosts[1]), "step {step}: ranges differ from whole-table reads");
    }
}

/// Descriptor reads for tables and traces go through the safe record read (#19): an entry past
/// the heap's end, or in memory the title can no longer read, names no view and does not fault.
#[test]
fn entry_views_past_the_heap_or_in_unreadable_memory_are_none() {
    use crate::descriptor::View;
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    const PAGE: usize = 1 << 14;
    // SAFETY: an anonymous private mapping (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON).
    let memory = unsafe { mmap(std::ptr::null_mut(), 2 * PAGE, 3, 0x1002, -1, 0) };
    assert!(!memory.is_null() && memory as isize != -1);
    // SAFETY: the second page of the mapping made above: nothing past the heap is readable.
    assert_eq!(unsafe { mprotect(memory.add(PAGE), PAGE, 0) }, 0);
    let start = memory as u64;
    let h = NativeHost::new(Recording::default());
    let count = PAGE / 32;
    let heap = h.heap(HeapKind::Resource, start, count).unwrap();
    crate::descriptor::record(start, View::Constant(0x7000_0000, 256));
    assert!(matches!(h.entry_view_of(&heap, 0), Some(View::Constant(0x7000_0000, 256))));
    assert!(h.entry_view_of(&heap, count).is_none(), "past the heap's end");
    // A table at the heap's last entry: the trace reads 64 entries from there, none past the heap.
    let last = [Some(Root::Table(heap.clone(), count - 1))];
    assert_eq!(h.table_views(&last), (Vec::new(), Vec::new(), Vec::new()));
    assert!(h.table_uav_textures(&last).is_empty());
    // The heap's own page taken away: the next preparation reads through the kernel, no fault.
    // SAFETY: the first page of the mapping made above (PROT_NONE).
    assert_eq!(unsafe { mprotect(memory, PAGE, 0) }, 0);
    h.prep_scope.set(1);
    assert!(h.entry_view_of(&heap, 0).is_none(), "unreadable memory");
    assert_eq!(h.table_texture(&[Some(Root::Table(heap.clone(), 0))], 0, 0), None);
    // SAFETY: the mapping made above, which nothing else names.
    assert_eq!(unsafe { munmap(memory, 2 * PAGE) }, 0);
}

/// Plain record loads only while the heap's memory is known readable: asked of the kernel once
/// a preparation for title memory, never after the title released the heap.
#[test]
fn record_loads_follow_the_heaps_memory() {
    use super::super::list::Records;
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    const LEN: usize = 2 << 14; // two 16 KiB pages
    // SAFETY: an anonymous private mapping (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON).
    let memory = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 0x1002, -1, 0) };
    assert!(!memory.is_null() && memory as isize != -1);
    let start = memory as u64;
    assert!(crate::native::readable(start, LEN as u64));
    assert!(crate::native::readable(start + 100, 12));
    assert!(!crate::native::readable(0x10, 12), "nothing is mapped in page zero");
    assert!(!crate::native::readable(u64::MAX - 4, 12));

    let mut h = NativeHost::new(Recording::default());
    (h.dense_entries, h.record_loads, h.fast_buffers) = (true, true, true);
    h.memory.mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    let count = LEN / 32;
    let heap = h.heap(HeapKind::Resource, start, count).unwrap();
    let last = count - 1;
    let roots = [Some(Root::Table(heap.clone(), last))];
    let write = |n: u64| crate::descriptor::record(start + (last * 32) as u64, crate::descriptor::View::Constant(0x7000_0000 + n * 256, 256));
    write(1);
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0100, 256));
    assert_eq!(heap.records.get(), Records::Title(Some((0, true))));
    // The second page is taken away: the next preparation asks again and reads through the
    // kernel, which fails without a fault; the entry keeps what it showed.
    write(2);
    // SAFETY: the second half of the mapping made above (PROT_NONE).
    assert_eq!(unsafe { mprotect(memory.add(LEN / 2), LEN / 2, 0) }, 0);
    assert!(!crate::native::readable(start, LEN as u64) && crate::native::readable(start, (LEN / 2) as u64));
    h.prep_scope.set(1);
    // The trace says so (#15): an unreadable record is not taken for new bytes.
    let c = super::super::descriptor_trace::capture(|| h.remirror_tables(&roots, None));
    let unreadable = super::super::descriptor_trace::Why::Unreadable as usize;
    assert_eq!((c.causes.total(), c.causes.why[unreadable], c.causes.reads_failed), (1, 1, 1));
    assert_eq!(c.causes.total(), c.causes.made + c.causes.put_off + c.causes.failed);
    assert_eq!(heap.records.get(), Records::Title(Some((1, false))));
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0100, 256));
    assert!(h.mirror(start + (last * 32) as u64).is_ok());
    // Readable again in a later preparation: the record written meanwhile is mirrored.
    // SAFETY: as above (PROT_READ | PROT_WRITE).
    assert_eq!(unsafe { mprotect(memory.add(LEN / 2), LEN / 2, 3) }, 0);
    h.prep_scope.set(2);
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0200, 256));
    assert!(h.records_readable(&heap));
    // Memory the heap object owns needs no query; a released heap is never loaded from again,
    // though a recorded list may still bind it after its memory is gone.
    heap.records.set(Records::Owned);
    h.prep_scope.set(3);
    assert!(h.records_readable(&heap));
    assert_eq!(heap.records.get(), Records::Owned);
    h.drop_heap(start);
    assert_eq!(heap.records.get(), Records::Released);
    // SAFETY: the mapping made above, which nothing else names.
    assert_eq!(unsafe { munmap(memory, LEN) }, 0);
    assert!(!h.records_readable(&heap));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0200, 256));
    // The switches: either one keeps every read in the kernel.
    for (dense, loads) in [(false, true), (true, false)] {
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.record_loads) = (dense, loads);
        let slots = [0u32; 8];
        let heap = h.heap(HeapKind::Resource, slots.as_ptr() as u64, 1).unwrap();
        heap.records.set(Records::Owned);
        assert!(!h.records_readable(&heap));
    }
}

/// The textures a dispatch may write are read from the same records with plain loads (a heap
/// known readable) and through the kernel (loads off, or a released heap): the same keys.
#[test]
fn written_views_are_the_same_with_plain_loads_and_kernel_reads() {
    use super::super::list::Records;
    use crate::descriptor::View;
    let mut slots = vec![0u32; 4 * 8];
    let start = slots.as_mut_ptr() as u64;
    let mut res = [0; 14];
    res[0] = 4; // mips
    let mut d = [0; 16];
    (d[10], d[11]) = (0x4000_0000, 1);
    crate::descriptor::record(start, View::Unordered(0x5e00_0010, 0, None));
    crate::descriptor::record(start + 32, View::Placed(true, res, d));
    crate::descriptor::record(start + 64, View::Shader(0x5e00_0020, None)); // read only: not noted
    let want: std::collections::HashSet<usize> =
        [0x5e00_0010, super::super::textures::placed_key(0x1_4000_0000, &res)].into();
    for (loads, records) in [(true, Records::Owned), (false, Records::Owned), (true, Records::Released)] {
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.record_loads) = (true, loads);
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        heap.records.set(records);
        assert_eq!(h.records_readable(&heap), loads && records == Records::Owned);
        let locks = crate::descriptor::VIEW_LOCKS.with(|n| n.get());
        h.note_written(&[Some(Root::Table(heap.clone(), 0))], None);
        // Decoded in place: one lock of the view table for the table, no copy of its views.
        assert_eq!(crate::descriptor::VIEW_LOCKS.with(|n| n.get()) - locks, 1, "loads {loads}, {records:?}");
        let got: std::collections::HashSet<usize> = h.take_gpu_written().into_iter().collect();
        assert_eq!(got, want, "loads {loads}, {records:?}");
    }
}

/// An unreadable record leaves its entry compared with the zeros the check saw: once the page is
/// readable again, with nothing written meanwhile, the next check is not taken for new bytes (#15).
#[test]
fn the_check_after_an_unreadable_record_is_not_taken_for_new_bytes() {
    use super::super::descriptor_trace::{Why, capture};
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    const LEN: usize = 2 << 14; // two 16 KiB pages
    // SAFETY: an anonymous private mapping (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON).
    let memory = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 0x1002, -1, 0) };
    assert!(!memory.is_null() && memory as isize != -1);
    let start = memory as u64;
    let mut h = NativeHost::new(Recording::default());
    (h.dense_entries, h.record_loads, h.fast_buffers) = (true, true, true);
    h.memory.mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    let count = LEN / 32;
    let heap = h.heap(HeapKind::Resource, start, count).unwrap();
    let last = count - 1;
    let roots = [Some(Root::Table(heap.clone(), last))];
    crate::descriptor::record(start + (last * 32) as u64, crate::descriptor::View::Constant(0x7000_0100, 256));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0100, 256));
    let c = capture(|| {
        // The second page is taken away and given back, its record never written meanwhile.
        // SAFETY: the second half of the mapping made above (PROT_NONE).
        assert_eq!(unsafe { mprotect(memory.add(LEN / 2), LEN / 2, 0) }, 0);
        h.prep_scope.set(1);
        h.remirror_tables(&roots, None);
        assert_eq!(heap.unread.borrow().len(), 1, "the heap holds what the attempt left");
        // SAFETY: as above (PROT_READ | PROT_WRITE).
        assert_eq!(unsafe { mprotect(memory.add(LEN / 2), LEN / 2, 3) }, 0);
        h.prep_scope.set(2);
        h.remirror_tables(&roots, None);
        // Mirrored from its record again: current at the next check.
        h.prep_scope.set(3);
        h.remirror_tables(&roots, None);
    });
    let why = |w: Why| c.causes.why[w as usize];
    assert_eq!((why(Why::Unreadable), why(Why::AfterUnreadable), why(Why::Bytes)), (1, 1, 0));
    assert_eq!((c.causes.total(), c.causes.reads_failed), (2, 1));
    assert!(heap.unread.borrow().is_empty(), "asked at the next attempt");
    assert_eq!(c.causes.total(), c.causes.made + c.causes.put_off + c.causes.failed);
    assert_eq!(heap.heap.borrow()[&last], (0x3000_0100, 256));
    h.drop_heap(start);
    // SAFETY: the mapping made above, which nothing else names.
    assert_eq!(unsafe { munmap(memory, LEN) }, 0);
}

/// The pool list: views alternating over more pools than it holds resolve as the pool table
/// does, and a change of the table drops every remembered mapping.
#[test]
fn the_pool_list_resolves_alternating_pools_and_follows_the_table() {
    for dense in [true, false] {
        let mut h = NativeHost::new(Recording::default());
        h.dense_entries = dense;
        let pools: Vec<_> = (0..6).map(|i| PoolInfo { id: 1 + i, base: 0x3000_0000 + (i << 24), len: 65536, memory_entry: None }).collect();
        for (i, pool) in pools.iter().enumerate() {
            h.memory.mapped(0x7000_0000 + (i << 20), 65536, pool, 0);
        }
        let mut seed = 0x9e3779b97f4a7c15u64;
        for n in 0..4000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Mostly two or three pools, as a ring heap's views; sometimes any, a gap or an end.
            let pool = if n % 7 == 0 { seed as usize % 6 } else { seed as usize % 3 };
            let at = 0x7000_0000 + ((pool as u64) << 20) + (seed >> 16) % 65536;
            let len = [0, 1, 64, 65536][(seed >> 40) as usize % 4];
            let found = h.resolve_pool_cached(at, len).unwrap().map(|(_, ptr)| ptr);
            assert_eq!(found, h.memory.resolve(at, len).map(|(_, p)| p), "view {n}: {at:#x}+{len:#x}");
            if n % 500 == 499 {
                let moved = PoolInfo { id: 100 + n, base: 0x5000_0000 + (n << 16), len: 65536, memory_entry: None };
                h.memory.mapped(0x7000_0000, 65536, &moved, 0);
                assert_eq!(h.resolve_pool_cached(0x7000_0010, 16).unwrap().unwrap().1 as usize, moved.base + 16);
            }
        }
        for i in 1..6u64 {
            assert!(h.resolve_pool_cached(0x7000_0000 + (i << 20), 16).unwrap().is_some());
        }
        let held = h.last_pool.borrow().hits.iter().flatten().count();
        assert_eq!(held, if dense { POOL_WAYS } else { 1 });
        h.memory.pool_released(&pools[1]);
        h.forget_released();
        assert_eq!(h.last_pool.borrow().hits.iter().flatten().count(), 0);
        assert!(h.resolve_pool_cached(0x7010_0000, 16).unwrap().is_none());
    }
}

#[test]
fn unrelated_resources_do_not_rewrite_a_mirrored_table_entry() {
    let h = NativeHost::new(Recording::default());
    let (texture, other) = (Rc::new(11), Rc::new(22));
    let (key, unrelated) = (Rc::as_ptr(&texture) as usize, Rc::as_ptr(&other) as usize);
    h.register_texture(key, &texture);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1);

    h.register_texture(unrelated, &other);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1, "an unrelated registration only revalidates");
    assert_eq!(heap.mirrored.borrow()[&0].epoch.get(), h.resources_epoch.get(), "the next scan is cheap again");
    h.release_resource(unrelated);
    h.remirror_tables(&roots, None);
    h.register_buffer(unrelated, 0x1000, 256);
    h.remirror_tables(&roots, None);
    h.forget_resource(unrelated);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1, "unrelated buffers and removals are also irrelevant");
    assert_eq!(heap.heap.borrow()[&0], (11, u32::MAX));
    crate::descriptor::forget(key);
}

#[test]
fn a_texture_key_replacement_and_release_follow_the_new_texture() {
    let h = NativeHost::new(Recording::default());
    let texture = Rc::new(11);
    let key = Rc::as_ptr(&texture) as usize;
    h.register_texture(key, &texture);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    let record = record_at(handle);
    let first_version = h.resource_version(key);

    h.register_texture(key, &Rc::new(22));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 2, "replacement without release invalidates too");
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    h.release_resource(key);
    assert_eq!(heap.heap.borrow()[&0], (0, 0), "released textures clear their entries immediately");
    assert_eq!(h.resource_version(key), 0);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 3, "an absent resource must not restore its old texture");
    h.register_texture(key, &Rc::new(33));
    assert!(h.resource_version(key) > first_version);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 4);
    assert_eq!(heap.heap.borrow()[&0], (33, u32::MAX));
    assert_eq!(record_at(handle), record, "resource identity, not descriptor bytes, changed");
    crate::descriptor::forget(key);
}

#[test]
fn a_device_mirror_skips_identical_records_but_writes_a_changed_record() {
    let h = NativeHost::new(Recording::default());
    let (a, b) = (Rc::new(11), Rc::new(22));
    let (key_a, key_b) = (Rc::as_ptr(&a) as usize, Rc::as_ptr(&b) as usize);
    h.register_texture(key_a, &a);
    h.register_texture(key_b, &b);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let write = |key| crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    write(key_a);
    assert!(h.mirror(handle).unwrap());
    let record = record_at(handle);
    write(key_a);
    assert_eq!(record_at(handle), record, "writing the same view preserves the record");
    assert!(h.mirror(handle).unwrap());
    assert_eq!(h.backend.writes.get(), 1);
    write(key_b);
    assert_ne!(record_at(handle), record);
    assert!(h.mirror(handle).unwrap());
    assert_eq!(h.backend.writes.get(), 2);
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    crate::descriptor::forget(key_a);
    crate::descriptor::forget(key_b);
}

#[test]
fn placed_texture_stamps_follow_the_placement_key_and_keep_the_pool_generation() {
    let h = NativeHost::new(Recording::default());
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut res = [0u32; 14];
    res[0] = 3;
    let mut view = [0u32; 16];
    (view[0], view[1], view[5], view[10]) = (28, 4, 1, 0x7000_0000);
    let key = super::super::textures::placed_key(u64::from(view[10]), &res);
    h.register_texture(key, &Rc::new(11));
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res, &view, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    h.register_texture(1, &Rc::new(99));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1);
    h.register_texture(key, &Rc::new(22));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 2);
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    h.memory.unmapped(0x7000_0000, 65536);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 3, "placed images still depend on pool mappings");
}

#[test]
fn a_buffer_resource_version_follows_its_address_and_forgetting_it() {
    let h = NativeHost::new(Recording::default());
    let mut bytes = vec![0u32; 16384];
    let pool = PoolInfo { id: 1, base: bytes.as_mut_ptr() as usize, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
    let key = bytes.as_ptr() as usize;
    h.register_buffer(key, 0x7000_0000, 256);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    h.register_texture(1, &Rc::new(99));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1);
    h.register_buffer(key, 0x7000_0100, 512);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 2);
    assert_eq!(heap.heap.borrow()[&0], (pool.base + 256, 512));
    let version = h.resource_version(key);
    h.forget_resource(key);
    assert_eq!(h.resource_version(key), 0);
    h.register_buffer(key, 0x7000_0200, 128);
    assert!(h.resource_version(key) > version);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 3);
    assert_eq!(heap.heap.borrow()[&0], (pool.base + 512, 128));
    crate::descriptor::forget(key);
}

#[test]
fn a_uav_with_a_counter_keeps_the_global_resource_dependency() {
    let h = NativeHost::new(Recording::default());
    let (texture, counter) = (Rc::new(11), Box::new(0u32));
    let (key, counter_key) = (Rc::as_ptr(&texture) as usize, &*counter as *const u32 as usize);
    h.register_texture(key, &texture);
    h.register_buffer(counter_key, 0x1000, 4);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut view = [0u32; 10];
    (view[0], view[1]) = (28, 4);
    crate::descriptor::create_uav(std::ptr::null_mut(), key as _, counter_key as _, &view, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1);
    h.register_buffer(counter_key, 0x2000, 4);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 2, "both resources can change a counter UAV");
    crate::descriptor::forget(key);
    crate::descriptor::forget(counter_key);
}

#[test]
fn unchanged_uav_follows_remaps_and_recovers_after_an_unmapped_attempt() {
    let h = NativeHost::new(Recording::default());
    let mut old = vec![0u32; 16384];
    let mut new = vec![0u32; 16384];
    let pool = |id, base| PoolInfo {
        id,
        base,
        len: 65536,
        memory_entry: None,
    };
    let (a, b) = (
        pool(1, old.as_mut_ptr() as usize),
        pool(2, new.as_mut_ptr() as usize),
    );
    let address = 0x7000_0000usize;
    h.memory.pool_created(&a);
    h.memory.pool_created(&b);
    h.memory.mapped(address, 65536, &a, 0);
    let mut slots = [0u32; 8];
    let handle = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut res = [0u32; 14];
    res[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8], view[10]) = (1, 1, 1, address as u32);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res, &view, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let write = |value: u32| {
        h.remirror_tables(&roots, None);
        let (ptr, size) = heap.heap.borrow()[&0];
        if size >= 4 {
            // SAFETY: the recording backend's non-null view resolves into the live vectors.
            unsafe {
                (ptr as *mut u32).write(value);
            }
        }
    };
    write(11);
    assert_eq!((old[0], new[0]), (11, 0));
    let record = record_at(handle);
    h.memory.mapped(address, 65536, &b, 0);
    write(22);
    assert_eq!(record_at(handle), record, "title descriptor did not change");
    assert_eq!(
        (old[0], new[0]),
        (11, 22),
        "recycled memory must not receive the next UAV write"
    );
    h.memory.unmapped(address, 65536);
    write(33);
    assert_eq!((old[0], new[0]), (11, 22));
    assert!(
        !heap.mirrored.borrow().contains_key(&0),
        "failed mirrors are not successful cache entries"
    );
    h.memory.mapped(address, 65536, &a, 0);
    write(44);
    assert_eq!((old[0], new[0]), (44, 22));
}

#[test]
fn submitted_table_buffer_owns_memory_after_more_than_eight_remaps() {
    let h = NativeHost::new(Recording::default());
    let heap = h.host_heap().unwrap();
    let first = h.memory_table(&heap).unwrap();
    first.write(&[0x1234abcd]);
    let ptr = first.ptr();
    // A backend submission retains the buffer, not the Pages wrapper.
    let submitted = first.buf.clone();
    let wrapper = Rc::downgrade(&first);
    drop(first);
    // Each new mapping changes the table, with or without `BAREMETAL_MEMORY_TABLE_FAST`.
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    for i in 0..12 {
        h.memory.mapped(0x7000_0000 + i * 65536, 65536, &pool, 0);
        h.memory_table(&heap).unwrap();
    }
    assert!(
        wrapper.upgrade().is_none(),
        "no arbitrary retired-table queue"
    );
    assert!(submitted._memory.is_some());
    // SAFETY: the retained buffer owns the allocation at ptr.
    assert_eq!(unsafe { ptr.cast::<u32>().read() }, 0x1234abcd);
}

#[test]
fn forgetting_a_texture_keeps_retained_entries_until_the_resource_is_replaced() {
    let h = NativeHost::new(Recording::default());
    let texture = Rc::new(11);
    let key = Rc::as_ptr(&texture) as usize;
    h.register_texture(key, &texture);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.remirror_tables(&roots, None);
    let record = record_at(handle);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 1, "an unchanged entry does not rewrite the backend");
    h.forget_resource(key);
    assert_eq!(heap.heap.borrow()[&0], (11, u32::MAX), "upstream forget retains the heap view");
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&0], (11, u32::MAX));
    h.register_texture(key, &Rc::new(22));
    h.remirror_tables(&roots, None);
    assert_eq!(record_at(handle), record);
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    crate::descriptor::forget(key);
}

#[test]
fn shared_depth_keys_use_one_twin_and_colour_reads_follow_its_planes() {
    let h = NativeHost::new(Recording::default());
    let desc = TextureDesc::d2(Format::D32FloatS8, 8, 8);
    let depth = h.texture(&desc).unwrap();
    let keys = [0x123400, 0x123401];
    for key in keys {
        h.register_texture(key, &depth);
        h.register_depth(key, &depth, &desc);
    }
    let srv = crate::descriptor::View::Shader(keys[1], Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0]));
    assert!(h.twin_plane(keys[1], &depth, &srv).is_none(), "a colour read alone makes no twin");
    let uav = crate::descriptor::View::Unordered(keys[0], 0, Some([56, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    let version = h.resource_version(keys[1]);
    let (write, format) = h.twin_plane(keys[0], &depth, &uav).unwrap();
    assert_eq!(format, Format::R32Float, "console 16-bit depth with stencil uses host float depth");
    assert!(h.resource_version(keys[1]) > version, "existing aliases are remirrored after twin creation");
    let (read, _) = h.twin_plane(keys[1], &depth, &srv).unwrap();
    assert!(Rc::ptr_eq(&read, &write));
    let stencil = crate::descriptor::View::Unordered(keys[1], 0, Some([62, 4, 0, 1, 0, 0, 0, 0, 0, 0]));
    let (stencil, format) = h.twin_plane(keys[1], &depth, &stencil).unwrap();
    assert_eq!(format, Format::R8Uint);
    assert!(!Rc::ptr_eq(&stencil, &write));
    assert_eq!(h.backend.textures.get(), 3, "one depth texture and its two planes");
    assert_eq!(h.backend.host_buffers.get(), 0, "mirroring twin views allocates no scratch buffer");
    let twins = h.twins.borrow();
    assert!(Rc::ptr_eq(twins[&keys[0]].as_ref().unwrap(), twins[&keys[1]].as_ref().unwrap()));
    let twin = twins[&keys[0]].as_ref().unwrap();
    assert_eq!(twin.need(twin::TWIN), Some(false));
    twin.newer.set(twin::TWIN);
    assert_eq!(twin.need(twin::DEPTH), Some(true));
    assert_eq!(twin.copy(true).len(), 2, "one copy for each of depth and stencil");
}

/// Follow every copy through remapping, a gap (the whole view becomes null), and recovery.
#[test]
fn copied_wraps_follow_remaps_and_gaps_with_one_comparison_walk() {
    let h = NativeHost::new(Recording::default());
    const PAGE: usize = 16384;
    const VA: usize = 0x7100_0000;
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
    h.memory.mapped(VA, PAGE, &pool, 0);
    h.memory.mapped(VA + PAGE, PAGE, &pool, 2 * PAGE);
    let records = [0u32; 24];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 3).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[6], view[8], view[10]) = (1, 64, 1, (VA + PAGE - 128) as u32);
    for i in 0..3 {
        crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start + 32 * i);
        assert!(h.mirror(start + 32 * i).unwrap());
    }
    let walks = || SIGNATURES.with(|n| n.replace(0));
    h.memory.pool_created(&PoolInfo { id: 2, base: 0x2000_0000, len: PAGE, memory_entry: None });
    walks();
    h.follow_title_pages();
    assert_eq!(walks(), 1);
    let old = h.aliases.borrow()[&(VA as u64, (VA + 2 * PAGE) as u64)].3.clone();
    let writes = h.backend.writes.get();
    h.memory.mapped(VA + PAGE, PAGE, &pool, 3 * PAGE);
    h.follow_title_pages();
    assert_eq!(walks(), if h.cache_mirrors { 2 } else { 4 }, "one comparison walk; cached copies reuse the first fresh wrap validation");
    assert_eq!(h.backend.writes.get() - writes, 3);
    let aliases = h.aliases.borrow();
    let (signature, _, _, new) = &aliases[&(VA as u64, (VA + 2 * PAGE) as u64)];
    assert!(!Rc::ptr_eq(&old, new));
    assert!(heap.title_views.borrow().values().all(|v| v.2 == Some(*signature)));
    drop(aliases);
    h.memory.unmapped(VA + PAGE, PAGE);
    h.follow_title_pages();
    assert!(heap.heap.borrow().values().all(|v| v.1 == 0), "a wrap with a gap is entirely null, not a partial span");
    assert_eq!(heap.title_views.borrow().len(), 3, "the null copies still follow their pages");
    assert!(heap.spanned.borrow().is_empty());
    walks();
    assert_eq!(h.alias_signature(VA as u64, (2 * PAGE) as u64), None);
    assert_eq!(h.alias_signature(VA as u64, (2 * PAGE) as u64), None);
    assert_eq!(walks(), 2, "standalone signature reads are fresh, including gaps");
    h.memory.mapped(VA + PAGE, PAGE, &pool, PAGE);
    assert!(h.alias_signature(VA as u64, (2 * PAGE) as u64).is_some());
    assert_eq!(walks(), 1);
    h.execute(&(), &[], &[], &[]).unwrap();
    assert!(heap.heap.borrow().values().all(|v| v.1 == 256), "all copies recover when the gap is mapped");
    // The recovered range is now one contiguous pool run, which is followed too.
    let signature = h.alias_signature(VA as u64, (2 * PAGE) as u64);
    assert!(signature.is_some() && heap.title_views.borrow().len() == 3);
    assert!(heap.title_views.borrow().values().all(|v| v.2 == signature), "a view one pool run holds follows its pages");
    assert!(heap.spanned.borrow().is_empty());
}

/// A view one pool run holds is followed on both mirror paths (the quick one takes its mapping's
/// signature, the general one walks), with the same signature, and is mirrored again when the
/// title maps another pool page under it; `BAREMETAL_FOLLOW_POOL_VIEWS=0` follows none.
#[test]
fn a_pool_run_view_is_followed_by_the_quick_and_the_general_mirror_alike() {
    const PAGE: usize = 65536;
    const VA: usize = 0x7200_0000;
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
    for (dense, follow) in [(true, true), (false, true), (true, false)] {
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.follow_pool_views) = (dense, follow);
        h.memory.mapped(VA, PAGE, &pool, 0);
        let records = [0u32; 8];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[6], view[8], view[10]) = (1, 64, 1, (VA + 256) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start);
        assert!(h.mirror(start).unwrap());
        assert_eq!(h.quick_mirrored.get(), u64::from(dense), "dense {dense}");
        let followed = heap.title_views.borrow().get(&0).copied();
        if !follow {
            assert_eq!(followed, None);
            continue;
        }
        let signature = h.alias_signature((VA + 256) as u64, 256);
        assert!(signature.is_some());
        assert_eq!(followed, Some(((VA + 256) as u64, 256, signature)), "dense {dense}");
        // The same record, another pool page under it: mirrored again, at the new page.
        let at = heap.heap.borrow()[&0].0;
        h.memory.mapped(VA, PAGE, &pool, 2 * PAGE);
        h.follow_title_pages();
        assert_eq!(heap.heap.borrow()[&0].0, at + 2 * PAGE, "dense {dense}: the entry kept the old pool page");
        assert_eq!(heap.title_views.borrow().get(&0).unwrap().2, h.alias_signature((VA + 256) as u64, 256));
        h.drop_heap(start);
    }
}

/// The title maps another pool page under a view while the host mirrors it (here: as the host
/// wraps the pool; in a run, a title thread at any time). The entry shows the page it resolved,
/// so the signature it is followed with must be of the mappings no later than that resolution:
/// one taken after it is already the new page's, and following never mirrors the entry again
/// (#46: verify found entries one remap behind, their stamps many generations old).
#[test]
fn a_remap_while_a_view_is_mirrored_is_followed() {
    const PAGE: usize = 65536;
    const VA: usize = 0x7200_0000;
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
    for dense in [false, true] {
        let mut h = NativeHost::new(Recording::default());
        h.dense_entries = dense;
        h.memory.mapped(VA, PAGE, &pool, 0);
        let records = [0u32; 8];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[6], view[8], view[10]) = (1, 64, 1, (VA + 0x380) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start);
        let (memory, moved) = (h.memory(), pool.clone());
        *h.backend.on_wrap.borrow_mut() = Some(Box::new(move || memory.mapped(VA, PAGE, &moved, 2 * PAGE)));
        assert!(h.mirror(start).unwrap());
        h.backend.on_wrap.borrow_mut().take();
        h.follow_title_pages();
        assert_eq!(heap.heap.borrow()[&0].0, pool.base + 2 * PAGE + 0x380, "dense {dense}: the entry kept the page before the remap");
        h.drop_heap(start);
    }
}

/// The title VA is a page-table key, not necessarily a pointer this process can dereference.
/// The merge tried wrap_title_memory(VA, ...) here before trying the pool-backed span.
#[test]
fn a_two_pool_view_uses_pool_pointers_and_keeps_replaced_spans() {
    let h = NativeHost::new(Recording::default());
    const PAGE: usize = 65536;
    const VA: usize = 0x23_4560_0000;
    let pools: Vec<_> = (0..3).map(|i| PoolInfo {
        id: i + 11, base: 0x1000_4000 + i * 2 * PAGE, len: 2 * PAGE, memory_entry: None,
    }).collect();
    h.memory.mapped(VA, PAGE, &pools[0], PAGE);
    h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    let at = (VA + PAGE - 8) as u64;
    (view[1], view[4], view[8], view[10], view[11]) = (1, 64, 1, at as u32, (at >> 32) as u32);
    crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &view, start);
    assert!(h.mirror(start).unwrap());
    assert!(h.backend.wraps.borrow().is_empty(), "a logical title VA must never reach the no-copy wrapper");
    assert_eq!(h.backend.spans.borrow()[0], [(0, pools[0].base + PAGE, PAGE), (PAGE, pools[1].base, PAGE)]);
    let key = (VA, 2 * PAGE);
    let old = Rc::downgrade(&h.spans.borrow()[&key].buf);
    assert_eq!(heap.heap.borrow()[&0], (h.spans.borrow()[&key].base as usize + PAGE - 8, 256));
    assert!(heap.title_views.borrow().is_empty());

    // No descriptor rewrite or bound table: the next submission must refresh the span itself.
    h.memory.mapped(VA + PAGE, PAGE, &pools[2], 0);
    h.execute(&(), &[], &[], &[]).unwrap();
    assert_eq!(h.backend.spans.borrow()[1], [(0, pools[0].base + PAGE, PAGE), (PAGE, pools[2].base, PAGE)]);
    assert_eq!(heap.spanned.borrow()[&0], (key, h.spans.borrow()[&key].version));
    assert!(old.upgrade().is_some(), "the old buffer outlives the heap rewrite");

    h.memory.unmapped(VA + PAGE, PAGE);
    h.execute(&(), &[], &[], &[]).unwrap();
    assert_eq!(h.backend.spans.borrow()[2], [(0, pools[0].base + PAGE, PAGE)]);
    assert_eq!(heap.heap.borrow()[&0], (h.spans.borrow()[&key].base as usize + PAGE - 8, 256));
    h.memory.unmapped(VA, PAGE);
    h.execute(&(), &[], &[], &[]).unwrap();
    assert_eq!(heap.heap.borrow()[&0].1, 0, "a span without its starting page is null");
    assert!(heap.spanned.borrow().is_empty());
}

/// Following the title's pages through the heap's address index (`TitleViews::near`) mirrors
/// again exactly the views a walk of every view would (`BAREMETAL_FOLLOW_CHANGED=0`: each whose
/// signature now differs from the one it was written with), over ~2,000 views of mixed lengths
/// (some of 16 MiB and more) and random mappings and unmappings, while testing far fewer views.
/// Between looks the title writes some views again at other addresses, which the index takes in
/// only at the next look. Every mapping is one page, so a change never alters the signature of a
/// view outside it (cutting a longer mapping does, and only the full walk sees that: by design).
#[test]
fn following_through_the_address_index_mirrors_the_views_a_full_walk_does() {
    const PAGE: usize = 65536;
    const PAGES: usize = 1024;
    const VA: usize = 0x7_4000_0000;
    const VIEWS: usize = 2000;
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 2 * PAGES * PAGE, memory_entry: None };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let h = NativeHost::new(Recording::default());
    for k in 0..PAGES {
        h.memory.mapped(VA + k * PAGE, PAGE, &pool, k * PAGE);
    }
    let records = vec![0u32; 8 * VIEWS];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, VIEWS).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    // Writes entry `i` with a random view and mirrors it (a new address, most of the time).
    let write = |i: u64, next: &mut dyn FnMut() -> u64| {
        let len = match next() % 100 {
            0..3 => (16 << 20) + (next() % (8 << 20)),
            3..10 => (1 << 20) + next() % (3 << 20),
            10..30 => (64 << 10) + next() % (900 << 10),
            _ => 16 + next() % (64 << 10),
        } & !3;
        let addr = VA as u64 + ((next() % (PAGES * PAGE) as u64) & !255);
        let mut view = [0u32; 16];
        (view[1], view[6], view[8], view[10], view[11]) = (1, (len / 4) as u32, 1, addr as u32, (addr >> 32) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start + 32 * i);
        let _ = h.mirror(start + 32 * i);
    };
    for i in 0..VIEWS as u64 {
        write(i, &mut next);
    }
    h.follow_title_pages();
    let followed = heap.title_views.borrow().len();
    assert!(followed > VIEWS / 2 && heap.title_views.borrow().values().any(|v| v.1 >= 16 << 20), "{followed} views followed");
    let (mut visits, mut walk, mut mirrored) = (0, 0, 0);
    for step in 0..300 {
        // Views the title writes again between looks, most at another address: the index learns
        // of them only at the next look (`TitleViews::near`), and must find them there.
        for _ in 0..next() % 40 {
            write(next() % VIEWS as u64, &mut next);
        }
        // A few changes between looks, as several pumps' worth of streaming.
        for _ in 0..1 + next() % 4 {
            let k = (next() % PAGES as u64) as usize;
            let run = 1 + (next() % 4) as usize;
            let unmap = next() % 3 == 0;
            for page in k..(k + run).min(PAGES) {
                let offset = (next() % (2 * PAGES) as u64) as usize * PAGE;
                match unmap {
                    true => h.memory.unmapped(VA + page * PAGE, PAGE),
                    false => h.memory.mapped(VA + page * PAGE, PAGE, &pool, offset),
                }
            }
        }
        // What the full walk mirrors again.
        let views = heap.title_views.borrow();
        let expected: Vec<usize> = views
            .iter()
            .filter(|&(_, &(addr, len, was))| NativeHost::<Recording>::alias_range(addr, len).and_then(|_| h.alias_signature(addr, len)) != was)
            .map(|(i, _)| i)
            .collect();
        walk += views.len() as u64;
        drop(views);
        FOLLOW_VISITS.with(|v| v.set(0));
        h.follow_title_pages();
        visits += FOLLOW_VISITS.with(Cell::get);
        let got = FOLLOW_MIRRORED.with(|m| m.take());
        assert_eq!(got, expected, "step {step}");
        mirrored += got.len();
    }
    assert!(mirrored > 300, "{mirrored} views mirrored again");
    assert!(visits * 4 < walk, "the index tested {visits} views, a full walk {walk}");
}

/// A replaced span buffer is let go once the work submitted before it was replaced has finished,
/// however many submissions that takes: a count of submissions let it go (and its alias be
/// unmapped) while command buffers that read it were still queued (docs/hang-notes.md). A backend
/// that cannot tell keeps the count.
#[test]
fn a_replaced_span_waits_for_the_work_submitted_before_it() {
    for tracked in [true, false] {
        let h = NativeHost::new(Recording::default());
        if tracked {
            h.backend.work.set(Some((7, 0)));
        }
        const PAGE: usize = 65536;
        const VA: usize = 0x23_4560_0000;
        let pools: Vec<_> = (0..3).map(|i| PoolInfo {
            id: i + 11, base: 0x1000_4000 + i * 2 * PAGE, len: 2 * PAGE, memory_entry: None,
        }).collect();
        h.memory.mapped(VA, PAGE, &pools[0], PAGE);
        h.memory.mapped(VA + PAGE, PAGE, &pools[1], 0);
        let records = [0u32; 8];
        let start = records.as_ptr() as u64;
        let _heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        let at = (VA + PAGE - 8) as u64;
        (view[1], view[4], view[8], view[10], view[11]) = (1, 64, 1, at as u32, (at >> 32) as u32);
        crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &view, start);
        assert!(h.mirror(start).unwrap());
        let key = (VA, 2 * PAGE);
        let old = Rc::downgrade(&h.spans.borrow()[&key].buf);
        h.memory.mapped(VA + PAGE, PAGE, &pools[2], 0);
        // Many more submissions than the count while the earlier work has not finished.
        for _ in 0..2 * SPAN_GRACE {
            h.execute(&(), &[], &[], &[]).unwrap();
        }
        assert_eq!(old.upgrade().is_some(), tracked, "tracked {tracked}: kept while the earlier work runs");
        if tracked {
            h.backend.work.set(Some((9, 7)));
            h.execute(&(), &[], &[], &[]).unwrap();
            assert!(old.upgrade().is_none(), "let go once the work before it finished");
        }
    }
}

/// A released pool's buffer, and the pool's own mapping (`memory::let_go_of_pool`), are let go
/// once the work submitted before the host heard of the release has finished: a buffer over a
/// pool is reached by heap entries and the residency set, which retain nothing, so queued work
/// could write a pool the title had freed (docs/hang-notes.md). A backend that cannot tell lets go
/// at once, as before.
#[test]
fn a_released_pool_waits_for_the_work_submitted_before_it() {
    for tracked in [true, false] {
        let h = NativeHost::new(Recording::default());
        if tracked {
            h.backend.work.set(Some((7, 0)));
        }
        const VA: usize = 0x23_4570_0000;
        let pool = PoolInfo { id: 31 + tracked as usize, base: 0x1000_4000, len: 1 << 16, memory_entry: None };
        h.memory.pool_created(&pool);
        h.memory.mapped(VA, 1 << 16, &pool, 0);
        let buf = Rc::downgrade(&h.resolve(VA as u64, 64).unwrap().0);
        crate::native::memory::LET_GO.with(|l| l.borrow_mut().clear());
        h.memory.pool_released(&pool);
        for _ in 0..8 {
            h.execute(&(), &[], &[], &[]).unwrap();
        }
        let gone = crate::native::memory::LET_GO.with(|l| l.borrow().clone());
        if tracked {
            assert!(buf.upgrade().is_some(), "the buffer is kept while the earlier work runs");
            assert!(gone.is_empty(), "and the pool's mapping");
            h.backend.work.set(Some((9, 7)));
            h.execute(&(), &[], &[], &[]).unwrap();
        }
        assert!(buf.upgrade().is_none(), "tracked {tracked}: let go once the work before it finished");
        assert_eq!(crate::native::memory::LET_GO.with(|l| l.borrow().clone()), [pool.id]);
    }
}

#[test]
fn a_pool_goes_by_its_mark_or_at_once_without_one() {
    assert!(!pool_may_go(Some(5), |m| m <= 4));
    assert!(pool_may_go(Some(5), |m| m <= 5));
    assert!(pool_may_go(None, |_| unreachable!()));
}

#[test]
fn a_span_goes_by_its_mark_or_without_one_by_the_count() {
    assert!(!span_may_go(0, Some(5), 1000, |m| m <= 4));
    assert!(span_may_go(0, Some(5), 1, |m| m <= 5));
    assert!(!span_may_go(10, None, 10 + SPAN_GRACE - 1, |_| unreachable!()));
    assert!(span_may_go(10, None, 10 + SPAN_GRACE, |_| unreachable!()));
}

/// The cullers' buffer address includes dword 1's low 16 bits. The root SRV must point to
/// this table, and a later mirrored descriptor write must update it in place.
#[test]
fn view_addresses_bind_and_refresh_nonzero_buffer_high_words() {
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 16];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    let mut texture = [0u32; 14];
    (texture[0], texture[4], texture[6], texture[7], texture[9]) = (3, 64, 32, 1 | 1 << 16, 1);
    let mut image = [0u32; 16];
    (image[0], image[1], image[5]) = (28, 4, 1);
    crate::descriptor::create_placed_srv(std::ptr::null(), &texture, &image, start);
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[6], view[8], view[10], view[11]) = (1, 64, 1, 0x3450_0000, 0x12);
    crate::descriptor::create_placed_srv(std::ptr::null(), &buffer, &view, start + 32);
    let mut p = Prep {
        root: RootArgs::default(), ps_root: None, bufs: (0, 0), vertex: (0, 0),
        index: None, blit: (0, 0), indirect: None, count: None, heap: None,
        heap_all_stages: 0, heap_all_writes: false, heap_ranges: (0, 0),
        heap_ranges_complete: true, untracked_resources: false, root_cbv_reads: (0, 0),
    };
    let mut bufs = Vec::new();
    h.view_address_args(Some(&heap), &mut p, &mut bufs).unwrap();
    let table = heap.addresses.borrow().as_ref().unwrap().clone();
    assert_eq!(p.root.0, (table.ptr() as u64).to_le_bytes());
    assert!(Rc::ptr_eq(&bufs[0], &table.buf), "the submission retains the address table");
    // SAFETY: the table owns two 32-byte entries and no backend work reads or writes it.
    let words = || unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), 16).to_vec() };
    // #545's entries: the texture's address (placed at 0) and texture bit, size and array fields;
    // the buffer's address, stride and record count and dword 3 (`descriptors::buffer_words`).
    assert_eq!(words()[..8], [0, 0xC000_0001, 0x0007_C00F, 0x9000_0FAC, 0, 4 << 20, 0, 0]);
    assert_eq!(words()[8..], [0x3450_0000, 0x12, 256, 0x3101_6FAC, 0, 0, 0, 0]);
    view[11] = 0x23;
    h.memory.mapped(0x23_3450_0000, 65536, &PoolInfo {
        id: 1, base: 0x1000_0000, len: 65536, memory_entry: None,
    }, 0);
    crate::descriptor::create_placed_srv(std::ptr::null(), &buffer, &view, start + 32);
    assert!(h.mirror(start + 32).unwrap());
    assert_eq!(&words()[8..], [0x3450_0000, 0x23, 256, 0x3101_6FAC, 0, 0, 0, 0]);
    crate::descriptor::create_cbv(std::ptr::null(), &[0, 0, 256, 0], start + 32);
    assert!(h.mirror(start + 32).unwrap());
    // A null view reads all 0 (#545).
    assert_eq!(&words()[8..], [0; 8]);
}

/// A ray-tracing structure SRV (dimension 11, null resource) gets its `Location` in the view
/// address table (#54); a null `Location` reads all 0.
#[test]
fn an_acceleration_structure_view_has_its_location_in_the_view_addresses() {
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
    let mut srv = [0u32; 10];
    (srv[1], srv[4], srv[5]) = (11, 0x8e48_0100, 0x1234_000a);
    crate::descriptor::create_srv(std::ptr::null(), std::ptr::null_mut(), &srv, start);
    let mut p = Prep {
        root: RootArgs::default(), ps_root: None, bufs: (0, 0), vertex: (0, 0),
        index: None, blit: (0, 0), indirect: None, count: None, heap: None,
        heap_all_stages: 0, heap_all_writes: false, heap_ranges: (0, 0),
        heap_ranges_complete: true, untracked_resources: false, root_cbv_reads: (0, 0),
    };
    let mut bufs = Vec::new();
    h.view_address_args(Some(&heap), &mut p, &mut bufs).unwrap();
    let table = heap.addresses.borrow().as_ref().unwrap().clone();
    // SAFETY: the table owns one 32-byte entry and no backend work reads or writes it.
    let words = || unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), 8).to_vec() };
    // Dword 1 keeps address bits 32-47: the 0x1234 above bit 48 is dropped.
    assert_eq!(words(), [0x8e48_0100, 0x0000_000a, u32::MAX, 0x3101_6FAC, 0, 0, 0, 0]);
    srv[4] = 0;
    srv[5] = 0;
    crate::descriptor::create_srv(std::ptr::null(), std::ptr::null_mut(), &srv, start);
    assert!(h.mirror(start).unwrap());
    assert_eq!(words(), [0; 8]);
}

/// Native registrations accept opaque keys, including placed hashes, not just Resource objects.
/// Preparing the address table walks even entries outside the dispatch's bound root tables.
#[test]
fn view_addresses_never_dereference_native_resource_keys() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, 64, 32, 1 | 1 << 16, 1);
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    let mut placed = [0u32; 16];
    placed[..10].copy_from_slice(&srv);
    // An image entry (#545): the view's address (placed at 0 here), then its texture bit in
    // dword 1 with the address's high bits, its size and array fields.
    let image = |at: u64, unordered: bool| {
        [at as u32, ((at >> 32) as u32 & 0x7FFF) << 1 | 1 | 3 << 30, 0x0007_C00F, 0x9000_0FAC, 0, u32::from(unordered) | 4 << 20, 0, 0]
    };
    let image_words = image(0, false);
    let pso = Rc::new(ComputePso {
        pso: (), threads: [1; 3],
        binding: Some(Binding { view_addresses: true, ..Binding::default() }),
    });
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&pso);
    list.dispatch(1, 1, 1).unwrap();

    for key in [0x4EA9_0000, super::super::textures::placed_key(0x1234_0000, &resource)] {
        assert!(!crate::resource::is_resource(key as _));
        h.register_texture(key, &Rc::new(11));
        for desc in [Some(srv), None] {
            for view in [View::Shader(key, desc), View::Unordered(key, 0, desc)] {
                // Force the initial heap walk through dispatch preparation, before any mirror.
                *heap.addresses.borrow_mut() = None;
                crate::descriptor::record(start, view.clone());
                let mut prep_arena = arena::PrepArena::default();
                let mut pass_slabs = arena::PassSlabs::default();
                let prepared = h.prep(&list.cmds[0], &mut prep_arena, &mut pass_slabs, &mut descriptor_batch::Check::default()).unwrap();
                let table = heap.addresses.borrow().as_ref().unwrap().clone();
                assert_eq!(prepared.root.0, (table.ptr() as u64).to_le_bytes());
                // SAFETY: the CPU backend owns eight initialized dwords; no GPU work is run.
                let words = || unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), 8).to_vec() };
                assert_eq!(words(), [0; 8], "an opaque key has no Resource description");
                crate::descriptor::record(start, View::Placed(false, resource, placed));
                let _ = h.mirror(start); // No native texture registered for this placed record.
                assert_eq!(words(), image_words, "placed records supply their own description");
                crate::descriptor::record(start, view);
                let _ = h.mirror(start);
                assert_eq!(words(), [0; 8], "mirrored writes use the same guard");
            }
        }
        h.forget_resource(key);
        assert_eq!(h.address_words(Some(&View::Shader(key, None))), [0; 8], "stale record");
        h.register_buffer(key, 0x23_3450_0000, 256);
        for view in [View::Shader(key, None), View::Unordered(key, 0, None)] {
            assert_eq!(h.address_words(Some(&view)), [0x3450_0000, 0x23, 256, 0x3101_6FAC, 0, 0, 0, 0]);
        }
        h.forget_resource(key);
        crate::descriptor::forget(key);
    }
    // Real objects still supply their title size (not the possibly downscaled host texture).
    let pixels = [0u32; 64 * 32];
    let object = crate::resource::test_texture_at(pixels.as_ptr() as u64, (64, 32), 1, 28, 0, 0);
    assert!(crate::resource::is_resource(object));
    let at = pixels.as_ptr() as u64;
    assert_eq!(h.address_words(Some(&View::Shader(object as usize, Some(srv)))), image(at, false));
    assert_eq!(h.address_words(Some(&View::Unordered(object as usize, 0, None))), image(at, true));
    let release: extern "system" fn(crate::object::This) -> u32 = crate::object::slot(object, 0x10);
    assert_eq!(release(object), 0);
}

/// Exercise upstream's covered-placement and byte-budget ownership on the CPU. The heap
/// protects a sampled copy until its entry is replaced; eviction drops the last host Rc.
#[test]
fn covered_and_budget_eviction_drop_unshown_copies() {
    use crate::native::title::Title;
    use baremetal_formats::texture::Swizzle;
    let mut t = Title::new(Recording::default(), Default::default());
    t.covered_clear = false; // Pin upstream's wait; the default clearing path is tested below.
    let memory = vec![0x44u32; 16384];
    let base = memory.as_ptr() as usize;
    let pool = PoolInfo { id: 1, base, len: memory.len() * 4, memory_entry: None };
    t.host.memory.mapped(base, pool.len, &pool, 0);
    let mut placed = |at: usize, size: u32| {
        let address = (base + at) as u64;
        let object = crate::resource::test_texture_at(address, (size.into(), size), 1, 28, Swizzle::LINEAR.0, 0);
        let words = crate::resource::texture_desc(object).unwrap();
        let info = crate::resource::placed_info(address, &words).unwrap();
        let key = super::super::textures::placed_key(address, &words);
        t.texture_placed(address, key, 1, info.size);
        t.texture_created(key, info);
        assert!(t.realize(key));
        key
    };
    let covered = placed(0, 32);
    let idle = placed(0x4000, 16);
    let covered_weak = Rc::downgrade(&t.host.texture_at(covered).unwrap());
    let idle_weak = Rc::downgrade(&t.host.texture_at(idle).unwrap());
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
    crate::descriptor::create_srv(std::ptr::null(), covered as _, std::ptr::null(), start);
    assert!(t.host.mirror(start).unwrap());
    // A placement at a different start covers the sampled copy.
    t.texture_placed((base + 0x800) as u64, 123, 1, 1024);
    assert!(t.covered.contains_key(&covered));
    assert!(t.unloaded.contains(&covered) && !t.texture_watched(covered));
    t.sync_dirty();
    assert!(!t.unloaded.contains(&covered) && t.texture_watched(covered));
    assert_eq!(t.uploads_of(covered), 1);
    assert!(covered_weak.upgrade().is_some() && heap.shows_texture(covered));
    crate::descriptor::create_srv(std::ptr::null(), idle as _, std::ptr::null(), start);
    assert!(t.host.mirror(start).unwrap());
    t.sync_dirty();
    assert!(covered_weak.upgrade().is_none(), "covered eviction drops the copy");
    assert!(!heap.shows_texture(covered) && t.host.is_evicted(covered));
    assert!(t.pending.contains_key(&covered));
    let bytes = t.budget.live;
    t.set_texture_budget(1);
    t.keep_to_budget();
    assert!(idle_weak.upgrade().is_some(), "a shown copy stays over budget");
    // A null buffer replaces the last texture entry.
    crate::descriptor::record(start, crate::descriptor::View::Constant(0, 0));
    assert!(t.host.mirror(start).unwrap());
    for _ in 0..=super::super::textures::RECHECK { t.keep_to_budget(); }
    assert!(idle_weak.upgrade().is_none(), "budget eviction drops the copy");
    assert!(bytes > 0 && t.budget.live == 0);
    assert!(!heap.shows_texture(idle) && t.host.is_evicted(idle));
    assert_eq!(heap.heap.borrow()[&0].1, 0);
}

/// Synthetic title memory and descriptors; Recording never asks for a Metal device.
pub(in crate::native) struct CoveredCopies {
    pub(in crate::native) title: crate::native::title::Title<Recording>,
    memory: Vec<u32>,
    records: [u32; 8],
}

impl CoveredCopies {
    pub(in crate::native) fn new() -> Self {
        let mut title = crate::native::title::Title::new(Recording::default(), Default::default());
        // The clearing path under test, whatever the environment says.
        title.covered_clear = true;
        let memory = vec![0x44u32; 16384];
        let base = memory.as_ptr() as usize;
        let pool = PoolInfo { id: 1, base, len: memory.len() * 4, memory_entry: None };
        title.host.memory.mapped(base, pool.len, &pool, 0);
        Self { title, memory, records: [0; 8] }
    }

    pub(in crate::native) fn place(&mut self, at: usize, size: u32) -> usize {
        use crate::native::textures::{TextureInfo, placed_key};
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let address = self.memory.as_ptr() as u64 + at as u64;
        let key = placed_key(address, &[size; 14]);
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: size, height: size, depth: 1,
            mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        let info = TextureInfo {
            dimension: Dimension::Tex2d, format: 28, width: size, height: size,
            depth_or_layers: 1, flags: 0, size: layout.size as usize, layout,
            memory: address as *const u8,
        };
        self.title.placed_view(address, key, 1, info, true);
        assert!(self.title.host.knows(key));
        key
    }

    pub(in crate::native) fn show(&mut self, key: usize) -> Rc<NativeHeap<Recording>> {
        let start = self.records.as_ptr() as u64;
        let heap = self.title.host.heap(HeapKind::Resource, start, 1).unwrap();
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, start);
        assert!(self.title.host.mirror(start).unwrap());
        heap
    }

    fn list(heap: &Rc<NativeHeap<Recording>>) -> NativeList<Recording> {
        let mut list = NativeList::default();
        let pso = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None });
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        list
    }
}

impl Drop for CoveredCopies {
    fn drop(&mut self) {
        let keys: Vec<_> = self.title.placed.values().map(|&(k, _)| k).collect();
        for key in keys {
            self.title.host.release_resource(key);
            self.title.texture_released(key);
            crate::descriptor::forget(key);
        }
    }
}

#[test]
fn covered_clear_keeps_stale_records_null_until_a_title_placement() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let weak = Rc::downgrade(&f.title.host.texture_at(old).unwrap());
    let record = f.records;
    let new = f.place(0x800, 16);
    // Both retry caches must be discarded, including a pending attempt on a shown entry.
    heap.pending_mirror.borrow_mut().insert(0, ([7; 12], 0, 0));
    heap.typed_pending.borrow_mut().set(0, true, true);
    f.title.sync_dirty();
    assert!(weak.upgrade().is_none());
    assert_eq!(heap.heap.borrow()[&0], (0, 0));
    assert!(!heap.shows_texture(old));
    assert!(heap.mirrored.borrow().is_empty() && heap.pending_mirror.borrow().is_empty());
    assert!(!heap.typed_pending.borrow().has_explicit());
    assert!(f.title.host.is_covered(old) && !f.title.host.is_evicted(old));
    assert!(f.title.pending.contains_key(&old));
    let bytes = f.title.budget.live;
    // Rebinding and internal realization are not the title's doing: nothing comes back.
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let list = CoveredCopies::list(&heap);
    for _ in 0..3 {
        f.title.host.remirror_tables(&roots, None);
        assert!(f.title.host.take_wanted().is_empty());
        assert!(!f.title.realize(old));
        let named = f.title.keep_named(std::iter::once(&list));
        f.title.sync_dirty();
        f.title.let_named_go(named);
        assert_eq!(heap.heap.borrow()[&0], (0, 0));
        assert!(!heap.shows_texture(old) && f.title.host.knows(new));
        assert_eq!(f.title.budget.live, bytes);
        assert_eq!(f.title.covered_history.ping_pong, 0);
    }
    // Even a fresh slot holding the same stale record mirrors as null without a request.
    let copied = record;
    let copy_at = copied.as_ptr() as u64;
    let copy_heap = f.title.host.heap(HeapKind::Resource, copy_at, 1).unwrap();
    copy_heap.typed_pending.borrow_mut().set(0, true, true);
    copy_heap.pending_mirror.borrow_mut().insert(0, ([7; 12], 0, 0));
    assert!(f.title.host.mirror(copy_at).unwrap());
    assert_eq!(copy_heap.heap.borrow()[&0], (0, 0));
    assert!(!copy_heap.typed_pending.borrow().has_explicit());
    assert!(copy_heap.pending_mirror.borrow().is_empty());
    assert!(f.title.host.take_wanted().is_empty());
    assert_eq!(f.place(0, 32), old); // An explicit title placement can revive it.
    f.title.host.remirror_tables(&roots, None);
    f.title.sync_dirty();
    assert!(heap.shows_texture(old));
    assert_eq!(heap.heap.borrow()[&0].1, u32::MAX);
    assert_eq!(f.title.uploads_of(old), 1);
    assert_eq!(f.records, record, "the title never rewrote its record");
    assert_eq!(f.title.covered_history.ping_pong, 1);
}

/// The title copies the record of a view whose copy was given up as covered (`CopyDescriptors`
/// into the heap its shaders index): the view is in use, so its copy is made again, its entries
/// show it again, and the placement that covered it never clears it again. (Left null, every
/// material that samples such a view drew black: the walls' and the clothes' colour.)
#[test]
fn covered_clear_makes_a_copy_again_when_the_title_copies_its_record() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let new = f.place(0x800, 16);
    f.title.sync_dirty();
    assert!(f.title.host.is_covered(old) && !heap.shows_texture(old));
    let info = f.title.pending[&old].clone();
    f.title.placed_view(info.memory as u64, old, 1, info, false);
    assert!(f.title.host.knows(old) && !f.title.host.is_covered(old), "made again");
    assert!(f.title.host.knows(new), "beside the placement that covered it");
    f.title.host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
    f.title.sync_dirty();
    assert!(heap.shows_texture(old), "its entry shows it again");
    assert_eq!(f.title.uploads_of(old), 1, "filled from title memory again");
    assert_eq!((f.title.covered_history.copied, f.title.covered_history.ping_pong), (1, 0));
    // The same placement over it again does not cover it: the pair is exempt.
    for _ in 0..3 {
        assert_eq!(f.place(0x800, 16), new);
        f.title.sync_dirty();
        assert!(f.title.covered.is_empty() && f.title.host.knows(old) && heap.shows_texture(old));
    }
    assert_eq!(f.title.covered_history.copied, 1);
}

/// A copy of the record seen while the covered copy is still resident (named by work in flight)
/// keeps it: it is never given up, and no entry is cleared.
#[test]
fn covered_clear_keeps_a_copy_whose_record_the_title_copies_first() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));
    assert!(f.title.copied_while_covered(old));
    assert!(!f.title.copied_while_covered(old), "once");
    f.title.sync_dirty();
    assert!(f.title.host.knows(old) && heap.shows_texture(old));
    assert_eq!(f.title.covered_history.copied, 1);
    // With the switch off the copy waits for its entries as before; a copy of the record is no news.
    let mut f = CoveredCopies::new();
    f.title.covered_clear = false;
    let old = f.place(0, 32);
    f.place(0x800, 16);
    assert!(!f.title.copied_while_covered(old) && f.title.covered.contains_key(&old));
}

/// The title places a covered view again before its copy is given up (both views are placed
/// every frame): neither is ever cleared, and neither covers the other from then on.
#[test]
fn covered_clear_exempts_views_the_title_keeps_placing_before_either_is_cleared() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let new = f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));
    assert_eq!(f.place(0, 32), old);
    assert!(f.title.covered.is_empty(), "the pair is exempt: the newer view is not covered in turn");
    for _ in 0..3 {
        f.title.sync_dirty();
        assert!(f.title.host.knows(old) && f.title.host.knows(new) && heap.shows_texture(old));
        f.place(0x800, 16);
        f.place(0, 32);
        assert!(f.title.covered.is_empty());
    }
    assert_eq!((f.title.covered_history.copied, f.title.covered_history.ping_pong), (1, 0));
}

#[test]
fn covered_clear_keeps_copies_named_by_submissions_in_flight() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    f.place(0x800, 16);
    assert!(f.title.names_wanted(), "covered copies require names even with the budget off");
    let list = CoveredCopies::list(&heap);
    let first = f.title.keep_named(std::iter::once(&list));
    let second = f.title.keep_named(std::iter::once(&list));
    assert!(first.contains(&old) && second.contains(&old));
    f.title.sync_dirty();
    assert!(heap.shows_texture(old) && f.title.host.knows(old));
    f.title.let_named_go(first);
    f.title.sync_dirty();
    assert!(heap.shows_texture(old) && f.title.host.knows(old));
    f.title.let_named_go(second);
    f.title.sync_dirty();
    assert!(!f.title.host.knows(old));
    assert_eq!(heap.heap.borrow()[&0], (0, 0));
}

#[cfg(target_os = "macos")]
#[test]
fn frame_names_reuse_keeps_the_first_scan_pinned_until_handoff() {
    use super::super::textures::names::Mode;

    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let list = CoveredCopies::list(&heap);
    let t = &mut f.title;
    let first = t.names_for_frame(1, Mode::On, |t| t.host.resources_named(std::iter::once(&list)));
    assert!(first.contains(&old));
    t.finish_submission_names(first);

    t.budget.serial += 1;
    let second = t.names_for_frame(1, Mode::On, |_| panic!("same frame rescanned"));
    // With `BAREMETAL_BAKE_SCAN_FAST` (on by default) a reused frame returns no names; `=0` pins them again.
    if super::super::textures::bake::scan_fast_mode() == super::super::textures::bake::FastMode::On {
        assert!(second.is_empty());
    } else {
        assert!(second.contains(&old));
        assert_eq!(t.textures[&old].used, t.budget.serial);
    }
    assert_eq!(t.name_pins(old), 1);
    t.finish_submission_names(second);
    assert_eq!(t.name_pins(old), 0);
    let next = t.names_for_frame(2, Mode::On, |_| Default::default());
    assert!(next.is_empty(), "new frame replaced the cached set");
    t.finish_submission_names(next);
}

#[cfg(target_os = "macos")]
#[test]
fn frame_names_rescan_after_a_give_up_even_if_the_texture_is_back() {
    use super::super::textures::names::Mode;

    let mut f = CoveredCopies::new();
    let key = f.place(0, 32);
    let t = &mut f.title;
    let first = t.names_for_frame(1, Mode::On, |_| Default::default());
    t.finish_submission_names(first);
    t.set_texture_budget(1);
    t.keep_to_budget();
    assert!(t.host.is_evicted(key));
    assert!(t.realize(key));
    assert!(!t.host.any_evicted());
    let second = t.names_for_frame(1, Mode::On, |_| [key].into_iter().collect());
    assert_eq!(second, [key].into_iter().collect());
    t.finish_submission_names(second);
}

#[cfg(target_os = "macos")]
#[test]
fn cached_frame_names_defer_reclamation_of_newly_named_textures() {
    use super::super::textures::names::Mode;

    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let idle = f.place(0x4000, 16);
    f.place(0x800, 16);
    let list = CoveredCopies::list(&heap);
    let t = &mut f.title;
    let first = t.names_for_frame(1, Mode::On, |_| Default::default());
    t.finish_submission_names(first);
    let second = t.names_for_frame(1, Mode::Verify, |t| {
        let full = t.host.resources_named(std::iter::once(&list));
        assert!(full.contains(&old));
        full
    });
    assert!(second.is_empty(), "verify still uses the cached names");
    t.set_texture_budget(1);
    t.keep_to_budget();
    t.give_up_covered();
    assert!(t.host.knows(idle) && heap.shows_texture(old));
    t.finish_submission_names(second);

    // The deferred budget check forces a full scan in the same frame.
    let third = t.names_for_frame(1, Mode::On, |t| t.host.resources_named(std::iter::once(&list)));
    assert!(third.contains(&old));
    t.keep_to_budget();
    t.give_up_covered();
    assert!(!t.host.knows(idle) && heap.shows_texture(old));
    t.finish_submission_names(third);
    t.give_up_covered();
    assert!(!f.title.host.knows(old));
}

#[test]
fn covered_clear_keeps_a_copy_held_by_a_recorded_list() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let new = f.place(0x800, 16);
    let mut list = NativeList::<Recording>::default();
    list.copy_texture_region(
        &f.title.host.texture_at(old).unwrap(), 0, 0, [0; 3], [1; 3],
        &f.title.host.texture_at(new).unwrap(), 0, 0, [0; 3],
    );
    f.title.sync_dirty();
    assert!(f.title.host.knows(old) && heap.shows_texture(old));
    drop(list);
    f.title.sync_dirty();
    assert!(!f.title.host.knows(old));
    assert_eq!(heap.heap.borrow()[&0], (0, 0));
}

#[test]
fn covered_clear_reverse_displacement_keeps_both_copies() {
    let mut f = CoveredCopies::new();
    let old = f.place(0, 32);
    let heap = f.show(old);
    let new = f.place(0x800, 16);
    f.title.sync_dirty();
    assert!(f.title.host.is_covered(old));
    assert!(!f.title.realize(old));
    assert_eq!(f.title.covered_history.ping_pong, 0);
    assert_eq!(f.place(0, 32), old);
    assert_eq!(f.title.covered_history.ping_pong, 1);
    // Explicit placements in both directions must preserve the exemption as well.
    for _ in 0..3 {
        f.place(0x800, 16);
        f.place(0, 32);
        f.title.sync_dirty();
        assert!(f.title.host.knows(old) && f.title.host.knows(new));
        assert!(f.title.covered.is_empty());
    }
    f.title.host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
    assert!(heap.shows_texture(old));
    assert_eq!(f.title.covered_history.ping_pong, 1);
}

#[test]
fn covered_clear_switch_off_preserves_the_shown_copy() {
    let mut f = CoveredCopies::new();
    f.title.covered_clear = false;
    let old = f.place(0, 32);
    let heap = f.show(old);
    f.place(0x800, 16);
    f.title.sync_dirty();
    assert!(f.title.host.knows(old) && heap.shows_texture(old));
    assert_eq!(f.title.host.cleared(), 0);
    assert!(heap.mirrored.borrow().contains_key(&0));
    crate::descriptor::record(f.records.as_ptr() as u64, crate::descriptor::View::Constant(0, 0));
    assert!(f.title.host.mirror(f.records.as_ptr() as u64).unwrap());
    f.title.sync_dirty();
    assert!(f.title.host.is_evicted(old));
}

#[test]
fn covered_clear_keeps_gpu_written_and_unordered_copies() {
    for unordered in [false, true] {
        let mut f = CoveredCopies::new();
        let old = f.place(0, 32);
        let heap = f.show(old);
        f.place(0x800, 16);
        assert!(f.title.covered.contains_key(&old));
        if unordered {
            let mut uav = [0u32; 10];
            (uav[0], uav[1]) = (28, 4);
            crate::descriptor::record(f.records.as_ptr() as u64, crate::descriptor::View::Unordered(old, 0, Some(uav)));
            assert!(f.title.host.mirror(f.records.as_ptr() as u64).unwrap());
        } else {
            f.title.gpu_written(old);
        }
        f.title.sync_dirty();
        assert!(f.title.host.knows(old) && heap.shows_texture(old));
        assert_eq!(f.title.host.cleared(), 0);
    }
}

#[test]
fn covered_clear_reads_the_environment_switch() {
    let title = crate::native::title::Title::new(Recording::default(), Default::default());
    assert_eq!(title.covered_clear, std::env::var("BAREMETAL_COVERED_CLEAR").as_deref() != Ok("0"), "on unless turned off");
}

#[cfg(target_os = "macos")]
fn guest_test_heap(records: &mut [[u32; 8]]) -> (NativeHost<Recording>, Rc<NativeHeap<Recording>>) {
    let mut host = NativeHost::new(Recording::default());
    host.guest_mode = PrepMode::On;
    host.memory.mapped(0x7000_0000, 65536, &PoolInfo {
        id: 1, base: 0x3000_0000, len: 65536, memory_entry: None,
    }, 0);
    host.backend.accept_guest.set(true);
    let heap = host.heap(HeapKind::Resource, records.as_mut_ptr() as u64, records.len()).unwrap();
    (host, heap)
}

/// A stand-in for the Metal translation kernel: its rule over the staged table and the pairs in
/// `heap`. A refused slot gets an empty entry and is returned, as the kernel's feedback is.
fn guest_kernel(heap: &Heap, entries: &[GuestEntry], table: &[u32], first: u32) -> Vec<(u32, GuestSlot)> {
    use baremetal_backend::guest_descriptor::{check_vsharp, table_page};
    let mut rejected = Vec::new();
    for entry in entries {
        let v = std::array::from_fn(|i| u32::from_le_bytes(entry.slot[16 + 4 * i..20 + 4 * i].try_into().unwrap()));
        let base = |pair: u32| {
            let (p, n) = heap.borrow().get(&(pair as usize)).copied().unwrap_or_default();
            (p as u64, u64::from(n))
        };
        let got = check_vsharp(v, first, first + addr::RESERVED as u32, |a| table_page(table, first, a), base);
        let (p, n) = got.map_or((0, 0), |(gpu, size)| (gpu as usize, size as u32));
        heap.borrow_mut().insert(entry.index as usize, (p, n));
        if got.is_err() {
            rejected.push((entry.index, entry.slot));
        }
    }
    rejected
}

/// Slot 0 of a guest heap over pool 1 (0x7000_0000) and pool 2 right after it (0x7001_0000),
/// translated by [`guest_kernel`].
#[cfg(target_os = "macos")]
fn two_pool_guest_heap(records: &mut [[u32; 8]]) -> (NativeHost<Recording>, Rc<NativeHeap<Recording>>) {
    let (host, heap) = guest_test_heap(records);
    host.memory.mapped(0x7001_0000, 65536, &PoolInfo {
        id: 2, base: 0x5000_0000, len: 65536, memory_entry: None,
    }, 0);
    host.backend.kernel.set(true);
    (host, heap)
}

#[cfg(target_os = "macos")]
#[test]
fn a_ring_slot_rewritten_each_frame_is_never_null() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (host, heap) = two_pool_guest_heap(&mut records);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let null_frames: Vec<u64> = (0..3u64)
        .filter(|frame| {
            // A view over both pools, another one each frame; the kernel refuses it (mixed
            // pairs), and its feedback of frame N arrives in frame N + 1.
            record_with_guest(heap.start, guest_test_view(0x7000_ffe0 - 8 * frame), true);
            host.remirror_tables(&roots, None);
            host.translate_guests();
            let (address, size) = heap.heap.borrow().get(&0).copied().unwrap_or_default();
            address == 0 || size != 64
        })
        .collect();
    assert_eq!(null_frames, [], "frames whose submission saw slot 0 null");
}

#[cfg(target_os = "macos")]
#[test]
fn a_view_over_two_pools_is_mirrored_by_the_cpu_before_its_submission() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (host, heap) = two_pool_guest_heap(&mut records);
    record_with_guest(heap.start, guest_test_view(0x7000_0100), true);
    record_with_guest(heap.start + 32, guest_test_view(0x7000_ffe0), true);
    host.remirror_tables(&[Some(Root::Table(heap.clone(), 0)), Some(Root::Table(heap.clone(), 1))], None);
    host.translate_guests();
    assert_eq!(guest_indices(&host), [(vec![0], 4, false)], "only the view in one pool goes to the GPU");
    assert_eq!(heap.heap.borrow()[&0], (0x3000_0100, 64));
    assert_eq!(heap.heap.borrow()[&1].1, 64, "the CPU mirrored the other in the same call");
    assert!(heap.mirrored.borrow().contains_key(&1));
    assert!(host.backend.guest_feedback.borrow().as_ref().is_none_or(Vec::is_empty));
}

#[cfg(target_os = "macos")]
#[test]
fn a_job_staged_before_a_pair_epoch_change_resolves_with_the_old_pairs() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (host, heap) = guest_test_heap(&mut records);
    host.backend.kernel.set(true);
    host.backend.kernel_late.set(true);
    // Submitted work has not finished.
    host.backend.work.set(Some((1, 0)));
    let roots = [Some(Root::Table(heap.clone(), 0)), Some(Root::Table(heap.clone(), 1))];
    record_with_guest(heap.start, guest_test_view(0x7000_0100), true);
    host.remirror_tables(&roots, None);
    host.translate_guests();

    // Before the GPU runs that job, pool 1 goes and pool 2 comes; a job of the new epoch.
    host.memory.pool_released(&PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None });
    host.forget_released();
    host.memory.mapped(0x7100_0000, 65536, &PoolInfo {
        id: 2, base: 0x5000_0000, len: 65536, memory_entry: None,
    }, 0);
    record_with_guest(heap.start + 32, guest_test_view(0x7100_0100), true);
    host.remirror_tables(&roots, None);
    host.translate_guests();
    host.backend.run_guest_jobs(&heap.heap);
    let entry = |i| heap.heap.borrow().get(&i).copied().unwrap_or_default();
    assert_eq!(entry(1), (0x5000_0100, 64));
    // The first job's view is in the released pool: its old pair or an empty entry, never pool 2.
    assert!(entry(0).0 < 0x5000_0000 || entry(0).0 >= 0x5001_0000, "slot 0 resolved into pool 2: {:#x?}", entry(0));

    // Once that work is done, a further pool may take the freed pair.
    host.backend.work.set(Some((2, 2)));
    let pairs = host.contract.borrow().pairs.keys.len();
    host.memory.mapped(0x7200_0000, 65536, &PoolInfo {
        id: 3, base: 0x6000_0000, len: 65536, memory_entry: None,
    }, 0);
    record_with_guest(heap.start + 64, guest_test_view(0x7200_0100), true);
    host.remirror_tables(&[Some(Root::Table(heap.clone(), 2))], None);
    host.translate_guests();
    assert_eq!(host.contract.borrow().pairs.keys.len(), pairs);
}

#[cfg(target_os = "macos")]
fn guest_test_view(addr: u64) -> crate::descriptor::View {
    let mut res = [0; 14];
    res[0] = 1;
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[6], desc[8]) = (39, 1, 16, 1);
    (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
    crate::descriptor::View::Placed(false, res, desc)
}

#[cfg(target_os = "macos")]
#[test]
fn guest_buffer_slot_is_not_mirrored() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (mut host, heap) = guest_test_heap(&mut records);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let view = guest_test_view(0x7000_0100);
    host.guest_mode = PrepMode::Off;
    record_with_guest(heap.start, view.clone(), false);
    host.remirror_tables(&roots, None);
    assert!(heap.mirrored.borrow().contains_key(&0));
    assert!(heap.title_views.borrow().contains_key(&0));

    host.guest_mode = PrepMode::On;
    record_with_guest(heap.start, view.clone(), true);
    let before = host.backend.writes.get();
    host.remirror_tables(&roots, None);
    assert_eq!(host.backend.writes.get(), before + 1, "only the old CPU entry is cleared");
    host.remirror_tables(&roots, None);
    assert_eq!(host.backend.writes.get(), before + 1);
    assert!(!heap.mirrored.borrow().contains_key(&0));
    assert!(!heap.title_views.borrow().contains_key(&0));

    host.translate_guests();
    assert_eq!(guest_indices(&host), [(vec![0], 4, false)]);
    assert_eq!(heap.pairs.get().1, 2);
    assert!(!heap.mirrored.borrow().contains_key(&0));

    // Rejected work returns next submission. It is mirrored once, and an identical rewrite
    // stays a CPU fallback. Changing the bytes makes the GPU eligible again.
    let slot = host.guest_slot(&heap, 0, true).unwrap();
    *host.backend.guest_feedback.borrow_mut() = Some(vec![(0, slot)]);
    host.remirror_tables(&roots, None);
    host.translate_guests();
    assert!(heap.mirrored.borrow().contains_key(&0));
    record_with_guest(heap.start, view, true);
    assert!(host.mirror(heap.start).unwrap());
    assert!(heap.mirrored.borrow().contains_key(&0));
    record_with_guest(heap.start, guest_test_view(0x7000_0200), true);
    assert!(host.mirror(heap.start).unwrap());
    assert!(!heap.mirrored.borrow().contains_key(&0));

    // A duplicate completion for the old slot can arrive while the new view is in flight.
    *host.backend.guest_feedback.borrow_mut() = Some(vec![(0, slot)]);
    host.translate_guests();
    assert!(!heap.mirrored.borrow().contains_key(&0));

    host.backend.accept_guest.set(false);
    record_with_guest(heap.start, guest_test_view(0x7000_0300), true);
    assert!(host.mirror(heap.start).unwrap());
    host.translate_guests();
    assert_eq!(heap.heap.borrow()[&0], (0x3000_0300, 64));
    assert!(heap.mirrored.borrow().contains_key(&0));
}

#[cfg(target_os = "macos")]
#[test]
fn half_copied_slot_falls_back_to_mirror() {
    use crate::descriptor::record_with_guest;
    for quick in [false, true] {
        let mut records = [[0; 8]; 2];
        let (mut host, heap) = guest_test_heap(&mut records);
        host.fast_buffers = quick;
        record_with_guest(heap.start, guest_test_view(0x7000_0100), true);
        record_with_guest(heap.start + 32, guest_test_view(0x7000_0200), true);
        assert!(host.mirror(heap.start + 32).unwrap());
        assert!(!heap.mirrored.borrow().contains_key(&1));
        let prefix = <[u32; 4]>::try_from(&records[0][..4]).unwrap();
        records[1][..4].copy_from_slice(&prefix);
        assert_ne!(records[0][4..], records[1][4..]);

        host.remirror_tables(&[Some(Root::Table(heap.clone(), 1))], None);
        assert_eq!(heap.heap.borrow()[&1], (0x3000_0100, 64));
        assert!(heap.mirrored.borrow().contains_key(&1));
        assert_eq!(heap.mirrored.borrow().get(&1).unwrap().record, record_at(heap.start));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn image_over_guest_slot_drops_old_stamp() {
    use crate::descriptor::{View, record_with_guest};
    let mut records = [[0; 8]; 2];
    let (host, heap) = guest_test_heap(&mut records);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let key = 0x501;
    host.register_texture(key, &Rc::new(3));
    record_with_guest(heap.start, View::Shader(key, None), true);
    host.remirror_tables(&roots, None);
    assert!(heap.mirrored.borrow().contains_key(&0));
    assert!(heap.shows_texture(key));

    record_with_guest(heap.start, guest_test_view(0x7000_0100), true);
    host.remirror_tables(&roots, None);
    assert!(!heap.mirrored.borrow().contains_key(&0));
    assert!(!heap.shows_texture(key));

    // Reusing the old image record must restore the image, even though its old stamp was current.
    record_with_guest(heap.start, View::Shader(key, None), true);
    host.remirror_tables(&roots, None);
    assert!(heap.shows_texture(key));
    assert_eq!(heap.mirrored.borrow().get(&0).unwrap().record, record_at(heap.start));
    assert_eq!(&records[0][3..], &[0; 5]);
}

#[cfg(target_os = "macos")]
#[test]
fn guest_to_cpu_view_skips_redundant_clear_while_zero_clears() {
    use crate::descriptor::{View, record_with_guest};
    let mut records = [[0; 8]; 2];
    let (host, heap) = guest_test_heap(&mut records);
    host.backend.capture_details.set(true);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let key = 0x502;
    host.register_texture(key, &Rc::new(3));

    // Populate slot 0 and slot 1 as active guest slots.
    record_with_guest(heap.start, guest_test_view(0x7000_0100), true);
    record_with_guest(heap.start + 32, guest_test_view(0x7000_0200), true);
    host.remirror_tables(&roots, None);
    host.translate_guests();

    // Overwrite slot 0 with a texture view: no redundant Clear before writing the texture entry.
    let before = host.backend.writes.get();
    record_with_guest(heap.start, View::Shader(key, None), true);
    host.remirror_tables(&roots, None);
    assert_eq!(host.backend.writes.get(), before + 1);
    assert!(heap.shows_texture(key));

    // Overwrite slot 1 with zeros: must issue Clear to drop the stale GPU entry.
    // SAFETY: `heap.start + 32` is slot 1 inside `records`.
    unsafe { ((heap.start + 32) as *mut [u32; 8]).write_volatile([0; 8]) };
    host.remirror_tables(&roots, None);
    assert_eq!(
        host.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, 1)],
        EntryDetail::Clear
    );
    drop(records);
}

#[cfg(target_os = "macos")]
#[test]
fn guest_verification_keeps_cpu_entries_and_tracks_pool_changes() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (mut host, heap) = guest_test_heap(&mut records);
    host.guest_mode = PrepMode::Verify;
    // This dirty descriptor was written outside the bound table.
    record_with_guest(heap.start + 3 * 32, guest_test_view(0x7000_0100), true);
    assert!(host.mirror(heap.start + 3 * 32).unwrap());
    host.translate_guests();
    assert_eq!(heap.heap.borrow()[&3], (0x3000_0100, 64));
    assert!(heap.mirrored.borrow().contains_key(&3));

    let roots = [Some(Root::Table(heap.clone(), 3))];
    let _scope = host.clean_tables.begin(true);
    host.remirror_tables(&roots, None);
    host.translate_guests();
    host.remirror_tables(&roots, None); // The bound table is already clean.
    host.translate_guests();

    host.memory.mapped(0x7000_0000, 65536, &PoolInfo {
        id: 2, base: 0x4000_0000, len: 65536, memory_entry: None,
    }, 0);
    host.translate_guests();
    assert_eq!(guest_indices(&host), [
        (vec![3], 4, true),
        (vec![], 4, true),
        (vec![], 4, true),
        (vec![3], 4, true),
    ]);
}

#[cfg(target_os = "macos")]
#[test]
fn guest_feedback_reaches_a_heap_used_without_root_tables() {
    use crate::descriptor::record_with_guest;
    let mut records = [[0; 8]; 4];
    let (host, heap) = guest_test_heap(&mut records);
    let handle = heap.start + 2 * 32;
    record_with_guest(handle, guest_test_view(0x7000_0100), true);
    assert!(host.mirror(handle).unwrap());

    let mut list = NativeList::default();
    list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None }));
    list.set_heaps(Some(&heap), None);
    list.dispatch(1, 1, 1).unwrap();

    host.execute(&(), &[&list], &[], &[]).unwrap();
    assert!(!heap.mirrored.borrow().contains_key(&2));

    let slot = host.guest_slot(&heap, 2, true).unwrap();
    *host.backend.guest_feedback.borrow_mut() = Some(vec![(2, slot)]);
    host.execute(&(), &[&list], &[], &[]).unwrap();
    assert_eq!(heap.heap.borrow()[&2], (0x3000_0100, 64));
    assert_eq!(guest_indices(&host), [(vec![2], 4, false), (vec![], 4, false)]);
}

#[cfg(target_os = "macos")]
fn guest_indices(host: &NativeHost<Recording>) -> Vec<(Vec<u32>, u32, bool)> {
    host.backend.guest_calls.borrow().iter().map(|(entries, first, verify)| {
        (entries.iter().map(|e| e.index).collect(), *first, *verify)
    }).collect()
}

#[cfg(target_os = "macos")]
#[test]
fn unchanged_bound_table_sends_empty_guest_job() {
    let mut records = [[0; 8]; 16];
    let (host, heap) = guest_test_heap(&mut records);
    crate::descriptor::record_with_guest(heap.start + 32, guest_test_view(0x7000_0100), true);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    host.remirror_tables(&roots, None);
    host.translate_guests();
    host.remirror_tables(&roots, None);
    host.translate_guests();
    assert_eq!(guest_indices(&host), [(vec![1], 16, false), (vec![], 16, false)]);
}

#[cfg(target_os = "macos")]
#[test]
fn heap_indexed_draw_does_not_translate_whole_heap() {
    let mut records = [[0; 8]; 1024];
    let (host, heap) = guest_test_heap(&mut records);
    let handle = heap.start + 1023 * 32;
    crate::descriptor::record_with_guest(handle, guest_test_view(0x7000_0100), true);
    assert!(host.mirror(handle).unwrap());
    let mut list = NativeList::default();
    list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    list.set_heaps(Some(&heap), None);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    host.execute(&(), &[&list], &[], &[]).unwrap();
    host.execute(&(), &[&list], &[], &[]).unwrap();
    assert_eq!(guest_indices(&host), [(vec![1023], 1024, false), (vec![], 1024, false)]);
}

#[cfg(target_os = "macos")]
#[test]
fn mapping_change_retranslates_only_overlapping_slots() {
    let mut records = [[0; 8]; 16];
    let (host, heap) = guest_test_heap(&mut records);
    let map = |at, id| host.memory.mapped(at, 65536, &PoolInfo {
        id, base: 0x4000_0000 + id as usize * 65536, len: 65536, memory_entry: None,
    }, 0);
    map(0x7001_0000, 2);
    // Slot 1 ends where the remapped range starts, slot 2 starts there. (A view over both pools
    // would stay on the CPU, #46.)
    for (i, addr) in [0x7000_0100, 0x7000_ffc0, 0x7001_0000, 0x7001_0100].into_iter().enumerate() {
        let handle = heap.start + i as u64 * 32;
        crate::descriptor::record_with_guest(handle, guest_test_view(addr), true);
        assert!(host.mirror(handle).unwrap());
    }
    host.translate_guests();
    map(0x7001_0000, 3);
    host.translate_guests();
    assert_eq!(guest_indices(&host), [(vec![0, 1, 2, 3], 16, false), (vec![2, 3], 16, false)]);
}

#[cfg(target_os = "macos")]
#[test]
fn guest_job_bytes_scale_with_dirty_slots() {
    let mut records = vec![[0; 8]; 16_384];
    let (host, heap) = guest_test_heap(&mut records);
    for i in [7, 16_383] {
        let handle = heap.start + i * 32;
        crate::descriptor::record_with_guest(handle, guest_test_view(0x7000_0100), true);
        assert!(host.mirror(handle).unwrap());
    }
    host.translate_guests();
    let calls = host.backend.guest_calls.borrow();
    let entries = calls[0].0.as_slice();
    assert_eq!(std::mem::size_of_val(entries), 2 * 36);
    assert_eq!(entries[1].slot, host.guest_slot(&heap, 16_383, true).unwrap());
}

#[cfg(target_os = "macos")]
#[test]
fn verify_counts_guest_slots() {
    use super::guest_descriptors::take_guest_slots;
    let mut records = [[0; 8]; 16];
    let (mut host, heap) = guest_test_heap(&mut records);
    host.guest_mode = PrepMode::Verify;
    let handle = heap.start + 15 * 32;
    crate::descriptor::record_with_guest(handle, guest_test_view(0x7000_0100), true);
    assert!(host.mirror(handle).unwrap());
    take_guest_slots();
    host.translate_guests();
    assert_eq!(take_guest_slots(), 1);
    host.translate_guests();
    assert_eq!(take_guest_slots(), 0);
    assert_eq!(guest_indices(&host), [(vec![15], 16, true), (vec![], 16, true)]);
}

/// Compare raw and lazily promoted entries, auxiliary tables and host tracking after a miss
/// and a hit, against decoding the identical record with the cache disabled.
fn compare_replayed_view(h: &mut NativeHost<Recording>, kind: HeapKind, view: crate::descriptor::View) {
    h.backend.capture_details.set(true);
    let records = [0u32; 24];
    let start = records.as_ptr() as u64;
    let heap = h.heap(kind, start, 3).unwrap();
    if kind == HeapKind::Resource {
        // As `view_strides` makes it: a stride, then a minimum LOD clamp, for `HEAP_VIEWS` entries.
        *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap()));
        *heap.addresses.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, 48).unwrap()));
    }
    let mut expected = None;
    let before = h.backend.replays.get();
    for index in 0..3 {
        h.cache_mirrors = index != 0;
        crate::descriptor::record(start + index as u64 * NativeHost::<Recording>::step(kind), view.clone());
        assert!(h.mirror(start + index as u64 * NativeHost::<Recording>::step(kind)).unwrap(), "index={index} view={view:?}");
        let raw = h.backend.capture_descriptor(&heap.heap, index);
        let tracking = (
            heap.spanned.borrow().get(&index).copied(), heap.title_views.borrow().get(&index).copied(),
            heap.shown(index), heap.twin_uavs.borrow().get(&index).copied(),
            heap.twin_srvs.borrow().get(&index).copied(), heap.depth_srvs.borrow().get(&index).copied(),
            heap.typed_pending.borrow().contains(index), heap.typed_pending.borrow().is_explicit(index),
        );
        let mut tables = [0u32; 6];
        if let Some(strides) = &*heap.strides.borrow() {
            // SAFETY: this host-owned table has `2 * HEAP_VIEWS` dwords; no GPU is using it.
            tables[0] = unsafe { strides.ptr().cast::<u32>().add(index).read() };
            // SAFETY: as above; the entry's minimum LOD clamp.
            tables[5] = unsafe { strides.ptr().cast::<u32>().add(baremetal_shader::emit::HEAP_VIEWS as usize + index).read() };
            if kind == HeapKind::Resource {
                assert_eq!(tables[5], h.image_word(&view), "index={index} {view:?}");
            }
        }
        if let Some(addresses) = &*heap.addresses.borrow() {
            // SAFETY: same live table, eight words per entry.
            tables[1..5].copy_from_slice(unsafe { std::slice::from_raw_parts(addresses.ptr().cast::<u32>().add(index * 8), 4) });
        }
        h.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), index))], None, Some(&heap));
        let result = (raw, h.backend.capture_descriptor(&heap.heap, index), tracking, tables);
        if let Some(expected) = &expected { assert_eq!(&result, expected, "{view:?}"); }
        else { expected = Some(result); }
    }
    let raw_buffer = matches!(decode(&view, &h.resources.borrow()), Some(Decoded::Buffer { addr, .. }) if addr != 0)
        && typed_buffer(&view, &h.resources.borrow()).is_none();
    assert!(h.backend.replays.get() > before || (h.fast_buffers && raw_buffer), "third copy must replay: {view:?}");
    h.drop_heap(start);
}

#[test]
fn cached_views_match_uncached_buffers_images_samplers_depth_and_spans() {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    let keys = [Box::new(1u8), Box::new(2), Box::new(3)];
    let keys = keys.each_ref().map(|b| &**b as *const u8 as usize);
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
    h.register_buffer(keys[0], 0x7000_0000, 65536);
    h.register_texture(keys[1], &Rc::new(50));
    let depth = h.texture(&TextureDesc::d2(Format::D32FloatS8, 8, 8)).unwrap();
    h.register_texture(keys[2], &depth);
    h.register_depth(keys[2], &depth, &TextureDesc::d2(Format::D32FloatS8, 8, 8));
    for view in [
        View::Constant(0x7000_0010, 256), View::Constant(0, 512),
        View::Shader(keys[0], None),
        View::Shader(keys[0], Some([41, 1, 0, 0, 4, 0, 16, 0, 0, 0])),
        View::Shader(keys[0], Some([0, 1, 0, 0, 4, 0, 16, 4, 0, 0])),
        View::Shader(keys[0], Some([0, 1, 0, 0, 4, 0, 16, 8, 0, 0])),
        View::Unordered(keys[0], 0, Some([0, 1, 4, 0, 16, 16, 0, 0, 0, 0])),
        View::Unordered(keys[0], 0, Some([42, 1, 4, 0, 16, 0, 0, 0, 0, 0])),
        View::Shader(keys[1], None),
        View::Shader(keys[1], Some([29, 5, 0, 0, 2, 3, 1, 2, 0, 0])),
        // A 2D view of every mip with a minimum LOD clamp of 1.5: the clamp's table word too.
        View::Shader(keys[1], Some([28, 4, 0, 0, 0, u32::MAX, 0, 1.5f32.to_bits(), 0, 0])),
        View::Unordered(keys[1], 0, Some([28, 4, 1, 0, 0, 0, 0, 0, 0, 0])),
        View::Unordered(keys[2], 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
        View::Shader(keys[2], Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0])),
        View::Shader(keys[2], Some([40, 4, 0, 0, 0, 1, 0, 0, 0, 0])),
    ] { compare_replayed_view(&mut h, HeapKind::Resource, view); }
    let mut sampler = [0u32; 27];
    sampler[1..4].fill(3); // clamp
    sampler[4] = 1.25f32.to_bits();
    sampler[5] = 1;
    compare_replayed_view(&mut h, HeapKind::Sampler, View::ConsoleSampler(sampler));
    let mut resource = [0u32; 14]; resource[0] = 1;
    let mut view = [0u32; 16];
    (view[0], view[1], view[6], view[10]) = (41, 1, 8, 0x7000_0040);
    compare_replayed_view(&mut h, HeapKind::Resource, View::Placed(false, resource, view));
    h.memory.mapped(0x7001_0000, 65536, &PoolInfo { id: 2, base: 0x4000_0000, ..pool }, 0);
    compare_replayed_view(&mut h, HeapKind::Resource, View::Constant(0x7000_fff0, 64));
    for key in keys { crate::descriptor::forget(key); }
}

#[test]
fn fresh_copies_invalidate_after_release_registration_remap_and_span_refresh() {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    let records = [0u32; 128];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    let key = start as usize;
    let copy = |index: usize, view: View| {
        let handle = start + index as u64 * 32;
        crate::descriptor::record(handle, view);
        handle
    };
    h.register_texture(key, &Rc::new(11));
    let view = View::Shader(key, None);
    for i in 0..2 { assert!(h.mirror(copy(i, view.clone())).unwrap()); }
    let hits = h.backend.replays.get();
    assert_eq!(hits, 1);
    h.register_texture(key + 1, &Rc::new(99));
    assert!(h.mirror(copy(2, view.clone())).unwrap());
    assert_eq!(h.backend.replays.get(), hits + 1, "unrelated registration preserves a decoded image");
    h.register_texture(key, &Rc::new(22));
    assert!(h.mirror(copy(3, view.clone())).unwrap());
    assert_eq!(heap.heap.borrow()[&3], (22, u32::MAX));
    assert_eq!(h.backend.replays.get(), hits + 1, "replacement must decode");
    let record = record_at(start);
    h.release_resource(key);
    assert!(!h.mirror_cache.borrow().contains_key(&record), "release drops cached retention immediately");
    assert!(!h.mirror(copy(4, view.clone())).unwrap());
    crate::descriptor::forget(key);
    h.register_texture(key, &Rc::new(33));
    assert!(h.mirror(copy(5, view)).unwrap());
    assert_ne!(record_at(start + 5 * 32), record, "descriptor generation changed too");
    assert_eq!(heap.heap.borrow()[&5], (33, u32::MAX));

    let a = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    let b = PoolInfo { id: 2, base: 0x4000_0000, ..a };
    let c = PoolInfo { id: 3, base: 0x5000_0000, ..a };
    h.memory.mapped(0x7000_0000, 65536, &a, 0);
    let buffer = View::Constant(0x7000_0010, 64);
    for i in 6..8 { assert!(h.mirror(copy(i, buffer.clone())).unwrap()); }
    h.memory.mapped(0x7000_0000, 65536, &b, 0);
    assert!(h.mirror(copy(8, buffer)).unwrap());
    assert_eq!(heap.heap.borrow()[&8], (b.base + 16, 64));
    h.memory.mapped(0x7001_0000, 65536, &a, 0);
    let span = View::Constant(0x7000_fff0, 64);
    for i in 9..11 { assert!(h.mirror(copy(i, span.clone())).unwrap()); }
    let old = heap.spanned.borrow()[&9];
    h.memory.mapped(0x7001_0000, 65536, &c, 0);
    h.refresh_spans();
    assert_ne!(heap.spanned.borrow()[&9], old);
    assert_eq!(heap.spanned.borrow()[&9], heap.spanned.borrow()[&10]);
    assert!(h.mirror(copy(11, span)).unwrap());
    assert_eq!(heap.spanned.borrow()[&11], heap.spanned.borrow()[&9]);
    assert_eq!(heap.heap.borrow()[&11], heap.heap.borrow()[&9]);
    h.memory.pool_released(&b);
    assert!(h.mirror(copy(12, View::Constant(0x7000_0010, 64))).is_err());
    assert!(!heap.mirrored.borrow().contains_key(&12));
    crate::descriptor::forget(key);
}

#[test]
fn trimmed_view_clamps_at_the_same_title_mip_on_cache_hits_and_remirrors() {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    h.backend.capture_details.set(true);
    let records = [0u32; 24];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 3).unwrap();
    let key = start as usize;
    h.register_texture(key, &Rc::new(100));
    h.set_dropped_levels(key, 2, 3);
    let step = baremetal_shader::emit::VIEW_MIN_LOD_STEPS;
    let offset = baremetal_shader::emit::HEAP_VIEWS as usize;
    let view = View::Shader(key, Some([28, 4, 0, 0, 1, 4, 0, 2.5f32.to_bits(), 0, 0]));
    for index in 0..=1 {
        crate::descriptor::record(start + index * 32, view.clone());
        assert!(h.mirror(start + index * 32).unwrap());
    }
    assert_eq!(h.backend.replays.get(), 1);
    // Rebuild the explicit-LOD side table after both entries were mirrored.
    let pages = h.view_strides(&heap).unwrap();
    *heap.strides.borrow_mut() = Some(pages.clone());
    let check = |index, expected: f32| {
        let detail = h.backend.capture_descriptor(&heap.heap, index).2.unwrap();
        assert!(matches!(*detail, EntryDetail::Image(_, lod) if lod == expected.to_bits()));
        // SAFETY: the host-owned table has 2 * HEAP_VIEWS dwords and no GPU readers.
        let word = unsafe { pages.ptr().cast::<u32>().add(offset + index).read() };
        assert_eq!(word, (expected * step as f32) as u32);
    };
    check(0, 0.5);
    check(1, 0.5);
    crate::descriptor::record(start + 64, view);
    assert!(h.mirror(start + 64).unwrap());
    check(2, 0.5);
    assert_eq!(h.backend.replays.get(), 2);

    h.set_dropped_levels(key, 0, 5);
    assert!(h.mirror(start).unwrap());
    check(0, 1.5);
    crate::descriptor::forget(key);
}

#[test]
fn cached_depth_reads_follow_first_twin_and_changed_mip_policy() {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    h.backend.capture_details.set(true);
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let key = start as usize;
    let desc = TextureDesc::d2(Format::D32Float, 8, 8);
    let texture = h.texture(&desc).unwrap();
    h.register_texture(key, &texture);
    h.register_depth(key, &texture, &desc);
    let srv = View::Shader(key, Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0]));
    let write = |index: u64, view| {
        crate::descriptor::record(start + index * 32, view);
        assert!(h.mirror(start + index * 32).unwrap());
    };
    write(0, srv.clone()); write(1, srv.clone());
    assert_eq!(heap.heap.borrow()[&0], (*texture, u32::MAX));
    write(2, View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])));
    write(3, srv);
    assert_ne!(heap.heap.borrow()[&3], heap.heap.borrow()[&0]);
    assert_eq!(heap.heap.borrow()[&3], heap.heap.borrow()[&2]);
    assert_eq!(heap.twin_srvs.borrow().get(&3), Some(&key));
    h.register_texture(key, &Rc::new(55));
    let image = View::Shader(key, Some([28, 4, 0, 0, 2, 4, 0, 0, 0, 0]));
    write(4, image.clone());
    h.set_dropped_levels(key, 2, 3);
    write(5, image);
    assert_eq!(h.backend.capture_descriptor(&heap.heap, 5).2.as_deref(),
        Some(&EntryDetail::Image(Some(ViewDesc { format: Format::Rgba8Unorm, dim: Some(ViewDim::D2), mips: (0, 3), slices: (0, 1), swizzle: ViewDesc::IDENTITY }), 0)));
    crate::descriptor::forget(key);
}

#[test]
fn mirror_cache_bound_evicts_and_redecodes_without_changing_entries() {
    let mut h = NativeHost::new(Recording::default());
    h.fast_buffers = false;
    h.mirror_cache_limit = super::mirror_cache::CACHE_LIMIT;
    h.cache_mirrors = true;
    let records = [0u32; 16];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    h.memory.mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    let limit = super::mirror_cache::CACHE_LIMIT;
    for i in 0..=limit {
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0000 + (i * 4) as u64, 4));
        assert!(h.mirror(start).unwrap());
        assert!(h.mirror_cache.borrow().len() <= limit);
    }
    assert_eq!(h.mirror_cache.borrow().len(), 1);
    let hits = h.backend.replays.get();
    for i in 0..2 {
        crate::descriptor::record(start + i * 32, crate::descriptor::View::Constant(0x7000_0000, 4));
        assert!(h.mirror(start + i * 32).unwrap());
    }
    assert_eq!(h.backend.replays.get(), hits + 1, "evicted view is decoded then reusable again");
    assert_eq!(heap.heap.borrow()[&1], (0x3000_0000, 4));
}

#[test]
fn a_twin_created_during_a_table_scan_invalidates_later_shared_stamps() {
    use crate::descriptor::View;
    for mode in [
        mirror_cache::PrepMode::Off,
        mirror_cache::PrepMode::On,
        mirror_cache::PrepMode::Verify,
    ] {
        let mut h = NativeHost::new(Recording::default());
        h.quick_run = quick_run::Switch::new(mode);
        h.cache_mirrors = true;
        let mut records = [0u32; 40];
        let start = records.as_mut_ptr() as u64;
        let key = start as usize;
        let heap = h.heap(HeapKind::Resource, start, 5).unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        };
        h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        for i in 0..2 {
            crate::descriptor::record(start + i * 32, View::Constant(0x7000_0000 + i * 32, 32));
        }
        let desc = TextureDesc::d2(Format::D32Float, 8, 8);
        let texture = h.texture(&desc).unwrap();
        h.register_texture(key, &texture);
        h.register_depth(key, &texture, &desc);
        for i in 3..5 {
            crate::descriptor::record(
                start + i * 32,
                View::Shader(key, Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0])),
            );
            assert!(h.mirror(start + i * 32).unwrap());
        }
        assert_eq!(
            heap.mirrored.borrow().get(&3),
            heap.mirrored.borrow().get(&4)
        );
        crate::descriptor::record(
            start + 64,
            View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
        );
        let _scope = h.clean_tables.begin(true);
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
        assert_ne!(heap.heap.borrow()[&2], (*texture, u32::MAX));
        assert_eq!(heap.heap.borrow()[&1], (0x3000_0020, 32));
        for i in 3..5 {
            assert_eq!(heap.heap.borrow()[&i], heap.heap.borrow()[&2]);
            assert_eq!(heap.twin_srvs.borrow().get(&i), Some(&key));
        }
        assert!(
            !table_clean_now(&h, &heap, 0, 5),
            "a twin changed the epoch within the scan"
        );
        h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
        assert!(table_clean_now(&h, &heap, 0, 5));
        crate::descriptor::forget(key);
    }
}

fn table_clean_now(h: &NativeHost<Recording>, heap: &NativeHeap<Recording>, first: usize, end: usize) -> bool {
    h.clean_tables.contains((heap.start, (heap as *const NativeHeap<Recording>).cast(), first, end), table_clean::Dependencies {
        memory: h.memory.generation(), resources: h.resources_epoch.get(), spans: h.spans_made.get(),
    })
}

#[test]
fn clean_tables_follow_writes_dependencies_heap_lifetime_and_plain_stores() {
    use crate::descriptor::{View, record};
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 256];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 32).unwrap();
    let key = start as usize;
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.register_texture(key, &Rc::new(11));
    record(start, View::Shader(key, None));
    {
        let _scope = h.clean_tables.begin(true);
        h.remirror_tables(&roots, None);
        assert!(table_clean_now(&h, &heap, 0, 16));
        let writes = h.backend.writes.get();
        h.remirror_tables(&roots, None);
        assert_eq!(h.backend.writes.get(), writes);
        // Reported writes in a disjoint range do not discard this table's mark.
        record(start + 16 * 32, View::Constant(0, 4));
        h.mirror(start + 16 * 32).unwrap();
        assert!(table_clean_now(&h, &heap, 0, 16));
        record(start + 15 * 32, View::Constant(0, 16));
        h.mirror(start + 15 * 32).unwrap();
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        assert!(table_clean_now(&h, &heap, 0, 16));
        // Any resource mutation invalidates the table; per-entry stamps still avoid rewrites
        // for unrelated resources when the table is rechecked.
        h.register_buffer(key + 1, 0, 16);
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        assert_eq!(heap.heap.borrow()[&0], (11, u32::MAX));
        h.register_texture(key, &Rc::new(22));
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
        h.set_dropped_levels(key, 1, 2);
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        h.release_resource(key);
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        h.register_texture(key, &Rc::new(33));
        h.remirror_tables(&roots, None);
        assert_eq!(heap.heap.borrow()[&0], (33, u32::MAX));
        h.evict_texture(key);
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        h.register_texture(key, &Rc::new(44));
        h.remirror_tables(&roots, None);
        assert_eq!(heap.heap.borrow()[&0], (44, u32::MAX));
        // An independent span identity change invalidates marks even without a new pool epoch.
        h.spans_made.set(h.spans_made.get() + 1);
        assert!(!table_clean_now(&h, &heap, 0, 16));
        h.remirror_tables(&roots, None);
        h.drop_heap(start);
        assert!(!table_clean_now(&h, &heap, 0, 16));
    }
    let replacement = h.heap(HeapKind::Resource, start, 32).unwrap();
    let roots = [Some(Root::Table(replacement.clone(), 0))];
    {
        let _scope = h.clean_tables.begin(true);
        h.remirror_tables(&roots, None);
        assert_eq!(replacement.heap.borrow()[&0], (44, u32::MAX));
    }
    // No host mirror notification: the next preparation must see a plain title store.
    record(start, View::Constant(0, 8));
    let _scope = h.clean_tables.begin(true);
    assert!(!table_clean_now(&h, &replacement, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(replacement.heap.borrow()[&0].1, 0);
    crate::descriptor::forget(key);
}

#[test]
fn batch_sync_handles_overlapping_tables_and_leaves_texture_mirrors_ordered() {
    use crate::descriptor::{View, record};
    let mut host = NativeHost::new(Recording::default());
    host.guest_mode = PrepMode::Off;
    host.enable_descriptor_batch_for_test();
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&host, &mut slots);
    let shorter = host.heap(HeapKind::Resource, heap.start, 4).unwrap();
    let image = heap.start as usize;
    host.register_texture(image, &Rc::new(42));
    record(heap.start + 20 * 32, View::Shader(image, None));

    let mut list = NativeList::default();
    let pipeline = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None });
    list.set_compute_pipeline(&pipeline);
    for start in [0, 8, 0] {
        list.set_compute_root_table(0, &heap, start);
        list.dispatch(1, 1, 1).unwrap();
    }

    list.set_compute_root_table(0, &shorter, 0);
    list.dispatch(1, 1, 1).unwrap();

    let _scope = host.clean_tables.begin(true);
    host.batch_tables(&[&list]);
    assert!(table_clean_now(&host, &heap, 0, 16));
    assert!(!table_clean_now(&host, &heap, 8, 24));
    assert!(table_clean_now(&host, &shorter, 0, 4));
    assert_eq!(shorter.heap.borrow().len(), 4, "shared title address, distinct backend heap");
    assert_eq!(host.backend.writes.get(), 27, "each plain slot in each heap union writes once");
    assert!(!heap.heap.borrow().contains_key(&20), "the changed texture stays ordered");
    for cmd in &list.cmds {
        let Cmd::Dispatch { root, .. } = cmd else { unreachable!() };
        host.remirror_tables(root, None);
    }
    assert_eq!(host.backend.writes.get(), 28);
    assert_eq!(heap.heap.borrow()[&20], (42, u32::MAX));
    assert!(!heap.heap.borrow().contains_key(&24), "outside the union");
    host.drop_heap(heap.start);
    assert!(!table_clean_now(&host, &heap, 0, 16));
    crate::descriptor::forget(image);
}

#[test]
fn batch_check_detects_a_plain_rewrite_between_overlapping_tables() {
    use crate::descriptor::{View, record};
    let mut host = NativeHost::new(Recording::default());
    host.guest_mode = PrepMode::Off;
    host.descriptor_batch = descriptor_batch::Mode::Check;
    // Kept ranges would skip the overlap the rewrite is in: this test is about whole-table reads.
    host.table_ranges = false;
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&host, &mut slots);
    let mut list = NativeList::default();
    let pipeline = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None });
    list.set_compute_pipeline(&pipeline);
    list.set_compute_root_table(0, &heap, 0);
    list.set_compute_root_table(1, &heap, 8);
    list.dispatch(1, 1, 1).unwrap();
    list.set_compute_root_table(0, &heap, 9);
    list.dispatch(1, 1, 1).unwrap();

    let _scope = host.clean_tables.begin(true);
    let mut check = host.batch_tables(&[&list]);
    assert_eq!(host.backend.writes.get(), 0, "check leaves the live argument words to legacy");
    let Cmd::Dispatch { root, .. } = &list.cmds[0] else { unreachable!() };
    check.sync_tables(&host, root, None);
    assert_eq!(check.results(), (32, 0), "overlapping roots compare the same prediction");
    record(heap.start + 12 * 32, View::Constant(0x7000_2800, 16));
    let Cmd::Dispatch { root, .. } = &list.cmds[1] else { unreachable!() };
    check.sync_tables(&host, root, None);
    assert_eq!(check.results(), (64, 2), "both tables observe the changed slot");
    assert_eq!(heap.heap.borrow()[&12].1, 16, "legacy words remain live");
}

#[test]
fn batch_sync_keeps_a_materialized_typed_slot_ordered() {
    use crate::descriptor::{View, record};

    for mode in [descriptor_batch::Mode::On, descriptor_batch::Mode::Check] {
        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::Off;
        host.descriptor_batch = mode;
        host.backend.capture_details.set(true);
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&host, &mut slots);
        let typed = 12;
        let address = 0x7000_0C04;
        let handle = heap.start + typed as u64 * 32;
        let key = heap.start as usize;
        host.register_buffer(key, address, 64);
        let mut srv = [0; 10];
        (srv[0], srv[1], srv[6]) = (41, 1, 4);
        record(handle, View::Shader(key, Some(srv)));
        assert!(host.mirror(handle).unwrap());
        host.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 8))], None, None);
        assert_eq!(
            host.backend.argument_words(&heap.heap, typed),
            Some([0x3000_0C04, 1, (1 << 32) | 16])
        );

        let mut list = NativeList::default();
        list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None }));
        for start in [16, 8] {
            list.set_compute_root_table(0, &heap, start);
            list.dispatch(1, 1, 1).unwrap();
        }

        let _scope = host.clean_tables.begin(true);
        let before = host.backend.writes.get();
        let mut check = host.batch_tables(&[&list]);
        let Cmd::Dispatch { root, .. } = &list.cmds[0] else { unreachable!() };
        if mode == descriptor_batch::Mode::On {
            let table = (heap.start, Rc::as_ptr(&heap).cast(), 8, 24);
            let ordered = host.clean_tables.ordered_slots(table, host.batch_dependencies()).unwrap();
            assert_eq!(check.ordered_slots(table.1, ordered), &[typed]);
            assert_eq!(host.backend.writes.get() - before, 23, "the rest of the union is batched");
        }
        check.sync_tables(&host, root, None);
        // A plain store into a later table does not notify the host. The backing bytes and
        // size stay the same, but the ordered scan must remove the texture-buffer view.
        record(handle, View::Constant(address, 16));
        let Cmd::Dispatch { root, .. } = &list.cmds[1] else { unreachable!() };
        check.sync_tables(&host, root, None);
        assert_eq!(
            host.backend.argument_words(&heap.heap, typed),
            Some([0x3000_0C04, 0, 16])
        );
        if mode == descriptor_batch::Mode::Check {
            assert_eq!(check.results(), (31, 0), "both tables still check the ordinary slots");
        }
        crate::descriptor::forget(key);
    }
}

#[test]
fn clean_tables_retry_mapping_failures_pending_resources_and_span_refresh() {
    use crate::descriptor::{View, record};
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 128];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let a = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    let b = PoolInfo { id: 2, base: 0x4000_0000, ..a };
    record(start, View::Constant(0x7000_0010, 64));
    let _scope = h.clean_tables.begin(true);
    h.remirror_tables(&roots, None);
    assert!(!table_clean_now(&h, &heap, 0, 16), "failed mirror cannot certify a table");
    h.memory.mapped(0x7000_0000, 65536, &a, 0);
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&0], (a.base + 16, 64));
    assert!(table_clean_now(&h, &heap, 0, 16));
    h.memory.mapped(0x7000_0000, 65536, &b, 0);
    assert!(!table_clean_now(&h, &heap, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&0], (b.base + 16, 64));
    h.memory.unmapped(0x7000_0000, 65536);
    assert!(!table_clean_now(&h, &heap, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&0].1, 0);
    h.memory.mapped(0x7000_0000, 65536, &a, 0);
    h.remirror_tables(&roots, None);
    h.memory.pool_released(&a);
    assert!(!table_clean_now(&h, &heap, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&0].1, 0);
    h.memory.mapped(0x7000_0000, 65536, &a, 0);
    h.memory.mapped(0x7001_0000, 65536, &b, 0);
    record(start, View::Constant(0x7000_fff0, 64));
    h.mirror(start).unwrap();
    h.remirror_tables(&roots, None);
    let before = heap.spanned.borrow()[&0];
    h.memory.mapped(0x7001_0000, 65536, &a, 0);
    h.refresh_spans();
    assert!(!table_clean_now(&h, &heap, 0, 16));
    h.remirror_tables(&roots, None);
    assert_ne!(heap.spanned.borrow()[&0], before);
    let key = start as usize;
    record(start + 32, View::Shader(key, None));
    assert!(!h.mirror(start + 32).unwrap());
    h.remirror_tables(&roots, None);
    assert!(heap.pending_mirror.borrow().contains_key(&1));
    h.register_texture(key, &Rc::new(99));
    assert!(!table_clean_now(&h, &heap, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(heap.heap.borrow()[&1], (99, u32::MAX));
    crate::descriptor::forget(key);
}

#[test]
fn pool_fast_lookup_matches_reference_for_boundaries_gaps_and_replacements() {
    let h = NativeHost::new(Recording::default());
    let a = PoolInfo { id: 1, base: 0x3000_0000, len: 4 * 65536, memory_entry: None };
    let b = PoolInfo { id: 2, base: 0x4000_0000, ..a };
    for (at, pool, offset) in [(0x7000_0000, &a, 0), (0x7001_0000, &a, 65536), (0x7003_0000, &b, 0)] {
        h.memory.mapped(at, 65536, pool, offset);
    }
    for _ in 0..2 {
        for (at, size) in [(0x7000_0000, 0), (0x7000_ffff, 1), (0x7000_ffff, 2),
            (0x7001_0000, 65536), (0x7002_0000, 1), (0x7003_0001, 4), (u64::MAX, 2)] {
            if let Some((_, ptr)) = h.resolve_pool_cached(at, size).unwrap() {
                assert_eq!(Some(ptr), h.memory.resolve(at, size).map(|(_, p)| p));
            }
        }
        h.memory.mapped(0x7000_0000, 65536, &b, 65536);
    }
    assert_eq!(h.resolve_view(0x7000_0010, 4).unwrap().ptr as usize, b.base + 65536 + 16);
    h.memory.pool_released(&b);
    assert!(h.resolve_pool_cached(0x7000_0010, 4).unwrap().is_none());
}

#[test]
fn prep_mirror_mapping_signature_matches_the_pool_walk_after_remaps() {
    use mirror_cache::PrepMode;
    const VA: usize = 0x7000_0000;
    const PAGE: usize = 65536;
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 4 * PAGE, memory_entry: None };
    for mode in [PrepMode::On, PrepMode::Verify] {
        let mut h = NativeHost::new(Recording::default());
        h.pool_map_signature = mode;
        h.follow_pool_views = true;
        h.memory.mapped(VA, 2 * PAGE, &pool, 0);
        for offset in [0, 2 * PAGE] {
            for (at, size) in [(VA, 0), (VA + 5, 32), (VA + PAGE - 1, 1), (VA + PAGE, 32)] {
                let (_, ptr, signature) = h.resolve_pool_followed(at as u64, size).unwrap().unwrap();
                let expected = if at < VA + PAGE { pool.base + offset + (at - VA) } else { pool.base + (at - VA) };
                assert_eq!(ptr as usize, expected);
                assert_eq!(signature, h.alias_signature(at as u64, size));
            }
            h.memory.mapped(VA, PAGE, &pool, 2 * PAGE);
        }
        // Across two mappings, even of one pool, leave resolution to the existing fallback.
        assert!(h.resolve_pool_followed((VA + PAGE - 1) as u64, 2).unwrap().is_none());
        h.memory.unmapped(VA, PAGE);
        assert!(h.resolve_pool_followed(VA as u64, 1).unwrap().is_none());
    }
}

#[test]
fn prep_mirror_quick_buffer_cleanup_handles_changed_records_and_general_views() {
    use crate::descriptor::{View, record};
    use mirror_cache::PrepMode;
    const VA: u64 = 0x7000_0000;
    for mode in [PrepMode::On, PrepMode::Verify] {
        let mut h = NativeHost::new(Recording::default());
        h.quick_buffer_cleanup = mode;
        h.fast_buffers = true;
        h.dense_entries = true;
        let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
        h.memory.mapped(VA as usize, 65536, &pool, 0);
        let mut records = [0u32; 8];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
        let root = [Some(Root::Table(heap.clone(), 0))];
        let resource = start as usize;
        h.register_texture(resource, &Rc::new(99));
        record(start, View::Shader(resource, None));
        h.remirror_tables(&root, None);
        assert_eq!(heap.shown(0), Some(resource));
        assert!(!h.skip_quick_buffer_cleanup(&heap, 0));

        record(start, View::Constant(VA, 64));
        h.remirror_tables(&root, None);
        assert!(NativeHost::quick_buffer_metadata_empty(&heap, 0));
        assert_eq!(h.skip_quick_buffer_cleanup(&heap, 0), mode == PrepMode::On);
        if mode == PrepMode::Verify {
            // Fault injection: verify sees a disagreement and still performs the old cleanup.
            heap.typed_pending.borrow_mut().set(0, true, true);
            assert!(!NativeHost::quick_buffer_metadata_empty(&heap, 0));
        }
        record(start, View::Constant(VA + 256, 32));
        h.remirror_tables(&root, None);
        assert_eq!(heap.heap.borrow()[&0], (pool.base + 256, 32));
        assert!(NativeHost::quick_buffer_metadata_empty(&heap, 0));
        crate::descriptor::forget(resource);
        h.drop_heap(start);
    }
}

#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn unique_buffer_mirror_benchmark() {
    use std::{hint::black_box, time::Instant};
    const N: usize = 50_000;
    let records = vec![0u32; N * 8];
    let start = records.as_ptr() as u64;
    for i in 0..N { crate::descriptor::record(start + (i * 32) as u64, crate::descriptor::View::Constant(0x7000_0000 + (i * 32) as u64, 32)); }
    for fast in [false, true] {
        let mut samples = Vec::new();
        let mut pool_samples = Vec::new();
        for _ in 0..7 {
            let mut h = NativeHost::new(Recording::default());
            h.fast_buffers = fast;
            h.cache_mirrors = true;
            h.memory.mapped(0x7000_0000, N * 32, &PoolInfo { id: 1, base: 0x3000_0000, len: N * 32, memory_entry: None }, 0);
            let heap = h.heap(HeapKind::Resource, start, N).unwrap();
            let memory = h.memory.generation();
            let now = Instant::now();
            for i in 0..N {
                let record = record_at(start + (i * 32) as u64);
                h.mirror_record(&heap, i, black_box(record), memory, 0).unwrap();
            }
            samples.push(now.elapsed().as_nanos() as f64 / N as f64);
            for i in 0..N { assert_eq!(heap.heap.borrow()[&i], (0x3000_0000 + i * 32, 32)); }
            let now = Instant::now();
            for i in 0..N {
                let ResolvedView { buf: buffer, ptr, .. } = h.resolve_view(black_box(0x7000_0000 + (i * 32) as u64), 32).unwrap();
                h.backend.write_buffer(&heap.heap, 0, &buffer, ptr, 32);
            }
            pool_samples.push(now.elapsed().as_nanos() as f64 / N as f64);
        }
        samples.sort_by(f64::total_cmp);
        pool_samples.sort_by(f64::total_cmp);
        println!("unique buffers fast={fast}: full mirror {:.1} ns; pool + recording write {:.1} ns; samples {samples:.1?}", samples[3], pool_samples[3]);
    }
    // The same records through the device-write entry point, as the title's view writes and
    // descriptor copies reach the host: record read, stamp check, mirror.
    let mut samples = Vec::new();
    for _ in 0..7 {
        let h = NativeHost::new(Recording::default());
        h.memory.mapped(0x7000_0000, N * 32, &PoolInfo { id: 1, base: 0x3000_0000, len: N * 32, memory_entry: None }, 0);
        let heap = h.heap(HeapKind::Resource, start, N).unwrap();
        let now = Instant::now();
        for i in 0..N {
            h.mirror(black_box(start + (i * 32) as u64)).unwrap();
        }
        samples.push(now.elapsed().as_nanos() as f64 / N as f64);
        for i in 0..N { assert_eq!(heap.heap.borrow()[&i], (0x3000_0000 + i * 32, 32)); }
    }
    samples.sort_by(f64::total_cmp);
    println!("unique buffers through mirror(handle): {:.1} ns; samples {samples:.1?}", samples[3]);
}

#[cfg(target_os = "macos")]
#[test]
fn plain_root_updates_detect_the_only_shared_reference_case() {
    let h = NativeHost::new(Recording::default());
    let heap = h.heap(HeapKind::Resource, 0, 1).unwrap();
    let mut list = NativeList::<Recording>::default();
    for compute in [false, true] {
        assert!(list.plain_root(compute, 0));
        list.set_root_constants_at(compute, 0, 0, &[1, 2]);
        assert!(list.plain_root(compute, 0));
        if compute { list.set_compute_root_table(0, &heap, 0); }
        else { list.set_graphics_root_table(0, &heap, 0); }
        let refs = Rc::strong_count(&heap);
        assert!(!list.plain_root(compute, 0));
        assert_eq!(Rc::strong_count(&heap), refs);
    }
}

#[test]
fn cache_miss_reasons_distinguish_capacity_dependency_and_disabled_paths() {
    use mirror_cache::Miss;
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    h.fast_buffers = false;
    h.trace_mirrors = true;
    h.mirror_cache_limit = 2;
    let records = [0u32; 24];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 3).unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, 65536, &pool, 0);
    let generation = h.memory.generation();
    assert_eq!(h.cached_mirror(&heap, 0, [0x55; 12], generation, 0, false), Err(Miss::Cold));
    assert_eq!(h.miss_counter(Miss::Cold, None, None, Nothing::Foreign).reason.get(), Miss::Uncacheable);
    assert_eq!(h.miss_counter(Miss::Stale, None, None, Nothing::Foreign).reason.get(), Miss::Stale);
    assert_eq!(h.miss_counter(Miss::Disabled, None, None, Nothing::Foreign).reason.get(), Miss::Disabled);
    for i in 0..3 {
        crate::descriptor::record(start + i * 32, crate::descriptor::View::Constant(0x7000_0000 + i * 256, 256));
        h.mirror(start + i * 32).unwrap();
    }
    assert_eq!(h.cached_mirror(&heap, 0, record_at(start), generation, 0, false), Err(Miss::Evicted));
    h.memory.unmapped(0x7000_0000, 65536);
    assert_eq!(h.cached_mirror(&heap, 2, record_at(start + 64), h.memory.generation(), 0, false), Err(Miss::Stale));
    h.cache_mirrors = false;
    assert_eq!(h.cached_mirror(&heap, 0, record_at(start), generation, 0, false), Err(Miss::Disabled));
}

#[test]
fn raw_buffer_mirrors_reuse_unique_stamps_without_retaining_cache_snapshots() {
    let mut h = NativeHost::new(Recording::default());
    h.fast_buffers = true;
    h.cache_mirrors = true;
    let records = [0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 1).unwrap();
    h.memory.mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0000, 256));
    h.mirror(start).unwrap();
    let stamp = heap.mirrored.borrow().get(&0).cloned().unwrap();
    crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0100, 256));
    h.mirror(start).unwrap();
    // The slot's stamp is rewritten in place: one stamp, of the new record.
    assert_eq!(heap.mirrored.borrow().len(), 1);
    assert_ne!(Some(&stamp), heap.mirrored.borrow().get(&0));
    assert_eq!(heap.mirrored.borrow().get(&0).unwrap().record, record_at(start));
    assert!(h.mirror_cache.borrow().is_empty());
    assert_eq!(heap.heap.borrow()[&0], (0x3000_0100, 256));
}

/// A description placed again at its address over other bytes (the title's allocator gave the
/// block to the next texture of the same description) has its copy read again at the next
/// submission: work that reads it once right after the placement sees the new texture, not the
/// one the block held before. A placement over the same bytes reads nothing again.
#[test]
fn a_description_placed_again_over_other_bytes_is_read_again_at_once() {
    let mut f = CoveredCopies::new();
    (f.title.covered_clear, f.title.reread_placed) = (false, true);
    let key = f.place(0, 32);
    let _heap = f.show(key);
    f.title.sync_dirty();
    assert_eq!(f.title.uploads_of(key), 1);
    assert_eq!(f.place(0, 32), key);
    assert!(!f.title.unloaded.contains(&key), "the same bytes: nothing to read again");
    f.memory[..1024].fill(0x55);
    assert_eq!(f.place(0, 32), key);
    assert!(f.title.unloaded.contains(&key), "other bytes: read at the next submission");
    f.title.sync_dirty();
    assert_eq!(f.title.uploads_of(key), 2);
    assert!(f.title.host.knows(key) && f.title.texture_watched(key));
}

/// `BAREMETAL_TRACE_DESCRIPTORS` (#15): an entry `remirror_tables` mirrors again is counted by what
/// moved. The same bytes under a stale stamp are a mapping, resource or epoch change, not new bytes.
#[test]
fn an_entry_mirrored_again_is_counted_by_what_moved() {
    use super::super::descriptor_trace::Why;
    let h = NativeHost::new(Recording::default());
    let (texture, replacement, counter) = (Rc::new(11), Rc::new(22), Box::new(0u32));
    let (key, counter_key) = (Rc::as_ptr(&texture) as usize, &*counter as *const u32 as usize);
    let (unrelated, other) = (Box::new(0u32), Rc::new(33));
    let (unrelated_key, other_key) = (&*unrelated as *const u32 as usize, Rc::as_ptr(&other) as usize);
    h.register_texture(key, &texture);
    h.register_texture(other_key, &other);
    h.register_buffer(counter_key, 0x1000, 4);
    let mut slots = [0u32; 16];
    let handle = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 2).unwrap();
    let roots = [Some(Root::Table(heap.clone(), 0))];
    // Entry 0 names one texture; entry 1, a UAV with a counter, names no single resource.
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
    let mut view = [0u32; 10];
    (view[0], view[1]) = (28, 4);
    crate::descriptor::create_uav(std::ptr::null_mut(), key as _, counter_key as _, &view, handle + 32);
    let cause = |index: usize| {
        let at = handle + 32 * index as u64;
        assert!(!h.mirror_current(&heap, index, record_at(at), h.memory.generation(), h.resources_epoch.get()));
        h.remirror_cause(&heap, index, Some(record_at(at)), h.memory.generation(), h.resources_epoch.get())
    };
    assert_eq!((cause(0), cause(1)), (Why::First, Why::First));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), 2);

    // Another resource changes: only the view that names none goes stale.
    h.register_buffer(unrelated_key, 0x2000, 4);
    assert!(h.mirror_current(&heap, 0, record_at(handle), h.memory.generation(), h.resources_epoch.get()));
    assert_eq!(cause(1), Why::Epoch);
    h.remirror_tables(&roots, None);

    // The texture entry 0 names is replaced: its resource moved, its bytes did not.
    h.register_texture(key, &replacement);
    assert_eq!((cause(0), cause(1)), (Why::Resource, Why::Epoch));
    h.remirror_tables(&roots, None);

    // A pool appears: every stamp is stale, whatever its view.
    let mut backing = vec![0u32; 16384];
    h.memory.pool_created(&PoolInfo { id: 7, base: backing.as_mut_ptr() as usize, len: 65536, memory_entry: None });
    assert_eq!((cause(0), cause(1)), (Why::Mapping, Why::Mapping));
    h.remirror_tables(&roots, None);

    // New bytes count as bytes, even under a stale stamp.
    crate::descriptor::create_srv(std::ptr::null_mut(), other_key as _, std::ptr::null(), handle);
    let mut more = vec![0u32; 16384];
    h.memory.pool_created(&PoolInfo { id: 8, base: more.as_mut_ptr() as usize, len: 65536, memory_entry: None });
    assert_eq!((cause(0), cause(1)), (Why::Bytes, Why::Mapping));
    crate::descriptor::forget(key);
    crate::descriptor::forget(counter_key);
    crate::descriptor::forget(other_key);
}

/// `BAREMETAL_TRACE_DESCRIPTORS` (#15), through `remirror_tables` itself: each attempt is counted
/// once with its cause and once with how it ended, a failed mirror is tried again later, and a
/// table checked again in one submission is a repeat, skipped as clean or with its causes.
#[test]
fn the_trace_counts_each_attempt_once_with_its_cause_and_its_outcome() {
    use super::super::descriptor_trace::{Counts, Why, capture};
    let h = NativeHost::new(Recording::default());
    let mut old = vec![0u32; 16384];
    let mut new = vec![0u32; 16384];
    let pool = |id, base| PoolInfo { id, base, len: 65536, memory_entry: None };
    let (a, b) = (pool(1, old.as_mut_ptr() as usize), pool(2, new.as_mut_ptr() as usize));
    let address = 0x7000_0000usize;
    h.memory.pool_created(&a);
    h.memory.pool_created(&b);
    h.memory.mapped(address, 65536, &a, 0);
    let mut slots = [0u32; 8];
    let handle = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut res = [0u32; 14];
    res[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8], view[10]) = (1, 1, 1, address as u32);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res, &view, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let balanced = |c: &Counts| {
        let one = |w: &super::super::descriptor_trace::Causes| w.total() == w.made + w.put_off + w.failed;
        one(&c.causes) && c.repeats.iter().all(|r| one(&r.why))
    };
    let check = || {
        let c = capture(|| h.remirror_tables(&roots, None));
        assert!(balanced(&c), "{c:?}");
        c
    };
    let why = |c: &Counts, w: Why| c.causes.why[w as usize];

    let c = check();
    assert_eq!((c.causes.total(), why(&c, Why::First), c.causes.made), (1, 1, 1));
    assert_eq!(check().causes.total(), 0, "nothing moved, nothing mirrored again");
    // The address now maps another pool: the same bytes, mirrored again for the mapping.
    h.memory.mapped(address, 65536, &b, 0);
    let c = check();
    assert_eq!((c.causes.total(), why(&c, Why::Mapping), c.causes.made), (1, 1, 1));
    // Unmapped: the attempt fails, and a later check tries again once it is mapped.
    h.memory.unmapped(address, 65536);
    let c = check();
    assert_eq!((c.causes.total(), c.causes.failed), (1, 1));
    h.memory.mapped(address, 65536, &a, 0);
    let c = check();
    assert_eq!((c.causes.total(), why(&c, Why::First) + why(&c, Why::Retry), c.causes.made), (1, 1, 1));

    // One submission: a first check, a repeat skipped as clean, then a repeat after a remap.
    let c = capture(|| {
        let _scope = h.clean_tables.begin(true);
        h.remirror_tables(&roots, None);
        h.remirror_tables(&roots, None);
        h.memory.mapped(address, 65536, &b, 0);
        h.remirror_tables(&roots, None);
    });
    assert!(balanced(&c), "{c:?}");
    let r = &c.repeats[0];
    assert_eq!((r.tables, r.clean, r.changed_tables, r.records), (2, 1, 1, 1));
    assert_eq!((r.why.why[Why::Mapping as usize], r.why.made), (1, 1));
    assert_eq!(c.repeats[1].tables, 0);
}

/// A resource heap of 32 entries over `slots`, each a constant buffer view of its own in a mapped
/// pool (#15).
fn constant_views(h: &NativeHost<Recording>, slots: &mut [u32; 8 * 32]) -> Rc<NativeHeap<Recording>> {
    h.memory().mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    views_in(h, slots)
}

/// [`constant_views`] in a pool already mapped.
fn views_in(h: &NativeHost<Recording>, slots: &mut [u32; 8 * 32]) -> Rc<NativeHeap<Recording>> {
    let start = slots.as_mut_ptr() as u64;
    for i in 0..32u64 {
        crate::descriptor::record(start + i * 32, crate::descriptor::View::Constant(0x7000_0000 + i * 256, 256));
    }
    h.heap(HeapKind::Resource, start, 32).unwrap()
}

/// A binding whose one stage takes views from table slot 0 at entries `0..reach` only (#15).
fn reading(reach: u32) -> Binding {
    Binding {
        heap_access: StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            bounded: (0..reach).map(|offset| StageHeapElem::Table { slot: 0, offset, writes: false }).collect(),
        },
        ..Binding::default()
    }
}

/// What a draw's preparation asks of the trace (#15): its table checks, then its heap reads.
fn draw(h: &NativeHost<Recording>, heap: &Rc<NativeHeap<Recording>>, at: usize, binding: &Binding) {
    h.remirror_tables(&[Some(Root::Table(heap.clone(), at))], Some(binding));
    super::super::descriptor_trace::heap_reads(Some(heap.start), Some(binding));
}

/// Fewer attempts than entries past the bound, and fewer of them unneeded or undetermined.
fn consistent(p: &super::super::descriptor_trace::Past) -> bool {
    p.unneeded + p.undetermined <= p.attempts && p.attempts <= p.entries
}

/// The entries a table check reads past the furthest one its shaders can read are counted, with
/// the attempts among them and those nothing else in the submission needs (#15): a table bound
/// in the same submission takes over what it needs, in either order; a draw whose shader isn't
/// known may read any entry, so the attempts on its heap are undetermined.
#[test]
fn entries_past_the_shaders_bound_are_counted_with_what_else_needs_them() {
    use super::super::descriptor_trace::{Past, Submission, capture};
    // Alone: 14 of the 16 entries checked lie past the 2 the shader reads, each mirrored a first
    // time, and nothing else needs them.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(2));
    });
    assert_eq!(c.past, Past { tables: 1, entries: 14, attempts: 14, unneeded: 14, undetermined: 0, as_data: 0 });
    assert_eq!(c.causes.total(), 16);

    // A table at entry 12 whose shader reads its 16 entries, after A in the same submission,
    // needs A's last four: their attempts are not saved, only moved. B checks nothing past its
    // own bound.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(2));
        draw(&h, &heap, 12, &reading(16));
    });
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 14, unneeded: 10, undetermined: 0, as_data: 0 });
    assert_eq!(c.causes.total(), 28, "A's 16 entries, then B's 12 that A did not mirror");

    // B first: it mirrors A's last four itself, A attempts the 10 others, and the same 10 are
    // unneeded.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 12, &reading(16));
        draw(&h, &heap, 0, &reading(2));
    });
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 10, unneeded: 10, undetermined: 0, as_data: 0 });

    // A draw at entry 8 whose shader takes views at an index it computes may read any entry, even
    // past its own table's checked range: A's attempts it doesn't cover are undetermined. Its
    // table is checked as before, and needed as far as it is: A's entries 8 to 15 are needed.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(2));
        draw(&h, &heap, 8, &Binding::default());
    });
    assert_eq!(c.past, Past { tables: 1, entries: 14, attempts: 14, unneeded: 0, undetermined: 6, as_data: 0 });
    assert_eq!(c.causes.total(), 24);
    assert!(consistent(&c.past));

    // A known table covers A's last four, and a draw at entry 24 reads descriptors as data, at
    // entries its metadata doesn't place: the covered attempts are needed, the 10 others are
    // undetermined, for that reason only.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(2));
        draw(&h, &heap, 12, &reading(16));
        draw(&h, &heap, 24, &Binding { view_addresses: true, ..reading(1) });
    });
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 14, unneeded: 0, undetermined: 10, as_data: 10 });
    assert!(consistent(&c.past));

    // A table whose shaders read further than it is checked needs those entries too: B reads
    // up to entry 20 but its check stops at 16 (its translator count says less), and A's check
    // from 12 mirrors 16 to 27. Only 21 to 27 are needed by nothing else.
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(21));
        draw(&h, &heap, 12, &reading(2));
    });
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 12, unneeded: 7, undetermined: 0, as_data: 0 });
    assert!(consistent(&c.past));

    // Another heap's tables don't cover this one's entries.
    let h = NativeHost::new(Recording::default());
    let (mut slots, mut other_slots) = ([0u32; 8 * 32], [0u32; 8 * 32]);
    let heap = constant_views(&h, &mut slots);
    let other = views_in(&h, &mut other_slots);
    let c = capture(|| {
        let _submission = Submission;
        draw(&h, &heap, 0, &reading(2));
        draw(&h, &other, 0, &reading(32));
    });
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 14, unneeded: 14, undetermined: 0, as_data: 0 });
}

/// A table skipped as clean is still needed by its draw (#15): an entry it covers, attempted past
/// another table's bound in the same submission, is not counted as saved.
#[test]
fn a_table_skipped_as_clean_still_needs_its_entries() {
    use super::super::descriptor_trace::{Past, Submission, capture};
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let start = slots.as_ptr() as u64;
    let c = capture(|| {
        let _preparation = h.clean_tables.begin(true);
        {
            let _submission = Submission;
            draw(&h, &heap, 12, &reading(16));
        }
        // The title rewrites entry 13 with a plain store, which no device call reports: B's
        // table stays clean in this preparation.
        crate::descriptor::record(start + 13 * 32, crate::descriptor::View::Constant(0x7000_0000 + 40 * 256, 256));
        let _submission = Submission;
        draw(&h, &heap, 12, &reading(16));
        draw(&h, &heap, 0, &reading(2));
    });
    // B skipped as clean the second time (two tables checked, not three); A's attempts past its
    // bound are its 10 entries never mirrored. Entry 13, which B needs, is clean from B's first
    // check in this preparation, so A does not read it again.
    assert_eq!(c.past, Past { tables: 2, entries: 14, attempts: 10, unneeded: 10, undetermined: 0, as_data: 0 });
    assert!(consistent(&c.past));
}

/// The trace is fed by the preparation of a real dispatch and a real draw (#15): their tables'
/// checks, then their heap reads. One reads table entries 0 and 1 of the 16 it checks from
/// entry 0; the other, bound at entry 16 of the same heap, reads descriptors as data: the 14
/// entries past the first one's bound are undetermined, whichever of the two is the draw.
#[test]
fn prepared_dispatches_and_draws_feed_the_trace_their_tables_and_heap_reads() {
    use super::super::descriptor_trace::{Past, Submission, capture};
    for draw_reads_data in [false, true] {
        let h = NativeHost::new(Recording::default());
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&h, &mut slots);
        let data = Binding { view_addresses: true, ..reading(1) };
        let ((compute, compute_at), (graphics, graphics_at)) =
            if draw_reads_data { ((reading(2), 0), (data, 16)) } else { ((data, 16), (reading(2), 0)) };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        let pso = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(compute) });
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, compute_at);
        list.dispatch(1, 1, 1).unwrap();
        list.set_graphics_pipeline(&Rc::new(()), baremetal_backend::resources::Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(graphics)));
        list.set_graphics_root_table(0, &heap, graphics_at);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        let c = capture(|| {
            let _submission = Submission;
            let mut prep_arena = arena::PrepArena::default();
            let mut pass_slabs = arena::PassSlabs::default();
            for cmd in &list.cmds {
                h.prep(cmd, &mut prep_arena, &mut pass_slabs, &mut descriptor_batch::Check::default()).unwrap();
            }
        });
        assert_eq!(
            c.past,
            Past { tables: 1, entries: 14, attempts: 14, unneeded: 0, undetermined: 14, as_data: 14 },
            "the draw reads data: {draw_reads_data}"
        );
    }
}

/// Off, the trace keeps no state for what a submission needs, during it or after (#15).
#[test]
fn the_trace_off_keeps_nothing_of_what_a_submission_needs() {
    use super::super::descriptor_trace::{Submission, needs_held, on};
    if on() {
        return; // BAREMETAL_TRACE_DESCRIPTORS is set for the whole test process.
    }
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 32];
    let heap = constant_views(&h, &mut slots);
    let submission = Submission;
    draw(&h, &heap, 0, &reading(2));
    super::super::descriptor_trace::heap_reads(Some(heap.start), None);
    // Asked before the submission ends, which would drop what it held.
    assert!(!needs_held());
    drop(submission);
    assert!(!needs_held());
    assert_eq!(h.backend.writes.get(), 16, "mirrored as usual");
}

#[test]
#[cfg(target_os = "macos")]
fn importing_heap_views_realizes_only_small_uav_only_textures() {
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
    use crate::descriptor::{self, View};
    use crate::native::{textures::TextureInfo, title::Title};

    const MIB: u64 = 1 << 20;
    for (width, height, mips, flags, limit, expected) in [
        (256, 256, 6, 4, MIB, true),
        (256, 256, 6, 4, 0, false),
        (512, 1024, 1, 4, MIB, true),
        (512, 1024, 2, 4, MIB, false),
        (256, 256, 6, 0, MIB, false),
        (256, 256, 6, 5, MIB, false),
        (256, 256, 6, 6, MIB, false),
    ] {
        let mut title = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let mut slots = [0u32; 16];
        let start = slots.as_mut_ptr() as u64;
        let key = start as usize;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width, height, depth: 1, mips,
            element_bytes: 2, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        title.texture_created(key, TextureInfo {
            dimension: Dimension::Tex2d, format: 57, width, height, depth_or_layers: 1,
            flags, memory: std::ptr::null(), size: layout.size as usize, layout,
        });
        // Records already in the title heap when the backend heap is first made.
        descriptor::record(start, View::Shader(key, None));
        descriptor::record(start + 32, View::Unordered(key, 0, Some([57, 4, 0, 0, 0, 0, 0, 0, 0, 0])));
        let heap = title.host.heap(HeapKind::Resource, start, 2).unwrap();
        title.mirror_heap_contents(&heap, limit);
        descriptor::forget(key);

        assert_eq!(title.host.knows(key), expected, "{width}x{height}, {mips} mips, flags {flags:#x}, limit {limit}");
        assert_eq!(heap.shown(0), expected.then_some(key));
        assert_eq!(heap.shown(1), expected.then_some(key));
    }
}

#[test]
fn texture_eviction_retires_each_cleared_heap_before_returning() {
    use crate::descriptor::{View, record};

    let host = NativeHost::new(Recording::default());
    let records = [0u32; 32];
    let start = records.as_ptr() as u64;
    let key = start as usize;
    let first = host.heap(HeapKind::Resource, start, 2).unwrap();
    let second = host.heap(HeapKind::Resource, start + 64, 1).unwrap();
    let unused = host.heap(HeapKind::Resource, start + 96, 1).unwrap();
    host.register_texture(key, &Rc::new(11));
    for address in [start, start + 32, start + 64] {
        record(address, View::Shader(key, None));
        assert!(host.mirror(address).unwrap());
    }
    assert!(host.texture_in_use(key));
    assert_eq!(first.heap.borrow()[&0], (11, u32::MAX));
    assert_eq!(first.heap.borrow()[&1], (11, u32::MAX));
    assert_eq!(second.heap.borrow()[&0], (11, u32::MAX));

    *host.backend.flushed_heaps.borrow_mut() = Some(Vec::new());
    host.evict_texture(key);

    assert!(host.is_evicted(key));
    assert!(!host.texture_in_use(key));
    let mut flushed = host.backend.flushed_heaps.take().unwrap();
    flushed.sort_unstable();
    let mut expected = [
        (&first.heap as *const Heap as usize, 0),
        (&second.heap as *const Heap as usize, 0),
    ];
    expected.sort_unstable();
    assert_eq!(flushed, expected);
    assert!(unused.heap.borrow().is_empty());
    crate::descriptor::forget(key);
}

#[test]
fn register_texture_keeps_gone_entries_until_remirror_shown_rewrites_them() {
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let key = start as usize ^ 0x55aa;
    let first = Rc::new(11);
    let second = Rc::new(22);
    h.register_texture(key, &first);
    crate::descriptor::record(start + 7 * 32, crate::descriptor::View::Shader(key, None));
    assert!(h.mirror(start + 7 * 32).unwrap());
    assert_eq!(heap.heap.borrow()[&7], (11, u32::MAX));

    // Evicting clears slot 7 and moves it to `gone`; slot 7 is never inside a bound table.
    h.evict_texture(key);
    assert_eq!(heap.heap.borrow()[&7], (0, 0));
    assert_eq!(heap.shows_at(7), None);

    // Re-registering drops old stamps while preserving `gone` for `remirror_shown` (#230).
    h.register_texture(key, &second);
    assert_eq!(h.remirror_shown(key), 1);
    assert_eq!(heap.shows_at(7), Some(key));
    assert_eq!(heap.heap.borrow()[&7], (22, u32::MAX));
    crate::descriptor::forget(key);
}

#[test]
fn writable_twin_shader_views_keep_their_mips_and_swizzle() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    h.backend.capture_details.set(true);
    let records = [0u32; 24];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 3).unwrap();
    let key = start as usize;
    let desc = TextureDesc { mips: 4, ..TextureDesc::d2(Format::D32Float, 8, 8) };
    let depth = h.texture(&desc).unwrap();
    h.register_texture(key, &depth);
    h.register_depth(key, &depth, &desc);
    let mapping = (1 << 12) | 4 | (5 << 3) | (1 << 9);
    let views = [
        View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
        View::Shader(key, Some([41, 4, mapping, 0, 0, 4, 0, 0, 0, 0])),
        View::Shader(key, Some([41, 4, mapping, 0, 1, 2, 0, 1.5f32.to_bits(), 0, 0])),
    ];
    for (index, view) in views.into_iter().enumerate() {
        let handle = start + index as u64 * 32;
        crate::descriptor::record(handle, view);
        assert!(h.mirror(handle).unwrap());
    }
    for (index, mips, lod) in [(1, (0, 4), 0f32), (2, (1, 2), 0.5f32)] {
        assert_eq!(heap.twin_srvs.borrow().get(&index), Some(&key));
        let detail = h.backend.capture_descriptor(&heap.heap, index).2.unwrap();
        let expected = ViewDesc {
            format: Format::R32Float, dim: None, mips, slices: (0, 1), swizzle: [4, 5, 0, 1],
        };
        assert_eq!(*detail, EntryDetail::Image(Some(expected), lod.to_bits()));
    }
    let twins = h.twins.borrow();
    let twin = twins[&key].as_ref().unwrap();
    for to_depth in [false, true] {
        let ops = twin.copy(to_depth);
        assert_eq!(ops.len(), 4);
        for (mip, op) in ops.iter().enumerate() {
            assert!(matches!(op, BlitOp::CopyDepthPlane {
                mip: level, to_texture, stencil: false, ..
            } if *level == mip && *to_texture == to_depth));
        }
    }
    crate::descriptor::forget(key);
}

#[test]
fn execute_remirrors_bindless_depth_srv_after_first_twin() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    let q = h.backend.create_queue().unwrap();
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let key = start as usize ^ 0x77cc;
    let desc = TextureDesc::d2(Format::D32Float, 8, 8);
    let depth = h.texture(&desc).unwrap();
    h.register_texture(key, &depth);
    h.register_depth(key, &depth, &desc);

    // Bindless slot 5 mirrors a colour SRV before any UAV creates a writable twin.
    crate::descriptor::record(start + 5 * 32, View::Shader(key, Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0])));
    assert!(h.mirror(start + 5 * 32).unwrap());
    assert_eq!(heap.heap.borrow()[&5], (*depth, u32::MAX));
    assert_eq!(heap.depth_srvs.borrow().get(&5), Some(&key));
    assert!(!heap.twin_srvs.borrow().contains_key(&5));

    // Slot 0 mirrors the first UAV, creating the twin.
    crate::descriptor::record(start, View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])));
    assert!(h.mirror(start).unwrap());
    let twin_id = heap.heap.borrow()[&0].0;
    assert_ne!(twin_id, *depth);

    // Execute with no bound tables: `flush_twin_remirror` still updates bindless slot 5 (#230).
    let empty = NativeList::default();
    h.execute(&q, &[&empty], &[], &[]).unwrap();
    assert_eq!(heap.heap.borrow()[&5].0, twin_id);
    assert_eq!(heap.twin_srvs.borrow().get(&5), Some(&key));
    assert!(!heap.depth_srvs.borrow().contains_key(&5));
    crate::descriptor::forget(key);
}

/// Releasing a depth texture while its key is queued in `twin_remirror` must not drain the new
/// `gone` list at the next `execute`, so a texture recreated at `key` still re-mirrors (#268).
#[test]
fn releasing_a_queued_twin_remirror_preserves_gone_entries_for_recreated_texture() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    let q = h.backend.create_queue().unwrap();
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let key = start as usize ^ 0x77cd;
    let desc = TextureDesc::d2(Format::D32Float, 8, 8);
    let depth = h.texture(&desc).unwrap();
    h.register_texture(key, &depth);
    h.register_depth(key, &depth, &desc);

    crate::descriptor::record(start + 5 * 32, View::Shader(key, Some([41, 4, 0, 0, 0, 1, 0, 0, 0, 0])));
    assert!(h.mirror(start + 5 * 32).unwrap());
    crate::descriptor::record(start, View::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0])));
    assert!(h.mirror(start).unwrap());

    // Release `key` before `execute` runs `flush_twin_remirror`: slot 5 is cleared into `gone`.
    h.release_resource(key);
    assert!(!heap.gone_of(key).is_empty());

    let empty = NativeList::default();
    h.execute(&q, &[&empty], &[], &[]).unwrap();
    assert_eq!(
        heap.gone_of(key),
        vec![0, 5],
        "flush_twin_remirror must not eat a released key's gone list"
    );

    // Recreate a depth texture at `key`: `remirror_shown` still sees slots 0 and 5 in `gone`,
    // creates `depth2`'s writable twin for slot 0's UAV, and mirrors slot 5's SRV to that twin.
    let depth2 = h.texture(&desc).unwrap();
    h.register_texture(key, &depth2);
    h.register_depth(key, &depth2, &desc);
    h.remirror_shown(key);
    let new_twin_id = heap.heap.borrow()[&0].0;
    assert_ne!(new_twin_id, 0);
    assert_ne!(new_twin_id, *depth2);
    assert_eq!(heap.shows_at(5), Some(key));
    assert_eq!(heap.heap.borrow()[&5], (new_twin_id, u32::MAX));
    crate::descriptor::forget(key);
}

/// `refresh_spans` tries a heap entry left with the null view (its buffer view's memory was not
/// mapped) again only when the mappings over that view's range changed, or the host registered
/// buffers of its own, and goes through the entries that show a span only when a span was made
/// again or went stale: a remap elsewhere, which the world makes before nearly every submission,
/// mirrors nothing and looks at no entry, a page mapped under some null views brings just those
/// back, and a page remapped under a span writes its entry again.
#[test]
fn null_view_entries_are_tried_again_only_where_their_memory_changed() {
    use crate::descriptor::View;
    use super::{SPANNED_LOOKS, SPAN_REFRESH_TRIED};
    let mut h = NativeHost::new(Recording::default());
    let records = [0u32; 128];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    let own = vec![0u8; 1 << 17];
    let own_at = (own.as_ptr() as u64 + 0xFFFF) & !0xFFFF;
    let write = |h: &mut NativeHost<Recording>, index: usize, view: View| {
        let handle = start + index as u64 * 32;
        crate::descriptor::record(handle, view);
        h.mirror(handle)
    };
    // Three views of one unmapped page and one of memory that is the host's own later.
    for i in 0..3 {
        assert!(write(&mut h, i, View::Constant(0x7000_0010 + 64 * i as u64, 64)).is_err());
    }
    assert!(write(&mut h, 3, View::Constant(own_at + 16, 64)).is_err());
    assert_eq!(heap.unmapped.borrow().len(), 4);
    // Entry 4: a view over two pages of two pools, shown through a span.
    let a = PoolInfo { id: 2, base: 0x4000_0000, len: 65536, memory_entry: None };
    let b = PoolInfo { id: 3, base: 0x4100_0000, ..a };
    let c = PoolInfo { id: 4, base: 0x4200_0000, ..a };
    h.memory.mapped(0x7100_0000, 65536, &a, 0);
    h.memory.mapped(0x7101_0000, 65536, &b, 0);
    assert!(write(&mut h, 4, View::Constant(0x7100_fff0, 64)).unwrap());
    let old_span = heap.spanned.borrow()[&4];
    h.refresh_spans();
    let tried = || SPAN_REFRESH_TRIED.with(std::cell::Cell::get);
    let looks = || SPANNED_LOOKS.with(std::cell::Cell::get);

    // A page mapped elsewhere: no null-view entry is over it.
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 1 << 20, memory_entry: None };
    h.memory.mapped(0x5000_0000, 65536, &pool, 0);
    let (before, looked) = (tried(), looks());
    h.refresh_spans();
    assert_eq!(tried() - before, 0, "nothing changed under the null views");
    assert_eq!(looks() - looked, 0, "no span was made again or went stale");
    assert_eq!(heap.unmapped.borrow().len(), 4);

    // The page under the first three: those three, and they resolve.
    h.memory.mapped(0x7000_0000, 65536, &pool, 65536);
    let before = tried();
    h.refresh_spans();
    assert_eq!(tried() - before, 3, "the entries over the page mapped");
    assert_eq!(heap.heap.borrow()[&1], (pool.base + 65536 + 0x50, 64));
    assert_eq!(heap.unmapped.borrow().keys().copied().collect::<Vec<_>>(), [3]);

    // Memory the host registers as its own: the rest are tried at the next change, anywhere.
    h.register_own_buffer(0xC0DE, own_at, 65536);
    h.memory.mapped(0x5001_0000, 65536, &pool, 2 * 65536);
    let before = tried();
    h.refresh_spans();
    assert_eq!(tried() - before, 1, "every entry left, once the host's own buffers changed");
    assert!(heap.unmapped.borrow().is_empty(), "the view of the host's own memory resolves");

    // Another pool's page in place of the span's second: its entry is written again.
    h.memory.mapped(0x7101_0000, 65536, &c, 0);
    let (before, looked) = (tried(), looks());
    h.refresh_spans();
    assert_eq!((tried() - before, looks() - looked), (1, 1), "the entry of the stale span");
    assert_ne!(heap.spanned.borrow()[&4], old_span, "the entry shows the span made again");
    drop(own);
}

#[test]
fn pool_release_clears_pairs_mirror_cache_and_zeroed_title_views_before_unmap() {
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    h.fast_buffers = false;
    h.backend.capture_details.set(true);
    const PAGE: usize = 65536;
    const VA: usize = 0x23_5000_0000;
    let pool = PoolInfo { id: 88, base: 0x3000_0000, len: PAGE, memory_entry: None };
    h.memory.pool_created(&pool);
    h.memory.mapped(VA, PAGE, &pool, 0);

    let mut records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    // Write the pool-offset contract pair for `pool` into `heap`'s reserved slots.
    let _ = h.memory_table(&heap).unwrap();
    h.write_pairs(&heap).unwrap();
    let pair_slot = super::addr::pair_index(heap.count as u32, 1) as usize;
    assert_eq!(heap.heap.borrow()[&pair_slot].0, pool.base, "pair 1 points at the pool");

    // Mirror slot 0 and slot 1 into `pool` (with `fast_buffers = false` so `mirror_cache` caches them).
    crate::descriptor::record(start, crate::descriptor::View::Constant(VA as u64, 64));
    crate::descriptor::record(start + 32, crate::descriptor::View::Constant(VA as u64 + 64, 64));
    assert!(h.mirror(start).unwrap());
    assert!(h.mirror(start + 32).unwrap());
    assert_eq!(h.mirror_cache.borrow().len(), 2, "mirror_cache retained both pool descriptors");

    crate::native::memory::LET_GO.with(|l| l.borrow_mut().clear());
    h.memory.pool_released(&pool);

    // Calling `forget_released` before `execute` (as `resolve`/`mirror` do) must immediately purge
    // `mirror_cache` and overwrite the released pool's pair slots with null, WITHOUT unmapping
    // the pool before `follow_title_pages` has run.
    h.forget_released();
    assert!(h.mirror_cache.borrow().is_empty(), "stale pool descriptors must leave mirror_cache on release");
    assert_eq!(heap.heap.borrow()[&pair_slot].1, 0, "released pair SRV must be overwritten with null");
    assert_eq!(heap.heap.borrow()[&(pair_slot + 1)].1, 0, "released pair UAV must be overwritten with null");
    assert!(
        crate::native::memory::LET_GO.with(|l| l.borrow().is_empty()),
        "pool must not unmap before follow_title_pages clears stale heap entries"
    );

    // Title zeroes slot 1's 12-byte record after releasing the pool so `mirror` returns `Ok(false)`.
    records[8..11].fill(0);
    h.execute(&(), &[], &[], &[]).unwrap();

    assert_eq!(heap.heap.borrow()[&0].1, 0, "slot 0 still-valid record became null view");
    assert_eq!(heap.heap.borrow()[&1], (0, 0), "slot 1 zeroed record must be cleared, not left showing the pool");
    assert_eq!(
        h.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, 1)],
        EntryDetail::Clear,
        "slot 1 must invoke clear_entry"
    );
    assert!(heap.title_views.borrow().get(&1).is_none());
    assert!(h.backend.flush_calls.get() >= 1, "dirty heaps must be flushed before unmapping the pool");
    assert!(h.backend.reclaims.get() >= 1, "completed backend queue must be drained before unmapping");
    assert_eq!(crate::native::memory::LET_GO.with(|l| l.borrow().clone()), [pool.id]);
}

#[test]
fn invalidated_title_aliases_stay_held_in_held_pools_until_gpu_work_completes() {
    let h = NativeHost::new(Recording::default());
    h.backend.work.set(Some((5, 0)));
    const PAGE: usize = 65536;
    const VA: usize = 0x23_5100_0000;
    let pool = PoolInfo { id: 89, base: 0x3100_0000, len: 2 * PAGE, memory_entry: None };
    h.memory.pool_created(&pool);
    // Two non-adjacent runs of `pool` so `title_alias` creates an alias wrap.
    h.memory.mapped(VA, PAGE, &pool, PAGE);
    h.memory.mapped(VA + PAGE, PAGE, &pool, 0);

    let alias_weak = {
        let (buf, _, _) = h.title_alias((VA + PAGE - 16) as u64, 64).expect("alias wrap");
        Rc::downgrade(&buf)
    };
    assert_eq!(h.aliases.borrow().len(), 1);
    crate::native::memory::LET_GO.with(|l| l.borrow_mut().clear());

    h.memory.pool_released(&pool);
    h.execute(&(), &[], &[], &[]).unwrap();
    assert!(h.aliases.borrow().is_empty(), "invalidated alias leaves self.aliases");
    assert!(
        alias_weak.upgrade().is_some(),
        "invalidated title_alias buffer must stay held in held_pools while work 5 is in flight"
    );
    assert!(crate::native::memory::LET_GO.with(|l| l.borrow().is_empty()));

    h.backend.work.set(Some((6, 5)));
    h.execute(&(), &[], &[], &[]).unwrap();
    assert!(alias_weak.upgrade().is_none(), "invalidated alias drops once work 5 completes");
    assert_eq!(crate::native::memory::LET_GO.with(|l| l.borrow().clone()), [pool.id]);
}

#[test]
fn releasing_an_own_buffer_clears_its_heap_entries_and_bypasses_mirror_cache() {
    for fast_buffers in [false, true] {
        let mut h = NativeHost::new(Recording::default());
        h.fast_buffers = fast_buffers;
        h.cache_mirrors = true;
        h.backend.capture_details.set(true);
        let records = vec![0u32; 8 * 4];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let own = vec![0u8; 2 << 16];
        let own_at = (own.as_ptr() as u64 + 65535) & !65535;
        const KEY: usize = 0xBEEF_0001;
        h.register_own_buffer(KEY, own_at, 65536);

        // Slot 0: raw SRV of KEY; Slot 1: CBV by raw address into KEY; Slot 2: typed buffer SRV.
        let mut typed_srv = [0u32; 10];
        (typed_srv[0], typed_srv[1], typed_srv[6]) = (41, 1, 16); // R32_FLOAT typed buffer
        crate::descriptor::record(start, crate::descriptor::View::Shader(KEY, None));
        crate::descriptor::record(start + 32, crate::descriptor::View::Constant(own_at + 0x100, 64));
        crate::descriptor::record(start + 64, crate::descriptor::View::Shader(KEY, Some(typed_srv)));

        assert!(h.mirror(start).unwrap());
        assert!(h.mirror(start + 32).unwrap());
        assert!(h.mirror(start + 64).unwrap());
        assert!(h.mirror_cache.borrow().is_empty(), "own_buffer descriptors must never enter mirror_cache (fast_buffers={fast_buffers})");
        assert!(heap.typed_pending.borrow().contains(2));

        h.release_resource(KEY);
        assert_eq!(h.cleared(), 3, "every heap entry showing the released own_buffer must be cleared");
        for i in 0..3 {
            assert_eq!(heap.heap.borrow()[&i], (0, 0), "slot {i} must be cleared");
            assert_eq!(
                h.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, i)],
                EntryDetail::Clear,
                "slot {i} must record Clear",
            );
            assert!(heap.mirrored.borrow().get(&i).is_none(), "slot {i} stamp must be dropped");
        }
        assert!(!heap.typed_pending.borrow().contains(2), "pending typed bit must be cleared");
        assert!(h.mirror(start + 32).is_err(), "stale CBV into released own_buffer must not replay");
        drop(own);
    }
}

#[test]
fn own_buffer_backing_memory_waits_for_in_flight_work_and_idle_heap_flush() {
    let h = NativeHost::new(Recording::default());
    let records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let _heap = h.heap(HeapKind::Resource, start, 4).unwrap();

    // Case A: mirrored into heap, released while GPU work 1 is in flight.
    let freed_a = Arc::new(AtomicBool::new(false));
    let raw_a = {
        let f = freed_a.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || f.store(true, Ordering::Release))
    };
    let addr_a = raw_a.address();
    const KEY_A: usize = 0xBEEF_0010;
    h.register_own_buffer(KEY_A, addr_a, 65536);
    h.backend.work.set(Some((1, 0)));
    crate::descriptor::record(start, crate::descriptor::View::Constant(addr_a, 64));
    assert!(h.mirror(start).unwrap());

    h.release_resource(KEY_A);
    assert_eq!(h.cleared(), 1);
    assert_eq!(h.backend.flushes.get(), 1, "release flushes the heap holding cleared own_buffer entries");
    assert!(h.defer_or_return_memory(raw_a).is_none(), "backing memory must stay held while work 1 is in flight");
    assert!(!freed_a.load(Ordering::Acquire));

    // Unrelated memory frees immediately even while KEY_A is still held in flight.
    let freed_other = Arc::new(AtomicBool::new(false));
    let raw_other = {
        let f = freed_other.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || f.store(true, Ordering::Release))
    };
    let returned = h.defer_or_return_memory(raw_other).expect("unrelated memory must not be deferred");
    drop(returned);
    assert!(freed_other.load(Ordering::Acquire));

    assert!(h.take_ready_memory().is_empty(), "work 1 has not finished yet");
    assert!(!freed_a.load(Ordering::Acquire));
    h.backend.work.set(Some((1, 1)));
    let ready = h.take_ready_memory();
    assert_eq!(ready.len(), 1);
    drop(ready);
    assert!(freed_a.load(Ordering::Acquire), "backing memory frees once work 1 completes");

    // Case B: slot overwritten by a pool buffer BEFORE release (leaving the old wrap in `retired_bufs`
    // on an idle heap so `take_own_entries` is empty at release time).
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, 65536, &pool, 0);
    let freed_b = Arc::new(AtomicBool::new(false));
    let raw_b = {
        let f = freed_b.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || f.store(true, Ordering::Release))
    };
    let addr_b = raw_b.address();
    const KEY_B: usize = 0xBEEF_0011;
    h.register_own_buffer(KEY_B, addr_b, 65536);
    h.backend.work.set(Some((2, 1)));
    crate::descriptor::record(start + 32, crate::descriptor::View::Constant(addr_b, 64));
    assert!(h.mirror(start + 32).unwrap());
    // Overwrite slot 1 with a pool buffer before releasing KEY_B.
    crate::descriptor::record(start + 32, crate::descriptor::View::Constant(0x7000_0000, 64));
    assert!(h.mirror(start + 32).unwrap());

    h.release_resource(KEY_B);
    assert!(h.defer_or_return_memory(raw_b).is_none(), "overwritten retired wrap must still hold backing memory until work 2 finishes");
    assert!(!freed_b.load(Ordering::Acquire));
    h.backend.work.set(Some((2, 2)));
    let ready = h.take_ready_memory();
    assert_eq!(ready.len(), 1, "take_ready_memory must flush idle dirty heaps so overwritten wraps can release");
    drop(ready);
    assert!(freed_b.load(Ordering::Acquire));
    assert!(!has_live_own_wraps(), "all tracked wrap guards must be reclaimed");
}

#[test]
fn heap_memory_backing_multiple_placed_own_buffers_waits_for_every_wrap() {
    let h = NativeHost::new(Recording::default());
    let freed = Arc::new(AtomicBool::new(false));
    let raw_heap = {
        let f = freed.clone();
        crate::resource::RawMemory::zeroed_with_drop(128 << 10, 65536, move || f.store(true, Ordering::Release))
    };
    let base = raw_heap.address();
    const PLACED_1: usize = 0xBEEF_0020;
    const PLACED_2: usize = 0xBEEF_0021;
    h.register_own_buffer(PLACED_1, base, 65536);
    h.register_own_buffer(PLACED_2, base + 65536, 65536);

    // Wrap and release PLACED_1 at work mark 1, then PLACED_2 at work mark 2.
    h.backend.work.set(Some((1, 0)));
    let _ = h.resolve(base, 64).unwrap();
    h.release_resource(PLACED_1);

    h.backend.work.set(Some((2, 0)));
    let _ = h.resolve(base + 65536, 64).unwrap();
    h.release_resource(PLACED_2);

    assert!(h.defer_or_return_memory(raw_heap).is_none());
    h.backend.work.set(Some((2, 1)));
    assert!(h.take_ready_memory().is_empty(), "shared heap memory must wait for PLACED_2 at mark 2");
    assert!(!freed.load(Ordering::Acquire));

    h.backend.work.set(Some((2, 2)));
    let ready = h.take_ready_memory();
    assert_eq!(ready.len(), 1);
    drop(ready);
    assert!(freed.load(Ordering::Acquire));
}

/// `BAREMETAL_ENTRY_CACHE`: the same view ticket written to another slot answers from what was
/// kept and leaves the same entry; another pool-table generation resolves again; verify mode
/// finds nothing different.
#[test]
fn a_rewritten_ticket_hits_the_entry_cache_until_the_pool_table_changes() {
    const PAGE: usize = 65536;
    const VA: usize = 0x7300_0000;
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
    for mode in [EntryMode::On, EntryMode::Verify] {
        let h = NativeHost::new(Recording::default());
        h.entry_mode.set(mode);
        h.memory.mapped(VA, PAGE, &pool, 0);
        let step = NativeHost::<Recording>::step(HeapKind::Resource) as usize;
        let records = [0u32; 64];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[6], view[8], view[10]) = (1, 64, 1, (VA + 256) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start);
        assert!(h.mirror(start).unwrap());
        assert_eq!(h.quick_mirrored.get(), 1);
        assert_eq!(h.entry_hits.get(), 0, "the first resolution is made, not kept");
        let first = heap.heap.borrow()[&0];
        // The title writes the same ticket into slot 1.
        let at = |i: usize| start + (i * step) as u64;
        unsafe { (at(1) as *mut [u8; 12]).write_unaligned((start as *const [u8; 12]).read_unaligned()) };
        assert!(h.mirror(at(1)).unwrap());
        assert_eq!(h.entry_hits.get(), 1, "{mode:?}");
        assert_eq!(heap.heap.borrow()[&1], first);
        // Another page under the range: not answered from what was kept.
        h.memory.mapped(VA, PAGE, &pool, 2 * PAGE);
        unsafe { (at(2) as *mut [u8; 12]).write_unaligned((start as *const [u8; 12]).read_unaligned()) };
        assert!(h.mirror(at(2)).unwrap());
        assert_eq!(h.entry_hits.get(), 1, "a generation bump must resolve again");
        assert_eq!(heap.heap.borrow()[&2].0, first.0 + 2 * PAGE);
        // The new resolution is kept in turn.
        unsafe { (at(3) as *mut [u8; 12]).write_unaligned((start as *const [u8; 12]).read_unaligned()) };
        assert!(h.mirror(at(3)).unwrap());
        assert_eq!(h.entry_hits.get(), 2);
        assert_eq!(heap.heap.borrow()[&3], heap.heap.borrow()[&2]);
        assert_eq!(h.entry_missed.get(), 0, "{mode:?}");
        h.drop_heap(start);
    }
}

/// Astra A01: a dispatch's table scan reads at least `TABLE_CHECK` entries, so an unordered access
/// view in an entry the shader never declares is noted written as well. Under
/// `BAREMETAL_UAV_DECLARED_ONLY=1` only the entries the shader's metadata declares are.
#[cfg(target_os = "macos")]
#[test]
fn a_dispatch_notes_a_neighbour_view_its_shader_does_not_declare() {
    use super::super::textures::switch;
    use crate::descriptor::View;
    let mut slots = vec![0u32; 8 * 4];
    let start = slots.as_mut_ptr() as u64;
    crate::descriptor::record(start, View::Unordered(0x5e00_0110, 0, None));
    crate::descriptor::record(start + 32, View::Unordered(0x5e00_0120, 0, None));
    // The shader reads one entry of the table at root slot 0.
    let binding = Binding { table_entries: vec![(0, 1)], ..Binding::default() };
    for declared_only in [false, true] {
        let _on = switch::force(if declared_only { switch::UAV_DECLARED_ONLY } else { 0 });
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.record_loads) = (true, true);
        let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
        h.note_written(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        let mut got = h.take_gpu_written();
        got.sort_unstable();
        if declared_only {
            assert_eq!(got, [0x5e00_0110], "only the declared entry");
        } else {
            assert_eq!(got, [0x5e00_0110, 0x5e00_0120], "the undeclared neighbour too");
        }
        // No metadata for the table: the floor as before.
        h.note_written(&[Some(Root::Table(heap.clone(), 0))], None);
        assert_eq!(h.take_gpu_written().len(), 2, "no metadata: at least TABLE_CHECK entries");
    }
    drop(slots);
}

#[test]
fn written_memo_matches_ordered_clone_keys_and_follows_clean_dependencies() {
    use crate::descriptor::{VIEW_LOCKS, View, record};
    use mirror_cache::PrepMode;

    let mut h = NativeHost::new(Recording::default());
    h.record_loads = true;
    h.dense_entries = true;
    let mut slots = vec![0u32; 8 * 16];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    assert!(h.records_readable(&heap));
    let table = (start, Rc::as_ptr(&heap).cast(), 0, 16);
    let (a, b) = (0x5e00_e110, 0x5e00_e120);
    let mut desc = [0; 14];
    desc[0] = 3;
    let mut view = [0; 16];
    view[10] = 0xa000;
    record(start, View::Unordered(a, 0, None));
    record(start + 32, View::Placed(true, desc, view));
    record(start + 64, View::Unordered(a, 0, None));
    record(start + 96, View::Shader(b, None));
    record(start + 128, View::Placed(false, desc, view));
    let capture = |host: &NativeHost<Recording>| {
        let mut keys = Vec::new();
        host.append_table_written(&heap, 0..16, &mut keys);
        keys
    };
    h.note_written_memo = PrepMode::Off;
    let old = capture(&h);
    let placed = super::super::textures::placed_key(0xa000, &desc);
    assert_eq!(old, [a, placed, a]);

    h.note_written_memo = PrepMode::On;
    let scan = |expected: &[usize], locks| {
        VIEW_LOCKS.set(0);
        assert_eq!(capture(&h), expected);
        assert_eq!(VIEW_LOCKS.get(), locks);
    };
    let mark = || h.clean_tables.mark(table, h.batch_dependencies());
    {
        let _scope = h.clean_tables.begin(true);
        mark();
        scan(&old, 1);
        scan(&old, 0);

        record(start + 64, View::Unordered(b, 0, None));
        let deps = h.batch_dependencies();
        let _ = h.mirror(start + 64);
        assert_eq!(h.batch_dependencies(), deps);
        mark();
        let updated = [a, placed, b];
        scan(&updated, 1);
        scan(&updated, 0);

        h.register_buffer(b, 0x8000, 16);
        mark();
        scan(&updated, 1);
        scan(&updated, 0);

        let pool = PoolInfo { id: 1, base: slots.as_ptr() as usize, len: slots.len() * 4, memory_entry: None };
        h.memory.mapped(0x10000, pool.len, &pool, 0);
        mark();
        scan(&updated, 1);
        scan(&updated, 0);

        h.spans_made.set(h.spans_made.get() + 1);
        mark();
        scan(&updated, 1);
        scan(&updated, 0);
    }
    {
        let _next = h.clean_tables.begin(true);
        mark();
        scan(&[a, placed, b], 1);
        // A plain descriptor store can bypass the host's invalidation hook.
        slots.copy_within(0..8, 16);
        scan(&old, 1);
        scan(&old, 0);
    }

    h.note_written_memo = PrepMode::Verify;
    let _scope = h.clean_tables.begin(true);
    h.clean_tables.mark(table, h.batch_dependencies());
    VIEW_LOCKS.set(0);
    assert_eq!(capture(&h), old);
    assert_eq!(capture(&h), old);
    // The reference decodes in place too (origin's note_written), one lock a capture.
    assert_eq!(VIEW_LOCKS.get(), 3, "verify decodes the candidate once and the reference both times");
}

#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn note_written_memo_command_benchmark() {
    use crate::descriptor::{View, record};
    use mirror_cache::PrepMode;
    use std::{hint::black_box, time::Instant};

    const CLEAN: usize = 96;
    const FRESH: usize = 16;
    const COMMANDS: usize = 256;
    const REPEATS: usize = 128;
    const COUNT: usize = CLEAN + FRESH * COMMANDS;
    let mut h = NativeHost::new(Recording::default());
    h.record_loads = true;
    h.dense_entries = true;
    let mut slots = vec![[0u32; 8]; COUNT];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, COUNT).unwrap();
    assert!(h.records_readable(&heap));
    let mut desc = [0; 14];
    desc[0] = 3;
    record(start, View::Placed(false, desc, [0; 16]));
    record(start + 32, View::Unordered(0x5e00_e210, 0, None));
    let [srv, uav] = [slots[0], slots[1]];
    for (i, slot) in slots.iter_mut().enumerate() {
        *slot = if i % 29 == 0 { uav } else { srv };
    }
    let roots: Vec<_> = (0..COMMANDS)
        .map(|i| [Some(Root::Table(heap.clone(), 0)), Some(Root::Table(heap.clone(), CLEAN + i * FRESH))])
        .collect();
    let binding = Binding { table_entries: vec![(0, CLEAN), (1, FRESH)], ..Binding::default() };
    let mut measure = |mode| {
        h.note_written_memo = mode;
        let start_time = Instant::now();
        for _ in 0..REPEATS {
            let _scope = h.clean_tables.begin(true);
            h.clean_tables.mark((start, Rc::as_ptr(&heap).cast(), 0, COUNT), h.batch_dependencies());
            for root in black_box(&roots) {
                h.note_written(root, Some(&binding));
            }
        }
        let ns = start_time.elapsed().as_nanos() as f64 / (COMMANDS * REPEATS) as f64;
        assert_eq!(h.gpu_written.borrow().len(), 1);
        ns
    };
    let mut off = [0.0; 7];
    let mut on = [0.0; 7];
    for (a, b) in off.iter_mut().zip(&mut on) {
        *a = measure(PrepMode::Off);
        *b = measure(PrepMode::On);
    }
    off.sort_by(f64::total_cmp);
    on.sort_by(f64::total_cmp);
    println!("note-written memo median ns/command: off {:.1}, on {:.1}", off[3], on[3]);
    black_box(slots);
}

#[test]
fn note_written_fast_skips_duplicate_clean_inserts_and_tracks_epoch() {
    use crate::descriptor::{View, record};
    use super::super::command_verify::PrepMode;

    let mut h = NativeHost::new(Recording::default());
    h.record_loads = true;
    h.dense_entries = true;
    h.note_written_memo = PrepMode::On;
    h.note_written_fast = PrepMode::On;

    let mut slots = vec![[0u32; 8]; 16];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    assert!(h.records_readable(&heap));
    record(start, View::Unordered(0x1111_0000, 0, None));
    record(start + 32, View::Unordered(0x2222_0000, 0, None));

    let root = [Some(Root::Table(heap.clone(), 0))];
    {
        let _scope = h.clean_tables.begin(true);
        h.clean_tables.mark((start, Rc::as_ptr(&heap).cast(), 0, 16), h.batch_dependencies());
        h.note_written(&root, None);
        assert_eq!(h.gpu_written.borrow().len(), 2);

        // Drain gpu_written (bumping note_written_epoch) and verify next note_written re-populates it!
        let drained = h.take_gpu_written();
        assert_eq!(drained.len(), 2);
        assert!(h.gpu_written.borrow().is_empty());

        h.note_written(&root, None);
        assert_eq!(h.gpu_written.borrow().len(), 2);

        // Overwrite slot 1 with another UAV while clean: detected by record compare.
        record(start + 32, View::Unordered(0x3333_0000, 0, None));
        h.note_written(&root, None);
        assert!(h.gpu_written.borrow().contains(&0x3333_0000));
    }
    drop(slots);
}

#[test]
fn note_written_skips_read_only_tables_and_only_scans_uav_slots() {
    use super::super::command_verify::PrepMode;
    use super::super::list::{StageHeapAccess, StageHeapElem};
    use crate::descriptor::{VIEW_LOCKS, View, record};

    let mut h = NativeHost::new(Recording::default());
    h.record_loads = true;
    h.dense_entries = true;
    h.note_written_memo = PrepMode::Off;
    h.collect_written(true);

    let mut slots = vec![[0u32; 8]; 32];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 32).unwrap();
    let (uav0, uav1) = (0x5e00_a001, 0x5e00_b002);
    record(start, View::Unordered(uav0, 0, None));
    record(start + 16 * 32, View::Unordered(uav1, 0, None));
    let root = [Some(Root::Table(heap.clone(), 0)), Some(Root::Table(heap.clone(), 16))];

    // 1. Read-only compute shader: 0 table scans, 0 keys marked.
    let ro = Binding {
        heap_access: StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            bounded: vec![
                StageHeapElem::Table { slot: 0, offset: 0, writes: false },
                StageHeapElem::Table { slot: 1, offset: 0, writes: false },
            ],
        },
        ..Binding::default()
    };
    VIEW_LOCKS.set(0);
    h.note_written(&root, Some(&ro));
    assert_eq!(VIEW_LOCKS.get(), 0, "read-only compute shader must not scan any table");
    assert!(h.take_written().is_empty());

    // 2. Unbounded reads with no table writes (only non-table writes + null sentinel): still skipped.
    let ro_unbounded_reads = Binding {
        heap_access: StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            bounded: vec![
                StageHeapElem::Table { slot: 0, offset: 0, writes: false },
                StageHeapElem::RootPair { dword: 0, writes: true },
                StageHeapElem::Pairs { writes: true },
                StageHeapElem::Fixed { index: baremetal_shader::emit::HEAP_VIEWS - 1, writes: true },
            ],
        },
        ..Binding::default()
    };
    VIEW_LOCKS.set(0);
    h.note_written(&root, Some(&ro_unbounded_reads));
    assert_eq!(VIEW_LOCKS.get(), 0);
    assert!(h.take_written().is_empty());

    // 3. Bounded-UAV compute shader writing only root slot 1: scans slot 1 only, skips slot 0.
    let uav_slot1 = Binding {
        heap_access: StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            bounded: vec![
                StageHeapElem::Table { slot: 0, offset: 0, writes: false },
                StageHeapElem::Table { slot: 1, offset: 0, writes: true },
            ],
        },
        ..Binding::default()
    };
    VIEW_LOCKS.set(0);
    h.note_written(&root, Some(&uav_slot1));
    assert_eq!(VIEW_LOCKS.get(), 1, "only UAV-bearing root slot 1 should be scanned");
    assert_eq!(h.take_written(), [uav1]);

    // 4. Conservative fallbacks: `unbounded_writes: true`, `None`, `split_mesh`, `slot >= 16`, and
    //    non-null `Fixed { writes: true }` all scan every bound resource table.
    let fallbacks = [
        Some(Binding {
            heap_access: StageHeapAccess {
                unbounded: true,
                unbounded_writes: true,
                bounded: vec![StageHeapElem::Table { slot: 1, offset: 0, writes: true }],
            },
            ..Binding::default()
        }),
        None,
        Some(Binding { split_mesh: true, ..ro.clone() }),
        Some(Binding {
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                bounded: vec![StageHeapElem::Table { slot: 16, offset: 0, writes: true }],
            },
            ..Binding::default()
        }),
        Some(Binding {
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                bounded: vec![StageHeapElem::Fixed { index: 0, writes: true }],
            },
            ..Binding::default()
        }),
    ];
    for binding in &fallbacks {
        VIEW_LOCKS.set(0);
        h.note_written(&root, binding.as_ref());
        assert_eq!(VIEW_LOCKS.get(), 2, "conservative fallback must scan both tables");
        let mut got = h.take_written();
        got.sort_unstable();
        assert_eq!(got, [uav0, uav1]);
    }
    drop(slots);
}

#[test]
fn idle_span_buffers_prune_oldest_unreferenced_and_leave_mirror_cache() {
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = true;
    let pool_a = PoolInfo { id: 1, base: 0x1000_0000, len: 0x1_0000, memory_entry: None };
    let pool_b = PoolInfo { id: 2, base: 0x2000_0000, len: 0x1_0000, memory_entry: None };
    const STRIDE: u64 = 0x2_0000;
    const TOTAL: usize = super::IDLE_SPANS + 4;
    for i in 0..TOTAL {
        let va = 0x5_0000_0000usize + i * STRIDE as usize;
        h.memory.mapped(va, 0x1_0000, &pool_a, 0);
        h.memory.mapped(va + 0x1_0000, 0x1_0000, &pool_b, 0);
    }

    let mut records = vec![0u32; 8 * 2];
    let start = records.as_mut_ptr() as u64;
    let _heap = h.heap(HeapKind::Resource, start, 2).unwrap();

    // Slot 0 keeps span 0 referenced in the heap; slot 1 caches span 1 in mirror_cache then overwrites it.
    crate::descriptor::record(start, crate::descriptor::View::Constant(0x5_0000_0000, 0x2_0000));
    assert!(h.mirror(start).unwrap());
    crate::descriptor::record(start + 32, crate::descriptor::View::Constant(0x5_0000_0000 + STRIDE, 0x2_0000));
    assert!(h.mirror(start + 32).unwrap());
    let span1_weak = Rc::downgrade(&h.spans.borrow()[&((0x5_0000_0000 + STRIDE) as usize, 0x2_0000)].buf);
    crate::descriptor::record(start + 32, crate::descriptor::View::Constant(0x5_0000_0000, 0x1_0000));
    assert!(h.mirror(start + 32).unwrap());

    h.submissions.set(1);
    for i in 2..TOTAL - 1 {
        h.resolve(0x5_0000_0000 + i as u64 * STRIDE, 0x2_0000).unwrap();
    }
    // Exercise pruning with a tracked sampler-heap reference without passing a buffer
    // descriptor to the Metal sampler heap's writer.
    let sampler_records = [0u32; 8];
    let sampler_heap = h.heap(HeapKind::Sampler, sampler_records.as_ptr() as u64, 1).unwrap();
    let sampler_span = ((0x5_0000_0000 + 2 * STRIDE) as usize, STRIDE as usize);
    let sampler_version = h.spans.borrow()[&sampler_span].version;
    sampler_heap.spanned.borrow_mut().insert(0, (sampler_span, sampler_version));
    sampler_heap.mark_slot_has_view(0);

    // Span TOTAL - 1 is touched in the current submission (now == 2), so it is not idle yet.
    h.submissions.set(2);
    h.resolve(0x5_0000_0000 + (TOTAL - 1) as u64 * STRIDE, 0x2_0000).unwrap();
    h.backend.work.set(Some((1, 0)));

    assert!(h.span_prune, "idle span pruning is on by default");
    h.span_prune = false;
    h.refresh_spans();
    assert_eq!(h.spans.borrow().len(), TOTAL, "disabling switch skips pruning");

    h.span_prune = true;
    h.refresh_spans();
    let spans = h.spans.borrow();
    assert_eq!(spans.len(), super::IDLE_SPANS);
    assert!(spans.contains_key(&(0x5_0000_0000, 0x2_0000)), "heap-shown span 0 is kept");
    assert!(spans.contains_key(&sampler_span), "sampler-heap reference keeps its span");
    assert!(!spans.contains_key(&((0x5_0000_0000 + STRIDE) as usize, 0x2_0000)), "oldest unreferenced span 1 is pruned");
    assert!(spans.contains_key(&((0x5_0000_0000 + (TOTAL - 1) as u64 * STRIDE) as usize, 0x2_0000)), "current-submission span is kept");
    drop(spans);
    assert!(span1_weak.upgrade().is_some(), "pruned span waits in retired_spans until GPU work completes");

    h.backend.work.set(Some((1, 1)));
    h.submissions.set(3);
    h.refresh_spans();
    assert!(span1_weak.upgrade().is_none(), "retired span and mirror_cache entry are released after work completes");
}

#[test]
fn a_recorded_root_view_resolves_again_after_its_range_loses_an_idle_span() {
    const START: usize = 0x5_0000_0000;
    const PAGE: usize = 0x1_0000;
    const STRIDE: usize = 2 * PAGE;
    let mut h = NativeHost::new(Recording::default());
    h.span_prune = true;
    let first = PoolInfo { id: 1, base: 0x1000_0000, len: PAGE, memory_entry: None };
    let second = PoolInfo { id: 2, base: 0x2000_0000, len: PAGE, memory_entry: None };
    for index in 0..=IDLE_SPANS {
        let va = START + index * STRIDE;
        h.memory.mapped(va, PAGE, &first, 0);
        h.memory.mapped(va + PAGE, PAGE, &second, 0);
        h.resolve(va as u64, STRIDE as u64).unwrap();
    }

    let mut list = NativeList::default();
    list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None }));
    list.set_compute_root_view(0, START as u64);
    list.dispatch(1, 1, 1).unwrap();
    let prepare = || {
        let mut prep_arena = arena::PrepArena::default();
        let mut pass_slabs = arena::PassSlabs::default();
        let prepared = h.prep(&list.cmds[0], &mut prep_arena, &mut pass_slabs, &mut descriptor_batch::Check::default()).unwrap();
        let first_buf = prep_arena.prep_bufs[prepared.bufs.0].clone();
        (prepared, first_buf)
    };
    let (prepared, first_buf) = prepare();
    let span = Rc::downgrade(&h.spans.borrow()[&(START, STRIDE)].buf);
    assert_eq!(prepared.root.0, (first.base as u64).to_le_bytes());
    assert!(!Rc::ptr_eq(&first_buf, &span.upgrade().unwrap()));

    h.backend.work.set(Some((1, 0)));
    h.submissions.set(1);
    h.refresh_spans();
    assert!(!h.spans.borrow().contains_key(&(START, STRIDE)));
    h.backend.work.set(Some((1, 1)));
    h.submissions.set(2);
    h.refresh_spans();
    assert!(span.upgrade().is_none());

    h.memory.mapped(START, PAGE, &second, 0);
    let (prepared_again, second_buf) = prepare();
    assert_eq!(prepared_again.root.0, (second.base as u64).to_le_bytes());
    assert!(!Rc::ptr_eq(&first_buf, &second_buf));
}

#[test]
fn cached_typed_mirror_replays_typed_entry_directly() {
    use mirror_cache::PrepMode;
    for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
        check_cached_typed_mirror(mode);
    }
}

fn check_cached_typed_mirror(mode: mirror_cache::PrepMode) {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    h.quick_run = quick_run::Switch::new(mirror_cache::PrepMode::On);
    h.remirror_fast = quick_run::Switch::new(mode);
    h.guest_mode = mirror_cache::PrepMode::On;
    h.backend.capture_details.set(true);
    let records = [0u32; 32];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
    let view = View::Constant(0, 0);
    let _ = view;
    let mut res = [0u32; 14];
    res[0] = 1;
    let mut desc = [0u32; 16];
    // R32G32B32A32_FLOAT (2) typed buffer, 8 elements.
    (desc[0], desc[1], desc[6]) = (2, 1, 8);
    (desc[10], desc[11]) = (0x7000_0000, 0);
    let typed_view = View::Placed(false, res, desc);

    // Populate slot 0 and promote to populate `c.typed` in mirror_cache.
    crate::descriptor::record(start, typed_view.clone());
    assert!(h.mirror(start).unwrap());
    let binding_typed = Binding {
        table_entries: vec![(0, 4)],
        typed_buffers: true,
        ..Binding::default()
    };
    let binding_raw = Binding {
        table_entries: vec![(0, 4)],
        typed_buffers: false,
        ..Binding::default()
    };
    h.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 0))], Some(&binding_typed), None);
    assert_eq!(h.typed_views(), 1);
    assert!(!heap.typed_pending.borrow().contains(0));

    // Replaying at slot 1 under a non-typed binding keeps lazy typed_pending contract.
    crate::descriptor::record(start + 32, typed_view.clone());
    let writes_before = h.backend.writes.get();
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 1))], Some(&binding_raw));
    assert_eq!(h.backend.writes.get(), writes_before + 1);
    assert!(heap.typed_pending.borrow().contains(1));
    assert_eq!(h.typed_views(), 1);
    assert_eq!(
        h.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, 1)],
        EntryDetail::Buffer(None)
    );

    // Replaying at slot 2 under a typed binding writes `c.typed` in one pass and skips pending.
    crate::descriptor::record(start + 64, typed_view);
    let writes_before = h.backend.writes.get();
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 2))], Some(&binding_typed));
    assert_eq!(h.backend.writes.get(), writes_before + 1);
    assert!(!heap.typed_pending.borrow().contains(2));
    assert_eq!(h.typed_views(), 2);
    assert_eq!(
        h.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, 2)],
        EntryDetail::Buffer(Some((Format::Rgba32Float, false)))
    );
    h.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 2))], Some(&binding_typed), None);
    assert_eq!(h.backend.writes.get(), writes_before + 1, "no second write needed");

    // An earlier encoded dispatch may still read slot 2. Refresh the same
    // descriptor for a pass that does not itself read typed buffers.
    heap.mirrored.borrow_mut().remove(&2);
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 2))], Some(&binding_raw));
    assert_eq!(
        h.backend.details.borrow()[&(std::ptr::from_ref(&heap.heap) as usize, 2)],
        EntryDetail::Buffer(Some((Format::Rgba32Float, false))),
        "same explicit buffer lost its typed view during an unrelated table refresh"
    );
    assert!(!heap.typed_pending.borrow().contains(2));

    // Repeating the same operation without the mirror cache must preserve
    // the bound view too. Replacing it with a different view must not.
    h.cache_mirrors = false;
    heap.mirrored.borrow_mut().remove(&2);
    assert!(h.mirror(start + 64).unwrap());
    let slot = (std::ptr::from_ref(&heap.heap) as usize, 2);
    assert_eq!(h.backend.details.borrow()[&slot], EntryDetail::Buffer(Some((Format::Rgba32Float, false))),
        "uncached refresh demoted the same explicit view");
    assert!(!heap.typed_pending.borrow().contains(2));

    // Evict the CPU cache, then let a *different* slot populate it without
    // requesting a texture. That lazy entry must not undo a live promotion.
    h.evict_test_mirrors();
    h.cache_mirrors = true;
    heap.mirrored.borrow_mut().remove(&1);
    assert!(h.mirror(start + 32).unwrap());
    assert!(heap.typed_pending.borrow().contains(1));
    heap.mirrored.borrow_mut().remove(&2);
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 2))], Some(&binding_raw));
    assert_eq!(
        h.backend.details.borrow()[&slot],
        EntryDetail::Buffer(Some((Format::Rgba32Float, false))),
        "a raw cache entry from another slot replaced a typed view"
    );
    assert!(!heap.typed_pending.borrow().contains(2));
    assert!(heap.typed_pending.borrow().contains(1));
    h.cache_mirrors = false;

    // Reusing the same bytes with different access or format must drop the
    // old view. Exercise each change separately and then restore the SRV.
    for (write, dxgi, format) in [
        (true, 2, Format::Rgba32Float),
        (true, 3, Format::Rgba32Uint),
        (false, 3, Format::Rgba32Uint),
        (false, 2, Format::Rgba32Float),
    ] {
        desc[0] = dxgi;
        (desc[4], desc[6]) = if write { (8, 0) } else { (0, 8) };
        crate::descriptor::record(start + 64, View::Placed(write, res, desc));
        assert!(h.mirror(start + 64).unwrap());
        assert_eq!(h.backend.argument_words(&heap.heap, 2), Some([0x3000_0000, 0, 128]));
        assert!(heap.typed_pending.borrow().contains(2));
        h.materialize_typed_buffers(&[Some(Root::Table(heap.clone(), 2))], Some(&binding_typed), None);
        assert_eq!(h.backend.details.borrow()[&slot], EntryDetail::Buffer(Some((format, write))));
    }
    desc[10] = 0x7000_0200;
    crate::descriptor::record(start + 64, View::Placed(false, res, desc));
    assert!(h.mirror(start + 64).unwrap());
    assert_eq!(h.backend.details.borrow()[&slot], EntryDetail::Buffer(None));
    assert!(heap.typed_pending.borrow().contains(2));
    assert_eq!(h.backend.argument_words(&heap.heap, 2), Some([0x3000_0200, 0, 128]));
}

#[test]
fn foreign_and_empty_records_fast_path_in_classify_changes() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    *heap.addresses.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, 4 * 32).unwrap()));
    *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap()));

    // Slot 1 has a foreign (non-vVIE) record; slot 2 has zeros (empty).
    records[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding { table_entries: vec![(0, 4)], ..Binding::default() };
    h.remirror_tables(&roots, Some(&binding));
    // Fresh heaps are already cleared: foreign/empty skip without a pending entry.
    assert!(heap.is_cleared_zero(1));
    assert!(heap.is_cleared_zero(2));
    assert!(!heap.pending_mirror.borrow().contains_key(&1));
    assert!(!heap.pending_mirror.borrow().contains_key(&2));

    // Overwriting a foreign record with another foreign record leaves zeroed side tables untouched.
    records[1][..3].copy_from_slice(&[0xCAFE_BABE, 1, 2]);
    h.remirror_tables(&roots, Some(&binding));
    assert!(heap.is_cleared_zero(1));
    assert!(!heap.pending_mirror.borrow().contains_key(&1));
    let addresses = heap.addresses.borrow();
    // SAFETY: slot 1's 8 dwords were initialized by Pages::new.
    let addr_words = unsafe { std::slice::from_raw_parts(addresses.as_ref().unwrap().ptr().cast::<u32>().add(8), 8) };
    assert_eq!(addr_words, &[0; 8]);
}

#[test]
fn remirror_fast_reuses_only_cleared_foreign_slots() {
    use crate::descriptor::View;
    use mirror_cache::PrepMode;

    for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
        let mut h = NativeHost::new(Recording::default());
        h.quick_run = quick_run::Switch::new(PrepMode::On);
        h.remirror_fast = quick_run::Switch::new(mode);
        h.guest_mode = PrepMode::On;
        h.fast_buffers = true;
        h.dense_entries = true;
        h.record_loads = true;
        let mut records = [[0u32; 8]; 4];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, records.len()).unwrap();
        heap.records.set(super::super::list::Records::Owned);
        let addresses = Rc::new(Pages::new(&h.backend, records.len() * 32).unwrap());
        *heap.addresses.borrow_mut() = Some(addresses.clone());
        let strides = Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap());
        *heap.strides.borrow_mut() = Some(strides.clone());
        let key = start as usize ^ 0xa110;
        let texture = h.texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        h.register_texture(key, &texture);
        crate::descriptor::record(start, View::Shader(key, None));
        records[1][0] = 0xaaaa_aaaa;
        records[3][0] = 0xaaaa_aaaa;
        // Force the foreign path through pending/remirror_fast (not the cleared_zero skip).
        heap.clear_cleared_zero(1);
        heap.clear_cleared_zero(3);

        let root = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding { table_entries: vec![(0, 4)], ..Binding::default() };
        h.remirror_tables(&root, Some(&binding));
        assert!(heap.mirrored.borrow().contains_key(&0));
        assert!(!heap.pending_mirror.borrow().contains_key(&2));
        let old = heap.pending_mirror.borrow().get(&1).unwrap().0;
        let metal_before = h.backend.argument_words(&heap.heap, 1);
        let quick_before = h.quick_mirrored.get();

        records[0].fill(0); // A live view becoming empty still goes through the clear.
        records[1][0] = 0xbbbb_bbbb;
        // Exercise the legacy pending_mirror reuse path (bypassing cleared_zero).
        heap.clear_cleared_zero(1);
        // Auxiliary state can outlive a stamp. A foreign slot with such state still needs cleanup.
        records[3][0] = 0xbbbb_bbbb;
        heap.depth_srvs.borrow_mut().insert(3, key);
        heap.slot_has_views.borrow_mut()[0] |= 1 << 3;
        let scope = h.clean_tables.begin(true);
        h.remirror_tables(&root, Some(&binding));
        assert_eq!(h.quick_mirrored.get() - quick_before, if mode == PrepMode::On { 2 } else { 3 });
        assert!(heap.mirrored.borrow().is_empty());
        assert!(!heap.depth_srvs.borrow().contains_key(&3));
        assert_eq!(h.backend.argument_words(&heap.heap, 1), metal_before);
        assert_eq!(heap.pending_mirror.borrow().get(&1).unwrap().0,
            if mode == PrepMode::On { old } else { record_at(start + 32) });
        // SAFETY: the tables above each allocate the inspected slot.
        assert_eq!(unsafe { addresses.ptr().cast::<[u32; 8]>().add(1).read() }, [0; 8]);
        assert_eq!(unsafe { strides.ptr().cast::<u32>().add(1).read() }, 0);
        assert_eq!(h.remirror_fast.differences(), 0);
        let deps = table_clean::Dependencies {
            memory: h.memory.generation(), resources: h.resources_epoch.get(), spans: h.spans_made.get(),
        };
        assert!(h.clean_tables.contains((start, Rc::as_ptr(&heap).cast(), 0, 4), deps));
        drop(scope);

        // A foreign slot becoming a real view must invalidate the earlier clear.
        crate::descriptor::record(start + 32, View::Shader(key, None));
        h.remirror_tables(&root, Some(&binding));
        assert_eq!(heap.mirrored.borrow().get(&1).unwrap().record, record_at(start + 32));
        assert!(!heap.pending_mirror.borrow().contains_key(&1));
        crate::descriptor::forget(key);
    }
}

#[test]
fn cleared_zero_skips_repeated_foreign_and_empty() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    *heap.addresses.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, 4 * 32).unwrap()));
    *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap()));
    assert!(heap.is_cleared_zero(1));
    assert!(heap.is_cleared_zero(2));

    records[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding { table_entries: vec![(0, 4)], ..Binding::default() };
    let quick_before = h.quick_mirrored.get();
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(h.quick_mirrored.get(), quick_before, "fresh cleared foreign/empty must skip");
    assert!(heap.is_cleared_zero(1));
    assert!(heap.is_cleared_zero(2));

    records[1][..3].copy_from_slice(&[0xCAFE_BABE, 1, 2]);
    let quick_mid = h.quick_mirrored.get();
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(h.quick_mirrored.get(), quick_mid, "repeated foreign must stay skipped");
    assert!(heap.is_cleared_zero(1));
}

#[test]
fn cleared_zero_real_view_clears_bit_and_foreign_overwrite_sets_it() {
    use crate::descriptor::View;

    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    *heap.addresses.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, 4 * 32).unwrap()));
    *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap()));
    let key = start as usize ^ 0xc1ea;
    let texture = h.texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
    h.register_texture(key, &texture);
    crate::descriptor::record(start + 32, View::Shader(key, None));

    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding { table_entries: vec![(0, 4)], ..Binding::default() };
    h.remirror_tables(&roots, Some(&binding));
    assert!(heap.mirrored.borrow().contains_key(&1));
    assert!(!heap.is_cleared_zero(1), "real view must clear the cleared_zero bit");

    // Overwrite the live view with foreign bytes: must drop the stamp and set the bit again.
    crate::descriptor::forget(key);
    records[1].fill(0);
    records[1][0] = 0xF00D_F00D;
    h.remirror_tables(&roots, Some(&binding));
    assert!(!heap.mirrored.borrow().contains_key(&1));
    assert!(heap.is_cleared_zero(1), "foreign overwrite of a real view must set cleared_zero");
}

#[test]
fn remirror_fast_verify_reports_a_false_reuse_decision() {
    use mirror_cache::PrepMode;

    let mut h = NativeHost::new(Recording::default());
    h.remirror_fast = quick_run::Switch::new(PrepMode::Verify);
    let mut records = [[0u32; 8]; 4];
    let heap = h.heap(HeapKind::Resource, records.as_mut_ptr() as u64, records.len()).unwrap();
    let addresses = Rc::new(Pages::new(&h.backend, records.len() * 32).unwrap());
    addresses.write_at(8, &[17u32; 8]);
    *heap.addresses.borrow_mut() = Some(addresses.clone());
    let record = [0xab; 12];
    let resume = h.run_quick(
        &heap,
        &[(1, record, Quick::VerifyForeign)],
        &[],
        &Vec::new(),
        (h.memory.generation(), h.resources_epoch.get()),
        (PrepMode::On, PrepMode::Verify),
        quick_run::TypedPromote::None,
        |_| unreachable!("the legacy quick run handles a foreign slot"),
    );
    assert_eq!(resume, None);
    assert_eq!(h.remirror_fast.differences(), 1);
    assert_eq!(heap.pending_mirror.borrow().get(&1).unwrap().0, record);
    // SAFETY: the allocation above includes all eight dwords of slot 1.
    assert_eq!(unsafe { addresses.ptr().cast::<[u32; 8]>().add(1).read() }, [0; 8]);
}

#[test]
fn memory_table_incremental_l2_patching_reuses_triple_buffered_ring() {
    let mut h = NativeHost::new(Recording::default());
    h.memory_table_fast = super::super::command_verify::PrepMode::On;
    let heap = h.host_heap().unwrap();
    let pool_a = PoolInfo { id: 1, base: 0x3000_0000, len: 1024 * 1024, memory_entry: None };
    let pool_b = PoolInfo { id: 2, base: 0x4000_0000, len: 1024 * 1024, memory_entry: None };
    let base_a = 0x7000_0000usize;
    let base_b = 0x8000_0000usize;
    h.memory.mapped(base_a, 65536, &pool_a, 0);
    h.memory.mapped(base_b, 65536, &pool_b, 0);

    let verify_table_matches_full_build = |table: &Rc<Pages<Recording>>, probes: &[u64]| {
        let maps = h.memory.mappings_addr().1;
        let expected = addr::build(&maps, &mut h.contract.borrow_mut().pairs, heap.count as u32);
        let actual_len = table.byte_len() / 4;
        // SAFETY: `table.ptr()` owns `actual_len` u32 words initialized by `Pages`.
        let actual = unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), actual_len) };
        for &va in probes {
            assert_eq!(
                addr::lookup(actual, va),
                addr::lookup(&expected, va),
                "lookup mismatch at VA {va:#x}"
            );
        }
    };

    let t0 = h.memory_table(&heap).unwrap();
    let initial_bufs = h.backend.host_buffers.get();
    verify_table_matches_full_build(
        &t0,
        &[base_a as u64, (base_a + 65536) as u64, base_b as u64, 0x9000_0000],
    );
    drop(t0);

    // No-op pool_created bumps generation without changing any mapping: must return the exact
    // same `Rc<Pages>` without allocating a new host buffer.
    let before_noop = h.memory_table(&heap).unwrap();
    h.memory.pool_created(&pool_a);
    let after_noop = h.memory_table(&heap).unwrap();
    assert!(Rc::ptr_eq(&before_noop, &after_noop), "no-op generation bump must reuse current table");
    assert_eq!(h.backend.host_buffers.get(), initial_bufs);
    drop((before_noop, after_noop));

    // Stream 6 remaps in L1 region `base_a` while advancing submissions & GPU work completion so
    // the triple-buffered ring warms up and then reuses idle slots via partial L2 patches.
    let mut probes = vec![base_a as u64, base_b as u64, 0x9000_0000];
    for step in 1usize..=6 {
        h.submissions.set(step as u64);
        h.backend.work.set(Some((step as u64, (step as u64).saturating_sub(2))));
        let va = base_a + step * 65536;
        probes.push(va as u64);
        let pool_off = (step * 65536) % pool_a.len;
        h.memory.mapped(va, 65536, &pool_a, pool_off);
        let table = h.memory_table(&heap).unwrap();
        verify_table_matches_full_build(&table, &probes);
        drop(table);
    }
    let after_streaming = h.backend.host_buffers.get();
    assert!(
        after_streaming <= initial_bufs + 3,
        "triple-buffered ring should stop allocating after warm-up (initial={initial_bufs}, after={after_streaming})"
    );

    // Pool release + unmap forces a clean full rebuild that still matches `addr::build`.
    h.submissions.set(7);
    h.backend.work.set(Some((7, 7)));
    h.memory.unmapped(base_b, 65536);
    h.memory.pool_released(&pool_b);
    h.contract.borrow_mut().pairs.release(pool_b.id);
    let rebuilt = h.memory_table(&heap).unwrap();
    verify_table_matches_full_build(&rebuilt, &probes);
}

#[cfg(target_os = "macos")]
#[test]
fn entry_buffer_and_entry_view_of_decode_direct_guest_slots_lock_free() {
    use crate::descriptor::View;
    let mut h = NativeHost::new(Recording::default());
    h.guest_mode = super::super::command_verify::PrepMode::Verify;
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    let pool_mem = vec![0u8; 65536];
    let pool = PoolInfo {
        id: 1,
        base: pool_mem.as_ptr() as usize,
        len: pool_mem.len(),
        memory_entry: None,
    };
    let va_cbv = 0x7000_0000u64;
    let va_srv = 0x7000_1000u64;
    h.memory.mapped(va_cbv as usize, pool.len, &pool, 0);

    // Write direct-guest CBV (slot 0) and raw Placed SRV (slot 1) without locking `VIEWS`.
    let cbv = View::Constant(va_cbv, 512);
    let mut res = [0u32; 14];
    res[0] = 1;
    let mut desc = [0u32; 16];
    // Raw R32_TYPELESS buffer: format 39 (R32_TYPELESS), dimension 1 (BUFFER), 64 dwords (256 B), flags=1 (RAW).
    (desc[0], desc[1], desc[6], desc[8]) = (39, 1, 64, 1);
    (desc[10], desc[11]) = (va_srv as u32, (va_srv >> 32) as u32);
    let placed_srv = View::Placed(false, res, desc);

    assert!(crate::descriptor::try_record_direct_guest_in(start, &cbv, &h.memory));
    assert!(crate::descriptor::try_record_direct_guest_in(start + 32, &placed_srv, &h.memory));
    assert!(crate::descriptor::is_direct_guest_record(&record_at(start)));
    assert!(crate::descriptor::is_direct_guest_record(&record_at(start + 32)));

    let locks_before = crate::descriptor::VIEW_LOCKS.with(|n| n.get());
    assert_eq!(h.entry_buffer(&heap, 0), Some((va_cbv, 512)));
    assert_eq!(h.entry_buffer(&heap, 1), Some((va_srv, 256)));
    let decoded_cbv = h.entry_view_of(&heap, 0).expect("direct-guest CBV view");
    assert_eq!(h.view_buffer(&decoded_cbv), Some((va_cbv, 512)));
    let decoded_srv = h.entry_view_of(&heap, 1).expect("direct-guest SRV view");
    assert_eq!(h.view_buffer(&decoded_srv), Some((va_srv, 256)));

    // Mirroring under `PrepMode::Verify` must also decode direct-guest slots without touching `VIEWS`.
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding { table_entries: vec![(0, 2)], ..Binding::default() };
    h.remirror_tables(&roots, Some(&binding));
    let locks_after = crate::descriptor::VIEW_LOCKS.with(|n| n.get());
    assert_eq!(locks_after, locks_before, "direct-guest decode & mirror must take 0 VIEW_LOCKS");
    assert_eq!(heap.heap.borrow()[&0], (pool.base, 512));
    assert_eq!(heap.heap.borrow()[&1], (pool.base + 0x1000, 256));

    // Corrupting slot 0's check word invalidates the direct-guest slot cleanly.
    // SAFETY: `records` is live on stack for the duration of this test.
    unsafe {
        let p = (start as *mut u32).add(3);
        p.write_volatile(p.read_volatile() ^ 1);
    }
    assert_eq!(h.entry_buffer(&heap, 0), None);
    assert!(h.entry_view_of(&heap, 0).is_none());
    let _ = &records;
    crate::descriptor::drain_direct_guest_handles(|_| {});
}

/// A copied direct guest slot the guest pass does not claim is mirrored from its V#, and when
/// the title rewrites the slot with another direct view, the record check sees the change
/// instead of keeping the first view's mirror.
#[cfg(target_os = "macos")]
#[test]
fn batch_mirror_follows_a_rewritten_direct_guest_slot() {
    use crate::descriptor::View;
    for quick in [false, true] {
        let mut h = NativeHost::new(Recording::default());
        (h.dense_entries, h.fast_buffers) = (quick, quick);
        let mut records = [[0u32; 8]; 2];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
        let pool_mem = vec![0u8; 65536];
        let pool = PoolInfo { id: 1, base: pool_mem.as_ptr() as usize, len: pool_mem.len(), memory_entry: None };
        let va = 0x7000_0000u64;
        h.memory.mapped(va as usize, pool.len, &pool, 0);

        assert!(crate::descriptor::try_record_direct_guest_in(start, &View::Constant(va, 512), &h.memory));
        let first = record_at(start);
        assert!(h.mirror_expected_batch(&[(heap.clone(), 0, start, true, first)]).is_empty());
        assert_eq!(heap.heap.borrow()[&0], (pool.base, 512), "quick {quick}: the first view");

        assert!(crate::descriptor::try_record_direct_guest_in(start, &View::Constant(va + 0x1000, 512), &h.memory));
        let second = record_at(start);
        assert!(h.mirror_expected_batch(&[(heap.clone(), 0, start, true, second)]).is_empty());
        assert_eq!(heap.heap.borrow()[&0], (pool.base + 0x1000, 512), "quick {quick}: the rewritten view");
        let _ = &records;
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }
}

#[cfg(target_os = "macos")]
#[test]
fn gd_direct_cpu_mirrors_match_interned_buffer_tables() {
    use crate::descriptor::{self, View};

    for quick in [false, true] {
        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::Off;
        (host.dense_entries, host.fast_buffers) = (quick, quick);
        let mut records = [[0u32; 8]; 4];
        let start = records.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, 4).unwrap();
        let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        let addresses = host.view_addresses(&heap).unwrap();
        let strides = host.view_strides(&heap).unwrap();
        let mut res = [0; 14];
        res[0] = 1;
        let mut desc = [0; 16];
        (desc[1], desc[6], desc[7], desc[10]) = (1, 8, 32, 0x7000_0400);
        let mut uav = desc;
        (uav[4], uav[5]) = (8, 32);
        let mut raw = desc;
        (raw[0], raw[7], raw[8]) = (39, 0, 1);
        let buffer = crate::resource::test_buffer_at(0x7000_0400, 256);
        host.register_buffer(buffer as usize, 0x7000_0400, 256);
        let srv = desc[..10].try_into().unwrap();
        for view in [
            View::Shader(buffer as usize, Some(srv)),
            View::Placed(false, res, desc),
            View::Placed(true, res, uav),
            View::Placed(false, res, raw),
        ] {
            descriptor::record_with_guest(start, view.clone(), true);
            assert!(host.mirror(start).unwrap());
            let expected = unsafe { (*addresses.ptr().cast::<[u32; 8]>(), *strides.ptr().cast::<u32>()) };
            let mut staging = [0u8; 32];
            let src = staging.as_mut_ptr() as u64;
            assert!(descriptor::try_record_direct_guest_in(src, &view, &host.memory));
            let dst = start + 32;
            descriptor::copy_simple(std::ptr::null_mut(), 1, dst, src, 0);
            assert!(host.mirror_expected_batch(&[(heap.clone(), 1, dst, true, record_at(dst))]).is_empty());
            let actual = unsafe { (*addresses.ptr().cast::<[u32; 8]>().add(1), *strides.ptr().cast::<u32>().add(1)) };
            assert_eq!(actual, expected, "quick {quick}, {view:?}");
        }
        descriptor::drain_direct_guest_handles(|_| {});
    }
}

#[test]
fn materialize_typed_buffers_uses_inline_metadata_without_view_locks() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    h.backend.capture_details.set(true);
    let records = [[0u32; 8]; 4];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);

    let mut res = [0u32; 14];
    res[0] = 1;
    let mut srv_desc = [0u32; 16];
    // R32G32B32A32_FLOAT (2) typed buffer SRV, 8 elements.
    (srv_desc[0], srv_desc[1], srv_desc[6]) = (2, 1, 8);
    (srv_desc[10], srv_desc[11]) = (0x7000_0000, 0);
    let mut uav_desc = [0u32; 16];
    // R32_UINT (42) typed buffer UAV, 16 elements.
    (uav_desc[0], uav_desc[1], uav_desc[6]) = (42, 1, 16);
    (uav_desc[10], uav_desc[11]) = (0x7000_0400, 0);

    crate::descriptor::record(start, View::Placed(false, res, srv_desc));
    crate::descriptor::record(start + 32, View::Placed(true, res, uav_desc));
    assert!(h.mirror(start).unwrap());
    assert!(h.mirror(start + 32).unwrap());
    assert_eq!(heap.typed_pending.borrow().count(), 2);

    let binding_typed = Binding {
        table_entries: vec![(0, 2)],
        typed_buffers: true,
        ..Binding::default()
    };
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let locks_before = crate::descriptor::VIEW_LOCKS.with(|n| n.get());
    h.materialize_typed_buffers(&roots, Some(&binding_typed), None);
    let locks_after = crate::descriptor::VIEW_LOCKS.with(|n| n.get());
    assert_eq!(locks_after, locks_before, "inline metadata must avoid VIEWS mutex lock");
    assert!(heap.typed_pending.borrow().is_empty());
    assert_eq!(h.typed_views(), 2);
    let hid = std::ptr::from_ref(&heap.heap) as usize;
    assert_eq!(h.backend.details.borrow()[&(hid, 0)], EntryDetail::Buffer(Some((Format::Rgba32Float, false))));
    assert_eq!(h.backend.details.borrow()[&(hid, 1)], EntryDetail::Buffer(Some((Format::R32Uint, true))));

    // Second call hits the O(1) `typed_pending.is_empty()` fast exit with zero writes and zero locks.
    let writes_before = h.backend.writes.get();
    h.materialize_typed_buffers(&roots, Some(&binding_typed), None);
    assert_eq!(h.backend.writes.get(), writes_before);
    assert_eq!(crate::descriptor::VIEW_LOCKS.with(|n| n.get()), locks_after);
}

#[test]
fn push_stage_heap_ranges_resolves_exact_root_pair_slot_without_pool_pairs() {
    let h = NativeHost::new(Recording::default());
    let records = [[0u32; 8]; 8];
    let heap = h.heap(HeapKind::Resource, records.as_ptr() as u64, 8).unwrap();
    // 4 pool pairs occupy slots [8, 16).
    heap.pairs.set((1, 4));
    let empty_prep = || Prep::<Recording> {
        root: RootArgs::default(),
        ps_root: None,
        bufs: (0, 0),
        vertex: (0, 0),
        index: None,
        blit: (0, 0),
        indirect: None,
        count: None,
        heap: None,
        heap_all_stages: 0,
        heap_all_writes: false,
        heap_ranges: (0, 0),
        heap_ranges_complete: true,
        untracked_resources: false,
        root_cbv_reads: (0, 0),
    };

    // Exact compute RootPair at user-data dword 2 -> slot 11.
    let stage = StageHeapAccess {
        unbounded: false,
        unbounded_writes: false,
        bounded: vec![StageHeapElem::RootPair { dword: 2, writes: true }],
    };
    let mut prep = empty_prep();
    prep.root = RootArgs::default().constants(&[0, 0, 11, 0]);
    let mut ranges = Vec::new();
    push_stage_heap_ranges(&stage, false, &[], Some(&heap), &mut prep, 0, &mut ranges);
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 11,
            end: 12,
            writes: true,
            fragment: false,
            pool_pairs: false,
        }]
    );
    assert!(prep.heap_ranges_complete);

    // Exact fragment RootPair resolves from `ps_root` with `fragment: true`.
    let ps_stage = StageHeapAccess {
        unbounded: false,
        unbounded_writes: false,
        bounded: vec![StageHeapElem::RootPair { dword: 1, writes: false }],
    };
    prep.ps_root = Some(RootArgs::default().constants(&[0, 14]));
    ranges.clear();
    push_stage_heap_ranges(&ps_stage, true, &[], Some(&heap), &mut prep, 0, &mut ranges);
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 14,
            end: 15,
            writes: false,
            fragment: true,
            pool_pairs: false,
        }]
    );
    assert!(prep.heap_ranges_complete);

    // Out-of-range RootPair falls back conservatively to whole pool-pair span + incomplete flag.
    let mut oob_prep = empty_prep();
    oob_prep.root = RootArgs::default().constants(&[0, 0, 99, 0]);
    ranges.clear();
    push_stage_heap_ranges(&stage, false, &[], Some(&heap), &mut oob_prep, 0, &mut ranges);
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 8,
            end: 16,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }]
    );
    assert!(!oob_prep.heap_ranges_complete);

    // Out-of-range read-only RootPair followed by out-of-range writable RootPair (or writable
    // Pairs) must preserve `writes: true` on the whole-pool fallback.
    let mixed_fail_stage = StageHeapAccess {
        unbounded: false,
        unbounded_writes: false,
        bounded: vec![
            StageHeapElem::RootPair { dword: 0, writes: false },
            StageHeapElem::RootPair { dword: 1, writes: true },
        ],
    };
    let mut mixed_fail_prep = empty_prep();
    mixed_fail_prep.root = RootArgs::default().constants(&[99, 100]);
    ranges.clear();
    push_stage_heap_ranges(&mixed_fail_stage, false, &[], Some(&heap), &mut mixed_fail_prep, 0, &mut ranges);
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 8,
            end: 16,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }]
    );
    assert!(!mixed_fail_prep.heap_ranges_complete);

    let ro_fail_plus_pairs_stage = StageHeapAccess {
        unbounded: false,
        unbounded_writes: false,
        bounded: vec![
            StageHeapElem::RootPair { dword: 0, writes: false },
            StageHeapElem::Pairs { writes: true },
        ],
    };
    let mut ro_fail_pairs_prep = empty_prep();
    ro_fail_pairs_prep.root = RootArgs::default().constants(&[99]);
    ranges.clear();
    push_stage_heap_ranges(
        &ro_fail_plus_pairs_stage,
        false,
        &[],
        Some(&heap),
        &mut ro_fail_pairs_prep,
        0,
        &mut ranges,
    );
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 8,
            end: 16,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }]
    );
    assert!(!ro_fail_pairs_prep.heap_ranges_complete);

    // General `StageHeapElem::Pairs` continues emitting whole pool-pair span with `pool_pairs: true`.
    let pairs_stage = StageHeapAccess {
        unbounded: false,
        unbounded_writes: false,
        bounded: vec![StageHeapElem::Pairs { writes: true }],
    };
    let mut pairs_prep = empty_prep();
    ranges.clear();
    push_stage_heap_ranges(&pairs_stage, false, &[], Some(&heap), &mut pairs_prep, 0, &mut ranges);
    assert_eq!(
        ranges,
        vec![HeapRange {
            start: 8,
            end: 16,
            writes: true,
            fragment: false,
            pool_pairs: true,
        }]
    );
    assert!(pairs_prep.heap_ranges_complete);
}

#[test]
fn heap_access_propagates_unbounded_buffers_and_va_aliases() {
    let h = NativeHost::new(Recording::default());
    let queue = h.backend.create_queue().unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, 65536, &pool, 0);

    let submit_dispatch = |binding: Binding| {
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [1, 1, 1],
            binding: Some(binding),
        });
        let mut list = NativeList::default();
        list.set_compute_pipeline(&pso);
        list.dispatch(1, 1, 1).unwrap();
        h.backend.captured_heap_access.borrow_mut().clear();
        h.execute(&queue, &[&list], &[], &[]).unwrap();
        h.backend.captured_heap_access.borrow()[0].clone()
    };

    // (a) Bindless texture-only compute shader: `unbounded_buffers == false`, `va_aliases == false`.
    let tex_only = Binding {
        heap_access: StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            bounded: Vec::new(),
        },
        unbounded_textures: true,
        unbounded_buffers: false,
        ..Binding::default()
    };
    let ha = submit_dispatch(tex_only.clone());
    assert_eq!(ha.all_stages, STAGE_FIRST);
    assert!(!ha.unbounded_buffers);
    assert!(!ha.va_aliases);

    // (b) Bindless buffer compute shader: `unbounded_buffers == true`.
    let buf_unbounded = Binding {
        heap_access: StageHeapAccess {
            unbounded: true,
            unbounded_writes: true,
            bounded: Vec::new(),
        },
        unbounded_textures: false,
        unbounded_buffers: true,
        ..Binding::default()
    };
    let ha = submit_dispatch(buf_unbounded);
    assert_eq!(ha.all_stages, STAGE_FIRST);
    assert!(ha.unbounded_buffers);
    assert!(!ha.va_aliases);

    // (c) Render draw: VS texture-only + PS texture-only => `unbounded_buffers == false`;
    //     VS texture-only + PS buffer-unbounded => `unbounded_buffers == true`.
    let submit_draw = |vs_binding: Binding| {
        let rt = Rc::new(1usize);
        let mut list = NativeList::default();
        list.cmds.push(Cmd::Draw {
            pso: Rc::new(()),
            binding: Some(Rc::new(vs_binding)),
            topology: Topology::Triangles,
            root: vec![],
            heaps: (None, None),
            targets: Targets { color: Rc::from([rt]), depth: None },
            vertex: vec![],
            index: None,
            state: DrawState::default(),
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
            records: (0, 1),
        });
        h.backend.captured_heap_access.borrow_mut().clear();
        h.execute(&queue, &[&list], &[], &[]).unwrap();
        h.backend.captured_heap_access.borrow()[0].clone()
    };
    let mut draw_tex_only = tex_only.clone();
    draw_tex_only.ps = Some(Rc::new(tex_only.clone()));
    let ha_draw_tex = submit_draw(draw_tex_only);
    assert_eq!(ha_draw_tex.all_stages, STAGE_FIRST | STAGE_FRAGMENT);
    assert!(!ha_draw_tex.unbounded_buffers);

    let mut draw_ps_buf = tex_only.clone();
    draw_ps_buf.ps = Some(Rc::new(Binding {
        heap_access: StageHeapAccess {
            unbounded: true,
            unbounded_writes: false,
            bounded: Vec::new(),
        },
        unbounded_textures: false,
        unbounded_buffers: true,
        ..Binding::default()
    }));
    let ha_draw_buf = submit_draw(draw_ps_buf);
    assert_eq!(ha_draw_buf.all_stages, STAGE_FIRST | STAGE_FRAGMENT);
    assert!(ha_draw_buf.unbounded_buffers);

    // (d) VA alias tracking: mapping a second VA to the same pool page flips `va_aliases` to true,
    //     and unmapping the alias restores `va_aliases` to false.
    h.memory.mapped(0x7100_0000, 65536, &pool, 0);
    assert!(h.memory.has_va_aliases());
    assert!(submit_dispatch(tex_only.clone()).va_aliases);

    h.memory.unmapped(0x7100_0000, 65536);
    assert!(!h.memory.has_va_aliases());
    assert!(!submit_dispatch(tex_only).va_aliases);
}

#[test]
fn submit_arena_steady_state_execute_reuses_capacity_and_matches_pass_sequences() {
    use baremetal_backend::resources::ClearRect;
    use baremetal_shader::emit::UserData;
    use baremetal_shader::RootType;

    let h = NativeHost::new(Recording::default());
    h.backend.capture_passes.set(true);
    let queue = h.backend.create_queue().unwrap();
    let pool_mem = vec![0u8; 256 * 1024];
    let pool = PoolInfo {
        id: 1,
        base: pool_mem.as_ptr() as usize,
        len: pool_mem.len(),
        memory_entry: None,
    };
    let va_base = 0x7000_0000usize;
    h.memory.mapped(va_base, pool.len, &pool, 0);

    let compute_binding = Binding {
        dwords: 4,
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 }],
        views: vec![(1, super::super::list::View::Cbv)],
        heap_access: StageHeapAccess { unbounded: false, unbounded_writes: false, bounded: Vec::new() },
        ..Binding::default()
    };
    let ps_binding = Binding {
        dwords: 4,
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Constants, dword: 1 }],
        heap_access: StageHeapAccess { unbounded: false, unbounded_writes: false, bounded: Vec::new() },
        ..Binding::default()
    };
    let vs_binding = Binding {
        dwords: 4,
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 }],
        views: vec![(1, super::super::list::View::Cbv)],
        ps: Some(Rc::new(ps_binding)),
        heap_access: StageHeapAccess { unbounded: false, unbounded_writes: false, bounded: Vec::new() },
        ..Binding::default()
    };
    let pso = Rc::new(ComputePso {
        pso: (),
        threads: [8, 8, 1],
        binding: Some(compute_binding),
    });
    let rt = Rc::new(7usize);
    let depth = Rc::new(8usize);

    let mut list = NativeList::default();
    // 1) Compute pass: direct dispatch + multi-record ExecuteIndirect with count buffer.
    list.cmds.push(Cmd::Dispatch {
        pso: pso.clone(),
        root: vec![
            Some(Root::Constants(vec![0x1122_3344, 0x5566_7788])),
            Some(Root::View(va_base as u64 + 0x100)),
        ],
        heaps: (None, None),
        groups: [4, 2, 1],
        threads: [u32::MAX; 3],
        indirect: None,
        count: None,
        records: (0, 1),
    });
    list.cmds.push(Cmd::Dispatch {
        pso,
        root: vec![
            Some(Root::Constants(vec![0xAABB_CCDD, 0xEEFF_0011])),
            Some(Root::View(va_base as u64 + 0x200)),
        ],
        heaps: (None, None),
        groups: [1, 1, 1],
        threads: [u32::MAX; 3],
        indirect: Some(va_base as u64 + 0x1000),
        count: Some((va_base as u64 + 0x2000, 0)),
        records: (16, 3),
    });
    // 2) Blit pass: Copy + Fill.
    list.cmds.push(Cmd::Copy {
        src: va_base as u64 + 0x3000,
        dst: va_base as u64 + 0x4000,
        len: 256,
    });
    list.cmds.push(Cmd::Fill {
        dst: va_base as u64 + 0x5000,
        len: 128,
        value: 0x5A,
    });
    // 3) Render pass: indexed direct draw + multi-record ExecuteIndirect draw with VS & PS roots.
    list.cmds.push(Cmd::Draw {
        pso: Rc::new(()),
        binding: Some(Rc::new(vs_binding.clone())),
        topology: Topology::Triangles,
        root: vec![
            Some(Root::Constants(vec![0x1010_2020, 0x3030_4040])),
            Some(Root::View(va_base as u64 + 0x300)),
        ],
        heaps: (None, None),
        targets: Targets { color: Rc::from([rt.clone()]), depth: Some(depth.clone()) },
        vertex: vec![(0, va_base as u64 + 0x6000, 1024)],
        index: Some((va_base as u64 + 0x7000, 512, false)),
        state: DrawState::default(),
        call: DrawCall::Indexed {
            index_count: 36,
            instance_count: 2,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            wide: false,
        },
        indirect: None,
        count: None,
        records: (0, 1),
    });
    list.cmds.push(Cmd::Draw {
        pso: Rc::new(()),
        binding: Some(Rc::new(vs_binding)),
        topology: Topology::Triangles,
        root: vec![
            Some(Root::Constants(vec![0x9988_7766, 0x5544_3322])),
            Some(Root::View(va_base as u64 + 0x400)),
        ],
        heaps: (None, None),
        targets: Targets { color: Rc::from([rt.clone()]), depth: Some(depth) },
        vertex: vec![(0, va_base as u64 + 0x6000, 1024)],
        index: Some((va_base as u64 + 0x7000, 512, false)),
        state: DrawState::default(),
        call: DrawCall::Indexed {
            index_count: 0,
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            wide: false,
        },
        indirect: Some(va_base as u64 + 0x8000),
        count: Some((va_base as u64 + 0x9000, 1)),
        records: (24, 2),
    });
    // 4) ClearColorRects pass (Arc<[ClearRect]>).
    list.clear_render_target_rects(
        &rt,
        [0.25, 0.5, 0.75, 1.0],
        &[ClearRect { left: 0, top: 0, right: 64, bottom: 32 }],
    );

    // Warm-up submission populates arena slabs and pools.
    h.execute(&queue, &[&list], &[], &[]).unwrap();
    let baseline = h.backend.captured_passes.borrow().clone();
    assert_eq!(baseline.len(), 4, "expected Compute, Blit, Render, ClearColorRects passes");
    let CapturedPass::Compute(ref dispatches) = baseline[0] else { panic!("expected Compute") };
    assert_eq!(dispatches.len(), 4, "1 direct + 3 indirect compute records");
    let CapturedPass::Render { ref draws, .. } = baseline[2] else { panic!("expected Render") };
    assert_eq!(draws.len(), 3, "1 direct + 2 indirect draw records");
    let allocs_after_warm = h.submit_arena_slab_allocs();
    assert!(allocs_after_warm > 0, "warm-up must allocate initial arena slabs");

    // Repeated steady-state submissions must produce bit-identical passes with 0 new slab allocs.
    for run in 0..6 {
        h.backend.captured_passes.borrow_mut().clear();
        h.execute(&queue, &[&list], &[], &[]).unwrap();
        assert_eq!(
            *h.backend.captured_passes.borrow(),
            baseline,
            "pass sequence diverged on steady-state submission {run}"
        );
        assert_eq!(
            h.submit_arena_slab_allocs(),
            allocs_after_warm,
            "steady-state submission {run} must not grow or reallocate any arena slab"
        );
    }
}

#[test]
fn shared_arc_metadata_and_list_reset_retain_capacity() {
    let h = NativeHost::new(Recording::default());
    let records = [[0u32; 8]; 16];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    assert_eq!(heap.meta.start, start);
    assert_eq!(heap.meta.count, 16);
    assert_eq!(heap.meta.step, 32);
    assert_eq!(heap.meta.end, start + 16 * 32);
    assert_eq!(heap.meta.kind, HeapKind::Resource);

    let binding = Binding {
        dwords: 8,
        table_entries: vec![(0, 12), (2, 4)],
        rect_strip: true,
        unbounded_textures: true,
        unbounded_buffers: false,
        ..Binding::default()
    };
    let meta1 = binding.shared_meta();
    let meta2 = binding.shared_meta();
    assert!(Arc::ptr_eq(&meta1, &meta2), "shared_meta must cache a single Arc<BindingMeta>");
    assert_eq!(meta1.dwords, 8);
    assert_eq!(&*meta1.table_entries, &[(0, 12), (2, 4)]);
    assert!(meta1.rect_strip);
    assert!(meta1.unbounded_textures);
    assert!(!meta1.unbounded_buffers);

    // `NativeList::reset` clears recorded commands while preserving `cmds` Vec capacity.
    let mut list = NativeList::<Recording>::default();
    for _ in 0..32 {
        list.barrier();
    }
    let cap_before = list.cmds.capacity();
    let ptr_before = list.cmds.as_ptr();
    assert!(cap_before >= 32);
    list.reset();
    assert!(list.cmds.is_empty());
    assert_eq!(list.cmds.capacity(), cap_before);
    assert_eq!(list.cmds.as_ptr(), ptr_before);
}

#[test]
fn image_stamp_and_foreign_pending_survive_unrelated_pool_generation_bumps() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    // Slot 1 holds non-`VVIE` foreign descriptor bytes.
    records[1][0] = 0xDEAD_BEEF;
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    let tex_key = 0xA001usize;
    let tex = h
        .backend
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
        .unwrap();
    h.register_texture(tex_key, &Rc::new(tex));
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), tex_key as crate::object::This, &srv, start);

    // First remirror: mirrors slot 0 (texture) and records slot 1 (foreign) in pending_mirror.
    let root = [Some(Root::Table(heap.clone(), 0))];
    // Sync span_generation to the initial mapping (as `execute()` does before `remirror_tables()`).
    h.refresh_spans();
    h.remirror_tables(&root, None);
    let writes_after_first = h.backend.writes.get();
    assert!(writes_after_first >= 1);

    // Bump pool-table memory generation via an unrelated mapping.
    let backing = vec![0u8; 0x1_0000].into_boxed_slice();
    let pool = PoolInfo {
        id: 777,
        base: backing.as_ptr() as usize,
        len: backing.len(),
        memory_entry: None,
    };
    h.memory.mapped(0x6000_0000, 0x1_0000, &pool, 0);

    // Second remirror: `mirror_cache` retains the texture entry across unrelated pool generation
    // bumps (`refresh_spans` does not evict it), and the foreign slot (slot 1) is skipped in O(1).
    let gen_before = h.memory.generation();
    let res_before = h.resources_epoch.get();
    h.refresh_spans();
    assert!(
        h.mirror_cache.borrow().contains_key(&record_at(start)),
        "refresh_spans must retain memory-independent texture mirror_cache entries across pool bumps"
    );
    h.remirror_tables(&root, None);
    assert_ne!(
        heap.pending_mirror.borrow().get(&1).map(|&(_, m, _)| m),
        Some(gen_before),
        "foreign pending slot must be skipped without rewriting pending_mirror on pool bump"
    );

    // Replacing the texture bumps resource_version and evicts/re-mirrors slot 0 cleanly.
    let writes_before_replace = h.backend.writes.get();
    let tex2 = h
        .backend
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
        .unwrap();
    h.register_texture(tex_key, &Rc::new(tex2));
    assert_ne!(h.resources_epoch.get(), res_before);
    h.remirror_tables(&root, None);
    assert!(
        h.backend.writes.get() > writes_before_replace,
        "texture replacement must invalidate the image stamp and re-mirror"
    );
}

#[test]
fn untouched_buffer_mirror_cache_survives_unrelated_pool_bump_and_evicts_when_touched() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    let backing_a = vec![0u8; 0x2_0000].into_boxed_slice();
    let pool_a = PoolInfo {
        id: 801,
        base: backing_a.as_ptr() as usize,
        len: backing_a.len(),
        memory_entry: None,
    };
    h.memory.mapped(0x5000_0000, 0x1_0000, &pool_a, 0);

    let slots = vec![0u32; 16].into_boxed_slice();
    let start = slots.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    // Placed typed buffer SRV (R32G32B32A32_FLOAT = 2, dimension Buffer = 1, 8 elements) -> cached.
    let mut res = [0u32; 14];
    res[0] = 1;
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[6]) = (2, 1, 8);
    (desc[10], desc[11]) = (0x5000_0100, 0);
    crate::descriptor::record(start, View::Placed(false, res, desc));

    let root = [Some(Root::Table(heap.clone(), 0))];
    // Sync span_generation to the initial mapping (as `execute()` does before `remirror_tables()`).
    h.refresh_spans();
    h.remirror_tables(&root, None);
    let rec = record_at(start);
    assert!(
        h.mirror_cache.borrow().contains_key(&rec),
        "typed buffer mirror should populate mirror_cache"
    );

    // Map an UNRELATED page at 0x6000_0000 -> `refresh_spans` revalidates the untouched entry.
    h.memory.mapped(0x6000_0000, 0x1_0000, &pool_a, 0x1_0000);
    h.refresh_spans();
    assert!(
        h.mirror_cache.borrow().contains_key(&rec),
        "untouched buffer entry must survive unrelated pool_gen bump in mirror_cache"
    );
    // Replay via `Quick::Cached` in `quick_run_prefix` succeeds and updates the slot's stamp memory gen.
    let gen_after = h.memory.generation();
    h.remirror_tables(&root, None);
    assert_eq!(heap.mirrored.borrow().get(&0).map(|s| s.memory), Some(gen_after));

    // Now remap the TOUCHED page at 0x5000_0000 -> `refresh_spans` MUST evict the entry!
    h.memory.unmapped(0x5000_0000, 0x1_0000);
    h.refresh_spans();
    assert!(
        !h.mirror_cache.borrow().contains_key(&rec),
        "touched buffer entry must be evicted from mirror_cache when its page changes"
    );
}

#[test]
fn intrusive_freelist_slots_bypass_pending_mirror_and_re_clear_on_free() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 8];
    // Initialize intrusive freelist across all 8 slots: slot[i].dword[0] = i + 1, tail = u32::MAX.
    for i in 0..8 {
        records[i][0] = if i + 1 < 8 { (i + 1) as u32 } else { u32::MAX };
    }
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding { table_entries: vec![(0, 8)], ..Binding::default() };

    // Initial scan: all 8 intrusive freelist slots have no live stamp -> zero backend writes,
    // zero `pending_mirror` entries. Direct `mirror()` on freelist slots also returns Ok(false)
    // without touching the backend.
    assert_eq!(h.mirror(start), Ok(false));
    assert_eq!(h.mirror(start + 7 * 32), Ok(false));
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(h.backend.writes.get(), 0, "fresh freelist slots must not trigger backend writes");
    assert!(
        heap.pending_mirror.borrow().is_empty(),
        "fresh freelist slots must not populate pending_mirror"
    );

    // Allocate slot 2 with a real texture SRV -> mirrors cleanly and sets a live stamp.
    let tex_key = 0xBEEF_0002usize;
    let tex = h
        .backend
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
        .unwrap();
    h.register_texture(tex_key, &Rc::new(tex));
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), tex_key as crate::object::This, &srv, start + 2 * 32);
    h.remirror_tables(&roots, Some(&binding));
    assert!(heap.mirrored.borrow().contains_key(&2));
    assert!(heap.heap.borrow().contains_key(&2));

    // Free slot 2 by overwriting dword[0] with the previous freelist head (leaving stale dwords 1..3).
    records[2][0] = 3;
    h.remirror_tables(&roots, Some(&binding));
    assert!(!heap.mirrored.borrow().contains_key(&2), "freed slot must drop its live stamp");
    assert!(!heap.pending_mirror.borrow().contains_key(&2), "freed freelist slot must not enter pending_mirror");

    // Mutating the free slot's next_free pointer later does zero work.
    let writes_after_free = h.backend.writes.get();
    // SAFETY: `records` is live for the duration of this test.
    unsafe { std::ptr::write_volatile(&mut records[2][0], 5) };
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(h.backend.writes.get(), writes_after_free);
    assert!(heap.pending_mirror.borrow().is_empty());
    crate::descriptor::forget(tex_key);
}

#[test]
fn memory_table_ring_absorbs_streaming_burst_without_evicting_inflight_slots() {
    let mut h = NativeHost::new(Recording::default());
    h.memory_table_fast = super::super::command_verify::PrepMode::On;
    let heap = h.host_heap().unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 2 * 1024 * 1024, memory_entry: None };
    let base = 0x7000_0000usize;
    h.memory.mapped(base, 65536, &pool, 0);
    let _first = h.memory_table(&heap).unwrap();
    let initial_bufs = h.backend.host_buffers.get();

    // Burst 8 consecutive in-flight generation bumps (no GPU completions yet): the expanded
    // ring keeps all 8 slots without prematurely evicting at 6, and once GPU catches up all
    // subsequent remaps reuse existing ring slots with zero new allocations.
    let mut held = Vec::new();
    for step in 1usize..=8 {
        h.submissions.set(step as u64);
        h.backend.work.set(Some((step as u64, 0)));
        h.memory.mapped(base + step * 65536, 65536, &pool, step * 65536);
        held.push(h.memory_table(&heap).unwrap());
    }
    held.clear();
    let after_burst = h.backend.host_buffers.get();
    assert!(after_burst >= initial_bufs + 8);

    // GPU finishes all 8 submissions; 10 more remaps must reuse existing slots with 0 new buffers.
    for step in 9usize..=18 {
        h.submissions.set(step as u64);
        h.backend.work.set(Some((step as u64, step as u64 - 1)));
        h.memory.mapped(base + step * 65536, 65536, &pool, (step * 65536) % pool.len);
        let _t = h.memory_table(&heap).unwrap();
    }
    assert_eq!(
        h.backend.host_buffers.get(),
        after_burst,
        "expanded ring must reuse warmed slots with zero new allocations"
    );
}

#[test]
fn dxil_scan_typed_buf_masks_bounded_table_with_bindless_texture() {
    // Table slot 0 (s4):
    //   entry 0 (+0x00): raw buffer load
    //   entry 1 (+0x20): raw buffer store
    //   entry 2 (+0x40): TypedBuffer store (`buffer_store_format_xyzw`)
    // Resource heap (s6): dynamic bindless texture load (`image_load`), setting `cs.heap == true`
    // and `heap_access.unbounded == true`.
    const CS_BOUNDED_TYPED_WITH_BINDLESS_TEX: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0  (entry 0: raw)
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20 (entry 1: raw)
        0xF408_0505, 0xFA00_0040, // s_load_dwordx4 s[20:23], s[10:11], 0x40 (entry 2: typed)
        0x7E10_0500, // v_readfirstlane_b32 s8, v0
        0x8F08_8508, // s_lshl_b32 s8, s8, 5
        0xBE80_0306, // s_mov_b32 s0, s6
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0600, 0x1000_0000, // s_load_dwordx8 s[24:31], s[0:1], s8 (bindless texture)
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0006_0200, // image_load v[2:5], v[0:1], s[24:31] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE038_0000, 0x8003_0600, // buffer_load_dwordx4 v[6:9], off, s[12:15], 0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE01C_2000, 0x8005_0200, // buffer_store_format_xyzw v[2:5], v0, s[20:23], 0 idxen
        0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
        0xBF81_0000, // s_endpgm
    ];

    let mut uav0 = [0u8; 32];
    uav0[0] = 0x41;
    uav0[4..6].copy_from_slice(&[3, 3]);
    uav0[16] = 1;
    uav0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav1 = uav0;
    uav1[8] = 8; // +8 dwords = +32 bytes (entry 1)
    let mut uav2 = uav0;
    uav2[8] = 16; // +16 dwords = +64 bytes (entry 2)

    let c = crate::pipeline::test_compute_container(
        CS_BOUNDED_TYPED_WITH_BINDLESS_TEX,
        &[uav0, uav1, uav2],
        7,
    );
    let cs = crate::native::shaders::translate(&c).unwrap();
    let binding = Binding::of(&cs);
    assert!(cs.heap, "bindless texture load must mark shader.heap");
    assert!(binding.heap_access.unbounded, "dynamic texture index leaves heap_access unbounded");
    assert!(binding.typed_buffers, "buffer_store_format_xyzw marks typed_buffers");
    let mut want = [0u64; 16];
    want[0] = 1u64 << 2;
    assert_eq!(binding.typed_buf_masks, Some(want));
    assert!(
        !binding.heap_typed_buffers,
        "bounded TypedBuffer table mask clears heap_typed_buffers even when bindless textures set shader.heap"
    );
}

#[test]
fn classify_changes_hits_entry_cache_without_locking_views_and_invalidates_on_forget() {
    use crate::descriptor::{VIEW_LOCKS, View, forget, record};
    const PAGE: usize = 65536;
    const VA: usize = 0x7320_0000;
    const RES: usize = 0x5e00_e7c2;
    let pool = PoolInfo { id: 7, base: 0x1000_0000, len: 4 * PAGE, memory_entry: None };
    let mut h = NativeHost::new(Recording::default());
    h.cache_mirrors = false;
    h.record_loads = true;
    h.dense_entries = true;
    h.entry_mode.set(EntryMode::On);
    h.memory.mapped(VA, PAGE, &pool, 0);
    h.register_buffer(RES, VA as u64, 4096);
    let step = NativeHost::<Recording>::step(HeapKind::Resource) as usize;
    let records = [0u32; 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    let at = |i: usize| start + (i * step) as u64;
    let mut desc = [0u32; 10];
    // Plain structured buffer SRV: dimension=1, first=0, count=64, stride=24 (non-typed).
    (desc[1], desc[6], desc[7]) = (1, 64, 24);
    record(at(0), View::Shader(RES, Some(desc)));
    // Populate entry_cache via remirror_tables on slot 0.
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
    assert_eq!(h.entry_hits.get(), 0);
    let first = heap.heap.borrow()[&0];
    // Copy the same ticket into slot 1: classify_changes must answer from entry_cache with 0 VIEW_LOCKS.
    unsafe { (at(1) as *mut [u8; 12]).write_unaligned((at(0) as *const [u8; 12]).read_unaligned()) };
    VIEW_LOCKS.set(0);
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
    assert_eq!(VIEW_LOCKS.get(), 0, "entry_cache hit in classify_changes must not lock VIEWS");
    assert_eq!(heap.heap.borrow()[&1], first);
    // Releasing the resource frees the view in VIEWS and bumps freed_views(): slot 2 must NOT hit entry_cache.
    forget(RES);
    unsafe { (at(2) as *mut [u8; 12]).write_unaligned((at(0) as *const [u8; 12]).read_unaligned()) };
    VIEW_LOCKS.set(0);
    h.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], None);
    assert!(VIEW_LOCKS.get() >= 1, "freed view must invalidate entry_cache and re-check VIEWS");
    assert!(!heap.heap.borrow().contains_key(&2), "stale view must not be mirrored");
    h.drop_heap(start);
    let _ = records;
}

#[test]
fn dxil_scan_typed_buf_masks_falls_back_to_none_for_unbounded_or_fixed_typed_handle() {
    // Dynamic typed buffer indexed directly from the resource heap (s6 + v0 * 32).
    const CS_DYNAMIC_HEAP_TYPED: &[u32] = &[
        0x7E10_0500, // v_readfirstlane_b32 s8, v0
        0x8F08_8508, // s_lshl_b32 s8, s8, 5
        0xBE80_0306, // s_mov_b32 s0, s6
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0300, 0x1000_0000, // s_load_dwordx4 s[12:15], s[0:1], s8
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE01C_2000, 0x8003_0200, // buffer_store_format_xyzw v[2:5], v0, s[12:15], 0 idxen
        0xBF81_0000, // s_endpgm
    ];
    // Fixed-index typed buffer directly from the resource heap (s6 + 0x40 -> Fixed { index: 2 }).
    const CS_FIXED_HEAP_TYPED: &[u32] = &[
        0xBE80_0306, // s_mov_b32 s0, s6
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0300, 0xFA00_0040, // s_load_dwordx4 s[12:15], s[0:1], 0x40
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE01C_2000, 0x8003_0200, // buffer_store_format_xyzw v[2:5], v0, s[12:15], 0 idxen
        0xBF81_0000, // s_endpgm
    ];

    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);

    for (label, code) in [
        ("dynamic heap typed buffer", CS_DYNAMIC_HEAP_TYPED),
        ("fixed heap typed buffer", CS_FIXED_HEAP_TYPED),
    ] {
        let cs = crate::native::shaders::translate(&crate::pipeline::test_compute_container(code, &[uav], 7))
            .unwrap();
        let binding = Binding::of(&cs);
        assert!(cs.heap, "{label}: expected shader.heap");
        assert!(binding.typed_buffers, "{label}: expected typed_buffers");
        assert_eq!(binding.typed_buf_masks, None, "{label}: must fall back to None");
        assert!(binding.heap_typed_buffers, "{label}: must keep heap_typed_buffers = true");
    }
}

#[test]
fn materialize_typed_buffers_respects_per_slot_masks_and_fallback() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    h.backend.capture_details.set(true);
    let records = vec![[0u32; 8]; 80].into_boxed_slice();
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 80).unwrap();
    let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);

    let mut res = [0u32; 14];
    res[0] = 1;
    let record_typed = |slot: usize| {
        let mut desc = [0u32; 16];
        // R32G32B32A32_FLOAT (2) explicit typed buffer SRV, 8 elements.
        (desc[0], desc[1], desc[6]) = (2, 1, 8);
        (desc[10], desc[11]) = (0x7000_0000 + (slot as u32) * 0x100, 0);
        crate::descriptor::record(start + (slot as u64) * 32, View::Placed(false, res, desc));
        assert!(h.mirror(start + (slot as u64) * 32).unwrap());
    };
    // Slot 0 table at 0..4, slot 1 table at 10..14, cross-64-boundary table at 62..68,
    // and an explicit typed buffer outside all tables at 75.
    for slot in [0, 1, 2, 3, 10, 11, 12, 13, 62, 63, 64, 65, 75] {
        record_typed(slot);
    }
    assert_eq!(heap.typed_pending.borrow().count(), 13);

    // 1. Bounded masks: slot 0 bit 2 only, slot 1 masked out (0), slot 2 crosses word boundary
    //    (at = 62, bits 0 and 3 -> indices 62 and 65).
    let mut vs_masks = [0u64; 16];
    vs_masks[0] = 1u64 << 2;
    let mut ps_masks = [0u64; 16];
    ps_masks[2] = (1u64 << 0) | (1u64 << 3);
    let binding_masked = Binding {
        table_entries: vec![(0, 4), (1, 4), (2, 4)],
        typed_buffers: true,
        heap_typed_buffers: false,
        typed_buf_masks: Some(vs_masks),
        ps: Some(Rc::new(Binding {
            typed_buffers: true,
            heap_typed_buffers: false,
            typed_buf_masks: Some(ps_masks),
            ..Binding::default()
        })),
        ..Binding::default()
    };
    let roots = [
        Some(Root::Table(heap.clone(), 0)),
        Some(Root::Table(heap.clone(), 10)),
        Some(Root::Table(heap.clone(), 62)),
    ];
    h.materialize_typed_buffers(&roots, Some(&binding_masked), Some(&heap));
    assert_eq!(h.typed_views(), 3, "only slot 0 offset 2 and slot 2 offsets 0,3 should promote");
    for promoted in [2, 62, 65] {
        assert!(!heap.typed_pending.borrow().contains(promoted), "slot {promoted} must be promoted");
    }
    for untouched in [0, 1, 3, 10, 11, 12, 13, 63, 64, 75] {
        assert!(
            heap.typed_pending.borrow().contains(untouched),
            "unmasked slot {untouched} must remain pending"
        );
    }

    // 2. Fallback when either stage has `typed_buf_masks == None`: promotes all remaining bound
    //    table entries (and explicit heap entry 75 when `heap_typed_buffers == true`).
    let binding_fallback = Binding {
        table_entries: vec![(0, 4), (1, 4), (2, 4)],
        typed_buffers: true,
        heap_typed_buffers: false,
        typed_buf_masks: Some(vs_masks),
        ps: Some(Rc::new(Binding {
            typed_buffers: true,
            heap_typed_buffers: true,
            typed_buf_masks: None,
            ..Binding::default()
        })),
        ..Binding::default()
    };
    h.materialize_typed_buffers(&roots, Some(&binding_fallback), Some(&heap));
    assert!(heap.typed_pending.borrow().is_empty(), "fallback must promote all remaining slots");
    assert_eq!(h.typed_views(), 13);
}

#[test]
fn quick_run_lazy_aux_views_clears_and_replays_cached_entries() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
    let slots = vec![0u32; 8 * 8].into_boxed_slice();
    let start = slots.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    let key_depth = start as usize ^ 0x1111;
    let key_plain = start as usize ^ 0x2222;
    let desc = TextureDesc { mips: 1, ..TextureDesc::d2(Format::D32Float, 4, 4) };
    let depth = h.texture(&desc).unwrap();
    let plain = Rc::new(77);
    h.register_texture(key_depth, &depth);
    h.register_depth(key_depth, &depth, &desc);
    h.register_texture(key_plain, &plain);

    // Mirror both once to populate `mirror_cache`: depth SRV has `has_aux == true`, plain has `has_aux == false`.
    let mapping = (1 << 12) | 4 | (5 << 3) | (1 << 9);
    crate::descriptor::record(start, View::Shader(key_depth, Some([41, 4, mapping, 0, 0, 1, 0, 0, 0, 0])));
    crate::descriptor::record(start + 32, View::Shader(key_plain, None));
    assert!(h.mirror(start).unwrap());
    assert!(h.mirror(start + 32).unwrap());
    let depth_rec = record_at(start);
    let plain_rec = record_at(start + 32);
    assert!(h.mirror_cache.borrow().get(&depth_rec).unwrap().has_aux);
    assert!(!h.mirror_cache.borrow().get(&plain_rec).unwrap().has_aux);

    // Copy cached depth SRV to slot 2 via plain store and remirror (Quick::Cached with has_aux == true).
    let root = [Some(Root::Table(heap.clone(), 0))];
    // SAFETY: `slots` holds 8 32-byte records.
    unsafe { std::ptr::copy_nonoverlapping(start as *const u8, (start + 2 * 32) as *mut u8, 12); }
    h.remirror_tables(&root, None);
    assert_eq!(heap.depth_srvs.borrow().get(&2), Some(&key_depth));

    // Overwrite slot 2 with cached plain SRV (has_aux == false): lazy AuxViews MUST still clear depth_srvs[2].
    unsafe { std::ptr::copy_nonoverlapping((start + 32) as *const u8, (start + 2 * 32) as *mut u8, 12); }
    h.remirror_tables(&root, None);
    assert_eq!(heap.depth_srvs.borrow().get(&2), None);
    assert_eq!(heap.shown(2), Some(key_plain));

    // Re-running with zero changed slots skips `run_quick` cleanly.
    let writes_before = h.backend.writes.get();
    h.remirror_tables(&root, None);
    assert_eq!(h.backend.writes.get(), writes_before);

    crate::descriptor::forget(key_depth);
    crate::descriptor::forget(key_plain);
}
