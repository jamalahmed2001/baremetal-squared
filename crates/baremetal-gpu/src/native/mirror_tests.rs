//! CPU-only host regressions: mirror stamps must follow precisely the resources and mappings
//! they resolved, without repeating backend writes for an unchanged entry.
use super::super::memory::{PoolInfo, PoolObserver};
use super::*;
use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
use baremetal_backend::guest_descriptor::{GuestEntry, GpuDescSlots, PoolMapEntry};

#[derive(Default)]
pub(in crate::native) struct Recording {
    /// The value of every fence signal submitted (and not refused), in order (#486).
    pub(in crate::native) signalled: RefCell<Vec<u64>>,
    textures: std::cell::Cell<usize>,
    guest_calls: RefCell<Vec<(Vec<GuestEntry>, u32, bool)>>,
    accept_guest: Cell<bool>,
    guest_feedback: RefCell<Option<Vec<(u32, GuestSlot)>>>,
    host_buffers: Cell<usize>,
    pub(in crate::native) writes: std::cell::Cell<u64>,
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
    /// Per-heap tracked buffer ownership mirroring Metal's `dense` / `retired` / `kept_until_done`.
    heap_bufs: RefCell<HashMap<(usize, usize), Rc<ReleaseToken>>>,
    retired_bufs: RefCell<HashMap<usize, Vec<Rc<ReleaseToken>>>>,
    kept_until_done: RefCell<std::collections::VecDeque<(Option<u64>, Vec<Rc<ReleaseToken>>)>>,
    flushes: Cell<u64>,
    /// Texture uploads: host texture, level, slice, and whether every byte was zero.
    uploads: RefCell<Vec<(usize, usize, usize, bool)>>,
    /// Texels returned by a test's texture readback.
    pub(in crate::native) texture_readback: Option<Vec<u8>>,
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
    /// When set, `gpu_translate_descriptors` returns true (stage success without a Metal GPU).
    pub(in crate::native) gpu_translate: Cell<bool>,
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

impl DescriptorBackend for Recording {
    type Descriptor = RecordedEntry;
    fn take_guest_feedback(&self, _: &Heap) -> GuestFeedback {
        GuestFeedback {
            rejected: self.guest_feedback.borrow_mut().take().unwrap_or_default(),
            ..GuestFeedback::default()
        }
    }

    fn gpu_translate_descriptors(
        &self,
        _: &Heap,
        _: &RecordedBuffer,
        _: u64,
        slots: GpuDescSlots<'_>,
        _: &[PoolMapEntry],
        fallback_mask: &mut [u8],
        _: bool,
        _: Option<&[[u64; 3]]>,
    ) -> bool {
        if !self.gpu_translate.get() {
            return false;
        }
        let n = slots.count() as usize;
        if fallback_mask.len() >= n {
            fallback_mask[..n].fill(0);
        }
        true
    }

    fn translate_guest(&self, _: &Heap, job: &GuestJob<'_, RecordedBuffer>) -> Vec<u32> {
        self.guest_calls.borrow_mut().push((job.entries.to_vec(), job.pairs_first, job.verify));
        if self.accept_guest.get() {
            Vec::new()
        } else {
            job.entries.iter().map(|entry| entry.index).collect()
        }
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
    fn descriptor_with_words(&self, entry: &Self::Descriptor, words: [u64; 3]) -> Self::Descriptor {
        RecordedEntry(words[0] as usize, words[2] as u32, entry.2.clone())
    }
    fn descriptor_words(&self, entry: &Self::Descriptor) -> [u64; 3] {
        [entry.0 as u64, 0, u64::from(entry.1)]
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
    fn read_texture(&self, _: &usize, _: usize, _: usize, out: &mut [u8], _: usize, _: usize) {
        out.copy_from_slice(self.texture_readback.as_deref().expect("test texture readback"));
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
            for (h, heap, root) in &hosts {
                // Record rewrites are invisible to table_clean; force a full rescan each pass.
                h.clean_tables.invalidate(heap.start, 0, N);
                h.bust_seen_tables();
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
            // Cases 3+5 (~1/3 of the ring) are Foreign/Empty: stamp fixed_null, not pending.
            let settled_nulls = (0..N)
                .filter(|&i| {
                    want.null_slots.borrow().is_set(i)
                        && want
                            .mirrored
                            .borrow()
                            .get(&i)
                            .is_some_and(|s| s.fixed_null())
                })
                .count();
            assert!(
                settled_nulls >= 100,
                "Empty/Foreign slots must stamp fixed_null, got {settled_nulls}"
            );
            // A Constant slot this pass: (i + pass) % 6 == 1.
            let constant = (1i32 - pass as i32).rem_euclid(6) as usize;
            assert!(
                want.mirrored
                    .borrow()
                    .get(&constant)
                    .is_some_and(|s| s.quick_buffer())
            );
        }
    }
    crate::descriptor::forget(key);
}

/// Null CBV + null image views on a fresh ring (the world's ~13k MirrorNull/frame shape):
/// measures whether quick_run keeps them inside the single-borrow prefix.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn fresh_null_ring_benchmark() {
    use crate::descriptor::View;
    use mirror_cache::PrepMode;
    use std::hint::black_box;
    use std::time::Instant;
    const N: usize = 20_000;
    let mut samples = [Vec::new(), Vec::new()];
    for _ in 0..7 {
        for (samples, mode) in samples.iter_mut().zip([PrepMode::Off, PrepMode::On]) {
            let mut h = NativeHost::new(Recording::default());
            h.quick_run = quick_run::Switch::new(mode);
            let mut records = vec![0u32; N * 8];
            let start = records.as_mut_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, N).unwrap();
            for i in 0..N {
                let at = start + (i * 32) as u64;
                if i % 2 == 0 {
                    crate::descriptor::record(at, View::Constant(0, 64));
                } else {
                    let mut d = [0u32; 10];
                    d[1] = 4; // TEXTURE_2D
                    d[4] = 0;
                    d[5] = 1;
                    crate::descriptor::record(at, View::Shader(0, Some(d)));
                }
            }
            let before = Instant::now();
            for at in (0..N).step_by(NativeHost::<Recording>::TABLE_CHECK) {
                h.remirror_tables(black_box(&[Some(Root::Table(heap.clone(), at))]), None);
            }
            samples.push(before.elapsed().as_nanos() as f64 / N as f64);
            assert_eq!(
                heap.mirrored.borrow().len(),
                N,
                "every null slot must stamp under quick_run={mode:?}"
            );
        }
    }
    for (name, mut samples) in ["off", "on"].into_iter().zip(samples) {
        samples.sort_by(f64::total_cmp);
        println!(
            "fresh null ring {name} N={N}: median {:.1} ns/mirror; samples {samples:.1?}",
            samples[3]
        );
    }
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

/// Quick::General cached hits on a fresh ring: one warmed cache entry copied to N new slots.
#[test]
#[ignore = "CPU benchmark: run --release --ignored --nocapture"]
fn fresh_cached_ring_benchmark() {
    use crate::descriptor::View;
    use mirror_cache::PrepMode;
    use std::hint::black_box;
    use std::time::Instant;
    const N: usize = 20_000;
    let mut samples = [Vec::new(), Vec::new()];
    for (pass, mode) in [PrepMode::Off, PrepMode::On].into_iter().enumerate() {
        for round in 0..7 {
            let mut h = NativeHost::new(Recording::default());
            h.quick_run = quick_run::Switch::new(mode);
            h.cache_mirrors = true;
            let tex = h.texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8)).unwrap();
            let key = 0x5000_00c0usize + pass * 16 + round;
            h.register_texture(key, &tex);
            let mut seed = [0u32; 8];
            let seed_at = seed.as_mut_ptr() as u64;
            crate::descriptor::record(seed_at, View::Shader(key, None));
            let seed_heap = h.heap(HeapKind::Resource, seed_at, 1).unwrap();
            assert!(h.mirror(seed_at).unwrap());
            let rec = record_at(seed_at);
            assert!(h.mirror_cache.borrow().contains_key(&rec));
            h.drop_heap(seed_at);
            drop(seed_heap);

            let mut records = vec![0u32; N * 8];
            for i in 0..N {
                records[i * 8..i * 8 + 8].copy_from_slice(&seed);
            }
            let start = records.as_mut_ptr() as u64;
            let heap = h.heap(HeapKind::Resource, start, N).unwrap();
            let before = Instant::now();
            for at in (0..N).step_by(NativeHost::<Recording>::TABLE_CHECK) {
                h.remirror_tables(black_box(&[Some(Root::Table(heap.clone(), at))]), None);
            }
            samples[pass].push(before.elapsed().as_nanos() as f64 / N as f64);
            assert_eq!(
                heap.mirrored.borrow().len(),
                N,
                "every cached general slot must stamp under quick_run={mode:?}"
            );
            crate::descriptor::forget(key);
        }
    }
    for (name, mut samples) in ["off", "on"].into_iter().zip(samples) {
        samples.sort_by(f64::total_cmp);
        println!(
            "fresh cached ring {name} N={N}: median {:.1} ns/mirror; samples {samples:.1?}",
            samples[3]
        );
    }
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
    let _tables = h.clean_tables.begin(h.table_clean, false);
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
            heap.mirrored.borrow().get(&i).map(|stamp| { let mut s = stamp.clone(); s.set_quick_buffer(false); s }),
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
            let _scope = h.clean_tables.begin(step % 5 != 0, false);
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
            let _scope = h.clean_tables.begin(h.table_clean, false);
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
    for _ in 0..12 {
        h.memory.unmapped(0x7000_0000, 65536);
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
        root: RootArgs::default(), ps_root: None, bufs: vec![], vertex: vec![],
        index: None, blit: vec![], indirect: None, count: None, heap: None,
        heap_all_stages: 0, heap_all_writes: false, heap_ranges: (0, 0),
        heap_ranges_complete: true,
        has_root_buffers: false,
    };
    h.view_address_args(Some(&heap), &mut p).unwrap();
    let table = heap.addresses.borrow().as_ref().unwrap().clone();
    assert_eq!(p.root.0, (table.ptr() as u64).to_le_bytes());
    assert!(Rc::ptr_eq(&p.bufs[0], &table.buf), "the submission retains the address table");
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
        root: RootArgs::default(), ps_root: None, bufs: vec![], vertex: vec![],
        index: None, blit: vec![], indirect: None, count: None, heap: None,
        heap_all_stages: 0, heap_all_writes: false, heap_ranges: (0, 0),
        heap_ranges_complete: true,
        has_root_buffers: false,
    };
    h.view_address_args(Some(&heap), &mut p).unwrap();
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
                let prepared = h.prep(&list.cmds[0], &mut Vec::new(), &mut descriptor_batch::Check::default()).unwrap();
                let table = heap.addresses.borrow().as_ref().unwrap().clone();
                assert_eq!(prepared.root.0, (table.ptr() as u64).to_le_bytes());
                // SAFETY: the CPU backend owns eight initialized dwords; no GPU work is run.
                let words = || unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), 8).to_vec() };
                assert_eq!(words(), [0; 8], "an opaque key has no Resource description");
                crate::descriptor::record(start, View::Placed(false, resource, placed));
                let _ = h.mirror(start); // No native texture registered for this placed record.
                eprintln!("DBG placed w={} -> {:x?}", resource[4], words());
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
    assert!(second.contains(&old));
    assert_eq!(t.name_pins(old), 1);
    assert_eq!(t.textures[&old].used, t.budget.serial);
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

/// #1008: with `BAREMETAL_COVERED_CLEAR=0` and `budget.limit == 0`, `give_up_covered()` evicting
/// an unused covered copy must not keep `names_wanted()` permanently true; it only becomes true
/// again if a previously evicted key is placed again, and resets once `keep_named()` runs.
#[test]
fn covered_clear_off_eviction_does_not_pin_names_wanted() {
    let mut f = CoveredCopies::new();
    f.title.covered_clear = false;
    let old = f.place(0, 32);
    let _new = f.place(0x800, 16);
    assert!(f.title.covered.contains_key(&old));
    f.title.give_up_covered();
    assert!(f.title.host.any_evicted(), "give_up_covered evicted the unused covered copy");
    assert!(
        !f.title.names_wanted(),
        "names_wanted must stay false with covered_clear=false and budget off"
    );

    // Re-placing the evicted key requests one names pass, which then clears the flag.
    f.title.texture_placed(f.memory.as_ptr() as u64, old, 1, 32 * 32 * 4);
    assert!(f.title.names_wanted(), "re-placing an evicted key requests a names pass");
    let _ = f.title.keep_named(std::iter::empty::<&NativeList<Recording>>());
    assert!(!f.title.names_wanted(), "flag clears after keep_named runs");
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
fn classify_changes_guest_loaded_matches_classify_changes() {
    use crate::descriptor::{View, record_with_guest};
    for mode in [PrepMode::On, PrepMode::Verify] {
        let mut records_a = [[0u32; 8]; 8];
        let mut records_b = [[0u32; 8]; 8];
        let (mut host_a, heap_a) = guest_test_heap(&mut records_a);
        let (mut host_b, heap_b) = guest_test_heap(&mut records_b);
        host_a.guest_mode = mode;
        host_b.guest_mode = mode;
        records_a[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
        records_b[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
        record_with_guest(heap_a.start + 64, guest_test_view(0x7000_0100), true);
        record_with_guest(heap_b.start + 64, guest_test_view(0x7000_0100), true);
        let key = 0x601;
        host_a.register_texture(key, &Rc::new(9));
        host_b.register_texture(key, &Rc::new(9));
        record_with_guest(heap_a.start + 96, View::Shader(key, None), false);
        record_with_guest(heap_b.start + 96, View::Shader(key, None), false);
        let roots_a = [Some(Root::Table(heap_a.clone(), 0))];
        let roots_b = [Some(Root::Table(heap_b.clone(), 0))];
        host_a.remirror_tables(&roots_a, None);
        host_b.remirror_tables(&roots_b, None);
        let (quick_a, active_a, count_a) = host_a.classify_guest_span_for_test(&heap_a, 8, false);
        let (quick_b, active_b, count_b) = host_b.classify_guest_span_for_test(&heap_b, 8, true);
        assert_eq!(quick_a, quick_b, "quick must match in {mode:?}");
        assert_eq!(active_a, active_b, "active guests must match in {mode:?}");
        assert_eq!(count_a, count_b, "active_count must match in {mode:?}");
        for i in 0..8 {
            assert_eq!(heap_a.slot_is_null(i), heap_b.slot_is_null(i), "null {i} {mode:?}");
            assert_eq!(
                heap_a.mirrored.borrow().contains_key(&i),
                heap_b.mirrored.borrow().contains_key(&i),
                "stamp {i} {mode:?}"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn classify_guest_loaded_fast_path_zero_and_foreign_overwrite() {
    // Stamped slot → zeros/foreign: same Empty/Foreign + mirrored/null_slots as classify_miss_kind.
    use crate::descriptor::{View, record_with_guest};
    const N: usize = 8;
    let mut records = [[0u32; 8]; N];
    let (mut host, heap) = guest_test_heap(&mut records);
    host.guest_mode = PrepMode::On;
    host.dense_entries = true;
    host.fast_buffers = true;
    host.quick_run = quick_run::Switch::new(PrepMode::On);

    let key = 0x801;
    host.register_texture(key, &Rc::new(13));
    // CPU-owned stamps (guest=false → no guest check word → not guest-claimed).
    record_with_guest(heap.start, View::Shader(key, None), false);
    record_with_guest(heap.start + 32, View::Shader(key, None), false);
    record_with_guest(heap.start + 64, View::Constant(0x7000_0100, 64), false);
    record_with_guest(heap.start + 96, View::Constant(0x7000_0140, 64), false);
    records[4][..3].copy_from_slice(&[0xDEAD_BEEF, 1, 2]);
    records[5][..3].copy_from_slice(&[0xCAFE_BABE, 3, 4]);

    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, N)],
        ..Binding::default()
    };
    host.remirror_tables(&roots, Some(&binding));
    for i in 0..4 {
        assert!(
            heap.mirrored.borrow().contains_key(&i),
            "slot {i} must be stamped before overwrite"
        );
    }

    // Overwrite stamped slots: 0,2 → zeros; 1,3 → foreign (stamps.contains_fast still true).
    records[0] = [0; 8];
    records[2] = [0; 8];
    records[1] = [0; 8];
    records[1][..3].copy_from_slice(&[0x1111_2222, 0x3333_4444, 0x5555_6666]);
    records[3] = [0; 8];
    records[3][..3].copy_from_slice(&[0xABCD_EF01, 0x2345_6789, 0xDEAD_F00D]);

    let (quick, _, _) = host.classify_guest_span_for_test(&heap, N, true);
    let kinds: std::collections::BTreeMap<usize, String> =
        quick.into_iter().map(|(i, _, k)| (i, k)).collect();
    for &i in &[0usize, 2] {
        let k = kinds.get(&i).unwrap_or_else(|| panic!("slot {i} missing from quick"));
        assert!(
            k.contains("Empty"),
            "slot {i} zero overwrite → Empty, got {k}"
        );
    }
    for &i in &[1usize, 3] {
        let k = kinds.get(&i).unwrap_or_else(|| panic!("slot {i} missing from quick"));
        assert!(
            k.contains("Foreign"),
            "slot {i} foreign overwrite → Foreign, got {k}"
        );
    }

    host.clean_tables.invalidate(heap.start, 0, N);
    host.bust_seen_tables();
    host.remirror_tables(&roots, Some(&binding));
    for i in 0..4 {
        assert!(
            heap.mirrored.borrow().get(&i).is_some_and(|s| s.fixed_null()),
            "slot {i}: Empty/Foreign must stamp fixed_null (raw→null cache)"
        );
        assert!(
            heap.null_slots.borrow().is_set(i),
            "slot {i}: Empty/Foreign must set null_slots"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn parallel_remirror_prefilter_matches_serial_classify() {
    use crate::descriptor::{View, record_with_guest};
    use super::remirror_pool;
    const N: usize = 1024;
    let mut records_a = vec![[0u32; 8]; N];
    let mut records_b = vec![[0u32; 8]; N];
    let (mut host_a, heap_a) = guest_test_heap(&mut records_a);
    let (mut host_b, heap_b) = guest_test_heap(&mut records_b);
    host_a.guest_mode = PrepMode::On;
    host_b.guest_mode = PrepMode::On;
    let key = 0x701;
    host_a.register_texture(key, &Rc::new(11));
    host_b.register_texture(key, &Rc::new(11));
    // Mixed: empty, foreign, guest kept, guest changed, shader stamp, null-marked zeros.
    for i in 0..N {
        match i % 7 {
            0 => {} // empty
            1 => {
                records_a[i][..3].copy_from_slice(&[0xDEAD_BEEF, i as u32, 9]);
                records_b[i][..3].copy_from_slice(&[0xDEAD_BEEF, i as u32, 9]);
            }
            2 | 3 => {
                record_with_guest(
                    heap_a.start + (i as u64) * 32,
                    guest_test_view(0x7000_1000 + i as u64 * 64),
                    true,
                );
                record_with_guest(
                    heap_b.start + (i as u64) * 32,
                    guest_test_view(0x7000_1000 + i as u64 * 64),
                    true,
                );
            }
            4 => {
                record_with_guest(heap_a.start + (i as u64) * 32, View::Shader(key, None), false);
                record_with_guest(heap_b.start + (i as u64) * 32, View::Shader(key, None), false);
            }
            _ => {
                records_a[i] = [0; 8];
                records_b[i] = [0; 8];
            }
        }
    }
    let roots_a = [Some(Root::Table(heap_a.clone(), 0))];
    let roots_b = [Some(Root::Table(heap_b.clone(), 0))];
    host_a.remirror_tables(&roots_a, None);
    host_b.remirror_tables(&roots_b, None);
    // Mutate: change some guests, rewrite a foreign, clear a stamped shader → empty.
    for i in (0..N).step_by(11) {
        if i % 7 == 2 {
            record_with_guest(
                heap_a.start + (i as u64) * 32,
                guest_test_view(0x7000_8000 + i as u64 * 64),
                true,
            );
            record_with_guest(
                heap_b.start + (i as u64) * 32,
                guest_test_view(0x7000_8000 + i as u64 * 64),
                true,
            );
        } else if i % 7 == 1 {
            records_a[i][1] = 0xABCDu32;
            records_b[i][1] = 0xABCDu32;
        } else if i % 7 == 4 {
            records_a[i] = [0; 8];
            records_b[i] = [0; 8];
        }
    }
    remirror_pool::force_for_test(Some(false));
    let (quick_off, active_off, count_off) = host_a.classify_guest_span_for_test(&heap_a, N, true);
    remirror_pool::force_for_test(Some(true));
    let (quick_on, active_on, count_on) = host_b.classify_guest_span_for_test(&heap_b, N, true);
    remirror_pool::force_for_test(None);
    assert_eq!(quick_off, quick_on, "quick parallel vs serial");
    assert_eq!(active_off, active_on, "active guests");
    assert_eq!(count_off, count_on, "active_count");
    for i in 0..N {
        assert_eq!(heap_a.slot_is_null(i), heap_b.slot_is_null(i), "null {i}");
        assert_eq!(
            heap_a.mirrored.borrow().contains_key(&i),
            heap_b.mirrored.borrow().contains_key(&i),
            "stamp {i}"
        );
    }
    // Threshold bypass: tiny span must not require helpers.
    remirror_pool::force_for_test(Some(true));
    assert!(!remirror_pool::should_parallel(remirror_pool::PARALLEL_THRESHOLD - 1));
    remirror_pool::force_for_test(Some(false));
    assert!(!remirror_pool::should_parallel(10_000));
    remirror_pool::force_for_test(None);
}

#[cfg(target_os = "macos")]
#[test]
fn mirror_stamp_option_fits_in_56_bytes() {
    assert!(
        std::mem::size_of::<Option<MirrorStamp>>() <= 56,
        "Option<MirrorStamp>={}",
        std::mem::size_of::<Option<MirrorStamp>>()
    );
    assert_eq!(
        std::mem::size_of::<Option<MirrorStamp>>(),
        std::mem::size_of::<MirrorStamp>()
    );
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
    let _scope = host.clean_tables.begin(true, false);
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
    for (i, addr) in [0x7000_0100, 0x7000_ffc0, 0x7000_ffe0, 0x7001_0100].into_iter().enumerate() {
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
        let _scope = h.clean_tables.begin(true, false);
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
        let _scope = h.clean_tables.begin(true, false);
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
        let _scope = h.clean_tables.begin(true, false);
        h.remirror_tables(&roots, None);
        assert_eq!(replacement.heap.borrow()[&0], (44, u32::MAX));
    }
    // No host mirror notification: the next preparation must see a plain title store.
    record(start, View::Constant(0, 8));
    let _scope = h.clean_tables.begin(true, false);
    assert!(!table_clean_now(&h, &replacement, 0, 16));
    h.remirror_tables(&roots, None);
    assert_eq!(replacement.heap.borrow()[&0].1, 0);
    crate::descriptor::forget(key);
}

#[test]
fn batch_sync_handles_overlapping_tables_and_leaves_texture_mirrors_ordered() {
    use crate::descriptor::{View, record};
    let mut host = NativeHost::new(Recording::default());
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

    let _scope = host.clean_tables.begin(true, false);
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

    let _scope = host.clean_tables.begin(true, false);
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
fn batch_tables_with_guest_on_and_indirect_reports_zero_check_diffs_and_unions_scans() {
    use crate::descriptor::{View, record};
    use mirror_cache::PrepMode;

    let mut indirect = [1u32, 1, 1];
    let indirect_addr = indirect.as_mut_ptr() as u64;

    // Check mode: guest On + overlapping indirect dispatches must predict bit-identical words.
    {
        let mut host = NativeHost::new(Recording::default());
        host.descriptor_batch = descriptor_batch::Mode::Check;
        host.guest_mode = PrepMode::On;
        host.backend.accept_guest.set(true);
        host.table_ranges = false;
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&host, &mut slots);
        let mut list = NativeList::default();
        let pipeline = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None });
        list.set_compute_pipeline(&pipeline);
        for start in [0usize, 8, 0] {
            list.set_compute_root_table(0, &heap, start);
            list.dispatch_indirect(indirect_addr).unwrap();
        }
        assert!(
            list.cmds.iter().all(|c| matches!(c, Cmd::Dispatch { indirect: Some(_), .. })),
            "batch must see indirect dispatches"
        );

        let _scope = host.clean_tables.begin(true, false);
        let mut check = host.batch_tables(&[&list]);
        for cmd in &list.cmds {
            let Cmd::Dispatch { root, .. } = cmd else { unreachable!() };
            check.sync_tables(&host, root, None);
        }
        let (compared, differences) = check.results();
        assert!(
            compared > 0,
            "guest On must batch indirect tables so Check mode compares predicted words"
        );
        assert_eq!(differences, 0, "DESCRIPTOR_BATCH_SYNC=check must stay bit-identical");
    }

    // On mode: overlapping indirect spans union into one certified range (fewer table scans).
    {
        let mut host = NativeHost::new(Recording::default());
        host.enable_descriptor_batch_for_test();
        host.guest_mode = PrepMode::On;
        host.backend.accept_guest.set(true);
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&host, &mut slots);
        let image = heap.start as usize;
        host.register_texture(image, &Rc::new(42));
        record(heap.start + 20 * 32, View::Shader(image, None));

        let mut list = NativeList::default();
        let pipeline = Rc::new(ComputePso { pso: (), threads: [1; 3], binding: None });
        list.set_compute_pipeline(&pipeline);
        for start in [0usize, 8, 0] {
            list.set_compute_root_table(0, &heap, start);
            list.dispatch_indirect(indirect_addr).unwrap();
        }

        let _scope = host.clean_tables.begin(true, false);
        let before = host.backend.writes.get();
        host.batch_tables(&[&list]);
        let batched = host.backend.writes.get() - before;
        assert!(batched > 0, "guest On batches plain slots from indirect draws");
        assert!(table_clean_now(&host, &heap, 0, 16), "overlapping union certifies 0..16 once");
        assert!(!table_clean_now(&host, &heap, 8, 24), "texture slot keeps 8..24 ordered");

        // Remirror of certified tables skips TableScan work (no further plain writes).
        let writes = host.backend.writes.get();
        for cmd in &list.cmds {
            let Cmd::Dispatch { root, .. } = cmd else { unreachable!() };
            host.remirror_tables(root, None);
        }
        assert_eq!(
            host.backend.writes.get(),
            writes + 1,
            "only the ordered texture remirrors; clean spans skip rescans"
        );
        assert_eq!(heap.heap.borrow()[&20], (42, u32::MAX));
        crate::descriptor::forget(image);
    }
}

#[test]
fn batch_sync_keeps_a_materialized_typed_slot_ordered() {
    use crate::descriptor::{View, record};

    for mode in [descriptor_batch::Mode::On, descriptor_batch::Mode::Check] {
        let mut host = NativeHost::new(Recording::default());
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

        let _scope = host.clean_tables.begin(true, false);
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

/// A typed-buffer slot whose title memory cannot be read is not promoted, and stays pending: the
/// promotion read is a guarded one, not a plain load (#528).
#[test]
fn typed_buffer_promotion_leaves_an_unreadable_slot_pending() {
    use crate::descriptor::{View, record};
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    const LEN: usize = 1 << 14; // one 16 KiB page
    // SAFETY: an anonymous private mapping (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON).
    let memory = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 0x1002, -1, 0) };
    assert!(!memory.is_null() && memory as isize != -1);
    let mut host = NativeHost::new(Recording::default());
    // The plain-load path is on, so only `records_readable` keeps the read from faulting.
    (host.dense_entries, host.record_loads) = (true, true);
    host.memory().mapped(0x7000_0000, 65536, &PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None }, 0);
    let heap = host.heap(HeapKind::Resource, memory as u64, 4).unwrap();
    let handle = heap.start + 32;
    let key = heap.start as usize;
    host.register_buffer(key, 0x7000_0C04, 64);
    let mut srv = [0; 10];
    (srv[0], srv[1], srv[6]) = (41, 1, 4);
    record(handle, View::Shader(key, Some(srv)));
    assert!(host.mirror(handle).unwrap());
    assert!(heap.typed_pending.borrow().contains(1), "a typed buffer view waits for promotion");
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let before = host.backend.writes.get();
    // SAFETY: the mapping made above, taken away whole.
    assert_eq!(unsafe { mprotect(memory, LEN, 0) }, 0);
    // The mirror above asked in this scope; a draw is a later preparation, which asks again.
    host.prep_scope.set(host.prep_scope.get() + 1);
    host.materialize_typed_buffers(&roots, None, None);
    assert_eq!(host.backend.writes.get(), before, "nothing is promoted from unreadable memory");
    assert_eq!(host.typed_views.get(), 0);
    assert!(heap.typed_pending.borrow().contains(1), "the slot stays pending");
    // Readable again in a later preparation (the answer is asked once a scope): the same slot
    // is promoted by a later draw, through the plain load.
    // SAFETY: as above (PROT_READ | PROT_WRITE).
    assert_eq!(unsafe { mprotect(memory, LEN, 3) }, 0);
    host.prep_scope.set(host.prep_scope.get() + 1);
    host.materialize_typed_buffers(&roots, None, None);
    assert_eq!(host.typed_views.get(), 1);
    assert!(!heap.typed_pending.borrow().contains(1));
    crate::descriptor::forget(key);
    host.drop_heap(memory as u64);
    // SAFETY: the mapping made above, which nothing else names.
    assert_eq!(unsafe { munmap(memory, LEN) }, 0);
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
    let _scope = h.clean_tables.begin(true, false);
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
        let _scope = h.clean_tables.begin(true, false);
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
        let _preparation = h.clean_tables.begin(true, false);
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
            for cmd in &list.cmds {
                h.prep(cmd, &mut Vec::new(), &mut descriptor_batch::Check::default()).unwrap();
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
    assert_eq!(heap.unmapped.borrow().iter().map(|(i, _)| i).collect::<Vec<_>>(), [3]);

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

/// Remapping one span's pages must invalidate only that span: an untouched neighbour keeps its
/// buffer and generation bump without a `covering()` walk, and `memory_untouched` ignores a
/// change log range that does not overlap the stamp.
#[test]
fn refresh_spans_skips_untouched_spans_and_invalidates_remapped_ones() {
    let mut h = NativeHost::new(Recording::default());
    let page = 1usize << 16;
    let pool_a = PoolInfo { id: 1, base: 0x1000_0000, len: page, memory_entry: None };
    let pool_b = PoolInfo { id: 2, base: 0x2000_0000, len: page, memory_entry: None };
    let pool_c = PoolInfo { id: 3, base: 0x3000_0000, len: page, memory_entry: None };
    let left = 0x8000_0000usize;
    let right = left + 2 * page;
    h.memory.mapped(left, page, &pool_a, 0);
    h.memory.mapped(left + page, page, &pool_b, 0);
    h.memory.mapped(right, page, &pool_a, 0);
    h.memory.mapped(right + page, page, &pool_b, 0);
    let left_buf = h.resolve(left as u64, (2 * page) as u64).unwrap().0;
    let right_buf = h.resolve(right as u64, (2 * page) as u64).unwrap().0;
    let left_key = (left, 2 * page);
    let right_key = (right, 2 * page);
    let left_gen = h.spans.borrow()[&left_key].generation;
    h.refresh_spans();
    assert_eq!(h.spans.borrow()[&left_key].generation, left_gen);

    // A stamp over the left span stays valid when only the right pages remapped.
    let mut stamp = MirrorStamp::new([0; 12], h.span_generation.get(), 0, None, false);
    stamp.set_range(Some((left as u64, (2 * page) as u64)));
    h.memory.mapped(right + page, page, &pool_c, 0);
    let generation = h.memory.generation();
    assert!(h.memory_untouched(&stamp, generation), "left range is outside the remapped page");
    assert_eq!(stamp.memory.get(), generation);

    h.refresh_spans();
    {
        let spans = h.spans.borrow();
        assert!(spans.contains_key(&left_key), "untouched span stays");
        assert!(Rc::ptr_eq(&spans[&left_key].buf, &left_buf));
        assert_eq!(spans[&left_key].generation, generation);
        assert!(!spans.contains_key(&right_key), "remapped span is dropped as stale");
    }
    let replaced = h.resolve(right as u64, (2 * page) as u64).unwrap().0;
    assert!(!Rc::ptr_eq(&replaced, &right_buf), "remapped pages force a new span buffer");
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
    let mark = || h.clean_tables.mark(table, h.batch_dependencies(), None);
    {
        let _scope = h.clean_tables.begin(true, false);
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
        let _next = h.clean_tables.begin(true, false);
        mark();
        scan(&[a, placed, b], 1);
        // A plain descriptor store can bypass the host's invalidation hook.
        slots.copy_within(0..8, 16);
        scan(&old, 1);
        scan(&old, 0);
    }

    h.note_written_memo = PrepMode::Verify;
    let _scope = h.clean_tables.begin(true, false);
    h.clean_tables.mark(table, h.batch_dependencies(), None);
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
            let _scope = h.clean_tables.begin(true, false);
            h.clean_tables.mark((start, Rc::as_ptr(&heap).cast(), 0, COUNT), h.batch_dependencies(), None);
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
        let _scope = h.clean_tables.begin(true, false);
        h.clean_tables.mark((start, Rc::as_ptr(&heap).cast(), 0, 16), h.batch_dependencies(), None);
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

    // Span TOTAL - 1 is touched in the current submission (now == 2), so it is not idle yet.
    h.submissions.set(2);
    h.resolve(0x5_0000_0000 + (TOTAL - 1) as u64 * STRIDE, 0x2_0000).unwrap();
    h.backend.work.set(Some((1, 0)));

    assert!(!h.span_prune, "idle span pruning is off by default");
    h.refresh_spans();
    assert_eq!(h.spans.borrow().len(), TOTAL, "default-off switch skips pruning");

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

/// #1005: once `spans.len() > IDLE_SPANS`, repeated `refresh_spans()` calls within the same frame
/// must not rebuild the shown-span set and scan every span on every refresh.
#[test]
fn idle_span_pruning_runs_at_most_once_per_frame() {
    let mut h = NativeHost::new(Recording::default());
    h.span_prune = true;
    let pool_a = PoolInfo { id: 1, base: 0x1000_0000, len: 0x1_0000, memory_entry: None };
    let pool_b = PoolInfo { id: 2, base: 0x2000_0000, len: 0x1_0000, memory_entry: None };
    const STRIDE: usize = 0x2_0000;
    const TOTAL: usize = super::IDLE_SPANS + 4;
    for i in 0..TOTAL {
        let va = 0x6_0000_0000usize + i * STRIDE;
        h.memory.mapped(va, 0x1_0000, &pool_a, 0);
        h.memory.mapped(va + 0x1_0000, 0x1_0000, &pool_b, 0);
        // Touch every span in submission 1 so none are eligible to be pruned when `now == 1`.
        h.submissions.set(1);
        h.resolve(va as u64, STRIDE as u64).unwrap();
    }
    assert!(h.spans.borrow().len() > super::IDLE_SPANS);

    h.refresh_spans();
    h.refresh_spans();
    h.refresh_spans();
    assert_eq!(h.span_prune_runs.get(), 1, "prune_idle_spans must run at most once per frame");

    // Advancing to a new frame allows pruning to run once again.
    h.last_span_prune_frame
        .set(Some(crate::frame::current().wrapping_sub(1)));
    h.submissions.set(2);
    h.refresh_spans();
    assert_eq!(h.span_prune_runs.get(), 2, "prune_idle_spans runs again on the next frame");
    assert_eq!(h.spans.borrow().len(), super::IDLE_SPANS);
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
    let prepare = || h.prep(&list.cmds[0], &mut Vec::new(), &mut descriptor_batch::Check::default()).unwrap();
    let prepared = prepare();
    let span = Rc::downgrade(&h.spans.borrow()[&(START, STRIDE)].buf);
    assert_eq!(prepared.root.0, (first.base as u64).to_le_bytes());
    assert!(!Rc::ptr_eq(&prepared.bufs[0], &span.upgrade().unwrap()));

    h.backend.work.set(Some((1, 0)));
    h.submissions.set(1);
    h.refresh_spans();
    assert!(!h.spans.borrow().contains_key(&(START, STRIDE)));
    h.backend.work.set(Some((1, 1)));
    h.submissions.set(2);
    h.refresh_spans();
    assert!(span.upgrade().is_none());

    h.memory.mapped(START, PAGE, &second, 0);
    let prepared_again = prepare();
    assert_eq!(prepared_again.root.0, (second.base as u64).to_le_bytes());
    assert!(!Rc::ptr_eq(&prepared.bufs[0], &prepared_again.bufs[0]));
}

#[test]
fn cached_typed_mirror_replays_typed_entry_directly() {
    use crate::descriptor::View;
    let h = NativeHost::new(Recording::default());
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
}

#[test]
fn quick_run_inlines_null_and_image_null_like_ordered() {
    use crate::descriptor::View;
    use mirror_cache::PrepMode;
    const N: usize = 64;
    let mut records = vec![0u32; N * 8];
    let start = records.as_mut_ptr() as u64;
    let hosts = [PrepMode::Off, PrepMode::On, PrepMode::Verify].map(|mode| {
        let mut h = NativeHost::new(Recording::default());
        h.quick_run = quick_run::Switch::new(mode);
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
    for i in 0..N {
        let at = start + i as u64 * 32;
        match i % 4 {
            0 => crate::descriptor::record(at, View::Constant(0, 64)),
            1 => {
                let mut d = [0u32; 10];
                d[1] = 4; // TEXTURE_2D → ImageNull
                d[4] = 0;
                d[5] = 1;
                crate::descriptor::record(at, View::Shader(0, Some(d)));
            }
            2 => crate::descriptor::record(at, View::Constant(0, 256)),
            _ => records[i * 8..][..3].fill(0),
        }
    }
    for (h, _, root) in &hosts {
        h.remirror_tables(root, Some(&binding));
    }
    let (reference, want, _) = &hosts[0];
    for (h, heap, _) in &hosts[1..] {
        assert_eq!(h.backend.writes.get(), reference.backend.writes.get());
        assert_eq!(h.quick_run.differences(), 0);
        for index in 0..N {
            let got = heap.mirrored.borrow().get(&index).map(|s| (s.null_kind(), s.fixed_null(), s.memory_free()));
            let expect = want.mirrored.borrow().get(&index).map(|s| (s.null_kind(), s.fixed_null(), s.memory_free()));
            assert_eq!(got, expect, "stamp {index}");
            // Each host's null_view page has its own base pointer; compare presence + size only.
            let got_e = heap.heap.borrow().get(&index).copied();
            let want_e = want.heap.borrow().get(&index).copied();
            match (got_e, want_e) {
                (Some((_, gsz)), Some((_, wsz))) => assert_eq!(gsz, wsz, "slot {index} size"),
                (None, None) => {}
                (a, b) => panic!("slot {index} entry shape {a:?} vs {b:?}"),
            }
            assert_eq!(
                heap.pending_mirror.borrow().contains_key(&index),
                want.pending_mirror.borrow().contains_key(&index),
                "pending {index}"
            );
        }
    }
    // Null slots must carry the exact null_kind the ordered path publishes.
    assert!(want.mirrored.borrow().get(&0).is_some_and(|s| s.null_kind() == 1));
    assert!(want.mirrored.borrow().get(&1).is_some_and(|s| s.null_kind() == 2));
    // Second pass: already-null stamps refresh without new backend writes.
    let writes = reference.backend.writes.get();
    for (h, _, root) in &hosts {
        h.remirror_tables(root, Some(&binding));
    }
    for (h, _, _) in &hosts {
        assert_eq!(h.backend.writes.get(), writes, "null refresh is stamp-only");
        assert_eq!(h.quick_run.differences(), 0);
    }
}

#[test]
fn classify_changes_skips_pending_lookup_when_empty() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 8];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 8).unwrap();
    // Mix of empty + foreign so classify walks the stale path with an empty pending map.
    records[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
    records[3][..3].copy_from_slice(&[0xCAFE_BABE, 1, 2]);
    assert!(heap.pending_mirror.borrow().is_empty());
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, 8)],
        ..Binding::default()
    };
    h.remirror_tables(&roots, Some(&binding));
    // Empty/Foreign clear once then stamp fixed_null (no pending).
    assert!(!heap.pending_mirror.borrow().contains_key(&1));
    assert!(!heap.pending_mirror.borrow().contains_key(&3));
    assert!(heap.mirrored.borrow().get(&1).is_some_and(|s| s.fixed_null()));
    assert!(heap.mirrored.borrow().get(&3).is_some_and(|s| s.fixed_null()));
    assert!(!heap.pending_mirror.borrow().contains_key(&0));
    assert!(heap.mirrored.borrow().get(&0).is_some_and(|s| s.fixed_null()));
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
    assert!(heap.mirrored.borrow().get(&1).is_some_and(|s| s.fixed_null()));
    assert!(heap.mirrored.borrow().get(&2).is_some_and(|s| s.fixed_null()));
    assert!(!heap.pending_mirror.borrow().contains_key(&1));
    assert!(!heap.pending_mirror.borrow().contains_key(&2));

    // Overwriting a foreign record with another foreign record leaves zeroed side tables untouched.
    records[1][..3].copy_from_slice(&[0xCAFE_BABE, 1, 2]);
    h.bust_seen_tables();
    h.clean_tables.invalidate(heap.start, 0, 4);
    h.remirror_tables(&roots, Some(&binding));
    assert!(heap.mirrored.borrow().get(&1).is_some_and(|s| s.fixed_null()));
    let addresses = heap.addresses.borrow();
    // SAFETY: slot 1's 8 dwords were initialized by Pages::new.
    let addr_words = unsafe { std::slice::from_raw_parts(addresses.as_ref().unwrap().ptr().cast::<u32>().add(8), 8) };
    assert_eq!(addr_words, &[0; 8]);
}

#[test]
fn foreign_empty_null_slots_write_null_once_then_skip() {
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    records[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, 4)],
        ..Binding::default()
    };
    h.remirror_tables(&roots, Some(&binding));
    let after_first = h.backend.writes.get();
    assert!(heap.slot_is_null(1), "foreign must clear Metal once");
    assert!(heap.slot_is_null(0), "empty must clear Metal once");
    assert!(after_first >= 2, "null writes for foreign+empty: {after_first}");

    records[1][..3].copy_from_slice(&[0xCAFE_BABE, 1, 2]);
    h.remirror_tables(&roots, Some(&binding));
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(
        h.backend.writes.get(),
        after_first,
        "redundant foreign/empty must skip write_null"
    );
    assert!(heap.slot_is_null(1));
    assert!(heap.slot_is_null(0));
}

#[test]
fn null_slot_clears_when_real_view_mirrors_then_rewrites_null() {
    use crate::descriptor::View;
    use crate::native::memory::PoolInfo;
    let h = NativeHost::new(Recording::default());
    let mut bytes = vec![0u8; 4096];
    let pool = PoolInfo {
        id: 1,
        base: bytes.as_mut_ptr() as usize,
        len: bytes.len(),
        memory_entry: None,
    };
    h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    records[1][..3].copy_from_slice(&[0xDEAD_BEEF, 7, 9]);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, 4)],
        ..Binding::default()
    };
    h.remirror_tables(&roots, Some(&binding));
    assert!(heap.slot_is_null(1));
    let after_null = h.backend.writes.get();

    // Per-handle mirror: remirror_tables would skip via seen_tables under unchanged deps.
    crate::descriptor::record(start + 32, View::Constant(0x7000_0100, 256));
    assert!(h.mirror(start + 32).unwrap());
    assert!(
        !heap.slot_is_null(1),
        "real view must clear the null bit"
    );
    assert!(h.backend.writes.get() > after_null);
    assert!(heap.mirrored.borrow().contains_key(&1));

    let before_foreign = h.backend.writes.get();
    records[1] = [0u32; 8];
    records[1][..3].copy_from_slice(&[0xBADD_CAFE, 3, 4]);
    assert!(!h.mirror(start + 32).unwrap());
    assert!(heap.slot_is_null(1));
    assert!(
        h.backend.writes.get() > before_foreign,
        "view→foreign must write null again"
    );
    let after_again = h.backend.writes.get();
    assert!(!h.mirror(start + 32).unwrap());
    assert_eq!(h.backend.writes.get(), after_again);
}

#[test]
fn inline_cbv_classify_changes_takes_no_view_lock() {
    use crate::descriptor::{VIEW_LOCKS, View, decode_inline_cbv_record};
    let h = NativeHost::new(Recording::default());
    let mut records = [[0u32; 8]; 4];
    let start = records.as_mut_ptr() as u64;
    h.memory.mapped(
        0x7000_0000,
        65536,
        &PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        },
        0,
    );
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    *heap.addresses.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, 4 * 32).unwrap()));
    *heap.strides.borrow_mut() = Some(Rc::new(Pages::new(&h.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8).unwrap()));

    crate::descriptor::record(start, View::Constant(0x7000_0100, 256));
    crate::descriptor::record(start + 32, View::Constant(0, 64));
    let rec0 = record_at(start);
    let rec1 = record_at(start + 32);
    assert_eq!(decode_inline_cbv_record(rec0), Some((0x7000_0100, 256)));
    assert_eq!(decode_inline_cbv_record(rec1), Some((0, 64)));
    assert!(baremetal_backend::guest_descriptor::is_view_tag_bytes(&rec0));
    assert!(baremetal_backend::guest_descriptor::is_view_tag_bytes(&rec1));

    VIEW_LOCKS.set(0);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let binding = Binding {
        table_entries: vec![(0, 4)],
        ..Binding::default()
    };
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(VIEW_LOCKS.get(), 0, "inline CBVs must classify/mirror without locking VIEWS");
    assert!(heap.mirrored.borrow().contains_key(&0));
    assert!(heap.mirrored.borrow().get(&1).is_some_and(|s| s.null_kind() == 1));

    // Second pass: stamps match, still no view-table lock.
    VIEW_LOCKS.set(0);
    h.remirror_tables(&roots, Some(&binding));
    assert_eq!(VIEW_LOCKS.get(), 0);
}

#[test]
fn inplace_strided_apply_equals_mirror_words() {
    use crate::native::inplace_entries::{self, SLOT};
    let mut slots = [0u32; 16];
    let start = slots.as_mut_ptr() as u64;
    let h = NativeHost::new(Recording::default());
    h.memory.mapped(
        0x7000_0000,
        65536,
        &PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        },
        0,
    );
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0000, 256));
    assert!(h.mirror(start).unwrap());
    let words = h.backend.argument_words(&heap.heap, 0).unwrap();
    assert_ne!(words, [0; 3]);
    let [tag, view_i, generation] = unsafe { (start as *const [u32; 3]).read_unaligned() };
    assert_eq!(tag, crate::descriptor::VIEW_TAG);
    let desc = h.backend.capture_descriptor(&heap.heap, 0);
    let record = inplace_entries::classic_record(view_i, generation);
    h.inplace_keeps.borrow_mut().insert(
        (view_i, generation),
        super::InplaceKeep {
            desc,
            resources: None,
            record,
        },
    );
    let packed = inplace_entries::pack_slot(words, view_i, generation);
    unsafe {
        (start as *mut [u8; SLOT]).write_unaligned(packed);
        std::ptr::copy_nonoverlapping(slots.as_ptr(), slots.as_mut_ptr().add(8), 8);
    }
    let dest = unsafe { std::slice::from_raw_parts((start + 32) as *const u8, SLOT) };
    assert!(h.apply_inplace_slot(&heap, 1, dest, 0, 0).is_some());
    assert_eq!(h.backend.argument_words(&heap.heap, 1), Some(words));
    assert_eq!(h.shadow_inplace_words(dest), Some(words));
    let mut bad = packed;
    bad[0] ^= 0xff;
    assert_ne!(inplace_entries::entry_words(&bad), Some(words));
    drop(heap);
}

#[test]
fn inplace_strided_apply_carries_texture_view_id() {
    use crate::native::inplace_entries::{self, SLOT};
    let mut slots = [0u32; 16];
    let start = slots.as_mut_ptr() as u64;
    let h = NativeHost::new(Recording::default());
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    let words = [0xDEAD_0000, 0xABCD_EF01, 64];
    let view_i = 9u32;
    let generation = 3u32;
    h.backend.write_buffer(&heap.heap, 0, &RecordedBuffer { _memory: None, release: None }, words[0] as *const u8, words[2] as u32);
    let base = h.backend.capture_descriptor(&heap.heap, 0);
    let desc = h.backend.descriptor_with_words(&base, words);
    h.backend.write_descriptor(&heap.heap, 0, &desc);
    let record = inplace_entries::classic_record(view_i, generation);
    h.set_resource_version_for_test(42, 7);
    h.inplace_keeps.borrow_mut().insert(
        (view_i, generation),
        super::InplaceKeep {
            desc,
            resources: Some((42, 7)),
            record,
        },
    );
    let packed = inplace_entries::pack_slot(words, view_i, generation);
    unsafe {
        (start as *mut [u8; SLOT]).write_unaligned(packed);
        std::ptr::copy_nonoverlapping(slots.as_ptr(), slots.as_mut_ptr().add(8), 8);
    }
    let dest = unsafe { std::slice::from_raw_parts((start + 32) as *const u8, SLOT) };
    assert!(h.apply_inplace_slot(&heap, 1, dest, 0, 0).is_some());
    let got = h.backend.argument_words(&heap.heap, 1).unwrap();
    assert_eq!(got[0], words[0]);
    assert_eq!(got[2], words[2]);
    assert_eq!(
        h.mirrored_resources_for_test(&heap, 1),
        Some((42, 7)),
        "resource stamp must come from keep, not title spare bytes"
    );
    drop(heap);
}

#[test]
fn inplace_apply_falls_back_when_resource_version_changes() {
    use crate::native::inplace_entries::{self, SLOT};
    let mut slots = [0u32; 16];
    let start = slots.as_mut_ptr() as u64;
    let h = NativeHost::new(Recording::default());
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    let old_words = [0x1111_0000, 0xAAAA, 32];
    let new_words = [0x2222_0000, 0, 64];
    let view_i = 3u32;
    let generation = 1u32;
    h.backend.write_buffer(
        &heap.heap,
        0,
        &RecordedBuffer { _memory: None, release: None },
        old_words[0] as *const u8,
        old_words[2] as u32,
    );
    let old_desc = h.backend.descriptor_with_words(
        &h.backend.capture_descriptor(&heap.heap, 0),
        old_words,
    );
    h.backend.write_descriptor(&heap.heap, 0, &old_desc);
    h.set_resource_version_for_test(99, 1);
    h.inplace_keeps.borrow_mut().insert(
        (view_i, generation),
        super::InplaceKeep {
            desc: old_desc,
            resources: Some((99, 1)),
            record: inplace_entries::classic_record(view_i, generation),
        },
    );
    let packed = inplace_entries::pack_slot(old_words, view_i, generation);
    unsafe {
        (start as *mut [u8; SLOT]).write_unaligned(packed);
    }
    let slot = unsafe { std::slice::from_raw_parts(start as *const u8, SLOT) };
    assert!(h.apply_inplace_slot(&heap, 0, slot, 0, 0).is_some());
    h.set_resource_version_for_test(99, 2);
    assert!(
        h.apply_inplace_slot(&heap, 0, slot, 0, 1).is_none(),
        "stale keep must fall back to classic remirror"
    );
    let new_desc = h.backend.descriptor_with_words(
        &h.backend.capture_descriptor(&heap.heap, 0),
        new_words,
    );
    h.backend.write_descriptor(&heap.heap, 0, &new_desc);
    assert_eq!(h.backend.argument_words(&heap.heap, 0), Some(new_words));
    drop(heap);
}

#[test]
fn seen_tables_skips_duplicate_clean_tables_and_busts_on_dependency_change() {
    use crate::descriptor::{View, record};
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 256];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 32).unwrap();
    let key = start as usize;
    let roots = [Some(Root::Table(heap.clone(), 0))];
    h.register_texture(key, &Rc::new(11));
    record(start, View::Shader(key, None));

    let _scope = h.clean_tables.begin(true, false);
    h.bust_seen_tables();
    h.clear_seen_table_hits_for_test();

    h.remirror_tables(&roots, None);
    assert!(table_clean_now(&h, &heap, 0, 16));
    assert!(h.seen_tables_len_for_test() >= 1, "first remirror inserts the clean table");
    let writes = h.backend.writes.get();

    h.clear_seen_table_hits_for_test();
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), writes, "seen skip does no remirror work");
    assert!(h.seen_table_hits_for_test() >= 1, "second remirror takes the O(1) seen path");

    // Mid-submission dependency change must bust seen immediately.
    h.register_buffer(key + 1, 0, 16);
    assert_eq!(h.seen_tables_len_for_test(), 0, "resources_epoch change clears seen via deps");
    h.clear_seen_table_hits_for_test();
    h.remirror_tables(&roots, None);
    assert_eq!(h.seen_table_hits_for_test(), 0, "after deps change the first remirror rescans");
    assert!(h.seen_tables_len_for_test() >= 1);
    h.clear_seen_table_hits_for_test();
    h.remirror_tables(&roots, None);
    assert!(h.seen_table_hits_for_test() >= 1, "seen path recovers after re-certify");
}

#[test]
fn seen_tables_busts_immediately_on_uav_note_written() {
    use crate::descriptor::{View, record};
    let h = NativeHost::new(Recording::default());
    let mut slots = [0u32; 8 * 16];
    let start = slots.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    record(start, View::Unordered(0x5e00_e110, 0, None));
    let roots = [Some(Root::Table(heap.clone(), 0))];

    let _scope = h.clean_tables.begin(true, false);
    h.bust_seen_tables();
    h.remirror_tables(&roots, None);
    assert!(h.seen_tables_len_for_test() >= 1);
    h.clear_seen_table_hits_for_test();
    h.remirror_tables(&roots, None);
    assert!(h.seen_table_hits_for_test() >= 1);

    // A dispatch's UAV note must drop seen so the next remirror rechecks.
    h.note_written(&roots, None);
    assert_eq!(h.seen_tables_len_for_test(), 0, "UAV note_written busts seen_tables");
    h.clear_seen_table_hits_for_test();
    h.remirror_tables(&roots, None);
    assert_eq!(h.seen_table_hits_for_test(), 0);
    assert!(h.seen_tables_len_for_test() >= 1);
}

#[test]
fn translated_args_bit_identical_across_constants_tables_views_and_threads() {
    use baremetal_shader::emit::{DISPATCH_THREADS, QUAD_SAMPLE_MASK, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET, UserData};
    use baremetal_shader::RootType;

    let h = NativeHost::new(Recording::default());
    let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
    let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
    h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);

    let root = vec![
        Some(Root::View(0x7000_0180)),
        Some(Root::Constants(vec![7, 8, 9])),
        Some(Root::Table(heap.clone(), 3)),
    ];
    let ud = |index, slot, root, dword| UserData { index, slot, root, dword };
    let b = Binding {
        dwords: 12,
        user_data: vec![
            ud(0, 1, RootType::Constants, 1),
            ud(1, 0, RootType::Descriptor, ROOT_SRV_VIEW),
            ud(2, 0, RootType::Descriptor, ROOT_UAV_VIEW),
            ud(3, 0, RootType::Descriptor, ROOT_VIEW_OFFSET),
            ud(4, QUAD_SAMPLE_MASK, RootType::Constants, 0),
            ud(5, 0, RootType::Descriptor, 0),
            ud(6, 0, RootType::Descriptor, 1),
            ud(7, DISPATCH_THREADS, RootType::Constants, 0),
            ud(8, DISPATCH_THREADS, RootType::Constants, 1),
            ud(9, DISPATCH_THREADS, RootType::Constants, 2),
            ud(10, 2, RootType::Table, 0),
            ud(11, baremetal_shader::emit::FRAME_SECONDS, RootType::Constants, 0),
        ],
        views: vec![(0, super::super::list::View::Cbv)],
        ..Binding::default()
    };
    let prep = || Prep {
        root: RootArgs::default(),
        ps_root: None,
        bufs: vec![],
        vertex: vec![],
        index: None,
        blit: vec![],
        indirect: None,
        count: None,
        heap: None,
        heap_all_stages: 0,
        heap_all_writes: false,
        heap_ranges: (0, 0),
        heap_ranges_complete: true,
        has_root_buffers: false,
    };
    let mut first = prep();
    h.translated_args(&root, &b, Some(&heap), [4, 5, 6], Some(0b1010), &mut first, super::super::recorded_root::Replay::Legacy).unwrap();
    let mut second = prep();
    h.translated_args(&root, &b, Some(&heap), [4, 5, 6], Some(0b1010), &mut second, super::super::recorded_root::Replay::Legacy).unwrap();
    assert_eq!(first.root.0, second.root.0, "repeated translated_args must be bit-identical");

    let view = addr::pair_index(8, 1);
    let table_offset = 3u32 * 32; // Resource heap step
    let expect = RootArgs::default().constants(&[
        8,
        view,
        view + 1,
        0x2180,
        0b1010,
        0x7000_0180,
        0,
        4,
        5,
        6,
        table_offset,
        super::super::exposure::step_bits(),
    ]);
    assert_eq!(&first.root.0[..expect.0.len()], &expect.0[..]);
    assert!(first.root.0.len() > expect.0.len(), "root view GPU address appends after dwords");
    assert_eq!(first.bufs.len(), 1);
}

#[cfg(target_os = "macos")]
#[test]
fn retirement_holds_only_pool_blocks_with_unfinished_work() {
    let h = NativeHost::new(Recording::default());
    h.backend.work.set(Some((5, 4)));
    let unmapped = crate::resource::RawMemory::zeroed_with_drop(65536, 65536, || {});
    assert!(h.defer_or_return_memory_for(unmapped, true).is_some());

    let raw = crate::resource::RawMemory::zeroed_with_drop(65536, 65536, || {});
    let addr = raw.address() as usize;
    let pool = PoolInfo { id: 1, base: addr, len: 65536, memory_entry: None };
    h.memory.mapped(addr, pool.len, &pool, 0);
    assert!(h.defer_or_return_memory_for(raw, true).is_none());
    assert!(h.take_ready_memory().is_empty());
    h.backend.work.set(Some((6, 5)));
    let ready = h.take_ready_memory();
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].address(), addr as u64);
    h.memory.unmapped(addr, pool.len);
    drop(ready);
}

#[cfg(target_os = "macos")]
#[test]
fn retirement_keeps_an_unfinished_pool_block_mapped_at_teardown() {
    static FREED: AtomicBool = AtomicBool::new(false);
    FREED.store(false, Ordering::Relaxed);
    let h = NativeHost::new(Recording::default());
    let size = 65536;
    let raw = crate::resource::RawMemory::zeroed_with_drop(size, size, || {
        FREED.store(true, Ordering::Release);
    });
    let ptr = raw.as_ptr();
    let addr = ptr as usize;
    let pool = PoolInfo { id: 1, base: addr, len: size, memory_entry: None };
    h.memory.mapped(addr, pool.len, &pool, 0);
    h.backend.work.set(Some((5, 4)));
    assert!(h.defer_or_return_memory_for(raw, true).is_none());
    drop(h);
    assert!(!FREED.load(Ordering::Acquire));

    // SAFETY: the synthetic backend submits no real work. The allocation was retained
    // with this layout when the host dropped, and no other code can access it now.
    unsafe { std::alloc::dealloc(ptr, std::alloc::Layout::from_size_align(size, size).unwrap()) };
}

/// #533's cost rework: a pool-backed block with no wrap of its own waits in the fence-ordered
/// queue, not among the per-entry scanned `held_memory` holds — the scan of every held block at
/// every title-lock drop cost the first A/B of this change (PR #836) about 39% of a world frame.
#[cfg(target_os = "macos")]
#[test]
fn a_pool_block_waits_in_the_fence_queue_not_the_per_entry_scan() {
    let h = NativeHost::new(Recording::default());
    let freed = Arc::new(AtomicBool::new(false));
    let raw = {
        let f = freed.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || f.store(true, Ordering::Release))
    };
    let addr = raw.address() as usize;
    let pool = PoolInfo { id: 1, base: addr, len: 65536, memory_entry: None };
    h.memory.mapped(addr, pool.len, &pool, 0);
    h.backend.work.set(Some((5, 4)));
    assert!(h.defer_or_return_memory_for(raw, true).is_none());
    assert!(
        h.held_memory.borrow().0.is_empty(),
        "the pool hold must not join the per-entry scanned queue"
    );
    assert!(!h.fence_holds.borrow().is_empty());
    assert!(h.take_ready_memory().is_empty());
    h.backend.work.set(Some((6, 5)));
    let ready = h.take_ready_memory();
    assert_eq!(ready.len(), 1);
    drop(ready);
    assert!(freed.load(Ordering::Acquire));
    assert!(h.fence_holds.borrow().is_empty());
}

/// The title's record copies announce themselves (`BAREMETAL_DESC_SITES`, #536):
/// a table no write reached since its last scan skips the rescan the next
/// submission would otherwise repeat, and the mirroring is exactly what the
/// host without the switch produces.
#[test]
fn announced_writes_skip_submission_rescans_without_changing_the_mirrors() {
    let run = |desc_sites: &str| {
        // SAFETY: the test runs one thread at a time (`.cargo/config.toml`),
        // and the hosts below are constructed under the value it sets.
        unsafe { std::env::set_var("BAREMETAL_DESC_SITES", desc_sites) };
        let h = NativeHost::new(Recording::default());
        let mut pool = vec![0u32; 16384];
        h.memory.mapped(
            0x7000_0000,
            pool.len() * 4,
            &PoolInfo {
                id: 1,
                base: pool.as_mut_ptr() as usize,
                len: pool.len() * 4,
                memory_entry: None,
            },
            0,
        );
        let mut records = vec![0u32; 16 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
        let write = |i: usize, at: u64| {
            crate::descriptor::record(
                start + (i * 32) as u64,
                crate::descriptor::View::Constant(0x7000_0000 + at, 256),
            )
        };
        for i in 0..16 {
            write(i, (i * 256) as u64);
        }
        let roots = [Some(Root::Table(heap.clone(), 0))];
        // The switch is what the host read at `new`; the announce range is
        // what the heap registered with it.
        assert_eq!(heap.writes.get().is_some(), h.desc_sites.announce());
        let submit = || {
            let _scope = h
                .clean_tables
                .begin(h.table_clean, h.desc_sites.skip_scans());
            // As execute does: seen_tables is per-submission only.
            h.bust_seen_tables();
            // What this submission's scan decision is asked of, before it runs.
            let deps = table_clean::Dependencies {
                memory: h.memory.generation(),
                resources: h.resources_epoch.get(),
                spans: h.spans_made.get(),
            };
            let table = (start, std::rc::Rc::as_ptr(&heap).cast(), 0, 16);
            let would_skip = h.clean_tables.contains(table, deps);
            h.remirror_tables(&roots, None);
            would_skip
        };
        let entries = || heap.heap.borrow().clone();
        // Submission one: everything mirrors; nothing was clean before it.
        assert!(!submit());
        let after_first = entries();
        assert_eq!(h.backend.writes.get(), 16);
        // Between submissions the title rewrites one entry to a new view, and
        // the instrumented store announces it (the off host has no announce to
        // make).
        write(5, 0x900);
        if h.desc_sites.announce() {
            baremetal_core::desc_writes::note_range((start + 5 * 32) as usize, 32);
        }
        // Submission two: the announced write ends the clean mark, the rescan
        // finds the entry, and the mirrors match the host without the switch.
        assert!(!submit());
        let after_second = entries();
        assert_eq!(after_second[&5], (pool.as_ptr() as usize + 0x900, 256));
        assert_eq!(h.backend.writes.get(), 17);
        // Submission three: nothing was written. The off host rescans as it
        // always does; the on host proves the span unchanged and skips.
        assert_eq!(submit(), h.desc_sites.skip_scans());
        assert_eq!(entries(), after_second, "the skip changed nothing");
        assert_eq!(h.backend.writes.get(), 17);
        // The heap's announce range is process-global: give it back before
        // the next run allocates its records where this one did.
        h.drop_heap(start);
        // SAFETY: the value is this test's to remove.
        unsafe { std::env::remove_var("BAREMETAL_DESC_SITES") };
        (after_first, after_second)
    };
    let (off_first, off_second) = run("0");
    let (on_first, on_second) = run("1");
    // The two runs had different heaps; the entries agree by value: the
    // announced skip is equivalent to the rescan it replaced.
    assert_eq!(off_first, on_first);
    assert_eq!(off_second, on_second);
}

/// `check` (#536) counts the entries a scan finds changed although no write
/// announced them since the last scan: the site map's misses. Every change
/// announced leaves the count at 0.
#[test]
fn check_counts_the_changes_no_write_announced() {
    // SAFETY: as above.
    unsafe { std::env::set_var("BAREMETAL_DESC_SITES", "check") };
    let h = NativeHost::new(Recording::default());
    let mut pool = vec![0u32; 16384];
    h.memory.mapped(
        0x7000_0000,
        pool.len() * 4,
        &PoolInfo {
            id: 1,
            base: pool.as_mut_ptr() as usize,
            len: pool.len() * 4,
            memory_entry: None,
        },
        0,
    );
    let mut records = vec![0u32; 16 * 8];
    let start = records.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 16).unwrap();
    let write = |i: usize, at: u64| {
        crate::descriptor::record(
            start + (i * 32) as u64,
            crate::descriptor::View::Constant(0x7000_0000 + at, 256),
        )
    };
    for i in 0..16 {
        write(i, (i * 256) as u64);
    }
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let submit = || {
        let _scope = h
            .clean_tables
            .begin(h.table_clean, h.desc_sites.skip_scans());
        h.bust_seen_tables();
        h.remirror_tables(&roots, None);
    };
    submit();
    let (missed, _, _) = desc_sites::counts();
    assert_eq!(missed, 0, "the first scan has no earlier mark to miss");
    // A rewrite to a new view that no store announced (a path the site map
    // does not cover): the generation never moved, so `1` would wrongly have
    // skipped the rescan.
    write(3, 0x800);
    submit();
    let (missed, skipped, announced) = desc_sites::counts();
    assert_eq!(
        (missed, skipped, announced),
        (1, 1, 0),
        "the changed entry had no announce"
    );
    let top = desc_sites::top_misses();
    assert_eq!(
        top,
        vec![(3 * 32, 32, 1)],
        "check names the missed heap offset and record size"
    );
    desc_sites::report(1);
    // An announced rewrite: counted as announced, not missed.
    write(4, 0x700);
    baremetal_core::desc_writes::note_range((start + 4 * 32) as usize, 32);
    submit();
    let (missed, skipped, announced) = desc_sites::counts();
    assert_eq!(
        (missed, skipped),
        (0, 0),
        "the announce explained the rescan"
    );
    assert_eq!(announced, 1);
    desc_sites::report(2);
    assert_eq!(desc_sites::counts().0, 0, "the report drained the counts");
    // The heap's announce range is process-global: give it back.
    h.drop_heap(start);
    // SAFETY: the value is this test's to remove.
    unsafe { std::env::remove_var("BAREMETAL_DESC_SITES") };
}
