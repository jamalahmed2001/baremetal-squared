//! Capture a native host submission at the backend boundary without a GPU or shader converter.

use super::host::NativeHost;
use super::list::NativeList;
use super::memory::{PoolInfo, PoolObserver};
use std::cell::RefCell;
use std::rc::Rc;
use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
use baremetal_backend::resources::*;

#[test]
fn a_draw_with_only_vertex_slot_two_submits_its_buffer() {
    let host = NativeHost::new(Capture::default());
    let pool = PoolInfo {
        id: 1,
        base: 0x40000,
        len: 0x4000,
        memory_entry: None,
    };
    host.memory().mapped(0x80000, pool.len, &pool, 0);
    let mut list = NativeList::default();
    list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    list.set_render_targets(&[Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 1, 1))], None);
    list.set_vertex_buffer(2, 0x80100);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    host.execute(&(), &[&list], &[], &[]).unwrap();

    assert_eq!(host.unmapped(), 0, "empty vertex slots dropped the draw");
    assert_eq!(*host.backend.draws.borrow(), [vec![(2, 0x40000, 0x40100)]]);
}

#[derive(Default)]
pub(super) struct Capture {
    pub(super) views: RefCell<Vec<ViewDesc>>,
    // For each draw, the (slot, pool base, resolved address) bindings received.
    draws: RefCell<Vec<Vec<(usize, usize, usize)>>>,
    compute_barriers: RefCell<Vec<Vec<bool>>>,
    render_barriers: RefCell<Vec<bool>>,
    host_buffers: RefCell<Vec<Box<[u8]>>>,
    // (heap index, pool base, resolved address, size) for each buffer descriptor write.
    pub(super) buffer_writes: RefCell<Vec<(usize, usize, usize, u32)>>,
    // When set, `submit_passes` fails with it: (whether the command buffer committed, the pass
    // indices dropped from it).
    pub(super) refuse: std::cell::RefCell<Option<(bool, Vec<usize>)>>,
}

pub(super) enum CapturedDescriptor {
    Buffer(usize, usize, u32),
    Texture(TextureDesc),
}

impl super::host::DescriptorBackend for Capture {
    type Descriptor = CapturedDescriptor;
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        if let Some(t) = heap.borrow()[index] { return CapturedDescriptor::Texture(t); }
        let writes = self.buffer_writes.borrow();
        let &(_, base, ptr, size) = writes.iter().rev().find(|w| w.0 == index).expect("written entry");
        CapturedDescriptor::Buffer(base, ptr, size)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        match entry {
            CapturedDescriptor::Buffer(base, ptr, size) => self.write_buffer(heap, index, base, *ptr as *const u8, *size),
            CapturedDescriptor::Texture(t) => self.write_texture(heap, index, t, 0.0),
        }
    }
}

impl GraphicsBackend for Capture {
    type RenderPipeline = ();

    fn submit_passes(&self, _: &(), work: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
        if let Some((committed, refused)) = self.refuse.borrow().as_ref() {
            return Err(SubmitFailure {
                committed: *committed,
                refused: refused.clone(),
                error: "refused for the test".to_string(),
            });
        }
        for pass in work.passes {
            match pass {
                Pass::Compute(dispatches) => {
                    self.compute_barriers
                        .borrow_mut()
                        .push(dispatches.iter().map(|d| d.barrier_before).collect());
                }
                Pass::Render(render) => {
                    self.render_barriers.borrow_mut().push(render.barrier_before);
                    for draw in &render.draws {
                        self.draws.borrow_mut().push(
                            draw.vertex_buffers
                                .iter()
                                .map(|&(slot, base, address)| (slot, *base, address as usize))
                                .collect(),
                        );
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
        unreachable!()
    }
}

impl ComputeBackend for Capture {
    type Queue = ();
    type Fence = std::cell::Cell<u64>;
    type Buffer = usize;
    type Pipeline = ();
    type Heap = RefCell<Vec<Option<TextureDesc>>>;

    fn wrap_title_memory(&self, base: *mut u8, _: usize) -> Result<usize, String> {
        Ok(base as usize)
    }

    fn create_queue(&self) -> Result<(), String> {
        unreachable!()
    }
    fn create_fence(&self, v: u64) -> Result<Self::Fence, String> {
        Ok(v.into())
    }
    fn host_buffer(&self, len: usize) -> Result<(usize, *mut u8), String> {
        let mut bytes = vec![0; len].into_boxed_slice();
        let ptr = bytes.as_mut_ptr();
        self.host_buffers.borrow_mut().push(bytes);
        Ok((ptr as usize, ptr))
    }
    fn gpu_address(&self, _: &usize, _: *const u8) -> u64 {
        unreachable!()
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

impl ResourceBackend for Capture {
    type Texture = TextureDesc;
    type Sampler = ();

    fn create_heap(&self, _: HeapKind, count: usize) -> Result<Self::Heap, String> {
        Ok(RefCell::new(vec![None; count]))
    }
    fn heap_address(&self, _: &Self::Heap, index: usize) -> u64 {
        (index * 32) as u64
    }
    fn write_buffer(&self, heap: &Self::Heap, index: usize, base: &usize, address: *const u8, size: u32) {
        heap.borrow_mut()[index] = None;
        self.buffer_writes.borrow_mut().push((index, *base, address as usize, size));
    }
    fn write_texture(&self, heap: &Self::Heap, slot: usize, tex: &TextureDesc, _: f32) {
        heap.borrow_mut()[slot] = Some(*tex);
    }
    fn write_sampler(&self, _: &Self::Heap, _: usize, _: &(), _: f32) {
        unreachable!()
    }
    fn clear_entry(&self, _: &Self::Heap, _: usize) {
        unreachable!()
    }
    fn create_texture(&self, desc: &TextureDesc) -> Result<TextureDesc, String> {
        Ok(*desc)
    }
    fn create_texture_view(&self, tex: &TextureDesc, view: &ViewDesc) -> Result<TextureDesc, String> {
        self.views.borrow_mut().push(*view);
        Ok(TextureDesc {
            format: view.format,
            ..*tex
        })
    }
    fn create_texture_over_memory(
        &self,
        _: &usize,
        _: *const u8,
        _: &TextureDesc,
        _: usize,
    ) -> Result<TextureDesc, String> {
        unreachable!()
    }
    fn linear_alignment(&self, _: Format) -> usize {
        unreachable!()
    }
    fn upload_texture(&self, _: &TextureDesc, _: usize, _: usize, _: &[u8], _: usize, _: usize) {
        unreachable!()
    }
    fn read_texture(&self, _: &TextureDesc, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {
        unreachable!()
    }
    fn create_sampler(&self, _: &SamplerDesc) -> Result<(), String> {
        unreachable!()
    }
}

/// A pool of real memory shown to the "title" at an alias, the way `title_tests` makes one.
fn aliased_pool(host: &NativeHost<Capture>, mem: &[u8]) -> u64 {
    let base = mem.as_ptr() as usize;
    let alias = (base + 0x8000_0000) & !0xfff;
    let pool = PoolInfo { id: 1, base, len: mem.len(), memory_entry: None };
    host.memory().mapped(alias, pool.len, &pool, 0);
    alias as u64
}

#[test]
fn a_submission_that_never_committed_pays_its_value_writes_on_the_cpu() {
    let backend = Capture::default();
    backend.refuse.replace(Some((false, Vec::new())));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    list.fill(alias + 0x200, 4, 0x5A);
    let err = host.execute(&(), &[&list], &[], &[]);
    assert!(err.is_err(), "the backend refused the submission");
    assert_eq!(&mem[0x100..0x108], &[0xAB; 8], "the lost submission's first fill was not paid");
    assert_eq!(&mem[0x200..0x204], &[0x5A; 4], "the lost submission's second fill was not paid");
}

#[test]
fn a_committed_failure_leaves_the_fills_to_the_backend() {
    let backend = Capture::default();
    // The command buffer commits, but pass 0 (the first fill) and pass 1 (the draw) are dropped.
    // The backend re-encodes the refused pass's fills itself (#80), in the GPU's order: the host
    // pays none of them here, where a CPU write would let a waiter go on before this command
    // buffer's earlier GPU passes have run.
    backend.refuse.replace(Some((true, vec![0, 1])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let mut list = NativeList::default();
    list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    list.set_render_targets(&[Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 1, 1))], None);
    list.fill(alias + 0x100, 8, 0xAB); // pass 0: refused
    list.set_vertex_buffer(2, alias + 0x300);
    list.draw_instanced(3, 1, 0, 0).unwrap(); // pass 1: refused
    list.fill(alias + 0x200, 4, 0x5A); // pass 2: kept, runs on the GPU
    let err = host.execute(&(), &[&list], &[], &[]);
    assert!(err.is_err(), "the backend refused passes 0 and 1");
    assert_eq!(&mem[0x100..0x108], &[0; 8], "a committed failure's fills are the backend's (re-encoded)");
    assert_eq!(&mem[0x200..0x204], &[0; 4], "a kept pass's fill must stay with the GPU");
}

/// A submission that never committed lost every pass, and no GPU work of its is in flight: the
/// host pays all of its fills on the CPU, so a waiter on one goes on (#80).
#[test]
fn an_uncommitted_failure_pays_every_fill_on_the_cpu() {
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    list.fill(alias + 0x200, 4, 0x5A);
    let err = host.execute(&(), &[&list], &[], &[]);
    assert!(err.is_err(), "the backend refused the submission");
    assert_eq!(&mem[0x100..0x108], &[0xAB; 8], "the first fill was paid");
    assert_eq!(&mem[0x200..0x204], &[0x5A; 4], "the second fill was paid");
}

/// A submission that never committed waited for a fence value: its fills come after that value is
/// reached, not at once (#484). Until then the host holds them.
#[test]
fn an_uncommitted_failure_holds_its_fills_until_its_waits_are_reached() {
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let gate = Rc::new(host.backend.create_fence(0).unwrap());
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    let err = host.execute(&(), &[&list], &[(&gate, 1)], &[]);
    assert!(err.is_err(), "the backend refused the submission");
    assert_eq!(&mem[0x100..0x108], &[0; 8], "the fill landed before the value it waited for");
    assert!(host.holds_fills());
    assert_eq!(host.pay_held_fills(), (0, 1), "the wait is not reached yet");
    assert_eq!(&mem[0x100..0x108], &[0; 8]);
    host.backend.signal(&gate, 1);
    assert_eq!(host.pay_held_fills(), (1, 0), "the wait is reached");
    assert_eq!(&mem[0x100..0x108], &[0xAB; 8], "the fill was paid");
    assert!(!host.holds_fills());
}

/// Fills held for a wait keep their order: a later lost submission with no wait of its own is held
/// behind them, so its value write does not land first and get overwritten (#484).
#[test]
fn a_later_uncommitted_failure_waits_behind_held_fills() {
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let gate = Rc::new(host.backend.create_fence(0).unwrap());
    let mut first = NativeList::default();
    first.fill(alias + 0x100, 4, 0x11);
    assert!(host.execute(&(), &[&first], &[(&gate, 1)], &[]).is_err());
    let mut second = NativeList::default();
    second.fill(alias + 0x100, 4, 0x22);
    assert!(host.execute(&(), &[&second], &[], &[]).is_err());
    assert_eq!(&mem[0x100..0x104], &[0; 4], "the later fill went ahead of the held one");
    host.backend.signal(&gate, 1);
    assert_eq!(host.pay_held_fills(), (2, 0));
    assert_eq!(&mem[0x100..0x104], &[0x22; 4], "the fills landed in queue order");
}

/// A held fill whose wait is reached is paid by the next submission, with no other call.
#[test]
fn the_next_submission_pays_fills_whose_waits_are_reached() {
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let gate = Rc::new(host.backend.create_fence(0).unwrap());
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 4, 0x33);
    assert!(host.execute(&(), &[&list], &[(&gate, 1)], &[]).is_err());
    host.backend.signal(&gate, 1);
    host.backend.refuse.replace(None);
    host.execute(&(), &[], &[], &[]).unwrap();
    assert_eq!(&mem[0x100..0x104], &[0x33; 4], "the next submission paid the held fill");
}

/// With `BAREMETAL_AV_FIX=1`, a held fill stays on its hold-time pages after the title remaps the
/// VA onto a soft-list stand-in — re-resolving would zero the soft-list next-link (#484 / AVNULL).
#[test]
fn a_held_fill_writes_its_original_pages_after_a_title_remap() {
    let _fix = super::host::force_av_fix(true);
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let gate = Rc::new(host.backend.create_fence(0).unwrap());
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    assert!(host.execute(&(), &[&list], &[(&gate, 1)], &[]).is_err());
    assert_eq!(&mem[0x100..0x108], &[0; 8]);

    let soft = vec![0xCDu8; 0x4000].into_boxed_slice();
    host.memory().unmapped(alias as usize, mem.len());
    let pool = PoolInfo {
        id: 2,
        base: soft.as_ptr() as usize,
        len: soft.len(),
        memory_entry: None,
    };
    host.memory().mapped(alias as usize, pool.len, &pool, 0);

    host.backend.signal(&gate, 1);
    assert_eq!(host.pay_held_fills(), (1, 0));
    assert_eq!(&soft[0x100..0x108], &[0xCD; 8], "remapped soft-list pages were not overwritten");
    assert_eq!(&mem[0x100..0x108], &[0xAB; 8], "original pool pages received the fill");
}

/// Flag off keeps main's re-resolve: after a remap the fill lands on the new mapping.
#[test]
fn a_held_fill_re_resolves_when_av_fix_is_off() {
    let _off = super::host::force_av_fix(false);
    let backend = Capture::default();
    backend.refuse.replace(Some((false, vec![])));
    let host = NativeHost::new(backend);
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let gate = Rc::new(host.backend.create_fence(0).unwrap());
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    assert!(host.execute(&(), &[&list], &[(&gate, 1)], &[]).is_err());

    let soft = vec![0xCDu8; 0x4000].into_boxed_slice();
    host.memory().unmapped(alias as usize, mem.len());
    let pool = PoolInfo {
        id: 2,
        base: soft.as_ptr() as usize,
        len: soft.len(),
        memory_entry: None,
    };
    host.memory().mapped(alias as usize, pool.len, &pool, 0);

    host.backend.signal(&gate, 1);
    assert_eq!(host.pay_held_fills(), (1, 0));
    assert_eq!(&soft[0x100..0x108], &[0xAB; 8], "flag-off re-resolves onto the remapped pages (main path)");
    assert_eq!(&mem[0x100..0x108], &[0; 8], "original pages stay untouched without the pin");
}

#[test]
fn a_submitted_piece_leaves_its_value_writes_to_the_gpu() {
    let host = NativeHost::new(Capture::default());
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let mut list = NativeList::default();
    list.fill(alias + 0x100, 8, 0xAB);
    host.execute(&(), &[&list], &[], &[]).unwrap();
    assert_eq!(&mem[0x100..0x108], &[0; 8], "the host wrote a fill the GPU was given");
}

#[test]
fn barriers_propagate_to_dispatches_and_render_passes_without_splitting_multi_record_indirect() {
    use super::list::ComputePso;
    let host = NativeHost::new(Capture::default());
    let mem = vec![0u8; 0x4000].into_boxed_slice();
    let alias = aliased_pool(&host, &mem);
    let pso = Rc::new(ComputePso {
        pso: (),
        threads: [64, 1, 1],
        binding: None,
    });
    let mut list = NativeList::default();
    list.set_compute_pipeline(&pso);
    list.dispatch(1, 1, 1).unwrap();
    list.dispatch(2, 1, 1).unwrap();
    list.barrier();
    list.indirect_records(alias + 0x100, 12, 3, None, |l, rec, _| l.dispatch_indirect(rec))
        .unwrap();
    // A barrier before a dropped draw (no render target) must carry forward to the kept render pass.
    list.barrier();
    list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    list.set_render_targets(&[Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 1, 1))], None);
    list.draw_instanced(3, 1, 0, 0).unwrap();

    // A second command list in the same `ExecuteCommandLists` submission gets a barrier at its
    // list boundary even when neither list ends nor starts with an explicit `Cmd::Barrier`.
    let mut list2 = NativeList::default();
    list2.set_compute_pipeline(&pso);
    list2.dispatch(1, 1, 1).unwrap();
    let mut list3 = NativeList::default();
    list3.set_compute_pipeline(&pso);
    list3.dispatch(2, 1, 1).unwrap();

    host.execute(&(), &[&list, &list2, &list3], &[], &[]).unwrap();
    assert_eq!(
        *host.backend.compute_barriers.borrow(),
        vec![
            vec![false, false, true, false, false],
            vec![true, true],
        ],
        "only the first record after a barrier or list boundary has barrier_before=true"
    );
    assert_eq!(
        *host.backend.render_barriers.borrow(),
        vec![true],
        "barrier before a dropped draw carries onto the next kept render pass"
    );
}
