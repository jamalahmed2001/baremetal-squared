//! Per-record overrides for `ExecuteIndirect` commands so records `1..n` share record 0's `Prep`
//! by index instead of cloning `Prep` per record (#11).

use std::rc::Rc;

use baremetal_backend::resources::GraphicsBackend;

/// The two fields that vary across records `1..n` of a batched `ExecuteIndirect` command: the
/// record's own resolved indirect-argument location and, when the command has a count buffer, its
/// record index into that shared count buffer.
pub(super) struct IndirectRecord<B: GraphicsBackend> {
    pub(super) indirect: (Rc<B::Buffer>, *const u8),
    pub(super) count_index: Option<u32>,
}

/// Maps one kept entry in `NativeHost::execute`'s command list to its shared `Prep` index plus an
/// optional per-record indirect override (`None` for single commands and record 0).
pub(super) struct PrepSlot<B: GraphicsBackend> {
    pub(super) prep: usize,
    record: Option<IndirectRecord<B>>,
}

impl<B: GraphicsBackend> PrepSlot<B> {
    pub(super) fn base(prep: usize) -> Self {
        Self { prep, record: None }
    }

    pub(super) fn record(prep: usize, record: IndirectRecord<B>) -> Self {
        Self {
            prep,
            record: Some(record),
        }
    }

    /// Resolved indirect-argument buffer and address for this slot, preferring the per-record
    /// override over the shared `Prep`'s record 0 location.
    pub(super) fn indirect<'a>(
        &'a self,
        base: Option<&'a (Rc<B::Buffer>, *const u8)>,
    ) -> Option<(&'a B::Buffer, *const u8)> {
        match &self.record {
            Some(rec) => Some((&*rec.indirect.0, rec.indirect.1)),
            None => base.map(|(b, p)| (&**b, *p)),
        }
    }

    /// Resolved count buffer, address and record index for this slot, reusing the shared `Prep`'s
    /// count buffer with this record's index when overridden.
    pub(super) fn count<'a>(
        &self,
        base: Option<&'a (Rc<B::Buffer>, *const u8, u32)>,
    ) -> Option<(&'a B::Buffer, *const u8, u32)> {
        let (b, p, base_index) = base?;
        let index = match &self.record {
            Some(rec) => rec.count_index.unwrap_or(*base_index),
            None => *base_index,
        };
        Some((&**b, *p, index))
    }

    /// Extra buffer owned by this slot (not already present on the shared `Prep`), for residency.
    pub(super) fn extra_buffer(&self) -> Option<&B::Buffer> {
        self.record.as_ref().map(|rec| &*rec.indirect.0)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use baremetal_backend::backend::{BarrierBefore, ComputeBackend, RootLayout, Submission};
    use baremetal_backend::resources::*;

    use super::{IndirectRecord, PrepSlot};
    use crate::native::host::{DescriptorBackend, NativeHost};
    use crate::native::list::{ComputePso, NativeList};
    use crate::native::memory::{PoolInfo, PoolObserver};

    #[derive(Debug, PartialEq, Eq)]
    struct RecordedDraw {
        root: Vec<u8>,
        vertex: Vec<(usize, usize, usize)>,
        index: Option<(usize, usize)>,
        indirect: Option<(usize, usize)>,
        count: Option<(usize, usize, u32)>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RecordedDispatch {
        root: Vec<u8>,
        indirect: Option<(usize, usize)>,
        count: Option<(usize, usize, u32)>,
        barrier_before: BarrierBefore,
    }

    #[derive(Default)]
    struct IndirectCapture {
        draws: RefCell<Vec<RecordedDraw>>,
        dispatches: RefCell<Vec<RecordedDispatch>>,
        resident: RefCell<Vec<usize>>,
        host_buffers: RefCell<Vec<Box<[u8]>>>,
    }

    impl DescriptorBackend for IndirectCapture {
        type Descriptor = ();
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            crate::native::host::DirectHeapWriter::new(self, heap)
        }

        fn capture_descriptor(&self, _: &Self::Heap, _: usize) -> Self::Descriptor {}

        fn write_descriptor(&self, _: &Self::Heap, _: usize, _: &Self::Descriptor) {}
    }

    impl ComputeBackend for IndirectCapture {
        type Queue = ();
        type Fence = std::cell::Cell<u64>;
        type Buffer = usize;
        type Pipeline = ();
        type Heap = ();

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

        fn make_resident(&self, _: &(), buffers: &[&usize]) -> Result<(), String> {
            self.resident
                .borrow_mut()
                .extend(buffers.iter().map(|b| **b));
            Ok(())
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

    impl ResourceBackend for IndirectCapture {
        type Texture = TextureDesc;
        type Sampler = ();

        fn create_heap(&self, _: HeapKind, _: usize) -> Result<(), String> {
            Ok(())
        }

        fn heap_address(&self, _: &(), index: usize) -> u64 {
            (index * 32) as u64
        }

        fn write_buffer(&self, _: &(), _: usize, _: &usize, _: *const u8, _: u32) {}

        fn write_texture(&self, _: &(), _: usize, _: &TextureDesc, _: f32) {}

        fn write_sampler(&self, _: &(), _: usize, _: &(), _: f32) {
            unreachable!()
        }

        fn clear_entry(&self, _: &(), _: usize) {
            unreachable!()
        }

        fn create_texture(&self, desc: &TextureDesc) -> Result<TextureDesc, String> {
            Ok(*desc)
        }

        fn create_texture_view(
            &self,
            tex: &TextureDesc,
            view: &ViewDesc,
        ) -> Result<TextureDesc, String> {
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

        fn upload_texture(
            &self,
            _: &TextureDesc,
            _: usize,
            _: usize,
            _: &[u8],
            _: usize,
            _: usize,
        ) {
            unreachable!()
        }

        fn read_texture(
            &self,
            _: &TextureDesc,
            _: usize,
            _: usize,
            _: &mut [u8],
            _: usize,
            _: usize,
        ) {
            unreachable!()
        }

        fn create_sampler(&self, _: &SamplerDesc) -> Result<(), String> {
            unreachable!()
        }
    }

    impl GraphicsBackend for IndirectCapture {
        type RenderPipeline = ();

        fn submit_passes(
            &self,
            _: &(),
            work: &PassSubmission<'_, Self>,
        ) -> Result<(), SubmitFailure> {
            for pass in work.passes {
                match pass {
                    Pass::Compute(dispatches) => {
                        for d in *dispatches {
                            self.dispatches.borrow_mut().push(RecordedDispatch {
                                root: d.root.0.clone(),
                                indirect: d.indirect.map(|(b, p)| (*b, p as usize)),
                                count: d.count.map(|(b, p, i)| (*b, p as usize, i)),
                                barrier_before: d.barrier_before,
                            });
                        }
                    }
                    Pass::Render(render) => {
                        for draw in &render.draws {
                            self.draws.borrow_mut().push(RecordedDraw {
                                root: draw.root.0.clone(),
                                vertex: draw
                                    .vertex_buffers
                                    .iter()
                                    .map(|&(slot, b, p)| (slot, *b, p as usize))
                                    .collect(),
                                index: draw.index_buffer.map(|(b, p)| (*b, p as usize)),
                                indirect: draw.indirect.map(|(b, p)| (*b, p as usize)),
                                count: draw.count.map(|(b, p, i)| (*b, p as usize, i)),
                            });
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

    #[test]
    fn prep_slot_resolves_base_and_overridden_records() {
        let base_buf = Rc::new(0x1000usize);
        let rec_buf = Rc::new(0x2000usize);
        let count_buf = Rc::new(0x3000usize);
        let base_indirect = Some((base_buf.clone(), 0x1040 as *const u8));
        let base_count = Some((count_buf.clone(), 0x3080 as *const u8, 5u32));

        let base_slot = PrepSlot::<IndirectCapture>::base(0);
        assert_eq!(base_slot.prep, 0);
        assert_eq!(
            base_slot.indirect(base_indirect.as_ref()),
            Some((&0x1000, 0x1040 as *const u8))
        );
        assert_eq!(
            base_slot.count(base_count.as_ref()),
            Some((&0x3000, 0x3080 as *const u8, 5))
        );
        assert_eq!(base_slot.extra_buffer(), None);

        let rec_slot = PrepSlot::<IndirectCapture>::record(
            0,
            IndirectRecord {
                indirect: (rec_buf.clone(), 0x2060 as *const u8),
                count_index: Some(8),
            },
        );
        assert_eq!(
            rec_slot.indirect(base_indirect.as_ref()),
            Some((&0x2000, 0x2060 as *const u8))
        );
        assert_eq!(
            rec_slot.count(base_count.as_ref()),
            Some((&0x3000, 0x3080 as *const u8, 8))
        );
        assert_eq!(rec_slot.count(None), None);
        assert_eq!(rec_slot.extra_buffer(), Some(&0x2000));
    }

    #[test]
    fn batched_indirect_draws_share_prep_across_pools_and_unmapped_gaps() {
        let host = NativeHost::new(IndirectCapture::default());
        let pool1 = PoolInfo {
            id: 1,
            base: 0x40000,
            len: 0x4000,
            memory_entry: None,
        };
        let pool2 = PoolInfo {
            id: 2,
            base: 0x90000,
            len: 0x1000,
            memory_entry: None,
        };
        // Record 0 at 0x80000 (pool 1), record 1 at 0x81000 (pool 2),
        // record 2 at 0x82000 (unmapped gap), record 3 at 0x83000 (pool 1).
        host.memory().mapped(0x80000, 0x1000, &pool1, 0);
        host.memory().mapped(0x81000, 0x1000, &pool2, 0);
        host.memory().mapped(0x83000, 0x1000, &pool1, 0x2000);

        let mut list = NativeList::default();
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_render_targets(&[Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 1, 1))], None);
        list.set_graphics_root_constants(0, &[0xDEAD_BEEF, 0x1234_5678]);
        list.set_vertex_buffer(1, 0x80100);
        list.set_index_buffer(0x80200, true);
        list.indirect_records(0x80000, 0x1000, 4, Some(0x80300), |l, rec, count| {
            let (count_addr, idx) = count.expect("counted");
            l.draw_indirect_counted(rec, true, count_addr, idx)
        })
        .unwrap();

        host.execute(&(), &[&list], &[], &[]).unwrap();

        assert_eq!(
            host.unmapped(),
            1,
            "the unmapped record at index 2 is dropped alone"
        );
        let want_root = [0xDEAD_BEEFu32, 0x1234_5678]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>();
        let want_vertex = vec![(1, 0x40000, 0x40100)];
        let want_index = Some((0x40000, 0x40200));
        assert_eq!(
            *host.backend.draws.borrow(),
            vec![
                RecordedDraw {
                    root: want_root.clone(),
                    vertex: want_vertex.clone(),
                    index: want_index,
                    indirect: Some((0x40000, 0x40000)),
                    count: Some((0x40000, 0x40300, 0)),
                },
                RecordedDraw {
                    root: want_root.clone(),
                    vertex: want_vertex.clone(),
                    index: want_index,
                    indirect: Some((0x90000, 0x90000)),
                    count: Some((0x40000, 0x40300, 1)),
                },
                RecordedDraw {
                    root: want_root,
                    vertex: want_vertex,
                    index: want_index,
                    indirect: Some((0x40000, 0x42000)),
                    count: Some((0x40000, 0x40300, 3)),
                },
            ]
        );
        // Pool 2 (used only by record 1) must be made resident; shared pool 1 buffers from the
        // single Prep are not duplicated per record (4 from base Prep + 1 from record 3 = 5).
        let resident = host.backend.resident.borrow();
        assert!(
            resident.contains(&0x90000),
            "record 1's pool buffer must be made resident"
        );
        assert_eq!(
            resident.iter().filter(|&&b| b == 0x40000).count(),
            5,
            "vertex, index, record 0, count from shared Prep + record 3 indirect"
        );
    }

    #[test]
    fn batched_indirect_dispatches_preserve_barriers_and_counts() {
        let host = NativeHost::new(IndirectCapture::default());
        let pool = PoolInfo {
            id: 1,
            base: 0x50000,
            len: 0x4000,
            memory_entry: None,
        };
        host.memory().mapped(0xA0000, pool.len, &pool, 0);

        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: None,
        });
        let mut list = NativeList::default();
        list.set_compute_pipeline(&pso);
        list.set_root_constants_at(true, 0, 0, &[42, 99]);
        list.barrier();
        list.indirect_records(0xA0100, 16, 3, Some(0xA0200), |l, rec, count| {
            let (count_addr, idx) = count.expect("counted");
            l.dispatch_indirect_counted(rec, count_addr, idx)
        })
        .unwrap();
        list.indirect_records(0xA0300, 12, 2, None, |l, rec, _| l.dispatch_indirect(rec))
            .unwrap();

        host.execute(&(), &[&list], &[], &[]).unwrap();

        let want_root = [42u32, 99]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>();
        assert_eq!(
            *host.backend.dispatches.borrow(),
            vec![
                RecordedDispatch {
                    root: want_root.clone(),
                    indirect: Some((0x50000, 0x50100)),
                    count: Some((0x50000, 0x50200, 0)),
                    barrier_before: BarrierBefore::Title,
                },
                RecordedDispatch {
                    root: want_root.clone(),
                    indirect: Some((0x50000, 0x50110)),
                    count: Some((0x50000, 0x50200, 1)),
                    barrier_before: BarrierBefore::None,
                },
                RecordedDispatch {
                    root: want_root.clone(),
                    indirect: Some((0x50000, 0x50120)),
                    count: Some((0x50000, 0x50200, 2)),
                    barrier_before: BarrierBefore::None,
                },
                RecordedDispatch {
                    root: want_root.clone(),
                    indirect: Some((0x50000, 0x50300)),
                    count: None,
                    barrier_before: BarrierBefore::None,
                },
                RecordedDispatch {
                    root: want_root,
                    indirect: Some((0x50000, 0x5030C)),
                    count: None,
                    barrier_before: BarrierBefore::None,
                },
            ]
        );
    }
}
