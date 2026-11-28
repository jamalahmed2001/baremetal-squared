//! CPU-only host regressions: device-path mirror must not rewrite an unchanged entry.
use super::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use victory_backend::backend::{ComputeBackend, RootLayout, Submission};
use victory_backend::resources::*;

#[derive(Default)]
pub(super) struct Recording {
    writes: Cell<u64>,
    textures: Cell<usize>,
    host_buffers: RefCell<Vec<Box<[u8]>>>,
}

type Heap = RefCell<HashMap<usize, (usize, u32)>>;

impl ComputeBackend for Recording {
    type Queue = ();
    type Fence = Cell<u64>;
    type Buffer = ();
    type Pipeline = ();
    type Heap = Heap;

    fn create_queue(&self) -> Result<(), String> {
        Ok(())
    }
    fn create_fence(&self, v: u64) -> Result<Cell<u64>, String> {
        Ok(Cell::new(v))
    }
    fn wrap_title_memory(&self, _: *mut u8, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn host_buffer(&self, len: usize) -> Result<((), *mut u8), String> {
        let mut bytes = vec![0u8; len].into_boxed_slice();
        let ptr = bytes.as_mut_ptr();
        self.host_buffers.borrow_mut().push(bytes);
        Ok(((), ptr))
    }
    fn gpu_address(&self, _: &(), p: *const u8) -> u64 {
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
    fn signal(&self, f: &Cell<u64>, v: u64) {
        f.set(v);
    }
    fn completed(&self, f: &Cell<u64>) -> u64 {
        f.get()
    }
    fn wait(&self, f: &Cell<u64>, v: u64, _: u64) -> bool {
        f.get() >= v
    }
}

impl ResourceBackend for Recording {
    type Texture = usize;
    type Sampler = ();

    fn create_heap(&self, _: HeapKind, _: usize) -> Result<Heap, String> {
        Ok(Heap::default())
    }
    fn heap_address(&self, h: &Heap, i: usize) -> u64 {
        h as *const Heap as u64 + i as u64 * 32
    }
    fn write_buffer(&self, h: &Heap, i: usize, _: &(), p: *const u8, n: u32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (p as usize, n));
    }
    fn write_texture(&self, h: &Heap, i: usize, t: &usize, _: f32) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (*t, u32::MAX));
    }
    fn write_sampler(&self, _: &Heap, _: usize, _: &(), _: f32) {
        unreachable!()
    }
    fn clear_entry(&self, h: &Heap, i: usize) {
        self.writes.set(self.writes.get() + 1);
        h.borrow_mut().insert(i, (0, 0));
    }
    fn create_texture(&self, _: &TextureDesc) -> Result<usize, String> {
        self.textures.set(self.textures.get() + 1);
        Ok(self.textures.get())
    }
    fn create_texture_view(&self, t: &usize, _: &ViewDesc) -> Result<usize, String> {
        Ok(*t)
    }
    fn create_texture_over_memory(
        &self,
        _: &(),
        _: *const u8,
        _: &TextureDesc,
        _: usize,
    ) -> Result<usize, String> {
        unreachable!()
    }
    fn linear_alignment(&self, _: Format) -> usize {
        unreachable!()
    }
    fn upload_texture(&self, _: &usize, _: usize, _: usize, _: &[u8], _: usize, _: usize) {}
    fn read_texture(&self, _: &usize, _: usize, _: usize, _: &mut [u8], _: usize, _: usize) {
        unreachable!()
    }
    fn create_sampler(&self, _: &SamplerDesc) -> Result<(), String> {
        unreachable!()
    }
}

impl GraphicsBackend for Recording {
    type RenderPipeline = ();
    fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
        unreachable!()
    }
    fn submit_passes(&self, _: &(), _: &PassSubmission<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}

fn texture_srv(key: usize, handle: u64) {
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, handle);
}

#[cfg(target_os = "macos")]
#[test]
fn a_device_mirror_skips_identical_records_but_writes_a_changed_record() {
    let h = NativeHost::new(Recording::default());
    let (a, b) = (Rc::new(11usize), Rc::new(22usize));
    let (key_a, key_b) = (Rc::as_ptr(&a) as usize, Rc::as_ptr(&b) as usize);
    h.register_texture(key_a, &a);
    h.register_texture(key_b, &b);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let before = h.backend.writes.get();
    texture_srv(key_a, handle);
    assert!(h.mirror(handle).unwrap());
    let record = record_at(handle);
    texture_srv(key_a, handle);
    assert_eq!(record_at(handle), record, "writing the same view preserves the record");
    assert!(h.mirror(handle).unwrap());
    assert_eq!(h.backend.writes.get(), before + 1);
    texture_srv(key_b, handle);
    assert_ne!(record_at(handle), record);
    assert!(h.mirror(handle).unwrap());
    assert_eq!(h.backend.writes.get(), before + 2);
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    crate::descriptor::forget(key_a);
    crate::descriptor::forget(key_b);
}
