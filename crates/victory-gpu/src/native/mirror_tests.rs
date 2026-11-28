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

#[cfg(target_os = "macos")]
#[test]
fn unrelated_resources_do_not_rewrite_a_mirrored_table_entry() {
    use super::super::list::Root;
    let h = NativeHost::new(Recording::default());
    let (texture, other) = (Rc::new(11usize), Rc::new(22usize));
    let (key, unrelated) = (Rc::as_ptr(&texture) as usize, Rc::as_ptr(&other) as usize);
    h.register_texture(key, &texture);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    texture_srv(key, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let before = h.backend.writes.get();
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), before + 1);

    h.register_texture(unrelated, &other);
    h.remirror_tables(&roots, None);
    assert_eq!(
        h.backend.writes.get(),
        before + 1,
        "an unrelated registration only revalidates"
    );
    assert_eq!(
        heap.mirrored.borrow()[&0].epoch,
        h.resources_epoch.get(),
        "the next scan is cheap again"
    );
    h.release_resource(unrelated);
    h.remirror_tables(&roots, None);
    h.register_buffer(unrelated, 0x1000, 256);
    h.remirror_tables(&roots, None);
    h.forget_resource(unrelated);
    h.remirror_tables(&roots, None);
    assert_eq!(
        h.backend.writes.get(),
        before + 1,
        "unrelated buffers and removals are also irrelevant"
    );
    assert_eq!(heap.heap.borrow()[&0], (11, u32::MAX));
    crate::descriptor::forget(key);
}

#[cfg(target_os = "macos")]
#[test]
fn a_texture_key_replacement_and_release_follow_the_new_texture() {
    use super::super::list::Root;
    let h = NativeHost::new(Recording::default());
    let texture = Rc::new(11usize);
    let key = Rc::as_ptr(&texture) as usize;
    h.register_texture(key, &texture);
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    texture_srv(key, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let before = h.backend.writes.get();
    h.remirror_tables(&roots, None);
    let record = record_at(handle);
    let first_version = h.resource_version(key);

    h.register_texture(key, &Rc::new(22usize));
    h.remirror_tables(&roots, None);
    assert_eq!(
        h.backend.writes.get(),
        before + 2,
        "replacement without release invalidates too"
    );
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    h.release_resource(key);
    assert_eq!(
        heap.heap.borrow()[&0],
        (0, 0),
        "released textures clear their entries immediately"
    );
    assert_eq!(h.resource_version(key), 0);
    h.remirror_tables(&roots, None);
    assert_eq!(
        h.backend.writes.get(),
        before + 3,
        "an absent resource must not restore its old texture"
    );
    h.register_texture(key, &Rc::new(33usize));
    assert!(h.resource_version(key) > first_version);
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), before + 4);
    assert_eq!(heap.heap.borrow()[&0], (33, u32::MAX));
    assert_eq!(
        record_at(handle),
        record,
        "resource identity, not descriptor bytes, changed"
    );
    crate::descriptor::forget(key);
}

#[cfg(target_os = "macos")]
#[test]
fn placed_texture_stamps_follow_the_placement_key_and_keep_the_pool_generation() {
    use super::super::list::Root;
    let h = NativeHost::new(Recording::default());
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut res = [0u32; 14];
    res[0] = 3;
    let mut view = [0u32; 16];
    (view[0], view[1], view[5], view[10]) = (28, 4, 1, 0x7000_0000);
    let key = super::super::textures::placed_key(u64::from(view[10]), &res);
    h.register_texture(key, &Rc::new(11usize));
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res, &view, handle);
    let roots = [Some(Root::Table(heap.clone(), 0))];
    let before = h.backend.writes.get();
    h.remirror_tables(&roots, None);
    h.register_texture(1, &Rc::new(99usize));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), before + 1);
    h.register_texture(key, &Rc::new(22usize));
    h.remirror_tables(&roots, None);
    assert_eq!(h.backend.writes.get(), before + 2);
    assert_eq!(heap.heap.borrow()[&0], (22, u32::MAX));
    crate::descriptor::forget(key);
}
