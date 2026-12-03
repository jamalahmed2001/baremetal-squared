//! Prep reuse for unchanged draw/dispatch state (`BAREMETAL_CMD_CACHE`).

use super::*;
use baremetal_backend::backend::{HeapRange, RootArgs};
use baremetal_backend::resources::DrawCall;
use std::cell::{Cell, RefCell};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(super) fn from_switch() -> Self {
        match baremetal_core::switches::CMD_CACHE.var().as_deref() {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }

    pub(super) fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(super) struct Entry<B: GraphicsBackend> {
    pub root: RootArgs,
    pub ps_root: Option<RootArgs>,
    pub bufs: Vec<Rc<B::Buffer>>,
    pub vertex: Vec<(usize, Rc<B::Buffer>, *const u8)>,
    pub index: Option<(Rc<B::Buffer>, *const u8)>,
    pub blit: Vec<(Rc<B::Buffer>, *const u8)>,
    pub indirect: Option<(Rc<B::Buffer>, *const u8)>,
    pub count: Option<(Rc<B::Buffer>, *const u8, u32)>,
    pub heap: Option<Rc<NativeHeap<B>>>,
    pub heap_all_stages: u8,
    pub heap_all_writes: bool,
    pub ranges: Vec<HeapRange>,
}

impl<B: GraphicsBackend> Clone for Entry<B> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            ps_root: self.ps_root.clone(),
            bufs: self.bufs.clone(),
            vertex: self.vertex.clone(),
            index: self.index.clone(),
            blit: self.blit.clone(),
            indirect: self.indirect.clone(),
            count: self.count.clone(),
            heap: self.heap.clone(),
            heap_all_stages: self.heap_all_stages,
            heap_all_writes: self.heap_all_writes,
            ranges: self.ranges.clone(),
        }
    }
}

pub(super) struct Cache<B: GraphicsBackend> {
    last: RefCell<Option<(u64, Entry<B>)>>,
    hits: Cell<u64>,
    misses: Cell<u64>,
    checks: Cell<u64>,
    mismatches: Cell<u64>,
}

impl<B: GraphicsBackend> Default for Cache<B> {
    fn default() -> Self {
        Self {
            last: RefCell::new(None),
            hits: Cell::new(0),
            misses: Cell::new(0),
            checks: Cell::new(0),
            mismatches: Cell::new(0),
        }
    }
}

impl<B: GraphicsBackend> Cache<B> {
    pub(super) fn take(&self, key: u64) -> Option<Entry<B>> {
        let hit = {
            let g = self.last.borrow();
            match g.as_ref() {
                Some((k, e)) if *k == key => Some(e.clone()),
                _ => None,
            }
        };
        if hit.is_some() {
            self.hits.set(self.hits.get() + 1);
        } else {
            self.misses.set(self.misses.get() + 1);
        }
        hit
    }

    pub(super) fn store(&self, key: u64, entry: Entry<B>) {
        *self.last.borrow_mut() = Some((key, entry));
    }

    pub(super) fn note_check(&self, ok: bool) {
        self.checks.set(self.checks.get() + 1);
        if !ok {
            self.mismatches.set(self.mismatches.get() + 1);
        }
    }

    pub(super) fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.hits.get(),
            self.misses.get(),
            self.checks.get(),
            self.mismatches.get(),
        )
    }

    pub(super) fn clear(&self) {
        *self.last.borrow_mut() = None;
    }
}

type Heaps<B> = (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);

pub(super) fn fingerprint_cmd<B: GraphicsBackend>(
    cmd: &Cmd<B>,
    memory_gen: u64,
    pairs_epoch: u64,
) -> Option<u64> {
    let mut h = DefaultHasher::new();
    memory_gen.hash(&mut h);
    pairs_epoch.hash(&mut h);
    match cmd {
        Cmd::Dispatch {
            pso,
            root,
            heaps,
            groups,
            threads,
            indirect,
            count,
            records,
            ..
        } => {
            1u8.hash(&mut h);
            (Rc::as_ptr(pso) as usize).hash(&mut h);
            hash_root(root, &mut h);
            hash_heaps(heaps, &mut h);
            groups.hash(&mut h);
            threads.hash(&mut h);
            indirect.hash(&mut h);
            count.hash(&mut h);
            records.hash(&mut h);
        }
        Cmd::Draw {
            pso,
            binding,
            root,
            heaps,
            vertex,
            index,
            call,
            indirect,
            count,
            records,
            state,
            ..
        } => {
            2u8.hash(&mut h);
            (Rc::as_ptr(pso) as usize).hash(&mut h);
            binding
                .as_ref()
                .map(|b| Rc::as_ptr(b) as usize)
                .unwrap_or(0)
                .hash(&mut h);
            hash_root(root, &mut h);
            hash_heaps(heaps, &mut h);
            for &(slot, addr, size) in vertex {
                slot.hash(&mut h);
                addr.hash(&mut h);
                size.hash(&mut h);
            }
            index.hash(&mut h);
            hash_call(call, &mut h);
            indirect.hash(&mut h);
            count.hash(&mut h);
            records.hash(&mut h);
            state.quad_sample_mask.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

fn hash_call(call: &DrawCall, h: &mut DefaultHasher) {
    match call {
        DrawCall::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            1u8.hash(h);
            vertex_count.hash(h);
            instance_count.hash(h);
            first_vertex.hash(h);
            first_instance.hash(h);
        }
        DrawCall::Indexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
            wide,
        } => {
            2u8.hash(h);
            index_count.hash(h);
            instance_count.hash(h);
            first_index.hash(h);
            base_vertex.hash(h);
            first_instance.hash(h);
            wide.hash(h);
        }
        DrawCall::Mesh { groups } => {
            3u8.hash(h);
            groups.hash(h);
        }
        DrawCall::Rects => 4u8.hash(h),
        DrawCall::InstancedRect => 5u8.hash(h),
    }
}

fn hash_root<B: GraphicsBackend>(root: &[Option<Root<B>>], h: &mut DefaultHasher) {
    root.len().hash(h);
    for (i, r) in root.iter().enumerate() {
        i.hash(h);
        match r {
            None => 0u8.hash(h),
            Some(Root::Constants(c)) => {
                1u8.hash(h);
                c.hash(h);
            }
            Some(Root::View(a)) => {
                2u8.hash(h);
                a.hash(h);
            }
            Some(Root::Table(heap, at)) => {
                3u8.hash(h);
                heap.start.hash(h);
                (Rc::as_ptr(heap) as usize).hash(h);
                at.hash(h);
            }
        }
    }
}

fn hash_heaps<B: GraphicsBackend>(heaps: &Heaps<B>, h: &mut DefaultHasher) {
    match &heaps.0 {
        Some(heap) => {
            1u8.hash(h);
            heap.start.hash(h);
            (Rc::as_ptr(heap) as usize).hash(h);
        }
        None => 0u8.hash(h),
    }
    match &heaps.1 {
        Some(heap) => {
            1u8.hash(h);
            heap.start.hash(h);
            (Rc::as_ptr(heap) as usize).hash(h);
        }
        None => 0u8.hash(h),
    }
}

pub(super) fn roots_equal(a: &RootArgs, b: &RootArgs) -> bool {
    a.0 == b.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_off_on_check() {
        assert!(!Mode::Off.enabled());
        assert!(Mode::On.enabled());
        assert!(Mode::Check.enabled());
    }

    #[test]
    fn cache_hit_requires_same_key() {
        let c: Cache<baremetal_metal::metal::Metal> = Cache::default();
        assert!(c.take(1).is_none());
        let (h, m, _, _) = c.stats();
        assert_eq!((h, m), (0, 1));
    }
}
