//! Publishes a page table for the pool table snapshot that a submission reads.

use super::*;
use crate::native::command_verify::PrepMode;

impl<B: DescriptorBackend> NativeHost<B> {
    /// The page table for this heap's view indices and the current pool generation.
    pub(in crate::native) fn memory_table(
        &self,
        heap: &NativeHeap<B>,
    ) -> Result<Rc<Pages<B>>, String> {
        self.memory_table_with_incremental(heap, addr::page_map_incremental())
    }

    /// Same as [`Self::memory_table`], also returning the cached Metal GPU address of the table
    /// buffer to avoid per-draw Objective-C `gpuAddress` calls in `memory_args`.
    pub(in crate::native) fn memory_table_with_gpu(
        &self,
        heap: &NativeHeap<B>,
    ) -> Result<(Rc<Pages<B>>, u64), String> {
        let pages = self.memory_table_with_incremental(heap, addr::page_map_incremental())?;
        let cached = heap.table.borrow();
        let gpu = if let Some(table) = &*cached
            && Rc::ptr_eq(&table.pages, &pages)
        {
            match table.gpu.get() {
                Some(gpu) => gpu,
                None => {
                    let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                    table.gpu.set(Some(gpu));
                    gpu
                }
            }
        } else {
            self.backend.gpu_address(&pages.buf, pages.ptr())
        };
        Ok((pages, gpu))
    }

    pub(super) fn memory_table_with_incremental(
        &self,
        heap: &NativeHeap<B>,
        incremental: bool,
    ) -> Result<Rc<Pages<B>>, String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for title memory views",
                heap.count
            ));
        }
        let mut cached = heap.table.borrow_mut();
        if let Some(table) = &*cached
            && table.generation == self.memory.generation()
            && table.image.is_some() == incremental
        {
            return Ok(table.pages.clone());
        }
        if !incremental
            && let Some(table) = &mut *cached
            && table.image.is_none()
        {
            let gen_now = self.memory.generation();
            if let Some(ranges) = self.memory.changed_since(table.generation)
                && ranges.is_empty()
            {
                table.generation = gen_now;
                return Ok(table.pages.clone());
            }
        }
        #[cfg(target_os = "macos")]
        let _timer =
            baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::PageMap);
        #[cfg(target_os = "macos")]
        let _memory_table = Timer::counted(Metric::MemoryTable, Metric::MemoryTables);
        let first = heap.count as u32;
        let table = if incremental {
            let pairs = &mut self.contract.borrow_mut().pairs;
            let delta = cached
                .as_ref()
                .and_then(|t| Some((t.generation, t.image.as_ref()?)))
                .filter(|(_, image)| image.pair_epoch == pairs.epoch)
                .and_then(|(generation, image)| {
                    let (generation, changes) = self.memory.page_changes_since(generation)?;
                    Some((generation, changes, image))
                });
            let (generation, image) = match delta {
                Some((generation, changes, _)) if changes.is_empty() => {
                    let table = cached.as_mut().expect("delta has a cached image");
                    table.generation = generation;
                    return Ok(table.pages.clone());
                }
                Some((generation, changes, previous)) => {
                    let mut image = previous.clone();
                    image.update(&changes, pairs, first);
                    (generation, image)
                }
                None => {
                    let (generation, maps) = self.memory.page_mappings();
                    (generation, addr::PageImage::build(&maps, pairs, first))
                }
            };
            let pages = Rc::new(image.upload(&self.backend, first)?);
            addr::CachedPageTable {
                generation,
                pages,
                gpu: std::cell::Cell::new(None),
                image: Some(image),
            }
        } else {
            drop(cached);
            return self.memory_table_full(heap);
        };
        let pages = table.pages.clone();
        // Existing submissions retain the Pages buffer they bound and its existing pool leases.
        *cached = Some(table);
        Ok(pages)
    }

    /// Full rebuild path used when `PAGE_MAP_INCREMENTAL` is off (keeps MEMORY_TABLE_FAST).
    fn memory_table_full(&self, heap: &NativeHeap<B>) -> Result<Rc<Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if self.memory_table_fast == PrepMode::On {
            static SHADOW: std::sync::Mutex<Option<std::collections::HashMap<u64, (u64, u32, Vec<u32>)>>> =
                std::sync::Mutex::new(None);
            let old_gen = heap.table.borrow().as_ref().map(|t| t.generation);
            let gen_now = self.memory.generation();
            let changed_ranges = old_gen.and_then(|g| self.memory.changed_since(g));
            let mut guard = SHADOW.lock().unwrap_or_else(|e| e.into_inner());
            let map = guard.get_or_insert_with(Default::default);
            let mut need_full = true;
            let mut generation = gen_now;
            if let (Some(og), Some(ranges)) = (old_gen, &changed_ranges)
                && let Some(entry) = map.get_mut(&heap.start)
                && entry.0 == og
                && entry.1 == heap.count as u32
                && !entry.2.is_empty()
            {
                let did_change = addr::patch_ranges_with_lookup(
                    |page| self.memory.mapping_at(page),
                    &mut c.pairs,
                    heap.count as u32,
                    &mut entry.2,
                    ranges,
                );
                let gen_after = self.memory.generation();
                if gen_after == gen_now {
                    entry.0 = generation;
                    if !did_change {
                        if let Some(old) = &mut *heap.table.borrow_mut() {
                            old.generation = generation;
                            crate::native::fast_trace::memory_table_built(true);
                            return Ok(old.pages.clone());
                        }
                    }
                    need_full = false;
                }
            }
            crate::native::fast_trace::memory_table_built(false);
            let entry = map
                .entry(heap.start)
                .or_insert_with(|| (0, heap.count as u32, Vec::new()));
            if need_full {
                let (g_full, maps) = self.mapping_list();
                generation = g_full;
                addr::build_fast_into(&maps, &mut c.pairs, heap.count as u32, &mut entry.2);
                entry.0 = generation;
                entry.1 = heap.count as u32;
                if self.memory_table_words_len.borrow().get(&heap.start).copied() == Some(entry.2.len())
                    && let Some(old) = &mut *heap.table.borrow_mut()
                    && old.image.is_none()
                    && old.pages.words_equal(&entry.2)
                {
                    old.generation = generation;
                    crate::native::fast_trace::memory_table_built(true);
                    return Ok(old.pages.clone());
                }
            }
            let words_slice = &entry.2;
            let need_bytes = words_slice.len() * 4;
            let now = self.submissions.get();
            let max_bytes = need_bytes.max(65536).saturating_mul(2);
            let reused = {
                let mut retired = self.retired_tables.borrow_mut();
                retired
                    .iter()
                    .position(|(at, mark, t)| {
                        Rc::strong_count(t) == 1
                            && Rc::strong_count(&t.buf) == 1
                            && t.byte_len() >= need_bytes
                            && t.byte_len() <= max_bytes
                            && span_may_go(*at, *mark, now, |m| self.backend.work_done(m))
                    })
                    .map(|idx| retired.swap_remove(idx).2)
            };
            let table = match reused {
                Some(t) => {
                    t.write(words_slice);
                    crate::native::fast_trace::memory_table_built(true);
                    t
                }
                None => {
                    let t = Rc::new(Pages::new(&self.backend, need_bytes)?);
                    t.write(words_slice);
                    t
                }
            };
            let words_len = words_slice.len();
            drop(guard);
            let prev = heap.table.borrow_mut().replace(addr::CachedPageTable {
                generation,
                pages: table.clone(),
                gpu: std::cell::Cell::new(None),
                image: None,
            });
            self.memory_table_words_len.borrow_mut().insert(heap.start, words_len);
            if let Some(old) = prev {
                let mut retired = self.retired_tables.borrow_mut();
                retired.push((now, self.backend.work_mark(), old.pages));
                if retired.len() > 6 {
                    retired.remove(0);
                }
            }
            return Ok(table);
        }
        let (generation, maps) = self.mapping_list();
        let words = match self.memory_table_fast {
            PrepMode::Off | PrepMode::On => {
                addr::build(&maps, &mut c.pairs, heap.count as u32)
            }
            PrepMode::Verify => {
                let legacy = addr::build(&maps, &mut c.pairs, heap.count as u32);
                let mut scratch = self.memory_table_scratch.borrow_mut();
                addr::build_fast_into(&maps, &mut c.pairs, heap.count as u32, &mut scratch);
                crate::native::fast_trace::memory_table_verified(&legacy, &scratch);
                legacy
            }
        };
        let pages = Rc::new(Pages::new(&self.backend, words.len() * 4)?);
        pages.write(&words);
        *heap.table.borrow_mut() = Some(addr::CachedPageTable {
            generation,
            pages: pages.clone(),
            gpu: std::cell::Cell::new(None),
            image: None,
        });
        Ok(pages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use crate::native::vertex_tests::Capture;

    const PAGE: usize = addr::PAGE as usize;
    const REGION: usize = 1 << 28;

    fn pool(id: usize) -> PoolInfo {
        PoolInfo {
            id,
            base: id * addr::CHUNK as usize * 2,
            len: addr::CHUNK as usize + 4 * PAGE,
            memory_entry: None,
        }
    }

    struct Compare {
        full: NativeHost<Capture>,
        delta: NativeHost<Capture>,
        full_heap: Rc<NativeHeap<Capture>>,
        delta_heap: Rc<NativeHeap<Capture>>,
    }

    impl Compare {
        fn new() -> Self {
            let full = NativeHost::new(Capture::default());
            let delta = NativeHost::new(Capture::default());
            let full_heap = full.heap(HeapKind::Resource, 0x1000, 13).unwrap();
            let delta_heap = delta.heap(HeapKind::Resource, 0x1000, 13).unwrap();
            Self {
                full,
                delta,
                full_heap,
                delta_heap,
            }
        }

        fn apply(&self, edit: impl Fn(&PoolTable)) {
            for host in [&self.full, &self.delta] {
                edit(&host.memory());
            }
        }

        fn check(&self) -> Rc<Pages<Capture>> {
            let full = self
                .full
                .memory_table_with_incremental(&self.full_heap, false)
                .unwrap();
            let delta = self
                .delta
                .memory_table_with_incremental(&self.delta_heap, true)
                .unwrap();
            assert_eq!(full.words().len(), delta.words().len());
            assert!(full.words() == delta.words(), "GPU page-table words differ");
            assert_eq!(
                self.full.contract.borrow().pairs.keys,
                self.delta.contract.borrow().pairs.keys
            );
            assert_eq!(
                self.full.contract.borrow().pairs.epoch,
                self.delta.contract.borrow().pairs.epoch
            );
            self.full.write_pairs(&self.full_heap).unwrap();
            self.delta.write_pairs(&self.delta_heap).unwrap();
            let writes = |host: &NativeHost<Capture>| {
                host.backend
                    .buffer_writes
                    .borrow()
                    .iter()
                    .copied()
                    .filter(|write| write.3 != 0)
                    .collect::<Vec<_>>()
            };
            assert_eq!(writes(&self.full), writes(&self.delta));
            assert!(
                self.delta.maps.borrow().is_none(),
                "the enabled path avoids the full mapping list"
            );
            delta
        }
    }

    #[test]
    fn incremental_page_map_matches_full_words_and_views() {
        let compare = Compare::new();
        let a = pool(1);
        let b = pool(2);
        let c = pool(3);
        let start = REGION * 4;
        let later = REGION * 8;
        let chunk = addr::CHUNK as usize;
        compare.apply(|memory| {
            memory.mapped(start, 4 * PAGE, &a, chunk - PAGE);
            memory.mapped(later, PAGE, &a, 0);
        });
        let first = compare.check();
        let first_words = first.words().to_vec();
        let image = || {
            let table = compare.delta_heap.table.borrow();
            table.as_ref().unwrap().image.as_ref().unwrap().clone()
        };
        let previous = image();

        compare.apply(|memory| {
            memory.mapped(start + PAGE / 4, PAGE, &b, 0);
            memory.mapped(REGION, PAGE, &c, 0);
        });
        let edited = compare.check();
        assert!(!Rc::ptr_eq(&first, &edited));
        let current = image();
        assert!(current.shares_block_at(&previous, later as u64));
        assert!(!current.shares_block_at(&previous, start as u64));
        assert!(
            first.words() == first_words,
            "a published table changed after a remap"
        );
        assert_eq!(addr::lookup(edited.words(), start as u64), None);
        assert_eq!(addr::lookup(edited.words(), (start + PAGE) as u64), None);
        assert!(addr::lookup(edited.words(), (start + 2 * PAGE) as u64).is_some());

        compare.apply(|memory| {
            memory.unmapped(REGION, PAGE);
            memory.mapped(start, 2 * PAGE, &c, chunk);
            memory.mapped(later, PAGE, &c, PAGE);
        });
        let edited = compare.check();
        assert!(addr::lookup(edited.words(), start as u64).is_some());
        assert_eq!(addr::lookup(edited.words(), REGION as u64), None);

        compare.apply(|memory| memory.pool_created(&pool(4)));
        assert!(Rc::ptr_eq(&edited, &compare.check()));

        compare.apply(|memory| memory.pool_released(&a));
        for host in [&compare.full, &compare.delta] {
            host.forget_released();
        }
        let released = compare.check();
        assert_eq!(
            addr::lookup(released.words(), (start + 2 * PAGE) as u64),
            None
        );
    }

    #[test]
    fn incremental_page_map_recovers_after_history_gap() {
        let compare = Compare::new();
        let a = pool(1);
        let b = pool(2);
        compare.apply(|memory| memory.mapped(REGION, PAGE, &a, 0));
        let stale = compare.check();
        let generation = compare.delta.memory().generation();
        compare.apply(|memory| {
            memory.mapped(REGION, PAGE, &b, PAGE);
            for _ in 0..16_384 {
                memory.unmapped(REGION + PAGE, PAGE);
            }
        });
        assert!(
            compare
                .delta
                .memory()
                .page_changes_since(generation)
                .is_none()
        );
        let current = compare.check();
        assert_ne!(
            addr::lookup(stale.words(), REGION as u64),
            addr::lookup(current.words(), REGION as u64)
        );
    }

    #[test]
    fn incremental_page_map_rebuilds_when_released_pairs_make_room() {
        let compare = Compare::new();
        let last = REGION + (addr::PAIRS - 1) * PAGE;
        compare.apply(|memory| {
            for n in 0..addr::PAIRS {
                memory.mapped(REGION + n * PAGE, PAGE, &pool(n + 1), 0);
            }
        });
        assert_eq!(addr::lookup(compare.check().words(), last as u64), None);
        compare.apply(|memory| memory.pool_released(&pool(1)));
        for host in [&compare.full, &compare.delta] {
            host.forget_released();
        }
        let current = compare.check();
        assert_eq!(
            addr::lookup(current.words(), last as u64),
            Some((addr::pair_index(13, 1), 0))
        );
    }
}
