//! Ordered table mirrors with heap state borrowed across consecutive quick entries
//! (`VICTORY_QUICK_RUN=1|check`). Ported from BareMetalVI `perf/arm64-cpu-main` (`quick_run.rs`, #537).
use super::*;

type Classified = (usize, [u8; 12], Quick);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrepMode {
    Off,
    On,
    Verify,
}

impl PrepMode {
    fn read_env() -> Self {
        match std::env::var("VICTORY_QUICK_RUN").as_deref() {
            Ok("1") => Self::On,
            Ok("check") | Ok("verify") => Self::Verify,
            _ => Self::Off,
        }
    }
}

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new() -> Self {
        Self {
            mode: PrepMode::read_env(),
            differences: Cell::new(0),
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(mode: PrepMode) -> Self {
        Self {
            mode,
            differences: Cell::new(0),
        }
    }

    pub(super) fn mode(&self, descriptor_trace: bool) -> PrepMode {
        // Descriptor traces inspect the old slot through the ordered mirror callback.
        if self.mode != PrepMode::Off && descriptor_trace {
            PrepMode::Off
        } else {
            self.mode
        }
    }

    #[cfg(test)]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

struct BufferHit<Buf> {
    buf: Rc<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    pool_way: Option<usize>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Mirror classified quick entries. Returns the first index to finish with the exact path
    /// when the resource epoch changes mid-run; `None` means the whole list finished.
    pub(super) fn run_quick(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        deps: (u64, u64),
        mode: PrepMode,
        mut ordered: impl FnMut(Classified),
    ) -> Option<usize> {
        while let Some(&(_, _, kind)) = entries.first() {
            if mode == PrepMode::On && !matches!(kind, Quick::General) {
                let n = self.quick_run_prefix(heap, entries, deps);
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
            }
            let Some(&entry) = entries.first() else { break };
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, deps))
                .flatten();
            ordered(entry);
            if let Some((generation, expected)) = expected
                && generation == self.memory.generation()
            {
                self.compare_quick(heap, entry.0, expected);
            }
            if self.resources_epoch.get() != deps.1 {
                return Some(entry.0 + 1);
            }
            entries = &entries[1..];
        }
        None
    }

    fn quick_run_prefix(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        (memory, epoch): (u64, u64),
    ) -> usize {
        self.forget_released();
        let mut published = Vec::new();
        let processed = {
            let (mut mirrored, mut pending) =
                (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            let mut title = heap.title_views.borrow_mut();
            let mut typed = heap.typed_pending.borrow_mut();
            let mut images = heap.images.borrow_mut();
            let (mut spanned, mut unmapped) =
                (heap.spanned.borrow_mut(), heap.unmapped.borrow_mut());
            let (mut uavs, mut srvs, mut depth) = (
                heap.twin_uavs.borrow_mut(),
                heap.twin_srvs.borrow_mut(),
                heap.depth_srvs.borrow_mut(),
            );
            let has_views = !(spanned.is_empty()
                && unmapped.is_empty()
                && uavs.is_empty()
                && srvs.is_empty()
                && depth.is_empty());
            let mut forget_views = |index| {
                if has_views {
                    spanned.remove(&index);
                    unmapped.remove(&index);
                    uavs.remove(&index);
                    srvs.remove(&index);
                    depth.remove(&index);
                }
            };
            let tables = |index, words: Option<([u32; 4], u32)>, record: [u8; 12]| {
                if addresses.is_none() && strides.is_none() {
                    return;
                }
                let (address, stride) = words.unwrap_or_else(|| {
                    let view = crate::descriptor::view_record(record);
                    (self.address_words(view.as_ref()), self.stride_word(view.as_ref()))
                });
                if let Some(pages) = &*addresses {
                    pages.write_at(4 * index, &address);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
            };
            let mut pool = self.last_pool.borrow_mut();
            let mut processed = 0;
            for &(index, record, kind) in entries {
                match kind {
                    Quick::Buffer {
                        addr,
                        size,
                        key,
                        constant,
                        words,
                    } => {
                        let Some(buffer) = self.quick_pool_hit(addr, size, &pool) else {
                            break;
                        };
                        if let Some(way) = buffer.pool_way
                            && way != 0
                        {
                            pool.hits.swap(0, way);
                        }
                        let clean = mirrored.get(&index).is_none();
                        if clean {
                            forget_views(index);
                        }
                        tables(index, words, record);
                        let had = title.get(&index).is_some();
                        if let Some(sig) = buffer.sig {
                            title.insert(index, (addr, u64::from(size), Some(sig)));
                            if !had {
                                self.title_view_n.set(self.title_view_n.get() + 1);
                            }
                        } else if had {
                            title.remove(&index);
                            self.title_view_n
                                .set(self.title_view_n.get().saturating_sub(1));
                        }
                        self.backend
                            .write_buffer(&heap.heap, index, &buffer.buf, buffer.ptr, size);
                        if clean {
                            if typed.contains(index) {
                                typed.set(index, false, false);
                            }
                            images.of.remove(&index);
                        }
                        pending.remove(&index);
                        mirrored.insert(
                            index,
                            MirrorStamp {
                                record,
                                memory,
                                fixed_null: false,
                                resources: key.map(|key| (key, self.resource_version(key))),
                                epoch: Cell::new(epoch),
                            },
                        );
                        published.push((index, record));
                        self.count_quick(record, None, constant);
                        #[cfg(target_os = "macos")]
                        if self.trace_mirrors {
                            frame_time::count(Metric::Mirrors, 1);
                            frame_time::count(Metric::PoolLast, 1);
                        }
                    }
                    Quick::Nothing { kind: reason, words }
                        if !(self.cache_mirrors
                            && self.mirror_cache.borrow().contains_key(&record)) =>
                    {
                        let previous = mirrored.remove(&index);
                        if has_views && previous.is_some() {
                            forget_views(index);
                        }
                        tables(index, words, record);
                        pending.insert(index, (record, memory, epoch));
                        self.count_quick(record, Some(reason), false);
                        #[cfg(target_os = "macos")]
                        if self.trace_mirrors {
                            frame_time::count(Metric::Mirrors, 1);
                        }
                    }
                    _ => break,
                }
                processed += 1;
                if self.resources_epoch.get() != epoch {
                    break;
                }
            }
            processed
        };
        for &(index, record) in &published {
            self.publish_inplace_buffer(heap, index, record);
        }
        processed
    }

    /// Resolve a plain buffer from the remembered pool hits only (no search).
    fn quick_pool_hit(
        &self,
        addr: u64,
        size: u32,
        pool: &PoolHits<B::Buffer>,
    ) -> Option<BufferHit<B::Buffer>> {
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        if pool.generation != generation {
            return None;
        }
        let end = addr.checked_add(u64::from(size.max(1)))?;
        let ways = if self.dense_entries { POOL_WAYS } else { 1 };
        for (way, hit) in pool.hits.iter().enumerate().take(ways) {
            let Some((mapping, buf, sig)) = hit else {
                continue;
            };
            if !(mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len)) {
                continue;
            }
            let sig = if !self.follow_pool_views || size == 0 {
                None
            } else {
                let (base, end) = Self::alias_range(addr, u64::from(size))?;
                if base < mapping.at || end > mapping.at.saturating_add(mapping.len) {
                    return None;
                }
                *sig
            };
            let ptr = (mapping.base as u64 + mapping.offset + addr - mapping.at) as *const u8;
            return Some(BufferHit {
                buf: buf.clone(),
                ptr,
                sig,
                pool_way: Some(way),
            });
        }
        None
    }

    fn predict_quick(
        &self,
        _heap: &NativeHeap<B>,
        (index, record, kind): Classified,
        (memory, epoch): (u64, u64),
    ) -> Option<(u64, MirrorStamp)> {
        let _ = index;
        let generation = self.memory.generation();
        match kind {
            Quick::Buffer {
                addr, size, key, ..
            } => {
                let pool = self.last_pool.borrow();
                let _ = self.quick_pool_hit(addr, size, &pool)?;
                Some((
                    generation,
                    MirrorStamp {
                        record,
                        memory,
                        fixed_null: false,
                        resources: key.map(|key| (key, self.resource_version(key))),
                        epoch: Cell::new(epoch),
                    },
                ))
            }
            _ => None,
        }
    }

    fn compare_quick(&self, heap: &NativeHeap<B>, index: usize, expected: MirrorStamp) {
        let actual = heap.mirrored.borrow().get(&index).cloned();
        let ok = actual.as_ref().is_some_and(|a| {
            a.record == expected.record
                && a.memory == expected.memory
                && a.fixed_null == expected.fixed_null
                && a.resources == expected.resources
        });
        if !ok {
            let differences = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(differences);
            if differences <= 64 {
                tracing::warn!(
                    differences,
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "VICTORY_QUICK_RUN=check: descriptor mirror differs"
                );
            }
        }
    }
}
