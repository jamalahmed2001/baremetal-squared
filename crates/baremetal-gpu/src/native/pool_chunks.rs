//! Lazy sub-pool chunk wrapping (`BAREMETAL_POOL_CHUNKS`).

use std::cell::{Cell, Ref, RefCell};
use std::rc::Rc;

use baremetal_core::fast_hash::{HashMap as CacheMap, HashSet};

use super::addr::{self, Mapping, Pages, Pairs};
use super::host::{DescriptorBackend, NativeHost, PoolWay, TableSlot, span_may_go};
use super::list::NativeHeap;

pub(super) struct PoolChunks<Buf> {
    chunk_bytes: u64,
    buffers: RefCell<CacheMap<(usize, usize, usize), Rc<Buf>>>,
    touched: RefCell<HashSet<(usize, u64)>>,
    touched_pools: RefCell<HashSet<usize>>,
    generation: Cell<u64>,
}

/// `(start, end, cache_end)` inside `pool_len` for `off..off + len`.
pub(super) fn chunk_span(chunk_bytes: usize, pool_len: usize, off: usize, len: usize) -> Option<(usize, usize, usize)> {
    if chunk_bytes == 0 || pool_len == 0 || off >= pool_len { return None; }
    let page = addr::PAGE as usize;
    let chunk_start = (off / chunk_bytes) * chunk_bytes;
    let need_end = off.saturating_add(len.max(1)).min(pool_len);
    let single_end = (chunk_start + chunk_bytes + page).min(pool_len);
    let (start, end, cache_end) = if need_end <= single_end {
        (chunk_start, single_end, (chunk_start + chunk_bytes).min(pool_len))
    } else {
        let e = need_end.next_multiple_of(page).min(pool_len);
        (off & !(page - 1), e, e)
    };
    (end > start).then_some((start, end, cache_end))
}

impl<Buf> PoolChunks<Buf> {
    pub(super) fn from_env() -> Self {
        let chunk_bytes = match baremetal_core::switches::POOL_CHUNKS.var().ok().as_deref() {
            Some("1") => 4 << 20,
            Some("2") => 16 << 20,
            Some("3") => 8 << 20,
            _ => 0,
        };
        Self { chunk_bytes, buffers: RefCell::default(), touched: RefCell::default(), touched_pools: RefCell::default(), generation: Cell::new(0) }
    }

    #[cfg(test)]
    pub(super) fn set_chunk_bytes_for_test(&mut self, chunk_bytes: u64) {
        self.chunk_bytes = chunk_bytes;
    }

    #[inline] pub(super) fn enabled(&self) -> bool { self.chunk_bytes != 0 }
    #[inline] pub(super) fn chunk_bytes(&self) -> u64 { self.chunk_bytes }

    #[inline]
    pub(super) fn table_generation(&self, mem_gen: u64) -> u64 {
        if self.chunk_bytes == 0 { mem_gen } else { mem_gen.wrapping_add(self.generation.get().wrapping_mul(0x9E37_79B9_7F4A_7C15)) }
    }

    pub(super) fn note_touched(&self, pool_id: usize, pool_len: usize, off: usize, len: usize) {
        if self.chunk_bytes == 0 || pool_len == 0 { return; }
        let cb = self.chunk_bytes as usize;
        let off = off.min(pool_len - 1);
        let end = off.saturating_add(len.max(1)).min(pool_len);
        let (c0, c1) = (off / cb, end.saturating_sub(1) / cb);
        let mut touched = self.touched.borrow_mut();
        let mut added = false;
        for c in c0..=c1 { added |= touched.insert((pool_id, c as u64)); }
        if added {
            self.touched_pools.borrow_mut().insert(pool_id);
            self.generation.set(self.generation.get().wrapping_add(1));
        }
    }

    #[inline]
    pub(super) fn note_mapping_addr(&self, m: &Mapping, addr: u64) {
        self.note_touched(m.pool, m.pool_len as usize, (m.offset + (addr - m.at)) as usize, 1);
    }

    pub(super) fn borrow_buffers(&self) -> Option<Ref<'_, CacheMap<(usize, usize, usize), Rc<Buf>>>> {
        self.enabled().then(|| self.buffers.borrow())
    }

    pub(super) fn lookup_cached(&self, chunks: &CacheMap<(usize, usize, usize), Rc<Buf>>, pool: usize, base: usize, pool_len: usize, ptr_u: usize, len: u32) -> Option<Rc<Buf>> {
        let cb = self.chunk_bytes as usize;
        let off = ptr_u.checked_sub(base).filter(|&o| cb != 0 && o < pool_len)?;
        let start = (off / cb) * cb;
        if off.saturating_add(len.max(1) as usize).min(pool_len) > (start + cb).min(pool_len) { return None; }
        chunks.get(&(pool, start, (start + cb + addr::PAGE as usize).min(pool_len) - start)).cloned()
    }

    pub(super) fn release_pool(&self, id: usize, kept: &mut Vec<Rc<Buf>>) {
        if !self.enabled() { return; }
        let mut pool_chunks = self.buffers.borrow_mut();
        let keys: Vec<_> = pool_chunks.keys().filter(|&&(pid, _, _)| pid == id).copied().collect();
        for key in keys { kept.extend(pool_chunks.remove(&key)); }
        self.touched_pools.borrow_mut().remove(&id);
        let mut touched = self.touched.borrow_mut();
        let prev = touched.len();
        touched.retain(|&(pid, _)| pid != id);
        if touched.len() != prev { self.generation.set(self.generation.get().wrapping_add(1)); }
    }

    pub(super) fn summary(&self) -> String {
        if !self.enabled() { return String::new(); }
        let chunks = self.buffers.borrow();
        let bytes: u64 = chunks.keys().map(|&(_, _, len)| len as u64).sum();
        format!(" (+ {} chunks / {} touched, {} MiB)", chunks.len(), self.touched.borrow().len(), bytes >> 20)
    }

    pub(super) fn record_pool_hit(hits: &mut [Option<PoolWay<Buf>>], ways: usize, hit: PoolWay<Buf>) {
        let m = hit.0;
        if let Some(slot) = hits[..ways].iter().position(|h| h.as_ref().is_some_and(|(hm, ..)| hm.pool == m.pool && hm.at == m.at && hm.len == m.len)) {
            hits[slot] = Some(hit);
            if slot != 0 { hits.swap(0, slot); }
        } else {
            hits[..ways].rotate_right(1);
            hits[0] = Some(hit);
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Marks chunks touched by guest descriptor VA ranges so `GD=1` finds valid pairs in `memory_table`.
    pub(super) fn note_guest_ranges(&self, ranges: impl Iterator<Item = (u64, u64)>) {
        let mut last: Option<Mapping> = None;
        for (va, len) in ranges {
            if va == 0 { continue; }
            let len = len.max(1);
            let end = va.saturating_add(len);
            if let Some(m) = &last && m.at <= va && end <= m.at.saturating_add(m.len) {
                self.pool_chunks.note_touched(m.pool, m.pool_len as usize, (m.offset + (va - m.at)) as usize, len as usize);
                continue;
            }
            if let Some(m) = self.memory.mapping_at(va) && m.at <= va && end <= m.at.saturating_add(m.len) {
                self.pool_chunks.note_touched(m.pool, m.pool_len as usize, (m.offset + (va - m.at)) as usize, len as usize);
                last = Some(m);
                continue;
            }
            for (pool_id, off, seg_len) in self.memory.pool_ranges(va, len) {
                self.pool_chunks.note_touched(pool_id, off.saturating_add(seg_len) as usize, off as usize, seg_len as usize);
            }
        }
    }

    pub(super) fn pool_buffer_span_raw(&self, id: usize, base: usize, pool_len: usize, off: usize, len: usize) -> Result<(Rc<B::Buffer>, usize, usize), String> {
        let Some((start, end, cache_end)) = chunk_span(self.pool_chunks.chunk_bytes() as usize, pool_len, off, len) else {
            return Ok((self.pool_buffer(id, base, pool_len)?, base, base + pool_len));
        };
        let mut chunks = self.pool_chunks.buffers.borrow_mut();
        let buf = match chunks.entry((id, start, end - start)) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(Rc::new(self.backend.wrap_title_memory((base + start) as *mut u8, end - start)?)).clone(),
        };
        Ok((buf, base + start, base + cache_end))
    }

    pub(super) fn pool_buffer_span(&self, id: usize, base: usize, pool_len: usize, off: usize, len: usize) -> Result<(Rc<B::Buffer>, usize, usize), String> {
        if !self.pool_chunks.enabled() || pool_len == 0 || off >= pool_len {
            return Ok((self.pool_buffer(id, base, pool_len)?, base, base + pool_len));
        }
        self.pool_chunks.note_touched(id, pool_len, off, len);
        self.pool_buffer_span_raw(id, base, pool_len, off, len)
    }

    pub(super) fn pool_buf_at(&self, id: usize, base: usize, pool_len: usize, ptr: *const u8, len: u64) -> Result<Rc<B::Buffer>, String> {
        Ok(self.pool_buffer_span(id, base, pool_len, (ptr as usize).saturating_sub(base), len as usize)?.0)
    }

    pub(super) fn pair_buffer(&self, key: &addr::PairKey) -> Result<(Rc<B::Buffer>, *const u8, u32), String> {
        if self.pool_chunks.enabled() {
            let (from, size) = Pairs::span_with_chunk(key, self.pool_chunks.chunk_bytes());
            let (buffer, _, _) = self.pool_buffer_span_raw(key.pool, key.base, key.len as usize, from as usize, size as usize)?;
            Ok((buffer, (key.base + from as usize) as *const u8, size))
        } else {
            let (from, size) = Pairs::span(key);
            Ok((self.pool_buffer(key.pool, key.base, key.len as usize)?, (key.base + from as usize) as *const u8, size))
        }
    }

    pub(super) fn mapped_root_view_for(&self, heap: &NativeHeap<B>, mapping: Option<&Mapping>, a: u64) -> (u32, u32) {
        if self.pool_chunks.enabled() {
            if let Some(m) = mapping { self.pool_chunks.note_mapping_addr(m, a); }
            addr::mapped_root_view_chunked(mapping, &mut self.contract.borrow_mut().pairs, heap.count as u32, a, self.pool_chunks.chunk_bytes())
        } else {
            addr::mapped_root_view(mapping, &mut self.contract.borrow_mut().pairs, heap.count as u32, a)
        }
    }

    pub(super) fn memory_table_chunked(&self, heap: &NativeHeap<B>, pairs: &mut Pairs, table_gen: u64) -> Result<Rc<Pages<B>>, String> {
        let (_, maps) = self.mapping_list();
        let mut scratch = self.memory_table_scratch.borrow_mut();
        addr::build_fast_chunked_into(&maps, pairs, heap.count as u32, &mut scratch, self.pool_chunks.chunk_bytes(), &self.pool_chunks.touched.borrow(), &self.pool_chunks.touched_pools.borrow());
        let (need_bytes, now) = (scratch.len() * 4, self.submissions.get());
        let max_bytes = need_bytes.max(65536).saturating_mul(2);
        let mut pt = heap.page_table.borrow_mut();
        let current = pt.current;
        let idle = |s: &TableSlot<B>| Rc::strong_count(&s.pages) == 1 && Rc::strong_count(&s.pages.buf) == 1 && span_may_go(s.submitted_at, s.work_mark, now, |m| self.backend.work_done(m));
        let idle_slot = pt.ring.iter().enumerate().position(|(i, s)| current != Some(i) && s.pages.byte_len() >= need_bytes && s.pages.byte_len() <= max_bytes && idle(s));
        let work_mark = self.backend.work_mark();
        if let Some(prev) = current { (pt.ring[prev].submitted_at, pt.ring[prev].work_mark) = (now, work_mark); }
        let chosen = if let Some(idx) = idle_slot {
            pt.ring[idx].pages.write(&scratch);
            (pt.ring[idx].pending_runs, pt.ring[idx].submitted_at, pt.ring[idx].work_mark) = (None, now, work_mark);
            idx
        } else {
            let pages = Rc::new(Pages::new(&self.backend, need_bytes.next_multiple_of(65536))?);
            pages.write(&scratch);
            let slot = TableSlot { pages, submitted_at: now, work_mark, pending_runs: None };
            if let Some(idx) = (pt.ring.len() >= 3).then(|| pt.ring.iter().enumerate().position(|(i, s)| current != Some(i) && idle(s))).flatten() {
                pt.ring[idx] = slot;
                idx
            } else {
                if pt.ring.len() >= 6 && let Some(evict) = (0..pt.ring.len()).find(|&i| current != Some(i)) { pt.ring.remove(evict); }
                pt.ring.push(slot);
                pt.ring.len() - 1
            }
        };
        pt.current = Some(chosen);
        let table = pt.ring[chosen].pages.clone();
        *heap.table.borrow_mut() = Some((table_gen, table.clone()));
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CB: usize = 4 << 20;
    const PAGE: usize = addr::PAGE as usize;

    #[test]
    fn single_chunk_clamps_cache_end_before_guard_page() {
        assert_eq!(chunk_span(CB, 64 << 20, 0x1234, 256), Some((0, CB + PAGE, CB)));
    }

    #[test]
    fn view_crossing_into_guard_page_stays_single_chunk() {
        assert_eq!(chunk_span(CB, 64 << 20, CB - 128, 512), Some((0, CB + PAGE, CB)));
    }

    #[test]
    fn multi_chunk_span_is_tight_page_aligned() {
        let (off, len) = (CB + 0x1_2340, CB + 0x2_0000);
        assert_eq!(chunk_span(CB, 64 << 20, off, len), Some((off & !(PAGE - 1), (off + len).next_multiple_of(PAGE), (off + len).next_multiple_of(PAGE))));
    }

    #[test]
    fn chunk_span_clamps_at_pool_len() {
        let pool_len = CB + 0x2000;
        assert_eq!(chunk_span(CB, pool_len, 0, 64), Some((0, pool_len, CB)));
        assert_eq!(chunk_span(CB, pool_len, pool_len, 64), None);
    }

    #[test]
    fn note_touched_bumps_generation_and_release_evicts() {
        let pc = PoolChunks { chunk_bytes: CB as u64, ..PoolChunks::<()>::from_env() };
        assert_eq!(pc.table_generation(10), 10);
        pc.note_touched(7, 64 << 20, CB + 0x100, 64);
        let g1 = pc.table_generation(10);
        assert_ne!(g1, 10);
        pc.note_touched(7, 64 << 20, CB + 0x200, 64);
        assert_eq!(pc.table_generation(10), g1);
        pc.release_pool(7, &mut Vec::new());
        assert_ne!(pc.table_generation(10), g1);
    }

    #[test]
    fn guest_vsharp_range_marks_chunk_for_table() {
        let va = 0x1000_0000 + CB as u64 + 0x100;
        let v = baremetal_backend::guest_descriptor::buffer_words(va, 16, 4, baremetal_backend::guest_descriptor::buffer_dword3(true));
        let (addr, len, _) = baremetal_backend::guest_descriptor::vsharp_range(v);
        let pc = PoolChunks { chunk_bytes: CB as u64, ..PoolChunks::<()>::from_env() };
        let pool_len = 2 * CB;
        pc.note_touched(1, pool_len, (addr - 0x1000_0000) as usize, len as usize);
        let maps = [Mapping { at: 0x1000_0000, len: pool_len as u64, pool: 1, base: 0x8000_0000, offset: 0, pool_len: pool_len as u64 }];
        let mut pairs = Pairs::default();
        let mut words = Vec::new();
        addr::build_fast_chunked_into(&maps, &mut pairs, 10, &mut words, CB as u64, &pc.touched.borrow(), &pc.touched_pools.borrow());
        assert_eq!(addr::lookup(&words, va), Some((addr::pair_index(10, 1), 0x100)));
    }
}
