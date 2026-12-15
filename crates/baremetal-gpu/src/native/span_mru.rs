//! 16-entry generation-stamped MRU cache for single-pool linear `resolve_span` lookups (VB/IB).
//!
//! Vertex and index buffer bindings across thousands of draws per frame overwhelmingly land inside
//! a handful of geometry pool runs. Caching the containing `(va_start, va_end, pool_ptr_base, buf)`
//! keyed by `memory.generation()` avoids per-draw `resolve_prefix` and `pool_buffer` lookups while
//! clearing automatically on any pool remap or release.

use std::rc::Rc;

const SLOTS: usize = 16;

struct Entry<Buf> {
    va_start: u64,
    va_end: u64,
    ptr_base: usize,
    generation: u64,
    buf: Option<Rc<Buf>>,
}

impl<Buf> Default for Entry<Buf> {
    fn default() -> Self {
        Self {
            va_start: 0,
            va_end: 0,
            ptr_base: 0,
            generation: u64::MAX,
            buf: None,
        }
    }
}

pub(super) struct SpanMru<Buf> {
    entries: [Entry<Buf>; SLOTS],
    next: usize,
}

impl<Buf> Default for SpanMru<Buf> {
    fn default() -> Self {
        Self {
            entries: std::array::from_fn(|_| Entry::default()),
            next: 0,
        }
    }
}

impl<Buf> SpanMru<Buf> {
    #[inline]
    pub(super) fn lookup(&self, addr: u64, len: u64, generation: u64) -> Option<(Rc<Buf>, *const u8)> {
        let end = addr.checked_add(len)?;
        for e in &self.entries {
            if e.generation == generation
                && addr >= e.va_start
                && end <= e.va_end
                && let Some(buf) = &e.buf
            {
                let ptr = e.ptr_base.wrapping_add((addr - e.va_start) as usize) as *const u8;
                return Some((buf.clone(), ptr));
            }
        }
        None
    }

    #[inline]
    pub(super) fn insert(
        &mut self,
        va_start: u64,
        va_end: u64,
        ptr_base: usize,
        buf: Rc<Buf>,
        generation: u64,
    ) {
        if va_start >= va_end {
            return;
        }
        for e in &mut self.entries {
            if e.generation == generation && e.va_start == va_start && e.va_end == va_end {
                e.ptr_base = ptr_base;
                e.buf = Some(buf);
                return;
            }
        }
        let slot = self.next;
        self.next = (slot + 1) & (SLOTS - 1);
        self.entries[slot] = Entry {
            va_start,
            va_end,
            ptr_base,
            generation,
            buf: Some(buf),
        };
    }

    pub(super) fn clear(&mut self) {
        for e in &mut self.entries {
            e.buf = None;
            e.generation = u64::MAX;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_mru_hits_within_run_and_invalidates_on_generation_or_clear() {
        let mut mru = SpanMru::<u32>::default();
        let buf = Rc::new(42u32);
        mru.insert(0x10_0000, 0x20_0000, 0x7000_0000, buf.clone(), 7);

        let (hit, ptr) = mru.lookup(0x10_0400, 256, 7).expect("in-range hit");
        assert!(Rc::ptr_eq(&hit, &buf));
        assert_eq!(ptr as usize, 0x7000_0400);

        // Straddling past va_end misses.
        assert!(mru.lookup(0x1f_ff80, 256, 7).is_none());
        // Generation bump invalidates.
        assert!(mru.lookup(0x10_0400, 256, 8).is_none());
        // Clear drops Rc references.
        drop(hit);
        mru.clear();
        assert_eq!(Rc::strong_count(&buf), 1);
        assert!(mru.lookup(0x10_0400, 256, 7).is_none());
    }
}
