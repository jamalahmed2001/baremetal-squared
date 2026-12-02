//! A table of optional entries that gets its memory a page at a time, for
//! what a host heap keeps per slot (`HostHeap::kept`): a view heap has over
//! two million slots, and a title views host resources through a fraction of
//! them. A dense table writes every slot when the heap is made; this one
//! touches the memory of the slots that hold something.

/// Slots to a page: 4 KiB of the 16-byte entries a host heap keeps. A title
/// writes its slots in runs (tables) that can sit anywhere in the heap, and
/// a run takes the pages it touches whole, so a smaller page leaves more of
/// the heap unmade (runs of 64 slots at random places, 130,000 slots in a
/// 2.36 million slot heap: 7.7 MB at 256 slots, 13.9 at 512, 22.7 at
/// 1,024; slots in one stretch take the same at any size). A smaller page
/// also makes the table of pages, 16 bytes a page and made with the heap,
/// larger: 147 KB at 256 slots, 590 KB at 64.
pub(crate) const PAGE: usize = 256;

/// `len` slots, each empty or holding a `T`. A slot's page is made when
/// the slot first holds something, and stays made: what a slot holds is
/// released as in a dense table, by replacing it or with the table, and in
/// the same order (by slot).
pub(crate) struct Paged<T> {
    pages: Vec<Option<Box<[Option<T>]>>>,
    len: usize,
}

impl<T> Paged<T> {
    /// `len` empty slots, with no page made.
    pub(crate) fn new(len: usize) -> Self {
        Self {
            pages: std::iter::repeat_with(|| None)
                .take(len.div_ceil(PAGE))
                .collect(),
            len,
        }
    }

    /// What slot `index` holds; none for an empty slot, a page not made, or
    /// a slot past the end.
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        self.pages
            .get(index / PAGE)?
            .as_ref()?
            .get(index % PAGE)?
            .as_ref()
    }

    /// The made page slot `index` is in (none: not made, or past the end) and the index of its
    /// first slot: a run of neighbouring slots is read without finding the page again.
    pub(crate) fn page_of(&self, index: usize) -> Option<(usize, &[Option<T>])> {
        let page = self.pages.get(index / PAGE)?.as_deref()?;
        Some((index - index % PAGE, page))
    }

    /// The slots that hold something, in order, with their indices: the
    /// pages made are walked, the others skipped.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &T)> {
        self.pages.iter().enumerate().flat_map(|(p, page)| {
            page.iter()
                .flat_map(|slots| slots.iter().enumerate())
                .filter_map(move |(i, slot)| slot.as_ref().map(|t| (p * PAGE + i, t)))
        })
    }

    /// Slot `index`, to write; none past the end. Its page is made only if
    /// `make` (the write is of something): with no page the slot is empty,
    /// and writing nothing there is no change, so none is returned.
    /// Prefer [`Self::take`] to clear: empty pages are then dropped.
    pub(crate) fn slot(&mut self, index: usize, make: bool) -> Option<&mut Option<T>> {
        if index >= self.len {
            return None;
        }
        let page = &mut self.pages[index / PAGE];
        if page.is_none() && !make {
            return None;
        }
        let first = index - index % PAGE;
        let page = page.get_or_insert_with(|| {
            std::iter::repeat_with(|| None)
                .take(PAGE.min(self.len - first))
                .collect()
        });
        Some(&mut page[index % PAGE])
    }

    /// Removes slot `index` and drops its page when no held entry remains
    /// (ring heaps otherwise keep every page they ever touch).
    pub(crate) fn take(&mut self, index: usize) -> Option<T> {
        if index >= self.len {
            return None;
        }
        let page_i = index / PAGE;
        let page = self.pages.get_mut(page_i)?.as_mut()?;
        let old = page[index % PAGE].take();
        if old.is_some() && page.iter().all(Option::is_none) {
            self.pages[page_i] = None;
        }
        old
    }

    pub(crate) fn pages_made(&self) -> usize {
        self.pages.iter().flatten().count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn made<T>(table: &Paged<T>) -> usize {
        table.pages.iter().flatten().count()
    }

    #[test]
    fn a_table_makes_pages_only_for_what_it_holds() {
        let mut table = Paged::<u32>::new(10 * PAGE);
        assert_eq!(made(&table), 0);
        assert_eq!(table.get(5), None);
        // Writing nothing where nothing is held makes no page.
        assert!(table.slot(5, false).is_none());
        assert_eq!(made(&table), 0);
        *table.slot(5, true).unwrap() = Some(7);
        *table.slot(7 * PAGE + 3, true).unwrap() = Some(9);
        assert_eq!(made(&table), 2);
        assert_eq!(
            (table.get(5), table.get(7 * PAGE + 3)),
            (Some(&7), Some(&9))
        );
        // Slots of a made page are empty until written, as are the rest.
        assert_eq!(
            (table.get(6), table.get(PAGE), table.get(8 * PAGE)),
            (None, None, None)
        );
        // Clearing the last entry of a page drops that page (#639): a ring heap
        // otherwise keeps every page it ever touched for the process life.
        assert_eq!(table.take(5), Some(7));
        assert_eq!(table.get(5), None);
        assert_eq!(made(&table), 1, "empty page reclaimed");
        // Replacing returns the old entry.
        let slot = table.slot(7 * PAGE + 3, true).unwrap();
        assert_eq!(slot.replace(10), Some(9));
        assert_eq!(table.get(7 * PAGE + 3), Some(&10));
    }

    #[test]
    fn clearing_the_last_entry_of_a_page_drops_that_page() {
        let mut table = Paged::<u32>::new(4 * PAGE);
        for i in 0..PAGE {
            *table.slot(i, true).unwrap() = Some(i as u32);
        }
        *table.slot(2 * PAGE, true).unwrap() = Some(1);
        assert_eq!(made(&table), 2);
        // Leave one entry on the first page: the page stays.
        for i in 0..PAGE - 1 {
            assert_eq!(table.take(i), Some(i as u32));
        }
        assert_eq!(made(&table), 2);
        assert_eq!(table.take(PAGE - 1), Some((PAGE - 1) as u32));
        assert_eq!(made(&table), 1, "first page gone once empty");
        assert_eq!(table.take(2 * PAGE), Some(1));
        assert_eq!(made(&table), 0);
        // A ring that rewrites far ahead of what it keeps live only holds the
        // live window's pages, not every index it ever wrote.
        let slots = 1 << 18; // 262,144, as large as a title ring heap's window
        let mut ring = Paged::<[u8; 64]>::new(slots);
        let window = 94_000usize;
        for i in 0..slots {
            *ring.slot(i, true).unwrap() = Some([0; 64]);
            if i >= window {
                assert!(ring.take(i - window).is_some());
            }
        }
        let live = ring.pages_made();
        let if_kept = slots.div_ceil(PAGE);
        assert_eq!(
            live,
            window.div_ceil(PAGE),
            "live pages track the ring window, not every slot ever written"
        );
        assert!(
            live < if_kept,
            "reclaim must leave fewer pages than touching every slot without it ({live} vs {if_kept})"
        );
    }

    #[test]
    fn slots_past_the_end_hold_nothing_and_make_no_page() {
        // The last page is short: its slots past the end do not exist.
        let end = 2 * PAGE + 10;
        let mut table = Paged::<u32>::new(end);
        assert!(table.slot(end, true).is_none());
        assert!(table.slot(end + 1, true).is_none());
        assert!(table.slot(3 * PAGE, true).is_none());
        assert!(table.slot(usize::MAX, true).is_none());
        assert_eq!(made(&table), 0);
        assert_eq!(table.pages[2], None);
        *table.slot(end - 1, true).unwrap() = Some(1);
        assert_eq!(table.pages[2].as_ref().map(|p| p.len()), Some(10));
        assert_eq!(
            (table.get(end - 1), table.get(end), table.get(usize::MAX)),
            (Some(&1), None, None)
        );
        // No slots, no pages.
        let mut none = Paged::<u32>::new(0);
        assert!(none.slot(0, true).is_none());
        assert_eq!(none.get(0), None);
    }

    /// Releases what a dense table's `Vec` does, in the same order.
    #[test]
    fn a_table_drops_its_entries_in_slot_order() {
        struct Entry(usize, Arc<Mutex<Vec<usize>>>);
        impl Drop for Entry {
            fn drop(&mut self) {
                self.1.lock().unwrap().push(self.0);
            }
        }
        let dropped = Arc::new(Mutex::new(Vec::new()));
        let mut table = Paged::new(5 * PAGE);
        let slots = [4 * PAGE + 1, 3, 2 * PAGE, PAGE + 5, 2];
        for &i in &slots {
            *table.slot(i, true).unwrap() = Some(Entry(i, dropped.clone()));
        }
        // Replaced by an entry that drops when the table does.
        let old = table
            .slot(3, true)
            .unwrap()
            .replace(Entry(3, dropped.clone()));
        assert!(dropped.lock().unwrap().is_empty());
        drop(old);
        assert_eq!(*dropped.lock().unwrap(), [3]);
        drop(table);
        assert_eq!(
            *dropped.lock().unwrap(),
            [3, 2, 3, PAGE + 5, 2 * PAGE, 4 * PAGE + 1]
        );
    }
}
