//! `BAREMETAL_VIEWS_RECLAIM` (#53): frees unnamed memory/constant views after two sweeps in a row.
//! Details: `docs/switches/BAREMETAL_VIEWS_RECLAIM.md`.

use super::{VIEW_TAG, View, Views};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const SWEEP_EVERY: u64 = 1 << 16;
const MIN_GAP: Duration = Duration::from_secs(2);
const CHUNK: usize = 1 << 20;
const STEP: usize = 32;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::VIEWS_RECLAIM.on();
        if on {
            tracing::info!("views reclaim on (BAREMETAL_VIEWS_RECLAIM, #53)");
        }
        on
    })
}

pub(super) fn reclaimable(view: &View) -> bool {
    matches!(view, View::Constant(..) | View::Placed(..))
}

/// Touched entries since the last sweep, and candidates from the last sweep.
pub(super) struct Marks(Vec<u64>, Vec<u64>);

impl Marks {
    pub(super) const fn new() -> Self {
        Self(Vec::new(), Vec::new())
    }
    pub(super) fn touch(&mut self, i: u32) {
        set(&mut self.0, i as usize);
    }
}

/// Live view heaps `(start, bytes, placed)` and change counter.
type HeapEntry = (u64, u64, bool);
type HeapList = (Vec<HeapEntry>, u64);
static HEAPS: Mutex<HeapList> = Mutex::new((Vec::new(), 0));
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
static MADE: AtomicU64 = AtomicU64::new(0);
/// Trace stats: 0 sweeps, 1 freed, 2 given up, 3 last us, 4 longest us, 5 written outside view heaps.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn heaps() -> std::sync::MutexGuard<'static, HeapList> {
    HEAPS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn heap_made(start: u64, bytes: u64, placed: bool) {
    if on() {
        let mut h = heaps();
        h.0.push((start, bytes, placed));
        h.1 += 1;
    }
}

fn remove_heap(list: &mut Vec<HeapEntry>, start: u64, bytes: u64) {
    if let Some(at) = list.iter().position(|&(s, b, _)| (s, b) == (start, bytes)) {
        list.swap_remove(at);
    }
}

pub(super) fn heap_released(start: u64, bytes: u64) {
    if on() {
        let mut h = heaps();
        remove_heap(&mut h.0, start, bytes);
        h.1 += 1;
    }
}

pub(super) fn note_handle(handle: u64) {
    let h = heaps();
    if !h.0.iter().any(|&(s, b, _)| handle.wrapping_sub(s) < b) {
        STATS[5].fetch_add(1, Relaxed);
    }
}

pub(super) fn made() -> bool {
    let n = MADE.fetch_add(1, Relaxed) + 1;
    n >= SWEEP_EVERY && n.is_multiple_of(1024)
}

pub(super) fn sweep() {
    let Ok(mut last) = LAST.try_lock() else {
        return;
    };
    if last.is_some_and(|t| t.elapsed() < MIN_GAP) {
        return;
    }
    MADE.store(0, Relaxed);
    let started = Instant::now();
    *last = Some(started);
    let (list, changes) = {
        let h = heaps();
        (h.0.clone(), h.1)
    };
    let Some(named) = read_records(&list) else {
        STATS[2].fetch_add(1, Relaxed);
        return;
    };
    let mut views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    if heaps().1 != changes {
        STATS[2].fetch_add(1, Relaxed);
        return;
    }
    let freed = sweep_table(&mut views, &named);
    drop(views);
    let us = started.elapsed().as_micros() as u64;
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(freed, Relaxed);
    STATS[3].store(us, Relaxed);
    STATS[4].fetch_max(us, Relaxed);
}

fn read_records(heaps: &[HeapEntry]) -> Option<Vec<(u32, u32)>> {
    let mut named = Vec::new();
    let mut buffer = vec![0u8; CHUNK];
    for &(start, bytes, placed) in heaps {
        let mut at = 0u64;
        while at < bytes {
            let n = (bytes - at).min(CHUNK as u64) as usize;
            if !read_chunk(start + at, placed, &mut buffer[..n]) {
                return None;
            }
            records_in(&buffer[..n], &mut named);
            at += n as u64;
        }
    }
    Some(named)
}

fn read_chunk(addr: u64, placed: bool, buf: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    match copy(addr, buf) {
        Some(true) => true,
        // Placed heaps may be partially committed or unmapped; scan readable spans, zero holes.
        Some(false) if placed => usize::try_from(addr).is_ok_and(|b| {
            use baremetal_platform::mem::{Protect, next_region};
            let reg =
                |at| next_region(at).map(|r| (r.base, r.len, r.protect.0 & Protect::READ.0 != 0));
            read_partial(b, buf, |a, dst| copy(a, dst) == Some(true), reg)
        }),
        _ => false,
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (addr, placed, buf);
        false
    }
}

#[cfg(any(target_os = "macos", test))]
fn read_partial(
    base: usize,
    buf: &mut [u8],
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
    mut region_at: impl FnMut(usize) -> Option<(usize, usize, bool)>,
) -> bool {
    let Some(end) = base.checked_add(buf.len()) else {
        return false;
    };
    buf.fill(0);
    let mut cur = base;
    while cur < end {
        let Some((rb, rl, readable)) = region_at(cur) else {
            break;
        };
        let (s, e) = (cur.max(rb), end.min(rb.saturating_add(rl)));
        if s >= e {
            break;
        }
        if readable && !read(s as u64, &mut buf[s - base..e - base]) {
            return false;
        }
        cur = e;
    }
    true
}

fn records_in(slots: &[u8], out: &mut Vec<(u32, u32)>) {
    for slot in slots.as_chunks::<STEP>().0 {
        let word = |n: usize| u32::from_le_bytes(slot[n * 4..][..4].try_into().expect("word"));
        if word(0) == VIEW_TAG {
            out.push((word(1), word(2)));
        }
    }
}

/// `Some(true)` on full copy, `Some(false)` on unmapped/protected range, `None` on other errors.
#[cfg(target_os = "macos")]
fn copy(addr: u64, out: &mut [u8]) -> Option<bool> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn vm_read_overwrite(t: u32, a: usize, n: usize, d: usize, got: *mut usize) -> i32;
    }
    let (a, p, n, mut got) = (addr as usize, out.as_mut_ptr() as usize, out.len(), 0usize);
    // SAFETY: kernel validates source range and writes at most `out.len()` bytes into `out`.
    let kr = unsafe { vm_read_overwrite(mach_task_self_, a, n, p, &mut got) };
    match kr {
        0 if got == n => Some(true),
        1 | 2 => Some(false), // KERN_INVALID_ADDRESS | KERN_PROTECTION_FAILURE
        _ => None,
    }
}

fn sweep_table(views: &mut Views, named: &[(u32, u32)]) -> u64 {
    let mut marked = std::mem::take(&mut views.reclaim.0);
    for &(i, g) in named {
        if views.list.get(i as usize).is_some_and(|x| x.1 == g) {
            set(&mut marked, i as usize);
        }
    }
    let mut free = Vec::new();
    views.free.iter().for_each(|&i| set(&mut free, i as usize));
    let previous = std::mem::take(&mut views.reclaim.1);
    let (mut next, mut freed) = (Vec::new(), 0);
    for i in 0..views.list.len() {
        if get(&marked, i) || get(&free, i) || !reclaimable(&views.list[i].0) {
            continue;
        }
        if !get(&previous, i) {
            set(&mut next, i);
            continue;
        }
        let (view, generation) = views.list[i].clone();
        if views.index.get(&view) != Some(&(i as u32)) {
            continue;
        }
        views.index.remove(&view);
        views.list[i].1 = generation.wrapping_add(1).max(1);
        views.free.push(i as u32);
        freed += 1;
    }
    views.reclaim.1 = next;
    freed
}

fn set(bits: &mut Vec<u64>, i: usize) {
    if bits.len() <= i / 64 {
        bits.resize(i / 64 + 1, 0);
    }
    bits[i / 64] |= 1 << (i % 64);
}

fn get(bits: &[u64], i: usize) -> bool {
    bits.get(i / 64).is_some_and(|w| (w & (1 << (i % 64))) != 0)
}

#[cfg(target_os = "macos")]
pub(crate) fn table() -> (usize, usize, u64) {
    let views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = size_of::<(View, u32)>();
    let bytes = views.list.capacity() * entry + views.index.len() * entry * 3 / 2;
    (views.list.len(), views.free.len(), bytes as u64)
}

#[cfg(target_os = "macos")]
pub(crate) fn stats() -> (bool, [u64; 6]) {
    (on(), STATS.each_ref().map(|s| s.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(views: &[View]) -> Views {
        let mut t = Views {
            list: Vec::new(),
            index: Default::default(),
            by_resource: Default::default(),
            free: Vec::new(),
            reclaim: Marks::new(),
            placed_shapes: Vec::new(),
            placed_index: Default::default(),
        };
        for (i, v) in views.iter().enumerate() {
            t.list.push((v.clone(), 1));
            t.index.insert(v.clone(), i as u32);
        }
        t
    }

    fn placed(address: u32) -> View {
        let mut d = [0u32; 16];
        d[10] = address;
        View::Placed(false, [2; 14], d)
    }

    #[test]
    fn an_entry_is_freed_only_after_two_sweeps_find_it_unnamed() {
        let mut t = table(&[placed(1), placed(2), View::Constant(0x1000, 256)]);
        assert_eq!(
            sweep_table(&mut t, &[(0, 1)]),
            0,
            "the first sweep only marks candidates"
        );
        assert_eq!(sweep_table(&mut t, &[(0, 1)]), 2);
        assert_eq!(t.free, vec![1, 2]);
        assert_eq!(t.list[1].1, 2, "a freed entry takes a new generation");
        assert!(!t.index.contains_key(&placed(2)));
        assert_eq!(t.index.get(&placed(1)), Some(&0));
        assert_eq!(t.list[0].1, 1);
    }

    #[test]
    fn a_record_with_an_old_generation_does_not_keep_an_entry() {
        let mut t = table(&[placed(1)]);
        t.list[0].1 = 5;
        sweep_table(&mut t, &[(0, 4)]);
        assert_eq!(
            sweep_table(&mut t, &[(0, 4), (7, 1)]),
            1,
            "stale and out-of-range records name nothing"
        );
    }

    #[test]
    fn an_entry_named_or_written_between_sweeps_is_kept() {
        let mut t = table(&[placed(1), placed(2)]);
        sweep_table(&mut t, &[]);
        t.reclaim.touch(1);
        assert_eq!(sweep_table(&mut t, &[(0, 1)]), 0);
        assert!(t.free.is_empty());
        assert_eq!(sweep_table(&mut t, &[]), 0);
        assert_eq!(sweep_table(&mut t, &[]), 2);
    }

    #[test]
    fn views_of_resources_samplers_and_free_entries_are_left_alone() {
        let mut t = table(&[View::Shader(0x10, None), View::Sampler([0; 13]), placed(3)]);
        t.free.push(2);
        t.index.remove(&placed(3));
        sweep_table(&mut t, &[]);
        assert_eq!(sweep_table(&mut t, &[]), 0);
        assert_eq!(t.free, vec![2]);
        assert_eq!(t.list[0].1, 1);
        assert_eq!(t.list[1].1, 1);
    }

    #[test]
    fn records_are_read_at_each_view_descriptor() {
        let mut slots = vec![0u8; STEP * 3];
        for (slot, (i, g)) in [(0usize, (4u32, 9u32)), (2, (5, 1))] {
            let at = &mut slots[slot * STEP..];
            at[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            at[4..8].copy_from_slice(&i.to_le_bytes());
            at[8..12].copy_from_slice(&g.to_le_bytes());
        }
        slots[STEP + 16..STEP + 20].copy_from_slice(&VIEW_TAG.to_le_bytes());
        let mut out = Vec::new();
        records_in(&slots, &mut out);
        assert_eq!(out, vec![(4, 9), (5, 1)]);
    }

    #[test]
    fn partial_placed_chunk_reads_readable_spans_and_zeroes_holes() {
        let mut backing = [0u8; STEP * 4];
        for (slot, (i, g)) in [(0usize, (1u32, 2u32)), (3, (7, 8))] {
            let at = &mut backing[slot * STEP..];
            at[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            at[4..8].copy_from_slice(&i.to_le_bytes());
            at[8..12].copy_from_slice(&g.to_le_bytes());
        }
        let base = 0x10000usize;
        let regions = [
            (base, STEP, true),
            (base + STEP, STEP, false),
            (base + STEP * 3, STEP, true),
        ];
        let mut buf = vec![0xFFu8; STEP * 4];
        let ok = read_partial(
            base,
            &mut buf,
            |addr, out| {
                let off = addr as usize - base;
                out.copy_from_slice(&backing[off..off + out.len()]);
                true
            },
            |cur| regions.iter().copied().find(|&(b, l, _)| b + l > cur),
        );
        assert!(ok);
        let mut out = Vec::new();
        records_in(&buf, &mut out);
        assert_eq!(out, vec![(1, 2), (7, 8)]);
        assert!(buf[STEP..STEP * 3].iter().all(|&b| b == 0));

        let mut empty = vec![0xAAu8; STEP * 2];
        assert!(read_partial(base, &mut empty, |_, _| false, |_| None));
        assert!(empty.iter().all(|&b| b == 0));

        let mut fail = vec![0u8; STEP * 2];
        assert!(!read_partial(
            base,
            &mut fail,
            |_, _| false,
            |_| Some((base, STEP, true)),
        ));
    }

    #[test]
    fn remove_heap_matches_start_and_size() {
        let mut list = vec![(0x1000, 64, true), (0x1000, 128, true)];
        remove_heap(&mut list, 0x1000, 128);
        assert_eq!(list, vec![(0x1000, 64, true)]);
        remove_heap(&mut list, 0x1000, 128);
        assert_eq!(list.len(), 1);
    }
}
