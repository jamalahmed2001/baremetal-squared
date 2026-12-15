//! `BAREMETAL_VIEWS_RECLAIM` (#53): frees unnamed memory/constant views after two sweeps in a row.
//! Details: `docs/switches/BAREMETAL_VIEWS_RECLAIM.md`.

use super::{VIEW_TAG, View, Views};
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const SWEEP_EVERY: u64 = 1 << 16;
/// The least time from one heap copy's start to the next, and from one request to the next, in
/// ms. It is the margin for records the title keeps outside view heaps for a moment (#53).
const MIN_GAP: u64 = 2000;
const CHUNK: usize = 1 << 20;
const STEP: usize = 32;
/// Entries one slice of a pass visits at most, and entries it frees at most, under one hold of
/// the view table's lock. A visit reads two bits and one entry (tens of nanoseconds); a free
/// also removes a ~128-byte key from the index, a `BTreeMap` of about a million keys (up to
/// about a microsecond with cold caches). So a slice holds the lock for about 0.1 ms and, at
/// the worst, about 0.3 ms: well under 1 ms. The trace's longest hold checks this in a run.
const SLICE: usize = 2048;
const SLICE_FREES: usize = 256;
/// Between slices the worker sleeps this many times the slice's hold. The lock is not fair, so
/// without a rest the worker could retake it ahead of the title threads waiting for it; with
/// it, a pass holds the lock for at most about a quarter of its time.
const REST: u32 = 3;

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

/// Per entry, both read and written only under the view table's lock: whether it was written
/// since a pass last visited it, whether that visit found it unnamed (a candidate), and the
/// pass that last freed it (0: none, or taken again since). Then the passes started, and the
/// reads of stale records ([`Marks::stale`], by [`STALE_NEVER`] and the rest).
pub(super) struct Marks {
    written: Vec<u64>,
    candidate: Vec<u64>,
    freed_at: Vec<u32>,
    passes: u32,
    stale: [AtomicU64; 4],
}

/// The stale reads ([`Marks::stale`]) of a generation the entry never had (0 or newer than its
/// own: garbage with the tag, or a torn read); of an older one (a record that was valid once);
/// of the one just before the entry's own while the entry is free; and of those, the ones at
/// most two passes after the pass that freed it (#53).
pub(super) const STALE_NEVER: usize = 0;
pub(super) const STALE_OLD: usize = 1;
pub(super) const STALE_OLD_LAST: usize = 2;
pub(super) const STALE_OLD_RECENT: usize = 3;

impl Marks {
    pub(super) const fn new() -> Self {
        Self {
            written: Vec::new(),
            candidate: Vec::new(),
            freed_at: Vec::new(),
            passes: 0,
            stale: [const { AtomicU64::new(0) }; 4],
        }
    }
    pub(super) fn touch(&mut self, i: u32) {
        set(&mut self.written, i as usize);
    }

    /// Entry `i`, free, is taken for a new view.
    pub(super) fn reused(&mut self, i: u32) {
        if let Some(at) = self.freed_at.get_mut(i as usize) {
            *at = 0;
        }
    }

    /// A record of entry `i` (in range) was read with `generation`, not the entry's `current`.
    /// Counted by kind ([`STALE_NEVER`] and the rest) whether or not a pass freed the entry, so
    /// runs without reclaim count too. A read of a record a pass freed although the title still
    /// held it (two heap copies in a row missed it, #53, review M2) is an [`STALE_OLD_LAST`]
    /// one; zero of those in a run is the evidence that no live record was freed.
    pub(super) fn stale(&self, i: u32, generation: u32, current: u32) {
        if generation == 0 || generation > current {
            self.stale[STALE_NEVER].fetch_add(1, Relaxed);
            return;
        }
        self.stale[STALE_OLD].fetch_add(1, Relaxed);
        let at = self.freed_at.get(i as usize).copied().unwrap_or(0);
        if at != 0 && generation + 1 == current {
            self.stale[STALE_OLD_LAST].fetch_add(1, Relaxed);
            if self.passes - at <= 2 {
                self.stale[STALE_OLD_RECENT].fetch_add(1, Relaxed);
            }
        }
    }

    pub(super) fn stale_reads(&self) -> [u64; 4] {
        self.stale.each_ref().map(|n| n.load(Relaxed))
    }
}

/// Live view heaps `(start, bytes, placed)` and change counter.
type HeapEntry = (u64, u64, bool);
type HeapList = (Vec<HeapEntry>, u64);

/// Trace counters, by index: sweeps finished, entries freed, sweeps given up, the last
/// finished sweep's wall time on the worker in us (gap wait excluded; heap copy, table pass and
/// the rests between slices included), the longest such time, views written outside view
/// heaps, the longest single hold of the view table's lock by a sweep in the run, in us, 1 once
/// the worker stopped (a sweep panicked) or could not be started, the longest hold in the last
/// pass (finished or not), in us, and the last heap copy's time, in us.
const SWEEPS: usize = 0;
const FREED: usize = 1;
const GIVEN_UP: usize = 2;
const LAST_US: usize = 3;
const LONGEST_US: usize = 4;
const OUTSIDE: usize = 5;
const HOLD_US: usize = 6;
const STOPPED: usize = 7;
const LAST_HOLD_US: usize = 8;
const COPY_US: usize = 9;
type Stats = [AtomicU64; 10];

/// What the title threads and the sweep worker share. The run has one ([`SHARED`]); tests
/// make their own.
struct Shared {
    heaps: Mutex<HeapList>,
    /// No sweep is requested before this time on the world's clock.
    not_before: AtomicU64,
    requested: AtomicBool,
    made: AtomicU64,
    stats: Stats,
    worker: OnceLock<Option<std::thread::Thread>>,
}

static SHARED: Shared = Shared::new();

/// What a sweep takes from outside the view table: a clock, sleeping and the heap copy. Tests
/// replace it.
trait World: Sync + 'static {
    /// Ms on a clock that only goes forward.
    fn now(&self) -> u64;
    fn sleep(&self, d: Duration);
    /// The records in `heaps`, or `None` if a heap could not be read.
    fn read(&'static self, heaps: &[HeapEntry], entries: usize) -> Option<Named>;
}

struct Real;

impl World for Real {
    fn now(&self) -> u64 {
        clock()
    }
    fn sleep(&self, d: Duration) {
        std::thread::sleep(d);
    }
    fn read(&'static self, heaps: &[HeapEntry], entries: usize) -> Option<Named> {
        read_records(heaps, entries)
    }
}

pub(super) fn heap_made(start: u64, bytes: u64, placed: bool) {
    if on() {
        let mut h = SHARED.heaps();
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
        let mut h = SHARED.heaps();
        remove_heap(&mut h.0, start, bytes);
        h.1 += 1;
    }
}

/// The start of the live view heap holding `handle` and its entry there, or `(0, handle)` (none
/// known; heaps are listed only with the switch on).
#[cfg(target_os = "macos")]
pub(super) fn locate(handle: u64) -> (u64, u64) {
    let h = SHARED.heaps();
    h.0.iter()
        .find(|&&(s, b, _)| handle.wrapping_sub(s) < b)
        .map_or((0, handle), |&(s, ..)| (s, (handle - s) / STEP as u64))
}

pub(super) fn note_handle(handle: u64) {
    let h = SHARED.heaps();
    if !h.0.iter().any(|&(s, b, _)| handle.wrapping_sub(s) < b) {
        SHARED.stats[OUTSIDE].fetch_add(1, Relaxed);
    }
}

pub(super) fn made() -> bool {
    let n = SHARED.made.fetch_add(1, Relaxed) + 1;
    n >= SWEEP_EVERY && n.is_multiple_of(1024)
}

/// Ms since the first call.
fn clock() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether a sweep may be requested at `now`; if so, none may be for [`MIN_GAP`] after it.
fn due(not_before: &AtomicU64, now: u64) -> bool {
    let at = not_before.load(Relaxed);
    now >= at && not_before.compare_exchange(at, now + MIN_GAP, Relaxed, Relaxed).is_ok()
}

/// When a heap copy asked for at `now` may start: [`MIN_GAP`] after the start of the last one
/// (`last`), or at once. Records it as the last.
fn copy_start(last: &mut Option<u64>, now: u64) -> u64 {
    let start = last.map_or(now, |last| now.max(last.saturating_add(MIN_GAP)));
    *last = Some(start);
    start
}

/// Asks the worker thread for a sweep, at most one each [`MIN_GAP`]. This is all a title
/// thread does for a sweep: it never copies a heap or walks the table.
pub(super) fn request() {
    SHARED.request(&super::VIEWS, &Real);
}

impl Shared {
    const fn new() -> Self {
        Self {
            heaps: Mutex::new((Vec::new(), 0)),
            not_before: AtomicU64::new(0),
            requested: AtomicBool::new(false),
            made: AtomicU64::new(0),
            stats: [const { AtomicU64::new(0) }; 10],
            worker: OnceLock::new(),
        }
    }

    fn heaps(&self) -> std::sync::MutexGuard<'_, HeapList> {
        self.heaps.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether a sweep was asked for: not before the gap, nor once the worker has stopped.
    fn request<W: World>(&'static self, views: &'static Mutex<Views>, world: &'static W) -> bool {
        if self.stats[STOPPED].load(Relaxed) != 0 || !due(&self.not_before, world.now()) {
            return false;
        }
        let Some(worker) = self.worker(views, world) else {
            return false;
        };
        self.requested.store(true, Relaxed);
        worker.unpark();
        true
    }

    /// The one thread that sweeps, parked between requests. An unpark is never lost, so a
    /// request made while a sweep runs starts the next one when that sweep ends: sweeps never
    /// overlap. A sweep that panics stops the worker, once and loudly: no sweeps after it.
    fn worker<W: World>(
        &'static self,
        views: &'static Mutex<Views>,
        world: &'static W,
    ) -> Option<&'static std::thread::Thread> {
        let work = move || {
            let mut last_copy = None;
            loop {
                std::thread::park();
                if !self.requested.swap(false, Relaxed) {
                    continue;
                }
                let sweep = || self.sweep(views, world, &mut last_copy);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(sweep)).is_err() {
                    self.stats[STOPPED].store(1, Relaxed);
                    tracing::warn!("views reclaim: a sweep panicked: no more sweeps (#53)");
                    return;
                }
            }
        };
        self.worker
            .get_or_init(|| {
                // A plain thread at the default QoS. If the hold counters show the worker
                // preempted inside a slice, give it the title threads' QoS (#53 review m5).
                let thread = std::thread::Builder::new().name("baremetal views reclaim".into());
                let spawned = thread.spawn(work);
                if let Err(e) = &spawned {
                    self.stats[STOPPED].store(1, Relaxed);
                    tracing::warn!("views reclaim: no worker thread ({e}): no sweeps (#53)");
                }
                spawned.ok().map(|worker| worker.thread().clone())
            })
            .as_ref()
    }

    /// One sweep, on the worker thread: copy the view heaps without the view table's lock, then
    /// pass over the table in slices ([`run`]), one short hold of the lock each.
    ///
    /// The rule is the one-step sweep's: an entry is freed when two visits in a row found no
    /// record of it in their sweep's heap copy and it was not written from the first of them
    /// on. A freed entry takes a new generation under the lock, so a record the sweeps missed
    /// reads as stale (a null view), never as the view that takes its index next.
    ///
    /// Why this frees nothing the one-step sweep would have kept, with title threads running
    /// beside it. `record_with_guest` interns a view, sets the entry's written mark and writes
    /// the record all in one hold of the table's lock; a slice visits its entries in one hold
    /// too, and a visit takes the entry's marks as they are then. So for the visit of an entry
    /// in this sweep:
    /// - Written before this sweep's copy began, record still in a heap: the copy holds it. Kept.
    /// - Made or written after the copy began (the copy may not hold it), also between two
    ///   slices of this pass: its written mark was set after the previous visit took it, so
    ///   this visit finds it. Kept, and not a candidate either, so the next sweep cannot free it.
    /// - Made past the cursor, or past `entries` (the table's length before the copy, which
    ///   bounds the copy's record table): written since it was made. Kept as above.
    /// - Made behind the cursor: not visited by this pass; its mark waits for the next one.
    /// - An index freed by a slice and taken again, even at once: the new view's record carries
    ///   the new generation and its entry is marked written; the old record stays stale. A
    ///   candidate mark is cleared when an entry is freed and at every visit that keeps it.
    /// - A heap made or released after the heap list was read, while the copy runs: the copy
    ///   may miss records the title copies into it, or read a heap the title is dropping. The
    ///   list's change counter is checked once, under the lock, before the first slice, and a
    ///   change ends the pass before it frees anything; every entry keeps its marks, as if this
    ///   sweep had not run. A released heap may also make the kernel's checked copy fail (given
    ///   up the same way). The worker never reads title memory any other way.
    /// - A heap made or released after that check needs no check of its own (#53, review M3):
    ///   the copy was complete by then. A heap made later can only receive records that sat
    ///   in a slot the copy read (so it names their entries) or records written since, under
    ///   the lock with the written mark set (so a visit keeps them). A heap released later only
    ///   leaves names in the copy that are no longer there, which keeps more, never less.
    /// - A pass that ended early: an entry it did not reach is judged at the next pass's visit
    ///   against the copies of the sweeps before and after it (left as is, #53 review m2). It
    ///   was still unnamed in two copies and unwritten since its last visit.
    /// - Two sweeps: one worker thread runs them one after the other, and their heap copies
    ///   start at least [`MIN_GAP`] apart, however long a sweep takes (#53, review M1).
    /// - Shutdown: the worker is detached and holds the lock only inside a slice, which cannot
    ///   block; the process ends without it. Nothing it holds outlives the process.
    ///
    /// Not covered: records the title moves from slot to slot while the copy runs, and records
    /// it keeps outside view heaps (#53's guess, counted in `OUTSIDE`), are seen only by the
    /// next sweep's copy; an entry is freed only if two copies in a row miss it. That window is
    /// wider than with the one-step sweep (#53, review M2): that sweep ran on the title thread
    /// that had just made a view, which could not move records while the heaps were copied;
    /// now that thread runs during the copy, and on its own it can move a record from a slot
    /// the copy has yet to read to one it has read. `Marks::stale` counts the reads of records
    /// of the generation a pass just freed (`STALE_OLD_RECENT`: within two passes of the
    /// free), so a run shows whether this ever freed a live record. Marking
    /// the destination entries of `copy_range` as written would close the API-copy half of the
    /// window; it is not done while that count stays zero.
    fn sweep<W: World>(
        &self,
        views: &Mutex<Views>,
        world: &'static W,
        last_copy: &mut Option<u64>,
    ) {
        self.made.store(0, Relaxed);
        let now = world.now();
        let start = copy_start(last_copy, now);
        if start > now {
            world.sleep(Duration::from_millis(start - now));
        }
        // A request made while a long sweep ran is not due again until the gap after this
        // copy's start, not after that request.
        self.not_before.fetch_max(start + MIN_GAP, Relaxed);
        let started = Instant::now();
        let (list, changes) = {
            let h = self.heaps();
            (h.0.clone(), h.1)
        };
        let entries = views.lock().unwrap_or_else(|e| e.into_inner()).list.len();
        let Some(named) = world.read(&list, entries) else {
            self.stats[GIVEN_UP].fetch_add(1, Relaxed);
            return;
        };
        self.stats[COPY_US].store(started.elapsed().as_micros() as u64, Relaxed);
        let changed = || self.heaps().1 != changes;
        let done = run(views, named, changed, |held| world.sleep(held * REST));
        self.stats[FREED].fetch_add(done.freed, Relaxed);
        let hold = done.longest_hold.as_micros() as u64;
        self.stats[LAST_HOLD_US].store(hold, Relaxed);
        self.stats[HOLD_US].fetch_max(hold, Relaxed);
        if !done.finished {
            self.stats[GIVEN_UP].fetch_add(1, Relaxed);
            return;
        }
        let us = started.elapsed().as_micros() as u64;
        self.stats[SWEEPS].fetch_add(1, Relaxed);
        self.stats[LAST_US].store(us, Relaxed);
        self.stats[LONGEST_US].fetch_max(us, Relaxed);
    }
}

/// The records in `heaps`, read without the view table's lock. `entries` is the table's length
/// before the read: a record of a later entry is not needed (see [`run`]).
fn read_records(heaps: &[HeapEntry], entries: usize) -> Option<Named> {
    let mut named = Named::new(entries);
    let mut buffer = vec![0u8; CHUNK];
    for &(start, bytes, placed) in heaps {
        let mut at = 0u64;
        while at < bytes {
            let n = (bytes - at).min(CHUNK as u64) as usize;
            if !read_chunk(start + at, placed, &mut buffer[..n]) {
                return None;
            }
            records_in(&buffer[..n], |i, generation| named.add(i, generation));
            at += n as u64;
        }
    }
    Some(named.sorted())
}

fn read_chunk(addr: u64, placed: bool, buf: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    match copy(addr, buf) {
        Some(true) => true,
        // Placed heaps may be partially committed or unmapped; scan readable spans, zero holes.
        // A hole names nothing, so this relies on no part of the runtime taking read access
        // from a placed heap page that holds records (#53 review m6).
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

fn records_in(slots: &[u8], mut found: impl FnMut(u32, u32)) {
    for slot in slots.as_chunks::<STEP>().0 {
        let word = |n: usize| u32::from_le_bytes(slot[n * 4..][..4].try_into().expect("word"));
        if word(0) == VIEW_TAG {
            found(word(1), word(2));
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

/// The records one copy of the view heaps holds: per entry, the generation it is named with
/// (0: unnamed). `more` holds further generations of an index (stale records; rare), sorted.
struct Named {
    first: Vec<u32>,
    more: Vec<(u32, u32)>,
}

impl Named {
    fn new(entries: usize) -> Self {
        Self { first: vec![0; entries], more: Vec::new() }
    }

    fn add(&mut self, i: u32, generation: u32) {
        match self.first.get_mut(i as usize) {
            Some(first) if *first == 0 => *first = generation,
            Some(first) if *first != generation => self.more.push((i, generation)),
            _ => {}
        }
    }

    fn sorted(mut self) -> Self {
        self.more.sort_unstable();
        self.more.dedup();
        self
    }

    /// Entry generations are never 0, so an unnamed entry matches nothing.
    fn has(&self, i: usize, generation: u32) -> bool {
        match self.first.get(i) {
            None | Some(0) => false,
            Some(&first) => {
                first == generation || self.more.binary_search(&(i as u32, generation)).is_ok()
            }
        }
    }
}

/// One pass over the view table against one copy of the view heaps, in slices.
struct Pass {
    named: Named,
    /// The next entry to visit.
    at: usize,
    freed: u64,
}

impl Pass {
    fn new(named: Named) -> Self {
        Self { named, at: 0, freed: 0 }
    }

    /// Visits the next entries, at most [`SLICE`] of them and until [`SLICE_FREES`] are freed,
    /// under the caller's hold of the table's lock. False once the table's end is reached.
    ///
    /// A visit takes (reads and clears) the entry's two marks as they are now, not as they
    /// were when the pass began, and frees the entry only if it was not written since its last
    /// visit, no record in this pass's heap copy names it, and its last visit found the same.
    fn slice(&mut self, views: &mut Views) -> bool {
        if self.at == 0 {
            views.reclaim.passes += 1;
        }
        let end = views.list.len().min(self.at + SLICE);
        let mut freed = 0;
        while self.at < end && freed < SLICE_FREES {
            let i = self.at;
            self.at += 1;
            let written = take(&mut views.reclaim.written, i);
            let candidate = take(&mut views.reclaim.candidate, i);
            let (view, generation) = &views.list[i];
            if written || !reclaimable(view) || self.named.has(i, *generation) {
                continue;
            }
            if !candidate {
                set(&mut views.reclaim.candidate, i);
                continue;
            }
            // A free entry keeps its last view but is not the index's entry for it.
            let Entry::Occupied(entry) = views.index.entry(view.clone()) else {
                continue;
            };
            if *entry.get() != i as u32 {
                continue;
            }
            entry.remove();
            views.list[i].1 = generation.wrapping_add(1).max(1);
            views.free.push(i as u32);
            let passes = views.reclaim.passes;
            let at = &mut views.reclaim.freed_at;
            if at.len() <= i {
                at.resize(i + 1, 0);
            }
            at[i] = passes;
            freed += 1;
        }
        super::note_freed_views(freed as u64);
        self.freed += freed as u64;
        self.at < views.list.len()
    }
}

/// What [`run`] did: the entries it freed, whether it reached the table's end, and its longest
/// single hold of the table's lock.
struct Done {
    freed: u64,
    finished: bool,
    longest_hold: Duration,
}

/// One pass over `table`, one slice per hold of its lock. `changed` (asked once, under the
/// lock, before the first slice) ends the pass before it frees anything; `rest` runs between
/// slices, with the lock free.
fn run(
    table: &Mutex<Views>,
    named: Named,
    changed: impl FnOnce() -> bool,
    mut rest: impl FnMut(Duration),
) -> Done {
    let mut pass = Pass::new(named);
    let mut longest_hold = Duration::ZERO;
    let mut changed = Some(changed);
    loop {
        let mut views = table.lock().unwrap_or_else(|e| e.into_inner());
        let held = Instant::now();
        let ended = changed.take().is_some_and(|changed| changed());
        let more = if ended { None } else { Some(pass.slice(&mut views)) };
        drop(views);
        let held = held.elapsed();
        longest_hold = longest_hold.max(held);
        if more != Some(true) {
            return Done { freed: pass.freed, finished: more.is_some(), longest_hold };
        }
        rest(held);
    }
}

fn set(bits: &mut Vec<u64>, i: usize) {
    if bits.len() <= i / 64 {
        bits.resize(i / 64 + 1, 0);
    }
    bits[i / 64] |= 1 << (i % 64);
}

/// Reads and clears bit `i`.
fn take(bits: &mut [u64], i: usize) -> bool {
    let Some(word) = bits.get_mut(i / 64) else {
        return false;
    };
    let was = *word & (1 << (i % 64)) != 0;
    *word &= !(1 << (i % 64));
    was
}

#[cfg(target_os = "macos")]
/// The view table's entries, free entries, about how many bytes it takes, the reads of stale
/// records by kind ([`Marks::stale`]) and the stale records a draw or clear used
/// ([`dead_view_used`]).
pub(crate) fn table() -> (usize, usize, u64, [u64; 4], u64) {
    let views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = size_of::<(View, u32)>();
    let bytes = views.list.capacity() * entry
        + views.index.len() * entry * 3 / 2
        + views.reclaim.freed_at.capacity() * 4;
    let used = DEAD_USED.load(Relaxed);
    (views.list.len(), views.free.len(), bytes as u64, views.reclaim.stale_reads(), used)
}

/// Stale records a draw or clear used ([`dead_view_used`]).
#[cfg(target_os = "macos")]
static DEAD_USED: AtomicU64 = AtomicU64::new(0);

/// A draw or clear at `site` uses `record`, entry `entry` of the heap at `heap` (0: not known),
/// and it is stale (#53): counted (`dead_view_used` in the frame-time line, and the view table
/// line), and the first 32 logged with the entry's generation and kind now.
#[cfg(target_os = "macos")]
pub(super) fn dead_view_used(views: &Views, record: [u8; 12], heap: u64, entry: u64, site: &str) {
    baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::DeadViewUsed, 1);
    let n = DEAD_USED.fetch_add(1, Relaxed);
    if n >= 32 {
        return;
    }
    let words: [u32; 3] = std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    });
    let (current, kind) = match views.list.get(words[1] as usize) {
        Some((View::Constant(..), g)) => (Some(*g), "constant"),
        Some((View::Placed(..), g)) => (Some(*g), "placed"),
        Some((_, g)) => (Some(*g), "other"),
        None => (None, "out of range"),
    };
    let frame = crate::queue::frames();
    tracing::warn!(
        "dead view used ({}/32, #53): {site}, heap {heap:#x} entry {entry}, record {:#x} {} {}, entry generation {current:?}, kind {kind}, frame {frame}",
        n + 1,
        words[0],
        words[1],
        words[2],
    );
}

#[cfg(target_os = "macos")]
pub(crate) fn stats() -> (bool, [u64; 10]) {
    (on(), SHARED.stats.each_ref().map(|s| s.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::super::RecordError;
    use super::*;

    fn table(views: &[View]) -> Views {
        let mut t = Views {
            list: Vec::new(),
            index: Default::default(),
            by_resource: Default::default(),
            free: Vec::new(),
            reclaim: Marks::new(),
        };
        for (i, v) in views.iter().enumerate() {
            t.list.push((v.clone(), 1));
            t.index.insert(v.clone(), i as u32);
        }
        t
    }

    fn named(t: &Views, records: &[(u32, u32)]) -> Named {
        let mut named = Named::new(t.list.len());
        records.iter().for_each(|&(i, generation)| named.add(i, generation));
        named.sorted()
    }

    /// A whole pass against a heap copy holding `records`.
    fn sweep(t: &mut Views, records: &[(u32, u32)]) -> u64 {
        let mut pass = Pass::new(named(t, records));
        while pass.slice(t) {}
        pass.freed
    }

    fn many(n: usize) -> Views {
        table(&(0..n as u32).map(placed).collect::<Vec<_>>())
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
            sweep(&mut t, &[(0, 1)]),
            0,
            "the first sweep only marks candidates"
        );
        assert_eq!(sweep(&mut t, &[(0, 1)]), 2);
        assert_eq!(t.free, vec![1, 2]);
        assert_eq!(t.list[1].1, 2, "a freed entry takes a new generation");
        assert!(!t.index.contains_key(&placed(2)));
        assert_eq!(t.index.get(&placed(1)), Some(&0));
        assert_eq!(t.list[0].1, 1);
    }

    fn record(i: u32, generation: u32) -> [u8; 12] {
        let mut record = [0u8; 12];
        for (n, word) in [VIEW_TAG, i, generation].into_iter().enumerate() {
            record[n * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        record
    }

    /// The stale reads so far: never issued, old, of the last generation, and of those within
    /// two passes of the free.
    fn stale(t: &Views) -> [u64; 4] {
        t.reclaim.stale_reads()
    }

    #[test]
    fn stale_reads_of_a_generation_never_issued_count_without_a_free() {
        let t = table(&[placed(1), placed(2)]);
        assert_eq!(t.get(record(0, 0)), Err(RecordError::Stale));
        assert_eq!(t.get(record(1, 7)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [2, 0, 0, 0], "generation 0 and one newer than the entry's");
        assert_eq!(t.get(record(9, 1)), Err(RecordError::Stale));
        assert_eq!(t.get(record(0, 1)), Ok(&placed(1)));
        assert_eq!(stale(&t), [2, 0, 0, 0], "out of range and current records are not counted");
    }

    #[test]
    fn stale_reads_of_an_older_generation_are_split_by_the_free() {
        let mut t = table(&[placed(1), placed(2)]);
        t.list[1].1 = 3;
        assert_eq!(t.get(record(1, 2)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [0, 1, 0, 0], "a generation the entry had, but no pass freed it");
        sweep(&mut t, &[(1, 3)]);
        assert_eq!(sweep(&mut t, &[(1, 3)]), 1, "entry 0 freed by the second pass");
        assert_eq!(t.get(record(0, 1)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [0, 2, 1, 1], "the last generation, in the pass that freed it");
        sweep(&mut t, &[(1, 3)]);
        sweep(&mut t, &[(1, 3)]);
        assert_eq!(t.get(record(0, 1)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [0, 3, 2, 2], "two passes after the free");
        sweep(&mut t, &[(1, 3)]);
        assert_eq!(t.get(record(0, 1)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [0, 4, 3, 2], "three passes after the free");
        let (i, generation, _) = t.intern(placed(5), true);
        assert_eq!((i, generation), (0, 2), "the free entry is taken again");
        assert_eq!(t.get(record(i, generation)), Ok(&placed(5)));
        assert_eq!(t.get(record(0, 1)), Err(RecordError::Stale));
        assert_eq!(stale(&t), [0, 5, 3, 2], "the entry was taken again since its free");
    }

    #[test]
    fn an_entry_named_in_a_heap_is_never_freed() {
        let mut t = table(&[placed(1), placed(2)]);
        for _ in 0..6 {
            sweep(&mut t, &[(0, 1)]);
        }
        assert_eq!(t.free, vec![1]);
        assert_eq!(t.get(record(0, 1)), Ok(&placed(1)));
    }

    #[test]
    fn a_record_of_a_freed_entry_reads_as_stale_not_as_the_view_reusing_its_index() {
        let mut t = table(&[]);
        let (i, generation, new) = t.intern(placed(1), true);
        assert!(new);
        let old = record(i, generation);
        assert_eq!(t.get(old), Ok(&placed(1)));
        assert_eq!(sweep(&mut t, &[]), 0, "written since the last sweep");
        assert_eq!(sweep(&mut t, &[]), 0, "unnamed once");
        assert_eq!(sweep(&mut t, &[]), 1);
        assert_eq!(t.get(old), Err(RecordError::Stale));
        let (j, next, new) = t.intern(placed(2), true);
        assert!(new && j == i, "the free index is reused");
        assert_eq!(t.get(old), Err(RecordError::Stale), "not the view now at its index");
        assert_eq!(t.get(record(j, next)), Ok(&placed(2)));
        let (k, again, _) = t.intern(placed(1), true);
        assert_ne!(record(k, again), old, "the same view made again is a new record");
        assert_eq!(t.get(record(k, again)), Ok(&placed(1)));
    }

    #[test]
    fn a_record_with_an_old_generation_does_not_keep_an_entry() {
        let mut t = table(&[placed(1)]);
        t.list[0].1 = 5;
        sweep(&mut t, &[(0, 4)]);
        assert_eq!(
            sweep(&mut t, &[(0, 4), (7, 1)]),
            1,
            "stale and out-of-range records name nothing"
        );
    }

    #[test]
    fn an_entry_named_or_written_between_sweeps_is_kept() {
        let mut t = table(&[placed(1), placed(2)]);
        sweep(&mut t, &[]);
        t.reclaim.touch(1);
        assert_eq!(sweep(&mut t, &[(0, 1)]), 0);
        assert!(t.free.is_empty());
        assert_eq!(sweep(&mut t, &[]), 0);
        assert_eq!(sweep(&mut t, &[]), 2);
    }

    #[test]
    fn a_slice_visits_and_frees_a_bounded_number_of_entries() {
        let n = SLICE * 2 + 10;
        let mut t = many(n);
        let mut pass = Pass::new(named(&t, &[]));
        let mut slices = 0;
        loop {
            let at = pass.at;
            let more = pass.slice(&mut t);
            slices += 1;
            assert!(pass.at - at <= SLICE);
            if !more {
                break;
            }
        }
        assert_eq!((slices, pass.freed), (3, 0), "the first pass only marks candidates");
        let mut pass = Pass::new(named(&t, &[]));
        loop {
            let (at, free) = (pass.at, t.free.len());
            let more = pass.slice(&mut t);
            assert!(pass.at - at <= SLICE);
            assert!(t.free.len() - free <= SLICE_FREES);
            if !more {
                break;
            }
        }
        assert_eq!((t.free.len(), pass.freed), (n, n as u64));
    }

    #[test]
    fn an_entry_written_or_made_while_a_pass_runs_is_kept() {
        let n = SLICE * 3;
        let mut t = many(n);
        // While the marking pass runs, the title makes a view: a new entry past the cursor.
        let mut marking = Pass::new(named(&t, &[]));
        assert!(marking.slice(&mut t));
        let (x, x_generation, _) = t.intern(placed(n as u32), true);
        assert_eq!(x as usize, n);
        while marking.slice(&mut t) {}
        // While the freeing pass runs, the title writes a candidate the pass has yet to visit
        // again, and makes a view that takes an index the pass has just freed.
        let mut freeing = Pass::new(named(&t, &[]));
        assert!(freeing.slice(&mut t));
        let w = freeing.at as u32 + 5;
        assert_eq!(t.intern(placed(w), true), (w, 1, false));
        let (y, y_generation, new) = t.intern(placed(n as u32 + 1), true);
        assert!(new && (y as usize) < freeing.at && y_generation == 2);
        while freeing.slice(&mut t) {}
        assert_eq!(freeing.freed, n as u64 - 1, "all but the written one");
        assert_eq!(t.get(record(w, 1)), Ok(&placed(w)));
        assert_eq!(t.get(record(x, x_generation)), Ok(&placed(n as u32)));
        assert_eq!(t.get(record(y, y_generation)), Ok(&placed(n as u32 + 1)));
        // Unnamed and unwritten from here on, each still needs two visits that find it so.
        assert_eq!(sweep(&mut t, &[]), 1, "the view made during the marking pass");
        assert_eq!(t.get(record(x, x_generation)), Err(RecordError::Stale));
        assert_eq!(sweep(&mut t, &[]), 1, "the view written during the freeing pass");
        assert_eq!(t.get(record(w, 1)), Err(RecordError::Stale));
        assert_eq!(t.get(record(y, y_generation)), Ok(&placed(n as u32 + 1)));
        assert_eq!(sweep(&mut t, &[]), 1);
        assert_eq!(t.get(record(y, y_generation)), Err(RecordError::Stale));
    }

    #[test]
    fn the_lock_is_free_between_slices_and_only_a_change_before_the_first_ends_the_pass() {
        let n = SLICE * 3;
        let table = Mutex::new(many(n));
        let rests = std::cell::Cell::new(0);
        let unlocked = |_| {
            drop(table.try_lock().expect("free between slices"));
            rests.set(rests.get() + 1);
        };
        let done = run(&table, Named::new(n), || false, unlocked);
        assert!(done.finished && done.freed == 0);
        assert_eq!(rests.get(), 2);
        // The heap list changed during the copy: the pass ends before it frees anything.
        let done = run(&table, Named::new(n), || true, unlocked);
        assert!(!done.finished && done.freed == 0);
        assert_eq!(rests.get(), 2);
        // A change after the first slice is not asked about: the copy was complete by then.
        let asked = std::cell::Cell::new(0);
        let changed = || {
            asked.set(asked.get() + 1);
            rests.get() > 2
        };
        let done = run(&table, Named::new(n), changed, unlocked);
        assert!(done.finished);
        assert_eq!(done.freed, n as u64);
        assert_eq!(asked.get(), 1);
    }

    #[test]
    fn views_of_resources_samplers_and_free_entries_are_left_alone() {
        let mut t = table(&[View::Shader(0x10, None), View::Sampler([0; 13]), placed(3)]);
        t.free.push(2);
        t.index.remove(&placed(3));
        sweep(&mut t, &[]);
        assert_eq!(sweep(&mut t, &[]), 0);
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
        records_in(&slots, |i, g| out.push((i, g)));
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
        records_in(&buf, |i, g| out.push((i, g)));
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
    fn a_sweep_is_requested_at_most_once_each_gap() {
        let not_before = AtomicU64::new(0);
        assert!(due(&not_before, 0));
        assert!(!due(&not_before, 1));
        assert!(!due(&not_before, MIN_GAP - 1));
        assert!(due(&not_before, MIN_GAP));
        assert!(!due(&not_before, MIN_GAP + 1));
        assert!(due(&not_before, MIN_GAP * 5));
    }

    #[test]
    fn a_current_record_among_stale_ones_of_its_index_keeps_the_entry() {
        let mut t = table(&[placed(1), placed(2), placed(3)]);
        t.list[0].1 = 5;
        t.list[1].1 = 2;
        t.list[2].1 = 9;
        // The current generation of entries 0 and 1 is read after a stale one, so it lands in
        // `more`; entry 2 has only stale records there.
        let records = [(0, 4), (1, 1), (2, 3), (0, 5), (2, 8), (1, 2), (0, 6)];
        let n = named(&t, &records);
        assert_eq!(n.more, vec![(0, 5), (0, 6), (1, 2), (2, 8)]);
        assert!(n.has(0, 5) && n.has(1, 2) && !n.has(2, 9));
        assert_eq!(sweep(&mut t, &records), 0);
        assert_eq!(sweep(&mut t, &records), 1, "only the entry with no current record");
        assert_eq!(t.free, vec![2]);
        assert_eq!(t.get(record(0, 5)), Ok(&placed(1)));
        assert_eq!(t.get(record(1, 2)), Ok(&placed(2)));
    }

    /// A world for tests: a clock that moves only when slept on or set, a view table, and one
    /// view heap in memory of its own, copied slot by slot as the title's are.
    struct Lab {
        shared: Shared,
        views: Mutex<Views>,
        now: AtomicU64,
        heap: Mutex<Vec<u8>>,
        /// The clock at each heap copy.
        copies: Mutex<Vec<u64>>,
        fail: AtomicBool,
        last_copy: Mutex<Option<u64>>,
        /// Runs at the start of each heap copy, with its number (from 1).
        on_copy: fn(&'static Lab, usize),
    }

    fn lab(views: Views, slots: usize, on_copy: fn(&'static Lab, usize)) -> &'static Lab {
        Box::leak(Box::new(Lab {
            shared: Shared::new(),
            views: Mutex::new(views),
            now: AtomicU64::new(0),
            heap: Mutex::new(vec![0; slots * STEP]),
            copies: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
            last_copy: Mutex::new(None),
            on_copy,
        }))
    }

    impl Lab {
        fn put(heap: &mut [u8], slot: usize, i: u32, generation: u32) {
            heap[slot * STEP..][..12].copy_from_slice(&record(i, generation));
        }

        fn stat(&self, n: usize) -> u64 {
            self.shared.stats[n].load(Relaxed)
        }

        fn sweep(&'static self) {
            self.shared.sweep(&self.views, self, &mut self.last_copy.lock().unwrap());
        }

        /// Waits until the worker has ended `n` sweeps (finished or given up).
        fn ended(&self, n: u64) {
            let deadline = Instant::now() + Duration::from_secs(20);
            while self.stat(SWEEPS) + self.stat(GIVEN_UP) < n {
                assert!(Instant::now() < deadline, "the worker did not sweep");
                std::thread::yield_now();
            }
        }
    }

    impl World for Lab {
        fn now(&self) -> u64 {
            self.now.load(Relaxed)
        }
        fn sleep(&self, d: Duration) {
            self.now.fetch_add(d.as_millis() as u64, Relaxed);
            std::thread::yield_now();
        }
        fn read(&'static self, _: &[HeapEntry], entries: usize) -> Option<Named> {
            let n = {
                let mut copies = self.copies.lock().unwrap();
                copies.push(self.now());
                copies.len()
            };
            (self.on_copy)(self, n);
            if self.fail.load(Relaxed) {
                return None;
            }
            let mut named = Named::new(entries);
            records_in(&self.heap.lock().unwrap(), |i, generation| named.add(i, generation));
            Some(named.sorted())
        }
    }

    fn nothing(_: &'static Lab, _: usize) {}

    #[test]
    fn a_sweep_that_cannot_read_a_heap_gives_up_and_touches_no_mark() {
        let lab = lab(table(&[placed(1), placed(2)]), 4, nothing);
        Lab::put(&mut lab.heap.lock().unwrap(), 0, 0, 1);
        lab.sweep();
        assert_eq!((lab.stat(SWEEPS), lab.stat(GIVEN_UP), lab.stat(FREED)), (1, 0, 0));
        lab.fail.store(true, Relaxed);
        lab.sweep();
        lab.sweep();
        assert_eq!((lab.stat(SWEEPS), lab.stat(GIVEN_UP), lab.stat(FREED)), (1, 2, 0));
        assert!(lab.views.lock().unwrap().free.is_empty());
        // The candidate mark of the first sweep is still there: the next good copy frees.
        lab.fail.store(false, Relaxed);
        lab.sweep();
        assert_eq!((lab.stat(SWEEPS), lab.stat(GIVEN_UP), lab.stat(FREED)), (2, 2, 1));
        assert_eq!(lab.views.lock().unwrap().free, vec![1]);
        assert!(lab.stat(LAST_US) <= lab.stat(LONGEST_US));
        assert!(lab.stat(LAST_HOLD_US) <= lab.stat(HOLD_US));
        assert!(lab.stat(COPY_US) <= lab.stat(LAST_US));
    }

    #[test]
    fn a_heap_made_during_the_copy_gives_the_sweep_up_before_any_free() {
        fn make_heap_in_second_copy(lab: &'static Lab, n: usize) {
            if n == 2 {
                let mut h = lab.shared.heaps();
                h.0.push((0x1000, 64, false));
                h.1 += 1;
            }
        }
        let lab = lab(many(SLICE * 2), 1, make_heap_in_second_copy);
        lab.sweep();
        lab.sweep();
        assert_eq!((lab.stat(SWEEPS), lab.stat(GIVEN_UP)), (1, 1));
        assert_eq!(lab.stat(FREED), 0);
        lab.sweep();
        assert_eq!(lab.stat(FREED), SLICE as u64 * 2, "the candidates stayed candidates");
    }

    #[test]
    fn two_heap_copies_start_at_least_the_gap_apart() {
        // The first sweep copies at 0 and runs until 3900. A request at 2000, while it runs,
        // starts the second at 3900, which ends at once (4000).
        fn long_first_sweep(lab: &'static Lab, n: usize) {
            if n == 1 {
                lab.now.store(MIN_GAP, Relaxed);
                assert!(lab.shared.request(&lab.views, lab));
                lab.now.store(3900, Relaxed);
            } else {
                lab.now.fetch_add(100, Relaxed);
            }
        }
        let lab = lab(table(&[placed(1)]), 1, long_first_sweep);
        assert!(lab.shared.request(&lab.views, lab));
        lab.ended(2);
        assert_eq!(lab.now(), 4000);
        assert!(!lab.shared.request(&lab.views, lab), "the last copy began at 3900");
        // A sweep asked for anyway waits for the gap before it copies.
        lab.shared.requested.store(true, Relaxed);
        lab.shared.worker(&lab.views, lab).expect("worker").unpark();
        lab.ended(3);
        assert_eq!(*lab.copies.lock().unwrap(), vec![0, 3900, 3900 + MIN_GAP]);
        lab.now.store(3900 + MIN_GAP * 2 - 1, Relaxed);
        assert!(!lab.shared.request(&lab.views, lab));
        lab.now.store(3900 + MIN_GAP * 2, Relaxed);
        assert!(lab.shared.request(&lab.views, lab));
        lab.ended(4);
    }

    #[test]
    fn a_sweep_that_panics_stops_the_worker_and_requests_see_it() {
        fn panic_in_first_copy(_: &'static Lab, n: usize) {
            assert!(n != 1, "a sweep panics (expected by the test)");
        }
        let lab = lab(table(&[placed(1)]), 1, panic_in_first_copy);
        assert!(lab.shared.request(&lab.views, lab));
        let deadline = Instant::now() + Duration::from_secs(20);
        while lab.stat(STOPPED) == 0 {
            assert!(Instant::now() < deadline, "the worker did not stop");
            std::thread::yield_now();
        }
        lab.now.store(MIN_GAP * 10, Relaxed);
        assert!(!lab.shared.request(&lab.views, lab), "no sweeps after the worker stopped");
        assert_eq!(lab.copies.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_request_wakes_the_worker_and_one_made_during_a_sweep_runs_the_next() {
        fn request_again(lab: &'static Lab, n: usize) {
            if n == 1 {
                lab.now.store(MIN_GAP, Relaxed);
                assert!(lab.shared.request(&lab.views, lab), "due again");
            }
        }
        let lab = lab(table(&[placed(1)]), 1, request_again);
        assert!(lab.shared.request(&lab.views, lab));
        assert!(!lab.shared.request(&lab.views, lab), "not due before the gap");
        lab.ended(2);
        assert_eq!(lab.copies.lock().unwrap().len(), 2);
        assert_eq!(lab.stat(FREED), 1);
    }

    /// A title thread makes and remakes views and writes their records into the heap while the
    /// worker sweeps: no record in the heap ever names a freed entry.
    #[test]
    fn a_title_thread_writing_records_during_sweeps_never_loses_one() {
        const SLOTS: usize = 256;
        // Views the title made before, at other addresses: a pass takes several slices.
        let before: Vec<_> = (1 << 20..(1 << 20) + SLICE as u32 * 3).map(placed).collect();
        let lab = lab(table(&before), SLOTS, nothing);
        /// Stops the sweeping thread when the title's loop ends, also by a failed assert.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
            }
        }
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !done.load(Relaxed) {
                    lab.sweep();
                }
            });
            let _stop = Stop(&done);
            for k in 0..1000u32 {
                // Every other view is one made a while ago, whose record has left the heap
                // since: its entry may be a candidate the running pass has yet to visit.
                let view = placed(if k % 2 == 0 { k.saturating_sub(257 + k % 509) } else { k });
                let mut views = lab.views.lock().unwrap();
                let (i, generation, _) = views.intern(view, true);
                let mut heap = lab.heap.lock().unwrap();
                Lab::put(&mut heap, k as usize * 7 % SLOTS, i, generation);
                let mut held = Vec::new();
                records_in(&heap, |i, generation| held.push(record(i, generation)));
                for r in held {
                    assert!(views.get(r).is_ok(), "a record in the heap names a freed entry");
                }
                drop((heap, views));
                std::thread::yield_now();
            }
        });
        let before = lab.stat(FREED);
        for _ in 0..3 {
            lab.sweep();
        }
        assert!(lab.stat(FREED) > before, "views no longer in the heap are freed");
        let views = lab.views.lock().unwrap();
        records_in(&lab.heap.lock().unwrap(), |i, generation| {
            assert!(views.get(record(i, generation)).is_ok());
        });
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_heap_copy_reads_title_memory_and_fails_on_an_unmapped_heap() {
        let mut heap = vec![0u8; STEP * 3];
        Lab::put(&mut heap, 1, 2, 7);
        let start = heap.as_ptr() as u64;
        let n = read_records(&[(start, heap.len() as u64, false)], 4).expect("readable");
        assert!(n.has(2, 7) && !n.has(0, 1));
        // The first page is never mapped: a heap there is not read, the sweep gives up.
        assert!(read_records(&[(start, 96, false), (0x1000, 96, false)], 4).is_none());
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
