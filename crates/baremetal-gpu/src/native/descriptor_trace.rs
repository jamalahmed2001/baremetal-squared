//! `BAREMETAL_TRACE_DESCRIPTORS` (#43): how many descriptor records the title rewrites with plain
//! stores, which no device call reports. `NativeHost::remirror_tables` compares the records of
//! each bound table with those it last mirrored at every draw and dispatch; this counts, per heap,
//! the records it checked and those it found changed, and per submission the most changed. The
//! frame log prints the counts since its last line. It also counts the tables checked again in a
//! submission that already checked them, root slot 0 apart from the others, and how many of those
//! had changed records since (#15): records a submission's earlier draws read and its later draws
//! find changed. "Changed" means mirrored again, which is not always new bytes: each such entry is
//! also counted by why ([`Why`]: its bytes, a first mirror, a retry, the mappings, its resource, any
//! resource for a view that names none, a record that could not be read, or the first check after
//! one), with how its mirror ended, and tables skipped as clean are counted apart among the
//! repeats. It also counts, for the tables whose shaders are all known, the entries checked past
//! the furthest one those shaders can read, and whether another table or read of the same
//! submission needs them ([`Past`]). Off, the cost is one read of the switch per table remirror,
//! per draw or dispatch and per submission.

use super::list::{Binding, StageHeapAccess, StageHeapElem};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// Whether the trace is on (any value of the variable).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if CAPTURED.with(|c| c.borrow().is_some()) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_DESCRIPTORS").is_some())
}

/// `BAREMETAL_TRACE_DESCRIPTORS=sites`: also the title's store sites, through the write watch of
/// `baremetal_platform::watch` over the heaps' pages, closed again at each submission.
#[cfg(target_os = "macos")]
pub(crate) fn sites() -> bool {
    static SITES: OnceLock<bool> = OnceLock::new();
    *SITES.get_or_init(|| std::env::var("BAREMETAL_TRACE_DESCRIPTORS").is_ok_and(|v| v == "sites"))
}

/// One heap's records checked and found changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Heap {
    pub checked: u64,
    pub changed: u64,
}

/// Why `NativeHost::remirror_tables` mirrors an entry again (#15): what moved since the entry's
/// stamp (what it last mirrored) or since its last attempt that was put off. One cause an entry, the
/// first that holds in this order. Each is an attempt, not a title write: an entry whose mirror
/// fails is attempted again at later checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The record could not be read (its page is not readable): the check saw zeros.
    Unreadable,
    /// Read again after an [`Why::Unreadable`] attempt, which left the entry compared with the
    /// zeros it saw (as its attempt put off, or as its stamp): whether the title wrote meanwhile is
    /// not known. Once an unreadable attempt, at the next attempt that finds the entry as it left it.
    AfterUnreadable,
    /// Its 12 bytes differ from the last attempt's or, with none pending, from the stamp's.
    Bytes,
    /// No stamp and no attempt pending at this check: never mirrored, or its stamp was dropped
    /// (the general mirror drops it before it works, so a failed mirror leaves none).
    First,
    /// The same bytes as an attempt that was put off, tried again because the mappings or a
    /// resource moved since.
    Retry,
    /// The same bytes as the stamp, but the title memory's mappings changed since: any pool or
    /// mapping change makes every stamp stale.
    Mapping,
    /// The same bytes and mappings, but the resource the view names changed.
    Resource,
    /// The same bytes and mappings, and the view names no single resource (an address-only view,
    /// a UAV with a counter, a sampler): a resource change anywhere made its stamp stale.
    Epoch,
    /// None of the above: the stamp looks current. Never seen on the paths of this change.
    Unknown,
}

#[cfg(any(target_os = "macos", test))]
impl Why {
    const ALL: [Why; 9] = [
        Why::Bytes,
        Why::First,
        Why::Retry,
        Why::Mapping,
        Why::Resource,
        Why::Epoch,
        Why::Unreadable,
        Why::AfterUnreadable,
        Why::Unknown,
    ];

    fn name(self) -> &'static str {
        match self {
            Why::Unreadable => "unreadable",
            Why::AfterUnreadable => "after unreadable",
            Why::Unknown => "unknown",
            Why::Bytes => "bytes",
            Why::First => "first",
            Why::Retry => "retry",
            Why::Mapping => "mapping",
            Why::Resource => "resource",
            Why::Epoch => "epoch",
        }
    }
}

/// An entry's stamp, as [`why`] reads it.
pub(crate) struct Stamp<'a> {
    pub record: &'a [u8; 12],
    /// The mappings changed since it was made (never for a fixed null view, which follows none).
    pub memory_moved: bool,
    /// Whether the resource the view names changed since; `None` when it names no single one.
    pub resource_moved: Option<bool>,
    /// Whether any resource changed since it was made or last found current.
    pub epoch_moved: bool,
}

/// Why an entry `remirror_tables` found changed is mirrored again: from its bytes now (`None` when
/// they could not be read), the bytes of its last attempt if one is pending, and its stamp if it has
/// one, unless those are what an unreadable attempt left (`after_unreadable`, [`left_unread`]). An
/// entry whose stamp holds the same bytes and mappings, with its resource unchanged or no resource
/// changed at all, is current and never asked about; it would read as [`Why::Unknown`].
pub(crate) fn why(record: Option<&[u8; 12]>, pending: Option<&[u8; 12]>, stamp: Option<Stamp<'_>>, after_unreadable: bool) -> Why {
    let Some(record) = record else { return Why::Unreadable };
    if after_unreadable {
        return Why::AfterUnreadable;
    }
    if let Some(pending) = pending {
        return if pending == record { Why::Retry } else { Why::Bytes };
    }
    match stamp {
        None => Why::First,
        Some(s) if s.record != record => Why::Bytes,
        Some(s) if s.memory_moved => Why::Mapping,
        Some(Stamp { resource_moved: Some(true), .. }) => Why::Resource,
        Some(Stamp { resource_moved: None, epoch_moved: true, .. }) => Why::Epoch,
        Some(_) => Why::Unknown,
    }
}

/// The entries one table remirror mirrored again, by [`Why`], and how their mirrors ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Causes {
    pub why: [u64; 9],
    /// Mirrored, put off until the view's resource exists (pending), or failed: one an attempt.
    pub made: u64,
    pub put_off: u64,
    pub failed: u64,
    /// Records that could not be read, mirrored again or not (an unreadable record of an entry
    /// never mirrored reads as zeros and is passed over).
    pub reads_failed: u64,
}

impl Causes {
    pub(crate) fn add(&mut self, why: Why) {
        self.why[why as usize] += 1;
    }

    /// The entries mirrored again: what the trace has always called changed.
    pub(crate) fn total(&self) -> u64 {
        self.why.iter().sum()
    }

    fn merge(&mut self, other: &Causes) {
        for (a, b) in self.why.iter_mut().zip(other.why) {
            *a += b;
        }
        self.made += other.made;
        self.put_off += other.put_off;
        self.failed += other.failed;
        self.reads_failed += other.reads_failed;
    }

    /// How the attempts ended.
    #[cfg(any(target_os = "macos", test))]
    fn outcomes(&self) -> String {
        format!("{} made, {} put off, {} failed", self.made, self.put_off, self.failed)
    }

    #[cfg(any(target_os = "macos", test))]
    fn split(&self) -> String {
        Why::ALL.iter().map(|w| format!("{} {}", w.name(), self.why[*w as usize])).collect::<Vec<_>>().join(", ")
    }
}

/// Tables a submission checked again (#15): how many, how many of those it skipped as clean (no
/// record read), how many had changed records, and those records by [`Why`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Repeat {
    pub tables: u64,
    pub clean: u64,
    pub changed_tables: u64,
    pub records: u64,
    pub why: Causes,
}

/// Past the shaders' bound (#15): what a check of each table only as far as its shaders can read
/// it would leave out. Counted for the resource tables whose shader stages are all known
/// ([`known_reach`]), after the clean skip, and finished at the end of each submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Past {
    /// Such tables checked (not skipped as clean).
    pub tables: u64,
    /// Their entries checked past the bound.
    pub entries: u64,
    /// Mirror attempts among those entries (made, put off or failed).
    pub attempts: u64,
    /// Of those attempts, the ones on an entry that nothing else in the same submission needs:
    /// no table bound there (up to its bound when its stages are all known, else all it checks),
    /// and no view the shaders take from the heap at a fixed index. Needs of later submissions
    /// are not seen: an entry mirrored past a bound stays current, so part of these can be work a
    /// narrower check would only move to a later submission. A low count says there is little to
    /// save; a high one has to be checked against the mirrors a narrower check makes.
    pub unneeded: u64,
    /// Of the attempts nothing in the same submission covers, the ones on a heap bound there at a
    /// draw or dispatch with a shader stage that isn't known ([`heap_reads`]): it may read any
    /// entry, so whether they are needed is not known.
    pub undetermined: u64,
    /// Of those, the ones on a heap whose stages were all bounded but read descriptors as data
    /// (the view addresses), at entries the shaders' metadata doesn't place.
    pub as_data: u64,
}

impl Past {
    fn merge(&mut self, other: &Past) {
        self.tables += other.tables;
        self.entries += other.entries;
        self.attempts += other.attempts;
        self.unneeded += other.unneeded;
        self.undetermined += other.undetermined;
        self.as_data += other.as_data;
    }
}

/// What the submission under way needs, for [`Past`]: made at its first hook with the trace on.
#[derive(Debug, Default)]
struct Needs {
    /// Its tables, entries and attempts past a bound so far.
    past: Past,
    /// By heap: the entry ranges `[first, end)` its tables and fixed-index reads need.
    ranges: HashMap<u64, Vec<(usize, usize)>>,
    /// The entries attempted past a bound: heap and index.
    attempted: Vec<(u64, usize)>,
    /// The heaps bound at a draw or dispatch with a shader stage that isn't known, and whether
    /// one was for another reason than reading descriptors as data.
    unknown: HashMap<u64, bool>,
}

impl Needs {
    /// The submission's counts: each attempt past a bound, needed by something else or not.
    fn finish(mut self) -> Past {
        for ranges in self.ranges.values_mut() {
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            for &(first, end) in ranges.iter() {
                match merged.last_mut() {
                    Some(last) if first <= last.1 => last.1 = last.1.max(end),
                    _ => merged.push((first, end)),
                }
            }
            *ranges = merged;
        }
        for &(heap, index) in &self.attempted {
            // Covered first: an entry a table or a fixed read of the submission needs is needed,
            // whatever else on its heap is unknown.
            if self.ranges.get(&heap).is_some_and(|r| covers(r, index)) {
                continue;
            }
            match self.unknown.get(&heap) {
                Some(&other) => {
                    self.past.undetermined += 1;
                    self.past.as_data += u64::from(!other);
                }
                None => self.past.unneeded += 1,
            }
        }
        self.past
    }
}

/// Whether sorted ranges that do not overlap hold `index`.
fn covers(ranges: &[(usize, usize)], index: usize) -> bool {
    let i = ranges.partition_point(|&(first, _)| first <= index);
    i > 0 && index < ranges[i - 1].1
}

/// The pixel stage's resource-heap reads, when the pipeline has a pixel shader.
fn pixel_access(b: &Binding) -> Option<&StageHeapAccess> {
    b.ps_heap_access.as_ref().or(b.ps.as_ref().map(|p| &p.heap_access))
}

/// Whether the resource-heap reads of every shader stage of `b` are statically bounded (#15): a
/// table entry or a heap index the stage doesn't compute (`StageHeapAccess::unbounded`, not
/// `Binding::heap`, which a view taken from the heap at a fixed index sets too), and no mesh
/// pass the binding doesn't describe.
fn reads_bounded(b: &Binding) -> bool {
    !b.split_mesh && !b.heap_access.unbounded && !pixel_access(b).is_some_and(|a| a.unbounded)
}

/// Whether a shader stage of `b` reads descriptors as data, through the view addresses: at
/// entries its metadata doesn't place (a fixed table offset only counts in `table_entries`).
fn reads_data(b: &Binding) -> bool {
    b.view_addresses || b.ps.as_ref().is_some_and(|p| p.view_addresses)
}

/// Whether every shader stage of `b` is known (#15): its reads bounded ([`reads_bounded`]), and
/// none of descriptors as data ([`reads_data`]).
fn stages_known(b: &Binding) -> bool {
    reads_bounded(b) && !reads_data(b)
}

/// How many entries of the table bound at root `slot`, from its first, the shader stages of
/// `binding` can read (#15, [`Past`]): one past the furthest a stage takes a view from or the
/// translator counted (`table_entries`), 0 when no stage reads it. `None` unless it is a resource
/// table and every stage is known ([`stages_known`]).
pub(crate) fn known_reach(resource: bool, binding: Option<&Binding>, slot: usize) -> Option<usize> {
    let b = binding?;
    if !resource || !stages_known(b) {
        return None;
    }
    let pixel = pixel_access(b);
    let mut reach = 0;
    for access in [Some(&b.heap_access), pixel].into_iter().flatten() {
        for e in &access.bounded {
            if let StageHeapElem::Table { slot: s, offset, .. } = *e
                && usize::from(s) == slot
            {
                reach = reach.max(offset as usize + 1);
            }
        }
    }
    for stage in [Some(b), b.ps.as_deref()].into_iter().flatten() {
        for &(s, n) in &stage.table_entries {
            if usize::from(s) == slot {
                reach = reach.max(n);
            }
        }
    }
    Some(reach)
}

/// Remirror counts since the last summary.
#[derive(Debug, Default)]
pub(crate) struct Counts {
    /// By the heap's first descriptor address.
    pub heaps: BTreeMap<u64, Heap>,
    pub submissions: u64,
    /// Changed in the submission under way, and the most in one submission.
    current: u64,
    pub most: u64,
    /// Every entry mirrored again, by cause.
    pub causes: Causes,
    /// Root slot 0, then every other slot.
    pub repeats: [Repeat; 2],
    /// The tables (heap, first, end) checked in the submission under way.
    seen: HashSet<(u64, usize, usize)>,
    /// Past the shaders' bound, over the submissions ended.
    pub past: Past,
    /// What the submission under way needs, once a hook asked.
    needs: Option<Box<Needs>>,
}

/// What an entry's next check compares its record with: the attempt put off (its bytes, mappings
/// and resource epoch) and the stamp's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reference {
    pub pending: Option<([u8; 12], u64, u64)>,
    pub stamp: Option<[u8; 12]>,
}

/// A heap's entries last attempted from a record that could not be read, by index, with what that
/// attempt left them compared with ([`left_unread`]). Held by the heap (`NativeHeap::unread`), so
/// they go with it, after the last list that binds it; at most one an entry. Filled only with the
/// trace on.
pub(crate) type Unread = std::cell::RefCell<HashMap<usize, Reference>>;

impl Counts {
    /// One table remirror of heap `heap`: `checked` records, and those it mirrored again.
    pub(crate) fn add(&mut self, heap: u64, checked: u64, causes: &Causes) {
        let changed = causes.total();
        let h = self.heaps.entry(heap).or_default();
        h.checked += checked;
        h.changed += changed;
        self.current += changed;
        self.causes.merge(causes);
    }

    /// Table `at..end` of heap `heap`, bound at root slot `slot`, was checked (or skipped as
    /// `clean`): again, if this submission checked it before, with `causes` its entries mirrored
    /// again.
    pub(crate) fn table(&mut self, heap: u64, slot: usize, (at, end): (usize, usize), causes: &Causes, clean: bool) {
        if self.seen.insert((heap, at, end)) {
            return;
        }
        let changed = causes.total();
        let r = &mut self.repeats[usize::from(slot != 0)];
        r.tables += 1;
        r.clean += u64::from(clean);
        r.changed_tables += u64::from(changed != 0);
        r.records += changed;
        r.why.merge(causes);
    }

    /// A submission ended.
    pub(crate) fn submitted(&mut self) {
        self.seen.clear();
        self.submissions += 1;
        self.most = self.most.max(self.current);
        self.current = 0;
        if let Some(needs) = self.needs.take() {
            self.past.merge(&needs.finish());
        }
    }

    /// What the submission under way needs, made at the first hook that asks.
    fn needs(&mut self) -> &mut Needs {
        self.needs.get_or_insert_default()
    }

    /// One line over `frames` frames: totals, then the heaps by records changed, most first.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn summary(&self, frames: u64) -> String {
        let changed: u64 = self.heaps.values().map(|h| h.changed).sum();
        let checked: u64 = self.heaps.values().map(|h| h.checked).sum();
        let mut heaps: Vec<_> = self.heaps.iter().collect();
        heaps.sort_by(|a, b| b.1.changed.cmp(&a.1.changed).then(a.0.cmp(b.0)));
        let by_heap: Vec<String> = heaps
            .iter()
            .map(|(at, h)| format!("{at:#x} {} of {}", h.changed, h.checked))
            .collect();
        let again = |r: &Repeat| {
            format!(
                "{} tables ({} skipped as clean), {} with changes, {} records ({}; {})",
                r.tables,
                r.clean,
                r.changed_tables,
                r.records,
                r.why.split(),
                r.why.outcomes()
            )
        };
        let p = &self.past;
        format!(
            "{changed} records changed of {checked} checked over {frames} frames ({} a frame), \
             {} submissions, most in one {}; why: {}; mirrors: {}; reads failed: {}; checked again \
             in the same submission: slot 0 {}, other slots {}; past the shaders' bound: {} \
             tables, {} entries checked, {} mirror attempts, {} needed by nothing else in their \
             submission, {} undetermined ({} of them only for descriptors read as data); by heap \
             (changed of checked): {}",
            changed / frames.max(1),
            self.submissions,
            self.most,
            self.causes.split(),
            self.causes.outcomes(),
            self.causes.reads_failed,
            again(&self.repeats[0]),
            again(&self.repeats[1]),
            p.tables,
            p.entries,
            p.attempts,
            p.unneeded,
            p.undetermined,
            p.as_data,
            by_heap.join(", ")
        )
    }
}

impl Counts {
    /// The counts of a summary window, leaving the submission under way as it is: the tables it
    /// checked so far, its changes and what it needs, so that a summary taken during a preparation
    /// neither turns a repeat into a first check nor splits the submission's counts.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn take_window(&mut self) -> Counts {
        let (seen, current, needs) = (std::mem::take(&mut self.seen), self.current, self.needs.take());
        let mut window = std::mem::take(self);
        (self.seen, self.current, self.needs) = (seen, current, needs);
        window.current = 0;
        window
    }
}

fn counts() -> std::sync::MutexGuard<'static, Counts> {
    static COUNTS: std::sync::LazyLock<Mutex<Counts>> = std::sync::LazyLock::new(Mutex::default);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A table remirror of heap `heap` (entries `at..end`, root slot `slot`) checked `checked` records
/// and mirrored again those `causes` counts.
pub(crate) fn record(heap: u64, slot: usize, span: (usize, usize), checked: u64, causes: &Causes) {
    if on() {
        with_counts(|c| {
            c.add(heap, checked, causes);
            c.table(heap, slot, span, causes, false);
        });
    }
}

/// A table of heap `heap` (entries `at..end`, root slot `slot`) skipped as clean: no record read.
pub(crate) fn clean(heap: u64, slot: usize, span: (usize, usize)) {
    if on() {
        with_counts(|c| {
            c.add(heap, 0, &Causes::default());
            c.table(heap, slot, span, &Causes::default(), true);
        });
    }
}

/// Entries `range` of heap `heap` are needed by a table a draw or dispatch binds, checked or
/// skipped as clean ([`Past`]).
pub(crate) fn needed(heap: u64, range: (usize, usize)) {
    if on() && range.0 < range.1 {
        with_counts(|c| c.needs().ranges.entry(heap).or_default().push(range));
    }
}

/// A table of heap `heap` whose shader stages are all known ([`known_reach`]) was checked, with
/// `entries` of its entries past their bound, and `attempted` those among them it mirrored again.
pub(crate) fn past_bound(heap: u64, entries: u64, attempted: &[usize]) {
    if on() {
        with_counts(|c| {
            let needs = c.needs();
            needs.past.tables += 1;
            needs.past.entries += entries;
            needs.past.attempts += attempted.len() as u64;
            needs.attempted.extend(attempted.iter().map(|&index| (heap, index)));
        });
    }
}

/// What the shader stages of `binding` read of the resource heap `heap` a draw or dispatch binds
/// besides its tables' ranges ([`Past`]): a view taken from the heap at a fixed index is needed.
/// A stage that isn't known ([`stages_known`]: it reads the heap or a table at an index it
/// computes, or descriptors as data, or it is a mesh pass the binding doesn't describe) or a
/// shader without metadata may read any entry, even past its own table's checked range: what
/// the heap needs is then unknown for the submission.
pub(crate) fn heap_reads(heap: Option<u64>, binding: Option<&Binding>) {
    if !on() {
        return;
    }
    let Some(heap) = heap else { return };
    with_counts(|c| {
        let needs = c.needs();
        let Some(b) = binding else {
            needs.unknown.insert(heap, true);
            return;
        };
        if !stages_known(b) {
            *needs.unknown.entry(heap).or_default() |= !reads_bounded(b);
        }
        for access in [Some(&b.heap_access), pixel_access(b)].into_iter().flatten() {
            for e in &access.bounded {
                if let StageHeapElem::Fixed { index, .. } = *e {
                    let index = index as usize;
                    needs.ranges.entry(heap).or_default().push((index, index + 1));
                }
            }
        }
    });
}

/// Entry `index` of the heap that holds `unread` was just attempted from a record that could not
/// be read: what its next check compares with, `reference`, is the zeros that check saw, not the
/// title's bytes.
pub(crate) fn attempted_unread(unread: &Unread, index: usize, reference: Reference) {
    if on() {
        unread.borrow_mut().insert(index, reference);
    }
}

/// Whether entry `index` of the heap that holds `unread`, about to be attempted again, is still
/// compared with what an unreadable attempt left (`reference` unchanged since: no device write or
/// other mirror replaced it). Asked once an attempt, which replaces it.
pub(crate) fn left_unread(unread: &Unread, index: usize, reference: Reference) -> bool {
    on() && unread.borrow_mut().remove(&index) == Some(reference)
}

/// The counts: this thread's while a test captures them ([`capture`]), else the process's.
fn with_counts(f: impl FnOnce(&mut Counts)) {
    #[cfg(test)]
    let f = match CAPTURED.with(|c| c.borrow_mut().take()) {
        Some(mut captured) => {
            f(&mut captured);
            CAPTURED.with(|c| *c.borrow_mut() = Some(captured));
            return;
        }
        None => f,
    };
    f(&mut counts());
}

#[cfg(test)]
thread_local! {
    /// The counts [`capture`] takes on this thread, with the trace on for it alone.
    static CAPTURED: std::cell::RefCell<Option<Counts>> = const { std::cell::RefCell::new(None) };
}

/// What `run` counts on this thread, with the trace on (tests: the switch is read once a process).
#[cfg(test)]
pub(crate) fn capture(run: impl FnOnce()) -> Counts {
    CAPTURED.with(|c| *c.borrow_mut() = Some(Counts::default()));
    run();
    CAPTURED.with(|c| c.borrow_mut().take()).expect("the counts this thread captured")
}

/// Whether the process's counts hold a submission's needs ([`Past`]): never with the trace off.
#[cfg(test)]
pub(crate) fn needs_held() -> bool {
    counts().needs.is_some()
}

/// Held through a submission (`NativeHost::execute`): its end, however it returns, counts it.
pub(crate) struct Submission;

impl Drop for Submission {
    fn drop(&mut self) {
        if on() {
            with_counts(Counts::submitted);
        }
    }
}

/// Logs the counts since the last call (from the frame log, at `frame`) and starts again.
#[cfg(target_os = "macos")]
pub(crate) fn log(frame: u64) {
    if !on() {
        return;
    }
    static LAST: Mutex<u64> = Mutex::new(0);
    let frames = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let n = frame.saturating_sub(*last);
        *last = frame;
        n
    };
    let taken = counts().take_window();
    tracing::info!(frame, "descriptor remirror: {}", taken.summary(frames));
    if sites() {
        let (sites, overflow) = baremetal_platform::watch::sites();
        let top: Vec<String> = sites
            .iter()
            .take(SITES_LOGGED)
            .map(|(at, n)| format!("image+{at:#x} {n}"))
            .collect();
        tracing::info!(
            frame,
            distinct = sites.len(),
            overflow,
            "descriptor store sites since the start (first store per page per submission), most \
             first: {}",
            top.join(", ")
        );
    }
}

/// Store sites a summary names (all are counted in `distinct`).
#[cfg(target_os = "macos")]
const SITES_LOGGED: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` entries mirrored again because their bytes changed, all mirrored.
    fn bytes(n: u64) -> Causes {
        let mut c = Causes { made: n, ..Causes::default() };
        c.why[Why::Bytes as usize] = n;
        c
    }

    /// One cause and one outcome an attempt.
    fn balanced(c: &Causes) -> bool {
        c.total() == c.made + c.put_off + c.failed
    }

    #[test]
    fn counts_add_up_by_heap_and_submission() {
        let mut c = Counts::default();
        c.add(0x2000, 16, &bytes(3));
        c.add(0x1000, 16, &bytes(0));
        c.submitted();
        c.add(0x2000, 8, &bytes(5));
        c.add(0x1000, 16, &bytes(4));
        c.submitted();
        c.submitted();
        assert_eq!(c.submissions, 3);
        assert_eq!(c.most, 9, "the second submission changed 5 + 4");
        assert_eq!(
            c.heaps[&0x2000],
            Heap {
                checked: 24,
                changed: 8
            }
        );
        assert_eq!(
            c.heaps[&0x1000],
            Heap {
                checked: 32,
                changed: 4
            }
        );
        assert_eq!(
            c.summary(4),
            "12 records changed of 56 checked over 4 frames (3 a frame), 3 submissions, most in \
             one 9; why: bytes 12, first 0, retry 0, mapping 0, resource 0, epoch 0, unreadable \
             0, after unreadable 0, unknown 0; mirrors: 12 made, 0 put off, 0 failed; reads \
             failed: 0; checked again in the same submission: slot 0 0 tables (0 skipped as \
             clean), 0 with changes, 0 records (bytes 0, first 0, retry 0, mapping 0, resource 0, \
             epoch 0, unreadable 0, after unreadable 0, unknown 0; 0 made, 0 put off, 0 failed), \
             other slots 0 tables (0 skipped as clean), 0 with changes, 0 records (bytes 0, first \
             0, retry 0, mapping 0, resource 0, epoch 0, unreadable 0, after unreadable 0, unknown \
             0; 0 made, 0 put off, 0 failed); past the shaders' bound: 0 tables, 0 entries \
             checked, 0 mirror attempts, 0 needed by nothing else in their submission, 0 \
             undetermined (0 of them only for descriptors read as data); by heap (changed of \
             checked): 0x2000 8 of 24, 0x1000 4 of 32"
        );
        assert!(
            Counts::default()
                .summary(0)
                .starts_with("0 records changed of 0 checked")
        );
    }

    #[test]
    fn tables_checked_again_in_a_submission_count_by_slot() {
        let mut c = Counts::default();
        c.table(0x1000, 0, (8, 24), &bytes(0), false);
        c.table(0x1000, 0, (8, 24), &bytes(3), false);
        c.table(0x1000, 0, (8, 24), &bytes(0), true);
        c.table(0x1000, 2, (0, 4), &bytes(1), false);
        c.table(0x1000, 2, (0, 4), &bytes(2), false);
        assert_eq!(c.repeats[0], Repeat { tables: 2, clean: 1, changed_tables: 1, records: 3, why: bytes(3) });
        assert_eq!(c.repeats[1], Repeat { tables: 1, clean: 0, changed_tables: 1, records: 2, why: bytes(2) });
        // A new submission checks each table a first time again.
        c.submitted();
        c.table(0x1000, 0, (8, 24), &bytes(5), false);
        assert_eq!(c.repeats[0].tables, 2);
    }

    #[test]
    fn why_names_the_first_cause_that_holds() {
        let (a, b) = ([1u8; 12], [2u8; 12]);
        let stamp = |record, memory_moved, resource_moved, epoch_moved| {
            Some(Stamp { record, memory_moved, resource_moved, epoch_moved })
        };
        // A record that could not be read says nothing of its bytes.
        assert_eq!(why(None, Some(&a), stamp(&a, true, Some(true), true), false), Why::Unreadable);
        assert_eq!(why(None, Some(&a), None, true), Why::Unreadable);
        // After an unreadable attempt, what the entry is compared with holds zeros, not the title's
        // bytes: neither new bytes nor a retry.
        assert_eq!(why(Some(&a), Some(&b), None, true), Why::AfterUnreadable);
        assert_eq!(why(Some(&a), None, stamp(&b, true, Some(true), true), true), Why::AfterUnreadable);
        // An attempt put off is newer than the stamp: compared first.
        assert_eq!(why(Some(&a), Some(&a), stamp(&b, true, Some(true), true), false), Why::Retry);
        assert_eq!(why(Some(&a), Some(&b), stamp(&a, false, None, true), false), Why::Bytes);
        assert_eq!(why(Some(&a), None, None, false), Why::First);
        // New bytes win over a stale stamp, a mapping change over a resource change.
        assert_eq!(why(Some(&a), None, stamp(&b, true, Some(true), true), false), Why::Bytes);
        assert_eq!(why(Some(&a), None, stamp(&a, true, Some(true), true), false), Why::Mapping);
        assert_eq!(why(Some(&a), None, stamp(&a, true, None, false), false), Why::Mapping);
        assert_eq!(why(Some(&a), None, stamp(&a, false, Some(true), true), false), Why::Resource);
        assert_eq!(why(Some(&a), None, stamp(&a, false, None, true), false), Why::Epoch);
        // A stamp that looks current is not put down to the epoch.
        assert_eq!(why(Some(&a), None, stamp(&a, false, None, false), false), Why::Unknown);
        assert_eq!(why(Some(&a), None, stamp(&a, false, Some(false), true), false), Why::Unknown);
    }

    #[test]
    fn every_entry_mirrored_again_has_one_cause_and_the_causes_add_up() {
        let mut c = Counts::default();
        let mut first = Causes { made: 3, ..Causes::default() };
        first.add(Why::First);
        first.add(Why::Bytes);
        first.add(Why::Mapping);
        c.add(0x1000, 16, &first);
        c.table(0x1000, 0, (0, 16), &first, false);
        // The same table checked again in the submission: two entries stale with the same bytes,
        // and one record that could not be read.
        let mut again = Causes { made: 1, put_off: 1, failed: 1, reads_failed: 1, ..Causes::default() };
        again.add(Why::Epoch);
        again.add(Why::Resource);
        again.add(Why::Unreadable);
        c.add(0x1000, 16, &again);
        c.table(0x1000, 0, (0, 16), &again, false);
        // And once more, skipped as clean.
        c.add(0x1000, 0, &Causes::default());
        c.table(0x1000, 0, (0, 16), &Causes::default(), true);
        c.submitted();
        assert_eq!(c.causes.total(), 6);
        assert_eq!(c.heaps[&0x1000].changed, c.causes.total(), "changed is the sum of the causes");
        assert!(balanced(&c.causes) && balanced(&c.repeats[0].why));
        assert_eq!((c.causes.made, c.causes.put_off, c.causes.failed, c.causes.reads_failed), (4, 1, 1, 1));
        assert_eq!(
            c.repeats[0],
            Repeat { tables: 2, clean: 1, changed_tables: 1, records: 3, why: again }
        );
        let line = c.summary(1);
        assert!(
            line.contains(
                "why: bytes 1, first 1, retry 0, mapping 1, resource 1, epoch 1, unreadable 1, \
                 after unreadable 0, unknown 0; mirrors: 4 made, 1 put off, 1 failed; reads \
                 failed: 1;"
            ),
            "{line}"
        );
        assert!(
            line.contains(
                "slot 0 2 tables (1 skipped as clean), 1 with changes, 3 records (bytes 0, first 0, \
                 retry 0, mapping 0, resource 1, epoch 1, unreadable 1, after unreadable 0, unknown \
                 0; 1 made, 1 put off, 1 failed)"
            ),
            "{line}"
        );
    }

    /// An unreadable attempt is remembered with what it left the entry compared with, until the
    /// entry's next attempt asks: once, and only if nothing replaced that since. Off, nothing is.
    #[test]
    fn what_an_unreadable_attempt_left_is_known_at_the_next_attempt() {
        let zeros = Reference { pending: Some(([0; 12], 4, 7)), stamp: None };
        let replaced = Reference { pending: None, stamp: Some([1; 12]) };
        let unread = Unread::default();
        attempted_unread(&unread, 3, zeros);
        assert_eq!(unread.borrow().is_empty(), !on(), "kept only with the trace on");
        unread.borrow_mut().clear();
        capture(|| {
            assert!(!left_unread(&unread, 3, zeros), "no unreadable attempt yet");
            attempted_unread(&unread, 3, zeros);
            assert!(!left_unread(&unread, 4, zeros), "another entry");
            assert!(left_unread(&unread, 3, zeros));
            assert!(!left_unread(&unread, 3, zeros), "asked once");
            // A device write mirrored the entry from its record in between: compared as usual.
            attempted_unread(&unread, 3, zeros);
            assert!(!left_unread(&unread, 3, replaced));
            assert!(unread.borrow().is_empty(), "one an entry, gone once asked");
        });
    }

    /// The hooks `remirror_tables` and `execute` call count into a capture, on its thread, with
    /// the trace on for it alone (here on every target: the tests through `remirror_tables` are
    /// macOS only).
    #[test]
    fn a_capture_counts_the_hooks_of_its_own_thread() {
        let c = capture(|| {
            assert!(on());
            record(0x1000, 0, (0, 16), 16, &bytes(3));
            clean(0x1000, 0, (0, 16));
            record(0x1000, 2, (16, 20), 4, &bytes(1));
            drop(Submission);
            record(0x1000, 0, (0, 16), 16, &bytes(0));
        });
        let heap = &c.heaps[&0x1000];
        assert_eq!((heap.checked, heap.changed), (36, 4));
        assert_eq!((c.submissions, c.most, c.causes.total()), (1, 4, 4));
        // The clean skip is a repeat of a table the submission checked; once the submission
        // ended, the same table is seen afresh.
        let r = &c.repeats[0];
        assert_eq!((r.tables, r.clean, r.changed_tables, r.records), (1, 1, 0, 0));
        assert_eq!(c.repeats[1].tables, 0);
        assert!(CAPTURED.with(|c| c.borrow().is_none()));
    }

    /// A stage that takes views from table `slot` at `offsets` only.
    fn reads(slot: u8, offsets: &[u32]) -> StageHeapAccess {
        StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            unbounded_textures: false,
            unbounded_buffers: false,
            bounded: offsets.iter().map(|&offset| StageHeapElem::Table { slot, offset, writes: false }).collect(),
        }
    }

    /// A table's reach is known only when every stage of the pipeline is, and covers the
    /// furthest entry a stage takes a view from or the translator counted (#15).
    #[test]
    fn the_reach_of_a_table_is_known_only_when_every_stage_is() {
        use std::rc::Rc;
        let known = Binding { heap_access: reads(0, &[1, 5]), ..Binding::default() };
        assert_eq!(known_reach(true, Some(&known), 0), Some(6));
        assert_eq!(known_reach(true, Some(&known), 1), Some(0), "a table no stage reads");
        assert_eq!(known_reach(false, Some(&known), 0), None, "a sampler table");
        assert_eq!(known_reach(true, None, 0), None, "a shader without metadata");
        assert_eq!(known_reach(true, Some(&Binding::default()), 0), None, "an index it computes");
        // The translator's count and the pixel stage's reads reach further.
        let counted = Binding { table_entries: vec![(0, 9)], ps_heap_access: Some(reads(0, &[11])), ..known.clone() };
        assert_eq!(known_reach(true, Some(&counted), 0), Some(12));
        let pixel = Binding {
            ps: Some(Rc::new(Binding { table_entries: vec![(1, 4)], heap_access: reads(1, &[]), ..Binding::default() })),
            ..known.clone()
        };
        assert_eq!(known_reach(true, Some(&pixel), 1), Some(4));
        // Any stage that isn't known leaves every table's reach unknown.
        // A view taken from the heap itself at a fixed index leaves the stage known.
        let fixed = Binding { heap: true, ..known.clone() };
        assert_eq!(known_reach(true, Some(&fixed), 0), Some(6));
        for unknown in [
            Binding { ps_heap_access: Some(StageHeapAccess::default()), ..known.clone() },
            Binding { view_addresses: true, ..known.clone() },
            Binding {
                ps: Some(Rc::new(Binding { view_addresses: true, heap_access: reads(0, &[]), ..Binding::default() })),
                ..known.clone()
            },
            Binding { split_mesh: true, ..known.clone() },
        ] {
            assert_eq!(known_reach(true, Some(&unknown), 0), None, "{unknown:?}");
        }
    }

    /// At the end of a submission, an attempt past a bound is unneeded unless a table or a view at
    /// a fixed index of that submission needs its entry on the same heap, whatever the order they
    /// came in, and undetermined on a heap bound at a draw with a stage that isn't known (#15).
    #[test]
    fn an_attempt_past_a_bound_is_unneeded_unless_its_submission_needs_it() {
        // A view taken from the heap itself at index 5: `Binding::heap` says the heap is read,
        // the bound reads say where.
        let fixed = Binding {
            heap: true,
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                unbounded_textures: false,
                unbounded_buffers: false,
                bounded: vec![StageHeapElem::Fixed { index: 5, writes: false }],
            },
            ..Binding::default()
        };
        let c = capture(|| {
            // Another table needs entries 12 to 27 and the view entry 5, before and after a table
            // read up to entry 2 of the 16 checked attempts the other 14; another heap needs all.
            needed(0x1000, (12, 28));
            needed(0x9000, (0, 64));
            needed(0x1000, (0, 2));
            past_bound(0x1000, 14, &(2..16).collect::<Vec<_>>());
            heap_reads(Some(0x1000), Some(&fixed));
            heap_reads(None, None);
            drop(Submission);
            // The next submission needs none of that.
            past_bound(0x1000, 1, &[3]);
            // Heaps bound at draws with a stage that isn't known: one that takes views at an
            // index it computes, one without metadata, a pixel stage that does, one that reads
            // descriptors as data, a split mesh.
            past_bound(0x2000, 2, &[7, 8]);
            heap_reads(Some(0x2000), Some(&Binding { heap_access: StageHeapAccess::default(), ..fixed.clone() }));
            past_bound(0x3000, 1, &[0]);
            heap_reads(Some(0x3000), None);
            past_bound(0x4000, 1, &[0]);
            heap_reads(Some(0x4000), Some(&Binding { ps_heap_access: Some(StageHeapAccess::default()), ..fixed.clone() }));
            // There, entry 5 is the fixed read's: needed, not undetermined.
            past_bound(0x5000, 2, &[0, 5]);
            heap_reads(Some(0x5000), Some(&Binding { view_addresses: true, ..fixed.clone() }));
            past_bound(0x6000, 1, &[0]);
            heap_reads(Some(0x6000), Some(&Binding { split_mesh: true, ..fixed.clone() }));
            drop(Submission);
        });
        // The first submission: 2 to 11 but 5, then the second: 3.
        assert_eq!(c.past, Past { tables: 7, entries: 22, attempts: 22, unneeded: 10, undetermined: 6, as_data: 1 });
        assert!(c.past.unneeded + c.past.undetermined <= c.past.attempts && c.past.attempts <= c.past.entries);
        assert_eq!(c.submissions, 2);
        assert!(c.needs.is_none(), "finished with its submission");
        assert!(c.summary(1).contains(
            "past the shaders' bound: 7 tables, 22 entries checked, 22 mirror attempts, 10 needed \
             by nothing else in their submission, 6 undetermined (1 of them only for descriptors \
             read as data);"
        ));
    }

    /// A summary taken during a submission keeps what it needs, so the entries a table needed
    /// before the summary still count afterwards (#15).
    #[test]
    fn a_summary_taken_during_a_submission_keeps_what_it_needs() {
        let mut c = Counts::default();
        c.needs().ranges.entry(0x1000).or_default().push((12, 28));
        let window = c.take_window();
        assert!(window.needs.is_none());
        let needs = c.needs();
        needs.past.tables += 1;
        needs.past.attempts += 1;
        needs.attempted.push((0x1000, 13));
        c.submitted();
        assert_eq!(c.past, Past { tables: 1, attempts: 1, ..Past::default() });
    }

    /// Off, the hooks keep nothing (#15).
    #[test]
    fn the_hooks_keep_nothing_with_the_trace_off() {
        if on() {
            return; // the switch is set for the whole test process
        }
        let submission = Submission;
        needed(0x1000, (0, 16));
        past_bound(0x1000, 14, &[2]);
        heap_reads(Some(0x1000), None);
        // Asked before the submission ends, which would drop what it held.
        assert!(!needs_held());
        drop(submission);
        assert!(!needs_held());
    }

    #[test]
    fn a_summary_taken_during_a_submission_keeps_its_tables() {
        let mut c = Counts::default();
        c.add(0x1000, 16, &bytes(2));
        c.table(0x1000, 0, (0, 16), &bytes(2), false);
        let window = c.take_window();
        assert_eq!((window.causes.total(), window.repeats[0].tables), (2, 0));
        // The same submission checks the table again: still a repeat, and its changes so far
        // still count towards the most in one submission.
        c.add(0x1000, 16, &bytes(1));
        c.table(0x1000, 0, (0, 16), &bytes(1), false);
        c.submitted();
        assert_eq!((c.repeats[0].tables, c.repeats[0].records), (1, 1));
        assert_eq!((c.causes.total(), c.most), (1, 3));
    }
}
