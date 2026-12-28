//! Textures a draw takes from the resource heap at indices in its constants or material buffers
//! (`BAREMETAL_BAKE_SOURCES`, on unless `0`; `docs/outfit-notes.md`, `docs/native-host-2.md`,
//! #230). Both the decoration bakes (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`) and world
//! G-buffer / ped material passes (`111c1918f26146c4`, `a30d2697f0a0f0b7`, character skin/cloth)
//! load texture views from the shader-visible resource heap at 32-bit indices stored in root
//! constants, root constant buffers, bound-table constant buffers (`t1.*`, `t2.*`), or small
//! bound-table parameter SRV buffers (`sbuf1.1`, `sbuf1.3`), outside any bound descriptor table
//! range. Because `remirror_tables` and `keep_named` only visit bound table spans, such bindless
//! entries can otherwise be cleared to null by `BAREMETAL_COVERED_CLEAR`, left unmirrored after a
//! raw CPU byte copy into the descriptor heap, or left pointing at a stale resource version.
//!
//! Guess (marked, not console behaviour): before each submission syncs its textures
//! ([`Title::keep_heap_draw_sources`]), every 32-bit word of a heap-reading draw's root constants,
//! the first [`CBV_BYTES`] of its `View::Cbv` root constant buffers and bound-table constant
//! buffers, and any read-only `StageHeapElem::Table` SRV parameter buffer up to [`CBV_BYTES`]
//! bytes is treated as a candidate heap index. Words naming a texture record in the draw's
//! bound resource heap are checked once per submission: a missing or stale entry (covered,
//! evicted, never mirrored, or out-of-date record/resource stamp) has its texture realized and its
//! heap slot mirrored, and any unloaded sampled texture is queued in `Title::unloaded` so the
//! submission uploads its texels before encoding the draw. Named textures count as read
//! ([`Title::heap_read`]) for [`super::HEAP_READ_KEEP`] submissions so neither covered-clear nor
//! the texture budget gives them up meanwhile.
//!
//! Compute dispatches whose shader indexes the heap are scanned the same way from their compute
//! root parameters (#696): with `BAREMETAL_COLD_HEAP_EVICT` the budget clears entries that only a
//! dispatch may read. Their indices are made after the draws', so [`BAKE_DISPATCH`] counts the
//! entries no draw named.

use crate::descriptor::View;
use crate::native::host::DescriptorBackend;
use crate::native::list::{
    Binding, Cmd, NativeHeap, NativeList, Root, StageHeapElem, StageTextureIndex, TEXTURE_INDEX_SLOTS,
};
use crate::native::memory::{PoolTable, PoolTlb};
use crate::native::title::Title;
use baremetal_backend::resources::{GraphicsBackend, HeapKind, PresentBackend};
use baremetal_core::fast_hash::{HashMap, HashSet};
use baremetal_metal::frame_time::{self as ft, Metric};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::OnceLock;

#[path = "bake_read.rs"]
mod bake_read;
pub(crate) use bake_read::*;

/// Maximum bytes of a constant buffer scanned for candidate indices.
pub(super) const CBV_BYTES: usize = 4096;
/// Maximum bytes of a fragment-stage parameter SRV buffer (`sbuf1.1` = 68 B, `sbuf1.3` = 288 B)
/// scanned for candidate indices; skips larger geometry/instance buffers.
pub(super) const SBUF_BYTES: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FastMode {
    Off,
    On,
    Verify,
}

impl FastMode {
    /// The switch's value, else its registry default (`1`).
    fn read(switch: &baremetal_core::switches::Switch) -> Self {
        Self::from_value(&switch.value())
    }

    fn from_value(value: &str) -> Self {
        match value {
            "1" => Self::On,
            "verify" => Self::Verify,
            _ => Self::Off,
        }
    }
}

pub(crate) fn scan_fast_mode() -> FastMode {
    static MODE: std::sync::OnceLock<FastMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| FastMode::read(&baremetal_core::switches::BAKE_SCAN_FAST))
}

pub(crate) fn ensure_fast_mode() -> FastMode {
    static MODE: std::sync::OnceLock<FastMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| FastMode::read(&baremetal_core::switches::ENSURE_FAST))
}

#[derive(Clone, Copy, Default)]
pub(crate) enum EnsureFastSlot {
    #[default]
    Empty,
    /// Valid while `record` matches title memory, `images.of[index] == Some(key)`,
    /// `mirrored[index].carries(&record, key, version)`, and `(rv_epoch == rv_epoch_now ||
    /// resource_versions[key] == version)`. When `images_ver == images.of.version()`,
    /// `mirrored_ver == host.image_mirrored_version()`, `rv_epoch == rv_epoch_now`, and
    /// `mirrored.contains_key(&index)`, neither `images.of`, any image mirror stamp, nor
    /// `resource_versions` has mutated since this slot was verified, enabling a single O(1)
    /// flat check with zero ABA risk even across thousands of buffer-only mirrors.
    Texture { record: [u8; 12], key: usize, version: u64, rv_epoch: u64, images_ver: u64, mirrored_ver: u64 },
    /// Immutable non-texture record (`Constant`, `Unordered`, non-texture `Placed`, `Sampler`).
    NonTextureRecord { record: [u8; 12] },
    /// Live `View::Shader(r, _)` that is a registered non-texture buffer resource at `object_epoch`.
    NonTextureObj { record: [u8; 12], object_epoch: u64 },
}

const EMPTY_ENSURE_KEY: usize = usize::MAX;
const ENSURE_FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Clone, Copy)]
struct EnsureMapEntry {
    key: usize,
    slot: EnsureFastSlot,
}

impl Default for EnsureMapEntry {
    #[inline]
    fn default() -> Self {
        Self {
            key: EMPTY_ENSURE_KEY,
            slot: EnsureFastSlot::Empty,
        }
    }
}

/// Compact L2-resident Fibonacci-hashed slot memo (`EMPTY_ENSURE_KEY` sentinel, Knuth Algorithm R
/// backward-shift deletion, zero tombstones, 1-bit presence bitset for O(1) miss fast-exit)
/// replacing an 800k-slot (~44 MiB) dense `Vec`.
#[derive(Default)]
pub(crate) struct EnsureSlotMap {
    heap_count: usize,
    entries: Vec<EnsureMapEntry>,
    occupied: usize,
    shift: u32,
    occupied_bits: Vec<u64>,
}

impl EnsureSlotMap {
    #[inline(always)]
    fn fib_index(key: usize, shift: u32) -> usize {
        ((key as u64).wrapping_mul(ENSURE_FIB_MULT) >> shift) as usize
    }

    #[inline(always)]
    fn bit_present(&self, index: usize) -> bool {
        let word = index >> 6;
        self.occupied_bits
            .get(word)
            .is_some_and(|&w| (w & (1u64 << (index & 63))) != 0)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.occupied != 0 {
            self.entries.fill(EnsureMapEntry::default());
            self.occupied_bits.fill(0);
            self.occupied = 0;
        }
    }

    #[inline]
    pub(crate) fn ensure_count(&mut self, count: usize) {
        if self.heap_count != count {
            self.clear();
            self.heap_count = count;
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.heap_count
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.entries.is_empty() {
            256
        } else {
            self.entries.len() * 2
        };
        let old = std::mem::replace(&mut self.entries, vec![EnsureMapEntry::default(); new_cap]);
        self.shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        for e in old {
            if e.key != EMPTY_ENSURE_KEY {
                let mut i = Self::fib_index(e.key, self.shift);
                while self.entries[i].key != EMPTY_ENSURE_KEY {
                    i = (i + 1) & mask;
                }
                self.entries[i] = e;
            }
        }
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> EnsureFastSlot {
        if self.occupied == 0 || !self.bit_present(index) {
            return EnsureFastSlot::Empty;
        }
        let mask = self.entries.len() - 1;
        let mut i = Self::fib_index(index, self.shift);
        loop {
            // SAFETY: `i <= mask < self.entries.len()` when `self.occupied > 0`.
            let e = unsafe { *self.entries.get_unchecked(i) };
            if e.key == EMPTY_ENSURE_KEY {
                return EnsureFastSlot::Empty;
            }
            if e.key == index {
                return e.slot;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut EnsureFastSlot> {
        if self.occupied == 0 || !self.bit_present(index) {
            return None;
        }
        let mask = self.entries.len() - 1;
        let mut i = Self::fib_index(index, self.shift);
        loop {
            // SAFETY: `i <= mask < self.entries.len()` when `self.occupied > 0`.
            let k = unsafe { self.entries.get_unchecked(i).key };
            if k == EMPTY_ENSURE_KEY {
                return None;
            }
            if k == index {
                // SAFETY: `i <= mask < self.entries.len()`.
                return Some(unsafe { &mut self.entries.get_unchecked_mut(i).slot });
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, index: usize) {
        if self.occupied == 0 || !self.bit_present(index) {
            return;
        }
        let mask = self.entries.len() - 1;
        let mut i = Self::fib_index(index, self.shift);
        loop {
            // SAFETY: `i <= mask < self.entries.len()`.
            let k = unsafe { self.entries.get_unchecked(i).key };
            if k == EMPTY_ENSURE_KEY {
                return;
            }
            if k == index {
                break;
            }
            i = (i + 1) & mask;
        }
        let mut hole = i;
        let mut curr = (hole + 1) & mask;
        loop {
            // SAFETY: `curr <= mask < self.entries.len()`.
            let e = unsafe { *self.entries.get_unchecked(curr) };
            if e.key == EMPTY_ENSURE_KEY {
                break;
            }
            let home = Self::fib_index(e.key, self.shift);
            if (hole.wrapping_sub(home) & mask) < (curr.wrapping_sub(home) & mask) {
                // SAFETY: `hole <= mask < self.entries.len()`.
                unsafe {
                    *self.entries.get_unchecked_mut(hole) = e;
                }
                hole = curr;
            }
            curr = (curr + 1) & mask;
        }
        // SAFETY: `hole <= mask < self.entries.len()`.
        unsafe {
            *self.entries.get_unchecked_mut(hole) = EnsureMapEntry::default();
        }
        let word = index >> 6;
        // SAFETY: `bit_present(index)` returned `true` above so `word < self.occupied_bits.len()`.
        unsafe {
            *self.occupied_bits.get_unchecked_mut(word) &= !(1u64 << (index & 63));
        }
        self.occupied -= 1;
    }

    #[inline]
    pub(crate) fn set(&mut self, index: usize, slot: EnsureFastSlot) {
        if matches!(slot, EnsureFastSlot::Empty) {
            self.remove(index);
            return;
        }
        debug_assert!(index != EMPTY_ENSURE_KEY);
        if self.entries.is_empty() || (self.occupied + 1) * 10 >= self.entries.len() * 7 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let mut i = Self::fib_index(index, self.shift);
        loop {
            // SAFETY: `i <= mask < self.entries.len()`.
            let e = unsafe { self.entries.get_unchecked_mut(i) };
            if e.key == EMPTY_ENSURE_KEY {
                *e = EnsureMapEntry { key: index, slot };
                self.occupied += 1;
                let word = index >> 6;
                if word >= self.occupied_bits.len() {
                    self.occupied_bits.resize(word + 1, 0);
                }
                // SAFETY: `word < self.occupied_bits.len()` after the resize check above.
                unsafe {
                    *self.occupied_bits.get_unchecked_mut(word) |= 1u64 << (index & 63);
                }
                return;
            }
            if e.key == index {
                e.slot = slot;
                debug_assert!(self.bit_present(index));
                return;
            }
            i = (i + 1) & mask;
        }
    }
}

pub(crate) enum RootRef<'a, B: GraphicsBackend> {
    Constants(&'a [u32]),
    View(u64),
    Table(&'a Rc<NativeHeap<B>>, usize),
}

impl<'a, B: GraphicsBackend> Clone for RootRef<'a, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, B: GraphicsBackend> Copy for RootRef<'a, B> {}

impl<'a, B: GraphicsBackend> RootRef<'a, B> {
    pub(crate) fn from_root(r: &'a Root<B>) -> Self {
        match r {
            Root::Constants(c) => Self::Constants(c),
            Root::View(a) => Self::View(*a),
            Root::Table(h, at) => Self::Table(h, *at),
        }
    }
}

/// Counters: heap-indexed draws looked at, texture entries their words named, of those null or
/// stale at the submission, not yet uploaded before the submission sync, made/mirrored again, and
/// still null after the attempt.
pub(crate) static BAKE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`BAKE`] for heap-indexing compute dispatches: the entries their words name that no draw of
/// the same submission named first.
pub(crate) static BAKE_DISPATCH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Rate-limit counters for genuine bake `WARN` logs (failures and budget/covered revivals),
/// indexed by `usize::from(work == Work::Dispatches)`. Separated from `BAKE[2]` / `BAKE_DISPATCH[2]`
/// so routine first-sight bindless mirrors (`mir=none` / `mir=rec_stale` with `shown_now=true`,
/// `!covered && !evicted`) never flood warnings or starve real `still_null` warnings.
static BAKE_WARN_FAIL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BAKE_WARN_REVIVAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Heap slots a bake ensure hid because the named texture still needs its first upload
/// (`uploads == 0`). Counter for the bake-race hole: a draw must not sample that slot until
/// sync uploads and `remirror_shown` restore it (`BAKE_UNBAKED_HIDDEN`).
pub(crate) static BAKE_UNBAKED_HIDDEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Hide unbaked heap slots before a draw can sample them. Off unless
/// `BAREMETAL_BAKE_HIDE_UNBAKED=1` or `BAREMETAL_UPLOADS_ASYNC=1` (async uploads race encode).
pub(super) fn bake_hide_unbaked() -> bool {
    #[cfg(test)]
    if HIDE_UNBAKED_FORCE.with(|f| f.get()) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Explicit opt-in only. Following BAREMETAL_UPLOADS_ASYNC (which the live launcher sets)
        // turned this on everywhere and measured 23.51 -> 13.09 fps on intro with cpu_union
        // 29.6 -> 50.9 ms (2026-12-28). The black-texture win is unproven at that price, so the
        // path stays off until it is measured against a like-for-like run.
        baremetal_core::env_on("BAREMETAL_BAKE_HIDE_UNBAKED")
    })
}

#[cfg(test)]
thread_local! {
    static HIDE_UNBAKED_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn force_hide_unbaked(on: bool) {
    HIDE_UNBAKED_FORCE.with(|f| f.set(on));
}

/// Whether an unshown bindless slot resolved by `ensure_sources` represents a genuine anomaly
/// (`WARN`) rather than routine first-sight / slot-reuse bindless mirroring (`DEBUG`).
#[inline]
fn should_warn_bake_miss(now: bool, covered: bool, evicted: bool) -> bool {
    !now || covered || evicted
}

/// The heap-indexing work a scan's indices came from, for its counters and logs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Work {
    Draws,
    Dispatches,
}

impl Work {
    fn counters(self) -> &'static [AtomicU64; 6] {
        match self {
            Work::Draws => &BAKE,
            Work::Dispatches => &BAKE_DISPATCH,
        }
    }
}

/// Nanoseconds spent scanning and reviving heap-indexed draw sources.
pub(crate) static BAKE_NS: AtomicU64 = AtomicU64::new(0);

/// `BAREMETAL_BAKE_RESCAN_AGE`: `N` (submissions) or `verify` (32, scanning anyway); unset, `0` or `off` is off.
fn rescan_age() -> Option<(u64, bool)> {
    static AGE: std::sync::OnceLock<Option<(u64, bool)>> = std::sync::OnceLock::new();
    *AGE.get_or_init(|| match std::env::var("BAREMETAL_BAKE_RESCAN_AGE").as_deref() {
        Ok("verify") => Some((32, true)),
        Ok(n) => n.parse().ok().filter(|&n| (1..64).contains(&n)).map(|n| (n, false)),
        Err(_) => None,
    })
}

/// `BAREMETAL_BAKE_HELD_ONCE`: `1` (unset) or `verify` (cached segments are scanned anyway and misses counted); `0` or `off` is off.
pub(crate) fn held_once() -> Option<bool> {
    static ONCE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| match baremetal_core::switches::BAKE_HELD_ONCE.value().as_str() {
        "1" => Some(false),
        "verify" => Some(true),
        _ => None,
    })
}

/// `BAREMETAL_ENSURE_MEMO`: `1` (unset) or `verify` (the full pass runs anyway and the misses are counted); `0` or `off` is off.
fn ensure_memo_mode() -> Option<bool> {
    static MEMO: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *MEMO.get_or_init(|| match baremetal_core::switches::ENSURE_MEMO.value().as_str() {
        "1" => Some(false),
        "verify" => Some(true),
        _ => None,
    })
}

/// What the last full pass over one heap entry left, for `BAREMETAL_ENSURE_MEMO`: the title's
/// record and the texture it showed with the version it was mirrored at (`None`: it names no
/// texture). Invalidated on record, resource version, or mirror changes rather than submission age.
pub(crate) struct EnsureMemo {
    record: [u8; 12],
    shown: Option<(usize, u64)>,
}

/// What [`Title::heap_draw_sources`] found for one batch of candidate indices.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Sources {
    pub textures: usize,
    /// Read only by tests; release builds count it but never read it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub null: usize,
    /// Read only by tests, as `null`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub not_uploaded: usize,
    pub made: usize,
    pub still_null: usize,
    /// Entries a memo answered without the full pass.
    pub memo_hits: usize,
}

/// Whether `b` belongs to a draw whose vertex/mesh or fragment stage indexes the resource heap
/// dynamically (`ps_heap_access.unbounded` remains populated even when `b.ps` was filtered to
/// `None` because the fragment shader has zero user-data dwords and no root views).
pub(crate) fn is_heap_draw(b: &Binding) -> bool {
    b.bake_meta().is_heap_draw
}

pub(crate) fn record_sources() -> bool {
    record_mode() != RecordMode::Off
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordMode {
    Off,
    Check,
    On,
}

pub(crate) fn record_mode() -> RecordMode {
    static RECORD: std::sync::OnceLock<RecordMode> = std::sync::OnceLock::new();
    *RECORD.get_or_init(|| match baremetal_core::switches::TEXTURE_BAKE_RECORD.var().as_deref() {
        Ok("1") => RecordMode::On,
        Ok("check") => RecordMode::Check,
        _ => RecordMode::Off,
    })
}

pub(crate) fn prepare_enabled() -> bool {
    record_sources() && heap_draw_trace_spec().is_none() && super::switch::on(super::switch::BAKE_SOURCES)
}

pub(crate) fn lock_timer() -> baremetal_metal::frame_time::Timer {
    baremetal_metal::frame_time::Timer::new(Metric::HoldBakeScan)
}

pub(crate) fn finish_prepared_sources<B: PresentBackend + DescriptorBackend>(
    title: &mut Title<B>,
    draws: DrawSources,
    dispatches: DrawSources,
    heaps: &std::collections::HashMap<HeapRead, Rc<NativeHeap<B>>, baremetal_core::fast_hash::FxBuildHasher>,
    started: std::time::Instant,
) {
    if draws.is_empty() && dispatches.is_empty() {
        return;
    }
    title.host.begin_mirror_scope();
    for (part, work) in [(draws, Work::Draws), (dispatches, Work::Dispatches)] {
        for (key, (mut indices, pipeline, n)) in part {
            let Some(heap) = heaps.get(&key) else { continue };
            if indices.len() > 1 && !indices.is_sorted() {
                indices.sort_unstable();
            }
            title.ensure_heap_draw_sources(heap, &indices, &pipeline, n, work);
        }
    }
    BAKE_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

pub(super) fn is_root_cbv(b: &Binding, slot: usize) -> bool {
    if slot < 64 {
        (b.bake_meta().root_cbv_mask >> slot) & 1 != 0
    } else {
        let Ok(s) = u8::try_from(slot) else { return false };
        b.views.iter().any(|&(vs, vk)| vs == s && vk == crate::native::list::View::Cbv)
            || b.ps.as_ref().is_some_and(|p| {
                p.views.iter().any(|&(vs, vk)| vs == s && vk == crate::native::list::View::Cbv)
            })
    }
}

fn is_ps_bounded_table_sbuf(b: &Binding, slot: usize, offset: usize) -> bool {
    b.ps_heap_access.as_ref().is_some_and(|a| {
        a.bounded.iter().any(|el| {
            matches!(
                el,
                StageHeapElem::Table { slot: s, offset: o, writes: false }
                    if usize::from(*s) == slot && *o as usize == offset
            )
        })
    })
}

/// [`is_ps_bounded_table_sbuf`] for entry `offset` of a span whose first 64 offsets' answers
/// `mask` holds ([`ps_sbuf_mask_for_slot`] over the span's length): a bit test there, the list of
/// bounded accesses only past it.
pub(super) fn is_sbuf_offset(b: &Binding, slot: usize, offset: usize, mask: u64) -> bool {
    if offset < 64 { mask >> offset & 1 != 0 } else { is_ps_bounded_table_sbuf(b, slot, offset) }
}

pub(super) fn ps_sbuf_mask_for_slot(b: &Binding, slot: usize, max_len: usize) -> u64 {
    if slot < 16 {
        let raw = b.bake_meta().ps_sbuf_masks[slot];
        if max_len >= 64 {
            raw
        } else if max_len == 0 {
            0
        } else {
            raw & ((1u64 << max_len) - 1)
        }
    } else {
        let mut mask = 0u64;
        if let Some(a) = &b.ps_heap_access {
            for el in &a.bounded {
                if let StageHeapElem::Table { slot: s, offset, writes: false } = el
                    && usize::from(*s) == slot
                    && (*offset as usize) < max_len
                    && *offset < 64
                {
                    mask |= 1u64 << *offset;
                }
            }
        }
        mask
    }
}

fn texture_index_address<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
    mut deps: Option<&mut HeldDeps<B>>,
) -> Option<u64> {
    if source.wide && !super::switch::on(super::switch::TABLE_TEXTURE_INDICES_FROM_VIEWS) {
        return None;
    }
    let root = |slot| roots.clone().find_map(|(i, r)| (i == usize::from(slot)).then_some(r));
    // A bound table's buffer view (a constant buffer one only when `constant`, as a stage may
    // read one as raw words): its title address and size. The record read is a held-once
    // dependency.
    let raw_view = |slot: u8, entry: u32, constant: bool, deps: &mut Option<&mut HeldDeps<B>>| {
        let RootRef::Table(table, start) = root(slot)? else { return None };
        if table.kind != HeapKind::Resource {
            return None;
        }
        let entry = start.checked_add(entry as usize)?;
        let record = host.entry_record(table, entry);
        if let Some(d) = deps {
            let dep_rec = dep_record(host, table, entry, record, None, None);
            d.push_record(table, entry, entry + 1, d.hash_mode.records(std::slice::from_ref(&dep_rec)));
        }
        if is_direct_guest(&record) {
            let (address, size, is_cbv) = read_direct_guest_buf(host, table, entry, None)?;
            return (!is_cbv || constant).then_some((address, size));
        }
        // Read in place (#13): `view_buffer` takes no lock of the view table.
        match crate::descriptor::view_records().used(record, table.start, entry as u64, "texture index source").ok()? {
            &View::Constant(address, size) if constant && address != 0 && size != 0 => Some((address, size)),
            view @ (View::Shader(..) | View::Placed(false, ..)) => host.view_buffer(view),
            _ => None,
        }
    };
    let base = match source.base_view {
        None => {
            let RootRef::Constants(words) = root(source.constants)? else { return None };
            *words.get(source.dword as usize)?
        }
        // A dword of another raw view, in title memory (a character's per-figure block, #230).
        Some((slot, entry)) => {
            let (address, size) = raw_view(slot, entry, true, &mut deps)?;
            let at = source.dword.checked_mul(4)?;
            if at.checked_add(4)? > size {
                return None;
            }
            let address = address.checked_add(u64::from(at))?;
            let mut word = [0; 4];
            let read = read_title_bytes(memory, address, &mut word);
            if let Some(d) = deps.as_mut() {
                d.words.push((address, read.then_some(word)));
            }
            if !read {
                return None;
            }
            u32::from_le_bytes(word)
        }
    } & source.mask;
    let (address, size) = raw_view(source.table, source.entry, false, &mut deps)?;
    let offset = base.wrapping_add(source.byte_offset);
    if offset.checked_add(4)? > size {
        return None;
    }
    address.checked_add(u64::from(offset))
}

#[inline]
fn is_direct_guest(record: &[u8; 12]) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::descriptor::is_direct_guest_record(record)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = record;
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecKind {
    EmptyOrOther,
    DirectGuest,
    ViewTicket,
}

#[inline]
fn rec_kind_words(rec: &[u8; 12]) -> RecKind {
    let w0 = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
    let w1 = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
    let w2 = u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
    if (w0 | w1 | w2) == 0 {
        return RecKind::EmptyOrOther;
    }
    if w0 != baremetal_backend::guest_descriptor::VIEW_TAG {
        return RecKind::EmptyOrOther;
    }
    #[cfg(target_os = "macos")]
    {
        if w1 == crate::descriptor::DIRECT_GUEST_INDEX || w1 == crate::descriptor::DIRECT_GUEST_UAV_INDEX {
            return RecKind::DirectGuest;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = w1;
    }
    RecKind::ViewTicket
}

/// Decodes a lock-free direct-guest 32-byte resource descriptor slot into `(addr, size, is_cbv)`
/// via `descriptor::direct_guest_view` without acquiring the global view table lock.
#[inline]
fn read_direct_guest_buf<B: DescriptorBackend>(
    host: &crate::native::host::NativeHost<B>,
    heap: &NativeHeap<B>,
    entry: usize,
    readable: Option<bool>,
) -> Option<(u64, u32, bool)> {
    #[cfg(target_os = "macos")]
    {
        if heap.kind != HeapKind::Resource || entry >= heap.count {
            return None;
        }
        let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
        let handle = heap.start.checked_add(entry as u64 * step)?;
        if handle == 0 {
            return None;
        }
        let mut slot = [0u8; 32];
        let is_readable = readable.unwrap_or_else(|| host.records_readable_heap(heap));
        if is_readable {
            let ptr = handle as *const u8;
            // Pair Acquire fence between header and payload reads with Release fence in
            // `descriptor::try_record_direct_guest_in` so ARM64 never observes a torn pair.
            // SAFETY: `is_readable` guarantees the full 32-byte resource heap slot is mapped.
            let head = unsafe { crate::native::host::read_volatile_16(ptr) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            // SAFETY: bytes 16..32 lie in the same 32-byte resource descriptor slot.
            let tail = unsafe { crate::native::host::read_volatile_16(ptr.add(16)) };
            slot[..16].copy_from_slice(&head);
            slot[16..].copy_from_slice(&tail);
        } else if !crate::native::safe_read(handle as *const u8, &mut slot) {
            return None;
        }
        let View::DirectBuffer(v, false) = crate::descriptor::direct_guest_view(&slot)? else {
            return None;
        };
        let (addr, size, _) = baremetal_backend::guest_descriptor::vsharp_range(v);
        let is_cbv = v[3] == baremetal_backend::guest_descriptor::CONSTANT_DWORD3;
        (addr != 0 && size != 0).then_some((addr, size as u32, is_cbv))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (host, heap, entry, readable);
        None
    }
}

/// Returns the 12-byte fingerprint record hashed by `HeldDeps::records`. For lock-free
/// direct-guest slots (which share the sentinel bytes 4..8; 8..12 hash the V#), substitutes the 4-byte FNV
/// check word at bytes 12..16 into bytes 4..8 so in-place buffer view overwrites invalidate
/// held scans. Non-direct-guest records are returned unchanged with no extra reads.
#[inline]
fn dep_record<B: DescriptorBackend>(
    host: &crate::native::host::NativeHost<B>,
    heap: &NativeHeap<B>,
    entry: usize,
    rec: [u8; 12],
    head_check: Option<u32>,
    readable: Option<bool>,
) -> [u8; 12] {
    if !is_direct_guest(&rec) {
        return rec;
    }
    #[cfg(target_os = "macos")]
    {
        let check = if let Some(c) = head_check {
            c
        } else if heap.kind == HeapKind::Resource && entry < heap.count {
            let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
            if let Some(handle) = heap.start.checked_add(entry as u64 * step).filter(|&h| h != 0) {
                let is_readable = readable.unwrap_or_else(|| host.records_readable_heap(heap));
                if is_readable {
                    // SAFETY: `is_readable` covers bytes 0..32 of the resource heap slot.
                    u32::from_le(unsafe { ((handle + 12) as *const u32).read_volatile() })
                } else {
                    let mut b = [0u8; 4];
                    if crate::native::safe_read((handle + 12) as *const u8, &mut b) {
                        u32::from_le_bytes(b)
                    } else {
                        0
                    }
                }
            } else {
                0
            }
        } else {
            0
        };
        let c = check.to_le_bytes();
        [rec[0], rec[1], rec[2], rec[3], c[0], c[1], c[2], c[3], rec[8], rec[9], rec[10], rec[11]]
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (host, heap, entry, head_check, readable);
        rec
    }
}

#[inline]
fn vvie_ticket(rec: &[u8; 12]) -> Option<u64> {
    (u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]])
        == baremetal_backend::guest_descriptor::VIEW_TAG)
        .then(|| u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes")))
}

#[inline]
unsafe fn load_vvie_head(handle: u64) -> Option<([u8; 12], u32)> {
    // SAFETY: caller guarantees `handle..handle + 16` is mapped readable in the 32-byte slot.
    let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
    let w0 = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    let w1 = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    let w2 = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
    // Skip empty `[0,0,0]` and non-`VIEW_TAG` before copying `[u8; 12]`.
    if (w0 | w1 | w2) == 0 || w0 != baremetal_backend::guest_descriptor::VIEW_TAG {
        return None;
    }
    let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    let mut rec = [0u8; 12];
    rec[0..4].copy_from_slice(&w0.to_le_bytes());
    rec[4..8].copy_from_slice(&w1.to_le_bytes());
    rec[8..12].copy_from_slice(&w2.to_le_bytes());
    Some((rec, check))
}

#[inline]
fn guest_buffer_readable(record_id: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    { record_id[..4] != crate::descriptor::DIRECT_GUEST_UAV_INDEX.to_le_bytes() }
    #[cfg(not(target_os = "macos"))]
    { let _ = record_id; true }
}

#[inline]
unsafe fn decode_guest_buf_body(handle: u64, record_id: &[u8], check: u32, fenced: bool) -> Option<(u64, u64, bool)> {
    if check == 0 || !guest_buffer_readable(record_id) {
        return None;
    }
    if !fenced {
        // Pair Acquire fence with Release fence in `descriptor::try_record_direct_guest_in`.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    }
    // SAFETY: caller guarantees `handle + 16..handle + 32` is mapped readable in the 32-byte resource slot.
    let v = unsafe { crate::native::host::read_volatile_16((handle + 16) as *const u8) };
    if check != baremetal_backend::guest_descriptor::slot_check(record_id, &v) {
        return None;
    }
    let lo = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
    let hi = u32::from_le_bytes([v[4], v[5], v[6], v[7]]);
    let records = u32::from_le_bytes([v[8], v[9], v[10], v[11]]);
    let kind = u32::from_le_bytes([v[12], v[13], v[14], v[15]]);
    let is_cbv = kind == baremetal_backend::guest_descriptor::CONSTANT_DWORD3;
    let unit = if is_cbv {
        16u64
    } else if (kind >> 28) & 3 == 3 {
        1u64
    } else {
        u64::from((hi >> 16) & 0x3fff)
    };
    let addr = (u64::from(hi & 0xffff) << 32) | u64::from(lo);
    let size = u64::from(records) * unit;
    Some((addr, size, is_cbv))
}

#[inline]
unsafe fn decode_guest_buf(handle: u64, record_id: &[u8], check: u32) -> Option<(u64, u64, bool)> {
    // SAFETY: forwarded from caller.
    unsafe { decode_guest_buf_body(handle, record_id, check, false) }
}

/// A decoded guest V# by slot address; the check word stands in for the V# bytes, so a hit
/// skips the second 16-byte load and its checksum.
type GuestBufCache = HashMap<u64, (u32, u64, u64, bool)>;

/// [`decode_guest_buf`] through `cache`.
///
/// # Safety
/// As [`decode_guest_buf`].
#[inline]
unsafe fn decode_guest_buf_cached(cache: &mut GuestBufCache, handle: u64, record_id: &[u8], check: u32) -> Option<(u64, u64, bool)> {
    if guest_buffer_readable(record_id)
        && let Some(&(c, addr, size, cbv)) = cache.get(&handle)
        && c == check
    {
        return Some((addr, size, cbv));
    }
    // SAFETY: forwarded from the caller.
    let (addr, size, cbv) = unsafe { decode_guest_buf(handle, record_id, check) }?;
    cache.insert(handle, (check, addr, size, cbv));
    Some((addr, size, cbv))
}

/// Resolves the invariant base word and target raw buffer view `(table_addr, table_size)` once
/// across all `TEXTURE_INDEX_SLOTS` of `source`.
#[allow(clippy::too_many_arguments)]
fn resolve_texture_index_source<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    map_cache: &mut MapCache,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
    mut deps: Option<&mut HeldDeps<B>>,
    mut seen_dep_records: Option<&mut HashSet<(u64, usize, usize)>>,
    seen_dep_words: Option<&mut HashSet<u64>>,
    mut raw_view_cache: Option<&mut HashMap<(u64, usize, bool), CachedRawView>>,
    mut record_buf_cache: Option<&mut HashMap<u64, CachedViewBuf>>,
    readable_cache_ptr: Option<*const HashMap<u64, bool>>,
    resources_lock: Option<*const std::sync::Mutex<()>>,
) -> Option<(u32, u64, u32)> {
    if source.wide && !super::switch::on(super::switch::TABLE_TEXTURE_INDICES_FROM_VIEWS) {
        return None;
    }
    let root = |slot| roots.clone().find_map(|(i, r)| (i == usize::from(slot)).then_some(r));
    let mut raw_view = |slot: u8, entry: u32, constant: bool, deps: &mut Option<&mut HeldDeps<B>>| {
        let RootRef::Table(table, start) = root(slot)? else { return None };
        if table.kind != HeapKind::Resource {
            return None;
        }
        let entry = start.checked_add(entry as usize)?;
        if let Some(cache) = raw_view_cache.as_deref()
            && let Some(&cached) = cache.get(&(table.start, entry, constant))
        {
            ft::count(Metric::BakeScanRawViewHits, 1);
            if let Some(d) = deps.as_mut()
                && seen_dep_records
                    .as_deref_mut()
                    .is_none_or(|s| s.insert((table.start, entry, entry + 1)))
            {
                d.push_record(table, entry, entry + 1, cached.rec_hash);
            }
            return cached.resolved;
        }
        let step = crate::native::host::NativeHost::<B>::step_bytes(table.kind);
        let is_readable = if let Some(p) = readable_cache_ptr {
            // SAFETY: main thread keeps `readable_cache` live until parallel `helpers::run` joins.
            unsafe { (*p).get(&table.start).copied() }
                .unwrap_or_else(|| crate::native::readable(table.start, table.count as u64 * step))
        } else {
            host.records_readable_heap(table)
        };
        let record = if entry >= table.count {
            [0; 12]
        } else {
            let handle = table.start + entry as u64 * step;
            if is_readable {
                // SAFETY: `is_readable` verified the heap's full range and `entry < table.count`.
                unsafe { crate::native::host::record_loaded(handle) }
            } else {
                crate::native::host::record_at(handle)
            }
        };
        let rec_hash = deps.as_ref().map_or(HeldHash::default(), |d| {
            let dep_rec = dep_record(host, table, entry, record, None, Some(is_readable));
            d.hash_mode.records(std::slice::from_ref(&dep_rec))
        });
        if let Some(d) = deps.as_mut()
            && seen_dep_records
                .as_deref_mut()
                .is_none_or(|s| s.insert((table.start, entry, entry + 1)))
        {
            d.push_record(table, entry, entry + 1, rec_hash);
        }
        if is_direct_guest(&record) {
            let resolved = read_direct_guest_buf(host, table, entry, Some(is_readable))
                .and_then(|(address, size, is_cbv)| (!is_cbv || constant).then_some((address, size)));
            if let Some(cache) = raw_view_cache.as_deref_mut() {
                cache.insert((table.start, entry, constant), CachedRawView { resolved, rec_hash });
            }
            return resolved;
        }
        let Some(ticket) = vvie_ticket(&record) else {
            if let Some(cache) = raw_view_cache.as_deref_mut() {
                cache.insert((table.start, entry, constant), CachedRawView { resolved: None, rec_hash });
            }
            return None;
        };
        if let Some(rcache) = record_buf_cache.as_deref()
            && let Some(&cached) = rcache.get(&ticket)
        {
            ft::count(Metric::BakeScanRawViewHits, 1);
            let res = match cached {
                CachedViewBuf::Constant(address, size) if constant && address != 0 && size != 0 => Some((address, size)),
                CachedViewBuf::Buffer { addr, size, srv: true } if addr != 0 && size != 0 => Some((addr, size)),
                _ => None,
            };
            if let Some(cache) = raw_view_cache.as_deref_mut() {
                cache.insert((table.start, entry, constant), CachedRawView { resolved: res, rec_hash });
            }
            return res;
        }
        let views = crate::descriptor::view_records();
        let Ok(view) = views.used(record, table.start, entry as u64, "texture index source (cached)") else {
            if let Some(cache) = raw_view_cache.as_deref_mut() {
                cache.insert((table.start, entry, constant), CachedRawView { resolved: None, rec_hash });
            }
            return None;
        };
        let (cached_entry, resolved) = match view {
            View::Constant(address, size) if *address != 0 && *size != 0 => (
                CachedViewBuf::Constant(*address, *size),
                constant.then_some((*address, *size)),
            ),
            _ => {
                let _resources_guard = resources_lock.map(|p| {
                    // SAFETY: lock lives until parallel `helpers::run` joins.
                    unsafe { (*p).lock().unwrap_or_else(|e| e.into_inner()) }
                });
                let resources = host.resources_borrow();
                let srv = matches!(view, View::Shader(..) | View::Placed(false, ..));
                match crate::native::host::NativeHost::<B>::view_buffer_with_resources(view, &resources) {
                    Some((addr, size)) => (
                        CachedViewBuf::Buffer { addr, size, srv },
                        srv.then_some((addr, size)),
                    ),
                    None => (CachedViewBuf::Neither, None),
                }
            }
        };
        if let Some(rcache) = record_buf_cache.as_deref_mut() {
            rcache.insert(ticket, cached_entry);
        }
        if let Some(cache) = raw_view_cache.as_deref_mut() {
            cache.insert((table.start, entry, constant), CachedRawView { resolved, rec_hash });
        }
        resolved
    };
    let base = match source.base_view {
        None => {
            let RootRef::Constants(words) = root(source.constants)? else { return None };
            *words.get(source.dword as usize)?
        }
        Some((slot, entry)) => {
            let (address, size) = raw_view(slot, entry, true, &mut deps)?;
            let at = source.dword.checked_mul(4)?;
            if at.checked_add(4)? > size {
                return None;
            }
            let address = address.checked_add(u64::from(at))?;
            let (word, read) = if let Some((_, ptr)) = resolve_linear(memory, map_cache, address, 4) {
                // SAFETY: `ptr..ptr+4` is linearly mapped in this pool for the duration of the scan.
                (unsafe { ptr.cast::<[u8; 4]>().read_volatile() }, true)
            } else {
                let mut word = [0; 4];
                let read = read_title_bytes(memory, address, &mut word);
                (word, read)
            };
            if let Some(d) = deps.as_mut()
                && seen_dep_words.is_none_or(|s| s.insert(address))
            {
                d.words.push((address, read.then_some(word)));
            }
            if !read {
                return None;
            }
            u32::from_le_bytes(word)
        }
    } & source.mask;
    let (table_addr, table_size) = raw_view(source.table, source.entry, false, &mut deps)?;
    Some((base, table_addr, table_size))
}

/// `source` at each material slot inside its view: once, or once per slot when its offset adds
/// a slot stride (#230).
fn texture_index_slots(source: StageTextureIndex) -> impl Iterator<Item = StageTextureIndex> {
    let slots = if source.stride == 0 { 1 } else { TEXTURE_INDEX_SLOTS };
    (0..slots).map(move |slot| StageTextureIndex { byte_offset: source.byte_offset.wrapping_add(slot * source.stride), ..source })
}

/// The title addresses of the index dwords `source` names for a draw, up to the first slot
/// without one.
fn texture_index_addresses<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
) -> impl Iterator<Item = u64> {
    texture_index_slots(source).map_while(move |s| texture_index_address(host, memory, s, roots.clone(), None))
}

pub(super) fn texture_index(word: [u8; 4]) -> usize {
    // The translated handle is (word << 5) >> 5. It discards the five high bits.
    ((u32::from_le_bytes(word) << 5) >> 5) as usize
}

pub(super) fn texture_index_sources(b: &Binding) -> impl Iterator<Item = (&'static str, StageTextureIndex)> + '_ {
    let first = b.texture_indices.iter().map(|&index| ("first", index));
    let pixel = b.ps.iter().flat_map(|p| &p.texture_indices).map(|&index| ("pixel", index));
    first.chain(pixel)
}

/// `(is_dispatch, heap_start, binding_ptr, indirect, root_fp)` — set-union key for native heap draws.
type NativeHeapCmdSig = (bool, u64, usize, Option<u64>, u64);

#[inline]
fn native_root_fp<B: GraphicsBackend>(root: &[Option<Root<B>>]) -> u64 {
    let mut h = 0u64;
    for (i, r) in root.iter().enumerate() {
        h = h
            .rotate_left(5)
            .wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        match r {
            Some(Root::Table(heap, at)) => {
                h ^= heap.start.rotate_left(17) ^ (*at as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            Some(Root::View(a)) => h ^= a.rotate_left(7),
            Some(Root::Constants(c)) => {
                for &w in c.iter() {
                    h = h.rotate_left(3) ^ u64::from(w);
                }
            }
            None => {}
        }
    }
    h
}

#[inline]
fn native_heap_cmd_sig<B: GraphicsBackend>(cmd: &Cmd<B>) -> Option<NativeHeapCmdSig> {
    match cmd {
        Cmd::Draw {
            binding: Some(b),
            root,
            heaps: (Some(heap), _),
            indirect,
            ..
        } if is_heap_draw(b) => Some((
            false,
            heap.start,
            Rc::as_ptr(b) as usize,
            *indirect,
            native_root_fp(root),
        )),
        Cmd::Dispatch {
            pso,
            root,
            heaps: (Some(heap), _),
            indirect,
            ..
        } => {
            let b = pso.binding.as_ref()?;
            if !is_heap_draw(b) {
                return None;
            }
            Some((
                true,
                heap.start,
                (b as *const crate::native::list::Binding) as usize,
                *indirect,
                native_root_fp(root),
            ))
        }
        _ => None,
    }
}

#[inline]
fn native_heap_sig_mru_hit(mru: &[Option<NativeHeapCmdSig>; 8], sig: NativeHeapCmdSig) -> bool {
    mru.iter().any(|e| *e == Some(sig))
}

#[inline]
fn native_heap_sig_mru_note(
    mru: &mut [Option<NativeHeapCmdSig>; 8],
    cursor: &mut u8,
    sig: NativeHeapCmdSig,
) {
    if native_heap_sig_mru_hit(mru, sig) {
        return;
    }
    let i = (*cursor as usize) & 7;
    mru[i] = Some(sig);
    *cursor = cursor.wrapping_add(1);
}

fn table_span_end<B: GraphicsBackend>(b: &Binding, slot: usize, at: usize, th: &NativeHeap<B>) -> usize {
    let max_e = if slot < 16 {
        let cached = b.bake_meta().table_max_entries[slot];
        if cached < u16::MAX {
            usize::from(cached)
        } else {
            b.table_entries
                .iter()
                .chain(b.ps.iter().flat_map(|p| p.table_entries.iter()))
                .filter(|&&(s, _)| usize::from(s) == slot)
                .map(|&(_, n)| n)
                .max()
                .unwrap_or(16)
                .max(16)
        }
    } else {
        b.table_entries
            .iter()
            .chain(b.ps.iter().flat_map(|p| p.table_entries.iter()))
            .filter(|&&(s, _)| usize::from(s) == slot)
            .map(|&(_, n)| n)
            .max()
            .unwrap_or(16)
            .max(16)
    };
    (at + max_e).min(th.count)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn read_title_bytes(memory: &PoolTable, addr: u64, out: &mut [u8]) -> bool {
    #[cfg(test)]
    TEST_READS.with(|reads| reads.set(reads.get() + 1));
    if out.is_empty() || addr == 0 {
        return false;
    }
    if memory
        .with_linear_mapping(addr, out.len() as u64, |_, ptr, _| {
            // SAFETY: `with_linear_mapping` holds `PoolTable::inner` over `PoolInfo::base`, which
            // stays mapped read-write until `let_go_of_pool` after `take_released` under `TITLE`.
            // `[u8; 4]` has alignment 1; volatile reads avoid assuming title stores are absent.
            let (words, tail) = out.as_chunks_mut::<4>();
            for (i, dst) in words.iter_mut().enumerate() {
                *dst = unsafe { ptr.add(i * 4).cast::<[u8; 4]>().read_volatile() };
            }
            let base = words.len() * 4;
            for (j, b) in tail.iter_mut().enumerate() {
                *b = unsafe { ptr.add(base + j).read_volatile() };
            }
        })
        .is_some()
    {
        return true;
    }
    #[cfg(target_os = "macos")]
    let _read = baremetal_metal::frame_time::Timer::counted(
        baremetal_metal::frame_time::Metric::SafeRead,
        baremetal_metal::frame_time::Metric::SafeReads,
    );
    crate::native::safe_read(addr as *const u8, out)
}

/// The candidate heap indices in the words a draw's root parameters give it (sorted, once each):
/// below `count`, the heap's size. `read` fills a buffer from title memory at an address (false:
/// not readable).
#[cfg(test)]
pub(crate) fn candidates<B: GraphicsBackend>(
    root: &[Option<Root<B>>],
    count: usize,
    read: impl Fn(u64, &mut [u8]) -> bool,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut take = |w: u32| {
        if (w as usize) < count {
            out.push(w as usize);
        }
    };
    let mut buf = Vec::new();
    for r in root.iter().flatten() {
        match r {
            Root::Constants(c) => c.iter().copied().for_each(&mut take),
            Root::View(a) if *a != 0 => {
                buf.resize(CBV_BYTES, 0);
                // A buffer near the end of its mapping: the first 256 bytes then.
                let n = if read(*a, &mut buf) {
                    CBV_BYTES
                } else if read(*a, &mut buf[..256]) {
                    256
                } else {
                    0
                };
                buf[..n].as_chunks::<4>().0.iter().for_each(|c| take(u32::from_le_bytes(*c)));
            }
            _ => {}
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

const HASH_MUL: u64 = 0x517c_c1b7_2722_0a95;

fn fold(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(HASH_MUL)
}

fn fold_words(h: u64, bytes: &[u8]) -> u64 {
    bytes.as_chunks::<4>().0.iter().fold(h, |h, c| fold(h, u64::from(u32::from_le_bytes(*c))))
}

fn hash_bytes_wide(bytes: &[u8]) -> u64 {
    let (pairs, tail) = bytes.as_chunks::<8>();
    let h = pairs.iter().fold(0, |h, c| fold(h, u64::from_le_bytes(*c)));
    // Like the scanner, consume whole dwords only. The read length still affects the hash.
    fold(fold_words(h, tail), bytes.len() as u64)
}

#[inline]
fn fold_record(h: u64, r: &[u8; 12]) -> u64 {
    fold_words(h, r)
}

#[inline]
fn fold_record_wide(h: u64, r: &[u8; 12]) -> u64 {
    let (head, tail) = r.split_at(8);
    let head = u64::from_le_bytes(head.try_into().expect("record tag and index"));
    let generation = u32::from_le_bytes(tail.try_into().expect("record generation"));
    // Mix the generation independently of the running hash, leaving one dependent fold per record.
    fold(h, head ^ u64::from(generation).wrapping_mul(0x9e37_79b1_85eb_ca87))
}

#[inline]
fn fold_record_fast(h: u64, r: &[u8; 12]) -> u64 {
    fold_record_wide(h, r)
}

#[inline]
fn hash_ptr_fast(ptr: *const u8, len: usize) -> HeldHash {
    let mut h0 = 0u64;
    let mut h1 = 0u64;
    let mut h2 = 0u64;
    let mut h3 = 0u64;
    let blocks = len / 32;
    if (ptr as usize) & 7 == 0 {
        let p = ptr.cast::<u64>();
        for i in 0..blocks {
            // SAFETY: `ptr..ptr+len` is valid/mapped and 8-byte aligned.
            let base = i * 4;
            let q0 = unsafe { p.add(base).read_volatile() };
            let q1 = unsafe { p.add(base + 1).read_volatile() };
            let q2 = unsafe { p.add(base + 2).read_volatile() };
            let q3 = unsafe { p.add(base + 3).read_volatile() };
            h0 = fold(h0, u64::from_le(q0));
            h1 = fold(h1, u64::from_le(q1));
            h2 = fold(h2, u64::from_le(q2));
            h3 = fold(h3, u64::from_le(q3));
        }
    } else {
        for i in 0..blocks {
            // SAFETY: `ptr..ptr+len` is valid/mapped; `[u8; 8]` has alignment 1.
            let p = unsafe { ptr.add(i * 32) };
            let q0 = unsafe { p.cast::<[u8; 8]>().read_volatile() };
            let q1 = unsafe { p.add(8).cast::<[u8; 8]>().read_volatile() };
            let q2 = unsafe { p.add(16).cast::<[u8; 8]>().read_volatile() };
            let q3 = unsafe { p.add(24).cast::<[u8; 8]>().read_volatile() };
            h0 = fold(h0, u64::from_le_bytes(q0));
            h1 = fold(h1, u64::from_le_bytes(q1));
            h2 = fold(h2, u64::from_le_bytes(q2));
            h3 = fold(h3, u64::from_le_bytes(q3));
        }
    }
    let mut h = fold(fold(h0, h1 ^ 0x9e37_79b9_7f4a_7c15), fold(h2, h3 ^ 0xc2b2_ae3d_27d4_eb4f));
    let mut off = blocks * 32;
    while off + 8 <= len {
        // SAFETY: `off + 8 <= len`.
        let q = unsafe { ptr.add(off).cast::<[u8; 8]>().read_volatile() };
        h = fold(h, u64::from_le_bytes(q));
        off += 8;
    }
    if off + 4 <= len {
        // SAFETY: `off + 4 <= len`.
        let d = unsafe { ptr.add(off).cast::<[u8; 4]>().read_volatile() };
        h = fold(h, u64::from(u32::from_le_bytes(d)));
    }
    HeldHash::new(fold(h, len as u64))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeldHash {
    used: u64,
    wide_in_verify: u64,
}

/// [`Title::scan_held_in`]'s per-submission maps, kept on the title so their capacity is reused.
pub(crate) struct HeldRevalScratch<B: PresentBackend + DescriptorBackend> {
    held: Vec<Rc<NativeList<B>>>,
    hashed: HashMap<(u64, usize, bool), HeldHash>,
    records_hashed: HashMap<(u64, usize, usize), HeldHash>,
    scratch: Vec<u8>,
    readable_heaps: HashMap<u64, bool>,
    reval_tlb: MapCache,
    /// Per-submit `changed_since` memo reused across held segments (avoids `HashMap::default`).
    pool_since: HashMap<u64, Option<Vec<(usize, usize)>>>,
    /// Same-frame warm-key list reused across submits.
    warm_keys: Vec<usize>,
}

impl<B: PresentBackend + DescriptorBackend> Default for HeldRevalScratch<B> {
    fn default() -> Self {
        Self {
            held: Vec::new(),
            hashed: HashMap::default(),
            records_hashed: HashMap::default(),
            scratch: Vec::with_capacity(CBV_BYTES),
            readable_heaps: HashMap::default(),
            reval_tlb: MapCache::default(),
            pool_since: HashMap::default(),
            warm_keys: Vec::with_capacity(8),
        }
    }
}

impl HeldHash {
    fn new(used: u64) -> Self {
        Self { used, wide_in_verify: 0 }
    }
}

/// `BAREMETAL_PARALLEL_HELD_REVAL` (default on; `0` off).
fn parallel_held_reval_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_PARALLEL_HELD_REVAL").as_deref() != Ok("0"))
}

/// Same fold as `held_unchanged`'s readable record path. Caller: `base`/`step`/`at..end` already validated readable.
fn hash_readable_record_span(
    base: *const u8,
    step: u64,
    at: usize,
    end: usize,
    kind_is_resource: bool,
    mode: HeldHashMode,
) -> HeldHash {
    let load_dep = |index: usize| -> [u8; 12] {
        let handle = base as u64 + index as u64 * step;
        // SAFETY: caller validated `base` covers slots `at..end` at stride `step`.
        let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
        let mut r: [u8; 12] = head[..12].try_into().expect("12 bytes");
        if is_direct_guest(&r) && kind_is_resource {
            r[4..8].copy_from_slice(&head[12..16]);
        }
        r
    };
    match mode {
        HeldHashMode::Fast | HeldHashMode::Wide => {
            let mut h = 0u64;
            for index in at..end {
                h = fold_record_wide(h, &load_dep(index));
            }
            HeldHash::new(h)
        }
        HeldHashMode::Legacy => {
            let mut h = 0u64;
            for index in at..end {
                h = fold_record(h, &load_dep(index));
            }
            HeldHash::new(h)
        }
        HeldHashMode::Verify => {
            let mut acc = HeldHash::default();
            for index in at..end {
                acc = fold_record_verify(acc, &load_dep(index));
            }
            acc
        }
    }
}

fn fold_record_verify(h: HeldHash, r: &[u8; 12]) -> HeldHash {
    HeldHash { used: fold_record(h.used, r), wide_in_verify: fold_record_wide(h.wide_in_verify, r) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HeldHashMode {
    #[default]
    Legacy,
    Wide,
    Fast,
    Verify,
}

impl HeldHashMode {
    pub(crate) fn current() -> Self {
        Self::from_switch()
    }

    fn from_switch() -> Self {
        static MODE: std::sync::OnceLock<HeldHashMode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match baremetal_core::switches::BAKE_HELD_WIDE_HASH.var().as_deref() {
            Ok("1") => Self::Wide,
            Ok("verify") => Self::Verify,
            _ if scan_fast_mode() == FastMode::On => Self::Fast,
            _ => Self::Legacy,
        })
    }

    pub(crate) fn bytes(self, bytes: &[u8]) -> HeldHash {
        let legacy = || fold(fold_words(0, bytes), bytes.len() as u64);
        match self {
            Self::Legacy => HeldHash::new(legacy()),
            Self::Wide => HeldHash::new(hash_bytes_wide(bytes)),
            Self::Fast => hash_ptr_fast(bytes.as_ptr(), bytes.len()),
            Self::Verify => HeldHash { used: legacy(), wide_in_verify: hash_bytes_wide(bytes) },
        }
    }

    pub(crate) fn records(self, records: &[[u8; 12]]) -> HeldHash {
        match self {
            Self::Legacy => HeldHash::new(records.iter().fold(0, fold_record)),
            Self::Wide => HeldHash::new(records.iter().fold(0, fold_record_wide)),
            Self::Fast => HeldHash::new(records.iter().fold(0, fold_record_fast)),
            Self::Verify => records.iter().fold(HeldHash::default(), fold_record_verify),
        }
    }

    fn matches(self, before: HeldHash, now: HeldHash, disagreements: Metric) -> bool {
        let same = before.used == now.used;
        if self == Self::Verify && same != (before.wide_in_verify == now.wide_in_verify) {
            ft::count(disagreements, 1);
        }
        same
    }
}

#[cfg(test)]
#[test]
fn held_wide_hash_verify_keeps_the_legacy_decision() {
    // Cancel the first wide fold with the next qword. Legacy still sees a change.
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&1u64.to_le_bytes());
    bytes[8..].copy_from_slice(&fold(0, 1).rotate_left(5).to_le_bytes());
    let before = HeldHashMode::Verify.bytes(&[0; 16]);
    let now = HeldHashMode::Verify.bytes(&bytes);
    assert_eq!(before.wide_in_verify, now.wide_in_verify);
    assert_ne!(before.used, now.used);
    assert!(!HeldHashMode::Verify.matches(before, now, Metric::HeldHashBufferDisagreements));

    // Distinguish an unreadable buffer, a 256-byte fallback, and a full zeroed read.
    let mode = HeldHashMode::Wide;
    assert_ne!(mode.bytes(&[]), mode.bytes(&[0; 256]));
    assert_ne!(mode.bytes(&[0; 256]), mode.bytes(&[0; CBV_BYTES]));
}

#[cfg(test)]
#[test]
fn scan_ptr_words_matches_slice_across_lengths_and_alignments() {
    let count = 128usize;
    let lengths = [0usize, 3, 4, 7, 8, 15, 16, 31, 32, 35, 36, 63, 64, 100, 4096];
    let mut backing = vec![0u8; 4128];
    for len in lengths {
        for align in 0..4usize {
            backing.fill(0);
            let slice = &mut backing[align..align + len];
            // Populate hits across lanes 0..7 plus boundary/out-of-range words (0, count - 1, count).
            let words = len / 4;
            for wi in 0..words {
                let val: u32 = match wi % 11 {
                    0 => 0,
                    1 => 1,
                    2 => (count - 1) as u32,
                    3 => count as u32,
                    4 => (wi as u32 % (count as u32 - 2)) + 2,
                    5 => 0xFFFF_FFFF,
                    6 => (wi as u32 % 13) + 5,
                    _ => u32::MAX / 2,
                };
                slice[wi * 4..(wi + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
            let (mut a_idx, mut a_bits) = (Vec::new(), Vec::new());
            let (mut b_idx, mut b_bits) = (Vec::new(), Vec::new());
            scan_ptr_words(slice.as_ptr(), len, count, &mut a_idx, &mut a_bits);
            scan_slice_words(slice, count, &mut b_idx, &mut b_bits);
            a_idx.sort_unstable();
            b_idx.sort_unstable();
            assert_eq!(a_idx, b_idx, "len={len} align={align}");
            assert_eq!(a_bits, b_bits, "bits len={len} align={align}");
        }
    }
}

#[cfg(test)]
#[test]
fn hash_ptr_fast_and_scan_matches_scalar_across_lengths_and_alignments() {
    let count = 128usize;
    let lengths = [0usize, 3, 4, 7, 8, 15, 16, 31, 32, 35, 36, 63, 64, 100, 4096];
    let mut backing = vec![0u8; 4128];
    for len in lengths {
        for align in 0..4usize {
            backing.fill(0);
            let slice = &mut backing[align..align + len];
            let words = len / 4;
            for wi in 0..words {
                let val: u32 = match wi % 11 {
                    0 => 0,
                    1 => 1,
                    2 => (count - 1) as u32,
                    3 => count as u32,
                    4 => (wi as u32 % (count as u32 - 2)) + 2,
                    5 => 0xFFFF_FFFF,
                    6 => (wi as u32 % 13) + 5,
                    _ => u32::MAX / 2,
                };
                slice[wi * 4..(wi + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
            let (mut a_idx, mut a_bits) = (Vec::new(), Vec::new());
            let (mut b_idx, mut b_bits) = (Vec::new(), Vec::new());
            let h_fused = scan_ptr_words_and_fast_hash(slice.as_ptr(), len, count, &mut a_idx, &mut a_bits);
            let h_hash = hash_ptr_fast(slice.as_ptr(), len);
            let h_mode = HeldHashMode::Fast.bytes(slice);
            scan_slice_words(slice, count, &mut b_idx, &mut b_bits);
            a_idx.sort_unstable();
            b_idx.sort_unstable();
            assert_eq!(a_idx, b_idx, "indices len={len} align={align}");
            assert_eq!(a_bits, b_bits, "bits len={len} align={align}");
            assert_eq!(h_fused, h_hash, "fused vs hash len={len} align={align}");
            assert_eq!(h_fused, h_mode, "fused vs mode len={len} align={align}");
        }
    }
}

/// Reads a buffer the way a scan does (`max_len` bytes, else the first 256 when `fallback_256`),
/// returning the number of bytes read.
fn read_buffer(memory: &PoolTable, buf: &mut Vec<u8>, addr: u64, max_len: usize, fallback_256: bool) -> usize {
    if buf.len() < max_len {
        buf.resize(max_len, 0);
    }
    if read_title_bytes(memory, addr, &mut buf[..max_len]) {
        max_len
    } else if fallback_256 && max_len > 256 && read_title_bytes(memory, addr, &mut buf[..256]) {
        256
    } else {
        0
    }
}

/// Snapshot of `(frame, seg_hash, heap_epoch, textures_epoch)` under which a held segment's
/// cached [`HeapFound`] was both absorbed and cleanly ensured by [`Title::finish_heap_draw_scan`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HeldEnsuredStamp {
    frame: u64,
    seg_hash: u64,
    heap_epoch: u64,
    textures_epoch: u64,
}

#[inline]
fn held_seg_hash(serial: u64, fp: u64) -> u64 {
    fp ^ serial.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn held_found_heap_epoch<B: PresentBackend + DescriptorBackend>(
    found: &HeapFound<B>,
    image_mirrored_ver: u64,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(image_mirrored_ver);
    for (heap, ..) in found {
        mix(heap.start);
        mix(heap.images.borrow().of.version());
    }
    h
}

/// What besides the buffers decides what a held segment's scan finds
/// (`BAREMETAL_BAKE_HELD_ONCE`): the table records it read (heap, first entry, end, hash) and the
/// texture-index words it read (address, the word, `None` if unreadable).
pub(crate) struct HeldDeps<B: PresentBackend + DescriptorBackend> {
    records: Vec<(Rc<NativeHeap<B>>, usize, usize, HeldHash)>,
    /// Deferred raw heap pointers populated on parallel worker threads (no `Rc::clone` off main
    /// thread); upgraded into `records` on the main thread after `helpers::run` joins.
    records_raw: Vec<(*const NativeHeap<B>, usize, usize, HeldHash)>,
    worker_mode: bool,
    words: Vec<(u64, Option<[u8; 4]>)>,
    hash_mode: HeldHashMode,
    /// Pool generation at last scan/revalidation. `Cell` so an unrelated remap can bump it on a
    /// cache hit without `HashMap::get_mut` (same pattern as [`Self::validated_frame`]).
    pool_gen: std::cell::Cell<u64>,
    /// Last presented frame (`crate::frame::current()`) at which this held segment was freshly
    /// scanned or revalidated (`BAREMETAL_HELD_REVAL_ONCE_A_FRAME`, default ON).
    validated_frame: std::cell::Cell<u64>,
    /// Last `(frame, seg_hash, heap_epoch, textures_epoch)` at which this held segment's cached
    /// `HeapFound` was absorbed and cleanly ensured (`finish_heap_draw_scan`).
    ensured: std::cell::Cell<Option<HeldEnsuredStamp>>,
}

impl<B: PresentBackend + DescriptorBackend> HeldDeps<B> {
    fn new(hash_mode: HeldHashMode, pool_gen: u64, validated_frame: u64, worker_mode: bool) -> Self {
        Self {
            records: Vec::new(),
            records_raw: Vec::new(),
            worker_mode,
            words: Vec::new(),
            hash_mode,
            pool_gen: std::cell::Cell::new(pool_gen),
            validated_frame: std::cell::Cell::new(validated_frame),
            ensured: std::cell::Cell::new(None),
        }
    }

    pub(crate) fn from_prepared(
        hash_mode: HeldHashMode,
        pool_gen: u64,
        validated_frame: u64,
        records: Vec<(Rc<NativeHeap<B>>, usize, usize, HeldHash)>,
        words: Vec<(u64, Option<[u8; 4]>)>,
    ) -> Self {
        Self {
            records,
            records_raw: Vec::new(),
            worker_mode: false,
            words,
            hash_mode,
            pool_gen: std::cell::Cell::new(pool_gen),
            validated_frame: std::cell::Cell::new(validated_frame),
            ensured: std::cell::Cell::new(None),
        }
    }

    #[inline]
    fn push_record(&mut self, heap: &Rc<NativeHeap<B>>, at: usize, end: usize, hash: HeldHash) {
        if self.worker_mode {
            self.records_raw.push((Rc::as_ptr(heap), at, end, hash));
        } else {
            self.records.push((heap.clone(), at, end, hash));
        }
    }

    /// Upgrade worker-captured raw heap pointers to `Rc` on the main thread after `helpers::run`.
    fn upgrade_worker_records(&mut self) {
        if !self.records_raw.is_empty() {
            self.records.reserve(self.records_raw.len());
            for (ptr, at, end, hash) in self.records_raw.drain(..) {
                // SAFETY: `ptr` came from `Rc::as_ptr` on a held `NativeList` that stays owned
                // on the main thread until after `helpers::run` joins and this upgrade completes.
                let heap = unsafe {
                    Rc::increment_strong_count(ptr);
                    Rc::from_raw(ptr)
                };
                self.records.push((heap, at, end, hash));
            }
        }
        self.worker_mode = false;
    }
}

/// Same 64 KiB page overlap test as `host.rs::refresh_spans`'s `pool_touched`.
fn pool_range_overlaps_changed(addr: u64, len: u64, changed: &[(usize, usize)]) -> bool {
    const PAGE: u64 = 1 << 16;
    let a = (addr & !(PAGE - 1)) as usize;
    let b = addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1);
    let i = changed.partition_point(|&(_, end)| end <= a);
    changed.get(i).is_some_and(|&(start, _)| start < b as usize)
}

/// Whether any held-segment dependency (buffers, table-record spans, texture-index words) overlaps
/// pool remap ranges from [`PoolTable::changed_since`].
fn held_deps_overlap_pool_changes<B: PresentBackend + DescriptorBackend>(
    bufs: &[BufRec],
    deps: &HeldDeps<B>,
    changed: &[(usize, usize)],
) -> bool {
    if changed.is_empty() {
        return false;
    }
    for b in bufs {
        if pool_range_overlaps_changed(b.addr, b.len as u64, changed) {
            return true;
        }
    }
    for (heap, at, end, _) in &deps.records {
        let step = u64::from(crate::descriptor::increment(u32::from(heap.kind == HeapKind::Sampler)).unwrap_or(32));
        let addr = heap.start.saturating_add((*at as u64).saturating_mul(step));
        let len = ((*end as u64).saturating_sub(*at as u64)).saturating_mul(step);
        if pool_range_overlaps_changed(addr, len, changed) {
            return true;
        }
    }
    for &(addr, _) in &deps.words {
        if pool_range_overlaps_changed(addr, 4, changed) {
            return true;
        }
    }
    false
}

/// `true` when `deps.pool_gen` still matches `pool_gen`, or when it is older but
/// [`PoolTable::changed_since`] shows no overlap with this segment's dependencies (fail-closed on
/// log overflow). `since_cache` dedupes `changed_since` per distinct cached generation.
fn held_pool_gen_ok<B: PresentBackend + DescriptorBackend>(
    memory: &PoolTable,
    bufs: &[BufRec],
    deps: &HeldDeps<B>,
    pool_gen: u64,
    since_cache: &mut HashMap<u64, Option<Vec<(usize, usize)>>>,
) -> bool {
    let cached = deps.pool_gen.get();
    if cached == pool_gen {
        return true;
    }
    if cached > pool_gen {
        return false;
    }
    let changed = since_cache
        .entry(cached)
        .or_insert_with(|| memory.changed_since(cached));
    match changed.as_ref() {
        Some(ranges) => !held_deps_overlap_pool_changes(bufs, deps, ranges),
        None => false,
    }
}

/// `BAREMETAL_HELD_REVAL_ONCE_A_FRAME` (default ON; `0` off): skip re-hashing unchanged held
/// command-list segments across the ~17 intra-frame submissions once validated in the current
/// presented frame (overlapping pool remaps and brand-new held segments still scan immediately;
/// unrelated remaps keep the cache via [`held_pool_gen_ok`]).
pub(in crate::native) fn held_reval_once_a_frame() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_HELD_REVAL_ONCE_A_FRAME").as_deref() != Ok("0"))
}

/// `BAREMETAL_PARALLEL_SYNC_NAMED` (default ON; `0` off): scan submission lists for heap-draw
/// sources across up to 4 helper threads inside `HoldSync`.
pub(in crate::native) fn parallel_sync_named_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_PARALLEL_SYNC_NAMED").as_deref() != Ok("0"))
}

#[inline]
fn native_list_scan_cmd_count<B: PresentBackend + DescriptorBackend>(list: &NativeList<B>) -> usize {
    if list.heap_draw_cmds_synced == list.cmds.len() {
        list.heap_draw_cmds.len()
    } else {
        list.cmds.len()
    }
}

fn warm_native_list_readable<B: PresentBackend + DescriptorBackend>(
    title: &Title<B>,
    list: &NativeList<B>,
    cache: &mut HashMap<u64, bool>,
) {
    let mut note = |heap: &Rc<NativeHeap<B>>| {
        cache
            .entry(heap.start)
            .or_insert_with(|| title.host.records_readable_heap(heap));
    };
    for cmd in &list.cmds {
        match cmd {
            Cmd::Draw {
                heaps: (Some(h), _),
                root,
                ..
            }
            | Cmd::Dispatch {
                heaps: (Some(h), _),
                root,
                ..
            } => {
                note(h);
                for r in root.iter().flatten() {
                    if let Root::Table(th, _) = r {
                        note(th);
                    }
                }
            }
            _ => {}
        }
    }
}

fn push_native_list_scan_chunks<B: PresentBackend + DescriptorBackend>(
    list: &NativeList<B>,
    chunk_size: usize,
    out: &mut Vec<KeepListScanChunk<B>>,
) {
    if list.heap_draw_cmds_synced == list.cmds.len() {
        let n = list.heap_draw_cmds.len();
        if n == 0 {
            return;
        }
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            out.push(KeepListScanChunk::Slice {
                list: list as *const NativeList<B>,
                start,
                end,
            });
            start = end;
        }
    } else if !list.cmds.is_empty() {
        out.push(KeepListScanChunk::Whole(list as *const NativeList<B>));
    }
}

enum KeepListScanChunk<B: PresentBackend + DescriptorBackend> {
    Slice {
        list: *const NativeList<B>,
        start: usize,
        end: usize,
    },
    Whole(*const NativeList<B>),
}
// SAFETY: chunks claimed once; list refs stay live until helpers::run joins + merge.
unsafe impl<B: PresentBackend + DescriptorBackend> Sync for KeepListScanChunk<B> {}
impl<B: PresentBackend + DescriptorBackend> Clone for KeepListScanChunk<B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B: PresentBackend + DescriptorBackend> Copy for KeepListScanChunk<B> {}

/// `fp` with a scan's dependencies besides its buffers folded in (`BAREMETAL_BAKE_RESCAN_AGE`).
pub(crate) fn deps_fp<B: PresentBackend + DescriptorBackend>(fp: u64, deps: &HeldDeps<B>) -> u64 {
    let fp = deps.records.iter().fold(fp, |h, (heap, at, end, hash)| {
        fold(fold(fold(fold(h, heap.start), *at as u64), *end as u64), hash.used)
    });
    deps.words.iter().fold(fp, |h, &(addr, word)| fold(fold(h, addr), word.map_or(u64::MAX, |w| u64::from(u32::from_le_bytes(w)))))
}

/// Deterministic fingerprint for a `PreparedBake`-seeded held segment entry.
pub(crate) fn prepared_seed_fp<B: PresentBackend + DescriptorBackend>(
    bufs: &[BufRec],
    deps: &HeldDeps<B>,
) -> u64 {
    let base = bufs.iter().fold(0u64, |h, b| {
        fold(fold(fold(h, b.addr), b.len as u64), b.hash.used)
    });
    deps_fp(base, deps)
}

/// One validated segment entry captured by `packet_prep::bake` and seeded into `Title::held_scanned`
/// when `Title::submit_with_signals` wraps it in `Rc<NativeList<B>>`.
pub(crate) struct PreparedHeldSeed<B: PresentBackend + DescriptorBackend> {
    pub(crate) expected_cmds: usize,
    pub(crate) found: HeapFound<B>,
    pub(crate) fp: u64,
    pub(crate) bufs: Vec<BufRec>,
    pub(crate) deps: HeldDeps<B>,
}

/// Submission-scoped stash of validated per-segment held seeds handed from `packet_prep::bake::apply`
/// to `Title::submit_with_signals` (cleared on consume or any mismatch).
pub(crate) struct PreparedHeldSeeds<B: PresentBackend + DescriptorBackend> {
    pub(crate) pool_gen: u64,
    pub(crate) entries: Vec<PreparedHeldSeed<B>>,
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn the_age_probe_follows_the_texture_index_words_read() {
    let fp = |word| {
        let mut deps = HeldDeps::<baremetal_metal::metal::Metal>::new(HeldHashMode::Legacy, 0, 0, false);
        deps.words.push((0x10, word));
        deps_fp(0, &deps)
    };
    assert_ne!(fp(Some([1, 0, 0, 0])), fp(Some([2, 0, 0, 0])));
    assert_ne!(fp(Some([0; 4])), fp(None), "an unreadable word is not a zero one");
}

/// A buffer a bound table's record names for the scan: a constant buffer's address and the bytes
/// scanned, or a parameter buffer's view (decoded once the view table is unlocked).
enum TableSource {
    Constant(u64, usize),
    Parameters(View),
    ParametersBuf(u64, u32),
}

#[derive(Clone, Copy)]
enum CachedViewBuf {
    Constant(u64, u32),
    Buffer { addr: u64, size: u32, srv: bool },
    Neither,
}

/// Whether `view`'s buffer-address classification is independent of `host.resources` (`object_epoch`):
/// constants, placed views, samplers, null-resource views, and explicit non-buffer SRVs/UAVs
/// (`desc[1] != 1`, i.e. textures and acceleration structures) can never resolve to a different
/// buffer address when resource registrations change, so they stay in `static_record_buf_cache`.
#[inline]
fn view_buf_cache_is_static(view: &View) -> bool {
    const D3D12_DIMENSION_BUFFER: u32 = 1;
    match view {
        View::Constant(..) | View::Placed(..) | View::Sampler(..) => true,
        View::Shader(0, _) | View::Unordered(0, _, _) => true,
        View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => d[1] != D3D12_DIMENSION_BUFFER,
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct CachedRawView {
    resolved: Option<(u64, u32)>,
    rec_hash: HeldHash,
}

/// What a scan found for each heap and kind of work: the heap, its candidate indices, the
/// pipeline name, the draws or dispatches, and which of the two.
pub(crate) type HeapFound<B> = Vec<(Rc<NativeHeap<B>>, Vec<usize>, Rc<str>, u64, Work)>;

/// Worker-safe raw-pointer mirror of [`HeapFound`]: upgraded on the main thread after join.
type WorkerHeapFound<B> = Vec<(*const NativeHeap<B>, Vec<usize>, *const str, u64, Work)>;

type WorkerFreshResult<B> = (WorkerHeapFound<B>, u64, Vec<BufRec>, HeldDeps<B>);

fn upgrade_worker_found<B: PresentBackend + DescriptorBackend>(
    raw: WorkerHeapFound<B>,
) -> HeapFound<B> {
    let mut out = Vec::with_capacity(raw.len());
    for (heap_ptr, indices, pipe_ptr, n, work) in raw {
        // SAFETY: `heap_ptr` and `pipe_ptr` came from `Rc::as_ptr` on held `NativeList`s that
        // stay alive on the main thread until after `helpers::run` joins and upgrade completes.
        let (heap, pipe) = unsafe {
            Rc::increment_strong_count(heap_ptr);
            Rc::increment_strong_count(pipe_ptr);
            (Rc::from_raw(heap_ptr), Rc::from_raw(pipe_ptr))
        };
        out.push((heap, indices, pipe, n, work));
    }
    out
}

#[inline]
fn push_bit_index(idx: usize, indices: &mut Vec<usize>, seen_bits: &mut Vec<u64>, count: usize) {
    if idx >= count {
        return;
    }
    let need = count.div_ceil(64);
    if seen_bits.len() < need {
        seen_bits.resize(need, 0);
    }
    let word = idx >> 6;
    let mask = 1u64 << (idx & 63);
    if (seen_bits[word] & mask) == 0 {
        seen_bits[word] |= mask;
        indices.push(idx);
    }
}

/// 4,096-entry direct-mapped lock-free software TLB backed by a delta-synced `FlatPageMap`
/// (`PoolTlb`), replacing the 8-entry linear cache for zero-lock VA translation in bake scans.
type MapCache = PoolTlb;

#[inline]
fn resolve_linear(
    memory: &PoolTable,
    cache: &mut MapCache,
    addr: u64,
    len: u64,
) -> Option<(usize, *const u8)> {
    cache.resolve_linear(memory, addr, len)
}

#[inline]
fn scan_ptr_words(ptr: *const u8, len: usize, count: usize, indices: &mut Vec<usize>, seen_bits: &mut Vec<u64>) {
    let limit = (count.min(u32::MAX as usize) as u32).saturating_sub(1);
    if limit == 0 || len < 4 {
        return;
    }
    let need = count.div_ceil(64);
    if seen_bits.len() < need {
        seen_bits.resize(need, 0);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let off = 0usize;
    #[cfg(target_arch = "aarch64")]
    let off = {
        use std::arch::aarch64::{uint8x16_t, vcltq_u32, vdupq_n_u32, vmaxvq_u32, vorrq_u32, vreinterpretq_u32_u8, vsubq_u32};
        // SAFETY: `ptr..ptr+len` is mapped read-write for the scan under `TITLE`;
        // `[u8; 16]` has alignment 1 and little-endian byte order matches `uint8x16_t`.
        unsafe {
            let ones = vdupq_n_u32(1);
            let vlim = vdupq_n_u32(limit);
            let chunks = len / 32;
            let aligned16 = (ptr as usize) & 15 == 0;
            for i in 0..chunks {
                let base = i * 32;
                let (v0, v1, raw0, raw1) = if aligned16 {
                    let q0 = ptr.add(base).cast::<uint8x16_t>().read_volatile();
                    let q1 = ptr.add(base + 16).cast::<uint8x16_t>().read_volatile();
                    (
                        vreinterpretq_u32_u8(q0),
                        vreinterpretq_u32_u8(q1),
                        std::mem::transmute::<uint8x16_t, [u8; 16]>(q0),
                        std::mem::transmute::<uint8x16_t, [u8; 16]>(q1),
                    )
                } else {
                    let r0 = crate::native::host::read_volatile_16(ptr.add(base));
                    let r1 = crate::native::host::read_volatile_16(ptr.add(base + 16));
                    (
                        vreinterpretq_u32_u8(std::mem::transmute::<[u8; 16], uint8x16_t>(r0)),
                        vreinterpretq_u32_u8(std::mem::transmute::<[u8; 16], uint8x16_t>(r1)),
                        r0,
                        r1,
                    )
                };
                // 32-byte zero-skip: constant buffers are mostly zero padding, and 0 is never a
                // candidate index (`0u32.wrapping_sub(1) == u32::MAX >= limit`).
                if vmaxvq_u32(vorrq_u32(v0, v1)) == 0 {
                    continue;
                }
                let m0 = vcltq_u32(vsubq_u32(v0, ones), vlim);
                let m1 = vcltq_u32(vsubq_u32(v1, ones), vlim);
                if vmaxvq_u32(vorrq_u32(m0, m1)) != 0 {
                    for raw in [raw0, raw1] {
                        for c in raw.as_chunks::<4>().0 {
                            let w = u32::from_le_bytes(*c);
                            if w.wrapping_sub(1) < limit {
                                let idx = w as usize;
                                let word = idx >> 6;
                                let mask = 1u64 << (idx & 63);
                                // SAFETY: `w - 1 < limit < count` implies `word < count.div_ceil(64) <= seen_bits.len()`.
                                let bits = seen_bits.get_unchecked_mut(word);
                                if (*bits & mask) == 0 {
                                    *bits |= mask;
                                    indices.push(idx);
                                }
                            }
                        }
                    }
                }
            }
            chunks * 32
        }
    };
    let rem = len - off;
    let pairs = rem / 8;
    for i in 0..pairs {
        // SAFETY: `ptr..ptr+len` stays mapped; `[u8; 8]` has alignment 1.
        let q = unsafe { ptr.add(off + i * 8).cast::<[u8; 8]>().read_volatile() };
        let w0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
        let w1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        if w0.wrapping_sub(1) < limit {
            let idx = w0 as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (seen_bits[word] & mask) == 0 {
                seen_bits[word] |= mask;
                indices.push(idx);
            }
        }
        if w1.wrapping_sub(1) < limit {
            let idx = w1 as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (seen_bits[word] & mask) == 0 {
                seen_bits[word] |= mask;
                indices.push(idx);
            }
        }
    }
    if (rem & 7) >= 4 {
        // SAFETY: `off + pairs * 8 + 4 <= len`.
        let d = unsafe { ptr.add(off + pairs * 8).cast::<[u8; 4]>().read_volatile() };
        let w = u32::from_le_bytes(d);
        if w.wrapping_sub(1) < limit {
            let idx = w as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (seen_bits[word] & mask) == 0 {
                seen_bits[word] |= mask;
                indices.push(idx);
            }
        }
    }
}

#[inline]
fn scan_ptr_words_and_legacy_hash(
    ptr: *const u8,
    len: usize,
    count: usize,
    indices: &mut Vec<usize>,
    seen_bits: &mut Vec<u64>,
) -> HeldHash {
    let limit = (count.min(u32::MAX as usize) as u32).saturating_sub(1);
    let need = count.div_ceil(64);
    if seen_bits.len() < need {
        seen_bits.resize(need, 0);
    }
    let mut h = 0u64;
    let pairs = len / 8;
    for i in 0..pairs {
        // SAFETY: `with_linear_mapping` keeps `len` bytes at `ptr` mapped; `[u8; 8]` has alignment 1.
        let q = unsafe { ptr.add(i * 8).cast::<[u8; 8]>().read_volatile() };
        let w0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
        let w1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        h = fold(h, u64::from(w0));
        h = fold(h, u64::from(w1));
        if limit != 0 {
            if w0.wrapping_sub(1) < limit {
                let idx = w0 as usize;
                let word = idx >> 6;
                let mask = 1u64 << (idx & 63);
                if (seen_bits[word] & mask) == 0 {
                    seen_bits[word] |= mask;
                    indices.push(idx);
                }
            }
            if w1.wrapping_sub(1) < limit {
                let idx = w1 as usize;
                let word = idx >> 6;
                let mask = 1u64 << (idx & 63);
                if (seen_bits[word] & mask) == 0 {
                    seen_bits[word] |= mask;
                    indices.push(idx);
                }
            }
        }
    }
    if (len & 7) >= 4 {
        // SAFETY: `pairs * 8 + 4 <= len`.
        let d = unsafe { ptr.add(pairs * 8).cast::<[u8; 4]>().read_volatile() };
        let w = u32::from_le_bytes(d);
        h = fold(h, u64::from(w));
        if limit != 0 && w.wrapping_sub(1) < limit {
            let idx = w as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (seen_bits[word] & mask) == 0 {
                seen_bits[word] |= mask;
                indices.push(idx);
            }
        }
    }
    HeldHash::new(fold(h, len as u64))
}

#[inline]
fn scan_ptr_words_and_fast_hash(
    ptr: *const u8,
    len: usize,
    count: usize,
    indices: &mut Vec<usize>,
    seen_bits: &mut Vec<u64>,
) -> HeldHash {
    let limit = (count.min(u32::MAX as usize) as u32).saturating_sub(1);
    let need = count.div_ceil(64);
    if limit != 0 && len >= 4 && seen_bits.len() < need {
        seen_bits.resize(need, 0);
    }
    let mut h0 = 0u64;
    let mut h1 = 0u64;
    let mut h2 = 0u64;
    let mut h3 = 0u64;
    let blocks = len / 32;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{uint8x16_t, vcltq_u32, vdupq_n_u32, vmaxvq_u32, vorrq_u32, vreinterpretq_u32_u8, vsubq_u32};
        // SAFETY: `ptr..ptr+len` is mapped read-write; `[u8; 16]` has alignment 1.
        unsafe {
            let ones = vdupq_n_u32(1);
            let vlim = vdupq_n_u32(limit);
            let aligned16 = (ptr as usize) & 15 == 0;
            for i in 0..blocks {
                let base = i * 32;
                let (raw0, raw1) = if aligned16 {
                    let q0 = ptr.add(base).cast::<uint8x16_t>().read_volatile();
                    let q1 = ptr.add(base + 16).cast::<uint8x16_t>().read_volatile();
                    (
                        std::mem::transmute::<uint8x16_t, [u8; 16]>(q0),
                        std::mem::transmute::<uint8x16_t, [u8; 16]>(q1),
                    )
                } else {
                    (
                        crate::native::host::read_volatile_16(ptr.add(base)),
                        crate::native::host::read_volatile_16(ptr.add(base + 16)),
                    )
                };
                let q0 = u64::from_le_bytes(raw0[0..8].try_into().expect("8 bytes"));
                let q1 = u64::from_le_bytes(raw0[8..16].try_into().expect("8 bytes"));
                let q2 = u64::from_le_bytes(raw1[0..8].try_into().expect("8 bytes"));
                let q3 = u64::from_le_bytes(raw1[8..16].try_into().expect("8 bytes"));
                h0 = fold(h0, q0);
                h1 = fold(h1, q1);
                h2 = fold(h2, q2);
                h3 = fold(h3, q3);
                if limit != 0 && (q0 | q1 | q2 | q3) != 0 {
                    let v0 = vreinterpretq_u32_u8(std::mem::transmute::<[u8; 16], uint8x16_t>(raw0));
                    let v1 = vreinterpretq_u32_u8(std::mem::transmute::<[u8; 16], uint8x16_t>(raw1));
                    let m0 = vcltq_u32(vsubq_u32(v0, ones), vlim);
                    let m1 = vcltq_u32(vsubq_u32(v1, ones), vlim);
                    if vmaxvq_u32(vorrq_u32(m0, m1)) != 0 {
                        for raw in [raw0, raw1] {
                            for c in raw.as_chunks::<4>().0 {
                                let w = u32::from_le_bytes(*c);
                                if w.wrapping_sub(1) < limit {
                                    let idx = w as usize;
                                    let word = idx >> 6;
                                    let mask = 1u64 << (idx & 63);
                                    // SAFETY: `w - 1 < limit < count` implies `word < count.div_ceil(64) <= seen_bits.len()`.
                                    let bits = seen_bits.get_unchecked_mut(word);
                                    if (*bits & mask) == 0 {
                                        *bits |= mask;
                                        indices.push(idx);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..blocks {
        let p = unsafe { ptr.add(i * 32) };
        let q0 = unsafe { p.cast::<[u8; 8]>().read_volatile() };
        let q1 = unsafe { p.add(8).cast::<[u8; 8]>().read_volatile() };
        let q2 = unsafe { p.add(16).cast::<[u8; 8]>().read_volatile() };
        let q3 = unsafe { p.add(24).cast::<[u8; 8]>().read_volatile() };
        h0 = fold(h0, u64::from_le_bytes(q0));
        h1 = fold(h1, u64::from_le_bytes(q1));
        h2 = fold(h2, u64::from_le_bytes(q2));
        h3 = fold(h3, u64::from_le_bytes(q3));
        if limit != 0 {
            for q in [q0, q1, q2, q3] {
                for w in [
                    u32::from_le_bytes([q[0], q[1], q[2], q[3]]),
                    u32::from_le_bytes([q[4], q[5], q[6], q[7]]),
                ] {
                    if w.wrapping_sub(1) < limit {
                        push_bit_index(w as usize, indices, seen_bits, count);
                    }
                }
            }
        }
    }
    let mut h = fold(fold(h0, h1 ^ 0x9e37_79b9_7f4a_7c15), fold(h2, h3 ^ 0xc2b2_ae3d_27d4_eb4f));
    let mut off = blocks * 32;
    while off + 8 <= len {
        // SAFETY: `off + 8 <= len`.
        let q = unsafe { ptr.add(off).cast::<[u8; 8]>().read_volatile() };
        h = fold(h, u64::from_le_bytes(q));
        if limit != 0 {
            let w0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
            let w1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            if w0.wrapping_sub(1) < limit {
                push_bit_index(w0 as usize, indices, seen_bits, count);
            }
            if w1.wrapping_sub(1) < limit {
                push_bit_index(w1 as usize, indices, seen_bits, count);
            }
        }
        off += 8;
    }
    if off + 4 <= len {
        // SAFETY: `off + 4 <= len`.
        let d = unsafe { ptr.add(off).cast::<[u8; 4]>().read_volatile() };
        let w = u32::from_le_bytes(d);
        h = fold(h, u64::from(w));
        if limit != 0 && w.wrapping_sub(1) < limit {
            push_bit_index(w as usize, indices, seen_bits, count);
        }
    }
    HeldHash::new(fold(h, len as u64))
}

#[inline]
fn hash_ptr_legacy(ptr: *const u8, len: usize) -> HeldHash {
    let mut h = 0u64;
    let pairs = len / 8;
    for i in 0..pairs {
        // SAFETY: `ptr..ptr+len` is mapped read-write; `[u8; 8]` has alignment 1.
        let q = unsafe { ptr.add(i * 8).cast::<[u8; 8]>().read_volatile() };
        h = fold(h, u64::from(u32::from_le_bytes([q[0], q[1], q[2], q[3]])));
        h = fold(h, u64::from(u32::from_le_bytes([q[4], q[5], q[6], q[7]])));
    }
    if (len & 7) >= 4 {
        // SAFETY: `pairs * 8 + 4 <= len`.
        let d = unsafe { ptr.add(pairs * 8).cast::<[u8; 4]>().read_volatile() };
        h = fold(h, u64::from(u32::from_le_bytes(d)));
    }
    HeldHash::new(fold(h, len as u64))
}

#[cfg(test)]
#[test]
fn hash_ptr_legacy_matches_slice_across_lengths() {
    let mut data = [0u8; 128];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    for len in 0..=64 {
        for align in 0..8 {
            let slice = &data[align..align + len];
            assert_eq!(hash_ptr_legacy(slice.as_ptr(), len), HeldHashMode::Legacy.bytes(slice), "len={len} align={align}");
        }
    }
}

#[inline]
fn scan_slice_words(bytes: &[u8], count: usize, indices: &mut Vec<usize>, seen_bits: &mut Vec<u64>) {
    let limit = (count.min(u32::MAX as usize) as u32).saturating_sub(1);
    if limit == 0 || bytes.len() < 4 {
        return;
    }
    let need = count.div_ceil(64);
    if seen_bits.len() < need {
        seen_bits.resize(need, 0);
    }
    #[inline(always)]
    fn push_word(w: u32, limit: u32, indices: &mut Vec<usize>, seen_bits: &mut [u64]) {
        if w.wrapping_sub(1) < limit {
            let idx = w as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            // SAFETY: `w - 1 < limit < count` implies `word < count.div_ceil(64) <= seen_bits.len()`.
            let bits = unsafe { seen_bits.get_unchecked_mut(word) };
            if (*bits & mask) == 0 {
                *bits |= mask;
                indices.push(idx);
            }
        }
    }
    // 32-byte (4 x u64) zero-skip scan matching Challenge #3: constant buffers are mostly zero padding.
    let (chunks32, rem) = bytes.as_chunks::<32>();
    for chunk in chunks32 {
        let q0 = u64::from_le_bytes(chunk[0..8].try_into().expect("8 bytes"));
        let q1 = u64::from_le_bytes(chunk[8..16].try_into().expect("8 bytes"));
        let q2 = u64::from_le_bytes(chunk[16..24].try_into().expect("8 bytes"));
        let q3 = u64::from_le_bytes(chunk[24..32].try_into().expect("8 bytes"));
        if (q0 | q1 | q2 | q3) == 0 {
            continue;
        }
        push_word(q0 as u32, limit, indices, seen_bits);
        push_word((q0 >> 32) as u32, limit, indices, seen_bits);
        push_word(q1 as u32, limit, indices, seen_bits);
        push_word((q1 >> 32) as u32, limit, indices, seen_bits);
        push_word(q2 as u32, limit, indices, seen_bits);
        push_word((q2 >> 32) as u32, limit, indices, seen_bits);
        push_word(q3 as u32, limit, indices, seen_bits);
        push_word((q3 >> 32) as u32, limit, indices, seen_bits);
    }
    for c in rem.as_chunks::<4>().0 {
        push_word(u32::from_le_bytes(*c), limit, indices, seen_bits);
    }
}

#[derive(Default)]
struct ScannedTableSlots {
    cbv: Vec<u64>,
    sbuf: Vec<u64>,
    touched_cbv: Vec<u32>,
    touched_sbuf: Vec<u32>,
}

#[derive(Default)]
struct TableScanDedup {
    seen_tables: HashSet<(u64, u64, usize, usize, u64)>,
    seen_table_slots: HashMap<(u64, u64), ScannedTableSlots>,
    overflow_cbv: HashMap<((u64, u64), usize), u64>,
    overflow_sbuf: HashMap<((u64, u64), usize), u64>,
}

impl TableScanDedup {
    fn clear_reuse(&mut self) {
        self.seen_tables.clear();
        for slots in self.seen_table_slots.values_mut() {
            slots.clear_reuse();
        }
        self.overflow_cbv.clear();
        self.overflow_sbuf.clear();
    }
}

/// 256 `AtomicU64` words (16,384 descriptor slots = 2 KiB) per lock-free claim chunk.
const ATOMIC_TABLE_CHUNK_SHIFT: usize = 8;
const ATOMIC_TABLE_CHUNK_WORDS: usize = 1 << ATOMIC_TABLE_CHUNK_SHIFT;
const ATOMIC_TABLE_CHUNK_MASK: usize = ATOMIC_TABLE_CHUNK_WORDS - 1;
/// Up to 128 chunks = 2,097,152 slots per table lock-free (higher indices spill to `slow` overflow).
const ATOMIC_TABLE_MAX_CHUNKS: usize = 128;
const ATOMIC_TABLE_MAX_WORDS: usize = ATOMIC_TABLE_MAX_CHUNKS * ATOMIC_TABLE_CHUNK_WORDS;
/// Lock-free append-only slots for the first 16 distinct `(heap_start, table_start)` pairs.
const ATOMIC_FAST_TABLES: usize = 16;

struct AtomicSlotChunk {
    dirty: std::sync::atomic::AtomicBool,
    words: [std::sync::atomic::AtomicU64; ATOMIC_TABLE_CHUNK_WORDS],
}

impl AtomicSlotChunk {
    fn new() -> Self {
        Self {
            dirty: std::sync::atomic::AtomicBool::new(false),
            words: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
        }
    }

    fn clear_if_dirty(&self) {
        if self.dirty.swap(false, std::sync::atomic::Ordering::Relaxed) {
            for w in &self.words {
                w.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

struct AtomicTableSlots {
    key: (u64, u64),
    cbv: [std::sync::atomic::AtomicPtr<AtomicSlotChunk>; ATOMIC_TABLE_MAX_CHUNKS],
    sbuf: [std::sync::atomic::AtomicPtr<AtomicSlotChunk>; ATOMIC_TABLE_MAX_CHUNKS],
}

impl AtomicTableSlots {
    fn new(key: (u64, u64)) -> Self {
        Self {
            key,
            cbv: std::array::from_fn(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut())),
            sbuf: std::array::from_fn(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut())),
        }
    }

    fn clear_reuse(&self) {
        for chunks in [&self.cbv, &self.sbuf] {
            for slot in chunks {
                let ptr = slot.load(std::sync::atomic::Ordering::Acquire);
                if !ptr.is_null() {
                    // SAFETY: chunks are valid until `Drop`; `clear_reuse` runs between submits.
                    unsafe { &*ptr }.clear_if_dirty();
                }
            }
        }
    }

    #[cold]
    fn alloc_chunk(
        slot: &std::sync::atomic::AtomicPtr<AtomicSlotChunk>,
        slow: &std::sync::Mutex<TableScanDedup>,
    ) -> *mut AtomicSlotChunk {
        let _guard = slow.lock().unwrap_or_else(|e| e.into_inner());
        let cur = slot.load(std::sync::atomic::Ordering::Relaxed);
        if !cur.is_null() {
            return cur;
        }
        let raw = Box::into_raw(Box::new(AtomicSlotChunk::new()));
        slot.store(raw, std::sync::atomic::Ordering::Release);
        raw
    }

    #[cold]
    fn claim_word_overflow(
        &self,
        is_sbuf: bool,
        word_idx: usize,
        bits: u64,
        slow: &std::sync::Mutex<TableScanDedup>,
    ) -> u64 {
        let mut guard = slow.lock().unwrap_or_else(|e| e.into_inner());
        let map = if is_sbuf {
            &mut guard.overflow_sbuf
        } else {
            &mut guard.overflow_cbv
        };
        let entry = map.entry((self.key, word_idx)).or_insert(0);
        let prev = *entry;
        let new_bits = bits & !prev;
        *entry = prev | new_bits;
        new_bits
    }

    #[inline]
    fn claim_word(
        &self,
        is_sbuf: bool,
        word_idx: usize,
        bits: u64,
        slow: &std::sync::Mutex<TableScanDedup>,
    ) -> u64 {
        if bits == 0 {
            return 0;
        }
        if word_idx >= ATOMIC_TABLE_MAX_WORDS {
            return self.claim_word_overflow(is_sbuf, word_idx, bits, slow);
        }
        let chunks = if is_sbuf { &self.sbuf } else { &self.cbv };
        let chunk_idx = word_idx >> ATOMIC_TABLE_CHUNK_SHIFT;
        let off = word_idx & ATOMIC_TABLE_CHUNK_MASK;
        let mut ptr = chunks[chunk_idx].load(std::sync::atomic::Ordering::Acquire);
        if ptr.is_null() {
            ptr = Self::alloc_chunk(&chunks[chunk_idx], slow);
        }
        // SAFETY: `ptr` was initialized before its Release store and stays alive until `Drop`.
        let chunk = unsafe { &*ptr };
        // SAFETY: `off = word_idx & ATOMIC_TABLE_CHUNK_MASK < ATOMIC_TABLE_CHUNK_WORDS`.
        let word = unsafe { chunk.words.get_unchecked(off) };
        // Shared L1D read fast-exit avoids contended `fetch_or` when bits are already claimed.
        if (word.load(std::sync::atomic::Ordering::Relaxed) & bits) == bits {
            return 0;
        }
        let prev = word.fetch_or(bits, std::sync::atomic::Ordering::Relaxed);
        let new_bits = bits & !prev;
        if new_bits != 0 && !chunk.dirty.load(std::sync::atomic::Ordering::Relaxed) {
            chunk.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        new_bits
    }

    #[inline]
    fn claim_span(
        &self,
        at: usize,
        end: usize,
        cbv_mask: u64,
        sbuf_mask: u64,
        slow: &std::sync::Mutex<TableScanDedup>,
    ) -> u64 {
        let len = end.saturating_sub(at);
        if len == 0 || len > 64 {
            return u64::MAX;
        }
        let all_mask = (if len == 64 { u64::MAX } else { (1u64 << len) - 1 }) & cbv_mask;
        if all_mask == 0 && sbuf_mask == 0 {
            return 0;
        }
        let w0 = at >> 6;
        let shift = at & 63;
        let mut need = 0u64;
        let lo_bits = all_mask << shift;
        if lo_bits != 0 {
            need |= self.claim_word(false, w0, lo_bits, slow) >> shift;
        }
        if sbuf_mask != 0 {
            let sbuf_lo = sbuf_mask << shift;
            if sbuf_lo != 0 {
                need |= self.claim_word(true, w0, sbuf_lo, slow) >> shift;
            }
        }
        if shift + len > 64 {
            let w1 = w0 + 1;
            let hi_shift = 64 - shift;
            let hi_bits = all_mask >> hi_shift;
            if hi_bits != 0 {
                need |= self.claim_word(false, w1, hi_bits, slow) << hi_shift;
            }
            if sbuf_mask != 0 {
                let sbuf_hi = sbuf_mask >> hi_shift;
                if sbuf_hi != 0 {
                    need |= self.claim_word(true, w1, sbuf_hi, slow) << hi_shift;
                }
            }
        }
        need
    }
}

impl Drop for AtomicTableSlots {
    fn drop(&mut self) {
        for chunks in [&mut self.cbv, &mut self.sbuf] {
            for slot in chunks {
                let ptr = *slot.get_mut();
                if !ptr.is_null() {
                    // SAFETY: allocated by `Box::into_raw` in `alloc_chunk`.
                    unsafe { drop(Box::from_raw(ptr)) };
                }
            }
        }
    }
}

struct SharedTablePart {
    fast: [std::sync::atomic::AtomicPtr<AtomicTableSlots>; ATOMIC_FAST_TABLES],
    fast_len: std::sync::atomic::AtomicUsize,
    slow: std::sync::Mutex<TableScanDedup>,
}

impl Default for SharedTablePart {
    fn default() -> Self {
        Self {
            fast: std::array::from_fn(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut())),
            fast_len: std::sync::atomic::AtomicUsize::new(0),
            slow: std::sync::Mutex::new(TableScanDedup::default()),
        }
    }
}

impl SharedTablePart {
    #[inline]
    fn claim_span(
        &self,
        key: (u64, u64),
        at: usize,
        end: usize,
        cbv_mask: u64,
        sbuf_mask: u64,
    ) -> u64 {
        let len = self.fast_len.load(std::sync::atomic::Ordering::Acquire);
        for i in 0..len {
            let ptr = self.fast[i].load(std::sync::atomic::Ordering::Relaxed);
            // SAFETY: slots `0..len` are non-null, initialized before Release store to `fast_len`,
            // and stay alive until `Drop`.
            let table = unsafe { &*ptr };
            if table.key == key {
                return table.claim_span(at, end, cbv_mask, sbuf_mask, &self.slow);
            }
        }
        self.claim_span_cold(key, at, end, cbv_mask, sbuf_mask)
    }

    #[cold]
    fn claim_span_cold(
        &self,
        key: (u64, u64),
        at: usize,
        end: usize,
        cbv_mask: u64,
        sbuf_mask: u64,
    ) -> u64 {
        let mut guard = self.slow.lock().unwrap_or_else(|e| e.into_inner());
        let len = self.fast_len.load(std::sync::atomic::Ordering::Relaxed);
        for i in 0..len {
            let ptr = self.fast[i].load(std::sync::atomic::Ordering::Relaxed);
            // SAFETY: slots `0..len` are non-null and live until `Drop`.
            let table = unsafe { &*ptr };
            if table.key == key {
                drop(guard);
                return table.claim_span(at, end, cbv_mask, sbuf_mask, &self.slow);
            }
        }
        if len < ATOMIC_FAST_TABLES {
            let raw = Box::into_raw(Box::new(AtomicTableSlots::new(key)));
            self.fast[len].store(raw, std::sync::atomic::Ordering::Relaxed);
            self.fast_len
                .store(len + 1, std::sync::atomic::Ordering::Release);
            drop(guard);
            // SAFETY: `raw` is live until `Drop` and just published via `fast_len`.
            return unsafe { &*raw }.claim_span(at, end, cbv_mask, sbuf_mask, &self.slow);
        }
        guard
            .seen_table_slots
            .entry(key)
            .or_default()
            .claim_span(at, end, cbv_mask, sbuf_mask)
    }

    fn clear_reuse(&self) {
        let mut guard = self.slow.lock().unwrap_or_else(|e| e.into_inner());
        let len = self.fast_len.load(std::sync::atomic::Ordering::Acquire);
        for i in 0..len {
            let ptr = self.fast[i].load(std::sync::atomic::Ordering::Relaxed);
            if !ptr.is_null() {
                // SAFETY: `0..len` pointers are valid until `Drop`; `clear_reuse` runs between submits.
                unsafe { &*ptr }.clear_reuse();
            }
        }
        guard.clear_reuse();
    }
}

impl Drop for SharedTablePart {
    fn drop(&mut self) {
        let len = *self.fast_len.get_mut();
        for i in 0..len {
            let ptr = *self.fast[i].get_mut();
            if !ptr.is_null() {
                // SAFETY: allocated by `Box::into_raw` in `claim_span_cold`.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

/// Submit-scoped CBV claims: 16-shard exact-key sets (lock only on local `seen_buffers` miss).
pub(in crate::native) struct SharedCbvScanDedup {
    shards: [std::sync::Mutex<HashSet<(u64, u64, usize, bool)>>; 16],
}

impl Default for SharedCbvScanDedup {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| std::sync::Mutex::new(HashSet::default())),
        }
    }
}

impl SharedCbvScanDedup {
    #[inline]
    fn shard(heap_start: u64, addr: u64, max_len: usize, is_dispatch: bool) -> usize {
        let mut h = heap_start
            ^ addr.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (max_len as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
            ^ (u64::from(is_dispatch) << 17);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        (h as usize) & 15
    }

    /// Returns `true` if this worker should scan the buffer (first claim across all workers).
    #[inline]
    pub(in crate::native) fn claim(
        &self,
        work: Work,
        heap_start: u64,
        addr: u64,
        max_len: usize,
    ) -> bool {
        let is_dispatch = work == Work::Dispatches;
        let key = (heap_start, addr, max_len, is_dispatch);
        let i = Self::shard(heap_start, addr, max_len, is_dispatch);
        self.shards[i]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key)
    }

    pub(in crate::native) fn clear_reuse(&self) {
        for shard in &self.shards {
            shard.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// Submit-scoped table-span + CBV claims shared by the 6 parallel list-scan workers
/// (draws ≠ dispatches).
#[derive(Default)]
pub(crate) struct SharedTableScanDedup {
    draws: SharedTablePart,
    dispatches: SharedTablePart,
    cbvs: SharedCbvScanDedup,
}

impl SharedTableScanDedup {
    fn part(&self, work: Work) -> &SharedTablePart {
        match work {
            Work::Draws => &self.draws,
            Work::Dispatches => &self.dispatches,
        }
    }

    pub(in crate::native) fn clear_reuse(&self) {
        self.draws.clear_reuse();
        self.dispatches.clear_reuse();
        self.cbvs.clear_reuse();
    }
}

#[inline]
fn claim_table_span(
    shared: Option<*const SharedTableScanDedup>,
    work: Work,
    local: &mut HashMap<(u64, u64), ScannedTableSlots>,
    heap_start: u64,
    table_start: u64,
    at: usize,
    end: usize,
    cbv_mask: u64,
    sbuf_mask: u64,
) -> u64 {
    let key = (heap_start, table_start);
    if let Some(ptr) = shared {
        // SAFETY: submit-scoped SharedTableScanDedup lives until helpers::run joins.
        return unsafe { (*ptr).part(work).claim_span(key, at, end, cbv_mask, sbuf_mask) };
    }
    local
        .entry(key)
        .or_default()
        .claim_span(at, end, cbv_mask, sbuf_mask)
}

/// `(bindless_heap, table_heap, first, end, cbv_mask, sbuf_mask)` — work_kind is the ScanPart.
type ExactTableClaim = (u64, u64, usize, usize, u64, u64);

#[inline]
fn claim_table_span_exact(
    shared: Option<*const SharedTableScanDedup>,
    work: Work,
    local_slots: &mut HashMap<(u64, u64), ScannedTableSlots>,
    local_exact: &mut HashSet<ExactTableClaim>,
    heap_start: u64,
    table_start: u64,
    at: usize,
    end: usize,
    cbv_mask: u64,
    sbuf_mask: u64,
) -> u64 {
    if !local_exact.insert((heap_start, table_start, at, end, cbv_mask, sbuf_mask)) {
        return 0;
    }
    let key = (heap_start, table_start);
    // Local-first: bits this worker already claimed (and scanned) this submit need no shared write.
    let local_need = local_slots
        .entry(key)
        .or_default()
        .claim_span(at, end, cbv_mask, sbuf_mask);
    if local_need == 0 {
        return 0;
    }
    let Some(ptr) = shared else {
        return local_need;
    };
    // SAFETY: submit-scoped SharedTableScanDedup lives until helpers::run joins.
    unsafe {
        (*ptr)
            .part(work)
            .claim_span(key, at, end, local_need, sbuf_mask & local_need)
    }
}

type SeenTableMruKey = (u64, u64, usize, usize, bool);

#[inline]
fn seen_tables_mru_hit(
    mru: &[Option<SeenTableMruKey>; 8],
    mru_sbuf: &[u64; 8],
    key: (u64, u64, usize, usize, u64),
    is_dispatch: bool,
) -> bool {
    let (h, t, at, end, sbuf) = key;
    let want = (h, t, at, end, is_dispatch);
    mru.iter().enumerate().any(|(i, e)| *e == Some(want) && mru_sbuf[i] == sbuf)
}

#[inline]
fn seen_tables_mru_note(
    mru: &mut [Option<SeenTableMruKey>; 8],
    mru_sbuf: &mut [u64; 8],
    cursor: &mut u8,
    key: (u64, u64, usize, usize, u64),
    is_dispatch: bool,
) {
    if seen_tables_mru_hit(mru, mru_sbuf, key, is_dispatch) {
        return;
    }
    let i = (*cursor as usize) & 7;
    let (h, t, at, end, sbuf) = key;
    mru[i] = Some((h, t, at, end, is_dispatch));
    mru_sbuf[i] = sbuf;
    *cursor = cursor.wrapping_add(1);
}

#[inline]
fn insert_seen_table(
    shared: Option<*const SharedTableScanDedup>,
    work: Work,
    local: &mut HashSet<(u64, u64, usize, usize, u64)>,
    mru: &mut [Option<SeenTableMruKey>; 8],
    mru_sbuf: &mut [u64; 8],
    mru_cursor: &mut u8,
    key: (u64, u64, usize, usize, u64),
) -> bool {
    let is_dispatch = work == Work::Dispatches;
    if seen_tables_mru_hit(mru, mru_sbuf, key, is_dispatch) {
        return false;
    }
    if !local.insert(key) {
        seen_tables_mru_note(mru, mru_sbuf, mru_cursor, key, is_dispatch);
        return false;
    }
    seen_tables_mru_note(mru, mru_sbuf, mru_cursor, key, is_dispatch);
    if let Some(ptr) = shared {
        // SAFETY: submit-scoped SharedTableScanDedup lives until helpers::run joins.
        let mut guard = unsafe { (*ptr).part(work).slow.lock().unwrap_or_else(|e| e.into_inner()) };
        return guard.seen_tables.insert(key);
    }
    true
}

/// After a worker-local `seen_buffers` insert: claim the CBV across workers. `true` → scan it.
#[inline]
fn claim_shared_cbv(
    shared: Option<*const SharedTableScanDedup>,
    work: Work,
    heap_start: u64,
    addr: u64,
    max_len: usize,
) -> bool {
    let Some(ptr) = shared else {
        return true;
    };
    // SAFETY: submit-scoped SharedTableScanDedup lives until helpers::run joins.
    unsafe { (*ptr).cbvs.claim(work, heap_start, addr, max_len) }
}

impl ScannedTableSlots {
    fn clear_reuse(&mut self) {
        for &w in &self.touched_cbv {
            if let Some(word) = self.cbv.get_mut(w as usize) {
                *word = 0;
            }
        }
        self.touched_cbv.clear();
        for &w in &self.touched_sbuf {
            if let Some(word) = self.sbuf.get_mut(w as usize) {
                *word = 0;
            }
        }
        self.touched_sbuf.clear();
    }

    /// Claims the `cbv_mask` offsets of up to 64 contiguous table slots `[at, end)` for CBV
    /// scanning plus `sbuf_mask`
    /// offsets for structured-buffer scanning. Returns the bitmask of offsets `k = e - at`
    /// that still need scanning (`0` when every slot in `[at, end)` was already scanned for
    /// both CBVs and any requested `sbuf_mask` offsets).
    #[inline]
    fn claim_span(&mut self, at: usize, end: usize, cbv_mask: u64, sbuf_mask: u64) -> u64 {
        let len = end.saturating_sub(at);
        if len == 0 || len > 64 {
            return u64::MAX;
        }
        let all_mask = (if len == 64 { u64::MAX } else { (1u64 << len) - 1 }) & cbv_mask;
        let need_words = (end + 63) >> 6;
        if self.cbv.len() < need_words {
            self.cbv.resize(need_words, 0);
        }
        if sbuf_mask != 0 && self.sbuf.len() < need_words {
            self.sbuf.resize(need_words, 0);
        }
        let w0 = at >> 6;
        let shift = at & 63;
        let mut need = 0u64;
        // Word 0 covers `min(len, 64 - shift)` slots starting at `at`.
        let lo_bits = all_mask << shift;
        let prev_cbv0 = self.cbv[w0];
        let new_cbv0 = lo_bits & !prev_cbv0;
        if new_cbv0 != 0 {
            if prev_cbv0 == 0 {
                self.touched_cbv.push(w0 as u32);
            }
            self.cbv[w0] = prev_cbv0 | new_cbv0;
            need |= new_cbv0 >> shift;
        }
        if sbuf_mask != 0 {
            let sbuf_lo = sbuf_mask << shift;
            let prev_sb0 = self.sbuf[w0];
            let new_sb0 = sbuf_lo & !prev_sb0;
            if new_sb0 != 0 {
                if prev_sb0 == 0 {
                    self.touched_sbuf.push(w0 as u32);
                }
                self.sbuf[w0] = prev_sb0 | new_sb0;
                need |= new_sb0 >> shift;
            }
        }
        // Word 1 covers any spill across a 64-slot word boundary.
        let spill = shift + len;
        if spill > 64 {
            let w1 = w0 + 1;
            let hi_shift = 64 - shift;
            let hi_bits = all_mask >> hi_shift;
            let prev_cbv1 = self.cbv[w1];
            let new_cbv1 = hi_bits & !prev_cbv1;
            if new_cbv1 != 0 {
                if prev_cbv1 == 0 {
                    self.touched_cbv.push(w1 as u32);
                }
                self.cbv[w1] = prev_cbv1 | new_cbv1;
                need |= new_cbv1 << hi_shift;
            }
            if sbuf_mask != 0 {
                let sbuf_hi = sbuf_mask >> hi_shift;
                let prev_sb1 = self.sbuf[w1];
                let new_sb1 = sbuf_hi & !prev_sb1;
                if new_sb1 != 0 {
                    if prev_sb1 == 0 {
                        self.touched_sbuf.push(w1 as u32);
                    }
                    self.sbuf[w1] = prev_sb1 | new_sb1;
                    need |= new_sb1 << hi_shift;
                }
            }
        }
        need
    }
}

/// Per-heap candidate index accumulator and occupancy bitset, stored inline in a tiny `Vec`
/// (almost always length 1) to avoid per-draw `HashMap` probes and per-submission `Vec` churn.
struct HeapScanSlot<B: PresentBackend + DescriptorBackend> {
    heap_start: u64,
    heap: Option<Rc<NativeHeap<B>>>,
    /// Worker-only: `Rc::as_ptr` until main-thread [`HeapDrawScan::merge_from`] upgrades it.
    heap_raw: Option<*const NativeHeap<B>>,
    indices: Vec<usize>,
    pipeline: Rc<str>,
    /// Worker-only: `Rc::as_ptr` of the pipeline name until main-thread upgrade.
    pipeline_raw: Option<*const str>,
    draws: u64,
    seen_bits: Vec<u64>,
}

impl<B: PresentBackend + DescriptorBackend> HeapScanSlot<B> {
    #[inline]
    fn clear_bits(&mut self) {
        if self.seen_bits.is_empty() {
            return;
        }
        // Empty `indices` (e.g. after `merge_from` drain) must still wipe bits — otherwise the next
        // submit's `push_bit_index` treats stale bits as already-seen and drops real finds.
        if self.indices.is_empty() || self.indices.len() * 4 >= self.seen_bits.len() {
            self.seen_bits.fill(0);
        } else {
            for &idx in &self.indices {
                if let Some(w) = self.seen_bits.get_mut(idx >> 6) {
                    *w = 0;
                }
            }
        }
    }
}

/// What one kind of heap-indexing work named in a scan: the buffers, words, tables and indices
/// seen, and the candidate indices by heap (its first entry's address).
struct ScanPart<B: PresentBackend + DescriptorBackend> {
    last_buffer: Option<(u64, u64, usize)>,
    seen_buffers_inline: Vec<(u64, u64, usize)>,
    seen_buffers: HashSet<(u64, u64, usize)>,
    seen_texture_spans: HashSet<(u64, u64, u32, u32)>,
    seen_texture_words: HashSet<(u64, u64)>,
    seen_tables: HashSet<(u64, u64, usize, usize, u64)>,
    seen_table_claims: HashSet<ExactTableClaim>,
    /// Per-(bindless heap, table heap) slot bitsets so overlapping/subrange tables never rescan slots.
    seen_table_slots: HashMap<(u64, u64), ScannedTableSlots>,
    seen_indices: HashSet<(u64, usize)>,
    heaps: Vec<HeapScanSlot<B>>,
}

impl<B: PresentBackend + DescriptorBackend> Default for ScanPart<B> {
    fn default() -> Self {
        Self {
            last_buffer: None,
            seen_buffers_inline: Vec::with_capacity(32),
            seen_buffers: HashSet::default(),
            seen_texture_spans: HashSet::default(),
            seen_texture_words: HashSet::default(),
            seen_tables: HashSet::default(),
            seen_table_claims: HashSet::default(),
            seen_table_slots: HashMap::default(),
            seen_indices: HashSet::default(),
            heaps: Vec::with_capacity(2),
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> ScanPart<B> {
    #[inline]
    fn slot_index(&mut self, heap: &Rc<NativeHeap<B>>, pipeline: &Rc<str>, fast: bool) -> usize {
        self.slot_index_in(heap, pipeline, fast, false)
    }

    #[inline]
    fn slot_index_in(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        pipeline: &Rc<str>,
        fast: bool,
        worker: bool,
    ) -> usize {
        let heap_start = heap.start;
        let idx = if let Some(pos) = self.heaps.iter().position(|s| s.heap_start == heap_start) {
            pos
        } else {
            self.heaps.push(HeapScanSlot {
                heap_start,
                heap: None,
                heap_raw: None,
                indices: Vec::new(),
                pipeline: if worker {
                    Rc::from("")
                } else {
                    pipeline.clone()
                },
                pipeline_raw: None,
                draws: 0,
                seen_bits: Vec::new(),
            });
            self.heaps.len() - 1
        };
        let slot = &mut self.heaps[idx];
        if slot.heap.is_none() && slot.heap_raw.is_none() {
            if worker {
                // Defer `Rc::clone` to the main thread (`merge_from` / `upgrade_worker_heaps`).
                slot.heap_raw = Some(Rc::as_ptr(heap));
                slot.pipeline_raw = Some(Rc::as_ptr(pipeline));
            } else {
                slot.heap = Some(heap.clone());
                slot.pipeline = pipeline.clone();
            }
            slot.draws = 0;
        }
        if fast {
            let need = heap.count.div_ceil(64);
            if slot.seen_bits.len() < need {
                slot.seen_bits.resize(need, 0);
            }
        }
        idx
    }

    fn clear_reuse(&mut self) {
        self.last_buffer = None;
        self.seen_buffers_inline.clear();
        if !self.seen_buffers.is_empty() {
            self.seen_buffers.clear();
        }
        if !self.seen_texture_spans.is_empty() {
            self.seen_texture_spans.clear();
        }
        self.seen_texture_words.clear();
        self.seen_tables.clear();
        self.seen_table_claims.clear();
        for slots in self.seen_table_slots.values_mut() {
            slots.clear_reuse();
        }
        self.seen_indices.clear();
        if self.heaps.len() > 8 {
            self.heaps.clear();
        } else {
            for slot in &mut self.heaps {
                slot.clear_bits();
                slot.indices.clear();
                slot.heap = None;
                slot.heap_raw = None;
                slot.pipeline_raw = None;
                slot.draws = 0;
            }
        }
    }
}

pub(crate) struct HeapDrawScan<B: PresentBackend + DescriptorBackend> {
    memory: std::sync::Arc<PoolTable>,
    map_cache: MapCache,
    buf: Vec<u8>,
    /// Scratch of a bound table's span: its records and the buffers they name.
    records: Vec<[u8; 12]>,
    vvie_records: Vec<(usize, [u8; 12])>,
    hints_to_scan: Vec<(u64, usize)>,
    hints_misses: Vec<[u8; 12]>,
    raw_view_cache: HashMap<(u64, usize, bool), CachedRawView>,
    static_record_buf_cache: HashMap<u64, CachedViewBuf>,
    record_buf_cache: HashMap<u64, CachedViewBuf>,
    record_buf_cache_epoch: u64,
    guest_buf_cache: GuestBufCache,
    /// `BakeScanFastBufs` counted here and flushed on reuse, not once per buffer.
    fast_bufs: u64,
    seen_dep_records: HashSet<(u64, usize, usize)>,
    seen_dep_words: HashSet<u64>,
    found: Vec<TableSource>,
    draws: ScanPart<B>,
    /// Heap-indexing compute dispatches, kept apart so that the entries only they name are
    /// counted on their own ([`BAKE_DISPATCH`]); made after the draws' (`finish_heap_draw_scan`).
    dispatches: ScanPart<B>,
    /// Hash of every table record and buffer byte the scan read; with `probe_only` the buffers'
    /// words are hashed instead of searched for indices (`BAREMETAL_BAKE_RESCAN_AGE`).
    fp: std::cell::Cell<u64>,
    probe_only: bool,
    pub(in crate::native) fast: bool,
    /// Parallel list-scan worker: no `Rc::clone`, no `Title`/`NativeHeap` `Cell` writes.
    worker: bool,
    /// Owned readable cache (serial / leftover); workers prefer [`Self::readable_cache_ptr`].
    pub(in crate::native) readable_cache: HashMap<u64, bool>,
    /// Worker borrow of the main-thread warm `readable` map (no per-submit `HashMap` clone).
    readable_cache_ptr: Option<*const HashMap<u64, bool>>,
    /// Serializes `host.resources_borrow()` among parallel workers (RefCell is !Sync).
    resources_lock: Option<*const std::sync::Mutex<()>>,
    /// Worker borrow of submit-scoped [`SharedTableScanDedup`] (no per-worker table rescans).
    shared_table_dedup: Option<*const SharedTableScanDedup>,
    prepare_tex_idx: bool,
    has_trace_spec: bool,
    /// With `BAREMETAL_BAKE_HELD_ONCE=verify`: every buffer read, for the miss details.
    bufs: Option<Vec<BufRec>>,
    /// With `bufs`: the records and words read besides.
    deps: Option<HeldDeps<B>>,
    since: Option<std::time::Instant>,
    /// Reused across `ensure_sources_with_fast` Off/Verify calls (avoids per-heap `Vec::new`).
    ensure_misses: Vec<(usize, bool)>,
    ensure_miss_records: Vec<[u8; 12]>,
    /// Held-segment keys absorbed into this scan; stamped with [`HeldEnsuredStamp`] once
    /// [`Title::finish_heap_draw_scan`] ensures them cleanly.
    held_ensured_candidates: Vec<usize>,
    seen_tables_mru: [Option<SeenTableMruKey>; 8],
    seen_tables_mru_sbuf: [u64; 8],
    seen_tables_mru_cursor: u8,
    /// Reused per-submission command-signature dedup across chunks claimed by this scan.
    seen_sigs: HashSet<NativeHeapCmdSig>,
    seen_sigs_mru: [Option<NativeHeapCmdSig>; 8],
    seen_sigs_mru_cursor: u8,
}

/// A buffer a held segment's scan read: where, how big, whether the first 256 bytes stood in for
/// an unreadable whole, what read it, a hash of its bytes, and the pool its memory is in.
#[derive(Clone, Debug)]
pub(crate) struct BufRec {
    addr: u64,
    len: usize,
    fallback: bool,
    hash: HeldHash,
    src: &'static str,
    pool: Option<usize>,
}

impl BufRec {
    pub(crate) fn new(
        addr: u64,
        len: usize,
        fallback: bool,
        hash: HeldHash,
        src: &'static str,
        pool: Option<usize>,
    ) -> Self {
        Self { addr, len, fallback, hash, src, pool }
    }

    pub(crate) fn key(&self) -> (u64, usize, bool) {
        (self.addr, self.len, self.fallback)
    }
}

impl<B: PresentBackend + DescriptorBackend> HeapDrawScan<B> {
    pub(crate) fn new(memory: std::sync::Arc<PoolTable>) -> Self {
        Self::new_fast(memory, false)
    }

    pub(crate) fn new_fast(memory: std::sync::Arc<PoolTable>, fast: bool) -> Self {
        Self::new_fast_in(memory, fast, false, HashMap::default(), None)
    }

    /// Parallel `sync_named` worker scan shell: pointers set later via [`Self::prepare_worker_reuse`].
    pub(in crate::native) fn new_worker(memory: std::sync::Arc<PoolTable>, fast: bool) -> Self {
        Self::new_fast_in(memory, fast, true, HashMap::default(), None)
    }

    fn new_fast_in(
        memory: std::sync::Arc<PoolTable>,
        fast: bool,
        worker: bool,
        readable_cache: HashMap<u64, bool>,
        resources_lock: Option<*const std::sync::Mutex<()>>,
    ) -> Self {
        Self {
            memory,
            map_cache: MapCache::default(),
            buf: Vec::new(),
            records: Vec::new(),
            vvie_records: Vec::new(),
            hints_to_scan: Vec::new(),
            hints_misses: Vec::new(),
            raw_view_cache: HashMap::default(),
            static_record_buf_cache: HashMap::default(),
            record_buf_cache: HashMap::default(),
            record_buf_cache_epoch: crate::resource::object_epoch(),
            guest_buf_cache: HashMap::default(),
            fast_bufs: 0,
            seen_dep_records: HashSet::default(),
            seen_dep_words: HashSet::default(),
            found: Vec::new(),
            draws: ScanPart::default(),
            dispatches: ScanPart::default(),
            fp: std::cell::Cell::new(0),
            probe_only: false,
            fast,
            worker,
            readable_cache,
            readable_cache_ptr: None,
            resources_lock,
            shared_table_dedup: None,
            prepare_tex_idx: super::switch::on(super::switch::TABLE_TEXTURE_INDICES),
            has_trace_spec: heap_draw_trace_spec().is_some(),
            bufs: None,
            deps: None,
            since: None,
            ensure_misses: Vec::new(),
            ensure_miss_records: Vec::new(),
            held_ensured_candidates: Vec::new(),
            seen_tables_mru: [None; 8],
            seen_tables_mru_sbuf: [0; 8],
            seen_tables_mru_cursor: 0,
            seen_sigs: HashSet::default(),
            seen_sigs_mru: [None; 8],
            seen_sigs_mru_cursor: 0,
        }
    }

    /// Clears worker scratch in place (retains HashMap/Vec capacity) and borrows the main-thread
    /// readable cache + shared table-span dedup via raw pointers — no per-submit map clones.
    pub(in crate::native) fn prepare_worker_reuse(
        &mut self,
        memory: std::sync::Arc<PoolTable>,
        fast: bool,
        readable_cache_ptr: *const HashMap<u64, bool>,
        resources_lock: *const std::sync::Mutex<()>,
        shared_table_dedup: *const SharedTableScanDedup,
    ) {
        self.clear_reuse(memory, fast);
        self.worker = true;
        self.readable_cache_ptr = Some(readable_cache_ptr);
        self.resources_lock = Some(resources_lock);
        self.shared_table_dedup = Some(shared_table_dedup);
    }

    /// Like [`Self::prepare_worker_reuse`], but with `shared_table_dedup = None` so independent
    /// per-segment held scans never skip tables claimed by another segment.
    fn prepare_worker_reuse_isolated(
        &mut self,
        memory: std::sync::Arc<PoolTable>,
        fast: bool,
        readable_cache_ptr: *const HashMap<u64, bool>,
        resources_lock: *const std::sync::Mutex<()>,
    ) {
        self.clear_reuse(memory, fast);
        self.worker = true;
        self.readable_cache_ptr = Some(readable_cache_ptr);
        self.resources_lock = Some(resources_lock);
        self.shared_table_dedup = None;
    }

    pub(crate) fn clear_reuse(&mut self, memory: std::sync::Arc<PoolTable>, fast: bool) {
        self.memory = memory;
        // Keep `self.map_cache` (`PoolTlb`) warm across submissions: `PoolTlb::sync` validates
        // `pt_id` + `generation()` in one atomic load and delta-invalidates only changed 64 KiB pages.
        self.buf.clear();
        self.records.clear();
        self.vvie_records.clear();
        self.hints_to_scan.clear();
        self.hints_misses.clear();
        self.raw_view_cache.clear();
        let epoch = crate::resource::object_epoch();
        if self.record_buf_cache_epoch != epoch || self.record_buf_cache.len() > 32_768 {
            self.record_buf_cache.clear();
            self.record_buf_cache_epoch = epoch;
        }
        if self.static_record_buf_cache.len() > 65_536 {
            self.static_record_buf_cache.clear();
        }
        if self.guest_buf_cache.len() > 32_768 {
            self.guest_buf_cache.clear();
        }
        self.flush_counts();
        self.seen_dep_records.clear();
        self.seen_dep_words.clear();
        self.found.clear();
        self.draws.clear_reuse();
        self.dispatches.clear_reuse();
        self.fp.set(0);
        self.probe_only = false;
        self.fast = fast;
        self.worker = false;
        self.readable_cache.clear();
        self.readable_cache_ptr = None;
        self.resources_lock = None;
        self.shared_table_dedup = None;
        self.prepare_tex_idx = super::switch::on(super::switch::TABLE_TEXTURE_INDICES);
        self.has_trace_spec = heap_draw_trace_spec().is_some();
        self.bufs = None;
        self.deps = None;
        self.since = None;
        self.ensure_misses.clear();
        self.ensure_miss_records.clear();
        self.held_ensured_candidates.clear();
        self.seen_tables_mru = [None; 8];
        self.seen_tables_mru_sbuf = [0; 8];
        self.seen_tables_mru_cursor = 0;
        self.seen_sigs.clear();
        self.seen_sigs_mru = [None; 8];
        self.seen_sigs_mru_cursor = 0;
    }

    /// Lightweight reset when taking back a scratch scan that was already cleared on restore.
    pub(crate) fn prepare_reused(&mut self, memory: std::sync::Arc<PoolTable>, fast: bool) {
        self.memory = memory;
        self.fast = fast;
        self.prepare_tex_idx = super::switch::on(super::switch::TABLE_TEXTURE_INDICES);
        self.has_trace_spec = heap_draw_trace_spec().is_some();
        let epoch = crate::resource::object_epoch();
        if self.record_buf_cache_epoch != epoch || self.record_buf_cache.len() > 32_768 {
            self.record_buf_cache.clear();
            self.record_buf_cache_epoch = epoch;
        }
        if self.static_record_buf_cache.len() > 65_536 {
            self.static_record_buf_cache.clear();
        }
        if self.guest_buf_cache.len() > 32_768 {
            self.guest_buf_cache.clear();
        }
    }

    fn flush_counts(&mut self) {
        if self.fast_bufs != 0 {
            ft::count(Metric::BakeScanFastBufs, std::mem::take(&mut self.fast_bufs));
        }
    }

    pub(crate) fn clear_reuse_keep_caches(&mut self) {
        self.flush_counts();
        self.buf.clear();
        self.records.clear();
        self.vvie_records.clear();
        self.hints_to_scan.clear();
        self.hints_misses.clear();
        self.seen_dep_records.clear();
        self.seen_dep_words.clear();
        self.found.clear();
        self.draws.clear_reuse();
        self.dispatches.clear_reuse();
        self.fp.set(0);
        self.probe_only = false;
        self.bufs = None;
        self.deps = None;
        self.since = None;
        self.ensure_misses.clear();
        self.ensure_miss_records.clear();
        self.held_ensured_candidates.clear();
        self.seen_tables_mru = [None; 8];
        self.seen_tables_mru_sbuf = [0; 8];
        self.seen_tables_mru_cursor = 0;
        self.seen_sigs.clear();
        self.seen_sigs_mru = [None; 8];
        self.seen_sigs_mru_cursor = 0;
    }

    pub(crate) fn visit_draw<'a>(
        &mut self,
        title: &Title<B>,
        b: &Binding,
        heap: &Rc<NativeHeap<B>>,
        roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
        draw_record: Option<u64>,
    ) where
        B: 'a,
    {
        self.visit(title, b, heap, roots, draw_record, Work::Draws);
    }

    /// [`Self::visit_draw`] for a compute dispatch: `b` is its pipeline's binding and `roots`
    /// its compute root parameters.
    pub(crate) fn visit_dispatch<'a>(
        &mut self,
        title: &Title<B>,
        b: &Binding,
        heap: &Rc<NativeHeap<B>>,
        roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
        record: Option<u64>,
    ) where
        B: 'a,
    {
        self.visit(title, b, heap, roots, record, Work::Dispatches);
    }

    fn visit<'a>(
        &mut self,
        title: &Title<B>,
        b: &Binding,
        heap: &Rc<NativeHeap<B>>,
        roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
        draw_record: Option<u64>,
        work: Work,
    ) where
        B: 'a,
    {
        if !is_heap_draw(b) {
            return;
        }
        if self.since.is_none() {
            self.since = Some(std::time::Instant::now());
            // Workers must not touch `Title` Cells; main thread begins the scope before join.
            if !self.worker {
                title.host.begin_mirror_scope();
            }
        }
        let worker = self.worker;
        let shared_table_dedup = self.shared_table_dedup;
        let Self {
            memory,
            map_cache,
            buf,
            records,
            vvie_records,
            raw_view_cache,
            static_record_buf_cache,
            record_buf_cache,
            guest_buf_cache,
            fast_bufs,
            seen_dep_records,
            seen_dep_words,
            found,
            draws,
            dispatches,
            fp,
            probe_only,
            fast,
            readable_cache,
            readable_cache_ptr,
            resources_lock,
            prepare_tex_idx,
            has_trace_spec,
            bufs,
            deps,
            seen_tables_mru,
            seen_tables_mru_sbuf,
            seen_tables_mru_cursor,
            ..
        } = self;
        let part = if work == Work::Draws { draws } else { dispatches };
        let probe_only = *probe_only;
        let fast = *fast;
        let prepare = *prepare_tex_idx;
        let count = heap.count;
        let heap_start = heap.start;
        let slot_idx = part.slot_index_in(heap, &b.name, fast, worker);
        part.heaps[slot_idx].draws += 1;
        let records_readable = |host: &crate::native::host::NativeHost<B>, th: &NativeHeap<B>| -> bool {
            if worker {
                let cached = readable_cache_ptr
                    .and_then(|p| {
                        // SAFETY: main thread keeps `readable` live until helpers::run joins.
                        unsafe { (*p).get(&th.start).copied() }
                    })
                    .or_else(|| readable_cache.get(&th.start).copied());
                if let Some(r) = cached {
                    return r;
                }
                let step = crate::native::host::NativeHost::<B>::step_bytes(th.kind);
                crate::native::readable(th.start, th.count as u64 * step)
            } else {
                host.records_readable_heap(th)
            }
        };
        let ScanPart {
            last_buffer,
            seen_buffers_inline,
            seen_buffers,
            seen_texture_spans,
            seen_texture_words,
            seen_tables,
            seen_table_claims,
            seen_table_slots,
            seen_indices,
            heaps,
        } = part;
        let slot_entry = &mut heaps[slot_idx];
        let indices_out = &mut slot_entry.indices;
        let seen_bits = &mut slot_entry.seen_bits;
        let trace = *has_trace_spec
            && heap_draw_trace_spec().is_some_and(|(hashes, _)| {
                hashes.iter().any(|h| b.name.contains(h)) && crate::frame::current().is_multiple_of(17)
            });
        if prepare || trace {
            let has_tex_idx = b.bake_meta().has_tex_idx;
            let _tex_idx_timer = (deps.is_none() && has_tex_idx)
                .then(|| ft::Timer::new(Metric::SyncNamedScanTexIdx));
            if fast && !probe_only && !trace {
                for source in texture_index_sources(b) {
                    let s = source.1;
                    let raw_cache_arg = Some(&mut *raw_view_cache);
                    let seen_rec_arg = deps.is_some().then_some(&mut *seen_dep_records);
                    let seen_word_arg = deps.is_some().then_some(&mut *seen_dep_words);
                    let Some((base, table_addr, table_size)) = resolve_texture_index_source(
                        &title.host,
                        memory,
                        map_cache,
                        s,
                        roots.clone(),
                        deps.as_mut(),
                        seen_rec_arg,
                        seen_word_arg,
                        raw_cache_arg,
                        Some(&mut *record_buf_cache),
                        if worker { *readable_cache_ptr } else { None },
                        *resources_lock,
                    ) else {
                        continue;
                    };
                    let slots = if s.stride == 0 { 1 } else { TEXTURE_INDEX_SLOTS };
                    // Try a single PoolTable linear mapping across all monotonic valid slots first.
                    let mut all_linear = s.stride > 0 && slots > 1;
                    let mut valid_slots = 0u32;
                    let mut prev_off = 0u32;
                    let mut first_off = 0u32;
                    for slot in 0..slots {
                        let offset = base.wrapping_add(s.byte_offset.wrapping_add(slot * s.stride));
                        let Some(end) = offset.checked_add(4) else { break };
                        if end > table_size {
                            break;
                        }
                        if slot == 0 {
                            first_off = offset;
                        } else if offset < prev_off {
                            all_linear = false;
                        }
                        prev_off = offset;
                        valid_slots += 1;
                    }
                    if valid_slots == 0 {
                        continue;
                    }
                    let mapped_hit = if all_linear
                        && valid_slots > 1
                        && let Some(first_addr) = table_addr.checked_add(u64::from(first_off))
                        && let Some(span_len) = prev_off.checked_sub(first_off).and_then(|d| d.checked_add(4))
                    {
                        if deps.is_none()
                            && !seen_texture_spans.insert((heap_start, first_addr, valid_slots, s.stride))
                        {
                            continue;
                        }
                        let mut read_span = |ptr: *const u8| {
                            for slot in 0..valid_slots {
                                let offset = base.wrapping_add(s.byte_offset.wrapping_add(slot * s.stride));
                                let Some(address) = table_addr.checked_add(u64::from(offset)) else { break };
                                if !seen_texture_words.insert((heap_start, address)) {
                                    continue;
                                }
                                let rel = (offset - first_off) as usize;
                                // SAFETY: `rel + 4 <= span_len` inside linear pool mapping.
                                let word = unsafe { ptr.add(rel).cast::<[u8; 4]>().read_volatile() };
                                if let Some(d) = deps.as_mut()
                                    && seen_dep_words.insert(address)
                                {
                                    d.words.push((address, Some(word)));
                                }
                                let index = texture_index(word);
                                push_bit_index(index, indices_out, seen_bits, count);
                            }
                        };
                        if let Some((_, ptr)) = resolve_linear(memory, map_cache, first_addr, u64::from(span_len)) {
                            read_span(ptr);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if mapped_hit {
                        continue;
                    }
                    for slot in 0..valid_slots {
                        let offset = base.wrapping_add(s.byte_offset.wrapping_add(slot * s.stride));
                        let Some(address) = table_addr.checked_add(u64::from(offset)) else { break };
                        if !seen_texture_words.insert((heap_start, address)) {
                            continue;
                        }
                        let mut word = [0; 4];
                        let read = read_title_bytes(memory, address, &mut word);
                        if let Some(d) = deps.as_mut()
                            && seen_dep_words.insert(address)
                        {
                            d.words.push((address, read.then_some(word)));
                        }
                        if read {
                            let index = texture_index(word);
                            push_bit_index(index, indices_out, seen_bits, count);
                        }
                    }
                }
            } else {
                for source in texture_index_sources(b) {
                    for slot in texture_index_slots(source.1) {
                        let Some(address) = texture_index_address(&title.host, memory, slot, roots.clone(), deps.as_mut()) else {
                            break;
                        };
                        if !seen_texture_words.insert((heap_start, address)) {
                            continue;
                        }
                        let mut word = [0; 4];
                        let read = read_title_bytes(memory, address, &mut word);
                        if let Some(d) = deps.as_mut()
                            && seen_dep_words.insert(address)
                        {
                            d.words.push((address, read.then_some(word)));
                        }
                        if read {
                            let index = texture_index(word);
                            if trace {
                                title.trace_table_texture_index("before_sync", b, heap, source, (address, index), draw_record);
                            }
                            if prepare && index < count {
                                if fast {
                                    push_bit_index(index, indices_out, seen_bits, count);
                                } else if seen_indices.insert((heap_start, index)) {
                                    indices_out.push(index);
                                }
                            }
                        }
                    }
                }
            }
        }
        let hash_mode = deps.as_ref().map_or(HeldHashMode::Legacy, |d| d.hash_mode);
        let no_deps = deps.is_none();
        let has_bufs = bufs.is_some();
        let mut scan_bytes = |indices: &mut Vec<usize>,
                              seen_indices: &mut HashSet<(u64, usize)>,
                              seen_bits: &mut Vec<u64>,
                              addr: u64,
                              max_len: usize,
                              fallback_256: bool,
                              src: &'static str| {
            let key = (heap_start, addr, max_len);
            if addr == 0 || max_len == 0 || *last_buffer == Some(key) {
                return;
            }
            *last_buffer = Some(key);
            if seen_buffers_inline.len() < 32 {
                if seen_buffers_inline.contains(&key) {
                    return;
                }
                seen_buffers_inline.push(key);
            } else {
                if seen_buffers.is_empty() {
                    for &prev in seen_buffers_inline.iter() {
                        seen_buffers.insert(prev);
                    }
                }
                if !seen_buffers.insert(key) {
                    return;
                }
            }
            // Cross-worker claim only for large CBVs (≥1 KB): small inline tables stay lock-free
            // in local `seen_buffers_inline`; frame/camera 4 KB CBVs still dedupe across workers.
            if no_deps
                && max_len >= 1024
                && !claim_shared_cbv(shared_table_dedup, work, heap_start, addr, max_len)
            {
                return;
            }
            if fast && !probe_only {
                *fast_bufs += 1;
                if bufs.is_none() {
                    if let Some((_, ptr)) = resolve_linear(memory, map_cache, addr, max_len as u64) {
                        scan_ptr_words(ptr, max_len, count, indices, seen_bits);
                        return;
                    }
                    let n = read_buffer(memory, buf, addr, max_len, fallback_256);
                    scan_slice_words(&buf[..n], count, indices, seen_bits);
                    return;
                }
                if hash_mode == HeldHashMode::Legacy || hash_mode == HeldHashMode::Fast {
                    let rec = if let Some((pool, ptr)) = resolve_linear(memory, map_cache, addr, max_len as u64) {
                        let hash = if hash_mode == HeldHashMode::Fast {
                            scan_ptr_words_and_fast_hash(ptr, max_len, count, indices, seen_bits)
                        } else {
                            scan_ptr_words_and_legacy_hash(ptr, max_len, count, indices, seen_bits)
                        };
                        Some(BufRec { addr, len: max_len, fallback: fallback_256, hash, src, pool: Some(pool) })
                    } else {
                        None
                    };
                    if let Some(rec) = rec {
                        if let Some(bufs) = bufs.as_mut() {
                            bufs.push(rec);
                        }
                        return;
                    }
                }
            }
            let n = read_buffer(memory, buf, addr, max_len, fallback_256);
            if let Some(bufs) = bufs.as_mut() {
                let hash = hash_mode.bytes(&buf[..n]);
                let pool = if fast {
                    None
                } else {
                    memory.resolve(addr, n as u64).map(|(p, _)| p.id)
                };
                bufs.push(BufRec { addr, len: max_len, fallback: fallback_256, hash, src, pool });
            }
            if probe_only {
                for c in buf[..n].as_chunks::<4>().0 {
                    fp.set((fp.get().rotate_left(5) ^ u64::from(u32::from_le_bytes(*c))).wrapping_mul(0x517c_c1b7_2722_0a95));
                }
                fp.set((fp.get().rotate_left(5) ^ (addr ^ n as u64)).wrapping_mul(0x517c_c1b7_2722_0a95));
                return;
            }
            if fast {
                scan_slice_words(&buf[..n], count, indices, seen_bits);
            } else {
                for c in buf[..n].as_chunks::<4>().0 {
                    let idx = u32::from_le_bytes(*c) as usize;
                    // Skip zero padding words in constant/parameter buffers.
                    if idx > 0 && idx < count && seen_indices.insert((heap_start, idx)) {
                        indices.push(idx);
                    }
                }
            }
        };

        let host = &title.host;
        for (slot, r) in roots {
            match r {
                RootRef::Constants(c) => {
                    for &w in c {
                        let idx = w as usize;
                        if idx < count {
                            if fast {
                                push_bit_index(idx, indices_out, seen_bits, count);
                            } else if seen_indices.insert((heap_start, idx)) {
                                indices_out.push(idx);
                            }
                        }
                    }
                }
                RootRef::View(a) if a != 0 && is_root_cbv(b, slot) => {
                    let _buf_timer = deps.is_none().then(|| ft::Timer::new(Metric::SyncNamedScanBufs));
                    scan_bytes(indices_out, seen_indices, seen_bits, a, CBV_BYTES, true, "root_cbv");
                }
                RootRef::Table(th, at) if th.kind == HeapKind::Resource => {
                    let mut end = table_span_end(b, slot, at, th);
                    let mut span_len = end.saturating_sub(at);
                    let sbuf_mask = ps_sbuf_mask_for_slot(b, slot, span_len);
                    // Only the CBV and sbuf offsets not yet scanned; DXIL `bake_buf_masks`
                    // excludes pure Texture/Sampler SRVs, UAVs, and unread holes.
                    let mut only = None;
                    if fast && !probe_only && span_len <= 64 {
                        if span_len == 0 {
                            continue;
                        }
                        let all_mask = if span_len == 64 { u64::MAX } else { (1u64 << span_len) - 1 };
                        let want_cbv = b
                            .bake_meta()
                            .bake_buf_masks
                            .map_or(all_mask, |m| if slot < 16 { m[slot] & all_mask } else { all_mask });
                        if want_cbv == 0 {
                            continue;
                        }
                        if deps.is_none() {
                            let need = claim_table_span_exact(
                                shared_table_dedup,
                                work,
                                seen_table_slots,
                                seen_table_claims,
                                heap_start,
                                th.start,
                                at,
                                end,
                                want_cbv,
                                sbuf_mask & want_cbv,
                            );
                            if need == 0 {
                                continue;
                            }
                            if need != all_mask {
                                only = Some(need);
                            }
                        } else {
                            let hi = 64 - want_cbv.leading_zeros() as usize;
                            end = at + hi;
                            span_len = hi;
                            let _ = span_len;
                            if !insert_seen_table(
                                shared_table_dedup,
                                work,
                                seen_tables,
                                seen_tables_mru,
                                seen_tables_mru_sbuf,
                                seen_tables_mru_cursor,
                                (heap_start, th.start, at, end, sbuf_mask & want_cbv),
                            ) {
                                continue;
                            }
                        }
                    } else if !insert_seen_table(
                        shared_table_dedup,
                        work,
                        seen_tables,
                        seen_tables_mru,
                        seen_tables_mru_sbuf,
                        seen_tables_mru_cursor,
                        (heap_start, th.start, at, end, sbuf_mask),
                    ) {
                        continue;
                    }
                    let skip = |e: usize| only.is_some_and(|m: u64| m >> (e - at) & 1 == 0);
                    {
                        let _table_timer = deps.is_none().then(|| ft::Timer::new(Metric::SyncNamedScanTables));
                        records.clear();
                        vvie_records.clear();
                        found.clear();
                        if fast && !probe_only {
                            let readable = records_readable(host, th);
                            let guest_on = host.guest_descriptors_on();
                            let step = crate::native::host::NativeHost::<B>::step_bytes(th.kind);
                            let mut cached_push = |offset: usize, cached: CachedViewBuf| match cached {
                                CachedViewBuf::Constant(cb_addr, cb_size) => {
                                    found.push(TableSource::Constant(cb_addr, (cb_size as usize).min(CBV_BYTES)));
                                }
                                CachedViewBuf::Buffer { addr: sb_addr, size: sb_size, .. }
                                    if is_sbuf_offset(b, slot, offset, sbuf_mask)
                                        && (sb_size as usize) <= SBUF_BYTES =>
                                {
                                    found.push(TableSource::ParametersBuf(sb_addr, sb_size));
                                }
                                _ => {}
                            };
                            if let Some(d) = deps.as_mut() {
                                let fold_fp = hash_mode == HeldHashMode::Legacy && (probe_only || has_bufs || !fast);
                                let mut fp_val = fp.get();
                                let mut rec_hash = HeldHash::default();
                                if readable {
                                    for e in at..end {
                                        let handle = th.start + e as u64 * step;
                                        // SAFETY: `readable` came from `records_readable` over the whole heap.
                                        let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
                                        let rec: [u8; 12] = head[..12].try_into().expect("12 bytes");
                                        let check = u32::from_le_bytes(head[12..16].try_into().expect("4 bytes"));
                                        let dep_rec = dep_record(host, th, e, rec, Some(check), Some(true));
                                        if fold_fp {
                                            fp_val = fold_record(fp_val, &dep_rec);
                                        }
                                        rec_hash = match d.hash_mode {
                                            HeldHashMode::Legacy => HeldHash::new(fold_record(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Wide => HeldHash::new(fold_record_wide(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Fast => HeldHash::new(fold_record_fast(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Verify => fold_record_verify(rec_hash, &dep_rec),
                                        };
                                        if &rec[..4] != b"vVIE" {
                                            continue;
                                        }
                                        if guest_on {
                                            if check != 0
                                                && let Some((addr, size, is_cbv)) =
                                                    // SAFETY: `readable` covers the whole 32-byte slot.
                                                    unsafe { decode_guest_buf_cached(guest_buf_cache, handle, &rec[4..12], check) }
                                            {
                                                if addr != 0 && size != 0 {
                                                    if is_cbv {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Constant(addr, size.min(CBV_BYTES as u64) as u32),
                                                        );
                                                    } else if size <= SBUF_BYTES as u64 {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Buffer { addr, size: size as u32, srv: true },
                                                        );
                                                    }
                                                }
                                                continue;
                                            }
                                        }
                                        if is_direct_guest(&rec) {
                                            if let Some((addr, size, is_cbv)) = read_direct_guest_buf(host, th, e, Some(true)) {
                                                if is_cbv {
                                                    cached_push(e - at, CachedViewBuf::Constant(addr, size));
                                                } else if (size as usize) <= SBUF_BYTES {
                                                    cached_push(e - at, CachedViewBuf::Buffer { addr, size, srv: true });
                                                }
                                            }
                                            continue;
                                        }
                                        let ticket = u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes"));
                                        if let Some(&cached) = static_record_buf_cache
                                            .get(&ticket)
                                            .or_else(|| if record_buf_cache.is_empty() { None } else { record_buf_cache.get(&ticket) })
                                        {
                                            cached_push(e - at, cached);
                                        } else {
                                            vvie_records.push((e - at, rec));
                                        }
                                    }
                                } else {
                                    for e in at..end {
                                        let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                        let dep_rec = dep_record(host, th, e, rec, None, Some(false));
                                        if fold_fp {
                                            fp_val = fold_record(fp_val, &dep_rec);
                                        }
                                        rec_hash = match d.hash_mode {
                                            HeldHashMode::Legacy => HeldHash::new(fold_record(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Wide => HeldHash::new(fold_record_wide(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Fast => HeldHash::new(fold_record_fast(rec_hash.used, &dep_rec)),
                                            HeldHashMode::Verify => fold_record_verify(rec_hash, &dep_rec),
                                        };
                                        if is_direct_guest(&rec) {
                                            if let Some((addr, size, is_cbv)) = read_direct_guest_buf(host, th, e, Some(false)) {
                                                if is_cbv {
                                                    cached_push(e - at, CachedViewBuf::Constant(addr, size));
                                                } else if (size as usize) <= SBUF_BYTES {
                                                    cached_push(e - at, CachedViewBuf::Buffer { addr, size, srv: true });
                                                }
                                            }
                                        } else if let Some(ticket) = vvie_ticket(&rec) {
                                            if let Some(&cached) = static_record_buf_cache
                                                .get(&ticket)
                                                .or_else(|| if record_buf_cache.is_empty() { None } else { record_buf_cache.get(&ticket) })
                                            {
                                                cached_push(e - at, cached);
                                            } else {
                                                vvie_records.push((e - at, rec));
                                            }
                                        }
                                    }
                                }
                                if fold_fp {
                                    fp.set(fp_val);
                                }
                                if seen_dep_records.insert((th.start, at, end)) {
                                    d.push_record(th, at, end, rec_hash);
                                }
                            } else if readable && !guest_on {
                                // Tight single-pass scan when guest descriptors are off: avoids
                                // the 2-pass MaybeUninit staging array and Acquire fence.
                                let has_dyn_cache = !record_buf_cache.is_empty();
                                for e in at..end {
                                    if skip(e) {
                                        continue;
                                    }
                                    let handle = th.start + e as u64 * step;
                                    // SAFETY: `readable` came from `records_readable` over the whole heap.
                                    let Some((rec, _)) = (unsafe { load_vvie_head(handle) }) else {
                                        continue;
                                    };
                                    if is_direct_guest(&rec) {
                                        if let Some((addr, size, is_cbv)) = read_direct_guest_buf(host, th, e, Some(true)) {
                                            if is_cbv {
                                                cached_push(e - at, CachedViewBuf::Constant(addr, size));
                                            } else if (size as usize) <= SBUF_BYTES {
                                                cached_push(e - at, CachedViewBuf::Buffer { addr, size, srv: true });
                                            }
                                        }
                                        continue;
                                    }
                                    let ticket = u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes"));
                                    // One probe: static map first, dyn only when static misses.
                                    let cached = static_record_buf_cache.get(&ticket).copied().or_else(|| {
                                        has_dyn_cache.then(|| record_buf_cache.get(&ticket).copied()).flatten()
                                    });
                                    if let Some(cached) = cached {
                                        cached_push(e - at, cached);
                                    } else {
                                        vvie_records.push((e - at, rec));
                                    }
                                }
                            } else if readable {
                                // 2-pass tiled hoisted-fence scan for direct-guest table slots:
                                // reads all 16-byte headers first, serving `guest_buf_cache` hits
                                // directly in Pass 1 (zero fence, single hash probe) and issuing
                                // at most ONE ARM64 `fence(Acquire)` per 64-slot tile on misses.
                                const SCAN_TILE: usize = 64;
                                let mut heads = [const { std::mem::MaybeUninit::<(usize, [u8; 12], u32)>::uninit() }; SCAN_TILE];
                                let mut cursor = at;
                                while cursor < end {
                                    let tile_end = (cursor + SCAN_TILE).min(end);
                                    let mut n_vvie = 0usize;
                                    let mut any_guest_miss = false;
                                    for e in cursor..tile_end {
                                        if skip(e) {
                                            continue;
                                        }
                                        let handle = th.start + e as u64 * step;
                                        // SAFETY: `readable` came from `records_readable` over the whole heap.
                                        let Some((rec, check)) = (unsafe { load_vvie_head(handle) }) else {
                                            continue;
                                        };
                                        if guest_on && check != 0 && guest_buffer_readable(&rec[4..12]) {
                                            if let Some(&(c, addr, size, is_cbv)) = guest_buf_cache.get(&handle)
                                                && c == check
                                            {
                                                if addr != 0 && size != 0 {
                                                    if is_cbv {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Constant(addr, size.min(CBV_BYTES as u64) as u32),
                                                        );
                                                    } else if size <= SBUF_BYTES as u64 {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Buffer { addr, size: size as u32, srv: true },
                                                        );
                                                    }
                                                }
                                                continue;
                                            }
                                            any_guest_miss = true;
                                        } else if is_direct_guest(&rec) {
                                            any_guest_miss = true;
                                        }
                                        // SAFETY: `n_vvie < tile_end - cursor <= SCAN_TILE`.
                                        unsafe { heads.get_unchecked_mut(n_vvie).write((e, rec, check)); }
                                        n_vvie += 1;
                                    }
                                    if n_vvie != 0 {
                                        if any_guest_miss {
                                            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                                        }
                                        for slot_i in 0..n_vvie {
                                            // SAFETY: Pass 1 initialized `heads[0..n_vvie]`.
                                            let (e, rec, check) = unsafe { heads.get_unchecked(slot_i).assume_init() };
                                            let handle = th.start + e as u64 * step;
                                            if guest_on
                                                && check != 0
                                                && let Some((addr, size, is_cbv)) =
                                                    // SAFETY: `readable` covers the 32-byte slot and tile fence ran on miss.
                                                    unsafe { decode_guest_buf_body(handle, &rec[4..12], check, true) }
                                            {
                                                guest_buf_cache.insert(handle, (check, addr, size, is_cbv));
                                                if addr != 0 && size != 0 {
                                                    if is_cbv {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Constant(addr, size.min(CBV_BYTES as u64) as u32),
                                                        );
                                                    } else if size <= SBUF_BYTES as u64 {
                                                        cached_push(
                                                            e - at,
                                                            CachedViewBuf::Buffer { addr, size: size as u32, srv: true },
                                                        );
                                                    }
                                                }
                                                continue;
                                            }
                                            if is_direct_guest(&rec) {
                                                if let Some((addr, size, is_cbv)) = read_direct_guest_buf(host, th, e, Some(true)) {
                                                    if is_cbv {
                                                        cached_push(e - at, CachedViewBuf::Constant(addr, size));
                                                    } else if (size as usize) <= SBUF_BYTES {
                                                        cached_push(e - at, CachedViewBuf::Buffer { addr, size, srv: true });
                                                    }
                                                }
                                                continue;
                                            }
                                            let ticket = u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes"));
                                            if let Some(&cached) = static_record_buf_cache
                                                .get(&ticket)
                                                .or_else(|| if record_buf_cache.is_empty() { None } else { record_buf_cache.get(&ticket) })
                                            {
                                                cached_push(e - at, cached);
                                            } else {
                                                vvie_records.push((e - at, rec));
                                            }
                                        }
                                    }
                                    cursor = tile_end;
                                }
                            } else {
                                for e in at..end {
                                    if skip(e) {
                                        continue;
                                    }
                                    let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                    if is_direct_guest(&rec) {
                                        if let Some((addr, size, is_cbv)) = read_direct_guest_buf(host, th, e, Some(false)) {
                                            if is_cbv {
                                                cached_push(e - at, CachedViewBuf::Constant(addr, size));
                                            } else if (size as usize) <= SBUF_BYTES {
                                                cached_push(e - at, CachedViewBuf::Buffer { addr, size, srv: true });
                                            }
                                        }
                                    } else if let Some(ticket) = vvie_ticket(&rec) {
                                        if let Some(&cached) = static_record_buf_cache
                                            .get(&ticket)
                                            .or_else(|| if record_buf_cache.is_empty() { None } else { record_buf_cache.get(&ticket) })
                                        {
                                            cached_push(e - at, cached);
                                        } else {
                                            vvie_records.push((e - at, rec));
                                        }
                                    }
                                }
                            }
                            if !vvie_records.is_empty() {
                                let views = crate::descriptor::view_records();
                                let _resources_guard = resources_lock.and_then(|p| {
                                    // SAFETY: lock lives until parallel `helpers::run` joins.
                                    Some(unsafe { (*p).lock().unwrap_or_else(|e| e.into_inner()) })
                                });
                                let resources = host.resources_borrow();
                                for &(k, rec) in vvie_records.iter() {
                                    let Some(ticket) = vvie_ticket(&rec) else { continue };
                                    let Ok(view) = views.get(rec) else { continue };
                                    match view {
                                        View::Constant(cb_addr, cb_size) if *cb_addr != 0 && *cb_size != 0 => {
                                            static_record_buf_cache.insert(ticket, CachedViewBuf::Constant(*cb_addr, *cb_size));
                                            found.push(TableSource::Constant(*cb_addr, (*cb_size as usize).min(CBV_BYTES)));
                                        }
                                        _ => {
                                            let srv = matches!(view, View::Shader(..) | View::Placed(false, ..));
                                            let is_static = view_buf_cache_is_static(view);
                                            let cached = match crate::native::host::NativeHost::<B>::view_buffer_with_resources(view, &resources) {
                                                Some((sb_addr, sb_size)) => {
                                                    if is_sbuf_offset(b, slot, k, sbuf_mask)
                                                        && (sb_size as usize) <= SBUF_BYTES
                                                    {
                                                        found.push(TableSource::ParametersBuf(sb_addr, sb_size));
                                                    }
                                                    CachedViewBuf::Buffer { addr: sb_addr, size: sb_size, srv }
                                                }
                                                None => CachedViewBuf::Neither,
                                            };
                                            if is_static {
                                                static_record_buf_cache.insert(ticket, cached);
                                            } else {
                                                record_buf_cache.insert(ticket, cached);
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut any_vvie = !fast;
                            let mut any_direct = false;
                            if fast {
                                let readable = records_readable(host, th);
                                let step = crate::native::host::NativeHost::<B>::step_bytes(th.kind);
                                if readable {
                                    for e in at..end {
                                        // SAFETY: `readable` came from `records_readable` over the whole heap.
                                        let rec = unsafe { crate::native::host::record_loaded(th.start + e as u64 * step) };
                                        match rec_kind_words(&rec) {
                                            RecKind::EmptyOrOther => {}
                                            RecKind::DirectGuest => {
                                                any_vvie = true;
                                                any_direct = true;
                                            }
                                            RecKind::ViewTicket => any_vvie = true,
                                        }
                                        records.push(rec);
                                    }
                                } else {
                                    for e in at..end {
                                        let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                        match rec_kind_words(&rec) {
                                            RecKind::EmptyOrOther => {}
                                            RecKind::DirectGuest => {
                                                any_vvie = true;
                                                any_direct = true;
                                            }
                                            RecKind::ViewTicket => any_vvie = true,
                                        }
                                        records.push(rec);
                                    }
                                }
                            } else {
                                records.extend((at..end).map(|e| {
                                    let rec = host.entry_record(th, e);
                                    any_direct |= rec_kind_words(&rec) == RecKind::DirectGuest;
                                    rec
                                }));
                            }
                            let dep_records_for_hash = |records: &[[u8; 12]], any_direct: bool| {
                                if !any_direct {
                                    None
                                } else {
                                    Some(
                                        records
                                            .iter()
                                            .enumerate()
                                            .map(|(k, &rec)| dep_record(host, th, at + k, rec, None, None))
                                            .collect::<Vec<_>>(),
                                    )
                                }
                            };
                            let dep_override = dep_records_for_hash(records, any_direct);
                            let hash_slice = dep_override.as_deref().unwrap_or(records);
                            // Held-once uses the dependencies below. The age probe uses this fingerprint.
                            if hash_mode == HeldHashMode::Legacy && (probe_only || has_bufs || !fast) {
                                fp.set(hash_slice.iter().fold(fp.get(), fold_record));
                            }
                            if let Some(d) = deps.as_mut()
                                && seen_dep_records.insert((th.start, at, end))
                            {
                                d.push_record(th, at, end, d.hash_mode.records(hash_slice));
                            }
                            if any_vvie {
                                let mut need_views = false;
                                for (k, rec) in records.iter().enumerate() {
                                    match rec_kind_words(rec) {
                                        RecKind::EmptyOrOther => continue,
                                        RecKind::DirectGuest => {
                                            if let Some((addr, size, is_cbv)) =
                                                read_direct_guest_buf(host, th, at + k, None)
                                            {
                                                if is_cbv {
                                                    found.push(TableSource::Constant(
                                                        addr,
                                                        (size as usize).min(CBV_BYTES),
                                                    ));
                                                } else if is_sbuf_offset(b, slot, k, sbuf_mask)
                                                    && (size as usize) <= SBUF_BYTES
                                                {
                                                    found.push(TableSource::ParametersBuf(addr, size));
                                                }
                                            }
                                        }
                                        RecKind::ViewTicket => need_views = true,
                                    }
                                }
                                if need_views {
                                    let views = crate::descriptor::view_records();
                                    for (k, rec) in records.iter().enumerate() {
                                        if rec_kind_words(rec) != RecKind::ViewTicket {
                                            continue;
                                        }
                                        let Ok(view) = views.get(*rec) else { continue };
                                        match view {
                                            View::Constant(cb_addr, cb_size) if *cb_addr != 0 && *cb_size != 0 => {
                                                found.push(TableSource::Constant(*cb_addr, (*cb_size as usize).min(CBV_BYTES)));
                                            }
                                            _ if is_sbuf_offset(b, slot, k, sbuf_mask) => {
                                                found.push(TableSource::Parameters(view.clone()));
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !found.is_empty() {
                        let _buf_timer = deps.is_none().then(|| ft::Timer::new(Metric::SyncNamedScanBufs));
                        for source in found.drain(..) {
                            match source {
                                TableSource::Constant(cb_addr, len) => {
                                    scan_bytes(indices_out, seen_indices, seen_bits, cb_addr, len, false, "table_cbv");
                                }
                                TableSource::ParametersBuf(sb_addr, sb_size) => {
                                    scan_bytes(indices_out, seen_indices, seen_bits, sb_addr, sb_size as usize, false, "table_params");
                                }
                                TableSource::Parameters(view) => {
                                    if let Some((sb_addr, sb_size)) = host.view_buffer(&view)
                                        && (sb_size as usize) <= SBUF_BYTES
                                    {
                                        scan_bytes(indices_out, seen_indices, seen_bits, sb_addr, sb_size as usize, false, "table_params");
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Sum of per-slot visit counters (`[draws, dispatches]`), for parallel/serial equivalence tests.
    #[cfg(test)]
    pub(crate) fn visit_draw_counts(&self) -> (u64, u64) {
        (
            self.draws.heaps.iter().map(|s| s.draws).sum(),
            self.dispatches.heaps.iter().map(|s| s.draws).sum(),
        )
    }

    /// Sorted `(heap_start, sorted_indices)` per `Work` (`[Draws, Dispatches]`), for `=verify`.
    pub(crate) fn found_sorted_by_work(&self) -> [Vec<(u64, Vec<usize>)>; 2] {
        let collect = |part: &ScanPart<B>| {
            let mut out: Vec<(u64, Vec<usize>)> = part
                .heaps
                .iter()
                .filter(|s| (s.heap.is_some() || s.heap_raw.is_some()) && !s.indices.is_empty())
                .map(|s| {
                    let mut v = s.indices.clone();
                    v.sort_unstable();
                    v.dedup();
                    (s.heap_start, v)
                })
                .collect();
            out.sort_unstable_by_key(|(h, _)| *h);
            out
        };
        [collect(&self.draws), collect(&self.dispatches)]
    }

    /// Upgrades worker `heap_raw` / `pipeline_raw` pointers to `Rc` on the main thread only.
    fn upgrade_worker_heaps(&mut self) {
        for part in [&mut self.draws, &mut self.dispatches] {
            for slot in &mut part.heaps {
                if slot.heap.is_none()
                    && let Some(ptr) = slot.heap_raw.take()
                {
                    // SAFETY: `ptr` came from `Rc::as_ptr` during visit; the source `Rc` outlives
                    // parallel `helpers::run` (lists stay locked/owned until after merge).
                    unsafe {
                        Rc::increment_strong_count(ptr);
                        slot.heap = Some(Rc::from_raw(ptr));
                    }
                }
                if let Some(ptr) = slot.pipeline_raw.take() {
                    // SAFETY: same lifetime contract as `heap_raw` for `Binding::name`.
                    unsafe {
                        Rc::increment_strong_count(ptr);
                        slot.pipeline = Rc::from_raw(ptr);
                    }
                }
            }
        }
        self.worker = false;
        self.resources_lock = None;
    }

    #[inline]
    fn merge_findings_empty(part: &ScanPart<B>) -> bool {
        !part.heaps.iter().any(|s| {
            s.heap.is_some() || s.heap_raw.is_some() || !s.indices.is_empty() || s.draws != 0
        })
    }

    /// Merges another scan's found draw/dispatch sources (deduplicated sorted union).
    /// Call on the main thread after worker joins; upgrades any deferred raw heap pointers first.
    /// Drains `other` in place so the worker pool can be returned without reallocating maps.
    pub(in crate::native) fn merge_from(&mut self, other: &mut Self) {
        other.upgrade_worker_heaps();
        if self.since.is_none() {
            self.since = other.since.take();
        }
        self.fast_bufs += std::mem::take(&mut other.fast_bufs);
        // Empty main ← first worker: swap parts; leave readable_cache on self.
        if Self::merge_findings_empty(&self.draws)
            && Self::merge_findings_empty(&self.dispatches)
            && (!Self::merge_findings_empty(&other.draws)
                || !Self::merge_findings_empty(&other.dispatches))
        {
            std::mem::swap(&mut self.draws, &mut other.draws);
            std::mem::swap(&mut self.dispatches, &mut other.dispatches);
            return;
        }
        let fast = self.fast;
        for (dst_part, src_part) in [
            (&mut self.draws, &mut other.draws),
            (&mut self.dispatches, &mut other.dispatches),
        ] {
            for src_slot in &mut src_part.heaps {
                let Some(heap) = src_slot.heap.take() else { continue };
                let heap_start = src_slot.heap_start;
                let count = heap.count;
                // Match by heap_start and move the Rc — avoid `slot_index`'s clone + pipeline probe.
                let slot_idx = if let Some(pos) =
                    dst_part.heaps.iter().position(|s| s.heap_start == heap_start)
                {
                    pos
                } else {
                    let need = if fast { count.div_ceil(64) } else { 0 };
                    dst_part.heaps.push(HeapScanSlot {
                        heap_start,
                        heap: None,
                        heap_raw: None,
                        indices: Vec::new(),
                        pipeline: std::mem::replace(&mut src_slot.pipeline, Rc::from("")),
                        pipeline_raw: None,
                        draws: 0,
                        seen_bits: if need != 0 { vec![0; need] } else { Vec::new() },
                    });
                    dst_part.heaps.len() - 1
                };
                let dst_slot = &mut dst_part.heaps[slot_idx];
                if dst_slot.heap.is_none() {
                    dst_slot.heap = Some(heap);
                    if dst_slot.pipeline.as_ref().is_empty() {
                        dst_slot.pipeline = std::mem::replace(&mut src_slot.pipeline, Rc::from(""));
                    }
                } else {
                    drop(heap);
                }
                if fast {
                    let need = count.div_ceil(64);
                    if dst_slot.seen_bits.len() < need {
                        dst_slot.seen_bits.resize(need, 0);
                    }
                }
                dst_slot.draws += std::mem::take(&mut src_slot.draws);
                if fast {
                    // First contributor for this heap: take indices/bits (no per-index work).
                    if dst_slot.indices.is_empty() {
                        dst_slot.indices = std::mem::take(&mut src_slot.indices);
                        if src_slot.seen_bits.len() == dst_slot.seen_bits.len() {
                            std::mem::swap(&mut dst_slot.seen_bits, &mut src_slot.seen_bits);
                        } else {
                            for (d, s) in dst_slot
                                .seen_bits
                                .iter_mut()
                                .zip(src_slot.seen_bits.iter().copied())
                            {
                                *d |= s;
                            }
                            src_slot.seen_bits.fill(0);
                        }
                    } else if !src_slot.indices.is_empty() {
                        for i in src_slot.indices.drain(..) {
                            push_bit_index(i, &mut dst_slot.indices, &mut dst_slot.seen_bits, count);
                        }
                    }
                } else {
                    for i in src_slot.indices.drain(..) {
                        if dst_part.seen_indices.insert((heap_start, i)) {
                            dst_slot.indices.push(i);
                        }
                    }
                }
                src_slot.heap_raw = None;
                src_slot.pipeline_raw = None;
            }
        }
    }

    /// The candidate indices found so far, sorted, and the buffers read for them (address and
    /// bytes asked for), sorted.
    #[cfg(test)]
    pub(crate) fn found(&self) -> (Vec<usize>, Vec<(u64, usize)>) {
        let parts = [&self.draws, &self.dispatches];
        let mut indices: Vec<usize> = parts
            .iter()
            .flat_map(|p| p.heaps.iter())
            .filter(|s| s.heap.is_some())
            .flat_map(|s| s.indices.iter().copied())
            .collect();
        indices.sort_unstable();
        indices.dedup();
        let mut buffers: Vec<(u64, usize)> = Vec::new();
        for p in parts {
            if p.seen_buffers.is_empty() {
                buffers.extend(p.seen_buffers_inline.iter().map(|&(_, a, n)| (a, n)));
            } else {
                buffers.extend(p.seen_buffers.iter().map(|&(_, a, n)| (a, n)));
            }
        }
        buffers.sort_unstable();
        buffers.dedup();
        (indices, buffers)
    }

    /// Whether the scan has candidate `index` of the heap starting at `heap` from either work.
    fn has_index(&self, heap: u64, index: usize) -> bool {
        [&self.draws, &self.dispatches].iter().any(|p| {
            p.seen_indices.contains(&(heap, index))
                || p.heaps
                    .iter()
                    .find(|s| s.heap_start == heap)
                    .is_some_and(|s| s.seen_bits.get(index >> 6).is_some_and(|w| (w >> (index & 63)) & 1 != 0))
        })
    }

    /// Adds what an earlier scan found, each kind of work to its own part.
    pub(crate) fn absorb(&mut self, title: &Title<B>, found: &HeapFound<B>) {
        if found.is_empty() {
            return;
        }
        if self.since.is_none() {
            self.since = Some(std::time::Instant::now());
            title.host.begin_mirror_scope();
        }
        let fast = self.fast;
        for (heap, indices, name, draws, work) in found {
            let part = if *work == Work::Draws { &mut self.draws } else { &mut self.dispatches };
            let slot_idx = part.slot_index(heap, name, fast);
            let slot = &mut part.heaps[slot_idx];
            slot.draws += draws;
            if fast {
                for &i in indices {
                    if i < heap.count {
                        let w = &mut slot.seen_bits[i >> 6];
                        let m = 1u64 << (i & 63);
                        if (*w & m) == 0 {
                            *w |= m;
                            slot.indices.push(i);
                        }
                    }
                }
            } else {
                for &i in indices {
                    if part.seen_indices.insert((heap.start, i)) {
                        slot.indices.push(i);
                    }
                }
            }
        }
    }

    /// The scan's result, both kinds of work, to cache and [`Self::absorb`] later.
    fn take_found(&mut self) -> HeapFound<B> {
        let mut out = Vec::new();
        for (part, work) in [(&mut self.draws, Work::Draws), (&mut self.dispatches, Work::Dispatches)] {
            for slot in &mut part.heaps {
                let Some(heap) = slot.heap.take() else { continue };
                slot.clear_bits();
                let indices = std::mem::take(&mut slot.indices);
                let n = std::mem::take(&mut slot.draws);
                out.push((heap, indices, slot.pipeline.clone(), n, work));
            }
        }
        out
    }

    /// Worker-safe variant of [`Self::take_found`]: extracts deferred raw heap/pipeline pointers
    /// without touching any `Rc` refcount off the main thread.
    fn take_found_worker(&mut self) -> WorkerHeapFound<B> {
        let mut out = Vec::new();
        for (part, work) in [(&mut self.draws, Work::Draws), (&mut self.dispatches, Work::Dispatches)] {
            for slot in &mut part.heaps {
                let Some(heap_raw) = slot.heap_raw.take() else { continue };
                let Some(pipe_raw) = slot.pipeline_raw.take() else { continue };
                slot.clear_bits();
                let indices = std::mem::take(&mut slot.indices);
                let n = std::mem::take(&mut slot.draws);
                out.push((heap_raw, indices, pipe_raw, n, work));
            }
        }
        out
    }

    /// One `Draw`/`Dispatch` from a native list walk (shared by indexed + full scans).
    #[inline]
    fn visit_native_cmd(&mut self, title: &Title<B>, list: &NativeList<B>, cmd: &Cmd<B>) {
        // Keep visiting every indexed heap draw: `seen_*` keys skip duplicate (heap, span) work,
        // but skipping consecutive draws would under-count `draws` / change `probe_only` fps.
        match cmd {
            Cmd::Draw { binding: Some(b), root, heaps: (Some(heap), _), indirect, .. }
                if !record_sources() || list.may_bake =>
            {
                self.visit_draw(
                    title,
                    b,
                    heap,
                    root.iter().enumerate().filter_map(|(i, r)| Some((i, RootRef::from_root(r.as_ref()?)))),
                    *indirect,
                );
            }
            Cmd::Dispatch { pso, root, heaps: (Some(heap), _), indirect, .. } => {
                let Some(b) = &pso.binding else { return };
                self.visit_dispatch(
                    title,
                    b,
                    heap,
                    root.iter().enumerate().filter_map(|(i, r)| Some((i, RootRef::from_root(r.as_ref()?)))),
                    *indirect,
                );
            }
            _ => {}
        }
    }

    /// Visits heap draws/dispatches at `indices` into `list.cmds`. Parallel
    /// `scan_heap_draw_sources` partitions synced `heap_draw_cmds` into slices and calls this.
    pub(crate) fn visit_native_list_cmd_indices(
        &mut self,
        title: &Title<B>,
        list: &NativeList<B>,
        indices: &[u32],
    ) {
        if (indices.len() >= 16 || !self.seen_sigs.is_empty()) && self.deps.is_none() {
            self.visit_native_list_cmd_indices_unique(title, list, indices);
            return;
        }
        for &ci in indices {
            if let Some(cmd) = list.cmds.get(ci as usize) {
                self.visit_native_cmd(title, list, cmd);
            }
        }
    }

    /// Set-union walk: identical `(dispatch, heap, binding, indirect, roots)` visit once across
    /// all chunks claimed by this scan in the current submission.
    fn visit_native_list_cmd_indices_unique(
        &mut self,
        title: &Title<B>,
        list: &NativeList<B>,
        indices: &[u32],
    ) {
        let allow_draw = !record_sources() || list.may_bake;
        for &ci in indices {
            let Some(cmd) = list.cmds.get(ci as usize) else { continue };
            if let Some(sig) = native_heap_cmd_sig(cmd) {
                if !sig.0 && !allow_draw {
                    continue;
                }
                if native_heap_sig_mru_hit(&self.seen_sigs_mru, sig) {
                    continue;
                }
                if !self.seen_sigs.insert(sig) {
                    continue;
                }
                native_heap_sig_mru_note(
                    &mut self.seen_sigs_mru,
                    &mut self.seen_sigs_mru_cursor,
                    sig,
                );
            }
            self.visit_native_cmd(title, list, cmd);
        }
    }

    pub(crate) fn visit_native_list(&mut self, title: &Title<B>, list: &NativeList<B>) {
        if list.heap_draw_cmds_synced == list.cmds.len() {
            self.visit_native_list_cmd_indices(title, list, &list.heap_draw_cmds);
            return;
        }
        if (list.cmds.len() >= 16 || !self.seen_sigs.is_empty()) && self.deps.is_none() {
            let allow_draw = !record_sources() || list.may_bake;
            for cmd in &list.cmds {
                if let Some(sig) = native_heap_cmd_sig(cmd) {
                    if !sig.0 && !allow_draw {
                        continue;
                    }
                    if native_heap_sig_mru_hit(&self.seen_sigs_mru, sig) {
                        continue;
                    }
                    if !self.seen_sigs.insert(sig) {
                        continue;
                    }
                    native_heap_sig_mru_note(
                        &mut self.seen_sigs_mru,
                        &mut self.seen_sigs_mru_cursor,
                        sig,
                    );
                } else if !matches!(
                    cmd,
                    Cmd::Draw { .. } | Cmd::Dispatch { .. }
                ) {
                    continue;
                }
                self.visit_native_cmd(title, list, cmd);
            }
            return;
        }
        for cmd in &list.cmds {
            self.visit_native_cmd(title, list, cmd);
        }
    }

    /// Feeds pre-deduplicated bindless hints collected during command-list recording directly into
    /// this scan without re-walking every draw/dispatch command at submission time.
    #[allow(dead_code)]
    pub(crate) fn visit_hints(&mut self, title: &Title<B>, hints: &BindlessHints<B>) {
        if hints.is_empty() {
            return;
        }
        if self.since.is_none() {
            self.since = Some(std::time::Instant::now());
            title.host.begin_mirror_scope();
        }
        let Self {
            memory,
            map_cache,
            buf,
            records,
            vvie_records,
            hints_to_scan,
            hints_misses,
            static_record_buf_cache,
            record_buf_cache,
            draws,
            dispatches,
            fast,
            ..
        } = self;
        let fast = *fast;
        let scan_cbv = |part: &mut ScanPart<B>,
                        heap: &Rc<NativeHeap<B>>,
                        addr: u64,
                        max_len: usize,
                        buf: &mut Vec<u8>,
                        map_cache: &mut MapCache| {
            let key = (heap.start, addr, max_len);
            if addr == 0 || max_len == 0 || part.last_buffer == Some(key) {
                return;
            }
            part.last_buffer = Some(key);
            if part.seen_buffers_inline.len() < 32 {
                if part.seen_buffers_inline.contains(&key) {
                    return;
                }
                part.seen_buffers_inline.push(key);
            } else {
                if part.seen_buffers.is_empty() {
                    for &prev in &part.seen_buffers_inline {
                        part.seen_buffers.insert(prev);
                    }
                }
                if !part.seen_buffers.insert(key) {
                    return;
                }
            }
            let count = heap.count;
            let hints_name = Rc::from("hints");
            let slot_idx = part.slot_index(heap, &hints_name, fast);
            let slot = &mut part.heaps[slot_idx];
            slot.draws += 1;
            if fast {
                if let Some((_, ptr)) = resolve_linear(memory, map_cache, addr, max_len as u64) {
                    scan_ptr_words(ptr, max_len, count, &mut slot.indices, &mut slot.seen_bits);
                    return;
                }
                let n = read_buffer(memory, buf, addr, max_len, true);
                if n > 0 {
                    scan_slice_words(&buf[..n], count, &mut slot.indices, &mut slot.seen_bits);
                }
            } else {
                let n = read_buffer(memory, buf, addr, max_len, true);
                for &chunk in buf[..n].as_chunks::<4>().0 {
                    let idx = u32::from_le_bytes(chunk) as usize;
                    if idx < count && part.seen_indices.insert((heap.start, idx)) {
                        slot.indices.push(idx);
                    }
                }
            }
        };

        let hints_name = Rc::from("hints");
        for (heap, idx, work) in &hints.indices {
            if *idx >= heap.count {
                continue;
            }
            let part = if *work == Work::Draws { &mut *draws } else { &mut *dispatches };
            let slot_idx = part.slot_index(heap, &hints_name, fast);
            let slot = &mut part.heaps[slot_idx];
            slot.draws += 1;
            if fast {
                push_bit_index(*idx, &mut slot.indices, &mut slot.seen_bits, heap.count);
            } else if part.seen_indices.insert((heap.start, *idx)) {
                slot.indices.push(*idx);
            }
        }

        for &(ref heap, addr, max_len, work) in &hints.cbv_addrs {
            let part = if work == Work::Draws { &mut *draws } else { &mut *dispatches };
            scan_cbv(part, heap, addr, max_len, buf, map_cache);
        }

        for &(ref heap, ref table_heap, start, len, work) in &hints.table_ranges {
            let end = start.saturating_add(len).min(table_heap.count);
            if start >= end {
                continue;
            }
            let part = if work == Work::Draws { &mut *draws } else { &mut *dispatches };
            if !part.seen_tables.insert((heap.start, table_heap.start, start, end, 0)) {
                continue;
            }
            records.clear();
            vvie_records.clear();
            let readable = title.host.records_readable_heap(table_heap);
            let step = crate::native::host::NativeHost::<B>::step_bytes(table_heap.kind);
            for slot in start..end {
                let rec = if readable {
                    // SAFETY: `readable` came from `records_readable_heap` over `0..table_heap.count` and `slot < end <= table_heap.count`.
                    unsafe { crate::native::host::record_loaded(table_heap.start + slot as u64 * step) }
                } else {
                    title.host.entry_record(table_heap, slot)
                };
                if rec_kind_words(&rec) != RecKind::EmptyOrOther {
                    vvie_records.push((slot, rec));
                }
            }
            if vvie_records.is_empty() {
                continue;
            }
            hints_to_scan.clear();
            hints_misses.clear();
            for &(slot, rec) in vvie_records.iter() {
                if rec_kind_words(&rec) == RecKind::DirectGuest {
                    if let Some((addr, size, is_cbv)) = read_direct_guest_buf(&title.host, table_heap, slot, Some(readable)) {
                        if is_cbv {
                            hints_to_scan.push((addr, (size as usize).min(CBV_BYTES)));
                        } else if (size as usize) <= SBUF_BYTES {
                            hints_to_scan.push((addr, size as usize));
                        }
                    }
                    continue;
                }
                if let Some(ticket) = vvie_ticket(&rec)
                    && let Some(&cached) = static_record_buf_cache
                        .get(&ticket)
                        .or_else(|| if record_buf_cache.is_empty() { None } else { record_buf_cache.get(&ticket) })
                {
                    match cached {
                        CachedViewBuf::Constant(cb_addr, cb_size) => {
                            hints_to_scan.push((cb_addr, (cb_size as usize).min(CBV_BYTES)));
                        }
                        CachedViewBuf::Buffer { addr, size, srv: true } if (size as usize) <= SBUF_BYTES => {
                            hints_to_scan.push((addr, size as usize));
                        }
                        _ => {}
                    }
                } else {
                    hints_misses.push(rec);
                }
            }
            if !hints_misses.is_empty() {
                let views = crate::descriptor::view_records();
                let resources = title.host.resources_borrow();
                for &rec in hints_misses.iter() {
                    let Ok(view) = views.get(rec) else { continue };
                    let cached = match view {
                        View::Constant(cb_addr, cb_size) if *cb_addr != 0 && *cb_size != 0 => {
                            hints_to_scan.push((*cb_addr, (*cb_size as usize).min(CBV_BYTES)));
                            CachedViewBuf::Constant(*cb_addr, *cb_size)
                        }
                        _ => {
                            let srv = matches!(view, View::Shader(..) | View::Placed(false, ..));
                            match crate::native::host::NativeHost::<B>::view_buffer_with_resources(view, &resources) {
                                Some((sb_addr, sb_size)) => {
                                    if srv && (sb_size as usize) <= SBUF_BYTES {
                                        hints_to_scan.push((sb_addr, sb_size as usize));
                                    }
                                    CachedViewBuf::Buffer { addr: sb_addr, size: sb_size, srv }
                                }
                                None => CachedViewBuf::Neither,
                            }
                        }
                    };
                    if let Some(ticket) = vvie_ticket(&rec) {
                        if view_buf_cache_is_static(view) {
                            static_record_buf_cache.insert(ticket, cached);
                        } else {
                            record_buf_cache.insert(ticket, cached);
                        }
                    }
                }
            }
            for i in 0..hints_to_scan.len() {
                let (addr, max_len) = hints_to_scan[i];
                scan_cbv(part, heap, addr, max_len, buf, map_cache);
            }
        }
    }
}

type TableRangeHint<B> = (Rc<NativeHeap<B>>, Rc<NativeHeap<B>>, usize, usize, Work);

/// Pre-deduplicated bindless sources collected at command-list recording time so submission sync
/// can feed `(cbv_addr, max_bytes)` and `(table_heap, range)` hints directly into [`HeapDrawScan`]
/// without re-walking every draw/dispatch command.
#[allow(dead_code)]
pub(crate) struct BindlessHints<B: GraphicsBackend> {
    cbv_addrs: Vec<(Rc<NativeHeap<B>>, u64, usize, Work)>,
    table_ranges: Vec<TableRangeHint<B>>,
    indices: Vec<(Rc<NativeHeap<B>>, usize, Work)>,
    seen_cbvs: HashSet<(u64, u64, usize, bool)>,
    seen_tables: HashSet<(u64, u64, usize, usize, bool)>,
    seen_indices: HashSet<(u64, usize, bool)>,
}

impl<B: GraphicsBackend> Default for BindlessHints<B> {
    fn default() -> Self {
        Self {
            cbv_addrs: Vec::new(),
            table_ranges: Vec::new(),
            indices: Vec::new(),
            seen_cbvs: HashSet::default(),
            seen_tables: HashSet::default(),
            seen_indices: HashSet::default(),
        }
    }
}

#[allow(dead_code)]
impl<B: GraphicsBackend> BindlessHints<B> {
    pub(crate) fn is_empty(&self) -> bool {
        self.cbv_addrs.is_empty() && self.table_ranges.is_empty() && self.indices.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.cbv_addrs.clear();
        self.table_ranges.clear();
        self.indices.clear();
        self.seen_cbvs.clear();
        self.seen_tables.clear();
        self.seen_indices.clear();
    }

    pub(crate) fn push_cbv(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        addr: u64,
        max_bytes: usize,
        work: Work,
    ) {
        let len = max_bytes.min(CBV_BYTES);
        if addr != 0 && len != 0 && self.seen_cbvs.insert((heap.start, addr, len, work == Work::Dispatches)) {
            self.cbv_addrs.push((heap.clone(), addr, len, work));
        }
    }

    pub(crate) fn push_table_range(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        table_heap: &Rc<NativeHeap<B>>,
        start: usize,
        count: usize,
        work: Work,
    ) {
        if count != 0
            && self
                .seen_tables
                .insert((heap.start, table_heap.start, start, count, work == Work::Dispatches))
        {
            self.table_ranges.push((heap.clone(), table_heap.clone(), start, count, work));
        }
    }

    pub(crate) fn push_index(&mut self, heap: &Rc<NativeHeap<B>>, index: usize, work: Work) {
        if index < heap.count
            && self.seen_indices.insert((heap.start, index, work == Work::Dispatches))
        {
            self.indices.push((heap.clone(), index, work));
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(crate) fn take_bake_scan_scratch(&mut self, fast: bool) -> HeapDrawScan<B> {
        let memory = self.host.memory();
        match self.bake_scan_scratch.take() {
            Some(mut s) => {
                s.prepare_reused(memory, fast);
                s
            }
            None => HeapDrawScan::new_fast(memory, fast),
        }
    }

    pub(crate) fn restore_bake_scan_scratch(&mut self, mut scan: HeapDrawScan<B>) {
        scan.clear_reuse(self.host.memory(), scan.fast);
        self.bake_scan_scratch = Some(scan);
    }

    /// Takes the 6-slot parallel list-scan worker pool (matches SYNC_THREADS; creates on first use).
    pub(crate) fn take_bake_scan_workers(&mut self, fast: bool) -> Box<[HeapDrawScan<B>; 6]> {
        let memory = self.host.memory();
        match self.bake_scan_workers.take() {
            Some(ws) => ws,
            None => Box::new(std::array::from_fn(|_| HeapDrawScan::new_worker(memory.clone(), fast))),
        }
    }

    /// Returns workers after merge; clears in place so the next submit reuses capacity.
    pub(crate) fn put_bake_scan_workers(&mut self, mut workers: Box<[HeapDrawScan<B>; 6]>) {
        let memory = self.host.memory();
        for w in workers.iter_mut() {
            w.clear_reuse(memory.clone(), w.fast);
        }
        self.bake_scan_workers = Some(workers);
    }

    /// Recycled submit-scoped table/CBV claim maps (avoids 16 Mutex/HashSet shards per submit).
    pub(crate) fn take_shared_table_dedup(&mut self) -> SharedTableScanDedup {
        let dedup = self.shared_table_dedup.take().unwrap_or_default();
        dedup.clear_reuse();
        dedup
    }

    pub(crate) fn put_shared_table_dedup(&mut self, dedup: SharedTableScanDedup) {
        self.shared_table_dedup = Some(dedup);
    }

    pub(in crate::native) fn held_textures_epoch(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(self.host.resources_epoch());
        mix(self.host.texture_give_ups());
        mix(crate::resource::object_epoch());
        mix(self.stats.detiles);
        mix(self.unloaded.len() as u64);
        mix(self.textures.len() as u64);
        mix(self.covered.len() as u64);
        h
    }

    pub(crate) fn finish_heap_draw_scan(&mut self, mut scan: HeapDrawScan<B>) {
        let Some(since) = scan.since else {
            self.restore_bake_scan_scratch(scan);
            return;
        };
        #[cfg(target_os = "macos")]
        let _ensure = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncNamedEnsure);
        // Park miss scratch on Title so Off/Verify ensure can reuse it while `scan` is borrowed.
        let mut misses = std::mem::take(&mut scan.ensure_misses);
        let mut miss_records = std::mem::take(&mut scan.ensure_miss_records);
        misses.clear();
        miss_records.clear();
        let mut all_ensured_clean = true;
        // Draws first: an entry a draw named too is shown by the time the dispatches' turn comes.
        for (part, work) in [(&mut scan.draws, Work::Draws), (&mut scan.dispatches, Work::Dispatches)] {
            for slot in &mut part.heaps {
                let Some(heap) = slot.heap.take() else { continue };
                slot.clear_bits();
                if slot.indices.is_empty() {
                    slot.draws = 0;
                    continue;
                }
                // Bitset/ordered scans often already produce sorted unique indices.
                if slot.indices.len() > 1 && !slot.indices.is_sorted() {
                    slot.indices.sort_unstable();
                }
                let ensured = self.ensure_heap_draw_sources_into(
                    &heap,
                    &slot.indices,
                    &slot.pipeline,
                    slot.draws,
                    work,
                    &mut misses,
                    &mut miss_records,
                );
                if ensured.still_null != 0 || ensured.not_uploaded != 0 {
                    all_ensured_clean = false;
                }
                slot.indices.clear();
                slot.draws = 0;
            }
        }
        let cur_frame = crate::frame::current();
        if all_ensured_clean
            && cur_frame != 0
            && !self.cold_heap_evict
            && !scan.held_ensured_candidates.is_empty()
        {
            let textures_epoch = self.held_textures_epoch();
            let image_mirrored_ver = self.host.image_mirrored_version();
            for key in scan.held_ensured_candidates.drain(..) {
                if let Some(e) = self.held_scanned.get(&key)
                    && e.6.validated_frame.get() == cur_frame
                {
                    e.6.ensured.set(Some(HeldEnsuredStamp {
                        frame: cur_frame,
                        seg_hash: held_seg_hash(e.1, e.3),
                        heap_epoch: held_found_heap_epoch(&e.2, image_mirrored_ver),
                        textures_epoch,
                    }));
                }
            }
        } else {
            scan.held_ensured_candidates.clear();
        }
        scan.ensure_misses = misses;
        scan.ensure_miss_records = miss_records;
        self.restore_bake_scan_scratch(scan);
        BAKE_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Submission-sync pass (`BAREMETAL_BAKE_SOURCES`, on unless `0`): scans `lists` and any
    /// already-held segments for heap-reading draws, deduplicating constant/parameter buffer reads
    /// and candidate heap indices across the submission so every referenced bindless texture is
    /// resident, mirrored and queued for upload before `probe_jobs` / `sync_dirty` runs (#230).
    /// Redundant hot probes of write-watch-clean textures are skipped in `textures::probe_watch`.
    pub(crate) fn keep_heap_draw_sources<'a>(&mut self, lists: impl Iterator<Item = &'a NativeList<B>>)
    where
        B: 'a,
    {
        self.keep_heap_draw_sources_in(lists, scan_fast_mode());
    }

    pub(crate) fn keep_heap_draw_sources_in<'a>(&mut self, lists: impl Iterator<Item = &'a NativeList<B>>, fast_mode: FastMode)
    where
        B: 'a,
    {
        if !super::switch::on(super::switch::BAKE_SOURCES) {
            return;
        }
        // Drop prior submission's ensure-pins before re-pinning what this pass keeps.
        self.clear_submission_pins();
        let mut scan = self.take_bake_scan_scratch(fast_mode == FastMode::On);
        {
            let _list_scan = ft::Timer::new(Metric::SyncNamedListScan);
            if fast_mode == FastMode::Verify {
                let collected: Vec<&NativeList<B>> = lists.collect();
                let mut fast_scan = HeapDrawScan::new_fast(self.host.memory(), true);
                for &list in &collected {
                    scan.visit_native_list(self, list);
                    fast_scan.visit_native_list(self, list);
                }
                let legacy_res = scan.found_sorted_by_work();
                let fast_res = fast_scan.found_sorted_by_work();
                if legacy_res != fast_res {
                    let mut scan2 = HeapDrawScan::new_fast(self.host.memory(), false);
                    for &list in &collected {
                        scan2.visit_native_list(self, list);
                    }
                    if scan2.found_sorted_by_work() == legacy_res {
                        ft::count(Metric::BakeScanFastMismatch, 1);
                        tracing::warn!(
                            legacy_draws = legacy_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                            fast_draws = fast_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                            legacy_dispatches = legacy_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                            fast_dispatches = fast_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                            "BAREMETAL_BAKE_SCAN_FAST=verify: fast scan disagreed with legacy scan"
                        );
                    } else {
                        tracing::debug!("BAREMETAL_BAKE_SCAN_FAST=verify: transient concurrent mutation during scan");
                    }
                }
            } else if fast_mode == FastMode::On && parallel_sync_named_enabled() {
                let collected: Vec<&NativeList<B>> = lists.collect();
                self.visit_lists_heap_draws(&collected, &mut scan);
            } else {
                for list in lists {
                    scan.visit_native_list(self, list);
                }
            }
        }
        self.scan_held(&mut scan);
        self.finish_heap_draw_scan(scan);
    }

    /// Scans `lists` into `scan`; ≥24 cmds → 6-way `bake_scan_workers` + shared table/CBV dedup.
    fn visit_lists_heap_draws(&mut self, lists: &[&NativeList<B>], scan: &mut HeapDrawScan<B>) {
        const PARALLEL_MIN_CMDS: usize = 24;
        const SLOTS: usize = 6;

        let total_cmds: usize = lists.iter().map(|l| native_list_scan_cmd_count(l)).sum();
        if total_cmds < PARALLEL_MIN_CMDS {
            for &list in lists {
                scan.visit_native_list(self, list);
            }
            return;
        }

        let chunk_size = total_cmds.div_ceil(SLOTS).clamp(8, 128);
        let mut work_items: Vec<KeepListScanChunk<B>> =
            Vec::with_capacity(total_cmds.div_ceil(chunk_size).saturating_add(lists.len()));
        for &list in lists {
            push_native_list_scan_chunks(list, chunk_size, &mut work_items);
        }
        if work_items.is_empty() {
            return;
        }

        self.host.begin_mirror_scope();
        // Reuse the main scan's readable map (capacity retained across submits).
        if scan.readable_cache.capacity() < 8 {
            scan.readable_cache = HashMap::with_capacity_and_hasher(8, Default::default());
        } else {
            scan.readable_cache.clear();
        }
        for &list in lists {
            warm_native_list_readable(self, list, &mut scan.readable_cache);
        }

        let resources_lock = std::sync::Mutex::new(());
        let shared_tables = self.take_shared_table_dedup();
        let fast = scan.fast;
        let memory = self.host.memory();
        let mut workers = self.take_bake_scan_workers(fast);
        let readable_ptr = &scan.readable_cache as *const _;
        let lock_ptr = &resources_lock as *const std::sync::Mutex<()>;
        let tables_ptr = &shared_tables as *const SharedTableScanDedup;
        for w in workers.iter_mut() {
            w.prepare_worker_reuse(memory.clone(), fast, readable_ptr, lock_ptr, tables_ptr);
        }

        use std::cell::UnsafeCell;
        let outs: [UnsafeCell<HeapDrawScan<B>>; SLOTS] = (*workers).map(UnsafeCell::new);
        struct Outs<B: PresentBackend + DescriptorBackend>(*const [UnsafeCell<HeapDrawScan<B>>; SLOTS]);
        // SAFETY: each slot claimed once; pointee lives until after join + merge.
        unsafe impl<B: PresentBackend + DescriptorBackend> Sync for Outs<B> {}
        struct Ctx<B: PresentBackend + DescriptorBackend> {
            title: *const Title<B>,
            work: *const [KeepListScanChunk<B>],
        }
        // SAFETY: `TITLE` is held (or released exclusively under `PREP_GATE`, which blocks every
        // other thread from entering `Title`); lists and warmed readable/resource tables stay
        // immutable for the duration of `helpers::run`, and `resources_lock` serializes `RefCell`
        // borrows of `host.resources` across workers.
        unsafe impl<B: PresentBackend + DescriptorBackend> Sync for Ctx<B> {}

        let outs_ptr = Outs(&outs);
        let ctx = Ctx {
            title: self as *const Title<B>,
            work: work_items.as_slice() as *const [KeepListScanChunk<B>],
        };
        let next_item = AtomicUsize::new(0);
        let next_slot = AtomicUsize::new(0);
        let worked: [AtomicBool; SLOTS] = std::array::from_fn(|_| AtomicBool::new(false));
        let work = || {
            let slot = next_slot.fetch_add(1, Ordering::Relaxed);
            if slot >= SLOTS {
                return;
            }
            let (outs_ref, ctx_ref) = (&outs_ptr, &ctx);
            // SAFETY: slot claimed once; outs/ctx live until join.
            let (local, title, items) = unsafe {
                (
                    &mut *(*outs_ref.0)[slot].get(),
                    &*ctx_ref.title,
                    &*ctx_ref.work,
                )
            };
            loop {
                let i = next_item.fetch_add(1, Ordering::Relaxed);
                let Some(chunk) = items.get(i) else { break };
                worked[slot].store(true, Ordering::Relaxed);
                match *chunk {
                    KeepListScanChunk::Slice { list, start, end } => {
                        // SAFETY: list outlives helpers::run (caller holds refs).
                        let list = unsafe { &*list };
                        local.visit_native_list_cmd_indices(
                            title,
                            list,
                            &list.heap_draw_cmds[start..end],
                        );
                    }
                    KeepListScanChunk::Whole(list) => {
                        // SAFETY: list outlives helpers::run (caller holds refs).
                        local.visit_native_list(title, unsafe { &*list });
                    }
                }
            }
        };
        let run_all = || {
            if !super::helpers::run(&work) {
                for _ in 0..SLOTS {
                    work();
                }
            }
        };
        // Under `BAREMETAL_OFFLOCK_PREP=1` / `BAREMETAL_TITLE_SPLIT=1`, release `TITLE` under
        // `PREP_GATE` while the 6 workers walk immutable closed command lists.
        if scan.fast
            && !scan.probe_only
            && !scan.has_trace_spec
            && crate::native::offlock_prep::should_unlock_bake_scan(
                crate::native::offlock_prep::unlock_enabled(),
                total_cmds,
            )
        {
            crate::native::glue::with_title_unlocked(run_all);
        } else {
            run_all();
        }
        let mut reused = outs.map(|cell| cell.into_inner());
        for (i, w) in reused.iter_mut().enumerate() {
            if !worked[i].load(Ordering::Relaxed) {
                continue;
            }
            scan.merge_from(w);
        }
        self.put_bake_scan_workers(Box::new(reused));
        self.put_shared_table_dedup(shared_tables);
        drop(resources_lock);
        drop(work_items);
    }

    /// Submission-sync pass accepting pre-deduplicated recording-time [`BindlessHints`] so callers
    /// that track `(cbv_addr, table_range)` sets during recording avoid re-walking draws at submit.
    #[allow(dead_code)]
    pub(crate) fn keep_heap_draw_sources_with_hints(&mut self, hints: &BindlessHints<B>) {
        if !super::switch::on(super::switch::BAKE_SOURCES) {
            return;
        }
        let mut scan = self.take_bake_scan_scratch(scan_fast_mode() == FastMode::On);
        {
            let _list_scan = ft::Timer::new(Metric::SyncNamedListScan);
            scan.visit_hints(self, hints);
        }
        self.scan_held(&mut scan);
        self.finish_heap_draw_scan(scan);
    }

    /// Scans the held segments into `scan`. With `BAREMETAL_BAKE_RESCAN_AGE=N` a segment scanned
    /// within the last `N` submissions is not read again (its constant buffers are what the scan
    /// reads, and the title does not rewrite those while the GPU still has the list); the heap
    /// indices found then are fed to the ensure step again, since the heap records and textures
    /// they name do change between submissions. `=verify` also rescans and counts
    /// (`bake_skip_missed`) the indices the cached ones lack.
    pub(crate) fn scan_held(&mut self, scan: &mut HeapDrawScan<B>) {
        self.scan_held_in(scan, held_once(), rescan_age(), HeldHashMode::from_switch());
    }

    /// [`Self::scan_held`] in the given modes. `BAREMETAL_BAKE_HELD_ONCE` keeps a segment's
    /// result across submissions until an overlapping pool remap, the segment, or its
    /// dependencies change (unrelated remaps keep the cache via [`held_pool_gen_ok`]).
    pub(crate) fn scan_held_in(&mut self, scan: &mut HeapDrawScan<B>, once: Option<bool>, age: Option<(u64, bool)>, hash_mode: HeldHashMode) {
        let _ = self.scan_held_in_stats(scan, once, age, hash_mode);
    }

    pub(crate) fn scan_held_in_stats(&mut self, scan: &mut HeapDrawScan<B>, once: Option<bool>, age: Option<(u64, bool)>, hash_mode: HeldHashMode) -> (u64, u64, u64) {
        #[cfg(target_os = "macos")]
        let _t = ft::Timer::new(Metric::SyncNamedScanHeld);
        let mut rs = std::mem::take(&mut self.held_reval_scratch);
        let probe = once.is_none();
        let hash_mode = if probe { HeldHashMode::Legacy } else { hash_mode };
        let Some((age, verify)) = once.map(|verify| (u64::MAX, verify)).or(age) else {
            rs.held.clear();
            rs.held.extend(self.held.segments().cloned());
            for list in &rs.held {
                scan.visit_native_list(self, list);
            }
            rs.held.clear();
            self.held_reval_scratch = rs;
            return (0, 0, 0);
        };
        let serial = self.sync_serial;
        let pool_gen = self.host.memory().generation();
        let cur_frame = crate::frame::current();
        let skip_same_frame = held_reval_once_a_frame() && !verify && !probe && cur_frame != 0;
        let mut cache = std::mem::take(&mut self.held_scanned);
        cache.retain(|_, (w, ..)| w.strong_count() > 0);
        rs.pool_since.clear();
        rs.held.clear();
        let mut skipped = 0u64;
        // Same-frame absorb after first validation — borrow warm segments with no Rc clone,
        // and only clone/revalidate the remaining non-warm segments on partial warm hits.
        if skip_same_frame {
            let mut all_warm = true;
            rs.warm_keys.clear();
            for list in self.held.segments() {
                if !list.has_heap_work() {
                    continue;
                }
                let key = Rc::as_ptr(list) as usize;
                let warm = cache.get(&key).is_some_and(|e| {
                    e.6.hash_mode == hash_mode
                        && serial.saturating_sub(e.1) <= age
                        && e.6.validated_frame.get() == cur_frame
                        && held_pool_gen_ok(
                            &self.host.memory(),
                            &e.4,
                            &e.6,
                            pool_gen,
                            &mut rs.pool_since,
                        )
                });
                if warm {
                    rs.warm_keys.push(key);
                } else {
                    all_warm = false;
                    rs.held.push(Rc::clone(list));
                }
            }
            let dedup_ensured = !rs.warm_keys.is_empty() && !self.cold_heap_evict;
            let textures_epoch = dedup_ensured.then(|| self.held_textures_epoch());
            let image_mirrored_ver = self.host.image_mirrored_version();
            for &key in &rs.warm_keys {
                if let Some(e) = cache.get(&key) {
                    e.6.pool_gen.set(pool_gen);
                    skipped += 1;
                    if let Some(tex_ep) = textures_epoch
                        && e.6.ensured.get()
                            == Some(HeldEnsuredStamp {
                                frame: cur_frame,
                                seg_hash: held_seg_hash(e.1, e.3),
                                heap_epoch: held_found_heap_epoch(&e.2, image_mirrored_ver),
                                textures_epoch: tex_ep,
                            })
                    {
                        continue;
                    }
                    scan.absorb(self, &e.2);
                    if !self.cold_heap_evict {
                        scan.held_ensured_candidates.push(key);
                    }
                }
            }
            rs.warm_keys.clear();
            if all_warm {
                self.held_scanned = cache;
                rs.held.clear();
                self.held_reval_scratch = rs;
                #[cfg(target_os = "macos")]
                {
                    ft::count(Metric::BakeHeldScanned, 0);
                    ft::count(Metric::BakeHeldSkipped, skipped);
                    ft::count(Metric::BakeHeldRevalidated, 0);
                    ft::count(Metric::BakeHeldChanged, 0);
                }
                return (0, skipped, 0);
            }
        } else {
            rs.held.extend(self.held.segments().cloned());
        }
        // A buffer's hash once per submission, whichever segments list it; table record ranges
        // likewise, since many held segments bind the same ranges.
        let HeldRevalScratch {
            held,
            hashed,
            records_hashed,
            scratch,
            readable_heaps,
            reval_tlb,
            pool_since,
            ..
        } = &mut rs;
        hashed.clear();
        records_hashed.clear();
        readable_heaps.clear();
        let (mut revalidated, mut changed) = (0u64, 0u64);
        let mut missed_segs = 0u64;
        let (mut scanned, mut missed) = (0u64, 0u64);
        let (mut races, mut twice_segs, mut twice_missed) = (0u64, 0u64, 0u64);
        let mut sub = self
            .held_scan_scratch
            .take()
            .unwrap_or_else(|| HeapDrawScan::new_fast(self.host.memory(), false));
        let sub_fast = scan.fast;
        std::mem::swap(&mut scan.static_record_buf_cache, &mut sub.static_record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache, &mut sub.record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache_epoch, &mut sub.record_buf_cache_epoch);
        sub.clear_reuse(self.host.memory(), sub_fast);
        if !probe && held.len() >= 2 && sub_fast && parallel_held_reval_enabled() {
            self.prehash_held_reval(
                held,
                &cache,
                pool_gen,
                hash_mode,
                serial,
                age,
                skip_same_frame.then_some(cur_frame),
                hashed,
                records_hashed,
                reval_tlb,
                readable_heaps,
                pool_since,
            );
        }
        let mut fresh_indices: Vec<usize> = Vec::new();
        let mut fresh_keys: HashSet<usize> = HashSet::default();
        for (n, list) in held.iter().enumerate() {
            if !list.has_heap_work() {
                continue;
            }
            // Verify only: two scans back to back, independent of the cache, tell a title writing
            // under us (they differ) from a stale cache.
            if verify && n % 16 == 0 {
                let set = |f: HeapFound<B>| -> std::collections::BTreeSet<(u64, usize)> {
                    f.iter().flat_map(|(h, ix, ..)| ix.iter().map(|&i| (h.start, i))).collect()
                };
                let a = set(self.fresh_found(&mut sub, list, hash_mode).0);
                let b = set(self.fresh_found(&mut sub, list, hash_mode).0);
                let d = a.symmetric_difference(&b).count() as u64;
                twice_segs += u64::from(d != 0);
                twice_missed += d;
            }
            let key = Rc::as_ptr(list) as usize;
            // Kept while hash_mode/age match and either pool_gen matches or changed_since shows no
            // overlap with this segment's buffers / table records / texture-index words.
            let hit = match cache.get(&key).filter(|e| {
                e.6.hash_mode == hash_mode && serial.saturating_sub(e.1) <= age
            }) {
                Some(e) if !probe => {
                    if !held_pool_gen_ok(&self.host.memory(), &e.4, &e.6, pool_gen, pool_since) {
                        changed += 1;
                        None
                    } else if skip_same_frame && e.6.validated_frame.get() == cur_frame {
                        e.6.pool_gen.set(pool_gen);
                        Some(&e.2)
                    } else if self.held_unchanged(
                        &e.4,
                        &e.6,
                        hashed,
                        records_hashed,
                        scratch,
                        sub_fast,
                        reval_tlb,
                        readable_heaps,
                    ) {
                        e.6.pool_gen.set(pool_gen);
                        e.6.validated_frame.set(cur_frame);
                        revalidated += 1;
                        Some(&e.2)
                    } else {
                        changed += 1;
                        None
                    }
                }
                Some(e) => (self.probe_fp(list) == e.3).then_some(&e.2),
                None => {
                    if cache.contains_key(&key) {
                        changed += 1;
                    }
                    None
                }
            };
            if let Some(found) = hit {
                skipped += 1;
                scan.absorb(self, found);
                if skip_same_frame && !self.cold_heap_evict {
                    scan.held_ensured_candidates.push(key);
                }
                if verify {
                    let (fresh, _, fresh_bufs, _) =
                        self.fresh_found(&mut sub, list, hash_mode);
                    let mut seg_missed = 0u64;
                    for (heap, indices, ..) in &fresh {
                        for &i in indices {
                            let known = found.iter().any(|f| f.0.start == heap.start && f.1.contains(&i));
                            seg_missed += u64::from(!known && !scan.has_index(heap.start, i));
                        }
                    }
                    if seg_missed != 0 {
                        missed += seg_missed;
                        missed_segs += 1;
                        let entry = cache.get_mut(&key).expect("hit came from the cache");
                        entry.5 += 1;
                        let (race, settled) = self.held_race(&entry.4, &fresh_bufs, hashed, scratch, hash_mode);
                        races += u64::from(race);
                        self.warn_held_miss(list, seg_missed, serial - entry.1, entry.5, &entry.4, &fresh_bufs, race, settled);
                    }
                }
                continue;
            }
            if fresh_keys.insert(key) {
                fresh_indices.push(n);
            }
        }
        if fresh_indices.len() >= 2 && !probe && !verify && parallel_held_reval_enabled() {
            let fresh_lists: Vec<&NativeList<B>> =
                fresh_indices.iter().map(|&idx| &*held[idx]).collect();
            let results = self.fresh_found_parallel(
                &fresh_lists,
                hash_mode,
                sub_fast,
                &mut scan.readable_cache,
            );
            for (&idx, (found, fp, bufs, deps)) in fresh_indices.iter().zip(results) {
                let list = &held[idx];
                let key = Rc::as_ptr(list) as usize;
                scanned += 1;
                scan.absorb(self, &found);
                cache.insert(key, (Rc::downgrade(list), serial, found, fp, bufs, 0, deps));
                if skip_same_frame && !self.cold_heap_evict {
                    scan.held_ensured_candidates.push(key);
                }
            }
        } else {
            for &idx in &fresh_indices {
                let list = &held[idx];
                let key = Rc::as_ptr(list) as usize;
                scanned += 1;
                let (found, fp, bufs, deps) = self.fresh_found(&mut sub, list, hash_mode);
                scan.absorb(self, &found);
                cache.insert(key, (Rc::downgrade(list), serial, found, fp, bufs, 0, deps));
                if skip_same_frame && !self.cold_heap_evict {
                    scan.held_ensured_candidates.push(key);
                }
            }
        }
        std::mem::swap(&mut scan.static_record_buf_cache, &mut sub.static_record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache, &mut sub.record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache_epoch, &mut sub.record_buf_cache_epoch);
        sub.clear_reuse(self.host.memory(), false);
        self.held_scan_scratch = Some(sub);
        self.held_scanned = cache;
        // The lists themselves are not kept alive past the scan.
        rs.held.clear();
        self.held_reval_scratch = rs;
        #[cfg(target_os = "macos")]
        {
            ft::count(Metric::BakeHeldScanned, scanned);
            ft::count(Metric::BakeHeldSkipped, skipped);
            ft::count(Metric::BakeHeldRevalidated, revalidated);
            ft::count(Metric::BakeHeldChanged, changed);
            ft::count(Metric::BakeSkipMissed, missed);
            ft::count(Metric::BakeHeldMissedSegs, missed_segs);
            ft::count(Metric::BakeHeldRace, races);
            ft::count(Metric::BakeHeldTwiceDiffers, twice_segs);
            ft::count(Metric::BakeHeldTwiceMissed, twice_missed);
        }
        if missed != 0 {
            tracing::warn!(missed, "BAREMETAL_BAKE_RESCAN_AGE or BAREMETAL_BAKE_HELD_ONCE: a skipped held segment would have missed textures");
        }
        (scanned, skipped, revalidated)
    }

    #[cfg(test)]
    pub(crate) fn fresh_found_for_tests(
        &self,
        list: &NativeList<B>,
        hash_mode: HeldHashMode,
    ) -> (Vec<BufRec>, HeldDeps<B>) {
        let mut sub = HeapDrawScan::new_fast(self.host.memory(), true);
        let (_, _, bufs, deps) = self.fresh_found(&mut sub, list, hash_mode);
        (bufs, deps)
    }

    #[cfg(test)]
    pub(crate) fn held_unchanged_for_tests(&self, bufs: &[BufRec], deps: &HeldDeps<B>) -> bool {
        let mut hashed = HashMap::default();
        let mut records_hashed = HashMap::default();
        let mut scratch = Vec::new();
        let mut map_cache = MapCache::default();
        let mut readable_heaps = HashMap::default();
        self.held_unchanged(
            bufs,
            deps,
            &mut hashed,
            &mut records_hashed,
            &mut scratch,
            true,
            &mut map_cache,
            &mut readable_heaps,
        )
    }

    /// What one segment's draws and dispatches name, scanned on its own using `sub` scratch.
    fn fresh_found(
        &self,
        sub: &mut HeapDrawScan<B>,
        list: &NativeList<B>,
        hash_mode: HeldHashMode,
    ) -> (HeapFound<B>, u64, Vec<BufRec>, HeldDeps<B>) {
        sub.clear_reuse_keep_caches();
        sub.bufs = Some(Vec::new());
        sub.deps = Some(HeldDeps::new(
            hash_mode,
            self.host.memory().generation(),
            crate::frame::current(),
            false,
        ));
        // The caller's scan opens the mirror scope when it absorbs this.
        sub.since = Some(std::time::Instant::now());
        sub.visit_native_list(self, list);
        let deps = sub.deps.take().expect("set above");
        let fp = deps_fp(sub.fp.get(), &deps);
        let bufs = sub.bufs.take().unwrap_or_default();
        (sub.take_found(), fp, bufs, deps)
    }

    /// Worker-safe variant of [`Self::fresh_found`]: performs zero `Rc::clone` and defers
    /// `deps_fp` + `Rc` upgrades to the main thread after `helpers::run` joins.
    fn fresh_found_worker(
        &self,
        sub: &mut HeapDrawScan<B>,
        list: &NativeList<B>,
        hash_mode: HeldHashMode,
    ) -> WorkerFreshResult<B> {
        sub.clear_reuse_keep_caches();
        sub.bufs = Some(Vec::new());
        sub.deps = Some(HeldDeps::new(
            hash_mode,
            self.host.memory().generation(),
            crate::frame::current(),
            true,
        ));
        sub.since = Some(std::time::Instant::now());
        sub.visit_native_list(self, list);
        let deps = sub.deps.take().expect("set above");
        let raw_fp = sub.fp.get();
        let bufs = sub.bufs.take().unwrap_or_default();
        (sub.take_found_worker(), raw_fp, bufs, deps)
    }

    /// Parallel fresh held-segment scan across the 6 persistent `bake_scan_workers`, preserving
    /// exact per-segment isolation (`shared_table_dedup = None`) and deterministic output order.
    fn fresh_found_parallel(
        &mut self,
        lists: &[&NativeList<B>],
        hash_mode: HeldHashMode,
        fast: bool,
        readable_cache: &mut HashMap<u64, bool>,
    ) -> Vec<(HeapFound<B>, u64, Vec<BufRec>, HeldDeps<B>)> {
        const SLOTS: usize = 6;

        self.host.begin_mirror_scope();
        if readable_cache.capacity() < 8 {
            *readable_cache = HashMap::with_capacity_and_hasher(8, Default::default());
        } else {
            readable_cache.clear();
        }
        for &list in lists {
            warm_native_list_readable(self, list, readable_cache);
        }

        let resources_lock = std::sync::Mutex::new(());
        let memory = self.host.memory();
        let mut workers = self.take_bake_scan_workers(fast);
        let readable_ptr = readable_cache as *const HashMap<u64, bool>;
        let lock_ptr = &resources_lock as *const std::sync::Mutex<()>;
        for w in workers.iter_mut() {
            w.prepare_worker_reuse_isolated(memory.clone(), fast, readable_ptr, lock_ptr);
        }

        use std::cell::UnsafeCell;
        let worker_cells: [UnsafeCell<HeapDrawScan<B>>; SLOTS] = (*workers).map(UnsafeCell::new);
        let result_cells: Vec<UnsafeCell<Option<WorkerFreshResult<B>>>> =
            (0..lists.len()).map(|_| UnsafeCell::new(None)).collect();

        struct WorkerOuts<B: PresentBackend + DescriptorBackend>(
            *const [UnsafeCell<HeapDrawScan<B>>; SLOTS],
        );
        // SAFETY: each slot index `0..SLOTS` is claimed at most once; pointee lives until join.
        unsafe impl<B: PresentBackend + DescriptorBackend> Sync for WorkerOuts<B> {}

        struct FreshOuts<B: PresentBackend + DescriptorBackend>(
            *const [UnsafeCell<Option<WorkerFreshResult<B>>>],
        );
        // SAFETY: each item index `0..lists.len()` is claimed at most once; pointee lives until join.
        unsafe impl<B: PresentBackend + DescriptorBackend> Sync for FreshOuts<B> {}

        struct FreshCtx<B: PresentBackend + DescriptorBackend> {
            title: *const Title<B>,
            lists: *const [*const NativeList<B>],
        }
        // SAFETY: `TITLE` is held (or released exclusively under `PREP_GATE`, blocking other
        // threads from entering `Title`); held `NativeList`s remain immutable and live until join.
        unsafe impl<B: PresentBackend + DescriptorBackend> Sync for FreshCtx<B> {}

        let total_cmds: usize = lists.iter().map(|l| native_list_scan_cmd_count(l)).sum();
        let list_ptrs: Vec<*const NativeList<B>> = lists.iter().map(|&l| l as *const _).collect();
        let worker_outs = WorkerOuts(&worker_cells);
        let fresh_outs = FreshOuts(result_cells.as_slice() as *const _);
        let ctx = FreshCtx {
            title: self as *const Title<B>,
            lists: list_ptrs.as_slice() as *const _,
        };
        let next_slot = AtomicUsize::new(0);
        let next_item = AtomicUsize::new(0);
        let work = || {
            let slot = next_slot.fetch_add(1, Ordering::Relaxed);
            if slot >= SLOTS {
                return;
            }
            let (w_ref, r_ref, ctx_ref) = (&worker_outs, &fresh_outs, &ctx);
            // SAFETY: `slot` is exclusive to this worker; `ctx` and `r_ref` outlive `helpers::run`.
            let (local, title, ptrs) = unsafe {
                (
                    &mut *(*w_ref.0)[slot].get(),
                    &*ctx_ref.title,
                    &*ctx_ref.lists,
                )
            };
            loop {
                let i = next_item.fetch_add(1, Ordering::Relaxed);
                let Some(&list_ptr) = ptrs.get(i) else { break };
                // SAFETY: `list_ptr` points to a live held `NativeList` owned by the caller;
                // output slot `i` is claimed exclusively by this `fetch_add`.
                let res = unsafe { title.fresh_found_worker(local, &*list_ptr, hash_mode) };
                unsafe {
                    *(*r_ref.0)[i].get() = Some(res);
                }
            }
        };
        let run_all = || {
            if !super::helpers::run(&work) {
                for _ in 0..SLOTS {
                    work();
                }
            }
        };
        if fast
            && heap_draw_trace_spec().is_none()
            && crate::native::offlock_prep::should_unlock_bake_scan(
                crate::native::offlock_prep::unlock_enabled(),
                total_cmds,
            )
        {
            crate::native::glue::with_title_unlocked(run_all);
        } else {
            run_all();
        }

        let mut reused = worker_cells.map(|cell| cell.into_inner());
        for w in &mut reused {
            w.worker = false;
            w.readable_cache_ptr = None;
            w.resources_lock = None;
        }
        self.put_bake_scan_workers(Box::new(reused));
        drop(resources_lock);
        drop(list_ptrs);

        // Main thread: upgrade deferred raw pointers to `Rc` and fold `deps_fp` in exact order.
        let mut out = Vec::with_capacity(result_cells.len());
        for cell in result_cells {
            let (raw_found, raw_fp, bufs, mut deps) =
                cell.into_inner().expect("every fresh segment scanned");
            deps.upgrade_worker_records();
            let fp = deps_fp(raw_fp, &deps);
            let found = upgrade_worker_found(raw_found);
            out.push((found, fp, bufs, deps));
        }
        out
    }

    /// Prefill `records_hashed`/`hashed` from eligible held cache spans (main-thread validate, ≤4 workers hash).
    #[allow(clippy::too_many_arguments)]
    fn prehash_held_reval(
        &self,
        held: &[Rc<NativeList<B>>],
        cache: &HashMap<
            usize,
            (
                std::rc::Weak<NativeList<B>>,
                u64,
                HeapFound<B>,
                u64,
                Vec<BufRec>,
                u32,
                HeldDeps<B>,
            ),
        >,
        pool_gen: u64,
        hash_mode: HeldHashMode,
        serial: u64,
        age: u64,
        skip_frame: Option<u64>,
        hashed: &mut HashMap<(u64, usize, bool), HeldHash>,
        records_hashed: &mut HashMap<(u64, usize, usize), HeldHash>,
        map_cache: &mut MapCache,
        readable_heaps: &mut HashMap<u64, bool>,
        pool_since: &mut HashMap<u64, Option<Vec<(usize, usize)>>>,
    ) {
        struct RecJob {
            key: (u64, usize, usize),
            base: *const u8,
            step: u64,
            at: usize,
            end: usize,
            kind_is_resource: bool,
        }
        // SAFETY: jobs hold only validated readable pointers; workers volatile-read them and write
        // disjoint output slots; `helpers::run` joins before this stack frame returns.
        unsafe impl Sync for RecJob {}

        struct BufJob {
            key: (u64, usize, bool),
            ptr: *const u8,
            len: usize,
        }
        // SAFETY: same contract as `RecJob` — main-thread `resolve_linear` validated each span.
        unsafe impl Sync for BufJob {}

        let mut seen_rec = HashSet::default();
        let mut seen_buf = HashSet::default();
        let mut rec_jobs: Vec<RecJob> = Vec::new();
        let mut buf_jobs: Vec<BufJob> = Vec::new();
        let mut total_bytes = 0usize;
        let memory = self.host.memory();

        for list in held {
            let key = Rc::as_ptr(list) as usize;
            let Some(e) = cache.get(&key) else { continue };
            if e.6.hash_mode != hash_mode
                || serial.saturating_sub(e.1) > age
                || skip_frame.is_some_and(|f| e.6.validated_frame.get() == f)
                || !held_pool_gen_ok(&memory, &e.4, &e.6, pool_gen, pool_since)
            {
                continue;
            }
            for (heap, at, end, _) in &e.6.records {
                let span = (heap.start, *at, *end);
                if !seen_rec.insert(span) {
                    continue;
                }
                if *end > heap.count {
                    continue;
                }
                let readable = *readable_heaps
                    .entry(heap.start)
                    .or_insert_with(|| self.host.records_readable_heap(heap));
                if !readable {
                    continue;
                }
                let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
                total_bytes = total_bytes.saturating_add((*end - *at).saturating_mul(step as usize));
                rec_jobs.push(RecJob {
                    key: span,
                    base: heap.start as *const u8,
                    step,
                    at: *at,
                    end: *end,
                    kind_is_resource: heap.kind == HeapKind::Resource,
                });
            }
            // Pointer-path buffer hashes match `held_unchanged` only for Legacy/Fast.
            if matches!(hash_mode, HeldHashMode::Legacy | HeldHashMode::Fast) {
                for b in &e.4 {
                    let span = (b.addr, b.len, b.fallback);
                    if !seen_buf.insert(span) {
                        continue;
                    }
                    let Some((_, ptr)) = resolve_linear(&memory, map_cache, b.addr, b.len as u64) else {
                        continue;
                    };
                    total_bytes = total_bytes.saturating_add(b.len);
                    buf_jobs.push(BufJob {
                        key: span,
                        ptr,
                        len: b.len,
                    });
                }
            }
        }

        let items = rec_jobs.len() + buf_jobs.len();
        if items == 0 || (total_bytes < 4096 && items < 8) {
            return;
        }

        let rec_out: Vec<std::cell::UnsafeCell<HeldHash>> =
            (0..rec_jobs.len()).map(|_| std::cell::UnsafeCell::new(HeldHash::default())).collect();
        let buf_out: Vec<std::cell::UnsafeCell<HeldHash>> =
            (0..buf_jobs.len()).map(|_| std::cell::UnsafeCell::new(HeldHash::default())).collect();

        struct OutRec(*const [std::cell::UnsafeCell<HeldHash>]);
        // SAFETY: each index is claimed once; workers write only their claimed slots.
        unsafe impl Sync for OutRec {}
        struct OutBuf(*const [std::cell::UnsafeCell<HeldHash>]);
        // SAFETY: same as `OutRec`.
        unsafe impl Sync for OutBuf {}

        let rec_jobs = &rec_jobs[..];
        let buf_jobs = &buf_jobs[..];
        let out_rec = &OutRec(rec_out.as_slice());
        let out_buf = &OutBuf(buf_out.as_slice());
        let next = AtomicUsize::new(0);
        const PARTS: usize = super::SYNC_THREADS;
        let work = || {
            let out_rec = out_rec;
            let out_buf = out_buf;
            loop {
                let p = next.fetch_add(1, Ordering::Relaxed);
                if p >= PARTS {
                    break;
                }
                let rec_n = rec_jobs.len();
                let buf_n = buf_jobs.len();
                let total = rec_n + buf_n;
                let step = total.div_ceil(PARTS);
                let start = p * step;
                let end = (start + step).min(total);
                for i in start..end {
                    if i < rec_n {
                        let job = &rec_jobs[i];
                        let h = hash_readable_record_span(
                            job.base,
                            job.step,
                            job.at,
                            job.end,
                            job.kind_is_resource,
                            hash_mode,
                        );
                        // SAFETY: part `p` owns `start..end`; `i` is unique to this claim.
                        unsafe {
                            *(&*out_rec.0)[i].get() = h;
                        }
                    } else {
                        let job = &buf_jobs[i - rec_n];
                        let h = if hash_mode == HeldHashMode::Fast {
                            hash_ptr_fast(job.ptr, job.len)
                        } else {
                            hash_ptr_legacy(job.ptr, job.len)
                        };
                        // SAFETY: as above for buffer output slots.
                        unsafe {
                            *(&*out_buf.0)[i - rec_n].get() = h;
                        }
                    }
                }
            }
        };
        let ran = if crate::native::offlock_prep::should_unlock_bake_scan(
            crate::native::offlock_prep::unlock_enabled(),
            items,
        ) {
            crate::native::glue::with_title_unlocked(|| super::helpers::run(&work))
        } else {
            super::helpers::run(&work)
        };
        if !ran {
            return;
        }
        for (i, job) in rec_jobs.iter().enumerate() {
            // SAFETY: `helpers::run` joined; slot `i` was written by exactly one worker.
            let h = unsafe { *rec_out[i].get() };
            ft::count(Metric::HeldRevalRecordCount, job.end.saturating_sub(job.at) as u64);
            records_hashed.insert(job.key, h);
        }
        for (i, job) in buf_jobs.iter().enumerate() {
            // SAFETY: as above for buffer slots.
            let h = unsafe { *buf_out[i].get() };
            ft::count(Metric::HeldRevalBytes, job.len as u64);
            hashed.insert(job.key, h);
        }
    }

    /// Whether everything a segment's scan read still reads the same: its buffers' bytes (hashed
    /// once per submission in `hashed`), the table records and the texture-index words. Those and
    /// the list's own roots are all a scan depends on.
    #[allow(clippy::too_many_arguments)]
    fn held_unchanged(
        &self,
        bufs: &[BufRec],
        deps: &HeldDeps<B>,
        hashed: &mut HashMap<(u64, usize, bool), HeldHash>,
        records_hashed: &mut HashMap<(u64, usize, usize), HeldHash>,
        scratch: &mut Vec<u8>,
        sub_fast: bool,
        map_cache: &mut MapCache,
        readable_heaps: &mut HashMap<u64, bool>,
    ) -> bool {
        let memory = self.host.memory();
        let mode = deps.hash_mode;
        {
            let _t = ft::Timer::new(Metric::HeldRevalRecords);
            for (heap, at, end, hash) in &deps.records {
                let now = *records_hashed.entry((heap.start, *at, *end)).or_insert_with(|| {
                    ft::count(Metric::HeldRevalRecordCount, end.saturating_sub(*at) as u64);
                    if sub_fast
                        && *end <= heap.count
                        && *readable_heaps
                            .entry(heap.start)
                            .or_insert_with(|| self.host.records_readable_heap(heap))
                    {
                        let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
                        let load_dep = |index: usize| -> [u8; 12] {
                            let handle = heap.start + index as u64 * step;
                            // SAFETY: `readable_heaps` confirmed `0..heap.count` is readable and `*end <= heap.count`.
                            let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
                            let mut r: [u8; 12] = head[..12].try_into().expect("12 bytes");
                            if is_direct_guest(&r) && heap.kind == HeapKind::Resource {
                                r[4..8].copy_from_slice(&head[12..16]);
                            }
                            r
                        };
                        match mode {
                            HeldHashMode::Fast | HeldHashMode::Wide => {
                                let mut h = 0u64;
                                for index in *at..*end {
                                    let r = load_dep(index);
                                    h = fold_record_wide(h, &r);
                                }
                                HeldHash::new(h)
                            }
                            HeldHashMode::Legacy => {
                                let mut h = 0u64;
                                for index in *at..*end {
                                    let r = load_dep(index);
                                    h = fold_record(h, &r);
                                }
                                HeldHash::new(h)
                            }
                            HeldHashMode::Verify => {
                                let mut acc = HeldHash::default();
                                for index in *at..*end {
                                    let r = load_dep(index);
                                    acc = fold_record_verify(acc, &r);
                                }
                                acc
                            }
                        }
                    } else {
                        let mut index = *at;
                        self.host.fold_entry_records(heap, *at, *end, HeldHash::default(), |acc, raw| {
                            let r = dep_record(&self.host, heap, index, *raw, None, None);
                            index += 1;
                            match mode {
                                HeldHashMode::Legacy => HeldHash::new(fold_record(acc.used, &r)),
                                HeldHashMode::Wide => HeldHash::new(fold_record_wide(acc.used, &r)),
                                HeldHashMode::Fast => HeldHash::new(fold_record_fast(acc.used, &r)),
                                HeldHashMode::Verify => fold_record_verify(acc, &r),
                            }
                        })
                    }
                });
                if !mode.matches(*hash, now, Metric::HeldHashRecordDisagreements) {
                    return false;
                }
            }
        }
        {
            let _t = ft::Timer::new(Metric::HeldRevalWords);
            for &(addr, was) in &deps.words {
                let current = if sub_fast
                    && let Some((_, ptr)) = resolve_linear(&memory, map_cache, addr, 4)
                {
                    // SAFETY: `ptr..ptr+4` is linearly mapped in this pool.
                    Some(unsafe { ptr.cast::<[u8; 4]>().read_volatile() })
                } else {
                    let mut word = [0; 4];
                    read_title_bytes(&memory, addr, &mut word).then_some(word)
                };
                if current != was {
                    return false;
                }
            }
        }
        let _t = ft::Timer::new(Metric::HeldRevalBufs);
        bufs.iter().all(|b| {
            let now = *hashed
                .entry((b.addr, b.len, b.fallback))
                .or_insert_with(|| {
                    ft::count(Metric::HeldRevalBytes, b.len as u64);
                    if sub_fast
                        && (mode == HeldHashMode::Legacy || mode == HeldHashMode::Fast)
                        && let Some((_, ptr)) = resolve_linear(&memory, map_cache, b.addr, b.len as u64)
                    {
                        if mode == HeldHashMode::Fast {
                            hash_ptr_fast(ptr, b.len)
                        } else {
                            hash_ptr_legacy(ptr, b.len)
                        }
                    } else {
                        let n = read_buffer(&memory, scratch, b.addr, b.len, b.fallback);
                        mode.bytes(&scratch[..n])
                    }
                });
            mode.matches(b.hash, now, Metric::HeldHashBufferDisagreements)
        })
    }

    /// `verify` only: whether a buffer that differs from the cache had read equal to it in
    /// `held_unchanged` (`hashed`, one read per submission) yet differs in the fresh scan, so it
    /// changed between the two reads; and whether a third read, taken now, matches the fresh one.
    fn held_race(&self, cached: &[BufRec], fresh: &[BufRec], hashed: &HashMap<(u64, usize, bool), HeldHash>, scratch: &mut Vec<u8>, mode: HeldHashMode) -> (bool, bool) {
        let memory = self.host.memory();
        let (mut race, mut settled) = (false, true);
        for f in fresh {
            let Some(old) = cached.iter().find(|c| c.addr == f.addr && c.len == f.len).filter(|c| c.hash.used != f.hash.used) else { continue };
            race |= hashed.get(&(f.addr, f.len, f.fallback)).is_some_and(|h| h.used == old.hash.used);
            let n = read_buffer(&memory, scratch, f.addr, f.len, f.fallback);
            settled &= mode.bytes(&scratch[..n]).used == f.hash.used;
        }
        (race, settled)
    }

    /// `verify` only: why a cached segment scan lacked `missed` indices, rate limited.
    /// A held segment is built once per submission and run once, so it has no execute count: it
    /// waits on fences or memory values, and `age` is how many submissions it has waited.
    fn warn_held_miss(&self, list: &NativeList<B>, missed: u64, age: u64, misses: u32, cached: &[BufRec], fresh: &[BufRec], race: bool, settled: bool) {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Relaxed);
        if n >= 64 && !n.is_power_of_two() {
            return;
        }
        let draws = list.cmds.iter().filter(|c| matches!(c, Cmd::Draw { binding: Some(_), heaps: (Some(_), _), .. })).count();
        let indirect = list.cmds.iter().filter(|c| matches!(c, Cmd::Draw { indirect: Some(_), .. })).count();
        let diff: Vec<String> = fresh
            .iter()
            .filter_map(|f| {
                let old = cached.iter().find(|c| c.addr == f.addr && c.len == f.len);
                (old.is_none_or(|c| c.hash.used != f.hash.used)).then(|| {
                    format!(
                        "{:#x}+{} {} pool={} {}",
                        f.addr,
                        f.len,
                        f.src,
                        f.pool.map_or("none".into(), |p| p.to_string()),
                        old.map_or("new".into(), |c| format!("{:016x}->{:016x}", c.hash.used, f.hash.used))
                    )
                })
            })
            .collect();
        tracing::warn!(
            missed,
            submissions_since_scan = age,
            segment_misses = misses,
            cmds = list.cmds.len(),
            heap_draws = draws,
            indirect_draws = indirect,
            buffers = fresh.len(),
            changed_buffers = diff.len(),
            race,
            rehash_matches_fresh = settled,
            changed = ?diff.iter().take(6).collect::<Vec<_>>(),
            n = n + 1,
            "BAREMETAL_BAKE_HELD_ONCE=verify: a held segment's cached scan lacked textures; its buffers changed"
        );
    }

    /// The hash of what [`Self::fresh_found`] would read, without searching it for indices.
    fn probe_fp(&self, list: &NativeList<B>) -> u64 {
        let mut sub = HeapDrawScan::new(self.host.memory());
        sub.since = Some(std::time::Instant::now());
        sub.probe_only = true;
        // The texture-index records and words (#797's base view among them) are not in the
        // buffers' hash: fold them in as `fresh_found` does.
        sub.deps = Some(HeldDeps::new(
            HeldHashMode::Legacy,
            self.host.memory().generation(),
            0,
            false,
        ));
        sub.visit_native_list(self, list);
        deps_fp(sub.fp.get(), sub.deps.as_ref().expect("set above"))
    }

    /// Ensures each texture named by `indices` in `heap` is on the host, mirrored at its current
    /// record and resource version, and marked heap-read. Counted in [`BAKE`].
    #[cfg(test)]
    pub(crate) fn heap_draw_sources(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
    ) -> Sources {
        self.ensure_sources_in(heap, indices, pipeline, 1, Work::Draws, None)
    }

    fn ensure_heap_draw_sources(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
    ) -> Sources {
        let (mut misses, mut miss_records) = self.take_ensure_miss_scratch();
        let found = self.ensure_heap_draw_sources_into(heap, indices, pipeline, draws, work, &mut misses, &mut miss_records);
        self.put_ensure_miss_scratch(misses, miss_records);
        found
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_heap_draw_sources_into(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
        misses: &mut Vec<(usize, bool)>,
        miss_records: &mut Vec<[u8; 12]>,
    ) -> Sources {
        self.ensure_sources_with_fast_into(
            heap,
            indices,
            pipeline,
            draws,
            work,
            ensure_memo_mode(),
            ensure_fast_mode(),
            misses,
            miss_records,
        )
    }

    /// [`Self::ensure_heap_draw_sources`] with the memo mode (`BAREMETAL_ENSURE_MEMO`).
    pub(crate) fn ensure_sources_in(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
        memo: Option<bool>,
    ) -> Sources {
        self.ensure_sources_with_fast(heap, indices, pipeline, draws, work, memo, ensure_fast_mode())
    }

    fn take_ensure_miss_scratch(&mut self) -> (Vec<(usize, bool)>, Vec<[u8; 12]>) {
        if let Some(s) = self.bake_scan_scratch.as_mut() {
            let mut misses = std::mem::take(&mut s.ensure_misses);
            let mut miss_records = std::mem::take(&mut s.ensure_miss_records);
            misses.clear();
            miss_records.clear();
            (misses, miss_records)
        } else {
            (Vec::new(), Vec::new())
        }
    }

    fn put_ensure_miss_scratch(&mut self, misses: Vec<(usize, bool)>, miss_records: Vec<[u8; 12]>) {
        if let Some(s) = self.bake_scan_scratch.as_mut() {
            s.ensure_misses = misses;
            s.ensure_miss_records = miss_records;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_sources_with_fast(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
        memo: Option<bool>,
        fast: FastMode,
    ) -> Sources {
        if fast == FastMode::On {
            return self.ensure_sources_fast_on(heap, indices, pipeline, draws, work);
        }
        let (mut misses, mut miss_records) = self.take_ensure_miss_scratch();
        let found = self.ensure_sources_with_fast_into(
            heap,
            indices,
            pipeline,
            draws,
            work,
            memo,
            fast,
            &mut misses,
            &mut miss_records,
        );
        self.put_ensure_miss_scratch(misses, miss_records);
        found
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_sources_with_fast_into(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
        memo: Option<bool>,
        fast: FastMode,
        misses: &mut Vec<(usize, bool)>,
        miss_records: &mut Vec<[u8; 12]>,
    ) -> Sources {
        if fast == FastMode::On {
            return self.ensure_sources_fast_on(heap, indices, pipeline, draws, work);
        }
        let verify_fast = fast == FastMode::Verify;
        let mut fast_skips: HashMap<usize, ([u8; 12], Option<(usize, u64)>)> = Default::default();
        let object_epoch = crate::resource::object_epoch();
        if verify_fast {
            let readable = self.host.records_readable_heap(heap);
            let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
            let rv_epoch_now = self.host.resources_epoch();
            let images = heap.images.borrow();
            let mirrored = heap.mirrored.borrow();
            let mut images_cur = images.of.cursor();
            let mut mirrored_cur = mirrored.cursor();
            let dense = self.ensure_dense.entry(heap.start).or_default();
            dense.ensure_count(heap.count);
            let resource_versions = self.host.resource_versions_borrow();
            let (mut non_vvie, mut neg_hits, mut tex_hits) = (0u64, 0u64, 0u64);
            for &index in indices {
                if index >= heap.count {
                    continue;
                }
                let handle = heap.start + index as u64 * step;
                // SAFETY: `readable` came from `records_readable` over the whole heap.
                let record = if readable { unsafe { crate::native::host::record_loaded(handle) } } else { crate::native::host::record_at(handle) };
                if &record[..4] != b"vVIE" {
                    non_vvie += 1;
                    fast_skips.insert(index, (record, None));
                    continue;
                }
                match dense.get_mut(index) {
                    Some(EnsureFastSlot::NonTextureRecord { record: r }) if crate::native::host::same_record(r, &record) => {
                        neg_hits += 1;
                        fast_skips.insert(index, (record, None));
                    }
                    Some(EnsureFastSlot::NonTextureObj { record: r, object_epoch: ep })
                        if crate::native::host::same_record(r, &record) && *ep == object_epoch =>
                    {
                        neg_hits += 1;
                        fast_skips.insert(index, (record, None));
                    }
                    Some(EnsureFastSlot::Texture {
                        record: r,
                        key,
                        version,
                        rv_epoch,
                        ..
                    }) if crate::native::host::same_record(r, &record)
                        && images_cur.get(index) == Some(key)
                        && (*rv_epoch == rv_epoch_now
                            || resource_versions.get(key).copied().unwrap_or(0) == *version)
                        && mirrored_cur
                            .get(index)
                            .is_some_and(|st| st.carries(&record, *key, *version)) =>
                    {
                        // Refresh so the next On submission can skip resource_versions entirely.
                        *rv_epoch = rv_epoch_now;
                        tex_hits += 1;
                        fast_skips.insert(index, (record, Some((*key, *version))));
                    }
                    _ => {}
                }
            }
            ft::count(Metric::EnsureFastNonVvie, non_vvie);
            ft::count(Metric::EnsureFastNegHits, neg_hits);
            ft::count(Metric::EnsureFastHits, non_vvie + neg_hits + tex_hits);
        }

        let mut found = Sources::default();
        let bake = work.counters();
        let before = bake[0].fetch_add(draws.max(1), Relaxed);
        let after = before + draws.max(1);
        let mut memo_missed = 0u64;
        if self.ensure_memo.len() > 1 << 16 {
            self.ensure_memo.clear();
        }
        // Read each slot and check the memo outside the view table's lock (#13): memo hits and
        // non-view records take no lock and allocate nothing, and `entry_record` never runs under
        // the view table's lock.
        misses.clear();
        miss_records.clear();
        for &index in indices {
            let record = self.host.entry_record(heap, index);
            // The full pass below ends with the texture shown and nothing queued, and stamps it
            // heap-read: while nothing it read changed, a repeat of the pass changes nothing.
            let mut memoed = false;
            if memo.is_some() {
                memoed = self.ensure_memo.get(&(heap.start, index)).is_some_and(|m| {
                    m.record == record
                        && m.shown.is_none_or(|(key, version)| {
                            heap.shows_at(index) == Some(key)
                                && self.host.resource_version(key) == version
                                && self.host.mirror_carries(heap, index, &record, key, version)
                        })
                });
                if memoed && memo == Some(false) && !verify_fast {
                    found.memo_hits += 1;
                    found.textures += usize::from(self.ensure_memo[&(heap.start, index)].shown.is_some());
                    continue;
                }
            }
            if &record[..4] != b"vVIE" {
                memo_missed += u64::from(memoed);
                if memo.is_some() {
                    self.ensure_memo.remove(&(heap.start, index));
                }
                continue;
            }
            misses.push((index, memoed));
            miss_records.push(record);
        }
        // Decode pass (#13): only the collected view-record misses, decoded in chunks per lock of
        // the view table. The make pass below takes no lock of it: nothing there records or
        // forgets a view. The title may rewrite these slots meanwhile (#46): the dense memo below
        // keeps the record that was decoded, never a re-read one (#31).
        let shown = crate::native::host::NativeHost::<B>::records_shown(miss_records);
        #[cfg(test)]
        tests::AFTER_MISS_DECODE.with(|f| f.borrow_mut().as_mut().map(|f| f()));
        for (((index, memoed), shown), rec) in misses.drain(..).zip(shown).zip(miss_records.drain(..)) {
            // No "no texture" memo: that answer also depends on the object behind the record, which
            // can turn into a texture with the record unchanged. Placed views at address 0 are D3D12
            // null texture descriptors (`__PAGEZERO` is never mapped) and carry no texture.
            let Some((key, placed)) = shown
                .and_then(crate::native::host::NativeHost::<B>::shown_texture)
                .filter(|(_, p)| p.is_none_or(|(addr, _)| addr != 0))
            else {
                if verify_fast {
                    if let Some((p1_rec, Some((fkey, _)))) = fast_skips.get(&index)
                        && crate::native::host::same_record(p1_rec, &rec)
                        && crate::resource::object_epoch() == object_epoch
                    {
                        ft::count(Metric::EnsureFastMismatch, 1);
                        tracing::warn!(index, fkey, "BAREMETAL_ENSURE_FAST=verify: cached texture became non-texture");
                    }
                    // Classified with no lock of the view table held: the resource probe reads memory.
                    let slot = match shown {
                        Some(Err(r)) => {
                            let r_obj = r as crate::object::This;
                            if crate::resource::is_resource(r_obj) && !crate::resource::is_texture_described(r_obj) {
                                EnsureFastSlot::NonTextureObj { record: rec, object_epoch }
                            } else {
                                EnsureFastSlot::Empty
                            }
                        }
                        _ if is_direct_guest(&rec) || crate::descriptor::view_record(rec).is_some() => {
                            EnsureFastSlot::NonTextureRecord { record: rec }
                        }
                        _ => EnsureFastSlot::Empty,
                    };
                    if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                        dense.set(index, slot);
                    }
                }
                memo_missed += u64::from(memoed);
                if memo.is_some() {
                    self.ensure_memo.remove(&(heap.start, index));
                }
                continue;
            };
            let Some((record, mir, key, placed)) =
                self.resolve_live_texture_slot(heap, index, rec, key, placed)
            else {
                if verify_fast
                    && let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len())
                {
                    dense.set(index, EnsureFastSlot::Empty);
                }
                memo_missed += u64::from(memoed);
                if memo.is_some() {
                    self.ensure_memo.remove(&(heap.start, index));
                }
                continue;
            };
            found.textures += 1;
            if verify_fast
                && let Some((p1_rec, None)) = fast_skips.get(&index)
                && crate::native::host::same_record(p1_rec, &record)
                && crate::resource::object_epoch() == object_epoch
            {
                ft::count(Metric::EnsureFastMismatch, 1);
                tracing::warn!(index, key, "BAREMETAL_ENSURE_FAST=verify: cached non-texture became texture");
            }
            let mut would_change = false;
            let shows_key = heap.shows_at(index) == Some(key);
            let shown = shows_key
                && self.host.texture_at(key).is_some()
                && mir == "mir=ok";
            if !shown {
                would_change = true;
                let _ = self.ensure_unshown_source(
                    heap, index, key, placed, mir, shows_key, pipeline, work, &mut found,
                );
            } else if bake_hide_unbaked() && self.owner_needs_first_upload(key) {
                // Already mirrored while still unbaked (realize + remirror / prior ensure): hide.
                would_change = true;
                self.hide_unbaked_heap_slot(heap, index, key, work);
                found.null += 1;
                found.still_null += 1;
                work.counters()[2].fetch_add(1, Relaxed);
            }
            let owner = self.owner_of(key);
            let owner = self.sharing_object(owner).unwrap_or(owner);
            let stamp = self.sync_serial.saturating_add(1);
            self.heap_read.insert(owner, stamp);
            self.heap_read.insert(key, stamp);
            self.pin_submission_texture(key);
            let serial = self.budget.serial.saturating_add(1);
            let mut queue_upload = false;
            let mut owner_size = 0u64;
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
                self.budget.touch_lru(owner, serial);
                let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                if t.uploads == 0 && !t.info.render_target() && !t.gpu_written && !is_depth {
                    queue_upload = true;
                    owner_size = t.info.size as u64;
                }
            }
            if queue_upload
                && placed.is_some_and(|(pa, _)| self.overlaps_live_gpu_written(owner, pa, owner_size))
            {
                // Do not CPU-upload title memory over a live GPU target.
                queue_upload = false;
                self.unloaded.remove(&owner);
            }
            if queue_upload {
                would_change = true;
                if self.unloaded.insert(owner) {
                    found.not_uploaded += 1;
                    let n = bake[3].fetch_add(1, Relaxed);
                    if n < 64 || n.is_power_of_two() {
                        tracing::warn!(
                            pipeline,
                            index,
                            key = format!("{key:#x}"),
                            not_uploaded = n + 1,
                            "a heap-indexed draw names a texture not uploaded yet: its submission uploads it before the draw runs"
                        );
                    }
                }
            }
            if verify_fast
                && let Some((p1_rec, Some((fkey, _)))) = fast_skips.get(&index)
                && crate::native::host::same_record(p1_rec, &record)
                && (*fkey != key || would_change)
            {
                ft::count(Metric::EnsureFastMismatch, 1);
                tracing::warn!(index, fkey, key, would_change, "BAREMETAL_ENSURE_FAST=verify: cached texture diverged");
            }
            if memo.is_some() || verify_fast {
                let version = self.host.resource_version(key);
                let stored = !queue_upload
                    && !self.unloaded.contains(&owner)
                    && heap.shows_at(index) == Some(key)
                    && self.host.texture_at(key).is_some()
                    && self.host.mirror_carries(heap, index, &record, key, version);
                if memo.is_some() {
                    if stored {
                        self.ensure_memo.insert((heap.start, index), EnsureMemo { record, shown: Some((key, version)) });
                    } else {
                        self.ensure_memo.remove(&(heap.start, index));
                    }
                }
                if verify_fast && let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    dense.set(
                        index,
                        if stored {
                            EnsureFastSlot::Texture {
                                record,
                                key,
                                version,
                                rv_epoch: self.host.resources_epoch(),
                                images_ver: heap.images.borrow().of.version(),
                                mirrored_ver: self.host.image_mirrored_version(),
                            }
                        } else {
                            EnsureFastSlot::Empty
                        },
                    );
                }
            }
            if memoed {
                found.memo_hits += 1;
                memo_missed += u64::from(would_change);
            }
        }
        #[cfg(target_os = "macos")]
        {
            use baremetal_metal::frame_time::{self as ft, Metric};
            ft::count(Metric::BakeMemoHits, found.memo_hits as u64);
            ft::count(Metric::BakeMemoMissed, memo_missed);
        }
        if memo_missed != 0 {
            tracing::warn!(memo_missed, pipeline, "BAREMETAL_ENSURE_MEMO: a memoed entry would have been changed");
        }
        bake[1].fetch_add(found.textures as u64, Relaxed);
        bake[4].fetch_add(found.made as u64, Relaxed);
        bake[5].fetch_add(found.still_null as u64, Relaxed);
        // Log when `BAKE[0]` crosses a power-of-two threshold >= 64.
        let crossed = after >= 64
            && (before < 64 || before.leading_zeros() != after.leading_zeros());
        if crossed {
            let [d, t, n, u, m, s] = std::array::from_fn::<u64, 6, _>(|i| bake[i].load(Relaxed));
            let ms = BAKE_NS.load(Relaxed) / 1_000_000;
            if work == Work::Dispatches {
                tracing::info!(
                    dispatches = d,
                    textures = t,
                    null = n,
                    not_uploaded = u,
                    made_again = m,
                    still_null = s,
                    ms,
                    "heap-indexed dispatches and the textures their constants name that no draw named first"
                );
                return found;
            }
            tracing::info!(
                draws = d,
                textures = t,
                null = n,
                not_uploaded = u,
                made_again = m,
                still_null = s,
                ms,
                "heap-indexed draws and the textures their constants name (BAREMETAL_BAKE_SOURCES)"
            );
        }
        found
    }

    fn ensure_sources_fast_on(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        draws: u64,
        work: Work,
    ) -> Sources {
        let mut found = Sources::default();
        let bake = work.counters();
        let before = bake[0].fetch_add(draws.max(1), Relaxed);
        let after = before + draws.max(1);
        let readable = self.host.records_readable_heap(heap);
        let guest_on = self.host.guest_descriptors_on();
        let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
        let object_epoch = crate::resource::object_epoch();
        let rv_epoch_now = self.host.resources_epoch();
        let has_covered = !self.covered.is_empty();
        let cold_heap_evict = self.cold_heap_evict;
        let mut slow = std::mem::take(&mut self.ensure_slow_scratch);
        slow.clear();
        let mut touch_covered = std::mem::take(&mut self.budget.ensure_touch_scratch);
        touch_covered.clear();

        {
            let images = heap.images.borrow();
            let mirrored = heap.mirrored.borrow();
            let images_ver_now = images.of.version();
            let mirrored_ver_now = self.host.image_mirrored_version();
            let mut images_cur = images.of.cursor();
            let mut mirrored_cur = mirrored.cursor();
            let dense = self.ensure_dense.entry(heap.start).or_default();
            dense.ensure_count(heap.count);
            let resource_versions = self.host.resource_versions_borrow();
            let (mut non_vvie, mut neg_hits) = (0u64, 0u64);
            for &index in indices {
                if index >= heap.count {
                    continue;
                }
                let handle = heap.start + index as u64 * step;
                let (record, check) = if readable {
                    // SAFETY: `readable` came from `records_readable` over the whole heap.
                    let Some((rec, chk)) = (unsafe { load_vvie_head(handle) }) else {
                        non_vvie += 1;
                        dense.set(index, EnsureFastSlot::Empty);
                        continue;
                    };
                    (rec, chk)
                } else {
                    let r = crate::native::host::record_at(handle);
                    if &r[..4] != b"vVIE" {
                        non_vvie += 1;
                        dense.set(index, EnsureFastSlot::Empty);
                        continue;
                    }
                    (r, 0)
                };
                match dense.get_mut(index) {
                    Some(EnsureFastSlot::NonTextureRecord { record: r })
                        if crate::native::host::same_record(r, &record) =>
                    {
                        neg_hits += 1;
                    }
                    Some(EnsureFastSlot::NonTextureObj { record: r, object_epoch: ep })
                        if crate::native::host::same_record(r, &record) && *ep == object_epoch =>
                    {
                        neg_hits += 1;
                    }
                    Some(EnsureFastSlot::Texture {
                        record: r,
                        key,
                        version,
                        rv_epoch,
                        images_ver,
                        mirrored_ver,
                    }) if crate::native::host::same_record(r, &record) => {
                        // Fast path (O(1) flat check, zero paged-cursor or HashMap probes):
                        // if neither `heap.images.of`, any image mirror stamp, nor any resource
                        // version has mutated since this slot was verified, and the slot's
                        // `mirrored` presence bit is still set, the mirror is guaranteed live
                        // and ABA-safe across unrelated buffer mirrors.
                        let still_valid = if *images_ver == images_ver_now
                            && *mirrored_ver == mirrored_ver_now
                            && *rv_epoch == rv_epoch_now
                            && mirrored.contains_key(&index)
                        {
                            true
                        } else {
                            let ok = images_cur.get(index) == Some(key)
                                && (*rv_epoch == rv_epoch_now
                                    || resource_versions.get(key).copied().unwrap_or(0) == *version)
                                && mirrored_cur
                                    .get(index)
                                    .is_some_and(|st| st.carries(&record, *key, *version));
                            if ok {
                                *images_ver = images_ver_now;
                                *mirrored_ver = mirrored_ver_now;
                                *rv_epoch = rv_epoch_now;
                            }
                            ok
                        };
                        if still_valid {
                            if (has_covered && self.covered.contains_key(key)) || cold_heap_evict {
                                touch_covered.push(*key);
                            }
                            found.memo_hits += 1;
                            found.textures += 1;
                        } else {
                            slow.push((index, record));
                        }
                    }
                    _ => {
                        if is_direct_guest(&record) {
                            dense.set(index, EnsureFastSlot::NonTextureRecord { record });
                            neg_hits += 1;
                        } else if guest_on && check != 0 && unsafe { decode_guest_buf(handle, &record[4..12], check) }.is_some() {
                            dense.set(index, EnsureFastSlot::NonTextureObj { record, object_epoch });
                            neg_hits += 1;
                        } else {
                            slow.push((index, record));
                        }
                    }
                }
            }
            ft::count(Metric::EnsureFastNonVvie, non_vvie);
            ft::count(Metric::EnsureFastNegHits, neg_hits);
            ft::count(Metric::EnsureFastHits, non_vvie + neg_hits + found.memo_hits as u64);
        }

        if !touch_covered.is_empty() {
            let stamp = self.sync_serial.saturating_add(1);
            let used_serial = self.budget.serial.saturating_add(1);
            for &key in &touch_covered {
                let owner = self.owner_of(key);
                let owner = self.sharing_object(owner).unwrap_or(owner);
                self.heap_read.insert(owner, stamp);
                self.heap_read.insert(key, stamp);
                self.pin_submission_texture(key);
                if let Some(t) = self.textures.get_mut(&owner) {
                    t.used = used_serial;
                    self.budget.touch_lru(owner, used_serial);
                }
            }
            touch_covered.clear();
        }
        self.budget.ensure_touch_scratch = touch_covered;

        if !slow.is_empty() {
            let mut tex_slow = std::mem::take(&mut self.ensure_tex_scratch);
            tex_slow.clear();
            {
                // Decoded under one lock of the view table (#13); the resource probes, which read
                // memory, run once it is dropped.
                let decoded: Vec<_> = {
                    let views = crate::descriptor::view_records();
                    slow.iter()
                        .map(|&(index, record)| {
                            let view = views.get(record);
                            let named = view.is_ok();
                            let shown = match view {
                                Ok(View::Shader(r, _)) => Some(Err(*r)),
                                Ok(View::Placed(false, res, d)) if res[0] > 1 => {
                                    let addr = u64::from(d[10]) | u64::from(d[11]) << 32;
                                    // Address 0 is a D3D12 null placed descriptor (`__PAGEZERO`);
                                    // cache as immutable NonTextureRecord instead of re-failing
                                    // `placed_info` / `mirror_index` every submission.
                                    (addr != 0).then_some(Ok((addr, *res)))
                                }
                                _ => None,
                            };
                            (index, record, shown, named)
                        })
                        .collect()
                };
                let dense = self.ensure_dense.get_mut(&heap.start).expect("inserted above");
                for (index, record, shown, named) in decoded {
                    match shown {
                        Some(Err::<(u64, [u32; 14]), usize>(r)) => {
                            let r_obj = r as crate::object::This;
                            if crate::resource::is_resource(r_obj) {
                                if crate::resource::is_texture_described(r_obj) {
                                    tex_slow.push((index, record, r, None));
                                } else {
                                    dense.set(index, EnsureFastSlot::NonTextureObj { record, object_epoch });
                                }
                            } else {
                                dense.set(index, EnsureFastSlot::Empty);
                            }
                        }
                        Some(Ok((address, res))) => {
                            tex_slow.push((index, record, super::placed_key(address, &res), Some((address, res))));
                        }
                        None if named => dense.set(index, EnsureFastSlot::NonTextureRecord { record }),
                        None => dense.set(index, EnsureFastSlot::Empty),
                    }
                }
            }
            #[cfg(test)]
            tests::AFTER_MISS_DECODE.with(|f| f.borrow_mut().as_mut().map(|f| f()));
            for (index, record, key, placed) in tex_slow.drain(..) {
                let Some((record, mir, key, placed)) =
                    self.resolve_live_texture_slot(heap, index, record, key, placed)
                else {
                    if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                        dense.set(index, EnsureFastSlot::Empty);
                    }
                    continue;
                };
                found.textures += 1;
                let shows_key = heap.shows_at(index) == Some(key);
                let has_tex = self.host.texture_at(key).is_some();
                let shown = shows_key && has_tex && mir == "mir=ok";
                let shows_key = if !shown {
                    self.ensure_unshown_source(
                        heap, index, key, placed, mir, shows_key, pipeline, work, &mut found,
                    )
                } else if bake_hide_unbaked() && self.owner_needs_first_upload(key) {
                    self.hide_unbaked_heap_slot(heap, index, key, work);
                    found.null += 1;
                    found.still_null += 1;
                    work.counters()[2].fetch_add(1, Relaxed);
                    false
                } else {
                    true
                };
                let owner = self.owner_of(key);
                let owner = self.sharing_object(owner).unwrap_or(owner);
                let stamp = self.sync_serial.saturating_add(1);
                self.heap_read.insert(owner, stamp);
                self.heap_read.insert(key, stamp);
                self.pin_submission_texture(key);
                let serial = self.budget.serial.saturating_add(1);
                let mut queue_upload = false;
                let mut owner_size = 0u64;
                if let Some(t) = self.textures.get_mut(&owner) {
                    t.used = serial;
                    self.budget.touch_lru(owner, serial);
                    let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                    if t.uploads == 0 && !t.info.render_target() && !t.gpu_written && !is_depth {
                        queue_upload = true;
                        owner_size = t.info.size as u64;
                    }
                }
                if queue_upload
                    && placed.is_some_and(|(pa, _)| {
                        self.overlaps_live_gpu_written(owner, pa, owner_size)
                    })
                {
                    queue_upload = false;
                    self.unloaded.remove(&owner);
                }
                if queue_upload && self.unloaded.insert(owner) {
                    found.not_uploaded += 1;
                    let n = bake[3].fetch_add(1, Relaxed);
                    if n < 64 || n.is_power_of_two() {
                        tracing::warn!(
                            pipeline,
                            index,
                            key = format!("{key:#x}"),
                            not_uploaded = n + 1,
                            "a heap-indexed draw names a texture not uploaded yet: its submission uploads it before the draw runs"
                        );
                    }
                }
                let version = self.host.resource_version(key);
                let stored = !queue_upload
                    && !self.unloaded.contains(&owner)
                    && shows_key
                    && self.host.texture_at(key).is_some()
                    && self.host.mirror_carries(heap, index, &record, key, version);
                if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    dense.set(
                        index,
                        if stored {
                            EnsureFastSlot::Texture {
                                record,
                                key,
                                version,
                                rv_epoch: self.host.resources_epoch(),
                                images_ver: heap.images.borrow().of.version(),
                                mirrored_ver: self.host.image_mirrored_version(),
                            }
                        } else {
                            EnsureFastSlot::Empty
                        },
                    );
                }
            }
            self.ensure_tex_scratch = tex_slow;
        }
        self.ensure_slow_scratch = slow;

        #[cfg(target_os = "macos")]
        ft::count(Metric::BakeMemoHits, found.memo_hits as u64);
        bake[1].fetch_add(found.textures as u64, Relaxed);
        bake[4].fetch_add(found.made as u64, Relaxed);
        bake[5].fetch_add(found.still_null as u64, Relaxed);
        let crossed = after >= 64
            && (before < 64 || before.leading_zeros() != after.leading_zeros());
        if crossed {
            let [d, t, n, u, m, s] = std::array::from_fn::<u64, 6, _>(|i| bake[i].load(Relaxed));
            let ms = BAKE_NS.load(Relaxed) / 1_000_000;
            if work == Work::Dispatches {
                tracing::info!(
                    dispatches = d,
                    textures = t,
                    null = n,
                    not_uploaded = u,
                    made_again = m,
                    still_null = s,
                    ms,
                    "heap-indexed dispatches and the textures their constants name that no draw named first"
                );
                return found;
            }
            tracing::info!(
                draws = d,
                textures = t,
                null = n,
                not_uploaded = u,
                made_again = m,
                still_null = s,
                ms,
                "heap-indexed draws and the textures their constants name (BAREMETAL_BAKE_SOURCES)"
            );
        }
        found
    }

    /// Re-decodes `heap[index]` if title CPU concurrently rewrote the slot between the initial
    /// record load and `entry_mirror_status`. Returns `None` when the rewritten slot no longer
    /// names a non-null texture view; otherwise returns `(live_record, mir, key, placed)` for the
    /// live descriptor so `make_for_heap_read` + `mirror_index` realize and mirror the current
    /// texture rather than racing into a spurious `still_null`.
    fn resolve_live_texture_slot(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        decoded_rec: [u8; 12],
        key: usize,
        placed: Option<(u64, [u32; 14])>,
    ) -> Option<([u8; 12], &'static str, usize, Option<(u64, [u32; 14])>)> {
        let (live_rec, mir) = self.host.entry_mirror_status(heap, index, Some(key));
        if crate::native::host::same_record(&live_rec, &decoded_rec) {
            return Some((live_rec, mir, key, placed));
        }
        if &live_rec[..4] != b"vVIE" || is_direct_guest(&live_rec) {
            return None;
        }
        let shown = crate::native::host::NativeHost::<B>::records_shown(&[live_rec])
            .into_iter()
            .next()
            .flatten()?;
        let (new_key, new_placed) = crate::native::host::NativeHost::<B>::shown_texture(shown)
            .filter(|(_, p)| p.is_none_or(|(addr, _)| addr != 0))?;
        let (_, mir2) = self.host.entry_mirror_status(heap, index, Some(new_key));
        Some((live_rec, mir2, new_key, new_placed))
    }

    /// Whether `key`'s owning tracked texture still needs its first title-memory upload
    /// before a draw may sample it (not an RT, depth, or GPU-written surface).
    fn owner_needs_first_upload(&self, key: usize) -> bool {
        let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
        self.textures.get(&owner).is_some_and(|t| {
            t.uploads == 0
                && !t.info.render_target()
                && !t.gpu_written
                && t.info.desc().is_none_or(|d| !d.format.is_depth())
        })
    }

    /// Hide heap slots naming `key` so a draw cannot sample an unbaked texture. Slots move to
    /// `gone` so [`NativeHost::remirror_shown`] restores them after the first upload; the
    /// backend entry is cleared too (host `shows` alone left the Metal descriptor live).
    fn hide_unbaked_heap_slot(&mut self, heap: &NativeHeap<B>, index: usize, key: usize, work: Work) {
        let mut indices = if heap.shows_at(index) == Some(key) {
            heap.take_entries(key)
        } else {
            Vec::new()
        };
        if !indices.contains(&index) {
            heap.shows(index, None);
            indices.push(index);
        }
        for i in indices {
            heap.mirrored.borrow_mut().remove(&i);
            heap.pending_mirror.borrow_mut().remove(&i);
            heap.invalidate_page_watch_slot(i);
            self.host.backend.clear_entry(&heap.heap, i);
        }
        BAKE_UNBAKED_HIDDEN[usize::from(work == Work::Dispatches)].fetch_add(1, Relaxed);
    }

    /// Realizes and mirrors an unshown bindless texture slot before a draw or dispatch runs,
    /// shared by both `FastMode::On` and `FastMode::Off`/`Verify` paths.
    #[allow(clippy::too_many_arguments)]
    fn ensure_unshown_source(
        &mut self,
        heap: &NativeHeap<B>,
        index: usize,
        key: usize,
        placed: Option<(u64, [u32; 14])>,
        mir: &'static str,
        shows_key: bool,
        pipeline: &str,
        work: Work,
        found: &mut Sources,
    ) -> bool {
        found.null += 1;
        let covered = self.host.is_covered(key);
        let evicted = self.host.is_evicted(key);
        self.make_for_heap_read(key, placed);
        // Bindless heap-indexed slots outside Root::Table spans are never visited by
        // `batch_tables`; re-mirror `mir=rec_stale` once `key` is realized on the host
        // so draws/dispatches do not sample a stale prior descriptor forever, while
        // leaving an existing live slot intact if `key` itself could not be realized.
        // Likewise never wipe an un-realizable `mir=ver_stale` slot into `mir=none`.
        let skip_stale_mirror = self.host.texture_at(key).is_none()
            && (mir == "mir=ver_stale"
                || (mir == "mir=rec_stale" && !covered && !evicted && !shows_key));
        let mut now = if skip_stale_mirror {
            false
        } else {
            self.host.mirror_index(heap, index) && heap.shows_at(index) == Some(key)
        };
        // Fail closed when gated on: never leave an unbaked slot for the draw to sample.
        // `realize` already queues `unloaded`, so flicker2's `!unloaded.contains` gate never hid
        // the common path (bake race under `BAREMETAL_UPLOADS_ASYNC`). Off: that narrower hide.
        if now && self.owner_needs_first_upload(key) {
            if bake_hide_unbaked() {
                self.hide_unbaked_heap_slot(heap, index, key, work);
                now = false;
            } else {
                let owner = self.sharing_object(self.owner_of(key)).unwrap_or(self.owner_of(key));
                if !self.unloaded.contains(&owner) {
                    heap.shows(index, None);
                    now = false;
                }
            }
        }
        found.made += usize::from(now);
        found.still_null += usize::from(!now);
        let n = work.counters()[2].fetch_add(1, Relaxed);
        let wi = usize::from(work == Work::Dispatches);
        if !now {
            let w = BAKE_WARN_FAIL[wi].fetch_add(1, Relaxed);
            if w < 64 || w.is_power_of_two() {
                if work == Work::Dispatches {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = false,
                        null_sources = n + 1,
                        still_null_warn = w + 1,
                        "a heap-indexed dispatch names a texture its entry did not show: still null before the dispatch"
                    );
                } else {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = false,
                        null_sources = n + 1,
                        still_null_warn = w + 1,
                        "a heap-indexed draw names a texture its entry did not show: still null before the draw"
                    );
                }
            }
        } else if should_warn_bake_miss(now, covered, evicted) {
            let w = BAKE_WARN_REVIVAL[wi].fetch_add(1, Relaxed);
            if w < 64 || w.is_power_of_two() {
                if work == Work::Dispatches {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = true,
                        null_sources = n + 1,
                        revivals = w + 1,
                        "a heap-indexed dispatch names a texture its entry did not show: made again before the dispatch"
                    );
                } else {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = true,
                        null_sources = n + 1,
                        revivals = w + 1,
                        "a heap-indexed draw names a texture its entry did not show: made again before the draw"
                    );
                }
            }
        } else if n < 64 || n.is_power_of_two() {
            if work == Work::Dispatches {
                tracing::debug!(
                    pipeline,
                    index,
                    key = format!("{key:#x}"),
                    placed = placed.is_some(),
                    covered,
                    evicted,
                    mir,
                    shown_now = true,
                    null_sources = n + 1,
                    "a heap-indexed dispatch mirrored a bindless texture before the dispatch"
                );
            } else {
                tracing::debug!(
                    pipeline,
                    index,
                    key = format!("{key:#x}"),
                    placed = placed.is_some(),
                    covered,
                    evicted,
                    mir,
                    shown_now = true,
                    null_sources = n + 1,
                    "a heap-indexed draw mirrored a bindless texture before the draw"
                );
            }
        }
        now
    }

    /// Whether `[address, address + size)` overlaps any live GPU-written or render-target texture
    /// (other than `skip_key`), so CPU upload from title memory would overwrite live GPU contents.
    fn overlaps_live_gpu_written(&self, skip_key: usize, address: u64, size: u64) -> bool {
        let end = address.saturating_add(size.max(1));
        if self.at_memory.get(&(address as usize)).is_some_and(|ks| {
            ks.iter().any(|&ok| {
                ok != skip_key
                    && self
                        .textures
                        .get(&ok)
                        .is_some_and(|t| t.gpu_written || t.info.render_target())
            })
        }) {
            return true;
        }
        self.textures.iter().any(|(&ok, t)| {
            if ok == skip_key || !(t.gpu_written || t.info.render_target()) {
                return false;
            }
            let o = t.info.memory as u64;
            let o_end = o.saturating_add(t.info.size.max(1) as u64);
            o < end && o_end > address
        })
    }

    /// Placed SRV over a live GPU-written RT/UAV at the same address: move the view onto that
    /// producer's host texture so a heap-indexed consumer samples GPU results, not title-memory
    /// zeros (weapon / phone RTT preview black). Runs even when `BAREMETAL_PLACED_SHARE` is off:
    /// global SHARE crashed run T2, but a heap-read over a live GPU target must fail closed here.
    fn alias_rtt_producer_for_heap_read(
        &mut self,
        key: usize,
        address: u64,
        info: &super::TextureInfo,
    ) -> bool {
        if self.sharing_object(key).is_some_and(|obj| {
            self.textures
                .get(&obj)
                .is_some_and(|t| t.gpu_written || t.info.written_kind() || t.info.render_target())
        }) {
            return true;
        }
        if self.alias_placed(address, key, info) {
            return true;
        }
        let obj = self
            .at_memory
            .get(&(address as usize))
            .into_iter()
            .flatten()
            .copied()
            .filter(|&k| k != key)
            .filter(|k| {
                self.textures.get(k).is_some_and(|t| {
                    (t.gpu_written || t.info.written_kind() || t.info.render_target())
                        && t.info.shows_placed_wide(info)
                })
            })
            .max_by_key(|k| self.textures[k].serial);
        let Some(obj) = obj else {
            return false;
        };
        self.share_with(address, key, info, obj, "heap-read rtt")
    }

    /// Texture `key` (a placed description at `placed`'s address, or a resource object) on the
    /// host again for a heap-indexed read: a covered copy is placed again (the title still reads
    /// it, so the placement that covered it does not cover it again), an evicted or pending one
    /// made. A placed view that already holds a title-memory copy is re-aliased onto a live
    /// GPU-written RT at the same address before the consumer samples (zeros → black otherwise).
    pub(crate) fn make_for_heap_read(&mut self, key: usize, placed: Option<(u64, [u32; 14])>) {
        if self.host.is_covered(key) {
            self.host.placed_again(key);
            self.covered_history.revived(key);
        }
        match placed {
            Some((address, res)) => {
                let known_info = self
                    .textures
                    .get(&key)
                    .map(|t| t.info.clone())
                    .or_else(|| self.copies_of.get(&key).map(|(_, i)| i.clone()))
                    .or_else(|| self.pending.get(&key).cloned())
                    .or_else(|| crate::resource::placed_info(address, &res));
                if let Some(info) = known_info.as_ref()
                    && self.alias_rtt_producer_for_heap_read(key, address, info)
                {
                    let pool_id = self
                        .host
                        .memory()
                        .resolve(address, 1)
                        .map(|(p, _)| p.id)
                        .or_else(|| {
                            self.host
                                .memory()
                                .first_pool_in(address, info.size as u64)
                        })
                        .unwrap_or(0);
                    let owner = *self.placed.entry(address).or_insert((key, pool_id));
                    self.placed_reach = self.placed_reach.max(info.size as u64);
                    if owner.0 != key {
                        self.covered.insert(key, owner.0);
                    }
                    return;
                }
                if self.host.knows(key) && self.host.texture_at(key).is_some() {
                    return;
                }
                if self.textures.contains_key(&key) || self.copies_of.contains_key(&key) {
                    self.realize(key);
                    return;
                }
                let Some(info) = known_info.or_else(|| crate::resource::placed_info(address, &res))
                else {
                    if self.pending.contains_key(&key) {
                        self.realize(key);
                    }
                    return;
                };
                let pools = self.host.memory();
                let pool_id = pools
                    .resolve(address, 1)
                    .map(|(p, _)| p.id)
                    .or_else(|| pools.first_pool_in(address, info.size as u64))
                    .or_else(|| {
                        if address == 0 {
                            return None;
                        }
                        let mut probe = [0u8; 1];
                        let tail_off = info.layout.mips.last().map_or(0, |m| m.offset);
                        let end_off = info.size.saturating_sub(1) as u64;
                        let readable = crate::native::safe_read(address as *const u8, &mut probe)
                            || (tail_off != 0
                                && address
                                    .checked_add(tail_off)
                                    .is_some_and(|a| crate::native::safe_read(a as *const u8, &mut probe)))
                            || (end_off != 0
                                && end_off != tail_off
                                && address
                                    .checked_add(end_off)
                                    .is_some_and(|a| crate::native::safe_read(a as *const u8, &mut probe)));
                        readable.then_some(usize::MAX)
                    });
                let Some(pool_id) = pool_id else {
                    if self.pending.contains_key(&key) {
                        self.realize(key);
                    }
                    return;
                };
                // Never create or queue a CPU upload from title memory for a placed view whose
                // range overlaps a live GPU-written or render-target texture: title memory lacks
                // GPU results and an unfenced CPU `replaceRegion` would clobber live GPU contents.
                if self.overlaps_live_gpu_written(key, address, info.size as u64) {
                    return;
                }
                // Released with its pool like any placement, unless another owns the address now
                // (then it goes as a covered copy once no heap-indexed draw names it).
                let owner = *self.placed.entry(address).or_insert((key, pool_id));
                self.placed_reach = self.placed_reach.max(info.size as u64);
                if owner.0 != key {
                    self.covered.insert(key, owner.0);
                }
                if !self.textures.contains_key(&key) && !self.copies_of.contains_key(&key) {
                    self.texture_created(key, info);
                }
                self.realize(key);
            }
            None => {
                if !self.realize(key)
                    && !self.host.knows(key)
                    && let Some(info) = crate::resource::texture_info(key as crate::object::This)
                {
                    self.texture_created(key, info);
                    self.realize(key);
                }
            }
        }
    }

    fn trace_table_texture_index(
        &self,
        phase: &str,
        b: &Binding,
        heap: &NativeHeap<B>,
        (stage, source): (&str, StageTextureIndex),
        (address, index): (u64, usize),
        draw_record: Option<u64>,
    ) {
        let key = self.host.entry_texture(heap, index).map(|(key, _)| key);
        let (record, mirror) = self.host.entry_mirror_status(heap, index, key);
        let shown = heap.shows_at(index);
        let bad = mirror != "mir=ok" || key != shown || key.is_none();
        // Keep some healthy references and some misses from each stage at each phase.
        static LOGGED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let bucket = usize::from(phase == "after_encode") * 4
            + usize::from(stage == "pixel") * 2 + usize::from(bad);
        if LOGGED[bucket].fetch_add(1, Relaxed) >= 64 {
            return;
        }
        let view_mip = match crate::descriptor::view_records().get(record) {
            Ok(View::Shader(_, Some(d))) if d[1] == 4 => Some((d[4], d[5])),
            Ok(View::Placed(false, _, d)) if d[1] == 4 => Some((d[4], d[5])),
            _ => None,
        };
        let tracked = key.and_then(|key| {
            let owner = self.owner_of(key);
            self.textures.get(&self.sharing_object(owner).unwrap_or(owner))
        });
        tracing::info!(
            phase, frame = crate::frame::current(), pipeline = %b.name, stage, ?source,
            ?draw_record, address = format_args!("{address:#x}"), heap = format_args!("{:#x}", heap.start),
            index, ?key, ?record, mirror, ?shown,
            covered = key.is_some_and(|key| self.host.is_covered(key)),
            generation = tracked.map(|t| t.serial), uploads = tracked.map(|t| t.uploads),
            uploaded_mips = tracked.map(|t| t.uploaded_mips), dropped = tracked.map(|t| t.dropped),
            size = ?tracked.map(|t| (t.info.width, t.info.height)), ?view_mip,
            "table texture index"
        );
    }

    /// `BAREMETAL_TRACE_HEAP_DRAWS=<hash>[,<hash>...][,+all]` (diagnostics, off by default):
    /// inspects the heap indices a draw's root constants, root constant buffers, bound-table
    /// constant buffers and small parameter SRV buffers name right after `NativeHost::execute`
    /// mirrors and encodes the submission (#230).
    pub(crate) fn trace_heap_draws(&self, executed: &[Vec<Rc<NativeList<B>>>]) {
        let Some((hashes, scan_all)) = heap_draw_trace_spec() else { return };
        let frame = crate::frame::current();
        let memory = self.host.memory();
        let mut frame_counts = [0u64; 8];
        let mut buf = Vec::new();
        for lists in executed {
            for list in lists {
                for cmd in &list.cmds {
                    let Cmd::Draw { binding: Some(b), root, heaps: (Some(heap), _), indirect, .. } = cmd else {
                        continue;
                    };
                    let named = hashes.iter().any(|h| b.name.contains(h.as_str()));
                    if named && frame.is_multiple_of(17) {
                        let roots = root.iter().enumerate().filter_map(|(i, r)| Some((i, RootRef::from_root(r.as_ref()?))));
                        for source in texture_index_sources(b) {
                            for address in texture_index_addresses(&self.host, &memory, source.1, roots.clone()) {
                                let mut word = [0; 4];
                                if read_title_bytes(&memory, address, &mut word) {
                                    self.trace_table_texture_index(
                                        "after_encode", b, heap, source, (address, texture_index(word)), *indirect,
                                    );
                                }
                            }
                        }
                    }
                    let heap_reads = is_heap_draw(b);
                    let log_named = named && should_log_named_draw(&b.name, frame);
                    let log_scan = *scan_all && heap_reads && frame.is_multiple_of(15);
                    if !log_named && !log_scan {
                        continue;
                    }
                    let mut cbvs = Vec::new();
                    let mut words: Vec<(String, usize, bool)> = Vec::new();
                    let push_cbv_word = |words: &mut Vec<(String, usize, bool)>,
                                         prefix: &str,
                                         off: usize,
                                         w: u32,
                                         is_mat: bool| {
                        if w > 0 && (w as usize) < heap.count {
                            words.push((format!("{prefix}+{off:x}"), w as usize, is_mat));
                        }
                    };
                    for (slot, r) in root.iter().enumerate() {
                        let Some(r) = r else { continue };
                        match r {
                            Root::Constants(c) => {
                                for (i, &w) in c.iter().enumerate() {
                                    push_cbv_word(&mut words, &format!("rc{slot}"), i * 4, w, false);
                                }
                            }
                            Root::View(a) if *a != 0 && is_root_cbv(b, slot) => {
                                buf.resize(CBV_BYTES, 0);
                                let n = if read_title_bytes(&memory, *a, &mut buf) {
                                    CBV_BYTES
                                } else if read_title_bytes(&memory, *a, &mut buf[..256]) {
                                    256
                                } else {
                                    0
                                };
                                if log_named {
                                    cbvs.push(format!("rv{slot}@{a:#x}+{n}"));
                                }
                                for (i, c) in buf[..n].as_chunks::<4>().0.iter().enumerate() {
                                    let w = u32::from_le_bytes(*c);
                                    push_cbv_word(&mut words, &format!("rv{slot}"), i * 4, w, false);
                                }
                            }
                            Root::Table(th, at) if th.kind == HeapKind::Resource => {
                                let end = table_span_end(b, slot, *at, th);
                                for e in *at..end {
                                    let k = e - *at;
                                    if log_named && Rc::ptr_eq(th, heap) && self.host.entry_texture(heap, e).is_some() {
                                        words.push((format!("tbl{slot}.{k}"), e, false));
                                    }
                                    let (rec, _) = self.host.entry_mirror_status(th, e, None);
                                    let direct = is_direct_guest(&rec)
                                        .then(|| read_direct_guest_buf(&self.host, th, e, None))
                                        .flatten();
                                    // Copied out: the view table's lock ends with this statement (#13).
                                    let cbv = if is_direct_guest(&rec) {
                                        direct.and_then(|(addr, size, cbv)| cbv.then_some((addr, size)))
                                    } else {
                                        match crate::descriptor::view_records().get(rec) {
                                            Ok(&View::Constant(cb_addr, cb_size)) => Some((cb_addr, cb_size)),
                                            _ => None,
                                        }
                                    };
                                    if let Some((cb_addr, cb_size)) = cbv
                                        && cb_addr != 0
                                        && cb_size != 0
                                    {
                                        let len = (cb_size as usize).min(CBV_BYTES);
                                        buf.resize(len, 0);
                                        let ok = read_title_bytes(&memory, cb_addr, &mut buf[..len]);
                                        if log_named {
                                            cbvs.push(format!("t{slot}.{k}@{cb_addr:#x}+{cb_size}(rd={ok})"));
                                        }
                                        if ok {
                                            let is_mat = cb_size == 480 || (slot == 1 && k == 10);
                                            for (i, c) in buf[..len].as_chunks::<4>().0.iter().enumerate() {
                                                let w = u32::from_le_bytes(*c);
                                                push_cbv_word(
                                                    &mut words,
                                                    &format!("t{slot}.{k}"),
                                                    i * 4,
                                                    w,
                                                    is_mat,
                                                );
                                            }
                                        }
                                    } else if is_ps_bounded_table_sbuf(b, slot, k)
                                        && let Some((sb_addr, sb_size)) = direct
                                            .and_then(|(a, s, is_cbv)| (!is_cbv).then_some((a, s)))
                                            .or_else(|| (!is_direct_guest(&rec)).then(|| self.host.entry_buffer(th, e)).flatten())
                                        && (sb_size as usize) <= SBUF_BYTES
                                    {
                                        let len = sb_size as usize;
                                        buf.resize(len, 0);
                                        let ok = read_title_bytes(&memory, sb_addr, &mut buf[..len]);
                                        if log_named {
                                            cbvs.push(format!("sbuf{slot}.{k}@{sb_addr:#x}+{sb_size}(rd={ok})"));
                                        }
                                        if ok {
                                            for (i, c) in buf[..len].as_chunks::<4>().0.iter().enumerate() {
                                                let w = u32::from_le_bytes(*c);
                                                push_cbv_word(&mut words, &format!("sbuf{slot}.{k}"), i * 4, w, true);
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut tex_items = Vec::new();
                    let mut non_tex_mat = Vec::new();
                    let mut seen_idx = std::collections::HashSet::new();
                    for (src, idx, is_mat) in words {
                        if let Some((key, placed)) = self.host.entry_texture(heap, idx) {
                            if !seen_idx.insert(idx) && !log_named {
                                continue;
                            }
                            let (_, mir) = self.host.entry_mirror_status(heap, idx, Some(key));
                            let shown_at = heap.shows_at(idx);
                            let shown_ok = shown_at == Some(key) && self.host.texture_at(key).is_some();
                            let cov = self.host.is_covered(key);
                            let ev = self.host.is_evicted(key);
                            let owner = self.owner_of(key);
                            let owner = self.sharing_object(owner).unwrap_or(owner);
                            let tr = self.textures.get(&owner);
                            let up = tr.map_or(0, |t| t.uploads);
                            let unl = self.unloaded.contains(&owner);
                            let gpu_wr = tr.is_some_and(|t| {
                                t.gpu_written
                                    || t.info.render_target()
                                    || t.info.desc().is_some_and(|d| d.format.is_depth())
                            });
                            let mem_gpu_wr = placed.is_some_and(|(pa, _)| {
                                self.at_memory.get(&(pa as usize)).is_some_and(|ks| {
                                    ks.iter().any(|&ok| {
                                        ok != owner
                                            && self.textures.get(&ok).is_some_and(|ot| {
                                                ot.gpu_written || ot.info.render_target()
                                            })
                                    })
                                })
                            });
                            let bad = !shown_ok || mir != "mir=ok" || (up == 0 && !gpu_wr) || mem_gpu_wr;
                            if log_scan {
                                frame_counts[0] += 1;
                                frame_counts[1] += u64::from(bad);
                                frame_counts[2] += u64::from(!shown_ok && !cov && !ev && mir == "mir=none");
                                frame_counts[3] += u64::from(
                                    mir == "mir=rec_stale" || mir == "mir=ver_stale" || mir == "mir=pending",
                                );
                                frame_counts[4] += u64::from(cov);
                                frame_counts[5] += u64::from(ev);
                                frame_counts[6] += u64::from(up == 0 && !gpu_wr);
                                frame_counts[7] += u64::from(mem_gpu_wr);
                                SCAN_TOTAL[0].fetch_add(1, Relaxed);
                                if bad {
                                    let b_n = SCAN_TOTAL[1].fetch_add(1, Relaxed);
                                    if b_n < 96 || b_n.is_power_of_two() {
                                        tracing::info!(
                                            frame,
                                            pipeline = %b.name,
                                            %src,
                                            idx,
                                            key = format!("{key:#x}"),
                                            placed = placed.is_some(),
                                            shown = ?shown_at.map(|k| format!("{k:#x}")),
                                            shown_ok,
                                            mir,
                                            cov,
                                            ev,
                                            up,
                                            unl,
                                            gpu_wr,
                                            mem_gpu_wr,
                                            bad_n = b_n + 1,
                                            "heap draw scan: bad texture entry"
                                        );
                                    }
                                }
                            }
                            if log_named {
                                let desc = tr.map_or_else(
                                    || "untracked".to_owned(),
                                    |t| {
                                        format!(
                                            "f{} {}x{}m{}",
                                            t.info.format,
                                            t.info.width,
                                            t.info.height,
                                            t.info.layout.desc.mips
                                        )
                                    },
                                );
                                tex_items.push(format!(
                                    "{src}->{idx}(k={key:#x},pl={},sh={shown_ok},{mir},cov={cov},ev={ev},up={up},unl={unl},gw={gpu_wr},mgw={mem_gpu_wr},{desc})",
                                    placed.is_some()
                                ));
                            }
                        } else if log_named && is_mat {
                            let (rec, _) = self.host.entry_mirror_status(heap, idx, None);
                            let kind = if rec == [0; 12] {
                                "zero"
                            } else if is_direct_guest(&rec) {
                                #[cfg(target_os = "macos")]
                                let is_uav = crate::descriptor::is_direct_guest_uav_record(&rec);
                                #[cfg(not(target_os = "macos"))]
                                let is_uav = false;
                                if is_uav {
                                    "buf_or_uav"
                                } else {
                                    match read_direct_guest_buf(&self.host, heap, idx, None) {
                                        Some((_, _, true)) => "cbv",
                                        Some((_, _, false)) => "buf_or_uav",
                                        None => "stale_vvie",
                                    }
                                }
                            } else if &rec[..4] == b"vVIE" {
                                match crate::descriptor::view_records().get(rec) {
                                    Err(_) => "stale_vvie",
                                    Ok(View::Shader(0, _)) => "null_srv",
                                    Ok(View::Constant(..)) => "cbv",
                                    Ok(_) => "buf_or_uav",
                                }
                            } else {
                                "raw"
                            };
                            if kind != "cbv" && kind != "buf_or_uav" && non_tex_mat.len() < 16 {
                                non_tex_mat.push(format!("{src}->{idx}:{kind}"));
                            }
                        }
                    }
                    if log_named {
                        tracing::info!(
                            frame,
                            pipeline = %b.name,
                            vs_heap = b.heap,
                            ps_unbounded = ?b.ps_heap_access.as_ref().map(|a| a.unbounded),
                            ps_bounded = ?b.ps_heap_access.as_ref().map(|a| &a.bounded),
                            tbl_entries = ?b.table_entries,
                            ps_tbl_entries = ?b.ps.as_ref().map(|p| &p.table_entries),
                            ?cbvs,
                            tex_count = tex_items.len(),
                            ?tex_items,
                            ?non_tex_mat,
                            "heap draw trace (#230)"
                        );
                    }
                }
            }
        }
        if frame_counts[0] > 0 {
            tracing::info!(
                frame,
                tex_refs = frame_counts[0],
                bad = frame_counts[1],
                unmirrored = frame_counts[2],
                mir_stale = frame_counts[3],
                covered = frame_counts[4],
                evicted = frame_counts[5],
                not_uploaded = frame_counts[6],
                mem_gpu_wr = frame_counts[7],
                "heap draw scan summary (#230)"
            );
        }
    }
}

static SCAN_TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn tracing_heap_draws() -> bool {
    heap_draw_trace_spec().is_some()
}

fn heap_draw_trace_spec() -> Option<&'static (Vec<String>, bool)> {
    static SPEC: std::sync::OnceLock<Option<(Vec<String>, bool)>> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let raw = std::env::var("BAREMETAL_TRACE_HEAP_DRAWS").ok()?;
        let mut scan_all = false;
        let mut hashes = Vec::new();
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if part == "+all" || part == "all" || part == "1" {
                scan_all = true;
            } else {
                hashes.push(part.to_ascii_lowercase());
            }
        }
        (!hashes.is_empty() || scan_all).then_some((hashes, scan_all))
    })
    .as_ref()
}

fn should_log_named_draw(name: &str, frame: u64) -> bool {
    static STATE: std::sync::Mutex<Option<std::collections::HashMap<String, (Option<u64>, u8, u32)>>> =
        std::sync::Mutex::new(None);
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_default();
    let entry = map.entry(name.to_owned()).or_insert((None, 0, 0));
    if entry.0 != Some(frame) {
        if entry.1 < 4 || frame.is_multiple_of(10) {
            entry.0 = Some(frame);
            entry.1 = entry.1.saturating_add(1);
            entry.2 = 1;
            return true;
        }
        return false;
    }
    if entry.2 < 24 {
        entry.2 += 1;
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Runs between the decode of the collected misses and their make pass in
        /// [`Title::ensure_sources_with_fast`]: a test stands in for the title rewriting a slot there.
        pub(super) static AFTER_MISS_DECODE: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
    }

    /// `ENSURE_FAST=verify` (#31, #97): a slot read as a non-texture and rewritten by the title to a
    /// texture view before the dense memo is stored must not be memoed as a non-texture under the
    /// new bytes, or the next fast lookup skips that texture.
    #[test]
    fn a_slot_rewritten_to_a_texture_after_the_decode_is_not_memoed_as_a_non_texture() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::Swizzle;
        let mut t = Title::new(Recording::default(), Default::default());
        let memory = vec![0u32; 4096];
        let base = memory.as_ptr() as u64;
        let texture = crate::resource::test_texture_at(base, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        assert!(crate::resource::is_texture_described(texture), "fixture is a texture");
        let slots = vec![0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
        let (index, handle) = (3usize, start + 3 * 32);
        // The texture view's record, made in a scratch slot: the title copies records as bytes.
        let scratch = [0u32; 8];
        crate::descriptor::record(scratch.as_ptr() as u64, View::Shader(texture as usize, None));
        let texture_record = crate::native::host::record_at(scratch.as_ptr() as u64);
        crate::descriptor::record(handle, View::Constant(base + 0x100, 256));
        let constant_record = crate::native::host::record_at(handle);
        assert_ne!(constant_record, texture_record);

        AFTER_MISS_DECODE.with(|f| {
            *f.borrow_mut() = Some(Box::new(move || {
                // SAFETY: `handle` is a live 32-byte slot of `slots`.
                unsafe { (handle as *mut [u8; 12]).write_volatile(texture_record) };
            }))
        });
        t.ensure_sources_with_fast(&heap, &[index], "test", 1, Work::Draws, None, FastMode::Verify);
        AFTER_MISS_DECODE.with(|f| *f.borrow_mut() = None);
        assert_eq!(crate::native::host::record_at(handle), texture_record, "the slot was rewritten");

        let memoed = t.ensure_dense[&heap.start].get(index);
        assert!(
            !matches!(memoed, EnsureFastSlot::NonTextureRecord { record } | EnsureFastSlot::NonTextureObj { record, .. }
                if crate::native::host::same_record(&record, &texture_record)),
            "the texture record now in the slot is memoed as a non-texture"
        );
        // The next lookup through the dense memo finds the texture.
        let next = t.ensure_sources_with_fast(&heap, &[index], "test", 1, Work::Draws, None, FastMode::On);
        assert_eq!(next.textures, 1, "the next fast lookup skipped the texture");
        drop((memory, slots, scratch));
    }

    /// Version-matched Texture hits must refresh `rv_epoch` so the next submission skips
    /// `resource_versions` entirely; a real version bump must still invalidate cleanly and match Off.
    #[test]
    fn ensure_sources_fast_on_refreshes_rv_epoch_on_version_matched_hit() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::Swizzle;

        let mut t = Title::new(Recording::default(), Default::default());
        let memory = vec![0u32; 4096];
        let base = memory.as_ptr() as u64;
        let texture = crate::resource::test_texture_at(base, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let key = texture as usize;
        let slots = vec![0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
        let index = 2usize;
        let handle = start + index as u64 * 32;
        crate::descriptor::record(handle, View::Shader(key, None));
        let record = crate::native::host::record_at(handle);

        t.host.register_texture(key, &Rc::new(11));
        let version = t.host.resource_version(key);
        assert!(version > 0);
        assert!(t.host.mirror(handle).is_ok_and(|done| done));
        assert_eq!(heap.shows_at(index), Some(key));

        // Prime the dense Texture slot via the slow path, then stale rv_epoch only.
        let primed = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::On);
        assert_eq!(primed.textures, 1);
        // Bump resources_epoch via an unrelated key so this texture's version stays valid.
        t.host.register_texture(key ^ 0x1000, &Rc::new(22));
        let rv_epoch_now = t.host.resources_epoch();
        assert!(rv_epoch_now > version);
        assert_eq!(t.host.resource_version(key), version);
        {
            let dense = t.ensure_dense.get_mut(&heap.start).expect("dense");
            let Some(EnsureFastSlot::Texture {
                rv_epoch,
                images_ver,
                mirrored_ver,
                version: slot_ver,
                ..
            }) = dense.get_mut(index)
            else {
                panic!("expected Texture dense slot after prime");
            };
            assert_eq!(*slot_ver, version);
            *rv_epoch = 0;
            // Keep map versions current so only the stale rv_epoch forces a HashMap confirm.
            *images_ver = heap.images.borrow().of.version();
            *mirrored_ver = t.host.image_mirrored_version();
        }

        let on = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::On);
        assert_eq!(on.textures, 1);
        assert_eq!(on.memo_hits, 1, "version match must still hit");
        match t.ensure_dense[&heap.start].get(index) {
            EnsureFastSlot::Texture { rv_epoch, version: v, record: r, .. } => {
                assert!(crate::native::host::same_record(&r, &record));
                assert_eq!(v, version);
                assert_eq!(rv_epoch, t.host.resources_epoch(), "rv_epoch refreshed on version-matched hit");
            }
            _ => panic!("expected Texture slot after version-matched hit"),
        }

        let on_again = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::On);
        assert_eq!(on_again.textures, 1);
        assert_eq!(on_again.memo_hits, 1, "refreshed rv_epoch enables O(1) hit next time");

        let off = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::Off);
        assert_eq!(
            (on_again.textures, on_again.null, on_again.made, on_again.still_null, on_again.not_uploaded),
            (off.textures, off.null, off.made, off.still_null, off.not_uploaded),
            "On hit output must match Off"
        );

        t.host.register_texture(key, &Rc::new(33));
        assert_ne!(t.host.resource_version(key), version);
        let after_bump = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::On);
        assert_eq!(after_bump.memo_hits, 0, "version advance must miss the stale dense slot");
        assert_eq!(after_bump.textures, 1);
        assert_eq!(after_bump.made, 1, "miss must re-mirror the updated texture version");
        let steady_after_bump = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::On);
        assert_eq!(steady_after_bump.memo_hits, 1, "dense slot refreshed to new version");
        let off_bump = t.ensure_sources_with_fast(&heap, &[index], "rv_epoch", 1, Work::Draws, None, FastMode::Off);
        assert_eq!(
            (steady_after_bump.textures, steady_after_bump.null, steady_after_bump.made, steady_after_bump.still_null),
            (off_bump.textures, off_bump.null, off_bump.made, off_bump.still_null),
        );
        drop((memory, slots));
    }

    /// The CPU fast-path switches of #1 are on with nothing set, off with `0`, and keep `verify`.
    #[test]
    fn fast_modes_default_on_zero_off_verify_kept() {
        use super::super::super::command_verify::PrepMode;
        use baremetal_core::switches::{
            BAKE_SCAN_FAST, ENSURE_FAST, MEMORY_TABLE_FAST, NOTE_WRITTEN_FAST, POOL_MAP_SIGNATURE,
            QUICK_BUFFER_CLEANUP,
        };
        for s in [BAKE_SCAN_FAST, ENSURE_FAST] {
            assert_eq!(FastMode::from_value(s.default), FastMode::On, "{}", s.name);
        }
        assert_eq!(FastMode::from_value("0"), FastMode::Off);
        assert_eq!(FastMode::from_value("verify"), FastMode::Verify);
        for s in [MEMORY_TABLE_FAST, NOTE_WRITTEN_FAST, POOL_MAP_SIGNATURE, QUICK_BUFFER_CLEANUP] {
            assert_eq!(PrepMode::from_value(s.default), PrepMode::On, "{}", s.name);
        }
        assert_eq!(PrepMode::from_value("0"), PrepMode::Off);
        assert_eq!(PrepMode::from_value("verify"), PrepMode::Verify);
    }

    /// A guest V# is decoded once per slot and check word; a rewritten slot is decoded again.
    #[test]
    fn a_guest_vsharp_is_cached_by_slot_and_check_word() {
        use baremetal_backend::guest_descriptor::{CONSTANT_DWORD3, checked_words};
        let slot = |lo: u32, records: u32| {
            let w = checked_words([1, 1], [lo, 0, records, CONSTANT_DWORD3]);
            let mut s = [0u8; 32];
            s[4..8].copy_from_slice(&1u32.to_le_bytes());
            s[8..12].copy_from_slice(&1u32.to_le_bytes());
            s[12..16].copy_from_slice(&w[0].to_le_bytes());
            for (i, word) in w[1..].iter().enumerate() {
                s[16 + i * 4..20 + i * 4].copy_from_slice(&word.to_le_bytes());
            }
            (s, w[0])
        };
        let mut cache = GuestBufCache::default();
        let (mut mem, check) = slot(0x1000, 4);
        let handle = mem.as_ptr() as u64;
        // SAFETY: `mem` is a live 32-byte slot.
        let first = unsafe { decode_guest_buf_cached(&mut cache, handle, &mem[4..12], check) };
        assert_eq!(first, Some((0x1000, 64, true)));
        assert_eq!(cache.len(), 1);
        // SAFETY: as above.
        assert_eq!(unsafe { decode_guest_buf_cached(&mut cache, handle, &mem[4..12], check) }, first);
        let (new, new_check) = slot(0x2000, 2);
        mem.copy_from_slice(&new);
        // SAFETY: as above.
        assert_eq!(unsafe { decode_guest_buf_cached(&mut cache, handle, &mem[4..12], new_check) }, Some((0x2000, 32, true)));
        assert_eq!(cache.len(), 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gd_direct_bake_does_not_scan_placed_buffer_uavs_as_srvs() {
        use baremetal_backend::guest_descriptor::{buffer_dword3, buffer_words, checked_words};
        let v = buffer_words(0x7000_0100, 16, 8, buffer_dword3(false));
        let id = [crate::descriptor::DIRECT_GUEST_UAV_INDEX, 1];
        let [check, v0, v1, v2, v3] = checked_words(id, v);
        let slot = [u32::from_le_bytes(*b"vVIE"), id[0], id[1], check, v0, v1, v2, v3];
        let handle = slot.as_ptr() as u64;
        let id_bytes: [u8; 8] = [id[0].to_le_bytes(), id[1].to_le_bytes()].concat().try_into().unwrap();
        let mut cache = GuestBufCache::default();
        assert_eq!(unsafe { decode_guest_buf_cached(&mut cache, handle, &id_bytes, check) }, None);
        assert_eq!(unsafe { decode_guest_buf_body(handle, &id_bytes, check, false) }, None);
    }

    /// The span's mask answers as the list of bounded accesses does for every offset inside the
    /// span, below 64 and past it (#345: the bake scan asks it of most of a table's records).
    #[test]
    fn the_sbuf_mask_answers_as_the_bounded_accesses_do() {
        let table = |slot, offset, writes| StageHeapElem::Table { slot, offset, writes };
        let bounded = vec![
            table(0, 3, false),
            table(0, 4, true),
            table(0, 63, false),
            table(0, 64, false),
            table(0, 90, false),
            table(1, 5, false),
            StageHeapElem::Fixed { index: 7, writes: false },
            StageHeapElem::Pairs { writes: false },
        ];
        let b = Binding {
            ps_heap_access: Some(crate::native::list::StageHeapAccess {
                unbounded: true,
                unbounded_writes: false,
                unbounded_textures: true,
                unbounded_buffers: true,
                bounded,
            }),
            ..Default::default()
        };
        for slot in 0..3 {
            for span in [16, 64, 100] {
                let mask = ps_sbuf_mask_for_slot(&b, slot, span);
                for k in 0..span {
                    assert_eq!(is_sbuf_offset(&b, slot, k, mask), is_ps_bounded_table_sbuf(&b, slot, k), "slot {slot} span {span} offset {k}");
                }
            }
        }
        assert!(is_sbuf_offset(&b, 0, 90, ps_sbuf_mask_for_slot(&b, 0, 100)));
        assert!(!is_sbuf_offset(&b, 0, 4, ps_sbuf_mask_for_slot(&b, 0, 16)), "a written table entry is not a parameter buffer");
    }

    #[test]
    fn scan_slice_words_32b_zero_skip_matches_scalar_and_dedups() {
        let count = 4096usize;
        for len in [0usize, 3, 4, 8, 28, 31, 32, 36, 63, 64, 96, 131] {
            let mut bytes = vec![0u8; len];
            // Leave one 32-byte block all-zero when `len >= 64` to exercise the zero-skip path.
            for off in (0..len.saturating_sub(3)).step_by(4) {
                if (32..64).contains(&off) {
                    continue;
                }
                let val: u32 = match (off / 4) % 5 {
                    0 => 0,
                    1 => ((off * 7) % (count - 1) + 1) as u32,
                    2 => 17, // repeated candidate to test dedup
                    3 => (count as u32) + 5, // out of bounds
                    _ => (count - 1) as u32,
                };
                bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
            let mut got = Vec::new();
            let mut bits = Vec::new();
            scan_slice_words(&bytes, count, &mut got, &mut bits);
            let mut expected = Vec::new();
            for c in bytes.as_chunks::<4>().0 {
                let w = u32::from_le_bytes(*c) as usize;
                if w > 0 && w < count && !expected.contains(&w) {
                    expected.push(w);
                }
            }
            assert_eq!(got, expected, "mismatch at len={len}");
        }
    }

    #[test]
    fn ensure_slot_map_backward_shift_churn_and_clear_reuse_keeps_tlb_warm() {
        let mut map = EnsureSlotMap::default();
        map.ensure_count(10_000);
        let mut ref_map = std::collections::BTreeMap::<usize, [u8; 12]>::new();
        for i in 0..1500usize {
            let rec = [(i as u8), (i >> 8) as u8, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            let slot = EnsureFastSlot::NonTextureRecord { record: rec };
            map.set(i * 3, slot);
            ref_map.insert(i * 3, rec);
        }
        // Delete half via `EnsureFastSlot::Empty` (Knuth Algorithm R backward-shift) and verify all survivors.
        for i in (0..1500usize).step_by(2) {
            map.set(i * 3, EnsureFastSlot::Empty);
            ref_map.remove(&(i * 3));
        }
        for i in 0..1500usize {
            let k = i * 3;
            match ref_map.get(&k) {
                Some(&expected) => assert!(
                    matches!(map.get(k), EnsureFastSlot::NonTextureRecord { record } if record == expected),
                    "missing surviving entry {k}"
                ),
                None => assert!(matches!(map.get(k), EnsureFastSlot::Empty), "ghost entry {k}"),
            }
        }

        // Verify `HeapDrawScan::clear_reuse` keeps `PoolTlb` warm across submissions.
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::PoolObserver;
        let mem = std::sync::Arc::new(PoolTable::default());
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x10_0000,
            memory_entry: None,
        };
        mem.pool_created(&pool);
        mem.mapped(0x2000_0000, 0x2_0000, &pool, 0);
        let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        let before = resolve_linear(&mem, &mut scan.map_cache, 0x2000_0100, 256);
        assert_eq!(before, Some((1, (pool.base + 0x100) as *const u8)));
        let gen_before = scan.map_cache.synced_gen();
        assert_eq!(gen_before, mem.generation());
        scan.clear_reuse(mem.clone(), true);
        assert_eq!(
            scan.map_cache.synced_gen(),
            gen_before,
            "clear_reuse must NOT wipe warm PoolTlb across submissions"
        );
        // Remapping still delta-invalidates cleanly on next lookup.
        mem.mapped(0x2000_0000, 0x1_0000, &pool, 0x4_0000);
        assert_eq!(
            resolve_linear(&mem, &mut scan.map_cache, 0x2000_0100, 256),
            Some((1, (pool.base + 0x4_0100) as *const u8))
        );
    }

    #[test]
    fn non_buffer_shader_and_unordered_views_classify_as_static_buf_cache() {
        let mut tex2d = [0u32; 10];
        tex2d[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        let mut buf_desc = [0u32; 10];
        buf_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER

        assert!(view_buf_cache_is_static(&View::Constant(0x1000, 256)));
        assert!(view_buf_cache_is_static(&View::Shader(0x1234, Some(tex2d))));
        assert!(view_buf_cache_is_static(&View::Unordered(0x1234, 0, Some(tex2d))));
        assert!(view_buf_cache_is_static(&View::Shader(0, Some(buf_desc))));
        assert!(view_buf_cache_is_static(&View::Unordered(0, 0, Some(buf_desc))));
        assert!(!view_buf_cache_is_static(&View::Shader(0x1234, Some(buf_desc))));
        assert!(!view_buf_cache_is_static(&View::Unordered(0x1234, 0, Some(buf_desc))));
        assert!(!view_buf_cache_is_static(&View::Shader(0x1234, None)));
        assert!(!view_buf_cache_is_static(&View::Unordered(0x1234, 0, None)));
    }

    #[test]
    fn bake_buf_masks_skips_texture_only_tables_and_tracks_partial_slot_scans() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::PoolObserver as _;
        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        // Write two distinct texture indices in two CBVs backed by the pool.
        pool_mem[0] = 42;
        pool_mem[64] = 99;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7000_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 128 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 128).unwrap();
        // Slot 0: CBV pointing to index 42; Slot 2: CBV pointing to index 99.
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7000_0000, 256));
        crate::descriptor::record(start + 2 * 32, crate::descriptor::View::Constant(0x7000_0100, 256));

        let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);

        // 1) Pure texture/UAV shader (`bake_buf_masks = Some([0; 16])`): skips table completely.
        let tex_only = Binding {
            heap: true,
            table_entries: vec![(0, 16)],
            bake_buf_masks: Some([0u64; 16]),
            ..Binding::default()
        };
        scan.visit_draw(&title, &tex_only, &heap, [(0, RootRef::Table(&heap, 0))].into_iter(), None);
        let found_tex_only: Vec<usize> = scan
            .found_sorted_by_work()
            .into_iter()
            .flat_map(|v| v.into_iter().flat_map(|(_, ix)| ix))
            .collect();
        assert!(found_tex_only.is_empty(), "texture-only mask must skip table reads: {found_tex_only:?}");

        // 2) First shader reads only offset 0 as CBV -> discovers index 42, leaves offset 2 unscanned.
        let mut m0 = [0u64; 16];
        m0[0] = 1 << 0;
        let b0 = Binding {
            heap: true,
            table_entries: vec![(0, 16)],
            bake_buf_masks: Some(m0),
            ..Binding::default()
        };
        scan.visit_draw(&title, &b0, &heap, [(0, RootRef::Table(&heap, 0))].into_iter(), None);
        let found0: Vec<usize> = scan
            .found_sorted_by_work()
            .into_iter()
            .flat_map(|v| v.into_iter().flat_map(|(_, ix)| ix))
            .collect();
        assert!(found0.contains(&42) && !found0.contains(&99));

        // 3) Second shader reads offset 2 as CBV on the SAME table -> must NOT think offset 2 was done!
        let mut m2 = [0u64; 16];
        m2[0] = 1 << 2;
        let b2 = Binding {
            heap: true,
            table_entries: vec![(0, 16)],
            bake_buf_masks: Some(m2),
            ..Binding::default()
        };
        scan.visit_draw(&title, &b2, &heap, [(0, RootRef::Table(&heap, 0))].into_iter(), None);
        let found2: Vec<usize> = scan
            .found_sorted_by_work()
            .into_iter()
            .flat_map(|v| v.into_iter().flat_map(|(_, ix)| ix))
            .collect();
        assert!(found2.contains(&42) && found2.contains(&99), "deferred offset 2 must be scanned cleanly");

        // 4) Held-scan (`deps.is_some()`): texture-only mask records 0 deps, and narrow mask
        // trims `deps.records` span end to the highest buffer slot instead of all 16 slots.
        let mut held_scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        held_scan.deps = Some(HeldDeps::new(HeldHashMode::Fast, 0, 0, false));
        held_scan.visit_draw(
            &title,
            &tex_only,
            &heap,
            [(0, RootRef::Table(&heap, 0))].into_iter(),
            None,
        );
        let deps_tex = held_scan.deps.take().expect("deps set");
        assert!(deps_tex.records.is_empty(), "texture-only mask must record zero held table deps");

        held_scan.clear_reuse_keep_caches();
        held_scan.deps = Some(HeldDeps::new(HeldHashMode::Fast, 0, 0, false));
        held_scan.visit_draw(
            &title,
            &b0,
            &heap,
            [(0, RootRef::Table(&heap, 0))].into_iter(),
            None,
        );
        let deps_narrow = held_scan.deps.take().expect("deps set");
        assert_eq!(deps_narrow.records.len(), 1);
        assert_eq!((deps_narrow.records[0].1, deps_narrow.records[0].2), (0, 1));
    }

    #[test]
    fn scanned_table_slots_dedups_overlaps_word_crossings_and_sbuf_promotions() {
        let mut s = ScannedTableSlots::default();
        // Cross-64-boundary span [56..72) (len 16) with sbuf at offset 2 (slot 58) and 10 (slot 66).
        assert_eq!(s.claim_span(56, 72, u64::MAX, (1 << 2) | (1 << 10)), (1u64 << 16) - 1);
        // Subrange [58..68) with already-scanned sbuf bit at offset 0 (slot 58): 0 slots needed.
        assert_eq!(s.claim_span(58, 68, u64::MAX, 1 << 0), 0);
        // Overlapping span [60..80) (len 20): slots 60..72 already CBV-scanned, only 72..80 (offsets 12..20) needed.
        assert_eq!(s.claim_span(60, 80, u64::MAX, 0), 0xFF << 12);
        // Re-visiting [56..72) requesting a NEW sbuf at offset 5 (slot 61) and 11 (slot 67): only those 2 bits!
        assert_eq!(s.claim_span(56, 72, u64::MAX, (1 << 2) | (1 << 5) | (1 << 10) | (1 << 11)), (1 << 5) | (1 << 11));
        // Second time with the same sbuf mask: 0 slots needed.
        assert_eq!(s.claim_span(56, 72, u64::MAX, (1 << 5) | (1 << 11)), 0);
        // `clear_reuse` zeroes all touched words so the next submission scans fresh.
        s.clear_reuse();
        assert_eq!(s.claim_span(56, 72, u64::MAX, 0), (1u64 << 16) - 1);
    }

    /// Cross-worker CBV claims: one winner per key, zero false skips on distinct addresses.
    #[test]
    fn shared_cbv_scan_dedup_claims_once_across_threads_no_false_skips() {
        let shared = SharedCbvScanDedup::default();
        let same = (0x100u64, 0x7100_0000u64, 4096usize);
        let claimed = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    if shared.claim(Work::Draws, same.0, same.1, same.2) {
                        claimed.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(claimed.load(Ordering::Relaxed), 1, "same key claimed once");
        assert!(!shared.claim(Work::Draws, same.0, same.1, same.2));

        // Distinct addresses / lens / work kinds must never false-skip.
        let distinct = [
            (0x100u64, 0x7100_1000u64, 4096usize, Work::Draws),
            (0x100, 0x7100_2000, 4096, Work::Draws),
            (0x100, 0x7100_0000, 256, Work::Draws),
            (0x200, 0x7100_0000, 4096, Work::Draws),
            (0x100, 0x7100_0000, 4096, Work::Dispatches),
        ];
        for &(heap, addr, len, work) in &distinct {
            assert!(
                shared.claim(work, heap, addr, len),
                "distinct key must claim: heap={heap:#x} addr={addr:#x} len={len} work={work:?}"
            );
        }
        // Via SharedTableScanDedup (parallel path wiring).
        let tables = SharedTableScanDedup::default();
        assert!(claim_shared_cbv(
            Some(&tables as *const _),
            Work::Draws,
            0x300,
            0x7200_0000,
            4096
        ));
        assert!(!claim_shared_cbv(
            Some(&tables as *const _),
            Work::Draws,
            0x300,
            0x7200_0000,
            4096
        ));
        assert!(claim_shared_cbv(None, Work::Draws, 0x300, 0x7200_0000, 4096));
    }

    /// 8-entry `seen_tables` MRU skips exact repeat inserts without HashSet and clears on `clear_reuse`.
    #[test]
    fn seen_tables_mru_skips_repeats_and_clears_on_reuse() {
        use crate::native::host::mirror_tests::Recording;

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        let key = (0x100u64, 0x200u64, 0usize, 16usize, 0x3u64);
        assert!(insert_seen_table(
            None,
            Work::Draws,
            &mut scan.draws.seen_tables,
            &mut scan.seen_tables_mru,
            &mut scan.seen_tables_mru_sbuf,
            &mut scan.seen_tables_mru_cursor,
            key,
        ));
        assert!(
            seen_tables_mru_hit(&scan.seen_tables_mru, &scan.seen_tables_mru_sbuf, key, false),
            "first insert must note the MRU"
        );
        // Warm MRU alone: clear HashSet so a miss would insert again without the MRU.
        scan.draws.seen_tables.clear();
        assert!(
            !insert_seen_table(
                None,
                Work::Draws,
                &mut scan.draws.seen_tables,
                &mut scan.seen_tables_mru,
                &mut scan.seen_tables_mru_sbuf,
                &mut scan.seen_tables_mru_cursor,
                key,
            ),
            "MRU hit must skip before HashSet"
        );
        assert!(
            scan.draws.seen_tables.is_empty(),
            "MRU skip must not touch HashSet"
        );
        // Distinct sbuf_mask under the same span must still scan (zero missed textures).
        let other = (0x100u64, 0x200u64, 0usize, 16usize, 0xcu64);
        assert!(insert_seen_table(
            None,
            Work::Draws,
            &mut scan.draws.seen_tables,
            &mut scan.seen_tables_mru,
            &mut scan.seen_tables_mru_sbuf,
            &mut scan.seen_tables_mru_cursor,
            other,
        ));
        scan.clear_reuse(mem, true);
        assert!(
            scan.seen_tables_mru.iter().all(|e| e.is_none()),
            "clear_reuse must wipe the MRU"
        );
        assert!(insert_seen_table(
            None,
            Work::Draws,
            &mut scan.draws.seen_tables,
            &mut scan.seen_tables_mru,
            &mut scan.seen_tables_mru_sbuf,
            &mut scan.seen_tables_mru_cursor,
            key,
        ));
    }

    /// Shared cross-worker table claims must match a serial local `claim_span` sequence bit-for-bit.
    #[test]
    fn shared_table_scan_dedup_matches_serial_local_claims() {
        let shared = SharedTableScanDedup::default();
        let mut local: HashMap<(u64, u64), ScannedTableSlots> = HashMap::default();
        let mut scratch = HashMap::default();
        let seq = [
            (56usize, 72usize, u64::MAX, (1u64 << 2) | (1 << 10)),
            (58, 68, u64::MAX, 1 << 0),
            (60, 80, u64::MAX, 0),
            (56, 72, u64::MAX, (1 << 2) | (1 << 5) | (1 << 10) | (1 << 11)),
            (56, 72, u64::MAX, (1 << 5) | (1 << 11)),
        ];
        for &(at, end, cbv, sbuf) in &seq {
            let shared_need = claim_table_span(
                Some(&shared as *const _),
                Work::Draws,
                &mut scratch,
                0x100,
                0x200,
                at,
                end,
                cbv,
                sbuf,
            );
            let local_need = claim_table_span(None, Work::Draws, &mut local, 0x100, 0x200, at, end, cbv, sbuf);
            assert_eq!(shared_need, local_need, "at={at} end={end}");
        }
        // Draws and dispatches stay independent (same as per-ScanPart maps).
        let dispatch_need = claim_table_span(
            Some(&shared as *const _),
            Work::Dispatches,
            &mut scratch,
            0x100,
            0x200,
            56,
            72,
            u64::MAX,
            0,
        );
        assert_eq!(dispatch_need, (1u64 << 16) - 1);
        let mut mru = [None; 8];
        let mut mru_sbuf = [0u64; 8];
        let mut mru_cursor = 0u8;
        assert!(insert_seen_table(
            Some(&shared as *const _),
            Work::Draws,
            &mut HashSet::default(),
            &mut mru,
            &mut mru_sbuf,
            &mut mru_cursor,
            (0x100, 0x200, 0, 80, 0)
        ));
        assert!(!insert_seen_table(
            Some(&shared as *const _),
            Work::Draws,
            &mut HashSet::default(),
            &mut mru,
            &mut mru_sbuf,
            &mut mru_cursor,
            (0x100, 0x200, 0, 80, 0)
        ));
    }

    /// Local-first exact claims skip the shared Mutex on local hits; uncovered bits still share
    /// across workers; `clear_reuse` resets for the next submit.
    #[test]
    fn claim_table_span_exact_local_first_skips_shared_lock() {
        let shared = SharedTableScanDedup::default();
        let ptr = Some(&shared as *const _);
        let mut local_a: HashMap<(u64, u64), ScannedTableSlots> = HashMap::default();
        let mut exact_a: HashSet<ExactTableClaim> = HashSet::default();
        let mut local_b: HashMap<(u64, u64), ScannedTableSlots> = HashMap::default();
        let mut exact_b: HashSet<ExactTableClaim> = HashSet::default();

        let first = claim_table_span_exact(
            ptr, Work::Draws, &mut local_a, &mut exact_a, 0x100, 0x200, 0, 16, u64::MAX, 0,
        );
        assert_eq!(first, (1u64 << 16) - 1);

        // Overlap already in local_a: must return 0 even while the shared slow Mutex is held.
        let _hold = shared.draws.slow.lock().unwrap_or_else(|e| e.into_inner());
        let again = claim_table_span_exact(
            ptr, Work::Draws, &mut local_a, &mut exact_a, 0x100, 0x200, 4, 12, u64::MAX, 0,
        );
        assert_eq!(again, 0, "local hit must not take the shared lock");
        // Already-allocated table + chunk: even another worker claiming brand-new bits in the same
        // chunk must complete lock-free while the slow Mutex is held!
        let lock_free_high = claim_table_span_exact(
            ptr, Work::Draws, &mut local_b, &mut exact_b, 0x100, 0x200, 32, 48, u64::MAX, 0,
        );
        assert_eq!(
            lock_free_high,
            (1u64 << 16) - 1,
            "hot-path claim on already-allocated chunk must not take the slow Mutex"
        );
        drop(_hold);

        // Fresh worker local: shared filters bits worker A already claimed.
        let from_b = claim_table_span_exact(
            ptr, Work::Draws, &mut local_b, &mut exact_b, 0x100, 0x200, 0, 16, u64::MAX, 0,
        );
        assert_eq!(from_b, 0, "shared dedup must hide A's claims from B");

        // Uncovered high half: both local and shared still need those bits.
        let high = claim_table_span_exact(
            ptr, Work::Draws, &mut local_a, &mut exact_a, 0x100, 0x200, 16, 32, u64::MAX, 0,
        );
        assert_eq!(high, (1u64 << 16) - 1);

        shared.clear_reuse();
        exact_a.clear();
        for slots in local_a.values_mut() {
            slots.clear_reuse();
        }
        let after = claim_table_span_exact(
            ptr, Work::Draws, &mut local_a, &mut exact_a, 0x100, 0x200, 0, 16, u64::MAX, 0,
        );
        assert_eq!(after, (1u64 << 16) - 1, "clear_reuse must rescan next submit");
    }

    #[test]
    fn ensure_slot_map_occupied_bits_consistent_across_ops_and_high_indices() {
        let mut map = EnsureSlotMap::default();
        map.ensure_count(100_000);

        // Absent lookups & removes on empty map (including high indices > 4096) fast-exit cleanly.
        for &idx in &[0usize, 63, 64, 4096, 8193, 65_537] {
            assert!(!map.bit_present(idx));
            assert!(matches!(map.get(idx), EnsureFastSlot::Empty));
            assert!(map.get_mut(idx).is_none());
            map.set(idx, EnsureFastSlot::Empty);
            assert_eq!(map.occupied, 0);
        }

        let keys: [usize; 10] = [0, 1, 63, 64, 4095, 4096, 4097, 8193, 32_768, 65_537];
        for (i, &k) in keys.iter().enumerate() {
            let rec = [i as u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
            map.set(k, EnsureFastSlot::NonTextureRecord { record: rec });
            assert!(map.bit_present(k), "bit must be set after insert at {k}");
            assert!(
                matches!(map.get(k), EnsureFastSlot::NonTextureRecord { record } if record == rec),
                "get must return inserted record at {k}"
            );
            assert!(map.get_mut(k).is_some(), "get_mut must find inserted record at {k}");
        }
        assert_eq!(map.occupied, keys.len());

        // Overwrite existing keys: occupied count and bitset stay consistent.
        for (i, &k) in keys.iter().enumerate() {
            let rec = [(i as u8).wrapping_add(0x80), 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0xFF];
            map.set(k, EnsureFastSlot::NonTextureRecord { record: rec });
            assert!(map.bit_present(k));
            assert!(
                matches!(map.get(k), EnsureFastSlot::NonTextureRecord { record } if record == rec),
                "overwrite must update payload at {k}"
            );
        }
        assert_eq!(map.occupied, keys.len());

        // Removing absent keys (both inside and beyond occupied_bits) must not perturb state.
        for &absent in &[2usize, 65, 4098, 99_999] {
            assert!(!map.bit_present(absent));
            map.set(absent, EnsureFastSlot::Empty);
            assert!(!map.bit_present(absent));
            assert!(matches!(map.get(absent), EnsureFastSlot::Empty));
        }
        assert_eq!(map.occupied, keys.len());

        // Remove every other present key (including high indices > 4096) and verify exact state.
        for (i, &k) in keys.iter().enumerate() {
            if i % 2 == 0 {
                map.set(k, EnsureFastSlot::Empty);
                assert!(!map.bit_present(k), "bit must be cleared after remove at {k}");
                assert!(matches!(map.get(k), EnsureFastSlot::Empty));
                assert!(map.get_mut(k).is_none());
            }
        }
        assert_eq!(map.occupied, keys.len() / 2);
        for (i, &k) in keys.iter().enumerate() {
            if i % 2 == 1 {
                assert!(map.bit_present(k), "surviving key {k} must keep bit set");
                assert!(
                    matches!(map.get(k), EnsureFastSlot::NonTextureRecord { .. }),
                    "surviving key {k} must still be readable"
                );
            }
        }

        // `clear()` must zero every bit and drop every entry.
        map.clear();
        assert_eq!(map.occupied, 0);
        assert!(map.occupied_bits.iter().all(|&w| w == 0));
        for &k in &keys {
            assert!(!map.bit_present(k));
            assert!(matches!(map.get(k), EnsureFastSlot::Empty));
        }

        // Re-insert after clear + reset via `ensure_count(new_count)`.
        map.set(70_001, EnsureFastSlot::NonTextureObj { record: [7; 12], object_epoch: 42 });
        assert!(map.bit_present(70_001));
        assert!(matches!(map.get(70_001), EnsureFastSlot::NonTextureObj { object_epoch: 42, .. }));
        map.ensure_count(50_000);
        assert_eq!(map.occupied, 0);
        assert!(map.occupied_bits.iter().all(|&w| w == 0));
        assert!(!map.bit_present(70_001));
        assert!(matches!(map.get(70_001), EnsureFastSlot::Empty));
    }

    #[test]
    fn shared_table_scan_dedup_lock_free_concurrent_claims_disjoint_and_complete() {
        use std::sync::Barrier;

        const THREADS: usize = 8;
        // Straddles 64-slot word boundaries AND the 16,384-slot AtomicSlotChunk boundary.
        const TOTAL_SLOTS: usize = 17_024;
        let shared = SharedTableScanDedup::default();

        // Build overlapping spans covering every slot in 0..TOTAL_SLOTS across two tables.
        let mut spans: Vec<(u64, u64, usize, usize)> = Vec::new();
        for table in [0x200u64, 0x300u64] {
            let mut at = 0usize;
            while at < TOTAL_SLOTS {
                let end = (at + 48).min(TOTAL_SLOTS);
                spans.push((0x100, table, at, end));
                at += 24; // 50% overlap between adjacent spans
            }
            // Extra spans explicitly straddling word (64) and chunk (16,384) boundaries.
            spans.push((0x100, table, 56, 72));
            spans.push((0x100, table, 16_360, 16_408));
        }

        for round in 0..2 {
            let barrier = Barrier::new(THREADS);
            let per_thread: Vec<Vec<(u64, usize)>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..THREADS)
                    .map(|tid| {
                        let shared_ref = &shared;
                        let spans_ref = &spans;
                        let barrier_ref = &barrier;
                        s.spawn(move || {
                            let mut local_slots: HashMap<(u64, u64), ScannedTableSlots> =
                                HashMap::default();
                            let mut local_exact: HashSet<ExactTableClaim> = HashSet::default();
                            let mut claimed = Vec::new();
                            barrier_ref.wait();
                            // Each thread walks the full span list from a different starting offset
                            // so all threads race heavily on the exact same words & chunk boundaries.
                            let n = spans_ref.len();
                            let start = (tid * (n / THREADS + 1)) % n;
                            for step in 0..n {
                                let (h, t, at, end) = spans_ref[(start + step) % n];
                                let mut need = claim_table_span_exact(
                                    Some(shared_ref as *const _),
                                    Work::Draws,
                                    &mut local_slots,
                                    &mut local_exact,
                                    h,
                                    t,
                                    at,
                                    end,
                                    u64::MAX,
                                    0,
                                );
                                while need != 0 {
                                    let bit = need.trailing_zeros() as usize;
                                    need &= need - 1;
                                    claimed.push((t, at + bit));
                                }
                            }
                            claimed
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("worker")).collect()
            });

            // Verify zero double-claims and zero missed slots across both tables.
            for table in [0x200u64, 0x300u64] {
                let mut counts = vec![0u32; TOTAL_SLOTS];
                for list in &per_thread {
                    for &(t, slot) in list {
                        if t == table {
                            counts[slot] += 1;
                        }
                    }
                }
                for (slot, &c) in counts.iter().enumerate() {
                    assert_eq!(
                        c, 1,
                        "round={round} table={table:#x} slot={slot} claimed {c} times (expected 1)"
                    );
                }
            }

            // SBUF upgrade pass after CBV claims: each requested sbuf bit must still be claimed
            // by exactly one thread across all concurrent workers.
            let barrier_sbuf = Barrier::new(THREADS);
            let sbuf_claims: Vec<Vec<usize>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..THREADS)
                    .map(|tid| {
                        let shared_ref = &shared;
                        let barrier_ref = &barrier_sbuf;
                        s.spawn(move || {
                            let mut scratch: HashMap<(u64, u64), ScannedTableSlots> =
                                HashMap::default();
                            let mut claimed = Vec::new();
                            barrier_ref.wait();
                            let n = 64usize;
                            for step in 0..n {
                                let block = (tid * 7 + step) % n;
                                let at = 16_352 + block * 16;
                                let end = at + 32;
                                let sbuf_mask = 0x5555_5555u64; // every even offset in 0..32
                                let mut need = claim_table_span(
                                    Some(shared_ref as *const _),
                                    Work::Draws,
                                    &mut scratch,
                                    0x100,
                                    0x200,
                                    at,
                                    end,
                                    u64::MAX,
                                    sbuf_mask,
                                );
                                while need != 0 {
                                    let bit = need.trailing_zeros() as usize;
                                    need &= need - 1;
                                    claimed.push(at + bit);
                                }
                            }
                            claimed
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("sbuf worker")).collect()
            });
            let mut sbuf_counts = std::collections::BTreeMap::<usize, u32>::new();
            for list in &sbuf_claims {
                for &slot in list {
                    *sbuf_counts.entry(slot).or_insert(0) += 1;
                }
            }
            // Note: slots >= TOTAL_SLOTS (17_024) also get their CBV bits claimed once, while
            // every even slot in 16_352..17_024 (where CBV was already claimed) gets its SBUF bit
            // claimed by exactly 1 thread.
            for slot in (16_352..TOTAL_SLOTS).step_by(2) {
                assert_eq!(
                    sbuf_counts.get(&slot).copied().unwrap_or(0),
                    1,
                    "round={round} sbuf slot {slot} must be claimed exactly once"
                );
            }

            shared.clear_reuse();
        }
    }

    /// `merge_from` first-contributor take must match a push_bit_index merge (sorted finds equal).
    #[test]
    fn merge_from_first_contributor_matches_index_union() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_backend::resources::HeapKind;

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let slots = vec![0u32; 64 * 8];
        let heap = title
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 64)
            .expect("heap");
        let pipe: Rc<str> = Rc::from("merge_take");

        let mut serial = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        {
            let idx = serial.draws.slot_index(&heap, &pipe, true);
            let slot = &mut serial.draws.heaps[idx];
            slot.draws = 3;
            for i in [3usize, 7, 11, 3, 7] {
                push_bit_index(i, &mut slot.indices, &mut slot.seen_bits, heap.count);
            }
        }
        let expected = serial.found_sorted_by_work();

        let mut merged = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        let mut w0 = HeapDrawScan::<Recording>::new_worker(mem.clone(), true);
        let mut w1 = HeapDrawScan::<Recording>::new_worker(mem, true);
        {
            let idx = w0.draws.slot_index_in(&heap, &pipe, true, true);
            let slot = &mut w0.draws.heaps[idx];
            slot.draws = 2;
            for i in [3usize, 7] {
                push_bit_index(i, &mut slot.indices, &mut slot.seen_bits, heap.count);
            }
        }
        {
            let idx = w1.draws.slot_index_in(&heap, &pipe, true, true);
            let slot = &mut w1.draws.heaps[idx];
            slot.draws = 1;
            for i in [11usize, 3] {
                push_bit_index(i, &mut slot.indices, &mut slot.seen_bits, heap.count);
            }
        }
        merged.merge_from(&mut w0);
        merged.merge_from(&mut w1);
        assert_eq!(merged.found_sorted_by_work(), expected);
        assert_eq!(merged.visit_draw_counts(), (3, 0));
        drop(slots);
    }

    #[test]
    fn merge_from_skips_empty_and_swaps_first_preserving_readable() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_backend::resources::HeapKind;

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let slots = vec![0u32; 64 * 8];
        let heap = title
            .host
            .heap(HeapKind::Resource, slots.as_ptr() as u64, 64)
            .expect("heap");
        let pipe: Rc<str> = Rc::from("merge_swap");

        let mut expected = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        {
            let idx = expected.draws.slot_index(&heap, &pipe, true);
            let slot = &mut expected.draws.heaps[idx];
            slot.draws = 2;
            for i in [1usize, 4] {
                push_bit_index(i, &mut slot.indices, &mut slot.seen_bits, heap.count);
            }
        }
        let want = expected.found_sorted_by_work();

        let mut merged = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        merged.readable_cache.insert(0xDEAD_BEEF, true);
        let mut idle = HeapDrawScan::<Recording>::new_worker(mem.clone(), true);
        assert!(
            HeapDrawScan::merge_findings_empty(&idle.draws)
                && HeapDrawScan::merge_findings_empty(&idle.dispatches),
            "fresh worker must be empty for merge skip"
        );
        // Mimic visit_lists_heap_draws: skip merge_from on idle workers.
        let mut w0 = HeapDrawScan::<Recording>::new_worker(mem, true);
        {
            let idx = w0.draws.slot_index_in(&heap, &pipe, true, true);
            let slot = &mut w0.draws.heaps[idx];
            slot.draws = 2;
            for i in [1usize, 4] {
                push_bit_index(i, &mut slot.indices, &mut slot.seen_bits, heap.count);
            }
        }
        merged.merge_from(&mut w0);
        assert_eq!(
            merged.readable_cache.get(&0xDEAD_BEEF),
            Some(&true),
            "swap fast-path must not touch readable_cache"
        );
        assert_eq!(merged.found_sorted_by_work(), want);
        let _ = idle;
        drop(slots);
    }

    #[test]
    fn scan_part_reuses_heap_slots_and_clears_texture_spans() {
        use crate::native::host::mirror_tests::Recording;
        let mem = std::sync::Arc::new(PoolTable::default());
        let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        scan.draws.seen_texture_spans.insert((0x1000, 0x2000, 16, 4));
        assert!(!scan.draws.seen_texture_spans.insert((0x1000, 0x2000, 16, 4)));
        scan.draws.heaps.push(HeapScanSlot {
            heap_start: 0x1000,
            heap: None,
            heap_raw: None,
            indices: vec![3, 129],
            pipeline: Rc::from("p"),
            pipeline_raw: None,
            draws: 5,
            seen_bits: vec![1u64 << 3, 0, 1u64 << 1],
        });
        scan.clear_reuse(mem.clone(), true);
        assert!(scan.draws.seen_texture_spans.is_empty());
        assert_eq!(scan.draws.heaps.len(), 1);
        assert!(scan.draws.heaps[0].indices.is_empty());
        assert_eq!(scan.draws.heaps[0].draws, 0);
        assert!(scan.draws.heaps[0].seen_bits.iter().all(|&w| w == 0));

        // Exceeding 8 distinct heaps drops the inline slot list on clear_reuse to cap memory.
        for i in 1..=9u64 {
            scan.draws.heaps.push(HeapScanSlot {
                heap_start: 0x1000 + i * 0x1000,
                heap: None,
                heap_raw: None,
                indices: vec![i as usize],
                pipeline: Rc::from("p"),
                pipeline_raw: None,
                draws: 1,
                seen_bits: vec![1u64],
            });
        }
        assert!(scan.draws.heaps.len() > 8);
        scan.clear_reuse(mem, true);
        assert!(scan.draws.heaps.is_empty());
    }

    /// Parallel pre-hash of held revalidation spans must match serial `held_unchanged` folds.
    #[test]
    fn parallel_held_reval_prehash_matches_serial_held_unchanged() {
        const STEP: u64 = 32;
        const SLOTS: usize = 64;
        let mut records = vec![0u8; SLOTS * STEP as usize];
        for i in 0..SLOTS {
            let off = i * STEP as usize;
            // Distinct 12-byte heads; slot 7 mimics a direct-guest resource record (tag + gen in tail).
            records[off] = (i as u8).wrapping_mul(17).wrapping_add(3);
            records[off + 4..off + 8].copy_from_slice(&(i as u32).to_le_bytes());
            records[off + 8..off + 12].copy_from_slice(&(0xA000_u32.wrapping_add(i as u32)).to_le_bytes());
            if i == 7 {
                records[off..off + 4].copy_from_slice(b"vVIE");
                records[off + 12..off + 16].copy_from_slice(&0x1122_3344u32.to_le_bytes());
            }
        }
        let base = records.as_ptr();
        let mut buf = vec![0u8; 8192];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(41).wrapping_add(9);
        }

        for mode in [HeldHashMode::Legacy, HeldHashMode::Fast, HeldHashMode::Wide, HeldHashMode::Verify] {
            for &(at, end, resource) in &[(0usize, 16usize, true), (3, 40, true), (0, 8, false), (7, 8, true)] {
                let parallel = hash_readable_record_span(base, STEP, at, end, resource, mode);
                // Serial fold identical to `held_unchanged`'s readable fast path.
                let serial = {
                    let load_dep = |index: usize| -> [u8; 12] {
                        let handle = base as u64 + index as u64 * STEP;
                        // SAFETY: `records` owns `0..SLOTS` slots at stride STEP.
                        let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
                        let mut r: [u8; 12] = head[..12].try_into().unwrap();
                        if is_direct_guest(&r) && resource {
                            r[4..8].copy_from_slice(&head[12..16]);
                        }
                        r
                    };
                    match mode {
                        HeldHashMode::Fast | HeldHashMode::Wide => {
                            let mut h = 0u64;
                            for index in at..end {
                                h = fold_record_wide(h, &load_dep(index));
                            }
                            HeldHash::new(h)
                        }
                        HeldHashMode::Legacy => {
                            let mut h = 0u64;
                            for index in at..end {
                                h = fold_record(h, &load_dep(index));
                            }
                            HeldHash::new(h)
                        }
                        HeldHashMode::Verify => {
                            let mut acc = HeldHash::default();
                            for index in at..end {
                                acc = fold_record_verify(acc, &load_dep(index));
                            }
                            acc
                        }
                    }
                };
                assert_eq!(parallel, serial, "records mode={mode:?} at={at} end={end} resource={resource}");
                let loaded: Vec<[u8; 12]> = (at..end)
                    .map(|index| {
                        let handle = base as u64 + index as u64 * STEP;
                        // SAFETY: as above.
                        let head = unsafe { crate::native::host::read_volatile_16(handle as *const u8) };
                        let mut r: [u8; 12] = head[..12].try_into().unwrap();
                        if is_direct_guest(&r) && resource {
                            r[4..8].copy_from_slice(&head[12..16]);
                        }
                        r
                    })
                    .collect();
                assert_eq!(parallel, mode.records(&loaded), "HeldHashMode::records mode={mode:?}");
            }
        }

        for len in [0usize, 4, 7, 8, 31, 32, 100, 4096, 8192] {
            for align in 0..8usize {
                if align + len > buf.len() {
                    continue;
                }
                let slice = &buf[align..align + len];
                let ptr = slice.as_ptr();
                assert_eq!(
                    hash_ptr_legacy(ptr, len),
                    HeldHashMode::Legacy.bytes(slice),
                    "legacy len={len} align={align}"
                );
                assert_eq!(
                    hash_ptr_fast(ptr, len),
                    HeldHashMode::Fast.bytes(slice),
                    "fast len={len} align={align}"
                );
            }
        }

        // Workers hashing the same validated jobs must agree with a serial pass over those jobs.
        struct Job {
            base: *const u8,
            step: u64,
            at: usize,
            end: usize,
            kind_is_resource: bool,
            mode: HeldHashMode,
            buf: Option<(*const u8, usize, HeldHashMode)>,
        }
        // SAFETY: jobs only reference stack `records` / `buf` for the duration of `helpers::run`.
        unsafe impl Sync for Job {}

        let jobs: Vec<Job> = vec![
            Job {
                base,
                step: STEP,
                at: 0,
                end: 32,
                kind_is_resource: true,
                mode: HeldHashMode::Fast,
                buf: None,
            },
            Job {
                base,
                step: STEP,
                at: 8,
                end: 48,
                kind_is_resource: true,
                mode: HeldHashMode::Legacy,
                buf: None,
            },
            Job {
                base: std::ptr::null(),
                step: 0,
                at: 0,
                end: 0,
                kind_is_resource: false,
                mode: HeldHashMode::Fast,
                buf: Some((buf.as_ptr(), 4096, HeldHashMode::Fast)),
            },
            Job {
                base: std::ptr::null(),
                step: 0,
                at: 0,
                end: 0,
                kind_is_resource: false,
                mode: HeldHashMode::Legacy,
                buf: Some((buf.as_ptr().wrapping_add(16), 2048, HeldHashMode::Legacy)),
            },
        ];
        let serial: Vec<HeldHash> = jobs
            .iter()
            .map(|j| match j.buf {
                Some((ptr, len, mode)) => {
                    if mode == HeldHashMode::Fast {
                        hash_ptr_fast(ptr, len)
                    } else {
                        hash_ptr_legacy(ptr, len)
                    }
                }
                None => hash_readable_record_span(j.base, j.step, j.at, j.end, j.kind_is_resource, j.mode),
            })
            .collect();
        let outs: Vec<std::cell::UnsafeCell<HeldHash>> =
            (0..jobs.len()).map(|_| std::cell::UnsafeCell::new(HeldHash::default())).collect();
        struct Outs(*const [std::cell::UnsafeCell<HeldHash>]);
        // SAFETY: each index claimed once across PARTS.
        unsafe impl Sync for Outs {}
        let outs_ptr = Outs(outs.as_slice());
        let jobs_ref = &jobs[..];
        let next = AtomicUsize::new(0);
        const PARTS: usize = super::super::SYNC_THREADS;
        let work = || {
            loop {
                let p = next.fetch_add(1, Ordering::Relaxed);
                if p >= PARTS {
                    break;
                }
                let step = jobs_ref.len().div_ceil(PARTS);
                let start = p * step;
                let end = (start + step).min(jobs_ref.len());
                for i in start..end {
                    let j = &jobs_ref[i];
                    let h = match j.buf {
                        Some((ptr, len, mode)) => {
                            if mode == HeldHashMode::Fast {
                                hash_ptr_fast(ptr, len)
                            } else {
                                hash_ptr_legacy(ptr, len)
                            }
                        }
                        None => hash_readable_record_span(
                            j.base,
                            j.step,
                            j.at,
                            j.end,
                            j.kind_is_resource,
                            j.mode,
                        ),
                    };
                    // SAFETY: part owns `start..end`.
                    unsafe {
                        let ptr = &outs_ptr;
                        *(&*ptr.0)[i].get() = h;
                    }
                }
            }
        };
        // Fall back to serial fill when helpers are busy / unavailable (same as production path).
        if !super::super::helpers::run(&work) {
            for (i, h) in serial.iter().enumerate() {
                // SAFETY: single-threaded fallback write.
                unsafe {
                    *outs[i].get() = *h;
                }
            }
        }
        for (i, expected) in serial.iter().enumerate() {
            // SAFETY: joined (or filled serially) before read.
            let got = unsafe { *outs[i].get() };
            assert_eq!(got, *expected, "parallel job {i}");
        }
        drop((jobs, outs, records, buf));
    }

    /// Indexed `heap_draw_cmds` walk must match a full `cmds` walk, and a direct `cmds.push`
    /// desync falls back without dropping heap-draw finds.
    #[test]
    fn visit_native_list_heap_draw_cmds_matches_full_scan_and_falls_back() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{Cmd, ComputePso, NativeList};
        use crate::native::memory::PoolObserver as _;
        use baremetal_backend::resources::{HeapKind, Topology};

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        pool_mem[0] = 7;
        pool_mem[1] = 19;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7100_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 64 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 64).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7100_0000, 256));

        let heap_b = Binding {
            heap: true,
            name: "indexed_heap".into(),
            table_entries: vec![(0, 1)],
            bake_buf_masks: Some({
                let mut m = [0u64; 16];
                m[0] = 1;
                m
            }),
            ..Binding::default()
        };
        let plain_b = Binding {
            heap: false,
            name: "plain".into(),
            ..Binding::default()
        };

        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_b.clone()),
        }));
        list.set_compute_root_table(0, &heap, 0);
        list.barrier();
        list.copy_buffer_region(0x1000, 0x2000, 4);
        list.dispatch(1, 1, 1).unwrap();
        list.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(plain_b),
        }));
        list.dispatch(1, 1, 1).unwrap();
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(heap_b)));
        list.set_graphics_root_table(0, &heap, 0);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        list.barrier();

        assert_eq!(list.heap_draw_cmds_synced, list.cmds.len());
        assert!(!list.heap_draw_cmds.is_empty());

        let mut indexed = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        indexed.visit_native_list(&title, &list);
        let indexed_found = indexed.found_sorted_by_work();

        // Force the full-cmds path by clearing the watermark without clearing cmds.
        let mut full_list = list.snapshot();
        full_list.heap_draw_cmds.clear();
        full_list.heap_draw_cmds_synced = 0;
        assert_ne!(full_list.heap_draw_cmds_synced, full_list.cmds.len());
        let mut full = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        full.visit_native_list(&title, &full_list);
        assert_eq!(
            indexed_found,
            full.found_sorted_by_work(),
            "synced heap_draw_cmds walk must match full cmds walk"
        );
        assert!(
            !indexed_found[0].is_empty() || !indexed_found[1].is_empty(),
            "fixture must discover at least one heap index"
        );

        // Direct cmds.push desyncs the watermark; fallback must still find the extra heap draw.
        list.cmds.push(Cmd::Dispatch {
            pso: Rc::new(ComputePso {
                pso: (),
                threads: [64, 1, 1],
                binding: Some(Binding {
                    heap: true,
                    name: "direct_push".into(),
                    ..Binding::default()
                }),
            }),
            root: vec![Some(crate::native::list::Root::Constants(vec![23]))],
            heaps: (Some(heap.clone()), None),
            groups: [1, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
            records: (0, 1),
        });
        assert_ne!(list.heap_draw_cmds_synced, list.cmds.len());
        let mut fallback = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        fallback.visit_native_list(&title, &list);
        let got = fallback.found_sorted_by_work();
        let has_23 = got[1].iter().any(|(_, ix)| ix.contains(&23));
        assert!(has_23, "desynced direct push must fall back and scan the new dispatch: {got:?}");

        drop((pool_mem, records));
    }

    /// ≥16 identical heap draws: unique-sig walk must match visiting every indexed cmd.
    #[test]
    fn visit_native_list_unique_sigs_match_every_heap_draw() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{ComputePso, NativeList};
        use crate::native::memory::PoolObserver as _;
        use baremetal_backend::resources::HeapKind;

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        pool_mem[0] = 7;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7100_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 64 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 64).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7100_0000, 256));

        let heap_b = Binding {
            heap: true,
            name: "unique_heap".into(),
            table_entries: vec![(0, 1)],
            bake_buf_masks: Some({
                let mut m = [0u64; 16];
                m[0] = 1;
                m
            }),
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_b),
        });
        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &heap, 0);
        for _ in 0..24 {
            list.dispatch(1, 1, 1).unwrap();
        }
        assert!(list.heap_draw_cmds.len() >= 16);

        let mut unique = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        unique.visit_native_list_cmd_indices(&title, &list, &list.heap_draw_cmds);

        let mut every = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        // deps.is_some() disables unique path — force every visit via a fresh scan with deps.
        // Prefer: clear watermark length check by visiting indices with deps=None but call
        // visit_native_cmd in a loop directly for the reference.
        for &ci in &list.heap_draw_cmds {
            if let Some(cmd) = list.cmds.get(ci as usize) {
                every.visit_native_cmd(&title, &list, cmd);
            }
        }
        assert_eq!(
            unique.found_sorted_by_work(),
            every.found_sorted_by_work(),
            "unique-sig native walk must match visiting every heap_draw_cmd"
        );
        assert_eq!(
            unique.visit_draw_counts().1,
            1,
            "24 identical dispatches must visit once via unique-sig"
        );
        assert_eq!(every.visit_draw_counts().1, 24);

        drop((pool_mem, records));
    }

    /// Parallel `visit_lists_heap_draws` (multi-list and single ≥64) must match serial finds.
    #[test]
    fn parallel_keep_heap_draw_sources_matches_serial_multi_and_single_large() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{ComputePso, NativeList};
        use crate::native::memory::PoolObserver as _;
        use baremetal_backend::resources::HeapKind;

        if !parallel_sync_named_enabled() {
            return;
        }

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        pool_mem[0] = 7;
        pool_mem[1] = 19;
        pool_mem[2] = 23;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7100_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 64 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 64).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7100_0000, 256));

        let heap_b = Binding {
            heap: true,
            name: "parallel_keep".into(),
            table_entries: vec![(0, 1)],
            bake_buf_masks: Some({
                let mut m = [0u64; 16];
                m[0] = 1;
                m
            }),
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_b),
        });

        let make_list = |n: usize, idx_base: u32| {
            let mut list = NativeList::<Recording>::default();
            list.set_heaps(Some(&heap), None);
            list.set_compute_pipeline(&pso);
            list.set_compute_root_table(0, &heap, 0);
            for i in 0..n {
                list.set_compute_root_constants(1, &[idx_base.wrapping_add(i as u32) % 64]);
                list.dispatch(1, 1, 1).unwrap();
            }
            assert_eq!(list.heap_draw_cmds_synced, list.cmds.len());
            list
        };

        let assert_parallel_matches = |title: &mut Title<Recording>, lists: &[&NativeList<Recording>]| {
            let total: usize = lists.iter().map(|l| native_list_scan_cmd_count(l)).sum();
            assert!(
                total >= 64,
                "fixture needs ≥64 scan cmds for parallel path, got {total}"
            );
            let mut serial = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
            for &list in lists {
                serial.visit_native_list(title, list);
            }
            let expected = serial.found_sorted_by_work();
            assert!(
                !expected[0].is_empty() || !expected[1].is_empty(),
                "fixture must discover at least one heap index"
            );

            for unlock_on in [false, true] {
                for _ in 0..2 {
                    let mut parallel = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
                    crate::native::offlock_prep::with_unlock_for_test(unlock_on, || {
                        title.visit_lists_heap_draws(lists, &mut parallel);
                    });
                    assert_eq!(
                        parallel.found_sorted_by_work(),
                        expected,
                        "parallel keep scan (unlock={unlock_on}) must match serial visit_native_list"
                    );
                }
            }
        };

        // Multi-list: 4×18 synced heap draws (≥64 across lists).
        let multi: [NativeList<Recording>; 4] = [
            make_list(18, 0),
            make_list(18, 1),
            make_list(18, 2),
            make_list(18, 3),
        ];
        let multi_refs: [&NativeList<Recording>; 4] = [&multi[0], &multi[1], &multi[2], &multi[3]];
        assert_parallel_matches(&mut title, &multi_refs);

        // Single medium list ≥64 cmds chunked across workers.
        let large = make_list(72, 5);
        assert!(native_list_scan_cmd_count(&large) >= 64);
        assert_parallel_matches(&mut title, &[&large]);

        drop((pool_mem, records));
    }

    /// Repeated draws/dispatches with identical root table spans and CBVs must match a legacy
    /// (`fast=false`) scan's `found_sorted_by_work` (exact-claim + buffer dedup is bit-exact).
    #[test]
    fn repeated_identical_roots_match_legacy_found_sorted_by_work() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::PoolObserver as _;

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        pool_mem[0] = 11;
        pool_mem[64] = 22;
        pool_mem[128] = 33;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7200_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 64 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 64).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7200_0000, 256));
        crate::descriptor::record(start + 32, crate::descriptor::View::Constant(0x7200_0100, 256));

        let mut masks = [0u64; 16];
        masks[0] = 0b11;
        let binding = Binding {
            heap: true,
            name: "dedup_roots".into(),
            table_entries: vec![(0, 2)],
            bake_buf_masks: Some(masks),
            views: vec![(1, crate::native::list::View::Cbv)],
            ..Binding::default()
        };
        // Root CBV at slot 1 carries index 33; table slots 0/1 carry 11 and 22.
        let roots = [
            (0, RootRef::Table(&heap, 0)),
            (1, RootRef::View(0x7200_0200)),
        ];

        let visit_many = |fast: bool| {
            let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), fast);
            for _ in 0..8 {
                scan.visit_draw(&title, &binding, &heap, roots.iter().copied(), None);
                scan.visit_dispatch(&title, &binding, &heap, roots.iter().copied(), None);
            }
            scan.found_sorted_by_work()
        };

        let deduped = visit_many(true);
        let legacy = visit_many(false);
        assert_eq!(
            deduped, legacy,
            "fast exact-claim dedup must match legacy found_sorted_by_work"
        );
        let draw_ix = &deduped[0];
        let disp_ix = &deduped[1];
        assert_eq!(draw_ix, disp_ix, "draws and dispatches use separate buckets but same roots");
        let indices: Vec<usize> = draw_ix.iter().flat_map(|(_, ix)| ix.iter().copied()).collect();
        assert!(indices.contains(&11) && indices.contains(&22) && indices.contains(&33), "{indices:?}");

        // One visit equals eight: dedup must not drop finds, only skip guest re-reads.
        let mut once = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        once.visit_draw(&title, &binding, &heap, roots.iter().copied(), None);
        once.visit_dispatch(&title, &binding, &heap, roots.iter().copied(), None);
        assert_eq!(once.found_sorted_by_work(), deduped);

        drop((pool_mem, records));
    }

    /// Unrelated pool remaps must not force a held-segment rescan; overlapping remaps must.
    #[test]
    fn held_scan_skips_unrelated_pool_gen_and_rescans_overlapping() {
        use crate::hold::Item;
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{Binding, NativeList, View as ListView};
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_backend::resources::Topology;
        use std::rc::Rc;

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut buf_bytes = [0u32; 1024];
        buf_bytes[1023] = 3;
        let data = buf_bytes.as_mut_ptr();
        let va = 0x10000usize;
        let pool = PoolInfo {
            id: 1,
            base: data as usize,
            len: std::mem::size_of_val(&buf_bytes),
            memory_entry: None,
        };
        mem.mapped(va, pool.len, &pool, 0);

        let mut t = Title::new(Recording::default(), mem.clone());
        let mut views = [0u32; 8 * 8];
        let records = views.as_mut_ptr();
        let heap = t.host.heap(HeapKind::Resource, records as u64, 8).unwrap();

        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(Binding {
            heap: true,
            views: vec![(1, ListView::Cbv)],
            ..Default::default()
        })));
        list.set_graphics_root_table(0, &heap, 0);
        list.set_graphics_root_view(1, va as u64);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        t.held.push(1, Item::Segment(Rc::new(list), Vec::new()));

        let scan = |t: &mut Title<Recording>| {
            t.sync_serial += 1;
            let mut scan = HeapDrawScan::new(mem.clone());
            t.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Legacy);
            (
                scan.found().0,
                t.held_scanned.values().next().map(|e| e.1),
                t.held_scanned.values().next().map(|e| e.6.pool_gen.get()),
            )
        };

        let (found, serial0, gen0) = scan(&mut t);
        assert_eq!(found, vec![3]);
        let serial0 = serial0.expect("cached");
        let gen0 = gen0.expect("cached");

        // (a) Map/unmap an unrelated 64 KiB range far from the held CBV — cache hit.
        let mut other = vec![0u8; 0x1_0000];
        let other_pool = PoolInfo {
            id: 2,
            base: other.as_mut_ptr() as usize,
            len: other.len(),
            memory_entry: None,
        };
        mem.mapped(0x8000_0000, 0x1_0000, &other_pool, 0);
        assert!(mem.generation() > gen0, "unrelated map must bump pool_gen");
        let (found, serial, pool_g) = scan(&mut t);
        assert_eq!(found, vec![3]);
        assert_eq!(serial, Some(serial0), "unrelated remap must not rescan held segment");
        assert_eq!(pool_g, Some(mem.generation()), "hit must refresh cached pool_gen");
        mem.unmapped(0x8000_0000, 0x1_0000);
        let (found, serial, _) = scan(&mut t);
        assert_eq!(found, vec![3]);
        assert_eq!(serial, Some(serial0), "unrelated unmap must not rescan held segment");

        // (b) Remap the held CBV's own range — cache miss / rescan.
        mem.unmapped(va, pool.len);
        mem.mapped(va, pool.len, &pool, 0);
        let (found, serial, _) = scan(&mut t);
        assert_eq!(found, vec![3]);
        assert_ne!(serial, Some(serial0), "overlapping pool remap must force a rescan");

        drop((buf_bytes, views, other));
    }

    /// Same-frame held absorb must skip re-hash when every live segment was validated this frame
    /// (`HELD_REVAL_ONCE_A_FRAME`), even if a pool remap woke the outer list_local skip finger.
    #[test]
    fn held_scan_same_frame_absorb_skips_rehash_after_first_validation() {
        use crate::hold::Item;
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{Binding, NativeList, View as ListView};
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_backend::resources::Topology;
        use std::rc::Rc;

        if !held_reval_once_a_frame() {
            return;
        }
        // Loading (frame 0) intentionally revalidates every submit.
        if crate::frame::current() == 0 {
            let mut token = 0u64;
            let _ = crate::frame::wait(
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                2, // TOKEN_ON_TIMEOUT
                &mut token,
            );
        }
        let frame = crate::frame::current();
        assert_ne!(frame, 0, "need a non-zero frame for same-frame held absorb");

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut buf_bytes = [0u32; 1024];
        buf_bytes[1023] = 7;
        let data = buf_bytes.as_mut_ptr();
        let va = 0x20000usize;
        let pool = PoolInfo {
            id: 3,
            base: data as usize,
            len: std::mem::size_of_val(&buf_bytes),
            memory_entry: None,
        };
        mem.mapped(va, pool.len, &pool, 0);

        let mut t = Title::new(Recording::default(), mem.clone());
        let mut views = [0u32; 8 * 8];
        let records = views.as_mut_ptr();
        let heap = t.host.heap(HeapKind::Resource, records as u64, 8).unwrap();

        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(Binding {
            heap: true,
            views: vec![(1, ListView::Cbv)],
            ..Default::default()
        })));
        list.set_graphics_root_table(0, &heap, 0);
        list.set_graphics_root_view(1, va as u64);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        t.held.push(1, Item::Segment(Rc::new(list), Vec::new()));

        let run = |t: &mut Title<Recording>| {
            t.sync_serial += 1;
            let mut scan = HeapDrawScan::new(mem.clone());
            t.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Legacy);
            (
                scan.found().0,
                t.held_scanned
                    .values()
                    .next()
                    .map(|e| e.6.validated_frame.get()),
            )
        };

        let (found, validated) = run(&mut t);
        assert_eq!(found, vec![7]);
        assert_eq!(validated, Some(frame));

        // Unrelated pool bump would defeat list_local's HeldSkipFinger but must not rehash here.
        let mut other = vec![0u8; 0x1_0000];
        let other_pool = PoolInfo {
            id: 4,
            base: other.as_mut_ptr() as usize,
            len: other.len(),
            memory_entry: None,
        };
        mem.mapped(0x9000_0000, 0x1_0000, &other_pool, 0);

        let serial_before = t.held_scanned.values().next().map(|e| e.1);
        let (found, validated) = run(&mut t);
        assert_eq!(found, vec![7]);
        assert_eq!(validated, Some(frame));
        assert_eq!(
            t.held_scanned.values().next().map(|e| e.1),
            serial_before,
            "same-frame warm absorb must not rescan / rewrite the held cache entry"
        );

        drop((buf_bytes, views, other));
    }

    /// Partial same-frame warm hit: when 2 held segments are already warm for `cur_frame` and 1 is
    /// new or dirty, the 2 warm segments must be absorbed directly (`revalidated == 0`, cache
    /// serial untouched) while only the cold/dirty segment is scanned.
    #[test]
    fn held_scan_same_frame_absorbs_warm_segments_individually_around_dirty_segment() {
        use crate::hold::Item;
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{Binding, NativeList, View as ListView};
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_backend::resources::Topology;
        use std::rc::Rc;

        if !held_reval_once_a_frame() {
            return;
        }
        if crate::frame::current() == 0 {
            let mut token = 0u64;
            let _ = crate::frame::wait(
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                2, // TOKEN_ON_TIMEOUT
                &mut token,
            );
        }
        let frame = crate::frame::current();
        assert_ne!(frame, 0, "need a non-zero frame for same-frame held absorb");

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut buf_a = [0u32; 1024];
        let mut buf_b = [0u32; 1024];
        let mut buf_c = [0u32; 1024];
        buf_a[1023] = 2;
        buf_b[1023] = 4;
        buf_c[1023] = 6;
        let (va_a, va_b, va_c) = (0x20000usize, 0x30000usize, 0x40000usize);
        for (id, va, buf) in [(10, va_a, &mut buf_a), (11, va_b, &mut buf_b), (12, va_c, &mut buf_c)] {
            let pool = PoolInfo {
                id,
                base: buf.as_mut_ptr() as usize,
                len: std::mem::size_of::<[u32; 1024]>(),
                memory_entry: None,
            };
            mem.mapped(va, pool.len, &pool, 0);
        }

        let mut t = Title::new(Recording::default(), mem.clone());
        let mut views = [0u32; 8 * 8];
        let records = views.as_mut_ptr();
        let heap = t.host.heap(HeapKind::Resource, records as u64, 8).unwrap();

        let make_list = |va: usize| {
            let mut list = NativeList::<Recording>::default();
            list.set_heaps(Some(&heap), None);
            list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
            list.set_graphics_binding(Some(Rc::new(Binding {
                heap: true,
                views: vec![(1, ListView::Cbv)],
                ..Default::default()
            })));
            list.set_graphics_root_table(0, &heap, 0);
            list.set_graphics_root_view(1, va as u64);
            list.draw_instanced(3, 1, 0, 0).unwrap();
            Rc::new(list)
        };

        let seg_a = make_list(va_a);
        let seg_b = make_list(va_b);
        let seg_c = make_list(va_c);
        let key_a = Rc::as_ptr(&seg_a) as usize;
        let key_b = Rc::as_ptr(&seg_b) as usize;
        let key_c = Rc::as_ptr(&seg_c) as usize;
        t.held.push(1, Item::Segment(seg_a, Vec::new()));
        t.held.push(1, Item::Segment(seg_b, Vec::new()));

        let run = |t: &mut Title<Recording>| {
            t.sync_serial += 1;
            let mut scan = HeapDrawScan::new(mem.clone());
            let stats = t.scan_held_in_stats(&mut scan, Some(false), None, HeldHashMode::Legacy);
            let mut found = scan.found().0;
            found.sort_unstable();
            (found, stats)
        };

        // Initial scan warms segments A and B for `cur_frame`.
        let (found, stats) = run(&mut t);
        assert_eq!(found, vec![2, 4]);
        assert_eq!(stats, (2, 0, 0));
        let serial_a = t.held_scanned[&key_a].1;
        let serial_b = t.held_scanned[&key_b].1;

        // Add a brand-new 3rd segment C (`all_warm == false`) and mutate A's CBV in place without
        // remapping its pool: A and B must absorb directly without re-hashing/revalidating.
        buf_a[1023] = 1;
        t.held.push(2, Item::Segment(seg_c, Vec::new()));
        let (found, stats) = run(&mut t);
        assert_eq!(found, vec![2, 4, 6]);
        assert_eq!(stats, (1, 2, 0), "2 warm segments skipped with revalidated == 0, 1 new scanned");
        assert_eq!(t.held_scanned[&key_a].1, serial_a);
        assert_eq!(t.held_scanned[&key_b].1, serial_b);
        let serial_c = t.held_scanned[&key_c].1;

        // Mark segment C stale (`validated_frame = 0`) and dirty its CBV -> A & B still skip
        // without revalidating while C is re-checked and rescanned accurately.
        t.held_scanned[&key_c].6.validated_frame.set(0);
        buf_c[1023] = 7;
        let (found, stats) = run(&mut t);
        assert_eq!(found, vec![2, 4, 7]);
        assert_eq!(stats, (1, 2, 0), "2 warm segments skipped with revalidated == 0, 1 dirty rescanned");
        assert_eq!(t.held_scanned[&key_a].1, serial_a);
        assert_eq!(t.held_scanned[&key_b].1, serial_b);
        assert_ne!(t.held_scanned[&key_c].1, serial_c);

        // Next submit: all 3 warm -> fast zero-clone all_warm path.
        let (found, stats) = run(&mut t);
        assert_eq!(found, vec![2, 4, 7]);
        assert_eq!(stats, (0, 3, 0));

        drop((buf_a, buf_b, buf_c, views));
    }

    /// A warm held segment absorbed and ensured once in `cur_frame` skips duplicate `scan.absorb`
    /// on subsequent submits in the same frame when `all_warm == true`, and re-absorbs immediately
    /// when `cur_frame` advances or any texture/heap state epoch changes.
    #[test]
    fn warm_held_segment_skips_duplicate_absorb_within_same_frame_and_fails_closed() {
        use crate::native::list::View as ListView;
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_backend::resources::Topology;
        use std::rc::Rc;

        if !held_reval_once_a_frame() {
            return;
        }
        let advance_frame = || {
            let mut token = 0u64;
            let _ = crate::frame::wait(
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                2, // TOKEN_ON_TIMEOUT
                &mut token,
            );
            crate::frame::current()
        };
        let frame1 = if crate::frame::current() == 0 {
            advance_frame()
        } else {
            crate::frame::current()
        };
        assert_ne!(frame1, 0);

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut buf_a = [0u32; 1024];
        buf_a[1023] = 3;
        let va_a = 0x50000usize;
        let pool = PoolInfo {
            id: 21,
            base: buf_a.as_mut_ptr() as usize,
            len: std::mem::size_of::<[u32; 1024]>(),
            memory_entry: None,
        };
        mem.mapped(va_a, pool.len, &pool, 0);

        use crate::hold::Item;
        use crate::native::host::mirror_tests::Recording;
        let mut t = Title::new(Recording::default(), mem.clone());
        let mut views = [0u32; 8 * 8];
        let heap = t.host.heap(HeapKind::Resource, views.as_mut_ptr() as u64, 8).unwrap();

        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(Binding {
            heap: true,
            views: vec![(1, ListView::Cbv)],
            ..Default::default()
        })));
        list.set_graphics_root_table(0, &heap, 0);
        list.set_graphics_root_view(1, va_a as u64);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        let seg_a = Rc::new(list);
        t.held.push(1, Item::Segment(seg_a, Vec::new()));

        let run_submit = |t: &mut Title<Recording>| {
            t.sync_serial += 1;
            let mut scan = HeapDrawScan::new_fast(mem.clone(), true);
            let stats = t.scan_held_in_stats(&mut scan, Some(false), None, HeldHashMode::Legacy);
            let mut absorbed = scan.found().0;
            absorbed.sort_unstable();
            t.finish_heap_draw_scan(scan);
            (absorbed, stats)
        };

        // Submit 1 in frame1: freshly scanned, absorbed, and cleanly ensured.
        let (absorbed, stats) = run_submit(&mut t);
        assert_eq!(absorbed, vec![3]);
        assert_eq!(stats, (1, 0, 0));

        // Submit 2 in same frame1 with unchanged epochs: all_warm skips duplicate absorb.
        let (absorbed, stats) = run_submit(&mut t);
        assert!(
            absorbed.is_empty(),
            "already-ensured warm held segment must skip duplicate scan.absorb in same frame"
        );
        assert_eq!(stats, (0, 1, 0));

        // Texture state change (upload counter / eviction / resources_epoch) fails closed.
        t.stats.detiles = t.stats.detiles.wrapping_add(1);
        let (absorbed, stats) = run_submit(&mut t);
        assert_eq!(
            absorbed,
            vec![3],
            "texture upload epoch bump must force immediate re-absorb"
        );
        assert_eq!(stats, (0, 1, 0));

        // Re-settled after re-ensure -> skips again in same frame.
        let (absorbed, _) = run_submit(&mut t);
        assert!(absorbed.is_empty());

        // Host texture eviction/give-up fails closed immediately.
        t.host.evict_texture(0x9999);
        let (absorbed, _) = run_submit(&mut t);
        assert_eq!(
            absorbed,
            vec![3],
            "texture eviction must force immediate re-absorb"
        );

        // Re-settled -> skips again.
        let (absorbed, _) = run_submit(&mut t);
        assert!(absorbed.is_empty());

        // Heap image-table version change fails closed immediately.
        heap.images.borrow_mut().of.insert(0, 0xBAD0);
        let (absorbed, _) = run_submit(&mut t);
        assert_eq!(
            absorbed,
            vec![3],
            "heap image-table version change must force immediate re-absorb"
        );

        // Re-settled -> skips again.
        let (absorbed, _) = run_submit(&mut t);
        assert!(absorbed.is_empty());

        // Advancing `cur_frame` fails closed and re-absorbs immediately.
        let frame2 = advance_frame();
        assert_ne!(frame2, frame1);
        let (absorbed, stats) = run_submit(&mut t);
        assert_eq!(
            absorbed,
            vec![3],
            "frame advance must force immediate re-absorb"
        );
        assert_eq!(stats, (0, 1, 1));

        // Second submit in frame2 skips again.
        let (absorbed, stats) = run_submit(&mut t);
        assert!(absorbed.is_empty());
        assert_eq!(stats, (0, 1, 0));

        drop((buf_a, views));
    }

    #[test]
    fn fresh_held_segments_parallel_matches_serial_bit_for_bit() {
        use crate::descriptor::{View as DescView, record};
        use crate::hold::Item;
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{Binding, NativeList, View as ListView};
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_backend::resources::Topology;
        use std::rc::Rc;

        const SEG_COUNT: usize = 8;
        let mem = std::sync::Arc::new(PoolTable::default());
        let mut bufs: Vec<[u32; 1024]> = (0..SEG_COUNT).map(|_| [0u32; 1024]).collect();
        let mut vas = Vec::with_capacity(SEG_COUNT);
        for (k, buf) in bufs.iter_mut().enumerate() {
            // Distinct resource-heap texture index per segment (valid indices 1..=SEG_COUNT).
            buf[1023] = (k as u32) + 1;
            let va = 0x20_0000usize + k * 0x1_0000;
            vas.push(va);
            let pool = PoolInfo {
                id: 100 + k,
                base: buf.as_mut_ptr() as usize,
                len: std::mem::size_of::<[u32; 1024]>(),
                memory_entry: None,
            };
            mem.mapped(va, pool.len, &pool, 0);
        }

        let mut t = Title::new(Recording::default(), mem.clone());
        let mut views = vec![0u32; 8 * 16];
        let records_addr = views.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, records_addr, 16).unwrap();
        // Put each segment's CBV into heap slot `k` so `visit_draw` scans table records too
        // (exercises both `upgrade_worker_found` and `HeldDeps::upgrade_worker_records`).
        for (k, &va) in vas.iter().enumerate() {
            record(
                records_addr + (k as u64) * 32,
                DescView::Constant(va as u64, std::mem::size_of::<[u32; 1024]>() as u32),
            );
        }

        let lists: Vec<Rc<NativeList<Recording>>> = (0..SEG_COUNT)
            .map(|k| {
                let mut list = NativeList::<Recording>::default();
                list.set_heaps(Some(&heap), None);
                list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
                list.set_graphics_binding(Some(Rc::new(Binding {
                    heap: true,
                    views: vec![(1, ListView::Cbv)],
                    table_entries: vec![(0, 1)],
                    ..Default::default()
                })));
                list.set_graphics_root_table(0, &heap, k);
                list.set_graphics_root_view(1, vas[k] as u64);
                list.draw_instanced(3, 1, 0, 0).unwrap();
                Rc::new(list)
            })
            .collect();

        // 1. Direct serial `fresh_found` vs parallel `fresh_found_parallel` comparison.
        let mut sub_ser = HeapDrawScan::new_fast(mem.clone(), true);
        let serial_res: Vec<_> = lists
            .iter()
            .map(|l| t.fresh_found(&mut sub_ser, l, HeldHashMode::Fast))
            .collect();
        let list_refs: Vec<&NativeList<Recording>> = lists.iter().map(|l| &**l).collect();
        let mut readable = HashMap::default();
        let parallel_res =
            t.fresh_found_parallel(&list_refs, HeldHashMode::Fast, true, &mut readable);

        assert_eq!(parallel_res.len(), serial_res.len());
        for (k, (par, ser)) in parallel_res.iter().zip(serial_res.iter()).enumerate() {
            let (ref pf, pfp, ref pbufs, ref pdeps) = *par;
            let (ref sf, sfp, ref sbufs, ref sdeps) = *ser;
            assert_eq!(pfp, sfp, "segment {k} fp mismatch");
            let norm_found = |f: &HeapFound<Recording>| {
                f.iter()
                    .map(|(h, ix, pipe, n, w)| {
                        let mut s = ix.clone();
                        s.sort_unstable();
                        (h.start, s, pipe.as_ref().to_owned(), *n, *w)
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(norm_found(pf), norm_found(sf), "segment {k} found mismatch");
            let norm_bufs = |b: &[BufRec]| {
                b.iter()
                    .map(|r| (r.addr, r.len, r.fallback, r.hash, r.src, r.pool))
                    .collect::<Vec<_>>()
            };
            assert_eq!(norm_bufs(pbufs), norm_bufs(sbufs), "segment {k} bufs mismatch");
            assert!(pdeps.records_raw.is_empty(), "worker records_raw must be drained after upgrade");
            assert!(!pdeps.worker_mode, "worker_mode must be cleared after upgrade");
            let norm_recs = |d: &HeldDeps<Recording>| {
                d.records
                    .iter()
                    .map(|(h, at, end, hash)| (h.start, *at, *end, *hash))
                    .collect::<Vec<_>>()
            };
            assert_eq!(norm_recs(pdeps), norm_recs(sdeps), "segment {k} deps.records mismatch");
            assert!(!pdeps.records.is_empty(), "segment {k} must have upgraded table record deps");
            assert_eq!(pdeps.words, sdeps.words, "segment {k} deps.words mismatch");
        }

        // 2. End-to-end `scan_held_in_stats` with 8 fresh segments -> parallel path + cache populate.
        for (k, seg) in lists.iter().enumerate() {
            t.held.push(k + 1, Item::Segment(Rc::clone(seg), Vec::new()));
        }
        t.sync_serial += 1;
        let mut scan = HeapDrawScan::new_fast(mem.clone(), true);
        let stats = t.scan_held_in_stats(&mut scan, Some(false), None, HeldHashMode::Fast);
        assert_eq!(stats, (SEG_COUNT as u64, 0, 0));
        let mut found = scan.found().0;
        found.sort_unstable();
        assert_eq!(found, (1..=SEG_COUNT).collect::<Vec<_>>());
        assert_eq!(t.held_scanned.len(), SEG_COUNT);

        drop((bufs, views));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ensure_sources_remirrors_rec_stale_when_realized_and_preserves_slot_when_unrealizable() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::Swizzle;

        let mut t = Title::new(Recording::default(), Default::default());
        let memory = vec![0u32; 4096];
        let base = memory.as_ptr() as u64;
        let tex_a = crate::resource::test_texture_at(base, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let tex_b =
            crate::resource::test_texture_at(base + 2048, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let tex_c =
            crate::resource::test_texture_at(base + 4096, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let key_a = tex_a as usize;
        let key_b = tex_b as usize;
        let key_c = tex_c as usize;
        // Format 9999 is unrepresentable on host so `make_for_heap_read` leaves `texture_at == None`.
        let tex_bad =
            crate::resource::test_texture_at(base + 6144, (16, 16), 1, 9999, Swizzle::LINEAR.0, 0);
        let key_bad = tex_bad as usize;
        let slots = vec![0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
        let index = 2usize;
        let handle = start + index as u64 * 32;

        t.host.register_texture(key_a, &Rc::new(11));
        t.host.register_texture(key_b, &Rc::new(22));
        t.host.register_texture(key_c, &Rc::new(33));
        crate::descriptor::record(handle, View::Shader(key_a, None));
        assert!(t.host.mirror(handle).is_ok_and(|done| done));
        assert_eq!(heap.shows_at(index), Some(key_a));

        // 1. Bindless slot overwritten with realized `key_b` (`mir=rec_stale`): FastMode::On must
        //    re-mirror to `key_b` so the draw does not sample stale `key_a` forever, and cache it.
        crate::descriptor::record(handle, View::Shader(key_b, None));
        assert_eq!(t.host.entry_mirror_status(&heap, index, Some(key_b)).1, "mir=rec_stale");
        assert!(!t.host.is_covered(key_b) && !t.host.is_evicted(key_b));
        let on = t.ensure_sources_with_fast(&heap, &[index], "rec_stale", 1, Work::Draws, None, FastMode::On);
        assert_eq!(on.made, 1);
        assert_eq!(on.still_null, 0);
        assert_eq!(heap.shows_at(index), Some(key_b), "FastMode::On must re-mirror realized rec_stale bindless slot");
        let on_repeat = t.ensure_sources_with_fast(&heap, &[index], "rec_stale", 1, Work::Draws, None, FastMode::On);
        assert_eq!(on_repeat.null, 0, "re-mirrored slot must hit dense fast cache on repeat");

        // 2. FastMode::Off must also re-mirror a realized `mir=rec_stale` bindless slot.
        crate::descriptor::record(handle, View::Shader(key_c, None));
        assert_eq!(t.host.entry_mirror_status(&heap, index, Some(key_c)).1, "mir=rec_stale");
        let off = t.ensure_sources_with_fast(&heap, &[index], "rec_stale", 1, Work::Draws, None, FastMode::Off);
        assert_eq!(off.made, 1);
        assert_eq!(off.still_null, 0);
        assert_eq!(heap.shows_at(index), Some(key_c), "FastMode::Off must re-mirror realized rec_stale bindless slot");

        // 3. Negative control: when the new texture cannot be realized (`texture_at == None`),
        //    do not clobber the existing live slot on `mir=rec_stale`.
        crate::descriptor::record(handle, View::Shader(key_bad, None));
        assert_eq!(t.host.entry_mirror_status(&heap, index, Some(key_bad)).1, "mir=rec_stale");
        let bad = t.ensure_sources_with_fast(&heap, &[index], "rec_stale", 1, Work::Draws, None, FastMode::On);
        assert_eq!(bad.made, 0);
        assert_eq!(heap.shows_at(index), Some(key_c), "unrealizable rec_stale must not wipe live slot");

        drop((memory, slots));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn make_for_heap_read_skips_unloaded_upload_overlapping_live_gpu_written_target() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_formats::texture::Swizzle;

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut pool_mem = vec![0u8; 128 * 1024];
        let va = 0x40_0000usize;
        let pool = PoolInfo {
            id: 31,
            base: pool_mem.as_mut_ptr() as usize,
            len: pool_mem.len(),
            memory_entry: None,
        };
        mem.mapped(va, pool.len, &pool, 0);

        let mut t = Title::new(Recording::default(), mem.clone());
        let rt_res = crate::resource::test_texture_at(va as u64, (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
        let rt_words = crate::resource::texture_desc(rt_res).unwrap();
        let rt_info = crate::resource::placed_info(va as u64, &rt_words).unwrap();
        let rt_key = rt_res as usize;
        t.texture_created(rt_key, rt_info);
        assert!(t.realize(rt_key));
        t.gpu_written(rt_key);

        // Non-aliasable placed view overlapping the live GPU-written range `[va, va + 4096)`.
        let overlap_va = (va + 1024) as u64;
        let pl_res = crate::resource::test_texture_at(overlap_va, (32, 32), 1, 41, Swizzle::LINEAR.0, 0);
        let pl_words = crate::resource::texture_desc(pl_res).unwrap();
        let pl_key = super::super::placed_key(overlap_va, &pl_words);
        t.make_for_heap_read(pl_key, Some((overlap_va, pl_words)));
        assert!(
            t.host.texture_at(pl_key).is_none(),
            "placed view overlapping live GPU-written texture must not be created from title memory"
        );
        assert!(!t.textures.contains_key(&pl_key));
        assert!(!t.unloaded.contains(&pl_key));

        // Positive control: a disjoint placed view in the same pool still realizes cleanly.
        let clean_va = (va + 65536) as u64;
        let ok_res = crate::resource::test_texture_at(clean_va, (32, 32), 1, 41, Swizzle::LINEAR.0, 0);
        let ok_words = crate::resource::texture_desc(ok_res).unwrap();
        let ok_key = super::super::placed_key(clean_va, &ok_words);
        t.make_for_heap_read(ok_key, Some((clean_va, ok_words)));
        assert!(
            t.host.texture_at(ok_key).is_some(),
            "positive control: non-overlapping placed texture must still realize"
        );

        drop(pool_mem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ensure_sources_skips_null_address_placed_texture_without_still_null() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_formats::texture::Swizzle;

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut pool_mem = vec![0u8; 128 * 1024];
        let va = 0x50_0000usize;
        let pool = PoolInfo {
            id: 33,
            base: pool_mem.as_mut_ptr() as usize,
            len: pool_mem.len(),
            memory_entry: None,
        };
        mem.mapped(va, pool.len, &pool, 0);

        let mut t = Title::new(Recording::default(), mem.clone());
        let slots = vec![0u32; 16 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 16).unwrap();

        let tmpl = crate::resource::test_texture_at(va as u64, (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
        let res_words = crate::resource::texture_desc(tmpl).unwrap();
        let make_srv = |addr: u64| {
            let mut d = [0u32; 16];
            d[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
            d[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
            d[2] = 0x1688; // default component mapping
            d[5] = 1; // MipLevels
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            View::Placed(false, res_words, d)
        };

        // Slot 3: D3D12 null placed texture (address == 0) must not emit still_null in any FastMode.
        crate::descriptor::record(start + 3 * 32, make_srv(0));
        for mode in [FastMode::On, FastMode::Off, FastMode::Verify] {
            let got = t.ensure_sources_with_fast(&heap, &[3], "null_placed", 1, Work::Dispatches, None, mode);
            assert_eq!(
                (got.textures, got.null, got.still_null),
                (0, 0, 0),
                "null placed texture (address == 0) must be treated as non-texture in {mode:?}"
            );
        }

        // Positive control (slot 4): live placed texture at mapped VA realizes and mirrors cleanly.
        let live_key = super::super::placed_key(va as u64, &res_words);
        crate::descriptor::record(start + 4 * 32, make_srv(va as u64));
        let got = t.ensure_sources_with_fast(&heap, &[3, 4], "live_placed", 1, Work::Dispatches, None, FastMode::On);
        assert_eq!(got.textures, 1);
        assert_eq!(got.made, 1);
        assert_eq!(got.still_null, 0);
        assert_eq!(heap.shows_at(4), Some(live_key));
        assert_eq!(t.host.entry_mirror_status(&heap, 4, Some(live_key)).1, "mir=ok");

        drop((pool_mem, slots));
    }

    #[test]
    fn heap_draw_scan_seen_sigs_dedups_across_128_cmd_chunks_and_resets_on_reuse() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::list::{ComputePso, NativeList};
        use crate::native::memory::PoolObserver as _;
        use baremetal_backend::resources::HeapKind;

        let mem = std::sync::Arc::new(PoolTable::default());
        let title = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 65536 / 4];
        pool_mem[0] = 7;
        pool_mem[64] = 11;
        let pool = crate::native::memory::PoolInfo {
            id: 1,
            base: pool_mem.as_mut_ptr() as usize,
            len: 65536,
            memory_entry: None,
        };
        mem.mapped(0x7100_0000, 65536, &pool, 0);

        let mut records = vec![0u32; 64 * 8];
        let start = records.as_mut_ptr() as u64;
        let heap = title.host.heap(HeapKind::Resource, start, 64).unwrap();
        crate::descriptor::record(start, crate::descriptor::View::Constant(0x7100_0000, 256));
        crate::descriptor::record(
            start + 32,
            crate::descriptor::View::Constant(0x7100_0100, 256),
        );

        let heap_b = Binding {
            heap: true,
            name: "cross_chunk_sig".into(),
            table_entries: vec![(0, 1)],
            bake_buf_masks: Some({
                let mut m = [0u64; 16];
                m[0] = 1;
                m
            }),
            ..Binding::default()
        };
        let pso = Rc::new(ComputePso {
            pso: (),
            threads: [64, 1, 1],
            binding: Some(heap_b),
        });

        let mut list = NativeList::<Recording>::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        // 260 cmds spanning three chunks: 0..128, 128..256, and trailing 256..260 (<16).
        // Two distinct signatures (root table at 0 and at 1) repeat across every chunk boundary.
        for i in 0..260 {
            let at = if i % 2 == 0 { 0 } else { 1 };
            list.set_compute_root_table(0, &heap, at);
            list.dispatch(1, 1, 1).unwrap();
        }
        assert_eq!(list.heap_draw_cmds.len(), 260);

        let mut scan = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        for chunk in list.heap_draw_cmds.chunks(128) {
            scan.visit_native_list_cmd_indices(&title, &list, chunk);
        }
        assert_eq!(
            scan.visit_draw_counts().1,
            2,
            "two distinct sigs repeating across 128-cmd chunks must each visit once"
        );
        assert_eq!(scan.seen_sigs.len(), 2);
        let retained_cap = scan.seen_sigs.capacity();
        assert!(retained_cap >= 2);

        let mut reference = HeapDrawScan::<Recording>::new_fast(mem.clone(), true);
        for &ci in &list.heap_draw_cmds {
            if let Some(cmd) = list.cmds.get(ci as usize) {
                reference.visit_native_cmd(&title, &list, cmd);
            }
        }
        assert_eq!(
            scan.found_sorted_by_work(),
            reference.found_sorted_by_work(),
            "cross-chunk dedup scan must match visiting every command"
        );

        // `clear_reuse` wipes seen_sigs + MRU while retaining HashSet capacity for the next submit.
        scan.clear_reuse(mem.clone(), true);
        assert!(scan.seen_sigs.is_empty());
        assert!(scan.seen_sigs_mru.iter().all(Option::is_none));
        assert!(scan.seen_sigs.capacity() >= retained_cap);

        scan.visit_native_list_cmd_indices(&title, &list, &list.heap_draw_cmds[..128]);
        assert_eq!(
            scan.visit_draw_counts().1,
            2,
            "after clear_reuse, next submission must visit both signatures fresh"
        );

        // `clear_reuse_keep_caches` also wipes seen_sigs + MRU cleanly.
        scan.clear_reuse_keep_caches();
        assert!(scan.seen_sigs.is_empty());
        assert!(scan.seen_sigs_mru.iter().all(Option::is_none));

        drop((pool_mem, records));
    }

    #[test]
    fn ensure_sources_fast_on_keeps_o1_hit_across_unrelated_buffer_mirrors() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::memory::{PoolInfo, PoolObserver as _};
        use baremetal_formats::texture::Swizzle;

        let mem = std::sync::Arc::new(PoolTable::default());
        let mut t = Title::new(Recording::default(), mem.clone());
        let mut pool_mem = vec![0u32; 16384];
        mem.mapped(
            0x7a00_0000,
            65536,
            &PoolInfo { id: 1, base: pool_mem.as_mut_ptr() as usize, len: 65536, memory_entry: None },
            0,
        );
        let tex_mem = vec![0u32; 4096];
        let texture = crate::resource::test_texture_at(
            tex_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::LINEAR.0,
            0,
        );
        let key = texture as usize;
        let slots = vec![0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
        let tex_idx = 1usize;
        let tex_handle = start + tex_idx as u64 * 32;
        crate::descriptor::record(tex_handle, View::Shader(key, None));
        t.host.register_texture(key, &Rc::new(77));
        assert!(t.host.mirror(tex_handle).is_ok_and(|done| done));

        // Prime dense Texture slot.
        let primed = t.ensure_sources_with_fast(&heap, &[tex_idx], "img_ver", 1, Work::Draws, None, FastMode::On);
        assert_eq!(primed.textures, 1);
        let (stored_img_ver, stored_mir_ver) = match t.ensure_dense[&heap.start].get(tex_idx) {
            EnsureFastSlot::Texture { images_ver, mirrored_ver, .. } => (images_ver, mirrored_ver),
            _ => panic!("expected primed Texture slot"),
        };
        assert_eq!(stored_mir_ver, t.host.image_mirrored_version());

        // Mirror unrelated buffers on the same heap: heap.mirrored.version() advances, while
        // images.of.version() and image_mirrored_version() stay untouched.
        let raw_ver_before = heap.mirrored.borrow().version();
        crate::descriptor::record(start + 2 * 32, View::Constant(0x7a00_0000, 256));
        crate::descriptor::record(start + 3 * 32, View::Constant(0x7a00_0100, 256));
        assert!(t.host.mirror(start + 2 * 32).is_ok_and(|done| done));
        assert!(t.host.mirror(start + 3 * 32).is_ok_and(|done| done));
        assert!(heap.mirrored.borrow().version() > raw_ver_before);
        assert_eq!(heap.images.borrow().of.version(), stored_img_ver);
        assert_eq!(t.host.image_mirrored_version(), stored_mir_ver);

        let hit = t.ensure_sources_with_fast(&heap, &[tex_idx], "img_ver", 1, Work::Draws, None, FastMode::On);
        assert_eq!(hit.textures, 1);
        assert_eq!(hit.memo_hits, 1);

        // Removing the texture's mirror stamp directly must still invalidate cleanly.
        heap.mirrored.borrow_mut().remove(&tex_idx);
        let after_rm = t.ensure_sources_with_fast(&heap, &[tex_idx], "img_ver", 1, Work::Draws, None, FastMode::On);
        assert_eq!(after_rm.memo_hits, 0, "direct mirrored removal must invalidate O(1) fast path");
        assert_eq!(after_rm.textures, 1);
        assert_eq!(t.host.entry_mirror_status(&heap, tex_idx, Some(key)).1, "mir=ok");

        // Overwriting the texture slot via Quick::Buffer (even after mirrored[tex_idx] was cleared)
        // must clear images.of and invalidate the O(1) fast path when the texture record returns.
        let tex_rec_saved = crate::native::host::record_at(tex_handle);
        heap.mirrored.borrow_mut().remove(&tex_idx);
        crate::descriptor::record(tex_handle, View::Constant(0x7a00_0200, 256));
        assert!(t.host.mirror(tex_handle).is_ok_and(|done| done));
        assert_eq!(heap.shows_at(tex_idx), None);
        // Restore the original texture record bytes in title memory without re-mirroring:
        // EnsureFastSlot::Texture must NOT take the O(1) hit over the buffer descriptor!
        unsafe {
            (tex_handle as *mut [u8; 12]).write_unaligned(tex_rec_saved);
        }
        let after_overwrite =
            t.ensure_sources_with_fast(&heap, &[tex_idx], "img_ver", 1, Work::Draws, None, FastMode::On);
        assert_eq!(
            after_overwrite.memo_hits, 0,
            "buffer overwrite of a former texture slot must invalidate EnsureFastSlot::Texture"
        );
        assert_eq!(after_overwrite.textures, 1);
        assert_eq!(t.host.entry_mirror_status(&heap, tex_idx, Some(key)).1, "mir=ok");

        crate::descriptor::forget(key);
        drop((pool_mem, tex_mem, slots));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ensure_sources_preserves_unrealizable_ver_stale_and_skips_unloaded_not_uploaded() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};

        let mut t = Title::new(Recording::default(), std::sync::Arc::new(PoolTable::default()));
        let slots = [0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();

        // 1. Un-realizable `mir=ver_stale` slot must NOT be wiped into `mir=none`.
        // Use a placed texture at unmapped non-zero address `0x1000` (`__PAGEZERO`) so `bake`
        // classifies it as a texture (`textures == 1`), `make_for_heap_read` cannot realize it
        // (`texture_at == None`), and the stale mirror guard must keep `"mir=ver_stale"`.
        let mut stale_res = [0u32; 14];
        (stale_res[0], stale_res[4], stale_res[6], stale_res[7], stale_res[8], stale_res[9], stale_res[11]) =
            (3, 16, 16, 1 | (1 << 16), 28, 1, 1);
        let unmapped_addr = 0x1000u64;
        let mut stale_srv = [0u32; 16];
        (stale_srv[0], stale_srv[1], stale_srv[5], stale_srv[10], stale_srv[11]) =
            (28, 4, 1, unmapped_addr as u32, (unmapped_addr >> 32) as u32);
        let stale_idx = 1usize;
        let stale_handle = start + stale_idx as u64 * 32;
        let stale_key = crate::native::textures::placed_key(unmapped_addr, &stale_res);
        t.host.register_texture(stale_key, &Rc::new(71));
        crate::descriptor::record(stale_handle, View::Placed(false, stale_res, stale_srv));
        assert!(t.host.mirror(stale_handle).is_ok_and(|done| done));
        // Release the host texture while keeping the slot mirrored to the old version -> `mir=ver_stale`
        // with `texture_at(stale_key) == None` and unmapped backing memory so re-realize fails.
        t.host.release_resource(stale_key);
        assert!(t.host.texture_at(stale_key).is_none());
        assert_eq!(t.host.entry_mirror_status(&heap, stale_idx, Some(stale_key)).1, "mir=ver_stale");

        for mode in [FastMode::On, FastMode::Off] {
            let res = t.ensure_sources_with_fast(&heap, &[stale_idx], "ver_stale", 1, Work::Draws, None, mode);
            assert_eq!(res.textures, 1);
            assert_eq!(res.null, 1);
            assert_eq!(res.made, 0);
            assert_eq!(
                t.host.entry_mirror_status(&heap, stale_idx, Some(stale_key)).1,
                "mir=ver_stale",
                "un-realizable mir=ver_stale must not be wiped to mir=none (mode={mode:?})"
            );
        }

        // 2. `not_uploaded` must skip owners already in `self.unloaded`, while keeping
        //    `EnsureFastSlot::Texture` uncached until `sync_apply` uploads it.
        let un_idx = 2usize;
        let un_handle = start + un_idx as u64 * 32;
        let tex_mem = vec![0x33u8; 4096];
        let tex_un =
            crate::resource::test_texture_at(tex_mem.as_ptr() as u64, (32, 32), 1, 28, Swizzle::LINEAR.0, 0);
        let un_key = tex_un as usize;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 32,
            height: 32,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        t.texture_created(
            un_key,
            crate::native::textures::TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 32,
                height: 32,
                depth_or_layers: 1,
                flags: 0,
                memory: tex_mem.as_ptr(),
                size: tex_mem.len(),
                layout,
            },
        );
        assert!(t.realize(un_key));
        assert!(t.unloaded.contains(&un_key), "freshly realized texture starts in unloaded");
        crate::descriptor::record(un_handle, View::Shader(un_key, None));
        assert!(t.host.mirror(un_handle).is_ok_and(|done| done));

        for mode in [FastMode::On, FastMode::Off] {
            let res = t.ensure_sources_with_fast(&heap, &[un_idx], "unloaded", 1, Work::Draws, None, mode);
            assert_eq!(res.textures, 1);
            assert_eq!(res.not_uploaded, 0, "owner already in self.unloaded must not inflate not_uploaded (mode={mode:?})");
            assert!(t.unloaded.contains(&un_key));
            if mode == FastMode::On {
                assert!(
                    !matches!(t.ensure_dense[&heap.start].get(un_idx), EnsureFastSlot::Texture { .. }),
                    "unloaded texture must not be cached in EnsureFastSlot::Texture before sync_apply"
                );
            }
        }

        // Positive control: once removed from `self.unloaded` while still `uploads == 0`,
        // the first pass records `not_uploaded == 1` and re-inserts into `self.unloaded`,
        // and the immediate repeat records `not_uploaded == 0`.
        t.unloaded.remove(&un_key);
        let first = t.ensure_sources_with_fast(&heap, &[un_idx], "unloaded", 1, Work::Draws, None, FastMode::On);
        assert_eq!(first.textures, 1);
        assert_eq!(first.not_uploaded, 1);
        assert!(t.unloaded.contains(&un_key));
        let second = t.ensure_sources_with_fast(&heap, &[un_idx], "unloaded", 1, Work::Draws, None, FastMode::On);
        assert_eq!(second.textures, 1);
        assert_eq!(second.not_uploaded, 0);

        crate::descriptor::forget(stale_key);
        crate::descriptor::forget(un_key);
        drop((tex_mem, slots));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ensure_sources_classifies_routine_bindless_mirrors_vs_warnings_and_handles_concurrent_rewrite() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::Swizzle;

        // 1. Pure classification contract: only failures (`!now`) and budget/covered revivals warn.
        assert!(!should_warn_bake_miss(true, false, false));
        assert!(should_warn_bake_miss(false, false, false));
        assert!(should_warn_bake_miss(true, true, false));
        assert!(should_warn_bake_miss(true, false, true));
        assert!(should_warn_bake_miss(false, true, true));

        let mut t = Title::new(Recording::default(), Default::default());
        let memory = vec![0u32; 8192];
        let base = memory.as_ptr() as u64;
        let tex_a = crate::resource::test_texture_at(base, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let tex_b =
            crate::resource::test_texture_at(base + 2048, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let tex_c =
            crate::resource::test_texture_at(base + 4096, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let (key_a, key_b, key_c) = (tex_a as usize, tex_b as usize, tex_c as usize);
        t.host.register_texture(key_a, &Rc::new(101));
        t.host.register_texture(key_b, &Rc::new(102));
        t.host.register_texture(key_c, &Rc::new(103));

        let slots = vec![0u32; 8 * 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
        let (idx, handle) = (4usize, start + 4 * 32);

        // 2. Routine first-sight `mir=none` and slot-reuse `mir=rec_stale` across Draws/Dispatches
        //    and FastMode::On/Off must mirror cleanly with zero failure or revival warnings.
        let fail_before = [BAKE_WARN_FAIL[0].load(Relaxed), BAKE_WARN_FAIL[1].load(Relaxed)];
        let rev_before = [BAKE_WARN_REVIVAL[0].load(Relaxed), BAKE_WARN_REVIVAL[1].load(Relaxed)];

        crate::descriptor::record(handle, View::Shader(key_a, None));
        assert_eq!(t.host.entry_mirror_status(&heap, idx, Some(key_a)).1, "mir=none");
        let r1 = t.ensure_sources_with_fast(&heap, &[idx], "routine_none", 1, Work::Draws, None, FastMode::On);
        assert_eq!((r1.made, r1.still_null), (1, 0));
        assert_eq!(heap.shows_at(idx), Some(key_a));

        crate::descriptor::record(handle, View::Shader(key_b, None));
        assert_eq!(t.host.entry_mirror_status(&heap, idx, Some(key_b)).1, "mir=rec_stale");
        let r2 = t.ensure_sources_with_fast(&heap, &[idx], "routine_rec", 1, Work::Dispatches, None, FastMode::On);
        assert_eq!((r2.made, r2.still_null), (1, 0));
        assert_eq!(heap.shows_at(idx), Some(key_b));

        crate::descriptor::record(handle, View::Shader(key_c, None));
        assert_eq!(t.host.entry_mirror_status(&heap, idx, Some(key_c)).1, "mir=rec_stale");
        let r3 = t.ensure_sources_with_fast(&heap, &[idx], "routine_off", 1, Work::Draws, None, FastMode::Off);
        assert_eq!((r3.made, r3.still_null), (1, 0));
        assert_eq!(heap.shows_at(idx), Some(key_c));

        assert_eq!(
            [BAKE_WARN_FAIL[0].load(Relaxed), BAKE_WARN_FAIL[1].load(Relaxed)],
            fail_before,
            "routine mir=none / mir=rec_stale mirrors must not increment failure warning counter"
        );
        assert_eq!(
            [BAKE_WARN_REVIVAL[0].load(Relaxed), BAKE_WARN_REVIVAL[1].load(Relaxed)],
            rev_before,
            "routine mir=none / mir=rec_stale mirrors must not increment revival warning counter"
        );

        // 3. Real failure (`still_null`) increments `BAKE_WARN_FAIL`; evicted revival increments
        //    `BAKE_WARN_REVIVAL`.
        let fail_slot = 5usize;
        let words_a = crate::resource::texture_desc(tex_a).unwrap();
        let mut unmapped_srv = [0u32; 16];
        // Unmapped non-zero VA: decodes as a placed texture but cannot be realized -> `still_null == 1`.
        let unmapped_va = 0x1_0000u64;
        unmapped_srv[10] = unmapped_va as u32;
        unmapped_srv[11] = (unmapped_va >> 32) as u32;
        crate::descriptor::record(
            start + fail_slot as u64 * 32,
            View::Placed(false, words_a, unmapped_srv),
        );
        let bad = t.ensure_sources_with_fast(&heap, &[fail_slot], "fail_warn", 1, Work::Draws, None, FastMode::On);
        assert_eq!(bad.still_null, 1);
        assert_eq!(
            BAKE_WARN_FAIL[0].load(Relaxed),
            fail_before[0] + 1,
            "still_null must increment dedicated BAKE_WARN_FAIL counter"
        );

        let ev_slot = 6usize;
        let ev_handle = start + ev_slot as u64 * 32;
        let info_a = crate::resource::placed_info(base, &words_a).unwrap();
        t.host.evict_texture(key_a);
        t.pending.insert(key_a, info_a);
        crate::descriptor::record(ev_handle, View::Shader(key_a, None));
        assert!(t.host.is_evicted(key_a));
        let revived = t.ensure_sources_with_fast(&heap, &[ev_slot], "revive_warn", 1, Work::Dispatches, None, FastMode::On);
        assert_eq!((revived.made, revived.still_null), (1, 0));
        assert_eq!(heap.shows_at(ev_slot), Some(key_a));
        assert_eq!(
            BAKE_WARN_REVIVAL[1].load(Relaxed),
            rev_before[1] + 1,
            "evicted revival must increment dedicated BAKE_WARN_REVIVAL counter"
        );

        // 4. Concurrent title rewrite between initial decode and `entry_mirror_status`:
        //    both FastMode::On and FastMode::Off must realize/mirror the newly-written live
        //    texture without emitting a spurious `still_null`.
        let scratch = [0u32; 8];
        crate::descriptor::record(scratch.as_ptr() as u64, View::Shader(key_b, None));
        let rec_b = crate::native::host::record_at(scratch.as_ptr() as u64);
        crate::descriptor::record(scratch.as_ptr() as u64, View::Constant(base + 0x200, 256));
        let rec_cbv = crate::native::host::record_at(scratch.as_ptr() as u64);

        for mode in [FastMode::On, FastMode::Off] {
            let race_idx = 7usize;
            let race_handle = start + race_idx as u64 * 32;
            heap.mirrored.borrow_mut().remove(&race_idx);
            heap.images.borrow_mut().of.remove(&race_idx);
            crate::descriptor::record(race_handle, View::Shader(key_c, None));
            AFTER_MISS_DECODE.with(|f| {
                *f.borrow_mut() = Some(Box::new(move || {
                    // SAFETY: `race_handle` is a live 32-byte slot of `slots`.
                    unsafe { (race_handle as *mut [u8; 12]).write_volatile(rec_b) };
                }));
            });
            let raced = t.ensure_sources_with_fast(&heap, &[race_idx], "race_tex", 1, Work::Draws, None, mode);
            AFTER_MISS_DECODE.with(|f| *f.borrow_mut() = None);
            assert_eq!(raced.still_null, 0, "concurrent rewrite to live texture must not emit still_null (mode={mode:?})");
            assert_eq!(raced.made, 1, "concurrent rewrite must mirror the new live texture (mode={mode:?})");
            assert_eq!(heap.shows_at(race_idx), Some(key_b), "slot must show newly written key_b (mode={mode:?})");

            // Concurrent rewrite from texture to non-texture CBV must bail cleanly without still_null.
            heap.mirrored.borrow_mut().remove(&race_idx);
            heap.images.borrow_mut().of.remove(&race_idx);
            crate::descriptor::record(race_handle, View::Shader(key_c, None));
            AFTER_MISS_DECODE.with(|f| {
                *f.borrow_mut() = Some(Box::new(move || {
                    // SAFETY: `race_handle` is a live 32-byte slot of `slots`.
                    unsafe { (race_handle as *mut [u8; 12]).write_volatile(rec_cbv) };
                }));
            });
            let raced_cbv = t.ensure_sources_with_fast(&heap, &[race_idx], "race_cbv", 1, Work::Draws, None, mode);
            AFTER_MISS_DECODE.with(|f| *f.borrow_mut() = None);
            assert_eq!((raced_cbv.textures, raced_cbv.still_null), (0, 0), "concurrent rewrite to non-texture must skip cleanly (mode={mode:?})");
        }

        crate::descriptor::forget(key_a);
        crate::descriptor::forget(key_b);
        crate::descriptor::forget(key_c);
        drop((memory, slots, scratch));
    }

    /// A placed texture a submission's bake ensure pinned must not be given up under that
    /// submission's `keep_to_budget`, even when over budget and no heap entry shows it.
    #[test]
    fn placed_texture_submission_pin_is_not_evicted_under_budget() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use std::sync::Arc;

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let mem_pin = vec![0u8; layout.size as usize];
        let mem_idle = vec![0u8; layout.size as usize];
        let info = |mem: &[u8]| crate::native::textures::TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: 0,
            layout: layout.clone(),
            memory: mem.as_ptr(),
            size: mem.len(),
        };
        t.texture_created(1, info(&mem_pin));
        t.texture_created(2, info(&mem_idle));
        assert!(t.realize(1) && t.realize(2));
        // Idle already uploaded: only the pin (not `unloaded`) protects key 1.
        t.textures.get_mut(&2).unwrap().uploads = 1;
        t.unloaded.remove(&2);
        t.unloaded.remove(&1);
        t.textures.get_mut(&1).unwrap().uploads = 1;
        t.pin_submission_texture(1);
        t.set_texture_budget(1);
        t.budget.next_check = 0;
        t.budget.frame_names.in_flight = false;
        t.keep_to_budget();
        assert!(
            t.host.knows(1) && t.textures.contains_key(&1),
            "submission-pinned placed texture must survive keep_to_budget"
        );
        assert!(
            !t.textures.contains_key(&2),
            "unpinned idle texture is given up under budget"
        );
        let _ = (mem_pin, mem_idle);
    }

    /// An evicted texture a heap-indexed draw names is remade and shown before the draw;
    /// `keep_to_budget` under that pin must not give it up again.
    #[test]
    fn placed_evicted_texture_is_remade_before_draw_and_not_re_evicted() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use std::sync::Arc;

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let memory = vec![0x5au8; 4096];
        let tex = crate::resource::test_texture_at(memory.as_ptr() as u64, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let key = tex as usize;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 16,
            height: 16,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        t.texture_created(
            key,
            crate::native::textures::TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                flags: 0,
                layout: layout.clone(),
                memory: memory.as_ptr(),
                size: memory.len().min(layout.size as usize),
            },
        );
        assert!(t.realize(key));
        t.textures.get_mut(&key).unwrap().uploads = 1;
        t.unloaded.remove(&key);
        let slots = [0u32; 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
        crate::descriptor::record(start, View::Shader(key, None));
        assert!(t.host.mirror(start).unwrap());
        assert_eq!(heap.shows_at(0), Some(key));

        t.host.evict_texture(key);
        assert!(t.host.is_evicted(key));
        assert_eq!(heap.shows_at(0), None);

        t.clear_submission_pins();
        let got = t.ensure_sources_with_fast(&heap, &[0], "revive_place", 1, Work::Draws, None, FastMode::Off);
        assert_eq!(
            (got.still_null, got.made, got.textures),
            (0, 1, 1),
            "evicted texture must be remade and shown before the draw"
        );
        assert_eq!(heap.shows_at(0), Some(key));
        assert!(t.is_named(key), "remade texture is pinned for the submission");

        let idle_mem = vec![0u8; 4096];
        let idle_tex =
            crate::resource::test_texture_at(idle_mem.as_ptr() as u64, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let idle = idle_tex as usize;
        t.texture_created(
            idle,
            crate::native::textures::TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: idle_mem.as_ptr(),
                size: idle_mem.len().min(t.textures[&key].info.size),
            },
        );
        assert!(t.realize(idle));
        t.textures.get_mut(&idle).unwrap().uploads = 1;
        t.unloaded.remove(&idle);
        t.unloaded.remove(&key);
        t.set_texture_budget(1);
        t.budget.next_check = 0;
        t.budget.frame_names.in_flight = false;
        t.keep_to_budget();
        assert!(
            t.host.knows(key) && heap.shows_at(0) == Some(key),
            "remade texture must not be re-evicted under the draw that needs it"
        );
        crate::descriptor::forget(key);
        crate::descriptor::forget(idle);
        let _ = (memory, slots, idle_mem);
    }

    /// A heap-indexed draw must not sample a texture whose first upload has not finished:
    /// ensure hides the slot (`BAKE_UNBAKED_HIDDEN` / `still_null`) while `unloaded` waits for
    /// sync; after uploads and `remirror_shown` the slot is shown again.
    #[cfg(target_os = "macos")]
    #[test]
    fn heap_indexed_draw_never_samples_unbaked_texture() {
        use crate::native::host::mirror_tests::Recording;
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use std::sync::Arc;

        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                force_hide_unbaked(false);
            }
        }
        force_hide_unbaked(true);
        let _reset = Reset;

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let memory = vec![0x5au8; 4096];
        let tex = crate::resource::test_texture_at(memory.as_ptr() as u64, (16, 16), 1, 28, Swizzle::LINEAR.0, 0);
        let key = tex as usize;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 16,
            height: 16,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        t.texture_created(
            key,
            crate::native::textures::TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                flags: 0,
                layout,
                memory: memory.as_ptr(),
                size: memory.len().min(4096),
            },
        );
        assert!(t.realize(key));
        assert_eq!(t.textures[&key].uploads, 0);
        assert!(t.unloaded.contains(&key), "realize queues first upload (frame waits via unloaded)");

        let slots = [0u32; 8];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
        crate::descriptor::record(start, View::Shader(key, None));
        // Pre-mirror while unbaked: the hole flicker2's `!unloaded.contains` gate left open.
        assert!(t.host.mirror(start).unwrap());
        assert_eq!(heap.shows_at(0), Some(key));

        let before = BAKE_UNBAKED_HIDDEN[0].load(Relaxed);
        for mode in [FastMode::Off, FastMode::On] {
            let got = t.ensure_sources_with_fast(&heap, &[0], "unbaked", 1, Work::Draws, None, mode);
            assert_eq!(got.textures, 1, "mode={mode:?}");
            assert!(
                got.still_null >= 1,
                "unbaked texture must stay hidden for the draw (mode={mode:?})"
            );
            assert_eq!(
                heap.shows_at(0),
                None,
                "draw must not sample unbaked texels (mode={mode:?})"
            );
            assert!(t.unloaded.contains(&key), "still queued for upload (mode={mode:?})");
        }
        assert!(
            BAKE_UNBAKED_HIDDEN[0].load(Relaxed) > before,
            "BAKE_UNBAKED_HIDDEN counts the bake-race hide"
        );

        // After first upload, remirror restores the slot for sampling.
        t.textures.get_mut(&key).unwrap().uploads = 1;
        t.unloaded.remove(&key);
        assert!(t.host.remirror_shown(key) >= 1);
        assert_eq!(heap.shows_at(0), Some(key));
        let ready = t.ensure_sources_with_fast(&heap, &[0], "baked", 1, Work::Draws, None, FastMode::Off);
        assert_eq!((ready.still_null, ready.made, heap.shows_at(0)), (0, 0, Some(key)));

        crate::descriptor::forget(key);
        let _ = (memory, slots);
    }

    /// Producer RT → consumer placed SRV at the same memory: a realized title-memory copy must be
    /// re-aliased onto the GPU-written RT before the consumer samples (zeros → black preview).
    /// SHARE stays off: heap-read RTT aliasing is fail-closed without the global switch.
    #[cfg(target_os = "macos")]
    #[test]
    fn make_for_heap_read_rtt_aliasing_reattaches_placed_copy_onto_gpu_written() {
        use crate::native::host::mirror_tests::Recording;
        use crate::native::textures::placed_key;
        use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use std::sync::Arc;

        const RT: u32 = 1; // RENDER_TARGET
        let memory = vec![0u8; 64 * 64 * 4];
        let ptr = memory.as_ptr();
        let address = ptr as u64;
        let make = |flags: u32| {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: 64,
                height: 64,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .unwrap();
            super::super::TextureInfo {
                dimension: Dimension::Tex2d,
                format: 28,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                flags,
                size: layout.size as usize,
                layout,
                memory: ptr,
            }
        };

        let mut t = Title::new(Recording::default(), Arc::new(PoolTable::default()));
        let placed = placed_key(address, &[0; 14]);
        let obj = 0x2000_4050usize;
        assert!(placed >> 63 != 0, "placed_key sets the top bit");

        t.placed.insert(address, (placed, 0));
        t.texture_created(placed, make(0));
        assert!(t.realize(placed), "placed SRV gets a title-memory copy first");
        let zeros = t.host.texture_at(placed).expect("zeros copy");

        t.texture_created(obj, make(RT));
        assert!(t.realize(obj));
        t.gpu_written(obj);
        assert!(
            t.sharing_object(placed).is_none(),
            "fixture: SHARE off leaves placed on its own copy until heap-read reattach"
        );

        let words = crate::resource::texture_desc(
            crate::resource::test_texture_at(address, (64, 64), 1, 28, Swizzle::LINEAR.0, 0),
        )
        .unwrap();
        t.make_for_heap_read(placed, Some((address, words)));
        assert_eq!(
            t.sharing_object(placed),
            Some(obj),
            "heap-read must alias the placed consumer onto the GPU-written RTT producer"
        );
        let shown = t.host.texture_at(placed).expect("consumer still shown");
        let producer = t.texture_of(obj).expect("producer RT");
        assert!(
            std::rc::Rc::ptr_eq(&shown, &producer),
            "consumer samples the producer's writes, not title-memory zeros"
        );
        assert!(!std::rc::Rc::ptr_eq(&zeros, &shown));
        let _ = memory;
    }

    /// Producer→consumer RTT aliasing fence contract: consumer encode is illegal until the
    /// producer's after-write fence sequence is published (fail closed when never fenced).
    #[test]
    fn rtt_aliasing_consumer_encode_requires_producer_write_fence() {
        assert!(
            !super::rtt_aliasing_consumer_sees_producer_fence(None, 1),
            "unfenced producer: fail closed"
        );
        assert!(
            !super::rtt_aliasing_consumer_sees_producer_fence(Some(5), 5),
            "same seq: consumer not after producer fence"
        );
        assert!(
            !super::rtt_aliasing_consumer_sees_producer_fence(Some(5), 4),
            "consumer encoded before producer fence"
        );
        assert!(
            super::rtt_aliasing_consumer_sees_producer_fence(Some(5), 6),
            "producer write fenced then consumer may encode/sample"
        );
    }
}

/// Producer→consumer RTT: consumer encode/sample is legal only after the producer's after-write
/// fence sequence (`producer_fence_seq < consumer_encode_seq`). None = never fenced → refuse.
#[inline]
pub(crate) fn rtt_aliasing_consumer_sees_producer_fence(
    producer_fence_seq: Option<u64>,
    consumer_encode_seq: u64,
) -> bool {
    producer_fence_seq.is_some_and(|p| p < consumer_encode_seq)
}
