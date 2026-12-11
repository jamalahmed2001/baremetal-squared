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
use crate::native::memory::PoolTable;
use crate::native::title::Title;
use baremetal_backend::resources::{GraphicsBackend, HeapKind, PresentBackend};
use baremetal_core::fast_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use baremetal_metal::frame_time::{self as ft, Metric};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
    fn read(switch: &baremetal_core::switches::Switch) -> Self {
        match switch.var().as_deref() {
            Ok("1") => Self::On,
            Ok("verify") => Self::Verify,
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
    Texture { record: [u8; 12], key: usize, version: u64, rv_epoch: u64, serial: u64 },
    /// Immutable non-texture record (`Constant`, `Unordered`, non-texture `Placed`, `Sampler`).
    NonTextureRecord { record: [u8; 12] },
    /// Live `View::Shader(r, _)` that is a registered non-texture buffer resource at `object_epoch`.
    NonTextureObj { record: [u8; 12], object_epoch: u64 },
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
fn held_once() -> Option<bool> {
    static ONCE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| match baremetal_core::switches::BAKE_HELD_ONCE.value().as_str() {
        "1" => Some(false),
        "verify" => Some(true),
        _ => None,
    })
}

/// `BAREMETAL_BAKE_ONCE_A_FRAME`: 0 off; 1 held once/frame; ≥2 full bake once/frame (or on give-ups).
pub(crate) fn bake_once_a_frame() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::BAKE_ONCE_A_FRAME.value().as_str() {
        "1" => 1,
        "2" | "frame" => 2,
        "3" | "4" => 4,
        _ => 0,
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

/// Submissions a held segment's cached scan is trusted for with `BAREMETAL_BAKE_HELD_ONCE`.
const HELD_ONCE_KEEP: u64 = 64;
/// Submissions an entry's memo is trusted for: well inside [`super::HEAP_READ_KEEP`], which the
/// full pass's stamp lasts for, so the entry's texture is not given up meanwhile.
const MEMO_KEEP: u64 = 16;

/// What the last full pass over one heap entry left, for `BAREMETAL_ENSURE_MEMO`: the title's
/// record, the texture it showed with the version it was mirrored at (`None`: it names no
/// texture), and the submission.
pub(crate) struct EnsureMemo {
    record: [u8; 12],
    shown: Option<(usize, u64)>,
    serial: u64,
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
            indices.sort_unstable();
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
            d.records.push((table.clone(), entry, entry + 1, d.hash_mode.records(std::slice::from_ref(&record))));
        }
        // Read in place (#13): `view_buffer` takes no lock of the view table.
        match crate::descriptor::view_records().get(record).ok().as_deref()? {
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
fn vvie_ticket(rec: &[u8; 12]) -> Option<u64> {
    (rec[0..4] == *b"vVIE").then(|| u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes")))
}

#[inline]
unsafe fn load_vvie_head(handle: u64) -> Option<([u8; 12], u32)> {
    // SAFETY: caller guarantees `handle..handle + 12` is a slot of a readable heap.
    let rec = unsafe { crate::native::host::record_loaded(handle) };
    if &rec[..4] != b"vVIE" {
        return None;
    }
    // SAFETY: caller guarantees `handle + 12..handle + 16` is mapped readable in the 32-byte slot.
    let check = u32::from_le(unsafe { ((handle + 12) as *const u32).read_volatile() });
    Some((rec, check))
}

#[inline]
unsafe fn decode_guest_buf(handle: u64, check: u32) -> Option<(u64, u64, bool)> {
    if check == 0 {
        return None;
    }
    // SAFETY: caller guarantees `handle + 16..handle + 32` is mapped readable in the 32-byte resource slot.
    let v = unsafe { ((handle + 16) as *const [u8; 16]).read_volatile() };
    if check != baremetal_backend::guest_descriptor::check_word(&v) {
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

/// A decoded guest V# by slot address; the check word stands in for the V# bytes, so a hit
/// skips the second 16-byte load and its checksum.
type GuestBufCache = HashMap<u64, (u32, u64, u64, bool)>;

/// [`decode_guest_buf`] through `cache`.
///
/// # Safety
/// As [`decode_guest_buf`].
#[inline]
unsafe fn decode_guest_buf_cached(cache: &mut GuestBufCache, handle: u64, check: u32) -> Option<(u64, u64, bool)> {
    if let Some(&(c, addr, size, cbv)) = cache.get(&handle)
        && c == check
    {
        return Some((addr, size, cbv));
    }
    // SAFETY: forwarded from the caller.
    let (addr, size, cbv) = unsafe { decode_guest_buf(handle, check) }?;
    cache.insert(handle, (check, addr, size, cbv));
    Some((addr, size, cbv))
}

/// Resolves the invariant base word and target raw buffer view `(table_addr, table_size)` once
/// across all `TEXTURE_INDEX_SLOTS` of `source`.
#[allow(clippy::too_many_arguments)]
fn resolve_texture_index_source<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    maps: &[crate::native::addr::Mapping],
    map_cache: &mut [(u64, u64, usize, usize, u64, u64); 4],
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, RootRef<'a, B>)> + Clone,
    mut deps: Option<&mut HeldDeps<B>>,
    mut seen_dep_records: Option<&mut HashSet<(u64, usize, usize)>>,
    seen_dep_words: Option<&mut HashSet<u64>>,
    mut raw_view_cache: Option<&mut HashMap<(u64, usize, bool), CachedRawView>>,
    mut record_buf_cache: Option<&mut HashMap<u64, CachedViewBuf>>,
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
                d.records.push((table.clone(), entry, entry + 1, cached.rec_hash));
            }
            return cached.resolved;
        }
        let record = host.entry_record(table, entry);
        let rec_hash = deps
            .as_ref()
            .map_or(HeldHash::default(), |d| d.hash_mode.records(std::slice::from_ref(&record)));
        if let Some(d) = deps.as_mut()
            && seen_dep_records
                .as_deref_mut()
                .is_none_or(|s| s.insert((table.start, entry, entry + 1)))
        {
            d.records.push((table.clone(), entry, entry + 1, rec_hash));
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
        let Ok(view) = views.get(record) else {
            if let Some(cache) = raw_view_cache.as_deref_mut() {
                cache.insert((table.start, entry, constant), CachedRawView { resolved: None, rec_hash });
            }
            return None;
        };
        let (cached_entry, resolved) = match &*view {
            View::Constant(address, size) if *address != 0 && *size != 0 => (
                CachedViewBuf::Constant(*address, *size),
                constant.then_some((*address, *size)),
            ),
            _ => {
                let resources = host.resources_borrow();
                let srv = matches!(&*view, View::Shader(..) | View::Placed(false, ..));
                match crate::native::host::NativeHost::<B>::view_buffer_with_resources(&view, &resources) {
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
            let (word, read) = if let Some((_, ptr)) = resolve_linear(memory, maps, map_cache, address, 4) {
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

/// Aligned block size for held table-record digests. Overlapping `[at, end)` binds share these
/// digests so a ~65K-entry heap is re-hashed O(blocks) once per submission, not O(records) per list.
const HELD_RECORD_BLOCK: usize = 64;

#[inline]
fn fold_held_record(mode: HeldHashMode, h: HeldHash, r: &[u8; 12]) -> HeldHash {
    match mode {
        HeldHashMode::Legacy => HeldHash::new(fold_record(h.used, r)),
        HeldHashMode::Wide => HeldHash::new(fold_record_wide(h.used, r)),
        HeldHashMode::Fast => HeldHash::new(fold_record_fast(h.used, r)),
        HeldHashMode::Verify => fold_record_verify(h, r),
    }
}

#[inline]
fn fold_held_block(mode: HeldHashMode, h: HeldHash, block: HeldHash) -> HeldHash {
    match mode {
        HeldHashMode::Verify => HeldHash {
            used: fold(h.used, block.used),
            wide_in_verify: fold(h.wide_in_verify, block.wide_in_verify),
        },
        _ => HeldHash::new(fold(h.used, block.used)),
    }
}

#[inline]
fn held_range_lead_end(at: usize, end: usize) -> usize {
    if at >= end || at % HELD_RECORD_BLOCK == 0 {
        at.min(end)
    } else {
        end.min(at - at % HELD_RECORD_BLOCK + HELD_RECORD_BLOCK)
    }
}

#[inline]
fn held_range_trail_start(lead_end: usize, end: usize) -> usize {
    let aligned = end - end % HELD_RECORD_BLOCK;
    if aligned < lead_end { lead_end } else { aligned }
}

/// Chunked hash of records `[at, end)`: edge records fold one-by-one; each complete aligned
/// `HELD_RECORD_BLOCK` folds in as `fold(acc, block_digest)`. Capture and revalidation must use
/// this same scheme so stored `deps.records` hashes compare equal for unchanged bytes.
fn hash_held_record_range_cached(
    mode: HeldHashMode,
    heap_start: u64,
    at: usize,
    end: usize,
    mut load: impl FnMut(usize) -> [u8; 12],
    blocks: &mut HashMap<(u64, usize), HeldHash>,
) -> (HeldHash, u64) {
    let mut acc = HeldHash::default();
    let mut records_read = 0u64;
    if at >= end {
        return (acc, 0);
    }
    let lead_end = held_range_lead_end(at, end);
    let trail_start = held_range_trail_start(lead_end, end);
    let mut i = at;
    while i < lead_end {
        let r = load(i);
        records_read += 1;
        acc = fold_held_record(mode, acc, &r);
        i += 1;
    }
    while i < trail_start {
        let bi = i / HELD_RECORD_BLOCK;
        let bh = match blocks.entry((heap_start, bi)) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let block_at = bi * HELD_RECORD_BLOCK;
                let mut h = HeldHash::default();
                for j in 0..HELD_RECORD_BLOCK {
                    let r = load(block_at + j);
                    h = fold_held_record(mode, h, &r);
                }
                records_read += HELD_RECORD_BLOCK as u64;
                *v.insert(h)
            }
        };
        acc = fold_held_block(mode, acc, bh);
        i += HELD_RECORD_BLOCK;
    }
    while i < end {
        let r = load(i);
        records_read += 1;
        acc = fold_held_record(mode, acc, &r);
        i += 1;
    }
    (acc, records_read)
}

/// Streaming capture hasher: push every record index in `[at, end)` in order; `finish` matches
/// [`hash_held_record_range_cached`] for the same bytes and block map.
struct ChunkedHeldHasher {
    mode: HeldHashMode,
    heap_start: u64,
    end: usize,
    i: usize,
    acc: HeldHash,
    block_acc: HeldHash,
    lead_end: usize,
    trail_start: usize,
}

impl ChunkedHeldHasher {
    fn new(mode: HeldHashMode, heap_start: u64, at: usize, end: usize) -> Self {
        let lead_end = held_range_lead_end(at, end);
        let trail_start = held_range_trail_start(lead_end, end);
        Self {
            mode,
            heap_start,
            end,
            i: at,
            acc: HeldHash::default(),
            block_acc: HeldHash::default(),
            lead_end,
            trail_start,
        }
    }

    #[inline]
    fn push(&mut self, index: usize, rec: &[u8; 12], blocks: &mut HashMap<(u64, usize), HeldHash>) {
        debug_assert_eq!(index, self.i);
        if index < self.lead_end || index >= self.trail_start {
            self.acc = fold_held_record(self.mode, self.acc, rec);
        } else {
            let pos = index % HELD_RECORD_BLOCK;
            self.block_acc = if pos == 0 {
                fold_held_record(self.mode, HeldHash::default(), rec)
            } else {
                fold_held_record(self.mode, self.block_acc, rec)
            };
            if pos == HELD_RECORD_BLOCK - 1 {
                let bi = index / HELD_RECORD_BLOCK;
                let bh = *blocks.entry((self.heap_start, bi)).or_insert(self.block_acc);
                self.acc = fold_held_block(self.mode, self.acc, bh);
            }
        }
        self.i += 1;
    }

    fn finish(self) -> HeldHash {
        debug_assert_eq!(self.i, self.end);
        self.acc
    }
}

#[inline]
fn hash_ptr_fast(ptr: *const u8, len: usize) -> HeldHash {
    let mut h0 = 0u64;
    let mut h1 = 0u64;
    let mut h2 = 0u64;
    let mut h3 = 0u64;
    let blocks = len / 32;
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
struct HeldHash {
    used: u64,
    wide_in_verify: u64,
}

/// [`Title::scan_held_in`]'s per-submission maps, kept on the title so their capacity is reused.
pub(crate) struct HeldRevalScratch<B: PresentBackend + DescriptorBackend> {
    held: Vec<Rc<NativeList<B>>>,
    hashed: HashMap<(u64, usize, bool), HeldHash>,
    records_hashed: HashMap<(u64, usize, usize), HeldHash>,
    /// `(heap.start, block_idx) →` digest of the aligned [`HELD_RECORD_BLOCK`] records.
    block_hashed: HashMap<(u64, usize), HeldHash>,
    scratch: Vec<u8>,
    readable_heaps: HashMap<u64, bool>,
    /// `(heap.start → bitset of indices)` already verified/refreshed this submission.
    refreshed_slots: HashMap<u64, Vec<u64>>,
}

impl<B: PresentBackend + DescriptorBackend> Default for HeldRevalScratch<B> {
    fn default() -> Self {
        Self {
            held: Vec::new(),
            hashed: HashMap::default(),
            records_hashed: HashMap::default(),
            block_hashed: HashMap::default(),
            scratch: Vec::with_capacity(CBV_BYTES),
            readable_heaps: HashMap::default(),
            refreshed_slots: HashMap::default(),
        }
    }
}

/// Mark `(heap_start, index)` as refreshed this submission. Returns `true` if it was already marked.
#[inline(always)]
fn held_slot_seen(slots: &mut HashMap<u64, Vec<u64>>, heap_start: u64, index: usize) -> bool {
    let bits = slots.entry(heap_start).or_default();
    let word = index >> 6;
    let mask = 1u64 << (index & 63);
    if word >= bits.len() {
        bits.resize(word + 1, 0);
    }
    let seen = (bits[word] & mask) != 0;
    bits[word] |= mask;
    seen
}

/// Zero every bitset in place so capacity (map buckets + `Vec<u64>` words) is kept across submissions.
#[inline]
fn clear_refreshed_slots(slots: &mut HashMap<u64, Vec<u64>>) {
    for bits in slots.values_mut() {
        bits.fill(0);
    }
}

impl HeldHash {
    fn new(used: u64) -> Self {
        Self { used, wide_in_verify: 0 }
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
    fn from_switch() -> Self {
        static MODE: std::sync::OnceLock<HeldHashMode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match baremetal_core::switches::BAKE_HELD_WIDE_HASH.var().as_deref() {
            Ok("1") => Self::Wide,
            Ok("verify") => Self::Verify,
            _ if scan_fast_mode() == FastMode::On => Self::Fast,
            _ => Self::Legacy,
        })
    }

    fn bytes(self, bytes: &[u8]) -> HeldHash {
        let legacy = || fold(fold_words(0, bytes), bytes.len() as u64);
        match self {
            Self::Legacy => HeldHash::new(legacy()),
            Self::Wide => HeldHash::new(hash_bytes_wide(bytes)),
            Self::Fast => hash_ptr_fast(bytes.as_ptr(), bytes.len()),
            Self::Verify => HeldHash { used: legacy(), wide_in_verify: hash_bytes_wide(bytes) },
        }
    }

    fn records(self, records: &[[u8; 12]]) -> HeldHash {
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

/// `fold_record` matches collecting `[u8; 12]` into a `Vec` then `hash_records`, and a submission's
/// `records_hashed` map keeps one hash per `(heap, at, end)` so shared table ranges are not re-read.
#[cfg(test)]
#[test]
fn held_reval_folds_records_without_a_vec_and_hashes_each_range_once() {
    let records = [[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0], [4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0]];
    let via_fold = records.iter().fold(0, fold_record);
    let via_vec: Vec<[u8; 12]> = records.to_vec();
    assert_eq!(via_fold, HeldHashMode::Legacy.records(&via_vec).used);

    let mut records_hashed: baremetal_core::fast_hash::HashMap<(u64, usize, usize), HeldHash> =
        Default::default();
    let key = (0x1000u64, 0usize, 2usize);
    let first = *records_hashed.entry(key).or_insert_with(|| HeldHashMode::Legacy.records(&records));
    let second = *records_hashed.entry(key).or_insert_with(|| HeldHash::new(0xdead));
    assert_eq!(first, second);
    assert_eq!(records_hashed.len(), 1);
}

#[cfg(test)]
fn test_held_records(n: usize) -> Vec<[u8; 12]> {
    (0..n)
        .map(|i| {
            let mut r = [0u8; 12];
            r[..8].copy_from_slice(&(i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
            r[8..].copy_from_slice(&(i as u32).wrapping_mul(0x85eb_ca87).to_le_bytes());
            r
        })
        .collect()
}

#[cfg(test)]
fn capture_held_range_hash(mode: HeldHashMode, heap: u64, at: usize, end: usize, records: &[[u8; 12]], blocks: &mut HashMap<(u64, usize), HeldHash>) -> HeldHash {
    let mut hasher = ChunkedHeldHasher::new(mode, heap, at, end);
    for i in at..end {
        hasher.push(i, &records[i], blocks);
    }
    hasher.finish()
}

/// Overlapping ranges reuse aligned block digests; streaming capture matches cached revalidation.
#[cfg(test)]
#[test]
fn held_chunked_hash_matches_across_overlapping_ranges_and_modes() {
    let records = test_held_records(256);
    let heap = 0xABCDu64;
    let ranges = [(0usize, 200usize), (16, 200), (64, 192), (4, 1024.min(256)), (0, 64), (32, 96)];
    for mode in [HeldHashMode::Legacy, HeldHashMode::Wide, HeldHashMode::Fast, HeldHashMode::Verify] {
        let mut capture_blocks = HashMap::default();
        let mut reval_blocks = HashMap::default();
        for &(at, end) in &ranges {
            let end = end.min(records.len());
            let captured = capture_held_range_hash(mode, heap, at, end, &records, &mut capture_blocks);
            let (revalidated, _) = hash_held_record_range_cached(mode, heap, at, end, |i| records[i], &mut reval_blocks);
            assert!(mode.matches(captured, revalidated, Metric::HeldHashRecordDisagreements), "mode={mode:?} {at}..{end}");
            let (again, read) = hash_held_record_range_cached(mode, heap, at, end, |i| records[i], &mut reval_blocks);
            // Full blocks are cached; only leading/trailing edge records are re-read.
            let lead = held_range_lead_end(at, end);
            let trail = held_range_trail_start(lead, end);
            let edge = (lead - at) + (end - trail);
            assert_eq!(read, edge as u64, "mode={mode:?} {at}..{end}");
            assert!(mode.matches(captured, again, Metric::HeldHashRecordDisagreements));
        }
    }
}

/// A single-byte edit anywhere in a covered block or edge flips the range digest.
#[cfg(test)]
#[test]
fn held_chunked_hash_detects_single_byte_mutation() {
    let base = test_held_records(200);
    let heap = 0x1000u64;
    let ranges = [(0usize, 200usize), (16, 200), (64, 192), (0, 50), (100, 150)];
    let positions = [0usize, 15, 63, 64, 65, 127, 128, 191, 199];
    for mode in [HeldHashMode::Legacy, HeldHashMode::Fast, HeldHashMode::Verify] {
        for &(at, end) in &ranges {
            let mut blocks = HashMap::default();
            let before = capture_held_range_hash(mode, heap, at, end, &base, &mut blocks);
            for &pos in &positions {
                if pos < at || pos >= end {
                    continue;
                }
                let mut edited = base.clone();
                edited[pos][pos % 12] ^= 0x5a;
                let mut blocks2 = HashMap::default();
                let after = capture_held_range_hash(mode, heap, at, end, &edited, &mut blocks2);
                assert!(!mode.matches(before, after, Metric::HeldHashRecordDisagreements), "mode={mode:?} range={at}..{end} pos={pos}");
                let (reval, _) = hash_held_record_range_cached(mode, heap, at, end, |i| edited[i], &mut HashMap::default());
                assert!(!mode.matches(before, reval, Metric::HeldHashRecordDisagreements));
            }
        }
    }
}

/// 64 overlapping binds over one heap read each aligned block at most once per submission.
#[cfg(test)]
#[test]
fn held_chunked_blocks_read_at_most_once_across_64_overlapping_ranges() {
    let records = test_held_records(1024);
    let heap = 0xBEEFu64;
    let mode = HeldHashMode::Fast;
    let mut blocks = HashMap::default();
    let mut loads = vec![0u32; records.len()];
    let mut total_read = 0u64;
    // 64 overlapping windows across the same 0..1024 span (prison-cell shaped).
    for i in 0..64usize {
        let at = (i * 4).min(512);
        let end = 1024usize;
        let (h, read) = hash_held_record_range_cached(mode, heap, at, end, |idx| {
            loads[idx] += 1;
            records[idx]
        }, &mut blocks);
        total_read += read;
        let captured = capture_held_range_hash(mode, heap, at, end, &records, &mut HashMap::default());
        assert!(mode.matches(h, captured, Metric::HeldHashRecordDisagreements), "range {at}..{end}");
    }
    // Without chunking: 64 × ~1024 ≈ 65K record reads. With chunking: one fill per block + edges.
    assert_eq!(blocks.len(), 1024 / HELD_RECORD_BLOCK);
    assert!(total_read < 8_000, "total_read={total_read}");
    assert!(total_read < 64 * 1024 / 4, "no 15× redundant whole-range hashing: total_read={total_read}");
    // Block 0 is filled once as a full block (first at=0 range); later partial leads re-read edges only.
    assert_eq!(loads[0], 1, "aligned start of block 0 should not be an edge reload");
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

/// What besides the buffers decides what a held segment's scan finds
/// (`BAREMETAL_BAKE_HELD_ONCE`): the table records it read (heap, first entry, end, hash) and the
/// texture-index words it read (address, the word, `None` if unreadable).
pub(crate) struct HeldDeps<B: PresentBackend + DescriptorBackend> {
    records: Vec<(Rc<NativeHeap<B>>, usize, usize, HeldHash)>,
    words: Vec<(u64, Option<[u8; 4]>)>,
    hash_mode: HeldHashMode,
}

/// `fp` with a scan's dependencies besides its buffers folded in (`BAREMETAL_BAKE_RESCAN_AGE`).
fn deps_fp<B: PresentBackend + DescriptorBackend>(fp: u64, deps: &HeldDeps<B>) -> u64 {
    let fp = deps.records.iter().fold(fp, |h, (heap, at, end, hash)| {
        fold(fold(fold(fold(h, heap.start), *at as u64), *end as u64), hash.used)
    });
    deps.words.iter().fold(fp, |h, &(addr, word)| fold(fold(h, addr), word.map_or(u64::MAX, |w| u64::from(u32::from_le_bytes(w)))))
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn the_age_probe_follows_the_texture_index_words_read() {
    let fp = |word| {
        let deps = HeldDeps::<baremetal_metal::metal::Metal> { records: Vec::new(), words: vec![(0x10, word)], hash_mode: HeldHashMode::Legacy };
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

#[derive(Clone, Copy)]
struct CachedRawView {
    resolved: Option<(u64, u32)>,
    rec_hash: HeldHash,
}

/// What a scan found for each heap and kind of work: the heap, its candidate indices, the
/// pipeline name, the draws or dispatches, and which of the two.
pub(crate) type HeapFound<B> = Vec<(Rc<NativeHeap<B>>, Vec<usize>, Rc<str>, u64, Work)>;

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

#[inline]
fn resolve_linear(
    memory: &PoolTable,
    maps: &[crate::native::addr::Mapping],
    cache: &mut [(u64, u64, usize, usize, u64, u64); 4],
    addr: u64,
    len: u64,
) -> Option<(usize, *const u8)> {
    if len == 0 {
        return None;
    }
    for &(at, end, base, pool, offset, pool_len) in cache.iter() {
        if addr >= at && addr < end && len <= end - addr {
            let pool_off = offset + (addr - at);
            if pool_off.saturating_add(len) <= pool_len {
                return Some((pool, (base + pool_off as usize) as *const u8));
            }
        }
    }
    let m = if !maps.is_empty() {
        let idx = maps.partition_point(|m| m.at <= addr);
        *maps.get(idx.checked_sub(1)?)?
    } else {
        memory.mapping_at(addr)?
    };
    let rel = addr.checked_sub(m.at)?;
    if len > m.len.saturating_sub(rel) {
        return None;
    }
    let pool_off = m.offset.checked_add(rel)?;
    if pool_off.checked_add(len)? > m.pool_len {
        return None;
    }
    let entry = (m.at, m.at.saturating_add(m.len), m.base, m.pool, m.offset, m.pool_len);
    cache.copy_within(0..3, 1);
    cache[0] = entry;
    Some((m.pool, (m.base + pool_off as usize) as *const u8))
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
            for i in 0..chunks {
                let base = i * 32;
                let raw0 = ptr.add(base).cast::<[u8; 16]>().read_volatile();
                let raw1 = ptr.add(base + 16).cast::<[u8; 16]>().read_volatile();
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
                                if (seen_bits[word] & mask) == 0 {
                                    seen_bits[word] |= mask;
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
            for i in 0..blocks {
                let base = i * 32;
                let raw0 = ptr.add(base).cast::<[u8; 16]>().read_volatile();
                let raw1 = ptr.add(base + 16).cast::<[u8; 16]>().read_volatile();
                h0 = fold(h0, u64::from_le_bytes(raw0[0..8].try_into().expect("8 bytes")));
                h1 = fold(h1, u64::from_le_bytes(raw0[8..16].try_into().expect("8 bytes")));
                h2 = fold(h2, u64::from_le_bytes(raw1[0..8].try_into().expect("8 bytes")));
                h3 = fold(h3, u64::from_le_bytes(raw1[8..16].try_into().expect("8 bytes")));
                if limit != 0 {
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
                                    if (seen_bits[word] & mask) == 0 {
                                        seen_bits[word] |= mask;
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
    for c in bytes.as_chunks::<4>().0 {
        let w = u32::from_le_bytes(*c);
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

/// What one kind of heap-indexing work named in a scan: the buffers, words, tables and indices
/// seen, and the candidate indices by heap (its first entry's address).
struct ScanPart<B: PresentBackend + DescriptorBackend> {
    seen_buffers: HashSet<(u64, u64, usize)>,
    seen_texture_words: HashSet<(u64, u64)>,
    seen_tables: HashSet<(u64, u64, usize, usize, u64)>,
    /// Fast scan of a span of up to 64 entries: the sbuf offsets already scanned.
    seen_fast_tables: HashMap<(u64, u64, usize, usize), u64>,
    seen_indices: HashSet<(u64, usize)>,
    seen_bits_by_heap: HashMap<u64, Vec<u64>>,
    by_heap: HashMap<u64, (Rc<NativeHeap<B>>, Vec<usize>, Rc<str>, u64)>,
}

impl<B: PresentBackend + DescriptorBackend> Default for ScanPart<B> {
    fn default() -> Self {
        Self {
            seen_buffers: HashSet::default(),
            seen_texture_words: HashSet::default(),
            seen_tables: HashSet::default(),
            seen_fast_tables: HashMap::default(),
            seen_indices: HashSet::default(),
            seen_bits_by_heap: HashMap::default(),
            by_heap: HashMap::default(),
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> ScanPart<B> {
    fn clear_reuse(&mut self) {
        self.seen_buffers.clear();
        self.seen_texture_words.clear();
        self.seen_tables.clear();
        self.seen_fast_tables.clear();
        self.seen_indices.clear();
        for (heap_start, (_, indices, _, _)) in self.by_heap.drain() {
            if let Some(bits) = self.seen_bits_by_heap.get_mut(&heap_start) {
                if indices.len() * 4 < bits.len() {
                    for idx in indices {
                        if let Some(w) = bits.get_mut(idx >> 6) {
                            *w = 0;
                        }
                    }
                } else {
                    bits.fill(0);
                }
            }
        }
    }
}

pub(crate) struct HeapDrawScan<B: PresentBackend + DescriptorBackend> {
    memory: std::sync::Arc<PoolTable>,
    maps: Rc<[crate::native::addr::Mapping]>,
    map_cache: [(u64, u64, usize, usize, u64, u64); 4],
    buf: Vec<u8>,
    /// Scratch of a bound table's span: its records and the buffers they name.
    records: Vec<[u8; 12]>,
    vvie_records: Vec<(usize, [u8; 12])>,
    raw_view_cache: HashMap<(u64, usize, bool), CachedRawView>,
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
    fast: bool,
    /// With `BAREMETAL_BAKE_HELD_ONCE=verify`: every buffer read, for the miss details.
    bufs: Option<Vec<BufRec>>,
    /// With `bufs`: the records and words read besides.
    deps: Option<HeldDeps<B>>,
    /// Per-submission aligned record-block digests shared by held capture and revalidation.
    held_block_hashed: HashMap<(u64, usize), HeldHash>,
    since: Option<std::time::Instant>,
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

impl<B: PresentBackend + DescriptorBackend> HeapDrawScan<B> {
    pub(crate) fn new(memory: std::sync::Arc<PoolTable>) -> Self {
        Self::new_fast_with_maps(memory, false, Rc::from([]))
    }

    pub(crate) fn new_fast(memory: std::sync::Arc<PoolTable>, fast: bool) -> Self {
        Self::new_fast_with_maps(memory, fast, Rc::from([]))
    }

    pub(crate) fn new_fast_with_maps(
        memory: std::sync::Arc<PoolTable>,
        fast: bool,
        maps: Rc<[crate::native::addr::Mapping]>,
    ) -> Self {
        Self {
            memory,
            maps,
            map_cache: [(0, 0, 0, 0, 0, 0); 4],
            buf: Vec::new(),
            records: Vec::new(),
            vvie_records: Vec::new(),
            raw_view_cache: HashMap::default(),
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
            bufs: None,
            deps: None,
            held_block_hashed: HashMap::default(),
            since: None,
        }
    }

    pub(crate) fn clear_reuse(&mut self, memory: std::sync::Arc<PoolTable>, fast: bool) {
        self.clear_reuse_with_maps(memory, fast, Rc::from([]));
    }

    pub(crate) fn clear_reuse_with_maps(
        &mut self,
        memory: std::sync::Arc<PoolTable>,
        fast: bool,
        maps: Rc<[crate::native::addr::Mapping]>,
    ) {
        self.memory = memory;
        self.maps = maps;
        self.map_cache = [(0, 0, 0, 0, 0, 0); 4];
        self.buf.clear();
        self.records.clear();
        self.vvie_records.clear();
        self.raw_view_cache.clear();
        let epoch = crate::resource::object_epoch();
        if self.record_buf_cache_epoch != epoch || self.record_buf_cache.len() > 32_768 {
            self.record_buf_cache.clear();
            self.record_buf_cache_epoch = epoch;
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
        self.bufs = None;
        self.deps = None;
        // Block digests are submission-scoped; `scan_held_in` swaps/clears them explicitly.
        self.since = None;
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
            title.host.begin_mirror_scope();
        }
        let Self {
            memory,
            maps,
            map_cache,
            buf,
            records,
            vvie_records,
            raw_view_cache,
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
            bufs,
            deps,
            held_block_hashed,
            ..
        } = self;
        let ScanPart {
            seen_buffers,
            seen_texture_words,
            seen_tables,
            seen_fast_tables,
            seen_indices,
            seen_bits_by_heap,
            by_heap,
        } =
            if work == Work::Draws { draws } else { dispatches };
        let probe_only = *probe_only;
        let fast = *fast;
        let entry = by_heap
            .entry(heap.start)
            .or_insert_with(|| (heap.clone(), Vec::new(), b.name.clone(), 0));
        entry.3 += 1;
        let count = heap.count;
        let heap_start = heap.start;
        let seen_bits = if fast {
            let bits = seen_bits_by_heap.entry(heap_start).or_default();
            let need = count.div_ceil(64);
            if bits.len() < need {
                bits.resize(need, 0);
            }
            bits
        } else {
            seen_bits_by_heap.entry(heap_start).or_default()
        };
        let trace = heap_draw_trace_spec().is_some_and(|(hashes, _)| {
            hashes.iter().any(|h| b.name.contains(h)) && crate::frame::current().is_multiple_of(17)
        });
        let prepare = super::switch::on(super::switch::TABLE_TEXTURE_INDICES);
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
                        maps,
                        map_cache,
                        s,
                        roots.clone(),
                        deps.as_mut(),
                        seen_rec_arg,
                        seen_word_arg,
                        raw_cache_arg,
                        Some(&mut *record_buf_cache),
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
                                push_bit_index(index, &mut entry.1, seen_bits, count);
                            }
                        };
                        if let Some((_, ptr)) = resolve_linear(memory, maps, map_cache, first_addr, u64::from(span_len)) {
                            read_span(ptr);
                            true
                        } else {
                            memory
                                .with_linear_mapping(first_addr, u64::from(span_len), |_, ptr, _| read_span(ptr))
                                .is_some()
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
                            push_bit_index(index, &mut entry.1, seen_bits, count);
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
                                    push_bit_index(index, &mut entry.1, seen_bits, count);
                                } else if seen_indices.insert((heap_start, index)) {
                                    entry.1.push(index);
                                }
                            }
                        }
                    }
                }
            }
        }
        let hash_mode = deps.as_ref().map_or(HeldHashMode::Legacy, |d| d.hash_mode);
        let has_bufs = bufs.is_some();
        let mut scan_bytes = |indices: &mut Vec<usize>,
                              seen_indices: &mut HashSet<(u64, usize)>,
                              seen_bits: &mut Vec<u64>,
                              addr: u64,
                              max_len: usize,
                              fallback_256: bool,
                              src: &'static str| {
            if addr == 0 || max_len == 0 || !seen_buffers.insert((heap_start, addr, max_len)) {
                return;
            }
            if fast && !probe_only {
                *fast_bufs += 1;
                if bufs.is_none() {
                    if let Some((_, ptr)) = resolve_linear(memory, maps, map_cache, addr, max_len as u64) {
                        scan_ptr_words(ptr, max_len, count, indices, seen_bits);
                        return;
                    }
                    let done = memory
                        .with_linear_mapping(addr, max_len as u64, |_, ptr, _| {
                            scan_ptr_words(ptr, max_len, count, indices, seen_bits);
                        })
                        .is_some();
                    if done {
                        return;
                    }
                    let n = read_buffer(memory, buf, addr, max_len, fallback_256);
                    scan_slice_words(&buf[..n], count, indices, seen_bits);
                    return;
                }
                if hash_mode == HeldHashMode::Legacy || hash_mode == HeldHashMode::Fast {
                    let rec = if let Some((pool, ptr)) = resolve_linear(memory, maps, map_cache, addr, max_len as u64) {
                        let hash = if hash_mode == HeldHashMode::Fast {
                            scan_ptr_words_and_fast_hash(ptr, max_len, count, indices, seen_bits)
                        } else {
                            scan_ptr_words_and_legacy_hash(ptr, max_len, count, indices, seen_bits)
                        };
                        Some(BufRec { addr, len: max_len, fallback: fallback_256, hash, src, pool: Some(pool) })
                    } else {
                        memory
                            .with_linear_mapping(addr, max_len as u64, |pool, ptr, _| {
                                let hash = if hash_mode == HeldHashMode::Fast {
                                    scan_ptr_words_and_fast_hash(ptr, max_len, count, indices, seen_bits)
                                } else {
                                    scan_ptr_words_and_legacy_hash(ptr, max_len, count, indices, seen_bits)
                                };
                                BufRec { addr, len: max_len, fallback: fallback_256, hash, src, pool: Some(pool.id) }
                            })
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
                                push_bit_index(idx, &mut entry.1, seen_bits, count);
                            } else if seen_indices.insert((heap_start, idx)) {
                                entry.1.push(idx);
                            }
                        }
                    }
                }
                RootRef::View(a) if a != 0 && is_root_cbv(b, slot) => {
                    let _buf_timer = deps.is_none().then(|| ft::Timer::new(Metric::SyncNamedScanBufs));
                    scan_bytes(&mut entry.1, seen_indices, seen_bits, a, CBV_BYTES, true, "root_cbv");
                }
                RootRef::Table(th, at) if th.kind == HeapKind::Resource => {
                    let end = table_span_end(b, slot, at, th);
                    let span_len = end.saturating_sub(at);
                    let sbuf_mask = ps_sbuf_mask_for_slot(b, slot, span_len);
                    // Only the sbuf offsets not yet scanned; constants were pushed the first time
                    // and `seen_buffers` drops repeats.
                    let mut only = None;
                    if deps.is_none() && fast && !probe_only && span_len <= 64 {
                        match seen_fast_tables.entry((heap_start, th.start, at, end)) {
                            std::collections::hash_map::Entry::Occupied(mut o) => {
                                let new = sbuf_mask & !*o.get();
                                if new == 0 {
                                    continue;
                                }
                                *o.get_mut() |= new;
                                only = Some(new);
                            }
                            std::collections::hash_map::Entry::Vacant(v) => {
                                v.insert(sbuf_mask);
                            }
                        }
                    } else if !seen_tables.insert((heap_start, th.start, at, end, sbuf_mask)) {
                        continue;
                    }
                    let skip = |e: usize| only.is_some_and(|m: u64| m >> (e - at) & 1 == 0);
                    {
                        let _table_timer = deps.is_none().then(|| ft::Timer::new(Metric::SyncNamedScanTables));
                        records.clear();
                        vvie_records.clear();
                        found.clear();
                        if fast && !probe_only {
                            let readable = host.records_readable_heap(th);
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
                                let mut hasher = ChunkedHeldHasher::new(d.hash_mode, th.start, at, end);
                                if readable {
                                    for e in at..end {
                                        let handle = th.start + e as u64 * step;
                                        // SAFETY: `readable` came from `records_readable` over the whole heap.
                                        let head = unsafe { (handle as *const [u8; 16]).read_volatile() };
                                        let rec: [u8; 12] = head[..12].try_into().expect("12 bytes");
                                        if fold_fp {
                                            fp_val = fold_record(fp_val, &rec);
                                        }
                                        hasher.push(e, &rec, held_block_hashed);
                                        if &rec[..4] != b"vVIE" {
                                            continue;
                                        }
                                        if guest_on {
                                            let check = u32::from_le_bytes(head[12..16].try_into().expect("4 bytes"));
                                            if check != 0
                                                && let Some((addr, size, is_cbv)) =
                                                    // SAFETY: `readable` covers the whole 32-byte slot.
                                                    unsafe { decode_guest_buf_cached(guest_buf_cache, handle, check) }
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
                                        let ticket = u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes"));
                                        if let Some(&cached) = record_buf_cache.get(&ticket) {
                                            cached_push(e - at, cached);
                                        } else {
                                            vvie_records.push((e - at, rec));
                                        }
                                    }
                                } else {
                                    for e in at..end {
                                        let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                        if fold_fp {
                                            fp_val = fold_record(fp_val, &rec);
                                        }
                                        hasher.push(e, &rec, held_block_hashed);
                                        if let Some(ticket) = vvie_ticket(&rec) {
                                            if let Some(&cached) = record_buf_cache.get(&ticket) {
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
                                let rec_hash = hasher.finish();
                                if seen_dep_records.insert((th.start, at, end)) {
                                    d.records.push((th.clone(), at, end, rec_hash));
                                }
                            } else if readable {
                                for e in at..end {
                                    if skip(e) {
                                        continue;
                                    }
                                    let handle = th.start + e as u64 * step;
                                    // SAFETY: `readable` came from `records_readable` over the whole heap.
                                    let Some((rec, check)) = (unsafe { load_vvie_head(handle) }) else {
                                        continue;
                                    };
                                    if guest_on && check != 0
                                        && let Some((addr, size, is_cbv)) =
                                            // SAFETY: `readable` covers the whole 32-byte slot.
                                            unsafe { decode_guest_buf_cached(guest_buf_cache, handle, check) }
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
                                    let ticket = u64::from_ne_bytes(rec[4..12].try_into().expect("8 bytes"));
                                    if let Some(&cached) = record_buf_cache.get(&ticket) {
                                        cached_push(e - at, cached);
                                    } else {
                                        vvie_records.push((e - at, rec));
                                    }
                                }
                            } else {
                                for e in at..end {
                                    if skip(e) {
                                        continue;
                                    }
                                    let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                    if let Some(ticket) = vvie_ticket(&rec) {
                                        if let Some(&cached) = record_buf_cache.get(&ticket) {
                                            cached_push(e - at, cached);
                                        } else {
                                            vvie_records.push((e - at, rec));
                                        }
                                    }
                                }
                            }
                            if !vvie_records.is_empty() {
                                let views = crate::descriptor::view_records();
                                let resources = host.resources_borrow();
                                for &(k, rec) in vvie_records.iter() {
                                    let Some(ticket) = vvie_ticket(&rec) else { continue };
                                    let Ok(view) = views.get(rec) else { continue };
                                    match &*view {
                                        View::Constant(cb_addr, cb_size) if *cb_addr != 0 && *cb_size != 0 => {
                                            record_buf_cache.insert(ticket, CachedViewBuf::Constant(*cb_addr, *cb_size));
                                            found.push(TableSource::Constant(*cb_addr, (*cb_size as usize).min(CBV_BYTES)));
                                        }
                                        _ => {
                                            let srv = matches!(&*view, View::Shader(..) | View::Placed(false, ..));
                                            let cached = match crate::native::host::NativeHost::<B>::view_buffer_with_resources(&view, &resources) {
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
                                            record_buf_cache.insert(ticket, cached);
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut any_vvie = !fast;
                            if fast {
                                let readable = host.records_readable_heap(th);
                                let step = crate::native::host::NativeHost::<B>::step_bytes(th.kind);
                                if readable {
                                    for e in at..end {
                                        // SAFETY: `readable` came from `records_readable` over the whole heap.
                                        let rec = unsafe { crate::native::host::record_loaded(th.start + e as u64 * step) };
                                        any_vvie |= crate::descriptor::is_view_record(rec);
                                        records.push(rec);
                                    }
                                } else {
                                    for e in at..end {
                                        let rec = crate::native::host::record_at(th.start + e as u64 * step);
                                        any_vvie |= crate::descriptor::is_view_record(rec);
                                        records.push(rec);
                                    }
                                }
                            } else {
                                records.extend((at..end).map(|e| host.entry_record(th, e)));
                            }
                            // Held-once uses the dependencies below. The age probe uses this fingerprint.
                            if hash_mode == HeldHashMode::Legacy && (probe_only || has_bufs || !fast) {
                                fp.set(records.iter().fold(fp.get(), fold_record));
                            }
                            if let Some(d) = deps.as_mut()
                                && seen_dep_records.insert((th.start, at, end))
                            {
                                let (rec_hash, _) = hash_held_record_range_cached(
                                    d.hash_mode,
                                    th.start,
                                    at,
                                    end,
                                    |i| records[i - at],
                                    held_block_hashed,
                                );
                                d.records.push((th.clone(), at, end, rec_hash));
                            }
                            if any_vvie {
                                let views = crate::descriptor::view_records();
                                for (k, rec) in records.iter().enumerate() {
                                    if fast && !crate::descriptor::is_view_record(*rec) {
                                        continue;
                                    }
                                    let Ok(view) = views.get(*rec) else { continue };
                                    match &*view {
                                        View::Constant(cb_addr, cb_size) if *cb_addr != 0 && *cb_size != 0 => {
                                            found.push(TableSource::Constant(*cb_addr, (*cb_size as usize).min(CBV_BYTES)));
                                        }
                                        _ if is_sbuf_offset(b, slot, k, sbuf_mask) => {
                                            found.push(TableSource::Parameters(view.into_owned()));
                                        }
                                        _ => {}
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
                                    scan_bytes(&mut entry.1, seen_indices, seen_bits, cb_addr, len, false, "table_cbv");
                                }
                                TableSource::ParametersBuf(sb_addr, sb_size) => {
                                    scan_bytes(&mut entry.1, seen_indices, seen_bits, sb_addr, sb_size as usize, false, "table_params");
                                }
                                TableSource::Parameters(view) => {
                                    if let Some((sb_addr, sb_size)) = host.view_buffer(&view)
                                        && (sb_size as usize) <= SBUF_BYTES
                                    {
                                        scan_bytes(&mut entry.1, seen_indices, seen_bits, sb_addr, sb_size as usize, false, "table_params");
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

    /// Sorted `(heap_start, sorted_indices)` per `Work` (`[Draws, Dispatches]`), for `=verify`.
    pub(crate) fn found_sorted_by_work(&self) -> [Vec<(u64, Vec<usize>)>; 2] {
        let collect = |part: &ScanPart<B>| {
            let mut out: Vec<(u64, Vec<usize>)> = part
                .by_heap
                .iter()
                .map(|(&h, (_, ix, _, _))| {
                    let mut v = ix.clone();
                    v.sort_unstable();
                    v.dedup();
                    (h, v)
                })
                .filter(|(_, v)| !v.is_empty())
                .collect();
            out.sort_unstable_by_key(|(h, _)| *h);
            out
        };
        [collect(&self.draws), collect(&self.dispatches)]
    }

    /// The candidate indices found so far, sorted, and the buffers read for them (address and
    /// bytes asked for), sorted.
    #[cfg(test)]
    pub(crate) fn found(&self) -> (Vec<usize>, Vec<(u64, usize)>) {
        let parts = [&self.draws, &self.dispatches];
        let mut indices: Vec<usize> =
            parts.iter().flat_map(|p| p.by_heap.values()).flat_map(|e| e.1.iter().copied()).collect();
        indices.sort_unstable();
        indices.dedup();
        let mut buffers: Vec<(u64, usize)> =
            parts.iter().flat_map(|p| &p.seen_buffers).map(|&(_, a, n)| (a, n)).collect();
        buffers.sort_unstable();
        buffers.dedup();
        (indices, buffers)
    }

    /// Whether the scan has candidate `index` of the heap starting at `heap` from either work.
    fn has_index(&self, heap: u64, index: usize) -> bool {
        [&self.draws, &self.dispatches].iter().any(|p| {
            p.seen_indices.contains(&(heap, index))
                || p.seen_bits_by_heap
                    .get(&heap)
                    .is_some_and(|b| b.get(index >> 6).is_some_and(|w| (w >> (index & 63)) & 1 != 0))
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
            let entry = part
                .by_heap
                .entry(heap.start)
                .or_insert_with(|| (heap.clone(), Vec::new(), name.clone(), 0));
            entry.3 += draws;
            if fast {
                let bits = part.seen_bits_by_heap.entry(heap.start).or_default();
                let need = heap.count.div_ceil(64);
                if bits.len() < need {
                    bits.resize(need, 0);
                }
                for &i in indices {
                    if i < heap.count {
                        let w = &mut bits[i >> 6];
                        let m = 1u64 << (i & 63);
                        if (*w & m) == 0 {
                            *w |= m;
                            entry.1.push(i);
                        }
                    }
                }
            } else {
                for &i in indices {
                    if part.seen_indices.insert((heap.start, i)) {
                        entry.1.push(i);
                    }
                }
            }
        }
    }

    /// The scan's result, both kinds of work, to cache and [`Self::absorb`] later.
    fn take_found(&mut self) -> HeapFound<B> {
        let mut out = Vec::new();
        for (part, work) in [(&mut self.draws, Work::Draws), (&mut self.dispatches, Work::Dispatches)] {
            for (heap_start, (heap, indices, name, n)) in part.by_heap.drain() {
                if let Some(bits) = part.seen_bits_by_heap.get_mut(&heap_start) {
                    if indices.len() * 4 < bits.len() {
                        for &idx in &indices {
                            if let Some(w) = bits.get_mut(idx >> 6) {
                                *w = 0;
                            }
                        }
                    } else {
                        bits.fill(0);
                    }
                }
                out.push((heap, indices, name, n, work));
            }
        }
        out
    }

    pub(crate) fn visit_native_list(&mut self, title: &Title<B>, list: &NativeList<B>) {
        for cmd in &list.cmds {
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
                    let Some(b) = &pso.binding else { continue };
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
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(crate) fn take_bake_scan_scratch(&mut self, fast: bool) -> HeapDrawScan<B> {
        let memory = self.host.memory();
        // Look up pool mappings on demand via `memory.mapping_at()` + 4-way MRU cache instead of
        // snapshotting the entire 16-GB `BTreeMap` via `mapping_list()` every streaming frame (~2.4 ms/f).
        let maps = Rc::from([]);
        match self.bake_scan_scratch.take() {
            Some(mut s) => {
                s.clear_reuse_with_maps(memory, fast, maps);
                s
            }
            None => HeapDrawScan::new_fast_with_maps(memory, fast, maps),
        }
    }

    pub(crate) fn restore_bake_scan_scratch(&mut self, scan: HeapDrawScan<B>) {
        // Cleared on the next `take_bake_scan_scratch` — avoid clearing large seen_* maps twice.
        self.bake_scan_scratch = Some(scan);
    }

    pub(crate) fn finish_heap_draw_scan(&mut self, mut scan: HeapDrawScan<B>) {
        let Some(since) = scan.since else {
            self.restore_bake_scan_scratch(scan);
            return;
        };
        #[cfg(target_os = "macos")]
        let _ensure = baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::SyncNamedEnsure);
        // Draws first: an entry a draw named too is shown by the time the dispatches' turn comes.
        for (part, work) in [(std::mem::take(&mut scan.draws.by_heap), Work::Draws), (std::mem::take(&mut scan.dispatches.by_heap), Work::Dispatches)] {
            for (heap_start, (heap, mut indices, pipeline, draws)) in part {
                // Zero bits for drained indices before restoring scratch.
                let bits_map = if work == Work::Draws {
                    &mut scan.draws.seen_bits_by_heap
                } else {
                    &mut scan.dispatches.seen_bits_by_heap
                };
                if let Some(bits) = bits_map.get_mut(&heap_start) {
                    if indices.len() * 4 < bits.len() {
                        for &idx in &indices {
                            if let Some(w) = bits.get_mut(idx >> 6) {
                                *w = 0;
                            }
                        }
                    } else {
                        bits.fill(0);
                    }
                }
                indices.sort_unstable();
                self.ensure_heap_draw_sources(&heap, &indices, &pipeline, draws, work);
            }
        }
        self.restore_bake_scan_scratch(scan);
        BAKE_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Submission-sync pass (`BAREMETAL_BAKE_SOURCES`, on unless `0`): scans `lists` and any
    /// already-held segments for heap-reading draws, deduplicating constant/parameter buffer reads
    /// and candidate heap indices across the submission so every referenced bindless texture is
    /// resident, mirrored and queued for upload before `probe_jobs` / `sync_dirty` runs (#230).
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
        let mut scan = self.take_bake_scan_scratch(fast_mode == FastMode::On);
        {
            let _list_scan = ft::Timer::new(Metric::SyncNamedListScan);
            if fast_mode == FastMode::Verify {
                let collected: Vec<&NativeList<B>> = lists.collect();
                let mut fast_scan = HeapDrawScan::new_fast_with_maps(
                    self.host.memory(),
                    true,
                    Rc::from([]),
                );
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
            } else {
                for list in lists {
                    scan.visit_native_list(self, list);
                }
            }
        }
        self.scan_held(&mut scan);
        self.finish_heap_draw_scan(scan);
    }

    /// Scans held segments into `scan`. `BAKE_RESCAN_AGE` / `BAKE_HELD_ONCE` cache hits; `=verify` counts misses.
    /// `BAKE_ONCE_A_FRAME≥2`: visit directly (held segments are new each frame; the once-cache never hits).
    pub(crate) fn scan_held(&mut self, scan: &mut HeapDrawScan<B>) {
        if self.held.is_empty() {
            return;
        }
        if bake_once_a_frame() >= 2 {
            self.scan_held_in(scan, None, None, HeldHashMode::Legacy);
            return;
        }
        self.scan_held_in(scan, held_once(), rescan_age(), HeldHashMode::from_switch());
    }

    /// [`Self::scan_held`] in the given modes. `once=None, age=None` visits directly (no cache / hash).
    pub(crate) fn scan_held_in(&mut self, scan: &mut HeapDrawScan<B>, once: Option<bool>, age: Option<(u64, bool)>, hash_mode: HeldHashMode) {
        #[cfg(target_os = "macos")]
        let _t = ft::Timer::new(Metric::SyncNamedScanHeld);
        let mut rs = std::mem::take(&mut self.held_reval_scratch);
        rs.held.clear();
        rs.held.extend(self.held.segments().cloned());
        let probe = once.is_none();
        let hash_mode = if probe { HeldHashMode::Legacy } else { hash_mode };
        let Some((age, verify)) = once.map(|verify| (HELD_ONCE_KEEP - 1, verify)).or(age) else {
            let mut scanned = 0u64;
            for list in &rs.held {
                if !list.has_heap_work() {
                    continue;
                }
                scanned += 1;
                scan.visit_native_list(self, list);
            }
            rs.held.clear();
            self.held_reval_scratch = rs;
            #[cfg(target_os = "macos")]
            {
                ft::count(Metric::BakeHeldScanned, scanned);
                ft::count(Metric::BakeHeldSkipped, 0);
            }
            return;
        };
        let serial = self.sync_serial;
        let mut cache = std::mem::take(&mut self.held_scanned);
        // Buffers, exact record ranges, and aligned 64-record blocks are hashed once per
        // submission; overlapping binds reuse block digests instead of re-reading each record.
        let HeldRevalScratch {
            held,
            hashed,
            records_hashed,
            block_hashed,
            scratch,
            readable_heaps,
            refreshed_slots,
        } = &mut rs;
        hashed.clear();
        records_hashed.clear();
        block_hashed.clear();
        readable_heaps.clear();
        clear_refreshed_slots(refreshed_slots);
        let (mut revalidated, mut changed) = (0u64, 0u64);
        cache.retain(|_, (w, ..)| w.strong_count() > 0);
        let mut missed_segs = 0u64;
        let (mut scanned, mut skipped, mut missed) = (0u64, 0u64, 0u64);
        let (mut races, mut twice_segs, mut twice_missed) = (0u64, 0u64, 0u64);
        let mut sub = self
            .held_scan_scratch
            .take()
            .unwrap_or_else(|| HeapDrawScan::new_fast(self.host.memory(), false));
        let sub_fast = scan_fast_mode() == FastMode::On;
        let sub_maps: Rc<[crate::native::addr::Mapping]> = Rc::from([]);
        std::mem::swap(&mut scan.record_buf_cache, &mut sub.record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache_epoch, &mut sub.record_buf_cache_epoch);
        sub.clear_reuse_with_maps(self.host.memory(), sub_fast, sub_maps.clone());
        // Capture (`fresh_found`) and revalidation share one block-digest map for the submission.
        std::mem::swap(block_hashed, &mut sub.held_block_hashed);
        let mut reval_map_cache = [(0u64, 0u64, 0usize, 0usize, 0u64, 0u64); 4];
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
            // Kept only while its table records and buffer bytes still hash as they did.
            let hit = match cache.get(&key).filter(|e| e.6.hash_mode == hash_mode && serial.saturating_sub(e.1) <= age) {
                Some(e) if !probe => {
                    if self.held_unchanged(
                        &e.4,
                        &e.6,
                        hashed,
                        records_hashed,
                        &mut sub.held_block_hashed,
                        scratch,
                        sub_fast,
                        &sub_maps,
                        &mut reval_map_cache,
                        readable_heaps,
                    ) {
                        revalidated += 1;
                        Some(&e.2)
                    } else {
                        changed += 1;
                        None
                    }
                }
                Some(e) => (self.probe_fp(list) == e.3).then_some(&e.2),
                None => None,
            };
            if let Some(found) = hit {
                skipped += 1;
                // Buffer/table fingerprints can stay equal while bindless heap slots go
                // mir=none/pending/rec_stale (title byte-copies, deferred mirror, covered clear).
                // Remirror those slots before absorb so ensure does not count null_sources and the
                // dispatch/draw samples a live view.
                self.refresh_held_found_mirrors(found, refreshed_slots);
                scan.absorb(self, found);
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
            scanned += 1;
            let (found, fp, bufs, deps) =
                self.fresh_found(&mut sub, list, hash_mode);
            scan.absorb(self, &found);
            cache.insert(key, (Rc::downgrade(list), serial, found, fp, bufs, 0, deps));
        }
        std::mem::swap(block_hashed, &mut sub.held_block_hashed);
        std::mem::swap(&mut scan.record_buf_cache, &mut sub.record_buf_cache);
        std::mem::swap(&mut scan.record_buf_cache_epoch, &mut sub.record_buf_cache_epoch);
        sub.clear_reuse(self.host.memory(), false);
        sub.held_block_hashed.clear();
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
    }

    /// Remirrors cached held indices whose heap slots are no longer `mir=ok`.
    /// `refreshed` dedupes `(heap.start, index)` once per submission across overlapping held lists.
    fn refresh_held_found_mirrors(&mut self, found: &HeapFound<B>, refreshed: &mut HashMap<u64, Vec<u64>>) {
        for (heap, indices, ..) in found {
            // Hoist mirrored + resource_versions for the common mir=ok path; drop only to remirror.
            let mut need = Vec::new();
            {
                let mirrored = heap.mirrored.borrow();
                let versions = self.host.resource_versions_borrow();
                for &index in indices {
                    if held_slot_seen(refreshed, heap.start, index) {
                        continue;
                    }
                    let Some((key, placed)) = self.host.entry_texture(heap, index) else {
                        continue;
                    };
                    let shown = heap.shows_at(index) == Some(key)
                        && self.host.texture_at(key).is_some()
                        && self.host.is_entry_mir_ok_from(&mirrored, &versions, heap, index, key);
                    if shown {
                        continue;
                    }
                    need.push((index, key, placed));
                }
            }
            for (index, key, placed) in need {
                self.make_for_heap_read(key, placed);
                let _ = self.host.mirror_index(heap, index);
                self.ensure_memo.remove(&(heap.start, index));
                if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    dense[index] = EnsureFastSlot::Empty;
                }
            }
        }
    }

    /// What one segment's draws and dispatches name, scanned on its own using `sub` scratch.
    fn fresh_found(
        &self,
        sub: &mut HeapDrawScan<B>,
        list: &NativeList<B>,
        hash_mode: HeldHashMode,
    ) -> (HeapFound<B>, u64, Vec<BufRec>, HeldDeps<B>) {
        // Reuse buf/deps capacity across held-segment rescans (clear_reuse drops them to None).
        let mut bufs = sub.bufs.take().unwrap_or_default();
        bufs.clear();
        let mut deps = sub.deps.take().unwrap_or_else(|| HeldDeps {
            records: Vec::new(),
            words: Vec::new(),
            hash_mode,
        });
        deps.records.clear();
        deps.words.clear();
        deps.hash_mode = hash_mode;
        sub.clear_reuse_keep_caches();
        sub.bufs = Some(bufs);
        sub.deps = Some(deps);
        // The caller's scan opens the mirror scope when it absorbs this.
        sub.since = Some(std::time::Instant::now());
        sub.visit_native_list(self, list);
        let deps = sub.deps.take().expect("set above");
        let fp = deps_fp(sub.fp.get(), &deps);
        let bufs = sub.bufs.take().unwrap_or_default();
        (sub.take_found(), fp, bufs, deps)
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
        block_hashed: &mut HashMap<(u64, usize), HeldHash>,
        scratch: &mut Vec<u8>,
        sub_fast: bool,
        sub_maps: &[crate::native::addr::Mapping],
        map_cache: &mut [(u64, u64, usize, usize, u64, u64); 4],
        readable_heaps: &mut HashMap<u64, bool>,
    ) -> bool {
        let memory = self.host.memory();
        let mode = deps.hash_mode;
        {
            let _t = ft::Timer::new(Metric::HeldRevalRecords);
            for (heap, at, end, hash) in &deps.records {
                let now = *records_hashed.entry((heap.start, *at, *end)).or_insert_with(|| {
                    let readable = sub_fast
                        && *end <= heap.count
                        && *readable_heaps
                            .entry(heap.start)
                            .or_insert_with(|| self.host.records_readable_heap(heap));
                    let (now, read) = if readable {
                        let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
                        hash_held_record_range_cached(mode, heap.start, *at, *end, |index| {
                            // SAFETY: `readable_heaps` confirmed `0..heap.count` and `*end <= heap.count`.
                            unsafe { crate::native::host::record_loaded(heap.start + index as u64 * step) }
                        }, block_hashed)
                    } else {
                        hash_held_record_range_cached(mode, heap.start, *at, *end, |index| {
                            self.host.entry_record(heap, index)
                        }, block_hashed)
                    };
                    ft::count(Metric::HeldRevalRecordCount, read);
                    now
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
                    && let Some((_, ptr)) = resolve_linear(&memory, sub_maps, map_cache, addr, 4)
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
                        && let Some((_, ptr)) = resolve_linear(&memory, sub_maps, map_cache, b.addr, b.len as u64)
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
        sub.deps = Some(HeldDeps { records: Vec::new(), words: Vec::new(), hash_mode: HeldHashMode::Legacy });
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
        self.ensure_sources_with_fast(heap, indices, pipeline, draws, work, ensure_memo_mode(), ensure_fast_mode())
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
        let verify_fast = fast == FastMode::Verify;
        let mut fast_skips: HashMap<usize, ([u8; 12], Option<(usize, u64)>)> = Default::default();
        let object_epoch = crate::resource::object_epoch();
        if verify_fast {
            let readable = self.host.records_readable_heap(heap);
            let step = crate::native::host::NativeHost::<B>::step_bytes(heap.kind);
            let sync_serial = self.sync_serial;
            let rv_epoch_now = self.host.resources_epoch();
            let dense = self.ensure_dense.entry(heap.start).or_default();
            if dense.len() != heap.count {
                dense.clear();
                dense.resize(heap.count, EnsureFastSlot::Empty);
            }
            let images = heap.images.borrow();
            let mirrored = heap.mirrored.borrow();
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
                match dense[index] {
                    EnsureFastSlot::NonTextureRecord { record: r } if crate::native::host::same_record(&r, &record) => {
                        neg_hits += 1;
                        fast_skips.insert(index, (record, None));
                    }
                    EnsureFastSlot::NonTextureObj { record: r, object_epoch: ep } if crate::native::host::same_record(&r, &record) && ep == object_epoch => {
                        neg_hits += 1;
                        fast_skips.insert(index, (record, None));
                    }
                    EnsureFastSlot::Texture { record: r, key, version, rv_epoch, serial }
                        if crate::native::host::same_record(&r, &record)
                            && sync_serial.saturating_sub(serial) < MEMO_KEEP
                            && images.of.get(&index) == Some(&key)
                            && (rv_epoch == rv_epoch_now || resource_versions.get(&key).copied().unwrap_or(0) == version)
                            && mirrored.get(&index).is_some_and(|st| st.carries(&record, key, version)) =>
                    {
                        tex_hits += 1;
                        fast_skips.insert(index, (record, Some((key, version))));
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
        let mut misses = Vec::new();
        let mut miss_records = Vec::new();
        for &index in indices {
            let record = self.host.entry_record(heap, index);
            // The full pass below ends with the texture shown and nothing queued, and stamps it
            // heap-read: while the stamp is [`MEMO_KEEP`] old and nothing it read changed, a
            // repeat of the pass changes nothing.
            let mut memoed = false;
            if memo.is_some() {
                memoed = self.ensure_memo.get(&(heap.start, index)).is_some_and(|m| {
                    m.record == record
                        && self.sync_serial.saturating_sub(m.serial) < MEMO_KEEP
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
        // forgets a view, and the title does not rewrite these slots meanwhile.
        let shown = crate::native::host::NativeHost::<B>::records_shown(&miss_records);
        for ((index, memoed), shown) in misses.into_iter().zip(shown) {
            // No "no texture" memo: that answer also depends on the object behind the record, which
            // can turn into a texture with the record unchanged.
            let Some((key, placed)) = shown.and_then(crate::native::host::NativeHost::<B>::shown_texture) else {
                if verify_fast {
                    let rec = self.host.entry_record(heap, index);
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
                        _ if crate::descriptor::view_record(rec).is_some() => EnsureFastSlot::NonTextureRecord { record: rec },
                        _ => EnsureFastSlot::Empty,
                    };
                    if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                        dense[index] = slot;
                    }
                }
                memo_missed += u64::from(memoed);
                if memo.is_some() {
                    self.ensure_memo.remove(&(heap.start, index));
                }
                continue;
            };
            found.textures += 1;
            let (record, mir) = self.host.entry_mirror_status(heap, index, Some(key));
            if verify_fast
                && let Some((p1_rec, None)) = fast_skips.get(&index)
                && crate::native::host::same_record(p1_rec, &record)
                && crate::resource::object_epoch() == object_epoch
            {
                ft::count(Metric::EnsureFastMismatch, 1);
                tracing::warn!(index, key, "BAREMETAL_ENSURE_FAST=verify: cached non-texture became texture");
            }
            let mut would_change = false;
            let shown = heap.shows_at(index) == Some(key)
                && self.host.texture_at(key).is_some()
                && mir == "mir=ok";
            if !shown {
                would_change = true;
                found.null += 1;
                let covered = self.host.is_covered(key);
                let evicted = self.host.is_evicted(key);
                self.make_for_heap_read(key, placed);
                let now = self.host.mirror_index(heap, index) && heap.shows_at(index) == Some(key);
                found.made += usize::from(now);
                found.still_null += usize::from(!now);
                let n = bake[2].fetch_add(1, Relaxed);
                if work == Work::Dispatches && (n < 64 || n.is_power_of_two()) {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = now,
                        null_sources = n + 1,
                        "a heap-indexed dispatch names a texture its entry did not show: made again before the dispatch"
                    );
                } else if n < 64 || n.is_power_of_two() {
                    tracing::warn!(
                        pipeline,
                        index,
                        key = format!("{key:#x}"),
                        placed = placed.is_some(),
                        covered,
                        evicted,
                        mir,
                        shown_now = now,
                        null_sources = n + 1,
                        "a heap-indexed draw names a texture its entry did not show: made again before the draw"
                    );
                }
            }
            let owner = self.owner_of(key);
            let owner = self.sharing_object(owner).unwrap_or(owner);
            let stamp = self.sync_serial.saturating_add(1);
            self.heap_read.insert(owner, stamp);
            self.heap_read.insert(key, stamp);
            let serial = self.budget.serial.saturating_add(1);
            let mut queue_upload = false;
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
                let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                if t.uploads == 0 && !t.info.render_target() && !t.gpu_written && !is_depth {
                    queue_upload = true;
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
            if queue_upload {
                would_change = true;
                self.unloaded.insert(owner);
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
                    && heap.shows_at(index) == Some(key)
                    && self.host.texture_at(key).is_some()
                    && self.host.mirror_carries(heap, index, &record, key, version);
                if memo.is_some() {
                    if stored {
                        let serial = self.sync_serial;
                        self.ensure_memo.insert((heap.start, index), EnsureMemo { record, shown: Some((key, version)), serial });
                    } else {
                        self.ensure_memo.remove(&(heap.start, index));
                    }
                }
                if verify_fast && let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    dense[index] = if stored {
                        EnsureFastSlot::Texture { record, key, version, rv_epoch: self.host.resources_epoch(), serial: self.sync_serial }
                    } else {
                        EnsureFastSlot::Empty
                    };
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
        let sync_serial = self.sync_serial;
        let mut slow = std::mem::take(&mut self.ensure_slow_scratch);
        slow.clear();
        let mut refresh: Vec<(usize, [u8; 12], usize)> = Vec::new();

        {
            let dense = self.ensure_dense.entry(heap.start).or_default();
            if dense.len() != heap.count {
                dense.clear();
                dense.resize(heap.count, EnsureFastSlot::Empty);
            }
            let images = heap.images.borrow();
            let mirrored = heap.mirrored.borrow();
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
                        if !matches!(dense[index], EnsureFastSlot::Empty) {
                            dense[index] = EnsureFastSlot::Empty;
                        }
                        continue;
                    };
                    (rec, chk)
                } else {
                    let r = crate::native::host::record_at(handle);
                    if &r[..4] != b"vVIE" {
                        non_vvie += 1;
                        if !matches!(dense[index], EnsureFastSlot::Empty) {
                            dense[index] = EnsureFastSlot::Empty;
                        }
                        continue;
                    }
                    (r, 0)
                };
                match &mut dense[index] {
                    EnsureFastSlot::NonTextureRecord { record: r } if crate::native::host::same_record(r, &record) => {
                        neg_hits += 1;
                    }
                    EnsureFastSlot::NonTextureObj { record: r, object_epoch: ep }
                        if crate::native::host::same_record(r, &record) && *ep == object_epoch =>
                    {
                        neg_hits += 1;
                    }
                    EnsureFastSlot::Texture { record: r, key, version, rv_epoch, serial }
                        if crate::native::host::same_record(r, &record)
                            && images.of.get(&index) == Some(key)
                            && (*rv_epoch == rv_epoch_now
                                || resource_versions.get(key).copied().unwrap_or(0) == *version)
                            && mirrored.get(&index).is_some_and(|st| st.carries(&record, *key, *version)) =>
                    {
                        if *rv_epoch != rv_epoch_now {
                            *rv_epoch = rv_epoch_now;
                        }
                        if sync_serial.saturating_sub(*serial) < MEMO_KEEP {
                            found.memo_hits += 1;
                            found.textures += 1;
                        } else {
                            refresh.push((index, record, *key));
                        }
                    }
                    slot => {
                        if guest_on && check != 0 && unsafe { decode_guest_buf(handle, check) }.is_some() {
                            *slot = EnsureFastSlot::NonTextureObj { record, object_epoch };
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

        if !refresh.is_empty() {
            let mut refreshed = 0u64;
            for (index, record, key) in refresh {
                if self.host.texture_at(key).is_none() {
                    slow.push((index, record));
                    continue;
                }
                found.textures += 1;
                let owner = self.owner_of(key);
                let owner = self.sharing_object(owner).unwrap_or(owner);
                let stamp = self.sync_serial.saturating_add(1);
                self.heap_read.insert(owner, stamp);
                self.heap_read.insert(key, stamp);
                let serial = self.budget.serial.saturating_add(1);
                let mut queue_upload = false;
                if let Some(t) = self.textures.get_mut(&owner) {
                    t.used = serial;
                    let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                    if t.uploads == 0 && !t.info.render_target() && !t.gpu_written && !is_depth {
                        queue_upload = true;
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
                if queue_upload {
                    self.unloaded.insert(owner);
                }
                if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    if queue_upload {
                        dense[index] = EnsureFastSlot::Empty;
                    } else if let EnsureFastSlot::Texture { rv_epoch, serial, .. } = &mut dense[index] {
                        *rv_epoch = rv_epoch_now;
                        *serial = self.sync_serial;
                    }
                }
                refreshed += 1;
            }
            #[cfg(target_os = "macos")]
            ft::count(Metric::EnsureFastRefreshed, refreshed);
        }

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
                            let shown = match views.get(record).as_deref() {
                                Ok(View::Shader(r, _)) => Some(Err(*r)),
                                Ok(View::Placed(false, res, d)) if res[0] > 1 => {
                                    Some(Ok((u64::from(d[10]) | u64::from(d[11]) << 32, *res)))
                                }
                                _ => None,
                            };
                            (index, record, shown, views.get(record).is_ok())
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
                                    dense[index] = EnsureFastSlot::NonTextureObj { record, object_epoch };
                                }
                            } else {
                                dense[index] = EnsureFastSlot::Empty;
                            }
                        }
                        Some(Ok((address, res))) => {
                            tex_slow.push((index, record, super::placed_key(address, &res), Some((address, res))));
                        }
                        None if named => dense[index] = EnsureFastSlot::NonTextureRecord { record },
                        None => dense[index] = EnsureFastSlot::Empty,
                    }
                }
            }
            for (index, record, key, placed) in tex_slow.drain(..) {
                found.textures += 1;
                let (_, mir) = self.host.entry_mirror_status(heap, index, Some(key));
                let shown = heap.shows_at(index) == Some(key)
                    && self.host.texture_at(key).is_some()
                    && mir == "mir=ok";
                if !shown {
                    found.null += 1;
                    let covered = self.host.is_covered(key);
                    let evicted = self.host.is_evicted(key);
                    self.make_for_heap_read(key, placed);
                    let now = self.host.mirror_index(heap, index) && heap.shows_at(index) == Some(key);
                    found.made += usize::from(now);
                    found.still_null += usize::from(!now);
                    let n = bake[2].fetch_add(1, Relaxed);
                    if work == Work::Dispatches && (n < 64 || n.is_power_of_two()) {
                        tracing::warn!(
                            pipeline,
                            index,
                            key = format!("{key:#x}"),
                            placed = placed.is_some(),
                            covered,
                            evicted,
                            mir,
                            shown_now = now,
                            null_sources = n + 1,
                            "a heap-indexed dispatch names a texture its entry did not show: made again before the dispatch"
                        );
                    } else if n < 64 || n.is_power_of_two() {
                        tracing::warn!(
                            pipeline,
                            index,
                            key = format!("{key:#x}"),
                            placed = placed.is_some(),
                            covered,
                            evicted,
                            mir,
                            shown_now = now,
                            null_sources = n + 1,
                            "a heap-indexed draw names a texture its entry did not show: made again before the draw"
                        );
                    }
                }
                let owner = self.owner_of(key);
                let owner = self.sharing_object(owner).unwrap_or(owner);
                let stamp = self.sync_serial.saturating_add(1);
                self.heap_read.insert(owner, stamp);
                self.heap_read.insert(key, stamp);
                let serial = self.budget.serial.saturating_add(1);
                let mut queue_upload = false;
                if let Some(t) = self.textures.get_mut(&owner) {
                    t.used = serial;
                    let is_depth = t.info.desc().is_some_and(|d| d.format.is_depth());
                    if t.uploads == 0 && !t.info.render_target() && !t.gpu_written && !is_depth {
                        queue_upload = true;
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
                if queue_upload {
                    self.unloaded.insert(owner);
                }
                let version = self.host.resource_version(key);
                let stored = !queue_upload
                    && heap.shows_at(index) == Some(key)
                    && self.host.texture_at(key).is_some()
                    && self.host.mirror_carries(heap, index, &record, key, version);
                if let Some(dense) = self.ensure_dense.get_mut(&heap.start).filter(|d| index < d.len()) {
                    dense[index] = if stored {
                        EnsureFastSlot::Texture { record, key, version, rv_epoch: rv_epoch_now, serial: self.sync_serial }
                    } else {
                        EnsureFastSlot::Empty
                    };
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

    /// Texture `key` (a placed description at `placed`'s address, or a resource object) on the
    /// host again for a heap-indexed read: a covered copy is placed again (the title still reads
    /// it, so the placement that covered it does not cover it again), an evicted or pending one
    /// made.
    fn make_for_heap_read(&mut self, key: usize, placed: Option<(u64, [u32; 14])>) {
        if self.host.is_covered(key) {
            self.host.placed_again(key);
            self.covered_history.revived(key);
        }
        match placed {
            Some((address, res)) if !self.host.knows(key) || self.host.texture_at(key).is_none() => {
                let Some(info) = crate::resource::placed_info(address, &res) else {
                    if self.pending.contains_key(&key) {
                        self.realize(key);
                    }
                    return;
                };
                let Some((pool, _)) = self.host.memory().resolve(address, 1) else {
                    if self.pending.contains_key(&key) {
                        self.realize(key);
                    }
                    return;
                };
                // Released with its pool like any placement, unless another owns the address now
                // (then it goes as a covered copy once no heap-indexed draw names it).
                let owner = *self.placed.entry(address).or_insert((key, pool.id));
                self.placed_reach = self.placed_reach.max(info.size as u64);
                if owner.0 != key {
                    self.covered.insert(key, owner.0);
                }
                if !self.alias_placed(address, key, &info) {
                    if !self.textures.contains_key(&key) && !self.copies_of.contains_key(&key) {
                        self.texture_created(key, info);
                    }
                    self.realize(key);
                }
            }
            Some(_) => {}
            None => {
                self.realize(key);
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
        let view_mip = match crate::descriptor::view_records().get(record).as_deref() {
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
                                    // Copied out: the view table's lock ends with this statement (#13).
                                    let cbv = match crate::descriptor::view_records().get(rec).as_deref() {
                                        Ok(&View::Constant(cb_addr, cb_size)) => Some((cb_addr, cb_size)),
                                        _ => None,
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
                                        && let Some((sb_addr, sb_size)) = self.host.entry_buffer(th, e)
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
                    let mut seen_idx = HashSet::default();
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
                            } else if crate::descriptor::is_view_record(rec) {
                                match crate::descriptor::view_record(rec) {
                                    None => "stale_vvie",
                                    Some(View::Shader(0, _)) => "null_srv",
                                    Some(View::Constant(..)) => "cbv",
                                    Some(_) => "buf_or_uav",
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

    /// Overlapping held lists share `(heap, index)`: the bitset checks each slot once per submission.
    #[test]
    fn held_refreshed_slots_bitset_checks_each_heap_index_once_across_400_lists() {
        let mut slots = HashMap::default();
        let heap = 0xDEAD_BEEFu64;
        let indices = [7usize, 40, 63, 64, 200, 7, 40];
        let unique = [7usize, 40, 63, 64, 200];
        let mut checks = 0u64;
        let mut first_stale_remirrors = 0u64;
        // First visit is stale (would remirror); later lists must skip without another remirror.
        for list in 0..400 {
            for &index in &indices {
                if held_slot_seen(&mut slots, heap, index) {
                    continue;
                }
                checks += 1;
                if list == 0 && matches!(index, 40 | 200) {
                    first_stale_remirrors += 1;
                }
            }
        }
        assert_eq!(checks, unique.len() as u64);
        assert_eq!(first_stale_remirrors, 2, "stale slots remirror on first visit only");
        // Capacity is reused: clear zeros bits without dropping the Vec words.
        let before_cap = slots[&heap].capacity();
        clear_refreshed_slots(&mut slots);
        assert_eq!(slots[&heap].capacity(), before_cap);
        assert!(slots[&heap].iter().all(|&w| w == 0));
        assert!(!held_slot_seen(&mut slots, heap, 40));
        assert!(held_slot_seen(&mut slots, heap, 40));
    }

    /// A guest V# is decoded once per slot and check word; a rewritten slot is decoded again.
    #[test]
    fn a_guest_vsharp_is_cached_by_slot_and_check_word() {
        use baremetal_backend::guest_descriptor::{CONSTANT_DWORD3, checked_words};
        let slot = |lo: u32, records: u32| {
            let w = checked_words([lo, 0, records, CONSTANT_DWORD3]);
            let mut s = [0u8; 32];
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
        let first = unsafe { decode_guest_buf_cached(&mut cache, handle, check) };
        assert_eq!(first, Some((0x1000, 64, true)));
        assert_eq!(cache.len(), 1);
        // SAFETY: as above.
        assert_eq!(unsafe { decode_guest_buf_cached(&mut cache, handle, check) }, first);
        let (new, new_check) = slot(0x2000, 2);
        mem.copy_from_slice(&new);
        // SAFETY: as above.
        assert_eq!(unsafe { decode_guest_buf_cached(&mut cache, handle, new_check) }, Some((0x2000, 32, true)));
        assert_eq!(cache.len(), 1);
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
            ps_heap_access: Some(crate::native::list::StageHeapAccess { unbounded: true, unbounded_writes: false, bounded }),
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
}
