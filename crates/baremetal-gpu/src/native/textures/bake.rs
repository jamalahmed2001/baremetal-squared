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
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Maximum bytes of a constant buffer scanned for candidate indices.
const CBV_BYTES: usize = 4096;
/// Maximum bytes of a fragment-stage parameter SRV buffer (`sbuf1.1` = 68 B, `sbuf1.3` = 288 B)
/// scanned for candidate indices; skips larger geometry/instance buffers.
const SBUF_BYTES: usize = 512;

/// An Fx-style hasher for the scan's sets: their keys are small integers, and the default SipHash
/// was a large part of the scan's time (thousands of buffers and their words a frame).
#[derive(Default)]
pub(crate) struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}
type FxBuild = std::hash::BuildHasherDefault<Fx>;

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

/// What [`Title::heap_draw_sources`] found for one batch of candidate indices.
#[derive(Default, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Sources {
    pub textures: usize,
    pub null: usize,
    pub not_uploaded: usize,
    pub made: usize,
    pub still_null: usize,
}

/// Whether `b` belongs to a draw whose vertex/mesh or fragment stage indexes the resource heap
/// dynamically (`ps_heap_access.unbounded` remains populated even when `b.ps` was filtered to
/// `None` because the fragment shader has zero user-data dwords and no root views).
pub(crate) fn is_heap_draw(b: &Binding) -> bool {
    b.heap
        || b.ps.as_ref().is_some_and(|p| p.heap)
        || b.ps_heap_access.as_ref().is_some_and(|a| a.unbounded)
}

fn is_root_cbv(b: &Binding, slot: usize) -> bool {
    let Ok(s) = u8::try_from(slot) else { return false };
    b.views.iter().any(|&(vs, vk)| vs == s && vk == crate::native::list::View::Cbv)
        || b.ps.as_ref().is_some_and(|p| {
            p.views.iter().any(|&(vs, vk)| vs == s && vk == crate::native::list::View::Cbv)
        })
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
fn is_sbuf_offset(b: &Binding, slot: usize, offset: usize, mask: u64) -> bool {
    if offset < 64 { mask >> offset & 1 != 0 } else { is_ps_bounded_table_sbuf(b, slot, offset) }
}

fn ps_sbuf_mask_for_slot(b: &Binding, slot: usize, max_len: usize) -> u64 {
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

fn texture_index_address<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, &'a Root<B>)> + Clone,
) -> Option<u64> {
    if source.wide && !super::switch::on(super::switch::TABLE_TEXTURE_INDICES_FROM_VIEWS) {
        return None;
    }
    let root = |slot| roots.clone().find_map(|(i, r)| (i == usize::from(slot)).then_some(r));
    // A bound table's buffer view (a constant buffer one only when `constant`, as a stage may
    // read one as raw words): its title address and size.
    let raw_view = |slot: u8, entry: u32, constant: bool| {
        let Root::Table(table, start) = root(slot)? else { return None };
        if table.kind != HeapKind::Resource {
            return None;
        }
        let entry = start.checked_add(entry as usize)?;
        match crate::descriptor::view_record(host.entry_record(table, entry))? {
            View::Constant(address, size) if constant && address != 0 && size != 0 => Some((address, size)),
            view @ (View::Shader(..) | View::Placed(false, ..)) => host.view_buffer(&view),
            _ => None,
        }
    };
    let base = match source.base_view {
        None => {
            let Root::Constants(words) = root(source.constants)? else { return None };
            *words.get(source.dword as usize)?
        }
        // A dword of another raw view, in title memory (a character's per-figure block, #230).
        Some((slot, entry)) => {
            let (address, size) = raw_view(slot, entry, true)?;
            let at = source.dword.checked_mul(4)?;
            if at.checked_add(4)? > size {
                return None;
            }
            let mut word = [0; 4];
            if !read_title_bytes(memory, address.checked_add(u64::from(at))?, &mut word) {
                return None;
            }
            u32::from_le_bytes(word)
        }
    } & source.mask;
    let (address, size) = raw_view(source.table, source.entry, false)?;
    let offset = base.wrapping_add(source.byte_offset);
    if offset.checked_add(4)? > size {
        return None;
    }
    address.checked_add(u64::from(offset))
}

/// The title addresses of the index dwords `source` names for a draw: one, or one per material
/// slot inside the view when its offset adds a slot stride (#230).
fn texture_index_addresses<'a, B: PresentBackend + DescriptorBackend + 'a>(
    host: &crate::native::host::NativeHost<B>,
    memory: &PoolTable,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, &'a Root<B>)> + Clone,
) -> impl Iterator<Item = u64> {
    let slots = if source.stride == 0 { 1 } else { TEXTURE_INDEX_SLOTS };
    (0..slots).map_while(move |slot| {
        let byte_offset = source.byte_offset.wrapping_add(slot * source.stride);
        let source = StageTextureIndex { byte_offset, ..source };
        texture_index_address(host, memory, source, roots.clone())
    })
}

fn texture_index(word: [u8; 4]) -> usize {
    // The translated handle is (word << 5) >> 5. It discards the five high bits.
    ((u32::from_le_bytes(word) << 5) >> 5) as usize
}

fn texture_index_sources(b: &Binding) -> impl Iterator<Item = (&'static str, StageTextureIndex)> + '_ {
    let first = b.texture_indices.iter().map(|&index| ("first", index));
    let pixel = b.ps.iter().flat_map(|p| &p.texture_indices).map(|&index| ("pixel", index));
    first.chain(pixel)
}

fn table_span_end<B: GraphicsBackend>(b: &Binding, slot: usize, at: usize, th: &NativeHeap<B>) -> usize {
    let max_e = b
        .table_entries
        .iter()
        .chain(b.ps.iter().flat_map(|p| p.table_entries.iter()))
        .filter(|&&(s, _)| usize::from(s) == slot)
        .map(|&(_, n)| n)
        .max()
        .unwrap_or(16)
        .max(16);
    (at + max_e).min(th.count)
}

fn read_title_bytes(memory: &PoolTable, addr: u64, out: &mut [u8]) -> bool {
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

/// A buffer a bound table's record names for the scan: a constant buffer's address and the bytes
/// scanned, or a parameter buffer's view (decoded once the view table is unlocked).
enum TableSource {
    Constant(u64, usize),
    Parameters(View),
}

/// What one kind of heap-indexing work named in a scan: the buffers, words, tables and indices
/// seen, and the candidate indices by heap (its first entry's address).
struct ScanPart<B: PresentBackend + DescriptorBackend> {
    seen_buffers: HashSet<(u64, u64, usize), FxBuild>,
    seen_texture_words: HashSet<(u64, u64), FxBuild>,
    seen_tables: HashSet<(u64, u64, usize, usize, u64), FxBuild>,
    seen_indices: HashSet<(u64, usize), FxBuild>,
    by_heap: HashMap<u64, (Rc<NativeHeap<B>>, Vec<usize>, Rc<str>, u64), FxBuild>,
}

impl<B: PresentBackend + DescriptorBackend> Default for ScanPart<B> {
    fn default() -> Self {
        Self {
            seen_buffers: HashSet::default(),
            seen_texture_words: HashSet::default(),
            seen_tables: HashSet::default(),
            seen_indices: HashSet::default(),
            by_heap: HashMap::default(),
        }
    }
}

pub(crate) struct HeapDrawScan<B: PresentBackend + DescriptorBackend> {
    memory: std::sync::Arc<PoolTable>,
    buf: Vec<u8>,
    /// Scratch of a bound table's span: its records and the buffers they name.
    records: Vec<[u8; 12]>,
    found: Vec<TableSource>,
    draws: ScanPart<B>,
    /// Heap-indexing compute dispatches, kept apart so that the entries only they name are
    /// counted on their own ([`BAKE_DISPATCH`]); made after the draws' (`finish_heap_draw_scan`).
    dispatches: ScanPart<B>,
    since: Option<std::time::Instant>,
}

impl<B: PresentBackend + DescriptorBackend> HeapDrawScan<B> {
    pub(crate) fn new(memory: std::sync::Arc<PoolTable>) -> Self {
        Self {
            memory,
            buf: Vec::new(),
            records: Vec::new(),
            found: Vec::new(),
            draws: ScanPart::default(),
            dispatches: ScanPart::default(),
            since: None,
        }
    }

    pub(crate) fn visit_draw<'a>(
        &mut self,
        title: &Title<B>,
        b: &Binding,
        heap: &Rc<NativeHeap<B>>,
        roots: impl Iterator<Item = (usize, &'a Root<B>)> + Clone,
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
        roots: impl Iterator<Item = (usize, &'a Root<B>)> + Clone,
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
        roots: impl Iterator<Item = (usize, &'a Root<B>)> + Clone,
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
        let Self { memory, buf, records, found, draws, dispatches, .. } = self;
        let ScanPart { seen_buffers, seen_texture_words, seen_tables, seen_indices, by_heap } =
            if work == Work::Draws { draws } else { dispatches };
        let entry = by_heap
            .entry(heap.start)
            .or_insert_with(|| (heap.clone(), Vec::new(), b.name.clone(), 0));
        entry.3 += 1;
        let count = heap.count;
        let heap_start = heap.start;
        let trace = heap_draw_trace_spec().is_some_and(|(hashes, _)| {
            hashes.iter().any(|h| b.name.contains(h)) && crate::frame::current().is_multiple_of(17)
        });
        let prepare = super::switch::on(super::switch::TABLE_TEXTURE_INDICES);
        if prepare || trace {
            for source in texture_index_sources(b) {
                for address in texture_index_addresses(&title.host, memory, source.1, roots.clone()) {
                    if !seen_texture_words.insert((heap_start, address)) {
                        continue;
                    }
                    let mut word = [0; 4];
                    if read_title_bytes(memory, address, &mut word) {
                        let index = texture_index(word);
                        if trace {
                            title.trace_table_texture_index("before_sync", b, heap, source, (address, index), draw_record);
                        }
                        if prepare && index < count && seen_indices.insert((heap_start, index)) {
                            entry.1.push(index);
                        }
                    }
                }
            }
        }
        let mut scan_bytes = |indices: &mut Vec<usize>,
                              seen_indices: &mut HashSet<(u64, usize), FxBuild>,
                              addr: u64,
                              max_len: usize,
                              fallback_256: bool| {
            if addr == 0 || max_len == 0 || !seen_buffers.insert((heap_start, addr, max_len)) {
                return;
            }
            if buf.len() < max_len {
                buf.resize(max_len, 0);
            }
            let n = if read_title_bytes(memory, addr, &mut buf[..max_len]) {
                max_len
            } else if fallback_256
                && max_len > 256
                && read_title_bytes(memory, addr, &mut buf[..256])
            {
                256
            } else {
                0
            };
            for c in buf[..n].as_chunks::<4>().0 {
                let idx = u32::from_le_bytes(*c) as usize;
                // Skip zero padding words in constant/parameter buffers.
                if idx > 0 && idx < count && seen_indices.insert((heap_start, idx)) {
                    indices.push(idx);
                }
            }
        };

        let host = &title.host;
        for (slot, r) in roots {
            match r {
                Root::Constants(c) => {
                    for &w in c {
                        let idx = w as usize;
                        if idx < count && seen_indices.insert((heap_start, idx)) {
                            entry.1.push(idx);
                        }
                    }
                }
                Root::View(a) if *a != 0 && is_root_cbv(b, slot) => {
                    scan_bytes(&mut entry.1, seen_indices, *a, CBV_BYTES, true);
                }
                Root::Table(th, at) if th.kind == HeapKind::Resource => {
                    let end = table_span_end(b, slot, *at, th);
                    let span_len = end.saturating_sub(*at);
                    let sbuf_mask = ps_sbuf_mask_for_slot(b, slot, span_len);
                    if !seen_tables.insert((heap_start, th.start, *at, end, sbuf_mask)) {
                        continue;
                    }
                    // The span's records, then their views under one lock of the view table, as
                    // `NativeHost::classify` reads a bound table's: a lock and a copy of the view
                    // for each record were most of this loop's time (#345). Buffers are read
                    // after the lock is dropped.
                    records.clear();
                    records.extend((*at..end).map(|e| host.entry_record(th, e)));
                    found.clear();
                    {
                        let views = crate::descriptor::view_records();
                        for (k, rec) in records.iter().enumerate() {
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
                    for source in found.drain(..) {
                        match source {
                            TableSource::Constant(cb_addr, len) => {
                                scan_bytes(&mut entry.1, seen_indices, cb_addr, len, false);
                            }
                            TableSource::Parameters(view) => {
                                if let Some((sb_addr, sb_size)) = host.view_buffer(&view)
                                    && (sb_size as usize) <= SBUF_BYTES
                                {
                                    scan_bytes(&mut entry.1, seen_indices, sb_addr, sb_size as usize, false);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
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

    pub(crate) fn visit_native_list(&mut self, title: &Title<B>, list: &NativeList<B>) {
        for cmd in &list.cmds {
            match cmd {
                Cmd::Draw { binding: Some(b), root, heaps: (Some(heap), _), indirect, .. } => {
                    self.visit_draw(
                        title,
                        b,
                        heap,
                        root.iter().enumerate().filter_map(|(i, r)| Some((i, r.as_ref()?))),
                        *indirect,
                    );
                }
                Cmd::Dispatch { pso, root, heaps: (Some(heap), _), indirect, .. } => {
                    let Some(b) = &pso.binding else { continue };
                    self.visit_dispatch(
                        title,
                        b,
                        heap,
                        root.iter().enumerate().filter_map(|(i, r)| Some((i, r.as_ref()?))),
                        *indirect,
                    );
                }
                _ => {}
            }
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(crate) fn finish_heap_draw_scan(&mut self, scan: HeapDrawScan<B>) {
        let Some(since) = scan.since else { return };
        // Draws first: an entry a draw named too is shown by the time the dispatches' turn comes.
        for (part, work) in [(scan.draws, Work::Draws), (scan.dispatches, Work::Dispatches)] {
            for (_, (heap, mut indices, pipeline, draws)) in part.by_heap {
                indices.sort_unstable();
                self.ensure_heap_draw_sources(&heap, &indices, &pipeline, draws, work);
            }
        }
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
        if !super::switch::on(super::switch::BAKE_SOURCES) {
            return;
        }
        let mut scan = HeapDrawScan::new(self.host.memory());
        for list in lists {
            scan.visit_native_list(self, list);
        }
        self.scan_held_heap_draws(&mut scan);
        self.finish_heap_draw_scan(scan);
    }

    /// Held segments are immutable; cache their index sets on pool + desc-page + resource gens.
    /// Cache values come from a solo per-list scan (s336): s335 put the shared multi-list scan.
    pub(crate) fn scan_held_heap_draws(&mut self, scan: &mut HeapDrawScan<B>) {
        let held: Vec<Rc<NativeList<B>>> = self.held.segments().cloned().collect();
        #[cfg(target_os = "macos")]
        let cache_on = super::super::host_cache::held_enabled();
        #[cfg(target_os = "macos")]
        let (pool_gen, desc_gen, res_gen) = (
            self.host.memory().generation(),
            super::super::host_cache::desc_dirty_gen(),
            self.host.resources_generation(),
        );
        for list in &held {
            #[cfg(target_os = "macos")]
            if cache_on {
                let ptr = Rc::as_ptr(list) as usize;
                if let Some(cached) =
                    super::super::host_cache::held_bake_get(ptr, pool_gen, desc_gen, res_gen)
                {
                    if super::super::host_cache::held_check() {
                        let fresh = Self::solo_held_indices(self, list);
                        let ok = fresh == cached;
                        super::super::host_cache::note_heap_check(ok);
                        if !ok {
                            let key = super::super::host_cache::held_bake_key_compare(
                                ptr, pool_gen, desc_gen, res_gen,
                            );
                            tracing::warn!(
                                list_ptr = ptr,
                                pool_gen,
                                desc_gen,
                                res_gen,
                                ?key,
                                cached_draws = cached.draws.len(),
                                fresh_draws = fresh.draws.len(),
                                cached_dispatch = cached.dispatches.len(),
                                fresh_dispatch = fresh.dispatches.len(),
                                "BAREMETAL_HOST_CACHE_HELD=check: held heap-draw mismatch"
                            );
                            scan.visit_native_list(self, list);
                            continue;
                        }
                    }
                    let heaps_ready = cached.heap_starts().all(|s| {
                        scan.draws.by_heap.contains_key(&s) || scan.dispatches.by_heap.contains_key(&s)
                    });
                    if !heaps_ready {
                        scan.visit_native_list(self, list);
                    } else {
                        Self::merge_held_indices(scan, &cached);
                        if scan.since.is_none() && !cached.is_empty() {
                            scan.since = Some(std::time::Instant::now());
                            self.host.begin_mirror_scope();
                        }
                    }
                    continue;
                }
                let solo = Self::solo_held_indices(self, list);
                super::super::host_cache::held_bake_put(ptr, pool_gen, desc_gen, res_gen, solo);
                scan.visit_native_list(self, list);
                continue;
            }
            scan.visit_native_list(self, list);
        }
    }

    #[cfg(target_os = "macos")]
    fn solo_held_indices(title: &Self, list: &NativeList<B>) -> super::super::host_cache::HeldIndices {
        let mut solo = HeapDrawScan::new(title.host.memory());
        solo.visit_native_list(title, list);
        let mut indices = super::super::host_cache::HeldIndices::default();
        for (start, (_, idx, _, _)) in &solo.draws.by_heap {
            let mut v = idx.clone();
            v.sort_unstable();
            indices.draws.insert(*start, v);
        }
        for (start, (_, idx, _, _)) in &solo.dispatches.by_heap {
            let mut v = idx.clone();
            v.sort_unstable();
            indices.dispatches.insert(*start, v);
        }
        indices
    }

    #[cfg(target_os = "macos")]
    fn merge_held_indices(scan: &mut HeapDrawScan<B>, cached: &super::super::host_cache::HeldIndices) {
        for (start, indices) in &cached.draws {
            if let Some((_, entry_idx, _, _)) = scan.draws.by_heap.get_mut(start) {
                for &i in indices {
                    if scan.draws.seen_indices.insert((*start, i)) {
                        entry_idx.push(i);
                    }
                }
            }
        }
        for (start, indices) in &cached.dispatches {
            if let Some((_, entry_idx, _, _)) = scan.dispatches.by_heap.get_mut(start) {
                for &i in indices {
                    if scan.dispatches.seen_indices.insert((*start, i)) {
                        entry_idx.push(i);
                    }
                }
            }
        }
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
        self.ensure_heap_draw_sources(heap, indices, pipeline, 1, Work::Draws)
    }

    fn ensure_heap_draw_sources(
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
        for &index in indices {
            let Some((key, placed)) = self.host.entry_texture(heap, index) else { continue };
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
        let view_mip = match crate::descriptor::view_record(record) {
            Some(View::Shader(_, Some(d))) if d[1] == 4 => Some((d[4], d[5])),
            Some(View::Placed(false, _, d)) if d[1] == 4 => Some((d[4], d[5])),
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
                        let roots = root.iter().enumerate().filter_map(|(i, r)| Some((i, r.as_ref()?)));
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
                                    if let Some(View::Constant(cb_addr, cb_size)) =
                                        crate::descriptor::view_record(rec)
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
                    let mut seen_idx = HashSet::new();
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
    static STATE: std::sync::Mutex<Option<HashMap<String, (Option<u64>, u8, u32)>>> =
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
