//! Ordered/off-lock bake reads shared by the TITLE scan and packet_prep::bake.
use super::{
    CBV_BYTES, SBUF_BYTES, is_heap_draw, is_root_cbv, is_sbuf_offset, ps_sbuf_mask_for_slot,
    read_title_bytes, texture_index, texture_index_sources,
};
use crate::descriptor::View;
use crate::native::list::{Binding, NativeHeap, Root, StageTextureIndex, TEXTURE_INDEX_SLOTS};
use crate::native::memory::PoolTable;
use crate::native::textures::switch;
use baremetal_backend::resources::{GraphicsBackend, HeapKind};
use baremetal_core::fast_hash::FxBuildHasher;
use std::collections::{HashMap, HashSet};

type FxBuild = FxBuildHasher;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct HeapRead {
    pub start: u64,
    pub count: usize,
    identity: usize,
}

impl HeapRead {
    pub(crate) fn new<B: GraphicsBackend>(heap: &NativeHeap<B>) -> Self {
        Self { start: heap.start, count: heap.count, identity: std::ptr::from_ref(heap) as usize }
    }

    pub(crate) fn matches<B: GraphicsBackend>(self, heap: &NativeHeap<B>) -> bool {
        self == Self::new(heap)
    }

    #[cfg(test)]
    pub(crate) fn for_test(start: u64, count: usize) -> Self {
        Self { start, count, identity: start as usize }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ReadRoot<'a> {
    Constants(&'a [u32]),
    View(u64),
    Table(HeapRead, usize),
}

impl<'a> ReadRoot<'a> {
    pub(crate) fn of<B: GraphicsBackend>(root: &'a Root<B>) -> Option<Self> {
        match root {
            Root::Constants(words) => Some(Self::Constants(words)),
            Root::View(address) => Some(Self::View(*address)),
            Root::Table(heap, index) if heap.kind == HeapKind::Resource =>
                Some(Self::Table(HeapRead::new(heap), *index)),
            Root::Table(..) => None,
        }
    }
}

#[inline]
pub(crate) fn is_direct_guest_rec(record: &[u8; 12]) -> bool {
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

/// Decodes a 32-byte direct-guest resource descriptor slot into `(addr, size, is_cbv)` without
/// locking the global view table (exact parity with `textures::bake::read_direct_guest_buf`).
#[inline]
pub(crate) fn decode_direct_guest_buf(slot: &[u8; 32]) -> Option<(u64, u32, bool)> {
    #[cfg(target_os = "macos")]
    {
        let View::DirectBuffer(v, false) = crate::descriptor::direct_guest_view(slot)? else {
            return None;
        };
        let (addr, size, _) = baremetal_backend::guest_descriptor::vsharp_range(v);
        let is_cbv = v[3] == baremetal_backend::guest_descriptor::CONSTANT_DWORD3;
        (addr != 0 && size != 0 && size <= u64::from(u32::MAX))
            .then_some((addr, size as u32, is_cbv))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = slot;
        None
    }
}

pub(crate) trait ReadViews {
    fn record(&self, table: HeapRead, index: usize) -> [u8; 12];

    fn records(&self, table: HeapRead, start: usize, end: usize, out: &mut Vec<[u8; 12]>) {
        out.extend((start..end).map(|index| self.record(table, index)));
    }

    /// Reads one 32-byte resource slot (`table[index]`) when available (for `is_direct_guest` V#).
    fn slot(&self, _table: HeapRead, _index: usize) -> Option<[u8; 32]> {
        None
    }

    /// Reads `table[index]` once, returning its 12-byte record header and (when `is_direct_guest`)
    /// its decoded `(addr, size, is_cbv)` buffer.
    fn record_and_direct(&self, table: HeapRead, index: usize) -> ([u8; 12], Option<(u64, u32, bool)>) {
        let rec = self.record(table, index);
        let direct = if is_direct_guest_rec(&rec) {
            self.slot(table, index).and_then(|s| decode_direct_guest_buf(&s))
        } else {
            None
        };
        (rec, direct)
    }

    /// Reads `start..end` slots, pushing 12-byte headers into `out` and decoded direct-guest
    /// buffers `(offset_from_start, (addr, size, is_cbv))` into `direct`.
    fn records_with_direct(
        &self,
        table: HeapRead,
        start: usize,
        end: usize,
        out: &mut Vec<[u8; 12]>,
        direct: &mut Vec<(usize, (u64, u32, bool))>,
    ) {
        let base = out.len();
        self.records(table, start, end, out);
        for (k, rec) in out[base..].iter().enumerate() {
            if is_direct_guest_rec(rec)
                && let Some(slot) = self.slot(table, start + k)
                && let Some(buf) = decode_direct_guest_buf(&slot)
            {
                direct.push((k, buf));
            }
        }
    }

    /// Reads `table[index]` once, returning `(record, dep_record, decoded_direct_buf)`.
    /// `dep_record` substitutes bytes `12..16` (the FNV check word) into `4..8` for direct-guest
    /// slots, matching `textures::bake::dep_record`.
    fn record_and_direct_dep(
        &self,
        table: HeapRead,
        index: usize,
    ) -> ([u8; 12], [u8; 12], Option<(u64, u32, bool)>) {
        let (rec, direct) = self.record_and_direct(table, index);
        (rec, rec, direct)
    }

    /// Reads `start..end` slots, pushing 12-byte headers into `out`, `dep_record` fingerprints
    /// into `dep_out`, and decoded direct-guest buffers into `direct`.
    fn records_with_direct_dep(
        &self,
        table: HeapRead,
        start: usize,
        end: usize,
        out: &mut Vec<[u8; 12]>,
        dep_out: &mut Vec<[u8; 12]>,
        direct: &mut Vec<(usize, (u64, u32, bool))>,
    ) {
        let base = out.len();
        self.records_with_direct(table, start, end, out, direct);
        dep_out.extend_from_slice(&out[base..]);
    }

    fn bytes(&self, memory: &PoolTable, addr: u64, out: &mut [u8]) -> bool {
        read_title_bytes(memory, addr, out)
    }
    fn buffer(&self, view: &View) -> Option<(u64, u32)>;
}

/// Optional per-segment held dependency capture collected alongside [`ReadScan`].
pub(crate) struct ReadDeps {
    pub(crate) hash_mode: super::HeldHashMode,
    pub(crate) bufs: Vec<super::BufRec>,
    pub(crate) records: Vec<(HeapRead, usize, usize, super::HeldHash)>,
    pub(crate) words: Vec<(u64, Option<[u8; 4]>)>,
    seen_bufs: HashSet<(u64, usize, bool), FxBuild>,
    seen_records: HashSet<(u64, usize, usize), FxBuild>,
    seen_words: HashSet<u64, FxBuild>,
}

impl ReadDeps {
    pub(crate) fn new(hash_mode: super::HeldHashMode) -> Self {
        Self {
            hash_mode,
            bufs: Vec::new(),
            records: Vec::new(),
            words: Vec::new(),
            seen_bufs: HashSet::default(),
            seen_records: HashSet::default(),
            seen_words: HashSet::default(),
        }
    }

    #[inline]
    fn note_record(&mut self, table: HeapRead, at: usize, end: usize, dep_records: &[[u8; 12]]) {
        if self.seen_records.insert((table.start, at, end)) {
            self.records
                .push((table, at, end, self.hash_mode.records(dep_records)));
        }
    }

    #[inline]
    fn note_word(&mut self, addr: u64, word: Option<[u8; 4]>) {
        if self.seen_words.insert(addr) {
            self.words.push((addr, word));
        }
    }

    #[inline]
    fn note_buf(
        &mut self,
        addr: u64,
        max_len: usize,
        fallback_256: bool,
        bytes: &[u8],
        src: &'static str,
    ) {
        if self.seen_bufs.insert((addr, max_len, fallback_256)) {
            self.bufs.push(super::BufRec::new(
                addr,
                max_len,
                fallback_256,
                self.hash_mode.bytes(bytes),
                src,
                None,
            ));
        }
    }
}

fn texture_index_address<'a>(
    reads: &impl ReadViews,
    memory: &PoolTable,
    source: StageTextureIndex,
    roots: impl Iterator<Item = (usize, ReadRoot<'a>)> + Clone,
    mut deps: Option<&mut ReadDeps>,
) -> Option<u64> {
    if source.wide && !switch::on(switch::TABLE_TEXTURE_INDICES_FROM_VIEWS) {
        return None;
    }
    let root = |slot| roots.clone().find_map(|(i, r)| (i == usize::from(slot)).then_some(r));
    // A bound table's buffer view (a constant buffer one only when `constant`, as a stage may
    // read one as raw words): its title address and size.
    let raw_view = |slot: u8, entry: u32, constant: bool, deps: &mut Option<&mut ReadDeps>| {
        let ReadRoot::Table(table, start) = root(slot)? else { return None };
        let entry = start.checked_add(entry as usize)?;
        let (rec, dep_rec, direct) = reads.record_and_direct_dep(table, entry);
        if let Some(d) = deps.as_deref_mut() {
            d.note_record(table, entry, entry + 1, std::slice::from_ref(&dep_rec));
        }
        if is_direct_guest_rec(&rec) {
            let (address, size, is_cbv) = direct?;
            return (!is_cbv || constant).then_some((address, size));
        }
        match crate::descriptor::view_record(rec)? {
            View::Constant(address, size) if constant && address != 0 && size != 0 => Some((address, size)),
            view @ (View::Shader(..) | View::Placed(false, ..)) => reads.buffer(&view),
            _ => None,
        }
    };
    let base = match source.base_view {
        None => {
            let ReadRoot::Constants(words) = root(source.constants)? else { return None };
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
            let read = reads.bytes(memory, address, &mut word);
            if let Some(d) = deps.as_deref_mut() {
                d.note_word(address, read.then_some(word));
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

/// The title addresses of the index dwords `source` names for a draw: one, or one per material
/// slot inside the view when its offset adds a slot stride (#230).
fn texture_index_slots(source: StageTextureIndex) -> impl Iterator<Item = StageTextureIndex> {
    let slots = if source.stride == 0 { 1 } else { TEXTURE_INDEX_SLOTS };
    (0..slots).map(move |slot| {
        let byte_offset = source.byte_offset.wrapping_add(slot * source.stride);
        StageTextureIndex { byte_offset, ..source }
    })
}



fn table_span_end(b: &Binding, slot: usize, at: usize, count: usize) -> usize {
    let max_e = b
        .table_entries
        .iter()
        .chain(b.ps.iter().flat_map(|p| p.table_entries.iter()))
        .filter(|&&(s, _)| usize::from(s) == slot)
        .map(|&(_, n)| n)
        .max()
        .unwrap_or(16)
        .max(16);
    at.saturating_add(max_e).min(count)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}


/// The candidate heap indices in the words a draw's root parameters give it (sorted, once each):
/// below `count`, the heap's size. `read` fills a buffer from title memory at an address (false:
/// not readable).

/// A buffer a bound table's record names for the scan: a constant buffer's address and the bytes
/// scanned, or a parameter buffer's view (decoded once the view table is unlocked).
enum TableSource {
    Constant(u64, usize),
    Parameters(View),
}

pub(crate) type DrawSources = HashMap<HeapRead, (Vec<usize>, String, u64), FxBuild>;

pub(crate) struct ReadScan {
    memory: std::sync::Arc<PoolTable>,
    buf: Vec<u8>,
    /// Scratch of a bound table's span: its records, dep fingerprints, decoded direct-guest buffers, and table sources.
    records: Vec<[u8; 12]>,
    dep_records: Vec<[u8; 12]>,
    direct: Vec<(usize, (u64, u32, bool))>,
    found: Vec<TableSource>,
    seen_buffers: HashSet<(u64, u64, usize), FxBuild>,
    seen_texture_words: HashSet<(u64, u64), FxBuild>,
    seen_tables: HashSet<(u64, u64, usize, usize, u64), FxBuild>,
    seen_indices: HashSet<(u64, usize), FxBuild>,
    pub(crate) by_heap: DrawSources,
    pub(crate) deps: Option<ReadDeps>,
    pub(crate) since: Option<std::time::Instant>,
}

impl ReadScan {
    pub(crate) fn new(memory: std::sync::Arc<PoolTable>) -> Self {
        Self::new_in(memory, None)
    }

    pub(crate) fn new_with_deps(
        memory: std::sync::Arc<PoolTable>,
        hash_mode: super::HeldHashMode,
    ) -> Self {
        Self::new_in(memory, Some(ReadDeps::new(hash_mode)))
    }

    fn new_in(memory: std::sync::Arc<PoolTable>, deps: Option<ReadDeps>) -> Self {
        Self {
            memory,
            buf: Vec::new(),
            records: Vec::new(),
            dep_records: Vec::new(),
            direct: Vec::new(),
            found: Vec::new(),
            seen_buffers: HashSet::default(),
            seen_texture_words: HashSet::default(),
            seen_tables: HashSet::default(),
            seen_indices: HashSet::default(),
            by_heap: HashMap::default(),
            deps,
            since: None,
        }
    }

    pub(crate) fn visit<'a>(
        &mut self,
        reads: &impl ReadViews,
        b: &Binding,
        heap: HeapRead,
        roots: impl Iterator<Item = (usize, ReadRoot<'a>)> + Clone,
        trace_word: impl Fn((&'static str, StageTextureIndex), (u64, usize)),
        trace: bool,
    ) {
        if !is_heap_draw(b) {
            return;
        }
        if self.since.is_none() {
            self.since = Some(std::time::Instant::now());
        }
        let Self { memory, buf, records, dep_records, direct, found, seen_buffers, seen_texture_words, seen_tables, seen_indices, by_heap, deps, .. } = self;
        let entry = by_heap
            .entry(heap)
            .or_insert_with(|| (Vec::new(), b.name.to_string(), 0));
        entry.2 += 1;
        let count = heap.count;
        let heap_start = heap.start;
        let prepare = switch::on(switch::TABLE_TEXTURE_INDICES);
        if prepare || trace {
            for source in texture_index_sources(b) {
                for slot in texture_index_slots(source.1) {
                    let Some(address) = texture_index_address(reads, memory, slot, roots.clone(), deps.as_mut()) else {
                        break;
                    };
                    if !seen_texture_words.insert((heap_start, address)) {
                        continue;
                    }
                    let mut word = [0; 4];
                    let read = reads.bytes(memory, address, &mut word);
                    if let Some(d) = deps.as_mut() {
                        d.note_word(address, read.then_some(word));
                    }
                    if read {
                        let index = texture_index(word);
                        if trace {
                            trace_word(source, (address, index));
                        }
                        if prepare && index < count && seen_indices.insert((heap_start, index)) {
                            entry.0.push(index);
                        }
                    }
                }
            }
        }
        let mut scan_bytes = |indices: &mut Vec<usize>,
                              seen_indices: &mut HashSet<(u64, usize), FxBuild>,
                              deps: &mut Option<ReadDeps>,
                              addr: u64,
                              max_len: usize,
                              fallback_256: bool,
                              src: &'static str| {
            if addr == 0 || max_len == 0 || !seen_buffers.insert((heap_start, addr, max_len)) {
                return;
            }
            if buf.len() < max_len {
                buf.resize(max_len, 0);
            }
            let n = if reads.bytes(memory, addr, &mut buf[..max_len]) {
                max_len
            } else if fallback_256
                && max_len > 256
                && reads.bytes(memory, addr, &mut buf[..256])
            {
                256
            } else {
                0
            };
            if let Some(d) = deps.as_mut() {
                d.note_buf(addr, max_len, fallback_256, &buf[..n], src);
            }
            for c in buf[..n].as_chunks::<4>().0 {
                let idx = u32::from_le_bytes(*c) as usize;
                // Skip zero padding words in constant/parameter buffers.
                if idx > 0 && idx < count && seen_indices.insert((heap_start, idx)) {
                    indices.push(idx);
                }
            }
        };

        for (slot, r) in roots {
            match r {
                ReadRoot::Constants(c) => {
                    for &w in c {
                        let idx = w as usize;
                        if idx < count && seen_indices.insert((heap_start, idx)) {
                            entry.0.push(idx);
                        }
                    }
                }
                ReadRoot::View(a) if a != 0 && is_root_cbv(b, slot) => {
                    scan_bytes(&mut entry.0, seen_indices, deps, a, CBV_BYTES, true, "root_cbv");
                }
                ReadRoot::Table(th, at) => {
                    let end = table_span_end(b, slot, at, th.count);
                    let span_len = end.saturating_sub(at);
                    let sbuf_mask = ps_sbuf_mask_for_slot(b, slot, span_len);
                    if !seen_tables.insert((heap_start, th.start, at, end, sbuf_mask)) {
                        continue;
                    }
                    // The span's records, then their views under one lock of the view table, as
                    // `NativeHost::classify` reads a bound table's: a lock and a copy of the view
                    // for each record were most of this loop's time (#345). Buffers are read
                    // after the lock is dropped.
                    records.clear();
                    direct.clear();
                    if let Some(d) = deps.as_mut() {
                        dep_records.clear();
                        reads.records_with_direct_dep(th, at, end, records, dep_records, direct);
                        d.note_record(th, at, end, dep_records);
                    } else {
                        reads.records_with_direct(th, at, end, records, direct);
                    }
                    found.clear();
                    for &(k, (addr, size, is_cbv)) in direct.iter() {
                        if is_cbv {
                            found.push(TableSource::Constant(addr, (size as usize).min(CBV_BYTES)));
                        } else if is_sbuf_offset(b, slot, k, sbuf_mask) && (size as usize) <= SBUF_BYTES {
                            found.push(TableSource::Constant(addr, size as usize));
                        }
                    }
                    let view_tag = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();
                    if records
                        .iter()
                        .any(|rec| rec[..4] == view_tag && !is_direct_guest_rec(rec))
                    {
                        let views = crate::descriptor::view_records();
                        for (k, rec) in records.iter().enumerate() {
                            if rec[..4] != view_tag || is_direct_guest_rec(rec) {
                                continue;
                            }
                            let Ok(view) = views.get(*rec) else { continue };
                            match &*view {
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
                    for source in found.drain(..) {
                        match source {
                            TableSource::Constant(cb_addr, len) => {
                                scan_bytes(&mut entry.0, seen_indices, deps, cb_addr, len, false, "table_cbv");
                            }
                            TableSource::Parameters(view) => {
                                if let Some((sb_addr, sb_size)) = reads.buffer(&view)
                                    && (sb_size as usize) <= SBUF_BYTES
                                {
                                    scan_bytes(&mut entry.0, seen_indices, deps, sb_addr, sb_size as usize, false, "table_sbuf");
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
        let mut indices: Vec<usize> = self.by_heap.values().flat_map(|e| e.0.iter().copied()).collect();
        indices.sort_unstable();
        indices.dedup();
        let mut buffers: Vec<(u64, usize)> =
            self.seen_buffers.iter().map(|&(_, a, n)| (a, n)).collect();
        buffers.sort_unstable();
        buffers.dedup();
        (indices, buffers)
    }

}

