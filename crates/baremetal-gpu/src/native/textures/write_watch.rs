//! Completed writes are hints. A whole read confirms changed pages before row uploads.
//! Inline CPU stores and GPU shader writes still need the scanner.
//! `blank`: dirty+hot only for blank/partial/unuploaded (no baselines or row bands).
use super::*;
use crate::native::content_hash::{self, Hash};
use crate::native::interval_index::{FlatU64Map, IntervalIndex, SpatialHandle};
use crate::native::list::Cmd;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

type Span = (usize, usize);
type Pool = Option<usize>; // None denotes title virtual addresses.
const LIMIT: usize = 65_536;
pub(super) const HASH_CHUNK: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    Check,
    On,
    /// Dirty+hot only when `blank || partial || uploads == 0` (no baselines / row bands).
    Blank,
    /// Dirty+hot for blank/partial/unuploaded; off-lock whole-probe (`hot_keys`) for already-uploaded writes.
    Hot,
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::native) fn with_test_mode<T>(mode: Mode, test: impl FnOnce() -> T) -> T {
    struct Reset(Option<Mode>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MODE.set(self.0);
        }
    }
    let _reset = Reset(TEST_MODE.replace(Some(mode)));
    test()
}

pub(in crate::native) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::TEXTURE_WRITE_WATCH
            .value()
            .as_str()
        {
            "1" => Mode::On,
            "check" => Mode::Check,
            "blank" => Mode::Blank,
            "hot" => Mode::Hot,
            _ => Mode::Off,
        }
    })
}

#[derive(Default)]
struct Writes {
    ranges: BTreeMap<Pool, Vec<Span>>,
    count: usize,
    overflow: bool,
}

impl Writes {
    fn push(&mut self, pool: Pool, lo: usize, hi: usize) {
        if lo < hi {
            self.count += 1;
            if self.count <= LIMIT {
                self.ranges.entry(pool).or_default().push((lo, hi));
            } else {
                self.overflow = true;
            }
        }
    }

    fn overlap(&self, pool: Pool, base: usize, len: usize) -> impl Iterator<Item = Span> + '_ {
        let spans = self.ranges.get(&pool).map_or(&[][..], Vec::as_slice);
        let first = spans.partition_point(|&(_, end)| end <= base);
        let end = base.saturating_add(len);
        spans[first..]
            .iter()
            .take_while(move |&&(lo, _)| lo < end)
            .map(move |&(lo, hi)| (lo.max(base) - base, hi.min(end) - base))
    }
}

#[derive(Default)]
pub(in crate::native) struct GpuWrites {
    pending: std::collections::VecDeque<(u64, Vec<(usize, u64, u64)>)>,
    pending_ranges: usize,
    overflow: bool,
}

impl GpuWrites {
    pub(in crate::native) fn submitted(&mut self, mark: u64, ranges: Vec<(usize, u64, u64)>) {
        if ranges.is_empty() {
            return;
        }
        if self.pending_ranges + ranges.len() > LIMIT {
            self.overflow = true;
        } else {
            self.pending_ranges += ranges.len();
            self.pending.push_back((mark, ranges));
        }
    }

    pub(in crate::native) fn drain(&mut self, done: impl Fn(u64) -> bool) {
        if std::mem::take(&mut self.overflow) {
            WRITES.lock().unwrap_or_else(|e| e.into_inner()).overflow = true;
        }
        while self.pending.front().is_some_and(|(mark, _)| done(*mark)) {
            let (_, ranges) = self.pending.pop_front().expect("front exists");
            self.pending_ranges -= ranges.len();
            note_gpu_writes(&ranges);
        }
    }

    pub(in crate::native) fn capture<B: GraphicsBackend>(
        pools: &PoolTable,
        cmds: &[&Cmd<B>],
    ) -> Vec<(usize, u64, u64)> {
        if mode() == Mode::Off {
            return Vec::new();
        }
        cmds.iter()
            .filter_map(|cmd| match cmd {
                Cmd::Copy { dst, len, .. }
                | Cmd::Fill { dst, len, .. }
                | Cmd::CopyTextureToBuffer { dst, len, .. } => Some((*dst, *len)),
                _ => None,
            })
            .flat_map(|(dst, len)| pools.pool_ranges(dst, len as u64))
            .take(LIMIT + 1)
            .collect()
    }
}

fn merge(spans: &mut Vec<Span>) {
    spans.sort_unstable();
    let mut n = 0;
    for i in 0..spans.len() {
        let (lo, hi) = spans[i];
        if n > 0 && lo <= spans[n - 1].1 {
            spans[n - 1].1 = spans[n - 1].1.max(hi);
        } else {
            spans[n] = (lo, hi);
            n += 1;
        }
    }
    spans.truncate(n);
}

static WRITES: Mutex<Writes> = Mutex::new(Writes {
    ranges: BTreeMap::new(),
    count: 0,
    overflow: false,
});

/// Call after writing and before publishing completion to the title.
pub fn note_texture_write(at: usize, len: usize) {
    if mode() == Mode::Off || len == 0 {
        return;
    }
    let pools = super::super::pools();
    let physical = pools.pool_ranges(at as u64, len as u64);
    let mut writes = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    writes.push(None, at, at.saturating_add(len));
    for (pool, offset, size) in physical {
        writes.push(Some(pool), offset as usize, (offset + size) as usize);
    }
}

/// Hot CRT path: title allocations outside the pool hull keep their legacy polling.
pub fn note_texture_copy(at: usize, len: usize) {
    if mode() != Mode::Off && super::super::pools().may_intersect_mapping(at, len) {
        note_texture_write(at, len);
    }
}

fn note_gpu_writes(ranges: &[(usize, u64, u64)]) {
    let mut writes = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    for &(pool, offset, size) in ranges {
        writes.push(Some(pool), offset as usize, (offset + size) as usize);
    }
}

#[derive(Default)]
pub(in crate::native) struct Audit {
    generation: u64,
    events: u64,
    matched: u64,
    polling_changes: u64,
    overlap: u64,
    overflow: u64,
    last_report: Option<std::time::Instant>,
    index_built: bool,
    indexed_entries: usize,
    indexed_high_water: usize,
    va_index: IntervalIndex<usize>,
    va_handles: FlatU64Map<SpatialHandle>,
    pool_indices: baremetal_core::fast_hash::HashMap<usize, IntervalIndex<usize>>,
    pool_handles: FlatU64Map<(usize, SpatialHandle)>,
    seen_keys: baremetal_core::fast_hash::HashSet<usize>,
    cand_keys: Vec<usize>,
    remapped_dirty: FastSet<usize>,
}

impl Audit {
    fn index_va(&mut self, key: usize, base: usize, size: usize) {
        if size == 0 {
            return;
        }
        let end = base.saturating_add(size);
        let handle = self.va_index.insert(base as u64, end as u64, key);
        if let Some(old) = self.va_handles.insert(key as u64, handle) {
            self.va_index.remove(old);
        } else {
            self.indexed_entries += 1;
        }
    }

    fn index_pool(&mut self, key: usize, pool_id: usize, offset: u64, size: usize) {
        if size == 0 {
            return;
        }
        let lo = offset;
        let hi = lo.saturating_add(size as u64);
        let handle = self.pool_indices.entry(pool_id).or_default().insert(lo, hi, key);
        if let Some((old_pool, old_handle)) = self.pool_handles.insert(key as u64, (pool_id, handle))
            && let Some(old_idx) = self.pool_indices.get_mut(&old_pool)
        {
            old_idx.remove(old_handle);
        }
    }

    pub(in crate::native) fn note_texture(
        &mut self,
        key: usize,
        base: usize,
        size: usize,
        pool_origin: Option<(usize, u64)>,
        textures_len: usize,
    ) {
        if !self.index_built {
            return;
        }
        self.index_va(key, base, size);
        if let Some((pool_id, offset)) = pool_origin {
            self.index_pool(key, pool_id, offset, size);
        }
        if textures_len > self.indexed_high_water {
            self.indexed_high_water = textures_len;
        }
    }

    pub(in crate::native) fn note_pool_origin(
        &mut self,
        key: usize,
        pool_origin: Option<(usize, u64)>,
        size: usize,
    ) {
        if !self.index_built {
            return;
        }
        if let Some((pool_id, offset)) = pool_origin {
            self.index_pool(key, pool_id, offset, size);
        }
    }

    fn rebuild_index<B: ResourceBackend>(&mut self, textures: &Textures<B>) {
        self.va_index.clear();
        self.va_handles.clear();
        for idx in self.pool_indices.values_mut() {
            idx.clear();
        }
        self.pool_handles.clear();
        self.indexed_entries = 0;
        for (&key, t) in textures {
            if t.info.written_kind() {
                continue;
            }
            let base = t.info.memory as usize;
            let size = t.info.size;
            self.index_va(key, base, size);
            if let Some((pool_id, offset)) = t.pool_origin {
                self.index_pool(key, pool_id, offset, size);
            }
        }
        self.index_built = true;
        self.indexed_high_water = textures.len();
    }

    pub(in crate::native) fn note_remapped_ranges<B: ResourceBackend>(
        &mut self,
        ranges: &[(usize, usize)],
        pools: &PoolTable,
        textures: &mut Textures<B>,
        hot: &mut Vec<usize>,
        serial: u64,
    ) {
        let mode = mode();
        if mode == Mode::Off || ranges.is_empty() {
            return;
        }
        if !self.index_built
            || textures.len() > self.indexed_high_water
            || self.indexed_entries > textures.len().saturating_mul(2) + 4096
        {
            self.rebuild_index(textures);
        }
        self.seen_keys.clear();
        self.cand_keys.clear();
        {
            let (seen, cand) = (&mut self.seen_keys, &mut self.cand_keys);
            self.va_index.for_each_overlapping(ranges, |key| {
                if seen.insert(key) {
                    cand.push(key);
                }
            });
        }
        let mut writes = Writes::default();
        for &key in &self.cand_keys {
            let Some(t) = textures.get(&key) else { continue };
            if t.kept_from_memory() || t.gpu_written || t.info.written_kind() {
                continue;
            }
            let (base, size) = (t.info.memory as usize, t.info.size);
            if size == 0 || !pools.any_mapped(base as u64, size as u64) {
                continue;
            }
            let end = base.saturating_add(size);
            let first = ranges.partition_point(|&(_, hi)| hi <= base);
            for &(lo, hi) in &ranges[first..] {
                if lo >= end {
                    break;
                }
                if lo < hi {
                    writes.push(None, lo.max(base), hi.min(end));
                }
            }
        }
        if writes.count == 0 {
            return;
        }
        let mut dirty = std::mem::take(&mut self.remapped_dirty);
        self.collect(mode, writes, textures, &mut dirty, hot, serial);
        self.remapped_dirty = dirty;
    }
}

#[derive(Default)]
pub(super) struct TextureState {
    hints: Vec<Span>,
    baseline: Option<(Hash, Arc<[Hash]>)>,
    covered: bool,
    missed: bool,
}

impl<B: PresentBackend + super::super::host::DescriptorBackend> Title<B> {
    pub(super) fn collect_texture_writes(&mut self, dirty: &mut FastSet<usize>) {
        let mode = mode();
        if mode == Mode::Off {
            return;
        }
        dirty.extend(std::mem::take(&mut self.write_audit.remapped_dirty));
        self.host.drain_texture_gpu_writes();
        let pools = self.host.memory();
        let mut writes = std::mem::take(&mut *WRITES.lock().unwrap_or_else(|e| e.into_inner()));
        let generation = pools.generation();
        if generation != self.write_audit.generation {
            match pools.changed_since(std::mem::replace(
                &mut self.write_audit.generation,
                generation,
            )) {
                Some(changes) => {
                    for (lo, hi) in changes {
                        writes.push(None, lo, hi);
                    }
                }
                None => writes.overflow = true,
            }
        }
        self.write_audit.collect(
            mode,
            writes,
            &mut self.textures,
            dirty,
            &mut self.hot_keys,
            self.sync_serial,
        );
    }
}

impl Audit {
    fn collect<B: ResourceBackend>(
        &mut self,
        mode: Mode,
        mut writes: Writes,
        textures: &mut Textures<B>,
        dirty: &mut FastSet<usize>,
        hot: &mut Vec<usize>,
        serial: u64,
    ) {
        self.events += writes.count as u64;
        self.overflow += u64::from(writes.overflow);
        if writes.overflow {
            // Lost writes/remaps: dirty covered *and* blank/partial/unuploaded (never covered).
            watch(|w| w.event_covered.clear());
            for (&key, t) in textures.iter_mut() {
                if t.kept_from_memory() || t.gpu_written || t.info.written_kind() {
                    continue;
                }
                t.write_watch.hints.clear();
                let was_covered = std::mem::take(&mut t.write_watch.covered);
                let needs = was_covered || t.blank || t.partial || t.uploads == 0;
                if !needs {
                    if mode == Mode::Hot {
                        t.sampled_sees_writes = false;
                        if t.hot_until == 0 {
                            hot.push(key);
                        }
                        t.hot_until = serial.wrapping_add(u64::from(HOT)).max(1);
                    }
                    continue;
                }
                if was_covered {
                    t.write_watch.missed = true;
                }
                if t.hot_until == 0 {
                    hot.push(key);
                }
                t.hot_until = serial.wrapping_add(u64::from(HOT)).max(1);
                dirty.insert(key);
            }
        }
        if !writes.ranges.is_empty() {
            if !self.index_built
                || textures.len() > self.indexed_high_water
                || self.indexed_entries > textures.len().saturating_mul(2) + 4096
            {
                self.rebuild_index(textures);
            }
            for spans in writes.ranges.values_mut() {
                merge(spans);
            }
            self.seen_keys.clear();
            self.cand_keys.clear();
            let va_spans = writes.ranges.get(&None).map_or(&[][..], Vec::as_slice);
            if !va_spans.is_empty() {
                let seen_keys = &mut self.seen_keys;
                let cand_keys = &mut self.cand_keys;
                self.va_index.for_each_overlapping(va_spans, |key| {
                    if seen_keys.insert(key) {
                        cand_keys.push(key);
                    }
                });
            }
            for (&pool_key, spans) in &writes.ranges {
                let Some(pool_id) = pool_key else { continue };
                let Some(pool_idx) = self.pool_indices.get(&pool_id) else {
                    continue;
                };
                let seen_keys = &mut self.seen_keys;
                let cand_keys = &mut self.cand_keys;
                pool_idx.for_each_overlapping(spans, |key| {
                    if seen_keys.insert(key) {
                        cand_keys.push(key);
                    }
                });
            }
            let va_bounds = va_spans
                .first()
                .zip(va_spans.last())
                .map(|(a, b)| (a.0, b.1));
            let has_pool_spans = writes.ranges.len() > usize::from(!va_spans.is_empty());
            let mut hints: Vec<Span> = Vec::new();
            for &key in &self.cand_keys {
                let Some(t) = textures.get_mut(&key) else {
                    continue;
                };
                if t.kept_from_memory() || t.gpu_written || t.info.written_kind() {
                    continue;
                }
                let size = t.info.size;
                let base = t.info.memory as usize;
                let end = base.saturating_add(size);
                hints.clear();
                if let Some((va_min, va_max)) = va_bounds
                    && base < va_max
                    && end > va_min
                {
                    let first = va_spans.partition_point(|&(_, hi)| hi <= base);
                    for &(lo, hi) in &va_spans[first..] {
                        if lo >= end {
                            break;
                        }
                        hints.push((lo.max(base) - base, hi.min(end) - base));
                    }
                }
                if has_pool_spans && let Some((id, offset)) = t.pool_origin {
                    hints.extend(writes.overlap(Some(id), offset as usize, size));
                }
                if hints.is_empty() {
                    continue;
                }
                self.matched += 1;
                if matches!(mode, Mode::Blank | Mode::Hot) {
                    if t.blank || t.partial || t.uploads == 0 {
                        dirty.insert(key);
                        if t.hot_until == 0 {
                            hot.push(key);
                        }
                        t.hot_until = serial.wrapping_add(u64::from(HOT)).max(1);
                    } else if mode == Mode::Hot {
                        // Already-uploaded texture received a write (e.g., streamed VT tiles):
                        // schedule an off-lock whole-read probe without blocking TITLE.
                        t.sampled_sees_writes = false;
                        if t.hot_until == 0 {
                            hot.push(key);
                        }
                        t.hot_until = serial.wrapping_add(u64::from(HOT)).max(1);
                    }
                    continue;
                }
                t.write_watch.hints.extend_from_slice(&hints);
                merge(&mut t.write_watch.hints);
                if t.write_watch.hints.len() > 64 {
                    t.write_watch.hints.clear();
                    t.write_watch.missed = true;
                }
                if mode == Mode::On {
                    dirty.insert(key);
                }
            }
        }
        if mode == Mode::Check && self.last_report.is_none_or(|t| t.elapsed().as_secs() >= 5) {
            self.last_report = Some(std::time::Instant::now());
            tracing::info!(
                events = self.events,
                matched = self.matched,
                polling_changes = self.polling_changes,
                overlap = self.overlap,
                overflow = self.overflow,
                "texture write watch totals"
            );
        }
    }

    pub(super) fn compared(&mut self, loaded: bool, covered: bool) {
        if loaded {
            self.polling_changes += 1;
            self.overlap += u64::from(covered);
        }
    }
}

pub(super) struct Snapshot {
    hints: Vec<Span>,
    pages: Option<Arc<[Hash]>>,
    mode: Mode,
}

impl Snapshot {
    pub(super) fn new<B: ResourceBackend>(t: &Tracked<B>) -> Option<Self> {
        let mode = mode();
        // Blank never builds page baselines or row bands: dirty marks alone drive GPU detile.
        (matches!(mode, Mode::On | Mode::Check) && !t.gpu_written && !t.info.written_kind()).then(
            || Self {
                hints: t.write_watch.hints.clone(),
                pages: t
                    .write_watch
                    .baseline
                    .as_ref()
                    .filter(|(hash, _)| Some(*hash) == t.last)
                    .map(|(_, pages)| pages.clone()),
                mode,
            },
        )
    }
}

pub(super) struct Comparison {
    pub(super) pages: Option<Arc<[Hash]>>,
    pub(super) covered: bool,
    pub(super) bands: Option<(Vec<Level>, u32)>,
}

impl Comparison {
    pub(super) fn baseline_only(pages: Vec<Hash>) -> Self {
        Self {
            pages: Some(pages.into()),
            covered: false,
            bands: None,
        }
    }
}

impl Snapshot {
    pub(super) fn compare(
        &self,
        job: &Job,
        tiled: &[u8],
        unreadable: bool,
        blank: bool,
    ) -> Comparison {
        let mut result = Comparison {
            pages: None,
            covered: !self.hints.is_empty(),
            bands: None,
        };
        if unreadable || !job.rows || job.size < 16 * 1024 || !job.layout.addressable() {
            result.covered &= self.mode == Mode::Check;
            return result;
        }
        let pages: Arc<[_]> = tiled.chunks(HASH_CHUNK).map(content_hash::hash).collect();
        if let Some(before) = self
            .pages
            .as_ref()
            .filter(|before| before.len() == pages.len())
        {
            let mut changed = Vec::new();
            for (i, (a, b)) in before.iter().zip(pages.iter()).enumerate() {
                if a != b {
                    changed.push((i * HASH_CHUNK, (i + 1) * HASH_CHUNK));
                }
            }
            result.covered = !changed.is_empty()
                && changed.iter().all(|&(lo, hi)| {
                    let i = self.hints.partition_point(|&(_, end)| end <= lo);
                    self.hints.get(i).is_some_and(|&(start, _)| start < hi)
                });
            if self.mode == Mode::On && !blank && result.covered && changed.len() * 2 <= pages.len()
            {
                // Empty bands would upload nothing yet keep `covered` (scanner suppressed).
                match detile_bands(job, tiled, &changed) {
                    Some((levels, mips)) if !levels.is_empty() => {
                        result.bands = Some((levels, mips));
                    }
                    _ => result.covered = false,
                }
            }
        } else {
            // Report range overlap in check mode for a previously loaded texture that
            // did not have a readable page baseline. It cannot qualify for probe suppression.
            result.covered &= self.mode == Mode::Check;
        }
        result.pages = Some(pages);
        result
    }
}

fn detile_bands(job: &Job, tiled: &[u8], changed: &[Span]) -> Option<(Vec<Level>, u32)> {
    let layout = &job.layout;
    let mut levels = Vec::new();
    let mut mips = 0;
    for mip in job.skip as u32..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * layout.desc.element_bytes as usize;
        let block = layout.desc.block as usize;
        let height = (layout.desc.height >> mip).max(1) as usize;
        for slice in 0..layout.slices {
            let mut selected: Vec<Span> = layout
                .row_band_sources(mip, slice)
                .filter(|(_, source)| {
                    let i = changed.partition_point(|&(_, end)| end <= source.start);
                    changed.get(i).is_some_and(|&(lo, _)| lo < source.end)
                })
                .map(|(rows, _)| (rows.start as usize, rows.end as usize))
                .collect();
            merge(&mut selected);
            for (lo, hi) in selected {
                let mut texels = vec![0; (hi - lo) * row];
                layout
                    .detile_rows_band(tiled, mip, slice, &mut texels, row, lo as u32..hi as u32)
                    .ok()?;
                to_host(job.format, &mut texels);
                levels.push(Level {
                    mip: mip as usize - job.skip,
                    slice: slice as usize,
                    row,
                    slice_pitch: texels.len(),
                    texels,
                    rows: Some(lo * block..(hi * block).min(height)),
                });
                mips |= 1 << mip;
            }
        }
    }
    (!levels.is_empty()).then_some((levels, mips))
}

impl TextureState {
    pub(super) fn wants_cpu_path<B: ResourceBackend>(t: &Tracked<B>) -> bool {
        if t.gpu_written || t.info.written_kind() {
            return false;
        }
        match mode() {
            Mode::Off | Mode::Blank | Mode::Hot => false,
            Mode::Check => true,
            Mode::On => {
                !t.write_watch.hints.is_empty()
                    && t.write_watch
                        .baseline
                        .as_ref()
                        .is_some_and(|(before, _)| Some(*before) == t.last)
            }
        }
    }

    pub(super) fn wants_baseline<B: ResourceBackend>(t: &Tracked<B>) -> bool {
        mode() == Mode::On && !t.gpu_written && !t.info.written_kind()
    }

    pub(super) fn clear_applied_hints(&mut self) {
        self.hints.clear();
    }

    pub(super) fn apply<B: ResourceBackend>(
        t: &mut Tracked<B>,
        result: Comparison,
        hash: Hash,
        blank: bool,
    ) -> bool {
        let state = &mut t.write_watch;
        let compared_pages = result.pages.is_some()
            && state
                .baseline
                .as_ref()
                .is_some_and(|(before, _)| Some(*before) == t.last);
        state.baseline = result.pages.map(|pages| (hash, pages));
        state.hints.clear();
        state.missed |= (state.covered || compared_pages) && !result.covered;
        // Movie planes and glyph caches keep their existing probe schedules.
        state.covered = mode() == Mode::On
            && !state.missed
            && result.covered
            && !t.info.render_target()
            && t.info.flags & UNORDERED_ACCESS == 0
            && t.info.layout.mips.len() > 1
            && t.pool_origin.is_some()
            && !blank;
        state.covered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_events_merge_without_crossing_pool_boundaries() {
        let mut writes = Writes::default();
        writes.push(Some(3), 100, 210);
        writes.push(Some(3), 20, 100);
        writes.push(Some(3), 300, 400);
        writes.push(Some(5), 150, 250);
        for spans in writes.ranges.values_mut() {
            merge(spans);
        }
        assert_eq!(
            writes.overlap(Some(3), 40, 210).collect::<Vec<_>>(),
            [(0, 170)]
        );
        assert_eq!(
            writes.overlap(Some(5), 40, 210).collect::<Vec<_>>(),
            [(110, 210)]
        );
        assert_eq!(writes.overlap(None, 40, 210).count(), 0);
    }

    #[test]
    fn check_counts_events_without_scheduling_uploads() {
        let memory = [0x42; 256];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 1);
        let mut writes = Writes::default();
        writes.push(
            None,
            memory.as_ptr() as usize + 100,
            memory.as_ptr() as usize + 104,
        );
        let mut dirty = FastSet::default();
        title.write_audit.collect(
            Mode::Check,
            writes,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            1,
        );
        assert!(dirty.is_empty());
        assert_eq!(title.textures[&0].write_watch.hints, [(100, 104)]);
        assert_eq!(title.write_audit.matched, 1);
        title.write_audit.compared(true, true);
        title.write_audit.compared(true, false);
        assert_eq!(
            (title.write_audit.polling_changes, title.write_audit.overlap),
            (2, 1)
        );
    }

    #[test]
    fn overflow_restores_scanning_and_hot_probes_for_covered_textures() {
        let memory = [0x42; 256];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 1);
        title.hot_keys.clear();
        let texture = title.textures.get_mut(&0).unwrap();
        texture.write_watch.covered = true;
        texture.hot_until = 0;
        watch(|w| w.event_covered.insert(0));
        let mut dirty = FastSet::default();
        title.write_audit.collect(
            Mode::On,
            Writes {
                overflow: true,
                ..Default::default()
            },
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            1,
        );
        assert!(dirty.contains(&0));
        assert_eq!(title.hot_keys, [0]);
        assert!(title.textures[&0].hot_until > 1);
        assert!(!watch(|w| w.event_covered.contains(&0)));
    }

    #[test]
    fn empty_band_staging_clears_covered_for_full_detile() {
        use baremetal_formats::texture::{Desc, Swizzle};
        use std::sync::Arc;

        with_test_mode(Mode::On, || {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: 128,
                height: 128,
                depth: 1,
                mips: 4,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let size = layout.size as usize;
            assert!(size >= 16 * 1024);
            let mut tiled = vec![0u8; size];
            tiled[..HASH_CHUNK.min(size)].fill(0xAB);
            let before: Arc<[Hash]> = vec![0u8; size]
                .chunks(HASH_CHUNK)
                .map(content_hash::hash)
                .collect();
            let snap = Snapshot {
                hints: vec![(0, size)],
                pages: Some(before),
                mode: Mode::On,
            };
            let mips = layout.mips.len();
            let job = Job {
                snapshot: None,
                rows: true,
                key: 0,
                serial: 1,
                pools: Arc::new(PoolTable::default()),
                memory: 0,
                size,
                format: 28,
                dimension: Dimension::Tex2d,
                layout: Arc::new(layout),
                last: None,
                parts: None,
                uploaded_mips: 0,
                partial: false,
                // Skip every mip so row-band staging selects nothing.
                skip: mips,
            };
            let result = snap.compare(&job, &tiled, false, false);
            assert!(result.bands.is_none());
            assert!(
                !result.covered,
                "empty bands must not suppress the scanner / skip full detile"
            );
        });
    }

    #[test]
    fn overflow_dirties_blank_partial_and_unuploaded_not_only_covered() {
        let memory = [0x42; 256];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 4);
        title.hot_keys.clear();
        {
            let t0 = title.textures.get_mut(&0).unwrap();
            t0.blank = true;
            t0.uploads = 1;
            t0.hot_until = 0;
            t0.write_watch.covered = false;
        }
        {
            let t1 = title.textures.get_mut(&1).unwrap();
            t1.partial = true;
            t1.uploads = 2;
            t1.hot_until = 0;
            t1.write_watch.covered = false;
        }
        {
            let t2 = title.textures.get_mut(&2).unwrap();
            t2.uploads = 0;
            t2.blank = false;
            t2.partial = false;
            t2.hot_until = 0;
            t2.write_watch.covered = false;
        }
        {
            let t3 = title.textures.get_mut(&3).unwrap();
            t3.blank = false;
            t3.partial = false;
            t3.uploads = 3;
            t3.hot_until = 0;
            t3.write_watch.covered = false;
            t3.sampled_sees_writes = true;
        }
        let mut dirty = FastSet::default();
        title.write_audit.collect(
            Mode::On,
            Writes {
                overflow: true,
                ..Default::default()
            },
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            5,
        );
        assert!(dirty.contains(&0), "blank must dirty on overflow");
        assert!(dirty.contains(&1), "partial must dirty on overflow");
        assert!(dirty.contains(&2), "unuploaded must dirty on overflow");
        assert!(!dirty.contains(&3), "already-uploaded non-covered stays on scanner under On");
        assert!(title.hot_keys.contains(&0));
        assert!(title.hot_keys.contains(&1));
        assert!(title.hot_keys.contains(&2));

        dirty.clear();
        title.hot_keys.clear();
        title.textures.get_mut(&3).unwrap().sampled_sees_writes = true;
        title.textures.get_mut(&3).unwrap().hot_until = 0;
        title.write_audit.collect(
            Mode::Hot,
            Writes {
                overflow: true,
                ..Default::default()
            },
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            6,
        );
        assert!(
            title.hot_keys.contains(&3),
            "Hot overflow must off-lock-probe already-uploaded writes"
        );
        assert!(!title.textures[&3].sampled_sees_writes);
        assert!(!dirty.contains(&3));
    }

    #[test]
    fn gpu_writes_are_published_only_after_their_mark() {
        let take = || std::mem::take(&mut *WRITES.lock().unwrap_or_else(|e| e.into_inner()));
        take();
        let mut pending = GpuWrites::default();
        pending.submitted(10, vec![(7, 4, 24)]);
        pending.submitted(15, vec![(7, 100, 4)]);
        pending.drain(|mark| mark <= 9);
        assert!(take().ranges.is_empty());
        pending.drain(|mark| mark <= 10);
        assert_eq!(take().ranges.get(&Some(7)).unwrap(), &[(4, 28)]);
        pending.drain(|mark| mark <= 15);
        assert_eq!(take().ranges.get(&Some(7)).unwrap(), &[(100, 104)]);
    }

    #[test]
    fn spatial_index_matches_va_and_pool_origin_writes_and_tracks_updates() {
        let memory = [0x42; 512];
        let memory_b = [0x24; 512];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 2);
        {
            let t1 = title.textures.get_mut(&1).unwrap();
            t1.info.memory = memory_b.as_ptr();
            t1.pool_origin = Some((9, 0x2000));
        }

        // First collect builds the index and matches texture 0 by VA and texture 1 by pool origin.
        let mut writes = Writes::default();
        writes.push(None, memory.as_ptr() as usize + 16, memory.as_ptr() as usize + 32);
        writes.push(Some(9), 0x2040, 0x2080);
        let mut dirty = FastSet::default();
        title.write_audit.collect(
            Mode::On,
            writes,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            1,
        );
        assert!(dirty.contains(&0));
        assert!(dirty.contains(&1));
        assert_eq!(title.textures[&0].write_watch.hints, [(16, 32)]);
        assert_eq!(title.textures[&1].write_watch.hints, [(0x40, 0x80)]);

        // Unrelated pool/VA write marks nothing dirty.
        let mut writes = Writes::default();
        writes.push(Some(9), 0x10_0000, 0x10_1000);
        writes.push(None, memory.as_ptr() as usize + 0x10_0000, memory.as_ptr() as usize + 0x10_1000);
        dirty.clear();
        title.write_audit.collect(
            Mode::On,
            writes,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            2,
        );
        assert!(dirty.is_empty());

        // Pool origin update via note_pool_origin is immediately visible.
        title.textures.get_mut(&0).unwrap().pool_origin = Some((11, 0x3000));
        let size0 = title.textures[&0].info.size;
        title.write_audit.note_pool_origin(0, Some((11, 0x3000)), size0);
        let mut writes = Writes::default();
        writes.push(Some(11), 0x3010, 0x3020);
        dirty.clear();
        title.write_audit.collect(
            Mode::On,
            writes,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            3,
        );
        assert!(dirty.contains(&0));
        assert!(!dirty.contains(&1));
    }

    #[test]
    fn blank_mode_dirties_only_blank_partial_or_unuploaded() {
        let memory = [0x42; 256];
        let memory_b = [0x24; 256];
        let memory_c = [0x11; 256];
        let memory_ok = [0x55; 256];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 4);
        {
            let t0 = title.textures.get_mut(&0).unwrap();
            t0.blank = true;
            t0.hot_until = 0;
        }
        {
            let t1 = title.textures.get_mut(&1).unwrap();
            t1.info.memory = memory_b.as_ptr();
            t1.partial = true;
            t1.hot_until = 0;
        }
        {
            let t2 = title.textures.get_mut(&2).unwrap();
            t2.info.memory = memory_c.as_ptr();
            t2.uploads = 0;
            t2.hot_until = 0;
        }
        {
            // Already-uploaded, non-blank, non-partial: must stay clean under Blank.
            let t3 = title.textures.get_mut(&3).unwrap();
            t3.info.memory = memory_ok.as_ptr();
            t3.blank = false;
            t3.partial = false;
            t3.uploads = 2;
            t3.hot_until = 0;
        }

        let mut writes = Writes::default();
        writes.push(None, memory.as_ptr() as usize, memory.as_ptr() as usize + 16);
        writes.push(None, memory_b.as_ptr() as usize, memory_b.as_ptr() as usize + 16);
        writes.push(None, memory_c.as_ptr() as usize, memory_c.as_ptr() as usize + 16);
        writes.push(None, memory_ok.as_ptr() as usize, memory_ok.as_ptr() as usize + 16);
        let mut dirty = FastSet::default();
        title.hot_keys.clear();
        title.write_audit.collect(
            Mode::Blank,
            writes,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            1,
        );
        assert!(dirty.contains(&0));
        assert!(dirty.contains(&1));
        assert!(dirty.contains(&2));
        assert!(!dirty.contains(&3));
        assert!(title.hot_keys.contains(&0));
        assert!(title.hot_keys.contains(&1));
        assert!(title.hot_keys.contains(&2));
        assert!(!title.hot_keys.contains(&3));
        assert!(title.textures[&0].hot_until > 1);
        assert!(with_test_mode(Mode::Blank, || {
            !TextureState::wants_cpu_path(&title.textures[&0])
                && !TextureState::wants_baseline(&title.textures[&0])
                && Snapshot::new(&title.textures[&0]).is_none()
        }));

        // Under Hot: already-uploaded texture (3) stays out of on-lock `dirty` and routes to off-lock `hot_keys`.
        title.textures.get_mut(&3).unwrap().sampled_sees_writes = true;
        let mut writes2 = Writes::default();
        writes2.push(None, memory_ok.as_ptr() as usize, memory_ok.as_ptr() as usize + 16);
        dirty.clear();
        title.hot_keys.clear();
        title.write_audit.collect(
            Mode::Hot,
            writes2,
            &mut title.textures,
            &mut dirty,
            &mut title.hot_keys,
            2,
        );
        assert!(!dirty.contains(&3), "Hot must not stall TITLE with on-lock dirty hash for already-uploaded textures");
        assert!(title.hot_keys.contains(&3), "Hot must queue already-uploaded write for off-lock whole probe");
        assert!(!title.textures[&3].sampled_sees_writes, "Hot must force whole-hash probe on next ProbeWorker round");
        assert!(with_test_mode(Mode::Hot, || {
            !TextureState::wants_cpu_path(&title.textures[&3])
                && !TextureState::wants_baseline(&title.textures[&3])
                && Snapshot::new(&title.textures[&3]).is_none()
        }));
    }

    #[test]
    fn remapped_ranges_hint_dirty_on_and_hot_keys_hot_skipping_unmapped() {
        use crate::native::memory::{PoolInfo, PoolObserver};

        let memory = [0x42; 256];
        let memory_b = [0x24; 256];
        let memory_far = [0x11; 256];
        let mut title = super::super::offlock_probe_tests::fixture(&memory, 3);
        {
            let t1 = title.textures.get_mut(&1).unwrap();
            t1.info.memory = memory_b.as_ptr();
        }
        {
            let t2 = title.textures.get_mut(&2).unwrap();
            t2.info.memory = memory_far.as_ptr();
        }

        let pools = title.host.memory();
        let pool_bytes = vec![0u8; 1024];
        let info = PoolInfo {
            id: 42,
            base: pool_bytes.as_ptr() as usize,
            len: pool_bytes.len(),
            memory_entry: None,
        };
        pools.pool_created(&info);
        let base0 = memory.as_ptr() as usize;
        let base1 = memory_b.as_ptr() as usize;
        let base2 = memory_far.as_ptr() as usize;
        // Only textures 0 and 2 are mapped; 1 overlaps the remap range but stays unmapped-only.
        pools.mapped(base0, 256, &info, 0);
        pools.mapped(base2, 256, &info, 512);

        let ranges = [(base0 + 16, base0 + 48), (base1 + 8, base1 + 24)];

        with_test_mode(Mode::On, || {
            title.hot_keys.clear();
            title.write_audit.remapped_dirty.clear();
            title.textures.get_mut(&0).unwrap().write_watch.hints.clear();
            title.write_audit.note_remapped_ranges(
                &ranges,
                &pools,
                &mut title.textures,
                &mut title.hot_keys,
                1,
            );
            assert!(title.write_audit.remapped_dirty.contains(&0));
            assert!(!title.write_audit.remapped_dirty.contains(&1), "unmapped-only must be ignored");
            assert!(!title.write_audit.remapped_dirty.contains(&2), "non-overlapping mapped must be ignored");
            assert_eq!(title.textures[&0].write_watch.hints, [(16, 48)]);
            assert!(title.textures[&1].write_watch.hints.is_empty());
            assert!(title.textures[&2].write_watch.hints.is_empty());
        });

        with_test_mode(Mode::Hot, || {
            title.hot_keys.clear();
            title.write_audit.remapped_dirty.clear();
            {
                let t0 = title.textures.get_mut(&0).unwrap();
                t0.blank = false;
                t0.partial = false;
                t0.uploads = 3;
                t0.hot_until = 0;
                t0.sampled_sees_writes = true;
                t0.write_watch.hints.clear();
            }
            title.write_audit.note_remapped_ranges(
                &ranges,
                &pools,
                &mut title.textures,
                &mut title.hot_keys,
                2,
            );
            assert!(
                !title.write_audit.remapped_dirty.contains(&0),
                "Hot must not on-lock dirty already-uploaded remaps"
            );
            assert!(title.hot_keys.contains(&0));
            assert!(!title.textures[&0].sampled_sees_writes);
            assert!(title.textures[&0].hot_until > 2);
            assert!(!title.hot_keys.contains(&1));
            assert!(!title.hot_keys.contains(&2));
        });

        with_test_mode(Mode::Hot, || {
            title.hot_keys.clear();
            title.write_audit.remapped_dirty.clear();
            {
                let t0 = title.textures.get_mut(&0).unwrap();
                t0.blank = true;
                t0.partial = false;
                t0.uploads = 0;
                t0.hot_until = 0;
                t0.sampled_sees_writes = true;
            }
            title.write_audit.note_remapped_ranges(
                &[(base0, base0 + 32)],
                &pools,
                &mut title.textures,
                &mut title.hot_keys,
                3,
            );
            assert!(title.write_audit.remapped_dirty.contains(&0));
            assert!(title.hot_keys.contains(&0));
        });

        // Empty / non-overlapping ranges leave state alone.
        with_test_mode(Mode::On, || {
            title.write_audit.remapped_dirty.clear();
            title.textures.get_mut(&0).unwrap().write_watch.hints.clear();
            title.textures.get_mut(&2).unwrap().write_watch.hints.clear();
            title.write_audit.note_remapped_ranges(
                &[],
                &pools,
                &mut title.textures,
                &mut title.hot_keys,
                4,
            );
            title.write_audit.note_remapped_ranges(
                &[(base2 + 0x10_0000, base2 + 0x10_0100)],
                &pools,
                &mut title.textures,
                &mut title.hot_keys,
                4,
            );
            assert!(title.write_audit.remapped_dirty.is_empty());
            assert!(title.textures[&0].write_watch.hints.is_empty());
            assert!(title.textures[&2].write_watch.hints.is_empty());
        });
    }
}
