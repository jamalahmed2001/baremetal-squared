//! Completed writes are hints. A whole read confirms changed pages before row uploads.
//! Inline CPU stores and GPU shader writes still need the scanner.
use super::*;
use crate::native::content_hash::{self, Hash};
use crate::native::list::Cmd;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

type Span = (usize, usize);
type Pool = Option<usize>; // None denotes title virtual addresses.
const LIMIT: usize = 65_536;
const HASH_CHUNK: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    Check,
    On,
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
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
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
            // The log lost writes. Restore the regular scanner and hot probes for covered copies.
            watch(|w| w.event_covered.clear());
            for (&key, t) in textures.iter_mut() {
                t.write_watch.hints.clear();
                if std::mem::take(&mut t.write_watch.covered) {
                    t.write_watch.missed = true;
                    t.hot_until = serial.wrapping_add(u64::from(HOT));
                    hot.push(key);
                    dirty.insert(key);
                }
            }
        }
        if !writes.ranges.is_empty() {
            for spans in writes.ranges.values_mut() {
                merge(spans);
            }
            // Coarse bounds per pool: skip textures that cannot overlap any write span.
            let bounds: Vec<(Pool, usize, usize)> = writes
                .ranges
                .iter()
                .filter_map(|(&pool, spans)| {
                    let (lo, hi) = spans.first().map(|&(l, h)| (l, h))?;
                    let (lo, hi) = spans.iter().fold((lo, hi), |(a, b), &(l, h)| (a.min(l), b.max(h)));
                    Some((pool, lo, hi))
                })
                .collect();
            let va_bounds = bounds.iter().find(|(p, _, _)| p.is_none()).map(|&(_, lo, hi)| (lo, hi));
            for (&key, t) in textures
                .iter_mut()
                .filter(|(_, t)| !t.kept_from_memory() && !t.gpu_written && !t.info.written_kind())
            {
                let size = t.info.size;
                let base = t.info.memory as usize;
                let end = base.saturating_add(size);
                let mut hints = Vec::new();
                if va_bounds.is_some_and(|(lo, hi)| end > lo && base < hi) {
                    hints.extend(writes.overlap(None, base, size));
                }
                if let Some((id, offset)) = t.pool_origin {
                    let off = offset as usize;
                    let pend = off.saturating_add(size);
                    if bounds.iter().any(|&(pool, lo, hi)| {
                        pool == Some(id) && pend > lo && off < hi
                    }) {
                        hints.extend(writes.overlap(Some(id), off, size));
                    }
                }
                if hints.is_empty() {
                    continue;
                }
                self.matched += 1;
                t.write_watch.hints.extend(hints);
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
        (mode != Mode::Off && !t.gpu_written && !t.info.written_kind()).then(|| Self {
            hints: t.write_watch.hints.clone(),
            pages: t
                .write_watch
                .baseline
                .as_ref()
                .filter(|(hash, _)| Some(*hash) == t.last)
                .map(|(_, pages)| pages.clone()),
            mode,
        })
    }
}

pub(super) struct Comparison {
    pub(super) pages: Option<Arc<[Hash]>>,
    pub(super) covered: bool,
    pub(super) bands: Option<(Vec<Level>, u32)>,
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
                result.bands = detile_bands(job, tiled, &changed);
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
    Some((levels, mips))
}

impl TextureState {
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
}
