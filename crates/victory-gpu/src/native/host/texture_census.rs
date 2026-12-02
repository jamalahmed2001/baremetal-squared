//! Live texture names used by the residency budget census (`VICTORY_TEXTURE_CENSUS_CACHE`).

use super::*;

impl<B: DescriptorBackend> NativeHost<B> {
    /// Same as [`Self::resources_named`], with an explicit placed-key cache switch for tests.
    pub(crate) fn resources_named_with_cache<'a>(
        lists: impl Iterator<Item = &'a NativeList<B>>,
        cache: bool,
    ) -> std::collections::HashSet<usize>
    where
        B: 'a,
    {
        #[cfg(target_os = "macos")]
        let _timer = Timer::new(Metric::TextureCensus);
        let mut tables = Vec::new();
        for cmd in lists.flat_map(|l| &l.cmds) {
            let (root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else {
                    continue;
                };
                if h.kind == HeapKind::Resource {
                    let span = Self::table_span(h, slot, *at, binding);
                    if !span.is_empty() {
                        tables.push((h.start, span.start, span.end));
                    }
                }
            }
        }
        tables.sort_unstable();
        tables.dedup();
        let mut named = std::collections::HashSet::new();
        let mut records = Vec::new();
        let mut views = None;
        let step = Self::step(HeapKind::Resource) as usize;
        let mut scan = |heap: u64, start: usize, end: usize| {
            records.resize((end - start) * step, 0);
            if !super::super::safe_read((heap + (start * step) as u64) as *const u8, &mut records) {
                return false;
            }
            for record in records.chunks_exact(step).filter(|r| r[..12] != [0; 12]) {
                let record: [u8; 12] = record[..12].try_into().expect("12 bytes");
                let views = views.get_or_insert_with(crate::descriptor::view_records);
                if let Some(key) = views.census_key(record, cache) {
                    named.insert(key);
                }
            }
            true
        };
        let mut first = 0;
        while let Some(&(heap, start, mut end)) = tables.get(first) {
            let mut next = first + 1;
            // Overlapping tables across shaders may have different lengths but name the same
            // entries. Read their union once, falling back to each table if a page is unmapped.
            while let Some(&(next_heap, next_start, next_end)) = tables.get(next) {
                if next_heap != heap || next_start > end {
                    break;
                }
                end = end.max(next_end);
                next += 1;
            }
            if !scan(heap, start, end) && next - first > 1 {
                for &(heap, start, end) in &tables[first..next] {
                    scan(heap, start, end);
                }
            }
            first = next;
        }
        named
    }
}
