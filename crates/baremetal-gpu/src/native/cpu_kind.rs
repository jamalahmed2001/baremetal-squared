//! How the title asked the CPU to map each range of its graphics memory, kept while
//! `BAREMETAL_TEXTURE_BACK` is on (`1`, `water` or `all`; #22). The console gives the CPU cached memory where a title
//! means to read what the GPU writes, and write-combined memory (uncached, slow to read) for the
//! GPU's own data (the GDK reference, features/graphics/graphics-memory-overview.md). So a
//! GPU-written texture in cached memory looked like one the title may read on the CPU. The copy-back
//! names the kind of each texture it copies; it does not tell them apart: the ocean's displacement
//! maps the title reads (#83) are write-combined, as were all 302 an interior run copied.
//!
//! Ranges come from `XMemVirtualAlloc` (its protection: `PAGE_NOCACHE` 0x200, `PAGE_WRITECOMBINE`
//! 0x400, as in the Windows SDK) and from `XMemAlloc`'s graphics allocator (the attributes' memory
//! type, bits 29-32). Physical pages take the kind of the reservation they are mapped into.
//! shortcut: ranges are never forgotten, only replaced by a later one at the same start; a range
//! freed and reused by a later, smaller one can name an old kind. Fine for a diagnostic.
//!
//! `BAREMETAL_TRACE_XMEM_PROTECT=1` keeps them too, with the whole protection the title gave (#23):
//! besides the host's `PAGE_*` bits (0x1ff), write-combining and uncached, it holds the console's
//! `PAGE_GRAPHICS_*` bits, the GPU's access (no access, read-only, read-write, execute, coherent,
//! no-cache; the GDK reference). The host drops them: our GPU side reads through the CPU. The trace
//! logs each `XMemVirtualAlloc` and how much of what the texture scanner watches lies in each
//! protection, to see what knowing them could save: memory the CPU may not write needs no scan or
//! probe, memory the GPU may only read no copy-back. Values are printed raw; which bit is which
//! GPU access is not assumed here.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// The CPU's mapping of a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cached,
    WriteCombined,
    Uncached,
}

impl Kind {
    /// From the protection `XMemVirtualAlloc` was given.
    pub fn from_protect(protect: u32) -> Kind {
        if protect & 0x400 != 0 {
            Kind::WriteCombined
        } else if protect & 0x200 != 0 {
            Kind::Uncached
        } else {
            Kind::Cached
        }
    }

    /// From the memory type in `XMemAlloc`'s attributes (bits 29-32): the write-combined types
    /// are 1, 2, 5, 8 and 12, the uncached one 9 (the GDK reference's `XALLOC_MEMTYPE_*`).
    pub fn from_attributes(attributes: u64) -> Kind {
        match attributes >> 29 & 0xf {
            1 | 2 | 5 | 8 | 12 => Kind::WriteCombined,
            9 => Kind::Uncached,
            _ => Kind::Cached,
        }
    }
}

/// What the title said when it made a range: `XMemVirtualAlloc`'s whole protection, or the memory
/// type of `XMemAlloc`'s attributes (bits 29-32).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Said {
    Protect(u32),
    MemType(u8),
}

impl std::fmt::Display for Said {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Said::Protect(p) => write!(f, "protect={p:#x}"),
            Said::MemType(t) => write!(f, "memtype={t}"),
        }
    }
}

/// `start -> (length, kind, what the title said)`.
static RANGES: Mutex<BTreeMap<u64, (u64, Kind, Said)>> = Mutex::new(BTreeMap::new());

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // The copy-back's modes (`textures::BackMode`), or the protection trace.
    *ON.get_or_init(|| {
        matches!(baremetal_core::switches::TEXTURE_BACK.value().as_str(), "1" | "water" | "all") || trace_on()
    })
}

/// `BAREMETAL_TRACE_XMEM_PROTECT=1` (an empty value or `0` leaves it off).
pub fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_XMEM_PROTECT").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// The title mapped `[addr, addr + len)` for the CPU as `kind`, saying `said`.
pub fn record(addr: u64, len: u64, kind: Kind, said: Said) {
    if len != 0 && on() {
        RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert(addr, (len, kind, said));
    }
}

/// The kind of the nearest range that holds `addr`, if one does.
pub fn of(addr: u64) -> Option<Kind> {
    lookup(&RANGES.lock().unwrap_or_else(|e| e.into_inner()), addr).map(|(k, _)| k)
}

fn lookup(ranges: &BTreeMap<u64, (u64, Kind, Said)>, addr: u64) -> Option<(Kind, Said)> {
    // A commit inside a reservation starts at or after it, so the nearest start that holds the
    // address is the most specific range.
    ranges
        .range(..=addr)
        .rev()
        .find(|(start, (len, _, _))| addr - **start < *len)
        .map(|(_, (_, k, s))| (*k, *s))
}

/// For the trace: how many of `items` (address, bytes) start in a range of each kind of `said`
/// (`None`: in no range), and their bytes, most bytes first.
pub fn split(items: impl IntoIterator<Item = (u64, u64)>) -> Vec<(Option<Said>, usize, u64)> {
    split_in(&RANGES.lock().unwrap_or_else(|e| e.into_inner()), items)
}

fn split_in(ranges: &BTreeMap<u64, (u64, Kind, Said)>, items: impl IntoIterator<Item = (u64, u64)>) -> Vec<(Option<Said>, usize, u64)> {
    let mut by: BTreeMap<Option<Said>, (usize, u64)> = BTreeMap::new();
    for (addr, bytes) in items {
        let e = by.entry(lookup(ranges, addr).map(|(_, s)| s)).or_default();
        e.0 += 1;
        e.1 += bytes;
    }
    let mut out: Vec<_> = by.into_iter().map(|(s, (n, b))| (s, n, b)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    out
}

/// For the trace: the ranges kept, by what the title said: (said, ranges, bytes), most bytes first.
pub fn totals() -> Vec<(Said, usize, u64)> {
    let mut by: BTreeMap<Said, (usize, u64)> = BTreeMap::new();
    for (len, _, said) in RANGES.lock().unwrap_or_else(|e| e.into_inner()).values() {
        let e = by.entry(*said).or_default();
        e.0 += 1;
        e.1 += len;
    }
    let mut out: Vec<_> = by.into_iter().map(|(s, (n, b))| (s, n, b)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    out
}

/// `(said, count, bytes)` rows as one log field: `protect=0x..:<n>x<MiB>MiB, ...`.
pub fn rows<S: std::fmt::Display>(rows: &[(S, usize, u64)]) -> String {
    rows.iter().map(|(s, n, b)| format!("{s}:{n}x{:.1}MiB", *b as f64 / (1 << 20) as f64)).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_from_the_titles_flags() {
        assert_eq!(Kind::from_protect(0x04), Kind::Cached);
        assert_eq!(Kind::from_protect(0x04 | 0x400 | 0x2000), Kind::WriteCombined);
        assert_eq!(Kind::from_protect(0x04 | 0x20000 | 0x2000), Kind::Cached);
        assert_eq!(Kind::from_protect(0x04 | 0x200), Kind::Uncached);
        assert_eq!(Kind::from_attributes(1 << 29 | 128 << 16), Kind::WriteCombined);
        assert_eq!(Kind::from_attributes(3 << 29 | 128 << 16), Kind::Cached);
        assert_eq!(Kind::from_attributes(9 << 29), Kind::Uncached);
    }

    #[test]
    fn the_nearest_range_that_holds_an_address_names_it() {
        let mut r = BTreeMap::new();
        let (wc, c) = (Said::Protect(0x404), Said::Protect(0x4));
        r.insert(0x1000_0000, (0x100_0000, Kind::WriteCombined, wc));
        r.insert(0x1040_0000, (0x1_0000, Kind::Cached, c));
        r.insert(0x2000_0000, (0x1000, Kind::Cached, c));
        let kind = |a| lookup(&r, a).map(|(k, _)| k);
        assert_eq!(kind(0x1000_0000), Some(Kind::WriteCombined));
        assert_eq!(kind(0x1040_8000), Some(Kind::Cached));
        assert_eq!(kind(0x1041_0000), Some(Kind::WriteCombined));
        assert_eq!(kind(0x10ff_ffff), Some(Kind::WriteCombined));
        assert_eq!(kind(0x1100_0000), None);
        assert_eq!(kind(0xfff), None);
    }

    #[test]
    fn the_trace_splits_watched_memory_by_what_the_title_said() {
        let mut r = BTreeMap::new();
        let (gpu_ro, rw) = (Said::Protect(0x4 | 0x400 | 0x2000), Said::Protect(0x4 | 0x400 | 0x20000));
        r.insert(0x1000_0000, (0x100_0000, Kind::WriteCombined, rw));
        r.insert(0x1040_0000, (0x10_0000, Kind::WriteCombined, gpu_ro));
        r.insert(0x3000_0000, (0x1000, Kind::Cached, Said::MemType(3)));
        let rows = split_in(&r, [(0x1000_0000, 0x40_0000), (0x1040_0000, 0x8_0000), (0x1048_0000, 0x1000), (0x3000_0000, 0x100), (0x9000_0000, 0x10)]);
        assert_eq!(
            rows,
            vec![
                (Some(rw), 1, 0x40_0000),
                (Some(gpu_ro), 2, 0x8_1000),
                (Some(Said::MemType(3)), 1, 0x100),
                (None, 1, 0x10),
            ]
        );
        assert_eq!(rows_text(&rows), "protect=0x20404:1x4.0MiB, protect=0x2404:2x0.5MiB, memtype=3:1x0.0MiB, none:1x0.0MiB");
    }

    fn rows_text(split: &[(Option<Said>, usize, u64)]) -> String {
        rows(&split.iter().map(|(s, n, b)| (s.map_or("none".to_string(), |s| s.to_string()), *n, *b)).collect::<Vec<_>>())
    }
}
