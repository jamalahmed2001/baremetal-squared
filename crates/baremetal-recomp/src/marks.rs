//! Lift-time contract for view-heap store instrumentation: Marks, matcher, shadow verify.
//!
//! Mechanism only — no GPU host wiring, no image patching in this stage.

use crate::descriptor_sites::{self, Site, SITE_RVAS, known_site_windows};
use crate::image::Image;

/// Bytes in one shader-visible view descriptor (title `vmovups ymm` store).
pub const SLOT_BYTES: u64 = 32;
/// Slots in one chunk: the title's `and r32, 7FE0h` window (32 KiB).
pub const CHUNK_SLOTS: u32 = 1024;
/// Ceiling for a shader-visible view heap (D3D12 tier-2); Marks bitmaps cover this many slots.
pub const MAX_SLOTS: u32 = 1_048_576;
/// Chunks needed for [`MAX_SLOTS`].
pub const MAX_CHUNKS: u32 = MAX_SLOTS / CHUNK_SLOTS;

const SLOT_WORDS: usize = (MAX_SLOTS as usize) / 64;
const CHUNK_WORDS: usize = (MAX_CHUNKS as usize) / 64;

/// What a patched fill-store stub reports: which slots of one view heap changed.
///
/// Layout is fixed for a C stub (`#[repr(C)]`); bitmaps cover [`MAX_SLOTS`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Marks {
    /// Guest VA of the heap's first byte.
    pub heap_first_byte: u64,
    /// Heap size in bytes (multiple of [`SLOT_BYTES`]; slot count = len / 32).
    pub heap_len_bytes: u64,
    /// Bit i set => chunk i has at least one dirty slot (`slot / CHUNK_SLOTS`).
    pub chunks: [u64; CHUNK_WORDS],
    /// Bit i set => slot i was written since the last clear.
    pub slots: [u64; SLOT_WORDS],
}

impl Marks {
    /// Empty Marks for `heap` at `heap_first_byte` of `heap_len_bytes`.
    pub fn new(heap_first_byte: u64, heap_len_bytes: u64) -> Self {
        Self {
            heap_first_byte,
            heap_len_bytes,
            chunks: [0; CHUNK_WORDS],
            slots: [0; SLOT_WORDS],
        }
    }

    /// Slot capacity implied by `heap_len_bytes`, clamped to [`MAX_SLOTS`].
    pub fn slot_count(&self) -> u32 {
        let n = (self.heap_len_bytes / SLOT_BYTES) as u32;
        n.min(MAX_SLOTS)
    }

    /// Record that `slot` changed (also sets its chunk bit). No-op if out of range.
    pub fn mark_slot(&mut self, slot: u32) {
        if slot >= self.slot_count() {
            return;
        }
        self.slots[(slot / 64) as usize] |= 1u64 << (slot % 64);
        let chunk = slot / CHUNK_SLOTS;
        self.chunks[(chunk / 64) as usize] |= 1u64 << (chunk % 64);
    }

    /// Whether `slot` is marked dirty.
    pub fn slot_dirty(&self, slot: u32) -> bool {
        if slot >= MAX_SLOTS {
            return false;
        }
        self.slots[(slot / 64) as usize] & (1u64 << (slot % 64)) != 0
    }

    /// Dirty slot indices in ascending order, within `slot_count`.
    pub fn dirty_slots(&self) -> Vec<u32> {
        let n = self.slot_count();
        let mut out = Vec::new();
        for slot in 0..n {
            if self.slot_dirty(slot) {
                out.push(slot);
            }
        }
        out
    }
}

/// Why [`match_sites`] refused; always names the site RVA. No windows are returned on error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchError {
    pub rva: u32,
    pub reason: &'static str,
}

impl std::fmt::Display for MatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "descriptor site {:#x}: {}", self.rva, self.reason)
    }
}

impl std::error::Error for MatchError {}

/// Validate today's six site windows in `img` byte-for-byte. Fail closed: one bad
/// site yields `Err` naming it and no site list (callers must patch nothing).
pub fn match_sites(img: &Image<'_>) -> Result<[Site; 6], MatchError> {
    let known = known_site_windows();
    debug_assert_eq!(known.len(), 6);
    for &(rva, expect) in known {
        // `Image::bytes` clamps to the section; a short read is truncation, not a mismatch.
        let Some(got) = img.bytes(rva, expect.len()).filter(|b| b.len() == expect.len()) else {
            return Err(MatchError {
                rva,
                reason: "truncated or unmapped window",
            });
        };
        if got != expect {
            return Err(MatchError {
                rva,
                reason: "window bytes do not match today's build",
            });
        }
    }
    let found = descriptor_sites::find(img);
    let mut out: [Option<Site>; 6] = [None, None, None, None, None, None];
    for site in found {
        if let Some(i) = SITE_RVAS.iter().position(|&r| r == site.rva) {
            if site.window.as_slice() != known[i].1 {
                return Err(MatchError {
                    rva: site.rva,
                    reason: "finder window differs from today's bytes",
                });
            }
            out[i] = Some(site);
        }
    }
    let mut sites = [(); 6].map(|_| {
        Site {
            rva: 0,
            file_offset: 0,
            store: 0,
            store_len: 0,
            window: Vec::new(),
        }
    });
    for (i, slot) in out.into_iter().enumerate() {
        let Some(site) = slot else {
            return Err(MatchError {
                rva: SITE_RVAS[i],
                reason: "site not found by correlated scan",
            });
        };
        sites[i] = site;
    }
    Ok(sites)
}

/// Shadow-verify: Marks vs the same frame's full-scan dirty slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyReport {
    /// Slots the full scan marked dirty that Marks missed.
    pub missed: u32,
    /// Slots Marks reported that the full scan did not.
    pub invented: u32,
}

impl VerifyReport {
    /// Exact agreement: no misses and no inventions.
    pub fn agree(&self) -> bool {
        self.missed == 0 && self.invented == 0
    }
}

/// Compare `marks` to `scan_dirty` (slot indices from a full heap scan of the same frame).
pub fn verify(marks: &Marks, scan_dirty: &[u32]) -> VerifyReport {
    let n = marks.slot_count();
    let mut scan_bits = vec![0u64; SLOT_WORDS];
    for &slot in scan_dirty {
        if slot < n {
            scan_bits[(slot / 64) as usize] |= 1u64 << (slot % 64);
        }
    }
    let words = (n as usize).div_ceil(64).min(SLOT_WORDS);
    let mut missed = 0u32;
    let mut invented = 0u32;
    for w in 0..words {
        let m = marks.slots[w];
        let s = scan_bits[w];
        let last = if w + 1 == words && n % 64 != 0 {
            (1u64 << (n % 64)) - 1
        } else {
            u64::MAX
        };
        missed += (s & !m & last).count_ones();
        invented += (m & !s & last).count_ones();
    }
    VerifyReport { missed, invented }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Image;

    /// Minimal PE32+ with one executable section at `text_rva` holding `text`.
    fn pe_with_text(text_rva: u32, text: &[u8]) -> Vec<u8> {
        let raw_off = 0x400u32;
        let raw_size = (text.len() as u32).next_multiple_of(0x200).max(0x200);
        let mut d = vec![0u8; raw_off as usize];
        d[0..2].copy_from_slice(b"MZ");
        d[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        d[0x80..0x84].copy_from_slice(b"PE\0\0");
        d[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        d[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        d[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        d[0x96..0x98].copy_from_slice(&0x22u16.to_le_bytes());
        let opt = 0x98;
        d[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        d[opt + 16..opt + 20].copy_from_slice(&raw_size.to_le_bytes());
        d[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
        d[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        d[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        d[opt + 56..opt + 60].copy_from_slice(&(text_rva + raw_size + 0x1000).to_le_bytes());
        d[opt + 60..opt + 64].copy_from_slice(&raw_off.to_le_bytes());
        d[opt + 92..opt + 94].copy_from_slice(&0x3u16.to_le_bytes());
        d[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        let sec = opt + 240;
        d[sec..sec + 5].copy_from_slice(b".text");
        d[sec + 8..sec + 12].copy_from_slice(&raw_size.to_le_bytes());
        d[sec + 12..sec + 16].copy_from_slice(&text_rva.to_le_bytes());
        d[sec + 16..sec + 20].copy_from_slice(&raw_size.to_le_bytes());
        d[sec + 20..sec + 24].copy_from_slice(&raw_off.to_le_bytes());
        d[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        d.resize(raw_off as usize + raw_size as usize, 0);
        d[raw_off as usize..raw_off as usize + text.len()].copy_from_slice(text);
        d
    }

    fn pe_with_six_windows() -> Vec<u8> {
        let text_rva = 0x4d9f000u32;
        let span = 0x4eecb00 - text_rva;
        let mut text = vec![0xccu8; span as usize];
        for &(rva, bytes) in known_site_windows() {
            let off = (rva - text_rva) as usize;
            text[off..off + bytes.len()].copy_from_slice(bytes);
        }
        pe_with_text(text_rva, &text)
    }

    #[test]
    fn marks_repr_c_size_and_offsets() {
        assert_eq!(std::mem::align_of::<Marks>(), 8);
        assert_eq!(
            std::mem::size_of::<Marks>(),
            8 + 8 + CHUNK_WORDS * 8 + SLOT_WORDS * 8
        );
        assert_eq!(std::mem::offset_of!(Marks, heap_first_byte), 0);
        assert_eq!(std::mem::offset_of!(Marks, heap_len_bytes), 8);
        assert_eq!(std::mem::offset_of!(Marks, chunks), 16);
        assert_eq!(std::mem::offset_of!(Marks, slots), 16 + CHUNK_WORDS * 8);
        assert_eq!(CHUNK_WORDS, 16);
        assert_eq!(SLOT_WORDS, 16_384);
    }

    #[test]
    fn match_sites_finds_six_windows_with_todays_bytes() {
        let pe = pe_with_six_windows();
        let img = Image::parse(&pe).unwrap();
        let sites = match_sites(&img).expect("six sites");
        for (i, &(rva, bytes)) in known_site_windows().iter().enumerate() {
            assert_eq!(sites[i].rva, rva);
            assert_eq!(sites[i].window, bytes);
            assert_eq!(sites[i].file_offset, img.info.rva_to_file_offset(rva).unwrap());
        }
    }

    #[test]
    fn one_byte_change_is_refused_with_named_site() {
        let mut pe = pe_with_six_windows();
        let img = Image::parse(&pe).unwrap();
        let ok = match_sites(&img).unwrap();
        // Flip one byte inside the first window's store (keeps `and` shape so find may still hit).
        let rva = ok[0].rva;
        let file = ok[0].file_offset as usize;
        let at = file + ok[0].store;
        pe[at] ^= 0x01;
        let img = Image::parse(&pe).unwrap();
        let err = match_sites(&img).unwrap_err();
        assert_eq!(err.rva, rva);
        assert!(err.to_string().contains(&format!("{rva:#x}")));
    }

    #[test]
    fn truncated_window_is_refused() {
        // Exact raw size (no alignment pad) ending mid last window.
        let text_rva = 0x4d9f000u32;
        let last = known_site_windows()[5];
        let span = (last.0 - text_rva) as usize + 8;
        let mut text = vec![0xccu8; span];
        for &(rva, bytes) in known_site_windows() {
            let off = (rva - text_rva) as usize;
            let n = (text.len() - off).min(bytes.len());
            text[off..off + n].copy_from_slice(&bytes[..n]);
        }
        let raw_off = 0x400u32;
        let raw_size = text.len() as u32;
        let mut d = pe_with_text(text_rva, &text);
        // Shrink the section's raw size and file so the last window cannot be read whole.
        let sec = 0x98 + 240;
        d[sec + 8..sec + 12].copy_from_slice(&raw_size.to_le_bytes());
        d[sec + 16..sec + 20].copy_from_slice(&raw_size.to_le_bytes());
        d.truncate(raw_off as usize + raw_size as usize);
        let img = Image::parse(&d).unwrap();
        let err = match_sites(&img).unwrap_err();
        assert_eq!(err.rva, last.0);
        assert_eq!(err.reason, "truncated or unmapped window");
    }

    #[test]
    fn verify_reports_one_slot_mismatch() {
        let mut marks = Marks::new(0x1000_0000, 64 * SLOT_BYTES);
        marks.mark_slot(3);
        marks.mark_slot(7);
        // Scan agrees on 3, misses nothing invented for 7, but has 5 instead of matching fully:
        // marks={3,7}, scan={3,5} => missed 5, invented 7.
        let report = verify(&marks, &[3, 5]);
        assert_eq!(report.missed, 1);
        assert_eq!(report.invented, 1);
        assert!(!report.agree());
        let agree = verify(&marks, &[3, 7]);
        assert_eq!(agree, VerifyReport { missed: 0, invented: 0 });
        assert!(agree.agree());
    }
}
