//! View-heap Marks: matcher, host-owned note stub, shadow verify, separate lift prep.
//!
//! # Lift ↔ host contract (one place)
//! Chain: lift store sites → `baremetal_marks_note_store` (`marks_stub.c`) → host
//! `baremetal_marks_note` (`note_written.rs`) → `ViewHeapMarks` → `MarksSubmission`.
//! Severed hop (fixed in note_written): the host never exported `baremetal_marks_note`,
//! so the stub's weak import no-oped (0 notes with or without the stub seeded).
//! Heap bounds live on the host via `install_view_heap`, not in the call. Lift without
//! marks stays fail-closed to the full scan. Operator re-lift:
//! `prepare_marks_lift_dir(<src>/lift-1080p-rs67-m3pgo, <dst>/lift-1080p-rs67-m3pgo-marks)`
//! then `tools/macos/lift-all.sh` (sees `marks_stub.c`, sets `BAREMETAL_MARKS_LIFT=1`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::descriptor_sites::{self, Site, SiteDest, SITE_RVAS, known_site_windows};
use crate::image::Image;

static LIFT_EMIT: AtomicU8 = AtomicU8::new(0);

/// Bytes in one shader-visible view descriptor (title `vmovups ymm` store).
pub const SLOT_BYTES: u64 = 32;
/// Slots in one chunk: the title's `and r32, 7FE0h` window (32 KiB).
pub const CHUNK_SLOTS: u32 = 1024;
/// Ceiling for a shader-visible view heap (D3D12 tier-2); Marks bitmaps cover this many slots.
pub const MAX_SLOTS: u32 = 1_048_576;
/// Chunks needed for [`MAX_SLOTS`].
pub const MAX_CHUNKS: u32 = MAX_SLOTS / CHUNK_SLOTS;
/// Default separate lift folder name for a Marks-instrumented rebuild.
pub const MARKS_LIFT_DIR_NAME: &str = "lift-1080p-rs67-m3pgo-marks";
/// Untouched quality lift this Marks lift is cloned from.
pub const SOURCE_LIFT_DIR_NAME: &str = "lift-1080p-rs67-m3pgo";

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

    /// Clear slot/chunk bits; keeps heap identity so the next store can reuse it.
    pub fn clear_bits(&mut self) {
        self.chunks = [0; CHUNK_WORDS];
        self.slots = [0; SLOT_WORDS];
    }
}

/// Store+mark stub: heap identity + slot/chunk. False → keep the full scan.
#[inline]
pub fn note_store(marks: &mut Marks, heap_first_byte: u64, heap_len_bytes: u64, dest: u64) -> bool {
    if heap_len_bytes == 0 || heap_len_bytes % SLOT_BYTES != 0 {
        return false;
    }
    if dest < heap_first_byte || dest >= heap_first_byte.saturating_add(heap_len_bytes) {
        return false;
    }
    let off = dest - heap_first_byte;
    if off % SLOT_BYTES != 0 {
        return false;
    }
    let slot = (off / SLOT_BYTES) as u32;
    if slot >= MAX_SLOTS || slot >= (heap_len_bytes / SLOT_BYTES) as u32 {
        return false;
    }
    marks.heap_first_byte = heap_first_byte;
    marks.heap_len_bytes = heap_len_bytes;
    marks.mark_slot(slot);
    true
}

/// Fail closed: wrong heap identity → `None` (fall back to the full scan).
pub fn decode_for_heap(marks: &Marks, heap_first_byte: u64, heap_len_bytes: u64) -> Option<&Marks> {
    if marks.heap_len_bytes == 0
        || marks.heap_len_bytes % SLOT_BYTES != 0
        || marks.heap_first_byte != heap_first_byte
        || marks.heap_len_bytes != heap_len_bytes
    {
        return None;
    }
    Some(marks)
}

/// C stub linked into a Marks lift (`marks_stub.c`). See module contract above.
pub const MARKS_STUB_C: &str = r#"/* baremetal_recomp::marks — host owns Marks; lift only reports dest.
 * Host exports: int baremetal_marks_note(uint64_t dest);
 * Lift calls baremetal_marks_note_store via dynamic_lookup; weak host import fails closed.
 */
#include <stdint.h>
extern int baremetal_marks_note(uint64_t dest) __attribute__((weak_import));
int baremetal_marks_note_store(uint64_t dest) {
  if (&baremetal_marks_note == (int (*)(uint64_t))0) return 0;
  return baremetal_marks_note(dest);
}
"#;

/// `BAREMETAL_MARKS_LIFT=1`: emit note calls at the six view-heap stores (off by default).
pub fn lift_emit_enabled() -> bool {
    match LIFT_EMIT.load(Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("BAREMETAL_MARKS_LIFT").is_ok_and(|v| v == "1"),
    }
}

/// Override [`lift_emit_enabled`] for tests (1=off, 2=on).
pub fn set_lift_emit(on: bool) {
    LIFT_EMIT.store(if on { 2 } else { 1 }, Relaxed);
}

/// Whether `store_rva` is one of today's six Marks store sites.
pub fn is_marks_store_rva(store_rva: u32) -> bool {
    known_site_destinations_store_rvas().contains(&store_rva)
}

fn known_site_destinations_store_rvas() -> [u32; 6] {
    let d = descriptor_sites::known_site_destinations();
    [d[0].store_rva, d[1].store_rva, d[2].store_rva, d[3].store_rva, d[4].store_rva, d[5].store_rva]
}

/// C statement that records `addr_expr` (a `(u8*)…` store destination) with the host.
pub fn emit_note_call(addr_expr: &str) -> String {
    format!(
        "{{ extern int baremetal_marks_note_store(uint64_t); (void)baremetal_marks_note_store((u64)({addr_expr})); }}"
    )
}

/// Site list used when emitting; same as [`descriptor_sites::known_site_destinations`].
pub fn emit_sites() -> &'static [SiteDest] {
    descriptor_sites::known_site_destinations()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiftMarksError {
    pub reason: &'static str,
}

impl std::fmt::Display for LiftMarksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "marks lift: {}", self.reason)
    }
}

impl std::error::Error for LiftMarksError {}

/// Clone `src_lift` → `dst_lift` and write Marks artifacts; never modifies `src_lift`.
pub fn prepare_marks_lift_dir(src_lift: &Path, dst_lift: &Path) -> Result<PathBuf, LiftMarksError> {
    if !src_lift.exists() {
        return Err(LiftMarksError {
            reason: "source lift directory missing",
        });
    }
    if !src_lift.is_dir() {
        return Err(LiftMarksError {
            reason: "source lift path is not a directory",
        });
    }
    let src = src_lift.canonicalize().map_err(|_| LiftMarksError {
        reason: "source lift path cannot be resolved",
    })?;
    if let Ok(dst) = dst_lift.canonicalize() {
        if dst == src {
            return Err(LiftMarksError {
                reason: "destination must differ from the untouched source lift",
            });
        }
    }
    if dst_lift.exists() {
        // Only refresh Marks artifacts inside an existing separate dir; never touch src.
        let marker = dst_lift.join("marks_stub.c");
        std::fs::write(&marker, MARKS_STUB_C).map_err(|_| LiftMarksError {
            reason: "could not write marks_stub.c into existing destination",
        })?;
        write_site_map(dst_lift)?;
        return Ok(dst_lift.to_path_buf());
    }
    std::fs::create_dir_all(dst_lift).map_err(|_| LiftMarksError {
        reason: "could not create destination lift directory",
    })?;
    copy_dir_recursive(&src, dst_lift).map_err(|_| LiftMarksError {
        reason: "could not copy source lift into destination",
    })?;
    std::fs::write(dst_lift.join("marks_stub.c"), MARKS_STUB_C).map_err(|_| LiftMarksError {
        reason: "could not write marks_stub.c",
    })?;
    write_site_map(dst_lift)?;
    Ok(dst_lift.to_path_buf())
}

fn write_site_map(dir: &Path) -> Result<(), LiftMarksError> {
    let mut text = String::from("# Marks view-heap store sites (rva store_rva base index disp)\n");
    for site in descriptor_sites::known_site_destinations() {
        use std::fmt::Write as _;
        let _ = writeln!(
            text,
            "{:#x} {:#x} {} {} {}",
            site.rva, site.store_rva, site.base, site.index, site.disp
        );
    }
    std::fs::write(dir.join("marks.sites"), text).map_err(|_| LiftMarksError {
        reason: "could not write marks.sites",
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            std::fs::create_dir_all(&to)?;
            copy_dir_recursive(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Marks active + full scan still running; Err is a loud mismatch (scan kept).
pub fn shadow_verify_gate(marks: &Marks, scan_dirty: &[u32]) -> Result<VerifyReport, String> {
    let report = verify(marks, scan_dirty);
    if report.agree() {
        return Ok(report);
    }
    Err(format!(
        "MARKS SHADOW-VERIFY MISMATCH: missed={} invented={} (full scan kept; Marks not trusted this frame)",
        report.missed, report.invented
    ))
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
        // marks={3,7}, scan={3,5} => missed 5, invented 7.
        let report = verify(&marks, &[3, 5]);
        assert_eq!(report.missed, 1);
        assert_eq!(report.invented, 1);
        assert!(!report.agree());
        let agree = verify(&marks, &[3, 7]);
        assert_eq!(agree, VerifyReport { missed: 0, invented: 0 });
        assert!(agree.agree());
    }

    #[test]
    fn stub_writes_expected_marks_for_synthetic_store() {
        let heap = 0x2000_0000u64;
        let len = 128 * SLOT_BYTES;
        let mut marks = Marks::new(0, 0);
        assert!(note_store(&mut marks, heap, len, heap + 5 * SLOT_BYTES));
        assert_eq!(marks.heap_first_byte, heap);
        assert_eq!(marks.heap_len_bytes, len);
        assert!(marks.slot_dirty(5));
        assert!(!marks.slot_dirty(4));
        assert_eq!(marks.dirty_slots(), vec![5]);
        // Misaligned / out of range refuse and leave prior bits alone.
        assert!(!note_store(&mut marks, heap, len, heap + 5 * SLOT_BYTES + 1));
        assert!(!note_store(&mut marks, heap, len, heap + len));
        assert_eq!(marks.dirty_slots(), vec![5]);
        assert!(decode_for_heap(&marks, heap, len).is_some());
        assert!(decode_for_heap(&marks, heap + 1, len).is_none());
    }

    #[test]
    fn shadow_verify_gate_reports_deliberate_one_slot_difference() {
        let mut marks = Marks::new(0x1000_0000, 32 * SLOT_BYTES);
        marks.mark_slot(1);
        marks.mark_slot(2);
        let err = shadow_verify_gate(&marks, &[1, 3]).unwrap_err();
        assert!(err.contains("MARKS SHADOW-VERIFY MISMATCH"));
        assert!(err.contains("missed=1"));
        assert!(err.contains("invented=1"));
        assert!(shadow_verify_gate(&marks, &[1, 2]).is_ok());
    }

    #[test]
    fn prepare_marks_lift_dir_leaves_source_byte_for_byte() {
        let tmp = std::env::temp_dir().join(format!(
            "bm-marks-lift-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let src = tmp.join(SOURCE_LIFT_DIR_NAME);
        let dst = tmp.join(MARKS_LIFT_DIR_NAME);
        std::fs::create_dir_all(src.join("rt")).unwrap();
        std::fs::write(src.join("rt").join("sentinel.txt"), b"untouched-source").unwrap();
        let before = std::fs::read(src.join("rt").join("sentinel.txt")).unwrap();
        prepare_marks_lift_dir(&src, &dst).expect("prepare");
        assert_eq!(std::fs::read(src.join("rt").join("sentinel.txt")).unwrap(), before);
        assert_eq!(
            std::fs::read(dst.join("rt").join("sentinel.txt")).unwrap(),
            before
        );
        let stub = std::fs::read_to_string(dst.join("marks_stub.c")).unwrap();
        assert!(stub.contains("baremetal_marks_note_store"));
        assert!(stub.contains("weak_import"));
        assert!(
            !stub.contains("Marks *"),
            "lift must not own a Marks instance"
        );
        let sites = std::fs::read_to_string(dst.join("marks.sites")).unwrap();
        assert!(sites.contains("0x4d9f04f"));
        assert!(sites.contains("0x4d9f059"));
        assert_eq!(
            prepare_marks_lift_dir(&src, &src).unwrap_err().reason,
            "destination must differ from the untouched source lift"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn marks_stub_c_compiles_without_host_symbol() {
        let tmp = std::env::temp_dir().join(format!(
            "bm-marks-stub-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let src = tmp.join("marks_stub.c");
        std::fs::write(&src, MARKS_STUB_C).unwrap();
        let obj = tmp.join("marks_stub.o");
        let st = std::process::Command::new("clang")
            .args(["-arch", "arm64", "-c", "-o"])
            .arg(&obj)
            .arg(&src)
            .status()
            .expect("clang");
        assert!(st.success(), "marks_stub.c must compile alone");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn emit_note_call_names_store_helper_only() {
        let s = emit_note_call("(u8*)(r1 + r6*1 + (u64)(s64)0ll)");
        assert!(s.contains("baremetal_marks_note_store"));
        assert!(!s.contains("heap_first"));
        assert!(!s.contains("Marks"));
    }

    /// Emitter must call the lift stub (not the host symbol) with only the dest addr.
    #[test]
    fn markslift_emit_note_call_is_store_helper_only() {
        let s = emit_note_call("(u8*)(r1 + r6*1 + (u64)(s64)0ll)");
        assert!(
            s.contains("baremetal_marks_note_store((u64)("),
            "must emit a real call: {s}"
        );
        assert!(
            !s.contains("baremetal_marks_note("),
            "lift must not call the host symbol directly: {s}"
        );
        assert!(!s.contains("heap_first"));
        assert!(!s.contains("Marks"));
    }

    /// Stub linked by lift-all must weak-import the host note (severed hop if missing).
    #[test]
    fn markslift_stub_weak_imports_host_note() {
        assert!(MARKS_STUB_C.contains("baremetal_marks_note_store"));
        assert!(MARKS_STUB_C.contains("baremetal_marks_note"));
        assert!(MARKS_STUB_C.contains("weak_import"));
        assert!(
            !MARKS_STUB_C.contains("Marks *"),
            "lift must not own a Marks instance"
        );
    }

    /// `vmovups [rcx+rsi], ymm0; ret` — same encoding as today's first graphics site store.
    fn vmovups_rcx_rsi_ret() -> Vec<u8> {
        vec![0xc5, 0xfc, 0x11, 0x04, 0x31, 0xc3]
    }

    fn lift_bytes_at(base: u64, rva: u32, bytes: &[u8]) -> String {
        use crate::lift::{Ctx, FuncIn, lift_function};
        use iced_x86::{Decoder, DecoderOptions, Instruction};
        let at = base + rva as u64;
        let ins: Vec<Instruction> =
            Decoder::with_ip(64, bytes, at, DecoderOptions::NONE).iter().collect();
        let is_func = move |va: u64| va == at;
        let ctx = Ctx {
            image_base: base,
            is_func: &is_func,
            is_ro_data: None,
        };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: Default::default(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        };
        lift_function(&ctx, &f).expect("lift")
    }

    #[test]
    fn emit_note_present_at_matched_sites_absent_elsewhere() {
        let base = 0x1_4000_0000u64;
        let bytes = vmovups_rcx_rsi_ret();
        let sites = descriptor_sites::known_site_destinations();
        set_lift_emit(true);
        for site in sites {
            let c = lift_bytes_at(base, site.store_rva, &bytes);
            assert!(
                c.contains("baremetal_marks_note_store"),
                "site {:#x} must emit note: {c}",
                site.store_rva
            );
            assert!(
                c.contains("(u64)("),
                "site {:#x} must pass dest addr: {c}",
                site.store_rva
            );
        }
        // Same bytes at a non-site RVA: no note.
        let other = sites[0].store_rva ^ 0x1110;
        assert!(!is_marks_store_rva(other));
        let c = lift_bytes_at(base, other, &bytes);
        assert!(
            !c.contains("baremetal_marks_note"),
            "non-site must not emit note: {c}"
        );
        set_lift_emit(false);
        let c = lift_bytes_at(base, sites[0].store_rva, &bytes);
        assert!(
            !c.contains("baremetal_marks_note"),
            "emit off must match today's path: {c}"
        );
    }

    /// All six view-heap stores must emit a note call when Marks lift emit is on.
    #[test]
    fn markslift_six_sites_emit_note_store_when_enabled() {
        let base = 0x1_4000_0000u64;
        let bytes = vmovups_rcx_rsi_ret();
        let sites = emit_sites();
        assert_eq!(sites.len(), 6, "today's Marks sites are exactly six");
        set_lift_emit(true);
        let mut emitted = 0usize;
        for site in sites {
            assert!(is_marks_store_rva(site.store_rva));
            let c = lift_bytes_at(base, site.store_rva, &bytes);
            assert!(
                c.contains("baremetal_marks_note_store((u64)("),
                "site {:#x} must emit note call: {c}",
                site.store_rva
            );
            emitted += 1;
        }
        assert_eq!(emitted, 6);
        // Non-site / emit-off stay today's path (no note).
        let other = sites[0].store_rva ^ 0x1110;
        assert!(!lift_bytes_at(base, other, &bytes).contains("baremetal_marks_note"));
        set_lift_emit(false);
        assert!(!lift_bytes_at(base, sites[0].store_rva, &bytes).contains("baremetal_marks_note"));
    }

    /// prepare_marks_lift_dir must seed marks_stub.c so lift-all.sh enables emission.
    #[test]
    fn markslift_prepare_seeds_stub_for_lift_all() {
        let tmp = std::env::temp_dir().join(format!(
            "bm-markslift-prep-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let src = tmp.join("src-lift");
        let dst = tmp.join("dst-lift-marks");
        std::fs::create_dir_all(src.join("rt")).unwrap();
        std::fs::write(src.join("rt").join("x.txt"), b"src").unwrap();
        prepare_marks_lift_dir(&src, &dst).expect("prepare");
        let stub = std::fs::read_to_string(dst.join("marks_stub.c")).unwrap();
        assert_eq!(stub, MARKS_STUB_C);
        assert!(dst.join("marks.sites").is_file());
        // Refresh path must rewrite stub even when dst already exists.
        std::fs::write(dst.join("marks_stub.c"), b"stale").unwrap();
        prepare_marks_lift_dir(&src, &dst).expect("refresh");
        assert_eq!(
            std::fs::read_to_string(dst.join("marks_stub.c")).unwrap(),
            MARKS_STUB_C
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
