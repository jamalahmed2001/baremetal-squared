//! Finished Metal entries in title 32-byte slots (`BAREMETAL_INPLACE_ENTRIES`).
//! Classic VIEW_TAG = not inplace; generation bit31 = sticky fallback (spare 8 B).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use baremetal_backend::guest_descriptor::VIEW_TAG;

pub(crate) const SLOT: usize = 32;
pub(crate) const ENTRY: usize = 24;
const TAG_AT: usize = ENTRY;
/// Sticky “stay on old remirror” flag in the spare generation word (bit 31).
pub(crate) const FALLBACK_BIT: u32 = 1 << 31;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

/// Why a slot was left on the old remirror path (or lost its keep).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fallback {
    /// Typed buffer still pending `materialize_typed_buffers`.
    TypedPending,
    /// `write_typed_buffer` refused (unaligned / failed).
    TypedFailed,
    /// Texture / image view not realized yet (or cleared).
    ImagePending,
    /// Sampler heap (16 B stride) — out of inplace scope.
    Sampler,
    /// Empty / foreign / dead / undecoded record.
    Empty,
    /// Keep table miss after pool re-wrap / memory generation bump.
    Stale,
    /// Catch-all (null capture, non-view tag, etc.).
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Published {
    Buffer,
    Typed,
    Image,
    Null,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match baremetal_core::switches::INPLACE_ENTRIES.value().as_str() {
            "1" => Mode::On,
            "check" => Mode::Check,
            _ => Mode::Off,
        };
        if m != Mode::Off {
            tracing::info!(
                ?m,
                "BAREMETAL_INPLACE_ENTRIES: finished Metal entries in title slots; On uses strided 32→24 remirror"
            );
            install_exit_report();
        }
        m
    })
}

pub(crate) fn wanted() -> bool {
    mode() != Mode::Off
}

pub(crate) fn checking() -> bool {
    mode() == Mode::Check
}

pub(crate) fn on() -> bool {
    mode() == Mode::On
}

static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static PUB_BUFFER: AtomicU64 = AtomicU64::new(0);
static PUB_TYPED: AtomicU64 = AtomicU64::new(0);
static PUB_IMAGE: AtomicU64 = AtomicU64::new(0);
static PUB_NULL: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static FB_TYPED_PENDING: AtomicU64 = AtomicU64::new(0);
static FB_TYPED_FAILED: AtomicU64 = AtomicU64::new(0);
static FB_IMAGE_PENDING: AtomicU64 = AtomicU64::new(0);
static FB_SAMPLER: AtomicU64 = AtomicU64::new(0);
static FB_EMPTY: AtomicU64 = AtomicU64::new(0);
static FB_STALE: AtomicU64 = AtomicU64::new(0);
static FB_OTHER: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
static STRIDED: AtomicU64 = AtomicU64::new(0);
static EXIT_INSTALLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn published() -> u64 {
    PUBLISHED.load(Relaxed)
}
pub(crate) fn fallback() -> u64 {
    FALLBACK.load(Relaxed)
}
pub(crate) fn compared() -> u64 {
    COMPARED.load(Relaxed)
}
pub(crate) fn differences() -> u64 {
    DIFFERENCES.load(Relaxed)
}
pub(crate) fn strided() -> u64 {
    STRIDED.load(Relaxed)
}

pub(crate) fn note_published(kind: Published) {
    PUBLISHED.fetch_add(1, Relaxed);
    match kind {
        Published::Buffer => {
            PUB_BUFFER.fetch_add(1, Relaxed);
        }
        Published::Typed => {
            PUB_TYPED.fetch_add(1, Relaxed);
        }
        Published::Image => {
            PUB_IMAGE.fetch_add(1, Relaxed);
        }
        Published::Null => {
            PUB_NULL.fetch_add(1, Relaxed);
        }
    }
}

pub(crate) fn note_fallback(kind: Fallback) {
    FALLBACK.fetch_add(1, Relaxed);
    match kind {
        Fallback::TypedPending => {
            FB_TYPED_PENDING.fetch_add(1, Relaxed);
        }
        Fallback::TypedFailed => {
            FB_TYPED_FAILED.fetch_add(1, Relaxed);
        }
        Fallback::ImagePending => {
            FB_IMAGE_PENDING.fetch_add(1, Relaxed);
        }
        Fallback::Sampler => {
            FB_SAMPLER.fetch_add(1, Relaxed);
        }
        Fallback::Empty => {
            FB_EMPTY.fetch_add(1, Relaxed);
        }
        Fallback::Stale => {
            FB_STALE.fetch_add(1, Relaxed);
        }
        Fallback::Other => {
            FB_OTHER.fetch_add(1, Relaxed);
        }
    }
    #[cfg(target_os = "macos")]
    if baremetal_metal::frame_time::enabled() {
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::InplaceFallback, 1);
    }
}

pub(crate) fn note_strided(n: u64) {
    STRIDED.fetch_add(n, Relaxed);
    #[cfg(target_os = "macos")]
    if baremetal_metal::frame_time::enabled() {
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::InplaceStrided, n);
    }
}

pub(crate) fn classify_words(words: [u64; 3]) -> Published {
    if words[2] == 0 && words[0] == 0 && words[1] == 0 {
        Published::Null
    } else if words[1] != 0 {
        // textureViewID: typed buffer or image (Metal metadata distinguishes keep.view).
        // Callers that know typed vs image should pass Published::* directly; this is a default.
        Published::Image
    } else {
        Published::Buffer
    }
}

pub(crate) fn pack_slot(words: [u64; 3], index: u32, generation: u32) -> [u8; SLOT] {
    let mut slot = [0u8; SLOT];
    for (i, w) in words.iter().enumerate() {
        slot[i * 8..][..8].copy_from_slice(&w.to_le_bytes());
    }
    slot[TAG_AT..][..4].copy_from_slice(&index.to_le_bytes());
    slot[TAG_AT + 4..][..4].copy_from_slice(&(generation & !FALLBACK_BIT).to_le_bytes());
    slot
}

pub(crate) fn classic_record(index: u32, generation: u32) -> [u8; 12] {
    let mut r = [0u8; 12];
    r[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
    r[4..8].copy_from_slice(&index.to_le_bytes());
    r[8..12].copy_from_slice(&(generation & !FALLBACK_BIT).to_le_bytes());
    r
}

pub(crate) fn is_inplace_slot(slot: &[u8]) -> bool {
    if slot.len() < SLOT {
        return false;
    }
    let head = u32::from_le_bytes(slot[..4].try_into().expect("4"));
    if head == VIEW_TAG {
        return false;
    }
    let generation = u32::from_le_bytes(slot[TAG_AT + 4..][..4].try_into().expect("4"));
    let plain = generation & !FALLBACK_BIT;
    plain != 0 && generation & FALLBACK_BIT == 0
}

pub(crate) fn entry_words(slot: &[u8]) -> Option<[u64; 3]> {
    if !is_inplace_slot(slot) {
        return None;
    }
    Some(std::array::from_fn(|i| {
        u64::from_le_bytes(slot[i * 8..][..8].try_into().expect("8"))
    }))
}

pub(crate) fn slot_tag(slot: &[u8]) -> Option<(u32, u32)> {
    if !is_inplace_slot(slot) {
        return None;
    }
    let index = u32::from_le_bytes(slot[TAG_AT..][..4].try_into().expect("4"));
    let generation = u32::from_le_bytes(slot[TAG_AT + 4..][..4].try_into().expect("4")) & !FALLBACK_BIT;
    (generation != 0).then_some((index, generation))
}

/// # Safety
/// `handle..handle+32` is a live view-heap descriptor slot.
pub(crate) unsafe fn write_slot(
    handle: u64,
    words: [u64; 3],
    index: u32,
    generation: u32,
    kind: Published,
) {
    let slot = pack_slot(words, index, generation);
    unsafe {
        (handle as *mut [u8; SLOT]).write_unaligned(slot);
    }
    note_published(kind);
}

pub(crate) fn strided_copy(dst: &mut [u8], src: &[u8], count: usize) {
    assert!(src.len() >= count * SLOT);
    assert!(dst.len() >= count * ENTRY);
    for i in 0..count {
        let s = &src[i * SLOT..][..ENTRY];
        dst[i * ENTRY..][..ENTRY].copy_from_slice(s);
    }
}

pub(crate) fn read_slot(handle: u64) -> [u8; SLOT] {
    let mut slot = [0u8; SLOT];
    if wanted() {
        super::safe_read(handle as *const u8, &mut slot);
    } else {
        super::safe_read(handle as *const u8, &mut slot[..12]);
    }
    slot
}

/// # Safety
/// `handle..handle+32` (or +12 when off) is mapped readable.
pub(crate) unsafe fn load_slot(handle: u64) -> [u8; SLOT] {
    let mut slot = [0u8; SLOT];
    if wanted() {
        unsafe {
            slot = (handle as *const [u8; SLOT]).read_volatile();
        }
    } else {
        unsafe {
            let r = (handle as *const [u8; 12]).read_volatile();
            slot[..12].copy_from_slice(&r);
        }
    }
    slot
}

pub(crate) fn record_from_slot(slot: &[u8]) -> [u8; 12] {
    if slot.len() >= 4 && u32::from_le_bytes(slot[..4].try_into().expect("4")) == VIEW_TAG {
        let mut r = [0u8; 12];
        r.copy_from_slice(&slot[..12]);
        return r;
    }
    if let Some((i, g)) = slot_tag(slot) {
        return classic_record(i, g);
    }
    // FALLBACK_BIT sticky: reconstruct classic from trailing tag even when not inplace.
    if slot.len() >= SLOT {
        let index = u32::from_le_bytes(slot[TAG_AT..][..4].try_into().expect("4"));
        let generation =
            u32::from_le_bytes(slot[TAG_AT + 4..][..4].try_into().expect("4")) & !FALLBACK_BIT;
        if generation != 0 {
            return classic_record(index, generation);
        }
    }
    let mut r = [0u8; 12];
    if slot.len() >= 12 {
        r.copy_from_slice(&slot[..12]);
    }
    r
}

pub(crate) fn note_compare(ok: bool) {
    let n = COMPARED.fetch_add(1, Relaxed) + 1;
    if !ok {
        DIFFERENCES.fetch_add(1, Relaxed);
    }
    if n == 1 || n.is_multiple_of(4096) {
        tracing::info!(
            compared = n,
            differences = DIFFERENCES.load(Relaxed),
            published = PUBLISHED.load(Relaxed),
            fallback = FALLBACK.load(Relaxed),
            strided = STRIDED.load(Relaxed),
            "inplace entries check"
        );
    }
}

pub(crate) fn report() {
    if !wanted() {
        return;
    }
    tracing::warn!(
        published = PUBLISHED.load(Relaxed),
        pub_buffer = PUB_BUFFER.load(Relaxed),
        pub_typed = PUB_TYPED.load(Relaxed),
        pub_image = PUB_IMAGE.load(Relaxed),
        pub_null = PUB_NULL.load(Relaxed),
        strided = STRIDED.load(Relaxed),
        fallback = FALLBACK.load(Relaxed),
        fb_typed_pending = FB_TYPED_PENDING.load(Relaxed),
        fb_typed_failed = FB_TYPED_FAILED.load(Relaxed),
        fb_image_pending = FB_IMAGE_PENDING.load(Relaxed),
        fb_sampler = FB_SAMPLER.load(Relaxed),
        fb_empty = FB_EMPTY.load(Relaxed),
        fb_stale = FB_STALE.load(Relaxed),
        fb_other = FB_OTHER.load(Relaxed),
        compared = COMPARED.load(Relaxed),
        differences = DIFFERENCES.load(Relaxed),
        "inplace entries"
    );
}

fn install_exit_report() {
    if EXIT_INSTALLED.swap(true, Relaxed) {
        return;
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn atexit(f: extern "C" fn()) -> i32;
        }
        // SAFETY: report is leaf (atomics + tracing).
        unsafe {
            let _ = atexit(exit_report);
        }
    }
}

#[cfg(unix)]
extern "C" fn exit_report() {
    report();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_round_trip() {
        let words = [0x1111_2222_3333_4444, 0, 256];
        let slot = pack_slot(words, 7, 3);
        assert_eq!(entry_words(&slot), Some(words));
        assert_eq!(slot_tag(&slot), Some((7, 3)));
        assert_eq!(record_from_slot(&slot), classic_record(7, 3));
        assert!(is_inplace_slot(&slot));
    }

    #[test]
    fn title_memcpy_keeps_valid_entry() {
        let words = [0xAAAA_BBBB_CCCC_DDDD, 0, 64];
        let src = pack_slot(words, 2, 5);
        let mut heap = [0u8; SLOT * 2];
        heap[..SLOT].copy_from_slice(&src);
        let (a, b) = heap.split_at_mut(SLOT);
        b.copy_from_slice(a);
        assert_eq!(entry_words(b), Some(words));
        assert_eq!(slot_tag(b), Some((2, 5)));
    }

    #[test]
    fn strided_copy_matches_packed_entries() {
        let seq = [
            [0x10u64, 0, 16],
            [0x20, 0, 32],
            [0x30, 0, 48],
        ];
        let mut src = vec![0u8; seq.len() * SLOT];
        for (i, w) in seq.iter().enumerate() {
            src[i * SLOT..][..SLOT].copy_from_slice(&pack_slot(*w, i as u32, 1));
        }
        let mut dst = vec![0u8; seq.len() * ENTRY];
        strided_copy(&mut dst, &src, seq.len());
        for (i, w) in seq.iter().enumerate() {
            let got = std::array::from_fn(|k| {
                u64::from_le_bytes(dst[i * ENTRY + k * 8..][..8].try_into().unwrap())
            });
            assert_eq!(got, *w);
        }
    }

    #[test]
    fn classic_tag_is_not_inplace() {
        let mut slot = [0u8; SLOT];
        slot[..12].copy_from_slice(&classic_record(1, 1));
        assert!(!is_inplace_slot(&slot));
        assert_eq!(entry_words(&slot), None);
        assert_eq!(record_from_slot(&slot), classic_record(1, 1));
    }

    #[test]
    fn fallback_bit_blocks_strided() {
        let words = [0x100u64, 0xABC, 64];
        let mut slot = pack_slot(words, 4, 2);
        slot[TAG_AT + 4..][..4].copy_from_slice(&(2u32 | FALLBACK_BIT).to_le_bytes());
        assert!(!is_inplace_slot(&slot));
        assert_eq!(entry_words(&slot), None);
        assert_eq!(record_from_slot(&slot), classic_record(4, 2));
    }

    #[test]
    fn check_detects_corrupted_entry() {
        let good = pack_slot([0x100, 0, 8], 1, 1);
        let mut bad = good;
        bad[0] ^= 0xff;
        assert_ne!(entry_words(&good), entry_words(&bad));
        note_compare(entry_words(&good) == entry_words(&bad));
        assert!(differences() >= 1);
    }

    #[test]
    fn typed_and_image_words_classify() {
        assert_eq!(classify_words([0x100, 0, 64]), Published::Buffer);
        assert_eq!(classify_words([0x100, 0x99, 64]), Published::Image);
        assert_eq!(classify_words([0, 0, 0]), Published::Null);
    }
}
