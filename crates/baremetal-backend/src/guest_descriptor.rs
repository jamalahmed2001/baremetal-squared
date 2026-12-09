//! Wire format shared by the host's descriptor writer and its Metal translator (#46).

pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
/// Lower 16 bits of inline CBV (`"vC"`) and shape-interned placed view (`"vP"`) records.
pub const CBV_TAG_16: u16 = u16::from_le_bytes(*b"vC");
pub const PLACED_TAG_16: u16 = u16::from_le_bytes(*b"vP");
/// The console constant-buffer format from the GDK reference.
pub const CONSTANT_DWORD3: u32 = 0x0002_403C;
pub type Slot = [u8; 32];

/// True when `tag` (first 4 bytes of a descriptor record) is any host view tag.
#[inline]
pub const fn is_view_tag(tag: u32) -> bool {
    tag == VIEW_TAG || (tag as u16) == CBV_TAG_16 || (tag as u16) == PLACED_TAG_16
}

/// True when the first 4 bytes of `bytes` carry any host view tag.
#[inline]
pub const fn is_view_tag_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && is_view_tag(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub fn buffer_dword3(raw: bool) -> u32 {
    // Guess (#46): the console uses 32-bit float format and identity channel selects here.
    const DST_SEL: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    const FORMAT_32_FLOAT: u32 = 22 << 12;
    const RESOURCE_LEVEL: u32 = 1 << 24;
    DST_SEL | FORMAT_32_FLOAT | RESOURCE_LEVEL | if raw { 3 << 28 } else { 0 }
}

pub fn buffer_words(addr: u64, stride: u32, records: u32, dword3: u32) -> [u32; 4] {
    [
        addr as u32,
        (addr >> 32) as u32 & 0xFFFF | (stride & 0x3FFF) << 16,
        records,
        dword3,
    ]
}

#[inline]
pub fn fnv32(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c9dc5, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x01000193)
    })
}

/// Hash of the four little-endian V# words. Zero marks a CPU-owned slot.
#[inline]
pub fn check_word(bytes: &[u8]) -> u32 {
    fnv32(bytes) | 1
}

pub fn checked_words(words: [u32; 4]) -> [u32; 5] {
    let mut bytes = [0; 16];
    for (out, word) in bytes.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    let [lo, hi, records, kind] = words;
    [check_word(&bytes), lo, hi, records, kind]
}

#[inline]
pub fn valid_slot(slot: &Slot) -> bool {
    let tag = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
    let check = u32::from_le_bytes([slot[12], slot[13], slot[14], slot[15]]);
    is_view_tag(tag) && check != 0 && check == check_word(&slot[16..])
}

/// The address and byte length encoded by the V#.
#[inline]
pub fn view_range(slot: &Slot) -> (u64, u64) {
    let [lo, hi, records, kind] = std::array::from_fn(|i| {
        u32::from_le_bytes(slot[16 + i * 4..20 + i * 4].try_into().unwrap())
    });
    let unit = if kind == CONSTANT_DWORD3 {
        16
    } else if (kind >> 28) & 3 == 3 {
        1
    } else {
        (hi >> 16) & 0x3fff
    };
    (
        u64::from(hi & 0xffff) << 32 | u64::from(lo),
        u64::from(records) * u64::from(unit),
    )
}

/// One packed job entry, shared with the Metal kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestEntry {
    pub index: u32,
    pub slot: Slot,
}

const _: () = assert!(size_of::<GuestEntry>() == 36);

/// Compact entry for validated GPU-owned slots where the CPU already checked tag and hash.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestCompactEntry {
    pub index: u32,
    pub v: [u32; 4],
}

const _: () = assert!(size_of::<GuestCompactEntry>() == 20);

pub struct GuestJob<'a, Buf> {
    /// Sorted by heap index. The backend copies the snapshot before returning.
    pub entries: &'a [GuestEntry],
    pub table: Option<&'a Buf>,
    /// Heap index of pair 0.
    pub pairs_first: u32,
    pub addresses: Option<&'a Buf>,
    pub strides: Option<&'a Buf>,
    pub verify: bool,
}

pub struct GuestCompactJob<'a, Buf> {
    pub entries: &'a [GuestCompactEntry],
    pub max_index: u32,
    pub table: Option<&'a Buf>,
    /// Heap index of pair 0.
    pub pairs_first: u32,
    pub addresses: Option<&'a Buf>,
    pub strides: Option<&'a Buf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestDifferenceKind {
    GpuDiffers,
    SizeDiffers,
    CpuPending,
}

pub struct GuestDifference {
    pub entry: GuestEntry,
    pub kind: GuestDifferenceKind,
    pub gpu: [u64; 3],
    pub cpu: [u64; 3],
}

#[derive(Default)]
pub struct GuestFeedback {
    /// Slots rejected by earlier jobs, identified by their submitted bytes.
    pub rejected: Vec<(u32, Slot)>,
    /// Compact slots rejected by earlier jobs, identified by their V# words.
    pub rejected_compact: Vec<(u32, [u32; 4])>,
    pub matched: u64,
    pub gpu_differs: u64,
    pub size_differs: u64,
    /// Every CPU-pending slot, including those past the detailed log cap.
    pub cpu_pending: Vec<GuestEntry>,
    pub differences: Vec<GuestDifference>,
}

/// One title-memory run backed by a Metal pool buffer, for GPU descriptor translate.
/// Sorted by `title_va`; non-overlapping; `metal_gpu_va` is the GPU address of `title_va`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolMapEntry {
    pub title_va: u64,
    pub len: u64,
    pub metal_gpu_va: u64,
}

const _: () = assert!(size_of::<PoolMapEntry>() == 24);

/// Candidate slots for [`crate`] GPU descriptor translate (Stage 2).
pub enum GpuDescSlots<'a> {
    /// Contiguous `[base, base + count)`.
    Range { base: u32, count: u32 },
    /// Compact absolute heap indices (one tid per index).
    Indices(&'a [u32]),
}

impl GpuDescSlots<'_> {
    pub fn count(&self) -> u32 {
        match *self {
            Self::Range { count, .. } => count,
            Self::Indices(ix) => ix.len() as u32,
        }
    }

    pub fn base_slot(&self) -> u32 {
        match *self {
            Self::Range { base, .. } => base,
            Self::Indices(_) => 0,
        }
    }
}

/// Feedback from a completed GPU descriptor translate (verify / async fallback).
#[derive(Default, Debug)]
pub struct GpuDescFeedback {
    /// Candidate positions (`tid`) whose `fallback_mask` bit was set.
    pub fallback: Vec<u32>,
    pub matched: u64,
    pub differs: u64,
}
