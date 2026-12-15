//! Wire format shared by the host's descriptor writer and its Metal translator (#46).

pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
/// The console constant-buffer format from the GDK reference.
pub const CONSTANT_DWORD3: u32 = 0x0002_403C;
/// Explicit null buffer/resource descriptor V# handled on the GPU without a range rejection.
pub const NULL_VSHARP: [u32; 4] = [0, 0, 0, CONSTANT_DWORD3];
pub type Slot = [u8; 32];

/// Whether `v` is the explicit direct-guest null V# ([`NULL_VSHARP`]).
#[inline]
pub fn is_null_vsharp(v: [u32; 4]) -> bool {
    v == NULL_VSHARP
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

/// Hash of the record identity `(index, generation)` (`slot[4..12]`) and the four little-endian
/// V# words (`slot[16..32]`). Zero marks a CPU-owned slot.
#[inline]
pub fn slot_check(record_id: &[u8], v_bytes: &[u8]) -> u32 {
    let h = record_id.iter().chain(v_bytes.iter()).fold(0x811c9dc5u32, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x01000193)
    });
    h | 1
}

pub fn checked_words(record_id: [u32; 2], words: [u32; 4]) -> [u32; 5] {
    let mut id_bytes = [0; 8];
    for (out, word) in id_bytes.chunks_exact_mut(4).zip(record_id) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    let mut bytes = [0; 16];
    for (out, word) in bytes.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    let [lo, hi, records, kind] = words;
    [slot_check(&id_bytes, &bytes), lo, hi, records, kind]
}

#[inline]
pub fn valid_slot(slot: &Slot) -> bool {
    let tag = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
    let check = u32::from_le_bytes([slot[12], slot[13], slot[14], slot[15]]);
    tag == VIEW_TAG && check != 0 && check == slot_check(&slot[4..12], &slot[16..])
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

/// Address, byte size and element stride of V# words, as the translation kernel reads them.
#[inline]
pub fn vsharp_range(v: [u32; 4]) -> (u64, u64, u32) {
    let element = (v[1] >> 16) & 0x3fff;
    let cbv = v[3] == CONSTANT_DWORD3;
    let raw = (v[3] >> 28) & 3 == 3;
    let unit = if raw { 1 } else if cbv { 16 } else { element };
    let addr = u64::from(v[1] & 0xffff) << 32 | u64::from(v[0]);
    (addr, u64::from(v[2]) * u64::from(unit), if cbv || raw { 4 } else { element })
}

/// The page-table entry of the 64 KiB page at `addr` (pair heap index, low dword the pair
/// starts at), as the kernel's `page_entry` reads it. Past the table: the null pair.
#[inline]
pub fn table_page(table: &[u32], first_pair: u32, addr: u64) -> (u32, u32) {
    let (lo, hi) = (addr as u32, (addr >> 32) as u32);
    let block = table.get(((hi << 4) | (lo >> 28)) as usize).copied().unwrap_or(0);
    let at = 4096 + 2 * (((block as usize) << 12) | ((lo >> 16) as usize & 0xfff));
    match table.get(at..at + 2) {
        Some(&[pair, start]) => (pair, start),
        _ => (first_pair, 0),
    }
}

/// The translation kernel's rule (`translate_v`): the GPU address and size of V# `v`, or why
/// the kernel writes an empty entry. `page` is the page-table lookup ([`table_page`]), `base`
/// a pair's heap entry (GPU address, size). Pairs are `first_pair + 2n` below `pair_end`;
/// `first_pair` itself is the null pair. Host and kernel must agree on every V# (#46).
pub fn check_vsharp(
    v: [u32; 4],
    first_pair: u32,
    pair_end: u32,
    mut page: impl FnMut(u64) -> (u32, u32),
    base: impl FnOnce(u32) -> (u64, u64),
) -> Result<(u64, u64), GuestReject> {
    if is_null_vsharp(v) {
        return Ok((0, 0));
    }
    let (addr, size, _) = vsharp_range(v);
    if addr == 0 || size == 0 || size > u64::from(u32::MAX) || addr + size > 1 << 40 {
        return Err(GuestReject::Range);
    }
    let (first, last) = (addr >> 16, (addr + size - 1) >> 16);
    if last - first >= 2048 {
        return Err(GuestReject::Range);
    }
    let pair = page(addr);
    if pair.0 <= first_pair || pair.0 >= pair_end || (pair.0 - first_pair) & 1 != 0 {
        return Err(GuestReject::NoPair);
    }
    if (first + 1..=last).any(|p| page(p << 16) != pair) {
        return Err(GuestReject::Mixed);
    }
    let (gpu, len) = base(pair.0);
    if gpu == 0 {
        return Err(GuestReject::NullPair);
    }
    let offset = (addr as u32).wrapping_sub(pair.1);
    if u64::from(offset) + size > len {
        return Err(GuestReject::PastEnd);
    }
    Ok((gpu + u64::from(offset), size))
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

/// Why the translation kernel refuses a V# and writes an empty entry (#46).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestReject {
    /// Zero address or size, over 4 GiB, past 40 bits, or 2,048 pages or more.
    Range,
    /// The first page has no view pair in the table.
    NoPair,
    /// A later 64 KiB page names another pair.
    Mixed,
    /// The pair's heap entry has no GPU address.
    NullPair,
    /// The view ends past the pair's size.
    PastEnd,
}

impl GuestReject {
    pub const ALL: [Self; 5] = [
        Self::Range,
        Self::NoPair,
        Self::Mixed,
        Self::NullPair,
        Self::PastEnd,
    ];
    /// Bit position of the reason code in an id of the kernel's feedback list.
    pub const SHIFT: u32 = 29;

    /// The kernel's code, 1 to 5.
    pub fn code(self) -> u32 {
        self as u32 + 1
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code.checked_sub(1)? as usize).copied()
    }

    pub fn name(self) -> &'static str {
        ["range", "no-pair", "mixed", "null-pair", "past-end"][self as usize]
    }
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
    /// Kernel rejections by [`GuestReject`] (index `reason as usize`).
    pub reasons: [u64; 5],
}
