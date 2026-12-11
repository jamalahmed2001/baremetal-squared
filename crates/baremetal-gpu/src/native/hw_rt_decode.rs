//! Xbox Series X/S BVH geometry encodings → Metal-readable Float3 / u16 triples.
//!
//! `BAREMETAL_RT_XBOX_DECODE` (default ON when `BAREMETAL_HW_RT=vrt1`, `"0"` disables):
//! the console builder's `LoadTriangles` encodings decoded on the CPU.
//!
//! - Vertex stride: `raw & 0x7fff`; bit 15 (`0x8000`) swaps a meshlet triangle's
//!   first and third index.
//! - Format 16 (`R32G32_FLOAT`): quantized 3D position in 8 bytes → Metal Float3
//!   (stride 12). Header of 32 bytes before vertices: `offset`, `mode`, `scale`.
//! - Format 53 (`R16_TYPELESS`): meshlet index stream at `IB & !3` → flat u16
//!   triangle triples.
//! - Indices address `VB + stride * index` (formula A). `max_idx` may exceed
//!   `vertex_count` (pool bucket size); validate against readable title memory,
//!   fail-closed (empty geometry) on any check failure.
//!
//! Static decoded geometries are cached by content/address signature so buildings
//! decode once and never re-allocate per frame.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::hw_rt::{self, HwRtGeometry, dxgi};

/// The step's bits; the rest of the low half is the flag.
pub const STRIDE_MASK: u32 = 0x7fff;
/// Swaps a meshlet triangle's first and third index.
pub const STRIDE_FLIP: u32 = 0x8000;
/// `offset[3]`, `mode`, `scale[3]` and 4 unused bytes, before the vertices.
pub const Q16_HEADER_BYTES: u64 = 32;
/// Bytes of one quantized vertex the shader reads.
pub const Q16_VERTEX_BYTES: u64 = 8;
/// What Metal is given for a decoded vertex: a Float3.
pub const FLOAT3_BYTES: u64 = 12;
/// What Metal is given for a decoded triangle: three u16s.
pub const TRIANGLE_BYTES: u64 = 6;
const MESHLET_HEADER_BYTES: u64 = 12;
const MESHLET_RECORD_BYTES: u64 = 16;
/// `H0`'s meshlet count.
pub const MESHLET_COUNT_MASK: u32 = 0x1_ffff;
/// Largest title read the decoder makes.
pub const MAX_READ: u64 = 64 << 20;
/// A decoded coordinate past this (in magnitude) refuses its geometry.
pub const HUGE_COORD: f32 = 1e6;

/// Unset / empty / `0` → off; `1` → on; unknown → err.
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// Default ON when `BAREMETAL_HW_RT=vrt1`/`3`; `"0"` forces off; `"1"` forces on.
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DECODE.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        match std::env::var("BAREMETAL_RT_XBOX_DECODE").ok().as_deref().map(str::trim) {
            Some("0") => false,
            Some("1") => true,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "BAREMETAL_RT_XBOX_DECODE not understood (0, 1): follows vrt1"
                );
                hw_rt::vrt1_mode()
            }
            None | Some("") => hw_rt::vrt1_mode(),
        }
    })
}

#[cfg(test)]
thread_local! {
    static TEST_DECODE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn arm_decode_for_test(on: bool) {
    TEST_DECODE.with(|c| c.set(Some(on)));
}

#[cfg(test)]
pub fn disarm_decode_for_test() {
    TEST_DECODE.with(|c| c.set(None));
}

/// The step and the flag of a title's raw stride (its low 32 bits).
pub fn split_stride(raw: u64) -> (u32, bool) {
    let raw = raw as u32;
    (raw & STRIDE_MASK, raw & STRIDE_FLIP != 0)
}

/// Whether this geometry needs Xbox CPU decode (format 16 vertices and/or format 53 indices).
pub fn needs_decode(g: &HwRtGeometry) -> bool {
    g.vertex_format == dxgi::R32G32_FLOAT || g.index_format == dxgi::R16_TYPELESS
}

/// How a decoded geometry's indices are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Indices {
    #[default]
    None,
    U16,
    U32,
    /// Format 53: expanded into staging.
    Meshlet,
}

/// What a geometry needs of the decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DecodePlan {
    pub q16: bool,
    pub indices: Indices,
    pub raw_stride: u32,
    pub vertex_va: u64,
    pub index_va: u64,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

impl DecodePlan {
    pub fn stride(&self) -> u32 {
        self.raw_stride & STRIDE_MASK
    }

    pub fn flip(&self) -> bool {
        self.raw_stride & STRIDE_FLIP != 0
    }

    pub fn meshlet(&self) -> bool {
        self.indices == Indices::Meshlet
    }

    /// Classify from an Xbox geometry descriptor. Format 53 at `IB & !3`.
    pub fn from_geometry(g: &HwRtGeometry) -> Self {
        let indices = match g.index_format {
            dxgi::UNKNOWN => Indices::None,
            dxgi::R16_TYPELESS => Indices::Meshlet,
            dxgi::R16_UINT => Indices::U16,
            dxgi::R32_UINT | dxgi::R32_TYPELESS => Indices::U32,
            _ => Indices::None,
        };
        let index_va = if indices == Indices::Meshlet {
            g.index_va & !3
        } else {
            g.index_va
        };
        let triangle_count = if g.index_format == dxgi::UNKNOWN {
            g.vertex_count / 3
        } else {
            g.index_count / 3
        };
        Self {
            q16: g.vertex_format == dxgi::R32G32_FLOAT,
            indices,
            raw_stride: g.vertex_stride as u32,
            vertex_va: g.vertex_va,
            index_va,
            vertex_count: g.vertex_count,
            triangle_count,
        }
    }
}

/// Content/address signature for static decode cache entries.
pub fn content_signature(g: &HwRtGeometry) -> u64 {
    let mut h = 0xC6A4_A793_5BD1_E995u64;
    h ^= g.vertex_va.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = h.rotate_left(13);
    h ^= g.index_va.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= (u64::from(g.vertex_count) << 32) ^ u64::from(g.index_count);
    h ^= (u64::from(g.vertex_format) << 16) ^ u64::from(g.index_format);
    h ^= g.vertex_stride.wrapping_mul(0x1656_67B1_9E37_79B9);
    h
}

/// The part of title memory a check is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Header,
    Vertices,
    IndexHeader,
    Meshlets,
    Entries,
    Table,
    Indices,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Self::Header => "header",
            Self::Vertices => "vertices",
            Self::IndexHeader => "index_header",
            Self::Meshlets => "meshlets",
            Self::Entries => "entries",
            Self::Table => "table",
            Self::Indices => "indices",
        }
    }
}

/// Why a geometry is refused (the first check that fails).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reject {
    StrideZero,
    TooLarge(Part),
    Unreadable(Part),
    HeaderNotFinite { offset: [f32; 3], scale: [f32; 3] },
    VertexNotFinite { vertex: u32 },
    VertexHuge { vertex: u32 },
    MeshletOutOfRange {
        triangle: u32,
        meshlet: u32,
        count: u32,
    },
}

/// A title read: `len` bytes at `va`, `None` when not all committed.
pub type ReadFn<'a> = dyn Fn(u64, usize) -> Option<Vec<u8>> + 'a;

fn read_part(read: &ReadFn, va: u64, len: u64, part: Part) -> Result<Vec<u8>, Reject> {
    if len > MAX_READ || va.checked_add(len).is_none() {
        return Err(Reject::TooLarge(part));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let bytes = read(va, len as usize).ok_or(Reject::Unreadable(part))?;
    if bytes.len() as u64 != len {
        return Err(Reject::Unreadable(part));
    }
    Ok(bytes)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(u32_at(bytes, at))
}

// ---------------------------------------------------------------------------
// Format 16
// ---------------------------------------------------------------------------

/// The 32 bytes at `VB − 32`: `offset` at +0, `mode` at +12, `scale` at +16.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q16Header {
    pub offset: [f32; 3],
    pub mode: u32,
    pub scale: [f32; 3],
}

impl Q16Header {
    pub fn parse(bytes: &[u8; Q16_HEADER_BYTES as usize]) -> Self {
        Self {
            offset: [f32_at(bytes, 0), f32_at(bytes, 4), f32_at(bytes, 8)],
            mode: u32_at(bytes, 12),
            scale: [f32_at(bytes, 16), f32_at(bytes, 20), f32_at(bytes, 24)],
        }
    }

    pub fn check(&self) -> Result<(), Reject> {
        if self.offset.iter().chain(&self.scale).all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Reject::HeaderNotFinite {
                offset: self.offset,
                scale: self.scale,
            })
        }
    }

    /// One vertex's position, axes in `mode`'s order.
    pub fn position(&self, w0: u32, w1: u32) -> [f32; 3] {
        let [a, b, c] = unpack(w0, w1);
        let q = [
            self.offset[0] + self.scale[0] * a as f32,
            self.offset[1] + self.scale[1] * b as f32,
            self.offset[2] + self.scale[2] * c as f32,
        ];
        match self.mode {
            0 => [q[2], q[1], q[0]],
            1 => [q[1], q[2], q[0]],
            _ => q,
        }
    }
}

/// The 24/24/16-bit fields of one quantized vertex.
pub fn unpack(w0: u32, w1: u32) -> [u32; 3] {
    [w0 >> 8, (w0 & 0xff) | ((w1 & 0xffff) << 8), w1 >> 16]
}

/// `count` vertices of `stride` bytes in `data`, positions per `header`.
pub fn decode_q16(
    header: &[u8; Q16_HEADER_BYTES as usize],
    data: &[u8],
    stride: u32,
    count: u32,
) -> Result<Vec<[f32; 3]>, Reject> {
    let header = Q16Header::parse(header);
    header.check()?;
    if stride == 0 {
        return Err(Reject::StrideZero);
    }
    let mut out = Vec::with_capacity(count as usize);
    for v in 0..count {
        let at = v as usize * stride as usize;
        let word = |k: usize| {
            data.get(at + k..at + k + 4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        };
        let (Some(w0), Some(w1)) = (word(0), word(4)) else {
            return Err(Reject::Unreadable(Part::Vertices));
        };
        let p = header.position(w0, w1);
        if !p.iter().all(|c| c.is_finite()) {
            return Err(Reject::VertexNotFinite { vertex: v });
        }
        if is_huge(p) {
            return Err(Reject::VertexHuge { vertex: v });
        }
        out.push(p);
    }
    Ok(out)
}

/// A finite position with a coordinate past [`HUGE_COORD`] in magnitude.
pub fn is_huge(p: [f32; 3]) -> bool {
    p.iter().any(|c| c.abs() > HUGE_COORD)
}

/// The bytes the vertices span: `(count − 1) * stride + 8` (0 for none).
fn q16_span(stride: u32, count: u32) -> Option<u64> {
    match count {
        0 => Some(0),
        n => u64::from(n - 1)
            .checked_mul(u64::from(stride))?
            .checked_add(Q16_VERTEX_BYTES),
    }
}

// ---------------------------------------------------------------------------
// Format 53
// ---------------------------------------------------------------------------

/// A meshlet record's vertex base: `R1`'s low 16 bits and `R0`'s bit 14 as bit 16.
pub fn vbase(r0: u32, r1: u32) -> u32 {
    (r1 & 0xffff) | ((r0 << 2) & 0x1_0000)
}

/// A triangle entry's meshlet and its three table positions past `vbase`.
pub fn entry(e: u32) -> (u32, [u32; 3]) {
    (e >> 21, [e & 0x7f, (e >> 7) & 0x7f, (e >> 14) & 0x7f])
}

/// What [`meshlet_indices`] saw, for diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshletInfo {
    pub h0: u32,
    pub h1: u32,
    pub meshlet_count: u32,
}

/// Format 53's `triangles` at `ib` (already `& !3`), expanded to vertex numbers.
pub fn meshlet_indices(
    read: &ReadFn,
    ib: u64,
    triangles: u32,
    flip: bool,
) -> Result<(Vec<[u16; 3]>, MeshletInfo), Reject> {
    let at = |off: u64, part| ib.checked_add(off).ok_or(Reject::TooLarge(part));
    let header = read_part(read, ib, MESHLET_HEADER_BYTES, Part::IndexHeader)?;
    let (h0, h1) = (u32_at(&header, 0), u32_at(&header, 4));
    let mc = h0 & MESHLET_COUNT_MASK;
    let info = MeshletInfo {
        h0,
        h1,
        meshlet_count: mc,
    };
    let records = read_part(
        read,
        at(MESHLET_HEADER_BYTES, Part::Meshlets)?,
        u64::from(mc) * MESHLET_RECORD_BYTES,
        Part::Meshlets,
    )?;
    let base = MESHLET_HEADER_BYTES + MESHLET_RECORD_BYTES * u64::from(mc);
    let entries = read_part(
        read,
        at(base, Part::Entries)?,
        u64::from(triangles) * 4,
        Part::Entries,
    )?;
    let decoded = |k: u32| -> Result<(u32, [u32; 3]), Reject> {
        let (m, local) = entry(u32_at(&entries, 4 * k as usize));
        if m >= mc {
            return Err(Reject::MeshletOutOfRange {
                triangle: k,
                meshlet: m,
                count: mc,
            });
        }
        let r = 16 * m as usize;
        Ok((vbase(u32_at(&records, r), u32_at(&records, r + 4)), local))
    };
    let mut last = 0u32;
    for k in 0..triangles {
        let (vb, local) = decoded(k)?;
        last = last.max(vb + local.iter().copied().max().unwrap_or(0));
    }
    let table_at = base + 4 * u64::from(h1);
    let table = if triangles == 0 {
        Vec::new()
    } else {
        read_part(
            read,
            at(table_at, Part::Table)?,
            2 * (u64::from(last) + 1),
            Part::Table,
        )?
    };
    let mut out = Vec::with_capacity(triangles as usize);
    for k in 0..triangles {
        let (vb, local) = decoded(k)?;
        let index = |l: u32| {
            let at = 2 * (vb + l) as usize;
            u16::from_le_bytes([table[at], table[at + 1]])
        };
        let mut tri = local.map(index);
        if flip {
            tri.swap(0, 2);
        }
        out.push(tri);
    }
    Ok((out, info))
}

/// Typed indices (`size` 2 or 4 bytes each) as numbers.
pub fn parse_indices(bytes: &[u8], size: u64) -> Vec<u32> {
    match size {
        2 => bytes
            .chunks_exact(2)
            .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        4 => bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect(),
        _ => Vec::new(),
    }
}

/// The largest of typed indices (`None` for none).
pub fn index_max(bytes: &[u8], size: u64) -> Option<u32> {
    parse_indices(bytes, size).into_iter().max()
}

/// The vertices formula A reads for indices up to `max_idx`: `max_idx + 1`.
pub fn used_vertices(max_idx: u32) -> Option<u32> {
    max_idx.checked_add(1)
}

fn indices_size(kind: Indices) -> u64 {
    match kind {
        Indices::U16 => 2,
        Indices::U32 => 4,
        Indices::None | Indices::Meshlet => 0,
    }
}

/// What the decoder gives Metal for one geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decoded {
    /// Float3s, little endian (format 16).
    pub vertices: Option<Vec<u8>>,
    /// u16 triples, little endian (format 53).
    pub indices: Option<Vec<u8>>,
    /// With indices: `max_idx + 1`.
    pub used: Option<u32>,
    /// An index at or past `VertexCount`.
    pub past: bool,
}

/// Decodes and checks `plan`, reading title memory through `read`.
pub fn decode(plan: &DecodePlan, read: &ReadFn) -> Result<Decoded, Reject> {
    let stride = plan.stride();
    if (plan.q16 || plan.meshlet() || plan.raw_stride != 0) && stride == 0 {
        return Err(Reject::StrideZero);
    }
    let mut out = Decoded::default();
    let max_idx = match plan.indices {
        Indices::None => None,
        Indices::Meshlet => {
            let (triangles, _) =
                meshlet_indices(read, plan.index_va, plan.triangle_count, plan.flip())?;
            out.indices = Some(
                triangles
                    .iter()
                    .flatten()
                    .flat_map(|i| i.to_le_bytes())
                    .collect(),
            );
            triangles.iter().flatten().max().map(|&i| u32::from(i))
        }
        typed @ (Indices::U16 | Indices::U32) => {
            let size = indices_size(typed);
            let bytes = read_part(
                read,
                plan.index_va,
                u64::from(plan.triangle_count) * 3 * size,
                Part::Indices,
            )?;
            index_max(&bytes, size)
        }
    };
    let used = match max_idx {
        Some(max) => used_vertices(max).ok_or(Reject::TooLarge(Part::Vertices))?,
        None => plan.vertex_count,
    };
    out.used = max_idx.map(|_| used);
    out.past = max_idx.is_some_and(|max| max >= plan.vertex_count);
    if plan.q16 {
        let header_va = plan
            .vertex_va
            .checked_sub(Q16_HEADER_BYTES)
            .ok_or(Reject::Unreadable(Part::Header))?;
        let header: [u8; Q16_HEADER_BYTES as usize] =
            read_part(read, header_va, Q16_HEADER_BYTES, Part::Header)?
                .try_into()
                .map_err(|_| Reject::Unreadable(Part::Header))?;
        let span = q16_span(stride, used).ok_or(Reject::TooLarge(Part::Vertices))?;
        if u64::from(used) * FLOAT3_BYTES > MAX_READ {
            return Err(Reject::TooLarge(Part::Vertices));
        }
        let data = read_part(read, plan.vertex_va, span, Part::Vertices)?;
        let positions = decode_q16(&header, &data, stride, used)?;
        out.vertices = Some(
            positions
                .iter()
                .flatten()
                .flat_map(|c| c.to_le_bytes())
                .collect(),
        );
    } else if max_idx.is_some() {
        // Metal reads these from the title: prove committed memory through max index.
        let span = u64::from(used.saturating_sub(1))
            .checked_mul(u64::from(stride))
            .and_then(|s| s.checked_add(FLOAT3_BYTES))
            .filter(|&s| used > 0)
            .unwrap_or(0);
        if used > 0 {
            read_part(read, plan.vertex_va, span, Part::Vertices)?;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Static geometry cache (CPU bytes) — keyed by content/address signature
// ---------------------------------------------------------------------------

struct DecodeCache {
    entries: HashMap<u64, Decoded>,
    hits: u64,
    misses: u64,
}

impl DecodeCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }
}

fn cache() -> &'static Mutex<DecodeCache> {
    static CACHE: OnceLock<Mutex<DecodeCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(DecodeCache::new()))
}

/// Decode with static-geometry caching. `cacheable` should be true for non-update builds.
pub fn decode_cached(
    sig: u64,
    plan: &DecodePlan,
    read: &ReadFn,
    cacheable: bool,
) -> Result<Decoded, Reject> {
    if cacheable {
        let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.entries.get(&sig) {
            return Ok(hit.clone());
        }
    }
    let decoded = decode(plan, read)?;
    if cacheable {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        guard.misses += 1;
        guard.entries.insert(sig, decoded.clone());
    }
    Ok(decoded)
}

/// Look up a cached decode without reading title memory (`None` on miss).
pub fn cache_get(sig: u64) -> Option<Decoded> {
    let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    let hit = guard.entries.get(&sig).cloned();
    if hit.is_some() {
        guard.hits += 1;
    }
    hit
}

/// `(hits, misses, entries)` for diagnostics / tests.
pub fn cache_stats() -> (u64, u64, usize) {
    let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    (guard.hits, guard.misses, guard.entries.len())
}

/// Clear the static decode cache (tests).
pub fn cache_clear() {
    let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    guard.entries.clear();
    guard.hits = 0;
    guard.misses = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Memory(BTreeMap<u64, Vec<u8>>);

    impl Memory {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            let (&base, bytes) = self.0.range(..=va).next_back()?;
            let at = usize::try_from(va - base).ok()?;
            bytes.get(at..at.checked_add(len)?).map(<[u8]>::to_vec)
        }
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn floats(f: &[f32]) -> Vec<u8> {
        f.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn header(offset: [f32; 3], mode: u32, scale: [f32; 3]) -> [u8; 32] {
        let mut h = floats(&offset);
        h.extend(mode.to_le_bytes());
        h.extend(floats(&scale));
        h.extend([0xee; 4]);
        h.try_into().unwrap()
    }

    fn pack(a: u32, b: u32, c: u32) -> [u32; 2] {
        [(a << 8) | (b & 0xff), (b >> 8) | (c << 16)]
    }

    fn stream(meshlets: &[(u32, u32)], h1: u32, entries: &[u32], table: &[u16]) -> Vec<u8> {
        let mut b = words(&[
            meshlets.len() as u32 | (0xabc_0000 & !MESHLET_COUNT_MASK),
            h1,
            0x5555,
        ]);
        for &(r0, r1) in meshlets {
            b.extend(words(&[r0, r1, 0xdead, 0xbeef]));
        }
        b.extend(words(entries));
        b.resize(
            b.len() + 4 * (h1 as usize).saturating_sub(entries.len()),
            0x77,
        );
        b.extend(table.iter().flat_map(|i| i.to_le_bytes()));
        b
    }

    fn tri(m: u32, l: [u32; 3]) -> u32 {
        (m << 21) | (l[2] << 14) | (l[1] << 7) | l[0]
    }

    #[test]
    fn parse_takes_0_and_1_and_refuses_the_rest() {
        for v in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse(v), Ok(false), "{v:?}");
        }
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some("on")), Err("on".to_owned()));
    }

    #[test]
    fn the_flag_is_bit_15_of_the_low_half() {
        assert_eq!(split_stride(0x8008), (8, true));
        assert_eq!(split_stride(8), (8, false));
        assert_eq!(split_stride(0x8000), (0, true));
        assert_eq!(
            split_stride(0x1_0000_800c),
            (12, true),
            "the high half is not the title's"
        );
    }

    #[test]
    fn fields_are_24_24_16_bits_at_their_edges() {
        assert_eq!(
            unpack(0xffff_ffff, 0xffff_ffff),
            [0xff_ffff, 0xff_ffff, 0xffff]
        );
        assert_eq!(unpack(0x0000_00ff, 0), [0, 0xff, 0]);
        assert_eq!(unpack(0, 0x0000_ffff), [0, 0xff_ff00, 0]);
        for (a, b, c) in [
            (0, 0, 0),
            (0xff_ffff, 1, 0xffff),
            (0x12_3456, 0xab_cdef, 0x7fff),
        ] {
            let [w0, w1] = pack(a, b, c);
            assert_eq!(unpack(w0, w1), [a, b, c]);
        }
    }

    #[test]
    fn mode_orders_the_axes() {
        let [w0, w1] = pack(1, 2, 3);
        let at = |mode| {
            Q16Header {
                offset: [10.0, 20.0, 30.0],
                mode,
                scale: [1.0, 0.5, 2.0],
            }
            .position(w0, w1)
        };
        let q = [11.0, 21.0, 36.0];
        assert_eq!(at(0), [q[2], q[1], q[0]]);
        assert_eq!(at(1), [q[1], q[2], q[0]]);
        assert_eq!(at(2), q);
        assert_eq!(at(7), q);
    }

    #[test]
    fn q16_decode_all_mode_permutations_and_refusals() {
        let data = words(&pack(1, 2, 3));
        for mode in [0u32, 1, 2, 7] {
            let h = header([0.0, 0.0, 0.0], mode, [1.0, 1.0, 1.0]);
            let v = decode_q16(&h, &data, 8, 1).unwrap();
            let expect = match mode {
                0 => [[3.0, 2.0, 1.0]],
                1 => [[2.0, 3.0, 1.0]],
                _ => [[1.0, 2.0, 3.0]],
            };
            assert_eq!(v, expect, "mode={mode}");
        }
        // Non-finite header.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for k in 0..3 {
                let mut offset = [0.0; 3];
                offset[k] = bad;
                assert!(matches!(
                    decode_q16(&header(offset, 2, [1.0; 3]), &data, 8, 1),
                    Err(Reject::HeaderNotFinite { .. })
                ));
            }
        }
        // Huge coordinate.
        assert_eq!(
            decode_q16(
                &header([0.0; 3], 2, [100.0; 3]),
                &words(&[pack(1, 1, 1), pack(0x1_0000, 0, 0)].concat()),
                8,
                2
            ),
            Err(Reject::VertexHuge { vertex: 1 })
        );
        // Zero stride.
        assert_eq!(
            decode_q16(&header([0.0; 3], 2, [1.0; 3]), &data, 0, 1),
            Err(Reject::StrideZero)
        );
        // Stride steps over attributes.
        let mut wide = words(&pack(1, 2, 3));
        wide.extend([0xaa; 8]);
        wide.extend(words(&pack(4, 5, 6)));
        assert_eq!(
            decode_q16(&header([0.0; 3], 2, [1.0; 3]), &wide, 16, 2).unwrap(),
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        );
    }

    #[test]
    fn meshlet_indices_expand_flip_and_are_checked() {
        const IB: u64 = 0x10_0000;
        let table: Vec<u16> = vec![7, 8, 9, 10, 11, 12];
        let entries = [tri(0, [0, 1, 2]), tri(1, [0, 1, 3])];
        let mut memory = Memory::default();
        memory
            .0
            .insert(IB, stream(&[(0, 0), (0, 2)], 2, &entries, &table));
        let read = |va: u64, len: usize| memory.read(va, len);
        let (out, info) = meshlet_indices(&read, IB, 2, false).unwrap();
        assert_eq!(out, [[7, 8, 9], [9, 10, 12]]);
        assert_eq!((info.meshlet_count, info.h1), (2, 2));
        let (out, _) = meshlet_indices(&read, IB, 2, true).unwrap();
        assert_eq!(out, [[9, 8, 7], [12, 10, 9]], "0x8000: (i2, i1, i0)");
        memory.0.insert(
            IB,
            stream(
                &[(0, 0), (0, 2)],
                3,
                &[entries[0], entries[1], tri(2, [0, 0, 0])],
                &table,
            ),
        );
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 3, false),
            Err(Reject::MeshletOutOfRange {
                triangle: 2,
                meshlet: 2,
                count: 2
            })
        );
        memory
            .0
            .insert(IB, stream(&[(0, 0), (0, 2)], 2, &entries, &table[..5]));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 2, false),
            Err(Reject::Unreadable(Part::Table))
        );
        assert_eq!(
            meshlet_indices(&read, 0x9000, 1, false),
            Err(Reject::Unreadable(Part::IndexHeader))
        );
    }

    #[test]
    fn vbase_bit_16_reaches_the_table() {
        const IB: u64 = 0x20_0000;
        let mut table = vec![0u16; 0x1_0003];
        table[0x1_0000..].copy_from_slice(&[3, 4, 5]);
        let mut memory = Memory::default();
        memory
            .0
            .insert(IB, stream(&[(0x4000, 0)], 1, &[tri(0, [0, 1, 2])], &table));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 1, false).unwrap().0,
            [[3, 4, 5]]
        );
        assert_eq!(vbase(0, 0x1234), 0x1234);
        assert_eq!(vbase(0x4000, 0x1234), 0x1_1234);
    }

    #[test]
    fn geometry_from_bytes_end_to_end_and_oob_fail_closed() {
        const VB: u64 = 0x4000_0020;
        const IB: u64 = 0x5000_0000;
        let mut memory = Memory::default();
        let mut vb = header([1.0, 2.0, 3.0], 0, [0.03125, 0.0625, 2.0]).to_vec();
        for (a, b, c) in [(0, 0, 0), (2, 4, 1), (0xff_ffff, 0x80_0000, 0xffff)] {
            vb.extend(words(&pack(a, b, c)));
        }
        memory.0.insert(VB - 32, vb);
        memory
            .0
            .insert(IB, stream(&[(0, 0)], 1, &[tri(0, [0, 1, 2])], &[0, 1, 2]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let plan = DecodePlan {
            q16: true,
            indices: Indices::Meshlet,
            raw_stride: 0x8008,
            vertex_va: VB,
            index_va: IB,
            vertex_count: 3,
            triangle_count: 1,
        };
        let out = decode(&plan, &read).unwrap();
        let expect = [
            [3.0, 2.0, 1.0],
            [5.0, 2.25, 1.0625],
            [
                3.0 + 2.0 * 65535.0,
                2.0 + 0.0625 * 8_388_608.0,
                1.0 + 0.03125 * 16_777_215.0,
            ],
        ];
        let floats: Vec<u8> = expect
            .iter()
            .flatten()
            .flat_map(|f: &f32| f.to_le_bytes())
            .collect();
        assert_eq!(out.vertices.as_deref(), Some(&floats[..]));
        assert_eq!(
            out.indices.as_deref(),
            Some(&[2u8, 0, 1, 0, 0, 0][..]),
            "flipped: (2, 1, 0)"
        );
        assert_eq!((out.used, out.past), (Some(3), false));

        // Formula A: index past VertexCount still decodes max_idx+1 vertices.
        let past_plan = DecodePlan {
            vertex_count: 2,
            ..plan
        };
        let past = decode(&past_plan, &read).unwrap();
        assert_eq!((past.used, past.past), (Some(3), true));
        assert_eq!(past.vertices, out.vertices);

        // Index past readable memory: fail-closed.
        memory
            .0
            .insert(IB, stream(&[(0, 0)], 1, &[tri(0, [0, 1, 2])], &[0, 1, 3]));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            decode(
                &DecodePlan {
                    vertex_count: 4,
                    ..plan
                },
                &read
            ),
            Err(Reject::Unreadable(Part::Vertices))
        );

        // Missing header: fail-closed.
        let mut missing = Memory::default();
        missing.0.insert(VB, memory.read(VB, 24).unwrap());
        missing
            .0
            .insert(IB, memory.read(IB, 12 + 16 + 4 + 6).unwrap_or_default());
        let read_missing = |va: u64, len: usize| missing.read(va, len);
        assert_eq!(
            decode(&plan, &read_missing),
            Err(Reject::Unreadable(Part::Header))
        );

        // Zero stride: fail-closed.
        assert_eq!(
            decode(
                &DecodePlan {
                    raw_stride: 0x8000,
                    ..plan
                },
                &read
            ),
            Err(Reject::StrideZero)
        );
    }

    #[test]
    fn static_decode_cache_reuses_entries() {
        cache_clear();
        const VB: u64 = 0x4000_0020;
        const IB: u64 = 0x5000_0000;
        let mut memory = Memory::default();
        let mut vb = header([0.0; 3], 2, [1.0; 3]).to_vec();
        vb.extend(words(&pack(1, 2, 3)));
        memory.0.insert(VB - 32, vb);
        memory
            .0
            .insert(IB, stream(&[(0, 0)], 1, &[tri(0, [0, 0, 0])], &[0, 0, 0]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let plan = DecodePlan {
            q16: true,
            indices: Indices::Meshlet,
            raw_stride: 8,
            vertex_va: VB,
            index_va: IB,
            vertex_count: 1,
            triangle_count: 1,
        };
        let g = HwRtGeometry {
            flags: 0,
            transform_va: 0,
            index_format: dxgi::R16_TYPELESS,
            vertex_format: dxgi::R32G32_FLOAT,
            index_count: 3,
            vertex_count: 1,
            index_va: IB,
            vertex_va: VB,
            vertex_stride: 8,
        };
        let sig = content_signature(&g);
        let a = decode_cached(sig, &plan, &read, true).unwrap();
        let b = decode_cached(sig, &plan, &read, true).unwrap();
        assert_eq!(a, b);
        let (hits, misses, entries) = cache_stats();
        assert_eq!(entries, 1);
        assert_eq!(misses, 1);
        // Second lookup via cache_get counts a hit.
        assert!(cache_get(sig).is_some());
        let (hits2, _, _) = cache_stats();
        assert!(hits2 > hits);
        cache_clear();
    }

    #[test]
    fn typed_indices_parse_and_give_their_largest() {
        let u16s: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(parse_indices(&u16s, 2), [0, 1, 2, 2, 1, 3]);
        assert_eq!(index_max(&u16s, 2), Some(3));
        assert_eq!(used_vertices(2047), Some(2048));
        assert_eq!(used_vertices(u32::MAX), None);
    }
}
