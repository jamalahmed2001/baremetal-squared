//! The contracts between the lifted node test and the RT host. The host
//! writes the structure images in C3.1, publishes them through C4, and
//! passes hit metadata to the title through the lift in C5.
//!
//! # C3.1: a structure image in title memory
//!
//! At a structure's destination address (`Dest`, on 256 bytes) the host
//! writes, in place of the console builder's structure:
//!
//! ```text
//! +0x000  dw0: version 6 in the low half, structure marks in the high half
//! +0x004  dw1: last 64-byte node index (image length / 64 - 1)
//! +0x00c  dw3: element count
//! +0x030  dw12: ROOT_POINTER (0x25)
//! +0x034  dw13: payload offset (0x180)
//! +0x038  dw14: BLAS parent-table bias (0x60), zero for TLAS
//! +0x040  u32 STUB_MAGIC 'VRT1'
//! +0x044  u32 slot: a top level 1..=8, a bottom level 0
//! +0x048  u64 MTLResourceID, u32 generation, u32 instance count
//! +0x100  an empty 32-bit box node (128 bytes, four 0xffffffff children)
//! +0x180  top level: instance node i at INSTANCE_BASE + INSTANCE_STRIDE * i (RDNA2 layout)
//!         bottom level: one geometry flag byte per geometry, in guest order
//! ```
//!
//! # C4: the host's structures in the view heap
//!
//! Heap slot `user[USER_HW_RT_TLAS] + slot` (slots 0..=8) holds a descriptor
//! table entry whose address is that slot's
//! `IRRaytracingAccelerationStructureGPUHeader`; slot 0 is an empty top level.
//!
//! # C5: what a candidate is
//!
//! Metal instance ordinal i is RDNA2 instance node i; a candidate's geometry
//! and primitive index are the D3D12 geometry description's and the
//! triangle's. A triangle node's metadata dwords, which the title's code
//! reads after the node test, are made from the candidate ([`triangle_dwords`]).

/// `RootType::Constants` user-data index of the heap slot of the host's
/// structure slot 0 ([`crate::emit::USER_HW_RT_TLAS`], C4).
pub use crate::emit::USER_HW_RT_TLAS as USER_RT_BASE;

/// Top-level slots the host keeps: 1..=8; slot 0 is the empty top level.
pub const TOP_SLOTS: u32 = 8;

/// The byte of the image's stub: magic, then the slot.
pub const STUB: u32 = 0x40;
/// 'VRT1', little-endian, at [`STUB`].
pub const STUB_MAGIC: u32 = 0x3154_5256;
/// The slot dword (C3 `+0x44`).
pub const STUB_SLOT: u32 = 0x44;
/// Where the image's root node (an empty 32-bit box) lies.
pub const IMAGE_ROOT: u32 = 0x100;
/// The root's pointer, as header dword 12 holds it: `(IMAGE_ROOT >> 3) | 5`.
pub const ROOT_POINTER: u32 = (IMAGE_ROOT >> 3) | 5;
/// The top level's first instance node.
pub const INSTANCE_BASE: u32 = 0x180;
/// Bytes per instance node.
pub const INSTANCE_STRIDE: u32 = 128;
/// Instance dword holding the contribution index and, in bits 31:24, flags.
pub const INSTANCE_FLAGS_OFFSET: u32 = 52;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE` in that dword.
pub const INSTANCE_FRONT_CCW: u32 = 0x2 << 24;

/// The lifted node test's own pointers into an image (they name bytes of the
/// image's root box, which the console's node test of a 32-bit box never reads
/// past byte 112):
///
/// - the mark, which the title's loop keeps on its stack while a candidate is
///   judged: the root under the 16-bit box kind;
/// - a bottom level's one triangle node, the candidate: 64 bytes into the root box.
pub const MARK_POINTER: u32 = IMAGE_ROOT >> 3 | 4;
/// See [`MARK_POINTER`].
pub const TRIANGLE: u32 = IMAGE_ROOT + 0x40;
/// See [`MARK_POINTER`]: kind 0, the node's first triangle.
pub const TRIANGLE_POINTER: u32 = TRIANGLE >> 3;

/// The child pointer of top-level instance node `index` (relative to the image).
pub const fn instance_pointer(index: u32) -> u32 {
    (INSTANCE_BASE + INSTANCE_STRIDE * index) >> 3 | 6
}

/// The descriptor of a title-memory structure every lifted node test uses
/// (M0 §1.2, all 716 sites): dwords 1 to 3 (box sorting, no size limit, a
/// ray-tracing structure returning barycentrics); dword 0 is 0 for the
/// 64-bit form (the pointer is absolute).
pub const DESCRIPTOR: [u32; 4] = [0, 0x8000_0000, 0xffff_ffff, 0x8900_03ff];

/// `base = (word0 | (word1 & 0xff) << 32) << 8` plus `(pointer >> 3) << 6`.
/// 64-bit form: `word0 = 0`, address folded into the pointer.
pub const fn node_address(word0: u32, word1: u32, pointer: u64) -> u64 {
    let base = ((word1 as u64 & 0xff) << 32 | word0 as u64) << 8;
    base.wrapping_add((pointer >> 3) << 6)
}

/// Absolute 64-bit pointer for a relative child of 256-aligned `image`.
pub const fn absolute_pointer(image: u64, relative: u32) -> u64 {
    (image >> 3) + relative as u64
}

/// Stub VA for a VRT1-aligned node (`IMAGE_ROOT` low 0 / `TRIANGLE` low 0x40).
/// `None` otherwise — never use bare `base + STUB` when base may be 0.
pub const fn stub_addr(node_addr: u64) -> Option<u64> {
    let back = match node_addr & 0xff {
        0 => (IMAGE_ROOT - STUB) as u64,
        b if b == (TRIANGLE & 0xff) as u64 => (TRIANGLE - STUB) as u64,
        _ => return None,
    };
    Some(node_addr.wrapping_sub(back))
}

/// The four dwords at bytes 48..64 of the given triangle node (C5): the
/// geometry index over the opaque bit (`D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE`,
/// which the title's code reads: an opaque triangle is accepted without its
/// material judgment), the primitive index, no second triangle, the
/// triangle's vertex selector.
///
/// The bit is 0 for a candidate: the hardware gives as candidates only the
/// triangles it does not take as opaque (all of them under
/// `RAY_FLAG_FORCE_NON_OPAQUE`), and the title judges each. It is 1 for the
/// hit the query committed itself ([`SHOWN`]), which only an opaque
/// triangle is.
pub const fn triangle_dwords(geometry: u32, primitive: u32, opaque: bool) -> [u32; 4] {
    [geometry << 8 | opaque as u32, primitive, u32::MAX, 0x89]
}

/// The bytes of an image's root box that hold its four child pointers.
pub const IMAGE_CHILDREN: std::ops::Range<u32> = IMAGE_ROOT..IMAGE_ROOT + 0x10;

/// The lifted node test's state (its low dword): nothing traced, or the
/// query done.
pub const DONE: u32 = 0;
/// A candidate waits for its bottom level.
pub const WAITS: u32 = 1;
/// The wave-coherent family: the wave elected the candidate's instance.
pub const ELECTED: u32 = 2;
/// Any state above: the address of the triangle node given to the title
/// (64 bytes into a bottom-level image's root box, so at least `0x140`).
pub const GIVEN_ABOVE: u32 = 3;

/// A flag beside the state: the hit the title is shown is the one the query
/// committed itself (an opaque triangle, not a candidate).
pub const SHOWN: u32 = 1;

/// Software triangle miss `(+inf, 1, 0, 0)` — never `0xffffffff` (NaN → green).
pub const TRIANGLE_MISS: [u32; 4] = [
    f32::INFINITY.to_bits(),
    1.0f32.to_bits(),
    0,
    0,
];

/// Triangle hit as `[t_num, t_den, i_num, j_num]`; back-face negates all three
/// numerators with `t_den = -1` so title ratios stay ≥ 0 (software `bvh_triangle`).
pub fn candidate_dwords(t: f32, u: f32, v: f32, front: bool) -> [u32; 4] {
    let den = if front { 1.0f32 } else { -1.0 };
    [
        (t * den).to_bits(),
        den.to_bits(),
        (u * den).to_bits(),
        (v * den).to_bits(),
    ]
}

/// [`candidate_dwords`], or [`TRIANGLE_MISS`] when `t`/`u`/`v` are unusable.
pub fn triangle_hit_dwords(t: f32, u: f32, v: f32, front: bool) -> [u32; 4] {
    if !(t.is_finite() && t > 0.0 && u.is_finite() && v.is_finite()) {
        return TRIANGLE_MISS;
    }
    candidate_dwords(t, u, v, front)
}
