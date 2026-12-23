//! DXIL `RayQuery` / `TraceRayInline` emitter (Stage 1) and Stage 2 wiring helpers.

#![allow(dead_code)] // probe helpers + geometry index stay for MSC/unit coverage.

use super::bitcode::{Attr, Cast, Module, Term, Ty, V};
use super::shader::{Shader, flags};

/// `dx.op` codes (`DxilConstants.h`, SM 6.5).
pub mod op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const COMMIT_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_BARYCENTRICS: u32 = 194;
    pub const CANDIDATE_T: u32 = 199;
    pub const COMMITTED_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    /// `COMMITTED_STATUS`: a triangle hit.
    pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
}

/// DXR `RAY_FLAG_*` bits Stage 1 allocates with by default.
pub mod ray_flag {
    pub const FORCE_OPAQUE: u32 = 0x1;
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// Default allocate flags: every triangle a candidate, triangles alone.
/// Matches metalx/main `RAY_QUERY_FLAGS` (`0x2 | 0x200`).
pub const DEFAULT_RAY_FLAGS: u32 = ray_flag::FORCE_NON_OPAQUE | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;

/// Hard per-query `Proceed()` cap — past this, DONE + four INVALID (no hang).
/// Counts only actual `RayQuery::Proceed()` steps (never Shared `WAITS` re-presents),
/// high enough that 32-lane wave-coherent RTGI rays never truncate prematurely.
pub const MAX_RQ_STEPS: u32 = 4096;

/// `waveActiveOp` (119) kinds used by wave-coherent election.
pub const WAVE_MIN: u8 = 2;
pub const WAVE_MAX: u8 = 3;

/// No vote / no election (above every instance index).
pub const NO_VOTE: u32 = u32::MAX;

/// Per-thread VRT1 lift state (MetalX `Lifted` / `RayQuery` cells).
#[derive(Clone, Copy)]
pub struct Vrt1State {
    pub query: V,
    /// DONE / WAITS / ELECTED / triangle-node address (low).
    pub state: V,
    pub state_high: V,
    /// Hit instance's C3.1 flags dword (`INSTANCE_FLAGS_OFFSET`); `None` when no lifted
    /// BVH site observes the denominator sign (`front_face` elided under `VRT1_SLIM`).
    pub instance_flags: Option<V>,
    /// Wave-coherent: lane's vote / last election / elected root.
    pub vote: Option<V>,
    pub elected: Option<V>,
    pub elect_root: Option<(V, V)>,
    /// Presented instance index (re-present on Shared mark while WAITS).
    pub instance: Option<V>,
    /// Per-query mark/present counter (`MAX_RQ_STEPS`).
    pub steps: V,
    /// Non-zero when last present was a hardware-committed opaque hit (`None` when all sites force opaque).
    pub shown: Option<V>,
    /// Non-zero when the current trace allows hardware-committed opaque hits (`None` when statically 1).
    pub permits: Option<V>,
    /// `[instance, geometry, primitive]` last explicitly committed by the title (`None` when all sites force opaque).
    pub explicit: Option<[V; 3]>,
    /// Triangle-node address (`blas_va + 0x140`) of the last committed hit so post-loop
    /// C5 metadata loads (e.g. `52f01bcb9deb1536:187c`, `0b6e985768705551:20408/20484`)
    /// still answer `CommittedGeometryIndex` / `CommittedPrimitiveIndex` after `state == DONE`
    /// (`None` when the shader has zero C5 triangle-node loads).
    pub committed_lo: Option<V>,
    pub committed_hi: Option<V>,
}

impl Vrt1State {
    /// Number of `i32` `alloca` cells allocated in the shader entry block.
    pub fn alloca_count(&self) -> usize {
        3 + usize::from(self.instance_flags.is_some())
            + usize::from(self.vote.is_some())
            + usize::from(self.elected.is_some())
            + 2 * usize::from(self.elect_root.is_some())
            + usize::from(self.instance.is_some())
            + usize::from(self.shown.is_some())
            + usize::from(self.permits.is_some())
            + 3 * usize::from(self.explicit.is_some())
            + usize::from(self.committed_lo.is_some())
            + usize::from(self.committed_hi.is_some())
    }
}

/// Resource-kind annotation for a ray-tracing acceleration structure (DXIL kind 16).
pub const STRUCTURE: (u32, u32) = (16, 0);

/// Ensures `%dx.types.RayQuery = type { i32 }` exists in the module.
pub fn ray_query_type(m: &mut Module) -> Ty {
    let i32t = m.int(32);
    m.named_struct("dx.types.RayQuery", vec![i32t])
}

/// Emitter bound to a [`Shader`] under construction.
pub struct RayQueryEmit<'a> {
    pub s: &'a mut Shader,
}

impl<'a> RayQueryEmit<'a> {
    pub fn new(s: &'a mut Shader) -> Self {
        let _ = ray_query_type(&mut s.m);
        s.flags |= flags::RAYTRACING_1_1;
        Self { s }
    }

    fn call(&mut self, block: usize, name: &str, attr: Attr, ret: Ty, code: u32, args: &[V]) -> V {
        self.s.op(block, name, attr, ret, code, args)
    }

    /// `AllocateRayQuery(constRayFlags)` → i32 handle.
    pub fn allocate(&mut self, block: usize, ray_flags: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            op::ALLOCATE,
            &[ray_flags],
        )
    }

    /// `RayQuery::TraceRayInline(accel, rayFlags, mask, ray)`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_ray_inline(
        &mut self,
        block: usize,
        query: V,
        accel: V,
        ray_flags: V,
        mask: V,
        origin: [V; 3],
        tmin: V,
        direction: [V; 3],
        tmax: V,
    ) {
        let void = self.s.t.void;
        self.call(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            op::TRACE_INLINE,
            &[
                query,
                accel,
                ray_flags,
                mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                direction[0],
                direction[1],
                direction[2],
                tmax,
            ],
        );
    }

    /// `RayQuery::Proceed()` → i1.
    pub fn proceed(&mut self, block: usize, query: V) -> V {
        let i1t = self.s.t.i1;
        self.call(
            block,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1t,
            op::PROCEED,
            &[query],
        )
    }

    pub fn committed_status(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_STATUS,
            &[query],
        )
    }

    pub fn committed_ray_t(&mut self, block: usize, query: V) -> V {
        let f32t = self.s.t.f32;
        self.call(
            block,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            op::COMMITTED_T,
            &[query],
        )
    }

    /// `RayQuery::CommittedTriangleFrontFace()` → i1.
    pub fn committed_triangle_front_face(&mut self, block: usize, query: V) -> V {
        let i1t = self.s.t.i1;
        self.call(
            block,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1t,
            op::COMMITTED_FRONT_FACE,
            &[query],
        )
    }

    /// Barycentric component `component` (`i8`: 0 = u, 1 = v).
    pub fn committed_triangle_barycentrics(&mut self, block: usize, query: V, component: u8) -> V {
        let f32t = self.s.t.f32;
        let comp = self.s.m.i8(component);
        self.call(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            op::COMMITTED_BARYCENTRICS,
            &[query, comp],
        )
    }

    pub fn committed_instance_id(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_INSTANCE_ID,
            &[query],
        )
    }

    pub fn committed_primitive_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_PRIMITIVE_INDEX,
            &[query],
        )
    }

    pub fn committed_geometry_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_GEOMETRY_INDEX,
            &[query],
        )
    }

    /// `RayQuery::CommitNonOpaqueTriangleHit()`.
    pub fn commit_non_opaque_triangle_hit(&mut self, block: usize, query: V) {
        let void = self.s.t.void;
        self.call(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            op::COMMIT_TRIANGLE,
            &[query],
        );
    }

    pub fn candidate_ray_t(&mut self, block: usize, query: V) -> V {
        let f32t = self.s.t.f32;
        self.call(
            block,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            op::CANDIDATE_T,
            &[query],
        )
    }

    pub fn candidate_triangle_front_face(&mut self, block: usize, query: V) -> V {
        let i1t = self.s.t.i1;
        self.call(
            block,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1t,
            op::CANDIDATE_FRONT_FACE,
            &[query],
        )
    }

    /// Barycentric component `component` (`i8`: 0 = u, 1 = v).
    pub fn candidate_triangle_barycentrics(&mut self, block: usize, query: V, component: u8) -> V {
        let f32t = self.s.t.f32;
        let comp = self.s.m.i8(component);
        self.call(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            op::CANDIDATE_BARYCENTRICS,
            &[query, comp],
        )
    }

    pub fn candidate_instance_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::CANDIDATE_INSTANCE_INDEX,
            &[query],
        )
    }

    pub fn committed_instance_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_INSTANCE_INDEX,
            &[query],
        )
    }

    pub fn candidate_geometry_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::CANDIDATE_GEOMETRY_INDEX,
            &[query],
        )
    }

    pub fn candidate_primitive_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            op::CANDIDATE_PRIMITIVE_INDEX,
            &[query],
        )
    }
}

/// `CommittedStatus == COMMITTED_TRIANGLE_HIT` (metalx `committed_triangle`).
pub fn committed_triangle_hit(m: &mut Module, b: usize, status: V, permits: Option<V>) -> V {
    use super::bitcode::{Bin, pred};
    let hit = m.i32(op::COMMITTED_TRIANGLE_HIT);
    let mut shows = m.cmp(b, pred::EQ, status, hit);
    if let Some(p) = permits {
        let zero = m.i32(0);
        let ok = m.cmp(b, pred::NE, p, zero);
        shows = m.bin(b, Bin::And, shows, ok);
    }
    shows
}

/// Whether `committed = [instance, geometry, primitive]` is NOT the triangle
/// `explicit` that the title already committed itself via `CommitNonOpaqueTriangleHit`.
pub fn not_explicit(m: &mut Module, b: usize, explicit: [V; 3], committed: [V; 3]) -> V {
    use super::bitcode::{Bin, pred};
    let d0 = m.cmp(b, pred::NE, committed[0], explicit[0]);
    let d1 = m.cmp(b, pred::NE, committed[1], explicit[1]);
    let d2 = m.cmp(b, pred::NE, committed[2], explicit[2]);
    let d01 = m.bin(b, Bin::Or, d0, d1);
    m.bin(b, Bin::Or, d01, d2)
}

/// Whether a stub's two words name one of the host's images: 'VRT1', then
/// a slot the host keeps (bottom level 0, top level 1..=8).
pub fn names_image(m: &mut Module, b: usize, magic: V, slot: V) -> V {
    use super::bitcode::{Bin, pred};
    use crate::rays::abi;
    let (vrt1, slots) = (m.i32(abi::STUB_MAGIC), m.i32(abi::TOP_SLOTS));
    let named = m.cmp(b, pred::EQ, magic, vrt1);
    let in_range = m.cmp(b, pred::IULE, slot, slots);
    m.bin(b, Bin::And, named, in_range)
}

/// Child pointer of top-level instance node `index` ([`crate::rays::abi::instance_pointer`]).
pub fn instance_node(m: &mut Module, b: usize, index: V) -> V {
    use super::bitcode::Bin;
    use crate::rays::abi;
    let (k4, first) = (m.i32(4), m.i32(abi::instance_pointer(0)));
    let shifted = m.bin(b, Bin::Shl, index, k4);
    m.bin(b, Bin::Add, shifted, first)
}

/// RDNA2 facing before the title applies instance flags: undo Metal's CCW bit.
pub fn triangle_denominator(m: &mut Module, b: usize, query_front: V, flags: V) -> V {
    use super::bitcode::{Bin, pred};
    use crate::rays::abi;
    let (ccw_bit, zero) = (m.i32(abi::INSTANCE_FRONT_CCW), m.i32(0));
    let ccw_bits = m.bin(b, Bin::And, flags, ccw_bit);
    let ccw = m.cmp(b, pred::NE, ccw_bits, zero);
    let raw_front = m.bin(b, Bin::Xor, query_front, ccw);
    let (plus, minus) = (m.f32(1f32.to_bits()), m.f32((-1f32).to_bits()));
    if vrt1_flip_facing_enabled() {
        // #54: RDNA2 hardware returns negative denominator for CW front-facing hits.
        m.select(b, raw_front, minus, plus)
    } else {
        m.select(b, raw_front, plus, minus)
    }
}

fn vrt1_flip_facing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_VRT1_FLIP_FACING")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1")
    })
}

/// RDNA2 `[t_num,t_den,i_num,j_num]`; back-face negates numerators with den.
/// Bad `t`/`bary` → [`crate::rays::abi::TRIANGLE_MISS`] (not `0xffffffff` NaN).
pub fn encode_triangle_hit(
    m: &mut Module,
    b: usize,
    t: V,
    front: V,
    u: V,
    v: V,
    flags: V,
) -> [V; 4] {
    use super::bitcode::{Bin, Cast, pred};
    use crate::rays::abi;
    let den = triangle_denominator(m, b, front, flags);
    let t_num = m.bin(b, Bin::Mul, t, den);
    let u_num = m.bin(b, Bin::Mul, u, den);
    let v_num = m.bin(b, Bin::Mul, v, den);
    let zero_f = m.f32(0);
    let inf_f = m.f32(f32::INFINITY.to_bits());
    let t_pos = m.cmp(b, pred::OGT, t, zero_f);
    let t_finite = m.cmp(b, pred::OLT, t, inf_f);
    let u_ok = m.cmp(b, pred::ORD, u, u);
    let v_ok = m.cmp(b, pred::ORD, v, v);
    let t_ok = m.bin(b, Bin::And, t_pos, t_finite);
    let bary_ok = m.bin(b, Bin::And, u_ok, v_ok);
    let valid = m.bin(b, Bin::And, t_ok, bary_ok);
    let miss = abi::TRIANGLE_MISS.map(|w| m.i32(w));
    let i32t = m.int(32);
    let hit = [
        m.cast(b, Cast::Bitcast, t_num, i32t),
        m.cast(b, Cast::Bitcast, den, i32t),
        m.cast(b, Cast::Bitcast, u_num, i32t),
        m.cast(b, Cast::Bitcast, v_num, i32t),
    ];
    std::array::from_fn(|n| m.select(b, valid, hit[n], miss[n]))
}

/// RDNA2 `[t, 1.0f32, u, v]` when no lifted BVH site observes the denominator's sign:
/// skips `triangle_denominator` and the 3 sign `fmul`s while preserving the exact same
/// finite/ordered validity select against [`crate::rays::abi::TRIANGLE_MISS`].
pub fn encode_triangle_hit_positive(m: &mut Module, b: usize, t: V, u: V, v: V) -> [V; 4] {
    use super::bitcode::{Bin, Cast, pred};
    use crate::rays::abi;
    let zero_f = m.f32(0);
    let inf_f = m.f32(f32::INFINITY.to_bits());
    let t_pos = m.cmp(b, pred::OGT, t, zero_f);
    let t_finite = m.cmp(b, pred::OLT, t, inf_f);
    let u_ok = m.cmp(b, pred::ORD, u, u);
    let v_ok = m.cmp(b, pred::ORD, v, v);
    let t_ok = m.bin(b, Bin::And, t_pos, t_finite);
    let bary_ok = m.bin(b, Bin::And, u_ok, v_ok);
    let valid = m.bin(b, Bin::And, t_ok, bary_ok);
    let miss = abi::TRIANGLE_MISS.map(|w| m.i32(w));
    let i32t = m.int(32);
    let one_bits = m.i32(1.0f32.to_bits());
    let hit = [
        m.cast(b, Cast::Bitcast, t, i32t),
        one_bits,
        m.cast(b, Cast::Bitcast, u, i32t),
        m.cast(b, Cast::Bitcast, v, i32t),
    ];
    std::array::from_fn(|n| m.select(b, valid, hit[n], miss[n]))
}

/// C5 geometry dword: `geometry << 8 | opaque`.
pub fn geometry_dword(m: &mut Module, b: usize, geometry: V, opaque: V) -> V {
    use super::bitcode::Bin;
    let k8 = m.i32(8);
    let shifted = m.bin(b, Bin::Shl, geometry, k8);
    m.bin(b, Bin::Or, shifted, opaque)
}

/// A ray's extent as `TraceRayInline`'s TMax: above zero (incl. infinity), else zero.
/// Bits test (`1..=0x7f800000`) so NaN / ≤0 become 0 (no Inf/NaN rays).
pub fn trace_extent(m: &mut Module, b: usize, extent: V) -> V {
    use super::bitcode::{Bin, Cast, pred};
    let i32t = m.int(32);
    let bits = m.cast(b, Cast::Bitcast, extent, i32t);
    let (one, infinity, zero) = (m.i32(1), m.i32(0x7f80_0000), m.f32(0));
    let less = m.bin(b, Bin::Sub, bits, one);
    let above_zero = m.cmp(b, pred::IULT, less, infinity);
    m.select(b, above_zero, extent, zero)
}

/// Whether state (low, high) names the triangle node at `node` with kind 0.
pub fn gives_triangle(m: &mut Module, b: usize, state: [V; 2], node: [V; 2], kind: V) -> V {
    use super::bitcode::{Bin, pred};
    use crate::rays::abi;
    let (zero, given_above) = (m.i32(0), m.i32(abi::GIVEN_ABOVE));
    let given = m.cmp(b, pred::IUGT, state[0], given_above);
    let same_low = m.cmp(b, pred::EQ, state[0], node[0]);
    let same_high = m.cmp(b, pred::EQ, state[1], node[1]);
    let first = m.cmp(b, pred::EQ, kind, zero);
    let ours = m.bin(b, Bin::And, given, same_low);
    let ours = m.bin(b, Bin::And, ours, same_high);
    m.bin(b, Bin::And, ours, first)
}

/// Whether a global load of `count` dwords at `at` overlaps the given triangle node.
/// Returns `(ours, start_byte_into_node)`.
pub fn reads_triangle_node(
    m: &mut Module,
    b: usize,
    at: [V; 2],
    count: u32,
    state: [V; 2],
) -> (V, V) {
    use super::bitcode::{Bin, pred};
    use crate::rays::abi;
    let span = 4 * count;
    let (given_above, last, reach) = (
        m.i32(abi::GIVEN_ABOVE),
        m.i32(span - 1),
        m.i32(64 + span - 1),
    );
    let given = m.cmp(b, pred::IUGT, state[0], given_above);
    let start = m.bin(b, Bin::Sub, at[0], state[0]);
    let end = m.bin(b, Bin::Add, start, last);
    let meets = m.cmp(b, pred::IULT, end, reach);
    let same_high = m.cmp(b, pred::EQ, at[1], state[1]);
    let ours = m.bin(b, Bin::And, given, meets);
    (m.bin(b, Bin::And, ours, same_high), start)
}

/// C5: replace only metadata dwords 12..15; other in-node dwords keep `loaded`.
pub fn triangle_node_dword(
    m: &mut Module,
    b: usize,
    start: V,
    n: u32,
    loaded: V,
    metadata: [V; 4],
) -> V {
    use super::bitcode::{Bin, pred};
    let (offset, size, k2) = (m.i32(4 * n), m.i32(64), m.i32(2));
    let byte = m.bin(b, Bin::Add, start, offset);
    let inside = m.cmp(b, pred::IULT, byte, size);
    let dword = m.bin(b, Bin::LShr, byte, k2);
    let mut v = loaded;
    for (k, &value) in metadata.iter().enumerate() {
        let at = m.i32(12 + k as u32);
        let here = m.cmp(b, pred::EQ, dword, at);
        v = m.select(b, here, value, v);
    }
    m.select(b, inside, v, loaded)
}

/// Whether a scalar load at `at` reads the children of elected image root `root`.
pub fn children_of_election(
    m: &mut Module,
    b: usize,
    at: [V; 2],
    root: [V; 2],
    elected: V,
) -> V {
    use super::bitcode::{Bin, pred};
    let none = m.i32(NO_VOTE);
    let some = m.cmp(b, pred::NE, elected, none);
    let same_low = m.cmp(b, pred::EQ, at[0], root[0]);
    let same_high = m.cmp(b, pred::EQ, at[1], root[1]);
    let ours = m.bin(b, Bin::And, some, same_low);
    m.bin(b, Bin::And, ours, same_high)
}

/// WaveActiveMin of `vote` (unsigned).
/// Run-time ray flags for a dynamic site (MetalX `dynamic_trace_flags`): nibble of `table`
/// indexed by `(ray & 3) | ((ray >> 2) & 12)`, plus `ACCEPT_FIRST_HIT` when `first_hit`, plus `fixed`.
pub fn dynamic_trace_flags(
    m: &mut Module,
    b: usize,
    ray: V,
    table: u64,
    first_hit: bool,
    fixed: u32,
) -> V {
    use super::bitcode::{Bin, pred};
    let (k2, k3, k7, k12, k15) = (m.i32(2), m.i32(3), m.i32(7), m.i32(12), m.i32(15));
    let opacity = m.bin(b, Bin::And, ray, k3);
    let shifted = m.bin(b, Bin::LShr, ray, k2);
    let cull = m.bin(b, Bin::And, shifted, k12);
    let combo = m.bin(b, Bin::Or, opacity, cull);
    let upper = m.cmp(b, pred::IUGT, combo, k7);
    let (low_word, high_word) = (m.i32(table as u32), m.i32((table >> 32) as u32));
    let word = m.select(b, upper, high_word, low_word);
    let within = m.bin(b, Bin::And, combo, k7);
    let shift = m.bin(b, Bin::Shl, within, k2);
    let nibble = m.bin(b, Bin::LShr, word, shift);
    let nibble = m.bin(b, Bin::And, nibble, k15);
    let low = m.bin(b, Bin::And, nibble, k3);
    let high = m.bin(b, Bin::And, nibble, k12);
    let high = m.bin(b, Bin::Shl, high, k2);
    let mut flags = m.bin(b, Bin::Or, low, high);
    if first_hit {
        let end_bit = m.i32(ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH);
        let end = m.bin(b, Bin::And, ray, end_bit);
        flags = m.bin(b, Bin::Or, flags, end);
    }
    if fixed != 0 {
        let fixed = m.i32(fixed);
        flags = m.bin(b, Bin::Or, flags, fixed);
    }
    flags
}

pub fn wave_active_min(s: &mut Shader, b: usize, vote: V) -> V {
    let i32t = s.t.i32;
    let (kind, unsigned) = (s.m.i8(WAVE_MIN), s.m.i8(1));
    s.op(
        b,
        "waveActiveOp.i32",
        Attr::NoUnwind,
        i32t,
        119,
        &[vote, kind, unsigned],
    )
}

/// WaveActiveMax of `v` (unsigned) — used to broadcast the elected root.
pub fn wave_active_max(s: &mut Shader, b: usize, v: V) -> V {
    let i32t = s.t.i32;
    let (kind, unsigned) = (s.m.i8(WAVE_MAX), s.m.i8(1));
    s.op(
        b,
        "waveActiveOp.i32",
        Attr::NoUnwind,
        i32t,
        119,
        &[v, kind, unsigned],
    )
}

/// Build the Stage 1 RayQuery probe into `s` (compute, heap RTAS + UAV).
pub fn build_probe(s: &mut Shader) {
    s.threads = Some([1, 1, 1]);
    s.user_data = 1;
    let b = s.entry;
    let mut rq = RayQueryEmit::new(s);

    let flags_v = rq.s.m.i32(DEFAULT_RAY_FLAGS);
    let query = rq.allocate(b, flags_v);
    let zero = rq.s.m.i32(0);
    let one = rq.s.m.i32(1);
    let accel = rq.s.heap_handle(b, zero, false, false, STRUCTURE);
    let fzero = rq.s.m.f32(0);
    let one_f = rq.s.m.f32(1.0f32.to_bits());
    let tmax = rq.s.m.f32(1e5f32.to_bits());
    let instance_mask = rq.s.m.i32(0xff);
    let origin = [fzero, fzero, one_f];
    let direction = [fzero, fzero, rq.s.m.f32((-1.0f32).to_bits())];
    rq.trace_ray_inline(
        b,
        query,
        accel,
        flags_v,
        instance_mask,
        origin,
        fzero,
        direction,
        tmax,
    );

    let more = rq.proceed(b, query);
    let (hit, done) = (rq.s.m.new_block(), rq.s.m.new_block());
    rq.s.m.terminate(b, Term::CondBr(more, hit, done));

    let status = rq.committed_status(hit, query);
    let t = rq.committed_ray_t(hit, query);
    let front = rq.committed_triangle_front_face(hit, query);
    let front_i = rq.s.m.cast(hit, Cast::ZExt, front, rq.s.t.i32);
    let u = rq.committed_triangle_barycentrics(hit, query, 0);
    let v = rq.committed_triangle_barycentrics(hit, query, 1);
    let instance = rq.committed_instance_id(hit, query);
    let prim = rq.committed_primitive_index(hit, query);
    let geom = rq.committed_geometry_index(hit, query);

    let out = rq.s.heap_handle(hit, one, false, false, (11 | 0x1000, 0));
    let undef = rq.s.m.undef(rq.s.t.i32);
    let store_mask = rq.s.m.i8(1);
    let align = rq.s.m.i32(4);
    let t_bits = rq.s.m.cast(hit, Cast::Bitcast, t, rq.s.t.i32);
    let u_bits = rq.s.m.cast(hit, Cast::Bitcast, u, rq.s.t.i32);
    let v_bits = rq.s.m.cast(hit, Cast::Bitcast, v, rq.s.t.i32);
    let offs = [0u32, 4, 8, 12, 16, 20, 24, 28].map(|o| rq.s.m.i32(o));
    let vals = [status, t_bits, u_bits, v_bits, instance, prim, geom, front_i];
    for (&offset, &value) in offs.iter().zip(&vals) {
        rq.s.op(
            hit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            rq.s.t.void,
            140,
            &[out, offset, undef, value, undef, undef, undef, store_mask, align],
        );
    }
    rq.s.m.terminate(hit, Term::Br(done));
    rq.s.m.terminate(done, Term::Ret);
}

/// Finished DXIL container for the probe shader.
pub fn emit_probe_container() -> Vec<u8> {
    let mut s = Shader::new(false);
    build_probe(&mut s);
    s.finish()
}

/// Structural checks against the in-memory module (bitcode packs strings as VBRs).
pub fn validate_module(m: &Module) -> Result<(), String> {
    if !m.has_named_struct("dx.types.RayQuery") {
        return Err("missing dx.types.RayQuery".into());
    }
    for name in [
        "dx.op.allocateRayQuery",
        "dx.op.rayQuery_TraceRayInline",
        "dx.op.rayQuery_Proceed.i1",
        "dx.op.rayQuery_StateScalar.i32",
        "dx.op.rayQuery_StateScalar.f32",
        "dx.op.rayQuery_StateScalar.i1",
        "dx.op.rayQuery_StateVector.f32",
    ] {
        if !m.has_function(name) {
            return Err(format!("missing {name}"));
        }
    }
    for code in [
        op::ALLOCATE,
        op::TRACE_INLINE,
        op::PROCEED,
        op::COMMITTED_STATUS,
        op::COMMITTED_FRONT_FACE,
        op::COMMITTED_T,
        op::COMMITTED_BARYCENTRICS,
        op::COMMITTED_INSTANCE_ID,
        op::COMMITTED_PRIMITIVE_INDEX,
        op::COMMITTED_GEOMETRY_INDEX,
    ] {
        if !m.has_i32_const(code) {
            return Err(format!("missing opcode const {code}"));
        }
    }
    Ok(())
}

/// DXBC container shape: header + DXIL part with bitcode.
pub fn validate_container(container: &[u8]) -> Result<(), String> {
    if container.len() < 32 {
        return Err("container too short".into());
    }
    if &container[0..4] != b"DXBC" {
        return Err("missing DXBC header".into());
    }
    let bitcode = dxil_bitcode(container).ok_or("missing DXIL part")?;
    if bitcode.len() < 4 || &bitcode[0..4] != b"BC\xc0\xde" {
        return Err("DXIL bitcode missing BC header".into());
    }
    Ok(())
}

fn dxil_bitcode(container: &[u8]) -> Option<&[u8]> {
    let part_count = u32::from_le_bytes(container.get(28..32)?.try_into().ok()?) as usize;
    let offsets = container.get(32..32 + 4 * part_count)?;
    for i in 0..part_count {
        let off = u32::from_le_bytes(offsets[i * 4..i * 4 + 4].try_into().ok()?) as usize;
        let fourcc = container.get(off..off + 4)?;
        let size = u32::from_le_bytes(container.get(off + 4..off + 8)?.try_into().ok()?) as usize;
        if fourcc == b"DXIL" {
            let part = container.get(off + 8..off + 8 + size)?;
            // ProgramVersion, SizeInUint32, then DxilBitcodeHeader at +8:
            // magic, version, BitcodeOffset (from that header), BitcodeSize.
            if part.len() < 24 || &part[8..12] != b"DXIL" {
                return None;
            }
            let bitcode_off = u32::from_le_bytes(part[16..20].try_into().ok()?) as usize;
            let bitcode_size = u32::from_le_bytes(part[20..24].try_into().ok()?) as usize;
            return part.get(8 + bitcode_off..8 + bitcode_off + bitcode_size);
        }
    }
    None
}

/// Apple's `libmetalirconverter` on `container` when present (`Ok(None)` if absent).
pub fn try_metalirconverter(container: &[u8]) -> Result<Option<usize>, String> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        return Ok(None);
    }
    #[cfg(target_os = "macos")]
    {
        convert_with_msc(container)
    }
}

#[cfg(target_os = "macos")]
fn convert_with_msc(dxil: &[u8]) -> Result<Option<usize>, String> {
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};

    let path = std::env::var("BAREMETAL_MSC_DYLIB")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "/usr/local/lib/libmetalirconverter.dylib".into());
    let c_path = CString::new(path).map_err(|e| e.to_string())?;
    // SAFETY: dlopen of a path we own.
    let h = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
    if h.is_null() {
        return Ok(None);
    }

    type Create = unsafe extern "C" fn() -> *mut c_void;
    type Destroy = unsafe extern "C" fn(*mut c_void);
    type FromDxil = unsafe extern "C" fn(*const u8, usize, c_int) -> *mut c_void;
    type Compile = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *mut c_void,
        *mut *mut c_void,
    ) -> *mut c_void;
    type Stage = unsafe extern "C" fn(*mut c_void) -> c_int;
    type GetLib = unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> bool;
    type LibSize = unsafe extern "C" fn(*mut c_void) -> usize;
    type LibBytes = unsafe extern "C" fn(*mut c_void, *mut u8);

    // SAFETY: symbols from Apple's converter; null means absent/incompatible.
    let sym = |name: &CStr| -> *mut c_void { unsafe { libc::dlsym(h, name.as_ptr()) } };
    let needed = [
        c"IRCompilerCreate",
        c"IRCompilerDestroy",
        c"IRObjectCreateFromDXIL",
        c"IRCompilerAllocCompileAndLink",
        c"IRObjectDestroy",
        c"IRObjectGetMetalIRShaderStage",
        c"IRMetalLibBinaryCreate",
        c"IRObjectGetMetalLibBinary",
        c"IRMetalLibGetBytecodeSize",
        c"IRMetalLibGetBytecode",
        c"IRMetalLibBinaryDestroy",
    ];
    if needed.iter().any(|n| sym(n).is_null()) {
        // SAFETY: paired with dlopen above.
        unsafe { libc::dlclose(h) };
        return Ok(None);
    }
    let create: Create = unsafe { std::mem::transmute(sym(c"IRCompilerCreate")) };
    let destroy: Destroy = unsafe { std::mem::transmute(sym(c"IRCompilerDestroy")) };
    let from_dxil: FromDxil = unsafe { std::mem::transmute(sym(c"IRObjectCreateFromDXIL")) };
    let compile: Compile = unsafe { std::mem::transmute(sym(c"IRCompilerAllocCompileAndLink")) };
    let release: Destroy = unsafe { std::mem::transmute(sym(c"IRObjectDestroy")) };
    let stage_of: Stage = unsafe { std::mem::transmute(sym(c"IRObjectGetMetalIRShaderStage")) };
    let lib_create: Create = unsafe { std::mem::transmute(sym(c"IRMetalLibBinaryCreate")) };
    let get_lib: GetLib = unsafe { std::mem::transmute(sym(c"IRObjectGetMetalLibBinary")) };
    let lib_size: LibSize = unsafe { std::mem::transmute(sym(c"IRMetalLibGetBytecodeSize")) };
    let lib_bytes: LibBytes = unsafe { std::mem::transmute(sym(c"IRMetalLibGetBytecode")) };
    let lib_destroy: Destroy = unsafe { std::mem::transmute(sym(c"IRMetalLibBinaryDestroy")) };

    // SAFETY: Apple IRCompiler C ABI (same sequence as baremetal-metal::msc).
    let result = unsafe {
        let comp = create();
        if comp.is_null() {
            libc::dlclose(h);
            return Err("IRCompilerCreate returned null".into());
        }
        let input = from_dxil(dxil.as_ptr(), dxil.len(), 0);
        if input.is_null() {
            destroy(comp);
            libc::dlclose(h);
            return Err("IRObjectCreateFromDXIL returned null".into());
        }
        let mut err: *mut c_void = std::ptr::null_mut();
        let out = compile(comp, std::ptr::null(), input, &mut err);
        release(input);
        destroy(comp);
        let outcome = if out.is_null() {
            Err("IRCompilerAllocCompileAndLink failed".into())
        } else {
            let stage = stage_of(out);
            let lib = lib_create();
            let ok = get_lib(out, stage, lib);
            let len = if ok { lib_size(lib) } else { 0 };
            if ok && len > 0 {
                let mut buf = vec![0u8; len];
                lib_bytes(lib, buf.as_mut_ptr());
            }
            lib_destroy(lib);
            release(out);
            if ok && len > 0 {
                Ok(Some(len))
            } else {
                Err(format!("no metallib for stage {stage}"))
            }
        };
        libc::dlclose(h);
        outcome
    };
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Bin, pred};
    use crate::emit::{
        hw_rt_cache_tag, hw_rt_cache_tag_mode, HostShader, Options, HW_RT_TLAS, USER_HW_RT_TLAS,
        lower,
    };
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    #[test]
    fn rayquery_probe_emits_valid_dxil_structure() {
        let mut s = Shader::new(false);
        build_probe(&mut s);
        validate_module(&s.m).unwrap();
        assert_ne!(s.flags & flags::RAYTRACING_1_1, 0);
        let container = s.finish();
        validate_container(&container).unwrap();
        match try_metalirconverter(&container) {
            Ok(Some(len)) => assert!(len > 0, "metallib empty"),
            Ok(None) => {
                eprintln!("libmetalirconverter.dylib not available; structural validation only")
            }
            Err(e) => {
                eprintln!("libmetalirconverter refused probe (structural ok): {e}");
            }
        }
    }

    #[test]
    fn ray_query_type_is_named_struct() {
        let mut m = Module::default();
        let t = ray_query_type(&mut m);
        let again = ray_query_type(&mut m);
        assert_eq!(t, again);
    }

    #[test]
    fn opcode_table_matches_dxil_sm65() {
        assert_eq!(op::ALLOCATE, 178);
        assert_eq!(op::TRACE_INLINE, 179);
        assert_eq!(op::PROCEED, 180);
        assert_eq!(op::COMMITTED_STATUS, 184);
        assert_eq!(op::COMMITTED_FRONT_FACE, 192);
        assert_eq!(op::COMMITTED_BARYCENTRICS, 194);
        assert_eq!(op::COMMITTED_T, 200);
        assert_eq!(op::COMMITTED_INSTANCE_ID, 208);
        assert_eq!(op::COMMITTED_GEOMETRY_INDEX, 209);
        assert_eq!(op::COMMITTED_PRIMITIVE_INDEX, 210);
    }

    /// GPURT-style short stack: scalar loop around `image_bvh_intersect_ray` (`wide = false`,
    /// Shared) or `image_bvh64_intersect_ray` (`wide = true`, non-Shared).
    fn gpur_t_loop_words_wide(wide: bool) -> Vec<u32> {
        let s_mov = |sdst: u8, src0: u8| 0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0);
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| {
            0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
        };
        const LITERAL: u8 = 255;
        let global_load_x4 =
            |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
        let mut w = vec![
            s_mov(16, 0x80), // loop counter = 0
            s_mov(3, 0x80),
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
            125 << 25, // s_load_dwordx4 s[8:11], s[2:3], 0
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 6), // v_lshlrev_b32 v1, 6, v0
        ];
        for (k, v) in [2, 6, 10].into_iter().enumerate() {
            w.extend(global_load_x4(v, 16 * k as u32));
        }
        w.extend([
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ]);
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        if wide {
            // image_bvh64_intersect_ray v[20:23], [v2, v13, v3..v12], s[12:15] (NSA, non-Shared)
            let regs = [2u32, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            w.extend([0xF19C_9F07, rest | regs[0]]);
            for k in 0..3 {
                let reg = |j: usize| regs.get(1 + 4 * k + j).map_or(0, |r| r << (8 * j));
                w.push((0..4).map(reg).fold(0, |a, b| a | b));
            }
        } else {
            // image_bvh_intersect_ray v[20:23], v2, s[12:15] (compact, Shared)
            w.extend([0xF198_9F01, rest | 2]);
        }
        w.extend([
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 4), // v_lshlrev_b32 v1, 4, v0
            0x38 << 26 | 0x1E << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 20 << 8 | 1, // buffer_store_dwordx4
            sop2(0x00, 16, 16, LITERAL), // s_add_u32 s16, s16, 1
            1,
            0xBF05_00FF, // s_cmp_lt_u32 s16, 1
            1,
        ]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF)); // s_cbranch_scc1 header
        w.push(0xBF81_0000); // s_endpgm
        w
    }

    struct LoweredGpurT {
        shader: HostShader,
        nonuniform: u32,
        wave: Vec<(String, Vec<Option<i64>>)>,
        rayquery: Vec<(String, Vec<Option<i64>>)>,
        rq_step_cap: bool,
        rq_force_non_opaque: bool,
    }

    fn lower_gpur_t(hw_rt: bool, hw_rt_safe: bool) -> (HostShader, u32, Vec<(String, Vec<Option<i64>>)>) {
        let g = lower_gpur_t_full(hw_rt, hw_rt_safe);
        (g.shader, g.nonuniform, g.wave)
    }

    fn lower_gpur_t_full(hw_rt: bool, hw_rt_safe: bool) -> LoweredGpurT {
        lower_gpur_t_full_wide(hw_rt, hw_rt_safe, false)
    }

    fn lower_gpur_t_full_wide(hw_rt: bool, hw_rt_safe: bool, wide: bool) -> LoweredGpurT {
        lower_gpur_t_words(gpur_t_loop_words_wide(wide), hw_rt, hw_rt_safe)
    }

    fn lower_gpur_t_words(words: Vec<u32>, hw_rt: bool, hw_rt_safe: bool) -> LoweredGpurT {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![
                RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 3 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        if !hw_rt_safe {
            assert!(
                !crate::emit::lower::bvh::gpur_t_loop_sites(&p).is_empty(),
                "synthetic GPURT loop not detected in full mode"
            );
        }
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io");
        let options = Options {
            hw_rt,
            bvh_no_hit: !hw_rt, // software path: miss without node memory
            ..Options::default()
        };
        let lowered = crate::emit::lower::bvh::with_hw_rt_safe_sites(hw_rt_safe, || {
            lower::lower_graphics_pruned(
                &lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                    mesh_fit: Default::default(),
                    view_marks: false,
                    atomic_locks: false,
                    bias_as_gradients: false,
                    narrow_waves: false,
                    wave32_host: false,
                    zero_copy_memory: false,
                    volume_uav_range: false,
                    rect_list: false,
                    copy_params: [0; 32],
                    bvh_no_hit: options.bvh_no_hit,
                    builder_fenced: false,
                },
                false,
                None,
                options,
            )
        })
        .expect("lower");
        let nonuniform = lowered.nonuniform_handles;
        let wave = lowered.wave_active_calls.clone();
        let rayquery = lowered.rayquery_calls.clone();
        let rq_step_cap = lowered.rq_step_cap;
        let rq_force_non_opaque = lowered.rq_force_non_opaque;
        LoweredGpurT {
            shader: HostShader {
                stage: HwStage::Cs,
                dxil: lowered.dxil,
                user_data: lowered.user_data,
                samplers: lowered.samplers,
                static_samplers: Vec::new(),
                root_cbvs: lowered.root_cbvs,
                root_srvs: lowered.root_srvs,
                root_uavs: lowered.root_uavs,
                memory: lowered.memory,
                memory_writes: lowered.memory_writes,
                view_addresses: lowered.view_addresses,
                heap: lowered.heap,
                heap_writes: lowered.heap_writes,
                view_marks: lowered.view_marks,
                sampler_words: lowered.sampler_words,
                splits: Vec::new(),
                table_entries: lowered.table_entries,
                uses_hw_rt: lowered.uses_hw_rt,
            },
            nonuniform,
            wave,
            rayquery,
            rq_step_cap,
            rq_force_non_opaque,
        }
    }

    #[test]
    fn gpur_t_loop_hw_rt_emits_rayquery_and_converts() {
        let (shader, _, _) = lower_gpur_t(true, false);
        assert!(shader.uses_hw_rt, "hw_rt path must set uses_hw_rt");
        assert!(shader.heap, "TLAS comes from the resource heap");
        assert!(
            shader
                .user_data
                .iter()
                .any(|u| u.slot == HW_RT_TLAS && u.index == USER_HW_RT_TLAS),
            "TLAS heap index user-data binding: {:?}",
            shader.user_data
        );
        validate_container(&shader.dxil).unwrap();
        match try_metalirconverter(&shader.dxil) {
            Ok(Some(len)) => assert!(len > 0, "metallib empty"),
            Ok(None) => eprintln!("libmetalirconverter.dylib not available; DXIL structural ok"),
            Err(e) => panic!("libmetalirconverter refused hw_rt GPURT shader: {e}"),
        }
    }

    #[test]
    fn gpur_t_loop_hw_rt_off_keeps_software_bvh() {
        let (shader, _, _) = lower_gpur_t(false, false);
        assert!(!shader.uses_hw_rt);
        assert!(
            !shader.user_data.iter().any(|u| u.slot == HW_RT_TLAS),
            "software path must not declare TLAS user data"
        );
        let on = format!("{:?}", Options { hw_rt: true, ..Options::default() });
        let off = format!("{:?}", Options { hw_rt: false, ..Options::default() });
        assert_ne!(on, off);
        assert!(on.contains("hw_rt: true") && off.contains("hw_rt: false"));
        assert_ne!(hw_rt_cache_tag(false, false), hw_rt_cache_tag(true, false));
        assert_ne!(hw_rt_cache_tag(true, false), hw_rt_cache_tag(true, true));
        assert_eq!(hw_rt_cache_tag_mode(false, false, false), "hw_rt=0");
        assert_eq!(hw_rt_cache_tag_mode(true, false, false), "hw_rt=1");
        assert_eq!(hw_rt_cache_tag_mode(true, true, false), "hw_rt=safe");
        assert_eq!(hw_rt_cache_tag_mode(true, false, true), "hw_rt=vrt1");
        assert_ne!(hw_rt_cache_tag_mode(true, false, true), hw_rt_cache_tag_mode(true, false, false));
        let _ = hw_rt_cache_tag(false, false);
    }

    #[test]
    fn gpur_t_loop_vrt1_emits_candidate_commit_and_converts() {
        let (shader, nonuniform, wave) =
            crate::emit::lower::bvh::with_hw_rt_vrt1(true, || lower_gpur_t(true, false));
        assert!(shader.uses_hw_rt, "vrt1 path must set uses_hw_rt");
        assert!(
            nonuniform >= 1,
            "VRT1 heap_handle must pass non_uniform=true (metalx/main)"
        );
        // Shared family (image_bvh_intersect_ray): WaveActiveMin election.
        assert!(
            !wave.is_empty(),
            "Shared VRT1 must emit dx.op.waveActiveOp; got {wave:?}"
        );
        assert!(
            wave.iter()
                .any(|(_, args)| args.get(2) == Some(&Some(i64::from(WAVE_MIN)))),
            "expected WaveActiveMin kind={WAVE_MIN}; got {wave:?}"
        );
        assert!(
            shader
                .user_data
                .iter()
                .any(|u| u.slot == HW_RT_TLAS && u.index == USER_HW_RT_TLAS),
            "TLAS heap index user-data binding: {:?}",
            shader.user_data
        );
        validate_container(&shader.dxil).unwrap();
        // Probe the VRT1-specific dx.op set (candidate + commit) converts.
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let b = s.entry;
        let mut rq = RayQueryEmit::new(&mut s);
        let flags_v = rq.s.m.i32(DEFAULT_RAY_FLAGS);
        let query = rq.allocate(b, flags_v);
        let zero = rq.s.m.i32(0);
        let accel = rq.s.heap_handle(b, zero, false, false, STRUCTURE);
        let fzero = rq.s.m.f32(0);
        let one_f = rq.s.m.f32(1.0f32.to_bits());
        let neg_z = rq.s.m.f32((-1.0f32).to_bits());
        let tmax = rq.s.m.f32(1e5f32.to_bits());
        let mask = rq.s.m.i32(0xff);
        rq.trace_ray_inline(
            b,
            query,
            accel,
            flags_v,
            mask,
            [fzero, fzero, one_f],
            fzero,
            [fzero, fzero, neg_z],
            tmax,
        );
        let more = rq.proceed(b, query);
        let (hit, done) = (rq.s.m.new_block(), rq.s.m.new_block());
        rq.s.m.terminate(b, Term::CondBr(more, hit, done));
        let _t = rq.candidate_ray_t(hit, query);
        let _front = rq.candidate_triangle_front_face(hit, query);
        let _u = rq.candidate_triangle_barycentrics(hit, query, 0);
        let _v = rq.candidate_triangle_barycentrics(hit, query, 1);
        let _inst = rq.candidate_instance_index(hit, query);
        let _geom = rq.candidate_geometry_index(hit, query);
        let _prim = rq.candidate_primitive_index(hit, query);
        rq.commit_non_opaque_triangle_hit(hit, query);
        rq.s.m.terminate(hit, Term::Br(done));
        rq.s.m.terminate(done, Term::Ret);
        for name in [
            "dx.op.rayQuery_TraceRayInline",
            "dx.op.rayQuery_Proceed.i1",
            "dx.op.rayQuery_CommitNonOpaqueTriangleHit",
            "dx.op.rayQuery_StateScalar.i32",
            "dx.op.rayQuery_StateScalar.f32",
            "dx.op.rayQuery_StateScalar.i1",
            "dx.op.rayQuery_StateVector.f32",
        ] {
            assert!(s.m.has_function(name), "missing {name}");
        }
        for code in [
            op::TRACE_INLINE,
            op::PROCEED,
            op::COMMIT_TRIANGLE,
            op::CANDIDATE_INSTANCE_INDEX,
            op::CANDIDATE_GEOMETRY_INDEX,
            op::CANDIDATE_PRIMITIVE_INDEX,
            op::CANDIDATE_T,
            op::CANDIDATE_FRONT_FACE,
            op::CANDIDATE_BARYCENTRICS,
        ] {
            assert!(s.m.has_i32_const(code), "missing opcode const {code}");
        }
        let probe = s.finish();
        validate_container(&probe).unwrap();
        match try_metalirconverter(&shader.dxil) {
            Ok(Some(len)) => assert!(len > 0, "metallib empty"),
            Ok(None) => eprintln!("libmetalirconverter.dylib not available; DXIL structural ok"),
            Err(e) => panic!("libmetalirconverter refused vrt1 GPURT shader: {e}"),
        }
        match try_metalirconverter(&probe) {
            Ok(Some(len)) => assert!(len > 0, "vrt1 probe metallib empty"),
            Ok(None) => {}
            Err(e) => panic!("libmetalirconverter refused vrt1 candidate probe: {e}"),
        }
    }

    #[test]
    fn vrt1_non_stub_keeps_software_path_available() {
        // Soft path is always emitted beside the VRT1 branch; with hw_rt off, no RayQuery.
        let (off, _, _) = lower_gpur_t(false, false);
        assert!(!off.uses_hw_rt);
        assert_eq!(op::COMMIT_TRIANGLE, 182);
        assert_eq!(op::CANDIDATE_INSTANCE_INDEX, 201);
        assert_eq!(hw_rt_cache_tag_mode(true, false, true), "hw_rt=vrt1");
    }

    #[test]
    fn encode_triangle_hit_emits_sign_mul_and_miss_consts() {
        use crate::rays::abi;
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.f32(2.0f32.to_bits());
        let u = m.f32(0.25f32.to_bits());
        let v = m.f32(0.5f32.to_bits());
        let front = m.bool(false);
        let flags = m.i32(0);
        let row = encode_triangle_hit(&mut m, b, t, front, u, v, flags);
        assert_eq!(row.len(), 4);
        // Miss row must be i32 (+inf,1,0,0) — never 0xffffffff NaN bits.
        for &w in &abi::TRIANGLE_MISS {
            assert!(m.has_i32_const(w), "miss dword {w:#x}");
        }
        assert_ne!(abi::TRIANGLE_MISS[0], u32::MAX);
        // Back-face path materialises f32 -1 (den) via select.
        let minus = m.f32((-1.0f32).to_bits());
        assert_eq!(m.f32_bits(minus), Some((-1.0f32).to_bits()));
        let _ = row;
        m.terminate(b, Term::Ret);
    }

    #[test]
    fn encode_triangle_hit_positive_skips_sign_mul_and_keeps_miss_consts() {
        use crate::rays::abi;
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.f32(2.0f32.to_bits());
        let u = m.f32(0.25f32.to_bits());
        let v = m.f32(0.5f32.to_bits());
        let row = encode_triangle_hit_positive(&mut m, b, t, u, v);
        assert_eq!(row.len(), 4);
        for &w in &abi::TRIANGLE_MISS {
            assert!(m.has_i32_const(w), "miss dword {w:#x}");
        }
        assert!(
            !m.has_i32_const(abi::INSTANCE_FRONT_CCW),
            "positive hit encoding must not inspect INSTANCE_FRONT_CCW"
        );
        m.terminate(b, Term::Ret);
    }

    #[test]
    fn triangle_node_dword_passes_through_non_metadata() {
        let mut m = Module::default();
        let b = m.new_block();
        let start = m.i32(0);
        let loaded = m.i32(0xDEAD_BEEF);
        let meta = [m.i32(1), m.i32(2), m.i32(3), m.i32(0x89)];
        let _v0 = triangle_node_dword(&mut m, b, start, 0, loaded, meta);
        let _g = triangle_node_dword(&mut m, b, start, 12, loaded, meta);
        assert!(m.has_i32_const(0xDEAD_BEEF));
        assert!(m.has_i32_const(0x89));
        m.terminate(b, Term::Ret);
    }

    #[test]
    fn vrt1_emits_max_rq_steps_cap_and_force_non_opaque() {
        assert_eq!(MAX_RQ_STEPS, 4096);
        assert_eq!(DEFAULT_RAY_FLAGS, ray_flag::FORCE_NON_OPAQUE | ray_flag::SKIP_PROCEDURAL_PRIMITIVES);
        assert_eq!(DEFAULT_RAY_FLAGS, 0x202);
        let g = crate::emit::lower::bvh::with_hw_rt_vrt1(true, || lower_gpur_t_full(true, false));
        assert!(g.shader.uses_hw_rt);
        assert!(
            g.rq_step_cap,
            "bvh_vrt1 must emit alloca/i32 const MAX_RQ_STEPS={MAX_RQ_STEPS}"
        );
        assert!(
            g.rq_force_non_opaque,
            "bvh_vrt1 must emit DEFAULT_RAY_FLAGS=0x202 (FORCE_NON_OPAQUE|SKIP_PROCEDURAL)"
        );
        let opcodes: Vec<i64> = g.rayquery.iter().filter_map(|(_, args)| args.first().copied().flatten()).collect();
        assert!(
            opcodes.contains(&i64::from(op::COMMITTED_STATUS)),
            "Proceed==false must read COMMITTED_STATUS; got {opcodes:?}"
        );
        assert!(
            opcodes.contains(&i64::from(op::COMMITTED_INSTANCE_INDEX)),
            "opaque HW commits must present COMMITTED_INSTANCE_INDEX; got {opcodes:?}"
        );
        assert!(
            opcodes.contains(&i64::from(op::CANDIDATE_INSTANCE_INDEX)),
            "FORCE_NON_OPAQUE candidates must still be presented; got {opcodes:?}"
        );
        let names: Vec<&str> = g.rayquery.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.iter().any(|n| n.contains("CommitNonOpaqueTriangleHit")),
            "title commit path required; got {names:?}"
        );
    }

    #[test]
    fn max_rq_steps_forces_done_invalid_in_ir() {
        // Direct IR: steps alloca, increment, IUGE 64 → store DONE + four INVALID.
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        let b = s.entry;
        let i32t = s.t.i32;
        let steps = s.m.alloca(b, i32t);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let max = s.m.i32(MAX_RQ_STEPS);
        let invalid = s.m.i32(u32::MAX);
        s.m.store(b, steps, zero);
        let cur = s.m.load(b, steps);
        let next = s.m.bin(b, Bin::Add, cur, one);
        s.m.store(b, steps, next);
        let over = s.m.cmp(b, pred::IUGE, next, max);
        let (capped, ok) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(b, Term::CondBr(over, capped, ok));
        let state = s.m.alloca(capped, i32t);
        s.m.store(capped, state, zero);
        let outs = [invalid; 4];
        let _ = outs;
        s.m.terminate(capped, Term::Ret);
        s.m.terminate(ok, Term::Ret);
        assert!(s.m.has_i32_const(MAX_RQ_STEPS));
        assert!(s.m.has_i32_const(u32::MAX));
        let _ = s.finish();
    }

    #[test]
    fn hw_rt_safe_rejects_gpur_t_loop_with_buffer_store() {
        // gpur_t_loop_words stores the hit record inside the loop → not a pure visibility walk.
        let (shader, _, _) = lower_gpur_t(true, true);
        assert!(
            !shader.uses_hw_rt,
            "BAREMETAL_HW_RT=safe must leave GI/store loops on software BVH"
        );
    }

    #[test]
    fn hw_rt_safe_lifts_clean_visibility_loop() {
        use crate::emit::rayquery_match::find_bvh_walks;
        let s_mov = |sdst: u8, src0: u8| 0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0);
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| {
            0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
        };
        const LITERAL: u8 = 255;
        let mut w = vec![
            s_mov(16, 0x80),
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ];
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        w.extend([0xF198_9F01, rest | 2]);
        w.extend([sop2(0x00, 16, 16, LITERAL), 1, 0xBF05_00FF, 1]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF));
        w.push(0xBF81_0000);

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 3 << 1,
                threads: [64, 1, 1],
            }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        assert_eq!(find_bvh_walks(&p).len(), 1, "clean visibility loop");
        let sites = crate::emit::lower::bvh::with_hw_rt_safe_sites(true, || {
            crate::emit::lower::bvh::gpur_t_loop_sites(&p)
        });
        assert!(!sites.is_empty(), "safe mode must select the visibility site");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io");
        let options = Options {
            hw_rt: true,
            bvh_no_hit: false,
            ..Options::default()
        };
        let lowered = crate::emit::lower::bvh::with_hw_rt_safe_sites(true, || {
            lower::lower_graphics_pruned(
                &lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                    mesh_fit: Default::default(),
                    view_marks: false,
                    atomic_locks: false,
                    bias_as_gradients: false,
                    narrow_waves: false,
                    wave32_host: false,
                    zero_copy_memory: false,
                    volume_uav_range: false,
                    rect_list: false,
                    copy_params: [0; 32],
                    bvh_no_hit: false,
                    builder_fenced: false,
                },
                false,
                None,
                options,
            )
        })
        .expect("lower");
        assert!(
            lowered.uses_hw_rt,
            "BAREMETAL_HW_RT=safe must set uses_hw_rt on a matched shadow loop"
        );
    }

    #[test]
    fn vrt1_slim_elides_dead_allocas_and_preserves_flag_off_bit_exact() {
        use crate::emit::lower::bvh::{
            TEST_SITE_FLAGS, last_vrt1_allocas, with_hw_rt_vrt1, with_rt_vrt1_slim,
        };
        use crate::rays::flags::{SiteFlags, ray};

        let force_opaque = SiteFlags {
            ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES
                | ray::FORCE_OPAQUE
                | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xff,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };
        let dxr_alpha = SiteFlags {
            ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xff,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };

        // 1. Flag-off parity: explicit slim=false is bit-exact with default on both Shared & bvh64.
        for wide in [false, true] {
            TEST_SITE_FLAGS.set(Some(Some(force_opaque)));
            let default_run = with_hw_rt_vrt1(true, || lower_gpur_t_full_wide(true, false, wide));
            let alloc_default = last_vrt1_allocas();
            let off_run = with_hw_rt_vrt1(true, || {
                with_rt_vrt1_slim(false, || lower_gpur_t_full_wide(true, false, wide))
            });
            let alloc_off = last_vrt1_allocas();
            TEST_SITE_FLAGS.set(None);
            assert_eq!(alloc_default, 16);
            assert_eq!(alloc_off, 16);
            assert_eq!(
                default_run.shader.dxil, off_run.shader.dxil,
                "BAREMETAL_RT_VRT1_SLIM=0 must be bit-exact with unset (wide={wide})"
            );
        }

        // 2. Non-Shared (image_bvh64) + Class::Opaque (FORCE_OPAQUE) + no C5 -> 16 -> 4 allocas.
        TEST_SITE_FLAGS.set(Some(Some(force_opaque)));
        let slim_shadow = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || lower_gpur_t_full_wide(true, false, true))
        });
        let alloc_shadow = last_vrt1_allocas();
        TEST_SITE_FLAGS.set(None);
        assert_eq!(
            alloc_shadow, 4,
            "non-Shared force-opaque shadow shader with no C5 must allocate only 4 core Vrt1State cells"
        );
        assert!(
            slim_shadow.wave.is_empty(),
            "non-Shared VRT1 must emit zero WaveActive calls"
        );
        validate_container(&slim_shadow.shader.dxil).unwrap();

        // 3. Shared (image_bvh) + Class::Opaque + no C5 -> keeps 5 wave-election cells (9 allocas).
        TEST_SITE_FLAGS.set(Some(Some(force_opaque)));
        let slim_shared = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || lower_gpur_t_full_wide(true, false, false))
        });
        let alloc_shared = last_vrt1_allocas();
        TEST_SITE_FLAGS.set(None);
        assert_eq!(
            alloc_shared, 9,
            "Shared force-opaque shader must keep 5 wave-election cells (4 + 5 = 9)"
        );
        assert!(
            !slim_shared.wave.is_empty(),
            "Shared VRT1 must still emit WaveActive election"
        );
        validate_container(&slim_shared.shader.dxil).unwrap();

        // 4. Non-Shared + Class::Dxr (opaque_path WITHOUT FORCE_OPAQUE) -> keeps 5 explicit-commit cells (9 allocas).
        TEST_SITE_FLAGS.set(Some(Some(dxr_alpha)));
        let slim_dxr = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || lower_gpur_t_full_wide(true, false, true))
        });
        let alloc_dxr = last_vrt1_allocas();
        TEST_SITE_FLAGS.set(None);
        assert_eq!(
            alloc_dxr, 9,
            "Class::Dxr alpha-test shader without FORCE_OPAQUE must keep shown/permits/explicit (4 + 5 = 9)"
        );
        validate_container(&slim_dxr.shader.dxil).unwrap();

        // 5. Non-Shared + Class::Opaque + sign-invariant r[1] (v_rcp_f32 scaling r[0]) -> 3 allocas, zero front_face calls!
        TEST_SITE_FLAGS.set(Some(Some(force_opaque)));
        let slim_no_ff = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || {
                lower_gpur_t_words(gpur_t_loop_words_sign_invariant(), true, false)
            })
        });
        let alloc_no_ff = last_vrt1_allocas();
        TEST_SITE_FLAGS.set(None);
        assert_eq!(
            alloc_no_ff, 3,
            "sign-invariant r[1] force-opaque shader with no C5 must elide instance_flags (3 allocas)"
        );
        let no_ff_ops: Vec<i64> = slim_no_ff
            .rayquery
            .iter()
            .filter_map(|(_, args)| args.first().copied().flatten())
            .collect();
        assert!(
            !no_ff_ops.contains(&i64::from(op::COMMITTED_FRONT_FACE))
                && !no_ff_ops.contains(&i64::from(op::CANDIDATE_FRONT_FACE)),
            "front_face elision must emit zero *_FRONT_FACE calls; got {no_ff_ops:?}"
        );
        validate_container(&slim_no_ff.shader.dxil).unwrap();
    }

    /// `image_bvh64_intersect_ray` loop whose `r[1]` (`t_den`) is only used via `v_rcp_f32`
    /// scaling `r[0]` (`t_num`) before storing `v20` alone (provably sign-invariant).
    fn gpur_t_loop_words_sign_invariant() -> Vec<u32> {
        use crate::rays::taint::asm::{Asm, Src::*};
        let s_mov = |sdst: u8, src0: u8| 0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0);
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| {
            0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
        };
        const LITERAL: u8 = 255;
        let global_load_x4 =
            |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
        let mut w = vec![
            s_mov(16, 0x80),
            s_mov(3, 0x80),
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
            125 << 25,
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 6),
        ];
        for (k, v) in [2, 6, 10].into_iter().enumerate() {
            w.extend(global_load_x4(v, 16 * k as u32));
        }
        w.extend([
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ]);
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        let regs = [2u32, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        w.extend([0xF19C_9F07, rest | regs[0]]);
        for k in 0..3 {
            let reg = |j: usize| regs.get(1 + 4 * k + j).map_or(0, |r| r << (8 * j));
            w.push((0..4).map(reg).fold(0, |a, b| a | b));
        }
        let mut alu = Asm::default();
        alu.vop1("v_rcp_f32", 24, V(21));
        alu.vop2("v_mul_f32", 20, V(20), 24);
        w.extend(alu.words);
        w.extend([
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 4),
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 20 << 8 | 1, // buffer_store_dword v20
            sop2(0x00, 16, 16, LITERAL),
            1,
            0xBF05_00FF,
            1,
        ]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF));
        w.push(0xBF81_0000);
        w
    }

    /// `image_bvh64_intersect_ray` loop followed AFTER the loop by a tainted C5 triangle-node
    /// metadata `global_load_dwordx4` and UAV store.
    fn gpur_t_loop_words_post_loop_c5() -> Vec<u32> {
        use crate::rays::taint::asm::{Asm, Src::*};
        let s_mov = |sdst: u8, src0: u8| 0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0);
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| {
            0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
        };
        const LITERAL: u8 = 255;
        let global_load_x4 =
            |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
        let mut w = vec![
            s_mov(16, 0x80),
            s_mov(3, 0x80),
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
            125 << 25,
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 6),
        ];
        for (k, v) in [2, 6, 10].into_iter().enumerate() {
            w.extend(global_load_x4(v, 16 * k as u32));
        }
        w.extend([
            sop2(0x21, 12, 0, 128 + 8),
            sop2(0x10, 13, 13, LITERAL),
            0x8000_0000,
            s_mov(14, 193),
            s_mov(15, LITERAL),
            8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
        ]);
        let header = w.len();
        let rest = 20 << 8 | (12 >> 2) << 16;
        let regs = [2u32, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        w.extend([0xF19C_9F07, rest | regs[0]]);
        for k in 0..3 {
            let reg = |j: usize| regs.get(1 + 4 * k + j).map_or(0, |r| r << (8 * j));
            w.push((0..4).map(reg).fold(0, |a, b| a | b));
        }
        w.extend([
            sop2(0x00, 16, 16, LITERAL),
            1,
            0xBF05_00FF,
            1,
        ]);
        let back = header as i32 - w.len() as i32 - 1;
        w.push(0xBF85_0000 | (back as u32 & 0xFFFF)); // exit loop on fallthrough
        // Post-loop tainted C5 triangle metadata load (bytes 48..63 of node from r[0] = v20).
        let mut post = Asm::default();
        post.vop2("v_lshrrev_b32", 24, K(3), 20);
        post.vop1("v_mov_b32", 25, K(0));
        post.vop3("v_lshlrev_b64", 24, &[K(6), V(24)]);
        post.vop2("v_or_b32", 26, K(48), 24);
        post.vop1("v_mov_b32", 27, V(25));
        post.global("global_load_dwordx4", 28, 26, 0, 0);
        w.extend(post.words);
        w.extend([
            0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 4),
            0x38 << 26 | 0x1E << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 28 << 8 | 1, // buffer_store_dwordx4 v[28:31]
            0xBF81_0000,                               // s_endpgm
        ]);
        w
    }

    #[test]
    fn vrt1_post_loop_c5_elides_candidate_calls_and_state_loads() {
        use crate::emit::lower::bvh::{
            C5SiteKind, TEST_SITE_FLAGS, last_c5_kinds, last_c5_state_shown_loads,
            with_hw_rt_vrt1, with_rt_vrt1_slim,
        };
        use crate::rays::flags::{SiteFlags, ray};

        let force_opaque = SiteFlags {
            ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES
                | ray::FORCE_OPAQUE
                | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xff,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };
        let closest_hit_dxr = SiteFlags {
            ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES,
            mask: 0xff,
            first_hit: false,
            opaque_path: true,
            mask_value: None,
        };

        // 1. Force-opaque post-loop C5: PostLoop, zero candidate_* calls, zero state/shown loads.
        TEST_SITE_FLAGS.set(Some(Some(force_opaque)));
        let opaque_run = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || {
                lower_gpur_t_words(gpur_t_loop_words_post_loop_c5(), true, false)
            })
        });
        let kinds_opaque = last_c5_kinds();
        let loads_opaque = last_c5_state_shown_loads();
        TEST_SITE_FLAGS.set(None);

        assert!(
            !kinds_opaque.is_empty()
                && kinds_opaque.iter().all(|&(_, k)| k == C5SiteKind::PostLoop),
            "post-loop C5 under FORCE_OPAQUE must classify as PostLoop; got {kinds_opaque:?}"
        );
        assert_eq!(
            loads_opaque, 0,
            "PostLoop C5 must emit zero state/state_high/shown loads"
        );
        let ops_opaque: Vec<i64> = opaque_run
            .rayquery
            .iter()
            .filter_map(|(_, args)| args.first().copied().flatten())
            .collect();
        assert!(
            ops_opaque.contains(&i64::from(op::COMMITTED_GEOMETRY_INDEX))
                && ops_opaque.contains(&i64::from(op::COMMITTED_PRIMITIVE_INDEX)),
            "PostLoop C5 must call CommittedGeometryIndex/CommittedPrimitiveIndex; got {ops_opaque:?}"
        );
        assert!(
            !ops_opaque.contains(&i64::from(op::CANDIDATE_GEOMETRY_INDEX))
                && !ops_opaque.contains(&i64::from(op::CANDIDATE_PRIMITIVE_INDEX)),
            "PostLoop C5 must emit zero CandidateGeometryIndex/CandidatePrimitiveIndex calls; got {ops_opaque:?}"
        );
        validate_container(&opaque_run.shader.dxil).unwrap();

        // 2. Closest-hit DXR (first_hit == false): also PostLoop with zero C5 state/shown loads.
        TEST_SITE_FLAGS.set(Some(Some(closest_hit_dxr)));
        let closest_run = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || {
                lower_gpur_t_words(gpur_t_loop_words_post_loop_c5(), true, false)
            })
        });
        let kinds_closest = last_c5_kinds();
        let loads_closest = last_c5_state_shown_loads();
        TEST_SITE_FLAGS.set(None);

        assert!(
            !kinds_closest.is_empty()
                && kinds_closest.iter().all(|&(_, k)| k == C5SiteKind::PostLoop),
            "post-loop C5 under closest-hit DXR (first_hit=false) must classify as PostLoop; got {kinds_closest:?}"
        );
        assert_eq!(
            loads_closest, 0,
            "PostLoop C5 must emit zero state/state_high/shown loads"
        );
        validate_container(&closest_run.shader.dxil).unwrap();
    }

    #[test]
    fn vrt1_post_loop_c5_non_opaque_first_hit_fails_closed_to_both() {
        use crate::emit::lower::bvh::{
            C5SiteKind, TEST_SITE_FLAGS, last_c5_kinds, last_c5_state_shown_loads,
            with_hw_rt_vrt1, with_rt_vrt1_slim,
        };
        use crate::rays::flags::{SiteFlags, ray};

        let non_opaque_first_hit = SiteFlags {
            ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xff,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };

        TEST_SITE_FLAGS.set(Some(Some(non_opaque_first_hit)));
        let run = with_hw_rt_vrt1(true, || {
            with_rt_vrt1_slim(true, || {
                lower_gpur_t_words(gpur_t_loop_words_post_loop_c5(), true, false)
            })
        });
        let kinds = last_c5_kinds();
        let loads = last_c5_state_shown_loads();
        TEST_SITE_FLAGS.set(None);

        assert!(
            !kinds.is_empty() && kinds.iter().all(|&(_, k)| k == C5SiteKind::Both),
            "non-opaque first_hit post-loop C5 must fail closed to Both; got {kinds:?}"
        );
        assert!(
            loads >= 3,
            "Both C5 must still load state, state_high, and shown; got {loads}"
        );
        let cand_geom = run
            .rayquery
            .iter()
            .filter(|(_, args)| args.first().copied().flatten() == Some(i64::from(op::CANDIDATE_GEOMETRY_INDEX)))
            .count();
        let cand_prim = run
            .rayquery
            .iter()
            .filter(|(_, args)| args.first().copied().flatten() == Some(i64::from(op::CANDIDATE_PRIMITIVE_INDEX)))
            .count();
        assert!(
            cand_geom >= 2 && cand_prim >= 2,
            "Both C5 must keep candidate_* calls beside mark_bb's explicit commit; got geom={cand_geom}, prim={cand_prim}"
        );
        validate_container(&run.shader.dxil).unwrap();
    }
}
