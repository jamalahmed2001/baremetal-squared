//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` emulated
//! (decision 0005): one ray against one node of a BVH the console wrote, the
//! result in the hardware's encoding, so the program's own traversal runs
//! unchanged. Sources: the RDNA2 ISA guide ("Ray Tracing": operands, the
//! descriptor, return modes), AMD's GPURT (`IntersectCommon.hlsl`, its
//! software form of the instruction; node layouts in `BoxNode1_0.hlsli`,
//! `TriangleNode1_0.hlsli`, `Common.hlsl`) and Mesa RADV (`bvh.h`,
//! `radv_rt_common.c`: node structures, software box and triangle tests).
//!
//! * Address VGPRs, f32 unless named: node pointer (two dwords, low first, in
//!   the 64-bit form), ray extent, origin xyz, direction xyz, inverse
//!   direction xyz. (`a16` packs both directions as f16: refused.)
//! * Descriptor, 128 bits: base address over 256 in bits 0-39, box growth in
//!   ULPs 55-62, box sorting 63, node count minus 1 (a bound) 64-105, the
//!   triangle return mode 120 (1: barycentrics, 0: triangle id and hit
//!   status), a page-size hint 123, type 8 in 124-127. Programs build it in
//!   code; `resource` accepts box sorting, no growth, no bound and
//!   barycentrics (the page-size hint either way), what is emulated here.
//! * The node is at `base * 256 + (pointer & !7) * 8`; the pointer's low
//!   three bits are its type: 0-3 triangle, 4 box16, 5 box32, 6 instance, 7
//!   procedural. Instance and procedural nodes return four `0xffffffff`.
//! * Box nodes: child pointers in dwords 0-3, then four boxes, as f32 min xyz
//!   and max xyz (box32, 128 bytes) or f16 pairs `minx|miny, minz|maxx,
//!   maxy|maxz` (box16, 64 bytes). Per box and axis the planes give
//!   `(plane - origin) * inverse`; the near one (the min plane where the
//!   inverse is >= 0) bounds tmin, the far one tmax; `tmin = max(nears, 0)`,
//!   `tmax = min(fars, extent)`, a hit when `tmin <= tmax`. Hits keep their
//!   pointer, misses (and a NaN bound) give `0xffffffff`; the four are
//!   sorted by tmin with GPURT's network ((0,2), (1,3), (0,1), (2,3),
//!   (1,2)), misses last, equal distances in network order. Conservative
//!   where the sources differ: a ray lying in a plane (direction 0, origin on
//!   the plane: `0 * inf`) is not bounded by it, and the extent is inclusive.
//! * Triangle nodes, 64 bytes: vertices V0-V4 of three f32 from byte 0 (V4 at
//!   48, over the id fields of a node with fewer), the triangle id at 60.
//!   Type t tests (V0 V1 V2), (V1 V3 V2), (V2 V3 V4) or (V2 V4 V0) (GPURT's
//!   vertex table; its own builder writes types 0 and 1 only). Result: t's
//!   numerator and denominator, then the barycentric numerators that bits
//!   `8t..8t+1` (I) and `8t+2..8t+3` (J) of the triangle id pick (0 the first
//!   vertex's weight, 1 the second's, 2 the third's; 3, undefined, reads 0);
//!   RADV's nodes hold 9 there, the plain order. A positive denominator is a
//!   front face: the ray meets `(V1 - V0) x (V2 - V0)` head on. The test is
//!   watertight (Woop, Benthin and Wald, JCGT 2013, as RADV's): edges and
//!   vertices count as inside, a zero-area triangle and anything NaN miss,
//!   and a miss is `(+inf, 1, 0, 0)`. No extent test: programs compare t.
//!
//! The numerators' scale is the emulation's own (the hardware's is not
//! public); programs use the ratios and the denominator's sign.

use std::collections::{HashMap, HashSet};

use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
use crate::emit::rayquery::{self, RayQueryEmit, STRUCTURE};
use crate::emit::{HW_RT_TLAS, USER_HW_RT_TLAS, UserData};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::RootType;
use crate::rays::abi;
use crate::rays::{flags as rt_flags, taint};
use crate::resource::Source;

const INVALID: u32 = u32::MAX;

/// Synthetic triangle child: byte offset 64, kind 0 (legacy MetalX bottom-level give).
const SYNTH_TRI: u32 = 8;

thread_local! {
    /// Set while lowering with [`crate::emit::Options::hw_rt_safe`] (or env `safe`/`2`).
    static HW_RT_SAFE_SITES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while lowering with `BAREMETAL_HW_RT=vrt1`/`3` (tests via [`with_hw_rt_vrt1`]).
    static HW_RT_VRT1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Tests' stand-in for [`rt_flags::site_flags`] (every site).
    pub(crate) static TEST_SITE_FLAGS: std::cell::Cell<Option<Option<rt_flags::SiteFlags>>> =
        const { std::cell::Cell::new(None) };
    /// Test-only override for `BAREMETAL_RT_VRT1_SLIM` (OnceLock is process-latched).
    static TEST_RT_VRT1_SLIM: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Last `Vrt1State::alloca_count()` allocated by `hw_rt_query_vrt1` on this thread.
    static LAST_VRT1_ALLOCAS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Last classified C5 site kinds recorded by `ensure_vrt1_analyses` on this thread.
    static LAST_C5_KINDS: std::cell::RefCell<Vec<((usize, usize), C5SiteKind)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Number of `state`/`state_high`/`shown` loads emitted by `vrt1_triangle_loads` in the last lowering.
    static LAST_C5_STATE_SHOWN_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn test_site_flags() -> Option<Option<rt_flags::SiteFlags>> {
    #[cfg(test)]
    {
        TEST_SITE_FLAGS.get()
    }
    #[cfg(not(test))]
    {
        None
    }
}


/// Scope that selects structurally-safe BVH walk sites for the duration of `f`.
pub(crate) fn with_hw_rt_safe_sites<R>(safe: bool, f: impl FnOnce() -> R) -> R {
    HW_RT_SAFE_SITES.with(|c| {
        let prev = c.replace(safe);
        let out = f();
        c.set(prev);
        out
    })
}

/// `BAREMETAL_HW_RT=safe` or `=2` (host/env); tests also set the TLS via [`with_hw_rt_safe_sites`].
pub(crate) fn hw_rt_safe_env() -> bool {
    matches!(
        std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
        Some("safe") | Some("2")
    )
}

/// Scope that selects the VRT1 structure-image lift for the duration of `f`.
#[cfg(test)]
pub(crate) fn with_hw_rt_vrt1<R>(on: bool, f: impl FnOnce() -> R) -> R {
    HW_RT_VRT1.with(|c| {
        let prev = c.replace(on);
        let out = f();
        c.set(prev);
        out
    })
}

/// `BAREMETAL_HW_RT=vrt1` or `=3` (host/env); tests also set the TLS via [`with_hw_rt_vrt1`].
pub(crate) fn hw_rt_vrt1_env() -> bool {
    HW_RT_VRT1.get()
        || matches!(
            std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
            Some("vrt1") | Some("3")
        )
}

fn parse_rt_no_soft_bvh(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim(), "1" | "on" | "true"))
}

/// Opt-in (`BAREMETAL_RT_NO_SOFT_BVH=1`): omit the dead software `bvh_lanes` fallback in
/// `bvh_vrt1::soft_bb` when all live BVHs carry VRT1 hardware stubs (`BAREMETAL_BVH_BUILDER=1`).
fn rt_no_soft_bvh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_rt_no_soft_bvh(std::env::var("BAREMETAL_RT_NO_SOFT_BVH").ok().as_deref()))
}

fn parse_rt_vrt1_slim(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim(), "1" | "on" | "true"))
}

/// Opt-in (`BAREMETAL_RT_VRT1_SLIM=1`): omit statically dead `Vrt1State` `alloca` cells
/// (wave-election on non-Shared shaders, explicit-commit/shown/permits on force-opaque shaders,
/// and `committed_lo/hi` on shaders with zero C5 triangle-node loads). Default off (bit-exact).
pub(crate) fn rt_vrt1_slim() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_VRT1_SLIM.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_rt_vrt1_slim(std::env::var("BAREMETAL_RT_VRT1_SLIM").ok().as_deref()))
}

/// Scope that overrides `BAREMETAL_RT_VRT1_SLIM` for the duration of `f`.
#[cfg(test)]
pub(crate) fn with_rt_vrt1_slim<R>(on: bool, f: impl FnOnce() -> R) -> R {
    TEST_RT_VRT1_SLIM.with(|c| {
        let prev = c.replace(Some(on));
        let out = f();
        c.set(prev);
        out
    })
}

#[cfg(test)]
pub(crate) fn last_vrt1_allocas() -> usize {
    LAST_VRT1_ALLOCAS.get()
}

#[cfg(test)]
pub(crate) fn last_c5_kinds() -> Vec<((usize, usize), C5SiteKind)> {
    LAST_C5_KINDS.with(|c| c.borrow().clone())
}

#[cfg(test)]
pub(crate) fn last_c5_state_shown_loads() -> usize {
    LAST_C5_STATE_SHOWN_LOADS.get()
}

/// How a C5 triangle-node metadata load relates to the lifted BVH traversal loop(s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C5SiteKind {
    /// Inside a lifted BVH traversal loop (not reading a loop-carried phi from a header
    /// preceding the lifted site): only `state`/`state_high` can match.
    InLoop,
    /// Outside every lifted BVH traversal loop, with every hit guaranteed already committed:
    /// only `committed_lo`/`committed_hi` can match and `Committed*` accessors suffice.
    PostLoop,
    /// Fail-closed general case: check both `state`/`state_high` and `committed_lo`/`committed_hi`.
    Both,
}

/// Which optional `Vrt1State` cell groups to allocate for the current shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Vrt1Layout {
    /// 1 cell: `instance_flags` (+ `store_inst_flags` + `*_triangle_front_face`).
    front_face: bool,
    /// 5 cells: `vote`, `elected`, `elect_root[2]`, `instance` (+ `WAVE_OPS` shader flag).
    wave_election: bool,
    /// 5 cells: `shown`, `permits`, `explicit[3]`.
    explicit_commit: bool,
    /// 2 cells: `committed_lo`, `committed_hi`.
    committed_meta: bool,
}

impl Vrt1Layout {
    const FULL: Self = Self {
        front_face: true,
        wave_election: true,
        explicit_commit: true,
        committed_meta: true,
    };

    #[cfg(test)]
    fn alloca_count(self) -> usize {
        3 + usize::from(self.front_face)
            + 5 * usize::from(self.wave_election)
            + 5 * usize::from(self.explicit_commit)
            + 2 * usize::from(self.committed_meta)
    }
}

/// Decide which optional `Vrt1State` cell groups are live from the precomputed VRT1 analyses.
/// Fails closed (keeps cells) whenever `slim` is off, sites are empty, flags are dynamic/unproven,
/// `t_den` sign may be observed, or C5 taint analysis is unavailable.
fn compute_vrt1_layout(
    slim: bool,
    site_count: usize,
    has_shared: bool,
    allocated_flags: u32,
    all_static_force_opaque: bool,
    uses_t_den_sign: bool,
    c5_loads: Option<&Option<HashMap<(usize, usize), C5SiteKind>>>,
) -> Vrt1Layout {
    if !slim {
        return Vrt1Layout::FULL;
    }
    let front_face = site_count == 0 || uses_t_den_sign;
    let wave_election = site_count == 0 || has_shared;
    let all_force_opaque = site_count > 0
        && (allocated_flags & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0
        && all_static_force_opaque;
    let committed_meta = match c5_loads {
        Some(Some(map)) => map
            .values()
            .any(|&k| matches!(k, C5SiteKind::PostLoop | C5SiteKind::Both)),
        _ => true,
    };
    Vrt1Layout {
        front_face,
        wave_election,
        explicit_commit: !all_force_opaque,
        committed_meta,
    }
}

/// Conservative SSA use-walk over every lifted `image_bvh*` site's result dword `r[1]` (`t_den`).
/// Returns `false` ONLY when every site's `r[1]` is provably sign-invariant (unused, or only used
/// via `v_rcp_f32` scaling `r[0]`/`r[2]`/`r[3]`, `abs`, sign-masking `and`, or `== 0`/`!= 0`).
/// Fails closed (`true`) on any ordered compare, sign-bit inspection, xor, store, or phi escape.
fn bvh_uses_t_den_sign(p: &Program, sites: &HashSet<(usize, usize)>) -> bool {
    if sites.is_empty() {
        return true;
    }

    let mut inst_users: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut phi_users: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut def_site: HashMap<Value, (usize, usize)> = HashMap::new();
    for (bb, block) in p.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            for &arg in &phi.args {
                phi_users.entry(arg).or_default().push((bb, pi));
            }
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.reads {
                inst_users.entry(v).or_default().push((bb, ii));
            }
            for &(_, v) in &inst.writes {
                def_site.insert(v, (bb, ii));
            }
        }
    }

    let exec_of = |site: (usize, usize)| -> (Option<Value>, Option<Value>) {
        let inst = &p.blocks[site.0].insts[site.1];
        (
            inst.read(Reg::S(EXEC)),
            p.wave64.then(|| inst.read(Reg::S(EXEC + 1))).flatten(),
        )
    };

    let operand_val = |inst: &Inst, op: Operand| -> Option<Value> {
        match op {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
            _ => None,
        }
    };

    let operand_const_u32 = |op: Operand| -> Option<u32> {
        match op {
            Operand::Literal(k) => Some(k),
            Operand::Const(c) if (128..=192).contains(&c) => Some(u32::from(c - 128)),
            Operand::Const(c) if (193..=208).contains(&c) => Some((-(i32::from(c) - 192)) as u32),
            Operand::Const(240) => Some(0.5f32.to_bits()),
            Operand::Const(241) => Some((-0.5f32).to_bits()),
            Operand::Const(242) => Some(1.0f32.to_bits()),
            Operand::Const(243) => Some((-1.0f32).to_bits()),
            Operand::Const(244) => Some(2.0f32.to_bits()),
            Operand::Const(245) => Some((-2.0f32).to_bits()),
            Operand::Const(246) => Some(4.0f32.to_bits()),
            Operand::Const(247) => Some((-4.0f32).to_bits()),
            Operand::Const(248) => Some((1.0f32 / (2.0 * std::f32::consts::PI)).to_bits()),
            _ => None,
        }
    };

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Role {
        Den,
        Rcp,
    }

    for &(sb, si) in sites {
        let Some(site_inst) = p.blocks.get(sb).and_then(|blk| blk.insts.get(si)) else {
            return true;
        };
        let Fields::Image {
            data: Operand::Vector { reg, dwords: 4 },
            addr,
            ..
        } = &site_inst.fields
        else {
            return true;
        };
        let reg = *reg;
        let mut site_addr_vals: HashSet<Value> = HashSet::new();
        for a in addr {
            if let Operand::Vector { reg: ar, dwords } = *a {
                for k in 0..dwords {
                    if let Some(av) = site_inst.read(Reg::V(ar + k)) {
                        site_addr_vals.insert(av);
                    }
                }
            }
        }
        let Some(t_den) = site_inst.write(Reg::V(reg + 1)) else {
            continue;
        };

        // Collect the site's triangle numerators r[0], r[2], r[3] and plain v_mov_b32 copies.
        let mut site_nums: HashSet<Value> = HashSet::new();
        let mut num_work: Vec<Value> = [0u8, 2, 3]
            .into_iter()
            .filter_map(|k| site_inst.write(Reg::V(reg + k)))
            .collect();
        while let Some(nv) = num_work.pop() {
            if !site_nums.insert(nv) {
                continue;
            }
            if let Some(uses) = inst_users.get(&nv) {
                for &(ub, ui) in uses {
                    let uinst = &p.blocks[ub].insts[ui];
                    if uinst.name() == "v_mov_b32"
                        && let Fields::Valu(valu) = &uinst.fields
                        && valu.src.len() == 1
                        && valu.dpp.is_none()
                        && valu.sdwa.is_none()
                        && valu.neg == 0
                        && valu.abs == 0
                        && !valu.clamp
                        && valu.omod == 0
                        && operand_val(uinst, valu.src[0]) == Some(nv)
                        && let Some(Operand::Vector { reg: dreg, dwords: 1 }) = valu.dst
                        && let Some(dv) = uinst.write(Reg::V(dreg))
                        && !site_nums.contains(&dv)
                    {
                        num_work.push(dv);
                    }
                }
            }
        }

        let mut visited: HashSet<(Value, Role)> = HashSet::new();
        let mut work: Vec<(Value, Role)> = vec![(t_den, Role::Den)];

        while let Some((val, role)) = work.pop() {
            if !visited.insert((val, role)) {
                continue;
            }
            let Some(val_def) = def_site.get(&val).copied() else {
                return true;
            };
            if let Some(phis) = phi_users.get(&val) {
                // Allow a loop-header phi ONLY when it solely feeds `val_def`'s own implicit
                // kept-old-VGPR read (never an explicit source operand or any other user).
                let def_inst = &p.blocks[val_def.0].insts[val_def.1];
                let explicit_def_reads_pv = |pv: Value| -> bool {
                    if val_def == (sb, si) {
                        return site_addr_vals.contains(&pv);
                    }
                    match &def_inst.fields {
                        Fields::Valu(valu) => valu
                            .src
                            .iter()
                            .any(|&op| operand_val(def_inst, op) == Some(pv)),
                        _ => true,
                    }
                };
                for &(pb, pi) in phis {
                    let pv = p.blocks[pb].phis[pi].value;
                    let only_self_phi = phi_users
                        .get(&pv)
                        .is_none_or(|ps| ps.iter().all(|&x| x == (pb, pi)));
                    let only_kept_on_def = !explicit_def_reads_pv(pv)
                        && inst_users
                            .get(&pv)
                            .is_none_or(|us| us.iter().all(|&u| u == val_def));
                    if !(only_self_phi && only_kept_on_def) {
                        return true;
                    }
                }
            }
            let Some(uses) = inst_users.get(&val) else {
                continue;
            };
            for &(ub, ui) in uses {
                let uinst = &p.blocks[ub].insts[ui];
                let Fields::Valu(valu) = &uinst.fields else {
                    return true;
                };
                if valu.dpp.is_some() || valu.sdwa.is_some() {
                    return true;
                }
                let name = uinst.name();

                let mut src_hits: Vec<usize> = Vec::new();
                for (idx, &op) in valu.src.iter().enumerate() {
                    if operand_val(uinst, op) == Some(val) {
                        src_hits.push(idx);
                    }
                }
                let dst_reg = match valu.dst {
                    Some(Operand::Vector { reg: d, dwords: 1 }) => Some(d),
                    _ => None,
                };
                let aliases_dst = dst_reg.is_some_and(|d| uinst.read(Reg::V(d)) == Some(val));

                if src_hits.is_empty() {
                    // Implicit kept-old-VGPR read on a non-accumulating register overwrite.
                    let reads_dst_as_data = name.contains("fmac")
                        || name.contains("mac_")
                        || name.contains("swap")
                        || name.contains("movrel")
                        || name.contains("dot")
                        || name.contains("sad")
                        || name.contains("interp");
                    if reads_dst_as_data {
                        return true;
                    }
                    let Some(d) = dst_reg else {
                        return true;
                    };
                    let Some(dv) = uinst.write(Reg::V(d)) else {
                        return true;
                    };
                    if exec_of(val_def) == exec_of((ub, ui)) {
                        continue;
                    }
                    work.push((dv, role));
                    continue;
                }

                let overwrites_safely = !aliases_dst || exec_of(val_def) == exec_of((ub, ui));

                // 1. Float instruction reading `val` exclusively through `|val|` (`abs` modifier).
                if name.ends_with("_f32")
                    && src_hits.iter().all(|&idx| (valu.abs & (1u8 << idx)) != 0)
                    && overwrites_safely
                {
                    continue;
                }

                // 2. Bitwise AND clearing the IEEE-754 sign bit (bit 31 == 0).
                if name == "v_and_b32"
                    && valu.src.len() == 2
                    && src_hits.len() == 1
                    && overwrites_safely
                {
                    let other = valu.src[1 - src_hits[0]];
                    if operand_const_u32(other).is_some_and(|k| (k & 0x8000_0000) == 0) {
                        continue;
                    }
                    return true;
                }

                // 3. Equality / inequality against zero (`== 0` / `!= 0`).
                if matches!(
                    name,
                    "v_cmp_eq_f32"
                        | "v_cmp_neq_f32"
                        | "v_cmp_lg_f32"
                        | "v_cmp_o_f32"
                        | "v_cmp_u_f32"
                        | "v_cmpx_eq_f32"
                        | "v_cmpx_neq_f32"
                        | "v_cmpx_lg_f32"
                        | "v_cmpx_o_f32"
                        | "v_cmpx_u_f32"
                ) && valu.src.len() == 2
                    && src_hits.len() == 1
                {
                    let other = valu.src[1 - src_hits[0]];
                    if matches!(operand_const_u32(other), Some(0 | 0x8000_0000)) {
                        continue;
                    }
                    return true;
                }
                if matches!(
                    name,
                    "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
                ) && valu.src.len() == 2
                    && src_hits.len() == 1
                {
                    let other = valu.src[1 - src_hits[0]];
                    if operand_const_u32(other) == Some(0) {
                        continue;
                    }
                    return true;
                }

                // 4. Plain `v_mov_b32` copy (or VOP3 `abs` modifier clearing sign).
                if name == "v_mov_b32" && valu.src.len() == 1 {
                    if (valu.abs & 1) != 0 && overwrites_safely {
                        continue;
                    }
                    if valu.neg == 0 && !valu.clamp && valu.omod == 0 {
                        let Some(d) = dst_reg else {
                            return true;
                        };
                        let Some(dv) = uinst.write(Reg::V(d)) else {
                            return true;
                        };
                        work.push((dv, role));
                        continue;
                    }
                    return true;
                }

                // 5. `v_rcp_f32` / `v_rcp_iflag_f32` on `Den` -> produces `Rcp`.
                if role == Role::Den
                    && matches!(name, "v_rcp_f32" | "v_rcp_iflag_f32")
                    && valu.src.len() == 1
                    && valu.neg == 0
                    && !valu.clamp
                    && valu.omod == 0
                {
                    let Some(d) = dst_reg else {
                        return true;
                    };
                    let Some(dv) = uinst.write(Reg::V(d)) else {
                        return true;
                    };
                    work.push((dv, Role::Rcp));
                    continue;
                }

                // 6. `Rcp` scaling one of this site's numerators `r[0]/r[2]/r[3]`:
                //    `(s * num) * (s / den) == num / den` is sign-invariant.
                if role == Role::Rcp && overwrites_safely {
                    if matches!(name, "v_mul_f32" | "v_mul_legacy_f32")
                        && valu.src.len() == 2
                        && src_hits.len() == 1
                    {
                        let other = valu.src[1 - src_hits[0]];
                        if operand_val(uinst, other).is_some_and(|ov| site_nums.contains(&ov)) {
                            continue;
                        }
                    }
                    if matches!(name, "v_fma_f32" | "v_mad_f32" | "v_fmac_f32" | "v_mac_f32")
                        && valu.src.len() >= 2
                        && src_hits.len() == 1
                        && src_hits[0] < 2
                    {
                        let other = valu.src[1 - src_hits[0]];
                        if operand_val(uinst, other).is_some_and(|ov| site_nums.contains(&ov)) {
                            continue;
                        }
                    }
                }

                return true;
            }
        }
    }

    false
}

fn hw_rt_safe_sites_active() -> bool {
    // vrt1 owns every GPURT loop site (not the safe visibility subset).
    if hw_rt_vrt1_env() {
        return false;
    }
    HW_RT_SAFE_SITES.get() || hw_rt_safe_env()
}

/// Sites of `image_bvh*_intersect_ray` inside a natural loop (supported GPURT form).
///
/// Under `BAREMETAL_HW_RT=safe`, only [`crate::emit::rayquery_match::find_bvh_walks`] sites
/// (side-effect-free visibility/shadow loops) are returned.
pub(crate) fn gpur_t_loop_sites(p: &Program) -> HashSet<(usize, usize)> {
    if hw_rt_safe_sites_active() {
        return crate::emit::rayquery_match::find_bvh_walks(p)
            .into_iter()
            .filter(|s| supported_hw_rt_form(&p.blocks[s.bvh_site.0].insts[s.bvh_site.1]))
            .map(|s| s.bvh_site)
            .collect();
    }
    if hw_rt_vrt1_env() {
        // VRT1 lifts every supported `image_bvh*` site in compute programs (matching metalx census),
        // including any unrolled or pre-loop root tests that would otherwise hit the empty VRT1 box.
        let mut sites = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name().starts_with("image_bvh") && supported_hw_rt_form(inst) {
                    sites.insert((b, i));
                }
            }
        }
        return sites;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rank = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        rank[b] = n;
    }
    let loops = super::wide_loops::natural_loops(p, &rank);
    if loops.is_empty() {
        return HashSet::new();
    }
    let mut in_loop = HashSet::new();
    for body in loops.values() {
        in_loop.extend(body.iter().copied());
    }
    let mut sites = HashSet::new();
    for &b in &in_loop {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name().starts_with("image_bvh") && supported_hw_rt_form(inst) {
                sites.insert((b, i));
            }
        }
    }
    sites
}

fn supported_hw_rt_form(inst: &Inst) -> bool {
    let Fields::Image {
        data,
        addr,
        rsrc,
        a16,
        d16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if *a16 || *d16 || *tfe || *lwe {
        return false;
    }
    matches!(*data, Operand::Vector { dwords: 4, .. })
        && matches!(*rsrc, Operand::Scalar { .. })
        && addr.iter().any(|a| matches!(a, Operand::Vector { .. }))
}

/// Where a site reads its nodes.
enum Nodes {
    /// A raw buffer and the node's byte offset in it.
    Buffer(V, V),
    /// The node's 64-bit GPU address.
    Raw(V),
}

#[derive(Clone, Copy)]
enum ImageBase {
    Raw,
    Buffer(V),
}

/// A ray: extent, origin, direction, inverse direction (f32).
struct Ray {
    extent: V,
    origin: [V; 3],
    dir: [V; 3],
    inv: [V; 3],
}

impl Lower<'_> {
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            a16,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 {
            return Err("a BVH intersection with 16-bit directions");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = regs
                .get(k)
                .and_then(|&r| inst.read(Reg::V(r)))
                .ok_or("a BVH intersection operand")?;
            l.i32_of(v)
        };
        if self.hw_rt && self.hw_rt_sites.contains(&(b, i)) {
            if hw_rt_vrt1_env() {
                return self.bvh_vrt1(inst, &regs, wide, b, i);
            }
            return self.bvh_hw_rt(inst, &regs, wide, b, i);
        }
        let node = word(self, 0)?;
        if self.x.bvh_no_hit {
            let Operand::Vector { reg: out, .. } = *data else {
                return Err("a BVH intersection result");
            };
            let guard = self.guard(b, i)?;
            // Empty scene, in the instruction's encoding: triangle miss (+inf, 1, 0, 0),
            // or four INVALID children for a box/instance/procedural node. Do not even
            // form a node address, much less read an unbuilt node through it.
            let c = self.cur;
            let seven = self.s.m.i32(7);
            let ty = self.s.m.bin(c, Bin::And, node, seven);
            let four = self.s.m.i32(4);
            let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);
            let none = self.s.m.i32(INVALID);
            if self.shadow_occlusion {
                let extent = word(self, 1 + usize::from(wide))?;
                let result = self.shadow_occluder(ty, is_tri, extent);
                for (k, value) in result.into_iter().enumerate() {
                    self.write(inst, Reg::V(out + k as u8), value, guard);
                }
                return Ok(());
            }
            for (k, m) in [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0].into_iter().enumerate() {
                let miss = self.s.m.i32(m);
                let value = self.s.m.select(c, is_tri, miss, none);
                self.write(inst, Reg::V(out + k as u8), value, guard);
            }
            return Ok(());
        }
        let node_hi = if wide { Some(word(self, 1)?) } else { None };
        let first = 1 + usize::from(wide);
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let w = word(self, first + k)?;
            *x = self.as_float(w);
        }
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            dir: [f[4], f[5], f[6]],
            inv: [f[7], f[8], f[9]],
        };
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH intersection result");
        };
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let i64t = self.s.m.int(64);
        // The node's byte offset from the BVH's base: (pointer & !7) * 8.
        let not7 = self.s.m.i32(!7);
        let lo = self.s.m.bin(c, Bin::And, node, not7);
        let nodes = match self.descriptors.get(&((b, i), false)).copied() {
            Some(src) if matches!(src, Source::Built { .. }) => {
                // shortcut: the root address is taken to be 256-byte aligned
                // (the descriptor drops its low byte, not known here).
                let (k, dynamic) = self.built_offset(src)?;
                let three = self.s.m.i32(3);
                let mut at = self.s.m.bin(c, Bin::Shl, lo, three);
                let k = self.s.m.i32(k);
                at = self.s.m.bin(c, Bin::Add, at, k);
                if let Some(d) = dynamic {
                    at = self.s.m.bin(c, Bin::Add, at, d);
                }
                // A root view is title memory there (bounds-checked).
                match self.root_address(src) {
                    Some((root_lo, root_hi)) => {
                        self.s.flags |= super::flags::INT64;
                        let base = wide64(self, root_lo, root_hi);
                        let zero = self.s.m.i32(0);
                        let at = wide64(self, at, zero);
                        Nodes::Raw(self.s.m.bin(c, Bin::Add, base, at))
                    }
                    None => Nodes::Buffer(self.handle((b, i), src, false, (11, 0))?, at),
                }
            }
            Some(_) => return Err("a BVH descriptor"),
            None => {
                // base = (dword 0 | dword 1 bits 0-7 << 32) << 8.
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a BVH descriptor");
                };
                let mut d = Vec::new();
                for k in 0..2 {
                    let v = inst.read(Reg::S(code + k)).ok_or("a BVH descriptor")?;
                    d.push(self.i32_of(v)?);
                }
                self.s.flags |= super::flags::INT64;
                let ff = self.s.m.i32(0xFF);
                let hi = self.s.m.bin(c, Bin::And, d[1], ff);
                let base = wide64(self, d[0], hi);
                let k8 = self.s.m.int_const(i64t, 8);
                let base = self.s.m.bin(c, Bin::Shl, base, k8);
                let zero = self.s.m.i32(0);
                let ptr = wide64(self, lo, node_hi.unwrap_or(zero));
                let k3 = self.s.m.int_const(i64t, 3);
                let off = self.s.m.bin(c, Bin::Shl, ptr, k3);
                Nodes::Raw(self.s.m.bin(c, Bin::Add, base, off))
            }
        };
        // Inactive lanes may hold any pointer: they read nothing.
        let at = self.begin_guarded(guard);
        let r = self.bvh_lanes(&nodes, node, &ray);
        let r = match r {
            Ok(r) => r,
            Err(why) => {
                self.end_guarded(at, &[]);
                return Err(why);
            }
        };
        let zero = self.s.m.i32(0);
        let r = self.end_guarded(at, &r.map(|x| (x, zero)));
        for (k, &x) in r.iter().enumerate() {
            self.write(inst, Reg::V(out + k as u8), x, guard);
        }
        Ok(())
    }

    /// VRT1 structure-image lift (`BAREMETAL_HW_RT=vrt1`/`3`): stub check, then
    /// MetalX state machine (DONE/WAITS/ELECTED/GIVEN) with Shared wave election.
    fn bvh_vrt1(
        &mut self,
        inst: &Inst,
        regs: &[u8],
        wide: bool,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        let Fields::Image { data, rsrc, .. } = &inst.fields else {
            unreachable!()
        };
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH intersection result");
        };
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = regs
                .get(k)
                .and_then(|&r| inst.read(Reg::V(r)))
                .ok_or("a BVH intersection operand")?;
            l.i32_of(v)
        };
        let node = word(self, 0)?;
        let node_hi = if wide { Some(word(self, 1)?) } else { None };
        let first = 1 + usize::from(wide);
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let w = word(self, first + k)?;
            *x = self.as_float(w);
        }
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            dir: [f[4], f[5], f[6]],
            inv: [f[7], f[8], f[9]],
        };
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let not7 = self.s.m.i32(!7);
        let lo = self.s.m.bin(c, Bin::And, node, not7);
        let shared = !wide;

        let (nodes, image_base) = match self.descriptors.get(&((b, i), false)).copied() {
            Some(src) if matches!(src, Source::Built { .. }) => {
                let (k, dynamic) = self.built_offset(src)?;
                let three = self.s.m.i32(3);
                let mut at = self.s.m.bin(c, Bin::Shl, lo, three);
                let k = self.s.m.i32(k);
                at = self.s.m.bin(c, Bin::Add, at, k);
                if let Some(d) = dynamic {
                    at = self.s.m.bin(c, Bin::Add, at, d);
                }
                match self.root_address(src) {
                    Some((root_lo, root_hi)) => {
                        self.s.flags |= super::flags::INT64;
                        let base = wide64(self, root_lo, root_hi);
                        let zero = self.s.m.i32(0);
                        let at64 = wide64(self, at, zero);
                        (
                            Nodes::Raw(self.s.m.bin(c, Bin::Add, base, at64)),
                            ImageBase::Raw,
                        )
                    }
                    None => {
                        let h = self.handle((b, i), src, false, (11, 0))?;
                        (Nodes::Buffer(h, at), ImageBase::Buffer(h))
                    }
                }
            }
            Some(_) => return Err("a BVH descriptor"),
            None => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a BVH descriptor");
                };
                let mut d = Vec::new();
                for k in 0..2 {
                    let v = inst.read(Reg::S(code + k)).ok_or("a BVH descriptor")?;
                    d.push(self.i32_of(v)?);
                }
                self.s.flags |= super::flags::INT64;
                let ff = self.s.m.i32(0xFF);
                let hi = self.s.m.bin(c, Bin::And, d[1], ff);
                let base = wide64(self, d[0], hi);
                let k8 = self.s.m.int_const(i64t, 8);
                let base = self.s.m.bin(c, Bin::Shl, base, k8);
                let zero = self.s.m.i32(0);
                let ptr = wide64(self, lo, node_hi.unwrap_or(zero));
                let k3 = self.s.m.int_const(i64t, 3);
                let off = self.s.m.bin(c, Bin::Shl, ptr, k3);
                (
                    Nodes::Raw(self.s.m.bin(c, Bin::Add, base, off)),
                    ImageBase::Raw,
                )
            }
        };

        // Whole-wave vote open (metalx `rt_vote_open`) BEFORE the lane guard,
        // so inactive lanes keep NO_VOTE and never hijack `WaveActiveMin` in `vrt1_elect`.
        let vrt1 = self.hw_rt_query_vrt1()?;
        if shared {
            if let Some(vote) = vrt1.vote {
                let none_vote = self.s.m.i32(rayquery::NO_VOTE);
                self.s.m.store(self.cur, vote, none_vote);
            }
        }

        // Guard ALL per-lane stub loads, RayQuery calls, state transitions, and votes by `EXEC`.
        let at_guard = self.begin_guarded(guard);
        let (soft_bb, image_bb, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );

        let stub_words = match (&nodes, image_base) {
            (Nodes::Raw(node_addr), ImageBase::Raw) => {
                let c = self.cur;
                let page = self.s.m.int_const(i64t, 0xff);
                let low_byte = self.s.m.bin(c, Bin::And, *node_addr, page);
                let zero64 = self.s.m.int_const(i64t, 0);
                let tri_align = self.s.m.int_const(i64t, i64::from(abi::TRIANGLE & 0xff));
                let aligned_box = self.s.m.cmp(c, pred::EQ, low_byte, zero64);
                let aligned_tri = self.s.m.cmp(c, pred::EQ, low_byte, tri_align);
                let aligned = self.s.m.bin(c, Bin::Or, aligned_box, aligned_tri);
                let stub_bb = self.s.m.new_block();
                self.s
                    .m
                    .terminate(c, Term::CondBr(aligned, stub_bb, soft_bb));
                self.cur = stub_bb;
                let back_box =
                    self.s
                        .m
                        .int_const(i64t, -i64::from(abi::IMAGE_ROOT - abi::STUB));
                let back_tri = self
                    .s
                    .m
                    .int_const(i64t, -i64::from(abi::TRIANGLE - abi::STUB));
                let back = self.s.m.select(stub_bb, aligned_tri, back_tri, back_box);
                let stub_addr = self.s.m.bin(stub_bb, Bin::Add, *node_addr, back);
                match self.raw_load(stub_addr, 0, 2) {
                    Ok(v) => v,
                    Err(why) => {
                        self.end_guarded(at_guard, &[]);
                        return Err(why);
                    }
                }
            }
            (_, ImageBase::Buffer(h)) => {
                let zero_off = self.s.m.i32(0);
                match self.node_dwords(&Nodes::Buffer(h, zero_off), abi::STUB / 4, 2) {
                    Ok(v) => v,
                    Err(why) => {
                        self.end_guarded(at_guard, &[]);
                        return Err(why);
                    }
                }
            }
            (Nodes::Buffer(..), ImageBase::Raw) => unreachable!("raw image base needs raw node"),
        };
        let stub_end = self.cur;
        let (magic, slot) = (stub_words[0], stub_words[1]);
        let ours = rayquery::names_image(&mut self.s.m, stub_end, magic, slot);
        self.s
            .m
            .terminate(stub_end, Term::CondBr(ours, image_bb, soft_bb));

        self.cur = soft_bb;
        let none = self.s.m.i32(INVALID);
        let soft = if rt_no_soft_bvh() {
            [none; 4]
        } else {
            match self.bvh_lanes(&nodes, node, &ray) {
                Ok(r) => r,
                Err(why) => {
                    self.end_guarded(at_guard, &[]);
                    return Err(why);
                }
            }
        };
        let zero = self.s.m.i32(0);
        let soft_end = self.cur;
        self.s.m.terminate(soft_end, Term::Br(join));

        // --- image path ---
        self.cur = image_bb;
        let query = vrt1.query;

        let seven = self.s.m.i32(7);
        let kind = self.s.m.bin(image_bb, Bin::And, node, seven);
        let (top_bb, bottom_bb, mark_bb, tri_bb, other_bb) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        let is_top = self.s.m.cmp(image_bb, pred::NE, slot, zero);
        let (k5, k4) = (self.s.m.i32(5), self.s.m.i32(4));
        let root_ptr = self.s.m.i32(abi::ROOT_POINTER);
        let mark_ptr = self.s.m.i32(abi::MARK_POINTER);
        let tri_ptr = self.s.m.i32(abi::TRIANGLE_POINTER);
        let is_root = {
            let by_kind = self.s.m.cmp(image_bb, pred::EQ, kind, k5);
            let by_rel = self.s.m.cmp(image_bb, pred::EQ, node, root_ptr);
            self.s.m.bin(image_bb, Bin::Or, by_kind, by_rel)
        };
        let is_mark = {
            let by_kind = self.s.m.cmp(image_bb, pred::EQ, kind, k4);
            let by_rel = self.s.m.cmp(image_bb, pred::EQ, node, mark_ptr);
            self.s.m.bin(image_bb, Bin::Or, by_kind, by_rel)
        };
        let is_tri = {
            let by_kind = self.s.m.cmp(image_bb, pred::IULT, kind, k4);
            let by_rel = self.s.m.cmp(image_bb, pred::EQ, node, tri_ptr);
            self.s.m.bin(image_bb, Bin::Or, by_kind, by_rel)
        };
        let not_tri = self.s.m.new_block();
        self.s
            .m
            .terminate(image_bb, Term::CondBr(is_tri, tri_bb, not_tri));
        // Dispatch top vs bottom first (matches metalx) so a bottom-level box16 never routes to mark_bb.
        let top_dispatch = self.s.m.new_block();
        let bottom_dispatch = self.s.m.new_block();
        self.s
            .m
            .terminate(not_tri, Term::CondBr(is_top, top_dispatch, bottom_dispatch));
        let top_not_root = self.s.m.new_block();
        self.s
            .m
            .terminate(top_dispatch, Term::CondBr(is_root, top_bb, top_not_root));
        self.s
            .m
            .terminate(top_not_root, Term::CondBr(is_mark, mark_bb, other_bb));
        let is_box = self.s.m.bin(bottom_dispatch, Bin::Or, is_root, is_mark);
        self.s
            .m
            .terminate(bottom_dispatch, Term::CondBr(is_box, bottom_bb, other_bb));

        let none = self.s.m.i32(INVALID);
        let (waits_k, elected_k, given_k) = (
            self.s.m.i32(abi::WAITS),
            self.s.m.i32(abi::ELECTED),
            self.s.m.i32(abi::GIVEN_ABOVE),
        );
        let mark_pointer = self.s.m.i32(abi::MARK_POINTER);
        let present = self.s.m.new_block();
        let present_new = self.s.m.new_block();
        let nothing = self.s.m.new_block();
        let mut presents_new: Vec<(V, usize)> = Vec::new();
        let mut presents: Vec<(V, usize)> = Vec::new();
        let mut ends: Vec<([V; 4], usize)> = Vec::new();

        // Load InstanceNode flags (+52) into `instance_flags` for CCW facing.
        // Runs once in `present_new` (shared by all 4 `present_hit` call sites), in its own
        // block so `memory`/`raw_load` CFG cannot re-terminate `bb`.
        let store_inst_flags = |l: &mut Self, bb: usize, idx: V, inst_flags_cell: V| -> usize {
            let flags_bb = l.s.m.new_block();
            l.s.m.terminate(bb, Term::Br(flags_bb));
            l.cur = flags_bb;
            if let Nodes::Raw(node_addr) = &nodes {
                let stride = l.s.m.i32(abi::INSTANCE_STRIDE);
                let flags_off = l.s.m.i32(
                    abi::INSTANCE_BASE - abi::IMAGE_ROOT + abi::INSTANCE_FLAGS_OFFSET,
                );
                let inst_off = l.s.m.bin(flags_bb, Bin::Mul, idx, stride);
                let off = l.s.m.bin(flags_bb, Bin::Add, inst_off, flags_off);
                let off64 = l.s.m.cast(flags_bb, Cast::ZExt, off, i64t);
                let addr = l.s.m.bin(flags_bb, Bin::Add, *node_addr, off64);
                if let Ok(words) = l.raw_load(addr, 0, 1) {
                    let end = l.cur;
                    l.s.m.store(end, inst_flags_cell, words[0]);
                }
            }
            l.cur
        };

        // Present a candidate (shown=0) or hardware-committed opaque hit (shown=1).
        let present_hit = |l: &mut Self,
                           bb: usize,
                           idx: V,
                           committed: bool,
                           presents_new: &mut Vec<(V, usize)>| {
            let zero = l.s.m.i32(0);
            let one = l.s.m.i32(1);
            l.s.m.store(bb, vrt1.state, waits_k);
            if let Some(shown) = vrt1.shown {
                l.s.m
                    .store(bb, shown, if committed { one } else { zero });
            }
            if let Some(cell) = vrt1.instance {
                l.s.m.store(bb, cell, idx);
            }
            l.s.m.terminate(bb, Term::Br(present_new));
            presents_new.push((idx, bb));
        };

        // Proceed==false: present CommittedStatus triangle unless FORCE_NON_OPAQUE or title-committed.
        let finish_step = |l: &mut Self, miss: usize, presents_new: &mut Vec<(V, usize)>| {
            let status = {
                let mut rq = RayQueryEmit::new(&mut l.s);
                rq.committed_status(miss, query)
            };
            let permits = vrt1.permits.map(|cell| l.s.m.load(miss, cell));
            let status_hit = rayquery::committed_triangle_hit(&mut l.s.m, miss, status, permits);
            if let Some(exp_cells) = vrt1.explicit {
                let (check_bb, show_bb, done_bb) = (
                    l.s.m.new_block(),
                    l.s.m.new_block(),
                    l.s.m.new_block(),
                );
                l.s.m
                    .terminate(miss, Term::CondBr(status_hit, check_bb, done_bb));
                let (idx, geom, prim) = {
                    let mut rq = RayQueryEmit::new(&mut l.s);
                    (
                        rq.committed_instance_index(check_bb, query),
                        rq.committed_geometry_index(check_bb, query),
                        rq.committed_primitive_index(check_bb, query),
                    )
                };
                let explicit = exp_cells.map(|cell| l.s.m.load(check_bb, cell));
                let other = rayquery::not_explicit(&mut l.s.m, check_bb, explicit, [idx, geom, prim]);
                l.s.m
                    .terminate(check_bb, Term::CondBr(other, show_bb, done_bb));
                present_hit(l, show_bb, idx, true, presents_new);
                l.s.m.terminate(done_bb, Term::Br(nothing));
            } else {
                let (show_bb, done_bb) = (l.s.m.new_block(), l.s.m.new_block());
                l.s.m
                    .terminate(miss, Term::CondBr(status_hit, show_bb, done_bb));
                let idx = {
                    let mut rq = RayQueryEmit::new(&mut l.s);
                    rq.committed_instance_index(show_bb, query)
                };
                present_hit(l, show_bb, idx, true, presents_new);
                l.s.m.terminate(done_bb, Term::Br(nothing));
            }
        };

        // Top root: TraceRayInline + Proceed.
        {
            let base_idx = self.user_at(UserData {
                index: USER_HW_RT_TLAS,
                slot: HW_RT_TLAS,
                root: RootType::Constants,
                dword: 0,
            });
            let index = self.s.m.bin(top_bb, Bin::Add, base_idx, slot);
            let accel = self.s.heap_handle(top_bb, index, false, true, STRUCTURE);
            self.heap[0] = true;
            let (trace_flags_v, mask_v, permits_val) = self.vrt1_emit_trace_args(top_bb, (b, i));
            let tmin = self.s.m.f32(0);
            let tmax = rayquery::trace_extent(&mut self.s.m, top_bb, ray.extent);
            self.s.m.store(top_bb, vrt1.steps, zero);
            if let Some(shown) = vrt1.shown {
                self.s.m.store(top_bb, shown, zero);
            }
            if let Some(permits) = vrt1.permits {
                self.s.m.store(top_bb, permits, permits_val);
            }
            if let Some(exp_cells) = vrt1.explicit {
                let no_vote = self.s.m.i32(rayquery::NO_VOTE);
                self.s.m.store(top_bb, exp_cells[0], no_vote);
                self.s.m.store(top_bb, exp_cells[1], zero);
                self.s.m.store(top_bb, exp_cells[2], zero);
            }
            if let (Some(clo), Some(chi)) = (vrt1.committed_lo, vrt1.committed_hi) {
                self.s.m.store(top_bb, clo, zero);
                self.s.m.store(top_bb, chi, zero);
            }
            {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.trace_ray_inline(
                    top_bb,
                    query,
                    accel,
                    trace_flags_v,
                    mask_v,
                    ray.origin,
                    tmin,
                    ray.dir,
                    tmax,
                );
            }
            let step = self.s.m.new_block();
            self.s.m.terminate(top_bb, Term::Br(step));
            let more = {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.proceed(step, query)
            };
            let (cand, miss) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(step, Term::CondBr(more, cand, miss));
            let idx = {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.candidate_instance_index(cand, query)
            };
            present_hit(self, cand, idx, false, &mut presents_new);
            finish_step(self, miss, &mut presents_new);
        }

        // Mark: commit if given & extent<=cand_t; else step when elected/waits; Shared waits
        // re-presents even when `shown == 1` (matches metalx `unless_shown` on given/left only).
        {
            let state = self.s.m.load(mark_bb, vrt1.state);
            let is_shown = match vrt1.shown {
                Some(shown) => {
                    let shown_flag = self.s.m.load(mark_bb, shown);
                    self.s.m.cmp(mark_bb, pred::NE, shown_flag, zero)
                }
                None => self.s.m.bool(true),
            };
            let is_given = self.s.m.cmp(mark_bb, pred::IUGT, state, given_k);
            let (given, not_given, judge) = (
                self.s.m.new_block(),
                self.s.m.new_block(),
                self.s.m.new_block(),
            );
            self.s
                .m
                .terminate(mark_bb, Term::CondBr(is_given, given, not_given));
            self.s
                .m
                .terminate(given, Term::CondBr(is_shown, nothing, judge));
            let far = {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.candidate_ray_t(judge, query)
            };
            let kept = self.s.m.cmp(judge, pred::OLE, ray.extent, far);
            let (commit, step) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(judge, Term::CondBr(kept, commit, step));
            {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.commit_non_opaque_triangle_hit(commit, query);
            }
            if let Some(exp_cells) = vrt1.explicit {
                let (c_inst, c_geom, c_prim) = {
                    let mut rq = RayQueryEmit::new(&mut self.s);
                    (
                        rq.candidate_instance_index(commit, query),
                        rq.candidate_geometry_index(commit, query),
                        rq.candidate_primitive_index(commit, query),
                    )
                };
                self.s.m.store(commit, exp_cells[0], c_inst);
                self.s.m.store(commit, exp_cells[1], c_geom);
                self.s.m.store(commit, exp_cells[2], c_prim);
            }
            if let (Some(clo), Some(chi)) = (vrt1.committed_lo, vrt1.committed_hi) {
                // Remember the committed triangle node address so post-loop C5 loads
                // still resolve CommittedGeometryIndex / CommittedPrimitiveIndex after DONE.
                let state_hi = self.s.m.load(commit, vrt1.state_high);
                self.s.m.store(commit, clo, state);
                self.s.m.store(commit, chi, state_hi);
            }
            self.s.m.terminate(commit, Term::Br(step));

            let left_state = if shared { elected_k } else { waits_k };
            let is_left = self.s.m.cmp(not_given, pred::EQ, state, left_state);
            let left = self.s.m.new_block();
            if shared {
                let (other, waiting) = (self.s.m.new_block(), self.s.m.new_block());
                self.s
                    .m
                    .terminate(not_given, Term::CondBr(is_left, left, other));
                let waits = self.s.m.cmp(other, pred::EQ, state, waits_k);
                self.s
                    .m
                    .terminate(other, Term::CondBr(waits, waiting, nothing));
                let again = self
                    .s
                    .m
                    .load(waiting, vrt1.instance.expect("shared instance"));
                self.s.m.terminate(waiting, Term::Br(present));
                presents.push((again, waiting));
            } else {
                self.s
                    .m
                    .terminate(not_given, Term::CondBr(is_left, left, nothing));
            }
            self.s
                .m
                .terminate(left, Term::CondBr(is_shown, nothing, step));

            // Cap only actual `Proceed()` steps (never Shared WAITS re-presents) so wave-coherent
            // RTGI rays are never truncated while waiting for other lanes' instances to be elected.
            let steps = self.s.m.load(step, vrt1.steps);
            let one = self.s.m.i32(1);
            let next = self.s.m.bin(step, Bin::Add, steps, one);
            self.s.m.store(step, vrt1.steps, next);
            let max = self.s.m.i32(rayquery::MAX_RQ_STEPS);
            let over = self.s.m.cmp(step, pred::IUGE, next, max);
            let do_proceed = self.s.m.new_block();
            self.s
                .m
                .terminate(step, Term::CondBr(over, nothing, do_proceed));

            let more = {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.proceed(do_proceed, query)
            };
            let (cand, miss) = (self.s.m.new_block(), self.s.m.new_block());
            self.s
                .m
                .terminate(do_proceed, Term::CondBr(more, cand, miss));
            let idx = {
                let mut rq = RayQueryEmit::new(&mut self.s);
                rq.candidate_instance_index(cand, query)
            };
            present_hit(self, cand, idx, false, &mut presents_new);
            finish_step(self, miss, &mut presents_new);
        }

        {
            let new_idx = self.s.m.phi(present_new, self.s.t.i32);
            self.s.m.set_phi(new_idx, presents_new);
            let after = if let Some(inst_flags_cell) = vrt1.instance_flags {
                store_inst_flags(self, present_new, new_idx, inst_flags_cell)
            } else {
                present_new
            };
            self.s.m.terminate(after, Term::Br(present));
            presents.push((new_idx, after));

            let index = if presents.len() == 1 {
                presents[0].0
            } else {
                let phi = self.s.m.phi(present, self.s.t.i32);
                self.s.m.set_phi(phi, presents);
                phi
            };
            // Re-store vote here (including Shared WAITS re-present) so election
            // cannot see NO_VOTE after the whole-wave vote open.
            if shared {
                if let Some(vote) = vrt1.vote {
                    self.s.m.store(present, vote, index);
                }
            }
            let first = if shared {
                none
            } else {
                rayquery::instance_node(&mut self.s.m, present, index)
            };
            ends.push(([first, mark_pointer, none, none], present));
            self.s.m.terminate(present, Term::Br(join));
            self.s.m.store(nothing, vrt1.state, zero);
            ends.push(([none; 4], nothing));
            self.s.m.terminate(nothing, Term::Br(join));
        }

        // Bottom: give triangle when WAITS (Mixed) or ELECTED (Shared).
        {
            let state = self.s.m.load(bottom_bb, vrt1.state);
            let left_state = if shared { elected_k } else { waits_k };
            let ready = self.s.m.cmp(bottom_bb, pred::EQ, state, left_state);
            let (give, empty) = (self.s.m.new_block(), self.s.m.new_block());
            self.s
                .m
                .terminate(bottom_bb, Term::CondBr(ready, give, empty));
            let tri = self.s.m.i32(abi::TRIANGLE_POINTER);
            let (tri_lo, tri_hi) = if let Nodes::Raw(node_addr) = &nodes {
                let off = self
                    .s
                    .m
                    .int_const(i64t, i64::from(abi::TRIANGLE - abi::IMAGE_ROOT));
                let tri_addr = self.s.m.bin(give, Bin::Add, *node_addr, off);
                let lo = self.s.m.cast(give, Cast::Trunc, tri_addr, self.s.t.i32);
                let shift = self.s.m.int_const(i64t, 32);
                let hi64 = self.s.m.bin(give, Bin::LShr, tri_addr, shift);
                let hi = self.s.m.cast(give, Cast::Trunc, hi64, self.s.t.i32);
                (lo, hi)
            } else {
                (self.s.m.i32(abi::TRIANGLE), zero)
            };
            self.s.m.store(give, vrt1.state, tri_lo);
            self.s.m.store(give, vrt1.state_high, tri_hi);
            if let (Some(clo), Some(chi)) = (vrt1.committed_lo, vrt1.committed_hi) {
                // Hardware-committed opaque hit (`shown != 0`) also records its triangle-node VA
                // for post-loop C5 metadata loads after `nothing` resets `state` to DONE.
                match vrt1.shown {
                    Some(shown_cell) => {
                        let shown_give = self.s.m.load(give, shown_cell);
                        let is_shown_give = self.s.m.cmp(give, pred::NE, shown_give, zero);
                        let old_clo = self.s.m.load(give, clo);
                        let old_chi = self.s.m.load(give, chi);
                        let new_clo = self.s.m.select(give, is_shown_give, tri_lo, old_clo);
                        let new_chi = self.s.m.select(give, is_shown_give, tri_hi, old_chi);
                        self.s.m.store(give, clo, new_clo);
                        self.s.m.store(give, chi, new_chi);
                    }
                    None => {
                        self.s.m.store(give, clo, tri_lo);
                        self.s.m.store(give, chi, tri_hi);
                    }
                }
            }
            ends.push(([tri, none, none, none], give));
            self.s.m.terminate(give, Term::Br(join));
            ends.push(([none; 4], empty));
            self.s.m.terminate(empty, Term::Br(join));
        }

        // Triangle: candidate hit when state names this node.
        {
            let state = [
                self.s.m.load(tri_bb, vrt1.state),
                self.s.m.load(tri_bb, vrt1.state_high),
            ];
            let ours = match &nodes {
                Nodes::Raw(node_addr) => {
                    let lo = self.s.m.cast(tri_bb, Cast::Trunc, *node_addr, self.s.t.i32);
                    let shift = self.s.m.int_const(i64t, 32);
                    let hi64 = self.s.m.bin(tri_bb, Bin::LShr, *node_addr, shift);
                    let hi = self.s.m.cast(tri_bb, Cast::Trunc, hi64, self.s.t.i32);
                    rayquery::gives_triangle(&mut self.s.m, tri_bb, state, [lo, hi], kind)
                }
                Nodes::Buffer(..) => {
                    let node_lo = self.s.m.i32(abi::TRIANGLE);
                    rayquery::gives_triangle(&mut self.s.m, tri_bb, state, [node_lo, zero], kind)
                }
            };
            let (cand, soft_tri) = (self.s.m.new_block(), self.s.m.new_block());
            self.s
                .m
                .terminate(tri_bb, Term::CondBr(ours, cand, soft_tri));
            let hit_from =
                |l: &mut Self, bb: usize, committed: bool, target: usize| -> ([V; 4], usize) {
                    let row = if let Some(inst_flags_cell) = vrt1.instance_flags {
                        let (t, front, u, v) = {
                            let mut rq = RayQueryEmit::new(&mut l.s);
                            if committed {
                                (
                                    rq.committed_ray_t(bb, query),
                                    rq.committed_triangle_front_face(bb, query),
                                    rq.committed_triangle_barycentrics(bb, query, 0),
                                    rq.committed_triangle_barycentrics(bb, query, 1),
                                )
                            } else {
                                (
                                    rq.candidate_ray_t(bb, query),
                                    rq.candidate_triangle_front_face(bb, query),
                                    rq.candidate_triangle_barycentrics(bb, query, 0),
                                    rq.candidate_triangle_barycentrics(bb, query, 1),
                                )
                            }
                        };
                        let inst_flags = l.s.m.load(bb, inst_flags_cell);
                        rayquery::encode_triangle_hit(&mut l.s.m, bb, t, front, u, v, inst_flags)
                    } else {
                        let (t, u, v) = {
                            let mut rq = RayQueryEmit::new(&mut l.s);
                            if committed {
                                (
                                    rq.committed_ray_t(bb, query),
                                    rq.committed_triangle_barycentrics(bb, query, 0),
                                    rq.committed_triangle_barycentrics(bb, query, 1),
                                )
                            } else {
                                (
                                    rq.candidate_ray_t(bb, query),
                                    rq.candidate_triangle_barycentrics(bb, query, 0),
                                    rq.candidate_triangle_barycentrics(bb, query, 1),
                                )
                            }
                        };
                        rayquery::encode_triangle_hit_positive(&mut l.s.m, bb, t, u, v)
                    };
                    l.s.m.terminate(bb, Term::Br(target));
                    (row, bb)
                };
            // metalx rq_hit: committed accessors when shown, else candidate.
            if let Some(shown_cell) = vrt1.shown {
                let shown_flag = self.s.m.load(cand, shown_cell);
                let is_shown = self.s.m.cmp(cand, pred::NE, shown_flag, zero);
                let (comm_bb, cand_bb, hit_join) = (
                    self.s.m.new_block(),
                    self.s.m.new_block(),
                    self.s.m.new_block(),
                );
                self.s
                    .m
                    .terminate(cand, Term::CondBr(is_shown, comm_bb, cand_bb));
                let (comm_row, comm_end) = hit_from(self, comm_bb, true, hit_join);
                let (cand_row, cand_end) = hit_from(self, cand_bb, false, hit_join);
                self.cur = hit_join;
                let hit_row: [V; 4] = std::array::from_fn(|n| {
                    let phi = self.s.m.phi(hit_join, self.s.t.i32);
                    self.s.m.set_phi(
                        phi,
                        vec![(comm_row[n], comm_end), (cand_row[n], cand_end)],
                    );
                    phi
                });
                ends.push((hit_row, hit_join));
                self.s.m.terminate(hit_join, Term::Br(join));
            } else {
                // Every site is statically force-opaque: every presented hit is hardware-committed.
                let (comm_row, comm_end) = hit_from(self, cand, true, join);
                ends.push((comm_row, comm_end));
            }
            let miss = abi::TRIANGLE_MISS.map(|w| self.s.m.i32(w));
            ends.push((miss, soft_tri));
            self.s.m.terminate(soft_tri, Term::Br(join));
        }

        self.cur = other_bb;
        // `other_bb` is only entered when `kind = (node & 7) >= 6` (not triangle 0..=3, box16 4,
        // or box32 5), where `bvh_lanes` skips memory (`ty < 6` is false) and returns `[INVALID; 4]`.
        ends.push(([none; 4], other_bb));
        self.s.m.terminate(other_bb, Term::Br(join));

        self.cur = join;
        let i32t = self.s.t.i32;
        let inner: [V; 4] = std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            let mut incoming: Vec<(V, usize)> =
                ends.iter().map(|(row, bb)| (row[n], *bb)).collect();
            incoming.push((soft[n], soft_end));
            self.s.m.set_phi(phi, incoming);
            phi
        });
        let guarded_v = self.end_guarded(at_guard, &inner.map(|x| (x, none)));
        let mut result: [V; 4] = std::array::from_fn(|n| guarded_v[n]);

        if shared {
            let after = self.cur;
            let node_pair = match &nodes {
                Nodes::Raw(addr) => {
                    let lo = self.s.m.cast(after, Cast::Trunc, *addr, self.s.t.i32);
                    let shift = self.s.m.int_const(i64t, 32);
                    let hi64 = self.s.m.bin(after, Bin::LShr, *addr, shift);
                    let hi = self.s.m.cast(after, Cast::Trunc, hi64, self.s.t.i32);
                    (lo, hi)
                }
                Nodes::Buffer(_, at) => (*at, zero),
            };
            self.vrt1_elect(&mut result, node_pair);
        }

        for (k, value) in result.into_iter().enumerate() {
            self.write(inst, Reg::V(out + k as u8), value, guard);
        }
        self.uses_hw_rt = true;
        Ok(())
    }

    /// MetalX-style lift: box→Trace+SYNTH_TRI, triangle→committed hit, else NONE.
    fn bvh_hw_rt(
        &mut self,
        inst: &Inst,
        regs: &[u8],
        wide: bool,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        let Fields::Image { data, .. } = &inst.fields else {
            unreachable!()
        };
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH intersection result");
        };
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = regs
                .get(k)
                .and_then(|&r| inst.read(Reg::V(r)))
                .ok_or("a BVH intersection operand")?;
            l.i32_of(v)
        };
        let node = word(self, 0)?;
        let first = 1 + usize::from(wide);
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let w = word(self, first + k)?;
            *x = self.as_float(w);
        }
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            dir: [f[4], f[5], f[6]],
            inv: [f[7], f[8], f[9]],
        };
        let guard = self.guard(b, i)?;
        let query = self.hw_rt_query()?;
        let accel = self.hw_rt_accel()?;
        let c = self.cur;
        let seven = self.s.m.i32(7);
        let kind = self.s.m.bin(c, Bin::And, node, seven);
        let four = self.s.m.i32(4);
        let six = self.s.m.i32(6);
        let is_tri = self.s.m.cmp(c, pred::IULT, kind, four);
        let t6 = self.s.m.bin(c, Bin::And, kind, six);
        let is_box = self.s.m.cmp(c, pred::EQ, t6, four);

        let (box_bb, tri_bb, other_bb, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        let not_tri = self.s.m.new_block();
        self.s.m.terminate(c, Term::CondBr(is_tri, tri_bb, not_tri));
        self.s.m.terminate(not_tri, Term::CondBr(is_box, box_bb, other_bb));

        // Box: Trace the live TLAS; present a synthetic triangle child on hit.
        let flags_v = self.s.m.i32(rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES);
        let mask = self.s.m.i32(0xff);
        let tmin = self.s.m.f32(0);
        {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.trace_ray_inline(
                box_bb,
                query,
                accel,
                flags_v,
                mask,
                ray.origin,
                tmin,
                ray.dir,
                ray.extent,
            );
        }
        let more = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.proceed(box_bb, query)
        };
        let (step, after_trace) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(box_bb, Term::CondBr(more, step, after_trace));
        let hdr = self.s.m.new_block();
        self.s.m.terminate(step, Term::Br(hdr));
        let again = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.proceed(hdr, query)
        };
        self.s.m.terminate(hdr, Term::CondBr(again, hdr, after_trace));

        let status = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.committed_status(after_trace, query)
        };
        let tri_hit = self.s.m.i32(rayquery::op::COMMITTED_TRIANGLE_HIT);
        let got = self.s.m.cmp(after_trace, pred::EQ, status, tri_hit);
        let none = self.s.m.i32(INVALID);
        let child = self.s.m.i32(SYNTH_TRI);
        let first_child = self.s.m.select(after_trace, got, child, none);
        let box_result = [first_child, none, none, none];
        self.s.m.terminate(after_trace, Term::Br(join));

        // Triangle: committed hit as GPURT numerators (den = ±1 from front face).
        let (t, front, u, v) = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            let t = rq.committed_ray_t(tri_bb, query);
            let front = rq.committed_triangle_front_face(tri_bb, query);
            let u = rq.committed_triangle_barycentrics(tri_bb, query, 0);
            let v = rq.committed_triangle_barycentrics(tri_bb, query, 1);
            (t, front, u, v)
        };
        let status_t = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.committed_status(tri_bb, query)
        };
        let got_t = self.s.m.cmp(tri_bb, pred::EQ, status_t, tri_hit);
        let flags0 = self.s.m.i32(0);
        let encoded =
            rayquery::encode_triangle_hit(&mut self.s.m, tri_bb, t, front, u, v, flags0);
        let miss = abi::TRIANGLE_MISS.map(|w| self.s.m.i32(w));
        let tri_result: [V; 4] =
            std::array::from_fn(|n| self.s.m.select(tri_bb, got_t, encoded[n], miss[n]));
        self.s.m.terminate(tri_bb, Term::Br(join));

        self.s.m.terminate(other_bb, Term::Br(join));

        self.cur = join;
        let i32t = self.s.t.i32;
        let result: [V; 4] = std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (box_result[n], after_trace),
                    (tri_result[n], tri_bb),
                    (none, other_bb),
                ],
            );
            phi
        });
        for (k, value) in result.into_iter().enumerate() {
            self.write(inst, Reg::V(out + k as u8), value, guard);
        }
        self.uses_hw_rt = true;
        Ok(())
    }

    fn hw_rt_query(&mut self) -> Result<V, Why> {
        if let Some(q) = self.hw_rt_query {
            return Ok(q);
        }
        let entry = self.s.entry;
        let flags_v = self.s.m.i32(rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES);
        let q = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.allocate(entry, flags_v)
        };
        self.hw_rt_query = Some(q);
        Ok(q)
    }

    /// RayQuery + VRT1 state cells (DONE/WAITS/ELECTED/GIVEN, instance flags, election).
    pub(super) fn hw_rt_query_vrt1(&mut self) -> Result<rayquery::Vrt1State, Why> {
        if let Some(s) = self.hw_rt_vrt1 {
            return Ok(s);
        }
        #[cfg(test)]
        LAST_C5_STATE_SHOWN_LOADS.set(0);
        let entry = self.s.entry;
        let i32t = self.s.t.i32;
        self.ensure_vrt1_analyses();
        let slim = rt_vrt1_slim();
        let layout = if !slim {
            Vrt1Layout::FULL
        } else {
            let has_shared = self.hw_rt_sites.iter().any(|&(b, i)| {
                self.x.p.blocks[b].insts[i].name() != "image_bvh64_intersect_ray"
            });
            let all_static_force_opaque = self.hw_rt_sites.iter().all(|site| {
                !self.hw_rt_site_dynamic.contains_key(site)
                    && self
                        .hw_rt_site_flags
                        .get(site)
                        .copied()
                        .flatten()
                        .is_some_and(|f| {
                            f.opaque_path
                                && f.mask_value.is_none()
                                && (f.ray_flags & rayquery::ray_flag::FORCE_OPAQUE) != 0
                                && (f.ray_flags & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0
                        })
            });
            let uses_t_den_sign = bvh_uses_t_den_sign(self.x.p, &self.hw_rt_sites);
            compute_vrt1_layout(
                true,
                self.hw_rt_sites.len(),
                has_shared,
                self.hw_rt_allocated_flags,
                all_static_force_opaque,
                uses_t_den_sign,
                self.hw_rt_c5.as_ref(),
            )
        };
        let flags_v = self.s.m.i32(self.hw_rt_allocated_flags);
        let query = {
            let mut rq = RayQueryEmit::new(&mut self.s);
            rq.allocate(entry, flags_v)
        };
        let zero = self.s.m.i32(0);
        let none = (layout.wave_election || layout.explicit_commit)
            .then(|| self.s.m.i32(rayquery::NO_VOTE));
        let cell = |l: &mut Self, init: V| {
            let a = l.s.m.alloca(entry, i32t);
            l.s.m.store(entry, a, init);
            a
        };
        let state = cell(self, zero);
        let state_high = cell(self, zero);
        let instance_flags = layout.front_face.then(|| cell(self, zero));
        let (vote, elected, elect_root, instance) = if layout.wave_election {
            let no_vote = none.expect("NO_VOTE interned for wave_election");
            (
                Some(cell(self, no_vote)),
                Some(cell(self, no_vote)),
                Some((cell(self, zero), cell(self, zero))),
                Some(cell(self, no_vote)),
            )
        } else {
            (None, None, None, None)
        };
        let steps = cell(self, zero);
        let (shown, permits, explicit) = if layout.explicit_commit {
            let no_vote = none.expect("NO_VOTE interned for explicit_commit");
            (
                Some(cell(self, zero)),
                Some(cell(self, zero)),
                Some([cell(self, no_vote), cell(self, zero), cell(self, zero)]),
            )
        } else {
            (None, None, None)
        };
        let (committed_lo, committed_hi) = if layout.committed_meta {
            (Some(cell(self, zero)), Some(cell(self, zero)))
        } else {
            (None, None)
        };
        if layout.wave_election {
            self.s.flags |= super::flags::WAVE_OPS;
        }
        let vrt1 = rayquery::Vrt1State {
            query,
            state,
            state_high,
            instance_flags,
            vote,
            elected,
            elect_root,
            instance,
            steps,
            shown,
            permits,
            explicit,
            committed_lo,
            committed_hi,
        };
        #[cfg(test)]
        LAST_VRT1_ALLOCAS.set(vrt1.alloca_count());
        self.hw_rt_query = Some(query);
        self.hw_rt_vrt1 = Some(vrt1);
        Ok(vrt1)
    }

    /// Once per program: taint C5 sites + rays::flags analysis + C5 loop classification for VRT1.
    fn ensure_vrt1_analyses(&mut self) {
        if self.hw_rt_c5.is_some() {
            return;
        }
        let lifted: HashSet<_> = self.hw_rt_sites.iter().copied().collect();
        let lanes = crate::structure::structure(self.x.p).ok();
        let prep = taint::Prep::new(self.x.p, lanes.as_ref());
        // `BAREMETAL_RT_FIRST_HIT`'s lane walk models the plain per-lane form; keep it
        // fail-closed when the lowering uses paired/host-wide branches.
        prep.lowered_as_lanes.set(
            lanes.is_some() && !self.x.st.paired && self.x.st.host_branches.is_empty(),
        );
        let raw_c5 = taint::c5_loads(self.x.p, self.x.res, &prep, &lifted);

        let flags_on = crate::emit::rt_flags_enabled();
        let dyn_on = flags_on && crate::emit::rt_dynamic_flags();
        let mut allocated = u32::MAX;
        for &site in &self.hw_rt_sites {
            let sf = if !flags_on {
                None
            } else {
                match test_site_flags() {
                    Some(f) => f,
                    None => rt_flags::forced(rt_flags::site_flags(
                        self.x.p, self.x.res, &prep, site,
                    )),
                }
            };
            let dyn_f = if sf.is_none() && dyn_on {
                rt_flags::site_dynamic_flags(self.x.p, self.x.res, &prep, site)
            } else {
                None
            };
            let ray_flags = match (sf, dyn_f) {
                (Some(f), _) => {
                    let mut flags = f.ray_flags | rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
                    if f.first_hit {
                        flags |= rayquery::ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
                    }
                    flags
                }
                (None, Some(d)) => {
                    // Allocate only the bits shared across every row of the dynamic table.
                    d.table
                        .iter()
                        .copied()
                        .fold(u32::MAX, |a, b| a & b)
                        | rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES
                }
                (None, None) => rayquery::DEFAULT_RAY_FLAGS,
            };
            allocated &= ray_flags;
            self.hw_rt_site_flags.insert(site, sf);
            if let Some(d) = dyn_f {
                self.hw_rt_site_dynamic.insert(site, d);
            }
        }
        if allocated == u32::MAX {
            allocated = rayquery::DEFAULT_RAY_FLAGS;
        }
        // AllocateRayQuery needs every site's bits; keep SKIP_PROCEDURAL at least.
        self.hw_rt_allocated_flags = allocated | rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES;

        let classified = raw_c5.map(|set| {
            let rank_buf;
            let rank: &[usize] = if self.rpo.first().copied() != Some(usize::MAX) {
                &self.rpo
            } else {
                let order = crate::ir::reverse_postorder(&self.x.p.blocks);
                let mut r = vec![usize::MAX; self.x.p.blocks.len()];
                for (n, &b) in order.iter().enumerate() {
                    r[b] = n;
                }
                rank_buf = r;
                &rank_buf
            };
            let loops = super::wide_loops::natural_loops(self.x.p, rank);
            let mut bvh_loop_blocks: HashSet<usize> = HashSet::new();
            let mut all_sites_in_loops = !self.hw_rt_sites.is_empty();
            for &(sb, _) in &self.hw_rt_sites {
                let innermost = loops
                    .iter()
                    .filter(|(_, body)| body.contains(&sb))
                    .min_by_key(|(hdr, body)| (body.len(), std::cmp::Reverse(rank[**hdr])));
                if let Some((_, body)) = innermost {
                    bvh_loop_blocks.extend(body.iter().copied());
                } else {
                    all_sites_in_loops = false;
                }
            }

            let all_force_opaque = !self.hw_rt_sites.is_empty()
                && (self.hw_rt_allocated_flags & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0
                && self.hw_rt_sites.iter().all(|site| {
                    !self.hw_rt_site_dynamic.contains_key(site)
                        && self
                            .hw_rt_site_flags
                            .get(site)
                            .copied()
                            .flatten()
                            .is_some_and(|f| {
                                f.opaque_path
                                    && f.mask_value.is_none()
                                    && (f.ray_flags & rayquery::ray_flag::FORCE_OPAQUE) != 0
                                    && (f.ray_flags & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0
                            })
                });
            let no_early_first_hit = !self.hw_rt_sites.is_empty()
                && self.hw_rt_sites.iter().all(|site| {
                    if let Some(sf) = self.hw_rt_site_flags.get(site).copied().flatten() {
                        !sf.first_hit
                            && (sf.ray_flags & rayquery::ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH)
                                == 0
                    } else if let Some(df) = self.hw_rt_site_dynamic.get(site) {
                        !df.first_hit
                    } else {
                        false
                    }
                });
            let post_loop_always_committed =
                all_force_opaque || (all_sites_in_loops && no_early_first_hit);

            #[derive(Clone, Copy)]
            enum IrDef {
                Inst(usize, usize),
                Phi(usize, usize),
            }
            let has_in_loop_c5 = set.iter().any(|&(cb, _)| bvh_loop_blocks.contains(&cb));
            let def_map: HashMap<Value, IrDef> = if has_in_loop_c5 {
                let mut m = HashMap::new();
                for (bb, block) in self.x.p.blocks.iter().enumerate() {
                    for (pi, phi) in block.phis.iter().enumerate() {
                        m.insert(phi.value, IrDef::Phi(bb, pi));
                    }
                    for (ii, inst) in block.insts.iter().enumerate() {
                        for &(_, v) in &inst.writes {
                            m.insert(v, IrDef::Inst(bb, ii));
                        }
                    }
                }
                m
            } else {
                HashMap::new()
            };

            let mut map = HashMap::with_capacity(set.len());
            for (cb, ci) in set {
                let kind = if !bvh_loop_blocks.contains(&cb) {
                    if post_loop_always_committed {
                        C5SiteKind::PostLoop
                    } else {
                        C5SiteKind::Both
                    }
                } else {
                    let mut header_phis: HashSet<Value> = HashSet::new();
                    for (&hdr, body) in &loops {
                        if body.contains(&cb)
                            && self
                                .hw_rt_sites
                                .iter()
                                .any(|&(sb, _)| body.contains(&sb) && rank[hdr] <= rank[sb])
                        {
                            for phi in &self.x.p.blocks[hdr].phis {
                                header_phis.insert(phi.value);
                            }
                        }
                    }
                    let inst = &self.x.p.blocks[cb].insts[ci];
                    let reads_header_phi = match &inst.fields {
                        Fields::Flat { addr, saddr, .. } => {
                            let mut work: Vec<Value> = Vec::new();
                            if let Some(Operand::Vector { reg, dwords }) = *addr {
                                for k in 0..dwords {
                                    if let Some(v) = inst.read(Reg::V(reg + k)) {
                                        work.push(v);
                                    }
                                }
                            }
                            if let Some(Operand::Scalar { code, dwords }) = *saddr
                                && code != NULL
                            {
                                for k in 0..dwords {
                                    if let Some(v) = inst.read(Reg::S(code + k)) {
                                        work.push(v);
                                    }
                                }
                            }
                            let mut seen: HashSet<Value> = HashSet::new();
                            let mut found = false;
                            while let Some(v) = work.pop() {
                                if !seen.insert(v) {
                                    continue;
                                }
                                if header_phis.contains(&v) {
                                    found = true;
                                    break;
                                }
                                let Some(&def) = def_map.get(&v) else {
                                    continue;
                                };
                                match def {
                                    IrDef::Phi(pb, pi) => {
                                        if !bvh_loop_blocks.contains(&pb) {
                                            continue;
                                        }
                                        work.extend(
                                            self.x.p.blocks[pb].phis[pi].args.iter().copied(),
                                        );
                                    }
                                    IrDef::Inst(db, di) => {
                                        if !bvh_loop_blocks.contains(&db)
                                            || self.hw_rt_sites.contains(&(db, di))
                                        {
                                            continue;
                                        }
                                        let dinst = &self.x.p.blocks[db].insts[di];
                                        let dname = dinst.name();
                                        if dname.contains("_load") || dname.starts_with("ds_read") {
                                            found = true;
                                            break;
                                        }
                                        for &(reg, rv) in &dinst.reads {
                                            if !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                            {
                                                work.push(rv);
                                            }
                                        }
                                    }
                                }
                            }
                            found
                        }
                        _ => true,
                    };
                    if reads_header_phi {
                        C5SiteKind::Both
                    } else {
                        C5SiteKind::InLoop
                    }
                };
                map.insert((cb, ci), kind);
            }
            map
        });
        #[cfg(test)]
        LAST_C5_KINDS.with(|c| {
            let mut v: Vec<_> = classified
                .as_ref()
                .map(|m| m.iter().map(|(&s, &k)| (s, k)).collect())
                .unwrap_or_default();
            v.sort_unstable_by_key(|&(s, _)| s);
            *c.borrow_mut() = v;
        });
        self.hw_rt_c5 = Some(classified);
    }

    /// Classification of a global load at `site` for C5 interception, or `None` if untainted.
    pub(super) fn vrt1_c5(&mut self, site: (usize, usize)) -> Option<C5SiteKind> {
        if !self.uses_hw_rt && self.hw_rt_vrt1.is_none() {
            return None;
        }
        self.ensure_vrt1_analyses();
        match self.hw_rt_c5.as_ref() {
            None | Some(None) => Some(C5SiteKind::Both),
            Some(Some(map)) => map.get(&site).copied(),
        }
    }

    /// Emit `(trace_flags, mask, permits)` for `TraceRayInline` at `site`, handling
    /// static `SiteFlags` (with optional runtime `mask_value`) and `DynamicFlags`.
    fn vrt1_emit_trace_args(&mut self, bb: usize, site: (usize, usize)) -> (V, V, V) {
        self.ensure_vrt1_analyses();
        let allocated = self.hw_rt_allocated_flags;
        let sf = self.hw_rt_site_flags.get(&site).copied().flatten();
        let dyn_f = self.hw_rt_site_dynamic.get(&site).copied();
        let zero = self.s.m.i32(0);
        if let Some(f) = sf {
            let mask_reg = f.mask_value.map(|v| self.i32_of(v).ok());
            // If `mask_value` register is unavailable, fall back cleanly to M1 query.
            if matches!(mask_reg, Some(None)) {
                let traced = self.s.m.i32(rayquery::DEFAULT_RAY_FLAGS & !allocated);
                let mask = self.s.m.i32(0xff);
                return (traced, mask, zero);
            }
            let mut flags = f.ray_flags | rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
            if f.first_hit {
                flags |= rayquery::ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            }
            let traced = self.s.m.i32(flags & !allocated);
            let mask = match mask_reg.flatten() {
                Some(r) => {
                    let byte = self.s.m.i32(0xff);
                    self.s.m.bin(bb, Bin::And, r, byte)
                }
                None => self.s.m.i32(u32::from(f.mask)),
            };
            let permits = self.s.m.i32(u32::from(
                ((allocated | flags) & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0,
            ));
            return (traced, mask, permits);
        }
        if let Some(d) = dyn_f {
            let mask_reg = d.mask_value.map(|v| self.i32_of(v).ok());
            if let Ok(ray_reg) = self.i32_of(d.ray)
                && !matches!(mask_reg, Some(None))
            {
                let mut packed = 0u64;
                for (i, &row) in d.table.iter().enumerate() {
                    let nib = (row & 3) | ((row >> 2) & 12);
                    packed |= u64::from(nib) << (4 * i);
                }
                let fixed = rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES & !allocated;
                let traced = rayquery::dynamic_trace_flags(
                    &mut self.s.m,
                    bb,
                    ray_reg,
                    packed,
                    d.first_hit,
                    fixed,
                );
                let mask = match mask_reg.flatten() {
                    Some(r) => {
                        let byte = self.s.m.i32(0xff);
                        self.s.m.bin(bb, Bin::And, r, byte)
                    }
                    None => self.s.m.i32(u32::from(d.mask)),
                };
                let permits = if (allocated & rayquery::ray_flag::FORCE_NON_OPAQUE) == 0 {
                    let non_op = self.s.m.i32(rayquery::ray_flag::FORCE_NON_OPAQUE);
                    let bits = self.s.m.bin(bb, Bin::And, traced, non_op);
                    let ok = self.s.m.cmp(bb, pred::EQ, bits, zero);
                    self.s.m.cast(bb, Cast::ZExt, ok, self.s.t.i32)
                } else {
                    zero
                };
                return (traced, mask, permits);
            }
        }
        let traced = self.s.m.i32(rayquery::DEFAULT_RAY_FLAGS & !allocated);
        let mask = self.s.m.i32(0xff);
        (traced, mask, zero)
    }

    /// C5: intercept loads that overlap the triangle node named by VRT1 state.
    pub(super) fn vrt1_triangle_loads(
        &mut self,
        lo: V,
        hi: V,
        words: Vec<V>,
        guard: Option<V>,
        kind: C5SiteKind,
    ) -> Vec<V> {
        let Some(vrt1) = self.hw_rt_vrt1 else {
            return words;
        };
        let (i32t, head) = (self.s.t.i32, self.cur);

        // Single-accessor committed diamond (`ours ? comm_bb : join`) shared by `PostLoop`
        // and force-opaque `InLoop` (no `cand_bb`, no `use_committed`, no `meta_join` phis).
        let emit_committed_diamond = |l: &mut Self, ours: V, start: V, words: Vec<V>| -> Vec<V> {
            let (comm_bb, join) = (l.s.m.new_block(), l.s.m.new_block());
            l.s.m.terminate(head, Term::CondBr(ours, comm_bb, join));
            l.cur = comm_bb;
            let (geom_idx, prim) = {
                let mut rq = RayQueryEmit::new(&mut l.s);
                (
                    rq.committed_geometry_index(comm_bb, vrt1.query),
                    rq.committed_primitive_index(comm_bb, vrt1.query),
                )
            };
            let opaque = l.s.m.i32(1);
            let geom = rayquery::geometry_dword(&mut l.s.m, comm_bb, geom_idx, opaque);
            let [_, _, pair, selector] = abi::triangle_dwords(0, 0, false).map(|w| l.s.m.i32(w));
            let metadata = [geom, prim, pair, selector];
            let replaced: Vec<V> = words
                .iter()
                .enumerate()
                .map(|(n, &loaded)| {
                    rayquery::triangle_node_dword(
                        &mut l.s.m,
                        comm_bb,
                        start,
                        n as u32,
                        loaded,
                        metadata,
                    )
                })
                .collect();
            l.s.m.terminate(comm_bb, Term::Br(join));
            l.cur = join;
            words
                .iter()
                .zip(replaced)
                .map(|(&loaded, given)| {
                    let phi = l.s.m.phi(join, i32t);
                    l.s.m.set_phi(phi, vec![(given, comm_bb), (loaded, head)]);
                    phi
                })
                .collect()
        };

        if kind == C5SiteKind::PostLoop {
            let (Some(clo), Some(chi)) = (vrt1.committed_lo, vrt1.committed_hi) else {
                return words;
            };
            let committed_state = [self.s.m.load(head, clo), self.s.m.load(head, chi)];
            let (mut ours, start) = rayquery::reads_triangle_node(
                &mut self.s.m,
                head,
                [lo, hi],
                words.len() as u32,
                committed_state,
            );
            if let Some(g) = guard {
                ours = self.s.m.bin(head, Bin::And, ours, g);
            }
            return emit_committed_diamond(self, ours, start, words);
        }

        let state = [
            self.s.m.load(head, vrt1.state),
            self.s.m.load(head, vrt1.state_high),
        ];
        #[cfg(test)]
        LAST_C5_STATE_SHOWN_LOADS.set(LAST_C5_STATE_SHOWN_LOADS.get() + 2);
        let (in_loop, start_in_loop) = rayquery::reads_triangle_node(
            &mut self.s.m,
            head,
            [lo, hi],
            words.len() as u32,
            state,
        );

        if kind == C5SiteKind::InLoop {
            let mut ours = in_loop;
            if let Some(g) = guard {
                ours = self.s.m.bin(head, Bin::And, ours, g);
            }
            let Some(shown_cell) = vrt1.shown else {
                return emit_committed_diamond(self, ours, start_in_loop, words);
            };
            let (cand, join) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(head, Term::CondBr(ours, cand, join));
            self.cur = cand;
            let shown_flag = self.s.m.load(cand, shown_cell);
            #[cfg(test)]
            LAST_C5_STATE_SHOWN_LOADS.set(LAST_C5_STATE_SHOWN_LOADS.get() + 1);
            let zero_i = self.s.m.i32(0);
            let is_shown = self.s.m.cmp(cand, pred::NE, shown_flag, zero_i);
            let (comm_bb, cand_bb, meta_join) = (
                self.s.m.new_block(),
                self.s.m.new_block(),
                self.s.m.new_block(),
            );
            self.s
                .m
                .terminate(cand, Term::CondBr(is_shown, comm_bb, cand_bb));
            let meta_from = |l: &mut Self, bb: usize, committed: bool| -> (V, V, V, usize) {
                let (geom, prim) = {
                    let mut rq = RayQueryEmit::new(&mut l.s);
                    if committed {
                        (
                            rq.committed_geometry_index(bb, vrt1.query),
                            rq.committed_primitive_index(bb, vrt1.query),
                        )
                    } else {
                        (
                            rq.candidate_geometry_index(bb, vrt1.query),
                            rq.candidate_primitive_index(bb, vrt1.query),
                        )
                    }
                };
                let opaque = l.s.m.i32(u32::from(committed));
                let geometry = rayquery::geometry_dword(&mut l.s.m, bb, geom, opaque);
                l.s.m.terminate(bb, Term::Br(meta_join));
                (geometry, prim, opaque, bb)
            };
            let (g0, p0, _, e0) = meta_from(self, comm_bb, true);
            let (g1, p1, _, e1) = meta_from(self, cand_bb, false);
            self.cur = meta_join;
            let geom = {
                let phi = self.s.m.phi(meta_join, i32t);
                self.s.m.set_phi(phi, vec![(g0, e0), (g1, e1)]);
                phi
            };
            let prim = {
                let phi = self.s.m.phi(meta_join, i32t);
                self.s.m.set_phi(phi, vec![(p0, e0), (p1, e1)]);
                phi
            };
            let [_, _, pair, selector] = abi::triangle_dwords(0, 0, false).map(|w| self.s.m.i32(w));
            let metadata = [geom, prim, pair, selector];
            let replaced: Vec<V> = words
                .iter()
                .enumerate()
                .map(|(n, &loaded)| {
                    rayquery::triangle_node_dword(
                        &mut self.s.m,
                        meta_join,
                        start_in_loop,
                        n as u32,
                        loaded,
                        metadata,
                    )
                })
                .collect();
            self.s.m.terminate(meta_join, Term::Br(join));
            self.cur = join;
            return words
                .iter()
                .zip(replaced)
                .map(|(&loaded, given)| {
                    let phi = self.s.m.phi(join, i32t);
                    self.s
                        .m
                        .set_phi(phi, vec![(given, meta_join), (loaded, head)]);
                    phi
                })
                .collect();
        }

        // `C5SiteKind::Both`: check both in-loop `state` and post-loop `committed_lo/hi`.
        let (mut ours, start) =
            if let (Some(clo), Some(chi)) = (vrt1.committed_lo, vrt1.committed_hi) {
                let committed_state = [self.s.m.load(head, clo), self.s.m.load(head, chi)];
                let (post_loop, start_post_loop) = rayquery::reads_triangle_node(
                    &mut self.s.m,
                    head,
                    [lo, hi],
                    words.len() as u32,
                    committed_state,
                );
                let combined = self.s.m.bin(head, Bin::Or, in_loop, post_loop);
                let start = self
                    .s
                    .m
                    .select(head, in_loop, start_in_loop, start_post_loop);
                (combined, start)
            } else {
                (in_loop, start_in_loop)
            };
        if let Some(g) = guard {
            ours = self.s.m.bin(head, Bin::And, ours, g);
        }
        let (cand, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(ours, cand, join));
        self.cur = cand;
        let use_committed = match vrt1.shown {
            Some(shown_cell) => {
                let shown_flag = self.s.m.load(cand, shown_cell);
                #[cfg(test)]
                LAST_C5_STATE_SHOWN_LOADS.set(LAST_C5_STATE_SHOWN_LOADS.get() + 1);
                let zero_i = self.s.m.i32(0);
                let is_shown = self.s.m.cmp(cand, pred::NE, shown_flag, zero_i);
                // Use CommittedGeometryIndex/CommittedPrimitiveIndex when either hardware-committed
                // (`shown != 0`) OR post-loop (`!in_loop`, matched via `committed_lo/hi` after DONE).
                let t_bool = self.s.m.bool(true);
                let not_in_loop = self.s.m.bin(cand, Bin::Xor, in_loop, t_bool);
                self.s.m.bin(cand, Bin::Or, is_shown, not_in_loop)
            }
            None => self.s.m.bool(true),
        };
        let (comm_bb, cand_bb, meta_join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s
            .m
            .terminate(cand, Term::CondBr(use_committed, comm_bb, cand_bb));
        let meta_from = |l: &mut Self, bb: usize, committed: bool| -> (V, V, V, usize) {
            let (geom, prim) = {
                let mut rq = RayQueryEmit::new(&mut l.s);
                if committed {
                    (
                        rq.committed_geometry_index(bb, vrt1.query),
                        rq.committed_primitive_index(bb, vrt1.query),
                    )
                } else {
                    (
                        rq.candidate_geometry_index(bb, vrt1.query),
                        rq.candidate_primitive_index(bb, vrt1.query),
                    )
                }
            };
            // Opaque in C5 only when hardware committed (shown); FORCE_NON_OPAQUE candidates stay 0.
            let opaque = l.s.m.i32(u32::from(committed));
            let geometry = rayquery::geometry_dword(&mut l.s.m, bb, geom, opaque);
            l.s.m.terminate(bb, Term::Br(meta_join));
            (geometry, prim, opaque, bb)
        };
        let (g0, p0, _, e0) = meta_from(self, comm_bb, true);
        let (g1, p1, _, e1) = meta_from(self, cand_bb, false);
        self.cur = meta_join;
        let geom = {
            let phi = self.s.m.phi(meta_join, i32t);
            self.s.m.set_phi(phi, vec![(g0, e0), (g1, e1)]);
            phi
        };
        let prim = {
            let phi = self.s.m.phi(meta_join, i32t);
            self.s.m.set_phi(phi, vec![(p0, e0), (p1, e1)]);
            phi
        };
        let [_, _, pair, selector] = abi::triangle_dwords(0, 0, false).map(|w| self.s.m.i32(w));
        let metadata = [geom, prim, pair, selector];
        let replaced: Vec<V> = words
            .iter()
            .enumerate()
            .map(|(n, &loaded)| {
                rayquery::triangle_node_dword(
                    &mut self.s.m,
                    meta_join,
                    start,
                    n as u32,
                    loaded,
                    metadata,
                )
            })
            .collect();
        self.s.m.terminate(meta_join, Term::Br(join));
        self.cur = join;
        words
            .iter()
            .zip(replaced)
            .map(|(&loaded, given)| {
                let phi = self.s.m.phi(join, i32t);
                self.s
                    .m
                    .set_phi(phi, vec![(given, meta_join), (loaded, head)]);
                phi
            })
            .collect()
    }

    /// Wave-coherent election after a Shared (`image_bvh_intersect_ray`) node test.
    fn vrt1_elect(&mut self, results: &mut [V], node: (V, V)) {
        let Some(vrt1) = self.hw_rt_vrt1 else {
            return;
        };
        let (Some(vote_cell), Some(elected_cell), Some(root_cells)) =
            (vrt1.vote, vrt1.elected, vrt1.elect_root)
        else {
            return;
        };
        let c = self.cur;
        let (none, zero, elected_k) = (
            self.s.m.i32(rayquery::NO_VOTE),
            self.s.m.i32(0),
            self.s.m.i32(abi::ELECTED),
        );
        let vote = self.s.m.load(c, vote_cell);
        let e = rayquery::wave_active_min(&mut self.s, c, vote);
        let voted = self.s.m.cmp(c, pred::NE, vote, none);
        let won = self.s.m.cmp(c, pred::EQ, vote, e);
        let won = self.s.m.bin(c, Bin::And, voted, won);
        let node_e = rayquery::instance_node(&mut self.s.m, c, e);
        if let Some(r0) = results.get_mut(0) {
            *r0 = self.s.m.select(c, won, node_e, *r0);
        }
        let state = self.s.m.load(c, vrt1.state);
        let state = self.s.m.select(c, won, elected_k, state);
        self.s.m.store(c, vrt1.state, state);
        let some = self.s.m.cmp(c, pred::NE, e, none);
        let low = self.s.m.select(c, voted, node.0, zero);
        let high = self.s.m.select(c, voted, node.1, zero);
        let (low, high) = (
            rayquery::wave_active_max(&mut self.s, c, low),
            rayquery::wave_active_max(&mut self.s, c, high),
        );
        for (cell, new) in [
            (elected_cell, e),
            (root_cells.0, low),
            (root_cells.1, high),
        ] {
            let old = self.s.m.load(c, cell);
            let v = self.s.m.select(c, some, new, old);
            self.s.m.store(c, cell, v);
        }
    }

    /// Wave-coherent (`Shared`) scalar load of the elected image root's children:
    /// returns `[instance_node(e), MARK_POINTER, INVALID, INVALID]` when `(lo, hi)`
    /// matches `elect_root` and some lane voted (MetalX M2 `rt_children`).
    pub(super) fn vrt1_root_children(&mut self, lo: V, hi: V, mut words: Vec<V>) -> Vec<V> {
        let Some(vrt1) = self.hw_rt_vrt1 else {
            return words;
        };
        let (Some(elected_cell), Some(root_cells)) = (vrt1.elected, vrt1.elect_root) else {
            return words;
        };
        let c = self.cur;
        let e = self.s.m.load(c, elected_cell);
        let root_lo = self.s.m.load(c, root_cells.0);
        let root_hi = self.s.m.load(c, root_cells.1);
        let ours =
            rayquery::children_of_election(&mut self.s.m, c, [lo, hi], [root_lo, root_hi], e);
        let node_e = rayquery::instance_node(&mut self.s.m, c, e);
        let mark = self.s.m.i32(abi::MARK_POINTER);
        let none = self.s.m.i32(INVALID);
        for (w, given) in words.iter_mut().zip([node_e, mark, none, none]) {
            *w = self.s.m.select(c, ours, given, *w);
        }
        words
    }

    /// `USER_HW_RT_TLAS` is the resource-heap slot index of an IR AS header entry (not a raw id).
    fn hw_rt_accel(&mut self) -> Result<V, Why> {
        if let Some(h) = self.hw_rt_accel {
            return Ok(h);
        }
        let index = self.user_at(UserData {
            index: USER_HW_RT_TLAS,
            slot: HW_RT_TLAS,
            root: RootType::Constants,
            dword: 0,
        });
        let entry = self.s.entry;
        let h = self.s.heap_handle(entry, index, false, false, STRUCTURE);
        self.heap[0] = true;
        self.hw_rt_accel = Some(h);
        Ok(h)
    }

    /// Empty scene fallback for shadow rays (#54). A box enters a triangle one node
    /// after the root. The hit is near the end of the ray, inside a positive extent.
    /// The shader's traversal still decides how to store the occlusion result.
    fn shadow_occluder(&mut self, kind: V, is_tri: V, extent: V) -> [V; 4] {
        let c = self.cur;
        let extent = self.as_float(extent);
        let scale = self.s.m.f32(0.996_f32.to_bits());
        let far = self.s.m.f32(1e38_f32.to_bits());
        let t = self.s.m.bin(c, Bin::Mul, extent, scale);
        let near = self.s.m.cmp(c, pred::OLT, t, far);
        let t = self.s.m.select(c, near, t, far);
        let zero = self.s.m.f32(0);
        let positive = self.s.m.cmp(c, pred::OGT, t, zero);
        let inside = self.s.m.cmp(c, pred::OLT, t, extent);
        let hit = self.s.m.bin(c, Bin::And, positive, inside);
        let t = self.as_int(t);
        let six = self.s.m.i32(6);
        let four = self.s.m.i32(4);
        let kind = self.s.m.bin(c, Bin::And, kind, six);
        let is_box = self.s.m.cmp(c, pred::EQ, kind, four);
        let valid_box = self.s.m.bin(c, Bin::And, hit, is_box);
        let invalid = self.s.m.i32(INVALID);
        let child = self.s.m.i32(8); // byte offset 64, triangle type 0
        let first = self.s.m.select(c, valid_box, child, invalid);
        let boxes = [first, invalid, invalid, invalid];
        let [one, quarter, inf, zero] = [1.0_f32, 0.25, f32::INFINITY, 0.0]
            .map(|value| self.s.m.i32(value.to_bits()));
        let triangle = [t, one, quarter, quarter];
        let miss = [inf, one, zero, zero];
        std::array::from_fn(|k| {
            let triangle = self.s.m.select(c, hit, triangle[k], miss[k]);
            self.s.m.select(c, is_tri, triangle, boxes[k])
        })
    }

    /// The four result dwords of `ray` against the node `node` points to.
    fn bvh_lanes(&mut self, nodes: &Nodes, node: V, ray: &Ray) -> Result<[V; 4], Why> {
        let c = self.cur;
        let seven = self.s.m.i32(7);
        let six = self.s.m.i32(6);
        let none = self.s.m.i32(INVALID);
        let ty = self.s.m.bin(c, Bin::And, node, seven);
        // Only types 0..=3 (triangle) and 4..=5 (box16/box32) touch node memory;
        // instance (6) and invalid (7) skip the 64-byte header load entirely.
        let valid = self.s.m.cmp(c, pred::IULT, ty, six);
        let at_valid = self.begin_guarded(Some(valid));
        let w0 = match self.node_dwords(nodes, 0, 16) {
            Ok(v) => v,
            Err(why) => {
                self.end_guarded(at_valid, &[]);
                return Err(why);
            }
        };
        // Hoist type tests so only one of box / triangle runs.
        let c = self.cur;
        let four = self.s.m.i32(4);
        // Inside `ty < 6`, `ty >= 4` cleanly partitions box (4, 5) vs triangle (0..=3).
        let is_box = self.s.m.cmp(c, pred::IUGE, ty, four);
        let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);

        // Box path (is32 ⊂ is_box): optional box32 tail + slab test.
        let at_box = self.begin_guarded(Some(is_box));
        let c = self.cur;
        let five = self.s.m.i32(5);
        let is32 = self.s.m.cmp(c, pred::EQ, ty, five);
        let at32 = self.begin_guarded(Some(is32));
        let tail = match self.node_dwords(nodes, 16, 12) {
            Ok(t) => t,
            Err(why) => {
                self.end_guarded(at32, &[]);
                self.end_guarded(at_box, &[]);
                self.end_guarded(at_valid, &[]);
                return Err(why);
            }
        };
        let zero = self.s.m.i32(0);
        let pairs: Vec<(V, V)> = tail.iter().map(|&t| (t, zero)).collect();
        let tail = self.end_guarded(at32, &pairs);
        let w: Vec<V> = w0.iter().copied().chain(tail).collect();
        let boxes = self.bvh_box(&w, ty, ray);
        let boxes = self.end_guarded(at_box, &boxes.map(|x| (x, none)));
        let boxes: [V; 4] = std::array::from_fn(|k| boxes[k]);

        // Triangle path; skip edge keeps the box/none phi.
        let at_tri = self.begin_guarded(Some(is_tri));
        let tri = self.bvh_triangle(&w0, ty, ray);
        let pairs = [
            (tri[0], boxes[0]),
            (tri[1], boxes[1]),
            (tri[2], boxes[2]),
            (tri[3], boxes[3]),
        ];
        let out = self.end_guarded(at_tri, &pairs);
        let pairs = [(out[0], none), (out[1], none), (out[2], none), (out[3], none)];
        let out = self.end_guarded(at_valid, &pairs);
        Ok([out[0], out[1], out[2], out[3]])
    }

    /// `n` dwords of the node from dword `from`.
    fn node_dwords(&mut self, nodes: &Nodes, from: u32, n: u32) -> Result<Vec<V>, Why> {
        let (h, at) = match *nodes {
            Nodes::Buffer(h, at) => (h, at),
            Nodes::Raw(address) => return self.raw_load(address, 4 * from, n),
        };
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..n).step_by(4) {
            let m = (n - k).min(4);
            let off = self.s.m.i32(4 * (from + k));
            let off = self.s.m.bin(c, Bin::Add, at, off);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, off, u, mask, align],
            );
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        Ok(out)
    }

    /// `dwords` dwords at byte `offset` past `address`, a 64-bit GPU address
    /// (`i64`), from title memory ([`Lower::memory`]).
    fn raw_load(&mut self, address: V, offset: u32, dwords: u32) -> Result<Vec<V>, Why> {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let off = self.s.m.int_const(i64t, i64::from(offset));
        let a = self.s.m.bin(c, Bin::Add, address, off);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, a, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, a, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        // Address bits 32-47, as the hardware takes them.
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(c, Bin::And, hi, mask);
        // A node (64 bytes, 64-byte aligned) lies in one 64 KiB page.
        let (h, at) = self.memory(lo, hi, 4 * dwords, false, None);
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..dwords).step_by(4) {
            let m = (dwords - k).min(4);
            let o = self.s.m.i32(4 * k);
            let o = self.s.m.bin(c, Bin::Add, at, o);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, o, u, mask, align],
            );
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        Ok(out)
    }

    /// The child pointers of a box node (`w`: its 28 dwords, past 16 zero
    /// unless box32), sorted by distance.
    fn bvh_box(&mut self, w: &[V], ty: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let is16 = self.s.m.cmp(c, pred::EQ, ty, four);
        let f32t = self.s.t.f32;
        let zero = self.s.m.f32(0);
        let (inf, ninf) = (
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(f32::NEG_INFINITY.to_bits()),
        );
        let none = self.s.m.i32(INVALID);
        // Inv-sign compares are identical for all four children.
        let pos = [
            self.s.m.cmp(c, pred::OGE, ray.inv[0], zero),
            self.s.m.cmp(c, pred::OGE, ray.inv[1], zero),
            self.s.m.cmp(c, pred::OGE, ray.inv[2], zero),
        ];

        // Only unpack the encoding that matches `ty`.
        let t = self.s.m.bool(true);
        let is32 = self.s.m.bin(c, Bin::Xor, is16, t);
        let at16 = self.begin_guarded(Some(is16));
        let c = self.cur;
        let mut half = [[zero; 6]; 4];
        for (i, box_h) in half.iter_mut().enumerate() {
            for (j, x) in box_h.iter_mut().enumerate() {
                let h = w[4 + 3 * i + j / 2];
                let h = if j % 2 == 1 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, h, k16)
                } else {
                    h
                };
                *x = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
            }
        }
        let half_pairs: Vec<(V, V)> = half.iter().flatten().map(|&h| (h, zero)).collect();
        let half = self.end_guarded(at16, &half_pairs);

        let at32 = self.begin_guarded(Some(is32));
        let mut wide = [[zero; 6]; 4];
        for (i, box_w) in wide.iter_mut().enumerate() {
            for (j, x) in box_w.iter_mut().enumerate() {
                *x = self.as_float(w[4 + 6 * i + j]);
            }
        }
        let wide_pairs: Vec<(V, V)> = wide.iter().flatten().map(|&x| (x, zero)).collect();
        let wide = self.end_guarded(at32, &wide_pairs);

        let c = self.cur;
        let mut child = [none; 4];
        let mut key = [zero; 4];
        for i in 0..4 {
            let b: [V; 6] = std::array::from_fn(|j| {
                self.s
                    .m
                    .select(c, is16, half[6 * i + j], wide[6 * i + j])
            });
            let mut nan = self.s.m.bool(false);
            let (mut near, mut far) = (zero, inf);
            for a in 0..3 {
                // `(plane - origin) * inv` keeps exact `0 * inf` plane detection.
                let dlo = self.s.m.bin(c, Bin::Sub, b[a], ray.origin[a]);
                let dhi = self.s.m.bin(c, Bin::Sub, b[3 + a], ray.origin[a]);
                let tlo = self.s.m.bin(c, Bin::Mul, dlo, ray.inv[a]);
                let thi = self.s.m.bin(c, Bin::Mul, dhi, ray.inv[a]);
                let mut n = self.s.m.select(c, pos[a], tlo, thi);
                let mut x = self.s.m.select(c, pos[a], thi, tlo);
                // A ray in the plane (0 * inf) is not bounded by it.
                for (t, d, open) in [(&mut n, [dlo, dhi], ninf), (&mut x, [dhi, dlo], inf)] {
                    let d = self.s.m.select(c, pos[a], d[0], d[1]);
                    let on = self.s.m.cmp(c, pred::OEQ, d, zero);
                    let undefined = self.s.m.cmp(c, pred::UNO, *t, *t);
                    let both = self.s.m.bin(c, Bin::And, on, undefined);
                    *t = self.s.m.select(c, both, open, *t);
                }
                for t in [n, x] {
                    let undefined = self.s.m.cmp(c, pred::UNO, t, t);
                    nan = self.s.m.bin(c, Bin::Or, nan, undefined);
                }
                // FMax/FMin; NaN extents are tracked in `nan` and force a miss.
                near = self.binary(35, n, near);
                far = self.binary(36, x, far);
            }
            far = self.binary(36, ray.extent, far);
            let within = self.s.m.cmp(c, pred::OLE, near, far);
            let t = self.s.m.bool(true);
            let not_nan = self.s.m.bin(c, Bin::Xor, nan, t);
            let hit = self.s.m.bin(c, Bin::And, within, not_nan);
            child[i] = self.s.m.select(c, hit, w[i], none);
            key[i] = near;
        }
        // GPURT's network: a valid child moves before a farther or invalid one.
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let valid_b = self.s.m.cmp(c, pred::NE, child[b], none);
            let closer = self.s.m.cmp(c, pred::OLT, key[b], key[a]);
            let move_b = self.s.m.bin(c, Bin::And, valid_b, closer);
            let invalid_a = self.s.m.cmp(c, pred::EQ, child[a], none);
            let swap = self.s.m.bin(c, Bin::Or, move_b, invalid_a);
            let (ca, cb) = (child[a], child[b]);
            child[a] = self.s.m.select(c, swap, cb, ca);
            child[b] = self.s.m.select(c, swap, ca, cb);
            let (ka, kb) = (key[a], key[b]);
            key[a] = self.s.m.select(c, swap, kb, ka);
            key[b] = self.s.m.select(c, swap, ka, kb);
        }
        child
    }

    /// The triangle result of a triangle node (`w`: its 16 dwords).
    fn bvh_triangle(&mut self, w: &[V], ty: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        // The vertices type 0, 1, 2 or 3 tests.
        let is = |l: &mut Self, t: u32| {
            let k = l.s.m.i32(t);
            l.s.m.cmp(c, pred::EQ, ty, k)
        };
        let (t1, t2, t3) = (is(self, 1), is(self, 2), is(self, 3));
        let vertex = |l: &mut Self, v: usize| -> [V; 3] {
            std::array::from_fn(|k| l.as_float(w[3 * v + k]))
        };
        let pick = |l: &mut Self, of: [usize; 4]| -> [V; 3] {
            let vs = of.map(|v| vertex(l, v));
            std::array::from_fn(|k| {
                let x = l.s.m.select(c, t1, vs[1][k], vs[0][k]);
                let x = l.s.m.select(c, t2, vs[2][k], x);
                l.s.m.select(c, t3, vs[3][k], x)
            })
        };
        let p = [
            pick(self, [0, 1, 2, 2]),
            pick(self, [1, 3, 3, 4]),
            pick(self, [2, 2, 4, 0]),
        ];
        // kz: the axis of the largest |direction| (ties to the lower axis),
        // kx and ky the next ones, swapped where the direction along kz is
        // negative (which keeps the winding).
        let abs = |l: &mut Self, x: V| {
            let i = l.as_int(x);
            let m = l.s.m.i32(0x7FFF_FFFF);
            let i = l.s.m.bin(c, Bin::And, i, m);
            l.as_float(i)
        };
        let ad = ray.dir.map(|d| abs(self, d));
        let x_ge_y = self.s.m.cmp(c, pred::OGE, ad[0], ad[1]);
        let x_ge_z = self.s.m.cmp(c, pred::OGE, ad[0], ad[2]);
        let y_ge_z = self.s.m.cmp(c, pred::OGE, ad[1], ad[2]);
        let z0 = self.s.m.bin(c, Bin::And, x_ge_y, x_ge_z);
        let t = self.s.m.bool(true);
        let y_gt_x = self.s.m.bin(c, Bin::Xor, x_ge_y, t);
        let z1 = self.s.m.bin(c, Bin::And, y_gt_x, y_ge_z);
        let by = |l: &mut Self, v: [V; 3], k: [usize; 3]| {
            let x = l.s.m.select(c, z1, v[k[1]], v[k[2]]);
            l.s.m.select(c, z0, v[k[0]], x)
        };
        let dz = by(self, ray.dir, [0, 1, 2]);
        let neg = self.s.m.cmp(c, pred::OLT, dz, zero);
        // (x, y, z) components in the sheared frame's axis order.
        let perm = |l: &mut Self, v: [V; 3]| -> [V; 3] {
            let x = by(l, v, [1, 2, 0]);
            let y = by(l, v, [2, 0, 1]);
            let z = by(l, v, [0, 1, 2]);
            [l.s.m.select(c, neg, y, x), l.s.m.select(c, neg, x, y), z]
        };
        let d = perm(self, ray.dir);
        let one = self.s.m.f32(1.0f32.to_bits());
        let sz = self.s.m.bin(c, Bin::SDiv, one, d[2]);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let sheared = |l: &mut Self, v: [V; 3]| -> [V; 3] {
            let rel: [V; 3] = std::array::from_fn(|k| l.s.m.bin(c, Bin::Sub, v[k], ray.origin[k]));
            let r = perm(l, rel);
            let tx = l.s.m.bin(c, Bin::Mul, sx, r[2]);
            let ty = l.s.m.bin(c, Bin::Mul, sy, r[2]);
            [
                l.s.m.bin(c, Bin::Sub, r[0], tx),
                l.s.m.bin(c, Bin::Sub, r[1], ty),
                l.s.m.bin(c, Bin::Mul, sz, r[2]),
            ]
        };
        let [a, b, cc] = p.map(|v| sheared(self, v));
        // `p.y q.x - p.x q.y`: the hardware's sign (#54), so the denominator, t's numerator and
        // the barycentric numerators all have it and their ratios stay.
        let edge = |l: &mut Self, p: [V; 3], q: [V; 3]| {
            let m = l.s.m.bin(c, Bin::Mul, p[1], q[0]);
            let n = l.s.m.bin(c, Bin::Mul, p[0], q[1]);
            l.s.m.bin(c, Bin::Sub, m, n)
        };
        let u = edge(self, cc, b);
        let v = edge(self, a, cc);
        let ww = edge(self, b, a);
        let all = |l: &mut Self, p: u8| {
            let x = l.s.m.cmp(c, p, u, zero);
            let y = l.s.m.cmp(c, p, v, zero);
            let z = l.s.m.cmp(c, p, ww, zero);
            let xy = l.s.m.bin(c, Bin::And, x, y);
            l.s.m.bin(c, Bin::And, xy, z)
        };
        let (ge, le) = (all(self, pred::OGE), all(self, pred::OLE));
        let inside = self.s.m.bin(c, Bin::Or, ge, le);
        let vw = self.s.m.bin(c, Bin::Add, v, ww);
        let det = self.s.m.bin(c, Bin::Add, u, vw);
        let ua = self.s.m.bin(c, Bin::Mul, u, a[2]);
        let vb = self.s.m.bin(c, Bin::Mul, v, b[2]);
        let wc = self.s.m.bin(c, Bin::Mul, ww, cc[2]);
        let uv = self.s.m.bin(c, Bin::Add, ua, vb);
        let tnum = self.s.m.bin(c, Bin::Add, uv, wc);
        // t >= 0: the numerator has the denominator's sign (0 misses).
        let side = |l: &mut Self, p: u8, q: u8| {
            let x = l.s.m.cmp(c, p, det, zero);
            let y = l.s.m.cmp(c, q, tnum, zero);
            l.s.m.bin(c, Bin::And, x, y)
        };
        let (front, back) = (
            side(self, pred::OGT, pred::OGE),
            side(self, pred::OLT, pred::OLE),
        );
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        // Barycentrics as the triangle id's bits for this type pick them.
        let three = self.s.m.i32(3);
        let t3b = self.s.m.bin(c, Bin::And, ty, three);
        let sh = self.s.m.bin(c, Bin::Shl, t3b, three);
        let id = self.s.m.bin(c, Bin::LShr, w[15], sh);
        let bary = [u, v, ww].map(|x| self.as_int(x));
        let nil = self.s.m.i32(0);
        let pickb = |l: &mut Self, at: u32| {
            let k = l.s.m.i32(at);
            let s = l.s.m.bin(c, Bin::LShr, id, k);
            let s = l.s.m.bin(c, Bin::And, s, three);
            let mut x = nil;
            for (j, &bj) in bary.iter().enumerate() {
                let jk = l.s.m.i32(j as u32);
                let is = l.s.m.cmp(c, pred::EQ, s, jk);
                x = l.s.m.select(c, is, bj, x);
            }
            l.s.m.select(c, hit, x, nil)
        };
        let (bi, bj) = (pickb(self, 0), pickb(self, 2));
        let inf = self.s.m.i32(f32::INFINITY.to_bits());
        let onei = self.s.m.i32(1.0f32.to_bits());
        let tn = self.as_int(tnum);
        let dn = self.as_int(det);
        [
            self.s.m.select(c, hit, tn, inf),
            self.s.m.select(c, hit, dn, onei),
            bi,
            bj,
        ]
    }
}

/// `lo | hi << 32` as an `i64`.
fn wide64(l: &mut Lower<'_>, lo: V, hi: V) -> V {
    let c = l.cur;
    let i64t = l.s.m.int(64);
    let lo = l.s.m.cast(c, Cast::ZExt, lo, i64t);
    let hi = l.s.m.cast(c, Cast::ZExt, hi, i64t);
    let k32 = l.s.m.int_const(i64t, 32);
    let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
    l.s.m.bin(c, Bin::Or, lo, hi)
}




#[cfg(test)]
mod vrt1_taint_flags_tests {
    use super::*;
    use crate::emit::rayquery;
    use crate::rays::flags::{self as rt_flags, SiteFlags};
    use crate::rays::taint::asm::{Asm, Src::*, site};
    use crate::rays::taint::{self, Prep};
    use crate::resource::Resources;
    use std::collections::HashSet;

    #[test]
    fn untainted_loads_are_excluded_from_c5_while_triangle_metadata_stays() {
        let mut a = Asm::default();
        let test = a.bvh64(0, 40, 0);
        a.vop2("v_lshrrev_b32", 4, K(3), 0);
        a.vop1("v_mov_b32", 5, K(0));
        a.vop3("v_lshlrev_b64", 4, &[K(6), V(4)]);
        a.vop2("v_or_b32", 6, K(48), 4);
        a.vop1("v_mov_b32", 7, V(5));
        let metadata = a.global("global_load_dwordx4", 8, 6, 0, 0);
        let other = a.global("global_load_dword", 16, 20, 0, 48);
        a.end();
        let prog = crate::ir::build(&a.bytes(), false, 64).unwrap();
        let lifted = HashSet::from([site(&prog, test)]);
        let lanes = crate::structure::structure(&prog).ok();
        let prep = Prep::new(&prog, lanes.as_ref());
        let c5 = taint::c5_loads(&prog, &Resources::default(), &prep, &lifted).unwrap();
        assert!(
            c5.contains(&site(&prog, metadata)),
            "tainted triangle-node metadata load must stay a C5 site"
        );
        assert!(
            !c5.contains(&site(&prog, other)),
            "untainted load must emit zero triangle_node_dword / C5 checks"
        );
    }

    #[test]
    fn opaque_first_hit_trace_flags_drop_force_non_opaque() {
        let opaque = SiteFlags {
            ray_flags: rt_flags::ray::SKIP_PROCEDURAL_PRIMITIVES
                | rt_flags::ray::FORCE_OPAQUE
                | rt_flags::ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xff,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };
        assert!(rt_flags::permits_hw_opaque(opaque.ray_flags));
        assert_eq!(opaque.ray_flags & rt_flags::ray::FORCE_NON_OPAQUE, 0);
        assert_ne!(opaque.ray_flags, rayquery::DEFAULT_RAY_FLAGS);
    }

    #[test]
    fn unknown_judge_stays_fail_closed_at_force_non_opaque() {
        assert_eq!(
            rayquery::DEFAULT_RAY_FLAGS & rayquery::ray_flag::FORCE_NON_OPAQUE,
            rayquery::ray_flag::FORCE_NON_OPAQUE
        );
        assert!(!rt_flags::permits_hw_opaque(rayquery::DEFAULT_RAY_FLAGS));
        assert!(!crate::emit::rt_flags_enabled_for(Some("0")));
        assert!(crate::emit::rt_flags_enabled_for(None));
    }

    #[test]
    fn with_test_site_flags_override_is_consulted() {
        let opaque = SiteFlags {
            ray_flags: rt_flags::ray::SKIP_PROCEDURAL_PRIMITIVES
                | rt_flags::ray::FORCE_OPAQUE
                | rt_flags::ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0xd5,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        };
        TEST_SITE_FLAGS.set(Some(Some(opaque)));
        assert_eq!(test_site_flags(), Some(Some(opaque)));
        TEST_SITE_FLAGS.set(Some(None));
        assert_eq!(test_site_flags(), Some(None));
        TEST_SITE_FLAGS.set(None);
        assert_eq!(test_site_flags(), None);
        assert!(rt_flags::permits_hw_opaque(opaque.ray_flags));
    }

    #[test]
    fn parse_rt_no_soft_bvh_is_opt_in_and_strict() {
        assert!(!parse_rt_no_soft_bvh(None));
        assert!(!parse_rt_no_soft_bvh(Some("")));
        assert!(!parse_rt_no_soft_bvh(Some("0")));
        assert!(!parse_rt_no_soft_bvh(Some("off")));
        assert!(parse_rt_no_soft_bvh(Some("1")));
        assert!(parse_rt_no_soft_bvh(Some("on")));
        assert!(parse_rt_no_soft_bvh(Some(" true ")));
    }

    #[test]
    fn rt_vrt1_slim_switch_and_layout_elide_only_dead_cells() {
        use crate::emit::{TRANSLATION_SWITCHES, switches_from};
        use std::ffi::OsString;

        assert!(!parse_rt_vrt1_slim(None));
        assert!(!parse_rt_vrt1_slim(Some("")));
        assert!(!parse_rt_vrt1_slim(Some("0")));
        assert!(!parse_rt_vrt1_slim(Some("off")));
        assert!(parse_rt_vrt1_slim(Some("1")));
        assert!(parse_rt_vrt1_slim(Some("on")));
        assert!(parse_rt_vrt1_slim(Some(" true ")));

        assert!(
            TRANSLATION_SWITCHES.contains(&"BAREMETAL_RT_VRT1_SLIM"),
            "BAREMETAL_RT_VRT1_SLIM must be in TRANSLATION_SWITCHES for cache isolation"
        );
        let off_key = switches_from(|_| None);
        assert!(
            !off_key.contains("BAREMETAL_RT_VRT1_SLIM"),
            "unset BAREMETAL_RT_VRT1_SLIM must be absent from switches_from"
        );
        let on_key = switches_from(|name| {
            (name == "BAREMETAL_RT_VRT1_SLIM").then(|| OsString::from("1"))
        });
        assert!(
            on_key.contains("BAREMETAL_RT_VRT1_SLIM=1\n"),
            "set BAREMETAL_RT_VRT1_SLIM must appear in switches_from; got {on_key:?}"
        );

        let opaque_alloc = rayquery::ray_flag::FORCE_OPAQUE
            | rayquery::ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
            | rayquery::ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        let empty_c5: Option<HashMap<(usize, usize), C5SiteKind>> = Some(HashMap::new());
        let in_loop_c5: Option<HashMap<(usize, usize), C5SiteKind>> =
            Some(HashMap::from([((0, 12), C5SiteKind::InLoop)]));
        let post_loop_c5: Option<HashMap<(usize, usize), C5SiteKind>> =
            Some(HashMap::from([((1, 4), C5SiteKind::PostLoop)]));
        let both_c5: Option<HashMap<(usize, usize), C5SiteKind>> =
            Some(HashMap::from([((0, 12), C5SiteKind::Both)]));
        let unknown_c5: Option<HashMap<(usize, usize), C5SiteKind>> = None;

        // Flag-off: always full 16 allocas regardless of shader shape.
        let off =
            compute_vrt1_layout(false, 1, false, opaque_alloc, true, false, Some(&empty_c5));
        assert_eq!(off, Vrt1Layout::FULL);
        assert_eq!(off.alloca_count(), 16);

        // Flag-on pure non-Shared Class::Opaque shadow shader (sign-invariant r[1], no C5): 16 -> 3 allocas!
        let shadow_no_ff =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, false, Some(&empty_c5));
        assert!(!shadow_no_ff.front_face);
        assert!(!shadow_no_ff.wave_election);
        assert!(!shadow_no_ff.explicit_commit);
        assert!(!shadow_no_ff.committed_meta);
        assert_eq!(shadow_no_ff.alloca_count(), 3);

        // Same shader observing t_den sign keeps instance_flags (4 allocas).
        let shadow =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, true, Some(&empty_c5));
        assert!(shadow.front_face);
        assert!(!shadow.wave_election);
        assert!(!shadow.explicit_commit);
        assert!(!shadow.committed_meta);
        assert_eq!(shadow.alloca_count(), 4);

        // Shared site keeps 5 wave-election cells (9 allocas with front_face).
        let shared =
            compute_vrt1_layout(true, 1, true, opaque_alloc, true, true, Some(&empty_c5));
        assert!(shared.front_face);
        assert!(shared.wave_election);
        assert!(!shared.explicit_commit);
        assert!(!shared.committed_meta);
        assert_eq!(shared.alloca_count(), 9);

        // Non-opaque / Class::Dxr / dynamic site keeps 5 explicit-commit cells (9 allocas with front_face).
        let dxr =
            compute_vrt1_layout(true, 1, false, opaque_alloc, false, true, Some(&empty_c5));
        assert!(dxr.front_face);
        assert!(!dxr.wave_election);
        assert!(dxr.explicit_commit);
        assert!(!dxr.committed_meta);
        assert_eq!(dxr.alloca_count(), 9);

        // FORCE_NON_OPAQUE allocated flag fails closed even if all_static_force_opaque were true.
        let m1 = compute_vrt1_layout(
            true,
            1,
            false,
            rayquery::DEFAULT_RAY_FLAGS,
            true,
            true,
            Some(&empty_c5),
        );
        assert!(m1.explicit_commit);

        // InLoop-only C5 does not need committed_lo/hi; PostLoop/Both/unknown C5 keeps them.
        let only_in_loop =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, false, Some(&in_loop_c5));
        assert!(!only_in_loop.committed_meta);
        assert_eq!(only_in_loop.alloca_count(), 3);
        let with_post =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, true, Some(&post_loop_c5));
        assert!(with_post.committed_meta);
        assert_eq!(with_post.alloca_count(), 6);
        let with_both =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, true, Some(&both_c5));
        assert!(with_both.committed_meta);
        assert_eq!(with_both.alloca_count(), 6);
        let fail_c5 =
            compute_vrt1_layout(true, 1, false, opaque_alloc, true, true, Some(&unknown_c5));
        assert!(fail_c5.committed_meta);
        let none_c5 = compute_vrt1_layout(true, 1, false, opaque_alloc, true, true, None);
        assert!(none_c5.committed_meta);

        // Shared + non-opaque + front_face + PostLoop/Both C5 keeps all 16 cells.
        let full = compute_vrt1_layout(
            true,
            2,
            true,
            rayquery::DEFAULT_RAY_FLAGS,
            false,
            true,
            Some(&both_c5),
        );
        assert_eq!(full, Vrt1Layout::FULL);
        assert_eq!(full.alloca_count(), 16);
    }

    #[test]
    fn bvh_uses_t_den_sign_allows_sign_invariant_and_fails_closed() {
        // 1. Unused r[1] -> sign-invariant (false).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(!bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 2. r[1] only used via v_rcp_f32 scaling r[0]/r[2]/r[3] -> sign-invariant (false).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vop1("v_rcp_f32", 10, V(1));
            a.vop2("v_mul_f32", 11, V(0), 10);
            a.vop2("v_mul_f32", 12, V(2), 10);
            a.vop2("v_mul_f32", 13, V(3), 10);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(!bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 3. r[1] cleared of sign bit via v_and_b32 0x7fff_ffff and compared == 0.0 -> false.
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vop2("v_and_b32", 10, Lit(0x7fff_ffff), 1);
            a.vopc("v_cmp_eq_f32", K(0), 1);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(!bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 4. Ordered compare against 0.0 (`< 0.0`, front-face check) -> fails closed (true).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vopc("v_cmp_lt_f32", K(0), 1);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 5. Sign-bit xor / shift -> fails closed (true).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vop2("v_xor_b32", 10, Lit(0x8000_0000), 1);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 6. Multiplying rcp(r[1]) by a non-numerator register -> fails closed (true).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.vop1("v_rcp_f32", 10, V(1));
            a.vop2("v_mul_f32", 11, V(20), 10);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }

        // 7. Store escape -> fails closed (true).
        {
            let mut a = Asm::default();
            let test = a.bvh64(0, 40, 0);
            a.global("global_store_dword", 0, 20, 1, 0);
            a.end();
            let p = crate::ir::build(&a.bytes(), false, 64).unwrap();
            assert!(bvh_uses_t_den_sign(&p, &HashSet::from([site(&p, test)])));
        }
    }
}
