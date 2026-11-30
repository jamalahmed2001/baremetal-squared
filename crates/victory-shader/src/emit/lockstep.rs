//! Lockstep: a console wave of at most 64 lanes whose fast translation is refused, run with every
//! thread of the host group following the wave's one program counter.
//!
//! The fast path (`structure`, decision 0003) runs the program as one lane does: a branch on EXEC
//! becomes a branch on the lane's own bit, and lanes split up. On a 32-lane host a console wave is
//! two host waves, and an operation that reaches across them (`lower/halves.rs`) needs both at a
//! group barrier, which split lanes never reach together: such a program is refused there
//! (`DIVERGENT_EXCHANGE`, `SPLIT_LDS` and others), one proof per shape.
//!
//! Here every branch the console takes on a lane mask (`s_cbranch_execz`, `execnz`, `vccz`,
//! `vccnz`, SCC of a mask operation) becomes a test of the whole mask as a number, which
//! [`branches`] makes explicit (`s_cmp_{eq,lg}_u64 mask, 0` before an SCC branch). The mask's
//! number is the console's ballot (`wide_ballot`), the same in every thread, so every branch is
//! uniform across the group: all threads reach every block, and every group barrier, the same
//! number of times, loops included. EXEC is then only a predicate: what reaching a block no longer
//! proves stays each vector instruction's guard (a per-thread `if` around it, with the old value
//! kept where it is skipped), and every scalar value stays the same in all threads because each
//! lane-to-scalar operation goes through the exchange: ballots, `v_readlane_b32`, and
//! `v_readfirstlane_b32` (the first lane of the wide EXEC). LDS gets a group barrier after each
//! write, outside its guard.
//!
//! Only programs whose group is one console wave (64 lanes or fewer) run this way: in a group of
//! several waves, one wave's branches are not the others'.

use super::{HostShader, Options, emit_fast};
use crate::dxbc::Container;
use crate::gfx10::{self, Fields};
use crate::io::Io;
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::structure::{self, Atom, LaneExit, Structured};
use crate::ShaderError;
use crate::resource::Resources;

/// A branch the lockstep structuriser could not make uniform.
pub(crate) const NOT_UNIFORM: &str = "a branch not uniform across a console wave run in lockstep";

/// Whether a refused program may run in lockstep: wave64 compute on a 32-lane host whose group is
/// one console wave.
pub(super) fn fits(native: &NativeProgram, st: &Structured, options: &Options) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    options.wave32_host
        && native.stage == HwStage::Cs
        && native.wave64
        && !st.lockstep
        && {
            let lanes = cs.threads.iter().product::<u32>();
            lanes <= 64 || options.paired_waves && lanes.is_multiple_of(64)
        }
        // VICTORY_NO_LOCKSTEP=1: refuse as the fast path does (for comparisons).
        && std::env::var_os("VICTORY_NO_LOCKSTEP").is_none()
}

/// A title barrier in a block a group of several console waves may reach unevenly: each wave
/// follows its own program counter, so only a barrier every thread reaches once is safe.
pub(crate) const UNEVEN_BARRIER: &str =
    "an s_barrier the console waves of a lockstep group may reach unevenly";

/// The lockstep translation of `p` (see the module).
pub(super) fn retry(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
) -> Result<HostShader, ShaderError> {
    let q = branches(p);
    let mut st = structure::lockstep(&q)?;
    if let StageIo::Cs(cs) = &native.io {
        let lanes = cs.threads.iter().product::<u32>();
        if lanes > 64 {
            // Several console waves: paired form. Each wave follows its own PC, so a title
            // barrier is safe only where every thread arrives once. (One-wave also pairs via
            // `st.lockstep` in lower.rs; descriptor twin-lane gaps fall back in `emit_kept`.)
            if options.paired_waves && lanes.is_multiple_of(64) {
                st.paired = true;
            }
            let once = super::lower::once_blocks(&q);
            if let Some(offset) = (0..q.blocks.len()).find_map(|b| {
                let at = q.blocks[b].insts.iter().find(|i| i.name() == "s_barrier")?;
                (!once[b]).then_some(at.machine.offset)
            }) {
                return Err(ShaderError::Unsupported { offset, what: UNEVEN_BARRIER });
            }
        }
    }
    if let Some(offset) = divergent(&q, &st) {
        return Err(ShaderError::Unsupported { offset, what: NOT_UNIFORM });
    }
    // The fast path's resources: `q` keeps `p`'s values and sites (it only adds a compare before
    // a branch), and a waterfall loop is proved on `p`'s own `s_cbranch_execnz`.
    if let Some((offset, what)) = split_branch(&q, &st, &res.waterfall.reads) {
        return Err(ShaderError::Unsupported { offset, what });
    }
    emit_fast(c, native, &q, &st, io, res, options, None, super::MeshFit::default())
}

/// The offset of a branch whose condition is not a uniform (SCC) value alone.
fn divergent(p: &Program, st: &Structured) -> Option<usize> {
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        let lanes = st.bools.support(when).iter().any(|a| !matches!(a, Atom::Uniform(_)));
        lanes.then(|| p.blocks[b].insts.last().map_or(0, |i| i.machine.offset))
    })
}

/// A lockstep branch on a value a vector instruction gives each lane (or each host wave) its own of.
pub(crate) const LANE_SOURCE: &str =
    "a branch in lockstep on a scalar a vector instruction writes per lane";
/// The same, of a waterfall loop's first-lane read (each thread reads its own descriptor dword).
pub(crate) const WATERFALL_SOURCE: &str =
    "a branch in lockstep on a waterfall loop's first-lane read, each lane's own";
/// The same, of a VGPR read on entry.
pub(crate) const VECTOR_INPUT: &str = "a branch in lockstep on a vector input";

/// The first branch whose SCC can differ between the threads of a lockstep group, which would
/// split them at the next barrier, with where that comes from: a value is the same in every thread
/// when it comes from scalar inputs, a lane mask (its number is the ballot), `v_readlane_b32` of a
/// lane that is (the exchange), `v_readfirstlane_b32` outside a waterfall loop (the wide EXEC's
/// first lane), or scalar work on such values. `waterfall` are the first-lane reads a waterfall
/// loop keeps per lane.
pub(crate) fn split_branch(
    p: &Program,
    st: &Structured,
    waterfall: &[Value],
) -> Option<(usize, &'static str)> {
    let mut bad: crate::structure::Map<Value, (usize, &'static str)> = Default::default();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::V(_)) {
            bad.insert(v, (0, VECTOR_INPUT));
        }
    }
    let mask = |v: &Value| st.masks.contains_key(v) || st.highs.contains_key(v);
    // Grows to a fixpoint: a value is split if what it is made from is.
    loop {
        let n = bad.len();
        for block in &p.blocks {
            for phi in &block.phis {
                if !bad.contains_key(&phi.value)
                    && let Some(&why) = phi.args.iter().find_map(|a| bad.get(a))
                {
                    bad.insert(phi.value, why);
                }
            }
            for inst in &block.insts {
                let offset = inst.machine.offset;
                let from_reads = |bad: &crate::structure::Map<Value, (usize, &'static str)>| {
                    inst.reads
                        .iter()
                        .filter(|r| !matches!(r.0, Reg::V(_)))
                        .find_map(|r| bad.get(&r.1).copied())
                };
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. });
                for &(reg, w) in &inst.writes {
                    if matches!(reg, Reg::V(_)) || bad.contains_key(&w) || mask(&w) {
                        continue;
                    }
                    let why = match inst.name() {
                        _ if scalar => from_reads(&bad),
                        "v_readfirstlane_b32" if waterfall.contains(&w) => Some((offset, WATERFALL_SOURCE)),
                        "v_readfirstlane_b32" => None,
                        // A malformed/vector selector cannot elect a console-wide scalar.
                        "v_readlane_b32" if matches!(&inst.fields, Fields::Valu(v)
                            if matches!(v.src.get(1), Some(gfx10::Operand::Vector { .. }))) => Some((offset, LANE_SOURCE)),
                        // The lane is a scalar; the value comes through the exchange.
                        "v_readlane_b32" => from_reads(&bad),
                        _ => Some((offset, LANE_SOURCE)),
                    };
                    if let Some(why) = why {
                        bad.insert(w, why);
                    }
                }
            }
        }
        if bad.len() == n {
            break;
        }
    }
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        st.bools.support(when).iter().find_map(|a| match a {
            Atom::Uniform(scc) => bad.get(scc).copied(),
            _ => None,
        })
    })
}

/// `p` with each branch on EXEC or VCC (`s_cbranch_execz` and the like) made a 64-bit compare of
/// the mask with 0 and a branch on its SCC.
pub(crate) fn branches(p: &Program) -> Program {
    let mut q = p.clone();
    let mut next = max_value(p).map_or(0, |v| v.0 + 1);
    for block in &mut q.blocks {
        if !matches!(block.exit, Exit::Branch { .. }) {
            continue;
        }
        let Some(last) = block.insts.last() else { continue };
        let (reg, eq) = match last.name() {
            "s_cbranch_execz" => (EXEC, true),
            "s_cbranch_execnz" => (EXEC, false),
            "s_cbranch_vccz" => (VCC, true),
            "s_cbranch_vccnz" => (VCC, false),
            _ => continue,
        };
        let (Some(lo), Some(hi)) = (last.read(Reg::S(reg)), last.read(Reg::S(reg + 1))) else {
            continue;
        };
        let scc = Value(next);
        next += 1;
        // s_cmp_eq_u64 / s_cmp_lg_u64 reg, 0; s_cbranch_scc1, the branch's distance kept.
        let cmp = 0xBF00_8000 | u32::from(0x12 + u8::from(!eq)) << 16 | u32::from(reg);
        let branch = 0xBF85_0000 | last.machine.words[0] & 0xFFFF;
        let offset = last.machine.offset;
        let made = |word: u32, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let mut machine = gfx10::decode(&[word, 0xBF81_0000].map(u32::to_le_bytes).concat())
                .ok()?
                .swap_remove(0);
            machine.offset = offset;
            machine.words[0] = word;
            let fields: Fields = machine.fields(true);
            Some(Inst { machine, fields, reads, writes })
        };
        // The distance decodes from offset 0: made at a distance of 0, then given the branch's.
        let Some(cmp) = made(cmp, vec![(Reg::S(reg), lo), (Reg::S(reg + 1), hi)], vec![(Reg::Scc, scc)])
        else {
            continue;
        };
        let Some(mut br) = made(0xBF85_0000, vec![(Reg::Scc, scc)], vec![]) else { continue };
        br.machine.words[0] = branch;
        br.fields = br.machine.fields(true);
        block.insts.pop();
        block.insts.extend([cmp, br]);
    }
    q
}

/// `VICTORY_LDS_DISJOINT=1`: coalesce lockstep barriers across consecutive
/// writes to disjoint constant dword slots (Hydra `DisjointConst` elision,
/// adapted onto `lds_barriers` — this tree has no `split_lds` meeting path).
fn lds_disjoint() -> bool {
    std::env::var_os("VICTORY_LDS_DISJOINT").is_some_and(|v| v == "1")
}

/// Dword mask for a constant-base LDS write/atomic (`DisjointConst`), or `None`
/// if the address is not a known constant or the op is not a plain write/atomic.
fn disjoint_const_mask(block: &crate::ir::Block, i: usize) -> Option<u128> {
    let inst = &block.insts[i];
    let Fields::Ds {
        addr,
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let ranges = write_ranges(inst.name(), *offset0, *offset1)?;
    let base = match addr {
        Some(crate::gfx10::Operand::Vector { reg, .. }) => {
            const_vgpr(block, i, *reg)?
        }
        None => 0,
        _ => return None,
    };
    let mut mask = 0u128;
    for (off, w) in ranges {
        for k in 0..w {
            let byte = base.checked_add(off)?.checked_add(4 * k)?;
            if !byte.is_multiple_of(4) || (byte / 4) >= 128 {
                return None;
            }
            mask |= 1u128 << (byte / 4);
        }
    }
    (mask != 0).then_some(mask)
}

fn write_ranges(name: &str, offset0: u8, offset1: u8) -> Option<[(u32, u32); 2]> {
    let off = u32::from(offset0) | (u32::from(offset1) << 8);
    if let Some(rest) = name.strip_prefix("ds_write") {
        let w = match name.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            Some("b32") => 1,
            _ => return None,
        };
        if rest.starts_with('2') {
            let scale = 4 * w * if name.contains("st64") { 64 } else { 1 };
            return Some([
                (u32::from(offset0) * scale, w),
                (u32::from(offset1) * scale, w),
            ]);
        }
        if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
            return Some([(off, w), (0, 0)]);
        }
        return None;
    }
    if matches!(
        name,
        "ds_add_u32"
            | "ds_sub_u32"
            | "ds_and_b32"
            | "ds_or_b32"
            | "ds_xor_b32"
            | "ds_min_i32"
            | "ds_max_i32"
            | "ds_min_u32"
            | "ds_max_u32"
            | "ds_min_f32"
            | "ds_max_f32"
            | "ds_wrxchg_b32"
            | "ds_cmpst_b32"
    ) {
        return Some([(off, 1), (0, 0)]);
    }
    None
}

fn inline_const(op: &crate::gfx10::Operand) -> Option<u32> {
    match *op {
        crate::gfx10::Operand::Const(c) if (128..=192).contains(&c) => Some(u32::from(c - 128)),
        crate::gfx10::Operand::Const(c) if (193..=208).contains(&c) => {
            Some((192i32 - i32::from(c)) as u32)
        }
        crate::gfx10::Operand::Literal(v) => Some(v),
        _ => None,
    }
}

/// Last `v_mov_b32 vN, imm` before `i` in the same block, if any.
fn const_vgpr(block: &crate::ir::Block, before: usize, reg: u8) -> Option<u32> {
    for j in (0..before).rev() {
        let inst = &block.insts[j];
        if inst.name() != "v_mov_b32" {
            continue;
        }
        if !inst.writes.iter().any(|(r, _)| *r == Reg::V(reg)) {
            continue;
        }
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        return f.src.first().and_then(inline_const);
    }
    None
}

/// Where lockstep LDS takes group barriers, by block and instruction (a barrier goes before the
/// instruction; at the block's length, after its last): around each LDS write, so what one host
/// wave writes is seen by the other's next read, and neither writes over what the other has yet to
/// read. Every thread reaches each one, so they sit outside the guards.
///
/// With `VICTORY_LDS_DISJOINT=1`, consecutive writes to disjoint constant dword
/// slots share one barrier pair (before the first, after the last).
pub(crate) fn lds_barriers(p: &Program) -> crate::structure::Set<(usize, usize)> {
    let mut at = crate::structure::Set::default();
    let disjoint = lds_disjoint();
    for (b, block) in p.blocks.iter().enumerate() {
        let mut i = 0;
        while i < block.insts.len() {
            let n = block.insts[i].name();
            let reads =
                n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute");
            if !(matches!(block.insts[i].fields, Fields::Ds { .. }) && !reads) {
                i += 1;
                continue;
            }
            if !disjoint {
                at.extend([(b, i), (b, i + 1)]);
                i += 1;
                continue;
            }
            // Grow a run of consecutive disjoint-const writes.
            let Some(mut mask) = disjoint_const_mask(block, i) else {
                at.extend([(b, i), (b, i + 1)]);
                i += 1;
                continue;
            };
            let start = i;
            let mut end = i;
            i += 1;
            while i < block.insts.len() {
                let n = block.insts[i].name();
                let reads = n.starts_with("ds_read")
                    || n.starts_with("ds_swizzle")
                    || n.contains("permute");
                if !(matches!(block.insts[i].fields, Fields::Ds { .. }) && !reads) {
                    break;
                }
                let Some(next) = disjoint_const_mask(block, i) else {
                    break;
                };
                if (mask & next) != 0 {
                    break;
                }
                mask |= next;
                end = i;
                i += 1;
            }
            at.insert((b, start));
            at.insert((b, end + 1));
        }
    }
    at
}

fn max_value(p: &Program) -> Option<Value> {
    let insts = p.blocks.iter().flat_map(|b| &b.insts);
    let regs = insts.flat_map(|i| i.reads.iter().chain(&i.writes).map(|r| r.1));
    let phis = p.blocks.iter().flat_map(|b| &b.phis).flat_map(|f| f.args.iter().copied().chain([f.value]));
    regs.chain(phis).chain(p.inputs.iter().map(|r| r.1)).filter(|v| v.0 != u32::MAX).max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{RootParam, RootType};
    use crate::resource::tests::WATERFALL_FETCHED_WAVE64;

    /// The waterfall's structured lockstep form and the first-lane reads it keeps per lane.
    fn check(words: &[u32]) -> Option<(usize, &'static str)> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fast = crate::ir::build(&code, true, 256).unwrap();
        let p = branches(&fast);
        let st = structure::lockstep(&p).unwrap();
        let table = |user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let fast_st = structure::structure(&fast).unwrap();
        let res =
            crate::resource::track(&fast, &[table(0), table(1)], HwStage::Cs, Some(&fast_st)).unwrap();
        assert!(!res.waterfall.reads.is_empty(), "the waterfall is found");
        split_branch(&p, &st, &res.waterfall.reads)
    }

    #[test]
    fn a_waterfall_alone_keeps_every_branch_uniform() {
        // Its loop tests EXEC, the wide mask: the same in every thread.
        assert_eq!(check(WATERFALL_FETCHED_WAVE64), None);
    }

    #[test]
    fn a_branch_on_a_waterfall_read_would_split_the_halves_and_is_refused() {
        // After the loop, a branch on the descriptor dword the last trip read: in lockstep each
        // lane read its own, so threads would take different ways and miss each other's barriers.
        let mut w = WATERFALL_FETCHED_WAVE64.to_vec();
        let end = w.len() - 1;
        w.splice(
            end..end,
            [
                0xBF06_800C, // s_cmp_eq_u32 s12, 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E1A_0280, // v_mov_b32 v13, 0
            ],
        );
        let (offset, what) = check(&w).expect("refused");
        assert_eq!(what, WATERFALL_SOURCE);
        assert_eq!(offset, 0x3c, "the first-lane read of s12");
    }
}
