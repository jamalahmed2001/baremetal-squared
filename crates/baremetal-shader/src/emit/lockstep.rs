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

/// Whether a refused program may run in lockstep: compute on a 32-lane host, either wave64 with
/// a group of one console wave, or wave32. A 32-lane console wave is one host wave: its ballots
/// and lane reads are the host's own wave operations, with no exchange and so no barrier of
/// lockstep's making, and each wave of a group follows its own program counter as on the console.
pub(super) fn fits(native: &NativeProgram, st: &Structured, options: &Options) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    options.wave32_host
        && native.stage == HwStage::Cs
        && !st.lockstep
        && (!native.wave64 || lanes <= 64 || options.paired_waves && lanes.is_multiple_of(64))
}

/// A title barrier in a block a group of several console waves may reach unevenly: each wave
/// follows its own program counter, so only a barrier every thread reaches once is safe.
pub(crate) const UNEVEN_BARRIER: &str =
    "an s_barrier the console waves of a lockstep group may reach unevenly";

thread_local! {
    /// Set while `emit_kept` retries a program whose barrier lockstep refused and `unroll.rs`
    /// could not unroll: `group_blocks` then also takes barriers in loops the whole group runs
    /// alike, and blocks reached alike beyond one every wave runs once (#273). Off, it takes what
    /// it took before, so a loop the unroller takes stays unrolled.
    pub(super) static GROUP_LOOPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only counter of lockstep preparation/retry calls to verify fail-fast refusal skips them.
    #[cfg(test)]
    pub(super) static RETRY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Memoized lockstep CFG rewrite (`branches`), structurization (`structure::lockstep` /
/// `structure::lockstep_swaps`), and uniformity checks for one `(native, p, res)` program.
/// Avoids recomputing expensive lockstep structurization across `lockstep_first`, `paired_first`,
/// and `retry_dead_lanes` retries on large shaders.
#[derive(Default)]
pub(super) struct Cache {
    branched: Option<Program>,
    // Indexed by `[swaps as usize][group_loops as usize]`.
    plans: [[Option<Result<Structured, ShaderError>>; 2]; 2],
}

fn prepare(
    native: &NativeProgram,
    q: &Program,
    res: &Resources,
    swaps: bool,
    group_loops: bool,
) -> Result<Structured, ShaderError> {
    let mut st = if swaps { structure::lockstep_swaps(q)? } else { structure::lockstep(q)? };
    if let StageIo::Cs(cs) = &native.io
        && cs.threads.iter().product::<u32>() > if native.wave64 { 64 } else { 32 }
    {
        // Several console waves: wave64 takes the paired form (`Lower`'s `paired`); a 32-lane
        // wave is one host wave already. Each wave follows its own program counter, so a title
        // barrier is safe only where every thread arrives once.
        st.paired = native.wave64;
        let once = super::lower::once_blocks(q);
        let alike = group_blocks(q, &st, cs, &once);
        if let Some(offset) = (0..q.blocks.len()).find_map(|b| {
            let at = q.blocks[b].insts.iter().find(|i| i.name() == "s_barrier")?;
            (!once[b] && !alike[b]).then_some(at.machine.offset)
        }) {
            // The paired halves are one host program counter: a wave that takes another way
            // around the barrier would run them apart. The last-chance retry (loops proven
            // alike, `GROUP_LOOPS`) still refusing, a wave64 group falls back to the unpaired
            // form: each console wave on host waves of its own, every wave arriving at the
            // barrier as on the console, where each wave follows its own program counter.
            // A wave32 group is that form already and still refuses.
            if !native.wave64 || !group_loops {
                return Err(ShaderError::Unsupported { offset, what: UNEVEN_BARRIER });
            }
            st.paired = false;
        }
    }
    if let Some(offset) = divergent(q, &st) {
        return Err(ShaderError::Unsupported { offset, what: NOT_UNIFORM });
    }
    // The fast path's resources: `q` keeps `p`'s values and sites (it only adds a compare before
    // a branch), and a waterfall loop is proved on `p`'s own `s_cbranch_execnz`.
    if let Some((offset, what)) = split_branch(q, &st, &res.waterfall.reads) {
        return Err(ShaderError::Unsupported { offset, what });
    }
    Ok(st)
}

/// The lockstep translation of `p` (see the module), reusing memoized structurization in `cache`.
#[allow(clippy::too_many_arguments)]
pub(super) fn retry_cached(
    cache: &mut Cache,
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
    swaps: bool,
) -> Result<HostShader, ShaderError> {
    #[cfg(test)]
    RETRY_CALLS.set(RETRY_CALLS.get() + 1);
    let gl = GROUP_LOOPS.get();
    let q = cache.branched.get_or_insert_with(|| branches(p));
    let plan = cache.plans[usize::from(swaps)][usize::from(gl)]
        .get_or_insert_with(|| prepare(native, q, res, swaps, gl));
    let st = match plan {
        Ok(st) => st,
        Err(e) => return Err(e.clone()),
    };
    emit_fast(c, native, q, st, io, res, options, None, super::MeshFit::default())
}

/// The lockstep translation of `p` (see the module); with `swaps`, of [`structure::lockstep_swaps`].
#[cfg(test)]
pub(super) fn retry(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
    swaps: bool,
) -> Result<HostShader, ShaderError> {
    retry_cached(&mut Cache::default(), c, native, p, io, res, options, swaps)
}

/// Whether `inst` is a uniform scalar memory load (`s_load_*` or `s_buffer_load_*`): per-wave
/// queries (`s_get_waveid_in_workgroup`), timers (`s_memtime`, `s_memrealtime`), scratch loads and
/// scalar atomics return each wave's own value and are excluded.
fn uniform_smem(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Smem { .. })
        && (inst.name().starts_with("s_load_") || inst.name().starts_with("s_buffer_load_"))
}

/// Blocks holding a title barrier that every console wave of the group still running reaches
/// alike (false for the others): each SCC their reach condition tests is the same in every wave
/// ([`group_split`] has none of them), or every branch on it is an early exit, one way running to
/// the end with no barrier, LDS write or memory write.
/// A title barrier there is reached once by all live waves or skipped by all (the tiled
/// lighting's barriers behind a constant buffer's flag, a group OR read back from LDS, and an exit
/// of waves with no lane on screen; issue #1). In a cycle, also every edge into, out of and back
/// around it must be taken alike, so that all live waves make the same passes and reach the
/// barrier once on each (#273; the shape AnastasisKon worked out there). Because the exiting side
/// writes neither LDS nor memory, nothing it does races with waves released from the barrier.
/// Guess: Metal's group barrier does not wait for a simdgroup that ended without reaching it, as
/// the console's barrier does not wait for an ended wave (`barrier_blocks`).
fn group_blocks(p: &Program, st: &Structured, cs: &crate::native::ComputeIo, once: &[bool]) -> Vec<bool> {
    let mut once_above = OnceAbove::new(p, st, once);
    let split = group_split(p, st, cs, &mut once_above);
    let n = p.blocks.len();
    let side_effect = |i: &Inst| {
        let name = i.name();
        name == "s_barrier"
            || name.starts_with("s_sendmsg")
            || match i.fields {
                Fields::Ds { gds, .. } => {
                    gds || !["ds_read", "ds_swizzle", "ds_permute", "ds_bpermute"]
                        .iter()
                        .any(|k| name.starts_with(k))
                }
                Fields::Buffer { lds, .. } | Fields::Flat { lds, .. } => {
                    lds || name.contains("store") || name.contains("atomic")
                }
                Fields::Image { .. } => name.contains("store") || name.contains("atomic"),
                Fields::Smem { .. } => {
                    name.contains("store")
                        || name.contains("atomic")
                        || name.starts_with("s_dcache_wb")
                        || name.starts_with("s_dcache_discard")
                }
                Fields::Exp { .. } => true,
                _ => false,
            }
    };
    // Blocks every path from which ends with no barrier, LDS write or memory write.
    let mut free = vec![false; n];
    loop {
        let mut changed = false;
        for b in 0..n {
            let ok = !p.blocks[b].insts.iter().any(side_effect)
                && match st.exits[b] {
                    LaneExit::End => true,
                    LaneExit::Indirect => false,
                    _ => p.blocks[b].exit.successors().iter().all(|&s| free[s]),
                };
            if ok && !free[b] {
                free[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let exit_only = |v: Value| {
        (0..n).all(|q| match st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if st.bools.support(when).contains(&Atom::Uniform(v)) => {
                free[taken] || free[not_taken]
            }
            _ => true,
        })
    };
    let strict = |a: &Atom| !matches!(*a, Atom::Uniform(v) if !split.contains(&v));
    let apart = |a: &Atom| strict(a) && !matches!(*a, Atom::Uniform(v) if exit_only(v));
    let differs = |c: structure::Bool| st.bools.support(c).iter().any(apart);
    let cycles = cycles(p);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    // Asked only where a barrier needs it: the answer can take diagrams work (`OnceAbove`).
    let mut known = vec![None; n];
    let mut reach_alike = |q: usize| *known[q].get_or_insert_with(|| once_above.alike(q, &apart));
    let mut out = vec![false; n];
    for b in (0..n).filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier")) {
        if !reach_alike(b) {
            continue;
        }
        let Some(c) = cycles[b] else {
            out[b] = true;
            continue;
        };
        if !GROUP_LOOPS.get() {
            continue;
        }
        // In a cycle (#273, the rule debug30157 prototyped there): `reach` says what holds on each
        // pass, not how many passes a wave makes. Every wave makes the same passes, and so reaches
        // the barrier as often, when each edge that enters the cycle, leaves it or goes back to
        // its top is taken alike: the block it leaves is reached alike and its branch is the same
        // in every live wave. A branch
        // inside a pass that joins again before the barrier may differ, as outside a cycle
        // (`reach_alike(b)` above). The same cycle as on the console: the loops whose trip count
        // comes from a constant buffer or halves a scalar counter.
        let inside = |q: usize| cycles[q] == Some(c);
        out[b] = (0..n).all(|q| {
            let succ = p.blocks[q].exit.successors();
            let decides = if inside(q) {
                succ.iter().any(|&s| !inside(s) || rpo[s] <= rpo[q])
            } else {
                succ.iter().any(|&s| inside(s))
            };
            // Inside the cycle no early exit counts as alike (debug30157 on #273): a wave that
            // leaves at its own pass would miss trips on which the others wait at the barrier.
            let branch_differs = |c: structure::Bool| {
                if inside(q) { st.bools.support(c).iter().any(strict) } else { differs(c) }
            };
            !decides
                || match st.exits[q] {
                    LaneExit::Indirect => false,
                    LaneExit::Branch { when, .. } => !branch_differs(when) && reach_alike(q),
                    _ => reach_alike(q),
                }
        });
    }
    out
}

/// Per block, the strongly connected component of the control flow graph it is in when that
/// component holds a cycle (a loop, nested loops included, through the block), else None.
fn cycles(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let mut preds = vec![Vec::new(); n];
    for (b, s) in succ.iter().enumerate() {
        for &x in s {
            preds[x].push(b);
        }
    }
    // Kosaraju: finishing order over the successors, then components over the predecessors.
    let mut seen = vec![false; n];
    let mut finished = Vec::with_capacity(n);
    for root in 0..n {
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        let mut stack = vec![(root, 0)];
        while let Some(&mut (b, ref mut next)) = stack.last_mut() {
            if let Some(&x) = succ[b].get(*next) {
                *next += 1;
                if !std::mem::replace(&mut seen[x], true) {
                    stack.push((x, 0));
                }
            } else {
                finished.push(b);
                stack.pop();
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    for (c, &root) in finished.iter().rev().enumerate() {
        if comp[root] != usize::MAX {
            continue;
        }
        comp[root] = c;
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            for &x in &preds[b] {
                if comp[x] == usize::MAX {
                    comp[x] = c;
                    stack.push(x);
                }
            }
        }
    }
    (0..n)
        .map(|b| {
            let cyclic = succ[b].contains(&b) || (0..n).any(|x| x != b && comp[x] == comp[b]);
            cyclic.then_some(comp[b])
        })
        .collect()
}

/// Whether every live wave of a group reaches a block alike, the atoms `apart` accepts being those
/// that can differ between waves: it runs once (`once`), or what holds on entering it tests none
/// of them, or it is that much beyond what holds on entering its nearest dominator `d` that every
/// wave runs once (#273). `reach[d]` holds in every wave, so then whether a wave reaches the block
/// is the same in all of them. What `reach` tests besides can be a loop each wave leaves at its
/// own pass before `d` (the waterfall loop before the barrier loop of `30bfa2f7a5230ba7`): `reach`
/// keeps that loop's exit, though every wave has passed it by `d`.
struct OnceAbove<'a> {
    st: &'a Structured,
    once: &'a [bool],
    /// The nearest dominator each block has that every thread runs once.
    above: Vec<Option<usize>>,
    /// A copy of the diagrams to compute in, made the first time one is needed.
    bools: Option<structure::Bools>,
    /// Per block, the last answer and which atoms of its `reach` differed for it.
    seen: Vec<Option<(Vec<bool>, bool)>>,
}

impl<'a> OnceAbove<'a> {
    fn new(p: &Program, st: &'a Structured, once: &'a [bool]) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (k, &b) in order.iter().enumerate() {
            rpo[b] = k;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &rpo);
        let above = (0..p.blocks.len())
            .map(|q| {
                let mut d = q;
                loop {
                    let up = idom[d];
                    if up == usize::MAX || up == d {
                        return None;
                    }
                    d = up;
                    if once[d] {
                        return Some(d);
                    }
                }
            })
            .collect();
        OnceAbove { st, once, above, bools: None, seen: vec![None; p.blocks.len()] }
    }

    fn alike(&mut self, q: usize, apart: &dyn Fn(&Atom) -> bool) -> bool {
        let st = self.st;
        let differ: Vec<bool> = st.bools.support(st.reach[q]).iter().map(apart).collect();
        if !differ.contains(&true) {
            return true;
        }
        if !GROUP_LOOPS.get() {
            return false;
        }
        if self.once[q] {
            return true;
        }
        let Some(d) = self.above[q] else { return false };
        // The answer depends on `apart` only through the atoms `reach[q]` tests.
        if let Some((was, answer)) = &self.seen[q]
            && *was == differ
        {
            return *answer;
        }
        let bools = self.bools.get_or_insert_with(|| st.bools.clone());
        let answer = bools.given_and_only(st.reach[q], st.reach[d], &|a| apart(&a));
        self.seen[q] = Some((differ, answer));
        answer
    }
}

/// Values that can differ between the console waves of one group. The same in all of them:
/// the user SGPRs and group ids on entry, constants, scalar ALU and scalar loads (`s_load_*`,
/// `s_buffer_load_*`) on such values, `v_readfirstlane_b32` of an LDS word every thread reads
/// alike after a barrier (`barrier_reads`) or of a VGPR every lane computes from such values
/// ([`lanes_alike`]), a compare with 0 of a mask that is 0 or holds the wave's launch EXEC
/// ([`launch_or_none`]), and a join of such values reached by such branches (#308).
/// Everything else a vector instruction gives an SGPR, EXEC, the group info SGPR, per-wave or
/// atomic SMEM operations, timers and hardware registers can differ. Guess: a scalar load of the
/// same address reads the same value in every wave of the group (none of them writes it meanwhile).
fn group_split(
    p: &Program,
    st: &Structured,
    cs: &crate::native::ComputeIo,
    once_above: &mut OnceAbove<'_>,
) -> crate::structure::Set<Value> {
    let (ids, _) = cs.system_sgprs();
    let entry = |r: Reg| matches!(r, Reg::S(s) if s < cs.user_sgprs() || ids.contains(&Some(s)));
    let alike = super::lower::barrier_reads(p, st, cs);
    let mut split: crate::structure::Set<Value> =
        p.inputs.iter().filter(|&&(r, _)| !entry(r)).map(|&(_, v)| v).collect();
    let mut preds = vec![Vec::new(); p.blocks.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        for s in block.exit.successors() {
            preds[s].push(b);
        }
    }
    let mut defs: crate::structure::Map<Value, (usize, usize)> = Default::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            defs.extend(inst.writes.iter().map(|w| (w.1, (b, i))));
        }
    }
    loop {
        let before = split.len();
        let whole = launch_or_none(p, &split);
        // Whether the waves can enter block `j` by different edges: something that decides
        // reaching a predecessor, or its branch, differs between them. A join there may then
        // bring each wave its own value. (Starting from none split, a loop counter compared
        // with a uniform bound stays alike.) Reaching the predecessor is decided alike also when
        // it is beyond a block every wave runs once only by what is alike ([`OnceAbove`]).
        let differs = |a: &Atom| !matches!(a, Atom::Uniform(v) if !split.contains(v));
        // Only joins of different values that are not split yet need it.
        let joins = |j: usize| {
            p.blocks[j].phis.iter().any(|phi| {
                phi.args.iter().any(|a| *a != phi.args[0]) && !phi.args.iter().any(|a| split.contains(a))
            })
        };
        let mut reached = vec![None; p.blocks.len()];
        let apart: Vec<bool> = (0..p.blocks.len())
            .map(|j| {
                joins(j)
                    && preds[j].iter().any(|&q| {
                        let when = match st.exits[q] {
                            LaneExit::Branch { when, .. } => Some(when),
                            LaneExit::Indirect => return true,
                            _ => None,
                        };
                        when.is_some_and(|c| st.bools.support(c).iter().any(differs))
                            || !*reached[q].get_or_insert_with(|| once_above.alike(q, &differs))
                    })
            })
            .collect();
        for (j, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let differ = phi.args.iter().any(|a| *a != phi.args[0]);
                if phi.args.iter().any(|a| split.contains(a)) || differ && apart[j] {
                    split.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. })
                    || uniform_smem(inst);
                let first_lane_alike = inst.name() == "v_readfirstlane_b32"
                    && inst.reads.iter().any(|r| {
                        matches!(r.0, Reg::V(_))
                            && (alike.contains(&r.1)
                                || once_above.once[j]
                                    && st.reach[j] == structure::Bool::TRUE
                                    && st.guards[j][i].is_none()
                                    && lanes_alike(p, st, &defs, &split, j, r.1, 8))
                    });
                // `s_cmp_eq_u64` / `s_cmp_lg_u64` of such a mask with 0 (`branches` makes them for
                // `s_cbranch_vccz` and the like): the wave's launch EXEC is never 0.
                let zero_test = matches!(inst.name(), "s_cmp_eq_u64" | "s_cmp_lg_u64")
                    && match &inst.fields {
                        Fields::Sop { src, .. } => match src.as_slice() {
                            [m, gfx10::Operand::Const(128)] | [gfx10::Operand::Const(128), m] => {
                                pair(inst, m).is_some_and(|v| whole.contains_key(&v))
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                // (The first lane of EXEC reads one word that every lane holds alike.)
                let reads_own = inst.reads.iter().any(|r| match r.0 {
                    Reg::V(_) => false,
                    Reg::S(s) if s == EXEC || s == EXEC + 1 => !first_lane_alike,
                    _ => split.contains(&r.1) && !zero_test,
                });
                let own = !(scalar || first_lane_alike)
                    || ["s_memtime", "s_memrealtime", "s_getreg"].iter().any(|k| inst.name().starts_with(k))
                    || reads_own;
                if own {
                    split.extend(inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_))).map(|w| w.1));
                }
            }
        }
        if split.len() == before {
            return split;
        }
    }
}

/// The two dwords a 64-bit scalar operand reads.
fn pair(inst: &Inst, op: &gfx10::Operand) -> Option<[Value; 2]> {
    let gfx10::Operand::Scalar { code, dwords: 2 } = *op else { return None };
    Some([inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?])
}

/// 64-bit masks that are, in every console wave of the group, either 0 or a superset of the EXEC
/// the wave was launched with, and the same one of the two in all of them (true: never 0, the
/// superset in every wave). A launched wave has at least one lane, so whether such a mask is 0
/// is the same in every wave. They are that EXEC, copies of it (`s_mov_b64`, the old EXEC an
/// `s_and_saveexec_b64` keeps, a join of such copies), and `s_and_b64`, `s_or_b64` and
/// `s_cselect_b64` (on an SCC no wave has its own of) of such masks, 0 and -1 (#308: the
/// `s_and_b64 vcc, exec, s[6:7]` behind a constant buffer's flag, `s[6:7]` being
/// `s_cselect_b64 exec, 0`). Each is a pair of dwords one instruction or join wrote together.
/// None under [`Program::thread_counts`]: a wave past the dispatch's count starts with EXEC 0.
fn launch_or_none(p: &Program, split: &crate::structure::Set<Value>) -> crate::structure::Map<[Value; 2], bool> {
    let entry = |r: u8| p.inputs.iter().find(|x| x.0 == Reg::S(r)).map(|x| x.1);
    let mut whole: crate::structure::Map<[Value; 2], bool> = Default::default();
    if p.thread_counts {
        return whole;
    }
    if let (Some(lo), Some(hi)) = (entry(EXEC), entry(EXEC + 1)) {
        whole.insert([lo, hi], true);
    }
    let set = |whole: &mut crate::structure::Map<[Value; 2], bool>, v: [Value; 2], all: bool| {
        let was = whole.get(&v).copied();
        if was.is_none_or(|w| all && !w) {
            whole.insert(v, all);
            return true;
        }
        false
    };
    loop {
        let mut changed = false;
        for block in &p.blocks {
            for lo in &block.phis {
                let Reg::S(c) = lo.reg else { continue };
                let Some(hi) = block.phis.iter().find(|h| h.reg == Reg::S(c + 1)) else { continue };
                let all = lo.args.iter().zip(&hi.args).all(|(&a, &b)| whole.get(&[a, b]) == Some(&true));
                if all {
                    changed |= set(&mut whole, [lo.value, hi.value], true);
                }
            }
            for inst in &block.insts {
                let Fields::Sop { dst: Some(gfx10::Operand::Scalar { code, dwords: 2 }), src, .. } = &inst.fields
                else {
                    continue;
                };
                let Some(out) = (|| Some([inst.write(Reg::S(*code))?, inst.write(Reg::S(code + 1))?]))() else {
                    continue;
                };
                // Some(true): never 0; Some(false): 0 or the superset, alike; None: neither known.
                let kind = |op: &gfx10::Operand| match op {
                    gfx10::Operand::Const(128) => Some(false),
                    gfx10::Operand::Const(193) => Some(true),
                    _ => pair(inst, op).and_then(|v| whole.get(&v).copied()),
                };
                let exec = pair(inst, &gfx10::Operand::Scalar { code: EXEC, dwords: 2 }).and_then(|v| whole.get(&v).copied());
                let new_exec = (|| Some([inst.write(Reg::S(EXEC))?, inst.write(Reg::S(EXEC + 1))?]))();
                let made = match (inst.name(), src.as_slice()) {
                    ("s_mov_b64", [a]) => kind(a),
                    ("s_and_b64", [a, b]) => kind(a).zip(kind(b)).map(|(x, y)| x && y),
                    ("s_or_b64", [a, b]) => kind(a).zip(kind(b)).map(|(x, y)| x || y),
                    ("s_cselect_b64", [a, b]) if inst.read(Reg::Scc).is_some_and(|c| !split.contains(&c)) => {
                        kind(a).zip(kind(b)).map(|(x, y)| x && y)
                    }
                    // The old EXEC to `dst`; EXEC becomes `src` and (or) it.
                    ("s_and_saveexec_b64" | "s_or_saveexec_b64", [a]) if let Some(e) = exec => {
                        let now = kind(a).map(|k| if inst.name().starts_with("s_and") { k && e } else { k || e });
                        if let (Some(now), Some(v)) = (now, new_exec) {
                            changed |= set(&mut whole, v, now);
                        }
                        exec
                    }
                    _ => None,
                };
                if let Some(all) = made {
                    changed |= set(&mut whole, out, all);
                }
            }
        }
        if !changed {
            return whole;
        }
    }
}

/// Whether VGPR value `v`, read in block `b`, is the same in every lane of every console wave:
/// written in `b` with no guard by a vector ALU instruction of each lane's own operands only (no
/// lane mask, lane index, other lanes or EXEC as data) from constants, SGPRs no wave has its own
/// of, and such VGPRs. `b` runs in every thread once with nothing guarding it, so each wave's
/// first lane holds it then (`v_readfirstlane_b32` of a count taken from a constant buffer, #308).
fn lanes_alike(
    p: &Program,
    st: &Structured,
    defs: &crate::structure::Map<Value, (usize, usize)>,
    split: &crate::structure::Set<Value>,
    b: usize,
    v: Value,
    depth: u32,
) -> bool {
    let Some(&(db, i)) = defs.get(&v) else { return false };
    let inst = &p.blocks[db].insts[i];
    let Fields::Valu(f) = &inst.fields else { return false };
    let name = inst.name();
    let lanewise = f.dpp.is_none()
        && f.sdwa.is_none()
        // A swap also writes its source's register with the old destination (review of #337).
        && !["v_readlane", "v_writelane", "v_permlane", "v_mbcnt", "v_movrel", "v_interp", "v_swap"]
            .iter()
            .any(|k| name.starts_with(k))
        && !["cndmask", "addc", "subb", "_co_ci", "div_fmas", "16"].iter().any(|k| name.contains(k))
        && f.opsel & 8 == 0
        && !f.src.iter().any(|o| matches!(o, gfx10::Operand::Scalar { code, .. } if *code >= EXEC));
    // `v_fmac_f32` and the like add to their destination: it is an operand too. In u16: an operand
    // ending at v255 ends at 256.
    let source = |n: u8| {
        ["mac", "dot"].iter().any(|k| name.contains(k))
            || f.src.iter().any(|o| matches!(*o, gfx10::Operand::Vector { reg, dwords } if (u16::from(reg)..u16::from(reg) + u16::from(dwords)).contains(&u16::from(n))))
    };
    depth > 0
        && db == b
        && st.guards[db][i].is_none()
        && lanewise
        && inst.reads.iter().all(|&(r, x)| match r {
            // The old value of a destination no operand reads: every lane writes it here.
            Reg::V(n) if !source(n) => inst.writes.iter().any(|w| w.0 == r),
            Reg::V(_) => lanes_alike(p, st, defs, split, b, x, depth - 1),
            // Every vector instruction reads EXEC; `lanewise` rules out reading it as data.
            Reg::S(s) if s == EXEC || s == EXEC + 1 => true,
            _ => !split.contains(&x),
        })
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
/// first lane), or scalar ALU and uniform scalar loads (`s_load_*`, `s_buffer_load_*`) on such
/// values. `waterfall` are the first-lane reads a waterfall loop keeps per lane.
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
                let scalar = (matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. })
                    || uniform_smem(inst))
                    && !inst.name().starts_with("s_getreg");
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

/// `p` with each branch on EXEC or VCC (`s_cbranch_execz` and the like) made a compare of the
/// whole mask with 0 (64-bit, or 32-bit in a 32-lane program) and a branch on its SCC.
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
        // The mask's dwords: one in a 32-lane program.
        let dwords = reg..=reg + u8::from(p.wave64);
        let Some(mask) = dwords.map(|r| Some((Reg::S(r), last.read(Reg::S(r))?))).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let scc = Value(next);
        next += 1;
        // s_cmp_eq_u64 / s_cmp_lg_u64 reg, 0 (or _u32); s_cbranch_scc1, the branch's distance kept.
        let op = if p.wave64 { 0x12 } else { 0x06 } + u8::from(!eq);
        let cmp = 0xBF00_8000 | u32::from(op) << 16 | u32::from(reg);
        let branch = 0xBF85_0000 | last.machine.words[0] & 0xFFFF;
        let offset = last.machine.offset;
        let made = |word: u32, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let mut machine = gfx10::decode(&[word, 0xBF81_0000].map(u32::to_le_bytes).concat())
                .ok()?
                .swap_remove(0);
            machine.offset = offset;
            machine.words[0] = word;
            let fields: Fields = machine.fields(p.wave64);
            Some(Inst { machine, fields, reads, writes })
        };
        // The distance decodes from offset 0: made at a distance of 0, then given the branch's.
        let Some(cmp) = made(cmp, mask, vec![(Reg::Scc, scc)]) else { continue };
        let Some(mut br) = made(0xBF85_0000, vec![(Reg::Scc, scc)], vec![]) else { continue };
        br.machine.words[0] = branch;
        br.fields = br.machine.fields(p.wave64);
        block.insts.pop();
        block.insts.extend([cmp, br]);
    }
    q
}

/// Where lockstep LDS takes group barriers, by block and instruction (a barrier goes before the
/// instruction; at the block's length, after its last): around each LDS write, so what one host
/// wave writes is seen by the other's next read, and neither writes over what the other has yet to
/// read. Every thread reaches each one, so they sit outside the guards.
pub(crate) fn lds_barriers(p: &Program) -> crate::structure::Set<(usize, usize)> {
    let mut at = crate::structure::Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let n = inst.name();
            let reads = n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute");
            if matches!(inst.fields, Fields::Ds { .. }) && !reads {
                at.extend([(b, i), (b, i + 1)]);
            }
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

    #[test]
    fn smem_non_loads_are_split_across_group_and_refused_in_lockstep_branches() {
        let cs = crate::native::ComputeIo {
            rsrc2: 1 << 15 | 8 << 1, // 8 user SGPRs (s0..s7)
            threads: [128, 1, 1],
        };
        let run = |smem: &[u32]| {
            let mut w = smem.to_vec();
            w.extend([
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF06_800C, // s_cmp_eq_u32 s12, 0
                0xBF85_0001, // s_cbranch_scc1 +1
                0xBF8A_0000, // s_barrier
                0xBF8A_0000, // s_barrier
                0xBF81_0000, // s_endpgm
            ]);
            let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let fast = crate::ir::build(&code, true, 16).unwrap();
            let q = branches(&fast);
            let st = structure::lockstep(&q).unwrap();
            let once = crate::emit::lower::once_blocks(&q);
            let split = group_split(&q, &st, &cs, &mut OnceAbove::new(&q, &st, &once));
            let scc = q.blocks[0]
                .insts
                .iter()
                .find(|i| i.name() == "s_cmp_eq_u32")
                .and_then(|i| i.write(Reg::Scc))
                .unwrap();
            let group_ok = group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q))[1];
            let branch = split_branch(&q, &st, &[]);
            (split.contains(&scc), group_ok, branch)
        };

        // Uniform SMEM loads (`s_load_dword`, `s_buffer_load_dword`) keep SCC group-uniform and
        // pass `split_branch`.
        assert_eq!(run(&[0xF400_0300, 0xFA00_0000]), (false, true, None));
        assert_eq!(run(&[0xF420_0300, 0xFA00_0000]), (false, true, None));

        // Per-wave, scratch, timer and atomic SMEM (`s_get_waveid_in_workgroup`,
        // `s_scratch_load_dword`, `s_memtime`, `s_buffer_atomic_add ... glc`) differ across waves
        // and host halves: marked split in `group_split` and refused in `split_branch`.
        for words in [
            [0xF4A8_0300u32, 0xFA00_0000], // s_get_waveid_in_workgroup s12
            [0xF414_0300, 0xFA00_0000],    // s_scratch_load_dword s12, s[0:1], 0
            [0xF490_0300, 0xFA00_0000],    // s_memtime s[12:13]
        ] {
            assert_eq!(run(&words), (true, false, Some((0, LANE_SOURCE))));
        }

        // `s_buffer_atomic_add` is not yet built by `ir::build`; verify `group_split` and
        // `split_branch` directly once an IR node carries its decoded `Fields::Smem`.
        let w = [
            0xF420_0300u32,
            0xFA00_0000, // s_buffer_load_dword s12, s[0:3], 0 (placeholder for IR SSA)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF8A_0000, // s_barrier
            0xBF8A_0000, // s_barrier
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fast = crate::ir::build(&code, true, 16).unwrap();
        let mut q = branches(&fast);
        let st = structure::lockstep(&q).unwrap();
        let atomic_bytes: Vec<u8> = [0xF509_0300u32, 0xFA00_0000, 0xBF81_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let machine = gfx10::decode(&atomic_bytes).unwrap().swap_remove(0);
        assert_eq!(machine.name(), Some("s_buffer_atomic_add"));
        q.blocks[0].insts[0].fields = machine.fields(true);
        q.blocks[0].insts[0].machine = machine;
        let scc = q.blocks[0]
            .insts
            .iter()
            .find(|i| i.name() == "s_cmp_eq_u32")
            .and_then(|i| i.write(Reg::Scc))
            .unwrap();
        let once = crate::emit::lower::once_blocks(&q);
        assert!(group_split(&q, &st, &cs, &mut OnceAbove::new(&q, &st, &once)).contains(&scc));
        assert!(!group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q))[1]);
        assert_eq!(split_branch(&q, &st, &[]), Some((0, LANE_SOURCE)));
    }

    /// Whether every block of a 128-thread wave64 group (two console waves) that holds an
    /// `s_barrier` is reached alike by both waves (`group_blocks`), user SGPRs s0 to s7.
    fn barriers_alike(words: &[u32]) -> bool {
        barriers_alike_with(words, false)
    }

    /// [`barriers_alike`], dispatched by thread counts or not ([`Program::thread_counts`]).
    fn barriers_alike_with(words: &[u32], thread_counts: bool) -> bool {
        let cs = crate::native::ComputeIo { rsrc2: 1 << 15 | 8 << 1, threads: [128, 1, 1] };
        let code: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut p = crate::ir::build(&code, true, 16).unwrap();
        p.thread_counts = thread_counts;
        let q = branches(&p);
        let st = structure::lockstep(&q).unwrap();
        let alike = group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q));
        (0..q.blocks.len())
            .filter(|&b| q.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
            .all(|b| alike[b])
    }

    /// #308: a barrier behind `s_cbranch_vccz` on `s_and_b64 vcc, exec, s[6:7]`, `s[6:7]` being
    /// `s_cselect_b64 exec, 0` on a user SGPR's flag (`0452fc2d2e2fc4c3`'s shape, a G-buffer
    /// culler's). Every wave was launched with a lane, so the mask is 0 in all of them or in none:
    /// the waves reach the barrier alike, also with EXEC restored on one arm before (a join of
    /// copies of the launch EXEC). A mask of a compare per lane (lanes below 20: none in the
    /// second wave) or a flag from a first lane read of a lane id is the wave's own: refused.
    #[test]
    fn a_barrier_behind_a_flag_masked_with_the_launch_exec_is_reached_alike() {
        let program = |prefix: &[u32], mask: &[u32]| {
            let mut w = prefix.to_vec();
            w.extend(mask);
            w.extend([
                0x87EA_067E, // s_and_b64 vcc, exec, s[6:7]
                0xBF86_0001, // s_cbranch_vccz +1
                0xBF8A_0000, // s_barrier
                0xBF8A_0000, // s_barrier
                0xBF81_0000, // s_endpgm
            ]);
            w
        };
        let flag: &[u32] = &[0xBF06_8004, 0x8586_807E]; // s_cmp_eq_u32 s4, 0; s_cselect_b64 s[6:7], exec, 0
        let restored: &[u32] = &[
            0xBF06_8005, // s_cmp_eq_u32 s5, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0x7DAA_0080, // v_cmpx_ne_u32 exec, 0, v0
            0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        ];
        assert!(barriers_alike(&program(&[], flag)));
        assert!(barriers_alike(&program(restored, flag)));
        // Dispatched by thread counts, a wave past the count starts with EXEC 0: its mask is 0
        // while the other wave's is not (review of #337, as #335 does).
        assert!(!barriers_alike_with(&program(&[], flag), true));
        // v_cmp_gt_u32 s[6:7], 20, v0
        assert!(!barriers_alike(&program(&[], &[0xD4C4_0006, 0x0202_0094])));
        // v_readfirstlane_b32 s4, v0; s_cmp_eq_u32 s4, 0; s_cselect_b64 s[6:7], exec, 0
        assert!(!barriers_alike(&program(&[0x7E08_0500], flag)));
        // EXEC left reduced on one arm (no restore): its join is no copy of the launch EXEC.
        assert!(!barriers_alike(&program(&[0xBF06_8005, 0xBF85_0001, 0x7DAA_0080], flag)));
    }

    /// #308: a barrier in a scalar loop counted to a first lane read of a VGPR every lane computes
    /// from a user SGPR (`e4a6014f583d79c2`: a count of the constant buffer's, converted to float,
    /// scaled, rounded up and back). Every lane of every wave holds the same number, so every wave
    /// makes the same passes. Computed from the lane id instead, each wave counts to its own: refused.
    #[test]
    fn a_barrier_loop_counted_to_a_first_lane_of_a_value_every_lane_holds_is_reached_alike() {
        let program = |source: u32| {
            vec![
                source,      // v_cvt_f32_u32 v2, s4 | v0
                0x7E04_4502, // v_ceil_f32 v2, v2
                0x7E04_0F02, // v_cvt_u32_f32 v2, v2
                0x7E18_0502, // v_readfirstlane_b32 s12, v2
                0xBE8D_0380, // s_mov_b32 s13, 0
                0xBF8A_0000, // LOOP: s_barrier
                0x808D_810D, // s_add_u32 s13, s13, 1
                0xBF09_0C0D, // s_cmp_ge_u32 s13, s12
                0xBF84_FFFC, // s_cbranch_scc0 LOOP
                0xBF81_0000, // s_endpgm
            ]
        };
        // A loop the unroller could not take: the retry's rules for barriers in loops (#273).
        GROUP_LOOPS.set(true);
        let (same, own) = (barriers_alike(&program(0x7E04_0C04)), barriers_alike(&program(0x7E04_0D00)));
        GROUP_LOOPS.set(false);
        assert!(same);
        assert!(!own);
        // Dispatched by thread counts, a wave past the count writes no lane of the VGPR.
        GROUP_LOOPS.set(true);
        let counted = barriers_alike_with(&program(0x7E04_0C04), true);
        GROUP_LOOPS.set(false);
        assert!(!counted);
        // A swap writes its source's register with the old destination (review of #337): v2 ends
        // up holding v0, each lane's own, so the count is each wave's own.
        let swapped = vec![
            0x7E04_0204, // v_mov_b32 v2, s4
            0x7E00_CB02, // v_swap_b32 v0, v2
            0x7E18_0502, // v_readfirstlane_b32 s12, v2
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xBF8A_0000, // LOOP: s_barrier
            0x808D_810D, // s_add_u32 s13, s13, 1
            0xBF09_0C0D, // s_cmp_ge_u32 s13, s12
            0xBF84_FFFC, // s_cbranch_scc0 LOOP
            0xBF81_0000, // s_endpgm
        ];
        GROUP_LOOPS.set(true);
        let swap = barriers_alike(&swapped);
        GROUP_LOOPS.set(false);
        assert!(!swap, "a swapped-in lane value is accepted as alike");
    }

    /// #308 review of #440: a vector operand ending at the last VGPR (`v255`, `v[254:255]`). Its
    /// exclusive end is 256, past `u8`: it overflowed (a panic in debug builds, 0 in release).
    #[test]
    fn a_barrier_loop_counted_through_the_last_vgpr_is_reached_alike() {
        let program = |copy: [u32; 2]| {
            let mut w = copy.to_vec();
            w.extend([
                0x7E18_0502, // v_readfirstlane_b32 s12, v2
                0xBE8D_0380, // s_mov_b32 s13, 0
                0xBF8A_0000, // LOOP: s_barrier
                0x808D_810D, // s_add_u32 s13, s13, 1
                0xBF09_0C0D, // s_cmp_ge_u32 s13, s12
                0xBF84_FFFC, // s_cbranch_scc0 LOOP
                0xBF81_0000, // s_endpgm
            ]);
            w
        };
        GROUP_LOOPS.set(true);
        // v_mov_b32 v255, s4; v_mov_b32 v2, v255
        let one = barriers_alike(&program([0x7FFE_0204, 0x7E04_03FF]));
        // v_cvt_f64_u32 v[254:255], s4; v_cvt_f32_f64 v2, v[254:255]
        let two = barriers_alike(&program([0x7FFC_2C04, 0x7E04_1FFE]));
        GROUP_LOOPS.set(false);
        assert!(one);
        assert!(two);
    }

    /// #308: the mask a barrier's branch tests is a join, the waves taking its two edges by a first
    /// lane read of the thread id: wave 0 jumps to the join, wave 1 runs `arm` first. Copies of the
    /// launch EXEC on both edges: never 0, taken. A mask that may be 0 on wave 1's edge, be it 0
    /// itself, EXEC anded with a mask that is 0 unless `s4` is, or the EXEC an
    /// `s_and_saveexec_b64` of that mask leaves: wave 1 may skip a barrier wave 0 waits at, refused.
    #[test]
    fn a_barrier_behind_a_join_of_masks_that_may_be_0_in_one_wave_is_refused() {
        let program = |arm: u32, tested: u32| {
            [
                0xBF06_8004, // s_cmp_eq_u32 s4, 0
                0x8588_807E, // s_cselect_b64 s[8:9], exec, 0
                0xBE86_047E, // s_mov_b64 s[6:7], exec
                0x7E0A_0500, // v_readfirstlane_b32 s5, v0
                0xBF06_8005, // s_cmp_eq_u32 s5, 0
                0xBF85_0001, // s_cbranch_scc1 +1
                arm,
                tested,
                0xBF86_0001, // s_cbranch_vccz +1
                0xBF8A_0000, // s_barrier
                0xBF8A_0000, // s_barrier
                0xBF81_0000, // s_endpgm
            ]
        };
        let joined = 0x87EA_067E; // s_and_b64 vcc, exec, s[6:7]
        assert!(barriers_alike(&program(0xBE86_047E, joined)), "s_mov_b64 s[6:7], exec");
        assert!(!barriers_alike(&program(0xBE86_0480, joined)), "s_mov_b64 s[6:7], 0");
        assert!(!barriers_alike(&program(0x8786_087E, joined)), "s_and_b64 s[6:7], exec, s[8:9]");
        // Here the join is EXEC's: s_and_b64 vcc, exec, -1.
        let exec = 0x87EA_C17E;
        assert!(barriers_alike(&program(0xBEFE_0406, exec)), "s_mov_b64 exec, s[6:7]");
        assert!(!barriers_alike(&program(0xBE82_2408, exec)), "s_and_saveexec_b64 s[2:3], s[8:9]");
    }

    /// #308: a barrier loop counted to the first lane of a VGPR some lanes hold another value of.
    /// Lanes below 20 alone write `s4` over the thread id, so wave 1, with none, counts to 64; or
    /// `v_fmac_f32` adds `s4 * s5` to each lane's own number. Refused; the same programs with every
    /// lane on, and with a number every lane holds to add to, are taken.
    #[test]
    fn a_barrier_loop_counted_to_a_first_lane_of_a_value_lanes_keep_their_own_of_is_refused() {
        let alike = |count: &[u32]| {
            let mut w = count.to_vec();
            w.extend([
                0x7E18_0502, // v_readfirstlane_b32 s12, v2
                0xBE8D_0380, // s_mov_b32 s13, 0
                0xBF8A_0000, // LOOP: s_barrier
                0x808D_810D, // s_add_u32 s13, s13, 1
                0xBF09_0C0D, // s_cmp_ge_u32 s13, s12
                0xBF84_FFFC, // s_cbranch_scc0 LOOP
                0xBF81_0000, // s_endpgm
            ]);
            GROUP_LOOPS.set(true);
            let alike = barriers_alike(&w);
            GROUP_LOOPS.set(false);
            alike
        };
        let written = |on: &[u32]| {
            let mut w = vec![0x7E04_0300, 0xBE82_047E]; // v_mov_b32 v2, v0; s_mov_b64 s[2:3], exec
            w.extend(on);
            w.extend([0x7E04_0204, 0xBEFE_0402]); // v_mov_b32 v2, s4; s_mov_b64 exec, s[2:3]
            w
        };
        assert!(alike(&written(&[])));
        assert!(!alike(&written(&[0x7DA8_0094])), "v_cmpx_gt_u32 20, v0");
        // v_mov_b32 v3, s5; `to`; v_fmac_f32 v2, s4, v3; v_cvt_u32_f32 v2, v2
        let added = |to: u32| [0x7E06_0205, to, 0x5604_0604, 0x7E04_0F02];
        assert!(alike(&added(0x7E04_0C04)), "v_cvt_f32_u32 v2, s4");
        assert!(!alike(&added(0x7E04_0D00)), "v_cvt_f32_u32 v2, v0");
    }

    #[test]
    fn lockstep_proves_first_active_lane_branch_nonzero() {
        use crate::structure::Bool;
        const S_ENDPGM: u32 = 0xBF81_0000;
        let exit_when = |words: &[u32], wave64: bool, thread_counts: bool| -> Bool {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut p = crate::ir::build(&code, wave64, 256).unwrap();
            p.thread_counts = thread_counts;
            let q = branches(&p);
            let st = structure::lockstep(&q).unwrap();
            match st.exits[0] {
                LaneExit::Branch { when, .. } => when,
                other => panic!("expected branch exit on B0, got {other:?}"),
            }
        };

        // 1. Positive Wave32 (`s74 = exec_lo; exec_lo = wqm(exec_lo); s10 = s74 & exec_lo;
        //    s11 = ff1(s10); v6 = lane_id; v_cmpx_eq_i32 exec_lo, s11, v6; s_cbranch_execz +1`).
        let w32 = [
            0xBECA_037Eu32, // s_mov_b32 s74, exec_lo
            0xBEFE_097E,    // s_wqm_b32 exec_lo, exec_lo
            0xD765_0006,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
            0x870A_7E4A, // s_and_b32 s10, s74, exec_lo
            0xBE8B_130A, // s_ff1_i32_b32 s11, s10
            0x7D24_0C0B, // v_cmpx_eq_i32 exec_lo, s11, v6
            0xBF88_0001, // s_cbranch_execz +1
            0xBF80_0000, // s_nop 0
            S_ENDPGM,
        ];
        assert_eq!(exit_when(&w32, false, false), Bool::FALSE);

        // 2. Positive Wave32 with `s_cbranch_execnz` (always taken -> `Bool::TRUE`).
        let mut w32_nz = w32;
        w32_nz[7] = 0xBF89_0001; // s_cbranch_execnz +1
        assert_eq!(exit_when(&w32_nz, false, false), Bool::TRUE);

        // 3. Negative Wave32 under `thread_counts = true` (a multi-wave group can launch a wave
        //    with `entry_exec == 0`, so `s_cbranch_execz` must stay a dynamic branch).
        assert_ne!(exit_when(&w32, false, true), Bool::FALSE);

        // 4. Positive Wave64 (`v_mbcnt_lo` + `v_mbcnt_hi`, `s_ff1_i32_b64 exec`, `v_cmpx_eq_i32`).
        let w64 = [
            0xD765_0006u32,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
            0xD766_0006,
            0x0002_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6
            0xBE8B_147E, // s_ff1_i32_b64 s11, exec
            0x7D24_0C0B, // v_cmpx_eq_i32 exec, s11, v6
            0xBF88_0001, // s_cbranch_execz +1
            0xBF80_0000, // s_nop 0
            S_ENDPGM,
        ];
        assert_eq!(exit_when(&w64, true, false), Bool::FALSE);
        assert_ne!(exit_when(&w64, true, true), Bool::FALSE);

        // 5. Negative: `M` does not cover `entry_exec` (compare mask can be 0 -> `ff1 == -1`).
        let non_entry_m = [
            0xD765_0006u32,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
            0x7D84_0080, // v_cmp_eq_u32 vcc_lo, 0, v0 (may be 0)
            0xBE8B_136A, // s_ff1_i32_b32 s11, vcc_lo
            0x7D24_0C0B, // v_cmpx_eq_i32 exec_lo, s11, v6
            0xBF88_0001, // s_cbranch_execz +1
            0xBF80_0000, // s_nop 0
            S_ENDPGM,
        ];
        assert_ne!(exit_when(&non_entry_m, false, false), Bool::FALSE);

        // 6. Negative: `M` (`entry_exec`) is NOT a subset of `e_prev` (narrowed EXEC may omit
        //    `ctz(M)`).
        let narrowed_eprev = [
            0xBECA_037Eu32, // s_mov_b32 s74, exec_lo
            0xD765_0006,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
            0x7DA4_0085, // v_cmpx_eq_u32 exec_lo, 5, v0 (narrowed EXEC, lane 0 off)
            0xBE8B_134A, // s_ff1_i32_b32 s11, s74 (= 0, which is NOT in narrowed EXEC)
            0x7D24_0C0B, // v_cmpx_eq_i32 exec_lo, s11, v6 (-> 0!)
            0xBF88_0001, // s_cbranch_execz +1
            0xBF80_0000, // s_nop 0
            S_ENDPGM,
        ];
        assert_ne!(exit_when(&narrowed_eprev, false, false), Bool::FALSE);

        // 7. Negative: `v_mbcnt_lo` written under narrower EXEC than `e_prev` (lane 0 never wrote
        //    its lane index into `v6`).
        let narrowed_mbcnt = [
            0xBECA_037Eu32, // s_mov_b32 s74, exec_lo
            0x7DA4_0085,    // v_cmpx_eq_u32 exec_lo, 5, v0 (lane 0 off)
            0xD765_0006,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0 (only lane 5 writes v6)
            0xBEFE_034A, // s_mov_b32 exec_lo, s74 (restored EXEC wider than mbcnt's EXEC)
            0xBE8B_137E, // s_ff1_i32_b32 s11, exec_lo
            0x7D24_0C0B, // v_cmpx_eq_i32 exec_lo, s11, v6
            0xBF88_0001, // s_cbranch_execz +1
            0xBF80_0000, // s_nop 0
            S_ENDPGM,
        ];
        assert_ne!(exit_when(&narrowed_mbcnt, false, false), Bool::FALSE);
    }
}
