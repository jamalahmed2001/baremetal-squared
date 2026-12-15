//! A title barrier in a loop that every console wave runs the same number of times: the loop
//! unrolled in the console code, so that each trip's barrier is outside any cycle.
//!
//! A group barrier goes only where every thread arrives exactly once (`lower::once_blocks`), so
//! a compute program of several console waves with an `s_barrier` in a loop is refused. When the
//! loop's exit is a compare of scalars made from constants alone (a counter from 0 to 2, say),
//! every wave of the group makes the same trips and reaches the barrier on each, as on the
//! console. Copied once a trip, with the back branch of each copy dropped, the code does the
//! same, and each copy's barrier is reached once. Only programs refused for their barrier are
//! unrolled, so nothing that translates today changes.

use std::collections::HashMap;

use crate::gfx10::{self, Fields, Flow, Instruction, Operand};
use crate::ir::{self, Exit, Inst, Program, Reg, Value};

/// At most this many trips, and this many words of unrolled code. A group reduction that halves
/// its stride from 512 or 1,024 down to 1 makes 10 or 11 trips (#288).
const MAX_TRIPS: u32 = 16;
const MAX_WORDS: usize = 1 << 14;
const S_NOP: u32 = 0xBF80_0000;

/// `code` with each loop that holds an `s_barrier` and makes a constant number of trips unrolled,
/// or None when there is no such loop.
pub(crate) fn barrier_loops(code: &[u8], wave64: bool, vgprs: u16) -> Option<Vec<u8>> {
    let mut code = code.to_vec();
    let mut changed = false;
    // One loop at a time: an unrolled loop moves the offsets after it.
    for _ in 0..8 {
        let p = ir::build(&code, wave64, vgprs).ok()?;
        let Some(next) = unroll_one(&code, &p) else { break };
        code = next;
        changed = true;
    }
    changed.then_some(code)
}

fn unroll_one(code: &[u8], p: &Program) -> Option<Vec<u8>> {
    let (list, flows) = gfx10::decode_flows(code).ok()?;
    // Code that reads its own address (a far jump, a call) would move with the copies.
    if list.iter().any(|i| matches!(i.name(), Some("s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64" | "s_call_b64"))) {
        return None;
    }
    // The IR's copies of a block (a loop given one entry) share its offset. Inside the loop to
    // unroll they would confuse its counters and its blocks: such a loop is not unrolled (`trips`
    // refuses the ones known so far as well; this keeps it from depending on that). Elsewhere they
    // don't matter: the copies are made of the code, not the IR (#288).
    let mut offsets: Vec<usize> = p.blocks.iter().map(|b| b.offset).collect();
    offsets.sort_unstable();
    let shared: Vec<usize> = offsets.windows(2).filter(|w| w[0] == w[1]).map(|w| w[0]).collect();
    for (b, block) in p.blocks.iter().enumerate() {
        let Exit::Branch { taken, not_taken } = block.exit else { continue };
        let Some(latch) = block.insts.last() else { continue };
        // A back branch on SCC, the loop's last instruction; its fall-through leaves the loop.
        let (lo, at) = (p.blocks[taken].offset, latch.machine.offset);
        let hi = at + 4;
        if lo > at || !matches!(latch.name(), "s_cbranch_scc0" | "s_cbranch_scc1") || p.blocks[not_taken].offset != hi {
            continue;
        }
        let inside = |o: usize| (lo..hi).contains(&o);
        if shared.iter().any(|&o| inside(o)) {
            continue;
        }
        if !p.blocks.iter().any(|x| inside(x.offset) && x.insts.iter().any(|i| i.name() == "s_barrier")) {
            continue;
        }
        // No other way out or back: every other branch inside goes forward, inside.
        let closed = list.iter().zip(&flows).filter(|(i, _)| inside(i.offset) && i.offset != at).all(|(i, f)| match *f {
            Flow::Next => true,
            Flow::Jump(t) | Flow::Branch(t) => t > i.offset && t < hi,
            Flow::Stop => false,
        });
        if !closed {
            continue;
        }
        let Some(trips) = trips(p, lo, hi, b) else { continue };
        return rewrite(code, &list, &flows, lo, hi, at, trips);
    }
    None
}

/// How many times the loop of the code from `lo` to `hi`, whose back branch ends block `latch`,
/// runs: its exit condition worked out trip by trip from constants. None when it is not made of
/// constants and the loop's own counters, or the loop runs more than [`MAX_TRIPS`] times.
fn trips(p: &Program, lo: usize, hi: usize, latch: usize) -> Option<u32> {
    let inside = |b: usize| (lo..hi).contains(&p.blocks[b].offset);
    let defs: HashMap<Value, &Inst> =
        p.blocks.iter().flat_map(|b| &b.insts).flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect();
    // The loop's counters: phis joining an entry from outside with one edge around the loop
    // (value, the entry's arguments, the argument around).
    let mut carried = Vec::new();
    for (_, block) in p.blocks.iter().enumerate().filter(|&(b, _)| inside(b)) {
        for phi in &block.phis {
            let (out, around): (Vec<_>, Vec<_>) =
                block.preds.iter().copied().zip(phi.args.iter().copied()).partition(|&(q, _)| !inside(q));
            if !out.is_empty() && around.len() == 1 {
                carried.push((phi.value, out.iter().map(|o| o.1).collect::<Vec<_>>(), around[0].1));
            }
        }
    }
    let end = p.blocks[latch].insts.last()?;
    let scc = end.read(Reg::Scc)?;
    let back_on = end.name() == "s_cbranch_scc1";
    let mut env = HashMap::new();
    for (v, out, _) in &carried {
        let first: Option<Vec<u32>> = out.iter().map(|&a| eval(a, &defs, &HashMap::new(), 0)).collect();
        if let Some(first) = first
            && first.windows(2).all(|w| w[0] == w[1])
        {
            env.insert(*v, first[0]);
        }
    }
    for n in 1..=MAX_TRIPS {
        if (eval(scc, &defs, &env, 0)? != 0) != back_on {
            return Some(n);
        }
        env = carried.iter().filter_map(|&(v, _, back)| Some((v, eval(back, &defs, &env, 0)?))).collect();
    }
    None
}

/// The number scalar value `v` holds, from constants and the counters' values in `env`, through
/// 32-bit scalar arithmetic and compares. None for anything else (an input, a load, a lane value, a
/// join inside the loop).
fn eval(v: Value, defs: &HashMap<Value, &Inst>, env: &HashMap<Value, u32>, depth: u32) -> Option<u32> {
    if let Some(&x) = env.get(&v) {
        return Some(x);
    }
    let inst = *defs.get(&v).filter(|_| depth < 64)?;
    let Fields::Sop { dst, src, imm } = &inst.fields else { return None };
    let reg = inst.writes.iter().find(|w| w.1 == v)?.0;
    let operand = |o: Option<&Operand>| match o.copied()? {
        Operand::Scalar { code, dwords: 1 } => eval(inst.read(Reg::S(code))?, defs, env, depth + 1),
        Operand::Const(code) => crate::resource::inline(code),
        Operand::Literal(x) => Some(x),
        _ => None,
    };
    let a = || operand(src.first());
    let b = || operand(src.get(1));
    let simm = imm.map(|i| i as i16 as u32);
    let name = inst.name();
    if reg == Reg::Scc {
        let (x, y) = (a()?, b()?);
        let (sx, sy) = (x as i32, y as i32);
        return Some(u32::from(match name {
            "s_cmp_eq_u32" | "s_cmp_eq_i32" => x == y,
            "s_cmp_lg_u32" | "s_cmp_lg_i32" => x != y,
            "s_cmp_gt_u32" => x > y,
            "s_cmp_ge_u32" => x >= y,
            "s_cmp_lt_u32" => x < y,
            "s_cmp_le_u32" => x <= y,
            "s_cmp_gt_i32" => sx > sy,
            "s_cmp_ge_i32" => sx >= sy,
            "s_cmp_lt_i32" => sx < sy,
            "s_cmp_le_i32" => sx <= sy,
            _ => return None,
        }));
    }
    // The destination's own dword (not one of a pair).
    if !matches!(*dst, Some(Operand::Scalar { code, dwords: 1 }) if reg == Reg::S(code)) {
        return None;
    }
    Some(match name {
        "s_mov_b32" => a()?,
        "s_movk_i32" => simm?,
        "s_addk_i32" => operand(dst.as_ref())?.wrapping_add(simm?),
        "s_add_i32" | "s_add_u32" => a()?.wrapping_add(b()?),
        "s_sub_i32" | "s_sub_u32" => a()?.wrapping_sub(b()?),
        "s_mul_i32" => a()?.wrapping_mul(b()?),
        "s_lshl_b32" => a()? << (b()? & 31),
        "s_lshr_b32" => a()? >> (b()? & 31),
        "s_ashr_i32" => ((a()? as i32) >> (b()? & 31)) as u32,
        _ => return None,
    })
}

/// `code` with the loop from `lo` to `hi` copied `trips` times in its place, the back branch at
/// `at` of each copy an `s_nop` (each copy falls into the next; the last one out of the loop), and
/// every branch outside the loop moved to its target's new place.
fn rewrite(code: &[u8], list: &[Instruction], flows: &[Flow], lo: usize, hi: usize, at: usize, trips: u32) -> Option<Vec<u8>> {
    let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
    let body = &words[lo / 4..hi / 4];
    let copies = trips as usize;
    if words.len() + (copies - 1) * body.len() > MAX_WORDS {
        return None;
    }
    let mut out = words[..lo / 4].to_vec();
    for _ in 0..copies {
        let start = out.len();
        out.extend_from_slice(body);
        out[start + (at - lo) / 4] = S_NOP;
    }
    out.extend_from_slice(&words[hi / 4..]);
    // Branches inside a copy keep their distance; those outside, and their targets past the loop,
    // move by the copies added. One into the loop goes to the first copy, where the loop was.
    let shift = (copies - 1) * (hi - lo);
    let moved = |o: usize| if o >= hi { o + shift } else { o };
    for (inst, flow) in list.iter().zip(flows) {
        let (Flow::Jump(t) | Flow::Branch(t)) = *flow else { continue };
        if (lo..hi).contains(&inst.offset) {
            continue;
        }
        let (from, to) = (moved(inst.offset), moved(t));
        let delta = i16::try_from((to as i64 - from as i64 - 4) / 4).ok()?;
        out[from / 4] = out[from / 4] & 0xFFFF_0000 | u32::from(delta as u16);
    }
    Some(out.iter().flat_map(|w| w.to_le_bytes()).collect())
}
