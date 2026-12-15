//! Code discovery beyond `.pdata`. x64 compilers emit unwind info only for
//! functions that need it, so leaf functions (no stack use, no calls) are
//! missing from `.pdata`; on the title that is ~105k extra function starts.
//! Seeds: exports, entry, TLS callbacks, DIR64 relocation targets (vtables,
//! function-pointer tables) and direct call / tail-jump targets, iterated to a
//! fixpoint. Gap-function extents come from a linear walk that stops at the
//! first terminator past every forward branch.

use std::collections::BTreeSet;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind};

use crate::image::{Func, Image};

fn covering(sorted: &[Func], rva: u32) -> bool {
    let i = sorted.partition_point(|f| f.begin <= rva);
    i > 0 && rva < sorted[i - 1].end
}

fn section_end(img: &Image, rva: u32) -> u32 {
    img.section_of(rva)
        .map_or(rva, |s| s.rva + s.virtual_size.min(s.file_size.max(1)))
}

/// Walks from `start` (not past `limit`) and returns the end of the function and
/// the direct branch/call targets seen.
fn walk(img: &Image, start: u32, limit: u32) -> (u32, Vec<u32>) {
    walk_to(img, start, limit, start)
}

/// [`walk`] that does not stop before `reach` (the farthest case of a jump table found in the code walked so far).
fn walk_to(img: &Image, start: u32, limit: u32, reach: u32) -> (u32, Vec<u32>) {
    let base = img.info.image_base;
    let Some(code) = img.bytes(start, (limit - start) as usize) else {
        return (start, vec![]);
    };
    let mut dec = Decoder::with_ip(64, code, base + start as u64, DecoderOptions::NONE);
    let mut max_fwd = reach;
    let mut targets = vec![];
    let mut end = start;
    while dec.can_decode() {
        let i = dec.decode();
        if i.is_invalid() {
            break;
        }
        end = (i.next_ip() - base) as u32;
        let direct = matches!(i.op0_kind(), OpKind::NearBranch64);
        // `lea reg, [rip + f]`: the address of code taken as a value, a callback or a pointer in a table built at run
        // time. A leaf function (no `.pdata`) that is only reached this way has no other seed. Targets inside the
        // function being walked are its own labels; those inside a function with `.pdata` are dropped by the caller.
        if i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand() {
            let t = i.ip_rel_memory_address().wrapping_sub(base);
            if t < u32::MAX as u64 && !(t as u32 >= start && (t as u32) < limit) {
                targets.push(t as u32);
            }
        }
        match i.flow_control() {
            FlowControl::Call if direct => targets.push((i.near_branch_target() - base) as u32),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch if direct => {
                let t = (i.near_branch_target() - base) as u32;
                if t > start && t < limit {
                    max_fwd = max_fwd.max(t);
                } else {
                    targets.push(t);
                }
            }
            _ => {}
        }
        let terminal = matches!(
            i.flow_control(),
            FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
        ) || matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Ud2);
        if terminal && end > max_fwd {
            break;
        }
    }
    (end, targets)
}

/// The direct call, jump and branch targets and the executable `lea [rip + x]` addresses of every instruction in
/// `[begin, end)`, decoded in a line from `begin` (an undecodable byte is stepped over). x64 MSVC keeps jump tables
/// in `.rdata`, so a function's extent is code.
pub(crate) fn sweep(img: &Image, begin: u32, end: u32) -> Vec<u32> {
    let base = img.info.image_base;
    let Some(code) = img.bytes(begin, (end - begin) as usize) else {
        return vec![];
    };
    let mut dec = Decoder::with_ip(64, code, base + begin as u64, DecoderOptions::NONE);
    let mut targets = vec![];
    while dec.can_decode() {
        let i = dec.decode();
        if i.is_invalid() {
            continue;
        }
        if i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand() {
            let t = i.ip_rel_memory_address().wrapping_sub(base);
            if t < u32::MAX as u64 && img.is_exec(t as u32) {
                targets.push(t as u32);
            }
        }
        if matches!(i.op0_kind(), OpKind::NearBranch64)
            && matches!(
                i.flow_control(),
                FlowControl::Call | FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            )
        {
            targets.push((i.near_branch_target() - base) as u32);
        }
    }
    targets
}

/// Direct branch and call targets that leave the function they are in, as its final extent has it, and land in
/// no function, sorted: starts the discovery walk took for labels of a function whose extent was not cut yet (a
/// thunk's `jmp` to code past the padding, before the next start was known). The lifted code reaches them through
/// the dispatcher, which has nothing there. The second list is such targets inside another function (a jump into
/// the middle of it), for the record: a start there is not taken as a seed.
pub fn escaping_targets(img: &Image, funcs: &[Func]) -> (Vec<u32>, Vec<u32>) {
    let mut sorted: Vec<Func> = funcs.to_vec();
    sorted.sort_by_key(|f| f.begin);
    let starts: BTreeSet<u32> = sorted.iter().map(|f| f.begin).collect();
    let (mut free, mut inside) = (BTreeSet::new(), BTreeSet::new());
    for f in &sorted {
        // Every instruction of the extent, not only the ones a walk from the start reaches: the cases of a switch
        // (reached through its table) hold tail calls of their own, and the discovery walk stops at the `jmp reg`.
        for t in sweep(img, f.begin, f.end) {
            if !img.is_exec(t) || starts.contains(&t) || (t >= f.begin && t < f.end) {
                continue;
            }
            if covering(&sorted, t) {
                inside.insert(t);
            } else {
                free.insert(t);
            }
        }
    }
    (free.into_iter().collect(), inside.into_iter().collect())
}

/// Whether code can start at `t`: its first instruction decodes and is not `add [rax], al` (the bytes `00 00`, zeros).
pub(crate) fn plausible_start(img: &Image, t: u32) -> bool {
    let Some(b) = img.bytes(t, 15.min(section_end(img, t).saturating_sub(t) as usize)) else { return false };
    if b.starts_with(&[0, 0]) {
        return false;
    }
    !Decoder::with_ip(64, b, 0, DecoderOptions::NONE).decode().is_invalid()
}

/// Function starts past padding: in each gap between `extents` (sorted begin/end pairs) in an executable section,
/// the 16-byte aligned addresses after `int3`/`nop` padding (or right at the end of the extent before) whose linear
/// decode reaches a `ret`/`jmp` with no invalid byte or `int3` first. A function only named at run time (base plus an
/// offset from a data file, as the script VM's native calls) has no other seed; a false start nothing jumps to costs
/// only its C.
pub fn padding_starts(img: &Image, extents: &[(u32, u32)]) -> Vec<u32> {
    let mut out = vec![];
    for (k, &(_, mut p)) in extents.iter().enumerate() {
        if !img.is_exec(p) {
            continue;
        }
        let gap_end = extents.get(k + 1).map_or(u32::MAX, |e| e.0).min(section_end(img, p));
        while p < gap_end {
            // Skip padding (`int3`, one-byte and long `nop`).
            let Some(b) = img.bytes(p, (gap_end - p).min(15) as usize) else { break };
            let i = Decoder::with_ip(64, b, 0, DecoderOptions::NONE).decode();
            if !i.is_invalid() && matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Nop) {
                p += i.len() as u32;
                continue;
            }
            if p % 16 != 0 || !plausible_start(img, p) {
                break;
            }
            match clean_end(img, p, gap_end) {
                Some(end) => {
                    out.push(p);
                    p = end;
                }
                None => break,
            }
        }
    }
    out
}

/// The end of the [`walk`] from `t` when every instruction on the way decodes, none is `int3`, and the last is a
/// `ret` or `jmp`.
fn clean_end(img: &Image, t: u32, limit: u32) -> Option<u32> {
    let (end, _) = walk(img, t, limit);
    let code = img.bytes(t, (end - t) as usize)?;
    let mut last = None;
    for i in Decoder::with_ip(64, code, img.info.image_base + t as u64, DecoderOptions::NONE) {
        if i.is_invalid() || i.mnemonic() == Mnemonic::Int3 {
            return None;
        }
        last = Some(i.flow_control());
    }
    matches!(last, Some(FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch)).then_some(end)
}

/// All functions: `.pdata` entries plus discovered leaf functions and thunks.
pub fn discover(img: &Image) -> anyhow::Result<Vec<Func>> {
    discover_with(img, &[])
}

/// [`discover`] with more function starts the caller knows of (targets a run found that no static pass can: pointers
/// kept as image-relative offsets, say).
pub fn discover_with(img: &Image, extra: &[u32]) -> anyhow::Result<Vec<Func>> {
    let mut known = img.functions()?;
    let pdata_n = known.len();
    // Targets of pdata functions: every instruction must be scanned once.
    let mut pending: Vec<u32> = vec![];
    for e in &img.info.exports {
        pending.extend(e.rva);
    }
    pending.push(img.info.entry_rva);
    pending.extend(extra);
    if let Some(t) = &img.info.tls {
        pending.extend(&t.callback_rvas);
    }
    // Pointers and branch targets also land in data kept in an executable section (constants and tables of a DLL
    // with merged sections, junk decoded from them): such a start is no function.
    let plausible = |t: &u32| plausible_start(img, *t);
    for r in img.dir64_relocs() {
        if let Some(b) = img.bytes(r, 8) {
            let t = u64::from_le_bytes(b.try_into().unwrap()).wrapping_sub(img.info.image_base);
            if t <= u32::MAX as u64 && plausible(&(t as u32)) {
                pending.push(t as u32);
            }
        }
    }
    for f in known.iter().take(pdata_n) {
        pending.extend(img.handler_seeds(f));
        pending.extend(walk(img, f.begin, f.end).1.into_iter().filter(plausible));
    }
    let mut starts: BTreeSet<u32> = BTreeSet::new();
    let mut gap: Vec<u32> = vec![];
    while let Some(t) = pending.pop() {
        if !img.is_exec(t) || covering(&known, t) || !starts.insert(t) {
            continue;
        }
        let limit = starts
            .range(t + 1..)
            .next()
            .copied()
            .unwrap_or(u32::MAX)
            .min(section_end(img, t));
        let next_known = known[known.partition_point(|f| f.begin <= t)..]
            .first()
            .map_or(u32::MAX, |f| f.begin);
        let (_, targets) = walk(img, t, limit.min(next_known));
        pending.extend(targets.into_iter().filter(plausible));
        gap.push(t);
    }
    // Final extents with every start known.
    let all: BTreeSet<u32> = known
        .iter()
        .map(|f| f.begin)
        .chain(gap.iter().copied())
        .collect();
    for &t in &gap {
        let next = all.range(t + 1..).next().copied().unwrap_or(u32::MAX);
        let t0 = t;
        let limit = next.min(section_end(img, t));
        let (mut end, _) = walk(img, t, limit);
        // A switch's cases can lie past an `int3` or `ret` the walk took for the end: extend over the farthest case
        // of any jump table the code walked so far reads.
        for _ in 0..8 {
            if end <= t {
                break;
            }
            let part = Func { begin: t, end, unwind: 0, chained: false };
            let wide = Func { begin: t, end: limit, unwind: 0, chained: false };
            let (ins, _) = crate::analyze::decode_function(img, &part);
            let far = crate::analyze::find_jump_tables(img, &wide, &ins)
                .iter()
                .flat_map(|j| j.targets.iter().copied())
                .filter(|&t| t >= t0 && t < limit)
                .max();
            match far {
                Some(m) if m >= end => end = walk_to(img, t, limit, m + 1).0,
                _ => break,
            }
        }
        if end > t {
            known.push(Func {
                begin: t,
                end,
                unwind: 0,
                chained: false,
            });
        }
    }
    known.sort_by_key(|f| f.begin);
    // A DLL's `.pdata` can list the same entry several times (identical copies): one function each.
    known.dedup_by_key(|f| f.begin);
    Ok(known)
}
