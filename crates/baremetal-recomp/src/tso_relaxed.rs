//! BAREMETAL_LIFT_TSO=relaxed (#745, L4): fence 128-bit shared accesses only where x86 ordering is observable.
//!
//! Under `-DRT_TSO` a shared 128-bit access has no LDAR/STLR form: `o_ld128` puts `dmb ishld` after the load and
//! `o_st128` puts `dmb ish` before the store, one barrier per access. Here a 128-bit access is plain
//! (`rld128`/`rst128`), and a forward pass over the function adds a barrier only where TSO needs one that the scalar
//! acquire loads and release stores do not give:
//!
//! - a vector load (VL), then a scalar acquire load (SL), an atomic, a call or a return: `RT_FENCE_LD`
//!   (`dmb ishld`). The seqlock reader: the data as vectors, then the sequence number again.
//! - a scalar release store (SS), then a vector store (VS): `RT_FENCE_ST` (`dmb ishst`). The seqlock writer.
//!
//! SL→VL, SL→VS, VL→SS and VS→SS are ordered by the acquire or the release. Not kept: the order of two vector
//! accesses. An instruction that also makes a scalar shared access keeps the ordered 128-bit form. Entries the
//! pass cannot follow (jump-table targets, landing pads, resume points, inner entries) start with both pending; the
//! function's entry and a call's return have a store pending (the caller or callee may have made one).
use std::collections::HashMap;

use iced_x86::{FlowControl as FC, Instruction, Mnemonic as M, OpKind};

/// What may still be reordered: a plain vector load not yet ordered before later loads (`vl`), and a release store
/// not yet ordered before later plain stores (`ss`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Pend {
    vl: bool,
    ss: bool,
}

const fn pend(vl: bool, ss: bool) -> Pend {
    Pend { vl, ss }
}

/// One instruction's shared accesses, and whether it reaches guest memory some other way (`other`: an atomic, a
/// string instruction, a helper that takes the address), leaves the function (`exit`) or is only a full barrier.
#[derive(Default, Debug)]
struct Class {
    vl: bool,
    vs: bool,
    sl: bool,
    ss: bool,
    other: bool,
    exit: bool,
    fence: bool,
}

const SCALAR: [&str; 16] = [
    "sld8", "sst8", "sld16", "sld32", "sld64", "sst16", "sst32", "sst64", "sldf", "sldg", "sstf", "sstg", "sldx8",
    "sldx16", "sldx32", "sldx64",
];

/// The accesses and effects named in one instruction's C text.
fn scan(text: &str) -> Class {
    let mut c = Class::default();
    let b = text.as_bytes();
    let ident = |x: u8| x.is_ascii_alphanumeric() || x == b'_';
    let mut k = 0;
    while k < b.len() {
        if !ident(b[k]) || (k > 0 && ident(b[k - 1])) {
            k += 1;
            continue;
        }
        let e = k + b[k..].iter().take_while(|&&x| ident(x)).count();
        let (w, called) = (&text[k..e], text[e..].starts_with('('));
        match w {
            "sld128" if called => c.vl = true,
            "sst128" if called => c.vs = true,
            _ if called && SCALAR.contains(&w) => *(if w.starts_with("sld") { &mut c.sl } else { &mut c.ss }) = true,
            "__atomic_thread_fence" => c.fence = true,
            _ if w.starts_with("__atomic") || w.starts_with("__sync") => c.other = true,
            "return" | "rt_dispatch" => c.exit = true,
            _ if w.contains("SPILL") => c.exit = true,
            _ => {}
        }
        k = e;
    }
    c
}

/// [`scan`], plus what the instruction says: `shared` is set for a memory operand that is not thread-local.
fn classify(i: &Instruction, text: &str, shared: bool) -> Class {
    let mut c = scan(text);
    c.exit |= matches!(i.flow_control(), FC::Call | FC::IndirectCall | FC::Return | FC::IndirectBranch | FC::Interrupt);
    let prefixed = i.has_lock_prefix() || i.has_rep_prefix() || i.has_repe_prefix() || i.has_repne_prefix();
    let atomic = matches!(i.mnemonic(), M::Xchg | M::Xadd | M::Cmpxchg | M::Cmpxchg8b | M::Cmpxchg16b);
    // A shared operand without accessors is a helper's (the masked moves); address arithmetic touches nothing.
    let helper = !(c.vl || c.vs || c.sl || c.ss) && !matches!(i.mnemonic(), M::Lea | M::Nop);
    c.other |= i.is_string_instruction() || prefixed || (shared && (atomic || helper));
    c
}

/// Whether the instruction's 128-bit accesses become plain.
fn relaxable(c: &Class) -> bool {
    (c.vl || c.vs) && !(c.sl || c.ss || c.other || c.exit)
}

/// An ordered access that is not plain and acts as (or after) an acquire.
fn acquires(c: &Class) -> bool {
    !relaxable(c) && (c.sl || c.other || c.exit || c.vl)
}

/// One instruction's effect: the barrier before it and the state after.
fn step(c: &Class, p: Pend) -> (Option<&'static str>, Pend) {
    if c.fence && !(c.vl || c.vs || c.sl || c.ss || c.other || c.exit) {
        return (None, Pend::default());
    }
    if relaxable(c) {
        let st = c.vs && p.ss;
        return (st.then_some("RT_FENCE_ST();"), pend(p.vl || c.vl, p.ss && !c.vs));
    }
    let a = acquires(c);
    let out = pend(p.vl && !a, p.ss || c.ss || c.other || c.exit);
    ((p.vl && a).then_some("RT_FENCE_LD();"), out)
}

fn mask(p: Pend, m: Pend) -> Pend {
    pend(p.vl && !m.vl, p.ss && !m.ss)
}

/// The barriers that clear `p & m`.
fn flush(r: &mut String, p: Pend, m: Pend) {
    if p.vl && m.vl {
        r.push_str("RT_FENCE_LD();");
    }
    if p.ss && m.ss {
        r.push_str("RT_FENCE_ST();");
    }
}

/// Rewrites the lifted body `o` of a function. `spans[k]` is the text of `ins[k]` (without the fault-recording
/// prefix of a function with landing pads) and whether it has a shared memory operand; `start` is the function's
/// entry and `unknown` the entries the pass cannot follow. Text outside the spans is kept.
///
/// A loop (from a target of a backward branch to the last such branch) whose body would fence an order that is
/// pending at its entry gets the barrier on the edges into it instead: after the instruction that falls into the
/// header, or before a forward branch to it. It then runs once per entry, not once per iteration.
pub fn relax(o: &str, ins: &[Instruction], spans: &[(usize, usize, bool)], start: u64, unknown: &[u64]) -> String {
    let n = spans.len().min(ins.len());
    let at: HashMap<u64, usize> = ins[..n].iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let classes: Vec<Class> = (0..n).map(|k| classify(&ins[k], &o[spans[k].0..spans[k].1], spans[k].2)).collect();
    let mut inp = vec![Pend::default(); n];
    let mut done = vec![false; n];
    let mut work = vec![];
    for (va, p) in std::iter::once((start, pend(false, true))).chain(unknown.iter().map(|&u| (u, pend(true, true)))) {
        if let Some(&k) = at.get(&va) {
            inp[k] = pend(inp[k].vl || p.vl, inp[k].ss || p.ss);
            work.push(k);
        }
    }
    // Branch targets inside the function, fall-through to the next instruction, falling off into other code.
    let mut target = vec![None; n];
    let (mut falls, mut fall_off) = (vec![false; n], vec![false; n]);
    for (k, i) in ins[..n].iter().enumerate() {
        let fc = i.flow_control();
        if matches!(fc, FC::ConditionalBranch | FC::UnconditionalBranch) && i.op0_kind() == OpKind::NearBranch64 {
            target[k] = at.get(&i.near_branch_target()).copied();
        }
        if !matches!(fc, FC::UnconditionalBranch | FC::Return | FC::IndirectBranch) {
            falls[k] = k + 1 < n && ins[k + 1].ip() == i.next_ip();
            fall_off[k] = !falls[k];
        }
    }
    let mut loop_end: HashMap<usize, usize> = HashMap::new();
    for (k, t) in target.iter().enumerate() {
        if let Some(t) = t.filter(|&t| t <= k) {
            let e = loop_end.entry(t).or_insert(k);
            *e = (*e).max(k);
        }
    }
    let (mut acq, mut vst) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for (k, c) in classes.iter().enumerate() {
        acq[k + 1] = acq[k] + usize::from(acquires(c));
        vst[k + 1] = vst[k] + usize::from(relaxable(c) && c.vs);
    }
    let entry = |from: usize, h: usize| match loop_end.get(&h) {
        Some(&e) if !(h..=e).contains(&from) => pend(acq[e + 1] > acq[h], vst[e + 1] > vst[h]),
        _ => Pend::default(),
    };
    let pre: Vec<Pend> = (0..n).map(|k| target[k].map_or(Pend::default(), |t| entry(k, t))).collect();
    let post: Vec<Pend> = (0..n).map(|k| if falls[k] { entry(k, k + 1) } else { Pend::default() }).collect();
    let mut out = vec![Pend::default(); n];
    while let Some(k) = work.pop() {
        let o2 = step(&classes[k], mask(inp[k], pre[k])).1;
        if done[k] && o2 == out[k] {
            continue;
        }
        (done[k], out[k]) = (true, o2);
        let edges = target[k].map(|t| (t, o2)).into_iter().chain(falls[k].then(|| (k + 1, mask(o2, post[k]))));
        for (s, p) in edges {
            let joined = pend(inp[s].vl || p.vl, inp[s].ss || p.ss);
            if joined != inp[s] || !done[s] {
                inp[s] = joined;
                work.push(s);
            }
        }
    }
    let mut r = String::with_capacity(o.len() + o.len() / 32);
    let mut pos = 0;
    for (k, c) in classes.iter().enumerate() {
        let (s, e, _) = spans[k];
        r.push_str(&o[pos..s]);
        flush(&mut r, inp[k], pre[k]);
        let (fence, after) = step(c, mask(inp[k], pre[k]));
        r.push_str(fence.unwrap_or(""));
        if relaxable(c) {
            r.push_str(&o[s..e].replace("sld128(", "rld128(").replace("sst128(", "rst128("));
        } else {
            r.push_str(&o[s..e]);
        }
        flush(&mut r, after, pend(fall_off[k] || post[k].vl, post[k].ss));
        pos = e;
    }
    r.push_str(&o[pos..]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fences_only_the_seqlock_orders() {
        let (vl, vs) = (scan("x0 = sld128((u8*)r1);"), scan("sst128((u8*)r1, x0);"));
        let (sl, ss) = (scan("r0 = sld32((u8*)r2);"), scan("sst32((u8*)r2, r0);"));
        let clean = Pend::default();
        // VL then SL: a load barrier. VL then SS: the release store orders it.
        let (f, p) = step(&vl, clean);
        assert!(f.is_none() && relaxable(&vl));
        assert_eq!(step(&sl, p).0, Some("RT_FENCE_LD();"));
        assert_eq!(step(&ss, p).0, None);
        // SS then VS: a store barrier, once.
        let (f, p) = step(&vs, step(&ss, clean).1);
        assert_eq!(f, Some("RT_FENCE_ST();"));
        assert_eq!(step(&vs, p).0, None);
        // SL then VL: nothing. A scalar access in the same instruction keeps the ordered 128-bit form.
        assert_eq!(step(&vl, step(&sl, clean).1).0, None);
        assert!(!relaxable(&scan("x0 = sld128((u8*)r1); r0 = sld32((u8*)r2);")));
    }
}
