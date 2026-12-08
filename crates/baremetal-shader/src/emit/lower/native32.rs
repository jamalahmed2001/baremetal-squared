//! `BAREMETAL_SHADER_OPT` bit 262144 (#745, C3.1): a wave64 compute program proven not to need
//! 64-lane waves runs as 32-lane host waves, each a wave of its own, on the per-lane path.
//!
//! The usual path gives the console's 64 lanes to two host waves and joins them through
//! group-shared memory and group barriers where lanes meet (`halves.rs`, `console.rs`). A
//! program needs none of that when nothing it does depends on which 64 lanes form a wave.
//! [`refusal`] proves this from the code before lowering:
//!
//! - no instruction reads other lanes or a lane mask as a number ([`super::reads_console_lanes`]),
//!   and no whole-wave section;
//! - no branch on VCC, and no branch on an SCC made from a lane mask: "any lane of the wave" can
//!   differ between the two halves (a branch on EXEC is per lane);
//! - nothing the console does once a wave (scalar memory writes and atomics, GWS, ordered
//!   counts, messages, hardware registers) and no read of the group info (wave index, wave
//!   count);
//! - no LDS passed between lanes of one console wave without a title barrier (the split-wave
//!   barriers the lowering would add are none), and title barriers only where every thread
//!   arrives once.
//!
//! While lowering, a `v_readfirstlane_b32` must read a value the same in both halves or a
//! waterfall loop's own lane (`Lower::split_first_lane`), and a scalar joined where lanes part
//! must bring one value ([`super::SCALAR_LANE_JOIN`]); otherwise the program takes the usual
//! path. Lane ids stay the console's.

use super::{Flow, KeptOutputs, Lowered, Parts, Why, lower_program_with, reads_console_lanes};
use crate::ir::{EXEC, Reg, VCC, Value};
use crate::native::{HwStage, StageIo};
use crate::structure::{Atom, Set};

/// `parts` lowered as 32-lane waves when the bit is on and the program is proven; `None`: the
/// usual path.
pub(super) fn lower(
    parts: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: crate::emit::Options,
) -> Option<Lowered> {
    if !super::shader_opt::on(super::shader_opt::NATIVE_WAVE32) {
        return None;
    }
    let why = refusal(parts);
    let lowered = match why {
        None => lower_program_with(parts, guessed, Flow::Native32, keep, options).map(Some),
        Some(_) => Ok(None),
    };
    // With `BAREMETAL_TRACE_CONSOLE_FLOW`: one line a program, for counting a corpus.
    if baremetal_core::switches::TRACE_CONSOLE_FLOW.on() {
        match (&why, &lowered) {
            (Some(why), _) => eprintln!("native wave32: not proven: {why}"),
            (None, Ok(_)) => eprintln!("native wave32: lowered"),
            (None, Err(e)) => eprintln!("native wave32: refused while lowering: {e}"),
        }
    }
    lowered.ok().flatten()
}

/// Why `x` may need 64-lane waves; `None` when it is proven not to (module notes).
pub(crate) fn refusal(x: &Parts) -> Option<Why> {
    let StageIo::Cs(cs) = &x.native.io else {
        return Some("not compute");
    };
    let lanes = cs.threads.iter().product::<u32>();
    if x.native.stage != HwStage::Cs
        || !x.native.wave64
        || !x.wave32_host
        || x.st.lockstep
        || lanes <= 32
    {
        return Some("not a wave64 group wider than a host wave");
    }
    if reads_console_lanes(x, cs) || crate::emit::wave::has_sections(x.p) {
        return Some("reads other lanes or a lane mask as a number");
    }
    let p = x.p;
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let once_a_wave = |n: &str| {
        [
            "s_store",
            "s_buffer_store",
            "s_scratch_store",
            "s_atomic",
            "s_buffer_atomic",
            "ds_gws",
            "ds_ordered",
        ]
        .iter()
        .any(|k| n.starts_with(k))
            || matches!(
                n,
                "s_sendmsg"
                    | "s_sendmsghalt"
                    | "s_getreg_b32"
                    | "s_setreg_b32"
                    | "s_setreg_imm32_b32"
            )
    };
    if insts().any(|i| once_a_wave(i.name())) {
        return Some("a scalar memory write, message or hardware register: once a wave");
    }
    if x.io
        .inputs
        .iter()
        .any(|(_, i)| matches!(i, crate::io::Input::GroupInfo))
    {
        return Some("reads the group info (wave index or count)");
    }
    // Branches: per lane, or on an SCC no lane mask made.
    let mask = |v| {
        x.st.masks.contains_key(&v) || x.st.highs.contains_key(&v) || x.st.other.contains_key(&v)
    };
    let scc_def = |v| insts().find(|i| i.writes.iter().any(|&(r, w)| r == Reg::Scc && w == v));
    for (b, block) in p.blocks.iter().enumerate() {
        if block
            .insts
            .last()
            .is_some_and(|i| i.name().starts_with("s_cbranch_vcc"))
        {
            return Some("a branch on VCC");
        }
        let crate::structure::LaneExit::Branch { when, .. } = x.st.exits[b] else {
            continue;
        };
        for atom in x.st.bools.support(when) {
            let Atom::Uniform(v) = atom else { continue };
            let from_mask = scc_def(v).is_none_or(|i| {
                i.reads.iter().any(|&(r, w)| {
                    matches!(r, Reg::S(c) if (EXEC..=EXEC + 1).contains(&c) || (VCC..=VCC + 1).contains(&c))
                        || mask(w)
                })
            });
            if from_mask {
                return Some("a branch on an SCC made from a lane mask");
            }
        }
    }
    // A scalar made in a loop lanes leave at different passes and read after it: the console's
    // wave holds its last pass's, each 32-lane wave its own last pass's.
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (n, b) in crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .enumerate()
    {
        rpo[b] = n;
    }
    for body in super::lane_loops(p, x.st, &rpo) {
        let made: Set<Value> = body
            .iter()
            .flat_map(|&b| {
                let k = &p.blocks[b];
                k.insts
                    .iter()
                    .flat_map(|i| i.writes.iter().copied())
                    .chain(k.phis.iter().map(|ph| (ph.reg, ph.value)))
            })
            .filter(|&(r, v)| matches!(r, Reg::S(_)) && !mask(v))
            .map(|(_, v)| v)
            .collect();
        let read_after = (0..p.blocks.len()).filter(|b| !body.contains(b)).any(|b| {
            let k = &p.blocks[b];
            k.insts
                .iter()
                .flat_map(|i| i.reads.iter().map(|r| r.1))
                .chain(k.phis.iter().flat_map(|ph| ph.args.iter().copied()))
                .any(|v| made.contains(&v))
        });
        if read_after {
            return Some("a scalar made in a loop lanes leave at different passes, read after it");
        }
    }
    // Title barriers where every thread arrives once; LDS no wave passes between its lanes.
    let mut once = super::once_blocks(p);
    for (o, at_barrier) in once.iter_mut().zip(super::barrier_blocks(p, x.st, cs)) {
        *o |= at_barrier;
    }
    if p.blocks
        .iter()
        .enumerate()
        .any(|(b, k)| !once[b] && k.insts.iter().any(|i| i.name() == "s_barrier"))
    {
        return Some("a title barrier not every thread reaches once");
    }
    if cs.lds_bytes() > 0 {
        let uniform = if lanes <= 64 {
            super::wave_blocks(p, x.st)
        } else {
            once
        };
        if super::split_wave_barriers_in(p, &uniform).is_none_or(|b| !b.is_empty()) {
            return Some("LDS passed between lanes of one console wave");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::emit::Options;
    use crate::emit::console_tests::lower_body_options;

    /// `v_mov_b32 v5, s8` (the group's offset), then `first` writing `s9`, then
    /// `v_add_nc_u32 v2, s9, v0`: the value stored.
    fn console_flow(first: u32, native_wave32: bool) -> bool {
        let body = [0x7E0A_0208, first, 0x4A04_0009];
        let options = Options {
            wave32_host: true,
            ..Default::default()
        };
        let prev = super::super::SHADER_OPT_BITS.replace(Some(if native_wave32 {
            super::super::shader_opt::NATIVE_WAVE32
        } else {
            0
        }));
        let out = lower_body_options(&body, 64, 0, options)
            .expect("lowers")
            .console_flow;
        super::super::SHADER_OPT_BITS.set(prev);
        out
    }

    #[test]
    fn a_first_lane_read_of_a_group_uniform_value_leaves_the_console_flow() {
        // `v_readfirstlane_b32 s9, v5`.
        assert!(console_flow(0x7E12_0505, false));
        assert!(!console_flow(0x7E12_0505, true));
    }

    #[test]
    fn a_first_lane_read_of_each_lanes_own_value_keeps_the_console_flow() {
        // `v_readfirstlane_b32 s9, v0`: lane 0's id, lane 32's in the upper 32-lane wave.
        assert!(console_flow(0x7E12_0500, true));
    }
}
