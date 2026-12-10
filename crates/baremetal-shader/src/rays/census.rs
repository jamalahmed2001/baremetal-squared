//! Which of a program's node tests the ray-query lift takes, and why it
//! leaves the others: what is known of a site before it is lowered (the
//! instruction's form and the stage). The VRT1 lowering adds a run-time
//! stub check so a non-`VRT1` structure still falls back to the console
//! software node test.

use crate::gfx10::{Fields, Operand};
use crate::ir::Program;
use crate::native::HwStage;
use crate::resource::Site;

/// A node test the lift takes, or why not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Lift,
    Refuse(&'static str),
}

pub const NOT_COMPUTE: &str = "a node test outside a compute program";
pub const OPERANDS: &str =
    "a node test not of 12 (64-bit) or 11 (32-bit) address VGPRs, a 4-dword result, 128-bit descriptor";
pub const NARROW: &str =
    "a node test with 16-bit operands, a partial result or texture fault flags";

/// Each node test of `p`, with the machine offset of its instruction.
pub fn sites(p: &Program, stage: HwStage) -> Vec<(Site, usize, Verdict)> {
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name().starts_with("image_bvh") {
                out.push(((b, i), inst.machine.offset, verdict(p, stage, (b, i))));
            }
        }
    }
    out
}

/// Whether the node test at `site` is of the 32-bit form, the
/// wave-coherent ("Shared") family's.
pub fn shared(p: &Program, site: Site) -> bool {
    p.blocks[site.0].insts[site.1].name() == "image_bvh_intersect_ray"
}

/// Whether the lift takes the node test at `site` ([`Verdict`]).
pub fn verdict(p: &Program, stage: HwStage, site: Site) -> Verdict {
    let inst = &p.blocks[site.0].insts[site.1];
    let shared = shared(p, site);
    if stage != HwStage::Cs {
        return Verdict::Refuse(NOT_COMPUTE);
    }
    let Fields::Image {
        data,
        addr,
        rsrc,
        dmask,
        r128,
        a16,
        d16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return Verdict::Refuse(OPERANDS);
    };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
        return Verdict::Refuse(NARROW);
    }
    let dwords: u8 = addr
        .iter()
        .map(|a| match *a {
            Operand::Vector { dwords, .. } => dwords,
            _ => 0,
        })
        .sum();
    let result = matches!(*data, Operand::Vector { dwords: 4, .. });
    let descriptor = matches!(*rsrc, Operand::Scalar { dwords: 4, .. });
    if dwords != if shared { 11 } else { 12 }
        || addr.iter().any(|a| !matches!(a, Operand::Vector { .. }))
        || !result
        || !descriptor
        || !*r128
    {
        return Verdict::Refuse(OPERANDS);
    }
    Verdict::Lift
}

/// Whether some node test of `p` is lifted.
pub fn any_lifted(p: &Program, stage: HwStage) -> bool {
    sites(p, stage).iter().any(|s| s.2 == Verdict::Lift)
}
