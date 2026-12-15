//! Recognize the packed visibility result of an otherwise untyped BVH walk (#54).

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Atom, Map, Set, Structured};

fn node_test(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
    )
}

/// The node tests have the same ISA for visibility and geometry queries.
/// Only take the fallback when all external writes publish a packed
/// visibility record, and each write is gated by a node-test result.
pub(super) fn writes_occlusion(p: &Program, st: &Structured) -> bool {
    if !p.blocks.iter().flat_map(|b| &b.insts).any(node_test) {
        return false;
    }

    let mut stores = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let op = inst.name();
            if op == "buffer_store_format_xyzw" {
                if !packed_store(inst, &block.insts[..i]) {
                    return false;
                }
                stores.push((b, i));
            } else if op.contains("store")
                || op.contains("atomic")
                || matches!(inst.fields, Fields::Ds { gds: true, .. })
            {
                return false;
            }
        }
    }
    if stores.is_empty() {
        return false;
    }

    let mut definitions = Map::default();
    for block in &p.blocks {
        for phi in &block.phis {
            definitions.insert(phi.value, Definition::Phi(&phi.args));
        }
        for inst in &block.insts {
            for &(_, value) in &inst.writes {
                definitions.insert(value, Definition::Inst(inst));
            }
        }
    }
    stores.into_iter().all(|(b, i)| {
        let conditions = st.execs[b][i].into_iter().chain([st.reach[b]]);
        let roots = conditions
            .flat_map(|condition| st.bools.support(condition))
            .filter_map(|atom| match atom {
                Atom::Lane(v)
                | Atom::Uniform(v)
                | Atom::Phi(v)
                | Atom::Quad(v)
                | Atom::Opaque(v)
                | Atom::Split(v) => Some(v),
                Atom::Constant(_) | Atom::HostBranch(_) => None,
            });
        depends_on_intersection(roots.collect(), &definitions)
    })
}

/// A hit sets bit 15 in the packed record and replicates that record into
/// the four store components. Check SSA copies in the store's own block.
fn packed_store(store: &Inst, insts: &[Inst]) -> bool {
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, dwords: 4 }),
        ..
    } = store.fields
    else {
        return false;
    };
    let Some(record) = store.read(Reg::V(reg)) else {
        return false;
    };
    let definition = |value| {
        insts
            .iter()
            .rev()
            .find(|inst| inst.writes.iter().any(|&(_, written)| written == value))
    };
    let Some(pack) = definition(record) else {
        return false;
    };
    if !matches!(&pack.fields, Fields::Valu(v)
        if pack.name() == "v_or3_b32" && v.src.contains(&Operand::Literal(1 << 15)))
    {
        return false;
    }

    (1..4).all(|channel| {
        let Some(copy) = store.read(Reg::V(reg + channel)).and_then(definition) else {
            return false;
        };
        matches!(&copy.fields, Fields::Valu(v)
            if copy.name() == "v_mov_b32"
                && v.dpp.is_none() && v.sdwa.is_none()
                && matches!(v.src.as_slice(), [Operand::Vector { reg: source, .. }]
                    if copy.read(Reg::V(*source)) == Some(record)))
    })
}

enum Definition<'a> {
    Inst(&'a Inst),
    Phi(&'a [Value]),
}

fn depends_on_intersection(
    mut pending: Vec<Value>,
    definitions: &Map<Value, Definition<'_>>,
) -> bool {
    let mut seen = Set::default();
    while let Some(value) = pending.pop() {
        if !seen.insert(value) {
            continue;
        }
        match definitions.get(&value) {
            Some(Definition::Inst(inst)) if node_test(inst) => return true,
            Some(Definition::Inst(inst)) => pending.extend(inst.reads.iter().map(|&(_, v)| v)),
            Some(Definition::Phi(args)) => pending.extend_from_slice(args),
            None => {}
        }
    }
    false
}
