//! Read-only buffer/texture read classification for bitcode optimization passes
//! (`remat`, `sink`, `spill_shrink`), matching `metalx/main`'s `wave_schedule`.

use super::{Const, Module, Op, TypeDef, V};

/// Whether a call reads memory the dispatch cannot overwrite: a raw/typed buffer or
/// explicit-LOD texture load, either when the module performs no memory writes or
/// when its handle is a root SRV annotated without the `IsUAV` bit (`0x1000`).
pub(super) fn unchanging_read(m: &Module, name: &str, args: &[V], writes: bool) -> bool {
    let load = ["dx.op.rawBufferLoad.", "dx.op.bufferLoad.", "dx.op.textureLoad."]
        .iter()
        .any(|p| name.starts_with(p));
    load && (!writes || args.get(1).is_some_and(|&h| read_only_view(m, h)))
}

/// Whether `h` is a bound root SRV (`createHandleFromBinding`) annotated with `IsUAV == 0`.
pub(super) fn read_only_view(m: &Module, h: V) -> bool {
    let V::Inst(i) = h else { return false };
    let Op::Call(f, args) = &m.insts[i as usize].op else { return false };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let bound = match args.get(1) {
        Some(&V::Inst(s)) => matches!(
            &m.insts[s as usize].op,
            Op::Call(g, _) if m.funcs[*g as usize].name == "dx.op.createHandleFromBinding"
        ),
        _ => false,
    };
    if !bound {
        return false;
    }
    let Some(&V::Const(props)) = args.get(2) else { return false };
    let Const::Aggregate(fields) = &m.consts[props as usize].1 else { return false };
    fields
        .first()
        .and_then(|&w| m.int_value(V::Const(w)))
        .is_some_and(|w| w & 0x1000 == 0)
}

impl Module {
    /// Whether the module writes non-private, non-groupshared memory.
    pub(super) fn writes_memory(&self) -> bool {
        self.blocks.iter().flat_map(|b| &b.body).any(|&id| match &self.insts[id as usize].op {
            Op::Call(f, _) => {
                let name = &self.funcs[*f as usize].name;
                name.contains("Store") || name.starts_with("dx.op.atomic")
            }
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                !matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 0 | 3))
            }
            _ => false,
        })
    }
}
