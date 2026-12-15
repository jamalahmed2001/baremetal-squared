use super::*;

impl Lower<'_> {
    // Initializer recognition ported from readmet3xt-lab/foxhound (GPL-3.0), commit 4000506.
    pub(super) fn first_thread_init(&mut self, b: usize, i: usize) -> bool {
        let StageIo::Cs(cs) = self.x.native.io else {
            return false;
        };
        let insts = &self.x.p.blocks[b].insts;
        let Some(stores) = initializer(self.x.p, cs, insts, i, |v| self.def_inst(v)) else {
            return false;
        };
        let flat = if self.console_lanes {
            self.console_flat()
        } else {
            self.mesh_thread()
        };
        let zero = self.s.m.i32(0);
        let first = self.s.m.cmp(self.cur, pred::EQ, flat, zero);
        // Keep the block predicate in if-conversion. Only the vector EXEC guard is bypassed.
        let guard = self.predicate_guard(Some(first));
        let at = self.begin_guarded(guard);
        for (address, value) in stores {
            let address = self.s.m.i32(address);
            let value = self.s.m.i32(value);
            self.write_lds(address, None, value);
        }
        self.end_guarded(at, &[]);
        true
    }
}

fn initializer<'a>(
    p: &Program,
    cs: crate::native::ComputeIo,
    insts: &'a [Inst],
    i: usize,
    def: impl Fn(Value) -> Option<&'a Inst>,
) -> Option<Vec<(u32, u32)>> {
    let write = &insts[i];
    let Fields::Ds {
        addr: Some(addr),
        data,
        offset0,
        offset1,
        ..
    } = &write.fields
    else {
        return None;
    };
    let offsets = match write.name() {
        "ds_write_b32" => vec![u32::from(*offset0) | u32::from(*offset1) << 8],
        "ds_write2_b32" => vec![4 * u32::from(*offset0), 4 * u32::from(*offset1)],
        "ds_write2st64_b32" => vec![256 * u32::from(*offset0), 256 * u32::from(*offset1)],
        _ => return None,
    };
    let src = |inst: &'a Inst| match &inst.fields {
        Fields::Valu(v)
            if v.sdwa.is_none()
                && v.dpp.is_none()
                && v.abs == 0
                && v.neg == 0
                && v.opsel == 0
                && !v.clamp
                && v.omod == 0 =>
        {
            Some(v.src.as_slice())
        }
        _ => None,
    };
    let find_reg = |inst: &Inst, op: &Operand| match *op {
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        _ => None,
    };
    let j = insts[..i].iter().rposition(|inst| {
        inst.write(Reg::S(EXEC)).is_some() || inst.write(Reg::S(EXEC + 1)).is_some()
    })?;
    let cmp = &insts[j];
    if cmp.name() != "v_cmpx_eq_u32" {
        return None;
    }
    let place = match src(cmp)? {
        [Operand::Const(128), op] | [op, Operand::Const(128)] => find_reg(cmp, op)?,
        _ => return None,
    };
    let mut dimensions = 0u8;
    let mut todo = vec![place];
    while let Some(v) = todo.pop() {
        if let Some(d) = p.inputs.iter().find_map(|&(r, x)| match r {
            Reg::V(d) if x == v && d < cs.thread_id_vgprs() => Some(d),
            _ => None,
        }) {
            if dimensions & (1 << d) != 0 {
                return None;
            }
            dimensions |= 1 << d;
        } else {
            let or = def(v)?;
            let [a, b] = src(or)? else { return None };
            if or.name() != "v_or_b32" || todo.len() + dimensions.count_ones() as usize >= 2 {
                return None;
            }
            todo.extend([find_reg(or, a)?, find_reg(or, b)?]);
        }
    }
    if cs
        .threads
        .iter()
        .enumerate()
        .any(|(d, &n)| n > 1 && dimensions & (1 << d) == 0)
    {
        return None;
    }
    let constant = |op: &Operand| {
        let Operand::Vector { reg, dwords: 1 } = *op else {
            return None;
        };
        let mov = insts[j + 1..i]
            .iter()
            .rev()
            .find(|inst| inst.write(Reg::V(reg)).is_some())?;
        if mov.name() != "v_mov_b32" {
            return None;
        }
        match src(mov)? {
            [Operand::Const(c)] => crate::resource::inline(*c),
            [Operand::Literal(x)] => Some(*x),
            _ => None,
        }
    };
    let base = constant(addr)?;
    offsets
        .into_iter()
        .zip(data)
        .map(|(off, op)| {
            let address = base.checked_add(off)?;
            if address % 4 != 0 || address >= cs.lds_bytes() {
                return None;
            }
            Some((address, constant(op)?))
        })
        .collect()
}
