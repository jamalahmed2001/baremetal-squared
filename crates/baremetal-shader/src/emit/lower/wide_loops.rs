use super::*;

// Host-wave loop retry ported from readmet3xt-lab/foxhound (GPL-3.0), commit 4000506.
// Accepting only a host-width result preserves the original fallback (commit 41c52b5).
pub(super) fn lower_host(
    parts: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: super::super::Options,
) -> Result<Lowered, ShaderError> {
    let first = lower_program_with(parts, guessed, Flow::Host, keep, options);
    if !options.wide_loop_exits
        || !parts.wave32_host
        || !parts.native.wave64
        || parts.native.stage != HwStage::Cs
        || parts
            .p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_barrier")
    {
        return first;
    }
    match &first {
        Ok(l) if l.wave_size.is_some() => {}
        Err(ShaderError::Unsupported {
            what: DIVERGENT_EXCHANGE | SPLIT_LDS,
            ..
        }) => {}
        _ => return first,
    }
    let branches = loop_branches(parts.p, parts.st);
    if branches.is_empty() {
        return first;
    }
    let retry = || {
        let st = crate::structure::structure_wide_host(parts.p, branches)?;
        let res = crate::resource::track_graphics(
            parts.p,
            &parts.native.layout,
            parts.native.stage,
            Some(&st),
            parts.zero_copy_memory,
        )?;
        let mut parts = parts.clone();
        parts.st = &st;
        parts.res = &res;
        lower_program_with(&parts, guessed, Flow::Host, keep, options)
    };
    match retry() {
        Ok(l) if l.wave_size.is_some_and(|width| width <= 32) => Ok(l),
        _ => first,
    }
}

impl Lower<'_> {
    pub(super) fn host_loop_branch(&mut self, b: usize, at: usize) -> Result<V, Why> {
        let (bit, any) = self.x.st.host_branches[&b];
        let bit = self.boolean(bit, at)?;
        let (name, op) = if any {
            ("waveAnyTrue", 113)
        } else {
            ("waveAllTrue", 114)
        };
        self.s.flags |= flags::WAVE_OPS;
        Ok(self.s.op(at, name, Attr::NoUnwind, self.s.t.i1, op, &[bit]))
    }
}

fn loop_branches(p: &Program, st: &Structured) -> Map<usize, bool> {
    let mut rank = vec![usize::MAX; p.blocks.len()];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .enumerate()
    {
        rank[b] = i;
    }
    let mut wide = Map::default();
    for body in natural_loops(p, &rank).into_values() {
        for &b in &body {
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[b]
            else {
                continue;
            };
            if !st
                .bools
                .support(when)
                .iter()
                .any(|a| !matches!(a, Atom::Uniform(_)))
            {
                continue;
            }
            let any = match p.blocks[b].insts.as_slice() {
                [.., br] if br.name() == "s_cbranch_execnz" => true,
                [.., br] if br.name() == "s_cbranch_execz" => false,
                [.., update, br]
                    if update.name() == "s_andn2_wrexec_b64"
                        && matches!(br.name(), "s_cbranch_scc0" | "s_cbranch_scc1") =>
                {
                    br.name().ends_with('1')
                }
                _ => continue,
            };
            // Only the half with empty EXEC can leave early. A VCC vote or a
            // branch on active lanes taking a break can leave other live lanes behind.
            let (active, empty) = if any {
                (taken, not_taken)
            } else {
                (not_taken, taken)
            };
            if !body.contains(&active) || body.contains(&empty) {
                continue;
            }
            wide.insert(b, any);
        }
    }
    wide
}

pub(super) fn natural_loops(p: &Program, rank: &[usize]) -> Map<usize, Set<usize>> {
    let reached = |b: usize| rank[b] != usize::MAX;
    let mut bodies: Map<usize, Set<usize>> = Map::default();
    for q in (0..p.blocks.len()).filter(|&q| reached(q)) {
        for h in p.blocks[q].exit.successors() {
            if !reached(h) || rank[h] > rank[q] {
                continue;
            }
            let body = bodies.entry(h).or_default();
            body.insert(h);
            let mut work = vec![q];
            while let Some(b) = work.pop() {
                if body.insert(b) {
                    work.extend(p.blocks[b].preds.iter().copied().filter(|&x| reached(x)));
                }
            }
        }
    }
    bodies
}
