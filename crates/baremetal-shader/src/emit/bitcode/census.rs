//! Counts of a module's instructions by kind (a diagnostic): what a
//! translated program costs before the driver's compiler sees it.
//!
//! `BAREMETAL_SHADER_CENSUS` (any value) turns the counting on; the counts of
//! the module a thread wrote last are read with [`take`]. The `translate`
//! command writes them as a table (see `apps/victory/src/translate.rs`).

use super::{Cast, Module, Op, Tag, Term, Ty, TypeDef, V, successors};
use std::cell::RefCell;
use std::collections::VecDeque;
use super::FxHashMap;

/// The kinds, in the order of [`Census::counts`]. The last, `max_live`, is not a count of
/// instructions: the most 32-bit registers the module's values hold at one point
/// ([`Module::max_live`]).
pub const KINDS: [&str; 27] = [
    "total",
    "arith",
    "math_call",
    "bitcast",
    "cast",
    "select",
    "guard_select",
    "phi",
    "extract",
    "buffer_load",
    "cbuffer_load",
    "texture_read",
    "lds_load",
    "buffer_store",
    "lds_store",
    "atomic",
    "handle",
    "annotate",
    "dimensions",
    "barrier",
    "wave_op",
    "io_other",
    "gep",
    "clamp",
    "loop_counter",
    "blocks",
    "max_live",
];

/// Instruction counts of one written module, by [`KINDS`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    pub counts: [u32; KINDS.len()],
}

thread_local! {
    /// The modules this thread wrote since the last [`take`]: the length and
    /// a hash of each one's bitcode, with its counts (a program may be
    /// emitted in several forms before one is kept).
    static WRITTEN: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether modules are counted (`BAREMETAL_SHADER_CENSUS` set).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_SHADER_CENSUS").is_some())
}

/// The counts of the module whose bitcode the container `dxil` holds, if
/// this thread wrote it since the last call (which forgets the others).
pub fn take(dxil: &[u8]) -> Option<Census> {
    let written = WRITTEN.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    written
        .into_iter()
        .rev()
        .find(|(len, hash, _)| dxil.get(at..at + len).is_some_and(|b| fnv(b) == *hash))
        .map(|w| w.2)
}

/// Counts `m`, whose written form is `bitcode`, and keeps the result for
/// [`take`]. A translation made again only to print it as MSL is not counted
/// ([`crate::emit::printer_hook::reprinting`]): its program was counted when it was translated.
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    if !enabled() {
        return;
    }
    let c = m.census();
    WRITTEN.with(|l| l.borrow_mut().push((bitcode.len(), fnv(bitcode), c)));
}

/// What a written module keeps that decides between the scheduled and the paired form of a
/// split console wave64 program (`VICTORY_WAVE64_PAIRED_COST`, DESIGN-M1C §S2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FormStats {
    /// Private slots (`alloca`s): the scheduled dispatcher's spills, after colouring.
    pub slots: u32,
    /// Group barriers (`dx.op.barrier` calls).
    pub barriers: u32,
}

thread_local! {
    /// The [`FormStats`] of the module this thread wrote last.
    static LAST_FORM: std::cell::Cell<FormStats> = const { std::cell::Cell::new(FormStats { slots: 0, barriers: 0 }) };
}

/// The [`FormStats`] of the module this thread wrote last (with `VICTORY_WAVE64_PAIRED_COST`
/// on; otherwise nothing notes them).
pub fn last_form() -> FormStats {
    LAST_FORM.get()
}

pub(crate) fn set_last_form(stats: FormStats) {
    LAST_FORM.set(stats);
}

/// Notes `m`'s [`FormStats`] for [`last_form`].
pub(crate) fn note_form(m: &Module) {
    let barrier = m.func_ids.get("dx.op.barrier").copied();
    let mut stats = FormStats::default();
    for &i in m.blocks.iter().flat_map(|b| &b.body) {
        match &m.insts[i as usize].op {
            Op::Alloca(..) => stats.slots += 1,
            Op::Call(f, _) if Some(*f) == barrier => stats.barriers += 1,
            _ => {}
        }
    }
    // (the completions `BAREMETAL_SHADER_WAVE32_LDS_V2` removed: the form is chosen as without it)
    
    LAST_FORM.set(stats);
}

fn kind(name: &str) -> usize {
    let n = name.strip_prefix("dx.op.").unwrap_or(name);
    let n = n.split('.').next().unwrap_or(n);
    let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
    match n {
        "unary" | "binary" | "tertiary" | "unaryBits" | "legacyF16ToF32" | "legacyF32ToF16"
        | "isSpecialFloat" | "dot2" | "dot3" | "dot4" | "quaternary" => k("math_call"),
        "bufferLoad" | "rawBufferLoad" => k("buffer_load"),
        "cbufferLoadLegacy" | "cbufferLoad" => k("cbuffer_load"),
        "bufferStore" | "rawBufferStore" | "textureStore" => k("buffer_store"),
        "atomicBinOp" | "atomicCompareExchange" => k("atomic"),
        "createHandle" | "createHandleFromBinding" | "createHandleFromHeap" => k("handle"),
        "annotateHandle" => k("annotate"),
        "getDimensions" => k("dimensions"),
        "barrier" => k("barrier"),
        _ if n.starts_with("wave") || n.starts_with("quad") => k("wave_op"),
        _ if n.starts_with("textureLoad")
            || n.starts_with("sample")
            || n.starts_with("textureGather")
            || n.starts_with("calculateLOD") =>
        {
            k("texture_read")
        }
        _ => k("io_other"),
    }
}

impl Module {
    /// The instructions [`Module::write`] writes, by kind.
    pub(crate) fn census(&self) -> Census {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let call_kind: Vec<usize> = self.funcs.iter().map(|f| kind(&f.name)).collect();
        let live = self.live();
        // The blocks `write` lays out: those reached from the entry.
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !self.blocks.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in super::successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut c = Census::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            c.counts[k("blocks")] += 1;
            let _: Option<Term> = blk.term;
            for &i in blk
                .phis
                .iter()
                .filter(|&&i| live[i as usize])
                .chain(&blk.body)
            {
                c.counts[0] += 1;
                let at = match &self.insts[i as usize].op {
                    Op::Bin(..) | Op::Cmp(..) => k("arith"),
                    Op::Cast(Cast::Bitcast, _) => k("bitcast"),
                    Op::Cast(..) => k("cast"),
                    Op::Select(..) => k("select"),
                    Op::Extract(..) => k("extract"),
                    Op::Phi(_) => k("phi"),
                    Op::Gep(..) => k("gep"),
                    Op::Alloca(..) => k("io_other"),
                    Op::Load(p) | Op::Store(p, _) => {
                        if matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 3)) {
                            if matches!(self.insts[i as usize].op, Op::Load(_)) {
                                k("lds_load")
                            } else {
                                k("lds_store")
                            }
                        } else {
                            k("io_other")
                        }
                    }
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => k("atomic"),
                    Op::Call(f, _) => call_kind[*f as usize],
                };
                c.counts[at] += 1;
                match self.tags.get(&i) {
                    Some(Tag::Guard) => c.counts[k("guard_select")] += 1,
                    Some(Tag::Clamp) => c.counts[k("clamp")] += 1,
                    Some(Tag::Counter) => c.counts[k("loop_counter")] += 1,
                    None => {}
                }
                let _ = V::Inst(i);
            }
        }
        c.counts[k("max_live")] = self.try_max_live().unwrap_or(0);
        c
    }

    /// The most 32-bit registers the module's values hold at one point of the blocks reached
    /// from the entry (16-bit values count half, 64-bit values and pointers two; rounded up).
    /// An estimate of register pressure before the driver's compiler: it neither
    /// rematerializes nor reorders, and counts a free bitcast as a value of its own, so it is
    /// an upper bound of what the program needs (DESIGN-M1C §1.4, `m1c-tools/live.py`).
    #[cfg(test)]
    pub(crate) fn max_live(&self) -> u32 {
        self.pressure().max.div_ceil(2)
    }

    /// Like [`Module::max_live`], returning `None` if compact liveness would exceed
    /// [`crate::budget::MAX_ALLOC_BYTES`] during a guarded translation.
    pub(super) fn try_max_live(&self) -> Option<u32> {
        self.try_pressure().map(|p| p.max.div_ceil(2))
    }

    /// 16-bit register halves a value of type `ty` holds.
    pub(super) fn halves(&self, ty: Ty) -> u32 {
        match &self.types[ty.0 as usize] {
            TypeDef::Int(bits) if *bits <= 16 => 1,
            TypeDef::Int(bits) if *bits <= 32 => 2,
            TypeDef::Int(_) => 4,
            TypeDef::Half => 1,
            TypeDef::Float => 2,
            TypeDef::Ptr(..) => 4,
            TypeDef::Struct(_, fields) => fields.iter().map(|&f| self.halves(f)).sum(),
            TypeDef::Array(n, of) => n * self.halves(*of),
            TypeDef::Void | TypeDef::Func(..) => 0,
        }
    }

    /// Liveness of the instruction results over the blocks reached from the entry
    /// (instructions as bits of [`LiveRef`] sets; private slots, which are frame addresses and
    /// not registers, left out), and the register halves live at each point.
    #[cfg(test)]
    pub(super) fn pressure(&self) -> Pressure {
        self.try_pressure()
            .expect("pressure exceeded allocation budget; use try_pressure")
    }

    /// Compact cross-block liveness over reached blocks using DFS postorder, precomputed
    /// `gen`/`kill`/`phi_out` CSR sets, and a backward dataflow worklist.
    ///
    /// Returns `None` (and records a soft skip) if the compact matrix would exceed
    /// [`crate::budget::MAX_ALLOC_BYTES`] during a guarded translation.
    pub(super) fn try_pressure(&self) -> Option<Pressure> {
        let n = self.blocks.len();
        if n == 0 {
            return Some(Pressure::empty());
        }

        // 1. DFS postorder of blocks reached from entry (0): successors finish before
        //    predecessors, so acyclic CFGs converge in 1 worklist pop per block.
        let mut visited = vec![false; n];
        let mut postorder = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((b, next_i)) = stack.last_mut() {
            let b = *b;
            let succs = successors(self.blocks[b].term);
            if *next_i < succs.len() {
                let s = succs[*next_i];
                *next_i += 1;
                if !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                stack.pop();
                postorder.push(b);
            }
        }
        drop(visited);
        drop(stack);

        let br = postorder.len();
        let mut reached_idx = vec![u32::MAX; n];
        for (rb, &b) in postorder.iter().enumerate() {
            reached_idx[b] = rb as u32;
        }

        // 2. Identify the exact set `U` of instruction results that can ever be live at a
        //    block boundary: cross-block uses, phi incoming operands (even from their own
        //    defining block), backward/self intra-block uses, or uses of unreached defs.
        let inst_len = self.insts.len();
        let mut def_block = vec![u32::MAX; inst_len];
        let mut def_pos = vec![0u32; inst_len];
        let mut in_u = vec![false; inst_len];
        for (rb, &b) in postorder.iter().enumerate() {
            let rb_u32 = rb as u32;
            let block = &self.blocks[b];
            for &i in &block.phis {
                let idx = i as usize;
                if def_block[idx] != u32::MAX {
                    in_u[idx] = true;
                } else {
                    def_block[idx] = rb_u32;
                    def_pos[idx] = 0;
                }
            }
            for (k, &i) in block.body.iter().enumerate() {
                let idx = i as usize;
                if def_block[idx] != u32::MAX {
                    in_u[idx] = true;
                } else {
                    def_block[idx] = rb_u32;
                    def_pos[idx] = (k + 1) as u32;
                }
            }
        }
        for (rb, &b) in postorder.iter().enumerate() {
            let rb_u32 = rb as u32;
            let block = &self.blocks[b];
            if let Some(Term::CondBr(c, ..)) = block.term
                && let Some(i) = self.register(c)
            {
                let idx = i as usize;
                let use_pos = (block.body.len() + 1) as u32;
                if def_block[idx] != rb_u32 || def_pos[idx] >= use_pos {
                    in_u[idx] = true;
                }
            }
            for (k, &inst_id) in block.body.iter().enumerate() {
                let use_pos = (k + 1) as u32;
                super::for_each_operand(&self.insts[inst_id as usize].op, |v| {
                    if let Some(i) = self.register(v) {
                        let idx = i as usize;
                        if def_block[idx] != rb_u32 || def_pos[idx] >= use_pos {
                            in_u[idx] = true;
                        }
                    }
                });
            }
            for &phi in &block.phis {
                let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                for &(v, from) in args {
                    if reached_idx.get(from).is_some_and(|&r| r != u32::MAX)
                        && let Some(i) = self.register(v)
                    {
                        in_u[i as usize] = true;
                    }
                }
            }
        }
        drop(def_block);
        drop(def_pos);

        // Assign compact bit indices in ascending `inst_id` order so `LiveRef::iter()`
        // yields ascending `inst_id`s deterministically.
        let mut inst_to_slot = vec![u32::MAX; inst_len];
        let mut slot_to_inst = Vec::new();
        for (i, &flag) in in_u.iter().enumerate() {
            if flag {
                inst_to_slot[i] = slot_to_inst.len() as u32;
                slot_to_inst.push(i as u32);
            }
        }
        drop(in_u);

        let ic = slot_to_inst.len();
        let words = ic.div_ceil(64);
        let matrix_bytes = br.saturating_mul(words).saturating_mul(2 * size_of::<u64>());
        if !crate::budget::fits_alloc_bytes(matrix_bytes) {
            crate::budget::note_pass_skipped();
            return None;
        }

        // 3. Solve backward dataflow on the compact bit matrices when there are cross-block
        //    values (`words > 0`).
        let mut live_in = vec![0u64; br * words];
        let mut live_out = vec![0u64; br * words];
        if words > 0 {
            // Reached predecessors in CSR form (deduplicated per edge).
            let mut pred_deg = vec![0u32; br];
            for &b in &postorder {
                let succs = successors(self.blocks[b].term);
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    pred_deg[reached_idx[s] as usize] += 1;
                }
            }
            let mut pred_off = vec![0u32; br + 1];
            for rb in 0..br {
                pred_off[rb + 1] = pred_off[rb] + pred_deg[rb];
            }
            let mut pred_data = vec![0u32; pred_off[br] as usize];
            let mut pred_cur = pred_off[..br].to_vec();
            for (rb, &b) in postorder.iter().enumerate() {
                let succs = successors(self.blocks[b].term);
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    let rs = reached_idx[s] as usize;
                    pred_data[pred_cur[rs] as usize] = rb as u32;
                    pred_cur[rs] += 1;
                }
            }
            drop(pred_deg);
            drop(pred_cur);

            // Precompute per-block `gen` (upward-exposed uses) and `kill` (defs without an
            // earlier use) via one `walk_back` pass per reached block, stored as flat CSR.
            let mut gen_off = Vec::with_capacity(br + 1);
            let mut gen_data: Vec<u32> = Vec::new();
            let mut kill_off = Vec::with_capacity(br + 1);
            let mut kill_data: Vec<u32> = Vec::new();
            gen_off.push(0);
            kill_off.push(0);
            let mut slot_state = vec![0u8; ic];
            let mut touched: Vec<u32> = Vec::new();
            for &b in &postorder {
                self.walk_back(b, |step| {
                    let (id, kind) = match step {
                        Step::Use(i) => (i, 1u8),
                        Step::Def(i) => (i, 2u8),
                    };
                    let slot = inst_to_slot[id as usize];
                    if slot != u32::MAX {
                        let s = &mut slot_state[slot as usize];
                        if *s == 0 {
                            touched.push(slot);
                        }
                        *s = kind;
                    }
                });
                for &slot in &touched {
                    match slot_state[slot as usize] {
                        1 => gen_data.push(slot),
                        2 => kill_data.push(slot),
                        _ => {}
                    }
                    slot_state[slot as usize] = 0;
                }
                touched.clear();
                gen_off.push(gen_data.len() as u32);
                kill_off.push(kill_data.len() as u32);
            }

            // Precompute per-block `phi_out` (slots needed by successors' phis on outgoing
            // edges) in O(total phi args), bucketed into flat CSR and deduplicated per block.
            let mut phi_edges: Vec<(u32, u32)> = Vec::new();
            let mut phi_deg = vec![0u32; br];
            for &s in &postorder {
                for &phi in &self.blocks[s].phis {
                    let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                    for &(v, from) in args {
                        if let Some(&rb) = reached_idx.get(from)
                            && rb != u32::MAX
                            && successors(self.blocks[from].term).contains(&s)
                            && let Some(i) = self.register(v)
                        {
                            let slot = inst_to_slot[i as usize];
                            debug_assert_ne!(slot, u32::MAX);
                            phi_edges.push((rb, slot));
                            phi_deg[rb as usize] += 1;
                        }
                    }
                }
            }
            let mut phi_raw_off = vec![0u32; br + 1];
            for rb in 0..br {
                phi_raw_off[rb + 1] = phi_raw_off[rb] + phi_deg[rb];
            }
            let mut phi_raw = vec![0u32; phi_raw_off[br] as usize];
            let mut phi_cur = phi_raw_off[..br].to_vec();
            for (rb, slot) in phi_edges {
                let idx = phi_cur[rb as usize] as usize;
                phi_raw[idx] = slot;
                phi_cur[rb as usize] += 1;
            }
            drop(phi_deg);
            drop(phi_cur);
            let mut phi_off = Vec::with_capacity(br + 1);
            let mut phi_data = Vec::with_capacity(phi_raw.len());
            phi_off.push(0);
            for rb in 0..br {
                let start = phi_raw_off[rb] as usize;
                let end = phi_raw_off[rb + 1] as usize;
                for &slot in &phi_raw[start..end] {
                    if slot_state[slot as usize] == 0 {
                        slot_state[slot as usize] = 1;
                        touched.push(slot);
                        phi_data.push(slot);
                    }
                }
                for &slot in &touched {
                    slot_state[slot as usize] = 0;
                }
                touched.clear();
                phi_off.push(phi_data.len() as u32);
            }
            drop(phi_raw_off);
            drop(phi_raw);
            drop(slot_state);
            drop(touched);

            // Backward worklist seeded in postorder (exits first, entry last).
            let mut scratch_out = vec![0u64; words];
            let mut scratch_in = vec![0u64; words];
            let mut worklist: VecDeque<u32> = (0..br as u32).collect();
            let mut in_queue = vec![true; br];

            while let Some(rb_u32) = worklist.pop_front() {
                let rb = rb_u32 as usize;
                in_queue[rb] = false;
                crate::budget::tick();

                let b = postorder[rb];
                let succs = successors(self.blocks[b].term);
                match &*succs {
                    [] => scratch_out.fill(0),
                    [s] => {
                        let rs = reached_idx[*s] as usize;
                        scratch_out.copy_from_slice(&live_in[rs * words..(rs + 1) * words]);
                    }
                    [s0, s1] => {
                        let rs0 = reached_idx[*s0] as usize;
                        let rs1 = reached_idx[*s1] as usize;
                        let r0 = &live_in[rs0 * words..(rs0 + 1) * words];
                        let r1 = &live_in[rs1 * words..(rs1 + 1) * words];
                        for ((dst, &w0), &w1) in scratch_out.iter_mut().zip(r0).zip(r1) {
                            *dst = w0 | w1;
                        }
                    }
                    other => {
                        scratch_out.fill(0);
                        for &s in other {
                            let rs = reached_idx[s] as usize;
                            let s_row = &live_in[rs * words..(rs + 1) * words];
                            for (dst, &src) in scratch_out.iter_mut().zip(s_row) {
                                *dst |= src;
                            }
                        }
                    }
                }
                for &slot in &phi_data[phi_off[rb] as usize..phi_off[rb + 1] as usize] {
                    scratch_out[(slot as usize) / 64] |= 1u64 << (slot % 64);
                }

                scratch_in.copy_from_slice(&scratch_out);
                for &slot in &kill_data[kill_off[rb] as usize..kill_off[rb + 1] as usize] {
                    scratch_in[(slot as usize) / 64] &= !(1u64 << (slot % 64));
                }
                for &slot in &gen_data[gen_off[rb] as usize..gen_off[rb + 1] as usize] {
                    scratch_in[(slot as usize) / 64] |= 1u64 << (slot % 64);
                }

                let row_start = rb * words;
                let out_row = &mut live_out[row_start..row_start + words];
                if out_row != scratch_out.as_slice() {
                    out_row.copy_from_slice(&scratch_out);
                }
                let in_row = &mut live_in[row_start..row_start + words];
                if in_row != scratch_in.as_slice() {
                    in_row.copy_from_slice(&scratch_in);
                    for &pred_rb in &pred_data[pred_off[rb] as usize..pred_off[rb + 1] as usize] {
                        if !in_queue[pred_rb as usize] {
                            in_queue[pred_rb as usize] = true;
                            worklist.push_back(pred_rb);
                        }
                    }
                }
            }
        }

        // 4. Exact `live_out_halves` and per-block `peak` via a single backward walk per
        //    reached block using an epoch-stamped array (zero HashMap allocations).
        let ty_halves: Vec<u32> = (0..self.types.len()).map(|t| self.halves(Ty(t as u32))).collect();
        let mut live_out_halves = vec![0u32; n];
        let mut peak = vec![0u32; n];
        let mut max = 0u32;
        let mut live_state = vec![0u32; inst_len];
        let mut epoch = 2u32;

        for (rb, &b) in postorder.iter().enumerate() {
            crate::budget::tick();
            let out_row = if words == 0 {
                &[][..]
            } else {
                &live_out[rb * words..(rb + 1) * words]
            };
            let mut out_halves = 0u32;
            for (w, &word) in out_row.iter().enumerate() {
                let mut bits = word;
                let base = w * 64;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let inst_id = slot_to_inst[base + tz];
                    out_halves += ty_halves[self.insts[inst_id as usize].ty.0 as usize];
                }
            }
            live_out_halves[b] = out_halves;

            if epoch >= u32::MAX - 2 {
                live_state.fill(0);
                epoch = 2;
            }
            let cur_epoch = epoch;
            epoch += 2;

            let mut halves = out_halves;
            let mut most = halves;
            self.walk_back(b, |step| {
                let (id, needed) = match step {
                    Step::Def(i) => (i, false),
                    Step::Use(i) => (i, true),
                };
                let idx = id as usize;
                let s = live_state[idx];
                let was_live = if s >= cur_epoch {
                    s == cur_epoch + 1
                } else {
                    let slot = inst_to_slot[idx];
                    slot != u32::MAX
                        && ((out_row[(slot as usize) / 64] >> (slot % 64)) & 1 != 0)
                };
                live_state[idx] = if needed { cur_epoch + 1 } else { cur_epoch };
                if was_live != needed {
                    let h = ty_halves[self.insts[idx].ty.0 as usize];
                    if needed {
                        halves += h;
                        most = most.max(halves);
                    } else {
                        halves -= h;
                    }
                }
            });
            peak[b] = most;
            max = max.max(most);
        }

        Some(Pressure {
            map: LiveMap {
                inst_to_slot,
                #[cfg(test)]
                slot_to_inst,
            },
            reached_idx,
            words,
            live_in,
            live_out,
            live_out_halves,
            peak,
            max,
        })
    }

    /// Recompute the peak after an intra-block edit that preserves boundary liveness.
    /// Only values touched walking the block need scratch space, including any new IDs.
    pub(super) fn block_peak(&self, b: usize, before: &Pressure) -> u32 {
        let mut live = FxHashMap::default();
        let out = before.live_out(b);
        self.peak_from(b, before.live_out_halves[b], |step| {
            let (id, needed) = match step {
                Step::Def(i) => (i, false),
                Step::Use(i) => (i, true),
            };
            let previous = live.entry(id).or_insert_with(|| out.contains(id));
            std::mem::replace(previous, needed) != needed
        })
    }

    fn peak_from(&self, b: usize, mut halves: u32, mut apply: impl FnMut(Step) -> bool) -> u32 {
        let mut most = halves;
        self.walk_back(b, |step| {
            if apply(step) {
                match step {
                    Step::Def(i) => halves -= self.halves(self.insts[i as usize].ty),
                    Step::Use(i) => halves += self.halves(self.insts[i as usize].ty),
                }
                most = most.max(halves);
            }
        });
        most
    }

    /// `v` when it is an instruction result held in registers.
    pub(super) fn register(&self, v: V) -> Option<u32> {
        match v {
            V::Inst(i) if !matches!(self.insts[i as usize].op, Op::Alloca(..)) => Some(i),
            _ => None,
        }
    }

    /// Visits register definitions and uses from the end of `b` to its top, excluding
    /// phi inputs (which belong to the incoming edges).
    fn walk_back(&self, b: usize, mut step: impl FnMut(Step)) {
        let block = &self.blocks[b];
        if let Some(Term::CondBr(c, ..)) = block.term
            && let Some(i) = self.register(c)
        {
            step(Step::Use(i));
        }
        for &i in block.body.iter().rev() {
            step(Step::Def(i));
            super::for_each_operand(&self.insts[i as usize].op, |v| {
                if let Some(i) = self.register(v) {
                    step(Step::Use(i));
                }
            });
        }
        for &i in &block.phis {
            step(Step::Def(i));
        }
    }
}

/// One definition or use visited by [`Module::walk_back`].
#[derive(Clone, Copy)]
enum Step {
    Def(u32),
    Use(u32),
}

/// Compact bijection between original instruction IDs and dense bit indices `0..ic`.
struct LiveMap {
    /// Original `inst_id` -> compact slot (`u32::MAX` for local-only / unused instructions).
    inst_to_slot: Vec<u32>,
    /// Compact slot -> original `inst_id` (strictly ascending, retained for test iteration).
    #[cfg(test)]
    slot_to_inst: Vec<u32>,
}

/// What [`Module::try_pressure`] found.
pub(super) struct Pressure {
    map: LiveMap,
    /// Original block index -> dense reached index `0..br` (`u32::MAX` if unreached).
    reached_idx: Vec<u32>,
    /// `u64` words per reached block row.
    words: usize,
    /// Flat `[br * words]` bit matrix: values live at top of each reached block, its own phis not among them.
    live_in: Vec<u64>,
    /// Flat `[br * words]` bit matrix: values live after each reached block, the successors' phi inputs from it among them.
    live_out: Vec<u64>,
    /// Per block: the register halves held by its live-out values.
    pub live_out_halves: Vec<u32>,
    /// Per block: the most register halves live at one point in it.
    pub peak: Vec<u32>,
    /// The most over all blocks, in halves.
    pub max: u32,
}

impl Pressure {
    fn empty() -> Self {
        Self {
            map: LiveMap {
                inst_to_slot: Vec::new(),
                #[cfg(test)]
                slot_to_inst: Vec::new(),
            },
            reached_idx: Vec::new(),
            words: 0,
            live_in: Vec::new(),
            live_out: Vec::new(),
            live_out_halves: Vec::new(),
            peak: Vec::new(),
            max: 0,
        }
    }

    /// The values live at the top of block `b`, its own phis not among them.
    #[inline]
    pub(super) fn live_in(&self, b: usize) -> LiveRef<'_> {
        let rb = self.reached_idx.get(b).copied().unwrap_or(u32::MAX);
        let words = if rb == u32::MAX || self.words == 0 {
            &[]
        } else {
            let start = rb as usize * self.words;
            &self.live_in[start..start + self.words]
        };
        LiveRef { words, map: &self.map }
    }

    /// The values live after block `b`, its successors' phi inputs from it among them.
    #[inline]
    pub(super) fn live_out(&self, b: usize) -> LiveRef<'_> {
        let rb = self.reached_idx.get(b).copied().unwrap_or(u32::MAX);
        let words = if rb == u32::MAX || self.words == 0 {
            &[]
        } else {
            let start = rb as usize * self.words;
            &self.live_out[start..start + self.words]
        };
        LiveRef { words, map: &self.map }
    }

    /// Whether `i` is live at the top of block `b`.
    #[inline]
    pub(super) fn live_in_contains(&self, b: usize, i: u32) -> bool {
        self.live_in(b).contains(i)
    }

    /// Whether `i` is live after block `b`.
    #[inline]
    pub(super) fn live_out_contains(&self, b: usize, i: u32) -> bool {
        self.live_out(b).contains(i)
    }
}

/// Borrowed view of one block's live instruction set.
#[derive(Clone, Copy)]
pub(super) struct LiveRef<'a> {
    words: &'a [u64],
    map: &'a LiveMap,
}

impl<'a> LiveRef<'a> {
    /// Whether `i` is in this set. (An instruction made after the set was: not in it.)
    #[inline]
    pub(super) fn contains(self, i: u32) -> bool {
        let Some(&slot) = self.map.inst_to_slot.get(i as usize) else {
            return false;
        };
        if slot == u32::MAX {
            return false;
        }
        let w = (slot as usize) / 64;
        self.words.get(w).is_some_and(|word| (word >> (slot % 64)) & 1 != 0)
    }

    /// Original instruction IDs in this set, in ascending order.
    #[cfg(test)]
    pub(super) fn iter(self) -> impl Iterator<Item = u32> + 'a {
        let slot_to_inst = &self.map.slot_to_inst;
        self.words.iter().enumerate().flat_map(move |(w, &word)| {
            let mut bits = word;
            let base = w * 64;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(slot_to_inst[base + tz])
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bin, Module, Term};

    #[test]
    fn max_live_counts_the_values_held_across_a_point() {
        // entry: four loads of an i32, summed only at the end: all four are live together
        // before the first add (with the pointer), then fewer.
        let mut m = Module::default();
        let b = m.new_block();
        let int = m.int(32);
        let slot = m.alloca(b, int);
        let v: Vec<_> = (0..4).map(|_| m.load(b, slot)).collect();
        let s = m.bin(b, Bin::Add, v[0], v[1]);
        let s = m.bin(b, Bin::Add, s, v[2]);
        let s = m.bin(b, Bin::Add, s, v[3]);
        m.store(b, slot, s);
        m.terminate(b, Term::Ret);
        // (the slot's address is not a register)
        assert_eq!(m.max_live(), 4);
    }

    #[test]
    fn max_live_follows_values_through_blocks_and_joins() {
        // a value made in the entry and read after a loop stays live through the loop,
        // next to the loop's counter
        let mut m = Module::default();
        let entry = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();
        let int = m.int(32);
        let slot = m.alloca(entry, int);
        let kept = m.load(entry, slot);
        let other = m.load(entry, slot);
        m.terminate(entry, Term::Br(head));
        let counter = m.phi(head, int);
        let one = m.i32(1);
        let next = m.bin(head, Bin::Add, counter, one);
        let ten = m.i32(10);
        let more = m.cmp(head, super::super::pred::IULT, next, ten);
        m.set_phi(counter, vec![(other, entry), (next, head)]);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.store(exit, slot, kept);
        m.terminate(exit, Term::Ret);
        let p = m.pressure();
        let super::super::V::Inst(k) = kept else { unreachable!() };
        assert!(p.live_in_contains(head, k) && p.live_out_contains(head, k));
        // after the compare: kept, next (for the join) and the i1 (half a register): 2.5,
        // rounded up (the counter dies at the add that makes next)
        assert_eq!(m.max_live(), 3);
    }

    struct DenseRef {
        live_in: Vec<Vec<u32>>,
        live_out: Vec<Vec<u32>>,
        live_out_halves: Vec<u32>,
        peak: Vec<u32>,
        max: u32,
    }

    fn dense_reference_pressure(m: &Module) -> DenseRef {
        let n = m.blocks.len();
        let reached = m.reached();
        let order: Vec<usize> = (0..n).filter(|&b| reached[b]).collect();
        let mut live_in: Vec<Vec<bool>> = vec![vec![false; m.insts.len()]; n];
        let mut live_out: Vec<Vec<bool>> = vec![vec![false; m.insts.len()]; n];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().rev() {
                let mut out = vec![false; m.insts.len()];
                for &s in super::super::successors(m.blocks[b].term).iter() {
                    for (dst, &src) in out.iter_mut().zip(&live_in[s]) {
                        *dst |= src;
                    }
                    for &phi in &m.blocks[s].phis {
                        let super::super::Op::Phi(args) = &m.insts[phi as usize].op else { continue };
                        for &(v, from) in args {
                            if from == b
                                && let Some(i) = m.register(v)
                            {
                                out[i as usize] = true;
                            }
                        }
                    }
                }
                let mut live = out.clone();
                m.walk_back(b, |step| match step {
                    super::Step::Def(i) => live[i as usize] = false,
                    super::Step::Use(i) => live[i as usize] = true,
                });
                if live != live_in[b] {
                    live_in[b] = live;
                    changed = true;
                }
                live_out[b] = out;
            }
        }
        let mut live_out_halves = vec![0u32; n];
        let mut peak = vec![0u32; n];
        let mut max = 0u32;
        for &b in &order {
            let mut live = live_out[b].clone();
            let out_h: u32 = live
                .iter()
                .enumerate()
                .filter(|&(_, &on)| on)
                .map(|(i, _)| m.halves(m.insts[i].ty))
                .sum();
            live_out_halves[b] = out_h;
            peak[b] = m.peak_from(b, out_h, |step| match step {
                super::Step::Def(i) => std::mem::replace(&mut live[i as usize], false),
                super::Step::Use(i) => !std::mem::replace(&mut live[i as usize], true),
            });
            max = max.max(peak[b]);
        }
        let to_ids = |rows: &[Vec<bool>]| -> Vec<Vec<u32>> {
            rows.iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter(|&(_, &on)| on)
                        .map(|(i, _)| i as u32)
                        .collect()
                })
                .collect()
        };
        DenseRef {
            live_in: to_ids(&live_in),
            live_out: to_ids(&live_out),
            live_out_halves,
            peak,
            max,
        }
    }

    fn assert_matches_dense_reference(m: &Module, label: &str) {
        let got = m.try_pressure().expect("unbounded pressure");
        let want = dense_reference_pressure(m);
        assert_eq!(got.max, want.max, "{label}: max mismatch");
        assert_eq!(got.peak, want.peak, "{label}: peak mismatch");
        assert_eq!(got.live_out_halves, want.live_out_halves, "{label}: live_out_halves mismatch");
        for b in 0..m.blocks.len() {
            let got_in: Vec<u32> = got.live_in(b).iter().collect();
            let got_out: Vec<u32> = got.live_out(b).iter().collect();
            assert_eq!(got_in, want.live_in[b], "{label}: live_in[{b}] mismatch");
            assert_eq!(got_out, want.live_out[b], "{label}: live_out[{b}] mismatch");
            for i in 0..m.insts.len() as u32 {
                assert_eq!(
                    got.live_in_contains(b, i),
                    want.live_in[b].binary_search(&i).is_ok(),
                    "{label}: live_in_contains({b}, {i})"
                );
                assert_eq!(
                    got.live_out_contains(b, i),
                    want.live_out[b].binary_search(&i).is_ok(),
                    "{label}: live_out_contains({b}, {i})"
                );
            }
            if m.reached()[b] {
                assert_eq!(m.block_peak(b, &got), want.peak[b], "{label}: block_peak({b})");
            }
        }
    }

    #[test]
    fn compact_pressure_matches_dense_reference_on_random_and_edge_cfgs() {
        use super::super::{Op, V, pred};

        // 1. Empty module.
        assert_matches_dense_reference(&Module::default(), "empty");

        // 2. Straight-line local defs with Alloca, dead insts, and void stores.
        {
            let mut m = Module::default();
            let b = m.new_block();
            let i32t = m.int(32);
            let i16t = m.int(16);
            let i64t = m.int(64);
            let slot = m.alloca(b, i32t);
            let a = m.load(b, slot);
            let dead = m.bin(b, Bin::Add, a, a);
            let _ = dead;
            let b_val = m.load(b, slot);
            let sum = m.bin(b, Bin::Add, a, b_val);
            m.store(b, slot, sum);
            let s16 = m.alloca(b, i16t);
            let h = m.load(b, s16);
            m.store(b, s16, h);
            let s64 = m.alloca(b, i64t);
            let w = m.load(b, s64);
            m.store(b, s64, w);
            m.terminate(b, Term::Ret);
            assert_matches_dense_reference(&m, "straight_line");
        }

        // 3. Diamond + unreachable dead block + nested loop + self-loop + same-block phi backedge.
        {
            let mut m = Module::default();
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let merge = m.new_block();
            let outer_h = m.new_block();
            let inner_h = m.new_block();
            let exit = m.new_block();
            let dead_blk = m.new_block();

            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let base = m.load(entry, slot);
            let zero = m.i32(0);
            let one = m.i32(1);
            let cond = m.cmp(entry, pred::NE, base, zero);
            m.terminate(entry, Term::CondBr(cond, left, right));

            let lv = m.bin(left, Bin::Add, base, one);
            m.terminate(left, Term::Br(merge));

            let rv = m.bin(right, Bin::Sub, base, one);
            m.terminate(right, Term::Br(merge));

            let joined = m.phi(merge, i32t);
            m.set_phi(joined, vec![(lv, left), (rv, right)]);
            m.terminate(merge, Term::Br(outer_h));

            let outer_p = m.phi(outer_h, i32t);
            m.terminate(outer_h, Term::Br(inner_h));

            // Self-loop on inner_h with phi taking a value defined in inner_h itself (`from == def_block`).
            let inner_p = m.phi(inner_h, i32t);
            let inner_next = m.bin(inner_h, Bin::Add, inner_p, outer_p);
            let inner_c = m.cmp(inner_h, pred::IULT, inner_next, joined);
            m.set_phi(inner_p, vec![(outer_p, outer_h), (inner_next, inner_h)]);
            m.terminate(inner_h, Term::CondBr(inner_c, inner_h, outer_h));

            // Connect outer_p backedge from inner_h and also an unreachable edge from dead_blk.
            let dead_val = m.load(dead_blk, slot);
            m.terminate(dead_blk, Term::Br(outer_h));
            m.set_phi(outer_p, vec![(joined, merge), (inner_next, inner_h), (dead_val, dead_blk)]);
            // Also give outer_h a branch to exit.
            let outer_c = m.cmp(outer_h, pred::NE, outer_p, zero);
            m.terminate(outer_h, Term::CondBr(outer_c, inner_h, exit));

            let out_sum = m.bin(exit, Bin::Add, outer_p, base);
            m.store(exit, slot, out_sum);
            m.terminate(exit, Term::Ret);
            assert_matches_dense_reference(&m, "diamond_nested_self_loop_dead");
        }

        // 4. Non-SSA backward intra-block use (`def_pos > use_pos`) AND self-use (`def_pos == use_pos`).
        {
            let mut m = Module::default();
            let entry = m.new_block();
            let loop_b = m.new_block();
            let exit = m.new_block();
            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let init = m.load(entry, slot);
            let one = m.i32(1);
            m.terminate(entry, Term::Br(loop_b));

            // Emit placeholders then rewrite operands to create backward and self uses in loop_b.
            let first = m.bin(loop_b, Bin::Add, init, one);
            let second = m.bin(loop_b, Bin::Add, first, one);
            let self_ref = m.bin(loop_b, Bin::Add, one, one);
            let V::Inst(first_id) = first else { unreachable!() };
            let V::Inst(self_id) = self_ref else { unreachable!() };
            // `first` reads `second` (defined later in loop_b: def_pos > use_pos).
            m.insts[first_id as usize].op = Op::Bin(Bin::Add, second, one);
            // `self_ref` reads itself (def_pos == use_pos).
            m.insts[self_id as usize].op = Op::Bin(Bin::Add, self_ref, one);
            let zero = m.i32(0);
            let c = m.cmp(loop_b, pred::NE, self_ref, zero);
            m.terminate(loop_b, Term::CondBr(c, loop_b, exit));

            m.store(exit, slot, first);
            m.terminate(exit, Term::Ret);
            assert_matches_dense_reference(&m, "non_ssa_backward_and_self_use");
        }

        // 5. Deterministic pseudo-random CFGs with mixed widths, diamonds, backedges, phis, and dead blocks.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..24 {
            let mut m = Module::default();
            let n_blocks = 4 + (next() as usize % 9);
            let blocks: Vec<usize> = (0..n_blocks).map(|_| m.new_block()).collect();
            let i16t = m.int(16);
            let i32t = m.int(32);
            let i64t = m.int(64);
            let slot32 = m.alloca(blocks[0], i32t);
            let slot16 = m.alloca(blocks[0], i16t);
            let slot64 = m.alloca(blocks[0], i64t);
            let zero = m.i32(0);
            let one = m.i32(1);

            let mut defs32: Vec<V> = vec![m.load(blocks[0], slot32)];
            let mut defs16: Vec<V> = vec![m.load(blocks[0], slot16)];
            let mut defs64: Vec<V> = vec![m.load(blocks[0], slot64)];

            // Pre-create phis in blocks[1..n_blocks - 1]
            let mut block_phis: Vec<Vec<V>> = vec![Vec::new(); n_blocks];
            for (bi, &b) in blocks.iter().enumerate().skip(1) {
                if bi + 1 < n_blocks && (next() % 2 == 0) {
                    let p = m.phi(b, i32t);
                    block_phis[bi].push(p);
                    defs32.push(p);
                }
            }

            // Populate each block with mixed-width ops, dead defs, and stores.
            for (bi, &b) in blocks.iter().enumerate() {
                let n_insts = 2 + (next() as usize % 8);
                for _ in 0..n_insts {
                    match next() % 5 {
                        0 => {
                            let a = defs32[next() as usize % defs32.len()];
                            let c = defs32[next() as usize % defs32.len()];
                            let v = m.bin(b, Bin::Add, a, c);
                            defs32.push(v);
                        }
                        1 => {
                            let a = defs16[next() as usize % defs16.len()];
                            let c = defs16[next() as usize % defs16.len()];
                            let v = m.bin(b, Bin::Add, a, c);
                            defs16.push(v);
                        }
                        2 => {
                            let a = defs64[next() as usize % defs64.len()];
                            let c = defs64[next() as usize % defs64.len()];
                            let v = m.bin(b, Bin::Add, a, c);
                            defs64.push(v);
                        }
                        3 => {
                            let v = defs32[next() as usize % defs32.len()];
                            m.store(b, slot32, v);
                        }
                        _ => {
                            let v = m.load(b, slot32);
                            defs32.push(v);
                        }
                    }
                }
                // Terminator: leave the last block unreachable on half the cases.
                if bi == n_blocks - 1 {
                    let v = defs32[next() as usize % defs32.len()];
                    m.store(b, slot32, v);
                    m.terminate(b, Term::Ret);
                } else if bi == n_blocks - 2 && case % 2 == 1 {
                    m.terminate(b, Term::Ret);
                } else {
                    let lim = if case % 2 == 1 { n_blocks - 1 } else { n_blocks };
                    let t = blocks[(bi + 1).min(lim - 1)];
                    let f = blocks[next() as usize % lim];
                    if next() % 3 == 0 {
                        m.terminate(b, Term::Br(t));
                    } else {
                        let lhs = defs32[next() as usize % defs32.len()];
                        let c = m.cmp(b, pred::NE, lhs, if next() % 2 == 0 { zero } else { one });
                        m.terminate(b, Term::CondBr(c, t, f));
                    }
                }
            }

            // Wire phi incoming edges from actual predecessors (plus occasional self/stale edges).
            for (bi, phis) in block_phis.iter().enumerate() {
                let target = blocks[bi];
                let preds: Vec<usize> = blocks
                    .iter()
                    .copied()
                    .filter(|&p| super::super::successors(m.blocks[p].term).contains(&target))
                    .collect();
                for &phi in phis {
                    let mut args: Vec<(V, usize)> = preds
                        .iter()
                        .map(|&p| (defs32[next() as usize % defs32.len()], p))
                        .collect();
                    if args.is_empty() {
                        args.push((defs32[0], blocks[0]));
                    }
                    m.set_phi(phi, args);
                }
            }

            assert_matches_dense_reference(&m, &format!("random_{case}"));
        }
    }
}
