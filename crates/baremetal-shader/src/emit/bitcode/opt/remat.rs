//! [`REMAT`](super::REMAT) (DESIGN-M1C-STACK-L1-KILL §S3a): the console's compiler hoists
//! scalar and invariant loads and their address arithmetic to the top of a program, which
//! costs nothing in 106 SGPRs and 256 VGPRs. Translated, each is a per-thread value live
//! across the program, and above the host's 128 registers the driver spills. Where a
//! program's estimated pressure ([`Module::max_live`]) is above [`GATE`], a value that is
//! live through a block of high pressure without being read there is made again just
//! before its first reader in each other block that reads it.
//!
//! Exact: what is made again is the same operation of the same inputs, which are either
//! made again too or values live at the new place anyway (their definitions dominate it),
//! and every new place is dominated by the original definition. Operations are pure ones
//! (arithmetic, casts, compares, selects, extracts, addresses, `ReadNone` calls other than
//! derivatives, which read their quad's other lanes), constant buffer reads, and buffer or
//! texture loads of memory no store of the dispatch changes (a bound view that is not a
//! UAV, or any memory of a program that writes none: `lower::sched_lean`'s rule; a
//! descriptor heap view never counts as read-only, its `IsUAV` bit being no proof), so no
//! load moves across a store or barrier that could change what it reads. No read of memory
//! (constant buffers too) is made again inside a loop deeper than its own definition, which
//! would read memory once per iteration; small trees of pure operations may be. The pass
//! keeps its work only if the program's peak pressure ([`Module::max_live`]'s registers)
//! drops.
//!
//! `BAREMETAL_SHADER_REMAT_V2` (Wave 12 W12-241, default off; [`V2`]) widens the limits:
//! `wide` copies bigger trees for more blocks ([`Limits`]) under a budget of
//! [`MAX_COPIES_LIMIT`] when `BAREMETAL_SHADER_REMAT_CAP` is unset; `cbuf` also lets a constant
//! buffer read go into a deeper loop, if every operand of the read is defined no deeper than
//! the read itself ([`Plan::invariant_constant_read`]) and no memory write, atomic, barrier
//! or other side-effecting call lies on any path between the original read and its copy
//! (including across loop backedges: on Metal a constant window can alias a UAV buffer).
//! Dynamic `createHandleFromHeap(..., nonUniform=false)` handles and reads using them never
//! rematerialize across blocks, preserving wave uniformity across reconvergence. Off, the
//! pass is as before.

use super::super::{FxHashMap, FxHashSet};

use super::super::census::{LiveRef, Pressure};
use super::super::wave_schedule::unchanging_read;
use super::super::{Const, Inst, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::{Effect, Tree, dominates, map_operands};
use crate::emit::{ROOT_CBV_SPACE, SLOT_SAMPLER_HEAP, SLOT_STRIDES, SLOT_VIEW_ADDRESSES, USER_DATA_SPACE};

/// `BAREMETAL_SHADER_REMAT_V2`'s mode ([`parse_v2`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V2 {
    /// Unset, empty, `0` or any other value: the limits before the switch.
    Off,
    /// `wide` (also `1` and `on`): [`Limits::of`]'s wider limits.
    Wide,
    /// `cbuf`: `wide`'s, and constant buffer reads into deeper loops.
    Cbuf,
}

impl V2 {
    /// What the shader cache hashes for the mode: `None` off (so within a build, off spellings
    /// hash identically to unset), and one spelling per mode on.
    pub(crate) fn key(self) -> Option<&'static str> {
        match self {
            V2::Off => None,
            V2::Wide => Some("wide"),
            V2::Cbuf => Some("cbuf"),
        }
    }
}

/// `BAREMETAL_SHADER_REMAT_V2`'s mode for a value (unset: `None`), trimmed and in any case.
/// Pure: the shader cache keys on it.
pub(crate) fn parse_v2(value: Option<&str>) -> V2 {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("wide" | "1" | "on") => V2::Wide,
        Some("cbuf") => V2::Cbuf,
        _ => V2::Off,
    }
}

/// The mode of this run ([`parse_v2`]), read once.
pub(crate) fn v2() -> V2 {
    #[cfg(test)]
    if let Some(mode) = TEST_V2.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<V2> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_v2(std::env::var("BAREMETAL_SHADER_REMAT_V2").ok().as_deref()))
}

/// `BAREMETAL_SHADER_REMAT_V3`'s mode (Wave 12 W12-265, default off; [`parse_v3`]).
///
/// Extends `REMAT_V2=cbuf` with LDS-only barrier & host-immutable SRV/CBV awareness in IR
/// rematerialization, plus Direct MSL dead-bool / redundant copy folding (`msl/bool_fold.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V3 {
    /// Unset, empty, `0`, `off`, or any unrecognized value: byte-exact identical to base.
    Off,
    /// `1` or `on`: full REMAT_V3 (IR remat enhancements + Direct MSL bool/copy folding).
    On,
    /// `remat`: ablation submode — IR remat enhancements only (no Direct MSL bool folding).
    Remat,
    /// `fold`: ablation submode — Direct MSL bool/copy folding only (IR remat unchanged).
    Fold,
}

impl V3 {
    /// What the shader cache hashes for the mode: `None` off (so off spellings hash identically
    /// to unset), and one canonical spelling per active mode.
    pub fn key(self) -> Option<&'static str> {
        match self {
            V3::Off => None,
            V3::On => Some("on"),
            V3::Remat => Some("remat"),
            V3::Fold => Some("fold"),
        }
    }

    /// Whether the IR remat enhancements (LDS-only barrier & host-immutable read awareness +
    /// `REMAT_V2=cbuf` limits) are active.
    pub fn remat_on(self) -> bool {
        matches!(self, V3::On | V3::Remat)
    }

    /// Whether Direct MSL dead-bool / redundant copy folding is active.
    pub fn fold_on(self) -> bool {
        matches!(self, V3::On | V3::Fold)
    }
}

/// `BAREMETAL_SHADER_REMAT_V3`'s mode for a value (unset: `None`), trimmed and in any case.
/// Pure: the shader cache keys on it.
pub fn parse_v3(value: Option<&str>) -> V3 {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on") => V3::On,
        Some("remat") => V3::Remat,
        Some("fold") => V3::Fold,
        _ => V3::Off,
    }
}

/// The `BAREMETAL_SHADER_REMAT_V3` mode of this run ([`parse_v3`]), read once.
pub fn v3() -> V3 {
    #[cfg(test)]
    if let Some(mode) = TEST_V3.get() {
        return mode;
    }
    
    static MODE: std::sync::OnceLock<V3> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_v3(std::env::var("BAREMETAL_SHADER_REMAT_V3").ok().as_deref()))
}

/// Effective `V2` mode when `BAREMETAL_SHADER_REMAT_V3` is also considered: when `v3.remat_on()`
/// is active, it cleanly activates `V2::Cbuf` limits.
pub(crate) fn effective_v2(v2_mode: V2, v3_mode: V3) -> V2 {
    if v3_mode.remat_on() { V2::Cbuf } else { v2_mode }
}

/// The pass's limits for one mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Limits {
    /// [`TREE_SIZE`]
    tree_size: usize,
    /// [`TREE_DEPTH`]
    tree_depth: u32,
    /// [`DEEPER_SIZE`]
    deeper_size: usize,
    /// [`PER_VALUE`]
    per_value: usize,
    /// Whether a constant buffer read may go into a deeper loop.
    constants_deeper: bool,
}

impl Limits {
    fn of(mode: V2) -> Limits {
        let base = Limits {
            tree_size: TREE_SIZE,
            tree_depth: TREE_DEPTH,
            deeper_size: DEEPER_SIZE,
            per_value: PER_VALUE,
            constants_deeper: false,
        };
        // (W12-228's X-ray: the base pass met its copy budget in 1,193 of 1,468 programs and
        // its per-value and tree limits in most others)
        let wide = Limits { tree_size: 16, tree_depth: 6, per_value: 64, ..base };
        match mode {
            V2::Off => base,
            V2::Wide => wide,
            V2::Cbuf => Limits { deeper_size: 16, constants_deeper: true, ..wide },
        }
    }
}

/// Programs with at most this many live 32-bit registers are left alone (headroom under
/// the host's 128).
pub(super) const GATE: u32 = 112;
/// A value moves only if it is live through a block where more than this many registers
/// are live at once, and is not read there.
const HOT: u32 = 64;
/// What is made again for one value in one block: at most this many instructions...
const TREE_SIZE: usize = 8;
/// ...of at most this many levels.
const TREE_DEPTH: u32 = 4;
/// Inside a loop deeper than the definition: at most this many instructions and no
/// buffer or texture load (nor, unless `BAREMETAL_SHADER_REMAT_V2=cbuf`, constant buffer read).
const DEEPER_SIZE: usize = 4;
/// At most this many blocks per value...
const PER_VALUE: usize = 8;
/// ...and this many instructions copied per program, unless `BAREMETAL_SHADER_REMAT_CAP` says
/// otherwise ([`max_copies`]; 64 before Wave 8).
const MAX_COPIES: usize = 256;
/// The most instructions `BAREMETAL_SHADER_REMAT_CAP` lets the pass copy per program.
const MAX_COPIES_LIMIT: usize = 4096;

/// The copy budget per program (Wave 7 W7-REMAT): `BAREMETAL_SHADER_REMAT_CAP`, a count held to at
/// most [`MAX_COPIES_LIMIT`]; `0`, `off` or `false` copy nothing; [`MAX_COPIES`] (256) when
/// unset, empty or not a count (`BAREMETAL_SHADER_REMAT_CAP=64` is the budget before Wave 8);
/// [`MAX_COPIES_LIMIT`] when unset or empty with `BAREMETAL_SHADER_REMAT_V2` on ([`cap_for`]).
/// Read once. Part of the translation: `victory-gpu`'s shader cache hashes the budget
/// [`parse_cap`] makes of the switch (`TRANSLATION_SWITCHES`), so spellings of one budget share
/// entries. Only REMAT (`BAREMETAL_SHADER_REMAT`, on unless `0`) reads it.
fn max_copies() -> usize {
    #[cfg(test)]
    if let Some(cap) = TEST_CAP.get() {
        return cap;
    }
    let cap = || cap_for(std::env::var("BAREMETAL_SHADER_REMAT_CAP").ok().as_deref(), effective_v2(v2(), v3()));
    // (the budget follows REMAT_V3, which a thread may override)
    if false {
        return cap();
    }
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(cap)
}

/// The budget [`max_copies`] reads: [`parse_cap`]'s, except that with `mode` on an unset or
/// empty `BAREMETAL_SHADER_REMAT_CAP` is [`MAX_COPIES_LIMIT`]. The shader cache hashes this
/// effective mode-dependent budget so an unset cap (`4096`) and an explicit `256` never collide.
pub(crate) fn cap_for(value: Option<&str>, mode: V2) -> usize {
    match value.map(str::trim) {
        None | Some("") if mode != V2::Off => MAX_COPIES_LIMIT,
        _ => parse_cap(value),
    }
}

/// `BAREMETAL_SHADER_REMAT_CAP`'s budget ([`max_copies`]). Pure: the shader cache keys on it.
pub(crate) fn parse_cap(value: Option<&str>) -> usize {
    let Some(value) = value.map(str::trim) else { return MAX_COPIES };
    if ["off", "false"].iter().any(|off| value.eq_ignore_ascii_case(off)) {
        return 0;
    }
    value.parse::<usize>().map_or(MAX_COPIES, |n| n.min(MAX_COPIES_LIMIT))
}

#[cfg(test)]
thread_local! {
    static TEST_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TEST_V2: std::cell::Cell<Option<V2>> = const { std::cell::Cell::new(None) };
    static TEST_V3: std::cell::Cell<Option<V3>> = const { std::cell::Cell::new(None) };
}

/// Whether any block backward-reachable from `preds[target_b]` without crossing `def_b`
/// (excluding `def_b`, including `target_b` if `target_b` lies in a loop not containing `def_b`)
/// contains a memory write, atomic, barrier or side-effecting call.
fn intermediate_has_fence(
    preds: &[Vec<usize>],
    first_fence: &[Option<usize>],
    cache: &mut FxHashMap<(usize, usize), bool>,
    def_b: usize,
    target_b: usize,
) -> bool {
    if let Some(&res) = cache.get(&(def_b, target_b)) {
        return res;
    }
    let mut seen = FxHashSet::default();
    let mut work = Vec::new();
    for &p in &preds[target_b] {
        if p != def_b && seen.insert(p) {
            work.push(p);
        }
    }
    let mut found = false;
    while let Some(x) = work.pop() {
        if first_fence[x].is_some() {
            found = true;
            break;
        }
        for &p in &preds[x] {
            if p != def_b && seen.insert(p) {
                work.push(p);
            }
        }
    }
    cache.insert((def_b, target_b), found);
    found
}

/// What one value needs to be made again in one block.
struct Plan<'a> {
    /// The values live where it is made: used as they are.
    avail: LiveRef<'a>,
    /// Values already moved: made again rather than kept live.
    moved: &'a FxHashSet<u32>,
    effects: &'a [Effect],
    writes: bool,
    /// Whether the module contains any memory write, atomic, barrier or side-effecting call.
    any_fence: bool,
    /// Per block: original-body index of its first/last fence, if any.
    first_fence: &'a [Option<usize>],
    last_fence: &'a [Option<usize>],
    /// Per block: CFG predecessors (reachable blocks).
    preds: &'a [Vec<usize>],
    /// Cached intermediate-block fence reachability for `(def_b, target_b)`.
    fence_cache: &'a mut FxHashMap<(usize, usize), bool>,
    /// Per instruction: the block that holds it.
    def_block: &'a [usize],
    /// Per instruction: original-body index threshold for fences strictly after it.
    def_after_pos: &'a [usize],
    /// Per block: its loop depth.
    loop_depth: &'a [u32],
    /// The target block and original-body insertion slot.
    target_block: usize,
    target_slot: usize,
    /// The loop depth of the block the copies go into.
    target_depth: u32,
    limits: Limits,
    /// Whether `BAREMETAL_SHADER_REMAT_V3` IR remat enhancements are active.
    v3_remat: bool,
    /// The instructions to copy, each after its operands.
    nodes: Vec<u32>,
    /// Instructions taken whose operands are still being taken (counted against
    /// [`TREE_SIZE`] with `nodes`).
    open: usize,
    /// The live values the copies read.
    leaves: Vec<u32>,
}

impl Plan<'_> {
    fn take(&mut self, m: &Module, id: u32, root: bool, depth: u32) -> bool {
        if !root && self.avail.contains(id) && !self.moved.contains(&id) {
            if !self.leaves.contains(&id) {
                self.leaves.push(id);
            }
            return true;
        }
        if self.nodes.contains(&id) {
            return true;
        }
        if depth == 0 || self.nodes.len() + self.open >= self.limits.tree_size {
            return false;
        }
        match m.copyable(id, self.effects, self.writes, self.v3_remat) {
            // (a read of memory never goes into a loop deeper than its own definition's,
            //  except a write-free invariant constant buffer read under `cbuf`, or a
            //  provably host-immutable read under `REMAT_V3`)
            Some(true) => {
                let host_imm = self.v3_remat && m.is_host_immutable_read(id, self.effects);
                if !host_imm && self.is_cbuf_load(m, id) && !self.cbuf_path_write_free(id) {
                    return false;
                }
                // (a definition of no known block counts as outside every loop)
                let home = self
                    .def_block
                    .get(id as usize)
                    .and_then(|&b| self.loop_depth.get(b))
                    .copied()
                    .unwrap_or(0);
                if self.target_depth > home
                    && !(self.limits.constants_deeper && self.invariant_constant_read(m, id, home))
                {
                    return false;
                }
            }
            Some(false) => {}
            None => return false,
        }
        self.open += 1;
        let mut fine = true;
        for_each_operand(&m.insts[id as usize].op, |v| {
            if fine && let V::Inst(i) = v {
                fine = self.take(m, i, false, depth - 1);
            }
        });
        self.open -= 1;
        if fine {
            self.nodes.push(id);
        }
        fine
    }

    fn is_cbuf_load(&self, m: &Module, id: u32) -> bool {
        matches!(
            &m.insts[id as usize].op,
            Op::Call(f, _)
                if m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
                    && matches!(self.effects[*f as usize], Effect::Pure)
        )
    }

    /// Whether no memory write, atomic, barrier or other side-effecting call can execute on
    /// any path between the definition of `id` and `(self.target_block, self.target_slot)`
    /// (including across any backedge of a loop containing `self.target_block` that does not
    /// re-execute `def_b`). Required because on Metal a constant window can alias a UAV buffer.
    fn cbuf_path_write_free(&mut self, id: u32) -> bool {
        if !self.any_fence {
            return true;
        }
        let Some(&def_b) = self.def_block.get(id as usize) else { return false };
        if def_b == usize::MAX || def_b == self.target_block {
            return false;
        }
        let after = self.def_after_pos.get(id as usize).copied().unwrap_or(0);
        if self.last_fence[def_b].is_some_and(|w| w >= after) {
            return false;
        }
        if self.first_fence[self.target_block].is_some_and(|w| w < self.target_slot) {
            return false;
        }
        !intermediate_has_fence(
            self.preds,
            self.first_fence,
            self.fence_cache,
            def_b,
            self.target_block,
        )
    }

    /// Whether `id` is a constant buffer read (`dx.op.cbufferLoadLegacy`, [`Effect::Pure`])
    /// — or, under `REMAT_V3`, a host-immutable metadata root SRV read (`SLOT_STRIDES`,
    /// `SLOT_VIEW_ADDRESSES`, `SLOT_SAMPLER_HEAP`) — every operand of which is a constant or
    /// defined no deeper than `home`, the read's own loop depth, and whose path to the target is
    /// free of any relevant memory write/atomic/barrier.
    fn invariant_constant_read(&self, m: &Module, id: u32, home: u32) -> bool {
        let Op::Call(f, args) = &m.insts[id as usize].op else { return false };
        let is_cbuf = m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
            && matches!(self.effects[*f as usize], Effect::Pure);
        let is_host_srv = self.v3_remat && m.is_host_immutable_srv(id);
        if !is_cbuf && !is_host_srv {
            return false;
        }
        args.iter().all(|&v| match v {
            V::Inst(i) => self
                .def_block
                .get(i as usize)
                .and_then(|&b| self.loop_depth.get(b))
                .is_some_and(|&d| d <= home),
            _ => true,
        })
    }
}

impl Module {
    /// See the module's documentation. Whether the module changed.
    #[cfg(test)]
    pub(super) fn remat(&mut self) -> bool {
        self.remat_with(&mut None)
    }

    /// See the module's documentation, reusing and updating a cached [`Pressure`] across passes.
    pub(super) fn remat_with(&mut self, pressure: &mut Option<Pressure>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let before = match pressure.take() {
            Some(p) => p,
            None => match self.try_pressure() {
                Some(p) => p,
                None => return false,
            },
        };
        if before.max <= 2 * GATE {
            *pressure = Some(before);
            return false;
        }
        let v3_remat = v3().remat_on();
        let cap = max_copies();
        let limits = Limits::of(effective_v2(v2(), v3()));
        let tree = self.dominator_tree();
        let depth = self.loop_depths(&tree);
        let effects = self.effects();
        let writes = self.writes_memory();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut orig_pos = vec![0usize; self.insts.len()];
        let mut def_after_pos = vec![0usize; self.insts.len()];
        let orig_len: Vec<usize> = self.blocks.iter().map(|b| b.body.len()).collect();
        let mut first_fence = vec![None; self.blocks.len()];
        let mut last_fence = vec![None; self.blocks.len()];
        let mut last_dev_write = vec![None; self.blocks.len()];
        let mut any_fence = false;
        for &b in &tree.order {
            for &i in &self.blocks[b].phis {
                def_block[i as usize] = b;
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                def_block[i as usize] = b;
                orig_pos[i as usize] = k;
                def_after_pos[i as usize] = k + 1;
                if self.is_device_write(i, &effects) {
                    last_dev_write[b] = Some(k);
                }
            }
        }
        let mut succ_reaches_dev_write = vec![false; self.blocks.len()];
        let mut dw_work: Vec<usize> = tree
            .order
            .iter()
            .copied()
            .filter(|&b| last_dev_write[b].is_some())
            .collect();
        let has_any_device_write = !dw_work.is_empty();
        while let Some(w) = dw_work.pop() {
            for &p in &tree.preds[w] {
                if !succ_reaches_dev_write[p] {
                    succ_reaches_dev_write[p] = true;
                    dw_work.push(p);
                }
            }
        }
        for &b in &tree.order {
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                let dev_write_after =
                    last_dev_write[b].is_some_and(|w| w > k) || succ_reaches_dev_write[b];
                if self.device_fence(i, &effects, v3_remat, dev_write_after, has_any_device_write) {
                    first_fence[b].get_or_insert(k);
                    last_fence[b] = Some(k);
                    any_fence = true;
                }
            }
        }
        // Per value: each other block that reads it, with the first of its instructions
        // that does (none: only its branch or a successor's phi does). Also record the exact
        // reading instructions and successor phis per `(block, value)` so replacement is O(uses).
        let mut uses: FxHashMap<u32, Vec<(usize, Option<u32>)>> = FxHashMap::default();
        let mut block_uses: FxHashMap<(usize, u32), Vec<u32>> = FxHashMap::default();
        let mut phi_uses: FxHashMap<(usize, u32), Vec<u32>> = FxHashMap::default();
        let mut note = |v: V, b: usize, at: Option<u32>| {
            let V::Inst(i) = v else { return };
            if def_block.get(i as usize).is_none_or(|&d| d == b || d == usize::MAX) {
                return;
            }
            let list = uses.entry(i).or_default();
            if list.last().is_none_or(|&(u, _)| u != b) {
                list.push((b, at));
            }
            if let Some(user) = at {
                let bu = block_uses.entry((b, i)).or_default();
                if bu.last() != Some(&user) {
                    bu.push(user);
                }
            }
        };
        for &b in &tree.order {
            let block = &self.blocks[b];
            for &i in &block.body {
                for_each_operand(&self.insts[i as usize].op, |v| note(v, b, Some(i)));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                note(c, b, None);
            }
            for &s in successors(block.term).iter() {
                for &phi in &self.blocks[s].phis {
                    let Op::Phi(args) = &self.insts[phi as usize].op else { continue };
                    for &(v, from) in args {
                        if from == b {
                            note(v, b, None);
                            if let V::Inst(i) = v
                                && def_block.get(i as usize).is_some_and(|&d| d != b && d != usize::MAX)
                            {
                                let pu = phi_uses.entry((b, i)).or_default();
                                if pu.last() != Some(&phi) {
                                    pu.push(phi);
                                }
                            }
                        }
                    }
                }
            }
        }

        // The values worth moving, most register-time in hot blocks first.
        let hot_blocks: Vec<usize> = tree
            .order
            .iter()
            .copied()
            .filter(|&b| before.peak[b] > 2 * HOT)
            .collect();
        let mut candidates = Vec::new();
        for &d in &tree.order {
            for &i in &self.blocks[d].body {
                crate::budget::tick();
                let Some(list) = uses.get(&i) else { continue };
                if list.len() > limits.per_value || self.copyable(i, &effects, writes, v3_remat).is_none() {
                    continue;
                }
                let through: u64 = hot_blocks
                    .iter()
                    .filter(|&&b| {
                        before.live_in_contains(b, i) && !list.iter().any(|&(u, _)| u == b)
                    })
                    .map(|&b| u64::from(before.peak[b]))
                    .sum();
                if through > 0 {
                    let halves = u64::from(self.halves(self.insts[i as usize].ty));
                    candidates.push((through * halves, i));
                }
            }
        }
        if candidates.is_empty() {
            *pressure = Some(before);
            return false;
        }
        if v3_remat {
            // Stable sort preserves deterministic `(tree.order, body)` order on score ties
            // instead of tie-breaking by `Module::insts` index `i`.
            candidates.sort_by_key(|&(score, _)| std::cmp::Reverse(score));
        } else {
            candidates.sort_unstable_by_key(|&(score, i)| (std::cmp::Reverse(score), i));
        }

        let clone_bytes =
            self.insts.len().saturating_add(cap).saturating_mul(std::mem::size_of::<Inst>());
        if !crate::budget::fits_alloc_bytes(clone_bytes) {
            crate::budget::note_pass_skipped();
            *pressure = Some(before);
            return false;
        }
        let saved = (self.insts.clone(), self.blocks.clone());
        // Values copies read as they are: never moved after (a copy made before a
        // value's first reader would read the moved value before it is made).
        let mut pinned = FxHashSet::default();
        let mut moved = FxHashSet::default();
        // Copies made so far: (block, original) -> (copy, original-body insertion slot).
        let mut made: FxHashMap<(usize, u32), (u32, usize)> = FxHashMap::default();
        let mut inserts: Vec<Vec<(usize, u32)>> = vec![Vec::new(); self.blocks.len()];
        let mut fence_cache: FxHashMap<(usize, usize), bool> = FxHashMap::default();
        let mut copied = 0;
        for (_, v) in candidates {
            let list = &uses[&v];
            if pinned.contains(&v) || list.len() > limits.per_value {
                continue;
            }
            let home = depth[def_block[v as usize]];
            let mut plans = Vec::with_capacity(list.len());
            for &(b, first) in list {
                crate::budget::tick();
                let slot = Self::copy_place(&orig_pos, &orig_len, b, first);
                let mut plan = Plan {
                    avail: if first.is_some() { before.live_in(b) } else { before.live_out(b) },
                    moved: &moved,
                    effects: &effects,
                    writes,
                    any_fence,
                    first_fence: &first_fence,
                    last_fence: &last_fence,
                    preds: &tree.preds,
                    fence_cache: &mut fence_cache,
                    def_block: &def_block,
                    def_after_pos: &def_after_pos,
                    loop_depth: &depth,
                    target_block: b,
                    target_slot: slot,
                    target_depth: depth[b],
                    limits,
                    v3_remat,
                    nodes: Vec::new(),
                    open: 0,
                    leaves: Vec::new(),
                };
                if !plan.take(self, v, true, limits.tree_depth)
                    || (depth[b] > home && plan.nodes.len() > limits.deeper_size)
                {
                    break;
                }
                plans.push((b, slot, plan.nodes, plan.leaves));
            }
            if plans.len() != list.len() {
                continue;
            }
            let cost: usize = plans
                .iter()
                .map(|(b, slot, nodes, _)| Self::copies_needed(*b, *slot, nodes, &made))
                .sum();
            if copied + cost > cap {
                continue;
            }
            for (b, slot, nodes, leaves) in plans {
                crate::budget::tick_insts(self.insts.len());
                pinned.extend(leaves);
                let (copy, n) = self.copy_into(b, slot, &nodes, &mut made, &mut inserts[b]);
                copied += n;
                // (copies are defined in `b` before `slot`: a later value's tree may read them)
                def_block.resize(self.insts.len(), b);
                def_after_pos.resize(self.insts.len(), slot);
                self.replace_reads(b, v, copy, &block_uses, &phi_uses);
            }
            moved.insert(v);
        }
        debug_assert!(copied <= cap);
        for (b, mut list) in inserts.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            list.sort_by_key(|&(slot, _)| slot);
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old.len() + list.len());
            let mut ins = list.into_iter().peekable();
            for (k, inst) in old.into_iter().enumerate() {
                while let Some((_, c)) = ins.next_if(|&(slot, _)| slot == k) {
                    new_body.push(c);
                }
                new_body.push(inst);
            }
            for (_, c) in ins {
                new_body.push(c);
            }
            self.blocks[b].body = new_body;
        }
        if copied == 0 {
            (self.insts, self.blocks) = saved;
            *pressure = Some(before);
            return false;
        }
        let Some(after) = self.try_pressure() else {
            (self.insts, self.blocks) = saved;
            *pressure = Some(before);
            return false;
        };
        // (in the registers `max_live` gives: a half less that rounds to the same count is no gain)
        if after.max.div_ceil(2) >= before.max.div_ceil(2) {
            (self.insts, self.blocks) = saved;
            *pressure = Some(before);
            return false;
        }
        *pressure = Some(after);
        true
    }

    /// Whether `id` may write device/UAV memory (any `Effect::Writes` call other than
    /// `dx.op.barrier`, any non-local `Op::Store`, or any non-local atomic).
    fn is_device_write(&self, id: u32, effects: &[Effect]) -> bool {
        match &self.insts[id as usize].op {
            Op::Call(f, _) => {
                effects[*f as usize] == Effect::Writes
                    && self.funcs[*f as usize].name != "dx.op.barrier"
            }
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                !matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 0 | 3))
            }
            _ => false,
        }
    }

    /// Whether `id` is a `dx.op.barrier` whose constant mode has neither `SyncThreadGroup` (bit 0)
    /// nor any device/UAV fence bits (bits 1|2), i.e. `mode == 0 || mode == 8` (`TGSMFence` only).
    /// Such a barrier neither synchronizes threadgroup execution nor orders device memory.
    pub(super) fn is_lds_fence_only_barrier(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return false;
        }
        args.get(1)
            .and_then(|&m| self.int_value(m))
            .is_some_and(|m| m >= 0 && (m & !8) == 0)
    }

    /// Whether `id` is a `dx.op.barrier` whose constant mode has no device/UAV memory fence
    /// bits (`mode >= 0 && (mode & !9) == 0`, i.e., only `SyncThreadGroup` bit 0 and/or
    /// `TGSMFence` bit 3). When bit 0 (`SyncThreadGroup`) is set, it establishes cross-thread
    /// happens-before across the threadgroup, so it may only be exempted for guest CBVs when no
    /// device write is reachable after it in the CFG.
    pub(super) fn is_lds_only_barrier(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return false;
        }
        args.get(1)
            .and_then(|&m| self.int_value(m))
            .is_some_and(|m| m >= 0 && (m & !9) == 0)
    }

    /// Whether `id` is an atomic on private (`0`) or groupshared (`3`) memory, which cannot
    /// alias any device buffer or constant buffer directly, though it can synchronize threads if
    /// the module contains any device write.
    fn is_local_atomic(&self, id: u32) -> bool {
        match &self.insts[id as usize].op {
            Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 0 | 3))
            }
            _ => false,
        }
    }

    /// Fence predicate for CBV rematerialization: when `lds_barrier_aware` (`REMAT_V3`),
    /// unconditionally exempts `TGSMFence`-only barriers (`mode == 0 || mode == 8`), exempts
    /// `SyncThreadGroup` LDS-only barriers (`mode == 1 || mode == 9`) ONLY when no device write
    /// is reachable after the barrier (`!dev_write_after`), and exempts local atomics ONLY when
    /// the module has no device writes (`!has_any_device_write`). Keeps all UAV stores, device
    /// atomics, device-memory barriers (`mode & 6 != 0` or non-constant), and other
    /// `Effect::Writes` calls as fences.
    fn device_fence(
        &self,
        id: u32,
        effects: &[Effect],
        lds_barrier_aware: bool,
        dev_write_after: bool,
        has_any_device_write: bool,
    ) -> bool {
        if !self.fence(id, effects) {
            return false;
        }
        if !lds_barrier_aware {
            return true;
        }
        if self.is_lds_fence_only_barrier(id) {
            return false;
        }
        if !dev_write_after && self.is_lds_only_barrier(id) {
            return false;
        }
        if !has_any_device_write && self.is_local_atomic(id) {
            return false;
        }
        true
    }

    /// Decodes a `createHandleFromBinding` handle (optionally wrapped in `dx.op.annotateHandle`)
    /// into `(lower, upper, space, class, index)`. Returns `None` for heap handles, non-constant
    /// bindings, or anything else.
    fn bound_handle_info(&self, mut h: V) -> Option<(i64, i64, i64, i64, i64)> {
        if let V::Inst(a) = h
            && let Op::Call(f, args) = &self.insts[a as usize].op
            && self.funcs[*f as usize].name == "dx.op.annotateHandle"
        {
            h = *args.get(1)?;
        }
        let V::Inst(c) = h else { return None };
        let Op::Call(f, args) = &self.insts[c as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return None;
        }
        let &V::Const(bind) = args.get(1)? else { return None };
        let &index = args.get(2)?;
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else { return None };
        let lower = self.int_value(V::Const(*fields.first()?))?;
        let upper = self.int_value(V::Const(*fields.get(1)?))?;
        let space = self.int_value(V::Const(*fields.get(2)?))?;
        let class = self.int_value(V::Const(*fields.get(3)?))?;
        let idx = self.int_value(index)?;
        Some((lower, upper, space, class, idx))
    }

    /// Whether `id` is a `dx.op.cbufferLoadLegacy` on the host's inline user-data CBV (`b0` in
    /// `USER_DATA_SPACE`), which is strictly host-uploaded and never writable by any shader UAV.
    fn is_user_data_cbv(&self, id: u32, effects: &[Effect]) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        if !self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
            || !matches!(effects[*f as usize], Effect::Pure)
        {
            return false;
        }
        let Some(&h) = args.get(1) else { return false };
        self.bound_handle_info(h) == Some((0, 0, i64::from(USER_DATA_SPACE), 2, 0))
    }

    /// Whether `id` is a `dx.op.rawBufferLoad.*` on one of the host-owned read-only metadata
    /// root SRV tables (`SLOT_STRIDES` `t255`, `SLOT_VIEW_ADDRESSES` `t240`, `SLOT_SAMPLER_HEAP`
    /// `t241` in `ROOT_CBV_SPACE`, class `0` SRV). Explicitly excludes `SLOT_MEMORY`,
    /// `SLOT_FAULTS`, guest root SRVs, and all descriptor-heap handles.
    pub(super) fn is_host_immutable_srv(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(&h) = args.get(1) else { return false };
        let Some((lower, upper, space, class, idx)) = self.bound_handle_info(h) else {
            return false;
        };
        if class != 0 || lower != upper || idx != lower {
            return false;
        }
        if space == i64::from(crate::emit::MEMORY_SPACE) {
            // BareMetal's immutable host metadata tables in MEMORY_SPACE=2:
            // t1 (view addresses), t2 (view marks), t3 (sampler words).
            return matches!(lower, 1 | 2 | 3);
        }
        if space != i64::from(ROOT_CBV_SPACE) {
            return false;
        }
        matches!(
            lower as u8,
            SLOT_STRIDES | SLOT_VIEW_ADDRESSES | SLOT_SAMPLER_HEAP
        ) && (0..=255).contains(&lower)
    }

    /// Whether `id` reads strictly host-immutable memory (user-data CBV `b0` or host metadata
    /// root SRVs `SLOT_STRIDES`/`SLOT_VIEW_ADDRESSES`/`SLOT_SAMPLER_HEAP`) that no shader UAV
    /// store or barrier can ever mutate.
    fn is_host_immutable_read(&self, id: u32, effects: &[Effect]) -> bool {
        self.is_user_data_cbv(id, effects) || self.is_host_immutable_srv(id)
    }

    /// Whether `id` may be made again: `Some(true)` for a read of memory the dispatch does
    /// not change (a constant buffer, or a buffer or texture load: [`unchanging_read`]),
    /// `Some(false)` for a pure operation. Never a derivative ([`Module::reads_quad`]) or a
    /// dynamic `nonUniform=false` heap handle or any instruction consuming one.
    fn copyable(&self, id: u32, effects: &[Effect], writes: bool, v3_remat: bool) -> Option<bool> {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Extract(..) | Op::Gep(..) => {
                Some(false)
            }
            Op::Select(_, t, e) => {
                if self.uses_dynamic_uniform_heap_handle(*t)
                    || self.uses_dynamic_uniform_heap_handle(*e)
                {
                    None
                } else {
                    Some(false)
                }
            }
            Op::Call(f, args) => {
                if self.uses_dynamic_uniform_heap_handle(V::Inst(id))
                    || args.iter().any(|&a| self.uses_dynamic_uniform_heap_handle(a))
                {
                    return None;
                }
                match effects[*f as usize] {
                    _ if self.reads_quad(*f, args) => None,
                    Effect::Pure if self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy") => {
                        Some(true)
                    }
                    Effect::Pure => Some(false),
                    Effect::Reads
                        if unchanging_read(self, &self.funcs[*f as usize].name, args, writes)
                            || (v3_remat && self.is_host_immutable_srv(id)) =>
                    {
                        Some(true)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Where [`Module::copy_into`] puts copies in `b` (as an original-body slot): before
    /// `first`, or at `b`'s end.
    fn copy_place(orig_pos: &[usize], orig_len: &[usize], b: usize, first: Option<u32>) -> usize {
        match first {
            Some(i) => orig_pos[i as usize],
            None => orig_len[b],
        }
    }

    /// A copy `made` earlier in `b` at or before `slot` of `id`.
    fn made_before(b: usize, slot: usize, id: u32, made: &FxHashMap<(usize, u32), (u32, usize)>) -> Option<u32> {
        let &(c, at) = made.get(&(b, id))?;
        (at <= slot).then_some(c)
    }

    /// How many instructions [`Module::copy_into`] would add for these arguments.
    fn copies_needed(
        b: usize,
        slot: usize,
        nodes: &[u32],
        made: &FxHashMap<(usize, u32), (u32, usize)>,
    ) -> usize {
        nodes.iter().filter(|&&id| Self::made_before(b, slot, id, made).is_none()).count()
    }

    /// Queues copies of `nodes` (each after its operands; the last is the value) into `b`
    /// before `slot`; gives the copy of the value and how many instructions were added. A
    /// copy `made` earlier in the block at or before `slot` is used again.
    fn copy_into(
        &mut self,
        b: usize,
        slot: usize,
        nodes: &[u32],
        made: &mut FxHashMap<(usize, u32), (u32, usize)>,
        inserts: &mut Vec<(usize, u32)>,
    ) -> (V, usize) {
        let mut copies = FxHashMap::default();
        let mut added = 0;
        for &id in nodes {
            // (the copies this call adds are of other instructions: `made` before them stays)
            if let Some(c) = Self::made_before(b, slot, id, made) {
                copies.insert(id, V::Inst(c));
                continue;
            }
            let mut op = self.insts[id as usize].op.clone();
            map_operands(&mut op, |v| match v {
                V::Inst(i) => copies.get(&i).copied().unwrap_or(v),
                v => v,
            });
            let ty = self.insts[id as usize].ty;
            let c = self.append_inst(Inst { ty, op });
            inserts.push((slot, c));
            added += 1;
            made.insert((b, id), (c, slot));
            copies.insert(id, V::Inst(c));
        }
        (copies[nodes.last().expect("a value")], added)
    }

    /// Reads of `v` in `b` (its recorded body readers, its branch, its successors' recorded
    /// phi inputs from it) read `copy` instead.
    fn replace_reads(
        &mut self,
        b: usize,
        v: u32,
        copy: V,
        block_uses: &FxHashMap<(usize, u32), Vec<u32>>,
        phi_uses: &FxHashMap<(usize, u32), Vec<u32>>,
    ) {
        let target = V::Inst(v);
        let swap = |x: V| if x == target { copy } else { x };
        if let Some(users) = block_uses.get(&(b, v)) {
            for &i in users {
                map_operands(&mut self.insts[i as usize].op, swap);
            }
        }
        if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
            self.blocks[b].term = Some(Term::CondBr(swap(c), t, f));
        }
        if let Some(phis) = phi_uses.get(&(b, v)) {
            for &phi in phis {
                if let Op::Phi(args) = &mut self.insts[phi as usize].op {
                    for (x, from) in args {
                        if *from == b {
                            *x = swap(*x);
                        }
                    }
                }
            }
        }
    }

    /// Per block: how many natural loops hold it.
    pub(super) fn loop_depths(&self, tree: &Tree) -> Vec<u32> {
        let n = self.blocks.len();
        let mut latches: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches.entry(s).or_default().push(b);
                }
            }
        }
        let mut depth = vec![0; n];
        for (header, latches) in latches {
            let mut inside = vec![false; n];
            inside[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !std::mem::replace(&mut inside[latch], true) {
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !std::mem::replace(&mut inside[p], true) {
                        work.push(p);
                    }
                }
            }
            for (d, &i) in depth.iter_mut().zip(&inside) {
                *d += u32::from(i);
            }
        }
        depth
    }
}

#[cfg(test)]
mod tests {
    use super::super::FxHashMap;

    use super::super::super::{Attr, Bin, Module, Op, Term, Ty, V, for_each_operand};
    use super::super::{DEAD, REMAT, dominates};

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Read {
        /// A constant buffer.
        Constants,
        /// A read-only view.
        Srv,
        /// A UAV the program stores to.
        Uav,
        /// A descriptor heap view annotated without `IsUAV`, as the lowering annotates a load
        /// from a heap descriptor it does not know (a store to it would have the bit).
        HeapSrv,
        /// No memory: a derivative (`dx.op.unary` opcode 83, ddx) of a constant.
        Derivative,
    }

    const N: u32 = 30;
    const MID: u32 = 90;

    /// An RDNA-style hoisted program: the entry reads `reads` values through `read` (as the
    /// console's compiler hoists scalar loads), a middle block loads `mid_loads` values from
    /// groupshared memory, and the last block (a loop when `in_loop`) adds them all up and
    /// stores the sum through a UAV. All `reads + mid_loads` values are live in the middle
    /// block. Gives the module and its entry and last blocks.
    fn hoisted(read: Read, in_loop: bool, reads: u32, mid_loads: u32) -> (Module, usize, usize) {
        let mut m = Module::default();
        let entry = m.new_block();
        let mid = m.new_block();
        let last = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let constants =
            declare(&mut m, "dx.op.cbufferLoadLegacy.i32", cbuf, vec![int, handle, int], Attr::ReadOnly);
        let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
        let i1 = m.int(1);
        let heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1, i1], Attr::ReadNone);
        let unary = declare(&mut m, "dx.op.unary.i32", int, vec![int, int], Attr::ReadNone);
        let view = |m: &mut Module, at: usize, n: u32, kind: u32| {
            let (opcode, index) = (m.i32(217), m.i32(n));
            let h = m.call(at, bind, vec![opcode, index]);
            let fields = [m.i32(kind), m.i32(0)];
            let p = m.aggregate(props, &fields);
            let opcode = m.i32(216);
            m.call(at, annotate, vec![opcode, h, p])
        };
        let source = match read {
            Read::HeapSrv => {
                let (opcode, index, no) = (m.i32(218), m.i32(0), m.bool(false));
                let h = m.call(entry, heap, vec![opcode, index, no, no]);
                let fields = [m.i32(11), m.i32(0)];
                let p = m.aggregate(props, &fields);
                let opcode = m.i32(216);
                m.call(entry, annotate, vec![opcode, h, p])
            }
            Read::Constants => view(&mut m, entry, 0, 13),
            Read::Srv | Read::Derivative => view(&mut m, entry, 0, 11),
            Read::Uav => view(&mut m, entry, 0, 11 | 0x1000),
        };
        let values: Vec<V> = (0..reads)
            .map(|k| {
                let index = m.i32(k);
                let r = match read {
                    Read::Derivative => {
                        let opcode = m.i32(83);
                        return m.call(entry, unary, vec![opcode, index]);
                    }
                    Read::Constants => {
                        let opcode = m.i32(59);
                        m.call(entry, constants, vec![opcode, source, index])
                    }
                    _ => {
                        let opcode = m.i32(139);
                        m.call(entry, load, vec![opcode, source, index])
                    }
                };
                m.extract(entry, r, 0)
            })
            .collect();
        m.terminate(entry, Term::Br(mid));
        let lds_ty = m.array(mid_loads, int);
        let lds = m.global("lds", lds_ty, 3);
        let others: Vec<V> = (0..mid_loads)
            .map(|k| {
                let index = m.i32(k);
                let at = m.element(mid, lds, index);
                m.load(mid, at)
            })
            .collect();
        m.terminate(mid, Term::Br(last));
        // (the UAV written is made where it is written: only the reads are hoisted)
        let uav = view(&mut m, last, 1, 11 | 0x1000);
        let mut sum = m.i32(0);
        for &a in &values {
            sum = m.bin(last, Bin::Add, sum, a);
        }
        for &b in &others {
            sum = m.bin(last, Bin::Add, sum, b);
        }
        let (opcode, zero) = (m.i32(140), m.i32(0));
        m.call(last, store, vec![opcode, uav, zero, sum]);
        if in_loop {
            let exit = m.new_block();
            let again = m.bool(true);
            m.terminate(last, Term::CondBr(again, last, exit));
            m.terminate(exit, Term::Ret);
        } else {
            m.terminate(last, Term::Ret);
        }
        (m, entry, last)
    }

    /// Calls in block `b` of functions whose names start with `name`.
    fn calls(m: &Module, b: usize, name: &str) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(name)))
            .count()
    }

    /// Every value read is defined where every path to the read has run its definition.
    fn assert_dominance(m: &Module) {
        let tree = m.dominator_tree();
        let mut at = FxHashMap::default();
        for &b in &tree.order {
            for &i in &m.blocks[b].phis {
                at.insert(i, (b, 0));
            }
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                at.insert(i, (b, k + 1));
            }
        }
        let check = |v: V, b: usize, k: usize| {
            if let V::Inst(i) = v {
                let (d, dk) = *at.get(&i).unwrap_or_else(|| panic!("{i} read in {b} is not placed"));
                assert!(if d == b { dk < k } else { dominates(&tree.idom, d, b) }, "{i} read in {b}");
            }
        };
        for &b in &tree.order {
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| check(v, b, k + 1));
            }
            if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
                check(c, b, usize::MAX);
            }
            for &phi in &m.blocks[b].phis {
                let Op::Phi(args) = &m.insts[phi as usize].op else { unreachable!() };
                for &(v, from) in args {
                    check(v, from, usize::MAX);
                }
            }
        }
    }

    #[test]
    fn hoisted_reads_move_to_their_readers_only_where_memory_cannot_change() {
        let old = super::TEST_CAP.replace(Some(64));
        let old_v2 = super::TEST_V2.replace(Some(super::V2::Off));
        for (read, in_loop, moves) in [
            (Read::Constants, false, true),
            // (no read of memory goes into a deeper loop, a constant buffer's neither)
            (Read::Constants, true, false),
            (Read::Srv, false, true),
            (Read::Srv, true, false),
            // (a UAV the program stores to may change between the two places)
            (Read::Uav, false, false),
            // (a heap view's clear `IsUAV` is no proof: the program stores through the heap)
            (Read::HeapSrv, false, false),
            // (a derivative made again under other lanes would read other lanes' values)
            (Read::Derivative, false, false),
        ] {
            let (mut m, entry, last) = hoisted(read, in_loop, N, MID);
            let name = match read {
                Read::Constants => "dx.op.cbufferLoadLegacy",
                Read::Derivative => "dx.op.unary",
                _ => "dx.op.rawBufferLoad",
            };
            let before = m.max_live();
            assert!(before > super::GATE, "{read:?}: {before}");
            m.optimise(REMAT | DEAD);
            let after = m.max_live();
            if moves {
                assert!(after < before, "{read:?} in loop {in_loop}: {before} -> {after}");
                assert_eq!(calls(&m, entry, name), 0, "{read:?}");
                assert_eq!(calls(&m, last, name), N as usize, "{read:?}");
                // (the read view's handle is made once in the last block, for every read, next
                // to the UAV's own; none is left in the entry)
                assert_eq!(calls(&m, last, "dx.op.annotateHandle"), 2, "{read:?}");
                assert_eq!(calls(&m, entry, "dx.op.annotateHandle"), 0, "{read:?}");
            } else {
                assert_eq!(after, before, "{read:?} in loop {in_loop}");
                assert!(!m.remat(), "{read:?} in loop {in_loop}");
                assert_eq!(calls(&m, entry, name), N as usize, "{read:?}");
                assert_eq!(calls(&m, last, name), 0, "{read:?}");
            }
            assert_dominance(&m);
        }
        super::TEST_V2.set(old_v2);
        super::TEST_CAP.set(old);
    }

    #[test]
    fn remat_caps_total_copied_instructions() {
        let old = super::TEST_CAP.replace(Some(64));
        let old_v2 = super::TEST_V2.replace(Some(super::V2::Off));
        let (mut m, entry, last) = hoisted(Read::Constants, false, 60, 60);
        let before = m.max_live();
        assert!(before > super::GATE);
        m.optimise(REMAT | DEAD);
        super::TEST_V2.set(old_v2);
        super::TEST_CAP.set(old);
        assert!(m.max_live() < before);
        // 2 shared handle instructions + 31 * 2 (cbufferLoadLegacy + extract) = 64, the cap.
        assert_eq!(calls(&m, last, "dx.op.cbufferLoadLegacy"), 31);
        assert_eq!(calls(&m, entry, "dx.op.cbufferLoadLegacy"), 29);
        assert_dominance(&m);
    }

    #[test]
    fn the_cap_switch_reads_a_count_held_to_its_limit_and_256_otherwise() {
        use super::{MAX_COPIES, MAX_COPIES_LIMIT, parse_cap};
        assert_eq!(MAX_COPIES, 256, "the budget of a run without the switch");
        for unset in [None, Some(""), Some("  "), Some("lots"), Some("-1"), Some("0x100"), Some("1.5")] {
            assert_eq!(parse_cap(unset), 256, "{unset:?}");
        }
        assert_eq!(parse_cap(Some("64")), 64);
        assert_eq!(parse_cap(Some(" 256 ")), 256);
        assert_eq!(parse_cap(Some("0")), 0);
        // the words that turn a switch off copy nothing, as `0` does
        for off in ["off", "false", " OFF ", "False", " 0 "] {
            assert_eq!(parse_cap(Some(off)), 0, "{off:?}");
        }
        assert_eq!(parse_cap(Some("4096")), MAX_COPIES_LIMIT);
        assert_eq!(parse_cap(Some("100000")), MAX_COPIES_LIMIT);
    }

    /// `BAREMETAL_SHADER_REMAT_CAP`: the hoisted program of [`remat_caps_total_copied_instructions`]
    /// moves 31 reads at 64, none at 0 (the module stays as it was), fewer under 32 (2 shared
    /// handle instructions + 2 per read, at most 32), and more than 31 under 256.
    #[test]
    fn remat_copies_at_most_the_cap_it_is_given() {
        let moved = |cap: Option<usize>| {
            let old = super::TEST_CAP.replace(cap);
            let old_v2 = super::TEST_V2.replace(Some(super::V2::Off));
            let (mut m, entry, last) = hoisted(Read::Constants, false, 60, 60);
            let before = m.max_live();
            m.optimise(REMAT | DEAD);
            super::TEST_V2.set(old_v2);
            super::TEST_CAP.set(old);
            assert_dominance(&m);
            let (moved, kept) =
                (calls(&m, last, "dx.op.cbufferLoadLegacy"), calls(&m, entry, "dx.op.cbufferLoadLegacy"));
            assert_eq!(moved + kept, 60, "cap {cap:?}");
            (moved, m.max_live(), before)
        };
        let (default, after, before) = moved(Some(64));
        assert_eq!(default, 31, "31 reads under 64");
        assert!(after < before);
        let (none, after, before) = moved(Some(0));
        assert_eq!((none, after), (0, before), "nothing copied, nothing changed");
        let (few, ..) = moved(Some(32));
        assert!(few < 31 && 2 + 2 * few <= 32, "{few} reads under 32");
        let (many, after, before) = moved(Some(256));
        assert!(many > 31 && 2 + 2 * many <= 256, "{many} reads under 256");
        assert!(after < before);
    }

    /// A buffer read in a preheader whose results are extracted in one loop and read in a
    /// sibling loop of the same depth: the extract may go there, the read may not (it would
    /// run once per iteration), so nothing moves.
    #[test]
    fn a_preheader_read_never_follows_its_extract_into_a_sibling_loop() {
        let mut m = Module::default();
        let entry = m.new_block();
        let first = m.new_block();
        let mid = m.new_block();
        let second = m.new_block();
        let exit = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
        let view = |m: &mut Module, at: usize, n: u32, kind: u32| {
            let (opcode, index) = (m.i32(217), m.i32(n));
            let h = m.call(at, bind, vec![opcode, index]);
            let fields = [m.i32(kind), m.i32(0)];
            let p = m.aggregate(props, &fields);
            let opcode = m.i32(216);
            m.call(at, annotate, vec![opcode, h, p])
        };
        let srv = view(&mut m, entry, 0, 11);
        let reads: Vec<V> = (0..N)
            .map(|k| {
                let (opcode, index) = (m.i32(139), m.i32(k));
                m.call(entry, load, vec![opcode, srv, index])
            })
            .collect();
        m.terminate(entry, Term::Br(first));
        let values: Vec<V> = reads.iter().map(|&r| m.extract(first, r, 0)).collect();
        let again = m.bool(true);
        m.terminate(first, Term::CondBr(again, first, mid));
        let lds_ty = m.array(MID, int);
        let lds = m.global("lds", lds_ty, 3);
        let others: Vec<V> = (0..MID)
            .map(|k| {
                let index = m.i32(k);
                let at = m.element(mid, lds, index);
                m.load(mid, at)
            })
            .collect();
        m.terminate(mid, Term::Br(second));
        let uav = view(&mut m, second, 1, 11 | 0x1000);
        let mut sum = m.i32(0);
        for &a in &values {
            sum = m.bin(second, Bin::Add, sum, a);
        }
        for &b in &others {
            sum = m.bin(second, Bin::Add, sum, b);
        }
        let (opcode, zero) = (m.i32(140), m.i32(0));
        m.call(second, store, vec![opcode, uav, zero, sum]);
        m.terminate(second, Term::CondBr(again, second, exit));
        m.terminate(exit, Term::Ret);
        assert!(m.max_live() > super::GATE);
        m.optimise(REMAT | DEAD);
        assert_eq!(calls(&m, entry, "dx.op.rawBufferLoad"), N as usize);
        assert_eq!(calls(&m, second, "dx.op.rawBufferLoad"), 0);
        assert_dominance(&m);
    }

    /// Like [`hoisted`], but with `in_loop = true` the UAV store happens in `exit` after the
    /// loop so the loop itself is write-free (sound for `cbuf` deeper-loop rematerialization).
    fn hoisted_write_free_loop(read: Read, reads: u32, mid_loads: u32) -> (Module, usize, usize) {
        let mut m = Module::default();
        let entry = m.new_block();
        let mid = m.new_block();
        let last = m.new_block();
        let exit = m.new_block();
        let int = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
        let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
        let constants =
            declare(&mut m, "dx.op.cbufferLoadLegacy.i32", cbuf, vec![int, handle, int], Attr::ReadOnly);
        let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
        let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
        let i1 = m.int(1);
        let heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1, i1], Attr::ReadNone);
        let unary = declare(&mut m, "dx.op.unary.i32", int, vec![int, int], Attr::ReadNone);
        let view = |m: &mut Module, at: usize, n: u32, kind: u32| {
            let (opcode, index) = (m.i32(217), m.i32(n));
            let h = m.call(at, bind, vec![opcode, index]);
            let fields = [m.i32(kind), m.i32(0)];
            let p = m.aggregate(props, &fields);
            let opcode = m.i32(216);
            m.call(at, annotate, vec![opcode, h, p])
        };
        let source = match read {
            Read::HeapSrv => {
                let (opcode, index, no) = (m.i32(218), m.i32(0), m.bool(false));
                let h = m.call(entry, heap, vec![opcode, index, no, no]);
                let fields = [m.i32(11), m.i32(0)];
                let p = m.aggregate(props, &fields);
                let opcode = m.i32(216);
                m.call(entry, annotate, vec![opcode, h, p])
            }
            Read::Constants => view(&mut m, entry, 0, 13),
            Read::Srv | Read::Derivative => view(&mut m, entry, 0, 11),
            Read::Uav => view(&mut m, entry, 0, 11 | 0x1000),
        };
        let values: Vec<V> = (0..reads)
            .map(|k| {
                let index = m.i32(k);
                let r = match read {
                    Read::Derivative => {
                        let opcode = m.i32(83);
                        return m.call(entry, unary, vec![opcode, index]);
                    }
                    Read::Constants => {
                        let opcode = m.i32(59);
                        m.call(entry, constants, vec![opcode, source, index])
                    }
                    _ => {
                        let opcode = m.i32(139);
                        m.call(entry, load, vec![opcode, source, index])
                    }
                };
                m.extract(entry, r, 0)
            })
            .collect();
        m.terminate(entry, Term::Br(mid));
        let lds_ty = m.array(mid_loads, int);
        let lds = m.global("lds", lds_ty, 3);
        let others: Vec<V> = (0..mid_loads)
            .map(|k| {
                let index = m.i32(k);
                let at = m.element(mid, lds, index);
                m.load(mid, at)
            })
            .collect();
        m.terminate(mid, Term::Br(last));
        let mut sum = m.i32(0);
        for &a in &values {
            sum = m.bin(last, Bin::Add, sum, a);
        }
        for &b in &others {
            sum = m.bin(last, Bin::Add, sum, b);
        }
        let again = m.bool(true);
        m.terminate(last, Term::CondBr(again, last, exit));
        let uav = view(&mut m, exit, 1, 11 | 0x1000);
        let (opcode, zero) = (m.i32(140), m.i32(0));
        m.call(exit, store, vec![opcode, uav, zero, sum]);
        m.terminate(exit, Term::Ret);
        (m, entry, last)
    }

    /// `BAREMETAL_SHADER_REMAT_V2`'s modes: only `cbuf` lets a constant buffer read follow its
    /// reader into a write-free deeper loop; no mode moves a view's load there, nor a UAV's or
    /// a heap view's anywhere, nor a derivative.
    #[test]
    fn remat_v2_cbuf_alone_takes_constant_reads_into_deeper_loops() {
        use super::{V2, V3};
        let old = super::TEST_CAP.replace(Some(256));
        let old_v3 = super::TEST_V3.replace(Some(V3::Off));
        for mode in [V2::Off, V2::Wide, V2::Cbuf] {
            let old_mode = super::TEST_V2.replace(Some(mode));
            for (read, in_loop, moves) in [
                (Read::Constants, false, true),
                (Read::Constants, true, mode == V2::Cbuf),
                (Read::Srv, false, true),
                (Read::Srv, true, false),
                (Read::Uav, false, false),
                (Read::HeapSrv, false, false),
                (Read::Derivative, false, false),
            ] {
                let (mut m, entry, last) = if in_loop {
                    hoisted_write_free_loop(read, N, MID)
                } else {
                    hoisted(read, false, N, MID)
                };
                let name = match read {
                    Read::Constants => "dx.op.cbufferLoadLegacy",
                    Read::Derivative => "dx.op.unary",
                    _ => "dx.op.rawBufferLoad",
                };
                let before = m.max_live();
                m.optimise(REMAT | DEAD);
                assert_dominance(&m);
                if moves {
                    assert!(m.max_live() < before, "{mode:?} {read:?} {in_loop}");
                    assert_eq!(calls(&m, entry, name), 0, "{mode:?} {read:?} {in_loop}");
                    assert_eq!(calls(&m, last, name), N as usize, "{mode:?} {read:?} {in_loop}");
                } else {
                    assert_eq!(m.max_live(), before, "{mode:?} {read:?} {in_loop}");
                    assert_eq!(calls(&m, entry, name), N as usize, "{mode:?} {read:?} {in_loop}");
                    assert_eq!(calls(&m, last, name), 0, "{mode:?} {read:?} {in_loop}");
                }
            }
            super::TEST_V2.set(old_mode);
        }
        super::TEST_V3.set(old_v3);
        super::TEST_CAP.set(old);
    }

    /// Regression for W12-241 P1 #1: on Metal a constant window can alias a UAV buffer, so
    /// `cbufferLoadLegacy` must never move across a UAV store (including across a loop
    /// backedge). On the aliased-window loop fixture, the first two loop iterations must
    /// store `[30, 30]` in `Off`, `Wide`, and `Cbuf` alike (never `[30, 59]`).
    #[test]
    fn cbuf_never_crosses_uav_write_in_loop_or_path() {
        use super::V2;
        let old_cap = super::TEST_CAP.replace(Some(4096));
        for mode in [V2::Off, V2::Wide, V2::Cbuf] {
            let old_mode = super::TEST_V2.replace(Some(mode));
            let (mut m, entry, last) = hoisted(Read::Constants, true, N, MID);
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            assert_eq!(calls(&m, entry, "dx.op.cbufferLoadLegacy"), N as usize, "{mode:?}");
            assert_eq!(calls(&m, last, "dx.op.cbufferLoadLegacy"), 0, "{mode:?}");
            let Some(Term::Br(mid)) = m.blocks[entry].term else { panic!() };
            let mut vals = vec![0u32; m.insts.len()];
            let mut output = Vec::new();
            let mut aliased_word = 1u32;
            for b in [entry, mid, last, last] {
                for &i in &m.blocks[b].body {
                    let get = |v: V| match v {
                        V::Inst(k) => vals[k as usize],
                        _ => m.int_value(v).unwrap() as u32,
                    };
                    let n = match &m.insts[i as usize].op {
                        Op::Gep(..) | Op::Load(..) => 0,
                        Op::Extract(v, 0) => get(*v),
                        Op::Bin(Bin::Add, a, b) => get(*a) + get(*b),
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.createHandleFromBinding" | "dx.op.annotateHandle" => 0,
                            "dx.op.cbufferLoadLegacy.i32" => {
                                if get(args[2]) == 0 { aliased_word } else { 1 }
                            }
                            "dx.op.rawBufferStore.i32" => {
                                aliased_word = get(args[3]);
                                output.push(aliased_word);
                                0
                            }
                            x => panic!("unexpected call {x}"),
                        },
                        x => panic!("unexpected instruction {x:?}"),
                    };
                    vals[i as usize] = n;
                }
            }
            assert_eq!(output, vec![30, 30], "{mode:?}: cbuf must not observe aliased UAV store");
            super::TEST_V2.set(old_mode);
        }
        super::TEST_CAP.set(old_cap);
    }

    /// Regression for W12-241 P1 #2: a dynamic `createHandleFromHeap(..., nonUniform=false)`
    /// and constant-buffer reads using it inside a divergent loop header must never be
    /// rematerialized past the loop exit reconvergence point in `Off`, `Wide`, or `Cbuf`.
    #[test]
    fn dynamic_uniform_heap_handle_never_remats_across_reconvergence() {
        use super::V2;
        let old_cap = super::TEST_CAP.replace(Some(4096));
        for mode in [V2::Off, V2::Wide, V2::Cbuf] {
            let old_mode = super::TEST_V2.replace(Some(mode));
            let mut m = Module::default();
            let pre = m.new_block();
            let header = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let int = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let i1 = m.int(1);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
            let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
                let ty = m.func_ty(ret, params);
                m.ptr(ty);
                m.function(name, ty, Some(attr), false)
            };
            let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
            let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
            let constants =
                declare(&mut m, "dx.op.cbufferLoadLegacy.i32", cbuf, vec![int, handle, int], Attr::ReadOnly);
            let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
            let heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1, i1], Attr::ReadNone);
            let tid = declare(&mut m, "dx.op.threadId.i32", int, vec![int, int], Attr::ReadNone);

            let (op_tid, zero, one) = (m.i32(93), m.i32(0), m.i32(1));
            let bound = m.call(pre, tid, vec![op_tid, zero]);
            m.terminate(pre, Term::Br(header));

            let k = m.phi(header, int);
            let next = m.bin(header, Bin::Add, k, one);
            let again = m.cmp(header, crate::emit::bitcode::pred::IULT, k, bound);
            let V::Inst(ki) = k else { unreachable!() };
            m.insts[ki as usize].op = Op::Phi(vec![(zero, pre), (next, header)]);

            let (op_heap, no) = (m.i32(218), m.bool(false));
            let h = m.call(header, heap, vec![op_heap, k, no, no]);
            let fields = [m.i32(13), m.i32(0x10000)];
            let p = m.aggregate(props, &fields);
            let op_ann = m.i32(216);
            let source = m.call(header, annotate, vec![op_ann, h, p]);
            let values: Vec<V> = (0..N)
                .map(|idx| {
                    let index = m.i32(idx);
                    let op_cb = m.i32(59);
                    let r = m.call(header, constants, vec![op_cb, source, index]);
                    let x = m.extract(header, r, 0);
                    m.bin(header, Bin::Xor, x, index)
                })
                .collect();
            m.terminate(header, Term::CondBr(again, header, mid));

            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let others: Vec<V> = (0..MID)
                .map(|idx| {
                    let index = m.i32(idx);
                    let at = m.element(mid, lds, index);
                    m.load(mid, at)
                })
                .collect();
            m.terminate(mid, Term::Br(last));

            let (op_bind, uav_idx) = (m.i32(217), m.i32(1));
            let uav_h = m.call(last, bind, vec![op_bind, uav_idx]);
            let uav_fields = [m.i32(11 | 0x1000), m.i32(0)];
            let uav_p = m.aggregate(props, &uav_fields);
            let op_ann2 = m.i32(216);
            let uav = m.call(last, annotate, vec![op_ann2, uav_h, uav_p]);
            let mut sum = k;
            for &a in &values {
                sum = m.bin(last, Bin::Add, sum, a);
            }
            for &b in &others {
                sum = m.bin(last, Bin::Add, sum, b);
            }
            let op_store = m.i32(140);
            m.call(last, store, vec![op_store, uav, zero, sum]);
            m.terminate(last, Term::Ret);

            assert!(m.max_live() > super::GATE);
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            assert_eq!(calls(&m, header, "dx.op.createHandleFromHeap"), 1, "{mode:?}");
            assert_eq!(calls(&m, last, "dx.op.createHandleFromHeap"), 0, "{mode:?}");
            assert_eq!(calls(&m, header, "dx.op.cbufferLoadLegacy"), N as usize, "{mode:?}");
            assert_eq!(calls(&m, last, "dx.op.cbufferLoadLegacy"), 0, "{mode:?}");
            super::TEST_V2.set(old_mode);
        }
        super::TEST_CAP.set(old_cap);
    }

    /// A pure DXIL op consuming a dynamic `nonUniform=false` heap handle (such as
    /// `dx.op.getDimensions`) must never move past a divergent loop exit even when its
    /// handle is already live at the reconverged block.
    #[test]
    fn get_dimensions_over_dynamic_uniform_heap_handle_stays_before_reconvergence() {
        const QUERIES: u32 = 12;
        const MID_LOADS: u32 = 106;
        let old_cap = super::TEST_CAP.replace(None);
        let mut misplaced = Vec::new();
        for mode in [super::V2::Off, super::V2::Wide, super::V2::Cbuf] {
            let old_mode = super::TEST_V2.replace(Some(mode));
            let mut m = Module::default();
            let pre = m.new_block();
            let header = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let int = m.int(32);
            let i1 = m.int(1);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let dims = m.named_struct("dx.types.Dimensions", vec![int; 4]);
            let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
                let ty = m.func_ty(ret, params);
                m.ptr(ty);
                m.function(name, ty, Some(attr), false)
            };
            let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
            let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
            let get_dims = declare(&mut m, "dx.op.getDimensions", dims, vec![int, handle, int], Attr::ReadOnly);
            let store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
            let heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1, i1], Attr::ReadNone);
            let tid = declare(&mut m, "dx.op.threadId.i32", int, vec![int, int], Attr::ReadNone);

            let (op_tid, zero, one) = (m.i32(93), m.i32(0), m.i32(1));
            let bound = m.call(pre, tid, vec![op_tid, zero]);
            m.terminate(pre, Term::Br(header));

            let k = m.phi(header, int);
            let next = m.bin(header, Bin::Add, k, one);
            let again = m.cmp(header, crate::emit::bitcode::pred::IULT, k, bound);
            let V::Inst(ki) = k else { unreachable!() };
            m.insts[ki as usize].op = Op::Phi(vec![(zero, pre), (next, header)]);

            let (op_heap, no) = (m.i32(218), m.bool(false));
            let h = m.call(header, heap, vec![op_heap, k, no, no]);
            let fields = [m.i32(2), m.i32(9)];
            let p = m.aggregate(props, &fields);
            let op_ann = m.i32(216);
            let source = m.call(header, annotate, vec![op_ann, h, p]);
            let values: Vec<V> = (0..QUERIES)
                .map(|idx| {
                    let index = m.i32(idx);
                    let op_dims = m.i32(72);
                    let r = m.call(header, get_dims, vec![op_dims, source, index]);
                    let x = m.extract(header, r, 0);
                    let a = m.bin(header, Bin::Xor, x, index);
                    let b = m.bin(header, Bin::Add, a, one);
                    m.bin(header, Bin::Xor, b, index)
                })
                .collect();
            m.terminate(header, Term::CondBr(again, header, mid));

            let lds_ty = m.array(MID_LOADS, int);
            let lds = m.global("lds", lds_ty, 3);
            let others: Vec<V> = (0..MID_LOADS)
                .map(|idx| {
                    let index = m.i32(idx);
                    let at = m.element(mid, lds, index);
                    m.load(mid, at)
                })
                .collect();
            m.terminate(mid, Term::Br(last));

            let (op_bind, uav_idx) = (m.i32(217), m.i32(1));
            let uav_h = m.call(last, bind, vec![op_bind, uav_idx]);
            let uav_fields = [m.i32(11 | 0x1000), m.i32(0)];
            let uav_p = m.aggregate(props, &uav_fields);
            let op_ann2 = m.i32(216);
            let uav = m.call(last, annotate, vec![op_ann2, uav_h, uav_p]);
            let mut sum = k;
            for &a in &values {
                sum = m.bin(last, Bin::Add, sum, a);
            }
            for &b in &others {
                sum = m.bin(last, Bin::Add, sum, b);
            }
            let op_store = m.i32(140);
            m.call(last, store, vec![op_store, uav, zero, sum]);

            // Keep `source` live across `last` via a lane-0-only tail block so `Plan::take`
            // would accept `source` as an available leaf in `last` if `getDimensions` were
            // mistakenly treated as copyable.
            let lane0 = m.cmp(last, crate::emit::bitcode::pred::EQ, bound, zero);
            let tail = m.new_block();
            let exit = m.new_block();
            m.terminate(last, Term::CondBr(lane0, tail, exit));
            let op_dims_tail = m.i32(72);
            let d = m.call(tail, get_dims, vec![op_dims_tail, source, zero]);
            let x = m.extract(tail, d, 0);
            m.call(tail, store, vec![op_store, uav, zero, x]);
            m.terminate(tail, Term::Br(exit));
            m.terminate(exit, Term::Ret);

            assert!(m.max_live() > super::GATE);
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            assert_eq!(calls(&m, header, "dx.op.createHandleFromHeap"), 1, "{mode:?}");
            assert_eq!(calls(&m, header, "dx.op.getDimensions"), QUERIES as usize, "{mode:?}");
            misplaced.push(calls(&m, last, "dx.op.getDimensions"));
            super::TEST_V2.set(old_mode);
        }
        super::TEST_CAP.set(old_cap);
        assert_eq!(misplaced, vec![0, 0, 0], "uniform descriptor queries crossed reconvergence");
    }

    /// `wide` and `cbuf` copy past the base limits where `off` stops: with 60 reads the base
    /// 64-copy budget moves 31, and the unset cap under a mode is 4096, which moves all 60.
    #[test]
    fn remat_v2_raises_the_unset_budget_only_when_on() {
        use super::{MAX_COPIES, MAX_COPIES_LIMIT, V2, cap_for, parse_v2};
        for off in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("widen"), Some("cbuf2")] {
            assert_eq!(parse_v2(off), V2::Off, "{off:?}");
            assert_eq!(parse_v2(off).key(), None, "{off:?}");
        }
        for wide in ["wide", " WIDE ", "1", "on", " On"] {
            assert_eq!(parse_v2(Some(wide)), V2::Wide, "{wide:?}");
        }
        for cbuf in ["cbuf", " CBuf "] {
            assert_eq!(parse_v2(Some(cbuf)), V2::Cbuf, "{cbuf:?}");
        }
        assert_eq!((V2::Wide.key(), V2::Cbuf.key()), (Some("wide"), Some("cbuf")));
        assert_eq!(cap_for(None, V2::Off), MAX_COPIES);
        assert_eq!(cap_for(Some(""), V2::Off), MAX_COPIES);
        for mode in [V2::Wide, V2::Cbuf] {
            assert_eq!(cap_for(None, mode), MAX_COPIES_LIMIT);
            assert_eq!(cap_for(Some(" "), mode), MAX_COPIES_LIMIT);
            // (a cap the run sets wins)
            assert_eq!(cap_for(Some("64"), mode), 64);
            assert_eq!(cap_for(Some("off"), mode), 0);
            assert_eq!(cap_for(Some("256"), mode), 256);
        }
        let off = super::Limits::of(V2::Off);
        assert_eq!((off.tree_size, off.tree_depth, off.deeper_size, off.per_value), (8, 4, 4, 8));
        assert!(!off.constants_deeper);
        let wide = super::Limits::of(V2::Wide);
        assert_eq!((wide.tree_size, wide.tree_depth, wide.deeper_size, wide.per_value), (16, 6, 4, 64));
        assert!(!wide.constants_deeper);
        let cbuf = super::Limits::of(V2::Cbuf);
        assert_eq!((cbuf.tree_size, cbuf.tree_depth, cbuf.deeper_size, cbuf.per_value), (16, 6, 16, 64));
        assert!(cbuf.constants_deeper);
    }

    #[test]
    fn a_program_under_the_gate_is_left_alone() {
        let mut m = Module::default();
        let entry = m.new_block();
        let last = m.new_block();
        let int = m.int(32);
        let ty = m.array(1, int);
        let lds = m.global("lds", ty, 3);
        let zero = m.i32(0);
        let one = m.i32(1);
        let v = m.bin(entry, Bin::Add, zero, one);
        m.terminate(entry, Term::Br(last));
        let at = m.element(last, lds, zero);
        m.store(last, at, v);
        m.terminate(last, Term::Ret);
        assert!(!m.remat());
        assert_eq!(m.blocks[last].body.len(), 2);
    }

    /// W12-265: `BAREMETAL_SHADER_REMAT_V3` mode parsing and effective `V2` / cap behavior.
    #[test]
    fn remat_v3_mode_parsing_and_cap() {
        use super::{MAX_COPIES, MAX_COPIES_LIMIT, V2, V3, cap_for, effective_v2, parse_v3};
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("cbuf")] {
            assert_eq!(parse_v3(off), V3::Off, "{off:?}");
            assert_eq!(parse_v3(off).key(), None, "{off:?}");
            assert!(!parse_v3(off).remat_on(), "{off:?}");
            assert!(!parse_v3(off).fold_on(), "{off:?}");
        }
        for on in ["1", "on", " ON ", " 1\n"] {
            assert_eq!(parse_v3(Some(on)), V3::On, "{on:?}");
            assert_eq!(parse_v3(Some(on)).key(), Some("on"));
            assert!(parse_v3(Some(on)).remat_on());
            assert!(parse_v3(Some(on)).fold_on());
        }
        assert_eq!(parse_v3(Some(" remat ")), V3::Remat);
        assert!(V3::Remat.remat_on() && !V3::Remat.fold_on());
        assert_eq!(V3::Remat.key(), Some("remat"));
        assert_eq!(parse_v3(Some(" FOLD ")), V3::Fold);
        assert!(!V3::Fold.remat_on() && V3::Fold.fold_on());
        assert_eq!(V3::Fold.key(), Some("fold"));
        assert_eq!(effective_v2(V2::Off, V3::On), V2::Cbuf);
        assert_eq!(effective_v2(V2::Off, V3::Remat), V2::Cbuf);
        assert_eq!(effective_v2(V2::Off, V3::Fold), V2::Off);
        assert_eq!(cap_for(None, effective_v2(V2::Off, V3::On)), MAX_COPIES_LIMIT);
        assert_eq!(cap_for(None, effective_v2(V2::Off, V3::Off)), MAX_COPIES);
    }

    /// W12-265: LDS-only `dx.op.barrier` (mode 1/8/9, `mode & 6 == 0`) does not fence CBV remat
    /// under `REMAT_V3`, while device-memory barriers (mode 2/4/6/11 or non-constant) MUST still
    /// fence guest CBV remat.
    #[test]
    fn remat_v3_lds_barrier_vs_device_barrier_for_cbv() {
        use super::{V2, V3};
        let build = |barrier_mode: Option<u32>| {
            let mut m = Module::default();
            let entry = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let int = m.int(32);
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
            let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
            let declare = |m: &mut Module, name: &str, ret, params: Vec<_>, attr| {
                let ty = m.func_ty(ret, params);
                m.function(name, ty, attr, false)
            };
            let from_bind = declare(
                &mut m,
                "dx.op.createHandleFromBinding",
                handle,
                vec![int, bind_ty, int, i1t],
                Some(Attr::ReadNone),
            );
            let annotate = declare(
                &mut m,
                "dx.op.annotateHandle",
                handle,
                vec![int, handle, props],
                Some(Attr::ReadNone),
            );
            let cb_load = declare(
                &mut m,
                "dx.op.cbufferLoadLegacy.i32",
                cbuf,
                vec![int, handle, int],
                Some(Attr::ReadNone),
            );
            let barrier = declare(&mut m, "dx.op.barrier", void, vec![int, int], Some(Attr::NoDuplicate));
            let op_bind = m.i32(217);
            let op_ann = m.i32(216);
            let op_cb = m.i32(59);
            let op_bar = m.i32(80);
            // Guest root CBV in ROOT_CBV_SPACE (slot 232, NOT user_data b0): can alias UAVs.
            let slot = m.i32(232);
            let space = m.i32(crate::emit::ROOT_CBV_SPACE);
            let cls = m.i8(2);
            let bind = m.aggregate(bind_ty, &[slot, slot, space, cls]);
            let f_false = m.bool(false);
            let raw_h = m.call(entry, from_bind, vec![op_bind, bind, slot, f_false]);
            let p0 = m.i32(13);
            let p1 = m.i32(65536);
            let p_val = m.aggregate(props, &[p0, p1]);
            let h = m.call(entry, annotate, vec![op_ann, raw_h, p_val]);
            let mut vals = Vec::new();
            for k in 0..N {
                let idx = m.i32(k);
                let row = m.call(entry, cb_load, vec![op_cb, h, idx]);
                vals.push(m.extract(entry, row, 0));
            }
            m.terminate(entry, Term::Br(mid));
            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let mut mid_vals = Vec::new();
            for k in 0..MID {
                let idx = m.i32(k);
                let p = m.element(mid, lds, idx);
                mid_vals.push(m.load(mid, p));
            }
            // Place the barrier in `mid` between entry CBV loads and `last` uses.
            let mode_v = match barrier_mode {
                Some(bits) => m.i32(bits),
                None => mid_vals[0], // dynamic non-constant barrier mode
            };
            m.call(mid, barrier, vec![op_bar, mode_v]);
            m.terminate(mid, Term::Br(last));
            let mut acc = mid_vals[0];
            for v in vals.into_iter().chain(mid_vals.into_iter().skip(1)) {
                acc = m.bin(last, Bin::Add, acc, v);
            }
            let z0 = m.i32(0);
            let out_p = m.element(last, lds, z0);
            m.store(last, out_p, acc);
            m.terminate(last, Term::Ret);
            (m, last)
        };

        let run = |mode: Option<u32>, v3: V3| {
            let old_v2 = super::TEST_V2.replace(Some(V2::Cbuf));
            let old_v3 = super::TEST_V3.replace(Some(v3));
            let old_cap = super::TEST_CAP.replace(Some(4096));
            let (mut m, last) = build(mode);
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            let moved = calls(&m, last, "dx.op.cbufferLoadLegacy");
            super::TEST_V2.set(old_v2);
            super::TEST_V3.set(old_v3);
            super::TEST_CAP.set(old_cap);
            moved
        };

        // Under REMAT_V3=Off (even with V2::Cbuf), LDS-only barrier mode 9 blocks CBV remat.
        assert_eq!(run(Some(9), V3::Off), 0, "base V2 blocks CBV across LDS barrier");
        // Under REMAT_V3=On/Remat, LDS-only barriers (1, 8, 9) allow CBV remat!
        for lds_mode in [1, 8, 9] {
            assert_eq!(
                run(Some(lds_mode), V3::On),
                N as usize,
                "LDS-only barrier {lds_mode} should not block CBV remat"
            );
        }
        // Device-memory barriers (2, 4, 6, 11) and dynamic mode MUST still block guest CBV remat!
        for dev_mode in [Some(2), Some(4), Some(6), Some(11), None] {
            assert_eq!(
                run(dev_mode, V3::On),
                0,
                "device/unknown barrier {dev_mode:?} must still fence guest CBV remat"
            );
        }
    }

    /// W12-265: Host-immutable reads (`user_data` CBV `b0` in space 0, and `SLOT_STRIDES` `t255`
    /// in space 1) remat across UAV stores and into deeper loops under `REMAT_V3`, while mutable
    /// guest heap SRVs and guest `SLOT_CONST_WINDOWS` CBVs stay blocked across UAV stores.
    #[test]
    fn remat_v3_host_immutable_vs_mutable_across_uav_store() {
        use super::{V2, V3};
        #[derive(Clone, Copy)]
        enum Kind {
            UserDataCbv,
            GuestSpace1Slot0Cbv,
            GuestConstWindowCbv,
            SlotStridesSrv,
            GuestHeapSrv,
        }
        let run = |kind: Kind, v3: V3, deeper_loop: bool| {
            let mut m = Module::default();
            let entry = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let exit = m.new_block();
            let int = m.int(32);
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
            let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
            let res = m.named_struct("dx.types.ResRet.i32", vec![int; 5]);
            let declare = |m: &mut Module, name: &str, ret, params: Vec<_>, attr| {
                let ty = m.func_ty(ret, params);
                m.function(name, ty, attr, false)
            };
            let from_bind = declare(
                &mut m,
                "dx.op.createHandleFromBinding",
                handle,
                vec![int, bind_ty, int, i1t],
                Some(Attr::ReadNone),
            );
            let from_heap = declare(
                &mut m,
                "dx.op.createHandleFromHeap",
                handle,
                vec![int, int, i1t, i1t],
                Some(Attr::ReadNone),
            );
            let annotate = declare(
                &mut m,
                "dx.op.annotateHandle",
                handle,
                vec![int, handle, props],
                Some(Attr::ReadNone),
            );
            let cb_load = declare(
                &mut m,
                "dx.op.cbufferLoadLegacy.i32",
                cbuf,
                vec![int, handle, int],
                Some(Attr::ReadNone),
            );
            let raw_load = declare(
                &mut m,
                "dx.op.rawBufferLoad.i32",
                res,
                vec![int, handle, int, int, i8t, int],
                Some(Attr::ReadOnly),
            );
            let raw_store = declare(
                &mut m,
                "dx.op.rawBufferStore.i32",
                void,
                vec![int, handle, int, int, int, int, int, int, i8t, int],
                None,
            );
            let f_false = m.bool(false);
            let op_heap = m.i32(218);
            let op_bind = m.i32(217);
            let op_ann = m.i32(216);
            let op_cb = m.i32(59);
            let op_rl = m.i32(139);
            let op_rs = m.i32(140);
            let z = m.i32(0);
            let four = m.i32(4);
            let one_i8 = m.i8(1);
            let slot7 = m.i32(7);
            let uav_raw = m.call(entry, from_heap, vec![op_heap, slot7, f_false, f_false]);
            let uav_p0 = m.i32(11 | 0x1000);
            let uav_props = m.aggregate(props, &[uav_p0, z]);
            let uav_h = m.call(entry, annotate, vec![op_ann, uav_raw, uav_props]);
            let read_h = match kind {
                Kind::UserDataCbv => {
                    let sp = m.i32(crate::emit::USER_DATA_SPACE);
                    let cls = m.i8(2);
                    let b = m.aggregate(bind_ty, &[z, z, sp, cls]);
                    let r = m.call(entry, from_bind, vec![op_bind, b, z, f_false]);
                    let p0 = m.i32(13);
                    let p1 = m.i32(256);
                    let pr = m.aggregate(props, &[p0, p1]);
                    m.call(entry, annotate, vec![op_ann, r, pr])
                }
                Kind::GuestSpace1Slot0Cbv => {
                    let sp = m.i32(crate::emit::ROOT_CBV_SPACE);
                    let cls = m.i8(2);
                    let b = m.aggregate(bind_ty, &[z, z, sp, cls]);
                    let r = m.call(entry, from_bind, vec![op_bind, b, z, f_false]);
                    let p0 = m.i32(13);
                    let p1 = m.i32(256);
                    let pr = m.aggregate(props, &[p0, p1]);
                    m.call(entry, annotate, vec![op_ann, r, pr])
                }
                Kind::GuestConstWindowCbv => {
                    let s = m.i32(232);
                    let sp = m.i32(crate::emit::ROOT_CBV_SPACE);
                    let cls = m.i8(2);
                    let b = m.aggregate(bind_ty, &[s, s, sp, cls]);
                    let r = m.call(entry, from_bind, vec![op_bind, b, s, f_false]);
                    let p0 = m.i32(13);
                    let p1 = m.i32(65536);
                    let pr = m.aggregate(props, &[p0, p1]);
                    m.call(entry, annotate, vec![op_ann, r, pr])
                }
                Kind::SlotStridesSrv => {
                    let s = m.i32(u32::from(crate::emit::SLOT_STRIDES));
                    let sp = m.i32(crate::emit::ROOT_CBV_SPACE);
                    let cls = m.i8(0);
                    let b = m.aggregate(bind_ty, &[s, s, sp, cls]);
                    let r = m.call(entry, from_bind, vec![op_bind, b, s, f_false]);
                    let p0 = m.i32(11);
                    let pr = m.aggregate(props, &[p0, z]);
                    m.call(entry, annotate, vec![op_ann, r, pr])
                }
                Kind::GuestHeapSrv => {
                    let slot3 = m.i32(3);
                    let r = m.call(entry, from_heap, vec![op_heap, slot3, f_false, f_false]);
                    let p0 = m.i32(11);
                    let pr = m.aggregate(props, &[p0, z]);
                    m.call(entry, annotate, vec![op_ann, r, pr])
                }
            };
            let mut vals = Vec::new();
            for k in 0..N {
                let row = match kind {
                    Kind::UserDataCbv | Kind::GuestSpace1Slot0Cbv | Kind::GuestConstWindowCbv => {
                        let idx = m.i32(k);
                        m.call(entry, cb_load, vec![op_cb, read_h, idx])
                    }
                    Kind::SlotStridesSrv | Kind::GuestHeapSrv => {
                        let off = m.i32(k * 4);
                        m.call(entry, raw_load, vec![op_rl, read_h, off, z, one_i8, four])
                    }
                };
                vals.push(m.extract(entry, row, 0));
            }
            m.terminate(entry, Term::Br(mid));
            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let mut mid_vals = Vec::new();
            for k in 0..MID {
                let idx = m.i32(k);
                let p = m.element(mid, lds, idx);
                mid_vals.push(m.load(mid, p));
            }
            // Intervening UAV store in `mid`!
            m.call(mid, raw_store, vec![op_rs, uav_h, z, z, mid_vals[0], z, z, z, one_i8, four]);
            m.terminate(mid, Term::Br(last));
            // `last` is a deeper loop (self-loop) reading all values.
            let mut acc = mid_vals[0];
            for v in vals.into_iter().chain(mid_vals.into_iter().skip(1)) {
                acc = m.bin(last, Bin::Add, acc, v);
            }
            m.call(last, raw_store, vec![op_rs, uav_h, z, z, acc, z, z, z, one_i8, four]);
            if deeper_loop {
                let cond = m.cmp(last, super::super::super::pred::NE, acc, z);
                m.terminate(last, Term::CondBr(cond, last, exit));
                m.terminate(exit, Term::Ret);
            } else {
                m.terminate(last, Term::Ret);
                m.terminate(exit, Term::Ret);
            }

            let old_v2 = super::TEST_V2.replace(Some(V2::Cbuf));
            let old_v3 = super::TEST_V3.replace(Some(v3));
            let old_cap = super::TEST_CAP.replace(Some(4096));
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            let moved = match kind {
                Kind::UserDataCbv | Kind::GuestSpace1Slot0Cbv | Kind::GuestConstWindowCbv => {
                    calls(&m, last, "dx.op.cbufferLoadLegacy")
                }
                Kind::SlotStridesSrv | Kind::GuestHeapSrv => calls(&m, last, "dx.op.rawBufferLoad"),
            };
            super::TEST_V2.set(old_v2);
            super::TEST_V3.set(old_v3);
            super::TEST_CAP.set(old_cap);
            moved
        };

        assert_eq!(run(Kind::UserDataCbv, V3::On, true), N as usize, "user_data b0 is host-immutable");
        assert_eq!(run(Kind::SlotStridesSrv, V3::On, true), N as usize, "SLOT_STRIDES t255 is host-immutable");
        assert_eq!(
            run(Kind::GuestSpace1Slot0Cbv, V3::On, false),
            0,
            "guest b0 in space 1 must NOT be treated as host-immutable user_data"
        );
        assert_eq!(run(Kind::GuestConstWindowCbv, V3::On, false), 0, "guest const window must stay fenced by UAV store");
        assert_eq!(
            run(Kind::GuestHeapSrv, V3::On, false),
            0,
            "mutable guest heap SRV (Effect::Reads) in a writing shader must NOT remat even at same loop depth"
        );
        assert_eq!(run(Kind::GuestHeapSrv, V3::On, true), 0, "mutable guest heap SRV must stay fenced by UAV store");
        assert_eq!(run(Kind::UserDataCbv, V3::Off, true), 0, "V3=Off keeps base behavior");
        assert_eq!(run(Kind::SlotStridesSrv, V3::Off, true), 0, "V3=Off keeps base behavior");
    }

    /// W12-265b (P1): a guest constant-window CBV read before `SyncThreadGroup` (mode 1 or 9)
    /// MUST NOT move past the group sync when a device write (UAV store) is reachable after it,
    /// because another thread in the threadgroup can write to the aliased UAV buffer after the
    /// barrier. Host-immutable `user_data` (`b0`, space 0) still crosses freely, and `TGSMFence`
    /// without `SyncThreadGroup` (mode 8) establishes no cross-thread ordering.
    #[test]
    fn w265_probe_sync_barrier_orders_reads_before_other_threads_stores() {
        use super::{V2, V3};
        let build = |barrier_mode: u32, host_immutable: bool| {
            let mut m = Module::default();
            let entry = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let int = m.int(32);
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8t]);
            let cbuf = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
            let declare = |m: &mut Module, name: &str, ret, params: Vec<_>, attr| {
                let ty = m.func_ty(ret, params);
                m.function(name, ty, attr, false)
            };
            let from_bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, bind_ty, int, i1t], Some(Attr::ReadNone));
            let from_heap = declare(&mut m, "dx.op.createHandleFromHeap", handle, vec![int, int, i1t, i1t], Some(Attr::ReadNone));
            let annotate = declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Some(Attr::ReadNone));
            let cb_load = declare(&mut m, "dx.op.cbufferLoadLegacy.i32", cbuf, vec![int, handle, int], Some(Attr::ReadNone));
            let barrier = declare(&mut m, "dx.op.barrier", void, vec![int, int], Some(Attr::NoDuplicate));
            let raw_store = declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int, int, int, int, int, i8t, int], None);
            let (op_bind, op_ann, op_cb, op_bar, op_heap, op_rs) = (m.i32(217), m.i32(216), m.i32(59), m.i32(80), m.i32(218), m.i32(140));
            let z = m.i32(0);
            let four = m.i32(4);
            let one_i8 = m.i8(1);
            let f_false = m.bool(false);
            let (slot, space) = if host_immutable {
                (z, m.i32(crate::emit::USER_DATA_SPACE))
            } else {
                (m.i32(232), m.i32(crate::emit::ROOT_CBV_SPACE))
            };
            let cls = m.i8(2);
            let bind = m.aggregate(bind_ty, &[slot, slot, space, cls]);
            let raw_h = m.call(entry, from_bind, vec![op_bind, bind, slot, f_false]);
            let (p0, p1) = (m.i32(13), m.i32(65536));
            let p_val = m.aggregate(props, &[p0, p1]);
            let h = m.call(entry, annotate, vec![op_ann, raw_h, p_val]);
            let mut vals = Vec::new();
            for k in 0..N {
                let idx = m.i32(k);
                let row = m.call(entry, cb_load, vec![op_cb, h, idx]);
                vals.push(m.extract(entry, row, 0));
            }
            let mode_v = m.i32(barrier_mode);
            m.call(entry, barrier, vec![op_bar, mode_v]);
            m.terminate(entry, Term::Br(mid));
            let lds_ty = m.array(MID, int);
            let lds = m.global("lds", lds_ty, 3);
            let mut mid_vals = Vec::new();
            for k in 0..MID {
                let idx = m.i32(k);
                let p = m.element(mid, lds, idx);
                mid_vals.push(m.load(mid, p));
            }
            m.terminate(mid, Term::Br(last));
            let slot7 = m.i32(7);
            let uav_raw = m.call(last, from_heap, vec![op_heap, slot7, f_false, f_false]);
            let uav_p0 = m.i32(11 | 0x1000);
            let uav_props = m.aggregate(props, &[uav_p0, z]);
            let uav_h = m.call(last, annotate, vec![op_ann, uav_raw, uav_props]);
            let mut acc = mid_vals[0];
            for v in vals.into_iter().chain(mid_vals.into_iter().skip(1)) {
                acc = m.bin(last, Bin::Add, acc, v);
            }
            m.call(last, raw_store, vec![op_rs, uav_h, z, z, acc, z, z, z, one_i8, four]);
            m.terminate(last, Term::Ret);
            (m, entry, last)
        };
        let run = |mode: u32, host_immutable: bool, v3: V3| {
            let old_v2 = super::TEST_V2.replace(Some(V2::Cbuf));
            let old_v3 = super::TEST_V3.replace(Some(v3));
            let old_cap = super::TEST_CAP.replace(Some(4096));
            let (mut m, entry, last) = build(mode, host_immutable);
            m.optimise(REMAT | DEAD);
            assert_dominance(&m);
            let left = calls(&m, entry, "dx.op.cbufferLoadLegacy");
            let moved = calls(&m, last, "dx.op.cbufferLoadLegacy");
            super::TEST_V2.set(old_v2);
            super::TEST_V3.set(old_v3);
            super::TEST_CAP.set(old_cap);
            (left, moved)
        };
        for mode in [1u32, 9, 3, 11] {
            assert_eq!(
                run(mode, false, V3::On),
                (N as usize, 0),
                "mode {mode}: REMAT_V3 must NOT move guest CBV reads past a SyncThreadGroup/device barrier when a UAV store is reachable"
            );
        }
        assert_eq!(
            run(8, false, V3::On),
            (0, N as usize),
            "mode 8 (TGSMFence only, no SyncThreadGroup) may still remat guest CBV"
        );
        assert_eq!(
            run(9, true, V3::On),
            (0, N as usize),
            "host-immutable user_data b0 may still cross SyncThreadGroup mode 9"
        );
    }
}
