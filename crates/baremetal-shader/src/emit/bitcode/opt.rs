//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`EXT_FOLD`]: opt-in extended algebraic, bitwise, shift, power-of-two
//!   strength reduction, comparison/select folds, and canonical comparison
//!   reuse and branch facts.
//! - [`MEM_FWD`]: opt-in alias-aware forwarding and overwritten-store
//!   elimination for non-escaping private globals, plus non-aliasing shared
//!   (LDS) load reuse without store-to-load forwarding across lanes.
//! - [`LICM`]: opt-in pure loop-invariant code motion hoisting non-trapping
//!   invariants out of guaranteed loop blocks (plus in-bounds constant-table
//!   loads) to dominating preheaders.
//! - [`BARRIERS`]: opt-in adjacent covered and bounded read-after-read
//!   `dx.op.barrier` elimination within a block.
//! - [`SPEC_LICM`]: opt-in speculative hoisting of non-trapping ALU and pure
//!   math intrinsics out of conditional (non-guaranteed) loop blocks, kept
//!   separate from [`LICM`] because hoisting out of cold branches can raise
//!   register pressure and lower occupancy.
//!
//! - [`GUARDS`]: a value kept for the lanes a guard leaves out (`select(g, new, old)`,
//!   what a console instruction under EXEC writes) that is read only where `g` holds, or by
//!   what is itself read only there, is its new value: the old one is never seen.
//! - [`CHAINS`]: a conjunction of lane conditions (the lowering builds a lane's EXEC from the
//!   conditions of the branches around it, innermost first) is the same conjunction with its
//!   terms in the order of their definitions, so that what the enclosing branches share is
//!   one value (the reuse pass) and each new condition costs one `and`. With [`CHAINS_FREQ`]
//!   (`BAREMETAL_SHADER_CHAINS_FREQ=1`), actual i1 ANDs instead start with the most frequent
//!   terms; a conjunction in another block and a select remain intact.
//!
//! - [`EXEC_SSA`] (`BAREMETAL_SHADER_EXEC_SSA`, on by default): [`GUARDS`] with the conditions a
//!   value is read under as a set of conjuncts, so that a guard implied by the reader's own (a
//!   nested `if`) counts, and with each reader rewritten on its own: a pure instruction read
//!   only under `K` reads the new value of a guarded select whose guard is in `K`, even where
//!   other readers keep the select. Only readers defined for every operand value do (no shift,
//!   float to integer, division, or call but `dx.op` math), only new values that cannot be
//!   poison, never the condition of a select with an arm that may be, and no infinite or NaN
//!   literal as a `dx.op` operand, nor any literal [`FOLD`] could turn into one on its way to a
//!   float call operand; with it on, [`FOLD`] makes no infinite or NaN literal at all.
//!
//! - [`EXEC_SSA_V2`] (`BAREMETAL_SHADER_EXEC_SSA_V2`, on by default; only with [`EXEC_SSA`]): a
//!   shift or integer division under `K` is refused operand by operand instead of whole. Its
//!   poison or undefined behaviour depends on one operand alone (the shift amount, the
//!   divisor), so the other one (the shifted value, the dividend; for a signed division only by
//!   a constant other than 0 and -1) reads the new value of a guarded select whose guard `K`
//!   implies, like any total reader. The amount and divisor keep their selects and are needed
//!   always, apart from an amount proven below the width (a constant, or an `and` with one),
//!   which no rewrite can change.
//!
//! - [`EXEC_SSA_V3`] (`BAREMETAL_SHADER_EXEC_SSA_V3=1`, off by default; only with [`EXEC_SSA`]):
//!   the false arm of `select(h, B, s)` is seen only where `h` is false, so `s = select(g, A,
//!   old)` read there is `old` when `g` implies `h` (each term of `h` is one of `g`): the
//!   overwritten write of a wave64 register goes with what only it read. A select on `not x`
//!   gives its false arm `x` and its true arm `not x` the same way. Instructions the dead-code
//!   pass drops (an unread shift, an unread join) no longer keep the selects they read.
//!
//! - [`POISON_EXACT`] (`BAREMETAL_SHADER_POISON_EXACT=1`, off by default; only with [`EXEC_SSA`],
//!   on the Metal host only): resource reads with `undef` placeholders, float-to-integer casts
//!   the lowering bounds by their bits and lane reads by an index below 32 are not poison to
//!   EXEC-SSA, which then reads through the guarded writes they fed ([`poison_exact`]).
//!
//! [`GUARDS`] and [`CHAINS`] are ported from ProjectLeonida/mandy 6fe0a340d and 0ca9a92a5
//! (GPL-3.0-or-later).
//!
//! - [`REMAT`] (`BAREMETAL_SHADER_REMAT`, on by default): in programs whose estimated register
//!   pressure is high, a value hoisted to the top (pure arithmetic, constants, reads of memory
//!   the dispatch cannot change) and live through busy blocks is made again before its readers
//!   ([`remat`]).
//! - [`SINK_D`] (`BAREMETAL_SHADER_SINK_D_LOADS`, on by default): in programs whose estimated
//!   register pressure is above the host's 128 registers, a lane's buffer or explicit-LOD
//!   texture read hoisted far ahead of its readers is moved (not copied) down to them, where
//!   nothing can change what it reads ([`sink`]).
//! - [`SINK_SAMPLES`]: opt-in, the same moves for a pixel program's implicit-LOD texture
//!   reads (`sample`, `sampleBias`, `sampleCmp`, `calculateLOD`), only into a block every
//!   lane that ran the read runs, once for each time it ran the read ([`sink`]).
//! - [`SPILL_SHRINK`]: opt-in (`BAREMETAL_SHADER_SPILL_SHRINK=1`), in programs whose estimated
//!   register pressure is above the host's 128 registers, a pure operation is moved (not
//!   copied) down to its readers where the registers its operands then keep live are no more
//!   than its own, inside its block or into a block it dominates that runs no more often
//!   ([`spill_shrink`]). Runs before [`SINK_D`], whose reads may then follow their readers.
//! - [`INT_OPT`]: opt-in (`BAREMETAL_SHADER_INT_OPT=1`), with [`FOLD`]: masks, compares and
//!   shifts decided by the bits of a value known to be zero, and shift pairs made one mask
//!   ([`int_opt`]).
//! - [`PURE_SLOT_STRIDES`]: opt-in (`BAREMETAL_SHADER_PURE_SLOT_STRIDES=1`), with [`REUSE`]: a
//!   `rawBufferLoad` of the host's view words (`t255` in the root space,
//!   `crate::emit::SLOT_STRIDES`) is one value for one offset across stores, and across blocks
//!   when estimated register pressure is low ([`Module::reads_slot_strides`]).
//! - [`LOCAL_REMAT`]: opt-in (`BAREMETAL_SHADER_LOCAL_REMAT=1`), split long live ranges
//!   between distant readers inside hot basic blocks by remaking a small pure expression
//!   at its late reader. Keeps only blocks that lower their peak register count.
//!
//! Which passes run is `emit::shader_opt()` (`BAREMETAL_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use super::FxHashMap;

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand,
    pred, successors,
};

mod int_opt;
mod local_remat;
mod poison_bounds;
mod poison_exact;
mod remat;
mod sink;
mod spill_shrink;
mod typed_buf_cse;
mod zero_sign;

pub(crate) use remat::parse_cap as parse_remat_cap;
pub(crate) use zero_sign::pass_for as zero_sign_pass_for;
pub(crate) use remat::{
    V3 as RematV3, cap_for as remat_cap_v2_for, effective_v2 as remat_effective_v2,
    parse_v2 as parse_remat_v2, parse_v3 as parse_remat_v3, v2 as remat_v2, v3 as remat_v3,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Opt-in extended algebraic, bitwise, shift, compare/select folds, and
/// canonical comparison reuse and branch facts.
pub const EXT_FOLD: u32 = 128;
/// Opt-in alias-aware private-global forwarding, shared-memory load reuse,
/// and overwritten-store elimination.
pub const MEM_FWD: u32 = 256;
/// Opt-in pure loop-invariant code motion.
pub const LICM: u32 = 512;
/// Opt-in adjacent and read-after-read redundant barrier elimination.
pub const BARRIERS: u32 = 1024;
/// Opt-in speculative loop-invariant hoisting of non-trapping ALU and pure
/// math intrinsics out of conditional (non-guaranteed) loop blocks.
///
/// Hoisting out of a branch inside a loop runs the expression once per loop
/// entry even when the branch is not taken and keeps its result live across
/// the whole loop, which adds register pressure and can hurt occupancy on
/// register-limited GPUs. Kept separate from [`LICM`] so both can be measured
/// independently.
pub const SPEC_LICM: u32 = 2048;
/// A select between a guard's new and old value that only guarded code reads
/// (ProjectLeonida/mandy bit 128, renumbered).
pub const GUARDS: u32 = 4096;
/// Conjunctions of conditions in the order the conditions were made
/// (ProjectLeonida/mandy bit 256, renumbered).
pub const CHAINS: u32 = 8192;
/// [`GUARDS`] by implication, reader by reader (`Module::guards_ssa`), in place of [`GUARDS`]
/// (`BAREMETAL_SHADER_EXEC_SSA`, on unless `0`; not in [`DEFAULT`]).
pub const EXEC_SSA: u32 = 16384;
/// Hoisted values made again near their readers where register pressure is high (DESIGN-M1C §S3a;
/// `BAREMETAL_SHADER_REMAT`, on unless `0`, adds it to the passes). Not in [`MODULE`], so the tests
/// that run every module pass by that name keep their modules; in [`ALL`].
pub const REMAT: u32 = 32768;
/// Refinement of [`EXEC_SSA`] (Wave 7 W7-EXEC; `BAREMETAL_SHADER_EXEC_SSA_V2`, on unless `0`,
/// adds it): shift and integer division readers refused per operand (`Module::guards_ssa`).
/// Nothing without [`EXEC_SSA`]. Not in [`MODULE`] or [`ALL`] (nor settable by
/// `BAREMETAL_SHADER_OPT`).
pub const EXEC_SSA_V2: u32 = 65536;
/// Lane reads hoisted far ahead of their readers moved down to them where register pressure is
/// above the host's budget (DESIGN-WAVE7-SILICON-CRUSH W7-3; `BAREMETAL_SHADER_SINK_D_LOADS`, on
/// unless `0`, adds it to the passes). In neither [`MODULE`] nor [`ALL`]: no `BAREMETAL_SHADER_OPT`
/// value turns it on, only its own switch.
pub const SINK_D: u32 = 131072;
/// Opt-in (Wave 8, the tiled-lighting and G-buffer pixel programs): [`SINK_D`]'s moves for
/// implicit-LOD texture reads, whose level of detail is the quad's derivatives, only into a
/// block that runs exactly when the read's block does (`BAREMETAL_SHADER_SINK_SAMPLES=1` adds
/// it). Runs the sink pass on its own; with [`SINK_D`] both kinds of read move. In neither
/// [`MODULE`] nor [`ALL`]: no `BAREMETAL_SHADER_OPT` value turns it on, only its own switch.
pub const SINK_SAMPLES: u32 = 262144;
/// Opt-in (Wave 9-5): pure operations moved down to their readers, inside their block or into a
/// block they dominate, where no point between then keeps more registers live (`spill_shrink`;
/// `BAREMETAL_SHADER_SPILL_SHRINK=1` adds it). In neither [`MODULE`] nor [`ALL`]: no
/// `BAREMETAL_SHADER_OPT` value turns it on, only its own switch.
pub const SPILL_SHRINK: u32 = 524288;
/// Opt-in (Wave 9-6, `BAREMETAL_SHADER_INT_OPT=1` adds it): with [`FOLD`], integer folds by
/// known zero bits and shift pairs ([`int_opt`]). In neither [`MODULE`] nor [`ALL`]: no
/// `BAREMETAL_SHADER_OPT` value turns it on, only its own switch. Nothing without [`FOLD`].
pub const INT_OPT: u32 = 1048576;
/// Opt-in (Wave 10 W10-B1, `BAREMETAL_SHADER_PURE_SLOT_STRIDES=1` adds it): with [`REUSE`], a
/// `rawBufferLoad` of the host's view words ([`Module::reads_slot_strides`]) reads the same
/// whatever is stored, so one read serves later ones of the same offset, including dominated
/// blocks when `max_live` is at most [`remat::GATE`]. Above the gate, only reads within a block
/// merge, keeping their results local. Nothing moves: only copies go. In neither
/// [`MODULE`] nor [`ALL`]: no `BAREMETAL_SHADER_OPT` value turns it on, only its own switch.
pub const PURE_SLOT_STRIDES: u32 = 2_097_152;
/// Opt-in: split long live ranges between readers in the same block (`local_remat`).
/// Only `BAREMETAL_SHADER_LOCAL_REMAT=1` adds this bit.
pub const LOCAL_REMAT: u32 = 4_194_304;
/// Opt-in (Wave 11 W11-7, `BAREMETAL_SHADER_CHAINS_FREQ=1`): with [`CHAINS`], order
/// i1 AND chains by common terms first for prefix reuse. Own switch only.
pub const CHAINS_FREQ: u32 = 8_388_608;
/// Opt-in refinement of [`EXEC_SSA`] (Wave 12 W12-17, `BAREMETAL_SHADER_EXEC_SSA_V3=1` adds it):
/// overwritten guarded writes read through on a select's false arm, and dead readers ignored
/// (`Module::guards_ssa`). Nothing without [`EXEC_SSA`]. In neither [`MODULE`] nor [`ALL`]: no
/// `BAREMETAL_SHADER_OPT` value turns it on, only its own switch.
pub const EXEC_SSA_V3: u32 = 16_777_216;
/// Opt-in (Wave 12, `BAREMETAL_SHADER_SPILL_DIET_V2=1` adds it): with [`REUSE`], one
/// `getDimensions` serves the size queries of the same handle below it, on the Metal host only
/// ([`host_passes`]; the raw-load guards of
/// `BAREMETAL_SHADER_VEC_RAW_LOAD` ask for a buffer's size before every wide read): in dominated
/// blocks where `max_live` is at most [`remat::GATE`], only within its block above it. With it,
/// the lowering tests a class against a literal mask by intervals (`lower/class_mask.rs`). In neither
/// [`MODULE`] nor [`ALL`]: no `BAREMETAL_SHADER_OPT` value turns it on, only its own switch.
pub const SPILL_DIET_V2: u32 = 33_554_432;
/// Opt-in (Wave 12 W12-195, `BAREMETAL_SHADER_RT_DIET=1` adds it): in a module that allocates a
/// ray query, `trunc`s of 64-bit address arithmetic read from 32-bit halves made beside it, and
/// the 64-bit values die ([`rt_diet`]); undone where `max_live` or the instruction count would
/// grow. In neither [`MODULE`] nor [`ALL`]: no `BAREMETAL_SHADER_OPT` value turns it on, only its
/// own switch. (Bit 67108864 is W12-170's POISON_EXACT.)
pub const RT_DIET: u32 = 134_217_728;

/// Opt-in refinement of [`EXEC_SSA`] (Wave 12 W12-170, `BAREMETAL_SHADER_POISON_EXACT=1` adds it):
/// [`Module::poison`] leaves out three sources that are not poison ([`poison_exact`]), and
/// EXEC-SSA keeps the operands of the instructions a bounded conversion rests on. Nothing
/// without [`EXEC_SSA`]. The Metal host only ([`host_passes`]: its lane reads assume a SIMD
/// group of 32). In neither [`MODULE`] nor [`ALL`]: only its own switch turns it on.
pub const POISON_EXACT: u32 = 67_108_864;

/// Opt-in (Wave 12 W12-266, `BAREMETAL_SHADER_TYPED_BUF_CSE=1` or `on` adds it): dominating
/// view-class (`VM_SRV_255`) CSE and adjacent same-slot 3-way typed-buffer class-dispatch
/// grouping ([`typed_buf_cse`]). In neither [`MODULE`] nor [`ALL`]: only its own switch turns it on.
pub const TYPED_BUF_CSE: u32 = 268_435_456;

/// Opt-in (Wave 12 W12-317, `BAREMETAL_SHADER_PS_OPT_V1=1` or `on` on pixel shaders only):
/// monotonic intra-block register-pressure-aware sinking of pure ops, multi-op pure trees,
/// constant/root `cbufferLoadLegacy`, and read-only SRV texture/buffer reads
/// ([`spill_shrink`]). In neither [`MODULE`] nor [`ALL`]: only `BAREMETAL_SHADER_PS_OPT_V1` turns it on.
pub const PS_OPT_SINK: u32 = 536_870_912;

/// Opt-in refinement of [`EXEC_SSA`] (`BAREMETAL_SHADER_POISON_BOUNDS=1` adds it): [`Module::poison`]
/// takes a shift amount or lane index whose possible bits keep it in range as defined
/// ([`poison_bounds`]), so the wave64 lowering's lane shifts and first-lane reads no longer mark
/// all memory possibly poison. Nothing without [`EXEC_SSA`]; pairs with [`POISON_EXACT`]. The
/// Metal host only ([`host_passes`]: a SIMD group of 32). In neither [`MODULE`] nor [`ALL`]: only
/// its own switch turns it on.
pub const POISON_BOUNDS: u32 = 1_073_741_824;

/// Opt-in (`BAREMETAL_SHADER_ZERO_SIGN=1` or `on` adds it): a float minimum's or maximum's zero
/// fixup left out where an operand is never zero or both are never -0 ([`zero_sign`]).
pub const ZERO_SIGN: u32 = 2_147_483_648;

/// `passes` for a host: [`SPILL_DIET_V2`]'s size-query reuse only where the host's compiler
/// takes one `getDimensions` serving another (`shared_size_queries`: the Metal host's converter,
/// `emit::host_shared_size_queries`). AMD's D3D12 compiler crashes making some of those
/// pipelines (see [`Module::key_with`]), so a D3D12 host keeps every query. The lowering's
/// class-mask intervals read the switch themselves and stay on for every host.
pub(crate) fn host_passes(passes: u32, shared_size_queries: bool) -> u32 {
    if shared_size_queries { passes } else { passes & !(SPILL_DIET_V2 | POISON_EXACT | POISON_BOUNDS) }
}
/// The passes over the module.
pub const MODULE: u32 = DEAD
    | FOLD
    | REUSE
    | FACTS
    | LOADS
    | EXT_FOLD
    | MEM_FWD
    | LICM
    | BARRIERS
    | SPEC_LICM
    | GUARDS
    | CHAINS
    | EXEC_SSA;
/// Every pass but [`SINK_D`], [`SINK_SAMPLES`], [`SPILL_SHRINK`], [`INT_OPT`] and
/// [`PURE_SLOT_STRIDES`], [`LOCAL_REMAT`], [`CHAINS_FREQ`] and [`EXEC_SSA_V3`], which only their
/// own switches turn on.
pub const ALL: u32 = MODULE | FIRST | REMAT;
/// The passes that run when nothing says which: the original default passes
/// (`63`) and [`GUARDS`] and [`CHAINS`] (`12351`; `BAREMETAL_SHADER_OPT=63` is
/// the passes of before). mandy measured on the title's 2,703 compute
/// programs: guard selects -42 %, instructions -2.4 % overall and -25..35 %
/// in the heaviest programs.
pub const DEFAULT: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIRST | GUARDS | CHAINS;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: immediate dominator (`usize::MAX` if unreachable).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` given immediate dominators `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if b >= idom.len() || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        let next = idom[cur];
        if next == cur || next == usize::MAX {
            return false;
        }
        cur = next;
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// Memory domain for a pointer traced through GEP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    /// Immutable constant global (`init.is_some()`).
    ConstGlobal(u32),
    /// Non-escaping thread-private global (`space == 0`, `init.is_none()`).
    PrivateGlobal(u32),
    /// Non-escaping thread-group shared global (`space == 3`, LDS).
    SharedGlobal(u32),
    /// Escaped global or non-global pointer.
    Unknown,
}

/// Constant canonical scalar-leaf vs dynamic GEP path from a [`PtrRoot`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    /// Canonical in-bounds root-to-scalar-leaf path with its exact leaf type.
    Const(Ty, Vec<u64>),
    Dynamic,
}

/// Fine-grained classification of `Effect::Writes` `dx.op.*` calls for
/// non-aliasing tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// Stage output sinks (`storeOutput*`, `emitIndices`, etc.): never alias
    /// buffers, textures, LDS, private memory, or wave lanes.
    OutputOnly,
    /// Resource buffer/texture stores and atomics: invalidate DXIL resource
    /// reads, never alias LDS, non-escaping private memory, or wave lanes.
    ResourceMemory,
    /// `dx.op.barrier`: synchronises shared/UAV memory according to mode bits;
    /// never aliases non-escaping thread-private memory.
    Barrier,
    /// `dx.op.discard` or any unrecognised side-effecting call.
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

/// Tracked values of non-escaping thread-private globals (`space == 0`).
#[derive(Default, Clone)]
struct PrivateVals {
    const_vals: FxHashMap<(u32, Vec<u64>), V>,
    dyn_vals: FxHashMap<(u32, V, Ty), V>,
}

/// Intra-block `dx.op.barrier` tracking for [`BARRIERS`]: eliminates both
/// immediately adjacent covered barriers and read-after-read barriers between
/// non-escaping LDS (`space == 3`) loads when bounded on the left by a covering
/// group+TGSM barrier (`mode & 9 == 9`) and on the right by either a covering
/// group+TGSM barrier or `Term::Ret` (when `mid_mode` has no UAV fence bits),
/// with no intervening stores, atomics, resource/wave calls, or branches.
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` if the
    /// block terminates in `Term::Ret`.
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    /// Processes a void `dx.op.barrier` call with optional constant `mode`.
    /// Returns `true` if this barrier itself is redundant (adjacent covered)
    /// and should be skipped; marks any dropped earlier read-after-read
    /// barrier in `kept` as `u32::MAX`.
    fn on_barrier(
        &mut self,
        mode: Option<u64>,
        kept: &mut [u32],
        dropped_kept: &mut bool,
        changed: &mut bool,
    ) -> bool {
        if let (Some(prev), Some(m)) = (self.adj, mode)
            && (prev & m) == m
        {
            *changed = true;
            return true;
        }
        if let Some(m) = mode {
            let next_pos = kept.len();
            self.rar = match self.rar {
                RarState::AfterAnchor {
                    anchor_mode,
                    saw_lds_load: true,
                } if (m & 9) != 0 && (anchor_mode & m) == m => RarState::AfterMid {
                    anchor_mode,
                    mid_mode: m,
                    mid_pos: next_pos,
                    saw_lds_load: false,
                },
                RarState::AfterMid {
                    anchor_mode,
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                } => {
                    if (m & 9) == 9 && (m & mid_mode) == mid_mode {
                        kept[mid_pos] = u32::MAX;
                        *dropped_kept = true;
                        *changed = true;
                        if (anchor_mode & m) == m {
                            RarState::AfterMid {
                                anchor_mode,
                                mid_mode: m,
                                mid_pos: next_pos,
                                saw_lds_load: false,
                            }
                        } else {
                            RarState::AfterAnchor {
                                anchor_mode: m,
                                saw_lds_load: false,
                            }
                        }
                    } else if (mid_mode & 9) == 9
                        && (m & 9) != 0
                        && (mid_mode & m) == m
                    {
                        RarState::AfterMid {
                            anchor_mode: mid_mode,
                            mid_mode: m,
                            mid_pos: next_pos,
                            saw_lds_load: false,
                        }
                    } else if (m & 9) == 9 {
                        RarState::AfterAnchor {
                            anchor_mode: m,
                            saw_lds_load: false,
                        }
                    } else {
                        RarState::None
                    }
                }
                _ if (m & 9) == 9 => RarState::AfterAnchor {
                    anchor_mode: m,
                    saw_lds_load: false,
                },
                _ => RarState::None,
            };
            self.adj = Some(m);
        } else {
            self.reset();
        }
        false
    }

    fn on_ret(&self, kept: &mut [u32], dropped_kept: &mut bool, changed: &mut bool) {
        match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            RarState::TailBeforeRet { mid_pos } => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            _ => {}
        }
    }
}

/// A natural loop detected via the dominator tree.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: FxHashMap<V, bool>,
    compares: FxHashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

/// [`Module::float_call_cone`]: the value reaches a float operand of a call along float
/// values only.
const CONE_FLOAT: u8 = 1;
/// [`Module::float_call_cone`]: the value reaches a float operand of a call along a path with
/// a value of another type.
const CONE_ANY: u8 = 2;

/// Which literals [`Module::guards_ssa`] may read in place of a select (the validator refuses
/// `Log(+Inf)` and the like as constant `dx.op` operands, and [`FOLD`] carries literals on).
#[derive(Clone, Copy)]
enum Lit {
    /// No infinite or NaN float literal.
    Finite,
    /// Finite float literals only: an operand in the cone of a call along float values.
    FiniteFloat,
    /// No literal: an integer here may fold into a non-finite float the call reads.
    None,
}

impl Lit {
    fn of(cone: u8) -> Lit {
        match cone {
            0 => Lit::Finite,
            CONE_FLOAT => Lit::FiniteFloat,
            _ => Lit::None,
        }
    }

    fn allows(self, m: &Module, v: V) -> bool {
        let V::Const(k) = v else { return true };
        match self {
            Lit::Finite => !m.non_finite(v),
            Lit::FiniteFloat => matches!(m.consts[k as usize].1, Const::Float(_)) && !m.non_finite(v),
            Lit::None => false,
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Alloca(_, v) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Resize the `xchg` group-shared array to `n` dwords and retarget its GEPs
    /// ([`crate::emit::agx_exchange_slim_enabled`]).
    pub(crate) fn resize_xchg_array(&mut self, g: V, n: u32) {
        let V::Global(gi) = g else {
            return;
        };
        let old_ty = self.globals[gi as usize].ty;
        let TypeDef::Array(_, elem) = self.types[old_ty.0 as usize] else {
            return;
        };
        let space = self.globals[gi as usize].space;
        let new_arr = self.array(n, elem);
        let new_ptr = self.ptr_in(new_arr, space);
        self.globals[gi as usize].ty = new_arr;
        self.globals[gi as usize].ptr = new_ptr;
        for inst in &mut self.insts {
            if let Op::Gep(ty, ptr, _) = &mut inst.op
                && *ptr == g
            {
                *ty = new_arr;
            }
        }
    }

    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes
            & (FOLD
                | REUSE
                | FACTS
                | LOADS
                | EXT_FOLD
                | MEM_FWD
                | LICM
                | BARRIERS
                | SPEC_LICM
                | GUARDS
                | CHAINS
                | EXEC_SSA)
            != 0
        {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            for round in 0..4 {
                // (a runaway translation stops between passes too: `crate::budget`)
                crate::budget::check();
                let mut changed = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & (FOLD | EXT_FOLD) != 0 {
                    changed |= self.prune();
                }
                if passes & (LICM | SPEC_LICM) != 0 {
                    changed |= self.licm(passes & LICM != 0, passes & SPEC_LICM != 0);
                }
                if passes & EXEC_SSA != 0 {
                    let (v2, v3) = (passes & EXEC_SSA_V2 != 0, passes & EXEC_SSA_V3 != 0);
                    let exact = passes & POISON_EXACT != 0;
                    changed |= poison_bounds::with(passes & POISON_BOUNDS != 0, || self.guards_ssa(v2, v3, exact));
                } else if passes & GUARDS != 0 {
                    changed |= self.guards();
                }
                if passes & CHAINS != 0 {
                    if passes & CHAINS_FREQ != 0 {
                        let reordered = self.chains_freq();
                        changed |= reordered;
                        // A rewrite in the last round still needs prefix reuse.
                        if reordered && round == 3 && passes & REUSE != 0 {
                            self.merge(REUSE);
                        }
                    } else {
                        changed |= self.chains();
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        // (after the rounds, before SPILL_SHRINK/SINK_D/REMAT: merge adjacent typed-buffer
        // diamonds and CSE dominating view-class loads so later passes see the compact CFG)
        if passes & TYPED_BUF_CSE != 0 {
            crate::budget::check();
            if self.typed_buf_cse() && passes & (FOLD | REUSE) != 0 {
                self.merge(passes & (FOLD | REUSE | EXEC_SSA));
            }
        }
        if passes & ZERO_SIGN != 0 {
            crate::budget::check();
            self.zero_sign();
        }
        let mut pressure = None;
        // (after the rounds, before the reads sink: a read whose readers moved down follows them)
        if passes & SPILL_SHRINK != 0 {
            crate::budget::check();
            self.spill_shrink_with(&mut pressure);
        }
        // (after the rounds, before REMAT: moved, not copied; REMAT copies what stays hoisted)
        if passes & (SINK_D | SINK_SAMPLES) != 0 {
            crate::budget::check();
            self.sink_reads_with(passes & SINK_D != 0, passes & SINK_SAMPLES != 0, &mut pressure);
        }
        // (after the rounds: REUSE would give a copy its dominating original back)
        if passes & REMAT != 0 {
            crate::budget::check();
            self.remat_with(&mut pressure);
        }
        drop(pressure);
        if passes & DEAD != 0 {
            self.drop_dead(&[]);
        }
        // W12-317 Part 3B (pixel shaders under BAREMETAL_SHADER_PS_OPT_V1): run AFTER `DEAD`
        // so dead instructions neither inflate `max_live` nor block exclusive expression trees.
        if passes & PS_OPT_SINK != 0 {
            crate::budget::check();
            self.ps_opt_intra_block_sink_with(&mut None);
        }
        // After reuse and dead-code removal: reuse would merge the split values again.
        if passes & LOCAL_REMAT != 0 {
            crate::budget::check();
            self.local_remat();
        }
        // (last: its register guard measures the module as it is written)
        if passes & RT_DIET != 0 {
            crate::budget::check();
            self.rt_diet();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    #[allow(clippy::too_many_arguments)]
    fn learn(
        &self,
        repl: &[Option<V>],
        v: V,
        holds: bool,
        facts: &mut Facts,
        learned: &mut Learned,
        depth: u32,
        ext_fold: bool,
    ) {
        let v = if ext_fold { resolve(repl, v) } else { v };
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, true, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, false, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = if ext_fold {
                    (resolve(repl, a), resolve(repl, b))
                } else {
                    (a, b)
                };
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, learned, depth - 1, ext_fold);
            }
            // The opposite comparison of the same operands (and, under
            // `EXT_FOLD`, canonicalised so flipped operands hit the same entry).
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (a, b) = (resolve(repl, a), resolve(repl, b));
                    for (key, val) in [
                        (canonical_cmp(p, a, b), holds),
                        (canonical_cmp(opposite(p), a, b), !holds),
                    ] {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.compares.entry(key)
                        {
                            e.insert(val);
                            learned.compares.push(key);
                        }
                    }
                } else {
                    let key = (opposite(p), a, b);
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(!holds);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(super) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// If `v` is `xor(x, true)` or `xor(true, x)` on `i1`, returns `Some(x)`.
    fn is_bool_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((1, 1))) => Some(a),
            (Some((1, 1)), None) => Some(b),
            _ => None,
        }
    }

    /// Simplifies `xor(x, true)` for an `i1` instruction `i`: returns a direct
    /// replacement value when possible, or rewrites `self.insts[i].op` in place
    /// to an inverted comparison or `xor(x, true)`.
    fn negate_bool_in_place(&mut self, i: u32, x: V, finite: bool, changed: &mut bool) -> Option<V> {
        if let Some((1, k)) = self.int_k(x) {
            return Some(self.bool(k == 0));
        }
        if let Some(orig) = self.is_bool_not(x) {
            return Some(orig);
        }
        if let V::Inst(j) = x
            && let Op::Cmp(p, a, b) = self.insts[j as usize].op
            && (p <= pred::TRUE || (pred::EQ..=pred::SLE).contains(&p))
        {
            let opp = opposite(p);
            if opp == pred::FALSE {
                return Some(self.bool(false));
            }
            if opp == pred::TRUE {
                return Some(self.bool(true));
            }
            // Never emit `fcmp one` (`pred::ONE`): the AMD D3D12 driver
            // treats it as `une`.
            if opp != pred::ONE && !(finite && (self.non_finite(a) || self.non_finite(b))) {
                self.insts[i as usize].op = Op::Cmp(opp, a, b);
                *changed = true;
                return None;
            }
        }
        let yes = self.bool(true);
        let already = matches!(
            self.insts[i as usize].op,
            Op::Bin(Bin::Xor, a, b) if (a == x && b == yes) || (a == yes && b == x)
        );
        if !already {
            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
            *changed = true;
        }
        None
    }

    /// If `v` is an integer instruction of form `(x op c)` (with either operand
    /// order for commutative `op`), returns `Some((x, c))`.
    fn bin_with_const(&self, v: V, want: Bin) -> Option<(V, u64)> {
        let V::Inst(j) = v else { return None };
        let Op::Bin(op, a, b) = self.insts[j as usize].op else {
            return None;
        };
        if op != want {
            return None;
        }
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => Some((a, k)),
            (Some((_, k)), None)
                if matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) =>
            {
                Some((b, k))
            }
            _ => None,
        }
    }

    /// If `v` is a two-valued integer driven by an `i1` condition `c`, returns
    /// `(c, value_when_true, value_when_false)` masked to `bits`.
    fn two_valued_int(&self, v: V, bits: u32) -> Option<(V, u64, u64)> {
        if bits == 1 && self.int_k(v).is_none() {
            return Some((v, 1, 0));
        }
        let V::Inst(j) = v else { return None };
        match self.insts[j as usize].op {
            Op::Select(c, t, f) => {
                let (_, k1) = self.int_k(t)?;
                let (_, k2) = self.int_k(f)?;
                Some((c, k1, k2))
            }
            Op::Cast(Cast::ZExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, 1, 0))
            }
            Op::Cast(Cast::SExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, mask(bits), 0))
            }
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so). When `ext_fold` is false, runs only the base
    /// [`FOLD`] rules so [`DEFAULT`] stays bit-identical.
    fn simplify(&mut self, i: u32, ext_fold: bool, finite: bool, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // (or signed MIN / -1) have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::SDiv
                            if ext_fold
                                && y != 0
                                && !(signed(bits, y) == -1 && x == (1u64 << (bits - 1))) =>
                        {
                            (signed(bits, x) / signed(bits, y)) as u64
                        }
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::SDiv, _, Some(1)) if ext_fold && bits > 1 => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::URem, _, Some(1)) if ext_fold => return Some(self.k(ty, bits, 0)),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if ext_fold && a == b => {
                        return Some(self.k(ty, bits, 0));
                    }
                    _ => {}
                }
                if !ext_fold {
                    return None;
                }
                // Extended algebraic, bitwise, shift-mask, and power-of-two strength reduction.
                match op {
                    Bin::Xor => {
                        if bits == 1 {
                            match (ka, kb) {
                                (None, Some(1)) => return self.negate_bool_in_place(i, a, finite, changed),
                                (Some(1), None) => return self.negate_bool_in_place(i, b, finite, changed),
                                _ => {}
                            }
                        }
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Xor)
                        {
                            let c = (c1 ^ c2) & all;
                            if c == 0 {
                                return Some(x);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, ck);
                            *changed = true;
                            return None;
                        }
                        // `(x ^ y) ^ y => x` and symmetric forms.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == a {
                                return Some(x);
                            }
                            if x == a {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::Add => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Add) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Sub) {
                                let d = c2.wrapping_sub(c1) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x - y) + y => x` and `y + (x - y) => x`.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == b
                        {
                            return Some(x);
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == a
                        {
                            return Some(x);
                        }
                        None
                    }
                    Bin::Sub => {
                        if let Some(c2) = kb {
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Sub) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Add) {
                                let d = c1.wrapping_sub(c2) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x + y) - y => x` and `(y + x) - y => x`.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::And => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::And) {
                                let c = c1 & c2;
                                if c == 0 {
                                    return Some(self.k(ty, bits, 0));
                                }
                                if c == c1 {
                                    return Some(other);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, ck);
                                *changed = true;
                                return None;
                            }
                            // `and(zext i1 b, c)` is `zext i1 b` when bit 0 is set, else 0.
                            if let V::Inst(z) = other
                                && let Op::Cast(Cast::ZExt, src) = self.insts[z as usize].op
                                && self.int_bits(self.type_of(src)) == Some(1)
                            {
                                return Some(if c2 & 1 != 0 {
                                    other
                                } else {
                                    self.k(ty, bits, 0)
                                });
                            }
                        }
                        None
                    }
                    Bin::Or => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Or)
                        {
                            let c = (c1 | c2) & all;
                            if c == all {
                                return Some(self.k(ty, bits, all));
                            }
                            if c == c1 {
                                return Some(other);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, x, ck);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Shl | Bin::LShr | Bin::AShr => {
                        if let Some(c2) = kb
                            && c2 < u64::from(bits)
                            && let Some((x, c1)) = self.bin_with_const(a, op)
                            && c1 < u64::from(bits)
                            && let Some(sum) = c1.checked_add(c2)
                        {
                            if sum < u64::from(bits) {
                                let sk = self.k(ty, bits, sum);
                                self.insts[i as usize].op = Op::Bin(op, x, sk);
                                *changed = true;
                                return None;
                            }
                            if matches!(op, Bin::Shl | Bin::LShr) {
                                return Some(self.k(ty, bits, 0));
                            }
                            let max_s = u64::from(bits - 1);
                            if c1 == max_s {
                                return Some(a);
                            }
                            let sk = self.k(ty, bits, max_s);
                            self.insts[i as usize].op = Op::Bin(Bin::AShr, x, sk);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Mul => {
                        let pow2 = match (ka, kb) {
                            (None, Some(c)) if c > 1 && c.is_power_of_two() => Some((a, c)),
                            (Some(c), None) if c > 1 && c.is_power_of_two() => Some((b, c)),
                            _ => None,
                        };
                        if let Some((x, c)) = pow2 {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::UDiv => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let m = self.k(ty, bits, c - 1);
                            self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                if ext_fold {
                    if p == pred::FALSE {
                        return Some(self.bool(false));
                    }
                    if p == pred::TRUE {
                        return Some(self.bool(true));
                    }
                }
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero). Also fold `FAbs` of a constant f32
                // operand directly here (even when `finite` blocks materializing a non-finite
                // float literal from `FAbs`, the compare produces an `i1`).
                let fp_zero = crate::emit::lower::fp_zero_test();
                let float_bits = |v: V| -> Option<u32> {
                    match v {
                        V::Const(c) => match self.consts[c as usize].1 {
                            Const::Float(bits) => Some(bits),
                            _ => None,
                        },
                        V::Inst(idx) if fp_zero => match &self.insts[idx as usize].op {
                            Op::Call(f, args)
                                if self.funcs[*f as usize].name == "dx.op.unary.f32"
                                    && args.len() == 2
                                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 6) =>
                            {
                                let V::Const(c) = args[1] else { return None };
                                let Const::Float(bits) = self.consts[c as usize].1 else { return None };
                                Some(bits & 0x7FFF_FFFF)
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                };
                let (Some(x), Some(y)) = (float_bits(a), float_bits(b)) else {
                    return None;
                };
                let (x, y) = (f32::from_bits(x), f32::from_bits(y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if !ext_fold {
                    // A bit widened and tested again is the bit.
                    if p == pred::NE
                        && self.int_k(b).is_some_and(|k| k.1 == 0)
                        && let V::Inst(z) = a
                        && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                        && self.type_of(x) == ty
                    {
                        return Some(x);
                    }
                    return None;
                }
                // Comparing `select(c, k1, k2)`, `zext i1 c`, `sext i1 c`, or
                // `i1` against an integer constant reduces directly to a
                // constant, `c`, or `!c`.
                let reduced = if let Some((bits, k)) = self.int_k(b)
                    && let Some((c, k1, k2)) = self.two_valued_int(a, bits)
                {
                    Some((c, holds(k1, k, bits), holds(k2, k, bits)))
                } else if let Some((bits, k)) = self.int_k(a)
                    && let Some((c, k1, k2)) = self.two_valued_int(b, bits)
                {
                    Some((c, holds(k, k1, bits), holds(k, k2, bits)))
                } else {
                    None
                };
                if let Some((c, wt, wf)) = reduced {
                    return match (wt, wf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(c),
                        (false, true) => self.negate_bool_in_place(i, c, finite, changed),
                    };
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                let mut inner = false;
                if ext_fold {
                    while let Some(not_c) = self.is_bool_not(c) {
                        c = not_c;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    }
                }
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                    && !(finite && self.non_finite(t2))
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                    && !(finite && self.non_finite(f2))
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !ext_fold {
                        if self.int_k(t).is_some_and(|k| k.1 == 1)
                            && self.int_k(f).is_some_and(|k| k.1 == 0)
                        {
                            return Some(c);
                        }
                    } else {
                        let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                        match (kt, kf) {
                            (Some(1), Some(0)) => return Some(c),
                            (Some(0), Some(1)) => return self.negate_bool_in_place(i, c, finite, changed),
                            (Some(1), _) => {
                                if f == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                                *changed = true;
                                return None;
                            }
                            (_, Some(0)) => {
                                if t == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                                *changed = true;
                                return None;
                            }
                            _ => {}
                        }
                        if t == c {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        if f == c {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Ptr(..)
        )
    }

    /// Traces pointer `v` through arbitrarily deep GEP chains to its root
    /// global and canonical, provably in-bounds, non-overlapping scalar-leaf
    /// path (or [`PtrPath::Dynamic`] for any dynamic, out-of-bounds, negative,
    /// aggregate, or non-canonical pointer).
    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    /// Per global: whether its address (or any GEP derived from it) escapes
    /// beyond direct `Gep`/`Load`/`Store`/`AtomicRmw`/`CmpXchg` pointer slots.
    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        // Collect GEP roots in RPO order (bases dominate derived GEPs).
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    /// Whether `p` is a provably in-bounds constant pointer to a scalar of
    /// type `val_ty` inside an immutable constant global (safe to load
    /// speculatively during LICM).
    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    /// Whether instruction `i` is a `rawBufferLoad` of the host's view words: its handle is
    /// `createHandleFromBinding` (annotated or not) of SRV `t<SLOT_STRIDES>` in
    /// `ROOT_CBV_SPACE`, one register (`root_srv_handle` in `emit/shader.rs`), and
    /// nothing else. The host fills that buffer before the dispatch and binds it as an SRV
    /// only, so no program writes it while it runs ([`PURE_SLOT_STRIDES`]); the read is bounds
    /// checked (0 past the end) and so cannot fault.
    pub(super) fn reads_slot_strides(&self, i: u32) -> bool {
        use crate::emit::{ROOT_CBV_SPACE, SLOT_STRIDES};
        let Some((name, args)) = self.call_of(V::Inst(i)) else {
            return false;
        };
        if !name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(mut h) = args.get(1).copied() else {
            return false;
        };
        if let Some(("dx.op.annotateHandle", a)) = self.call_of(h) {
            let Some(&inner) = a.get(1) else {
                return false;
            };
            h = inner;
        }
        let Some(("dx.op.createHandleFromBinding", a)) = self.call_of(h) else {
            return false;
        };
        let slot = i64::from(SLOT_STRIDES);
        let (Some(&V::Const(bind)), Some(&index)) = (a.get(1), a.get(2)) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let fields: Vec<Option<i64>> =
            fields.iter().map(|&c| self.int_value(V::Const(c))).collect();
        // (lower bound, upper bound, space, class 0: SRV)
        fields == [Some(slot), Some(slot), Some(i64::from(ROOT_CBV_SPACE)), Some(0)]
            && self.int_value(index) == Some(slot)
    }

    /// The callee's name and the arguments of `v`, a call.
    fn call_of(&self, v: V) -> Option<(&str, &[V])> {
        match v {
            V::Inst(c) => match &self.insts[c as usize].op {
                Op::Call(f, args) => Some((self.funcs[*f as usize].name.as_str(), args.as_slice())),
                _ => None,
            },
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32, deep_gep: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                if deep_gep {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].init.is_some() => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) | Op::Alloca(..) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    fn key(&self, i: u32, ext_fold: bool) -> Option<Key> {
        self.key_with(i, ext_fold, false)
    }

    /// [`Self::key`], with `dims` ([`SPILL_DIET_V2`]) a size query keyed like any other pure
    /// call: one `getDimensions` of a handle (and a mip level) serves those below it.
    fn key_with(&self, i: u32, ext_fold: bool, dims: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    Key::Cmp(cp, ca, cb)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            // A size query stays where the lowering put it: AMD's D3D12
            // compiler (amdxc64 32.0.32029.2010, RDNA4) crashes making the
            // pipeline of some compute programs when one `getDimensions`
            // serves the uses of another below it (29 of the title's
            // `CS_RaytracingResolve` programs; RDNA2 makes them either way). The Metal host's
            // converter has no such limit: with [`SPILL_DIET_V2`] (`dims`) it is reused.
            Op::Call(f, _) if !dims && self.funcs[*f as usize].name == "dx.op.getDimensions" => return None,
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether the current operands expose a stride read in a dominated block.
    /// Walk the tree with only the reads of the current block and its ancestors
    /// in scope, so reads in sibling blocks cannot trigger liveness analysis.
    fn has_cross_block_slot_strides(&self, tree: &Tree, effects: &[Effect]) -> bool {
        enum Step {
            Enter(usize),
            Leave(Vec<Key>),
        }
        let mut known = FxHashMap::default();
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            crate::budget::tick();
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys) => {
                    for key in keys {
                        known.remove(&key);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            for &i in &self.blocks[b].body {
                if let Op::Call(f, _) = &self.insts[i as usize].op
                    && effects[*f as usize] == Effect::Reads
                    && self.reads_slot_strides(i)
                    && let Some(key) = self.key(i, false)
                {
                    if let Some(&from) = known.get(&key) {
                        if from != b {
                            return true;
                        }
                    } else {
                        added.push(key.clone());
                        known.insert(key, b);
                    }
                }
            }
            steps.push(Step::Leave(added));
            for &c in &tree.children[b] {
                steps.push(Step::Enter(c));
            }
        }
        false
    }

    /// Bound each dense liveness matrix to 32 million bits (4 MB). The census
    /// allocates rows for all blocks and rounds the instruction count to words.
    fn slot_stride_liveness_fits(blocks: usize, insts: usize) -> bool {
        blocks.saturating_mul(insts.div_ceil(64)) <= 32_000_000 / 64
    }

    /// [`FOLD`], [`EXT_FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`MEM_FWD`]
    /// and [`BARRIERS`]: one walk over the dominator tree. Returns whether
    /// anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let ext_fold = passes & EXT_FOLD != 0;
        // ([`INT_OPT`] folds as part of [`FOLD`])
        let int_opt = passes & (INT_OPT | FOLD) == INT_OPT | FOLD;
        // Under [`EXEC_SSA`] no value folds into an infinite or NaN literal: a reader rewritten
        // there (`icmp eq (select(g, x, 0)), x` reading `x`) can make one out of values that
        // never were (`Log(bitcast(sext(true)))`), and the validator refuses it by a `dx.op`.
        let finite = passes & EXEC_SSA != 0;
        let mem_fwd = passes & MEM_FWD != 0;
        let barriers_on = passes & BARRIERS != 0;
        let slot_strides = passes & (PURE_SLOT_STRIDES | REUSE) == PURE_SLOT_STRIDES | REUSE;
        let dims = passes & SPILL_DIET_V2 != 0;
        let effects = self.effects();
        let tree = self.dominator_tree();
        let liveness_fits = Self::slot_stride_liveness_fits(self.blocks.len(), self.insts.len());
        // (`try_max_live` builds a compact blocks x cross-block values matrix: asked for at most
        // once, and only behind the size guard)
        let mut low_pressure = None;
        let mut low_pressure = || {
            *low_pressure
                .get_or_insert_with(|| self.try_max_live().is_some_and(|m| m <= remat::GATE))
        };
        let slot_strides_across_blocks =
            slot_strides && liveness_fits && self.has_cross_block_slot_strides(&tree, &effects) && low_pressure();
        // A size query serves those below it in other blocks only at low pressure (the value then
        // lives across them, and so do the guards made of it); above, within its block. With
        // fewer than two queries there is nothing to share, and no pressure to ask for.
        let dims_fn = self.func_ids.get("dx.op.getDimensions").copied();
        let dims_across_blocks = dims
            && passes & REUSE != 0
            && liveness_fits
            && dims_fn.is_some_and(|f| {
                self.insts.iter().filter(|inst| matches!(inst.op, Op::Call(g, _) if g == f)).nth(1).is_some()
            })
            && low_pressure();
        let escaped = if mem_fwd || barriers_on {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & (FOLD | EXT_FOLD) != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) && !(finite && self.non_finite(v)) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: FxHashMap<Key, V> = FxHashMap::default();
        // High-pressure programs still reuse immutable view words across stores in one block.
        let mut local_slot_strides: FxHashMap<Key, V> = FxHashMap::default();
        // Base `LOADS` path (when `MEM_FWD` is off): block reads since last store.
        let mut read: FxHashMap<Key, V> = FxHashMap::default();
        // `MEM_FWD` alias-aware per-block memory tracking.
        let mut read_mem: FxHashMap<Key, V> = FxHashMap::default();
        let mut read_lanes: FxHashMap<Key, V> = FxHashMap::default();
        let mut shared_const: FxHashMap<(u32, Vec<u64>), V> = FxHashMap::default();
        let mut shared_dyn: FxHashMap<(u32, V, Ty), V> = FxHashMap::default();
        let mut unknown_loads: FxHashMap<V, V> = FxHashMap::default();
        let mut pending_const_stores: FxHashMap<(u32, Vec<u64>), usize> = FxHashMap::default();
        let mut pending_dyn_stores: FxHashMap<(u32, V, Ty), usize> = FxHashMap::default();
        let mut exit_private: Vec<Option<PrivateVals>> = if mem_fwd {
            vec![None; self.blocks.len()]
        } else {
            Vec::new()
        };
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            crate::budget::tick();
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(b, keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    if mem_fwd {
                        exit_private[b] = None;
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(
                    &repl,
                    resolve(&repl, c),
                    b == t,
                    &mut facts,
                    &mut learned,
                    8,
                    ext_fold,
                );
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            local_slot_strides.clear();
            let mut priv_vals = if mem_fwd {
                read_mem.clear();
                read_lanes.clear();
                shared_const.clear();
                shared_dyn.clear();
                unknown_loads.clear();
                pending_const_stores.clear();
                pending_dyn_stores.clear();
                if let [p] = tree.preds[b][..] {
                    exit_private[p].clone().unwrap_or_default()
                } else {
                    PrivateVals::default()
                }
            } else {
                PrivateVals::default()
            };
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op {
                    let lookup = if ext_fold {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    };
                    if let Some(&holds) = facts.compares.get(&lookup) {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                }
                if int_opt
                    && let Some(v) = self.int_simplify(i, &mut changed)
                    && !(finite && self.non_finite(v))
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && crate::emit::agx_fp16_sat_opt().sat()
                    && let Some(v) = self.elide_mul24_shift(i)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & (FOLD | EXT_FOLD) != 0
                    && let Some(v) = self.simplify(i, ext_fold, finite, &mut changed)
                    && !(finite && self.non_finite(v))
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if ext_fold
                    && passes & FACTS != 0
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                let mut class =
                    self.class(&effects, i, passes & (MEM_FWD | LICM | SPEC_LICM) != 0);
                let stride_read = slot_strides && class == Effect::Reads && self.reads_slot_strides(i);
                if stride_read {
                    class = Effect::Pure;
                }
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key_with(i, ext_fold, dims)
                {
                    let size_query = matches!(key, Key::Call(f, _) if Some(f) == dims_fn);
                    let local = (stride_read && !slot_strides_across_blocks)
                        || (size_query && !dims_across_blocks);
                    let values = if local { &mut local_slot_strides } else { &mut known };
                    if let Some(&first) = values.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    if !local {
                        added.push(key.clone());
                    }
                    values.insert(key, V::Inst(i));
                }
                if !mem_fwd {
                    // Base `LOADS` path (identical to `DEFAULT = 63`): reads of
                    // memory and wave operations reuse the block's earlier one
                    // until any `Effect::Writes`.
                    if passes & LOADS != 0
                        && matches!(class, Effect::Reads | Effect::Lanes)
                        && let Some(key) = self.key(i, ext_fold)
                    {
                        if let Some(&first) = read.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        read.insert(key, V::Inst(i));
                    }
                    if class == Effect::Writes {
                        read.clear();
                    }
                    if barriers_on {
                        match self.insts[i as usize].op.clone() {
                            Op::Load(_) if class == Effect::Pure => {
                                barriers.on_load(PtrRoot::ConstGlobal(0));
                            }
                            Op::Load(ptr) => {
                                let (root, _) = self.trace_ptr(ptr, &escaped);
                                barriers.on_load(root);
                            }
                            Op::Store(..)
                            | Op::AtomicRmw(..)
                            | Op::CmpXchg(..)
                            | Op::Phi(_) => barriers.reset(),
                            Op::Call(f, args) => match class {
                                Effect::Reads | Effect::Lanes => barriers.reset(),
                                Effect::Pure => {
                                    if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                        barriers.reset();
                                    }
                                }
                                Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                    WriteKind::Barrier => {
                                        let mode = if args.len() == 2
                                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                        {
                                            self.int_k(args[1]).map(|(_, m)| m)
                                        } else {
                                            None
                                        };
                                        if self.is_void(self.insts[i as usize].ty) {
                                            if barriers.on_barrier(
                                                mode,
                                                &mut kept,
                                                &mut dropped_kept,
                                                &mut changed,
                                            ) {
                                                continue;
                                            }
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                    WriteKind::ResourceMemory => {
                                        let name = self.funcs[f as usize]
                                            .name
                                            .strip_prefix("dx.op.")
                                            .unwrap_or(&self.funcs[f as usize].name);
                                        if name.starts_with("atomic") {
                                            barriers.reset();
                                        } else {
                                            barriers.on_non_lds_sink_store();
                                        }
                                    }
                                    WriteKind::All => barriers.reset(),
                                },
                            },
                            _ => {}
                        }
                    }
                } else {
                    match self.insts[i as usize].op.clone() {
                        Op::Load(_) if class == Effect::Pure => {
                            barriers.on_load(PtrRoot::ConstGlobal(0));
                        }
                        Op::Load(ptr) => {
                            let val_ty = self.insts[i as usize].ty;
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            priv_vals.const_vals.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            priv_vals.dyn_vals.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit && !(finite && self.non_finite(v)) {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals.const_vals.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals
                                                .dyn_vals
                                                .insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            shared_const.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            shared_dyn.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit && !(finite && self.non_finite(v)) {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_const.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_dyn.insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::Unknown => {
                                    if let Some(&first) = unknown_loads.get(&ptr)
                                        && self.type_of(first) == val_ty
                                    {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    unknown_loads.insert(ptr, V::Inst(i));
                                }
                                PtrRoot::ConstGlobal(_) => {}
                            }
                            barriers.on_load(root);
                        }
                        Op::Store(ptr, val) => {
                            let val_ty = self.type_of(val);
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if priv_vals.const_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.insert(slot.clone(), val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if priv_vals.dyn_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.dyn_vals.insert(slot, val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::SharedGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        // Never forward space-3 stores to later loads:
                                        // single-wave programs (group <= 32 or native wave64)
                                        // rely on wave-ordered LDS exchange without barriers.
                                        shared_const.remove(&slot);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        shared_const.retain(|(pg, _), _| *pg != g);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                            let (root, _) = self.trace_ptr(ptr, &escaped);
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                    priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    shared_const.retain(|(pg, _), _| *pg != g);
                                    shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_mem.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_mem.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Lanes => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_lanes.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_lanes.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if barriers_on && self.is_void(self.insts[i as usize].ty) {
                                        if barriers.on_barrier(
                                            mode,
                                            &mut kept,
                                            &mut dropped_kept,
                                            &mut changed,
                                        ) {
                                            continue;
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                    let touches_lds = mode.is_none_or(|m| m & (1 | 8) != 0);
                                    let touches_uav = mode.is_none_or(|m| m & (1 | 2 | 4) != 0);
                                    if touches_lds {
                                        shared_const.clear();
                                        shared_dyn.clear();
                                        unknown_loads.clear();
                                        pending_const_stores.retain(|(pg, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                        pending_dyn_stores.retain(|(pg, _, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                    }
                                    if touches_uav {
                                        read_mem.clear();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    read_mem.clear();
                                    let name = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => {
                                    let is_discard = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name)
                                        == "discard";
                                    read_mem.clear();
                                    read_lanes.clear();
                                    shared_const.clear();
                                    shared_dyn.clear();
                                    unknown_loads.clear();
                                    pending_const_stores.clear();
                                    pending_dyn_stores.clear();
                                    if !is_discard {
                                        priv_vals = PrivateVals::default();
                                    }
                                    barriers.reset();
                                }
                            },
                            Effect::Pure => {
                                if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                        },
                        Op::Phi(_) => barriers.reset(),
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if barriers_on && matches!(self.blocks[b].term, Some(Term::Ret)) {
                barriers.on_ret(&mut kept, &mut dropped_kept, &mut changed);
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            if mem_fwd
                && (!priv_vals.const_vals.is_empty() || !priv_vals.dyn_vals.is_empty())
                && tree.children[b].iter().any(|&c| tree.preds[c].len() == 1)
            {
                exit_private[b] = Some(priv_vals);
            }
            steps.push(Step::Leave(b, added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Whether a `dx.op.*` name is a pure value-only math intrinsic safe to
    /// execute speculatively under [`SPEC_LICM`] (never accesses descriptors,
    /// resources, inputs, or memory, and never traps on any bit pattern).
    fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "makeDouble"
                | "splitDouble"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// Whether instruction `i` inside a loop is pure, non-trapping, and safe to
    /// hoist to the loop preheader (`guaranteed`: `i` executes on every entry
    /// to the loop with the exact same active lanes as the preheader, before
    /// any `dx.op.discard` or unknown side-effecting call).
    ///
    /// Plain [`LICM`] (`hoist_guaranteed`) hoists only from `guaranteed` blocks
    /// plus provably in-bounds constant-table loads. [`SPEC_LICM`] (`hoist_spec`)
    /// additionally allows hoisting non-trapping ALU and pure math intrinsics
    /// from conditional (`!guaranteed`) loop blocks; that avoids per-iteration
    /// recomputation when the branch is hot, but executes the expression even
    /// when the branch is never taken and lengthens live ranges across the loop
    /// (which can raise register pressure and hurt occupancy). Resource,
    /// descriptor, and uniformity-sensitive calls never hoist speculatively.
    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        hoist_guaranteed: bool,
        hoist_spec: bool,
    ) -> bool {
        let allow_alu = (guaranteed && hoist_guaranteed) || (!guaranteed && hoist_spec);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                allow_alu && self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => {
                allow_alu
                    && self
                        .int_k(*rhs)
                        .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => allow_alu,
            Op::Load(p) => {
                self.class(effects, i, true) == Effect::Pure
                    && ((guaranteed && hoist_guaranteed)
                        || ((hoist_guaranteed || hoist_spec)
                            && self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty)))
            }
            Op::Call(f, _) => {
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return hoist_guaranteed;
                }
                if !hoist_spec {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                Self::is_speculatable_pure_call(name)
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) | Op::Alloca(..) => false,
        }
    }

    /// Whether every operand of instruction `i` is defined outside the loop
    /// `in_loop` and dominates `dom_target`.
    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    /// Splits conditional entry edge `entry_pred -> header` into
    /// `entry_pred -> ph -> header`, updating header phis, `tree`, and outer
    /// loop memberships.
    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// [`LICM`] and [`SPEC_LICM`]: hoists pure, non-trapping loop-invariant
    /// instructions out of natural loops (innermost first) to their dominating
    /// preheader.
    fn licm(&mut self, hoist_guaranteed: bool, hoist_spec: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        // Group all backedges `(latch -> header)` by header.
        let mut latches_by_header: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        if latches_by_header.is_empty() {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        // Innermost loops first, deterministically ordered by header.
        loops.sort_by_key(|l| (l.size, l.header));

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            // Blocks reached unconditionally from `header` along a single-pred /
            // single-succ `Term::Br` chain without any intervening
            // `WriteKind::All` call (e.g. `dx.op.discard`). Instructions in
            // these blocks (before any `WriteKind::All` in the block itself)
            // run on every loop entry with the exact same active lanes as the
            // preheader, preserving dynamic uniformity and preventing
            // speculation past conditional branches or discards.
            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();

            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        if self.can_hoist(&effects, i, guaranteed, hoist_guaranteed, hoist_spec)
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// [`GUARDS`]. A value is needed "only when `g`" if everything that reads it is: a
    /// `select(g, v, other)` takes `v` only where `g` holds, and a value without effect
    /// (arithmetic, a comparison, a select, a pure call) needs its operands where its own
    /// readers need it. A join, a store, an atomic, a load, a call with an effect or that reads
    /// other lanes (a lane there is read whether `g` holds in it or not; derivatives too), an
    /// integer division (a select may keep its divisor from zero), and a branch condition
    /// need their operands always. The select `s = select(g, a, b)` that is needed only when
    /// `g` holds is `a` wherever it is read: the lanes where it is not are not observed.
    /// Returns whether a select was replaced. From ProjectLeonida/mandy 6fe0a340d.
    fn guards(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq)]
        enum Need {
            Unread,
            When(V),
            Always,
        }
        fn merge(a: Need, b: Need) -> Need {
            match (a, b) {
                (Need::Unread, x) | (x, Need::Unread) => x,
                (Need::When(x), Need::When(y)) if x == y => a,
                _ => Need::Always,
            }
        }
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.insts.len();
        let mut need = vec![Need::Unread; n];
        let raise = |need: &mut [Need], v: V, by: Need| {
            if let V::Inst(i) = v {
                need[i as usize] = merge(need[i as usize], by);
            }
        };
        // The blocks the walk below leaves out (none reaches them): what they read, always.
        let mut reached = vec![false; self.blocks.len()];
        for &b in &tree.order {
            reached[b] = true;
        }
        for (b, block) in self.blocks.iter().enumerate() {
            let unreached = !reached[b];
            for &i in block.phis.iter().chain(block.body.iter().filter(|_| unreached)) {
                for_each_operand(&self.insts[i as usize].op, |v| raise(&mut need, v, Need::Always));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                raise(&mut need, c, Need::Always);
            }
        }
        let is_float = |t: Ty| matches!(self.types[t.0 as usize], TypeDef::Float | TypeDef::Half);
        // (every definition comes before its readers in the order, apart from joins)
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                let inst = &self.insts[i as usize];
                let base = need[i as usize];
                let pure = match &inst.op {
                    // (an integer division the select kept away from zero is not one with the new value)
                    Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => is_float(inst.ty),
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                    Op::Call(f, args) => {
                        effects[*f as usize] == Effect::Pure && !self.reads_quad(*f, args)
                    }
                    _ => false,
                };
                if !pure {
                    for_each_operand(&inst.op, |v| raise(&mut need, v, Need::Always));
                    continue;
                }
                if base == Need::Unread {
                    continue;
                }
                match &inst.op {
                    Op::Select(c, t, f) => {
                        let on_true = match base {
                            Need::When(_) => base,
                            _ => Need::When(*c),
                        };
                        raise(&mut need, *c, base);
                        raise(&mut need, *t, on_true);
                        raise(&mut need, *f, base);
                    }
                    op => for_each_operand(op, |v| raise(&mut need, v, base)),
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Select(g, a, _) = self.insts[i as usize].op
                    && need[i as usize] == Need::When(g)
                    && a != V::Inst(i)
                {
                    repl[i as usize] = Some(a);
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }
        self.replace_everywhere(&repl);
        true
    }

    /// [`EXEC_SSA`]: [`GUARDS`] where "needed only when" is a set `K` of conjuncts (the terms of
    /// the `and` chains a condition is made of: an `and` of booleans, a select that gives false
    /// on one side), so that the value is seen only in lanes where every term of `K` holds.
    /// Readers that need a value under `K` and `L` need it under `K ∩ L` (none in common:
    /// always). `select(c, t, f)` needed under `K` needs `t` under `K ∪ conj(c)`, and `c` and
    /// `f` under `K`. Each operand of a pure instruction that is `select(g, a, _)` with
    /// `conj(g) ⊆` the operand's set is `a` there: in every lane that sees the result `g` holds,
    /// and `a` dominates the reader as the select does. The select itself stays for its other
    /// readers (the dead-code pass removes it when none is left). What [`GUARDS`] keeps always
    /// (joins, stores, loads, atomics, calls with effects, other lanes' reads, derivatives,
    /// integer division, branch conditions) is kept always here, and so are the operands of
    /// what an out-of-range value makes poison or out of bounds in the lanes outside the
    /// guard: shifts, float to integer, and every call but `dx.op` math (constant buffer
    /// rows, handles and sizes are pure, yet index something). A new value that may itself be
    /// poison is never read in place of its select: [`CHAINS`] turns `select(c, t, false)`
    /// into `c & t`, which carries poison from `t` where `c` is false. Nor is the condition of
    /// a select with an arm that may be poison (the new condition would pick that arm where
    /// the select gave the other), nor a non-finite float literal by a `dx.op` call, nor, in
    /// the cone of a float call operand ([`Module::float_call_cone`]), a literal [`FOLD`] could
    /// carry into a non-finite one (an integer bitcast to float). Returns whether an operand
    /// was rewritten.
    ///
    /// `v2` ([`EXEC_SSA_V2`]): a shift or integer division that is read under `K` is no longer
    /// refused whole: the operands it is defined for at every value ([`Module::free_operands`])
    /// are rewritten and needed under `K` as a total reader's are, the others are kept and
    /// needed always. Sound for the same reason the total readers are: in every lane outside
    /// `K` (where the rewritten operand may now be any value that is not poison) the result is
    /// not observed, and no new poison or undefined behaviour appears there, because the
    /// operand it depends on is the one that stays as it was in every lane.
    ///
    /// `v3` ([`EXEC_SSA_V3`]): a set also holds conditions known false in its lanes. The false
    /// arm of `select(c, t, f)` needed under `K` is needed under `K` and `not c` (and the terms
    /// of `x` for `c = not x`; the true arm then has `not x`). An operand `select(g, a, old)`
    /// whose guard has every term of a condition known false (`g ⇒ h`, `h` false, so `g` is)
    /// is `old` there, as long as `old` may not be poison. Not for the arms of a select with an
    /// arm that may be poison. And instructions [`Module::live_instructions`] leaves out raise
    /// no need: their values are never seen.
    fn guards_ssa(&mut self, v2: bool, v3: bool, exact: bool) -> bool {
        /// Most conjuncts a set keeps (dropping some only weakens it).
        const MOST: usize = 64;
        /// Most refuted conditions a set keeps ([`EXEC_SSA_V3`]; dropping some only weakens it).
        const MOST_FALSE: usize = 16;
        #[derive(Clone, Copy, PartialEq)]
        enum Need {
            Unread,
            /// An index into `Sets::sets`: sorted, deduplicated, never both empty.
            When(u32),
            Always,
        }
        /// What holds in every lane a value is seen in: each term of `.0`, and the negation of
        /// each condition of `.1` (only [`EXEC_SSA_V3`] makes any: the false arm of a select).
        type Facts = (Vec<V>, Vec<V>);
        #[derive(Default)]
        struct Sets {
            sets: Vec<Facts>,
            index: FxHashMap<Facts, u32>,
        }
        impl Sets {
            fn intern(&mut self, (mut set, mut not): Facts) -> Need {
                set.sort_unstable();
                set.dedup();
                set.truncate(MOST);
                not.sort_unstable();
                not.dedup();
                not.truncate(MOST_FALSE);
                if set.is_empty() && not.is_empty() {
                    return Need::Always;
                }
                let facts = (set, not);
                if let Some(&k) = self.index.get(&facts) {
                    return Need::When(k);
                }
                let k = self.sets.len() as u32;
                self.index.insert(facts.clone(), k);
                self.sets.push(facts);
                Need::When(k)
            }
            fn merge(&mut self, a: Need, b: Need) -> Need {
                match (a, b) {
                    (Need::Unread, x) | (x, Need::Unread) => x,
                    (Need::When(x), Need::When(y)) if x == y => a,
                    (Need::When(x), Need::When(y)) => {
                        let common = |ours: &[V], theirs: &[V]| -> Vec<V> {
                            let kept = ours.iter().copied();
                            kept.filter(|v| theirs.binary_search(v).is_ok()).collect()
                        };
                        let (ours, theirs) = (&self.sets[x as usize], &self.sets[y as usize]);
                        let facts = (common(&ours.0, &theirs.0), common(&ours.1, &theirs.1));
                        self.intern(facts)
                    }
                    _ => Need::Always,
                }
            }
            /// `base` and the terms `more` (a select's condition, for its true side), and the
            /// refuted conditions `refuted` (for its false side, [`EXEC_SSA_V3`]).
            fn with(&mut self, base: Need, more: &[V], refuted: &[V]) -> Need {
                let (mut set, mut not) = match base {
                    Need::When(k) => self.sets[k as usize].clone(),
                    _ => (Vec::new(), Vec::new()),
                };
                set.extend_from_slice(more);
                not.extend_from_slice(refuted);
                self.intern((set, not))
            }
            /// Whether every term of `terms` is in the set `need` holds under.
            fn implies(&self, need: Need, terms: &[V]) -> bool {
                let Need::When(k) = need else { return false };
                let set = &self.sets[k as usize].0;
                terms.iter().all(|v| set.binary_search(v).is_ok())
            }
            /// [`EXEC_SSA_V3`]: whether the conjunction `terms` is false in every lane `need`
            /// holds in: a condition `h` it refutes has its every term among `terms` (`g ⇒ h`,
            /// and `h` is false, so `g` is).
            fn refutes(&self, conj: &FxHashMap<V, Vec<V>>, need: Need, terms: &[V]) -> bool {
                let Need::When(k) = need else { return false };
                self.sets[k as usize].1.iter().any(|h| match conj.get(h) {
                    Some(hs) => hs.iter().all(|t| terms.binary_search(t).is_ok()),
                    None => terms.binary_search(h).is_ok(),
                })
            }
        }
        fn raise(need: &mut [Need], sets: &mut Sets, v: V, by: Need) {
            if let V::Inst(i) = v {
                need[i as usize] = sets.merge(need[i as usize], by);
            }
        }
        /// What `v` is in the lanes `need` holds in: through guarded selects whose guard it
        /// implies, to their new values, and ([`EXEC_SSA_V3`]) through those whose guard it
        /// refutes, to their old values; never to one that may be poison (`poison`): the
        /// reader would then make poison in the lanes outside the guard, which an `and` of
        /// [`CHAINS`] (`select(c, t, false)` as `c & t`) carries on. Nor to a literal `lit`
        /// refuses ([`Lit`]).
        fn through(
            m: &Module,
            conj: &FxHashMap<V, Vec<V>>,
            sets: &Sets,
            poison: &[bool],
            lit: Lit,
            mut v: V,
            need: Need,
        ) -> V {
            let usable = |x: V, v: V| x != v && !m.may_be_poison(poison, x) && lit.allows(m, x);
            for _ in 0..64 {
                let V::Inst(i) = v else { break };
                let Op::Select(g, a, old) = m.insts[i as usize].op else { break };
                let Some(terms) = conj.get(&g) else { break };
                if usable(a, v) && sets.implies(need, terms) {
                    v = a;
                } else if usable(old, v) && sets.refutes(conj, need, terms) {
                    v = old;
                } else {
                    break;
                }
            }
            v
        }
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let (poison, anchors) = self.poison(exact);
        let cone = self.float_call_cone();
        let tree = self.dominator_tree();
        let n = self.insts.len();
        // The conjuncts of every select's condition.
        let mut conj: FxHashMap<V, Vec<V>> = FxHashMap::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Select(g, ..) = self.insts[i as usize].op
                    && !conj.contains_key(&g)
                {
                    let terms = self.conjuncts(g);
                    conj.insert(g, terms);
                    // (the negated condition's terms: the false arm of `select(not x, ..)`)
                    if v3
                        && let Some(x) = self.is_bool_not(g)
                        && !conj.contains_key(&x)
                    {
                        let terms = self.conjuncts(x);
                        conj.insert(x, terms);
                    }
                }
            }
        }
        let mut sets = Sets::default();
        let mut need = vec![Need::Unread; n];
        let mut reached = vec![false; self.blocks.len()];
        for &b in &tree.order {
            reached[b] = true;
        }
        let is_float = |t: Ty| matches!(self.types[t.0 as usize], TypeDef::Float | TypeDef::Half);
        // EXEC_SSA_V3: what nothing with an effect, no branch and no join that is itself read
        // reads (the dead-code pass drops it) needs nothing of its operands: an unread shift
        // or join no longer pins the selects it reads. Nothing is removed here: it keeps
        // reading what it read, and its value is never seen. Except what can be undefined
        // (an integer division, a load, a call other than total math): it stays live, unread
        // or not, so its operands are needed always. An unread one is still run without
        // [`DEAD`], and with [`REUSE`] a later guarded copy of a rewritten one would read it
        // in every lane: a divisor read through a select could be 0 where it was not.
        let live = v3.then(|| {
            let mut keep = Vec::new();
            for &b in &tree.order {
                for &i in &self.blocks[b].body {
                    let inst = &self.insts[i as usize];
                    let ub = match &inst.op {
                        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => !is_float(inst.ty),
                        Op::Load(_) => true,
                        Op::Call(f, args) => {
                            !(effects[*f as usize] == Effect::Pure && self.total_math(*f, args))
                        }
                        _ => false,
                    };
                    if ub {
                        keep.push(V::Inst(i));
                    }
                }
            }
            self.live_instructions(&keep, &reached)
        });
        let dead = |i: u32| live.as_ref().is_some_and(|live| !live[i as usize]);
        for (b, block) in self.blocks.iter().enumerate() {
            let unreached = !reached[b];
            let phis = block.phis.iter().filter(|&&p| unreached || !dead(p));
            for &i in phis.chain(block.body.iter().filter(|_| unreached)) {
                for_each_operand(&self.insts[i as usize].op, |v| raise(&mut need, &mut sets, v, Need::Always));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                raise(&mut need, &mut sets, c, Need::Always);
            }
        }
        let mut edits: Vec<(u32, Op)> = Vec::new();
        // Readers before definitions (joins aside, which need always): a value's need is final
        // when the walk reaches it.
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                if dead(i) {
                    continue;
                }
                let inst = &self.insts[i as usize];
                let base = need[i as usize];
                // Whether the instruction is defined, and not poison, for every operand value it
                // can see in the lanes outside a guard (an operand's new value there is any
                // number): no shift (poison by the width or more), no float to integer (poison
                // out of range), no integer division, and of calls only the math of `dx.op`
                // (resource, handle, constant buffer and input calls index something).
                let pure = match &inst.op {
                    Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, ..)
                    | Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => false,
                    Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => is_float(inst.ty),
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                    Op::Call(f, args) => {
                        effects[*f as usize] == Effect::Pure
                            && self.total_math(*f, args)
                            && !self.reads_quad(*f, args)
                    }
                    _ => false,
                };
                if !pure {
                    // EXEC_SSA_V2: a read shift or integer division, operand by operand (an
                    // unread one stays refused whole, as before: its operands are needed always).
                    if v2
                        && base != Need::Unread
                        && let Op::Bin(kind, lhs, rhs) = inst.op
                        && let Some([free_lhs, free_rhs]) = self.free_operands(kind, inst.ty, rhs)
                    {
                        let lit = Lit::of(cone[i as usize]);
                        let mut operand = |v: V, free: bool, rewrote: &mut bool| {
                            if !free {
                                raise(&mut need, &mut sets, v, Need::Always);
                                return v;
                            }
                            let r = through(self, &conj, &sets, &poison, lit, v, base);
                            *rewrote |= r != v;
                            raise(&mut need, &mut sets, r, base);
                            r
                        };
                        let mut rewrote = false;
                        let new_lhs = operand(lhs, free_lhs, &mut rewrote);
                        let new_rhs = operand(rhs, free_rhs, &mut rewrote);
                        if rewrote {
                            edits.push((i, Op::Bin(kind, new_lhs, new_rhs)));
                        }
                        continue;
                    }
                    for_each_operand(&inst.op, |v| raise(&mut need, &mut sets, v, Need::Always));
                    continue;
                }
                if base == Need::Unread {
                    continue;
                }
                // POISON_EXACT: what a bounded conversion rests on reads what it read.
                if anchors.get(i as usize).copied().unwrap_or(false) {
                    for_each_operand(&inst.op, |v| raise(&mut need, &mut sets, v, base));
                    continue;
                }
                let mut op = inst.op.clone();
                let mut rewrote = false;
                if let Op::Select(c, t, f) = &mut op {
                    // An arm that may be poison is chosen by the condition alone: a condition
                    // read in place of its select picks it where the select gave the other
                    // arm. The condition stays, and is needed always (so are its producers).
                    let exposes = self.may_be_poison(&poison, *t) || self.may_be_poison(&poison, *f);
                    // EXEC_SSA_V3: the false arm is seen only where `c` is false (and, for
                    // `c = not x`, where `x` holds; the true arm where `x` is false). Not with
                    // an arm that may be poison: an arm made a literal `false` would let
                    // [`CHAINS`] make the select an `and` that carries the other arm's poison.
                    let signed = v3 && !exposes;
                    let not_c = if signed { self.is_bool_not(*c) } else { None };
                    let terms_of = |v: V| conj.get(&v).cloned().unwrap_or_else(|| vec![v]);
                    let on_true = sets.with(base, &terms_of(*c), not_c.as_slice());
                    let on_false = if signed {
                        let held = not_c.map(terms_of).unwrap_or_default();
                        sets.with(base, &held, &[*c])
                    } else {
                        base
                    };
                    let lit = Lit::of(cone[i as usize]);
                    let (cond, cond_need) = if exposes {
                        (*c, Need::Always)
                    } else {
                        (through(self, &conj, &sets, &poison, lit, *c, base), base)
                    };
                    let new = (
                        cond,
                        through(self, &conj, &sets, &poison, lit, *t, on_true),
                        through(self, &conj, &sets, &poison, lit, *f, on_false),
                    );
                    rewrote = new != (*c, *t, *f);
                    (*c, *t, *f) = new;
                    raise(&mut need, &mut sets, new.0, cond_need);
                    raise(&mut need, &mut sets, new.1, on_true);
                    raise(&mut need, &mut sets, new.2, on_false);
                } else {
                    // Pure calls here are all `dx.op` math, never folded: only their own
                    // operands must not be non-finite literals.
                    let lit = match op {
                        Op::Call(..) => Lit::Finite,
                        _ => Lit::of(cone[i as usize]),
                    };
                    map_operands(&mut op, |v| {
                        let r = through(self, &conj, &sets, &poison, lit, v, base);
                        rewrote |= r != v;
                        r
                    });
                    for_each_operand(&op, |v| raise(&mut need, &mut sets, v, base));
                }
                if rewrote {
                    edits.push((i, op));
                }
            }
        }
        if edits.is_empty() {
            return false;
        }
        for (i, op) in edits {
            self.insts[i as usize].op = op;
        }
        true
    }

    /// The terms of the conjunction `g` ([`Module::guards_ssa`]): the leaves of its `and`s of
    /// booleans and of its selects that give false on one side (`select(c, t, false)` is
    /// `c & t`), true left out; `g` alone when there are too many.
    fn conjuncts(&self, g: V) -> Vec<V> {
        let boolean = |i: u32| matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Int(1));
        let mut terms = Vec::new();
        let mut stack = vec![g];
        let mut budget = 64u32;
        while let Some(v) = stack.pop() {
            let Some(left) = budget.checked_sub(1) else { return vec![g] };
            budget = left;
            if self.int_k(v) == Some((1, 1)) {
                continue;
            }
            if let V::Inst(i) = v
                && boolean(i)
            {
                match self.insts[i as usize].op {
                    Op::Bin(Bin::And, a, b) => {
                        stack.extend([a, b]);
                        continue;
                    }
                    Op::Select(c, t, f) if self.int_k(f) == Some((1, 0)) => {
                        stack.extend([c, t]);
                        continue;
                    }
                    _ => {}
                }
            }
            terms.push(v);
        }
        terms.sort_unstable();
        terms.dedup();
        terms
    }

    /// Whether `f` is `dx.op` math ([`Module::guards_ssa`]): its result is a function of its
    /// operands alone, defined for every value of them (no resource, handle, constant buffer
    /// row or input index among them). Derivatives are math too ([`Module::reads_quad`]). Of
    /// `tertiary` only the multiply-adds (`FMad`, `Fma`, `IMad`, `UMad`; not `Msad`, `Ibfe`,
    /// `Ubfe`, nor an opcode that is not a constant).
    fn total_math(&self, f: u32, args: &[V]) -> bool {
        let Some(rest) = self.funcs[f as usize].name.strip_prefix("dx.op.") else {
            return false;
        };
        let class = rest.split('.').next();
        if class == Some("tertiary") {
            return args.first().and_then(|&op| self.int_k(op)).is_some_and(|(_, k)| (46..=49).contains(&k));
        }
        matches!(
            class,
            Some(
                "unary"
                    | "unaryBits"
                    | "binary"
                    | "binaryWithTwoOuts"
                    | "binaryWithCarry"
                    | "quaternary"
                    | "dot2"
                    | "dot3"
                    | "dot4"
                    | "isSpecialFloat"
                    | "legacyF32ToF16"
                    | "legacyF16ToF32"
                    | "makeDouble"
                    | "splitDouble"
            )
        )
    }

    /// Per instruction, whether its result may be poison in some lane ([`Module::guards_ssa`]):
    /// a shift whose amount is not known below the width, a float to integer, a call whose
    /// result is undefined for some operands (another lane's value by an index, `Msad`, any
    /// `tertiary` but the multiply-adds), or what reads one or an undef: every instruction and
    /// call (a wave or quad read gives another lane's poison), and private memory once a store
    /// may have written one.
    ///
    /// With `exact` ([`POISON_EXACT`]), an `undef` placeholder of a resource call taints nothing,
    /// a conversion bounded by its bits and a lane read by an index in range make no poison
    /// ([`poison_exact`]). The second value marks the instructions those conversions rest on
    /// (empty without `exact`).
    fn poison(&self, exact: bool) -> (Vec<bool>, Vec<bool>) {
        let mut poison = vec![false; self.insts.len()];
        let mut anchors = Vec::new();
        let mut bounded = super::FxHashSet::default();
        if exact {
            anchors = vec![false; self.insts.len()];
            for block in &self.blocks {
                for &i in &block.body {
                    if let Op::Cast(op @ (Cast::FpToUi | Cast::FpToSi), src) = self.insts[i as usize].op
                        && let Some(rests_on) = self.bounded_conversion(i, op, src)
                    {
                        for j in rests_on {
                            anchors[j as usize] = true;
                        }
                        bounded.insert(i);
                    }
                }
            }
        }
        let mut memory = false;
        loop {
            let mut changed = false;
            for block in &self.blocks {
                crate::budget::tick();
                for &i in block.phis.iter().chain(&block.body) {
                    let inst = &self.insts[i as usize];
                    let mut tainted = false;
                    let call = match &inst.op {
                        Op::Call(f, _) if exact => Some(*f),
                        _ => None,
                    };
                    for_each_operand(&inst.op, |v| {
                        tainted |= self.may_be_poison(&poison, v) && !call.is_some_and(|f| self.placeholder(f, v));
                    });
                    let (reads, writes) = match &inst.op {
                        Op::Load(_) => (true, false),
                        Op::Store(..) => (false, true),
                        Op::AtomicRmw(..) | Op::CmpXchg(..) => (true, true),
                        _ => (false, false),
                    };
                    if writes && tainted && !memory {
                        memory = true;
                        changed = true;
                    }
                    let makes = match &inst.op {
                        Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, by) => {
                            !self.below_width(inst.ty, *by) && !self.bounded_shift(inst.ty, *by)
                        }
                        Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => !bounded.contains(&i),
                        Op::Call(f, args) => {
                            self.call_makes_poison(*f, args)
                                && !(exact && self.lane_read_in_range(*f, args))
                                && !self.bounded_lane_read(*f, args)
                        }
                        _ => false,
                    };
                    if !poison[i as usize] && (makes || tainted || (reads && memory)) {
                        poison[i as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                return (poison, anchors);
            }
        }
    }

    /// Whether a call of `f` with `args` may give an undefined value whatever its operands
    /// ([`Module::poison`]): a read of another lane by an index (out of range or inactive),
    /// and a `tertiary` that is not a multiply-add (`Msad`, `Ibfe`, `Ubfe`).
    fn call_makes_poison(&self, f: u32, args: &[V]) -> bool {
        let name = &self.funcs[f as usize].name;
        name.starts_with("dx.op.waveReadLaneAt.")
            || name.starts_with("dx.op.quadReadLaneAt.")
            || (name.starts_with("dx.op.tertiary.") && !self.total_math(f, args))
    }

    /// Which values reach a float operand of a call ([`Module::guards_ssa`]): `CONE_FLOAT`
    /// along float values only, `CONE_ANY` along a path with a value of another type. Through
    /// every instruction but a call (calls are never folded to a literal); joins included.
    /// [`FOLD`] makes a float literal only by bitcasting an integer one, so on a float-only
    /// path a finite float literal stays finite, while an integer (or a float bitcast to one)
    /// can fold into `+Inf` or NaN: `Log(bitcast(x | 0x7f800000))`.
    fn float_call_cone(&self) -> Vec<u8> {
        let is_float = |v: V| {
            let t = self.type_of(v);
            matches!(self.types[t.0 as usize], TypeDef::Float | TypeDef::Half)
        };
        let mut cone = vec![0u8; self.insts.len()];
        let mut work = Vec::new();
        let mark = |cone: &mut [u8], work: &mut Vec<u32>, v: V, by: u8| {
            if let V::Inst(i) = v
                && cone[i as usize] < by
            {
                cone[i as usize] = by;
                work.push(i);
            }
        };
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                if let Op::Call(_, args) = &self.insts[i as usize].op {
                    for &a in args {
                        if is_float(a) {
                            mark(&mut cone, &mut work, a, CONE_FLOAT);
                        }
                    }
                }
            }
        }
        while let Some(i) = work.pop() {
            crate::budget::tick();
            let op = &self.insts[i as usize].op;
            if matches!(op, Op::Call(..)) {
                continue;
            }
            let by = cone[i as usize];
            for_each_operand(op, |v| {
                let to = if by == CONE_FLOAT && is_float(v) { CONE_FLOAT } else { CONE_ANY };
                mark(&mut cone, &mut work, v, to);
            });
        }
        cone
    }

    /// Whether `v` is a float literal that is infinite or NaN (of a type other than `half` and
    /// `float`, any float literal).
    fn non_finite(&self, v: V) -> bool {
        let V::Const(k) = v else { return false };
        let (ty, Const::Float(bits)) = &self.consts[k as usize] else {
            return false;
        };
        match self.types[ty.0 as usize] {
            TypeDef::Float => (bits >> 23) & 0xff == 0xff,
            TypeDef::Half => (bits >> 10) & 0x1f == 0x1f,
            _ => true,
        }
    }

    /// Whether `v` may be poison or undef, given [`Module::poison`].
    fn may_be_poison(&self, poison: &[bool], v: V) -> bool {
        match v {
            V::Inst(i) => poison[i as usize],
            V::Const(k) => matches!(self.consts[k as usize].1, Const::Undef),
            V::Global(_) | V::Func(_) => false,
        }
    }

    /// Whether the shift amount `by` is below the width of the integer type `ty`: a constant,
    /// or an `and` with one.
    fn below_width(&self, ty: Ty, by: V) -> bool {
        let Some(bits) = self.int_bits(ty) else {
            return false;
        };
        let small = |v: V| self.int_k(v).is_some_and(|(_, k)| k < u64::from(bits));
        small(by)
            || matches!(by, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Bin(Bin::And, a, b) if small(a) || small(b)))
    }

    /// [`EXEC_SSA_V2`]: of the integer shift or division `kind` of type `ty` by `rhs`, which of
    /// its operands `[lhs, rhs]` it is defined for (never poison, never undefined behaviour)
    /// at every value they can take; the others decide it and must stay as they are. A shift
    /// is poison by its amount alone (the width or more): the shifted value is free, and so is
    /// the amount where [`Module::below_width`] proves it in range by its own instruction (a
    /// constant, or an `and` with one, which bounds whatever it is made of). An unsigned
    /// division or remainder is undefined by its divisor alone (zero): the dividend is free. A
    /// signed division overflows at `MIN / -1` too: its dividend is free only with a constant
    /// divisor other than 0 and -1. `None` for anything else (no operand free).
    fn free_operands(&self, kind: Bin, ty: Ty, rhs: V) -> Option<[bool; 2]> {
        self.int_bits(ty)?;
        match kind {
            Bin::Shl | Bin::LShr | Bin::AShr => Some([true, self.below_width(ty, rhs)]),
            Bin::UDiv | Bin::URem => Some([true, false]),
            Bin::SDiv => {
                let (bits, k) = self.int_k(rhs)?;
                (k != 0 && k != mask(bits)).then_some([true, false])
            }
            _ => None,
        }
    }

    /// Whether a call of `f` with `args` reads its operand in the other lanes of its quad
    /// (a derivative, `dx.op.unary.f32` opcodes 83-86), though its function is pure.
    pub(super) fn reads_quad(&self, f: u32, args: &[V]) -> bool {
        self.funcs[f as usize].name.starts_with("dx.op.unary.")
            && args.first().and_then(|&op| self.int_k(op)).is_some_and(|(_, k)| (83..=86).contains(&k))
    }

    /// Every operand, join argument and branch condition `v` read as `resolve(repl, v)`.
    fn replace_everywhere(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// [`CHAINS`]. A boolean made of `and`s (an `and`, a select that gives false on one side,
    /// the complement of a condition) over terms that are not themselves such, is rewritten
    /// as `(((t1 & t2) & t3) & ...)` with the terms in the order their definitions come in
    /// the program (earliest first), the complement of a term standing where its term does.
    /// The conjunctions of lanes' conditions that the lowering makes by the branch around a
    /// piece of code share their first terms, which are then one value in every one of them
    /// (the reuse pass makes it one), and each of them costs an `and` for the term of its own.
    /// A conjunction that is in that form already stays as it is. Returns whether one was
    /// rewritten. From ProjectLeonida/mandy 0ca9a92a5.
    fn chains(&mut self) -> bool {
        #[derive(Clone, Copy)]
        struct Cond {
            base: V,
            neg: bool,
            /// The value that is `base` (or its complement), if there is one.
            existing: Option<V>,
        }
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let i1 = self.int(1);
        let yes = self.bool(true);
        let n = self.insts.len();
        let mut born: Vec<(usize, usize)> = vec![(usize::MAX, 0); n];
        for (rank, &b) in tree.order.iter().enumerate() {
            for &p in &self.blocks[b].phis {
                born[p as usize] = (rank, 0);
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                born[i as usize] = (rank, k + 1);
            }
        }
        // What one root is, as terms in order; None: leave it.
        let terms_of = |m: &Module, root: u32| -> Option<Vec<Cond>> {
            let mut leaves: Vec<Cond> = Vec::new();
            let mut seen = super::FxHashSet::default();
            let mut stack = vec![V::Inst(root)];
            let mut budget = 256u32;
            while let Some(v) = stack.pop() {
                match m.int_k(v) {
                    Some((1, 1)) => continue,
                    Some((1, 0)) => return None,
                    _ => {}
                }
                let V::Inst(i) = v else { return None };
                if !seen.insert(i) {
                    continue;
                }
                budget = budget.checked_sub(1)?;
                let inst = &m.insts[i as usize];
                if inst.ty != i1 {
                    return None;
                }
                match &inst.op {
                    Op::Bin(Bin::And, a, b) => stack.extend([*a, *b]),
                    Op::Select(c, t, f) if m.int_k(*f) == Some((1, 0)) => stack.extend([*c, *t]),
                    Op::Select(c, t, f) if m.int_k(*t) == Some((1, 0)) => {
                        leaves.push(Cond { base: *c, neg: true, existing: None });
                        stack.push(*f);
                    }
                    Op::Bin(Bin::Xor, a, k) if *k == yes => {
                        leaves.push(Cond { base: *a, neg: true, existing: Some(v) })
                    }
                    _ => leaves.push(Cond { base: v, neg: false, existing: Some(v) }),
                }
            }
            let key = |t: &Cond| match t.base {
                V::Inst(i) => (born[i as usize], t.neg),
                _ => ((usize::MAX, 0), t.neg),
            };
            if leaves.iter().any(|t| key(t).0.0 == usize::MAX) {
                return None;
            }
            leaves.sort_by_key(key);
            let mut out: Vec<Cond> = Vec::new();
            for t in leaves {
                match out.last_mut() {
                    Some(last) if last.base == t.base && last.neg == t.neg => {
                        last.existing = last.existing.or(t.existing);
                    }
                    // a term and its complement: false, not ours to fold
                    Some(last) if last.base == t.base => return None,
                    _ => out.push(t),
                }
            }
            (out.len() >= 3).then_some(out)
        };
        // Whether the root is the chain of these terms already.
        let canonical = |m: &Module, root: u32, terms: &[Cond]| -> bool {
            let mut cur = V::Inst(root);
            for t in terms.iter().skip(1).rev() {
                let (V::Inst(i), Some(want)) = (cur, t.existing) else { return false };
                match m.insts[i as usize].op {
                    Op::Bin(Bin::And, x, y) if y == want => cur = x,
                    _ => return false,
                }
            }
            Some(cur) == terms[0].existing
        };
        let mut plans: Vec<(usize, u32, Vec<Cond>)> = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let inst = &self.insts[i as usize];
                let candidate = inst.ty == i1
                    && match &inst.op {
                        Op::Bin(Bin::And, ..) => true,
                        Op::Select(_, t, f) => {
                            self.int_k(*f) == Some((1, 0)) || self.int_k(*t) == Some((1, 0))
                        }
                        _ => false,
                    };
                if !candidate {
                    continue;
                }
                if let Some(terms) = terms_of(self, i)
                    && !canonical(self, i, &terms)
                {
                    plans.push((b, i, terms));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut by_block: FxHashMap<usize, Vec<(u32, Vec<Cond>)>> = FxHashMap::default();
        for (b, i, terms) in plans {
            by_block.entry(b).or_default().push((i, terms));
        }
        // In block order: the new instructions are numbered as they are made, and their
        // numbers must not follow the hash table's order.
        let mut by_block: Vec<_> = by_block.into_iter().collect();
        by_block.sort_unstable_by_key(|&(b, _)| b);
        for (b, plans) in by_block {
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len() + 2 * plans.len());
            let mut plans: FxHashMap<u32, Vec<Cond>> = plans.into_iter().collect();
            for i in old {
                let Some(terms) = plans.remove(&i) else {
                    body.push(i);
                    continue;
                };
                let value = |m: &mut Module, body: &mut Vec<u32>, t: &Cond| -> V {
                    t.existing.unwrap_or_else(|| {
                        let x = m.append_inst(Inst { ty: i1, op: Op::Bin(Bin::Xor, t.base, yes) });
                        body.push(x);
                        V::Inst(x)
                    })
                };
                let mut acc = value(self, &mut body, &terms[0]);
                for t in &terms[1..] {
                    let v = value(self, &mut body, t);
                    let x = self.append_inst(Inst { ty: i1, op: Op::Bin(Bin::And, acc, v) });
                    body.push(x);
                    acc = V::Inst(x);
                }
                // (the old root leaves the block; what it was made of is read by nothing
                // more, which DEAD takes)
                repl[i as usize] = Some(acc);
            }
            self.blocks[b].body = body;
        }
        repl.resize(self.insts.len(), None);
        self.replace_everywhere(&repl);
        true
    }

    /// [`CHAINS_FREQ`]: count terms in the conjunctions that have readers outside their
    /// same-block AND chains, then put frequent terms first. Within a frequency tie, prefer
    /// definitions higher in the dominator tree and earlier in the program.
    ///
    /// Only reassociate i1 ANDs. A select is an opaque leaf: unlike an AND it can mask poison.
    /// A conjunction already computed in another block is also a leaf, so we do not extend the
    /// lifetimes of its individual operands across blocks. Each new prefix is emitted at the
    /// original root, after all its operands, and shared only with dominated readers. Plan the
    /// prefixes before editing, accepting only a strict reduction in live ANDs.
    fn chains_freq(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let i1 = self.int(1);
        let n = self.insts.len();
        let live = self.live_instructions(&[], &self.reached());
        // (block, dominator depth, position). PHIs are available at the entry to their block.
        let mut born = vec![(usize::MAX, usize::MAX, 0); n];
        let mut depth = vec![0; self.blocks.len()];
        let mut and = vec![false; n];
        for &b in &tree.order {
            if b != 0 {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            for &p in &self.blocks[b].phis {
                born[p as usize] = (b, depth[b], 0);
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                born[i as usize] = (b, depth[b], k + 1);
                let inst = &self.insts[i as usize];
                and[i as usize] = inst.ty == i1 && matches!(inst.op, Op::Bin(Bin::And, ..));
            }
        }
        // Count a maximal chain once, even if it has multiple readers. A chain used by a
        // non-AND operation or in another block is itself a root (including PHI edge uses).
        let mut root = vec![false; n];
        for &b in &tree.order {
            let block = &self.blocks[b];
            let mut mark = |v: V, inside_chain: bool| {
                if let V::Inst(i) = v
                    && and[i as usize]
                    && live[i as usize]
                    && (!inside_chain || born[i as usize].0 != b)
                {
                    root[i as usize] = true;
                }
            };
            for &i in block.phis.iter().chain(&block.body) {
                if live[i as usize] {
                    for_each_operand(&self.insts[i as usize].op, |v| mark(v, and[i as usize]));
                }
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                mark(c, false);
            }
        }
        let mut frequency: FxHashMap<V, usize> = FxHashMap::default();
        let mut plans = vec![Vec::<(u32, Vec<V>)>::new(); self.blocks.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if !root[i as usize] {
                    continue;
                }
                crate::budget::tick();
                let mut stack = vec![V::Inst(i)];
                let mut leaves = Vec::new();
                let mut seen = super::FxHashSet::default();
                let mut budget = 256;
                while let Some(v) = stack.pop() {
                    // Bound DAG expansion as in CHAINS. Leave repeated operands and explicit
                    // undef alone, preserving the number of times their values are read.
                    if budget == 0 || !seen.insert(v) {
                        leaves.clear();
                        break;
                    }
                    budget -= 1;
                    match v {
                        V::Inst(j) if and[j as usize] && born[j as usize].0 == b => {
                            let Op::Bin(Bin::And, a, c) = self.insts[j as usize].op else {
                                unreachable!();
                            };
                            stack.extend([c, a]);
                        }
                        V::Inst(j) if born[j as usize].0 != usize::MAX => leaves.push(v),
                        V::Const(_) if self.int_k(v).is_some() => leaves.push(v),
                        _ => {
                            leaves.clear();
                            break;
                        }
                    }
                }
                // Two-term roots contribute frequency, though there is nothing to reassociate.
                for &v in &leaves {
                    *frequency.entry(v).or_default() += 1;
                }
                if leaves.len() >= 3 {
                    plans[b].push((i, leaves));
                }
            }
        }
        let mut rewrite = vec![false; n];
        for plans in &mut plans {
            plans.retain_mut(|(i, terms)| {
                terms.sort_unstable_by_key(|v| {
                    let (depth, pos) = match *v {
                        V::Inst(j) => (born[j as usize].1, born[j as usize].2),
                        _ => (0, 0),
                    };
                    (std::cmp::Reverse(frequency[v]), depth, pos, *v)
                });
                let mut cur = V::Inst(*i);
                for &term in terms[1..].iter().rev() {
                    let V::Inst(j) = cur else { break };
                    match self.insts[j as usize].op {
                        Op::Bin(Bin::And, a, c) if c == term => cur = a,
                        Op::Bin(Bin::And, a, c) if a == term => cur = c,
                        _ => break,
                    }
                }
                if cur == terms[0] {
                    return false;
                }
                rewrite[*i as usize] = true;
                true
            });
        }
        if plans.iter().all(Vec::is_empty) {
            return false;
        }
        // Unchanged roots can still read old prefixes, even inside a chain being rewritten.
        // Walk their dependencies, stopping at roots whose readers will be redirected.
        let mut retained = vec![false; n];
        let mut work: Vec<_> = (0..n).filter(|&i| root[i] && live[i]).collect();
        while let Some(i) = work.pop() {
            if rewrite[i] || retained[i] {
                continue;
            }
            retained[i] = true;
            for_each_operand(&self.insts[i].op, |v| {
                if let V::Inst(j) = v && and[j as usize] {
                    work.push(j as usize);
                }
            });
        }
        let old_live_ands = (0..n).filter(|&i| and[i] && live[i] && !retained[i]).count();
        if old_live_ands == 0 {
            return false;
        }

        // Simulate exact emitted IDs with the same dominator scopes as REUSE. Keep the
        // resulting plan so the committed rewrite cannot exceed the simulated cost.
        let mut repl = vec![None; n];
        let mut prefixes = Vec::new();
        let mut insertions = FxHashMap::default();
        let mut known = FxHashMap::default();
        enum Step {
            Enter(usize),
            Leave(Vec<(V, V)>),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys) => {
                    for key in keys {
                        known.remove(&key);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            for (i, terms) in &plans[b] {
                let start = prefixes.len();
                let mut acc = terms[0];
                for &term in &terms[1..] {
                    let key = (acc.min(term), acc.max(term));
                    if let Some(&v) = known.get(&key) {
                        acc = v;
                        continue;
                    }
                    if prefixes.len() + 1 >= old_live_ands {
                        return false;
                    }
                    let v = V::Inst((n + prefixes.len()) as u32);
                    prefixes.push(Inst { ty: i1, op: Op::Bin(Bin::And, acc, term) });
                    known.insert(key, v);
                    added.push(key);
                    acc = v;
                }
                insertions.insert(*i, start..prefixes.len());
                repl[*i as usize] = Some(acc);
            }
            steps.push(Step::Leave(added));
            steps.extend(tree.children[b].iter().rev().map(|&child| Step::Enter(child)));
        }
        for inst in prefixes {
            self.append_inst(inst);
        }
        for &b in &tree.order {
            if plans[b].is_empty() {
                continue;
            }
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len());
            for i in old {
                if let Some(range) = insertions.remove(&i) {
                    body.extend(range.map(|k| (n + k) as u32));
                } else {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        repl.resize(self.insts.len(), None);
        self.replace_everywhere(&repl);
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(super) fn drop_dead(&mut self, keep: &[V]) {
        let reached = self.reached();
        let live = self.live_instructions(keep, &reached);
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    pub(super) fn live_instructions(&self, keep: &[V], reached: &[bool]) -> Vec<bool> {
        let effects = self.effects();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for &v in keep {
            mark(&mut live, &mut work, v);
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    pub(super) fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    pub(super) fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    /// `BAREMETAL_AGX_FP16_SAT=sat|all`: FOLD elides `(x & 0xFFFFFF) << 8 >> 8` via known-u24.
    #[test]
    fn agx_fp16_sat_elides_known_u24_shift_mask() {
        let build = || {
            let Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            } = kit();
            let (one, two, k8, mask) = (m.i32(1), m.i32(2), m.i32(8), m.i32(0xFF_FFFF));
            let x = m.call(b, reads, vec![one, two]);
            let u24 = m.bin(b, Bin::And, x, mask);
            let sh = m.bin(b, Bin::Shl, u24, k8);
            let back = m.bin(b, Bin::LShr, sh, k8);
            m.call(b, writes, vec![back, one]);
            m.terminate(b, Term::Ret);
            m
        };
        let shifts = |m: &Module| {
            m.blocks[0]
                .body
                .iter()
                .filter(|&&i| {
                    matches!(
                        m.insts[i as usize].op,
                        Op::Bin(Bin::Shl | Bin::LShr, ..)
                    )
                })
                .count()
        };
        let mut off = build();
        crate::emit::with_agx_fp16_sat_opt(crate::emit::AgxFp16SatOpt::Off, || {
            off.optimise(FOLD | DEAD);
        });
        assert_eq!(shifts(&off), 2, "off keeps the shift pair");

        let mut sat = build();
        crate::emit::with_agx_fp16_sat_opt(crate::emit::AgxFp16SatOpt::Sat, || {
            sat.optimise(FOLD | DEAD);
        });
        assert_eq!(shifts(&sat), 0, "sat elides the known-u24 shift pair");
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_size_query_is_not_reused() {
        let Diamond {
            k: Kit { mut m, b, writes, .. },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
        let top = m.call(b, dims, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, dims, vec![x, y]);
        m.call(then, writes, vec![again, again]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[again, again]]);
        assert_eq!(body(&m, then), 2);
        m.write();
    }

    /// With [`SPILL_DIET_V2`], a size query of the same handle and level below another serves
    /// from it, in its block and below it; one of another level or of a sibling block does not.
    #[test]
    fn spill_diet_v2_a_size_query_serves_those_it_dominates() {
        for passes in [REUSE, REUSE | SPILL_DIET_V2] {
            let Diamond {
                k: Kit { mut m, b, writes, .. },
                x,
                y,
                then,
                other,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
            let top = m.call(b, dims, vec![x, y]);
            let same = m.call(b, dims, vec![x, y]);
            m.call(b, writes, vec![top, same]);
            let again = m.call(then, dims, vec![x, y]);
            let level = m.call(then, dims, vec![x, x]);
            m.call(then, writes, vec![again, level]);
            let side = m.call(other, dims, vec![x, x]);
            m.call(other, writes, vec![side, side]);
            m.optimise(passes);
            if passes & SPILL_DIET_V2 == 0 {
                // as before: every query stays
                assert_eq!(stores(&m, b), [[top, same]]);
                assert_eq!(stores(&m, then), [[again, level]]);
            } else {
                assert_eq!(stores(&m, b), [[top, top]], "one query in a block");
                assert_eq!(stores(&m, then), [[top, level]], "the dominating query serves; another level stays");
                assert_eq!(body(&m, then), 2);
            }
            assert_eq!(stores(&m, other), [[side, side]], "a sibling's query is not the other's");
            m.write();
        }
    }

    /// A D3D12 host (no shared size queries) keeps every `getDimensions` even with
    /// [`SPILL_DIET_V2`]; the Metal host merges them.
    #[test]
    fn spill_diet_v2_reuses_size_queries_on_the_metal_host_only() {
        assert_eq!(host_passes(REUSE | SPILL_DIET_V2, false), REUSE);
        assert_eq!(host_passes(REUSE | SPILL_DIET_V2, true), REUSE | SPILL_DIET_V2);
        assert_eq!(host_passes(REUSE, true), REUSE);
        for metal in [false, true] {
            let Diamond {
                k: Kit { mut m, b, writes, .. },
                x,
                y,
                then,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
            let top = m.call(b, dims, vec![x, y]);
            let same = m.call(b, dims, vec![x, y]);
            m.call(b, writes, vec![top, same]);
            let again = m.call(then, dims, vec![x, y]);
            m.call(then, writes, vec![again, again]);
            m.optimise(host_passes(REUSE | SPILL_DIET_V2, metal));
            if metal {
                assert_eq!(stores(&m, b), [[top, top]], "merged in its block");
                assert_eq!(stores(&m, then), [[top, top]], "and below it");
            } else {
                assert_eq!(stores(&m, b), [[top, same]], "D3D12: every query stays");
                assert_eq!(stores(&m, then), [[again, again]], "D3D12: not across blocks either");
            }
            m.write();
        }
    }

    /// Above [`remat::GATE`] estimated registers, a size query serves only those in its own
    /// block: the value would otherwise stay live across the busy blocks between.
    #[test]
    fn spill_diet_v2_a_size_query_stays_in_its_block_under_pressure() {
        let Diamond {
            k: Kit { mut m, b, reads, writes, .. },
            x,
            y,
            then,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
        // (values made at the top and read at the bottom: the pressure through `then`)
        let held: Vec<V> = (0..remat::GATE + 8)
            .map(|n| {
                let k = m.i32(n + 10);
                m.call(b, reads, vec![k, k])
            })
            .collect();
        let top = m.call(b, dims, vec![x, y]);
        let same = m.call(b, dims, vec![x, y]);
        m.call(b, writes, vec![top, same]);
        let again = m.call(then, dims, vec![x, y]);
        m.call(then, writes, vec![again, again]);
        for pair in held.chunks(2) {
            m.call(join, writes, vec![pair[0], pair[pair.len() - 1]]);
        }
        assert!(m.max_live() > remat::GATE);
        m.optimise(REUSE | SPILL_DIET_V2);
        assert_eq!(stores(&m, b), [[top, top]], "within its block");
        assert_eq!(stores(&m, then), [[again, again]], "not across blocks");
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            // (only in range here: POISON_EXACT's bounded conversions)
                            (Cast::FpToSi, _, Some(t)) => (float(x).trunc() as i64 as u64) & mask(t),
                            (Cast::FpToUi, _, Some(t)) => (float(x).trunc() as u64) & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            // (one lane: every index reads it)
                            "dx.op.waveReadLaneAt.i32" => a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    #[test]
    fn float_output_scrubbing_keeps_finite_bits_and_clears_nan_and_infinity() {
        let Kit { mut m, b, writes, .. } = kit();
        let zero = m.i32(0);
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t, i32t]);
        let reads = m.function("dx.op.loadInput.i32", ty, Some(Attr::ReadNone), false);
        let input = m.call(b, reads, vec![zero, zero]);
        let f32t = m.float();
        let input = m.cast(b, Cast::Bitcast, input, f32t);
        let output = m.finite_or_zero_f32(b, input, false);
        let bits = m.cast(b, Cast::Bitcast, output, i32t);
        m.call(b, writes, vec![zero, bits]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);

        for input in [0, 0x8000_0000, 1, 0x7f7f_ffff, 0xbf80_0000] {
            assert_eq!(run(&m, &[input])[0].1[1], u64::from(input));
        }
        for input in [0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffc0_0123] {
            assert_eq!(run(&m, &[input])[0].1[1], 0);
        }
    }

    #[test]
    fn float_output_scrubbing_can_hold_infinities_at_the_half_maximum() {
        let Kit { mut m, b, writes, .. } = kit();
        let zero = m.i32(0);
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t, i32t]);
        let reads = m.function("dx.op.loadInput.i32", ty, Some(Attr::ReadNone), false);
        let input = m.call(b, reads, vec![zero, zero]);
        let f32t = m.float();
        let input = m.cast(b, Cast::Bitcast, input, f32t);
        let output = m.finite_or_zero_f32(b, input, true);
        let bits = m.cast(b, Cast::Bitcast, output, i32t);
        m.call(b, writes, vec![zero, bits]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);

        for input in [0, 0x8000_0000, 1, 0x7f7f_ffff, 0xbf80_0000] {
            assert_eq!(run(&m, &[input])[0].1[1], u64::from(input));
        }
        for (input, want) in [(0x7f80_0000, 0x477f_e000), (0xff80_0000, 0xc77f_e000), (0x7f80_0001, 0), (0xffc0_0123, 0)] {
            assert_eq!(run(&m, &[input])[0].1[1], want, "{input:#x}");
        }
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    /// What `select(g, new, old)` leaves for the lanes outside `g` is not seen by code that
    /// only runs for the lanes in `g`: a chain of guarded writes needs no select but the last
    /// (ProjectLeonida/mandy 6fe0a340d).
    #[test]
    fn a_guarded_value_read_only_where_the_guard_holds_is_its_new_value() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, two]);
        let old = m.call(b, reads, vec![two, one]);
        let probe = m.call(b, reads, vec![zero, zero]);
        let g = m.cmp(b, pred::NE, probe, zero);
        // r1 = g ? x + 1 : old; r2 = g ? r1 * 2 : old; the store takes r2 as it is
        let new1 = m.bin(b, Bin::Add, x, one);
        let r1 = m.select(b, g, new1, old);
        let new2 = m.bin(b, Bin::Mul, r1, two);
        let r2 = m.select(b, g, new2, old);
        m.call(b, writes, vec![r2, one]);
        m.terminate(b, Term::Ret);
        let selects = |m: &Module| {
            m.blocks[b].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count()
        };
        assert_eq!(selects(&m), 2);
        m.optimise(GUARDS | DEAD);
        assert_eq!(selects(&m), 1, "the one the store reads");
        // the product reads the sum itself
        let mul = m.blocks[b]
            .body
            .iter()
            .find_map(|&i| match m.insts[i as usize].op {
                Op::Bin(Bin::Mul, a, _) => Some(a),
                _ => None,
            })
            .expect("the product");
        assert!(matches!(mul, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..))));
        m.write();
    }

    /// A reader that sees the lanes outside the guard keeps the select: a store, a select on
    /// another condition, a call that reads other lanes' values, a derivative (a pure function
    /// that reads the quad), an integer division.
    #[test]
    fn a_guarded_value_that_every_lane_reads_keeps_its_select() {
        for passes in [GUARDS, EXEC_SSA, EXEC_SSA | EXEC_SSA_V2] {
            every_lane_reads_keeps_its_select(passes);
        }
    }

    fn every_lane_reads_keeps_its_select(passes: u32) {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let lane = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let uty = m.func_ty(f32t, vec![i32t, f32t]);
        let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, two]);
        let old = m.call(b, reads, vec![two, one]);
        let p1 = m.call(b, reads, vec![zero, zero]);
        let p2 = m.call(b, reads, vec![zero, one]);
        let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
        // read by a store
        let a = m.bin(b, Bin::Add, x, one);
        let s1 = m.select(b, g, a, old);
        m.call(b, writes, vec![s1, one]);
        // read by a select on another condition
        let s2 = m.select(b, g, x, old);
        let t2 = m.select(b, h, s2, zero);
        m.call(b, writes, vec![t2, two]);
        // read by a wave operation
        let s3 = m.select(b, g, a, old);
        let w = m.call(b, lane, vec![s3, zero]);
        m.call(b, writes, vec![w, zero]);
        // read by a derivative (DerivCoarseX), whose result only guarded code reads
        let s4 = m.select(b, g, a, old);
        let f4 = m.cast(b, Cast::Bitcast, s4, f32t);
        let ddx = m.i32(83);
        let d = m.call(b, unary, vec![ddx, f4]);
        let d = m.cast(b, Cast::Bitcast, d, i32t);
        let d = m.select(b, g, d, zero);
        m.call(b, writes, vec![d, two]);
        // read by an integer division, whose result only guarded code reads
        let s5 = m.select(b, g, x, one);
        let q = m.bin(b, Bin::UDiv, old, s5);
        let q = m.select(b, g, q, zero);
        m.call(b, writes, vec![q, two]);
        m.terminate(b, Term::Ret);
        let ops = |m: &Module| -> Vec<String> {
            m.blocks[b].body.iter().map(|&i| format!("{:?}", m.insts[i as usize].op)).collect()
        };
        let before = ops(&m);
        m.optimise(passes);
        assert_eq!(before, ops(&m), "passes {passes}");
        m.write();
    }

    /// The selects of block `b`.
    fn selects(m: &Module, b: usize) -> usize {
        m.blocks[b].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count()
    }

    /// What `pick` gives of the first instruction of block `b` it gives something of.
    fn first_operand(m: &Module, b: usize, pick: impl Fn(&Op) -> Option<V>) -> V {
        m.blocks[b].body.iter().find_map(|&i| pick(&m.insts[i as usize].op)).expect("the instruction")
    }

    /// The program [`POISON_EXACT`]'s tests share: `x` a value made by `make`, then
    /// `r1 = g ? x + 1 : old; r2 = g ? r1 * 2 : old`, and a store of `r2`.
    fn poison_exact_case(make: impl FnOnce(&mut Module, usize, V) -> V) -> (Module, usize) {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = make(&mut m, b, reads);
        let old = m.call(b, reads, vec![two, one]);
        let p = m.call(b, reads, vec![zero, zero]);
        let g = m.cmp(b, pred::NE, p, zero);
        let new1 = m.bin(b, Bin::Add, x, one);
        let r1 = m.select(b, g, new1, old);
        let new2 = m.bin(b, Bin::Mul, r1, two);
        let r2 = m.select(b, g, new2, old);
        m.call(b, writes, vec![r2, one]);
        m.terminate(b, Term::Ret);
        (m, b)
    }

    /// Whether the product of [`poison_exact_case`] reads the sum itself (EXEC-SSA read `r1`
    /// through), after the passes `extra` with EXEC-SSA; and that the stores stay the same.
    fn poison_exact_reads_through(make: impl Fn(&mut Module, usize, V) -> V, extra: u32) -> bool {
        let (mut m, b) = poison_exact_case(&make);
        let inputs: Vec<u32> = vec![0, 1, 0x4f00_0000, 0xcf00_0001, 0x7fc0_0000, 0x3f80_0000, 0xbf00_0000];
        let before: Vec<_> = (0..inputs.len()).map(|k| run(&m, &inputs[k..])).collect();
        m.optimise(EXEC_SSA | DEAD | extra);
        for k in 0..inputs.len() {
            assert_eq!(run(&m, &inputs[k..]), before[k], "inputs from {k}");
        }
        m.write();
        let mul = |op: &Op| match *op {
            Op::Bin(Bin::Mul, a, _) => Some(a),
            _ => None,
        };
        matches!(first_operand(&m, b, mul), V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..)))
    }

    /// POISON_EXACT: a resource read with an `undef` placeholder, a lane read by an index below
    /// 32 and a conversion the lowering bounds by its bits are not poison, so EXEC-SSA reads
    /// `r1` through; without the pass, or one precondition off, it keeps the select.
    #[test]
    fn poison_exact_reads_through_what_is_not_poison() {
        let placeholder = |m: &mut Module, b: usize, reads: V| {
            let (one, i32t) = (m.i32(1), m.int(32));
            let undef = m.undef(i32t);
            m.call(b, reads, vec![one, undef])
        };
        assert!(!poison_exact_reads_through(placeholder, 0));
        assert!(poison_exact_reads_through(placeholder, POISON_EXACT));
        // (an `undef` of a call that is not a resource read still taints)
        let math = |m: &mut Module, b: usize, _: V| {
            let (one, i32t) = (m.i32(1), m.int(32));
            let undef = m.undef(i32t);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let f = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
            m.call(b, f, vec![one, undef])
        };
        assert!(!poison_exact_reads_through(math, POISON_EXACT));

        let lane = |by: u32| {
            move |m: &mut Module, b: usize, reads: V| {
                let i32t = m.int(32);
                let (one, two, k) = (m.i32(1), m.i32(2), m.i32(by));
                let x = m.call(b, reads, vec![one, one]);
                let n = m.call(b, reads, vec![two, two]);
                let index = m.bin(b, Bin::And, n, k);
                let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
                let f = m.function("dx.op.waveReadLaneAt.i32", fty, Some(Attr::NoUnwind), false);
                let op = m.i32(117);
                m.call(b, f, vec![op, x, index])
            }
        };
        assert!(!poison_exact_reads_through(lane(31), 0));
        assert!(poison_exact_reads_through(lane(31), POISON_EXACT));
        assert!(!poison_exact_reads_through(lane(32), POISON_EXACT), "index up to 32");
        assert!(!poison_exact_reads_through(lane(63), POISON_EXACT));

        // `fptosi(select(sge(bits, over) | uge(bits, under), 0.0, bitcast(bits)))`
        let cast = |op: Cast, over: u32, under: u32| {
            move |m: &mut Module, b: usize, reads: V| {
                let (i32t, f32t) = (m.int(32), m.float());
                let (zero, three) = (m.i32(0), m.i32(3));
                let bits = m.call(b, reads, vec![three, zero]);
                let a = m.cast(b, Cast::Bitcast, bits, f32t);
                let (over, under) = (m.i32(over), m.i32(under));
                let high = m.cmp(b, pred::SGE, bits, over);
                let low = m.cmp(b, pred::IUGE, bits, under);
                let out = m.bin(b, Bin::Or, high, low);
                let z = m.f32(0);
                let safe = m.select(b, out, z, a);
                m.cast(b, op, safe, i32t)
            }
        };
        assert!(!poison_exact_reads_through(cast(Cast::FpToSi, 0x4f00_0000, 0xcf00_0001), 0));
        assert!(poison_exact_reads_through(cast(Cast::FpToSi, 0x4f00_0000, 0xcf00_0001), POISON_EXACT));
        assert!(poison_exact_reads_through(cast(Cast::FpToUi, 0x4f80_0000, 0xbf80_0000), POISON_EXACT));
        for (op, over, under) in [
            (Cast::FpToSi, 0x4f00_0001, 0xcf00_0001),
            (Cast::FpToSi, 0x4f00_0000, 0xcf00_0002),
            (Cast::FpToUi, 0x4f00_0000, 0xcf00_0001),
            (Cast::FpToSi, 0x4f80_0000, 0xbf80_0000),
        ] {
            assert!(!poison_exact_reads_through(cast(op, over, under), POISON_EXACT), "{op:?} {over:#x} {under:#x}");
        }
    }

    /// POISON_EXACT proves in range the conversion of `BAREMETAL_SHADER_CVT_LEAN`'s
    /// `v_cvt_u32_f32` (`lower/cvt_lean.rs`): `fptoui(select(uge(bits, 0x4f800000), 0.0, x))`,
    /// one leaf; one pattern lower, and 2^32 itself would reach it.
    #[test]
    fn poison_exact_takes_the_lean_unsigned_conversion() {
        let lean = |from: u32| {
            move |m: &mut Module, b: usize, reads: V| {
                let (i32t, f32t) = (m.int(32), m.float());
                let (zero, three) = (m.i32(0), m.i32(3));
                let bits = m.call(b, reads, vec![three, zero]);
                let a = m.cast(b, Cast::Bitcast, bits, f32t);
                let from = m.i32(from);
                let out = m.cmp(b, pred::IUGE, bits, from);
                let z = m.f32(0);
                let safe = m.select(b, out, z, a);
                m.cast(b, Cast::FpToUi, safe, i32t)
            }
        };
        assert!(!poison_exact_reads_through(lean(0x4f80_0000), 0));
        assert!(poison_exact_reads_through(lean(0x4f80_0000), POISON_EXACT));
        assert!(!poison_exact_reads_through(lean(0x4f80_0001), POISON_EXACT));
    }

    /// POISON_EXACT: the instructions a bounded conversion rests on keep their operands, so
    /// the bound still holds of the converted value after EXEC-SSA (the bits it tests are a
    /// guarded write read only under its guard).
    #[test]
    fn poison_exact_keeps_what_a_bounded_conversion_rests_on() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let p = m.call(b, reads, vec![zero, zero]);
        let g = m.cmp(b, pred::NE, p, zero);
        let new = m.call(b, reads, vec![one, two]);
        let old = m.call(b, reads, vec![two, one]);
        let bits = m.select(b, g, new, old);
        let a = m.cast(b, Cast::Bitcast, bits, f32t);
        let (over, under) = (m.i32(0x4f00_0000), m.i32(0xcf00_0001));
        let high = m.cmp(b, pred::SGE, bits, over);
        let low = m.cmp(b, pred::IUGE, bits, under);
        let out = m.bin(b, Bin::Or, high, low);
        let z = m.f32(0);
        let safe = m.select(b, out, z, a);
        let r = m.cast(b, Cast::FpToSi, safe, i32t);
        let kept = m.select(b, g, r, old);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        let V::Inst(ri) = r else { unreachable!() };
        let rests_on = m.bounded_conversion(ri, Cast::FpToSi, safe).expect("bounded");
        m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | FOLD | REUSE | DEAD | POISON_EXACT);
        let Op::Cast(_, src) = m.insts[ri as usize].op else { panic!("the cast") };
        assert_eq!(m.bounded_conversion(ri, Cast::FpToSi, src), Some(rests_on));
        m.write();
    }

    /// EXEC-SSA: a value written under `g` and read under `g & h` (a nested `if`: the lowering
    /// ANDs the inner condition onto the outer) needs no select between them; [`GUARDS`] wants
    /// the same condition and keeps it.
    #[test]
    fn exec_ssa_a_guard_implied_by_the_readers_is_seen_through() {
        let build = || {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let x = m.call(b, reads, vec![one, two]);
            let old = m.call(b, reads, vec![two, one]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
            let gh = m.bin(b, Bin::And, g, h);
            // r1 = g ? x + 1 : old; r2 = (g & h) ? r1 * 2 : old; the store reads r2
            let new1 = m.bin(b, Bin::Add, x, one);
            let r1 = m.select(b, g, new1, old);
            let new2 = m.bin(b, Bin::Mul, r1, two);
            let r2 = m.select(b, gh, new2, old);
            m.call(b, writes, vec![r2, one]);
            m.terminate(b, Term::Ret);
            (m, b)
        };
        let mul = |op: &Op| match *op {
            Op::Bin(Bin::Mul, a, _) => Some(a),
            _ => None,
        };
        let is_add = |m: &Module, v: V| matches!(v, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..)));

        let (mut m, b) = build();
        m.optimise(GUARDS | DEAD);
        assert_eq!(selects(&m, b), 2, "GUARDS: g is not g & h");
        assert!(!is_add(&m, first_operand(&m, b, mul)));

        let (mut m, b) = build();
        m.optimise(EXEC_SSA | DEAD);
        assert_eq!(selects(&m, b), 1, "the one the store reads");
        assert!(is_add(&m, first_operand(&m, b, mul)), "the product reads the sum itself");
        m.write();

        // Nested the other way (`g & h` written, `g` read) implies nothing.
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, two]);
        let old = m.call(b, reads, vec![two, one]);
        let p1 = m.call(b, reads, vec![zero, zero]);
        let p2 = m.call(b, reads, vec![zero, one]);
        let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
        let gh = m.bin(b, Bin::And, g, h);
        let new1 = m.bin(b, Bin::Add, x, one);
        let r1 = m.select(b, gh, new1, old);
        let new2 = m.bin(b, Bin::Mul, r1, two);
        let r2 = m.select(b, g, new2, old);
        m.call(b, writes, vec![r2, one]);
        m.terminate(b, Term::Ret);
        m.optimise(EXEC_SSA | DEAD);
        assert_eq!(selects(&m, b), 2);
        assert!(!is_add(&m, first_operand(&m, b, mul)));
        m.write();
    }

    /// EXEC-SSA: a guarded select that a store also reads stays for the store, and a reader
    /// under the guard takes the new value all the same; a load's address keeps the select
    /// (loads run in every lane).
    #[test]
    fn exec_ssa_rewrites_each_reader_on_its_own() {
        let build = || {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let x = m.call(b, reads, vec![one, two]);
            let old = m.call(b, reads, vec![two, one]);
            let probe = m.call(b, reads, vec![zero, zero]);
            let g = m.cmp(b, pred::NE, probe, zero);
            let new1 = m.bin(b, Bin::Add, x, one);
            let r1 = m.select(b, g, new1, old);
            // every lane: the store, and a load at r1 whose result only guarded code reads
            m.call(b, writes, vec![r1, zero]);
            let three = m.i32(3);
            let loaded = m.call(b, reads, vec![r1, three]);
            let kept = m.select(b, g, loaded, zero);
            m.call(b, writes, vec![kept, two]);
            // under g: r2 = g ? r1 * 2 : old
            let new2 = m.bin(b, Bin::Mul, r1, two);
            let r2 = m.select(b, g, new2, old);
            m.call(b, writes, vec![r2, one]);
            m.terminate(b, Term::Ret);
            (m, b, three)
        };
        let mul = |op: &Op| match *op {
            Op::Bin(Bin::Mul, a, _) => Some(a),
            _ => None,
        };
        let kind = |m: &Module, v: V| match v {
            V::Inst(i) => match m.insts[i as usize].op {
                Op::Bin(Bin::Add, ..) => "add",
                Op::Select(..) => "select",
                _ => "other",
            },
            _ => "other",
        };

        let (mut m, b, ..) = build();
        m.optimise(GUARDS | DEAD);
        assert_eq!(kind(&m, first_operand(&m, b, mul)), "select", "GUARDS: r1 has readers in every lane");

        let (mut m, b, three) = build();
        m.optimise(EXEC_SSA | DEAD);
        assert_eq!(kind(&m, first_operand(&m, b, mul)), "add", "the product reads the sum itself");
        assert_eq!(selects(&m, b), 3, "r1 for the store and the load, the load's guard, r2");
        let load_address = |op: &Op| match op {
            Op::Call(f, args)
                if m.funcs[*f as usize].name == "dx.op.bufferLoad.i32" && args.get(1) == Some(&three) =>
            {
                Some(args[0])
            }
            _ => None,
        };
        assert_eq!(kind(&m, first_operand(&m, b, load_address)), "select", "the load's address stays selected");
        m.write();
    }

    /// EXEC-SSA: a constant buffer row (as any call but `dx.op` math) keeps its guarded select
    /// though only guarded code reads the load: the row is read in every lane, and the new value
    /// is out of range where the guard fails. Math under the same guard reads the new value.
    #[test]
    fn exec_ssa_a_constant_buffer_row_keeps_its_guarded_select() {
        for extra in [0, EXEC_SSA_V2] {
            let Kit {
                mut m,
                b,
                pure,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let cbuffer = m.function(
                "dx.op.cbufferLoadLegacy.i32",
                fty,
                Some(Attr::ReadOnly),
                false,
            );
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let incoming = m.call(b, reads, vec![one, two]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
            let gh = m.bin(b, Bin::And, g, h);
            // row = g ? incoming : 0, loaded, and the load read under g & h
            let row = m.select(b, g, incoming, zero);
            let loaded = m.call(b, cbuffer, vec![zero, row]);
            let out = m.select(b, gh, loaded, zero);
            m.call(b, writes, vec![out, one]);
            // the same row in math read under g & h
            let math = m.call(b, pure, vec![row, two]);
            let out = m.select(b, gh, math, zero);
            m.call(b, writes, vec![out, two]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | DEAD | extra);
            let arg = |name: &str, k: usize| {
                first_operand(&m, b, |op| match op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == name => Some(args[k]),
                    _ => None,
                })
            };
            let row_now = arg("dx.op.cbufferLoadLegacy.i32", 1);
            assert!(
                matches!(row_now, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..))),
                "the row stays selected"
            );
            assert_eq!(
                arg("dx.op.binary.i32", 0),
                incoming,
                "math reads the new value"
            );
            m.write();
        }
    }

    /// EXEC-SSA then CHAINS must not branch on poison (LLVM `instsimplify` counterexample):
    /// `g = n < 32`, `t = (x << select(g, n, 0)) != 7`, branch on `select(g & h, t, false)`.
    /// Reading `n` in the shift makes `t` poison where `n >= 32`, and CHAINS turns the branch
    /// condition into `g & h & t`, poison too. The shift keeps its select, and a guarded value
    /// that is the program's own shift by `n` is not read in place of its select either.
    #[test]
    fn exec_ssa_with_chains_never_branches_on_poison() {
        // `x << amount(n)` where `amount` makes the shift's amount from `n`
        let build = |own: bool, masked: bool, extra: u32| {
            let Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            } = kit();
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let (seven, width, low) = (m.i32(7), m.i32(32), m.i32(31));
            let n = m.call(b, reads, vec![one, two]);
            let x = m.call(b, reads, vec![two, one]);
            let p = m.call(b, reads, vec![zero, zero]);
            let g = m.cmp(b, pred::IULT, n, width);
            let h = m.cmp(b, pred::NE, p, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let t = if own {
                // the program shifts by n itself, under g
                let by = if masked {
                    m.bin(b, Bin::And, n, low)
                } else {
                    n
                };
                let shifted = m.bin(b, Bin::Shl, x, by);
                let guarded = m.select(b, g, shifted, zero);
                let sum = m.bin(b, Bin::Add, guarded, one);
                m.cmp(b, pred::NE, sum, seven)
            } else {
                let safe = m.select(b, g, n, zero);
                let shifted = m.bin(b, Bin::Shl, x, safe);
                m.cmp(b, pred::NE, shifted, seven)
            };
            let no = m.bool(false);
            let c = m.select(b, gh, t, no);
            let (yes, other) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, yes, other));
            m.call(yes, writes, vec![one, one]);
            m.terminate(yes, Term::Ret);
            m.terminate(other, Term::Ret);
            m.optimise(EXEC_SSA | CHAINS | DEAD | extra);
            (m, b)
        };
        let is_select = |m: &Module, v: V| matches!(v, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..)));

        // (the same under EXEC_SSA_V2: a shift's amount that may reach the width is needed
        // always, and a shift by it may be poison, so neither is read through)
        for extra in [0, EXEC_SSA_V2] {
            let (m, b) = build(false, false, extra);
            let amount = first_operand(&m, b, |op| match *op {
                Op::Bin(Bin::Shl, _, by) => Some(by),
                _ => None,
            });
            assert!(
                is_select(&m, amount),
                "the shift amount stays select(g, n, 0) (extra {extra})"
            );
            m.write();

            let sum = |op: &Op| match *op {
                Op::Bin(Bin::Add, a, _) => Some(a),
                _ => None,
            };
            let (m, b) = build(true, false, extra);
            assert!(
                is_select(&m, first_operand(&m, b, sum)),
                "x << n may be poison: the sum keeps the select (extra {extra})"
            );
            m.write();
            let (m, b) = build(true, true, extra);
            assert!(
                !is_select(&m, first_operand(&m, b, sum)),
                "x << (n & 31) is defined: the sum reads it (extra {extra})"
            );
            m.write();
        }
    }

    /// EXEC-SSA keeps the condition of a select whose arm may be poison (review counterexample):
    /// `g = n < 32`, `c = select(g, p, false)`, `r = select(c, x << n, 0)`, branch on
    /// `select(g & h, r != 7, false)`. Read as `p`, `c` picks `x << n` where `n = 32` and `p`
    /// holds, and CHAINS carries that poison into the branch.
    #[test]
    fn exec_ssa_keeps_the_condition_of_a_select_with_a_poison_arm() {
        let build = |passes: u32| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let (seven, width) = (m.i32(7), m.i32(32));
            let n = m.call(b, reads, vec![one, two]);
            let x = m.call(b, reads, vec![two, one]);
            let q = m.call(b, reads, vec![zero, zero]);
            let s = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::IULT, n, width);
            let p = m.cmp(b, pred::NE, q, zero);
            let h = m.cmp(b, pred::NE, s, zero);
            let no = m.bool(false);
            let c = m.select(b, g, p, no);
            let shifted = m.bin(b, Bin::Shl, x, n);
            let r = m.select(b, c, shifted, zero);
            let t = m.cmp(b, pred::NE, r, seven);
            let gh = m.bin(b, Bin::And, g, h);
            let cond = m.select(b, gh, t, no);
            let (yes, other) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, yes, other));
            m.call(yes, writes, vec![one, one]);
            m.terminate(yes, Term::Ret);
            m.terminate(other, Term::Ret);
            m.optimise(passes);
            (m, b, g, p)
        };
        // The condition of the select that picks the shift.
        let picks = |m: &Module, b: usize| {
            first_operand(m, b, |op| match *op {
                Op::Select(c, V::Inst(t), _) if matches!(m.insts[t as usize].op, Op::Bin(Bin::Shl, ..)) => {
                    Some(c)
                }
                _ => None,
            })
        };

        let (m, b, g, p) = build(EXEC_SSA | DEAD);
        let c = picks(&m, b);
        assert!(
            matches!(c, V::Inst(i) if matches!(m.insts[i as usize].op,
                Op::Select(cg, cp, cf) if cg == g && cp == p && m.int_k(cf) == Some((1, 0)))),
            "c stays select(g, p, false)"
        );
        m.write();

        let (m, b, g, p) = build(EXEC_SSA | CHAINS | DEAD);
        let c = picks(&m, b);
        assert_ne!(c, p, "c is not read as p");
        assert_eq!(m.conjuncts(c), {
            let mut both = vec![g, p];
            both.sort_unstable();
            both
        }, "c is still g & p");
        m.write();
    }

    /// EXEC-SSA: a wave read of a value that may be poison may be poison too (another lane's
    /// `x << n`), and `WaveReadLaneAt` itself is undefined for a lane out of range: a guarded
    /// select of either keeps its select. A wave read of a defined value is read through.
    #[test]
    fn exec_ssa_a_wave_read_of_poison_keeps_its_guarded_select() {
        let build = |name: &str, poisoned: bool, extra: u32| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let by_lane = name.starts_with("dx.op.waveReadLaneAt.");
            let params = if by_lane { vec![i32t, i32t, i32t] } else { vec![i32t, i32t] };
            let wty = m.func_ty(i32t, params);
            let wave = m.function(name, wty, Some(Attr::NoUnwind), false);
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let opcode = m.i32(if by_lane { 117 } else { 118 });
            let n = m.call(b, reads, vec![one, two]);
            let x = m.call(b, reads, vec![two, one]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::NE, p1, zero);
            let h = m.cmp(b, pred::NE, p2, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let value = if poisoned { m.bin(b, Bin::Shl, x, n) } else { m.bin(b, Bin::Add, x, n) };
            let args = if by_lane {
                let lane = m.call(b, reads, vec![two, two]);
                vec![opcode, value, lane]
            } else {
                vec![opcode, value]
            };
            let w = m.call(b, wave, args);
            let guarded = m.select(b, g, w, zero);
            let sum = m.bin(b, Bin::Add, guarded, one);
            let out = m.select(b, gh, sum, zero);
            m.call(b, writes, vec![out, one]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | DEAD | extra);
            let read = first_operand(&m, b, |op| match *op {
                Op::Bin(Bin::Add, a, k) if k == one => Some(a),
                _ => None,
            });
            m.write();
            matches!(read, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..)))
        };
        for extra in [0, EXEC_SSA_V2] {
            assert!(build("dx.op.waveReadLaneAt.i32", true, extra), "WaveReadLaneAt(x << n, lane) stays selected");
            assert!(build("dx.op.waveReadLaneAt.i32", false, extra), "WaveReadLaneAt may read an absent lane");
            assert!(build("dx.op.waveReadLaneFirst.i32", true, extra), "another lane's x << n stays selected");
            assert!(!build("dx.op.waveReadLaneFirst.i32", false, extra), "a defined wave read is read through");
        }
    }

    /// EXEC-SSA never reads an infinite or NaN literal into a `dx.op` call (the validator
    /// refuses `Log(+Inf)`): `Log(select(g, +Inf, 1.0))` read under `g & h` keeps its select,
    /// a finite literal is read through.
    #[test]
    fn exec_ssa_reads_no_non_finite_literal_into_dx_op() {
        let build = |bits: u32| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let f32t = m.float();
            let uty = m.func_ty(f32t, vec![i32t, f32t]);
            let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (zero, one) = (m.i32(0), m.i32(1));
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::NE, p1, zero);
            let h = m.cmp(b, pred::NE, p2, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let (lit, unit) = (m.f32(bits), m.f32(1.0f32.to_bits()));
            let sel = m.select(b, g, lit, unit);
            let log = m.i32(23);
            let l = m.call(b, unary, vec![log, sel]);
            let li = m.cast(b, Cast::Bitcast, l, i32t);
            let out = m.select(b, gh, li, zero);
            m.call(b, writes, vec![out, one]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | DEAD);
            let read = first_operand(&m, b, |op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.unary.f32" => Some(args[1]),
                _ => None,
            });
            m.write();
            (read == lit, matches!(read, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..))))
        };
        for bits in [f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits(), f32::NAN.to_bits()] {
            assert_eq!(build(bits), (false, true), "Log keeps select(g, {bits:#x}, 1.0)");
        }
        assert_eq!(build(2.0f32.to_bits()), (true, false), "Log reads 2.0");
    }

    /// EXEC-SSA reads no literal that [`FOLD`] carries into a non-finite `dx.op` operand:
    /// `Log(bitcast_f32(select(g, 0x7f800000, 0x3f800000)))` read under `g & h` would fold
    /// the bitcast into `+Inf` (so would `or` and `add` chains in front of it), and keeps its
    /// select; along float values alone a finite literal is still read through.
    #[test]
    fn exec_ssa_folds_no_literal_into_a_non_finite_dx_op_operand() {
        // `chain` builds the call operand from the guarded select `sel` (of `i32` arms
        // `on`/`off`, or `f32` with `float`) and the read `x`.
        let build = |float: bool, on: u32, off: u32, chain: &dyn Fn(&mut Module, usize, V, V) -> V| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let f32t = m.float();
            let uty = m.func_ty(f32t, vec![i32t, f32t]);
            let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (zero, one) = (m.i32(0), m.i32(1));
            let x = m.call(b, reads, vec![one, one]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::NE, p1, zero);
            let h = m.cmp(b, pred::NE, p2, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let (on, off) = if float {
                (m.f32(on), m.f32(off))
            } else {
                (m.i32(on), m.i32(off))
            };
            let sel = m.select(b, g, on, off);
            let arg = chain(&mut m, b, sel, x);
            let log = m.i32(23);
            let l = m.call(b, unary, vec![log, arg]);
            let li = m.cast(b, Cast::Bitcast, l, i32t);
            let out = m.select(b, gh, li, zero);
            m.call(b, writes, vec![out, one]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | FOLD | DEAD);
            let read = first_operand(&m, b, |op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.unary.f32" => Some(args[1]),
                _ => None,
            });
            assert!(!m.non_finite(read), "Log reads no infinite or NaN literal");
            let selects = m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Select(c, t, f) if (c, t, f) == (g, on, off)));
            m.write();
            (matches!(read, V::Const(_)), selects)
        };
        let f32t = |m: &mut Module| m.float();
        let bitcast = |m: &mut Module, b: usize, v: V, _: V| {
            let t = f32t(m);
            m.cast(b, Cast::Bitcast, v, t)
        };
        let inf = f32::INFINITY.to_bits();
        let unit = 1.0f32.to_bits();
        assert_eq!(build(false, inf, unit, &bitcast), (false, true), "bitcast(select(g, +Inf bits, 1.0 bits))");
        let or = |m: &mut Module, b: usize, v: V, x: V| {
            let k = m.i32(0x0080_0000);
            let o = m.bin(b, Bin::Or, v, k);
            bitcast(m, b, o, x)
        };
        assert_eq!(build(false, 0x7f00_0000, 0, &or), (false, true), "bitcast(select(g, ..) | 0x800000)");
        let add = |m: &mut Module, b: usize, v: V, x: V| {
            let one = m.i32(1);
            let a = m.bin(b, Bin::Add, v, one);
            bitcast(m, b, a, x)
        };
        assert_eq!(build(false, 0x7f7f_ffff, 0, &add), (false, true), "bitcast(select(g, ..) + 1)");
        // A float literal bitcast to an integer and back is no safer.
        let round = |m: &mut Module, b: usize, v: V, x: V| {
            let i32t = m.int(32);
            let bits = m.cast(b, Cast::Bitcast, v, i32t);
            let k = m.i32(0x7f80_0000);
            let o = m.bin(b, Bin::Or, bits, k);
            bitcast(m, b, o, x)
        };
        assert_eq!(build(true, 2.0f32.to_bits(), unit, &round), (false, true), "bitcast(bitcast(select) | 0x7f800000)");
        // Float values all the way: 2.0 + x is never folded, the literal is read through.
        let fadd = |m: &mut Module, b: usize, v: V, x: V| {
            let xf = bitcast(m, b, x, x);
            m.bin(b, Bin::Add, v, xf)
        };
        assert_eq!(build(true, 2.0f32.to_bits(), unit, &fadd), (false, false), "2.0 + x reads 2.0");
    }

    /// EXEC-SSA with [`FOLD`] makes no infinite or NaN literal out of values that never were:
    /// `c = icmp eq (select(g, x, 0)), x` read under `g & h` reads `x` and folds to `true`, and
    /// neither `Log(bitcast_f32(sext_i32(c)))` nor `Log(select(c, +Inf, 1.0))` becomes a literal
    /// `Log` operand. Without EXEC-SSA, FOLD still folds a bitcast into `+Inf`.
    #[test]
    fn exec_ssa_fold_makes_no_non_finite_literal() {
        let build = |passes: u32, arg: &dyn Fn(&mut Module, usize, V) -> V| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let f32t = m.float();
            let uty = m.func_ty(f32t, vec![i32t, f32t]);
            let unary = m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (zero, one) = (m.i32(0), m.i32(1));
            let x = m.call(b, reads, vec![one, one]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::NE, p1, zero);
            let h = m.cmp(b, pred::NE, p2, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let s = m.select(b, g, x, zero);
            let c = m.cmp(b, pred::EQ, s, x);
            let a = arg(&mut m, b, c);
            let log = m.i32(23);
            let l = m.call(b, unary, vec![log, a]);
            let li = m.cast(b, Cast::Bitcast, l, i32t);
            let out = m.select(b, gh, li, zero);
            m.call(b, writes, vec![out, one]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);
            let read = first_operand(&m, b, |op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.unary.f32" => Some(args[1]),
                _ => None,
            });
            (m.non_finite(read), matches!(read, V::Const(_)))
        };
        let bits = |m: &mut Module, b: usize, c: V| {
            let (i32t, f32t) = (m.int(32), m.float());
            let e = m.cast(b, Cast::SExt, c, i32t);
            m.cast(b, Cast::Bitcast, e, f32t)
        };
        let pick = |m: &mut Module, b: usize, c: V| {
            let (inf, unit) = (m.f32(f32::INFINITY.to_bits()), m.f32(1.0f32.to_bits()));
            m.select(b, c, inf, unit)
        };
        let cases: [(&str, &dyn Fn(&mut Module, usize, V) -> V); 2] =
            [("bitcast(sext(c))", &bits), ("select(c, +Inf, 1.0)", &pick)];
        for (name, arg) in cases {
            assert_eq!(build(EXEC_SSA | FOLD | DEAD, arg), (false, false), "Log({name})");
            assert_eq!(build(DEFAULT | EXEC_SSA, arg), (false, false), "DEFAULT, Log({name})");
        }
        // EXEC-SSA off: FOLD is as it was.
        let inf_bits = |m: &mut Module, b: usize, _: V| {
            let (k, f32t) = (m.i32(f32::INFINITY.to_bits()), m.float());
            m.cast(b, Cast::Bitcast, k, f32t)
        };
        assert_eq!(build(FOLD | DEAD, &inf_bits), (true, true), "FOLD makes +Inf");
        assert_eq!(build(EXEC_SSA | FOLD | DEAD, &inf_bits), (false, false), "not under EXEC-SSA");
    }

    /// Under `DEFAULT | EXEC_SSA`, pruning a branch whose condition EXEC-SSA simplified
    /// must not collapse a rejoin PHI into a non-finite float or half literal (`+Inf`/`NaN`)
    /// fed to `dx.op.unary` (`Log`). Without `EXEC_SSA`, PHI collapse is unchanged.
    #[test]
    fn exec_ssa_phi_collapse_makes_no_non_finite_literal() {
        let run = |passes: u32, half: bool| {
            let Kit { mut m, b: entry, reads, writes, .. } = kit();
            let then_b = m.new_block();
            let else_b = m.new_block();
            let join = m.new_block();
            let i32t = m.int(32);
            let ft = if half { m.half() } else { m.float() };
            let uname = if half { "dx.op.unary.f16" } else { "dx.op.unary.f32" };
            let uty = m.func_ty(ft, vec![i32t, ft]);
            let unary = m.function(uname, uty, Some(Attr::ReadNone), false);
            let (zero, one, yes) = (m.i32(0), m.i32(1), m.bool(true));
            let x = m.call(entry, reads, vec![one, one]);
            let p1 = m.call(entry, reads, vec![zero, zero]);
            let p2 = m.call(entry, reads, vec![zero, one]);
            let g = m.cmp(entry, pred::NE, p1, zero);
            let h = m.cmp(entry, pred::NE, p2, zero);
            let gh = m.bin(entry, Bin::And, g, h);
            let s = m.select(entry, g, x, zero);
            let c = m.cmp(entry, pred::EQ, s, x);
            let cond = m.select(entry, gh, c, yes);
            m.terminate(entry, Term::CondBr(cond, then_b, else_b));
            m.terminate(then_b, Term::Br(join));
            m.terminate(else_b, Term::Br(join));
            let (inf, unit) = if half {
                (m.constant(ft, super::Const::Float(0x7c00)), m.constant(ft, super::Const::Float(0x3c00)))
            } else {
                (m.f32(f32::INFINITY.to_bits()), m.f32(1.0f32.to_bits()))
            };
            let phi = m.phi(join, ft);
            m.set_phi(phi, vec![(inf, then_b), (unit, else_b)]);
            let log = m.i32(23);
            let l = m.call(join, unary, vec![log, phi]);
            let li = if half {
                let i16t = m.int(16);
                let b16 = m.cast(join, Cast::Bitcast, l, i16t);
                m.cast(join, Cast::ZExt, b16, i32t)
            } else {
                m.cast(join, Cast::Bitcast, l, i32t)
            };
            m.call(join, writes, vec![li, one]);
            m.terminate(join, Term::Ret);
            m.optimise(passes);
            let read = first_operand(&m, join, |op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name == uname => Some(args[1]),
                _ => None,
            });
            (m.non_finite(read), matches!(read, V::Const(_)))
        };
        assert_eq!(run(DEFAULT | EXEC_SSA, false), (false, false), "f32 PHI collapse");
        assert_eq!(run(DEFAULT | EXEC_SSA, true), (false, false), "f16 PHI collapse");
        assert_eq!(run(ALL, false), (false, false), "ALL f32 PHI collapse");
        assert_eq!(run(ALL, true), (false, false), "ALL f16 PHI collapse");
    }

    /// Under `EXEC_SSA`, in-place rewrites (`simplify` nested select, `guards_ssa` outside call
    /// cones, `negate_bool_in_place` on `fcmp` with `+Inf`) never introduce a non-finite operand
    /// into another instruction.
    #[test]
    fn exec_ssa_in_place_rewrites_make_no_non_finite_operand() {
        for half in [false, true] {
            for passes in [EXEC_SSA, DEFAULT | EXEC_SSA, ALL, ALL | EXEC_SSA_V2] {
                for on_true in [true, false] {
                    let Kit { mut m, b, reads, writes, .. } = kit();
                    let (i32t, ft) = (m.int(32), if half { m.half() } else { m.float() });
                    let (zero, one) = (m.i32(0), m.i32(1));
                    let p = m.call(b, reads, vec![zero, zero]);
                    let g = m.cmp(b, pred::NE, p, zero);
                    let (inf, zf, uf) = if half {
                        (
                            m.constant(ft, super::Const::Float(0x7c00)),
                            m.constant(ft, super::Const::Float(0x0000)),
                            m.constant(ft, super::Const::Float(0x3c00)),
                        )
                    } else {
                        (
                            m.f32(f32::INFINITY.to_bits()),
                            m.f32(0.0f32.to_bits()),
                            m.f32(1.0f32.to_bits()),
                        )
                    };
                    let outer = if on_true {
                        let inner = m.select(b, g, inf, zf);
                        m.select(b, g, inner, uf)
                    } else {
                        let inner = m.select(b, g, zf, inf);
                        m.select(b, g, uf, inner)
                    };
                    let bits = if half {
                        let i16t = m.int(16);
                        let b16 = m.cast(b, Cast::Bitcast, outer, i16t);
                        m.cast(b, Cast::ZExt, b16, i32t)
                    } else {
                        m.cast(b, Cast::Bitcast, outer, i32t)
                    };
                    m.call(b, writes, vec![bits, one]);
                    m.terminate(b, Term::Ret);
                    m.optimise(passes);
                    let V::Inst(oid) = outer else { unreachable!() };
                    let Op::Select(_, t, f) = m.insts[oid as usize].op else {
                        panic!("outer select gone")
                    };
                    assert!(
                        !m.non_finite(t) && !m.non_finite(f),
                        "half={half} passes={passes} on_true={on_true}"
                    );
                }
                // negate_bool_in_place: xor(fcmp olt x, +Inf, true) stays xor under EXEC_SSA.
                let Kit { mut m, b, reads, writes, .. } = kit();
                let (i32t, ft) = (m.int(32), if half { m.half() } else { m.float() });
                let (zero, one, yes) = (m.i32(0), m.i32(1), m.bool(true));
                let xi = m.call(b, reads, vec![one, one]);
                let x = if half {
                    let i16t = m.int(16);
                    let x16 = m.cast(b, Cast::Trunc, xi, i16t);
                    m.cast(b, Cast::Bitcast, x16, ft)
                } else {
                    m.cast(b, Cast::Bitcast, xi, ft)
                };
                let inf = if half {
                    m.constant(ft, super::Const::Float(0x7c00))
                } else {
                    m.f32(f32::INFINITY.to_bits())
                };
                let cmp = m.cmp(b, pred::OLT, x, inf);
                let neg = m.bin(b, Bin::Xor, cmp, yes);
                let out = m.cast(b, Cast::ZExt, neg, i32t);
                m.call(b, writes, vec![out, zero]);
                m.terminate(b, Term::Ret);
                m.optimise(passes);
                let V::Inst(nid) = neg else { unreachable!() };
                assert!(
                    matches!(m.insts[nid as usize].op, Op::Bin(Bin::Xor, ..)),
                    "xor inverted: half={half} passes={passes}"
                );
            }
        }
    }

    /// EXEC-SSA: `Msad` (`tertiary` opcode 50) is not math defined for every operand: its
    /// guarded operand keeps its select; `IMad` (48) reads the new value.
    #[test]
    fn exec_ssa_msad_keeps_its_guarded_select() {
        let build = |opcode: u32, extra: u32| {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let tty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
            let tertiary = m.function("dx.op.tertiary.i32", tty, Some(Attr::ReadNone), false);
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let x = m.call(b, reads, vec![one, two]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let g = m.cmp(b, pred::NE, p1, zero);
            let h = m.cmp(b, pred::NE, p2, zero);
            let gh = m.bin(b, Bin::And, g, h);
            let sel = m.select(b, g, x, zero);
            let op = m.i32(opcode);
            let r = m.call(b, tertiary, vec![op, sel, one, two]);
            let out = m.select(b, gh, r, zero);
            m.call(b, writes, vec![out, one]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | DEAD | extra);
            let read = first_operand(&m, b, |op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.tertiary.i32" => Some(args[1]),
                _ => None,
            });
            m.write();
            (read == x, matches!(read, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..))))
        };
        for extra in [0, EXEC_SSA_V2] {
            assert_eq!(build(50, extra), (false, true), "Msad keeps select(g, x, 0)");
            assert_eq!(build(48, extra), (true, false), "IMad reads x");
        }
    }

    /// What `kind(v)` says of `v`: the instruction kind a test asks about.
    fn kind_of(m: &Module, v: V) -> &'static str {
        match v {
            V::Inst(i) => match m.insts[i as usize].op {
                Op::Bin(Bin::Add, ..) => "add",
                Op::Bin(Bin::And, ..) => "and",
                Op::Select(..) => "select",
                Op::Call(..) => "call",
                _ => "other",
            },
            _ => "constant",
        }
    }

    /// The operands of the first `op` instruction of block `b` whose second operand `pick`
    /// accepts.
    fn bin_operands(m: &Module, b: usize, op: Bin, pick: impl Fn(V) -> bool) -> (V, V) {
        first_operand_pair(m, b, |o| match *o {
            Op::Bin(k, x, y) if k == op && pick(y) => Some((x, y)),
            _ => None,
        })
    }

    fn first_operand_pair(m: &Module, b: usize, pick: impl Fn(&Op) -> Option<(V, V)>) -> (V, V) {
        m.blocks[b].body.iter().find_map(|&i| pick(&m.insts[i as usize].op)).expect("the instruction")
    }

    /// EXEC_SSA_V2: a shift (by a constant, or by an amount bounded by an `and`) and an unsigned
    /// division read only under `g & h` read the new value of `select(g, x + 1, old)`, though
    /// [`EXEC_SSA`] refuses them whole; the amount's own guarded source is read through as well
    /// (`and` bounds it whatever it is). The divisor keeps its value. The selects that only those
    /// readers read are then dead.
    #[test]
    fn exec_ssa_v2_shift_and_division_read_the_new_value_where_the_guard_is_implied() {
        let build = || {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let (zero, one, two, low) = (m.i32(0), m.i32(1), m.i32(2), m.i32(31));
            let x = m.call(b, reads, vec![one, two]);
            let old = m.call(b, reads, vec![two, one]);
            let n0 = m.call(b, reads, vec![two, two]);
            let d = m.call(b, reads, vec![one, one]);
            let p1 = m.call(b, reads, vec![zero, zero]);
            let p2 = m.call(b, reads, vec![zero, one]);
            let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
            let gh = m.bin(b, Bin::And, g, h);
            let new1 = m.bin(b, Bin::Add, x, one);
            let r1 = m.select(b, g, new1, old);
            let n = m.select(b, g, n0, zero);
            let amount = m.bin(b, Bin::And, n, low);
            let three = m.i32(3);
            let by_constant = m.bin(b, Bin::Shl, r1, three);
            let by_masked = m.bin(b, Bin::LShr, r1, amount);
            let quotient = m.bin(b, Bin::UDiv, r1, d);
            for (k, v) in [by_constant, by_masked, quotient].into_iter().enumerate() {
                let out = m.select(b, gh, v, zero);
                let at = m.i32(k as u32);
                m.call(b, writes, vec![out, at]);
            }
            m.terminate(b, Term::Ret);
            (m, b, three, d)
        };

        let (mut m, b, three, _) = build();
        m.optimise(EXEC_SSA | DEAD);
        assert_eq!(selects(&m, b), 5, "EXEC_SSA: r1 and n stay for the shifts and the division");
        assert_eq!(kind_of(&m, bin_operands(&m, b, Bin::Shl, |y| y == three).0), "select");
        m.write();

        let (mut m, b, three, d) = build();
        m.optimise(EXEC_SSA | EXEC_SSA_V2 | DEAD);
        assert_eq!(selects(&m, b), 3, "only the three stored values");
        assert_eq!(kind_of(&m, bin_operands(&m, b, Bin::Shl, |y| y == three).0), "add", "x + 1 << 3");
        let (shifted, amount) = bin_operands(&m, b, Bin::LShr, |_| true);
        assert_eq!(kind_of(&m, shifted), "add", "x + 1 >> amount");
        assert_eq!(kind_of(&m, amount), "and", "the amount stays bounded by its `and`");
        let V::Inst(a) = amount else { unreachable!() };
        let Op::Bin(Bin::And, source, _) = m.insts[a as usize].op else { unreachable!() };
        assert_eq!(kind_of(&m, source), "call", "the amount reads n0 itself");
        let (dividend, divisor) = bin_operands(&m, b, Bin::UDiv, |_| true);
        assert_eq!(kind_of(&m, dividend), "add", "x + 1 / d");
        assert_eq!(divisor, d, "the divisor is the one it was");
        m.write();
    }

    /// EXEC_SSA_V2, the counterexample `G = false, R = true` (Wave 7 review): `y = select(g, x,
    /// old)` shifted by 3 and read under `h` alone, which does not imply `g`, keeps its select;
    /// with `x = 0, old = 0xffffffff` and `g` false the store must see `old << 3`. Under `g & h`
    /// the shift reads `x`. Every input in both programs stores what the original stores.
    #[test]
    fn exec_ssa_v2_never_reads_through_a_guard_the_reader_does_not_imply() {
        // `under_g`: the reader's condition is `g & h` (else `h`); `always`: a store reads the
        // shift too.
        let build = |under_g: bool, always: bool| {
            let Kit { mut m, b, writes, .. } = kit();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let (zero, one, two, three) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let x = m.call(b, input, vec![zero, zero]);
            let old = m.call(b, input, vec![one, zero]);
            let pg = m.call(b, input, vec![two, zero]);
            let ph = m.call(b, input, vec![three, zero]);
            let (g, h) = (m.cmp(b, pred::NE, pg, zero), m.cmp(b, pred::NE, ph, zero));
            let y = m.select(b, g, x, old);
            let s = m.bin(b, Bin::Shl, y, three);
            let r = if under_g { m.bin(b, Bin::And, g, h) } else { h };
            let out = m.select(b, r, s, zero);
            m.call(b, writes, vec![one, out]);
            if always {
                m.call(b, writes, vec![two, s]);
            }
            m.terminate(b, Term::Ret);
            m
        };
        let inputs: Vec<[u32; 4]> = [0u32, 0xffff_ffff, 0x8000_0001]
            .iter()
            .flat_map(|&x| [0u32, 0xffff_ffff, 7].map(|old| (x, old)))
            .flat_map(|(x, old)| [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(g, h)| [x, old, g, h]))
            .collect();
        assert!(inputs.contains(&[0, 0xffff_ffff, 0, 1]), "the counterexample");
        for (under_g, always) in [(false, false), (false, true), (true, true), (true, false)] {
            for passes in [EXEC_SSA | DEAD, EXEC_SSA | EXEC_SSA_V2 | DEAD, ALL | EXEC_SSA_V2] {
                let plain = build(under_g, always);
                let mut m = build(under_g, always);
                m.optimise(passes);
                for i in &inputs {
                    assert_eq!(run(&m, i), run(&plain, i), "{i:x?} under_g {under_g} always {always}");
                }
                m.write();
                if passes & ALL == ALL {
                    // (the other passes may reshape the shift: the stores are what counts)
                    continue;
                }
                let read_through = passes & EXEC_SSA_V2 != 0 && under_g && !always;
                let three = m.i32(3);
                let (shifted, _) = bin_operands(&m, m.blocks.len() - 1, Bin::Shl, |y| y == three);
                assert_eq!(
                    kind_of(&m, shifted) == "call",
                    read_through,
                    "under_g {under_g} always {always} passes {passes}"
                );
            }
        }
    }

    /// EXEC_SSA_V2 keeps what decides poison or undefined behaviour: a shift amount that may
    /// reach the width, a divisor (zero outside the guard), the dividend of a signed division
    /// by -1 (`MIN / -1`) or by a value that is not a constant, a shift read by another lane
    /// (`WaveReadLaneFirst`), and a shift whose new value may itself be poison. A signed
    /// division by 3 reads the new dividend.
    #[test]
    fn exec_ssa_v2_keeps_the_operands_poison_and_undefined_behaviour_depend_on() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let lane = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (zero, one, two, three) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let minus_one = m.i32(u32::MAX);
        let x = m.call(b, reads, vec![one, two]);
        let old = m.call(b, reads, vec![two, one]);
        let n = m.call(b, reads, vec![two, two]);
        let d = m.call(b, reads, vec![one, one]);
        let p1 = m.call(b, reads, vec![zero, zero]);
        let p2 = m.call(b, reads, vec![zero, one]);
        let (g, h) = (m.cmp(b, pred::NE, p1, zero), m.cmp(b, pred::NE, p2, zero));
        let gh = m.bin(b, Bin::And, g, h);
        let guarded = |m: &mut Module, v: V| m.select(b, g, v, old);
        // (each guarded select its own, so that one reader's need cannot hide another's)
        let s_amount = guarded(&mut m, n);
        let shift_by_guarded = m.bin(b, Bin::Shl, x, s_amount);
        let s_divisor = guarded(&mut m, d);
        let by_guarded_divisor = m.bin(b, Bin::UDiv, x, s_divisor);
        let s_minus = guarded(&mut m, x);
        let by_minus_one = m.bin(b, Bin::SDiv, s_minus, minus_one);
        let s_unknown = guarded(&mut m, x);
        let by_unknown = m.bin(b, Bin::SDiv, s_unknown, d);
        let s_three = guarded(&mut m, x);
        let by_three = m.bin(b, Bin::SDiv, s_three, three);
        let s_wave = guarded(&mut m, x);
        let wave_shift = m.bin(b, Bin::Shl, s_wave, two);
        let wave = m.call(b, lane, vec![wave_shift, zero]);
        let poisoned = m.bin(b, Bin::Shl, x, n);
        let s_poison = guarded(&mut m, poisoned);
        let shift_of_poison = m.bin(b, Bin::Shl, s_poison, two);
        let readers =
            [shift_by_guarded, by_guarded_divisor, by_minus_one, by_unknown, by_three, wave, shift_of_poison];
        for (k, v) in readers.into_iter().enumerate() {
            let out = m.select(b, gh, v, zero);
            let at = m.i32(k as u32);
            m.call(b, writes, vec![out, at]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(EXEC_SSA | EXEC_SSA_V2 | DEAD);
        let operands = |v: V| {
            let V::Inst(i) = v else { unreachable!() };
            match m.insts[i as usize].op {
                Op::Bin(_, l, r) => (l, r),
                _ => panic!("a binary reader"),
            }
        };
        assert_eq!(operands(shift_by_guarded).1, s_amount, "x << select(g, n, old)");
        assert_eq!(operands(by_guarded_divisor).1, s_divisor, "x / select(g, d, old)");
        assert_eq!(operands(by_minus_one).0, s_minus, "select(g, x, old) / -1");
        assert_eq!(operands(by_unknown).0, s_unknown, "select(g, x, old) / d");
        assert_eq!(operands(by_three).0, x, "x / 3");
        assert_eq!(operands(wave_shift).0, s_wave, "another lane reads the shift");
        assert_eq!(operands(shift_of_poison).0, s_poison, "x << n may be poison");
        m.write();
    }

    /// EXEC_SSA_V2 alone (without [`EXEC_SSA`]) changes nothing.
    #[test]
    fn exec_ssa_v2_is_inert_without_exec_ssa() {
        for seed in 1..=40u64 {
            let ops = |m: &Module| -> Vec<String> {
                m.insts.iter().map(|inst| format!("{:?}", inst.op)).collect()
            };
            let (mut a, mut b) = (random_program(seed), random_program(seed));
            a.optimise(DEFAULT);
            b.optimise(DEFAULT | EXEC_SSA_V2);
            assert_eq!(ops(&a), ops(&b), "seed {seed}");
        }
    }

    /// EXEC_SSA_V3 alone (without [`EXEC_SSA`]) changes nothing.
    #[test]
    fn exec_ssa_v3_is_inert_without_exec_ssa() {
        for seed in 1..=40u64 {
            let ops = |m: &Module| -> Vec<String> {
                m.insts.iter().map(|inst| format!("{:?}", inst.op)).collect()
            };
            let (mut a, mut b) = (random_program(seed), random_program(seed));
            a.optimise(DEFAULT);
            b.optimise(DEFAULT | EXEC_SSA_V3);
            assert_eq!(ops(&a), ops(&b), "seed {seed}");
        }
    }

    /// Inputs `0..6` of the V3 programs: `a`, `old`, `b`, and the bits behind `h`, `x`, `y`.
    fn v3_inputs() -> Vec<[u32; 6]> {
        (0..8u32).map(|bits| [10, 20, 30, bits & 1, (bits >> 1) & 1, (bits >> 2) & 1]).collect()
    }

    /// The V3 kit: `main` with the store and the six inputs of [`v3_inputs`] read (`a`, `old`,
    /// `b`, and the conditions `h`, `x`, `y`, each `input != 0`).
    struct V3 {
        m: Module,
        b: usize,
        writes: V,
        a: V,
        old: V,
        bv: V,
        h: V,
        x: V,
        y: V,
    }

    fn v3_kit() -> V3 {
        let Kit { mut m, b, writes, .. } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero = m.i32(0);
        let load = |m: &mut Module, k: u32| {
            let k = m.i32(k);
            m.call(b, input, vec![k, zero])
        };
        let (a, old, bv) = (load(&mut m, 0), load(&mut m, 1), load(&mut m, 2));
        let (ph, px, py) = (load(&mut m, 3), load(&mut m, 4), load(&mut m, 5));
        let h = m.cmp(b, pred::NE, ph, zero);
        let x = m.cmp(b, pred::NE, px, zero);
        let y = m.cmp(b, pred::NE, py, zero);
        V3 { m, b, writes, a, old, bv, h, x, y }
    }

    fn count(m: &Module, b: usize, is: impl Fn(&Op) -> bool) -> usize {
        m.blocks[b].body.iter().filter(|&&i| is(&m.insts[i as usize].op)).count()
    }

    fn adds(m: &Module, b: usize) -> usize {
        count(m, b, |op| matches!(op, Op::Bin(Bin::Add, ..)))
    }

    /// EXEC_SSA_V3: `r = select(h, B, select(g, A, old))` is `select(h, B, old)` when `g`
    /// implies `h` (`g = h`, `g = h & x`, `g = select(x, h, false)`, `g = (h & y) & x`), on every
    /// input of the truth table, and the overwritten select and its `A = a + 1` go. Where `g`
    /// does not imply `h` (`x`, `h | x`, `not h`) nothing changes, and neither without the
    /// switch.
    #[test]
    fn exec_ssa_v3_an_overwritten_guarded_write_reads_its_old_value() {
        // (the kind of guard, whether it implies h)
        let kinds = [
            ("h", true),
            ("h&x", true),
            ("sel(x,h,0)", true),
            ("(h&y)&x", true),
            ("x", false),
            ("h|x", false),
            ("!h", false),
        ];
        let build = |kind: &str| {
            let V3 { mut m, b, writes, a, old, bv, h, x, y } = v3_kit();
            let (one, yes, no) = (m.i32(1), m.bool(true), m.bool(false));
            let g = match kind {
                "h" => h,
                "h&x" => m.bin(b, Bin::And, h, x),
                "sel(x,h,0)" => m.select(b, x, h, no),
                "(h&y)&x" => {
                    let hy = m.bin(b, Bin::And, h, y);
                    m.bin(b, Bin::And, hy, x)
                }
                "x" => x,
                "h|x" => m.bin(b, Bin::Or, h, x),
                "!h" => m.bin(b, Bin::Xor, h, yes),
                _ => unreachable!(),
            };
            let new = m.bin(b, Bin::Add, a, one);
            let s = m.select(b, g, new, old);
            let r = m.select(b, h, bv, s);
            m.call(b, writes, vec![one, r]);
            m.terminate(b, Term::Ret);
            (m, b)
        };
        let guard_selects = |kind: &str| usize::from(kind == "sel(x,h,0)");
        for (kind, implied) in kinds {
            let (plain, _) = build(kind);
            for passes in [
                EXEC_SSA | EXEC_SSA_V3 | DEAD,
                EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | DEAD,
                ALL | EXEC_SSA_V2 | EXEC_SSA_V3,
            ] {
                let (mut m, b) = build(kind);
                m.optimise(passes);
                for i in v3_inputs() {
                    assert_eq!(run(&m, &i), run(&plain, &i), "{kind} {i:?} passes {passes}");
                }
                m.write();
                if passes & ALL == ALL {
                    continue;
                }
                // (implied: `g`, a select for `sel(x,h,0)`, goes with the select it guarded)
                let want = if implied { 1 } else { 2 + guard_selects(kind) };
                assert_eq!(selects(&m, b), want, "{kind}: selects, passes {passes}");
                assert_eq!(adds(&m, b), usize::from(!implied), "{kind}: a + 1, passes {passes}");
            }
            let (mut m, b) = build(kind);
            m.optimise(EXEC_SSA | EXEC_SSA_V2 | DEAD);
            let want = 2 + guard_selects(kind);
            assert_eq!(selects(&m, b), want, "{kind}: without V3 the select stays");
            assert_eq!(adds(&m, b), 1, "{kind}: without V3");
        }
    }

    /// EXEC_SSA_V3: a chain of overwritten writes `select(h, B, select(g1, A1, select(g2, A2,
    /// old)))` with `g1 = h & x` and `g2 = h & y` collapses to `select(h, B, old)`, through a
    /// pure reader too (`(s1 + 3)` read on the false arm). With `g2 = y`, which does not imply
    /// `h`, only the outer write goes.
    #[test]
    fn exec_ssa_v3_a_chain_of_overwritten_writes_collapses() {
        let cases = [(true, false), (false, false), (true, true), (false, true)];
        for (g2_implies, through_add) in cases {
            let build = || {
                let V3 { mut m, b, writes, a, old, bv, h, x, y } = v3_kit();
                let (one, two, three) = (m.i32(1), m.i32(2), m.i32(3));
                let g1 = m.bin(b, Bin::And, h, x);
                let g2 = if g2_implies { m.bin(b, Bin::And, h, y) } else { y };
                let a2 = m.bin(b, Bin::Mul, a, two);
                let s2 = m.select(b, g2, a2, old);
                let a1 = m.bin(b, Bin::Mul, a, three);
                let s1 = m.select(b, g1, a1, s2);
                let f = if through_add { m.bin(b, Bin::Add, s1, three) } else { s1 };
                let r = m.select(b, h, bv, f);
                m.call(b, writes, vec![one, r]);
                m.terminate(b, Term::Ret);
                (m, b)
            };
            let (plain, _) = build();
            let (mut m, b) = build();
            m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | DEAD);
            for i in v3_inputs() {
                assert_eq!(run(&m, &i), run(&plain, &i), "{i:?} g2_implies {g2_implies}");
            }
            m.write();
            let muls = count(&m, b, |op| matches!(op, Op::Bin(Bin::Mul, ..)));
            let tag = format!("g2_implies {g2_implies} through_add {through_add}");
            assert_eq!(selects(&m, b), if g2_implies { 1 } else { 2 }, "{tag}");
            assert_eq!(muls, if g2_implies { 0 } else { 1 }, "{tag}: A1 goes, A2 with its select");
            let (mut off, b) = build();
            off.optimise(EXEC_SSA | EXEC_SSA_V2 | DEAD);
            assert_eq!(selects(&off, b), 3, "{tag}: without V3");
        }
    }

    /// EXEC_SSA_V3 on a select of `not h`: its false arm is seen where `h` holds, so
    /// `select(h, A, old)` there is `A`; its true arm where `h` is false, so it is `old`.
    #[test]
    fn exec_ssa_v3_a_negated_condition_gives_each_arm_its_side() {
        for false_arm in [true, false] {
            let build = || {
                let V3 { mut m, b, writes, a, old, bv, h, .. } = v3_kit();
                let (one, yes) = (m.i32(1), m.bool(true));
                let not_h = m.bin(b, Bin::Xor, h, yes);
                let new = m.bin(b, Bin::Add, a, one);
                let s = m.select(b, h, new, old);
                let (t, f) = if false_arm { (bv, s) } else { (s, bv) };
                let r = m.select(b, not_h, t, f);
                m.call(b, writes, vec![one, r]);
                m.terminate(b, Term::Ret);
                (m, b, new, old)
            };
            let (plain, ..) = build();
            let (mut m, b, new, old) = build();
            m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | DEAD);
            for i in v3_inputs() {
                assert_eq!(run(&m, &i), run(&plain, &i), "{i:?} false_arm {false_arm}");
            }
            m.write();
            assert_eq!(selects(&m, b), 1, "false_arm {false_arm}");
            let arm = first_operand(&m, b, |op| match *op {
                Op::Select(_, t, f) => Some(if false_arm { f } else { t }),
                _ => None,
            });
            assert_eq!(arm, if false_arm { new } else { old }, "false_arm {false_arm}");
            let (mut off, b, ..) = build();
            off.optimise(EXEC_SSA | EXEC_SSA_V2 | DEAD);
            assert_eq!(selects(&off, b), 2, "false_arm {false_arm}: without V3");
        }
    }

    /// EXEC_SSA_V3 never reads an old value that may be poison (`old = p << n`, `n` unknown) in
    /// place of its select, nor rewrites the arms of a select whose other arm may be poison
    /// (`B = p << n`): [`CHAINS`] would make `select(h, B, false)` an `and` carrying `B`'s poison.
    #[test]
    fn exec_ssa_v3_keeps_poison_where_it_was() {
        for poisoned_old in [true, false] {
            let V3 { mut m, b, writes, a, old, bv, h, x, .. } = v3_kit();
            let one = m.i32(1);
            let shifted = m.bin(b, Bin::Shl, a, bv);
            let (old, bv) = if poisoned_old { (shifted, bv) } else { (old, shifted) };
            let g = m.bin(b, Bin::And, h, x);
            let new = m.bin(b, Bin::Add, a, one);
            let s = m.select(b, g, new, old);
            let r = m.select(b, h, bv, s);
            m.call(b, writes, vec![one, r]);
            m.terminate(b, Term::Ret);
            m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | DEAD);
            assert_eq!(selects(&m, b), 2, "poisoned_old {poisoned_old}");
            assert_eq!(adds(&m, b), 1, "poisoned_old {poisoned_old}");
            m.write();
        }
    }

    /// EXEC_SSA_V3: an unread shift of `p = select(g, x, old) + 1` (dropped by the dead-code
    /// pass) no longer needs `p` always, so `p`, read otherwise only under `g`, reads `x`.
    #[test]
    fn exec_ssa_v3_a_dead_reader_pins_nothing() {
        let build = || {
            let V3 { mut m, b, writes, a, old, bv, h, .. } = v3_kit();
            let (zero, one) = (m.i32(0), m.i32(1));
            let s = m.select(b, h, a, old);
            let p = m.bin(b, Bin::Add, s, one);
            let _unread = m.bin(b, Bin::Shl, p, bv);
            let out = m.select(b, h, p, zero);
            m.call(b, writes, vec![one, out]);
            m.terminate(b, Term::Ret);
            (m, b, a)
        };
        let summed = |m: &Module, b: usize| {
            first_operand(m, b, |op| match *op {
                Op::Bin(Bin::Add, l, _) => Some(l),
                _ => None,
            })
        };
        let (plain, ..) = build();
        let (mut m, b, a) = build();
        // (no DEAD: the shift is still there, unread, when EXEC-SSA runs)
        m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3);
        assert_eq!(summed(&m, b), a, "the sum reads the new value");
        m.drop_dead(&[]);
        assert_eq!(selects(&m, b), 1, "the guarded select goes with the shift");
        // (the shift by an input is not run: the interpreter's inputs here stay below 64)
        for i in v3_inputs() {
            assert_eq!(run(&m, &i), run(&plain, &i), "{i:?}");
        }
        m.write();
        let (mut off, b, a) = build();
        off.optimise(EXEC_SSA | EXEC_SSA_V2);
        assert_ne!(summed(&off, b), a, "without V3 the dead shift keeps the select");
    }

    /// EXEC_SSA_V3: an unread integer division still pins its divisor: without [`DEAD`] it
    /// is still run, in every lane, so `p = select(h, a, old) + 1`, read otherwise only under
    /// `h`, keeps reading the select (`a + 1` may be 0 where `old + 1` was not).
    #[test]
    fn exec_ssa_v3_an_unread_division_pins_its_divisor() {
        let V3 { mut m, b, writes, a, old, bv, h, .. } = v3_kit();
        let (zero, one) = (m.i32(0), m.i32(1));
        let s = m.select(b, h, a, old);
        let p = m.bin(b, Bin::Add, s, one);
        let _unread = m.bin(b, Bin::UDiv, bv, p);
        let out = m.select(b, h, p, zero);
        m.call(b, writes, vec![one, out]);
        m.terminate(b, Term::Ret);
        m.optimise(EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3);
        let summed = first_operand(&m, b, |op| match *op {
            Op::Bin(Bin::Add, l, _) => Some(l),
            _ => None,
        });
        assert_eq!(summed, s, "the sum still reads the select");
        assert_eq!(selects(&m, b), 2);
        m.write();
    }

    /// EXEC_SSA_V3 with [`DEAD`] and [`REUSE`]: an unread division `d = bv / p` (`p =
    /// select(h, a, old) + 1`, read otherwise under `h`) dominating a guarded `L = bv / (a + 1)`
    /// keeps its divisor: rewritten to `a + 1`, the next round's reuse would give `L` the
    /// division `d`, run in every lane, dividing by 0 where `a + 1` is 0 outside `h`.
    #[test]
    fn exec_ssa_v3_does_not_hoist_a_guarded_division() {
        let V3 { mut m, b, writes, a, old, bv, h, .. } = v3_kit();
        let (zero, one) = (m.i32(0), m.i32(1));
        let s = m.select(b, h, a, old);
        let p = m.bin(b, Bin::Add, s, one);
        let _unread = m.bin(b, Bin::UDiv, bv, p);
        let out = m.select(b, h, p, zero);
        m.call(b, writes, vec![zero, out]);
        let next = m.new_block();
        m.terminate(b, Term::Br(next));
        let q = m.bin(next, Bin::Add, a, one);
        let l = m.bin(next, Bin::UDiv, bv, q);
        let guarded = m.select(next, h, l, zero);
        m.call(next, writes, vec![one, guarded]);
        m.terminate(next, Term::Ret);
        m.optimise(DEFAULT | EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3);
        let by_a_plus_one = |m: &Module, blk: usize| {
            m.blocks[blk].body.iter().any(|&i| match m.insts[i as usize].op {
                Op::Bin(Bin::UDiv, _, V::Inst(r)) => {
                    matches!(m.insts[r as usize].op, Op::Bin(Bin::Add, x, _) if x == a)
                }
                _ => false,
            })
        };
        assert!(!by_a_plus_one(&m, b), "no division by `a + 1` in the entry block");
        assert!(by_a_plus_one(&m, next), "the guarded division stays where it was");
        m.write();
    }

    #[test]
    fn conjunctions_of_conditions_share_the_terms_they_start_with() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let cond = |m: &mut Module, k: V| {
            let v = m.call(b, reads, vec![k, k]);
            m.cmp(b, pred::NE, v, zero)
        };
        // the enclosing branches' conditions, made first
        let (a, c1, c2) = (cond(&mut m, zero), cond(&mut m, one), cond(&mut m, two));
        // two lanes' own conditions, each ANDed with them innermost first, the last as a select
        let (x, y) = (m.cmp(b, pred::NE, c2, c1), m.cmp(b, pred::NE, a, c2));
        let no = m.bool(false);
        for own in [x, y] {
            let inner = m.bin(b, Bin::And, c2, own);
            let mid = m.select(b, c1, inner, no);
            let all = m.bin(b, Bin::And, a, mid);
            let value = m.select(b, all, one, zero);
            m.call(b, writes, vec![value, two]);
        }
        m.terminate(b, Term::Ret);
        let count = |m: &Module, select: bool| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&i| match m.insts[i as usize].op {
                    Op::Bin(Bin::And, ..) => !select,
                    Op::Select(..) => select,
                    _ => false,
                })
                .count()
        };
        assert_eq!((count(&m, false), count(&m, true)), (4, 4));
        m.optimise(CHAINS | REUSE | DEAD);
        // a & c1 & c2 once, and one `and` with each own condition
        assert_eq!(count(&m, false), 4, "(a & c1) & c2, then & x and & y");
        assert_eq!(count(&m, true), 2, "the stored values");
        let again = count(&m, false);
        m.optimise(CHAINS | REUSE | DEAD);
        assert_eq!(count(&m, false), again, "a chain in order is left as it is");
        m.write();
    }

    fn freq_input(m: &mut Module, b: usize, index: u32) -> V {
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t, i32t]);
        let read = m.function("dx.op.loadInput.i32", ty, Some(Attr::ReadNone), false);
        let index = m.i32(index);
        let zero = m.i32(0);
        let v = m.call(b, read, vec![index, zero]);
        m.cmp(b, pred::NE, v, zero)
    }

    fn freq_chain(m: &mut Module, b: usize, head: V, tail: &[V]) -> V {
        tail.iter().fold(head, |acc, &v| m.bin(b, Bin::And, acc, v))
    }

    /// [`CHAINS`] over several blocks numbers the instructions it makes in block order: later
    /// passes order values by their numbers (the spill colouring, the schedule's saves), so
    /// the numbers must not follow a hash table's order.
    #[test]
    fn chains_number_the_instructions_they_make_in_block_order() {
        let Kit { mut m, b, writes, .. } = kit();
        let i32t = m.int(32);
        let mut blocks = vec![b];
        blocks.extend((1..12).map(|_| m.new_block()));
        for (k, &at) in blocks.iter().enumerate() {
            // three conditions, ANDed last first: out of the order of their definitions
            let c: Vec<V> = (0..3).map(|i| freq_input(&mut m, at, (3 * k + i) as u32)).collect();
            let inner = m.bin(at, Bin::And, c[2], c[1]);
            let all = m.bin(at, Bin::And, inner, c[0]);
            let value = m.cast(at, Cast::ZExt, all, i32t);
            let index = m.i32(k as u32);
            m.call(at, writes, vec![index, value]);
            match blocks.get(k + 1) {
                Some(&next) => m.terminate(at, Term::Br(next)),
                None => m.terminate(at, Term::Ret),
            }
        }
        let before = m.insts.len() as u32;
        assert!(m.chains());
        let made: Vec<Vec<u32>> = blocks
            .iter()
            .map(|&at| m.blocks[at].body.iter().copied().filter(|&i| i >= before).collect())
            .collect();
        assert!(made.iter().all(|new| !new.is_empty()), "a chain rewritten in every block");
        assert!(made.windows(2).all(|w| w[0].iter().max() < w[1].iter().min()), "{made:?}");
    }

    fn freq_fixture(heads: u32, tails: u32) -> Module {
        let Kit { mut m, b, writes, .. } = kit();
        // Head definitions precede the shared tail definitions, as in the large wave64 kernels.
        let head: Vec<_> = (0..heads).map(|i| freq_input(&mut m, b, i)).collect();
        let tail: Vec<_> = (heads..heads + tails).map(|i| freq_input(&mut m, b, i)).collect();
        let i32t = m.int(32);
        for (i, h) in head.into_iter().enumerate() {
            let result = freq_chain(&mut m, b, h, &tail);
            let result = m.cast(b, Cast::ZExt, result, i32t);
            let at = m.i32(i as u32);
            m.call(b, writes, vec![at, result]);
        }
        m.terminate(b, Term::Ret);
        m
    }

    fn freq_and_count(m: &Module) -> usize {
        m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| {
            matches!(m.insts[i as usize].op, Op::Bin(Bin::And, ..))
                && m.int_bits(m.insts[i as usize].ty) == Some(1)
        }).count()
    }

    #[test]
    fn frequency_ordered_chains_share_diverging_heads_and_common_tails() {
        let passes = CHAINS | REUSE | DEAD;
        let (mut off, mut on) = (freq_fixture(32, 8), freq_fixture(32, 8));
        off.optimise(passes);
        on.optimise(passes | CHAINS_FREQ);
        assert_eq!(freq_and_count(&off), 32 * 8);
        assert_eq!(freq_and_count(&on), 7 + 32, "one common tail, one AND per head");
        let mut again = freq_fixture(32, 8);
        again.optimise(passes | CHAINS_FREQ);
        assert_eq!(on.write(), again.write(), "deterministic order and IDs");
        on.optimise(passes | CHAINS_FREQ);
        assert_eq!(freq_and_count(&on), 39, "stable on a second optimisation");
        // The modifier alone is inert, and the original CHAINS still gives definition order.
        let mut no_chains = freq_fixture(32, 8);
        no_chains.optimise(REUSE | DEAD | CHAINS_FREQ);
        assert_eq!(off.write(), no_chains.write());
    }

    #[test]
    fn frequency_ordered_chains_reject_expanding_shared_conjunctions() {
        let Kit { mut m, b, writes, .. } = kit();
        let width = 100u32;
        let a_inputs: Vec<_> = (0..width).map(|i| freq_input(&mut m, b, i)).collect();
        let b_inputs: Vec<_> = (width..2 * width).map(|i| freq_input(&mut m, b, i)).collect();
        let c_inputs: Vec<_> = (2 * width..3 * width).map(|i| freq_input(&mut m, b, i)).collect();
        let shared_a = freq_chain(&mut m, b, a_inputs[0], &a_inputs[1..]);
        let shared_b = freq_chain(&mut m, b, b_inputs[0], &b_inputs[1..]);
        let i32t = m.int(32);
        for (i, (head, term)) in b_inputs.into_iter().map(|v| (shared_a, v))
            .chain(c_inputs.into_iter().map(|v| (shared_b, v)))
            .enumerate()
        {
            let result = m.bin(b, Bin::And, head, term);
            let result = m.cast(b, Cast::ZExt, result, i32t);
            let at = m.i32(i as u32);
            m.call(b, writes, vec![at, result]);
        }
        m.terminate(b, Term::Ret);
        let before = freq_and_count(&m);
        assert_eq!(before, 398);
        let insts = m.insts.len();
        assert!(!m.chains_freq(), "frequent B inputs would split A's shared prefix");
        assert_eq!(m.insts.len(), insts, "rejected plans allocate no instructions");
        m.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        assert_eq!(freq_and_count(&m), before);
        assert_freq_ssa(&m);
        m.write();
    }

    #[test]
    fn frequency_ordered_chains_do_not_count_prefixes_retained_by_skipped_roots() {
        let Kit { mut m, b, writes, .. } = kit();
        let heads: Vec<_> = (0..3).map(|i| freq_input(&mut m, b, i)).collect();
        let tail: Vec<_> = (3..7).map(|i| freq_input(&mut m, b, i)).collect();
        let i32t = m.int(32);
        let zero = m.i32(0);
        for head in heads {
            let shared = freq_chain(&mut m, b, head, &tail[..3]);
            let result = m.bin(b, Bin::And, shared, tail[3]);
            let repeated = m.bin(b, Bin::And, shared, head);
            for v in [result, repeated] {
                let v = m.cast(b, Cast::ZExt, v, i32t);
                m.call(b, writes, vec![zero, v]);
            }
        }
        m.terminate(b, Term::Ret);
        assert_eq!(freq_and_count(&m), 15);
        assert!(!m.chains_freq(), "the repeated-operand chains keep the old prefixes live");
        m.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        assert_eq!(freq_and_count(&m), 15);
        assert_freq_ssa(&m);
    }

    #[test]
    fn frequency_ordered_chains_preserve_every_boolean_assignment() {
        let plain = freq_fixture(3, 4);
        let mut on = freq_fixture(3, 4);
        on.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        assert_eq!(freq_and_count(&on), 3 + 3);
        for bits in 0..(1 << 7) {
            let inputs: Vec<u32> = (0..7).map(|i| (bits >> i) & 1).collect();
            assert_eq!(run(&on, &inputs), run(&plain, &inputs), "assignment {bits:#09b}");
        }
    }

    // Check dominance for every use, including PHI operands on their incoming edge. The
    // interpreter alone cannot detect all bad uses of values carried around a loop.
    fn assert_freq_ssa(m: &Module) {
        let tree = m.dominator_tree();
        let mut born = vec![None; m.insts.len()];
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                assert!(born[p as usize].replace((b, 0)).is_none());
            }
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                assert!(born[i as usize].replace((b, k + 1)).is_none());
            }
        }
        let check = |v: V, b: usize, pos: usize| {
            if let V::Inst(i) = v {
                let (def, at) = born[i as usize].expect("operand has a definition");
                assert!(dominates(&tree.idom, def, b), "{v:?} in {def} does not dominate {b}");
                assert!(def != b || at < pos, "{v:?} is used before its definition");
            }
        };
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("PHI") };
                for &(v, from) in incoming {
                    assert!(tree.preds[b].contains(&from));
                    check(v, from, usize::MAX);
                }
            }
            for (k, &i) in m.blocks[b].body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| check(v, b, k + 1));
            }
            if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
                check(c, b, usize::MAX);
            }
        }
    }

    #[test]
    fn frequency_ordered_chains_respect_diamond_and_loop_dominance() {
        let build = || {
            let Kit { mut m, b, writes, .. } = kit();
            let (left, right, join, head, exit) = (
                m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block(),
            );
            let choose = freq_input(&mut m, b, 0);
            let tail: Vec<_> = (1..5).map(|i| freq_input(&mut m, b, i)).collect();
            m.terminate(b, Term::CondBr(choose, left, right));
            let mut incoming = Vec::new();
            for (arm, input) in [(left, 5), (right, 6)] {
                let own = freq_input(&mut m, arm, input);
                let result = freq_chain(&mut m, arm, own, &tail);
                incoming.push((result, arm));
                m.terminate(arm, Term::Br(join));
            }
            let i1 = m.int(1);
            let merged = m.phi(join, i1);
            m.set_phi(merged, incoming);
            m.terminate(join, Term::Br(head));
            let i32t = m.int(32);
            let state = m.phi(head, i1);
            let count = m.phi(head, i32t);
            let result = freq_chain(&mut m, head, state, &tail);
            let zero = m.i32(0);
            let one = m.i32(1);
            let two = m.i32(2);
            let next = m.bin(head, Bin::Add, count, one);
            let more = m.cmp(head, pred::IULT, next, two);
            m.set_phi(state, vec![(merged, join), (result, head)]);
            m.set_phi(count, vec![(zero, join), (next, head)]);
            m.terminate(head, Term::CondBr(more, head, exit));
            let value = m.cast(exit, Cast::ZExt, result, i32t);
            m.call(exit, writes, vec![zero, value]);
            m.terminate(exit, Term::Ret);
            m
        };
        let plain = build();
        let mut on = build();
        on.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        assert_freq_ssa(&on);
        assert_eq!(freq_and_count(&on), 12, "sibling and loop chains stay in their own blocks");
        for bits in 0..(1 << 7) {
            let inputs: Vec<u32> = (0..7).map(|i| (bits >> i) & 1).collect();
            assert_eq!(run(&on, &inputs), run(&plain, &inputs), "assignment {bits:#09b}");
        }
        on.write();
    }

    #[test]
    fn frequency_ordered_chains_reuse_a_prefix_only_where_it_already_dominates() {
        let Kit { mut m, b, writes, .. } = kit();
        let first = freq_input(&mut m, b, 0);
        let tail: Vec<_> = (1..5).map(|i| freq_input(&mut m, b, i)).collect();
        let first = freq_chain(&mut m, b, first, &tail);
        let i32t = m.int(32);
        let first = m.cast(b, Cast::ZExt, first, i32t);
        let zero = m.i32(0);
        m.call(b, writes, vec![zero, first]);
        let child = m.new_block();
        m.terminate(b, Term::Br(child));
        let second = freq_input(&mut m, child, 5);
        let second = freq_chain(&mut m, child, second, &tail);
        let second = m.cast(child, Cast::ZExt, second, i32t);
        m.call(child, writes, vec![zero, second]);
        m.terminate(child, Term::Ret);
        m.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        assert_freq_ssa(&m);
        assert_eq!(freq_and_count(&m), 5, "the second root reuses the first root's tail");
        let ands = |block: usize| m.blocks[block].body.iter().filter(|&&i| {
            matches!(m.insts[i as usize].op, Op::Bin(Bin::And, ..))
        }).count();
        assert_eq!((ands(b), ands(child)), (4, 1));
        m.write();
    }

    #[test]
    fn frequency_ordered_chains_keep_guarded_arms_and_other_bitwise_ops_opaque() {
        let Kit { mut m, b, writes, .. } = kit();
        let guard = freq_input(&mut m, b, 0);
        let i1 = m.int(1);
        let undefined = m.undef(i1);
        let no = m.bool(false);
        let guarded = m.select(b, guard, undefined, no);
        let a = freq_input(&mut m, b, 1);
        let c = freq_input(&mut m, b, 2);
        let either = m.bin(b, Bin::Or, a, c);
        let chain = freq_chain(&mut m, b, guarded, &[either, a, c]);
        let i32t = m.int(32);
        let result = m.cast(b, Cast::ZExt, chain, i32t);
        let zero = m.i32(0);
        m.call(b, writes, vec![zero, result]);
        m.terminate(b, Term::Ret);
        m.optimise(CHAINS | CHAINS_FREQ | REUSE | DEAD);
        for v in [guarded, either] {
            let V::Inst(i) = v else { unreachable!() };
            assert!(m.blocks[b].body.contains(&i));
        }
        assert_freq_ssa(&m);
        m.write();
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                EXT_FOLD,
                REUSE,
                FACTS,
                LOADS,
                MEM_FWD,
                LICM,
                SPEC_LICM,
                LICM | SPEC_LICM,
                BARRIERS,
                FOLD | FACTS,
                FOLD | EXT_FOLD | FACTS,
                LOADS | MEM_FWD | LICM | BARRIERS | SPEC_LICM,
                FOLD | EXT_FOLD | REUSE | DEAD,
                GUARDS,
                GUARDS | FOLD | DEAD,
                EXEC_SSA,
                EXEC_SSA | FOLD | DEAD,
                DEFAULT | EXEC_SSA,
                EXEC_SSA | EXEC_SSA_V2,
                EXEC_SSA | EXEC_SSA_V2 | FOLD | DEAD,
                DEFAULT | EXEC_SSA | EXEC_SSA_V2,
                ALL | EXEC_SSA_V2,
                EXEC_SSA | EXEC_SSA_V3,
                EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3 | FOLD | DEAD,
                DEFAULT | EXEC_SSA | EXEC_SSA_V2 | EXEC_SSA_V3,
                ALL | EXEC_SSA_V2 | EXEC_SSA_V3,
                CHAINS,
                CHAINS | REUSE | FOLD | DEAD,
                CHAINS | CHAINS_FREQ | REUSE | FOLD | DEAD,
                DEFAULT,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    /// [`SPILL_SHRINK`], forced past its gate, leaves what random programs store (alone, after
    /// the default passes, and with every pass), and finds operations to move in them.
    #[test]
    fn spill_shrink_leaves_what_random_programs_store() {
        let mut changed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..4u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| {
                            (seed as u32 ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5) ^ (i << 28)
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            for passes in [
                SPILL_SHRINK,
                SPILL_SHRINK | DEAD,
                DEFAULT | SPILL_SHRINK,
                ALL | EXEC_SSA_V2 | SPILL_SHRINK,
            ] {
                let mut m = random_program(seed);
                super::spill_shrink::with_gate(0, || m.optimise(passes));
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                let moved = m.blocks.iter().zip(&plain.blocks).any(|(a, b)| a.body != b.body);
                if passes == SPILL_SHRINK && moved {
                    changed += 1;
                }
                m.write();
            }
        }
        assert!(changed > 0, "the pass moved nothing in 400 programs");
    }

    /// Two bursts of constant-offset arithmetic separated by a large load batch. The
    /// first burst must stay put, and reads of each value in the second burst must use
    /// a copy. The interpreter checks the exact store trace for varied 32-bit inputs.
    #[test]
    fn local_remat_splits_a_hot_block_and_preserves_store_bits() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let int = m.int(32);
        let ty = m.func_ty(int, vec![int, int]);
        m.ptr(ty);
        let input = m.function("dx.op.loadInput.i32", ty, Some(Attr::ReadNone), false);
        let zero = m.i32(0);
        let x = m.call(b, input, vec![zero, zero]);
        let mut values = Vec::new();
        for n in 0..64 {
            let k = m.i32(0x9e37_79b9u32.wrapping_mul(n + 1));
            let v = m.bin(b, Bin::Xor, x, k);
            m.call(b, writes, vec![zero, v]);
            values.push(v);
        }
        let other: Vec<_> = (0..140).map(|n| {
            let k = m.i32(n);
            m.call(b, reads, vec![zero, k])
        }).collect();
        for &v in &other {
            m.call(b, writes, vec![zero, v]);
        }
        for &v in &values {
            m.call(b, writes, vec![zero, v]);
        }
        m.call(b, writes, vec![zero, x]);
        m.terminate(b, Term::Ret);
        let before = m.max_live();
        let original = m.blocks[b].body.len();
        let mut inputs = vec![0, 1, 0x8000_0000, 0xffff_ffff, 0x7fc0_0001, 0x1234_abcd];
        inputs.extend((0..64u32).map(|n| n.wrapping_mul(0x9e37_79b9).rotate_left(n % 32)));
        let expected: Vec<_> = inputs.iter().map(|&x| run(&m, &[x])).collect();
        m.optimise(LOCAL_REMAT);
        assert!(before >= 200, "fixture pressure {before}");
        assert!(before - m.max_live() >= 60, "{before} -> {}", m.max_live());
        assert_eq!(m.blocks[b].body.len(), original + 64);
        for (&x, want) in inputs.iter().zip(&expected) {
            assert_eq!(&run(&m, &[x]), want, "input {x:#x}");
        }
        m.write();
    }

    #[test]
    fn extended_fold_algebraic_bitwise_shifts_and_strength_reduction() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (k0, k1, k2, k3, k4, k5, k6, k8, k16, k20, k32) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(8),
            m.i32(16),
            m.i32(20),
            m.i32(32),
        );
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);

        // x - x => 0, x ^ x => 0, (x ^ c) ^ c => x
        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, x, x);
        let xc = m.bin(b, Bin::Xor, x, k5);
        let xcc = m.bin(b, Bin::Xor, xc, k5);
        // (x + c1) + c2 => x + (c1 + c2), (x + c) - c => x, (x - c1) - c2 => x - (c1 + c2)
        let add1 = m.bin(b, Bin::Add, x, k3);
        let add2 = m.bin(b, Bin::Add, add1, k4);
        let add_cancel = m.bin(b, Bin::Sub, add1, k3);
        let sub1 = m.bin(b, Bin::Sub, x, k3);
        let sub2 = m.bin(b, Bin::Sub, sub1, k4);
        let wrap_hi = m.i32(u32::MAX);
        let wrap1 = m.bin(b, Bin::Add, x, wrap_hi);
        let wrap_zero = m.bin(b, Bin::Add, wrap1, k1);
        // (x & c1) & c2 => x & (c1 & c2), (x | c1) | c2 => x | (c1 | c2)
        let m0f = m.i32(0x0F);
        let m3c = m.i32(0x3C);
        let and1 = m.bin(b, Bin::And, x, m0f);
        let and2 = m.bin(b, Bin::And, and1, m3c);
        let or1 = m.bin(b, Bin::Or, x, m0f);
        let or2 = m.bin(b, Bin::Or, or1, m3c);
        // Shifts: (x << 3) << 4 => x << 7, (x >>u 5) >>u 6 => x >>u 11, (x << 20) << 20 => 0
        let shl1 = m.bin(b, Bin::Shl, x, k3);
        let shl2 = m.bin(b, Bin::Shl, shl1, k4);
        let lshr1 = m.bin(b, Bin::LShr, x, k5);
        let lshr2 = m.bin(b, Bin::LShr, lshr1, k6);
        let shl_ov1 = m.bin(b, Bin::Shl, x, k20);
        let shl_ov2 = m.bin(b, Bin::Shl, shl_ov1, k20);
        // Negative control: shift by >= 32 must NOT fold.
        let bad_sh = m.bin(b, Bin::Shl, x, k32);
        let bad_sh2 = m.bin(b, Bin::Shl, bad_sh, k1);
        // Strength reduction: x * 8 => x << 3, x /u 8 => x >>u 3, x %u 16 => x & 15, x %u 1 => 0
        let mul_p2 = m.bin(b, Bin::Mul, x, k8);
        let udiv_p2 = m.bin(b, Bin::UDiv, x, k8);
        let urem_p2 = m.bin(b, Bin::URem, x, k16);
        let urem_1 = m.bin(b, Bin::URem, x, k1);
        // Negative controls: x * 6, x /s 8, x /u 0, x %u 0 must stay as written.
        let mul_6 = m.bin(b, Bin::Mul, y, k6);
        let sdiv_8 = m.bin(b, Bin::SDiv, y, k8);
        let udiv_0 = m.bin(b, Bin::UDiv, y, k0);
        let urem_0 = m.bin(b, Bin::URem, y, k0);

        for (p, q) in [
            (sub_self, xor_self),
            (xcc, add_cancel),
            (add2, sub2),
            (wrap_zero, and2),
            (or2, shl2),
            (lshr2, shl_ov2),
            (bad_sh2, mul_p2),
            (udiv_p2, urem_p2),
            (urem_1, mul_6),
            (sdiv_8, udiv_0),
            (urem_0, k0),
        ] {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | EXT_FOLD | DEAD);

        let st = stores(&m, b);
        assert_eq!(st[0], [k0, k0], "x - x and x ^ x fold to 0");
        assert_eq!(st[1], [x, x], "(x ^ c) ^ c and (x + c) - c fold to x");
        assert_eq!(st[3][0], x, "(x + 0xFFFF_FFFF) + 1 wraps to x");
        assert_eq!(st[5][1], k0, "(x << 20) << 20 folds to 0");
        assert_eq!(st[8][0], k0, "x %u 1 folds to 0");

        let k7 = m.i32(7);
        let k11 = m.i32(11);
        let k15 = m.i32(15);
        let k0c = m.i32(0x0C);
        let k3f = m.i32(0x3F);
        let inst_op = |v: V| match v {
            V::Inst(id) => m.insts[id as usize].op.clone(),
            other => panic!("expected inst, got {other:?}"),
        };
        assert!(matches!(inst_op(st[2][0]), Op::Bin(Bin::Add, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[2][1]), Op::Bin(Bin::Sub, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[3][1]), Op::Bin(Bin::And, a, c) if a == x && c == k0c));
        assert!(matches!(inst_op(st[4][0]), Op::Bin(Bin::Or, a, c) if a == x && c == k3f));
        assert!(matches!(inst_op(st[4][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[5][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k11));
        assert!(matches!(inst_op(st[6][0]), Op::Bin(Bin::Shl, a, c) if a == bad_sh && c == k1));
        assert!(matches!(inst_op(st[6][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][1]), Op::Bin(Bin::And, a, c) if a == x && c == k15));
        assert!(matches!(inst_op(st[8][1]), Op::Bin(Bin::Mul, a, c) if a == y && c == k6));
        assert!(matches!(inst_op(st[9][0]), Op::Bin(Bin::SDiv, a, c) if a == y && c == k8));
        assert!(matches!(inst_op(st[9][1]), Op::Bin(Bin::UDiv, a, c) if a == y && c == k0));
        assert!(matches!(inst_op(st[10][0]), Op::Bin(Bin::URem, a, c) if a == y && c == k0));
        m.write();
    }

    #[test]
    fn compare_select_zext_fold_and_nan_safety() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (k0, k1, k2, k10, k20, k30) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(10),
            m.i32(20),
            m.i32(30),
        );
        let (t, f) = (m.bool(true), m.bool(false));
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);
        let xf = m.cast(b, Cast::Bitcast, x, f32t);
        let yf = m.cast(b, Cast::Bitcast, y, f32t);

        // xor(icmp(IULT, x, y), true) => icmp(IUGE, x, y)
        let ic = m.cmp(b, pred::IULT, x, y);
        let nic = m.bin(b, Bin::Xor, ic, t);
        // Canonical REUSE: `icmp(IULE, y, x)` equals `icmp(IUGE, x, y)`.
        let mir_ic = m.cmp(b, pred::IULE, y, x);
        // xor(fcmp(OLT, xf, yf), true) => fcmp(UGE, xf, yf)
        let fc = m.cmp(b, pred::OLT, xf, yf);
        let nfc = m.bin(b, Bin::Xor, fc, t);
        // Canonical float REUSE: `fcmp(ULE, yf, xf)` equals `fcmp(UGE, xf, yf)`.
        let mir_fc = m.cmp(b, pred::ULE, yf, xf);
        // Negative control (AMD driver): xor(fcmp(UEQ, xf, yf), true) MUST NOT become fcmp(ONE).
        let ueq = m.cmp(b, pred::UEQ, xf, yf);
        let nueq = m.bin(b, Bin::Xor, ueq, t);
        // Negative control (NaN): fcmp(OEQ, xf, xf) MUST NOT fold to true.
        let nan_eq = m.cmp(b, pred::OEQ, xf, xf);
        let nan_une = m.cmp(b, pred::UNE, xf, xf);

        // select(xor(opaque_bool, true), x, y) => select(opaque_bool, y, x)
        let i1t = m.int(1);
        let opaque_b = m.cast(b, Cast::Trunc, x, i1t);
        let not_opaque = m.bin(b, Bin::Xor, opaque_b, t);
        let sel_flip = m.select(b, not_opaque, x, y);
        // Boolean selects on well-defined values:
        let c2 = m.cmp(b, pred::EQ, x, k10);
        let b2 = m.cmp(b, pred::EQ, y, k20);
        let sel_or = m.select(b, c2, t, b2);
        let sel_and = m.select(b, c2, b2, f);
        let sel_not = m.select(b, c2, f, t);
        // icmp (select(c, k10, k20), k)
        let sel_k = m.select(b, c2, k10, k20);
        let eq_10 = m.cmp(b, pred::EQ, sel_k, k10);
        let eq_20 = m.cmp(b, pred::EQ, sel_k, k20);
        let eq_30 = m.cmp(b, pred::EQ, sel_k, k30);
        // icmp (zext i1 c2, 0/1) & and(zext i1 c2, 1/2)
        let z = m.cast(b, Cast::ZExt, c2, i32t);
        let z_eq0 = m.cmp(b, pred::EQ, z, k0);
        let z_eq1 = m.cmp(b, pred::EQ, z, k1);
        let z_ne1 = m.cmp(b, pred::NE, k1, z);
        let z_and1 = m.bin(b, Bin::And, z, k1);
        let z_and2 = m.bin(b, Bin::And, z, k2);

        let w = |m: &mut Module, v: V| m.cast(b, Cast::ZExt, v, i32t);
        let vals = [
            (w(&mut m, nic), w(&mut m, mir_ic)),
            (w(&mut m, nfc), w(&mut m, mir_fc)),
            (w(&mut m, nueq), w(&mut m, nan_eq)),
            (w(&mut m, nan_une), sel_flip),
            (w(&mut m, sel_or), w(&mut m, sel_and)),
            (w(&mut m, sel_not), w(&mut m, eq_10)),
            (w(&mut m, eq_20), w(&mut m, eq_30)),
            (w(&mut m, z_eq0), w(&mut m, z_eq1)),
            (w(&mut m, z_ne1), z_and1),
            (z_and2, k0),
        ];
        for (p, q) in vals {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | EXT_FOLD | REUSE | DEAD);

        let st = stores(&m, b);
        assert_eq!(st[0][0], st[0][1], "icmp IUGE(x,y) merges with IULE(y,x)");
        assert_eq!(st[1][0], st[1][1], "fcmp UGE(xf,yf) merges with ULE(yf,xf)");
        for &id in &m.blocks[b].body {
            if let Op::Cmp(p, _, _) = m.insts[id as usize].op {
                assert_ne!(p, pred::ONE, "must never emit fcmp ONE (AMD driver bug)");
            }
        }
        assert!(matches!(st[2][1], V::Inst(_)), "fcmp OEQ(xf, xf) must stay");
        assert!(matches!(st[3][0], V::Inst(_)), "fcmp UNE(xf, xf) must stay");
        let V::Inst(sf) = st[3][1] else { panic!() };
        assert!(
            matches!(m.insts[sf as usize].op, Op::Select(c, a, z) if (c, a, z) == (opaque_b, y, x))
        );
        let unwrap_zext = |v: V| match v {
            V::Inst(id) => match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, inner) => inner,
                _ => panic!("expected zext, got {:?}", m.insts[id as usize].op),
            },
            _ => panic!("expected inst, got {v:?}"),
        };
        let V::Inst(or_id) = unwrap_zext(st[4][0]) else { panic!() };
        assert!(matches!(m.insts[or_id as usize].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c2, b2)));
        let V::Inst(and_id) = unwrap_zext(st[4][1]) else { panic!() };
        assert!(matches!(m.insts[and_id as usize].op, Op::Bin(Bin::And, a, b) if (a, b) == (c2, b2)));
        let V::Inst(not_id) = unwrap_zext(st[5][0]) else { panic!() };
        assert!(matches!(m.insts[not_id as usize].op, Op::Cmp(pred::NE, a, k) if (a, k) == (x, k10)));
        assert_eq!(unwrap_zext(st[5][1]), c2, "eq(select(c2,10,20),10) => c2");
        assert_eq!(unwrap_zext(st[6][0]), V::Inst(not_id), "eq(select(c2,10,20),20) => !c2");
        assert_eq!(st[6][1], k0, "eq(select(c2,10,20),30) => false");
        assert_eq!(unwrap_zext(st[7][0]), V::Inst(not_id), "eq(zext c2, 0) => !c2");
        assert_eq!(unwrap_zext(st[7][1]), c2, "eq(zext c2, 1) => c2");
        assert_eq!(unwrap_zext(st[8][0]), V::Inst(not_id), "ne(1, zext c2) => !c2");
        assert_eq!(st[8][1], z, "and(zext c2, 1) => zext c2");
        assert_eq!(st[9][0], k0, "and(zext c2, 2) => 0");
        m.write();
    }

    #[test]
    fn default_63_leaves_ext_fold_off() {
        let build = || {
            let Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let (k1, k2, k8, k10) = (m.i32(1), m.i32(2), m.i32(8), m.i32(10));
            let t = m.bool(true);
            let x = m.call(b, reads, vec![k1, k1]);
            let y = m.call(b, reads, vec![k2, k2]);
            let mul8 = m.bin(b, Bin::Mul, x, k8);
            let sub_self = m.bin(b, Bin::Sub, x, x);
            let c1 = m.cmp(b, pred::EQ, x, k10);
            let c2 = m.cmp(b, pred::EQ, y, k10);
            let sel = m.select(b, c1, t, c2);
            let sel_i32 = m.cast(b, Cast::ZExt, sel, i32t);
            m.call(b, writes, vec![mul8, sub_self]);
            m.call(b, writes, vec![sel_i32, k1]);
            m.terminate(b, Term::Ret);
            m
        };
        assert_eq!(DEFAULT & EXT_FOLD, 0);
        let mut base = build();
        base.optimise(DEFAULT);
        let st_base = stores(&base, 0);
        let op_of = |m: &Module, v: V| match v {
            V::Inst(id) => m.insts[id as usize].op.clone(),
            other => panic!("expected inst, got {other:?}"),
        };
        assert!(matches!(op_of(&base, st_base[0][0]), Op::Bin(Bin::Mul, ..)));
        assert!(matches!(op_of(&base, st_base[0][1]), Op::Bin(Bin::Sub, ..)));
        let Op::Cast(Cast::ZExt, V::Inst(sel_id)) = op_of(&base, st_base[1][0]) else {
            panic!("expected zext");
        };
        assert!(matches!(base.insts[sel_id as usize].op, Op::Select(..)));

        let mut ext = build();
        ext.optimise(DEFAULT | EXT_FOLD);
        let st_ext = stores(&ext, 0);
        assert!(matches!(op_of(&ext, st_ext[0][0]), Op::Bin(Bin::Shl, ..)));
        assert_eq!(st_ext[0][1], ext.i32(0));
        let Op::Cast(Cast::ZExt, V::Inst(or_id)) = op_of(&ext, st_ext[1][0]) else {
            panic!("expected zext");
        };
        assert!(matches!(ext.insts[or_id as usize].op, Op::Bin(Bin::Or, ..)));
    }

    #[test]
    fn fcmp_opposite_matches_ieee754_for_all_predicates_including_nans() {
        let samples = [
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            1.0f32.to_bits(),
            (-2.5f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NAN.to_bits(),
            0x7F80_0001u32, // sNaN
        ];
        for p in 0..=15u8 {
            let build = || {
                let mut k = kit();
                let (i32t, f32t) = (k.m.int(32), k.m.float());
                let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
                let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
                let (k0, k1) = (k.m.i32(0), k.m.i32(1));
                let a = k.m.call(k.b, inp, vec![k0, k0]);
                let b = k.m.call(k.b, inp, vec![k1, k0]);
                let af = k.m.cast(k.b, Cast::Bitcast, a, f32t);
                let bf = k.m.cast(k.b, Cast::Bitcast, b, f32t);
                let c = k.m.cmp(k.b, p, af, bf);
                let yes = k.m.bool(true);
                let nc = k.m.bin(k.b, Bin::Xor, c, yes);
                let z = k.m.cast(k.b, Cast::ZExt, nc, i32t);
                k.m.call(k.b, k.writes, vec![k0, z]);
                k.m.terminate(k.b, Term::Ret);
                k.m
            };
            let plain = build();
            let mut opt = build();
            opt.optimise(FOLD | EXT_FOLD | REUSE | DEAD);
            for &x in &samples {
                for &y in &samples {
                    assert_eq!(
                        run(&opt, &[x, y]),
                        run(&plain, &[x, y]),
                        "pred {p}, x={x:#x}, y={y:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            ..
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false, `x >=u y` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | EXT_FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn local_and_shared_memory_forwarding_non_aliasing_and_dse() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let arr = k.m.array(4, i32t);
        let priv_a = k.m.global("priv_a", arr, 0);
        let priv_b = k.m.global("priv_b", arr, 0);
        let lds = k.m.global("lds", arr, 3);
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let (k0, k1, k2, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(9), k.m.i32(80));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let dyn_idx = k.m.call(k.b, k.reads, vec![k2, k2]);

        // 1) Dead overwritten store on priv_a[0] before any read, plus non-aliasing
        // forwarding across priv_b store, LDS store, UAV bufferStore, and dx.op.barrier.
        let pa0 = k.m.element(k.b, priv_a, k0);
        let pa1 = k.m.element(k.b, priv_a, k1);
        let pb0 = k.m.element(k.b, priv_b, k0);
        let lds0 = k.m.element(k.b, lds, k0);
        let lds1 = k.m.element(k.b, lds, k1);
        k.m.store(k.b, pa0, v1); // dead: overwritten below
        k.m.store(k.b, pa1, v2);
        k.m.store(k.b, pa0, v2); // overwrites pa0 -> keeps this, drops first
        k.m.store(k.b, pb0, v1); // unrelated private global
        k.m.store(k.b, lds0, v1); // unrelated LDS
        k.m.call(k.b, k.writes, vec![v1, v2]); // unrelated UAV bufferStore
        // LDS load of lds0 after store MUST NOT forward v1 (wave-ordered LDS
        // exchange without a barrier), but a second load across a non-aliasing
        // UAV store reuses the first load.
        let lds_read1 = k.m.load(k.b, lds0);
        k.m.call(k.b, k.writes, vec![v2, v1]); // unrelated UAV bufferStore
        let lds_read2 = k.m.load(k.b, lds0);
        // Barrier invalidates LDS, but MUST NOT invalidate priv_a.
        k.m.call(k.b, barrier, vec![k80, k9]);
        let pa0_after_bar = k.m.load(k.b, pa0); // forwards v2 across barrier
        let lds0_after_bar = k.m.load(k.b, lds0); // MUST NOT reuse across barrier
        // Dynamic-indexed store to priv_a invalidates priv_a[0] & priv_a[1],
        // but NOT priv_b[0].
        let pa_dyn = k.m.element(k.b, priv_a, dyn_idx);
        k.m.store(k.b, pa_dyn, v1);
        let pa0_after_dyn = k.m.load(k.b, pa0); // MUST NOT forward (invalidated)
        let pb0_after_dyn = k.m.load(k.b, pb0); // forwards v1 (different global)
        // LDS dead overwritten store with non-aliasing const load lds1 in between:
        k.m.store(k.b, lds0, v1); // dead: overwritten after non-aliasing load lds1
        let lds1_read = k.m.load(k.b, lds1);
        k.m.store(k.b, lds0, v2);
        // Negative control: dynamic LDS load between two LDS stores preserves earlier store.
        let lds_dyn = k.m.element(k.b, lds, dyn_idx);
        k.m.store(k.b, lds1, v1);
        let lds_dyn_read = k.m.load(k.b, lds_dyn);
        k.m.store(k.b, lds1, v2);

        k.m.call(k.b, k.writes, vec![lds_read1, lds_read2]);
        k.m.call(k.b, k.writes, vec![pa0_after_bar, lds0_after_bar]);
        k.m.call(k.b, k.writes, vec![pa0_after_dyn, pb0_after_dyn]);
        k.m.call(k.b, k.writes, vec![lds1_read, lds_dyn_read]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(MEM_FWD | DEAD);

        let st = stores(&k.m, k.b);
        assert_eq!(
            st[2],
            [lds_read1, lds_read1],
            "lds0 store MUST NOT forward to load, while load-to-load reuse survives UAV store"
        );
        assert_eq!(st[3][0], v2, "pa0 forwarded across barrier");
        assert_eq!(st[3][1], lds0_after_bar, "lds0 NOT reused across barrier");
        assert_eq!(st[4][0], pa0_after_dyn, "pa0 NOT forwarded across dynamic store to priv_a");
        assert_eq!(st[4][1], v1, "pb0 forwarded across dynamic store to priv_a");

        let count_stores_to = |ptr: V| -> usize {
            k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == ptr))
                .count()
        };
        assert_eq!(count_stores_to(pa0), 1, "first dead store to pa0 eliminated");
        assert_eq!(count_stores_to(lds0), 2, "pre-barrier lds0 kept; dead post-barrier lds0 dropped");
        assert_eq!(count_stores_to(lds1), 2, "intervening dynamic lds load preserves both lds1 stores");
        k.m.write();
    }

    #[test]
    fn shared_store_to_load_not_forwarded_wave_leader_election() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(8, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let lane = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bucket = k.m.call(k.b, k.reads, vec![k1, k1]);
        let v2 = k.m.call(k.b, k.reads, vec![k2, k2]);

        // Dynamic wave-ordered leader election: `lds[bucket] = lane; winner = lds[bucket]`.
        let lds_dyn = k.m.element(k.b, lds, bucket);
        k.m.store(k.b, lds_dyn, lane);
        let win_dyn = k.m.load(k.b, lds_dyn);
        let win_dyn_2 = k.m.load(k.b, lds_dyn);
        k.m.store(k.b, lds_dyn, v2);
        let after_dyn = k.m.load(k.b, lds_dyn);

        // Constant-slot wave-ordered leader election: `lds[0] = lane; winner = lds[0]`.
        let lds0 = k.m.element(k.b, lds, k0);
        let lds1 = k.m.element(k.b, lds, k1);
        k.m.store(k.b, lds0, lane);
        let win_c = k.m.load(k.b, lds0);
        k.m.store(k.b, lds1, v2); // non-aliasing const slot keeps win_c cached
        let win_c_2 = k.m.load(k.b, lds0);
        k.m.store(k.b, lds0, v2); // MUST invalidate win_c without forwarding v2
        let after_c = k.m.load(k.b, lds0);

        k.m.call(k.b, k.writes, vec![win_dyn, win_dyn_2]);
        k.m.call(k.b, k.writes, vec![after_dyn, win_c]);
        k.m.call(k.b, k.writes, vec![win_c_2, after_c]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(MEM_FWD | DEAD);

        let st = stores(&k.m, k.b);
        assert_eq!(st[0], [win_dyn, win_dyn], "dynamic LDS store not forwarded; load reused");
        assert_eq!(st[1][0], after_dyn, "dynamic LDS overwrite invalidates cached load and does not forward");
        assert_eq!(st[1][1], win_c, "const LDS store not forwarded");
        assert_eq!(st[2][0], win_c, "const LDS load reused across unrelated const LDS store");
        assert_eq!(st[2][1], after_c, "const LDS overwrite invalidates cached load and does not forward");

        let count_stores_to = |ptr: V| -> usize {
            k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == ptr))
                .count()
        };
        assert_eq!(count_stores_to(lds_dyn), 2, "observed dynamic LDS store must not be dropped");
        assert_eq!(count_stores_to(lds0), 2, "observed const LDS store must not be dropped");
        k.m.write();
    }

    #[test]
    fn escaped_private_global_and_loop_header_do_not_misforward() {
        // Escaped global passed to a call disables private-global forwarding.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(2, i32t);
        let p = k.m.global("esc", arr, 0);
        let ptr_ty = k.m.ptr(i32t);
        let cty = k.m.func_ty(i32t, vec![ptr_ty]);
        k.m.ptr(cty);
        let escape_fn = k.m.function("dx.op.unknownMutate", cty, Some(Attr::NoUnwind), false);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let p0 = k.m.element(k.b, p, k0);
        k.m.store(k.b, p0, k1);
        k.m.call(k.b, escape_fn, vec![p0]);
        let after = k.m.load(k.b, p0);
        k.m.call(k.b, k.writes, vec![after, k2]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(MEM_FWD | DEAD);
        assert_eq!(stores(&k.m, k.b), [[after, k2]], "escaped global must reload after call");
        k.m.write();

        // Loop header (2 preds) must NOT inherit preheader private global value across backedge.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(2, i32t);
        let priv_g = k.m.global("loop_priv", arr, 0);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let p0 = k.m.element(k.b, priv_g, k0);
        k.m.store(k.b, p0, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let cur = k.m.load(head, p0); // changes every iteration
        let inc = k.m.bin(head, Bin::Add, cur, k1);
        k.m.store(head, p0, inc);
        let next = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, head)]);
        let final_v = k.m.load(exit, p0);
        k.m.call(exit, k.writes, vec![final_v, k0]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert!(
            k.m.blocks[head]
                .body
                .iter()
                .any(|&id| matches!(k.m.insts[id as usize].op, Op::Load(_))),
            "load inside loop header must NOT be forwarded from preheader"
        );
        k.m.write();
    }

    #[test]
    fn ptr_path_aliasing_scalar_aggregate_signed_multidim_and_deep_gep() {
        // 1a-i: Scalar global `V::Global(g)` vs `gep ty, g, 0` MUST canonicalize to the same slot.
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let g = k.m.global("scalar_g", i32t, 0);
            let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let g_gep0 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, g, vec![k0]));
            k.m.store(k.b, g, v1);
            let read_via_gep = k.m.load(k.b, g_gep0); // must see v1
            k.m.store(k.b, g_gep0, v2);
            let read_via_global = k.m.load(k.b, g); // must see v2, NOT stale v1
            k.m.call(k.b, k.writes, vec![read_via_gep, read_via_global]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(MEM_FWD | DEAD);
            assert_eq!(
                stores(&k.m, k.b),
                [[v1, v2]],
                "scalar V::Global(g) and gep(i32, g, 0) must share canonical slot"
            );
            let mut k2m = kit();
            let i32t = k2m.m.int(32);
            let ptr_lds = k2m.m.ptr_in(i32t, 3);
            let sg = k2m.m.global("scalar_lds", i32t, 3);
            let (z0, z1) = (k2m.m.i32(0), k2m.m.i32(1));
            let a = k2m.m.call(k2m.b, k2m.reads, vec![z0, z0]);
            let b = k2m.m.call(k2m.b, k2m.reads, vec![z1, z1]);
            let sg_gep0 = k2m.m.push(k2m.b, ptr_lds, Op::Gep(i32t, sg, vec![z0]));
            k2m.m.store(k2m.b, sg, a);
            k2m.m.store(k2m.b, sg_gep0, b);
            let out = k2m.m.load(k2m.b, sg);
            let out2 = k2m.m.load(k2m.b, sg_gep0);
            k2m.m.call(k2m.b, k2m.writes, vec![out, out2]);
            k2m.m.terminate(k2m.b, Term::Ret);
            k2m.m.optimise(MEM_FWD | DEAD);
            assert_eq!(
                stores(&k2m.m, k2m.b),
                [[out, out]],
                "LDS scalar alias must NOT forward store b, but MUST reuse load out"
            );
            let rem_stores = k2m.m.blocks[k2m.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2m.m.insts[id as usize].op, Op::Store(..)))
                .count();
            assert_eq!(rem_stores, 1, "overwritten store via equivalent scalar GEP drops first");
            let _ = k2;
        }

        // 1a-ii: Whole-aggregate store/load vs field access MUST invalidate each other.
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let st_ty = k.m.named_struct("pair", vec![i32t, i32t]);
            let ptr_i32 = k.m.ptr(i32t);
            let g = k.m.global("agg_g", st_ty, 0);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let agg_k = k.m.aggregate(st_ty, &[k1, k1]);
            let f0 = k.m.push(k.b, ptr_i32, Op::Gep(st_ty, g, vec![k0, k0]));
            k.m.store(k.b, f0, v1);
            let whole = k.m.load(k.b, g);
            let whole_f0 = k.m.extract(k.b, whole, 0);
            k.m.store(k.b, f0, v2);
            k.m.store(k.b, g, agg_k);
            let f0_after_agg = k.m.load(k.b, f0);
            k.m.call(k.b, k.writes, vec![whole_f0, f0_after_agg]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(MEM_FWD | DEAD);
            assert_eq!(
                stores(&k.m, k.b),
                [[whole_f0, f0_after_agg]],
                "whole-aggregate store must invalidate field load (no stale v2)"
            );
            let f0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == f0))
                .count();
            assert_eq!(f0_stores, 2, "whole-aggregate load must preserve preceding field store");
        }

        // 1b: Signed negative GEP index (`gep i32, (gep [4 x i32], g, 0, 1), -1` == `[0]`,
        //     and OOB `gep i32, (gep [4 x i32], g, 0, 0), -1` falls back to Dynamic).
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let arr = k.m.array(4, i32t);
            let g = k.m.global("signed_g", arr, 0);
            let (k0, k1, km1) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let p0 = k.m.element(k.b, g, k0);
            let p1 = k.m.element(k.b, g, k1);
            let p1_m1 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p1, vec![km1]));
            let p0_m1 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p0, vec![km1]));

            k.m.store(k.b, p0, v1);
            k.m.store(k.b, p1_m1, v2);
            let after_inbounds = k.m.load(k.b, p0);

            k.m.store(k.b, p0, v1);
            let oob_rd = k.m.load(k.b, p0_m1);
            k.m.store(k.b, p0, v2);
            k.m.store(k.b, p0_m1, v1);
            let after_oob_st = k.m.load(k.b, p0);

            k.m.call(k.b, k.writes, vec![after_inbounds, oob_rd]);
            k.m.call(k.b, k.writes, vec![after_oob_st, k0]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(MEM_FWD | DEAD);
            let st = stores(&k.m, k.b);
            assert_eq!(st[0][0], v2, "gep(p1, -1) must alias p0 and forward v2");
            assert_eq!(st[1][0], after_oob_st, "OOB negative GEP store must invalidate p0");
            let p0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p0))
                .count();
            assert_eq!(p0_stores, 2, "OOB negative GEP load must preserve earlier p0 store");
        }

        // 1c: Multi-dimensional array flattening `gep i32, (gep [2 x [2 x i32]], g, 0, 0, 1), 1`
        //     aliases `gep g, 0, 1, 0` -> must fall back to Dynamic (no stale forward, no DSE).
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let inner = k.m.array(2, i32t);
            let outer = k.m.array(2, inner);
            let g = k.m.global("md_g", outer, 0);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let p10 = k.m.push(k.b, ptr_i32, Op::Gep(outer, g, vec![k0, k1, k0]));
            let p01 = k.m.push(k.b, ptr_i32, Op::Gep(outer, g, vec![k0, k0, k1]));
            let p01_flat = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p01, vec![k1]));

            k.m.store(k.b, p10, v1);
            let rd_flat = k.m.load(k.b, p01_flat);
            k.m.store(k.b, p10, v2);
            k.m.store(k.b, p01_flat, v1);
            let rd_p10 = k.m.load(k.b, p10);

            k.m.call(k.b, k.writes, vec![rd_flat, rd_p10]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(MEM_FWD | DEAD);
            assert_eq!(
                stores(&k.m, k.b),
                [[rd_flat, rd_p10]],
                "flattened multi-dim GEP store must invalidate [1, 0]"
            );
            let p10_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p10))
                .count();
            assert_eq!(
                p10_stores, 2,
                "flattened multi-dim GEP load must prevent DSE of [1, 0] store"
            );
        }

        // 1d: Deep GEP chains (>32 hops) MUST agree with `escaped_globals` and invalidate `g`.
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let arr = k.m.array(4, i32t);
            let g = k.m.global("deep_g", arr, 0);
            let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let dyn_idx = k.m.call(k.b, k.reads, vec![k2, k2]);
            let p0 = k.m.element(k.b, g, k0);
            let mut p_deep_const = p0;
            let mut p_deep_dyn = k.m.element(k.b, g, dyn_idx);
            for _ in 0..35 {
                p_deep_const = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p_deep_const, vec![k0]));
                p_deep_dyn = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p_deep_dyn, vec![k0]));
            }

            k.m.store(k.b, p0, v1);
            k.m.store(k.b, p_deep_const, v2);
            let after_deep_const = k.m.load(k.b, p0);

            k.m.store(k.b, p0, v1);
            let deep_rd = k.m.load(k.b, p_deep_dyn);
            k.m.store(k.b, p0, v2);
            k.m.store(k.b, p_deep_dyn, v1);
            let after_deep_st = k.m.load(k.b, p0);
            k.m.store(k.b, p0, v2);
            let deep_rmw = k.m.atomic(k.b, crate::emit::bitcode::Rmw::Add, p_deep_dyn, k1);
            let after_deep_rmw = k.m.load(k.b, p0);

            k.m.call(k.b, k.writes, vec![after_deep_const, deep_rd]);
            k.m.call(k.b, k.writes, vec![after_deep_st, deep_rmw]);
            k.m.call(k.b, k.writes, vec![after_deep_rmw, k0]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(MEM_FWD | DEAD);
            let st = stores(&k.m, k.b);
            assert_eq!(st[0][0], v2, "36-hop constant GEP must alias p0");
            assert_eq!(st[1][0], after_deep_st, "36-hop dynamic GEP store must invalidate p0");
            assert_eq!(st[2][0], after_deep_rmw, "36-hop dynamic GEP atomic must invalidate p0");
            let p0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p0))
                .count();
            assert_eq!(
                p0_stores, 3,
                "36-hop dynamic load/store/atomic must preserve all 3 live p0 stores"
            );
        }
    }

    #[test]
    fn licm_hoists_pure_invariants_splits_cond_entry_and_respects_traps() {
        // Part 1: conditional entry + nested invariant chain + safe vs unsafe div/rem + reads/lanes.
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
            let (k0, k1, k3, k7, km1) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(3),
                k.m.i32(7),
                k.m.i32(u32::MAX),
            );
            let n = k.m.call(k.b, inp, vec![k0, k0]);
            let a = k.m.call(k.b, inp, vec![k1, k0]);
            let d = k.m.call(k.b, inp, vec![k1, k1]); // potentially 0
            let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(enter, head, exit));

            let idx = k.m.phi(head, i32t);
            let acc = k.m.phi(head, i32t);
            // Pure loop-invariant chain: must hoist into lazily split preheader.
            let inv1 = k.m.bin(head, Bin::Mul, a, k3);
            let inv2 = k.m.bin(head, Bin::Add, inv1, k7);
            let inv_div_safe = k.m.bin(head, Bin::UDiv, inv2, k3);
            let inv_cb = k.m.call(head, cb, vec![k0, k1]);
            // Negative controls: MUST NOT hoist.
            let unsafe_udiv = k.m.bin(head, Bin::UDiv, a, d);
            let unsafe_sdiv_m1 = k.m.bin(head, Bin::SDiv, a, km1);
            let mem_read = k.m.call(head, k.reads, vec![k0, k1]);
            let lane_op = k.m.call(head, wave, vec![a, k1]);
            let t0 = k.m.bin(head, Bin::Add, acc, inv_div_safe);
            let t1 = k.m.bin(head, Bin::Add, t0, inv_cb);
            let t2 = k.m.bin(head, Bin::Add, t1, mem_read);
            let t3 = k.m.bin(head, Bin::Add, t2, lane_op);
            let t4 = k.m.bin(head, Bin::Xor, t3, unsafe_udiv);
            let next_acc = k.m.bin(head, Bin::Xor, t4, unsafe_sdiv_m1);
            let next_idx = k.m.bin(head, Bin::Add, idx, k1);
            let more = k.m.cmp(head, pred::IULT, next_idx, n);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
            k.m.set_phi(acc, vec![(k0, k.b), (next_acc, head)]);

            let final_acc = k.m.phi(exit, i32t);
            k.m.set_phi(final_acc, vec![(k0, k.b), (next_acc, head)]);
            k.m.call(exit, k.writes, vec![k0, final_acc]);
            k.m.terminate(exit, Term::Ret);
            (k.m, k.b, head, inv1, inv2, inv_div_safe, inv_cb, unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op)
        };

        let (mut m, entry, head, inv1, inv2, inv_div_safe, inv_cb, unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op) =
            build();
        m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = m.blocks[entry].term else {
            panic!("entry should stay CondBr");
        };
        assert_ne!(ph, head, "conditional entry must split a dedicated preheader");
        assert!(matches!(m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        let inst_id = |v: V| match v {
            V::Inst(i) => i,
            _ => unreachable!(),
        };
        for v in [inv1, inv2, inv_div_safe, inv_cb] {
            assert!(m.blocks[ph].body.contains(&inst_id(v)), "{v:?} should be hoisted to preheader");
            assert!(!m.blocks[head].body.contains(&inst_id(v)), "{v:?} should leave loop header");
        }
        for v in [unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op] {
            assert!(m.blocks[head].body.contains(&inst_id(v)), "{v:?} must NOT be hoisted");
            assert!(!m.blocks[ph].body.contains(&inst_id(v)), "{v:?} must NOT be in preheader");
        }
        for &p in &m.blocks[head].phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else { panic!() };
            assert!(inc.iter().any(|&(_, from)| from == ph), "phi must name split preheader");
            assert!(!inc.iter().any(|&(_, from)| from == entry), "phi must not name stale entry");
        }
        m.write();

        // Part 2: nested loop hoists doubly-invariant expression out of BOTH loops.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        let (outer, inner, outer_latch, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::Br(outer));
        let oi = k.m.phi(outer, i32t);
        k.m.terminate(outer, Term::Br(inner));
        let ii = k.m.phi(inner, i32t);
        let dbl_inv = k.m.bin(inner, Bin::Add, x, k4);
        let use_it = k.m.bin(inner, Bin::Add, dbl_inv, ii);
        k.m.call(inner, k.writes, vec![ii, use_it]);
        let next_ii = k.m.bin(inner, Bin::Add, ii, k1);
        let in_more = k.m.cmp(inner, pred::IULT, next_ii, k4);
        k.m.terminate(inner, Term::CondBr(in_more, inner, outer_latch));
        k.m.set_phi(ii, vec![(k0, outer), (next_ii, inner)]);
        let next_oi = k.m.bin(outer_latch, Bin::Add, oi, k1);
        let out_more = k.m.cmp(outer_latch, pred::IULT, next_oi, k4);
        k.m.terminate(outer_latch, Term::CondBr(out_more, outer, exit));
        k.m.set_phi(oi, vec![(k0, k.b), (next_oi, outer_latch)]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(LICM);
        assert!(
            k.m.blocks[k.b].body.contains(&inst_id(dbl_inv)),
            "doubly-invariant op must hoist all the way to entry"
        );
        assert!(!k.m.blocks[outer].body.contains(&inst_id(dbl_inv)));
        assert!(!k.m.blocks[inner].body.contains(&inst_id(dbl_inv)));
        k.m.write();
    }

    #[test]
    fn licm_negative_controls_speculative_resources_uniformity_discard_and_signed_const_gep() {
        let inst_id = |v: V| match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
        };

        // 2a: Conditional `if (valid)` inside loop MUST NOT speculatively hoist
        //     createHandleFromHeap, annotateHandle, cbufferLoadLegacy, or getDimensions,
        //     while pure math (`unary.f32`) in the same conditional block still hoists.
        {
            let mut k = kit();
            let (i32t, i1t, f32t) = (k.m.int(32), k.m.int(1), k.m.float());
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let aty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let uty = k.m.func_ty(f32t, vec![i32t, f32t]);
            let heap =
                k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let dims = k.m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
            let unary = k.m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (k0, k1, k4, k13, k59, k72, k216, k218) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(13),
                k.m.i32(59),
                k.m.i32(72),
                k.m.i32(216),
                k.m.i32(218),
            );
            let (yes, no) = (k.m.bool(true), k.m.bool(false));
            let slot = k.m.call(k.b, k.reads, vec![k0, k0]);
            let cond_val = k.m.call(k.b, k.reads, vec![k1, k0]);
            let xf = k.m.cast(k.b, Cast::Bitcast, slot, f32t);

            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let has_valid = k.m.cmp(head, pred::NE, cond_val, k0);
            k.m.terminate(head, Term::CondBr(has_valid, guarded, latch));

            let h_dyn_nu = k.m.call(guarded, heap, vec![k218, slot, no, yes]);
            let h_const = k.m.call(guarded, heap, vec![k218, k0, no, no]);
            let h_ann = k.m.call(guarded, ann, vec![k216, h_dyn_nu, k0]);
            let cb_v = k.m.call(guarded, cb, vec![k59, h_ann]);
            let dim_v = k.m.call(guarded, dims, vec![k72, h_const]);
            let pure_sin = k.m.call(guarded, unary, vec![k13, xf]);
            let alu_inv = k.m.bin(guarded, Bin::Add, slot, k4);
            let sin_i = k.m.cast(guarded, Cast::Bitcast, pure_sin, i32t);
            let sum = k.m.bin(guarded, Bin::Add, cb_v, dim_v);
            let sum2 = k.m.bin(guarded, Bin::Add, sum, sin_i);
            let sum3 = k.m.bin(guarded, Bin::Add, sum2, alu_inv);
            k.m.call(guarded, k.writes, vec![idx, sum3]);
            k.m.terminate(guarded, Term::Br(latch));

            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            for v in [h_dyn_nu, h_const, h_ann, cb_v, dim_v, pure_sin, alu_inv] {
                assert!(
                    k.m.blocks[guarded].body.contains(&inst_id(v)),
                    "guarded call/ALU {v:?} MUST NOT hoist under plain LICM (512)"
                );
                assert!(!k.m.blocks[k.b].body.contains(&inst_id(v)));
            }
            k.m.write();
        }

        // 2b-i: `header: condbr %c, body, header; body: ... condbr %done, exit, header`
        //       (`body` dominates all `exits` yet is NOT guaranteed on iter 0):
        //       MUST NOT hoist uniform `createHandleFromHeap`, `cbufferLoadLegacy`, or
        //       dynamic `Op::Load(ConstGlobal)` from `body`.
        {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr4);
            let cg = k.m.constant_global("tbl", c_init);
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let heap =
                k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let (k0, k1, k4, k59, k218) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(59),
                k.m.i32(218),
            );
            let no = k.m.bool(false);
            let dyn_idx = k.m.call(k.b, k.reads, vec![k0, k0]);
            let ptr_dyn = k.m.element(k.b, cg, dyn_idx);

            let (head, body, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let next_h = k.m.bin(head, Bin::Add, iter, k1);
            let ready = k.m.cmp(head, pred::EQ, iter, dyn_idx);
            k.m.terminate(head, Term::CondBr(ready, body, head));

            let h_unif = k.m.call(body, heap, vec![k218, dyn_idx, no, no]);
            let cb_v = k.m.call(body, cb, vec![k59, h_unif]);
            let dyn_cg_load = k.m.load(body, ptr_dyn);
            let sum = k.m.bin(body, Bin::Add, cb_v, dyn_cg_load);
            k.m.call(body, k.writes, vec![iter, sum]);
            let done = k.m.cmp(body, pred::IUGE, next_h, k4);
            k.m.terminate(body, Term::CondBr(done, exit, head));
            k.m.set_phi(iter, vec![(k0, k.b), (next_h, head), (next_h, body)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            for v in [h_unif, cb_v, dyn_cg_load] {
                assert!(
                    k.m.blocks[body].body.contains(&inst_id(v)),
                    "{v:?} in continue-skipped exit-dominating body MUST NOT hoist"
                );
                assert!(!k.m.blocks[k.b].body.contains(&inst_id(v)));
            }
            k.m.write();
        }

        // 2b-ii: `dx.op.discard` inside `header` stops `guaranteed` for subsequent ops
        //        in `header` and any `Term::Br` successor block, while ops BEFORE `discard`
        //        and clean `header -> Br(b1)` chains without `discard` DO hoist.
        {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let dty = k.m.func_ty(void, vec![i32t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            k.m.ptr(dty);
            let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr4);
            let cg = k.m.constant_global("tbl_d", c_init);
            let (k0, k1, k4, k59, k82) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(59),
                k.m.i32(82),
            );
            let dyn_idx = k.m.call(k.b, k.reads, vec![k0, k0]);
            let bad = k.m.cmp(k.b, pred::IUGE, dyn_idx, k4);
            let ptr_dyn = k.m.element(k.b, cg, dyn_idx);

            let (head, b1, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let cb_before = k.m.call(head, cb, vec![k59, k0]);
            k.m.call(head, discard, vec![k82, bad]);
            let cb_after = k.m.call(head, cb, vec![k59, k1]);
            let load_after = k.m.load(head, ptr_dyn);
            k.m.terminate(head, Term::Br(b1));

            let cb_in_b1 = k.m.call(b1, cb, vec![k59, k4]);
            let s0 = k.m.bin(b1, Bin::Add, cb_before, cb_after);
            let s1 = k.m.bin(b1, Bin::Add, s0, load_after);
            let s2 = k.m.bin(b1, Bin::Add, s1, cb_in_b1);
            k.m.call(b1, k.writes, vec![iter, s2]);
            let next = k.m.bin(b1, Bin::Add, iter, k1);
            let more = k.m.cmp(b1, pred::IULT, next, k4);
            k.m.terminate(b1, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, b1)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(
                k.m.blocks[k.b].body.contains(&inst_id(cb_before)),
                "cbufferLoadLegacy BEFORE discard in header must hoist"
            );
            assert!(
                k.m.blocks[head].body.contains(&inst_id(cb_after)),
                "cbufferLoadLegacy AFTER discard in header must NOT hoist"
            );
            assert!(
                k.m.blocks[head].body.contains(&inst_id(load_after)),
                "dynamic ConstGlobal load AFTER discard in header must NOT hoist"
            );
            assert!(
                k.m.blocks[b1].body.contains(&inst_id(cb_in_b1)),
                "cbufferLoadLegacy in block after discard must NOT hoist"
            );
            k.m.write();
        }

        // Positive control for 2b: clean `header -> Br(b1)` without `discard` DOES hoist from `b1`.
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let (k0, k1, k4, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59));
            let (head, b1, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            k.m.terminate(head, Term::Br(b1));
            let cb_b1 = k.m.call(b1, cb, vec![k59, k0]);
            k.m.call(b1, k.writes, vec![iter, cb_b1]);
            let next = k.m.bin(b1, Bin::Add, iter, k1);
            let more = k.m.cmp(b1, pred::IULT, next, k4);
            k.m.terminate(b1, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, b1)]);
            k.m.terminate(exit, Term::Ret);
            k.m.optimise(LICM);
            assert!(
                k.m.blocks[k.b].body.contains(&inst_id(cb_b1)),
                "unconditional single-pred Br chain from header with no discard must hoist"
            );
            k.m.write();
        }

        // 2c: `is_in_bounds_const_global_ptr` rejects signed `i8(-1)` into `[512 x i32]`
        //     and rejects mismatched GEP `arr_ty`, while allowing provably in-bounds `i32(7)`.
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let arr512 = k.m.array(512, i32t);
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr512);
            let cg = k.m.constant_global("big_tbl", c_init);
            let (k0, k1, k4, k7, km1_i8) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(7),
                k.m.i8(u8::MAX),
            );
            let flag = k.m.call(k.b, k.reads, vec![k0, k0]);
            let p_neg_i8 = k.m.push(k.b, ptr_i32, Op::Gep(arr512, cg, vec![k0, km1_i8]));
            let p_mismatch = k.m.push(k.b, ptr_i32, Op::Gep(arr4, cg, vec![k0, k1]));
            let p_ok = k.m.push(k.b, ptr_i32, Op::Gep(arr512, cg, vec![k0, k7]));

            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let cond = k.m.cmp(head, pred::NE, flag, k0);
            k.m.terminate(head, Term::CondBr(cond, guarded, latch));

            let ld_neg = k.m.load(guarded, p_neg_i8);
            let ld_mis = k.m.load(guarded, p_mismatch);
            let ld_ok = k.m.load(guarded, p_ok);
            let s0 = k.m.bin(guarded, Bin::Add, ld_neg, ld_mis);
            let s1 = k.m.bin(guarded, Bin::Add, s0, ld_ok);
            k.m.call(guarded, k.writes, vec![iter, s1]);
            k.m.terminate(guarded, Term::Br(latch));

            let next = k.m.bin(latch, Bin::Add, iter, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(
                k.m.blocks[guarded].body.contains(&inst_id(ld_neg)),
                "i8(-1) ConstGlobal GEP is OOB and MUST NOT hoist speculatively"
            );
            assert!(
                k.m.blocks[guarded].body.contains(&inst_id(ld_mis)),
                "mismatched arr_ty ConstGlobal GEP MUST NOT hoist speculatively"
            );
            assert!(
                k.m.blocks[k.b].body.contains(&inst_id(ld_ok)),
                "provably in-bounds ConstGlobal GEP load must hoist"
            );
            k.m.write();
        }
    }

    #[test]
    fn adjacent_redundant_barrier_elimination_and_negative_controls() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k8, k9, k11, k80) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(8),
            k.m.i32(9),
            k.m.i32(11),
            k.m.i32(80),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        // 1) barrier(11) then pure arithmetic then barrier(9): 11 covers 9 -> drop second.
        k.m.call(k.b, barrier, vec![k80, k11]);
        let pure_sum = k.m.bin(k.b, Bin::Add, x, k1);
        k.m.call(k.b, barrier, vec![k80, k9]);
        // 2) LDS load resets adjacency -> next barrier(9) MUST stay.
        let p0 = k.m.element(k.b, lds, k0);
        let lv = k.m.load(k.b, p0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        // 3) barrier(9) then barrier(11): 9 does NOT cover bit 2 -> keep barrier(11).
        k.m.call(k.b, barrier, vec![k80, k11]);
        // 4) barrier(11) again immediately -> dropped.
        k.m.call(k.b, barrier, vec![k80, k11]);
        // 5) Negative control: fence-only (8) then sync-only (1) does NOT cover (9).
        k.m.store(k.b, p0, pure_sum);
        k.m.call(k.b, barrier, vec![k80, k8]);
        k.m.call(k.b, barrier, vec![k80, k1]);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, k.writes, vec![lv, pure_sum]);
        let next = k.m.new_block();
        k.m.terminate(k.b, Term::Br(next));
        // 6) Barrier in a different block MUST stay even with no ops between.
        k.m.call(next, barrier, vec![k80, k9]);
        k.m.terminate(next, Term::Ret);

        k.m.optimise(BARRIERS);
        let barrier_modes = |b: usize| -> Vec<u64> {
            k.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &k.m.insts[id as usize].op {
                    Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.barrier" => {
                        k.m.int_k(args[1]).map(|(_, m)| m)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            barrier_modes(k.b),
            vec![11, 9, 11, 8, 1, 9],
            "only strictly covered adjacent barriers should drop"
        );
        assert_eq!(barrier_modes(next), vec![9], "cross-block barrier must stay");
        k.m.write();
    }

    #[test]
    fn read_after_read_barrier_coalescing_and_soundness_negatives() {
        let trace_lds_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        // 1) Positive: `write -> read -> read -> overwrite -> read` cuts 5 -> 4 barriers
        //    under `BARRIERS`, `DEFAULT | BARRIERS`, and `ALL` (`BWBRBRBWBR` -> `BWBRRBWBR`).
        for passes in [BARRIERS, DEFAULT | BARRIERS, ALL] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, r1, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBRBWBR");
            k.m.optimise(passes);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BWBRRBWBR",
                "middle read-after-read barrier must drop while write barriers stay (passes={passes})"
            );
            k.m.write();
        }

        // 2) Positive: 3 consecutive reads separated by pure ALU, `ReadNone` call,
        //    and non-escaping `PrivateGlobal` load coalesce 5 -> 3 barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let priv_g = k.m.global("priv_g", arr, 0);
            let (k0, k1, k2, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(2),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);
            let priv0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, priv0, v0);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            let alu = k.m.bin(k.b, Bin::Xor, r1, k2);
            let pure_c = k.m.call(k.b, k.pure, vec![alu, k1]);
            let priv_ld = k.m.load(k.b, priv0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let alu2 = k.m.bin(k.b, Bin::Add, pure_c, priv_ld);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p2);
            let sum = k.m.bin(k.b, Bin::Add, r2, r3);
            let sum = k.m.bin(k.b, Bin::Add, sum, alu2);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, sum);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "WBWBRRRRBW");
            k.m.write();
        }

        // 3) Positive: end-of-shader `write -> read -> read -> bufferStore -> Ret`
        //    (no trailing LDS overwrite) drops the middle barrier (`3 -> 2`, `BWBRR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBR");
            k.m.optimise(BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        // 4) Negative: `write -> read -> write -> read` MUST keep all 4 barriers (`BWBRBWBR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(ALL);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }

        // 5) Negative: intervening LDS `AtomicRmw`, `CmpXchg`, UAV `atomicBinOp`,
        //    `bufferLoad`, `bufferStore`, or `waveReadLaneFirst` between reads MUST keep barriers.
        for kind in 0..6 {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let fty_i32 = k.m.func_ty(i32t, vec![i32t, i32t]);
            k.m.ptr(fty_i32);
            let uav_atomic =
                k.m.function("dx.op.atomicBinOp.i32", fty_i32, Some(Attr::NoUnwind), false);
            let wave_op = k.m.function(
                "dx.op.waveReadLaneFirst.i32",
                fty_i32,
                Some(Attr::NoUnwind),
                false,
            );
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k2, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(2),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let side = match kind {
                0 => k.m.atomic(k.b, crate::emit::bitcode::Rmw::Add, p2, k1),
                1 => k.m.cmpxchg(k.b, p2, k0, k1),
                2 => k.m.call(k.b, uav_atomic, vec![r1, k1]),
                3 => k.m.call(k.b, k.reads, vec![r1, k2]),
                4 => {
                    k.m.call(k.b, k.writes, vec![r1, k2]);
                    r1
                }
                _ => k.m.call(k.b, wave_op, vec![r1, k0]),
            };
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, side);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            let count_barriers = |m: &Module| -> usize {
                m.blocks[k.b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                        )
                    })
                    .count()
            };
            assert_eq!(count_barriers(&k.m), 4);
            k.m.optimise(ALL);
            assert_eq!(
                count_barriers(&k.m),
                4,
                "intervening side-effect/lane op kind={kind} must preserve all 4 barriers"
            );
            k.m.write();
        }

        // 6) Negative: WAR hazard across a branch MUST keep `B2(9)`.
        //    Also verifies cross-block reads (`Br`) and fence-only `barrier(8)` keep barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k8, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(8),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let cond = k.m.cmp(k.b, pred::EQ, v0, k1);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            // Fence-only mode 8 without thread-group sync bit 1: must keep all three `barrier(8)`.
            k.m.call(k.b, barrier, vec![k80, k8]);
            let f1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k8]);
            let f2 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k8]);

            // WAR across branch: B2 protects R1(p0) from the un-barriered store to p0 in `then_blk`.
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let (then_blk, exit_blk) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(cond, then_blk, exit_blk));

            let sum = k.m.bin(then_blk, Bin::Add, r1, r2);
            k.m.store(then_blk, p0, sum);
            k.m.terminate(then_blk, Term::Br(exit_blk));

            let out_f = k.m.bin(exit_blk, Bin::Add, f1, f2);
            k.m.call(exit_blk, k.writes, vec![out_f, r2]);
            k.m.terminate(exit_blk, Term::Ret);

            k.m.optimise(ALL);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BRBRBWBRBR",
                "fence-only barriers and branch-exiting WAR barrier must stay intact"
            );
            k.m.write();
        }
    }

    #[test]
    fn spec_licm_hoists_conditional_pure_alu_and_math_only_when_bit_2048_is_set() {
        let inst_id = |v: V| match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
        };
        let build = || {
            let mut k = kit();
            let (i32t, i1t, f32t) = (k.m.int(32), k.m.int(1), k.m.float());
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let uty = k.m.func_ty(f32t, vec![i32t, f32t]);
            let heap =
                k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let unary = k.m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (k0, k1, k4, k13, k59, k218) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(13),
                k.m.i32(59),
                k.m.i32(218),
            );
            let no = k.m.bool(false);
            let slot = k.m.call(k.b, k.reads, vec![k0, k0]);
            let cond_val = k.m.call(k.b, k.reads, vec![k1, k0]);
            let xf = k.m.cast(k.b, Cast::Bitcast, slot, f32t);

            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let guar_alu = k.m.bin(head, Bin::Add, slot, k1);
            let has_valid = k.m.cmp(head, pred::NE, cond_val, k0);
            k.m.terminate(head, Term::CondBr(has_valid, guarded, latch));

            let h_const = k.m.call(guarded, heap, vec![k218, k0, no, no]);
            let cb_v = k.m.call(guarded, cb, vec![k59, h_const]);
            let pure_sin = k.m.call(guarded, unary, vec![k13, xf]);
            let sin_i = k.m.cast(guarded, Cast::Bitcast, pure_sin, i32t);
            let cond_alu = k.m.bin(guarded, Bin::Add, slot, k4);
            let s0 = k.m.bin(guarded, Bin::Add, cb_v, sin_i);
            let s1 = k.m.bin(guarded, Bin::Add, s0, cond_alu);
            let s2 = k.m.bin(guarded, Bin::Add, s1, guar_alu);
            k.m.call(guarded, k.writes, vec![idx, s2]);
            k.m.terminate(guarded, Term::Br(latch));

            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);
            (k.m, k.b, head, guarded, guar_alu, h_const, cb_v, pure_sin, cond_alu)
        };

        // 1) Plain `LICM` (512): hoists guaranteed `guar_alu`, keeps conditional `pure_sin` & `cond_alu`.
        let (mut m, entry, head, guarded, guar_alu, h_const, cb_v, pure_sin, cond_alu) = build();
        m.optimise(LICM);
        assert!(m.blocks[entry].body.contains(&inst_id(guar_alu)));
        assert!(!m.blocks[head].body.contains(&inst_id(guar_alu)));
        for v in [h_const, cb_v, pure_sin, cond_alu] {
            assert!(
                m.blocks[guarded].body.contains(&inst_id(v)),
                "plain LICM (512) must not hoist {v:?} out of conditional block"
            );
        }
        m.write();

        // 2) `SPEC_LICM` (2048) alone: hoists conditional `pure_sin` & `cond_alu`, leaves guaranteed
        //    `guar_alu` and conditional resource calls in place.
        let (mut m, entry, head, guarded, guar_alu, h_const, cb_v, pure_sin, cond_alu) = build();
        m.optimise(SPEC_LICM);
        assert!(m.blocks[head].body.contains(&inst_id(guar_alu)));
        assert!(m.blocks[entry].body.contains(&inst_id(pure_sin)));
        assert!(m.blocks[entry].body.contains(&inst_id(cond_alu)));
        for v in [h_const, cb_v] {
            assert!(
                m.blocks[guarded].body.contains(&inst_id(v)),
                "SPEC_LICM (2048) must never hoist resource calls {v:?} speculatively"
            );
        }
        m.write();

        // 3) `LICM | SPEC_LICM` (2560): hoists guaranteed `guar_alu` + conditional `pure_sin` & `cond_alu`,
        //    while keeping resource/CBV calls inside `guarded`.
        let (mut m, entry, _head, guarded, guar_alu, h_const, cb_v, pure_sin, cond_alu) = build();
        m.optimise(LICM | SPEC_LICM);
        for v in [guar_alu, pure_sin, cond_alu] {
            assert!(m.blocks[entry].body.contains(&inst_id(v)));
        }
        for v in [h_const, cb_v] {
            assert!(m.blocks[guarded].body.contains(&inst_id(v)));
        }
        m.write();
    }

    #[test]
    fn slot_stride_liveness_matrix_is_bounded() {
        assert!(Module::slot_stride_liveness_fits(1_000, 32_000));
        assert!(!Module::slot_stride_liveness_fits(1_000, 32_001));
        assert!(!Module::slot_stride_liveness_fits(usize::MAX, usize::MAX));
    }

    /// W10-B1 (`PURE_SLOT_STRIDES`): a view-word read of `t255` in the root space in a block
    /// that dominates another of the same offset, a UAV store between them, is one read with
    /// the bit and two without; a read of any other binding (`t0` in the root space, `t255` in
    /// space 0, `u255` in the root space) stays two either way.
    #[test]
    fn slot_strides_reads_are_one_value_across_blocks_and_stores() {
        use crate::emit::{ROOT_CBV_SPACE, SLOT_STRIDES};
        /// The module, and its `rawBufferLoad`s left after `passes`.
        fn loads(slot: u32, space: u32, class: u8, passes: u32, pressure: u32, reads: [usize; 2]) -> usize {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let i8p = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let declare = |m: &mut Module, name: &str, attr: Attr, ret: Ty, params: Vec<Ty>| {
                let fty = m.func_ty(ret, params);
                m.ptr(fty);
                m.function(name, fty, Some(attr), false)
            };
            let from_binding = declare(
                &mut m,
                "dx.op.createHandleFromBinding",
                Attr::ReadNone,
                handle,
                vec![i32t, bind, i32t, i1],
            );
            let annotate = declare(
                &mut m,
                "dx.op.annotateHandle",
                Attr::ReadNone,
                handle,
                vec![i32t, handle, props],
            );
            let load = declare(
                &mut m,
                "dx.op.rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                vec![i32t, handle, i32t, i32t, i8t, i32t],
            );
            let store = declare(
                &mut m,
                "dx.op.rawBufferStore.f32",
                Attr::NoUnwind,
                void,
                vec![i32t, handle, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t],
            );
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let (entry, first, next) = (m.new_block(), m.new_block(), m.new_block());
            let handle_of = |m: &mut Module, slot: u32, space: u32, class: u8| {
                let r = m.i32(slot);
                let fields = [r, r, m.i32(space), m.i8(class)];
                let b = m.aggregate(bind, &fields);
                let (op, f) = (m.i32(217), m.bool(false));
                let h = m.call(entry, from_binding, vec![op, b, r, f]);
                let p = [m.i32(11), m.i32(0)];
                let p = m.aggregate(props, &p);
                let op = m.i32(216);
                m.call(entry, annotate, vec![op, h, p])
            };
            let src = handle_of(&mut m, slot, space, class);
            let uav = handle_of(&mut m, 2, ROOT_CBV_SPACE, 1);
            let (op_ld, op_st, at, undef) = (m.i32(139), m.i32(140), m.i32(64), m.undef(i32t));
            let (mask, align) = (m.i8(1), m.i32(4));
            for (b, reads) in [first, next].into_iter().zip(reads) {
                for _ in 0..reads {
                    let r = m.call(b, load, vec![op_ld, src, at, undef, mask, align]);
                    let x = m.extract(b, r, 0);
                    let u = m.undef(f32t);
                    m.call(b, store, vec![op_st, uav, at, undef, x, u, u, u, mask, align]);
                }
            }
            // Hold `pressure` distinct results live in a separate block, so the peak is
            // independent of how the view reads are merged in the other two blocks.
            let stress = m.new_block();
            let sink = m.alloca(entry, i32t);
            let one = m.i32(1);
            let values: Vec<_> = (0..pressure)
                .map(|n| {
                    let n = m.i32(n);
                    m.bin(stress, Bin::Add, n, one)
                })
                .collect();
            for value in values {
                m.store(stress, sink, value);
            }
            m.terminate(next, Term::Br(stress));
            m.terminate(stress, Term::Ret);
            // Equal reads in sibling blocks do not justify a cross-block merge.
            let cond = m.bool(true);
            m.terminate(entry, Term::CondBr(cond, first, next));
            m.terminate(first, Term::Br(stress));
            assert!(!m.has_cross_block_slot_strides(&m.dominator_tree(), &m.effects()));
            m.terminate(entry, Term::Br(first));
            m.terminate(first, Term::Br(next));
            assert_eq!(
                m.has_cross_block_slot_strides(&m.dominator_tree(), &m.effects()),
                slot == u32::from(SLOT_STRIDES) && space == ROOT_CBV_SPACE && class == 0
                    && reads.iter().all(|&n| n != 0),
            );
            if pressure != 0 {
                assert_eq!(m.max_live(), pressure);
            }
            m.optimise(passes);
            if pressure != 0 {
                assert_eq!(m.max_live(), pressure, "the pressure stays live after merging");
            }
            [first, next]
                .iter()
                .flat_map(|&b| m.blocks[b].body.clone())
                .filter(|&i| {
                    matches!(&m.insts[i as usize].op, Op::Call(f, _)
                        if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
                })
                .count()
        }
        let strides = u32::from(SLOT_STRIDES);
        let on = REUSE | LOADS | PURE_SLOT_STRIDES;
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 0, [0, 0]), 0, "no stride reads");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 0, [2, 0]), 1, "entry reads only");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 0, [0, 2]), 1, "next block reads only");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 0, [1, 1]), 1, "one read for the dominated one");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, REUSE | LOADS, 0, [1, 1]), 2, "the bit is off");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, LOADS | PURE_SLOT_STRIDES, 0, [1, 1]), 2, "no REUSE");
        assert_eq!(loads(0, ROOT_CBV_SPACE, 0, on, 0, [1, 1]), 2, "t0 is not the view words");
        assert_eq!(loads(strides, 0, 0, on, 0, [1, 1]), 2, "t255 of space 0 is not the view words");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 1, on, 0, [1, 1]), 2, "a UAV is written");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 112, [2, 2]), 1, "cross-block reuse at the gate");
        assert_eq!(loads(strides, ROOT_CBV_SPACE, 0, on, 113, [2, 2]), 2, "only same-block reuse above the gate");
        assert_eq!(
            loads(strides, ROOT_CBV_SPACE, 0, on & !LOADS, 113, [2, 2]),
            2,
            "same-block reuse across stores without LOADS"
        );
        assert_eq!(
            loads(strides, ROOT_CBV_SPACE, 0, REUSE | LOADS, 113, [2, 2]),
            4,
            "the bit is off at high pressure"
        );
        assert_eq!((DEFAULT | MODULE | ALL) & PURE_SLOT_STRIDES, 0, "its own switch only");
        assert_eq!(PURE_SLOT_STRIDES, INT_OPT << 1, "the next free bit");
    }

    #[test]
    fn over_budget_pressure_soft_skips_pass_without_degrading_linear_cleanup() {
        use crate::budget;

        let build = || {
            let mut m = Module::default();
            let entry = m.new_block();
            let kept = m.new_block();
            let dead = m.new_block();
            let exit = m.new_block();
            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let one = m.i32(1);
            // Cross-block values so `try_pressure()` allocates > 16 bytes for its compact matrix.
            let vals: Vec<_> = (0..16).map(|_| m.load(entry, slot)).collect();
            let always = m.bool(true);
            m.terminate(entry, Term::CondBr(always, kept, dead));

            let mut acc = vals[0];
            for &v in &vals[1..] {
                acc = m.bin(kept, Bin::Add, acc, v);
            }
            m.terminate(kept, Term::Br(exit));

            let dead_v = m.bin(dead, Bin::Add, vals[0], one);
            m.store(dead, slot, dead_v);
            m.terminate(dead, Term::Br(exit));

            m.store(exit, slot, acc);
            m.terminate(exit, Term::Ret);
            (m, entry, kept, dead)
        };

        let before_global = budget::budget_soft_skips();
        budget::reset_thread_soft_skips();

        let (outcome, observed) = budget::with_test_limit(None, || {
            budget::with_test_max_alloc_bytes(Some(1), || {
                budget::observe(|| {
                    budget::guarded(|| -> Result<(), ()> {
                        let (mut m, entry, kept, dead) = build();
                        m.optimise(
                            FOLD | REUSE | DEAD | SPILL_SHRINK | SINK_D | REMAT | LOCAL_REMAT,
                        );
                        // Linear cleanup (`merge`/`prune`) still folded `if(true)` and pruned `dead`.
                        assert!(
                            matches!(m.blocks[entry].term, Some(Term::Br(t)) if t == kept),
                            "constant branch must still fold: {:?}",
                            m.blocks[entry].term
                        );
                        assert!(!m.reached()[dead], "dead branch must be pruned");
                        Ok(())
                    })
                })
            })
        });

        assert!(matches!(outcome, budget::Outcome::Done(Ok(()))));
        assert!(observed.full(), "soft-skip must not degrade or stop: {observed:?}");
        assert!(observed.soft_skips >= 1, "expected observed soft_skips >= 1: {observed:?}");
        assert_eq!(observed.soft_skips, budget::thread_soft_skips());
        assert!(budget::budget_soft_skips() > before_global);
    }

    #[test]
    fn over_budget_remat_clone_soft_skips_without_degrading() {
        use crate::budget;

        // Build a module with pressure above `remat::GATE` and a copyable cross-block value
        // through a hot intervening block so `remat` reaches its `clone_bytes` guard.
        let build = || {
            let mut m = Module::default();
            let entry = m.new_block();
            let hot = m.new_block();
            let exit = m.new_block();
            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let one = m.i32(1);
            let seed = m.load(entry, slot);
            let copyable = m.bin(entry, Bin::Add, seed, one);
            let hold_count = (remat::GATE + 10) as usize;
            let held: Vec<_> = (0..hold_count).map(|_| m.load(entry, slot)).collect();
            m.terminate(entry, Term::Br(hot));

            let mut acc = seed;
            for &v in &held {
                acc = m.bin(hot, Bin::Add, acc, v);
            }
            m.store(hot, slot, acc);
            m.terminate(hot, Term::Br(exit));

            let final_v = m.bin(exit, Bin::Add, copyable, seed);
            m.store(exit, slot, final_v);
            m.terminate(exit, Term::Ret);
            m
        };

        assert!(build().max_live() > remat::GATE);

        // `try_pressure()` on 3 blocks x ~130 cross-block values is only 3 * 3 * 16 = 144 bytes,
        // while `remat`'s `clone_bytes = (insts + cap) * size_of::<Inst>()` is tens of KiB.
        // A 4096-byte cap lets `try_pressure()` succeed while triggering the `remat` clone soft-skip.
        let before_global = budget::budget_soft_skips();
        budget::reset_thread_soft_skips();

        let (outcome, observed) = budget::with_test_limit(None, || {
            budget::with_test_max_alloc_bytes(Some(4096), || {
                budget::observe(|| {
                    budget::guarded(|| -> Result<(), ()> {
                        let mut m = build();
                        let mut pressure = None;
                        assert!(
                            !m.remat_with(&mut pressure),
                            "remat should soft-skip when clone_bytes exceeds alloc cap"
                        );
                        assert!(
                            pressure.is_some(),
                            "cached pressure should be restored on remat clone soft-skip"
                        );
                        Ok(())
                    })
                })
            })
        });

        assert!(matches!(outcome, budget::Outcome::Done(Ok(()))));
        assert_eq!(observed, budget::Observed { degraded: false, stopped: false, soft_skips: 1 });
        assert_eq!(budget::thread_soft_skips(), 1, "expected exactly 1 soft skip from remat clone");
        assert!(budget::budget_soft_skips() > before_global);
    }

    #[test]
    fn cached_pressure_reused_when_earlier_pass_is_noop() {
        // Build a module above `remat::GATE` where `spill_shrink` and `sink_reads` are no-ops
        // and `remat` can copy a cross-block pure value, and assert identical output whether
        // `Pressure` is shared across passes or recomputed fresh each pass.
        let build = || {
            let mut m = Module::default();
            let entry = m.new_block();
            let hot = m.new_block();
            let exit = m.new_block();
            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let one = m.i32(1);
            let seed = m.load(entry, slot);
            let copyable = m.bin(entry, Bin::Add, seed, one);
            let hold_count = (remat::GATE + 10) as usize;
            let held: Vec<_> = (0..hold_count).map(|_| m.load(entry, slot)).collect();
            m.terminate(entry, Term::Br(hot));

            let mut acc = seed;
            for &v in &held {
                acc = m.bin(hot, Bin::Add, acc, v);
            }
            m.store(hot, slot, acc);
            m.terminate(hot, Term::Br(exit));

            let final_v = m.bin(exit, Bin::Add, copyable, seed);
            m.store(exit, slot, final_v);
            m.terminate(exit, Term::Ret);
            m
        };

        let mut cached = build();
        let mut pressure = None;
        let s1 = cached.spill_shrink_with(&mut pressure);
        assert!(pressure.is_some(), "pressure must be populated after spill_shrink");
        let s2 = cached.sink_reads_with(true, true, &mut pressure);
        assert!(pressure.is_some(), "pressure must stay populated after sink_reads");
        let s3 = cached.remat_with(&mut pressure);
        assert!(pressure.is_some(), "pressure must stay populated after remat");

        let mut uncached = build();
        assert_eq!(s1, uncached.spill_shrink_with(&mut None));
        assert_eq!(s2, uncached.sink_reads_with(true, true, &mut None));
        assert_eq!(s3, uncached.remat_with(&mut None));

        assert_eq!(cached.blocks.len(), uncached.blocks.len());
        for (a, b) in cached.blocks.iter().zip(&uncached.blocks) {
            assert_eq!(a.phis, b.phis);
            assert_eq!(a.body, b.body);
            assert_eq!(format!("{:?}", a.term), format!("{:?}", b.term));
        }
        assert_eq!(cached.insts.len(), uncached.insts.len());
        assert_eq!(cached.max_live(), uncached.max_live());
    }

    #[test]
    fn cached_pressure_updated_when_passes_mutate_ir() {
        // Verify all three pressure-cached passes (`spill_shrink_with`, `sink_reads_with`,
        // `remat_with`) replace the cached `Pressure` with the post-mutation pressure rather than
        // leaving stale pre-mutation `Pressure` behind.
        let assert_updated = |label: &str, m: &Module, before_max: u32, pressure: &Option<crate::emit::census::Pressure>| {
            let cached = pressure
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: pressure cache must be populated after mutation"));
            let fresh = m.try_pressure().expect("fresh pressure");
            assert!(
                cached.max < before_max,
                "{label}: cached pressure must drop below before_max ({} -> {})",
                before_max,
                cached.max
            );
            assert_eq!(cached.max, fresh.max, "{label}: cached.max must match fresh recompute");
            assert_eq!(cached.peak, fresh.peak, "{label}: cached.peak must match fresh recompute");
            assert_eq!(
                cached.live_out_halves, fresh.live_out_halves,
                "{label}: cached.live_out_halves must match fresh recompute"
            );
        };

        // 1. `spill_shrink_with` mutating IR: hoisted `l * 3` arithmetic moved down past a mid
        //    wave of loads in one block.
        {
            let mut m = Module::default();
            let int = m.int(32);
            let void = m.void();
            let arr = m.array(256, int);
            let gs = m.global("tg", arr, 3);
            let store_ty = m.func_ty(void, vec![int, int]);
            m.ptr(store_ty);
            let store = m.function("sink", store_ty, Some(Attr::NoUnwind), false);
            let b = m.new_block();
            let shared = |m: &mut Module, i: u32| {
                let idx = m.i32(i);
                let at = m.element(b, gs, idx);
                m.load(b, at)
            };
            let loads: Vec<V> = (0..70).map(|i| shared(&mut m, i)).collect();
            let three = m.i32(3);
            let products: Vec<V> = loads.iter().map(|&l| m.bin(b, Bin::Mul, l, three)).collect();
            let others: Vec<V> = (0..80).map(|i| shared(&mut m, 70 + i)).collect();
            let mut sum = m.i32(0);
            for &o in &others {
                sum = m.bin(b, Bin::Add, sum, o);
            }
            let k0 = m.i32(0);
            m.call(b, store, vec![k0, sum]);
            for (i, (&c, &l)) in products.iter().zip(&loads).enumerate() {
                let s = m.bin(b, Bin::Add, c, l);
                let ki = m.i32(i as u32 + 1);
                m.call(b, store, vec![ki, s]);
            }
            m.terminate(b, Term::Ret);

            let before = m.try_pressure().expect("before pressure");
            let before_max = before.max;
            let mut pressure = Some(before);
            assert!(m.spill_shrink_with(&mut pressure), "spill_shrink_with must accept moves");
            assert_updated("spill_shrink_with", &m, before_max, &pressure);
        }

        // 2. `sink_reads_with` mutating IR: hoisted `dx.op.bufferLoad.i32` reads sunk across a
        //    high-pressure intervening block to their sole consumer block.
        {
            let mut m = Module::default();
            let int = m.int(32);
            let i8_ty = m.int(8);
            let bool_t = m.int(1);
            let void = m.void();
            let ret = m.named_struct("dx.types.ResRet.i32", vec![int, int, int, int, int]);
            let i8_ptr = m.ptr(i8_ty);
            let handle = m.named_struct("dx.types.Handle", vec![i8_ptr]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![int, int, int, i8_ty]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let bind_fn_ty = m.func_ty(handle, vec![int, bind_ty, int, bool_t]);
            m.ptr(bind_fn_ty);
            let bind = m.function("dx.op.createHandleFromBinding", bind_fn_ty, Some(Attr::ReadNone), false);
            let ann_fn_ty = m.func_ty(handle, vec![int, handle, props]);
            m.ptr(ann_fn_ty);
            let annotate = m.function("dx.op.annotateHandle", ann_fn_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(ret, vec![int, handle, int]);
            m.ptr(load_ty);
            let load = m.function("dx.op.bufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
            let store_ty = m.func_ty(void, vec![int, int]);
            m.ptr(store_ty);
            let store = m.function("sink", store_ty, Some(Attr::NoUnwind), false);

            let entry = m.new_block();
            let mid = m.new_block();
            let last = m.new_block();
            let slot = m.alloca(entry, int);
            let bfields = [m.i32(0), m.i32(0), m.i32(0), m.i8(0)];
            let rb = m.aggregate(bind_ty, &bfields);
            let (op_bind, idx0, nu) = (m.i32(217), m.i32(0), m.bool(false));
            let h0 = m.call(entry, bind, vec![op_bind, rb, idx0, nu]);
            let pfields = [m.i32(11), m.i32(0)];
            let prop = m.aggregate(props, &pfields);
            let op_ann = m.i32(216);
            let h = m.call(entry, annotate, vec![op_ann, h0, prop]);
            let opcode = m.i32(68);
            let hoisted: Vec<V> = (0..70)
                .map(|k| {
                    let idx = m.i32(k);
                    let r = m.call(entry, load, vec![opcode, h, idx]);
                    m.extract(entry, r, 0)
                })
                .collect();
            m.terminate(entry, Term::Br(mid));

            let mid_loads: Vec<V> = (0..80).map(|_| m.load(mid, slot)).collect();
            let mut mid_sum = m.i32(0);
            for &v in &mid_loads {
                mid_sum = m.bin(mid, Bin::Add, mid_sum, v);
            }
            m.store(mid, slot, mid_sum);
            m.terminate(mid, Term::Br(last));

            let mut sum = m.i32(0);
            for &v in &hoisted {
                sum = m.bin(last, Bin::Add, sum, v);
            }
            let k1 = m.i32(1);
            m.call(last, store, vec![k1, sum]);
            m.terminate(last, Term::Ret);

            let before = m.try_pressure().expect("before pressure");
            let before_max = before.max;
            let mut pressure = Some(before);
            assert!(
                m.sink_reads_with(true, false, &mut pressure),
                "sink_reads_with must accept moves"
            );
            assert_updated("sink_reads_with", &m, before_max, &pressure);
        }

        // 3. `remat_with` mutating IR: pure cross-block values rematerialized in `exit` to drop
        //    peak pressure through `hot`.
        {
            let mut m = Module::default();
            let entry = m.new_block();
            let hot = m.new_block();
            let exit = m.new_block();
            let i32t = m.int(32);
            let slot = m.alloca(entry, i32t);
            let seed = m.load(entry, slot);
            let copyable: Vec<V> = (1..=8)
                .map(|k| {
                    let c = m.i32(k);
                    m.bin(entry, Bin::Add, seed, c)
                })
                .collect();
            let hold_count = (remat::GATE + 10) as usize;
            let held: Vec<V> = (0..hold_count).map(|_| m.load(entry, slot)).collect();
            m.terminate(entry, Term::Br(hot));

            let mut acc = seed;
            for &v in &held {
                acc = m.bin(hot, Bin::Add, acc, v);
            }
            m.store(hot, slot, acc);
            m.terminate(hot, Term::Br(exit));

            let mut final_v = seed;
            for &v in &copyable {
                final_v = m.bin(exit, Bin::Add, final_v, v);
            }
            m.store(exit, slot, final_v);
            m.terminate(exit, Term::Ret);

            let before = m.try_pressure().expect("before pressure");
            let before_max = before.max;
            let mut pressure = Some(before);
            assert!(m.remat_with(&mut pressure), "remat_with must accept moves");
            assert_updated("remat_with", &m, before_max, &pressure);
        }
    }
}
