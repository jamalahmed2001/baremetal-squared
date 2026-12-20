//! What the host's ray query of a lifted traversal may do for the title
//! (Native Metal RT M2 Track B, design §4): its ray flags, its instance
//! mask, and whether triangles the geometry or instance flags make opaque may
//! be accepted by the hardware without the title's judge.
//!
//! M1 traces every lifted traversal with `FORCE_NON_OPAQUE` and mask `0xFF`:
//! every triangle of every instance is a candidate the title's loop judges.
//! The title's judge is DXR's ([`Class`]): it culls faces and keeps the
//! ray's range, and then either accepts any triangle ([`Class::Opaque`]) or
//! accepts an opaque one at once and runs its material and alpha test on the
//! others ([`Class::Dxr`]). Where the analysis proves that, and finds the
//! instance mask and the face culling the title applies, the hardware can do
//! the same (`opaque_path`): fewer candidates, an early stop for a shadow ray.
//! Where it does not, the site keeps M1's query (`None`, or `Some` without
//! the opaque path).
//!
//! What is proven, on the SSA form of the traversal (the innermost loop
//! around the node test that judges triangles, for the 32-bit "Shared" form
//! the bottom-level test of the pair, with the pair's top-level loop):
//!
//! - the flag word: every value the judge reads its cull field (bits 3:2,
//!   `v_bfe_i32 c, w, 2, 2`) or opacity field (bits 5:4, `v_bfe_u32 o, w, 4,
//!   2`) from is made in the traversal by `v_bfi_b32 w, 60, y, …` (through
//!   phis, copies and inserts that leave those bits); `y` is folded (pure ALU
//!   from constants and one loaded dword) for the 16 values of the D3D12
//!   instance flags (`[instance + 52] >> 24`, a global load from the node a
//!   pointer the traversal's node tests returned names, the other 24 bits
//!   of no effect), and a ray-flag choice R ∈ {none, cull back, cull front} ×
//!   {none, force opaque, force non-opaque} must give all 16 rows as DXR
//!   does. A word made of anything else (the ray's flags in a register, as
//!   the sun shadow programs keep them) is not folded: the site keeps M1's
//!   query;
//! - the opaque short circuit ([`Class::Dxr`]): `v_and_or_b32 x, tri48, 1,
//!   o` of a loaded dword and the opacity field, compared with 1;
//! - an accept-any judge ([`Class::Opaque`]): no short circuit, no opacity
//!   field read, and nothing in the judge loop a judge could test a triangle
//!   by beyond its distance and facing (no texture, buffer or scalar load);
//! - the end of the search: a selection of the loop's state "end" (0)
//!   against "go on" (3), `v_cndmask_b32 s, 0, 3, c`, whose result the loop
//!   tests against 3 (`Cx::end_of_search`); with
//!   `BAREMETAL_RT_FIRST_HIT=1` the title's lane-mask latches too,
//!   where no lane that narrowed its extent tests another node
//!   ([`first_hit`]); without either the search is taken to narrow the
//!   extent (closest hit), which is right for any judge;
//! - the mask: one `0xMM000000` literal and-ed with a loaded dword (the
//!   instance's `+48`), or the compiler's shift form of a one- or two-bit
//!   mask (`>> 31`, `>> 30` of a `+48` dword). Without exactly one, or with
//!   a mask test of a load whose byte is not proven, the query keeps mask
//!   `0xFF` and `FORCE_NON_OPAQUE` (the title then tests the mask itself,
//!   as in M1).
//!
//! Values made before the traversal (the flag word's entry value) are not
//! the judge's: the title judges a triangle only after it entered an
//! instance, which writes the word in the traversal.

use crate::rays::{FxHashMap, FxHashSet};

use super::taint::{Abs, Prep, Taint};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Exit, Program, Reg, Value};
use crate::resource::{BvhNodes, Resources, Site};

mod prove_v2;
mod first_hit;
pub(crate) use first_hit::FirstHitPrep;

/// The host ray query of a lifted traversal ([module](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteFlags {
    /// D3D12 `RAY_FLAG_*` for `AllocateRayQuery` and `TraceRayInline`.
    pub ray_flags: u32,
    /// `InstanceInclusionMask`.
    pub mask: u8,
    /// `ray_flags` holds `ACCEPT_FIRST_HIT_AND_END_SEARCH`.
    pub first_hit: bool,
    /// The hardware accepts triangles that are opaque by their flags
    /// without asking the title (no `FORCE_NON_OPAQUE`).
    pub opaque_path: bool,
    /// `InstanceInclusionMask` is this value's low byte, made before the
    /// traversal (`BAREMETAL_RT_M2_PROVE_V2`'s run-time mask); `mask`
    /// is then `0xFF`.
    pub mask_value: Option<Value>,
}

/// The query [`forced`] gives a site whose flags are not proven
/// (`BAREMETAL_RT_M2_FORCE=opaque`): the opaque path with no culling,
/// every instance. Wrong by design: the title's flag word, instance mask and
/// judge are not proven to allow it, so the hardware may accept triangles
/// the title would refuse or judge. For measuring the ceiling of the opaque
/// path only.
pub const FORCED_OPAQUE: SiteFlags = SiteFlags {
    ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES,
    mask: 0xFF,
    first_hit: false,
    opaque_path: true,
    mask_value: None,
};

/// `flags` as `BAREMETAL_RT_M2_FORCE` leaves them: with it on
/// ([`crate::emit::rt_m2_force`]), a site without the opaque path (none
/// proven, or M1's `FORCE_NON_OPAQUE`) gets [`FORCED_OPAQUE`]; otherwise as
/// they are.
pub fn forced(flags: Option<SiteFlags>) -> Option<SiteFlags> {
    if crate::emit::rt_m2_force() && flags.is_none_or(|f| !f.opaque_path) {
        Some(FORCED_OPAQUE)
    } else {
        flags
    }
}

/// `D3D12_RAY_FLAGS`.
pub mod ray {
    pub const FORCE_OPAQUE: u32 = 0x1;
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// M1's query, what `None` stands for: every triangle a candidate.
pub const M1_RAY_FLAGS: u32 = ray::FORCE_NON_OPAQUE | ray::SKIP_PROCEDURAL_PRIMITIVES;

/// The ray flags a flag word made from the ray's flags at run time is
/// folded on ([`DynamicFlags`]): the opacity overrides and the face culling.
pub const DYNAMIC_RAY_BITS: u32 = ray::FORCE_OPAQUE
    | ray::FORCE_NON_OPAQUE
    | ray::CULL_BACK_FACING_TRIANGLES
    | ray::CULL_FRONT_FACING_TRIANGLES;

/// The ray's [`DYNAMIC_RAY_BITS`] as a combo index: bits 1:0 the opacity
/// overrides (`0x1`, `0x2`), bits 3:2 the culling (`0x10`, `0x20`); the
/// other bits of `flags` are of no effect.
pub const fn combo_of(flags: u32) -> usize {
    ((flags & 0x3) | ((flags >> 2) & 0xc)) as usize
}

/// The ray flags of combo `combo` ([`combo_of`], which it inverts on
/// [`DYNAMIC_RAY_BITS`]).
pub const fn combo_flags(combo: usize) -> u32 {
    let c = (combo & 0xf) as u32;
    (c & 0x3) | ((c & 0xc) << 2)
}

/// The host ray query of a lifted traversal whose flag word the title makes
/// from the ray's flags in a value (`BAREMETAL_RT_DYNAMIC_FLAGS`,
/// [`site_dynamic_flags`]): the query's culling and opacity flags are looked
/// up at run time from that value's [`DYNAMIC_RAY_BITS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicFlags {
    /// The value the title keeps the ray's flags in, made before the
    /// traversal.
    pub ray: Value,
    /// For each [`combo_of`] the ray's flags: the query's flags (of
    /// [`DYNAMIC_RAY_BITS`]), as [`flags_of`] makes them from the title's
    /// rows for that combo; M1's `FORCE_NON_OPAQUE` where those match no
    /// ray flags.
    pub table: [u32; 16],
    /// `InstanceInclusionMask`, as [`SiteFlags::mask`].
    pub mask: u8,
    /// As [`SiteFlags::mask_value`].
    pub mask_value: Option<Value>,
    /// The title ends its search at the first hit it accepts: the query
    /// does where the ray's flags hold `ACCEPT_FIRST_HIT_AND_END_SEARCH`.
    pub first_hit: bool,
    /// Some combo leaves opaque triangles to the hardware.
    pub opaque_path: bool,
}

impl DynamicFlags {
    /// [`Self::table`] as 16 nibbles, combo `c` at bits `4c..4c + 4`, each
    /// the [`combo_of`] its flags.
    pub fn packed(&self) -> u64 {
        self.table
            .iter()
            .enumerate()
            .fold(0, |t, (c, &f)| t | ((combo_of(f) as u64) << (4 * c)))
    }

    /// The query's culling, opacity and first-hit flags for a ray whose
    /// flags are `flags` ([`dynamic_ray_flags`]).
    pub fn ray_flags(&self, flags: u32) -> u32 {
        dynamic_ray_flags(self.packed(), self.first_hit, flags)
    }

    /// Whether the query of a ray whose flags are `flags` may show the
    /// title a hit the hardware committed as opaque ([`permits_hw_opaque`]
    /// of its [`Self::ray_flags`]).
    pub fn permits_hw_opaque(&self, flags: u32) -> bool {
        permits_hw_opaque(self.ray_flags(flags))
    }
}

/// Whether a query traced with `trace_flags` (all its `RAY_FLAG_*`, the
/// allocated ones too) may leave opaque triangles to the hardware: not with
/// `FORCE_NON_OPAQUE` (M1's query, or a run-time row that judges every
/// triangle). Where it may not, a hit the query committed is one the title
/// committed itself, and is never shown to the title as opaque
/// (`emit/rayquery.rs` `permits` computes the same at run time).
pub const fn permits_hw_opaque(trace_flags: u32) -> bool {
    trace_flags & ray::FORCE_NON_OPAQUE == 0
}

/// The byte of an instance node its D3D12 flags dword is at
/// (`InstanceContributionToHitGroupIndex:24 | Flags:8`).
const INSTANCE_FLAGS_BYTE: i64 = 52;

/// The run-time lookup of [`DynamicFlags`] (`emit/rayquery.rs`
/// `dynamic_trace_flags` makes the same operations in DXIL): the nibble of
/// `packed` at the ray's combo, as flags, and the ray's
/// `ACCEPT_FIRST_HIT_AND_END_SEARCH` where the title ends its search at the
/// first hit it accepts.
pub fn dynamic_ray_flags(packed: u64, first_hit: bool, flags: u32) -> u32 {
    let combo = (flags & 0x3) | ((flags >> 2) & 0xc);
    let word = if combo > 7 { (packed >> 32) as u32 } else { packed as u32 };
    let nibble = (word >> ((combo & 0x7) * 4)) & 0xf;
    let mut out = (nibble & 0x3) | ((nibble & 0xc) << 2);
    if first_hit {
        out |= flags & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    out
}

/// The title's hit judge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// "O": accepts any triangle that passes the face culling and the range.
    Opaque,
    /// "D": DXR's opaque short circuit, then material and alpha tests for
    /// the triangles that are not opaque.
    Dxr,
}

/// Face culling of a ray, as the title applies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cull {
    None,
    Back,
    Front,
}

/// An opacity override of a ray.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opacity {
    None,
    ForceOpaque,
    ForceNonOpaque,
}

/// What the analysis found of a traversal ([module](self)); each part `None`
/// where it is not proven.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Analysis {
    pub class: Option<Class>,
    /// The search ends at the first accepted hit.
    pub first_hit: bool,
    /// The instance mask byte the title tests, if exactly one.
    pub mask: Option<u8>,
    /// All mask bytes seen (more than one: no mask is proven).
    pub masks: Vec<u8>,
    /// The run-time mask's value, where that is the one mask
    /// ([`SiteFlags::mask_value`]).
    pub mask_value: Option<Value>,
    /// The ray flags the title's flag word folds to.
    pub cull: Option<Cull>,
    pub opacity: Option<Opacity>,
    /// Why a part is not proven.
    pub why: Vec<&'static str>,
    /// Why `first_hit` is not proven by the lane walk
    /// (`BAREMETAL_RT_FIRST_HIT`, [`crate::emit::rt_first_hit`]); `None`
    /// where it is, or the lever is off.
    pub first_hit_why: Option<&'static str>,
}

/// The ray query for the lifted node test at `site` ([module](self)):
/// `None` keeps M1's (`FORCE_NON_OPAQUE | SKIP_PROCEDURAL`, mask `0xFF`).
/// `prep` is `p`'s ([`Prep::new`]), made once for all of its sites.
/// With `BAREMETAL_RT_M2_FORCE=opaque`, [`forced`].
pub fn site_flags(p: &Program, res: &Resources, prep: &Prep, site: Site) -> Option<SiteFlags> {
    forced(analyze(p, res, prep, site).as_ref().and_then(flags_of))
}

/// [`SiteFlags`] from what the analysis proved: `None` where the face
/// culling is not known, or no judge class is proven.
pub fn flags_of(a: &Analysis) -> Option<SiteFlags> {
    let cull = a.cull?;
    let class = a.class?;
    let mut flags = ray::SKIP_PROCEDURAL_PRIMITIVES
        | match cull {
            Cull::None => 0,
            Cull::Back => ray::CULL_BACK_FACING_TRIANGLES,
            Cull::Front => ray::CULL_FRONT_FACING_TRIANGLES,
        };
    if a.first_hit {
        flags |= ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    let opacity = match class {
        Class::Opaque => Opacity::ForceOpaque,
        Class::Dxr => a.opacity?,
    };
    // Without the title's exact mask the hardware must not accept for it.
    let (mask, opacity) = match (a.mask, a.mask_value) {
        (Some(m), _) => (m, opacity),
        (None, Some(_)) => (0xff, opacity),
        (None, None) => (0xff, Opacity::ForceNonOpaque),
    };
    flags |= match opacity {
        Opacity::None => 0,
        Opacity::ForceOpaque => ray::FORCE_OPAQUE,
        Opacity::ForceNonOpaque => ray::FORCE_NON_OPAQUE,
    };
    Some(SiteFlags {
        ray_flags: flags,
        mask,
        first_hit: a.first_hit,
        opaque_path: opacity != Opacity::ForceNonOpaque,
        mask_value: a.mask.is_none().then_some(a.mask_value).flatten(),
    })
}

/// The run-time ray flags of the lifted node test at `site`
/// ([`DynamicFlags`]): where its traversal is one loop of node tests that
/// are no copies, its judge class is proven, and its flag word is made of
/// the instance's flags dword (`[instance + 52]` on every path) and one
/// value made before the traversal, defined before every node test of it
/// (the ray's flags, as the sun shadow programs keep them in a register),
/// whose [`DYNAMIC_RAY_BITS`] alone decide the word (proven per bit,
/// [`Cx::ray_bits_read`]), and that reaches the word through no lane
/// broadcast. Each of their 16 combos is folded as a constant ray would be
/// ([`analyze`], [`flags_of`]); a combo whose rows are no ray flags' gets
/// M1's `FORCE_NON_OPAQUE` without culling (the title judges every
/// triangle). `first_hit` only where the title ends its search exactly
/// where the ray holds `ACCEPT_FIRST_HIT_AND_END_SEARCH`
/// ([`Cx::ends_on_ray_bit`]). `None` otherwise, and where the word folds
/// without such a value ([`site_flags`] decides those).
pub fn site_dynamic_flags(
    p: &Program,
    res: &Resources,
    prep: &Prep,
    site: Site,
) -> Option<DynamicFlags> {
    let t = traversal(p, res, site)?;
    if !t.one_loop || !t.unique {
        return None;
    }
    let cx = Cx::new(p, prep, &t.body, &t.region, true, &[t.top, t.judge]).with_v2(&t.graph);
    let (mask, mask_value) = match cx.masks(&t.region) {
        Ok(masks) => cx.one_mask(masks, &t).unwrap_or((None, None)),
        Err(_) => (None, None),
    };
    let words = cx.flag_words();
    let short = cx.short_circuit(&words);
    let (ray, tables) = cx.fold_dynamic(&words).ok()?;
    // The lowering reads the ray's value at every node test of the pair.
    if ![t.top, t.judge]
        .into_iter()
        .all(|s| cx.defined_before(ray, s, &t.graph))
    {
        return None;
    }
    let first_hit = cx.ends_on_ray_bit(ray);
    let class = if short {
        Class::Dxr
    } else if cx.accepts_any() {
        Class::Opaque
    } else {
        return None;
    };
    let reads_cull = cx.reads_field(&words, "v_bfe_i32", 2);
    let mut table = [ray::FORCE_NON_OPAQUE; 16];
    let mut opaque_path = false;
    for (entry, rows) in table.iter_mut().zip(&tables) {
        let a = Analysis {
            class: Some(class),
            first_hit,
            mask,
            masks: Vec::new(),
            mask_value,
            cull: if reads_cull {
                match_cull(rows)
            } else {
                Some(Cull::None)
            },
            opacity: match_opacity(rows),
            why: Vec::new(),
            first_hit_why: None,
        };
        if let Some(f) = flags_of(&a) {
            *entry = f.ray_flags & DYNAMIC_RAY_BITS;
            opaque_path |= f.opaque_path;
        }
    }
    Some(DynamicFlags {
        ray,
        table,
        mask: mask.unwrap_or(0xff),
        mask_value,
        first_hit,
        opaque_path,
    })
}

/// What the traversal of the node test at `site` does ([`Analysis`]);
/// `None` if `site` is no node test on title memory, or its traversal is not
/// found (no loop around it, an unpaired 32-bit test).
pub fn analyze(p: &Program, res: &Resources, prep: &Prep, site: Site) -> Option<Analysis> {
    let t = traversal(p, res, site)?;
    let cx = Cx::new(p, prep, &t.body, &t.region, false, &[t.top, t.judge]).with_v2(&t.graph);
    let mut why = Vec::new();
    let mut mask_value = None;
    let literal = cx.masks(&t.region);
    // A mask test of a load whose byte is not proven proves no mask, whatever
    // forms V2 finds beside it ([`Cx::masks`]).
    let unproven = literal.is_err();
    let masks = literal.unwrap_or_else(|w| {
        why.push(w);
        Vec::new()
    });
    let mask = if cx.v2 && !unproven {
        match cx.one_mask(masks.clone(), &t) {
            Ok((m, v)) => {
                mask_value = v;
                m
            }
            Err(w) => {
                why.push(w);
                None
            }
        }
    } else {
        match masks[..] {
            [m] => Some(m),
            [] => {
                why.push("no instance mask test found");
                None
            }
            _ => {
                why.push("several instance masks");
                None
            }
        }
    };
    // `BAREMETAL_RT_FIRST_HIT`: the lane walk ([`first_hit`]), where the
    // title has no end state test and where it has one too: the shipped check
    // reads the form of the state's end, not that the end is the accepted
    // hit's (a loop that narrows, goes on, and ends on "no node left" has the
    // form). Without the lever, the shipped check alone.
    let (first_hit, first_hit_why) = if crate::emit::rt_first_hit() {
        match cx.first_hit(&t) {
            Ok(()) => (true, None),
            Err(w) => (false, Some(w)),
        }
    } else {
        (cx.end_of_search().is_some(), None)
    };
    let words = cx.flag_words();
    let short = cx.short_circuit(&words);
    let (cull, opacity) = match cx.fold(&words) {
        Ok(rows) => {
            let reads_cull = cx.reads_field(&words, "v_bfe_i32", 2);
            let cull = if reads_cull {
                let c = match_cull(&rows);
                if c.is_none() {
                    why.push("the title's face culling is no ray flag");
                }
                c
            } else {
                Some(Cull::None)
            };
            let opacity = match_opacity(&rows);
            if short && opacity.is_none() {
                why.push("the title's opacity is no ray flag");
            }
            (cull, opacity)
        }
        Err(w) => {
            why.push(w);
            // No flag word: the title neither culls nor reads opacity.
            if words.is_empty() && !cx.reads_any_field() {
                (Some(Cull::None), None)
            } else {
                (None, None)
            }
        }
    };
    let class = if short {
        Some(Class::Dxr)
    } else if cx.accepts_any() {
        Some(Class::Opaque)
    } else {
        why.push("no judge class proven");
        None
    };
    Some(Analysis {
        class,
        first_hit,
        mask,
        masks,
        mask_value,
        cull,
        opacity,
        why,
        first_hit_why,
    })
}

/// The traversal of a node test ([`traversal`]).
struct Traversal {
    /// The judge loop's blocks.
    body: FxHashSet<usize>,
    /// The traversal's blocks: the judge loop's, and for a pair the
    /// top-level loop's too (the smallest loop around both, or the two).
    region: FxHashSet<usize>,
    /// The traversal is one loop (a value made before it then comes before
    /// every node test in it).
    one_loop: bool,
    /// The pair's node tests ([`pair`]): the site itself in its role.
    top: Site,
    judge: Site,
    /// Neither test of the pair has a copy in another block ([`pair`]).
    unique: bool,
    graph: Graph,
}

/// The traversal of the node test at `site` ([`Traversal`]). `None` as for
/// [`analyze`].
fn traversal(p: &Program, res: &Resources, site: Site) -> Option<Traversal> {
    let inst = p.blocks.get(site.0)?.insts.get(site.1)?;
    if !inst.name().starts_with("image_bvh") {
        return None;
    }
    if !matches!(
        res.bvh.iter().find(|n| n.0 == site).map(|n| n.1),
        Some(BvhNodes::Memory { .. })
    ) {
        return None;
    }
    let graph = Graph::new(p);
    let (top, judge, unique) = pair(p, site)?;
    let body = graph.innermost_loop(judge.0, &[])?;
    let mut region = body.clone();
    let mut one_loop = true;
    if top != judge {
        let outer = graph.innermost_loop(top.0, &[])?;
        // The pair's top-level loop must not be the bottom-level one.
        if outer == body {
            return None;
        }
        region = match graph.innermost_loop(top.0, &[judge.0]) {
            Some(both) => both,
            None => {
                one_loop = false;
                let mut both = outer;
                both.extend(body.iter().copied());
                both
            }
        };
    }
    Some(Traversal {
        body,
        region,
        one_loop,
        top,
        judge,
        unique,
        graph,
    })
}

/// The traversal of node test `site`: (top-level test, the test whose loop
/// judges triangles, unique). A 64-bit test is both; 32-bit tests come in
/// pairs in code order of their machine offsets, the top level first (the
/// census's invariant). `site` itself takes its role; its partner is the
/// first site in block order with the partner's offset. `unique`: neither
/// offset of a 32-bit pair has a copy in another block (with copies, which
/// partner copy runs with `site` is not known).
fn pair(p: &Program, site: Site) -> Option<(Site, Site, bool)> {
    let name = p.blocks[site.0].insts[site.1].name();
    if name == "image_bvh64_intersect_ray" {
        return Some((site, site, true));
    }
    let mut tests: Vec<(usize, Site)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == name {
                tests.push((inst.machine.offset, (b, i)));
            }
        }
    }
    let at = p.blocks[site.0].insts[site.1].machine.offset;
    let copies = |offset: usize| tests.iter().filter(|t| t.0 == offset).count();
    let mut offsets: Vec<usize> = tests.iter().map(|t| t.0).collect();
    offsets.sort_unstable();
    offsets.dedup();
    if !offsets.len().is_multiple_of(2) {
        return None;
    }
    let k = offsets.iter().position(|&o| o == at)?;
    let partner_at = offsets[k ^ 1];
    let partner = tests.iter().find(|t| t.0 == partner_at)?.1;
    let unique = copies(at) == 1 && copies(partner_at) == 1;
    Some(if k & 1 == 0 {
        (site, partner, unique)
    } else {
        (partner, site, unique)
    })
}

/// Blocks, their dominators and their natural loops.
struct Graph {
    loops: Vec<(usize, FxHashSet<usize>)>,
    idom: Vec<usize>,
}

impl Graph {
    fn new(p: &Program) -> Graph {
        let order = ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (k, &b) in order.iter().enumerate() {
            index[b] = k;
        }
        let idom = ir::idoms(&p.blocks, &order, &index);
        let mut g = Graph {
            loops: Vec::new(),
            idom,
        };
        for (u, block) in p.blocks.iter().enumerate() {
            if index[u] == usize::MAX {
                continue;
            }
            for h in block.exit.successors() {
                if !g.dominates(h, u) {
                    continue;
                }
                let mut body = FxHashSet::from_iter([h]);
                let mut stack = vec![u];
                while let Some(b) = stack.pop() {
                    if body.insert(b) {
                        stack.extend(p.blocks[b].preds.iter().copied());
                    }
                }
                match g.loops.iter_mut().find(|l| l.0 == h) {
                    Some(l) => l.1.extend(body),
                    None => g.loops.push((h, body)),
                }
            }
        }
        g
    }

    /// Whether block `h` dominates block `b` (an unreachable `b`: only itself).
    fn dominates(&self, h: usize, mut b: usize) -> bool {
        loop {
            if b == h {
                return true;
            }
            let up = self.idom[b];
            if up == b || up == usize::MAX {
                return false;
            }
            b = up;
        }
    }

    /// The blocks of the smallest loop around block `b` and blocks `also`.
    fn innermost_loop(&self, b: usize, also: &[usize]) -> Option<FxHashSet<usize>> {
        self.loops
            .iter()
            .filter(|l| l.1.contains(&b) && also.iter().all(|a| l.1.contains(a)))
            .min_by_key(|l| l.1.len())
            .map(|l| l.1.clone())
    }
}

/// One fold row: the cull field (sign-extended bits 3:2) and the opacity
/// field (bits 5:4) for instance flags `f` = row index.
type Rows = [(i32, u32); 16];

struct Cx<'a> {
    p: &'a Program,
    defs: Defs<'a>,
    /// The judge loop's blocks.
    body: &'a FxHashSet<usize>,
    /// The traversal's blocks (the judge loop's, and a pair's top level).
    region: &'a FxHashSet<usize>,
    /// The flag word must be each lane's own ([`site_dynamic_flags`]): a
    /// lane broadcast (`v_readfirstlane_b32`) gives every lane the first
    /// lane's word, and is not followed ([`Self::word_web`]).
    lane_local: bool,
    /// What the traversal's node tests' results flow into
    /// ([`Self::instance_flags_dword`]), and which vector instructions run
    /// in every lane that reaches them ([`Taint::whole`]).
    nodes: Taint<'a>,
    /// `BAREMETAL_RT_M2_PROVE_V2`'s proofs ([`prove_v2`]) are on.
    v2: bool,
    /// The program's blocks, where [`Self::v2`] (its proofs need them).
    graph: Option<&'a Graph>,
}

/// The instruction that writes each value ([`Prep::defs`]; the last write
/// where several write one).
#[derive(Clone, Copy)]
struct Defs<'a>(&'a [Option<Site>]);

impl Defs<'_> {
    fn get(&self, v: &Value) -> Option<&Site> {
        self.0.get(v.0 as usize)?.as_ref()
    }
}

impl std::ops::Index<&Value> for Defs<'_> {
    type Output = Site;

    fn index(&self, v: &Value) -> &Site {
        self.get(v).expect("a value with no def")
    }
}

/// Operand `op` of `inst` as a value, or a constant.
#[derive(Clone, Copy)]
enum Arg {
    Value(Value),
    Const(u32),
}

fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(x) => Some(x),
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Scalar { code: NULL, .. } => Some(0),
        _ => None,
    }
}

fn arg(inst: &ir::Inst, op: &Operand) -> Option<Arg> {
    if let Some(c) = constant(op) {
        return Some(Arg::Const(c));
    }
    match *op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(Arg::Value),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(Arg::Value),
        _ => None,
    }
}

/// The sources of a VALU or SALU instruction without lane selects or
/// modifiers, or `None`.
fn plain_src(inst: &ir::Inst) -> Option<&[Operand]> {
    match &inst.fields {
        Fields::Valu(v)
            if v.dpp.is_none() && v.neg == 0 && v.abs == 0 && v.omod == 0 && !v.clamp =>
        {
            match v.sdwa {
                None => Some(&v.src),
                Some(s) if s.dst_sel == 6 && s.src_sel == [6, 6] => Some(&v.src),
                Some(_) => None,
            }
        }
        Fields::Sop { src, .. } => Some(src),
        _ => None,
    }
}

/// `v_bfe_*` / `s_bfe_*` of `x` as `emit/lower.rs` `bfe` lowers them, bit
/// for bit: `x >> off[4:0]` (arithmetic where `signed`), then a field of
/// `width` bits sign-extended from its top bit where `signed`; a width of
/// 32 and up takes every bit, 0 none. `width` as the instruction gives it
/// (the VALU form's low five bits, the SALU form's bits 22:16).
fn bfe_value(x: u32, off: u32, width: u32, signed: bool) -> u32 {
    let off = off & 31;
    let shifted = if signed { ((x as i32) >> off) as u32 } else { x >> off };
    if width >= 32 {
        return shifted;
    }
    if width == 0 {
        return 0;
    }
    let field = shifted & ((1u32 << width) - 1);
    if signed {
        let left = 32 - width;
        ((field << left) as i32 >> left) as u32
    } else {
        field
    }
}

/// The bits of `x` that bits `d` of [`bfe_value`] of it may depend on: a
/// signed field's bits above its top bit are that bit, and an arithmetic
/// shift's bits beyond bit 31 are bit 31 (`v_bfe_i32 x, 31, 2` is bit 31
/// in every bit).
fn bfe_demand(d: u32, off: u32, width: u32, signed: bool) -> u32 {
    let off = off & 31;
    // The bits of the shifted value the result reads.
    let e = if width >= 32 {
        d
    } else if width == 0 {
        0
    } else {
        let low = (1u32 << width) - 1;
        let sign = if signed && d & !low != 0 { 1 << (width - 1) } else { 0 };
        d & low | sign
    };
    // Shifted bit j is bit j + off of `x`; from 32 - off on, bit 31
    // (signed) or none.
    let mut x = e << off;
    let beyond = if off == 0 { 0 } else { e >> (32 - off) };
    if signed && beyond != 0 {
        x |= 1 << 31;
    }
    x
}

fn is_load(name: &str) -> bool {
    name.starts_with("global_load")
        || name.starts_with("s_load")
        || name.starts_with("s_buffer_load")
}

/// For an operation [`Cx::eval`] follows, with bits `d` of its result
/// demanded: each value operand and the bits of it those bits may depend on
/// (sound over-approximations: a carry reaches every bit above, an unknown
/// shift or mask demands every bit). `Err` for any other operation.
fn operand_demands(inst: &ir::Inst, d: u32) -> Result<Vec<(Value, u32)>, &'static str> {
    const NOT_FOLLOWED: &str = "a flag word the fold does not follow";
    const ALL: u32 = u32::MAX;
    // A shift amount or field offset: its low five bits.
    const SHIFT: u32 = 0x1f;
    let (src, sdwa) = match &inst.fields {
        Fields::Valu(u) if u.dpp.is_none() && u.neg == 0 && u.abs == 0 && u.omod == 0 && !u.clamp => {
            if u.sdwa.is_some_and(|s| s.dst_sel != 6) {
                return Err(NOT_FOLLOWED);
            }
            (&u.src[..], u.sdwa)
        }
        Fields::Sop { src, .. } => (&src[..], None),
        _ => return Err(NOT_FOLLOWED),
    };
    // A constant operand, where no SDWA select changes it.
    let k = |i: usize| src.get(i).and_then(constant).filter(|_| sdwa.is_none());
    // The bits at or below the highest of `d` (what a carry out of them reaches).
    let upto = |d: u32| if d == 0 { 0 } else { ALL >> d.leading_zeros() };
    let shl = |d: u32, s: Option<u32>| s.map_or(ALL, |s| d.checked_shr(s & 31).unwrap_or(0));
    let shr = |d: u32, s: Option<u32>| s.map_or(ALL, |s| d.checked_shl(s & 31).unwrap_or(0));
    let bfe = |d: u32, o: Option<u32>, w: Option<u32>, signed: bool| match (o, w) {
        (Some(o), Some(w)) => bfe_demand(d, o, w, signed),
        _ => ALL,
    };
    let demands: Vec<u32> = match (inst.name(), src.len()) {
        ("v_mov_b32" | "s_mov_b32" | "v_not_b32" | "s_not_b32", 1) => vec![d],
        ("v_lshrrev_b32", 2) => vec![SHIFT, shr(d, k(0))],
        ("s_lshr_b32", 2) => vec![shr(d, k(1)), SHIFT],
        ("v_lshlrev_b32", 2) => vec![SHIFT, shl(d, k(0))],
        ("s_lshl_b32", 2) => vec![shl(d, k(1)), SHIFT],
        ("v_ashrrev_i32" | "s_ashr_i32", 2) => {
            let (x, s) = if inst.name() == "v_ashrrev_i32" { (1, 0) } else { (0, 1) };
            let n = k(s).map(|n| n & 31);
            let demand = match n {
                Some(n) => (d << n) | (if d & !(ALL >> n) != 0 { 1 << 31 } else { 0 }),
                None => ALL,
            };
            let mut out = vec![SHIFT; 2];
            out[x] = demand;
            out
        }
        ("v_and_b32" | "s_and_b32", 2) => vec![d & k(1).unwrap_or(ALL), d & k(0).unwrap_or(ALL)],
        ("v_or_b32" | "s_or_b32", 2) => vec![d & !k(1).unwrap_or(0), d & !k(0).unwrap_or(0)],
        ("v_xor_b32" | "s_xor_b32", 2) => vec![d, d],
        (
            "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" | "v_sub_nc_u32" | "s_sub_u32"
            | "s_sub_i32" | "s_mul_i32" | "v_mul_lo_u32",
            2,
        ) => vec![upto(d); 2],
        ("v_mul_i32_i24" | "v_mul_u32_u24", 2) => vec![upto(d) & 0xff_ffff; 2],
        // The VALU form takes the width's low five bits (`emit/lower.rs`).
        ("v_bfe_u32" | "v_bfe_i32", 3) => {
            let w = k(2).map(|w| w & 31);
            vec![bfe(d, k(1), w, inst.name() == "v_bfe_i32"), SHIFT, SHIFT]
        }
        ("s_bfe_u32" | "s_bfe_i32", 2) => {
            let c = k(1);
            vec![bfe(d, c, c.map(|c| c >> 16 & 0x7f), inst.name() == "s_bfe_i32"), ALL]
        }
        ("v_bfi_b32", 3) => match k(0) {
            Some(m) => vec![0, d & m, d & !m],
            None => vec![d; 3],
        },
        ("v_and_or_b32", 3) => vec![d & k(1).unwrap_or(ALL), d & k(0).unwrap_or(ALL), d],
        ("v_lshl_or_b32", 3) => vec![shl(d, k(1)), SHIFT, d],
        ("v_lshl_add_u32", 3) => vec![shl(upto(d), k(1)), SHIFT, upto(d)],
        ("v_or3_b32", 3) => vec![d; 3],
        _ => return Err(NOT_FOLLOWED),
    };
    let mut out = Vec::new();
    for (i, (op, mut e)) in src.iter().zip(demands).enumerate() {
        // An SDWA source select: the byte or word it takes, and its sign.
        if let Some(s) = sdwa
            && i < 2
        {
            let sext = s.sext >> i & 1 != 0;
            let (at, width) = match s.src_sel[i] {
                sel @ 0..=3 => (8 * u32::from(sel), 8),
                sel @ 4..=5 => (16 * (u32::from(sel) - 4), 16),
                _ => (0, 32),
            };
            if width < 32 {
                let low = (1u32 << width) - 1;
                let sign = if sext && e & !low != 0 { 1 << (at + width - 1) } else { 0 };
                e = (e & low) << at | sign;
            }
        }
        match arg(inst, op) {
            Some(Arg::Value(v)) if e != 0 => out.push((v, e)),
            Some(_) => {}
            None => return Err(NOT_FOLLOWED),
        }
    }
    Ok(out)
}

impl<'a> Cx<'a> {
    /// The context of a traversal of `body` and `region` whose node tests
    /// are `tests`.
    fn new(
        p: &'a Program,
        prep: &'a Prep<'a>,
        body: &'a FxHashSet<usize>,
        region: &'a FxHashSet<usize>,
        lane_local: bool,
        tests: &[Site],
    ) -> Cx<'a> {
        let mut sources = tests.to_vec();
        sources.sort_unstable();
        sources.dedup();
        Cx {
            p,
            defs: Defs(prep.defs()),
            body,
            region,
            lane_local,
            nodes: Taint::of(prep, &sources),
            v2: false,
            graph: None,
        }
    }

    /// The context with `BAREMETAL_RT_M2_PROVE_V2`'s proofs as the
    /// switch says ([`crate::emit::rt_m2_prove_v2`]); `g` is the program's.
    fn with_v2(self, g: &'a Graph) -> Cx<'a> {
        if !crate::emit::rt_m2_prove_v2() {
            return self;
        }
        Cx {
            v2: true,
            graph: Some(g),
            ..self
        }
    }

    /// The one instance mask of traversal `t` ([`Self::masks`]' `literal`
    /// and, where [`Self::v2`], [`Self::v2_masks`]'): a byte, or a run-time
    /// value made before every node test of the pair. `Err` for none or
    /// several.
    fn one_mask(&self, literal: Vec<u8>, t: &Traversal) -> Result<(Option<u8>, Option<Value>), &'static str> {
        let (mut lits, mut values) = (literal, Vec::new());
        if self.v2 {
            let (more, run_time) = self.v2_masks(&t.region);
            for m in more {
                if !lits.contains(&m) {
                    lits.push(m);
                }
            }
            values = run_time;
        }
        match (&lits[..], &values[..]) {
            ([m], []) => Ok((Some(*m), None)),
            ([], [v]) => {
                // The lowering reads the value at every node test of the pair.
                let before = [t.top, t.judge]
                    .into_iter()
                    .all(|s| self.defined_before(*v, s, &t.graph));
                if before {
                    Ok((None, Some(*v)))
                } else {
                    Err("a run-time instance mask not made before the node tests")
                }
            }
            ([], []) => Err("no instance mask test found"),
            _ => Err("several instance masks"),
        }
    }

    /// For a VGPR value `v` the instruction at `s` writes where some lane
    /// that gets to it may not run it: the old value those lanes keep
    /// (`ir.rs` reads it with every VGPR write, `emit/lower.rs`
    /// `write_placed` selects it). `Some(None)` where that is not known.
    fn kept_old(&self, s: Site, v: Value) -> Option<Option<Value>> {
        let inst = self.inst(s);
        match inst.writes.iter().find(|w| w.1 == v) {
            Some(&(reg @ Reg::V(_), _)) if !self.nodes.whole(s) => Some(inst.read(reg)),
            _ => None,
        }
    }

    fn inst(&self, s: Site) -> &ir::Inst {
        &self.p.blocks[s.0].insts[s.1]
    }

    fn in_region(&self, s: Site) -> bool {
        self.region.contains(&s.0)
    }

    /// The phi defining `v` anywhere, with its block.
    fn any_phi(&self, v: Value) -> Option<(usize, &ir::Phi)> {
        self.p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.phis.iter().find(|f| f.value == v).map(|f| (b, f)))
    }

    /// The traversal's instructions.
    fn region_insts(&self) -> impl Iterator<Item = (Site, &ir::Inst)> + '_ {
        let mut blocks: Vec<usize> = self.region.iter().copied().collect();
        blocks.sort_unstable();
        blocks.into_iter().flat_map(move |b| {
            self.p.blocks[b]
                .insts
                .iter()
                .enumerate()
                .map(move |(i, inst)| ((b, i), inst))
        })
    }

    /// The judge loop's instructions.
    fn body_insts(&self) -> impl Iterator<Item = (Site, &ir::Inst)> + '_ {
        let mut blocks: Vec<usize> = self.body.iter().copied().collect();
        blocks.sort_unstable();
        blocks.into_iter().flat_map(move |b| {
            self.p.blocks[b]
                .insts
                .iter()
                .enumerate()
                .map(move |(i, inst)| ((b, i), inst))
        })
    }

    /// The phi defining `v` in the traversal, if one does.
    fn phi(&self, v: Value) -> Option<&ir::Phi> {
        self.region
            .iter()
            .find_map(|&b| self.p.blocks[b].phis.iter().find(|f| f.value == v))
    }

    /// The instance mask bytes tested in `region`. A literal mask of a
    /// loaded dword of a proven byte counts, whatever that byte
    /// ([`Self::loads_of`]): two tests stay two masks (none proven). `Err`
    /// for a mask test, literal or shift form, of a load whose byte is not
    /// proven: it may be the mask's `+48`, so it is neither a mask nor
    /// dropped (no mask is proven, whatever the other tests).
    fn masks(&self, region: &FxHashSet<usize>) -> Result<Vec<u8>, &'static str> {
        const UNPROVEN: &str = "an instance mask test of a load whose byte is not proven";
        let mut out = Vec::new();
        let mut blocks: Vec<usize> = region.iter().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            for inst in &self.p.blocks[b].insts {
                let Some(src) = plain_src(inst) else { continue };
                let loaded = |op: &Operand| match arg(inst, op) {
                    // V2: a load whose byte the address rule leaves open, proven by the node.
                    Some(Arg::Value(v)) => match self.loads_of(v) {
                        Some(None) if self.v2 && self.v2_mask_dword(v, b) => Some(Some(48)),
                        l => l,
                    },
                    _ => None,
                };
                let found = match (inst.name(), src) {
                    ("v_and_b32" | "s_and_b32", [a, c]) => {
                        let lit = |op: &Operand| match *op {
                            Operand::Literal(m) if m != 0 && m & 0x00ff_ffff == 0 => {
                                Some((m >> 24) as u8)
                            }
                            _ => None,
                        };
                        let mut found = None;
                        for (m, x) in [(lit(a), c), (lit(c), a)] {
                            let Some(m) = m else { continue };
                            match loaded(x) {
                                Some(Some(_)) => found = found.or(Some(m)),
                                Some(None) => return Err(UNPROVEN),
                                None => {}
                            }
                        }
                        found
                    }
                    // `x >> 31 != 0`, `x >> 30 != 0`: a mask of the top bit or two.
                    ("v_lshrrev_b32", [s, x]) | ("s_lshr_b32", [x, s]) => {
                        let top = match constant(s) {
                            Some(31) => Some(0x80),
                            Some(30) => Some(0xc0),
                            _ => None,
                        };
                        match (top, loaded(x)) {
                            (Some(m), Some(Some(48))) => Some(m),
                            (Some(_), Some(None)) => return Err(UNPROVEN),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(m) = found
                    && !out.contains(&m)
                {
                    out.push(m);
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// For a value `v`, through phis: `None` where no load wrote it on any
    /// path; `Some(Some(byte))` where every load that may have is
    /// [`Self::load_byte`]'s `byte`; `Some(None)` where one's byte is not
    /// proven or they differ.
    fn loads_of(&self, v: Value) -> Option<Option<i64>> {
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        let mut out: Option<Option<i64>> = None;
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                // Too large to follow: taken as a load of any byte.
                return Some(None);
            }
            if let Some((_, phi)) = self.any_phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let Some(&s) = self.defs.get(&v) else { continue };
            if !is_load(self.inst(s).name()) {
                continue;
            }
            let byte = self.load_byte(v);
            out = Some(match out {
                None => byte,
                Some(b) if b == byte => b,
                Some(_) => None,
            });
        }
        out
    }

    /// For a dword `v` a load wrote: its byte from the node the load's
    /// address names (`x | c` or `x + c`, plus the instruction's offsets;
    /// `c` 0 when no such base is seen), through phis: the first path whose
    /// load's byte is known ([`Self::load_byte`]).
    fn loaded_dword(&self, v: Value) -> Option<i64> {
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) || seen.len() > 64 {
                continue;
            }
            if let Some((_, phi)) = self.any_phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            if let Some(byte) = self.load_byte(v) {
                return Some(byte);
            }
        }
        None
    }

    /// The one loaded dword (load, dword) `v` is, through the traversal's
    /// phis (values from before it, the entry values, aside).
    fn origin(&self, v: Value) -> Option<(Site, usize)> {
        let mut found = None;
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(phi) = self.phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let &s = self.defs.get(&v)?;
            if !self.in_region(s) {
                continue;
            }
            let inst = self.inst(s);
            if !is_load(inst.name()) {
                return None;
            }
            let k = inst.writes.iter().position(|w| w.1 == v)?;
            if found.is_some_and(|f| f != (s, k)) {
                return None;
            }
            found = Some((s, k));
        }
        found
    }

    /// The constant `v` is through copies (`s_mov_b32 s, 4`), if any.
    fn known_constant(&self, mut v: Value) -> Option<u32> {
        for _ in 0..16 {
            let &s = self.defs.get(&v)?;
            let inst = self.inst(s);
            let Some([x]) = plain_src(inst) else {
                return None;
            };
            if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                return None;
            }
            match arg(inst, x)? {
                Arg::Const(c) => return Some(c),
                Arg::Value(w) => v = w,
            }
        }
        None
    }

    /// [`Self::loaded_dword`] of a value a load wrote itself: `None` for no
    /// load, and for a load whose byte is not known: an offset register of
    /// no known value (it counts up from the address, `emit/lower.rs`
    /// `memory_smem`), a global load with a scalar base, a load of other
    /// than whole dwords (`_ubyte`, `_short`, ...), a buffer load.
    fn load_byte(&self, v: Value) -> Option<i64> {
        let &s = self.defs.get(&v)?;
        let inst = self.inst(s);
        let name = inst.name();
        let dwords = name
            .strip_prefix("global_load_dword")
            .or_else(|| name.strip_prefix("s_load_dword"))?;
        if !matches!(dwords, "" | "x2" | "x3" | "x4" | "x8" | "x16") {
            return None;
        }
        let k = inst.writes.iter().position(|w| w.1 == v)? as i64;
        let (base, offset) = match &inst.fields {
            Fields::Flat {
                addr: Some(Operand::Vector { reg, .. }),
                saddr,
                offset,
                ..
            } => {
                if saddr.as_ref().is_some_and(|s| constant(s) != Some(0)) {
                    return None;
                }
                (inst.read(Reg::V(*reg)), i64::from(*offset))
            }
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                soffset,
                ..
            } => {
                let o = match constant(soffset) {
                    Some(o) => o,
                    None => match arg(inst, soffset)? {
                        Arg::Const(o) => o,
                        Arg::Value(r) => self.known_constant(r)?,
                    },
                };
                (inst.read(Reg::S(*code)), i64::from(*offset) + i64::from(o))
            }
            _ => return None,
        };
        let mut c = 0;
        if let Some(b) = base
            && let Some(&d) = self.defs.get(&b)
        {
            let def = self.inst(d);
            if matches!(
                def.name(),
                "v_or_b32" | "s_or_b32" | "v_add_nc_u32" | "v_add_co_u32" | "s_add_u32"
            ) && let Some(src) = plain_src(def)
                && let Some(x) = src.iter().filter_map(constant).next()
                && x < 128
            {
                c = i64::from(x);
            }
        }
        Some(c + offset + 4 * k)
    }

    /// The flag words the judge loop makes: `(word, insert)` of each
    /// `v_bfi_b32 word, 60, insert, base` its field reads reach.
    fn flag_words(&self) -> Vec<(Value, Arg)> {
        let mut out = Vec::new();
        for (_, inst) in self.region_insts() {
            if inst.name() != "v_bfi_b32" {
                continue;
            }
            let Some([m, y, _]) = plain_src(inst) else {
                continue;
            };
            if constant(m) != Some(0x3c) {
                continue;
            }
            if let (Some(w), Some(y)) = (inst.writes.first(), arg(inst, y)) {
                out.push((w.1, y));
            }
        }
        out
    }

    /// The values a field read of the flag word in the loop may get it from:
    /// through phis, copies, and inserts that leave bits 5:2, and the old
    /// value a copy or insert under a narrowed EXEC keeps in the lanes it
    /// leaves out ([`Self::kept_old`]).
    fn word_web(&self, start: Value) -> Result<FxHashSet<Value>, &'static str> {
        let mut web = FxHashSet::default();
        let mut todo = vec![start];
        let mut words = FxHashSet::default();
        while let Some(v) = todo.pop() {
            if !web.insert(v) {
                continue;
            }
            if let Some(phi) = self.phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let made_before = self.defs.get(&v).is_none_or(|&s| !self.in_region(s));
            if made_before {
                // Made before the traversal: not the word a triangle is judged
                // by. Where the word must be each lane's own, it must still
                // come from no lane broadcast on any path.
                if self.lane_local && !self.lane_own_before(v) {
                    return Err("a flag word from before the traversal not proven the lane's own");
                }
                continue;
            }
            let s = self.defs[&v];
            // Under a narrowed EXEC the lanes left out keep the register's
            // old value: the word there (a lane broadcast before the
            // traversal, say) is followed too.
            match self.kept_old(s, v) {
                Some(Some(old)) => todo.push(old),
                Some(None) => return Err("a flag word whose old value is not known"),
                None => {}
            }
            let inst = self.inst(s);
            let src = plain_src(inst).ok_or("a flag word made with modifiers")?;
            match (inst.name(), src) {
                ("v_readfirstlane_b32", _) if self.lane_local => {
                    return Err("a flag word broadcast from the first lane");
                }
                ("v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32", [x]) => match arg(inst, x) {
                    Some(Arg::Value(x)) => todo.push(x),
                    _ => return Err("a constant flag word"),
                },
                ("v_bfi_b32", [m, _, base]) => match constant(m) {
                    // Lanes a narrowed EXEC leaves out of the insert keep
                    // the old word (a zero from before the loop, say): no
                    // instance's flags there.
                    Some(0x3c) if self.kept_old(s, v).is_some() => {
                        return Err("a flag word insert under a narrowed EXEC");
                    }
                    Some(0x3c) => {
                        words.insert(v);
                    }
                    Some(m) if m & 0x3c == 0 => match arg(inst, base) {
                        Some(Arg::Value(x)) => todo.push(x),
                        _ => return Err("a flag word from a constant"),
                    },
                    _ => return Err("a flag word insert over its fields"),
                },
                _ => return Err("a flag word the analysis does not follow"),
            }
        }
        if words.is_empty() {
            return Err("no flag word insert");
        }
        Ok(web)
    }

    /// Whether a flag word value made before the traversal is proven the
    /// lane's own on every path: an input, a constant, or copies and phis of
    /// those. Anything else (a lane broadcast such as `v_readfirstlane_b32`
    /// or `v_readlane_b32`, a load, any operation) is not. A VGPR copy
    /// under a narrowed EXEC keeps the register's old value in the lanes it
    /// leaves out (`ir.rs` reads the old value with every VGPR write,
    /// `emit/lower.rs` `write_placed` selects it): that old value must be
    /// the lane's own too.
    fn lane_own_before(&self, v: Value) -> bool {
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                return false;
            }
            if let Some((_, phi)) = self.any_phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let Some(&s) = self.defs.get(&v) else {
                // An input.
                continue;
            };
            let inst = self.inst(s);
            let Some([x]) = plain_src(inst) else {
                return false;
            };
            if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                return false;
            }
            if let Some(&(reg @ Reg::V(_), _)) = inst.writes.iter().find(|w| w.1 == v) {
                match inst.read(reg) {
                    Some(old) => todo.push(old),
                    None => return false,
                }
            }
            match arg(inst, x) {
                Some(Arg::Const(_)) => {}
                Some(Arg::Value(x)) => todo.push(x),
                None => return false,
            }
        }
        true
    }

    /// The values the judge's field reads (`name` at bit `offset`, 2 bits)
    /// read the flag word from.
    fn field_reads(&self, name: &str, offset: u32) -> Vec<(Site, Value)> {
        let mut out = Vec::new();
        for (s, inst) in self.body_insts() {
            if inst.name() != name {
                continue;
            }
            let Some([w, o, n]) = plain_src(inst) else {
                continue;
            };
            if constant(o) == Some(offset)
                && constant(n) == Some(2)
                && let Some(Arg::Value(w)) = arg(inst, w)
            {
                out.push((s, w));
            }
        }
        out
    }

    fn reads_field(&self, words: &[(Value, Arg)], name: &str, offset: u32) -> bool {
        let made: FxHashSet<Value> = words.iter().map(|w| w.0).collect();
        self.field_reads(name, offset).iter().any(|&(_, w)| {
            self.word_web(w)
                .is_ok_and(|web| web.iter().any(|v| made.contains(v)))
        })
    }

    /// Whether the loop reads a 2-bit field at bit 2 or 4 of anything.
    fn reads_any_field(&self) -> bool {
        !self.field_reads("v_bfe_i32", 2).is_empty() || !self.field_reads("v_bfe_u32", 4).is_empty()
    }

    /// The fold of every field read's flag words, checked to agree.
    fn fold(&self, words: &[(Value, Arg)]) -> Result<Rows, &'static str> {
        let reads: Vec<Value> = self
            .field_reads("v_bfe_i32", 2)
            .into_iter()
            .chain(self.field_reads("v_bfe_u32", 4))
            .map(|r| r.1)
            .collect();
        if reads.is_empty() {
            return Err("no flag field read");
        }
        let made: FxHashMap<Value, Arg> = words.iter().copied().collect();
        let mut rows: Option<Rows> = None;
        for w in reads {
            // In value order: which reason a failure gives ([`Analysis::why`]) must not
            // follow the hash table's order.
            let mut web: Vec<Value> = self.word_web(w)?.into_iter().collect();
            web.sort_unstable();
            for v in web {
                let Some(&y) = made.get(&v) else { continue };
                let r = match y {
                    Arg::Value(y) => self.fold_insert(y, None, self.defs.get(&v).copied())?,
                    // Only ForceNonOpaque consts: other k unlock opaque_path with no flags leaf.
                    Arg::Const(k) => {
                        let opacity = k >> 4 & 3;
                        if opacity != 2 {
                            return Err("a constant flag word");
                        }
                        let cull = ((k >> 2 & 3) as i32) << 30 >> 30;
                        [(cull, opacity); 16]
                    }
                };
                if rows.is_some_and(|x| x != r) {
                    return Err("flag words that disagree");
                }
                rows = Some(r);
            }
        }
        rows.ok_or("no flag word insert")
    }

    /// The fold of every field read's flag words made from the ray's flags
    /// in one value from before the traversal ([`Self::ray_leaf`]): that
    /// value, and for each of the 16 [`combo_of`] its flags the rows
    /// ([`Self::fold_insert`]). The words' cull and opacity fields must be
    /// proven to read no bit of that value beyond [`DYNAMIC_RAY_BITS`]
    /// ([`Self::ray_bits_read`]): the rows of a combo are then those of
    /// every ray with it. The words must agree on both.
    fn fold_dynamic(&self, words: &[(Value, Arg)]) -> Result<(Value, [Rows; 16]), &'static str> {
        let reads: Vec<Value> = self
            .field_reads("v_bfe_i32", 2)
            .into_iter()
            .chain(self.field_reads("v_bfe_u32", 4))
            .map(|r| r.1)
            .collect();
        if reads.is_empty() {
            return Err("no flag field read");
        }
        let made: FxHashMap<Value, Arg> = words.iter().copied().collect();
        let mut out: Option<(Value, [Rows; 16])> = None;
        for w in reads {
            let web = self.word_web(w)?;
            for v in web {
                let Some(&y) = made.get(&v) else { continue };
                let Arg::Value(y) = y else {
                    return Err("a constant flag word");
                };
                let ray = self.ray_leaf(y)?;
                if self.ray_bits_read(y, ray)? & !DYNAMIC_RAY_BITS != 0 {
                    return Err("a flag word made of more of the ray's flags than its culling and opacity");
                }
                let mut tables = [[(0i32, 0u32); 16]; 16];
                let at = self.defs.get(&v).copied();
                for (combo, rows) in tables.iter_mut().enumerate() {
                    *rows = self.fold_insert(y, Some((ray, combo_flags(combo))), at)?;
                }
                if out.is_some_and(|o| o != (ray, tables)) {
                    return Err("flag words that disagree");
                }
                out = Some((ray, tables));
            }
        }
        out.ok_or("no flag word insert")
    }

    /// The bits of `ray` that the cull and opacity fields (bits 5:2) of
    /// flag word insert `y` may depend on, through the operations
    /// [`Self::eval`] follows (a demanded-bits walk, [`operand_demands`]);
    /// `Err` where one is not modelled. Loads, phis and inputs other than
    /// `ray` are the instance's dword ([`Self::fold_insert`] checks it).
    fn ray_bits_read(&self, y: Value, ray: Value) -> Result<u32, &'static str> {
        let mut demand: FxHashMap<Value, u32> = FxHashMap::default();
        let mut todo = vec![(y, 0x3cu32)];
        let mut out = 0;
        let mut steps = 0;
        while let Some((v, d)) = todo.pop() {
            steps += 1;
            if steps > 4096 {
                return Err("a flag word too large to follow");
            }
            let old = demand.get(&v).copied().unwrap_or(0);
            if d & !old == 0 {
                continue;
            }
            let d = d | old;
            demand.insert(v, d);
            if v == ray {
                out |= d;
                continue;
            }
            let Some(&s) = self.defs.get(&v) else {
                continue;
            };
            let inst = self.inst(s);
            if is_load(inst.name()) {
                continue;
            }
            if inst.writes.first().map(|w| w.1) != Some(v) {
                return Err("a flag word the fold does not follow");
            }
            todo.extend(operand_demands(inst, d)?);
        }
        Ok(out)
    }

    /// Whether `v` is the instance's flags dword on every path: through the
    /// traversal's phis, each a dword a `global_load_dword*` in the
    /// traversal read from byte 52 of the node its vector address names
    /// ([`Self::load_byte`]), that address made from a node pointer the
    /// traversal's node tests returned ([`Self::node_byte`]). A value from
    /// before the traversal, an input, any operation, a load from any other
    /// address (an unrelated base plus 52), and a scalar load (nothing ties
    /// its base registers to the instance the traversal entered) are not.
    fn instance_flags_dword(&self, v: Value) -> bool {
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        let mut found = false;
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                return false;
            }
            if let Some(phi) = self.phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let Some(&s) = self.defs.get(&v) else {
                return false;
            };
            if !self.in_region(s)
                || !self.inst(s).name().starts_with("global_load_dword")
                || self.load_byte(v) != Some(INSTANCE_FLAGS_BYTE)
                || self.node_byte(v) != Some(INSTANCE_FLAGS_BYTE)
            {
                return false;
            }
            found = true;
        }
        found
    }

    /// For a dword `v` a global load wrote with a vector address and no
    /// scalar base: its byte from the node a pointer the traversal's node
    /// tests returned names, where the address is made of that pointer in
    /// every lane and on every path ([`Abs::Node`], as the lanes that run
    /// the load see it, and [`Taint::must_node`]).
    fn node_byte(&self, v: Value) -> Option<i64> {
        let &s = self.defs.get(&v)?;
        let inst = self.inst(s);
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = &inst.fields
        else {
            return None;
        };
        if saddr.as_ref().is_some_and(|s| constant(s) != Some(0)) {
            return None;
        }
        let k = inst.writes.iter().position(|w| w.1 == v)? as i64;
        let addr = inst.read(Reg::V(*reg))?;
        // Must, not may: an address any lane or path may take from
        // elsewhere (a select or phi with an unrelated input) is not.
        match self.nodes.abs_at(addr, s) {
            Abs::Node(n, _) if self.nodes.must_node(self.p, addr, s) => {
                Some(i64::from(n) + i64::from(*offset) + 4 * k)
            }
            _ => None,
        }
    }

    /// Whether value `v` is defined before the instruction at `site` on
    /// every path to it: an input, a phi of a block dominating `site`'s, or
    /// an instruction strictly dominating it.
    fn defined_before(&self, v: Value, site: Site, g: &Graph) -> bool {
        match self.defs.get(&v) {
            Some(&(b, i)) if b == site.0 => i < site.1,
            Some(&(b, _)) => g.dominates(b, site.0),
            None => match self.any_phi(v) {
                Some((b, _)) => g.dominates(b, site.0),
                None => true,
            },
        }
    }

    /// The one value made before the traversal that flag word insert `y` is
    /// made of: a leaf of [`Self::eval`] outside the traversal (a load
    /// before it, an input, a phi outside it), through the operations
    /// before it too. The traversal's loads and phis are the instance's
    /// dword (the fold's other leaf).
    fn ray_leaf(&self, y: Value) -> Result<Value, &'static str> {
        let mut found: Option<Value> = None;
        let mut seen = FxHashSet::default();
        let mut todo = vec![y];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 256 {
                return Err("a flag word too large to follow");
            }
            let leaf = match self.defs.get(&v) {
                // No instruction makes it: an input or a phi; one of the
                // traversal's is the instance's.
                None => self.phi(v).is_none(),
                Some(&s) => {
                    let inst = self.inst(s);
                    if matches!(inst.name(), "v_readfirstlane_b32" | "v_readlane_b32") {
                        // V2: a broadcast made before the traversal is one
                        // value every lane keeps throughout, the one the
                        // title's word and the lookup both read.
                        if !self.v2 || self.in_region(s) {
                            return Err("a flag word of a value broadcast across lanes");
                        }
                        true
                    } else if is_load(inst.name()) {
                        !self.in_region(s)
                    } else {
                        let src: &[Operand] = match &inst.fields {
                            Fields::Valu(u) => &u.src[..],
                            Fields::Sop { src, .. } => &src[..],
                            _ => &[],
                        };
                        for op in src {
                            if let Some(Arg::Value(w)) = arg(inst, op) {
                                todo.push(w);
                            }
                        }
                        false
                    }
                }
            };
            if leaf {
                if found.is_some_and(|f| f != v) {
                    return Err("a flag word made of more than one value from before the traversal");
                }
                found = Some(v);
            }
        }
        found.ok_or("a flag word made of no value from before the traversal")
    }

    /// `y`'s bits 5:2 for the 16 instance flag values, the instance dword
    /// it is made from otherwise of no effect; `ray`: a value made before the
    /// traversal ([`Self::ray_leaf`]) taken to hold this. Every leaf the
    /// fold takes as the instance's dword must be its flags dword on every
    /// path ([`Self::instance_flags_dword`]), with constant ray flags too.
    /// `at`: the insert ([`prove_v2`] proves the flags dword for the lanes
    /// that run it).
    fn fold_insert(&self, y: Value, ray: Option<(Value, u32)>, at: Option<Site>) -> Result<Rows, &'static str> {
        let mut rows = [(0i32, 0u32); 16];
        for (f, row) in rows.iter_mut().enumerate() {
            let mut seen = None;
            for junk in [0u32, 0x00ff_ffff, 0x00a5_5a5a, 0x0012_3480] {
                let mut leaves = Vec::new();
                let x = (f as u32) << 24 | junk;
                let v = self
                    .eval(y, x, ray, &mut leaves, 64)
                    .ok_or("a flag word the fold does not follow")?;
                let flags = |l: Value| {
                    self.instance_flags_dword(l)
                        || self.v2 && at.is_some_and(|at| self.v2_flags_dword(l, at, y))
                };
                if !leaves.iter().all(|&l| flags(l)) {
                    return Err("a flag word from a dword that is not the instance's flags");
                }
                if seen.is_some_and(|s| s != v) {
                    return Err("a flag word made of more than the flags byte");
                }
                seen = Some(v);
            }
            let v = seen.unwrap_or(0);
            let cull = ((v >> 2 & 3) as i32) << 30 >> 30;
            *row = (cull, v >> 4 & 3);
        }
        Ok(rows)
    }

    /// Value `v` with its one varying leaf (a loaded dword or a value from
    /// before the loop, the same throughout) equal to `x`, and `ray`'s value
    /// (if any) equal to its number. `leaves`: each value taken as that
    /// leaf, the first the one the others are checked against.
    fn eval(
        &self,
        v: Value,
        x: u32,
        ray: Option<(Value, u32)>,
        leaves: &mut Vec<Value>,
        depth: u32,
    ) -> Option<u32> {
        let key = |v: Value| self.origin(v).ok_or(v);
        let leaf_value = |leaves: &mut Vec<Value>| match leaves.first() {
            None => {
                leaves.push(v);
                Some(x)
            }
            Some(&l) if l == v || key(l) == key(v) => {
                if !leaves.contains(&v) {
                    leaves.push(v);
                }
                Some(x)
            }
            Some(_) => None,
        };
        if depth == 0 {
            return None;
        }
        if let Some((r, rx)) = ray
            && r == v
        {
            return Some(rx);
        }
        let Some(&s) = self.defs.get(&v) else {
            return leaf_value(leaves);
        };
        let inst = self.inst(s);
        if is_load(inst.name()) {
            return leaf_value(leaves);
        }
        if inst.writes.first().map(|w| w.1) != Some(v) {
            return None;
        }
        let (src, sdwa) = match &inst.fields {
            Fields::Valu(u)
                if u.dpp.is_none() && u.neg == 0 && u.abs == 0 && u.omod == 0 && !u.clamp =>
            {
                if u.sdwa.is_some_and(|s| s.dst_sel != 6) {
                    return None;
                }
                (&u.src[..], u.sdwa)
            }
            Fields::Sop { src, .. } => (&src[..], None),
            _ => return None,
        };
        let mut a = Vec::with_capacity(src.len());
        for (k, op) in src.iter().enumerate() {
            let mut n = match arg(inst, op)? {
                Arg::Const(c) => c,
                Arg::Value(w) => self.eval(w, x, ray, leaves, depth - 1)?,
            };
            if let Some(s) = sdwa
                && k < 2
            {
                let sext = s.sext >> k & 1 != 0;
                n = match s.src_sel[k] {
                    sel @ 0..=3 => {
                        let b = n >> (8 * sel) & 0xff;
                        if sext { b as u8 as i8 as i32 as u32 } else { b }
                    }
                    sel @ 4..=5 => {
                        let h = n >> (16 * (sel - 4)) & 0xffff;
                        if sext {
                            h as u16 as i16 as i32 as u32
                        } else {
                            h
                        }
                    }
                    _ => n,
                };
            }
            a.push(n);
        }
        let i24 = |x: u32| ((x << 8) as i32) >> 8;
        let r = match (inst.name(), &a[..]) {
            ("v_mov_b32" | "s_mov_b32", [x]) => *x,
            ("v_not_b32" | "s_not_b32", [x]) => !x,
            ("v_lshrrev_b32", [s, x]) | ("s_lshr_b32", [x, s]) => x >> (s & 31),
            ("v_lshlrev_b32", [s, x]) | ("s_lshl_b32", [x, s]) => x << (s & 31),
            ("v_ashrrev_i32", [s, x]) | ("s_ashr_i32", [x, s]) => ((*x as i32) >> (s & 31)) as u32,
            ("v_and_b32" | "s_and_b32", [x, y]) => x & y,
            ("v_or_b32" | "s_or_b32", [x, y]) => x | y,
            ("v_xor_b32" | "s_xor_b32", [x, y]) => x ^ y,
            ("v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32", [x, y]) => {
                x.wrapping_add(*y)
            }
            ("v_sub_nc_u32" | "s_sub_u32" | "s_sub_i32", [x, y]) => x.wrapping_sub(*y),
            ("v_bfe_u32", [x, o, w]) => bfe_value(*x, *o, w & 31, false),
            ("v_bfe_i32", [x, o, w]) => bfe_value(*x, *o, w & 31, true),
            ("s_bfe_u32", [x, c]) => bfe_value(*x, *c, c >> 16 & 0x7f, false),
            ("s_bfe_i32", [x, c]) => bfe_value(*x, *c, c >> 16 & 0x7f, true),
            ("v_bfi_b32", [m, x, y]) => m & x | !m & y,
            ("v_mul_i32_i24", [x, y]) => i24(*x).wrapping_mul(i24(*y)) as u32,
            ("v_mul_u32_u24", [x, y]) => (x & 0xff_ffff).wrapping_mul(y & 0xff_ffff),
            ("s_mul_i32" | "v_mul_lo_u32", [x, y]) => x.wrapping_mul(*y),
            ("v_and_or_b32", [x, m, y]) => x & m | y,
            ("v_lshl_or_b32", [x, s, y]) => x << (s & 31) | y,
            ("v_lshl_add_u32", [x, s, y]) => (x << (s & 31)).wrapping_add(*y),
            ("v_or3_b32", [x, y, z]) => x | y | z,
            _ => return None,
        };
        Some(r)
    }

    /// Whether the judge short-circuits on opacity: `v_and_or_b32 x, t, 1,
    /// o` (or commuted `1, t, o`) with `o` the opacity field of a flag word,
    /// and `x` compared with 1.
    fn short_circuit(&self, words: &[(Value, Arg)]) -> bool {
        let made: FxHashSet<Value> = words.iter().map(|w| w.0).collect();
        let opacity: FxHashSet<Value> = self
            .field_reads("v_bfe_u32", 4)
            .into_iter()
            .filter(|&(_, w)| {
                self.word_web(w)
                    .is_ok_and(|web| web.iter().any(|v| made.contains(v)))
            })
            .filter_map(|(s, _)| self.inst(s).writes.first().map(|w| w.1))
            .collect();
        let mut tests = FxHashSet::default();
        for (_, inst) in self.body_insts() {
            if inst.name() != "v_and_or_b32" {
                continue;
            }
            let Some([a, b, o]) = plain_src(inst) else {
                continue;
            };
            let load_and_one = |t: &Operand, one: &Operand| {
                constant(one) == Some(1)
                    && matches!(arg(inst, t), Some(Arg::Value(v)) if self.loaded_dword(v).is_some())
            };
            if (load_and_one(a, b) || load_and_one(b, a))
                && matches!(arg(inst, o), Some(Arg::Value(o)) if opacity.contains(&o))
                && let Some(w) = inst.writes.first()
            {
                tests.insert(w.1);
            }
        }
        self.body_insts().any(|(_, inst)| {
            let n = inst.name();
            (n.starts_with("v_cmp_ne_u32")
                || n.starts_with("v_cmpx_ne_u32")
                || n.starts_with("v_cmp_eq_u32")
                || n.starts_with("v_cmpx_eq_u32")
                || n.starts_with("v_cmp_ne_i32")
                || n.starts_with("v_cmpx_ne_i32")
                || n.starts_with("v_cmp_eq_i32")
                || n.starts_with("v_cmpx_eq_i32"))
                && plain_src(inst).is_some_and(|src| {
                    let ones = src.iter().filter(|op| constant(op) == Some(1)).count();
                    let tested = src.iter().any(
                        |op| matches!(arg(inst, op), Some(Arg::Value(v)) if tests.contains(&v)),
                    );
                    ones == 1 && tested
                })
        })
    }

    /// The loop's selections of its state: `v_cndmask_b32 s, 0, 3, c` or
    /// `3, 0`: (site, s, c).
    fn state_selects(&self) -> Vec<(Site, Value, Value)> {
        let mut out = Vec::new();
        for (s, inst) in self.body_insts() {
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Some([a, b, c]) = plain_src(inst) else {
                continue;
            };
            let pair = (constant(a), constant(b));
            if !matches!(pair, (Some(0), Some(3)) | (Some(3), Some(0))) {
                continue;
            }
            if let (Some(w), Some(Arg::Value(c))) = (inst.writes.first(), arg(inst, c)) {
                out.push((s, w.1, c));
            }
        }
        out
    }

    /// A selection of the state that ends the lane's search
    /// ([`Self::state_selects`]) whose result the loop tests against 3 (its
    /// "go on"): the search ends where the judge accepts. `None` where
    /// anything between the selections and the loop's tests may pick "go
    /// on" instead ([`Self::ends_unaltered`]).
    fn end_of_search(&self) -> Option<(Site, Value, Value)> {
        let ends = self.end_selects();
        if !self.ends_unaltered(&ends) {
            return None;
        }
        ends.into_iter().next()
    }

    /// Whether every test of the loop's state against 3 that one of `ends`
    /// reaches ([`Self::forward_web`]) reads, through copies and phis, only
    /// `ends`' results: no other selection (`force ? 3 : s`), no phi from a
    /// path without an end selection, no constant can pick "go on" where an
    /// end selection picked "end"; and the loop goes round only on such a
    /// test ([`Self::goes_round_on_go_on`]).
    fn ends_unaltered(&self, ends: &[(Site, Value, Value)]) -> bool {
        let end: FxHashSet<Value> = ends.iter().map(|e| e.1).collect();
        let mut web = FxHashSet::default();
        for &(_, s, _) in ends {
            web.extend(self.forward_web(s));
        }
        self.goes_round_on_go_on(&end) && self.body_insts().all(|(_, inst)| {
            if !inst.name().starts_with("v_cmp") {
                return true;
            }
            let Some(src) = plain_src(inst) else {
                return true;
            };
            if !src.iter().any(|op| constant(op) == Some(3)) {
                return true;
            }
            src.iter().all(|op| match arg(inst, op) {
                Some(Arg::Value(v)) if web.contains(&v) => self.only_from(v, &end),
                _ => true,
            })
        })
    }

    /// Whether the judge loop goes round only where its state is "go on":
    /// every edge back to its header is a `s_cbranch_vccnz` / `vccz` whose
    /// VCC one compare of the state against 3 wrote ([`Self::state_test`]),
    /// to the header exactly where the state is 3. A predicate combined
    /// with the compare (`vcc |= force`), a jump back, a branch on anything
    /// else, or the other polarity is not.
    fn goes_round_on_go_on(&self, end: &FxHashSet<Value>) -> bool {
        let headers: Vec<usize> = self
            .body
            .iter()
            .copied()
            .filter(|&b| self.p.blocks[b].preds.iter().any(|p| !self.body.contains(p)))
            .collect();
        let [header] = headers[..] else {
            return false;
        };
        let mut back = false;
        for &b in self.body {
            let block = &self.p.blocks[b];
            let Exit::Branch { taken, not_taken } = block.exit else {
                if block.exit.successors().contains(&header) {
                    return false;
                }
                continue;
            };
            if taken != header && not_taken != header {
                continue;
            }
            let Some(branch) = block.insts.last() else {
                return false;
            };
            let on_set = match branch.name() {
                "s_cbranch_vccnz" => true,
                "s_cbranch_vccz" => false,
                _ => return false,
            };
            let Some(eq) = self.state_test(branch, end) else {
                return false;
            };
            // VCC holds where the state is 3 for `eq`; the branch is taken
            // where VCC is `on_set`.
            let (round, out) = if on_set == eq { (taken, not_taken) } else { (not_taken, taken) };
            if round != header || out == header {
                return false;
            }
            back = true;
        }
        back
    }

    /// For a branch on VCC: `Some(true)` where every dword of VCC it reads
    /// one `v_cmp_eq_{u32,i32}` of 3 and a value only of `end` (through
    /// copies and phis, [`Self::only_from`]) wrote, `Some(false)` for
    /// `v_cmp_ne`; `None` for anything else.
    fn state_test(&self, branch: &ir::Inst, end: &FxHashSet<Value>) -> Option<bool> {
        let mut at = None;
        for &(_, v) in &branch.reads {
            let &s = self.defs.get(&v)?;
            if at.is_some_and(|a| a != s) {
                return None;
            }
            at = Some(s);
        }
        let inst = self.inst(at?);
        let (cmp, ty) = inst.name().strip_prefix("v_cmp_")?.split_once('_')?;
        if !(ty.starts_with("u32") || ty.starts_with("i32")) {
            return None;
        }
        let eq = match cmp {
            "eq" => true,
            "ne" => false,
            _ => return None,
        };
        let src = plain_src(inst)?;
        let (x, y) = (src.first()?, src.get(1)?);
        let state = match (constant(x), constant(y)) {
            (Some(3), None) => y,
            (None, Some(3)) => x,
            _ => return None,
        };
        match arg(inst, state)? {
            Arg::Value(v) if self.only_from(v, end) => Some(eq),
            _ => None,
        }
    }

    /// Whether `v` is, through copies and phis, only values of `end`; a
    /// copy under a narrowed EXEC keeps the register's old value in the
    /// lanes it leaves out ([`Self::kept_old`]): that must be too, the old
    /// value an end selection itself keeps under a narrowed EXEC included.
    fn only_from(&self, v: Value, end: &FxHashSet<Value>) -> bool {
        let mut seen = FxHashSet::default();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                return false;
            }
            if end.contains(&v) {
                match self.defs.get(&v).and_then(|&s| self.kept_old(s, v)) {
                    Some(Some(old)) => todo.push(old),
                    Some(None) => return false,
                    None => {}
                }
                continue;
            }
            if let Some((_, phi)) = self.any_phi(v) {
                todo.extend(phi.args.iter().copied());
                continue;
            }
            let Some(&s) = self.defs.get(&v) else {
                return false;
            };
            match self.kept_old(s, v) {
                Some(Some(old)) => todo.push(old),
                Some(None) => return false,
                None => {}
            }
            let inst = self.inst(s);
            match (inst.name(), plain_src(inst)) {
                ("v_mov_b32" | "s_mov_b32", Some([x])) => match arg(inst, x) {
                    Some(Arg::Value(x)) => todo.push(x),
                    _ => return false,
                },
                _ => return false,
            }
        }
        true
    }

    /// Every selection of [`Self::end_of_search`]'s kind.
    fn end_selects(&self) -> Vec<(Site, Value, Value)> {
        self.state_selects()
            .into_iter()
            .filter(|&(_, s, _)| {
                let web = self.forward_web(s);
                self.body_insts().any(|(_, inst)| {
                    inst.name().starts_with("v_cmp")
                        && plain_src(inst).is_some_and(|src| {
                            src.iter().any(|op| constant(op) == Some(3))
                                && src.iter().any(
                                    |op| matches!(arg(inst, op), Some(Arg::Value(v)) if web.contains(&v)),
                                )
                        })
                })
            })
            .collect()
    }

    /// Whether the title ends its search exactly where the ray's flags
    /// `ray` hold `ACCEPT_FIRST_HIT_AND_END_SEARCH`: there is a selection
    /// that ends it ([`Self::end_selects`]), and every one selects "end"
    /// (0) where `(ray & 0x4) != 0` and "go on" (3) where it is 0. Anything
    /// else (an unconditional end, another predicate, the other polarity,
    /// a later selection or phi that may pick "go on" over "end",
    /// [`Self::ends_unaltered`]) leaves the query's
    /// `ACCEPT_FIRST_HIT_AND_END_SEARCH` off.
    fn ends_on_ray_bit(&self, ray: Value) -> bool {
        let ends = self.end_selects();
        !ends.is_empty()
            && self.ends_unaltered(&ends)
            && ends.iter().all(|&(s, _, c)| {
                let Some([a, _, _]) = plain_src(self.inst(s)) else {
                    return false;
                };
                // `v_cndmask_b32 s, a, b, c` is `b` where `c` holds: `3, 0`
                // ends where `c` holds, `0, 3` where it does not.
                let ends_where_c = constant(a) == Some(3);
                self.ray_bit_test(c, ray) == Some(ends_where_c)
            })
    }

    /// For a condition `c` an integer compare (not `v_cmpx`, which writes
    /// the exec mask) makes of the ray's bit `0x4` and a constant:
    /// `Some(true)` where `c` holds exactly when `(ray & 0x4) != 0`,
    /// `Some(false)` where exactly when it is 0.
    fn ray_bit_test(&self, c: Value, ray: Value) -> Option<bool> {
        let &s = self.defs.get(&c)?;
        let inst = self.inst(s);
        let (cmp, ty) = inst.name().strip_prefix("v_cmp_")?.split_once('_')?;
        if !(ty.starts_with("u32") || ty.starts_with("i32")) {
            return None;
        }
        let src = plain_src(inst)?;
        let (x, y) = (src.first()?, src.get(1)?);
        let (k, t) = match (constant(x), constant(y)) {
            (Some(k), None) => (k, y),
            (None, Some(k)) => (k, x),
            _ => return None,
        };
        let Some(Arg::Value(t)) = arg(inst, t) else {
            return None;
        };
        let set = self.ray_bit(t, ray)?;
        match (cmp, k) {
            ("ne", 0) => Some(true),
            ("eq", 0) => Some(false),
            ("eq", k) if k == set => Some(true),
            ("ne", k) if k == set => Some(false),
            _ => None,
        }
    }

    /// For a value `t` that is the ray's bit `0x4` alone (through copies):
    /// what `t` is where the bit is set (`ray & 4`: 4; a one-bit extract: 1).
    fn ray_bit(&self, mut t: Value, ray: Value) -> Option<u32> {
        for _ in 0..16 {
            let &s = self.defs.get(&t)?;
            let inst = self.inst(s);
            let src = plain_src(inst)?;
            let is_ray = |op: &Operand| matches!(arg(inst, op), Some(Arg::Value(r)) if r == ray);
            match (inst.name(), src) {
                ("v_mov_b32" | "s_mov_b32", [x]) => match arg(inst, x)? {
                    Arg::Value(v) => t = v,
                    Arg::Const(_) => return None,
                },
                ("v_and_b32" | "s_and_b32", [a, b]) => {
                    let ok = (constant(a) == Some(4) && is_ray(b)) || (constant(b) == Some(4) && is_ray(a));
                    return ok.then_some(4);
                }
                ("v_bfe_u32", [x, o, w]) => {
                    let ok = is_ray(x) && constant(o) == Some(2) && constant(w) == Some(1);
                    return ok.then_some(1);
                }
                ("s_bfe_u32", [x, c]) => {
                    let ok = is_ray(x) && constant(c) == Some(2 | 1 << 16);
                    return ok.then_some(1);
                }
                _ => return None,
            }
        }
        None
    }

    /// `v` and the loop's values it flows into as is: phis, copies, and
    /// selections it is a source of.
    fn forward_web(&self, v: Value) -> FxHashSet<Value> {
        let mut web = FxHashSet::from_iter([v]);
        loop {
            let before = web.len();
            for &b in self.body {
                let block = &self.p.blocks[b];
                for phi in &block.phis {
                    if phi.args.iter().any(|a| web.contains(a)) {
                        web.insert(phi.value);
                    }
                }
                for inst in &block.insts {
                    let Some(src) = plain_src(inst) else { continue };
                    let data = match inst.name() {
                        "v_mov_b32" => &src[..src.len().min(1)],
                        "v_cndmask_b32" => &src[..src.len().min(2)],
                        _ => continue,
                    };
                    if data
                        .iter()
                        .any(|op| matches!(arg(inst, op), Some(Arg::Value(x)) if web.contains(&x)))
                        && let Some(w) = inst.writes.first()
                    {
                        web.insert(w.1);
                    }
                }
            }
            if web.len() == before {
                return web;
            }
        }
    }

    /// Whether the judge accepts any triangle: the loop reads nothing a
    /// judge could test a triangle by beyond its distance and facing: no
    /// texture, no buffer, no descriptor (scalar loads), no opacity field;
    /// its global loads are node memory (metadata, transforms, its stack).
    fn accepts_any(&self) -> bool {
        if !self.field_reads("v_bfe_u32", 4).is_empty() {
            return false;
        }
        !self.body_insts().any(|(_, inst)| {
            let name = inst.name();
            match inst.fields {
                Fields::Image { .. } => !name.starts_with("image_bvh"),
                Fields::Buffer { .. } | Fields::Smem { .. } => true,
                Fields::Flat { .. } => !name.starts_with("global_load"),
                _ => false,
            }
        })
    }
}

/// The ray's face culling whose DXR behaviour gives every row's cull field:
/// none when the instance disables culling (flag 1), else the ray's facing,
/// flipped by a counter-clockwise instance (flag 2).
fn match_cull(rows: &Rows) -> Option<Cull> {
    [(Cull::None, 0), (Cull::Back, 1), (Cull::Front, -1)]
        .into_iter()
        .find(|&(_, base)| {
            rows.iter().enumerate().all(|(f, row)| {
                let want = if f & 1 != 0 {
                    0
                } else if f & 2 != 0 {
                    -base
                } else {
                    base
                };
                row.0 == want
            })
        })
        .map(|c| c.0)
}

/// The ray's opacity override whose DXR behaviour gives every row's opacity
/// field: the ray's, else the instance's (flags 4 opaque, 8 not opaque).
fn match_opacity(rows: &Rows) -> Option<Opacity> {
    [
        (Opacity::None, None),
        (Opacity::ForceOpaque, Some(1)),
        (Opacity::ForceNonOpaque, Some(2)),
    ]
    .into_iter()
    .find(|&(_, forced)| {
        rows.iter()
            .enumerate()
            .all(|(f, row)| row.1 == forced.unwrap_or((f as u32) >> 2 & 3))
    })
    .map(|o| o.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays::taint::asm::{Asm, Src, Src::*, site};

    /// [`super::site_flags`] with `p`'s own structure.
    fn site_flags(p: &Program, res: &Resources, site: Site) -> Option<SiteFlags> {
        let lanes = crate::structure::structure(p).ok();
        super::site_flags(p, res, &Prep::new(p, lanes.as_ref()), site)
    }

    /// [`super::site_dynamic_flags`] with `p`'s own structure.
    fn site_dynamic_flags(p: &Program, res: &Resources, site: Site) -> Option<DynamicFlags> {
        let lanes = crate::structure::structure(p).ok();
        super::site_dynamic_flags(p, res, &Prep::new(p, lanes.as_ref()), site)
    }

    /// [`super::analyze`] with `p`'s own structure.
    fn analyze(p: &Program, res: &Resources, site: Site) -> Option<Analysis> {
        let lanes = crate::structure::structure(p).ok();
        super::analyze(p, res, &Prep::new(p, lanes.as_ref()), site)
    }

    /// Bits of the ray's flags set beside a combo's: none of them changes
    /// the combo ([`combo_of`]) or the run-time lookup.
    const RAY_JUNK: [u32; 8] = [
        0,
        !DYNAMIC_RAY_BITS,
        0xa5a5_a5a5 & !DYNAMIC_RAY_BITS,
        0x5a5a_5a5a & !DYNAMIC_RAY_BITS,
        ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
        0x8,
        0x40 | 0x80,
        0x100 | ray::SKIP_PROCEDURAL_PRIMITIVES,
    ];

    fn build(a: &Asm) -> Program {
        ir::build(&a.bytes(), false, 64).unwrap()
    }

    /// Resources naming the node test at `at` a title-memory one.
    fn title_memory(p: &Program, at: usize) -> Resources {
        let mut res = Resources::default();
        res.bvh.push((
            site(p, at),
            BvhNodes::Memory {
                word1: 0x8000_0000,
                word3: 0x8900_03ff,
            },
        ));
        res
    }

    /// The title's flag word from the instance flags dword in `v[flags]`
    /// (`[instance + 52]`), as the shadow programs make it: the facing sign
    /// unless culling is disabled, times the ray's cull factor `ray_cull`,
    /// and the opacity: `opacity` (the instance's bits 3:2 when `None`).
    /// Leaves the insert in `v5` and the word in `v7`.
    fn flag_word(a: &mut Asm, flags: u8, ray_cull: Src, opacity: Option<i32>) -> usize {
        a.vop2("v_lshrrev_b32", 2, K(24), flags);
        a.vop2("v_xor_b32", 3, K(1), 2);
        a.vop3("v_bfe_i32", 3, &[V(3), K(0), K(2)]);
        a.vop2("v_and_b32", 4, K(1), 3);
        a.vop2("v_mul_i32_i24", 5, V(3), 4);
        a.vop2("v_mul_i32_i24", 5, ray_cull, 5);
        a.vop2("v_and_b32", 5, K(3), 5);
        match opacity {
            None => a.vop2("v_and_b32", 6, K(12), 2),
            Some(o) => a.vop1("v_mov_b32", 6, K(o)),
        };
        a.vop2("v_or_b32", 5, V(6), 5);
        a.vop2("v_lshlrev_b32", 5, K(2), 5);
        a.vop3("v_bfi_b32", 7, &[K(60), V(5), V(8)])
    }

    /// The title's flag word with the ray's flags in `v[cull_ray]` (its
    /// culling) and `v[opacity_ray]` (its opacity) at run time, as D3D12
    /// `RAY_FLAG_*`: the facing sign as [`flag_word`]'s times the ray's cull
    /// factor (`0x10` 1, `0x20` -1, neither or both 0), and the ray's
    /// opacity override (`0x1` 1, `0x2` 2, both 3) over the instance's;
    /// `opacity`: a constant opacity field instead (bits 3:2). Leaves the
    /// insert in `v5` and the word in `v7`.
    /// `junk`: the opacity also forced opaque where `(ray & 0x4c) == 0x0c`
    /// of `v[opacity_ray]` (bits beside the culling and opacity flags, which
    /// no sample of other bits need hit).
    fn dynamic_flag_word(
        a: &mut Asm,
        flags: u8,
        cull_ray: u8,
        opacity_ray: u8,
        opacity: Option<i32>,
        junk: bool,
    ) -> usize {
        a.vop2("v_lshrrev_b32", 2, K(24), flags);
        a.vop2("v_xor_b32", 3, K(1), 2);
        a.vop3("v_bfe_i32", 3, &[V(3), K(0), K(2)]);
        a.vop2("v_and_b32", 4, K(1), 3);
        a.vop2("v_mul_i32_i24", 5, V(3), 4);
        a.vop3("v_bfe_u32", 9, &[V(cull_ray), K(4), K(1)]);
        a.vop3("v_bfe_u32", 10, &[V(cull_ray), K(5), K(1)]);
        a.vop2("v_sub_nc_u32", 9, V(9), 10);
        a.vop2("v_mul_i32_i24", 5, V(9), 5);
        a.vop2("v_and_b32", 5, K(3), 5);
        match opacity {
            None => {
                // keep = no override: 1 - ((o | o >> 1) & 1), o = ray & 3
                a.vop2("v_and_b32", 11, K(3), opacity_ray);
                a.vop2("v_lshrrev_b32", 12, K(1), 11);
                a.vop2("v_or_b32", 12, V(12), 11);
                a.vop2("v_and_b32", 12, K(1), 12);
                a.vop2("v_sub_nc_u32", 12, K(1), 12);
                a.vop2("v_and_b32", 6, K(12), 2);
                a.vop2("v_mul_u32_u24", 6, V(12), 6);
                a.vop2("v_lshlrev_b32", 11, K(2), 11);
                a.vop2("v_or_b32", 6, V(11), 6);
            }
            Some(o) => {
                a.vop1("v_mov_b32", 6, K(o));
            }
        }
        if junk {
            // match = 1 - ((t | -t) >> 31), t = (ray & 0x4c) ^ 0x0c
            a.vop2("v_and_b32", 16, Lit(0x4c), opacity_ray);
            a.vop2("v_xor_b32", 16, K(12), 16);
            a.vop2("v_sub_nc_u32", 17, K(0), 16);
            a.vop2("v_or_b32", 16, V(17), 16);
            a.vop2("v_lshrrev_b32", 16, K(31), 16);
            a.vop2("v_xor_b32", 16, K(1), 16);
            a.vop2("v_or_b32", 6, V(16), 6);
        }
        a.vop2("v_or_b32", 5, V(6), 5);
        a.vop2("v_lshlrev_b32", 5, K(2), 5);
        a.vop3("v_bfi_b32", 7, &[K(60), V(5), V(8)])
    }

    /// A node test and the address of the node its first result names in
    /// `v20` (`(ptr >> 3) << 6`), as the title addresses an instance node.
    fn node_address(a: &mut Asm) {
        a.bvh64(30, 40, 0);
        a.vop2("v_lshrrev_b32", 20, K(3), 30);
        a.vop2("v_lshlrev_b32", 20, K(6), 20);
    }

    /// [`node_address`], then the instance flags dword in `v1` (byte 52).
    fn instance_flags_load(a: &mut Asm) -> usize {
        node_address(a);
        a.global("global_load_dword", 1, 20, 0, 52)
    }

    /// The node tests of `p`.
    fn node_tests(p: &Program) -> Vec<Site> {
        let mut out = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name().starts_with("image_bvh") {
                    out.push((b, i));
                }
            }
        }
        out
    }

    /// The fold of the insert of the flag word made at `at`.
    fn fold_at(p: &Program, at: usize) -> Result<Rows, &'static str> {
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let lanes = crate::structure::structure(p).ok();
        let prep = Prep::new(p, lanes.as_ref());
        let cx = Cx::new(p, &prep, &all, &all, false, &node_tests(p));
        let bfi = cx.inst(site(p, at));
        let Some(Arg::Value(y)) = arg(bfi, &plain_src(bfi).unwrap()[1]) else {
            panic!()
        };
        cx.fold_insert(y, None, None)
    }

    #[test]
    fn the_flag_word_folds_to_the_rays_culling_on_all_16_instance_flags() {
        for (factor, want) in [(0, Cull::None), (1, Cull::Back), (-1, Cull::Front)] {
            let mut a = Asm::default();
            instance_flags_load(&mut a);
            let at = flag_word(&mut a, 1, K(factor), None);
            a.end();
            let p = build(&a);
            let rows = fold_at(&p, at).unwrap();
            assert_eq!(match_cull(&rows), Some(want), "factor {factor}");
            assert_eq!(match_opacity(&rows), Some(Opacity::None));
            // Disabled culling (flag 1) gives no culling; counter-clockwise
            // (flag 2) flips the face.
            assert_eq!(rows[1].0, 0);
            assert_eq!(rows[2].0, -rows[0].0);
            // The instance's opacity: 4 forces opaque, 8 not opaque.
            assert_eq!((rows[4].1, rows[8].1), (1, 2));
        }
    }

    #[test]
    fn a_constant_opacity_folds_to_the_rays_override() {
        for (o, want) in [(4, Opacity::ForceOpaque), (8, Opacity::ForceNonOpaque)] {
            let mut a = Asm::default();
            instance_flags_load(&mut a);
            let at = flag_word(&mut a, 1, K(0), Some(o));
            a.end();
            let p = build(&a);
            assert_eq!(match_opacity(&fold_at(&p, at).unwrap()), Some(want));
        }
    }

    #[test]
    fn ray_flags_in_a_register_do_not_fold() {
        let mut a = Asm::default();
        instance_flags_load(&mut a);
        // The ray's cull factor from another loaded dword: two leaves.
        a.global("global_load_dword", 9, 22, 0, 0);
        let at = flag_word(&mut a, 1, V(9), None);
        a.end();
        assert!(fold_at(&build(&a), at).is_err());
        // A word from no load at all (an input): not the instance's flags.
        let mut a = Asm::default();
        let at = flag_word(&mut a, 1, K(1), None);
        a.end();
        assert!(fold_at(&build(&a), at).is_err());
        // Byte 52 of an address no node test returned: not the instance's
        // flags either, with constant ray flags too.
        let mut a = Asm::default();
        a.bvh64(30, 40, 0);
        a.global("global_load_dword", 1, 20, 0, 52);
        let at = flag_word(&mut a, 1, K(1), None);
        a.end();
        assert!(fold_at(&build(&a), at).is_err());
    }

    #[test]
    fn no_rows_match_a_title_culling_that_is_no_ray_flag() {
        let mut rows = [(0, 0); 16];
        for (f, row) in rows.iter_mut().enumerate() {
            // Culls back faces even where the instance disables culling.
            *row = (if f & 2 != 0 { -1 } else { 1 }, (f as u32) >> 2 & 3);
        }
        assert_eq!(match_cull(&rows), None);
        rows[0].1 = 3;
        assert_eq!(match_opacity(&rows), None);
    }

    /// What the judge does in [`judge_loop`].
    #[derive(Clone, Copy)]
    struct Judge {
        masks: &'static [u32],
        /// The DXR opaque short circuit on the triangle's `+48` bit 0.
        short_circuit: bool,
        /// The state "end" (0) against "go on" (3) on acceptance.
        first_hit: bool,
        /// A material table read in the loop.
        material: bool,
        ray_cull: i32,
        /// Where the flag word takes the ray's flags from.
        ray: RayFlags,
        /// A constant opacity field of the flag word (bits 3:2).
        opacity: Option<i32>,
        /// What selects the state "end" where `first_hit`.
        end: End,
        /// The byte of the instance node the flags dword is loaded from.
        flags_byte: i16,
        /// [`dynamic_flag_word`]'s `junk`.
        junk: bool,
        /// The flag word goes through `v_readfirstlane_b32` before its
        /// fields are read (every lane gets the first lane's word).
        broadcast: bool,
        /// After the end selection, `state = force_continue ? 3 : state`
        /// (`force_continue` an input, `v19 != 0`).
        force_continue: bool,
        /// How the flags dword is loaded.
        flags_load: FlagsLoad,
        /// A flag word set before the loop: the loop then reads its fields
        /// at the top (a phi of this and the loop's insert) and makes the
        /// word after its end selection.
        pre_word: Option<PreWord>,
        /// A second mask literal and-ed with `s_load_dword s52, s[22:23],
        /// 48` plus offset register `s4`, an input (any byte).
        scalar_mask: Option<u32>,
        /// The loop goes round on `vcc = (state == 3) | force_continue`
        /// (`v19 != 0`) instead of the compare alone.
        or_continue: bool,
        /// A global flags load's address is the input `v20`, not the
        /// node the node test returned ([`node_address`]).
        unrelated_base: bool,
        /// Where `first_hit`: `v61 = 3` before the end selection, then
        /// `v61 = state`, and the loop tests `v61`; `true`: the copy under
        /// an EXEC narrowed to `v21 != 0` and restored (the lanes left out
        /// keep 3).
        state_copy: Option<bool>,
        /// The flag word register `v7` set from a lane broadcast before the
        /// loop (`v_readfirstlane_b32 s40, v19; v_mov_b32 v7, s40`), the
        /// loop's word made over it; `true`: under an EXEC narrowed to
        /// `v21 != 0` and restored before its fields are read (the lanes
        /// left out keep the broadcast).
        word_over_broadcast: Option<bool>,
        /// The flags load's address `v_cndmask_b32 v20, v25, v20, v21 != 0`:
        /// the node's in some lanes, the input `v25`'s in the others.
        select_base: bool,
        /// Where [`End::RayBit`]: the end selection (and its compare) under
        /// an EXEC narrowed to `v21 != 0`, restored before the loop's test
        /// (the lanes left out keep the state, 3 before the loop).
        end_narrowed: bool,
        /// `v_mov_b32 v7, 0` before the loop, and the loop's flag word made
        /// over it under an EXEC narrowed to `v21 != 0` and restored (the
        /// lanes left out keep the zero, or an earlier round's word).
        insert_over_zero: bool,
    }

    /// `v_cmp_ne_u32 vcc, 0, v21; s_and_saveexec_b64 s[42:43], vcc`: EXEC
    /// narrowed to the lanes where `v21 != 0`, until [`restore_exec`].
    fn narrow_exec(a: &mut Asm) {
        a.vopc("v_cmp_ne_u32", K(0), 21);
        a.sop1("s_and_saveexec_b64", 42, Vcc);
    }

    /// `s_mov_b64 exec, s[42:43]`: [`narrow_exec`]'s EXEC restored.
    fn restore_exec(a: &mut Asm) {
        a.sop1("s_mov_b64", 126, S(42));
    }

    /// How [`judge_loop`] loads the instance flags dword (at
    /// [`Judge::flags_byte`]).
    #[derive(Clone, Copy)]
    enum FlagsLoad {
        /// `global_load_dword v1`.
        Global,
        /// `s_load_dword s50` and a copy to `v1`.
        Scalar,
        /// The same with offset register `s4`: set to the constant before
        /// the loop, or an input (`None`, of no known value).
        ScalarOffset(Option<i32>),
    }

    /// [`judge_loop`]'s flag word before the loop.
    #[derive(Clone, Copy)]
    enum PreWord {
        /// `v_mov_b32 v7, 0`.
        Zero,
        /// `v_readfirstlane_b32 s40, v19; v_mov_b32 v7, s40`.
        Broadcast,
        /// [`Self::Broadcast`], then `v_mov_b32 v7, 0` under an EXEC
        /// narrowed to `v21 != 0` and restored: the lanes left out keep
        /// the broadcast.
        NarrowedZero,
    }

    /// What selects [`judge_loop`]'s state "end" (0) against "go on" (3).
    #[derive(Clone, Copy)]
    enum End {
        /// The judge's last compare: the search ends where it accepts.
        Judge,
        /// The ray's `ACCEPT_FIRST_HIT_AND_END_SEARCH`: ends where
        /// `(ray & 0x4) != 0`.
        RayBit,
        /// The same test, the other polarity: ends where the bit is clear.
        RayBitClear,
    }

    /// The ray flags of [`judge_loop`]'s flag word.
    #[derive(Clone, Copy)]
    enum RayFlags {
        /// [`flag_word`] with the constant cull factor `ray_cull`.
        Folded,
        /// [`dynamic_flag_word`] of the input `v[RAY]` (and `v[RAY + 1]`
        /// for the opacity where `split`).
        Register { split: bool },
        /// [`dynamic_flag_word`] of `v[RAY]` set to the constant before the
        /// loop.
        Constant(u32),
    }

    /// The register of the ray's flags in [`judge_loop`].
    const RAY: u8 = 18;

    /// A per-lane traversal loop around one 64-bit node test, with the
    /// instance mask tests, the flag word, the short circuit and the state
    /// of `j`. Returns the program and the node test's byte.
    fn judge_loop(j: Judge) -> (Program, usize) {
        let mut a = Asm::default();
        a.vop1("v_mov_b32", 60, K(3));
        if let RayFlags::Constant(f) = j.ray {
            a.vop1("v_mov_b32", RAY, Lit(f));
        }
        if let FlagsLoad::ScalarOffset(Some(k)) = j.flags_load {
            a.sop1("s_mov_b32", 4, K(k));
        }
        match j.pre_word {
            Some(PreWord::Zero) => {
                a.vop1("v_mov_b32", 7, K(0));
            }
            Some(PreWord::Broadcast) => {
                a.vop1("v_readfirstlane_b32", 40, V(19));
                a.vop1("v_mov_b32", 7, S(40));
            }
            Some(PreWord::NarrowedZero) => {
                a.vop1("v_readfirstlane_b32", 40, V(19));
                a.vop1("v_mov_b32", 7, S(40));
                narrow_exec(&mut a);
                a.vop1("v_mov_b32", 7, K(0));
                restore_exec(&mut a);
            }
            None => {}
        }
        if j.word_over_broadcast.is_some() {
            a.vop1("v_readfirstlane_b32", 40, V(19));
            a.vop1("v_mov_b32", 7, S(40));
        }
        if j.insert_over_zero {
            a.vop1("v_mov_b32", 7, K(0));
        }
        let top = a.at();
        let test = a.bvh64(30, 40, 0);
        match j.flags_load {
            FlagsLoad::Global => {
                if !j.unrelated_base {
                    a.vop2("v_lshrrev_b32", 20, K(3), 30);
                    a.vop2("v_lshlrev_b32", 20, K(6), 20);
                }
                if j.select_base {
                    a.vopc("v_cmp_ne_u32", K(0), 21);
                    a.vop3("v_cndmask_b32", 20, &[V(25), V(20), Vcc]);
                }
                a.global("global_load_dword", 1, 20, 0, j.flags_byte);
            }
            FlagsLoad::Scalar | FlagsLoad::ScalarOffset(_) => {
                let soffset = match j.flags_load {
                    FlagsLoad::ScalarOffset(_) => 4,
                    _ => 0x7d,
                };
                a.smem_soffset("s_load_dword", 50, 20, i32::from(j.flags_byte), soffset);
                a.vop1("v_mov_b32", 1, S(50));
            }
        }
        a.global("global_load_dword", 9, 22, 0, 48);
        for &m in j.masks {
            a.vop2("v_and_b32", 10, Lit(m), 9);
            a.vopc("v_cmp_ne_u32", K(0), 10);
        }
        if let Some(m) = j.scalar_mask {
            a.smem_soffset("s_load_dword", 52, 22, 48, 4);
            a.sop2("s_and_b32", 53, Lit(m), S(52));
            a.sopc("s_cmp_lg_u32", S(53), K(0));
        }
        let word = |a: &mut Asm| match j.ray {
            RayFlags::Folded => {
                flag_word(a, 1, K(j.ray_cull), j.opacity);
            }
            RayFlags::Register { split } => {
                dynamic_flag_word(a, 1, RAY, RAY + u8::from(split), j.opacity, j.junk);
            }
            RayFlags::Constant(_) => {
                dynamic_flag_word(a, 1, RAY, RAY, j.opacity, j.junk);
            }
        };
        if j.pre_word.is_none() {
            let narrowed = j.word_over_broadcast == Some(true) || j.insert_over_zero;
            if narrowed {
                narrow_exec(&mut a);
            }
            word(&mut a);
            if narrowed {
                restore_exec(&mut a);
            }
        }
        if j.broadcast {
            a.vop1("v_readfirstlane_b32", 40, V(7));
            a.vop1("v_mov_b32", 7, S(40));
        }
        a.vop3("v_bfe_i32", 12, &[V(7), K(2), K(2)]);
        a.vop2("v_mul_i32_i24", 12, V(31), 12);
        a.vopc("v_cmp_gt_i32", K(0), 12);
        if j.short_circuit {
            a.global("global_load_dword", 13, 24, 0, 48);
            a.vop3("v_bfe_u32", 11, &[V(7), K(4), K(2)]);
            a.vop3("v_and_or_b32", 14, &[V(13), K(1), V(11)]);
            a.vopc("v_cmp_ne_u32", K(1), 14);
        }
        if j.material {
            // A material's alpha threshold from a table: a judge that reads memory.
            a.smem("s_load_dword", 16, 26, 4);
        }
        if j.first_hit {
            let ends = match j.end {
                End::Judge => [K(0), K(3)],
                End::RayBit | End::RayBitClear => {
                    if j.end_narrowed {
                        narrow_exec(&mut a);
                    }
                    a.vop2("v_and_b32", 17, K(4), RAY);
                    a.vopc("v_cmp_ne_u32", K(0), 17);
                    match j.end {
                        End::RayBit => [K(3), K(0)],
                        _ => [K(0), K(3)],
                    }
                }
            };
            if j.state_copy.is_some() {
                a.vop1("v_mov_b32", 61, K(3));
            }
            a.vop3("v_cndmask_b32", 60, &[ends[0], ends[1], Vcc]);
            if j.end_narrowed {
                restore_exec(&mut a);
            }
            if j.force_continue {
                a.vopc("v_cmp_ne_u32", K(0), 19);
                a.vop3("v_cndmask_b32", 60, &[V(60), K(3), Vcc]);
            }
            if let Some(narrowed) = j.state_copy {
                if narrowed {
                    narrow_exec(&mut a);
                }
                a.vop1("v_mov_b32", 61, V(60));
                if narrowed {
                    restore_exec(&mut a);
                }
            }
        } else {
            a.vop1("v_rcp_f32", 15, V(31));
            a.vop3("v_cndmask_b32", 50, &[V(50), V(15), Vcc]);
        }
        if j.pre_word.is_some() {
            word(&mut a);
        }
        let state = if j.first_hit && j.state_copy.is_some() { 61 } else { 60 };
        if j.or_continue {
            a.vopc("v_cmp_ne_u32", K(0), 19);
            a.sop1("s_mov_b64", 44, Vcc);
            a.vopc("v_cmp_eq_u32", K(3), state);
            a.sop2("s_or_b64", 106, Vcc, S(44));
        } else {
            a.vopc("v_cmp_eq_u32", K(3), state);
        }
        a.branch("s_cbranch_vccnz", top);
        a.end();
        (build(&a), test)
    }

    const D_FIRST: Judge = Judge {
        masks: &[0xd500_0000],
        short_circuit: true,
        first_hit: true,
        material: false,
        ray_cull: 1,
        ray: RayFlags::Folded,
        opacity: None,
        end: End::Judge,
        flags_byte: 52,
        junk: false,
        broadcast: false,
        force_continue: false,
        flags_load: FlagsLoad::Global,
        pre_word: None,
        scalar_mask: None,
        or_continue: false,
        unrelated_base: false,
        state_copy: None,
        word_over_broadcast: None,
        select_base: false,
        end_narrowed: false,
        insert_over_zero: false,
    };

    /// [`D_FIRST`] with the ray's flags in a register, ending its search
    /// where the ray asks it.
    const D_DYNAMIC: Judge = Judge {
        ray: RayFlags::Register { split: false },
        end: End::RayBit,
        ..D_FIRST
    };

    #[test]
    fn a_dxr_first_hit_shadow_judge_gets_the_hardware_opaque_path() {
        let (p, test) = judge_loop(D_FIRST);
        let res = title_memory(&p, test);
        let a = analyze(&p, &res, site(&p, test)).unwrap();
        assert_eq!(a.class, Some(Class::Dxr));
        assert!(a.first_hit);
        assert_eq!(
            (a.mask, a.cull, a.opacity),
            (Some(0xd5), Some(Cull::Back), Some(Opacity::None))
        );
        assert_eq!(
            site_flags(&p, &res, site(&p, test)),
            Some(SiteFlags {
                ray_flags: ray::SKIP_PROCEDURAL_PRIMITIVES
                    | ray::CULL_BACK_FACING_TRIANGLES
                    | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
                mask: 0xd5,
                first_hit: true,
                opaque_path: true,
                mask_value: None,
            })
        );
    }

    #[test]
    fn a_closest_hit_judge_does_not_end_the_search() {
        let (p, test) = judge_loop(Judge {
            first_hit: false,
            ray_cull: -1,
            ..D_FIRST
        });
        let f = site_flags(&p, &title_memory(&p, test), site(&p, test)).unwrap();
        assert!(!f.first_hit);
        assert_eq!(f.ray_flags & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
        assert_eq!(
            f.ray_flags & ray::CULL_FRONT_FACING_TRIANGLES,
            ray::CULL_FRONT_FACING_TRIANGLES
        );
    }

    #[test]
    fn an_accept_any_judge_is_forced_opaque_and_one_that_reads_memory_is_not() {
        let o = Judge {
            short_circuit: false,
            ..D_FIRST
        };
        let (p, test) = judge_loop(o);
        let f = site_flags(&p, &title_memory(&p, test), site(&p, test)).unwrap();
        assert_eq!(
            f.ray_flags & (ray::FORCE_OPAQUE | ray::FORCE_NON_OPAQUE),
            ray::FORCE_OPAQUE
        );
        assert!(f.opaque_path);
        // Without the short circuit and with a judge that reads memory: no
        // class, M1's query.
        let (p, test) = judge_loop(Judge {
            material: true,
            ..o
        });
        let res = title_memory(&p, test);
        assert_eq!(analyze(&p, &res, site(&p, test)).unwrap().class, None);
        assert_eq!(site_flags(&p, &res, site(&p, test)), None);
    }

    #[test]
    fn without_exactly_one_mask_the_title_keeps_judging_every_triangle() {
        for masks in [&[][..], &[0xa000_0000, 0xe500_0000][..]] {
            let (p, test) = judge_loop(Judge { masks, ..D_FIRST });
            let f = site_flags(&p, &title_memory(&p, test), site(&p, test)).unwrap();
            assert_eq!(f.mask, 0xff);
            assert!(!f.opaque_path);
            assert_eq!(f.ray_flags & ray::FORCE_NON_OPAQUE, ray::FORCE_NON_OPAQUE);
            // The search still ends at the first hit the title keeps.
            assert!(f.first_hit);
        }
    }

    #[test]
    fn a_site_that_is_no_lifted_traversal_keeps_m1s_query() {
        let (p, test) = judge_loop(D_FIRST);
        // A host resource, not title memory.
        assert_eq!(site_flags(&p, &Resources::default(), site(&p, test)), None);
        // Not a node test.
        let res = title_memory(&p, test);
        assert_eq!(site_flags(&p, &res, site(&p, test + 8)), None);
        // A node test outside any loop.
        let mut a = Asm::default();
        let test = a.bvh64(30, 40, 0);
        a.end();
        let p = build(&a);
        assert_eq!(
            site_flags(&p, &title_memory(&p, test), site(&p, test)),
            None
        );
        // `emit/shader.rs` `RAY_QUERY_FLAGS`.
        assert_eq!(M1_RAY_FLAGS, 0x2 | 0x200);
    }

    /// [`site_dynamic_flags`] of [`judge_loop`] `j`.
    fn dynamic_at(j: Judge) -> Option<DynamicFlags> {
        let (p, test) = judge_loop(j);
        site_dynamic_flags(&p, &title_memory(&p, test), site(&p, test))
    }

    /// The query flags of [`dynamic_flag_word`] for combo `c` as DXR gives
    /// them: the ray's culling and opacity where they are D3D12's, none for
    /// both cull flags (the title's factor is 0), M1's `FORCE_NON_OPAQUE`
    /// for both opacity flags (field 3 is no ray's).
    fn dxr_combo(c: usize) -> u32 {
        let (opacity, cull) = (c & 3, c >> 2);
        if opacity == 3 {
            return ray::FORCE_NON_OPAQUE;
        }
        combo_flags(opacity | if cull == 3 { 0 } else { cull << 2 })
    }

    #[test]
    fn combos_index_the_four_ray_flags_and_nothing_else() {
        for c in 0..16 {
            assert_eq!(combo_of(combo_flags(c)), c);
            assert_eq!(combo_flags(c) & !DYNAMIC_RAY_BITS, 0);
            for junk in RAY_JUNK {
                assert_eq!(combo_of(combo_flags(c) | junk), c, "{c} {junk:#x}");
            }
        }
        assert_eq!(combo_flags(1), ray::FORCE_OPAQUE);
        assert_eq!(combo_flags(2), ray::FORCE_NON_OPAQUE);
        assert_eq!(combo_flags(4), ray::CULL_BACK_FACING_TRIANGLES);
        assert_eq!(combo_flags(8), ray::CULL_FRONT_FACING_TRIANGLES);
        assert_eq!(DYNAMIC_RAY_BITS, 0x33);
    }

    #[test]
    fn run_time_ray_flags_fold_like_constant_ones_on_all_16_combos() {
        let reg = D_DYNAMIC;
        // The register form: no constant fold, M1's query before.
        let (p, test) = judge_loop(reg);
        let res = title_memory(&p, test);
        assert_eq!(site_flags(&p, &res, site(&p, test)), None);
        let d = dynamic_at(reg).unwrap();
        assert_eq!(d.ray, {
            let at = site(&p, test);
            p.blocks[at.0].insts.iter().find_map(|i| match i.name() {
                "v_bfe_u32" => i.read(Reg::V(RAY)),
                _ => None,
            }).unwrap()
        });
        assert_eq!((d.mask, d.first_hit, d.opaque_path), (0xd5, true, true));
        for c in 0..16 {
            assert_eq!(d.table[c], dxr_combo(c), "combo {c}");
            // The same program with the ray's flags a constant before the
            // loop folds to the same query, bit for bit, whatever the
            // other bits of the ray's flags.
            for junk in [0, ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x40 | 0x100] {
                let k = Judge {
                    ray: RayFlags::Constant(combo_flags(c) | junk),
                    ..D_FIRST
                };
                let (p, test) = judge_loop(k);
                let res = title_memory(&p, test);
                assert_eq!(site_dynamic_flags(&p, &res, site(&p, test)), None);
                match site_flags(&p, &res, site(&p, test)) {
                    Some(f) => {
                        assert_eq!(f.ray_flags & DYNAMIC_RAY_BITS, d.table[c], "combo {c}");
                        assert_eq!((f.mask, f.first_hit), (d.mask, d.first_hit), "combo {c}");
                        assert_eq!(f.opaque_path, d.table[c] & ray::FORCE_NON_OPAQUE == 0);
                    }
                    // Both opacity flags: the constant fold keeps M1's
                    // query; the lookup gives its FORCE_NON_OPAQUE.
                    None => {
                        assert_eq!(c & 3, 3, "combo {c}");
                        assert_eq!(d.table[c], ray::FORCE_NON_OPAQUE);
                    }
                }
                // The run-time lookup of that ray.
                let flags = combo_flags(c) | junk;
                assert_eq!(d.ray_flags(flags), d.table[c] | (junk & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH));
            }
        }
    }

    #[test]
    fn the_run_time_lookup_is_the_table_on_every_ray() {
        let d = dynamic_at(D_DYNAMIC).unwrap();
        let packed = d.packed();
        for c in 0..16 {
            assert_eq!(combo_flags(((packed >> (4 * c)) & 0xf) as usize), d.table[c]);
            for junk in RAY_JUNK {
                let flags = combo_flags(c) | junk;
                let first = junk & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
                assert_eq!(dynamic_ray_flags(packed, true, flags), d.table[c] | first);
                assert_eq!(dynamic_ray_flags(packed, false, flags), d.table[c]);
            }
        }
        // A closest-hit judge never ends the query's search.
        let d = dynamic_at(Judge {
            first_hit: false,
            ..D_DYNAMIC
        })
        .unwrap();
        assert!(!d.first_hit);
        assert_eq!(d.ray_flags(ray::ACCEPT_FIRST_HIT_AND_END_SEARCH), 0);
    }

    #[test]
    fn a_title_that_judges_every_triangle_keeps_force_non_opaque_on_every_ray() {
        // Mixed GI's constant flag word: the constant fold, FORCE_NON_OPAQUE,
        // and no run-time flags.
        let (p, test) = judge_loop(Judge {
            opacity: Some(8),
            ..D_FIRST
        });
        let res = title_memory(&p, test);
        let f = site_flags(&p, &res, site(&p, test)).unwrap();
        assert_eq!(f.ray_flags & (ray::FORCE_OPAQUE | ray::FORCE_NON_OPAQUE), ray::FORCE_NON_OPAQUE);
        assert!(!f.opaque_path);
        assert_eq!(site_dynamic_flags(&p, &res, site(&p, test)), None);
        // A run-time culling with the opacity field forced not opaque.
        let d = dynamic_at(Judge {
            opacity: Some(8),
            ..D_DYNAMIC
        })
        .unwrap();
        assert!(!d.opaque_path);
        for (c, &f) in d.table.iter().enumerate() {
            assert_eq!(f & (ray::FORCE_OPAQUE | ray::FORCE_NON_OPAQUE), ray::FORCE_NON_OPAQUE, "combo {c}");
            assert_eq!(f, dxr_combo(c & 0xc) | ray::FORCE_NON_OPAQUE, "combo {c}");
            for junk in RAY_JUNK {
                assert_ne!(d.ray_flags(combo_flags(c) | junk) & ray::FORCE_NON_OPAQUE, 0);
            }
        }
        // Without one instance mask, every ray keeps FORCE_NON_OPAQUE too.
        let d = dynamic_at(Judge {
            masks: &[],
            ..D_DYNAMIC
        })
        .unwrap();
        assert_eq!((d.mask, d.opaque_path), (0xff, false));
        assert!(d.table.iter().all(|f| f & ray::FORCE_NON_OPAQUE != 0));
    }

    #[test]
    fn flags_from_two_values_or_a_judge_unproven_stay_m1() {
        // Culling and opacity from two registers: no one value to look up.
        assert_eq!(
            dynamic_at(Judge {
                ray: RayFlags::Register { split: true },
                ..D_FIRST
            }),
            None
        );
        // A judge that reads memory: no class.
        assert_eq!(
            dynamic_at(Judge {
                short_circuit: false,
                material: true,
                ..D_DYNAMIC
            }),
            None
        );
        // An accept-any judge: forced opaque on every ray, culling the ray's.
        let d = dynamic_at(Judge {
            short_circuit: false,
            ..D_DYNAMIC
        })
        .unwrap();
        for (c, &f) in d.table.iter().enumerate() {
            assert_eq!(f, ray::FORCE_OPAQUE | (dxr_combo(c & 0xc) & !ray::FORCE_NON_OPAQUE), "combo {c}");
        }
    }

    /// [`Cx::ray_bits_read`] of the insert of [`dynamic_flag_word`] of the
    /// input `v[RAY]` (culling and opacity both from it).
    fn ray_bits_of(junk: bool) -> Result<u32, &'static str> {
        let mut a = Asm::default();
        instance_flags_load(&mut a);
        let at = dynamic_flag_word(&mut a, 1, RAY, RAY, None, junk);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let bfi = cx.inst(site(&p, at));
        let Some(Arg::Value(y)) = arg(bfi, &plain_src(bfi).unwrap()[1]) else {
            panic!()
        };
        let ray = cx.ray_leaf(y)?;
        cx.ray_bits_read(y, ray)
    }

    #[test]
    fn a_flag_word_that_reads_ray_bits_beside_culling_and_opacity_stays_m1() {
        // The culling and opacity of the ray, bit for bit.
        assert_eq!(ray_bits_of(false), Ok(DYNAMIC_RAY_BITS));
        // Opacity forced where `(ray & 0x4c) == 0x0c`: no combo with any
        // of the junk samples hits it, the per-bit proof finds the bits.
        for c in 0..16 {
            for junk in RAY_JUNK {
                assert_ne!((combo_flags(c) | junk) & 0x4c, 0x0c);
            }
        }
        assert_eq!(ray_bits_of(true), Ok(DYNAMIC_RAY_BITS | 0x4c));
        assert!(dynamic_at(D_DYNAMIC).is_some());
        assert_eq!(dynamic_at(Judge { junk: true, ..D_DYNAMIC }), None);
    }

    #[test]
    fn a_flag_word_broadcast_from_the_first_lane_stays_m1() {
        assert_eq!(
            dynamic_at(Judge {
                broadcast: true,
                ..D_DYNAMIC
            }),
            None
        );
    }

    #[test]
    fn the_query_ends_its_search_only_where_the_title_ends_it_on_the_rays_bit() {
        let d = dynamic_at(D_DYNAMIC).unwrap();
        assert!(d.first_hit);
        assert_eq!(
            d.ray_flags(ray::ACCEPT_FIRST_HIT_AND_END_SEARCH) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            ray::ACCEPT_FIRST_HIT_AND_END_SEARCH
        );
        // The other polarity (ends where the bit is clear), and an end on
        // acceptance whatever the ray asks: the query never ends early.
        for end in [End::RayBitClear, End::Judge] {
            let d = dynamic_at(Judge { end, ..D_DYNAMIC }).unwrap();
            assert!(!d.first_hit);
            for c in 0..16 {
                let flags = combo_flags(c) | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
                assert_eq!(d.ray_flags(flags) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
            }
        }
    }

    #[test]
    fn a_flag_word_from_another_dword_than_the_instance_flags_stays_m1() {
        for byte in [48, 56, 0] {
            assert_eq!(
                dynamic_at(Judge {
                    flags_byte: byte,
                    ..D_DYNAMIC
                }),
                None,
                "byte {byte}"
            );
        }
    }

    #[test]
    fn a_row_that_judges_every_triangle_never_shows_a_hit_as_opaque() {
        let d = dynamic_at(D_DYNAMIC).unwrap();
        for c in 0..16 {
            for junk in RAY_JUNK {
                let flags = combo_flags(c) | junk;
                assert_eq!(
                    d.permits_hw_opaque(flags),
                    d.table[c] & ray::FORCE_NON_OPAQUE == 0,
                    "combo {c}"
                );
            }
        }
        assert!(d.permits_hw_opaque(0));
        assert!(!d.permits_hw_opaque(ray::FORCE_NON_OPAQUE));
        assert!(!d.permits_hw_opaque(ray::FORCE_OPAQUE | ray::FORCE_NON_OPAQUE));
        assert!(!permits_hw_opaque(M1_RAY_FLAGS));
        // A title that judges every triangle: no ray's row permits it.
        let d = dynamic_at(Judge {
            opacity: Some(8),
            ..D_DYNAMIC
        })
        .unwrap();
        assert!((0..16).all(|c| !d.permits_hw_opaque(combo_flags(c))));
    }

    /// The whole program as the traversal ([`fold_at`]'s context).
    fn whole_cx<'a>(p: &'a Program, all: &'a FxHashSet<usize>) -> Cx<'a> {
        // (leaked: the test's context outlives this call)
        let lanes = Box::leak(Box::new(crate::structure::structure(p).ok()));
        let prep = Box::leak(Box::new(Prep::new(p, lanes.as_ref())));
        Cx::new(p, prep, all, all, true, &node_tests(p))
    }

    /// The value instruction `at` writes first.
    fn written(p: &Program, at: usize) -> Value {
        let s = site(p, at);
        p.blocks[s.0].insts[s.1].writes[0].1
    }

    #[test]
    fn bfe_folds_and_demands_bit_for_bit_like_the_lowering() {
        // `v_bfe_i32 x, 31, 2`: the arithmetic shift fills the field with
        // bit 31, sign-extended to every bit.
        assert_eq!(bfe_value(0x8000_0000, 31, 2, true), u32::MAX);
        assert_eq!(bfe_value(0x7fff_ffff, 31, 2, true), 0);
        assert_eq!(bfe_value(0x8000_0000, 31, 2, false), 1);
        for bit in 0..32 {
            assert_eq!(bfe_demand(1 << bit, 31, 2, true), 1 << 31, "bit {bit}");
        }
        assert_eq!(bfe_demand(0b10, 31, 2, false), 0);
        // The scalar form's width 32 (and up) takes every bit, not none.
        assert_eq!(bfe_value(0xdead_beef, 0, 32, false), 0xdead_beef);
        assert_eq!(bfe_value(0xdead_beef, 0, 40, true), 0xdead_beef);
        assert_eq!(bfe_value(0xdead_beef, 4, 32, true), ((0xdead_beef_u32 as i32) >> 4) as u32);
        assert_eq!(bfe_value(0xdead_beef, 4, 32, false), 0xdead_beef >> 4);
        assert_eq!(bfe_demand(1 << 31, 4, 32, true), 1 << 31);
        assert_eq!(bfe_demand(1 << 28, 4, 32, true), 1 << 31);
        assert_eq!(bfe_demand(1 << 27, 4, 32, false), 1 << 31);
        assert_eq!(bfe_demand(1 << 28, 4, 32, false), 0);
        assert_eq!(bfe_value(u32::MAX, 3, 0, true), 0);
        assert_eq!(bfe_demand(u32::MAX, 3, 0, true), 0);
        // The demand is sound: a bit of `x` outside it never changes the
        // demanded bit of the result.
        for off in 0..32 {
            for width in [0, 1, 2, 5, 31, 32, 40] {
                for signed in [false, true] {
                    for x in [0, u32::MAX, 0x8000_0001, 0x5a5a_a5a5] {
                        let r = bfe_value(x, off, width, signed);
                        for out in 0..32 {
                            let demand = bfe_demand(1 << out, off, width, signed);
                            for bit in (0..32).filter(|b| demand >> b & 1 == 0) {
                                let flipped = bfe_value(x ^ 1 << bit, off, width, signed);
                                assert_eq!(
                                    (flipped ^ r) >> out & 1,
                                    0,
                                    "off {off} width {width} signed {signed} x {x:#x} out {out} bit {bit}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_signed_extract_past_bit_31_demands_the_rays_bit_31() {
        // y = (v_bfe_i32(ray, 31, 2) & 2) << 2: bit 3 of the word is the
        // field's bit 1, the ray's bit 31 sign-extended.
        let mut a = Asm::default();
        let bfe = a.vop3("v_bfe_i32", 5, &[V(RAY), K(31), K(2)]);
        a.vop2("v_and_b32", 5, K(2), 5);
        let y = a.vop2("v_lshlrev_b32", 5, K(2), 5);
        a.vop3("v_bfi_b32", 7, &[K(60), V(5), V(8)]);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let at = site(&p, bfe);
        let ray = p.blocks[at.0].insts[at.1].read(Reg::V(RAY)).unwrap();
        let y = written(&p, y);
        assert_eq!(cx.ray_bits_read(y, ray), Ok(1 << 31));
        let mut leaves = Vec::new();
        assert_eq!(cx.eval(y, 0, Some((ray, 0x8000_0000)), &mut leaves, 64), Some(8));
        assert_eq!(cx.eval(y, 0, Some((ray, 0x7fff_ffff)), &mut leaves, 64), Some(0));
    }

    #[test]
    fn a_scalar_extract_of_width_32_folds_every_bit() {
        let mut a = Asm::default();
        let u = a.sop2("s_bfe_u32", 5, S(1), Lit(32 << 16));
        let i = a.sop2("s_bfe_i32", 6, S(1), Lit(4 | 32 << 16));
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let x = 0xdead_beef_u32;
        let mut leaves = Vec::new();
        assert_eq!(cx.eval(written(&p, u), x, None, &mut leaves, 64), Some(x));
        let mut leaves = Vec::new();
        assert_eq!(
            cx.eval(written(&p, i), x, None, &mut leaves, 64),
            Some(((x as i32) >> 4) as u32)
        );
        // Its demand: the top bit of the result is bit 31 of the source.
        let inst = cx.inst(site(&p, i));
        let d = operand_demands(inst, 1 << 31).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].1, 1 << 31);
    }

    #[test]
    fn a_selection_after_the_end_that_may_go_on_leaves_first_hit_off() {
        // s = bit4 ? 0 : 3; state = force_continue ? 3 : s.
        let d = dynamic_at(Judge {
            force_continue: true,
            ..D_DYNAMIC
        })
        .unwrap();
        assert!(!d.first_hit);
        for c in 0..16 {
            let flags = combo_flags(c) | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            assert_eq!(d.ray_flags(flags) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
        }
        // The constant fold's end on acceptance, overridden the same way.
        let (p, test) = judge_loop(Judge {
            force_continue: true,
            ..D_FIRST
        });
        let res = title_memory(&p, test);
        assert!(!analyze(&p, &res, site(&p, test)).unwrap().first_hit);
        assert!(!site_flags(&p, &res, site(&p, test)).unwrap().first_hit);
        // Without the override, both end the search.
        assert!(dynamic_at(D_DYNAMIC).unwrap().first_hit);
        let (p, test) = judge_loop(D_FIRST);
        assert!(analyze(&p, &title_memory(&p, test), site(&p, test)).unwrap().first_hit);
    }

    #[test]
    fn a_scalar_flags_load_is_not_the_instances_flags() {
        let at = |flags_load, flags_byte| {
            dynamic_at(Judge {
                flags_load,
                flags_byte,
                ..D_DYNAMIC
            })
        };
        // A global load of byte 52 of the node its vector address names.
        assert!(at(FlagsLoad::Global, 52).is_some());
        // A scalar load: nothing ties its base registers to the instance the
        // traversal entered, whatever byte it reads: M1.
        assert_eq!(at(FlagsLoad::Scalar, 52), None);
        assert_eq!(at(FlagsLoad::ScalarOffset(Some(0)), 52), None);
        assert_eq!(at(FlagsLoad::ScalarOffset(Some(4)), 48), None);
        assert_eq!(at(FlagsLoad::ScalarOffset(Some(4)), 52), None);
        assert_eq!(at(FlagsLoad::ScalarOffset(None), 52), None);
        assert_eq!(at(FlagsLoad::Scalar, 56), None);
        // Its byte is still known (imm 48 + an offset register of 4: 52),
        // and not taken as the flags dword.
        let mut a = Asm::default();
        a.sop1("s_mov_b32", 4, K(4));
        let load = a.smem_soffset("s_load_dword", 50, 20, 48, 4);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!(cx.load_byte(v), Some(52));
        assert!(!cx.instance_flags_dword(v));
        // The global load of byte 52 of the node a node test returned is.
        let mut a = Asm::default();
        let load = instance_flags_load(&mut a);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!((cx.load_byte(v), cx.node_byte(v)), (Some(52), Some(52)));
        assert!(cx.instance_flags_dword(v));
        // The title's form: `(ptr >> 3) << 6 | 48`, then offset 4.
        let mut a = Asm::default();
        node_address(&mut a);
        a.vop2("v_or_b32", 21, K(48), 20);
        let load = a.global("global_load_dword", 1, 21, 0, 4);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        assert!(cx.instance_flags_dword(written(&p, load)));
        // Byte 52 of an unrelated base (an input, beside a node test): not.
        let mut a = Asm::default();
        a.bvh64(30, 40, 0);
        let load = a.global("global_load_dword", 1, 20, 0, 52);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!((cx.load_byte(v), cx.node_byte(v)), (Some(52), None));
        assert!(!cx.instance_flags_dword(v));
    }

    #[test]
    fn a_flags_load_from_an_address_no_node_test_returned_stays_m1() {
        let unrelated = Judge {
            unrelated_base: true,
            ..D_DYNAMIC
        };
        assert!(dynamic_at(D_DYNAMIC).is_some());
        assert_eq!(dynamic_at(unrelated), None);
        // The constant fold too: its flag word is no instance's flags.
        for j in [
            D_FIRST,
            Judge {
                unrelated_base: true,
                ..D_FIRST
            },
            Judge {
                flags_load: FlagsLoad::Scalar,
                ..D_FIRST
            },
        ] {
            let (p, test) = judge_loop(j);
            let res = title_memory(&p, test);
            let proven = !j.unrelated_base && matches!(j.flags_load, FlagsLoad::Global);
            assert_eq!(analyze(&p, &res, site(&p, test)).unwrap().cull.is_some(), proven);
            assert_eq!(site_flags(&p, &res, site(&p, test)).is_some(), proven);
        }
    }

    #[test]
    fn a_mask_test_of_a_load_of_unknown_byte_is_kept_ambiguous() {
        // `& 0x02000000` of a scalar load whose offset register is an input
        // (it may be the `+48` dword): beside `& 0x01000000` of the `+48`
        // dword, and alone, no mask is proven, never its literal.
        for masks in [&[0x0100_0000][..], &[][..]] {
            let j = Judge {
                masks,
                scalar_mask: Some(0x0200_0000),
                ..D_FIRST
            };
            let (p, test) = judge_loop(j);
            let res = title_memory(&p, test);
            let a = analyze(&p, &res, site(&p, test)).unwrap();
            assert_eq!((a.mask, &a.masks[..]), (None, &[][..]), "{masks:?}");
            assert!(a.why.contains(&"an instance mask test of a load whose byte is not proven"));
            let f = site_flags(&p, &res, site(&p, test)).unwrap();
            assert_eq!(f.mask, 0xff, "{masks:?}");
            assert_eq!(f.ray_flags & ray::FORCE_NON_OPAQUE, ray::FORCE_NON_OPAQUE);
            assert!(!f.opaque_path);
            let d = dynamic_at(Judge {
                masks,
                scalar_mask: j.scalar_mask,
                ..D_DYNAMIC
            })
            .unwrap();
            assert_eq!((d.mask, d.opaque_path), (0xff, false), "{masks:?}");
            assert!(d.table.iter().all(|f| f & ray::FORCE_NON_OPAQUE != 0));
        }
        // The literal alone: that mask.
        let (p, test) = judge_loop(Judge {
            masks: &[0x0100_0000],
            ..D_FIRST
        });
        let f = site_flags(&p, &title_memory(&p, test), site(&p, test)).unwrap();
        assert_eq!((f.mask, f.opaque_path), (0x01, true));
        // The shift form of a load of unknown byte (it may be `+48`): no
        // mask proven; of the `+48` dword, its top bit.
        let mut a = Asm::default();
        a.smem_soffset("s_load_dword", 52, 22, 48, 4);
        a.sop2("s_lshr_b32", 53, S(52), K(31));
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        assert!(whole_cx(&p, &all).masks(&all).is_err());
        let mut a = Asm::default();
        a.global("global_load_dword", 9, 22, 0, 48);
        a.vop2("v_lshrrev_b32", 10, K(31), 9);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        assert_eq!(whole_cx(&p, &all).masks(&all), Ok(vec![0x80]));
    }

    #[test]
    fn a_loop_that_goes_round_on_more_than_its_state_leaves_first_hit_off() {
        // vcc = (state == 3) | force_continue; s_cbranch_vccnz top.
        let d = dynamic_at(Judge {
            or_continue: true,
            ..D_DYNAMIC
        })
        .unwrap();
        assert!(!d.first_hit);
        for c in 0..16 {
            let flags = combo_flags(c) | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            assert_eq!(d.ray_flags(flags) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
        }
        let (p, test) = judge_loop(Judge {
            or_continue: true,
            ..D_FIRST
        });
        let res = title_memory(&p, test);
        assert!(!analyze(&p, &res, site(&p, test)).unwrap().first_hit);
        assert!(!site_flags(&p, &res, site(&p, test)).unwrap().first_hit);
    }

    #[test]
    fn a_flag_word_phi_from_a_broadcast_before_the_loop_stays_m1() {
        // The loop reads the word at its top: a phi of the word set before
        // the loop and the loop's own insert.
        assert!(
            dynamic_at(Judge {
                pre_word: Some(PreWord::Zero),
                ..D_DYNAMIC
            })
            .is_some()
        );
        assert_eq!(
            dynamic_at(Judge {
                pre_word: Some(PreWord::Broadcast),
                ..D_DYNAMIC
            }),
            None
        );
        // `v_mov_b32 v7, 0` under a narrowed EXEC over the broadcast: the
        // lanes it leaves out keep the broadcast.
        assert_eq!(
            dynamic_at(Judge {
                pre_word: Some(PreWord::NarrowedZero),
                ..D_DYNAMIC
            }),
            None
        );
    }

    #[test]
    fn a_state_copy_under_a_narrowed_exec_leaves_first_hit_off() {
        // v61 = 3; s = bit4 ? 0 : 3; v61 = s (every lane); v61 == 3: the
        // copy is the end selection's alone.
        let copy = |narrowed| Judge {
            state_copy: Some(narrowed),
            ..D_DYNAMIC
        };
        assert!(dynamic_at(copy(false)).unwrap().first_hit);
        // The same copy under an EXEC narrowed to `v21 != 0` and restored:
        // the lanes it leaves out keep 3 and go round.
        let d = dynamic_at(copy(true)).unwrap();
        assert!(!d.first_hit);
        for c in 0..16 {
            let flags = combo_flags(c) | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            assert_eq!(d.ray_flags(flags) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
        }
        // The constant fold's end on acceptance, copied the same ways.
        for (narrowed, first_hit) in [(false, true), (true, false)] {
            let (p, test) = judge_loop(Judge {
                state_copy: Some(narrowed),
                ..D_FIRST
            });
            let res = title_memory(&p, test);
            assert_eq!(analyze(&p, &res, site(&p, test)).unwrap().first_hit, first_hit);
            assert_eq!(site_flags(&p, &res, site(&p, test)).unwrap().first_hit, first_hit);
        }
    }

    #[test]
    fn a_flag_word_insert_under_a_narrowed_exec_over_a_broadcast_stays_m1() {
        // v7 = readfirstlane before the loop; the loop's `v_bfi_b32 v7, 60,
        // y, v8` over it in every lane: the word is the insert's.
        assert!(
            dynamic_at(Judge {
                word_over_broadcast: Some(false),
                ..D_DYNAMIC
            })
            .is_some()
        );
        // The insert under an EXEC narrowed to `v21 != 0`, restored before
        // the fields are read: the lanes it leaves out keep the broadcast.
        assert_eq!(
            dynamic_at(Judge {
                word_over_broadcast: Some(true),
                ..D_DYNAMIC
            }),
            None
        );
    }

    #[test]
    fn a_flags_address_selected_from_an_unrelated_input_stays_m1() {
        // The node's address in the lanes where `v21 != 0`, the input
        // `v25` in the others: some lanes read byte 52 of unrelated memory.
        assert_eq!(
            dynamic_at(Judge {
                select_base: true,
                ..D_DYNAMIC
            }),
            None
        );
        let (p, test) = judge_loop(Judge {
            select_base: true,
            ..D_FIRST
        });
        let res = title_memory(&p, test);
        assert!(site_flags(&p, &res, site(&p, test)).is_none_or(|f| !f.opaque_path));
        // The load's address alone: `v_cndmask_b32 v21, v25, v20, vcc`
        // before the `+52` load is the node's in no proven lane.
        let mut a = Asm::default();
        node_address(&mut a);
        a.vopc("v_cmp_ne_u32", K(0), 19);
        a.vop3("v_cndmask_b32", 21, &[V(25), V(20), Vcc]);
        let load = a.global("global_load_dword", 1, 21, 0, 52);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!((cx.load_byte(v), cx.node_byte(v)), (Some(52), None));
        assert!(!cx.instance_flags_dword(v));
        // A selection between two addresses of the node is.
        let mut a = Asm::default();
        node_address(&mut a);
        a.vop2("v_add_nc_u32", 22, K(0), 20);
        a.vopc("v_cmp_ne_u32", K(0), 19);
        a.vop3("v_cndmask_b32", 21, &[V(22), V(20), Vcc]);
        let load = a.global("global_load_dword", 1, 21, 0, 52);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!(cx.node_byte(v), Some(52));
        assert!(cx.instance_flags_dword(v));
    }

    #[test]
    fn a_node_address_overwritten_under_a_narrowed_exec_stays_m1() {
        // v20 = node; narrow EXEC; v20 = v25; restore; load v20+52: the lanes
        // left out keep the node's address, the others read byte 52 of `v25`.
        let mut a = Asm::default();
        node_address(&mut a);
        narrow_exec(&mut a);
        a.vop1("v_mov_b32", 20, V(25));
        restore_exec(&mut a);
        let load = a.global("global_load_dword", 1, 20, 0, 52);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!((cx.load_byte(v), cx.node_byte(v)), (Some(52), None));
        assert!(!cx.instance_flags_dword(v));
    }

    #[test]
    fn a_node_address_written_twice_under_a_narrowed_exec_stays_m1() {
        // v22 = node; v20 = v25; narrow EXEC; v20 = v22; v20 += 0; restore;
        // load v20+52: the second write's old value is the first's under the
        // same guard, and the lanes left out of both keep `v25`.
        let mut a = Asm::default();
        a.bvh64(30, 40, 0);
        a.vop2("v_lshrrev_b32", 22, K(3), 30);
        a.vop2("v_lshlrev_b32", 22, K(6), 22);
        a.vop1("v_mov_b32", 20, V(25));
        narrow_exec(&mut a);
        a.vop1("v_mov_b32", 20, V(22));
        a.vop2("v_add_nc_u32", 20, K(0), 20);
        restore_exec(&mut a);
        let load = a.global("global_load_dword", 1, 20, 0, 52);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let cx = whole_cx(&p, &all);
        let v = written(&p, load);
        assert_eq!((cx.load_byte(v), cx.node_byte(v)), (Some(52), None));
        assert!(!cx.instance_flags_dword(v));
    }

    #[test]
    fn an_end_selection_under_a_narrowed_exec_leaves_first_hit_off() {
        // v60 = 3; narrow EXEC; v60 = bit4 ? 0 : 3; restore; v60 == 3: the
        // lanes left out keep 3 and go round, whatever the ray asks.
        let d = dynamic_at(Judge {
            end_narrowed: true,
            ..D_DYNAMIC
        })
        .unwrap();
        assert!(!d.first_hit);
        for c in 0..16 {
            let flags = combo_flags(c) | ray::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            assert_eq!(d.ray_flags(flags) & ray::ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);
        }
        assert!(dynamic_at(D_DYNAMIC).unwrap().first_hit);
    }

    #[test]
    fn a_flag_word_insert_under_a_narrowed_exec_over_a_zero_stays_m1() {
        // v7 = 0 before the loop; the loop's `v_bfi_b32 v7, 60, y, v8` only
        // where `v21 != 0`: the lanes left out judge with a zero word, no
        // instance's flags.
        assert_eq!(
            dynamic_at(Judge {
                insert_over_zero: true,
                ..D_DYNAMIC
            }),
            None
        );
        assert!(dynamic_at(D_DYNAMIC).is_some());
    }

    #[test]
    fn v_mul_lo_u32_folds_like_s_mul_i32_in_flag_words() {
        let mut a = Asm::default();
        instance_flags_load(&mut a);
        a.vop2("v_lshrrev_b32", 1, K(24), 1);
        a.vop2("v_xor_b32", 2, K(1), 1);
        a.vop3("v_bfe_i32", 2, &[V(2), K(0), K(2)]);
        a.vop2("v_and_b32", 3, K(1), 2);
        a.vop3("v_mul_lo_u32", 2, &[V(2), V(3)]);
        a.vop2("v_and_b32", 2, K(3), 2);
        a.vop3("v_and_or_b32", 5, &[K(12), V(1), V(2)]);
        a.vop2("v_lshlrev_b32", 5, K(2), 5);
        let at = a.vop3("v_bfi_b32", 7, &[K(60), V(5), V(8)]);
        a.end();
        let p = build(&a);
        let rows = fold_at(&p, at).unwrap();
        assert_eq!(match_cull(&rows), Some(Cull::Back));
        assert_eq!(match_opacity(&rows), Some(Opacity::None));
    }

    #[test]
    fn constant_force_non_opaque_bfi_and_commuted_short_circuit_prove_dxr_mask() {
        let mut a = Asm::default();
        let top = a.at();
        a.vop3("v_bfi_b32", 7, &[K(60), K(32), V(8)]);
        a.vop3("v_bfe_i32", 9, &[V(7), K(2), K(2)]);
        a.vop3("v_bfe_u32", 10, &[V(7), K(4), K(2)]);
        a.global("global_load_dword", 11, 20, 0, 0);
        a.vop3("v_and_or_b32", 12, &[K(1), V(11), V(10)]);
        a.vop3("v_cmpx_ne_i32", 126, &[K(1), V(12)]);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let lanes = crate::structure::structure(&p).ok();
        let prep = Prep::new(&p, lanes.as_ref());
        let cx = Cx::new(&p, &prep, &all, &all, false, &[site(&p, top)]);
        let words = cx.flag_words();
        assert_eq!(words.len(), 1);
        assert!(cx.short_circuit(&words));
        let rows = cx.fold(&words).unwrap();
        assert_eq!(match_cull(&rows), Some(Cull::None));
        assert_eq!(match_opacity(&rows), Some(Opacity::ForceNonOpaque));
        assert!(cx.fold_dynamic(&words).is_err());
    }

    #[test]
    fn constant_force_opaque_bfi_insert_is_rejected() {
        let mut a = Asm::default();
        let top = a.at();
        // k=16: bits 5:4 = ForceOpaque — must not unlock opaque_path without a flags leaf.
        a.vop3("v_bfi_b32", 7, &[K(60), K(16), V(8)]);
        a.vop3("v_bfe_i32", 9, &[V(7), K(2), K(2)]);
        a.vop3("v_bfe_u32", 10, &[V(7), K(4), K(2)]);
        a.end();
        let p = build(&a);
        let all: FxHashSet<usize> = (0..p.blocks.len()).collect();
        let lanes = crate::structure::structure(&p).ok();
        let prep = Prep::new(&p, lanes.as_ref());
        let cx = Cx::new(&p, &prep, &all, &all, false, &[site(&p, top)]);
        let words = cx.flag_words();
        assert_eq!(words.len(), 1);
        assert!(cx.fold(&words).is_err());
    }
}

