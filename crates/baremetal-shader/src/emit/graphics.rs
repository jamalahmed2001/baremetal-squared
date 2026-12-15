//! Graphics programs of the console's pipeline descriptions (device slot 0x1c8), inferred.
//!
//! A description gives a stage's GFX10 code and its metadata (the compute metadata's records
//! after a 0x10-byte header, [`crate::native::metadata_resources`]), but not the stage data an
//! `FSSM` record carries: the register image is undecoded. So what that data says is inferred
//! from the code, and a container is made that holds the code, the metadata, and the two
//! signatures the translator reads from a container (`ISG1`, `OSG1`), made from the same
//! inference. Every inference here is a guess (docs/native-host.md, "Guessed graphics
//! pipelines"), used only when asked for (`BAREMETAL_GUESS_GRAPHICS=1`):
//!
//! * a vertex shader fetches its own vertices (its VGPR inputs are the ids), so it has no
//!   attributes; its outputs are the `exp param<n>` it makes, each a `TEXCOORD<n>` of register n,
//!   with the channels it enables, and `SV_Position` after them;
//! * a pixel shader's attribute n is a `TEXCOORD<n>` of register n (so the interpolant of
//!   vertex parameter n), with the channels it reads; the VGPRs it reads on entry are, in order,
//!   barycentric pairs (when it interpolates), then position, front face, ancillary, coverage,
//!   with matching system-value elements declared in `ISG1`; its colour exports `exp mrt<n>` are
//!   targets of register n, in float (a compressed export is two FP16 values per dword);
//! * the wave size is inferred from wave64/wave32-only scalar mask instructions and high-half
//!   mask registers (`exec_hi`/`vcc_hi`), defaulting to 64 when neither signal is present.

use super::container::{SigElement, signature};
use crate::ShaderError::{self, Malformed};
use crate::dxbc::{self, FourCC, u32_at};
use crate::gfx10::{Fields, Instruction, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::native::{
    HwStage, NativeProgram, PsInput, RootParam, RootType, StageIo, Usage, VsOutput,
    expand_constants, metadata_resources,
};

/// The part a graphics piece pair is carried in: `"FSPG"`, u32 stage (0 vertex, 1 pixel), u32
/// code size, u32 metadata size, then the code and the metadata. Words may follow
/// ([`container_with_inputs`]), and then the pipeline's root signature ([`container_with_root`]).
pub const MAGIC: &[u8] = b"FSPG";

/// The tag that ends an `FSPG` part carrying the pipeline's root signature: the input words
/// (both, 0 for none), the blob, its size in bytes, then this tag. Ours, not the console's. A
/// reader that does not know it reads the input words and stops there, as before.
const ROOT_TAG: &[u8; 4] = b"RTS0";

pub(super) fn is_guessed(c: &dxbc::Container<'_>) -> bool {
    c.part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .is_some_and(|part| part.data.starts_with(MAGIC))
}

/// The root slot a vertex shader's vertex buffer table (s0/s1) is given: no title root parameter.
pub const VERTEX_TABLE: u8 = 253;

/// Guessed pipelines' cross-stage convention for 16-bit parameters (docs/native-host.md, "16-bit
/// parameters of guessed pipelines"). Neither guessed stage knows which parameter dwords the
/// other packs as two f16 halves, so a vertex or mesh program exports every parameter channel
/// three times: as itself (`TEXCOORD<n>`), and its low and high halves each widened to f32
/// (`HALF<2n>`, `HALF<2n + 1>`), all interpolated. A pixel program's f16 interpolation of
/// attribute n reads the half it names from the `HALF` element; its 32-bit reads stay
/// `TEXCOORD<n>`. Interpolating each half as an f32 is what the console's f16 interpolation of
/// that half computes, up to the f16 rounding the pixel side applies.
pub(crate) const HALF: &str = "HALF";

/// Signature elements (of up to four channels) a guessed vertex or mesh program may export, the
/// halves included: Metal takes at most 124 scalar inputs to a fragment function (31 rows).
const MAX_ROWS: u32 = 31;

/// Where the metadata's records start (the header is 0x10 bytes).
const RECORDS: usize = 0x10;

/// A container with the part of `stage`'s `code` and `meta`, and the signatures inferred from the
/// code.
pub fn container(stage: HwStage, code: &[u8], meta: &[u8]) -> Result<Vec<u8>, ShaderError> {
    container_with_inputs(stage, code, meta, None, None)
}

/// [`container`], with a pixel program's input enables (`SPI_PS_INPUT_ENA`, [`ps_input_ena`])
/// and user SGPR count ([`ps_user_sgprs`]) when the description's register image gives them:
/// they say which input VGPRs the program gets, instead of the guess from the VGPRs it reads,
/// and how far its last root constants reach. The part carries them after the metadata: the
/// enables (0 for none), then the count when there is one.
pub fn container_with_inputs(
    stage: HwStage,
    code: &[u8],
    meta: &[u8],
    ps_input: Option<u32>,
    user_sgprs: Option<u8>,
) -> Result<Vec<u8>, ShaderError> {
    container_with_root(stage, code, meta, ps_input, user_sgprs, None)
}

/// [`container_with_inputs`], with the blob of the root signature the title created the pipeline
/// with (`RTS0`, bare or in a DXBC container), when it has one: its flags and parameters place
/// the heaps the program may index (`native::graphics_heaps`, #11). The part carries it after the
/// input words (both written, 0 for none), followed by its size and [`ROOT_TAG`].
pub fn container_with_root(
    stage: HwStage,
    code: &[u8],
    meta: &[u8],
    ps_input: Option<u32>,
    user_sgprs: Option<u8>,
    root: Option<&[u8]>,
) -> Result<Vec<u8>, ShaderError> {
    let ps_input = ps_input.filter(|_| stage == HwStage::Ps);
    let user_sgprs = user_sgprs.filter(|_| stage == HwStage::Ps);
    let (program, sigs) = infer_with(stage, code, meta, ps_input, user_sgprs, root)?;
    let mut part = MAGIC.to_vec();
    for w in [u32::from(program.stage == HwStage::Ps), code.len() as u32, meta.len() as u32] {
        part.extend(w.to_le_bytes());
    }
    part.extend(code);
    part.extend(meta);
    if ps_input.is_some() || user_sgprs.is_some() || root.is_some() {
        part.extend(ps_input.unwrap_or(0).to_le_bytes());
    }
    if user_sgprs.is_some() || root.is_some() {
        part.extend(u32::from(user_sgprs.unwrap_or(0)).to_le_bytes());
    }
    if let Some(root) = root {
        let size = u32::try_from(root.len()).map_err(|_| Malformed("FSPG root signature too large"))?;
        part.extend(root);
        part.extend(size.to_le_bytes());
        part.extend(ROOT_TAG);
    }
    let mut parts: Vec<(FourCC, Vec<u8>)> = vec![(FourCC::ACCC, part)];
    parts.push((FourCC::ISG1, signature(&sigs.0, true)));
    parts.push((FourCC::OSG1, signature(&sigs.1, false)));
    let parts: Vec<(FourCC, &[u8])> = parts.iter().map(|(f, d)| (*f, &d[..])).collect();
    Ok(dxbc::build(&parts))
}

/// The program of an `FSPG` part.
pub fn program(part: &[u8]) -> Result<NativeProgram, ShaderError> {
    let (stage, code_len, meta_len) =
        (u32_at(part, 4)?, u32_at(part, 8)? as usize, u32_at(part, 12)? as usize);
    let code = part.get(16..16 + code_len).ok_or(Malformed("FSPG code out of bounds"))?;
    let meta = part
        .get(16 + code_len..16 + code_len + meta_len)
        .ok_or(Malformed("FSPG metadata out of bounds"))?;
    let stage = if stage == 0 { HwStage::Vs } else { HwStage::Ps };
    // The input enables and the user SGPR count, when the part carries them (words after the
    // metadata).
    let ps_input = u32_at(part, 16 + code_len + meta_len).ok().filter(|&w| stage == HwStage::Ps && w != 0);
    let user_sgprs = u32_at(part, 20 + code_len + meta_len)
        .ok()
        .filter(|&n| stage == HwStage::Ps && (1..=32).contains(&n))
        .map(|n| n as u8);
    let root = root_of(part, 24 + code_len + meta_len);
    Ok(infer_with(stage, code, meta, ps_input, user_sgprs, root)?.0)
}

/// The root signature blob an `FSPG` part ends with ([`container_with_root`]): the part ends with
/// [`ROOT_TAG`] after the blob's size, and the blob starts at `at`, right after the input words.
fn root_of(part: &[u8], at: usize) -> Option<&[u8]> {
    let end = part.len().checked_sub(8)?;
    if &part[end + 4..] != ROOT_TAG {
        return None;
    }
    let size = u32_at(part, end).ok()? as usize;
    (end.checked_sub(size)? == at).then(|| &part[at..end])
}

/// A pixel program's input enables in a 0x1c8 description slot's register image (pair 0):
/// `SPI_PS_INPUT_ENA`, by the image's kind (word 1, as the host's blend registers are found). `None`
/// for an image of another kind, or one with no pixel inputs (0: no pixel stage).
/// Guess (docs/native-host.md, "Pixel input enables"): found by its values across 23,022
/// images (a word of 16 bits a pixel program's input VGPRs agree with, beside the word with the
/// interpolant count), not from a console document; the image holds one such word, taken as
/// both `SPI_PS_INPUT_ENA` and `SPI_PS_INPUT_ADDR` (which lays the VGPRs out).
pub fn ps_input_ena(image: &[u8]) -> Option<u32> {
    let at = match u32_at(image, 4).ok()? {
        4 => 0x58,
        6 => 0xac,
        _ => return None,
    };
    u32_at(image, at).ok().filter(|&w| w != 0 && w >> 16 == 0)
}

/// A pixel program's user SGPR count in a 0x1c8 description slot's register image (pair 0): the
/// `USER_SGPR` field (bits 1-5) of `SPI_SHADER_PGM_RSRC2_PS`, the word at 0x3c when the image's
/// word 1 is 4 and at 0x50 when it is 6. `None` for an image of another kind or a count of 0.
/// Guess (docs/native-host.md, "Pixel user SGPRs"): found by its values across 19,342 images, not
/// from a console document. In every image whose pixel program moves its primitive mask to M0 for
/// interpolation, the field is that mask's SGPR, the one after the user SGPRs, also in the 952
/// where it sits above the last root parameter the metadata names.
pub fn ps_user_sgprs(image: &[u8]) -> Option<u8> {
    let at = match u32_at(image, 4).ok()? {
        4 => 0x3c,
        6 => 0x50,
        _ => return None,
    };
    let n = (u32_at(image, at).ok()? >> 1 & 0x1F) as u8;
    (n != 0).then_some(n)
}

type Signatures = (Vec<SigElement>, Vec<SigElement>);

fn element(name: &str, index: u32, kind: u8, row: u32, mask: u8) -> SigElement {
    let lo = mask.trailing_zeros().min(3) as u8;
    let hi = 8 - mask.leading_zeros() as u8;
    SigElement {
        name: name.into(),
        index,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: lo,
        cols: hi.saturating_sub(lo).max(1),
        usage: 0,
        half: false,
    }
}

#[cfg(test)]
fn infer(stage: HwStage, code: &[u8], meta: &[u8]) -> Result<(NativeProgram, Signatures), ShaderError> {
    infer_with(stage, code, meta, None, None, None)
}

fn infer_with(
    stage: HwStage,
    code: &[u8],
    meta: &[u8],
    ps_input: Option<u32>,
    user_sgprs: Option<u8>,
    root: Option<&[u8]>,
) -> Result<(NativeProgram, Signatures), ShaderError> {
    if !matches!(stage, HwStage::Vs | HwStage::Ps) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a graphics stage but vertex and pixel",
        });
    }
    let list = crate::gfx10::decode(code)?;
    let wave64 = infer_wave64(&list);
    // A vertex stage that exports primitives is an NGG program, run as a mesh shader.
    let stage = if stage == HwStage::Vs
        && list.iter().any(|i| matches!(i.fields(wave64), Fields::Exp { target: EXP_PRIM, .. }))
    {
        HwStage::Ms
    } else {
        stage
    };
    let (mut layout, mut used) = metadata_resources(meta, RECORDS, |_| Ok(1))?;
    // The registers the program names: its VGPR count, and what it reads on entry.
    let p = crate::ir::build(code, wave64, 256)?;
    if stage == HwStage::Vs
        && matches!(u32_at(meta, 0), Ok(2))
        && let Some(&[0x40, first]) = meta.get(12..14)
    {
        // shortcut: try header-relative 0x41 indices only when at least one lies below
        // the stated start, until the register image identifies the user-data layout.
        if first > 0
            && layout.iter().any(|r| r.user_data < first)
            && layout.iter().all(|r| u32::from(first) + u32::from(r.user_data) + r.sgprs <= 32)
        {
            let mut relative = layout.clone();
            for r in &mut relative {
                r.user_data += first;
            }
            if crate::resource::vertex_roots_match_rebased(&p, &layout, &relative)? {
                layout = relative;
                for r in &mut used {
                    if r.root != RootType::ImmediateSampler {
                        r.user_data = r.user_data.checked_add(first)
                            .ok_or(Malformed("FSPG user-data index out of bounds"))?;
                    }
                }
            }
        }
    }
    expand_constants(&mut layout);
    let vertex_constant_tail = (stage == HwStage::Vs
        && baremetal_core::switches::GUESS_VERTEX_CONSTANT_TAIL.on())
        .then(|| layout.iter().max_by_key(|param| param.user_data))
        .flatten()
        .filter(|param| param.root == RootType::Constants)
        .map(|param| (param.slot, param.user_data));
    let occupied = |layout: &[RootParam], reg: u8| {
        let r = u32::from(reg);
        layout
            .iter()
            .any(|p| r >= u32::from(p.user_data) && r < u32::from(p.user_data) + p.sgprs)
    };
    // shortcut: SM 6.6 ResourceHeap / SamplerHeap SGPRs are inferred from 32-bit descriptor loads
    // (`hi == 0`) feeding resource/sampler instructions; upgrade when the register image or root
    // signature blob is decoded. The heaps the root signature's flags place
    // (`native::graphics_heaps`, a guess) may also be found through a waterfall's carry; without a
    // root signature, none.
    let flagged: Vec<(u8, RootType)> = root
        .map(|r| crate::native::graphics_heaps(r, &layout, user_sgprs))
        .unwrap_or_default()
        .into_iter()
        .map(|(user_data, kind)| (stage.user_sgpr(user_data), kind))
        .collect();
    let inferred_roots = crate::resource::infer_roots_placed(&p, &layout, stage, &flagged)?;
    // The tracer names SGPRs; a mesh program's user data starts at s8 (`HwStage::user_sgpr`).
    let user_data_of = |sgpr: u8| sgpr.checked_sub(stage.user_sgpr(0));
    for (user_data, root) in inferred_roots.heaps {
        let Some(user_data) = user_data_of(user_data) else { continue };
        if !occupied(&layout, user_data) {
            layout.push(RootParam {
                root,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data,
                slot: if root == RootType::SamplerHeap { 254 } else { 252 },
            });
        }
    }
    // Guess: the heaps' SGPRs follow the last root parameter's, so root constants the metadata
    // leaves at one SGPR, with no parameter after them but a heap, reach up to the heap (the
    // title's mesh programs read b500 as two dwords, the heap SGPR after them).
    for i in 0..layout.len() {
        let (start, end) = (layout[i].user_data, u32::from(layout[i].user_data) + layout[i].sgprs);
        let next = layout.iter().map(|p| p.user_data).filter(|&u| u > start).min();
        let heap = |u: u8| {
            layout.iter().any(|p| {
                p.user_data == u && matches!(p.root, RootType::ResourceHeap | RootType::SamplerHeap)
            })
        };
        if layout[i].root == RootType::Constants
            && let Some(next) = next.filter(|&u| u32::from(u) > end && heap(u))
        {
            layout[i].sgprs = u32::from(next - start);
        }
    }
    // Root constants that are a pixel program's last user data take the SGPRs after them (the
    // metadata names only their first), as compute's reach its user SGPR count
    // (`constants_to_the_end`): up to the user SGPR count of the register image when the
    // description gives one ([`ps_user_sgprs`]). Guess without it: up to the primitive mask,
    // which follows the user SGPRs and only reaches M0, when the program reads one (observed:
    // b500 in s10 to s14, the mask in s15, s13 read on entry); else as far as it reads them on
    // entry (the upscale program's b500 in s9 to s12, with no interpolation). A program that
    // leaves one of them unread stops that guess short: the Series X upscale program reads s9,
    // s10 and s12 of b500, and its image gives 13 user SGPRs.
    if stage == HwStage::Ps
        && let Some(last) = layout.iter_mut().max_by_key(|r| r.user_data)
        && last.root == RootType::Constants
    {
        let start = u32::from(last.user_data) + last.sgprs;
        let end = match user_sgprs {
            Some(n) => u32::from(n).max(start),
            None => {
                let uses = crate::io::PrimMaskUses::new(&p);
                let live = |s: u32| {
                    p.inputs
                        .iter()
                        .find(|i| i.0 == Reg::S(s as u8))
                        .map(|i| i.1)
                };
                let mask = |s: u32| live(s).is_some_and(|v| uses.is_prim_mask_only(v, true));
                match (start..32).find(|&s| mask(s)) {
                    Some(m) => m,
                    None => (start..32).find(|&s| live(s).is_none()).unwrap_or(32),
                }
            }
        };
        last.sgprs = end - u32::from(last.user_data);
    }
    // A vertex shader's own vertex fetch: usually s0/s1 address the table of vertex buffer
    // descriptors it loads from (observed: `s_load_dwordx4 sN, s[0:1]` before its `buffer_load`),
    // unless metadata already occupies s0..s1 or an inferred vertex table sits at another pair.
    if stage == HwStage::Vs {
        let vt = inferred_roots
            .vertex_table
            .filter(|&n| !occupied(&layout, n) && !occupied(&layout, n + 1))
            .or_else(|| (!occupied(&layout, 0) && !occupied(&layout, 1)).then_some(0));
        if let Some(user_data) = vt {
            layout.push(RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data,
                slot: VERTEX_TABLE,
            });
        }
    }
    // An address in a live-in SGPR pair no parameter fills is title memory
    // (guessed: the console's user data carries raw addresses). Declare the
    // pair as root constants so lowering can read it from the user-data
    // block instead of refusing the SGPR read.
    // shortcut: the slot is the first free one; the register image does not
    // yet say which root parameter holds the pair.
    if let Ok(res) = crate::resource::track(&p, &layout, stage, None) {
        for n in res.memory_inputs.into_iter().filter_map(user_data_of) {
            if occupied(&layout, n) || occupied(&layout, n + 1) {
                continue;
            }
            let Some(slot) = (0..252u16).find(|s| !layout.iter().any(|p| p.slot == *s as u8))
            else {
                continue;
            };
            layout.push(RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: n,
                slot: slot as u8,
            });
        }
    }
    if let Some((slot, start)) = vertex_constant_tail {
        // The metadata gives only the first register of the last constant block. Continue
        // through consecutive scalar inputs, stopping at a gap or another inferred parameter.
        // Otherwise the vertex-table fallback reads those constants as zero.
        let limit = layout.iter().map(|param| param.user_data)
            .filter(|&reg| reg > start).min().unwrap_or(32).min(32);
        if let Some(param) = layout.iter_mut().find(|param| {
            param.slot == slot && param.user_data == start && param.root == RootType::Constants
        }) {
            let end = u32::from(start) + param.sgprs;
            param.sgprs += (end..u32::from(limit))
                .take_while(|&reg| p.inputs.iter().any(|&(input, _)| input == Reg::S(reg as u8)))
                .count() as u32;
        }
    }
    let top = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .flat_map(|i| i.reads.iter().chain(&i.writes))
        .filter_map(|r| match r.0 {
            Reg::V(n) => Some(u16::from(n) + 1),
            _ => None,
        })
        .max()
        .unwrap_or(1);
    let vgprs = top.next_multiple_of(4);
    // shortcut: live-in VGPR count is inferred from entry VGPRs explicitly read as instruction
    // sources (before any write), ignoring IR old-value ties of writes; upgrade when
    // `SPI_PS_INPUT_ADDR` is read from the register image.
    let live_in = explicit_entry_vgprs(&p)
        .into_iter()
        .map(|n| u16::from(n) + 1)
        .max()
        .unwrap_or(0);

    let (mut params, mut targets) = (Vec::<(u8, u8)>::new(), Vec::<(u8, u8)>::new());
    let mut attrs: Vec<(u8, u8, bool)> = Vec::new(); // (attribute, 32-bit channels, flat)
    let mut halves: Vec<(u8, u8, u8)> = Vec::new(); // (attribute, low, high halves' channels)
    let mut depth = false;
    let mut interpolates = false;
    for i in &list {
        let flat = i.name() == Some("v_interp_mov_f32");
        let f16 = i.name().is_some_and(|n| n.starts_with("v_interp") && n.ends_with("_f16"));
        let mut attr = |a: &Operand| {
            if let Operand::Attr { index, chan, high } = *a {
                let half = f16 || high;
                let bits = if half { 0 } else { 1 << chan };
                match attrs.iter_mut().find(|e| e.0 == index) {
                    Some(e) => {
                        e.1 |= bits;
                        e.2 &= flat;
                    }
                    None => attrs.push((index, bits, flat)),
                }
                if half {
                    let e = match halves.iter().position(|e| e.0 == index) {
                        Some(n) => &mut halves[n],
                        None => {
                            halves.push((index, 0, 0));
                            halves.last_mut().expect("pushed")
                        }
                    };
                    if high {
                        e.2 |= 1 << chan;
                    } else {
                        e.1 |= 1 << chan;
                    }
                }
                interpolates |= !flat;
            }
        };
        match i.fields(wave64) {
            Fields::Vintrp { attr: a, .. } => attr(&a),
            Fields::Valu(v) => v.src.iter().for_each(attr),
            Fields::Exp { target, src, .. } => {
                let mask = (0..4).filter(|&c| src[c].is_some()).fold(0u8, |m, c| m | 1 << c);
                match target {
                    0..=7 => targets.push((target, mask)),
                    8 => depth |= mask & 1 != 0,
                    32..=63 => params.push((target - 32, mask)),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    let merge = |v: &mut Vec<(u8, u8)>| {
        let mut out: Vec<(u8, u8)> = Vec::new();
        for &(n, m) in v.iter() {
            match out.iter_mut().find(|e| e.0 == n) {
                Some(e) => e.1 |= m,
                None => out.push((n, m)),
            }
        }
        out.sort_unstable();
        *v = out;
    };
    merge(&mut params);
    merge(&mut targets);
    attrs.sort_unstable();

    let (io, sigs) = if stage != HwStage::Ps {
        let rows = params.iter().map(|p| u32::from(p.0) + 1).max().unwrap_or(0);
        let packing = packed_params(&p);
        let of = |n: u8| packing.get(&n).copied().unwrap_or(Packing::Plain);
        // Four channels whatever the code exports: Metal links a fragment input only to an
        // output of the same type, and the pixel side reads channels the code does not show.
        // A parameter only packing instructions make has its `TEXCOORD` last, if there is room.
        let mut outs: Vec<SigElement> = params
            .iter()
            .filter(|p| of(p.0) != Packing::Halves)
            .map(|&(n, _)| element("TEXCOORD", u32::from(n), 0, u32::from(n), 0xf))
            .collect();
        outs.push(element("SV_Position", 0, 3, rows, 0xf));
        let outputs = params
            .iter()
            .map(|&(n, _)| VsOutput {
                usage: Usage::Generic,
                row: n,
                param: n,
                fp16: false,
                pack2: false,
            })
            .collect();
        let io = if stage == HwStage::Ms {
            StageIo::Ms(mesh_io(&p, &list, wave64, outputs)?)
        } else {
            StageIo::Vs { inputs: Vec::new(), outputs }
        };
        // The halves (`HALF`) of each parameter that may hold them, as many as fit, by how
        // likely: a mesh stage's outputs take 16 bytes an element for each vertex, at most
        // 32 KiB in all (the converter's limit).
        let max = match &io {
            StageIo::Ms(ms) => (32 * 1024 / (16 * ms.max_vertices.max(1))).min(MAX_ROWS),
            _ => MAX_ROWS,
        } as usize;
        let mut next = rows + 1;
        let mut raw = Vec::new();
        for kind in [Packing::Halves, Packing::Mixed, Packing::Unknown] {
            for &(n, _) in params.iter().filter(|p| of(p.0) == kind) {
                if outs.len() + 2 <= max {
                    outs.push(element(HALF, 2 * u32::from(n), 0, next, 0xf));
                    outs.push(element(HALF, 2 * u32::from(n) + 1, 0, next + 1, 0xf));
                    next += 2;
                }
                if kind == Packing::Halves {
                    raw.push(n);
                }
            }
        }
        // The dwords of the parameters of halves too, as room allows (a pixel program may read
        // them as 32 bits, flat): after every parameter's halves.
        for n in raw {
            let halves = outs.iter().any(|o| o.name == HALF && o.index == 2 * u32::from(n));
            if !halves || outs.len() < max {
                outs.push(element("TEXCOORD", u32::from(n), 0, u32::from(n), 0xf));
            }
        }
        (io, (Vec::new(), outs))
    } else {
        let mut ins: Vec<SigElement> = attrs
            .iter()
            // Four channels, as the vertex side declares them; none for an attribute read only
            // as halves (whose vertex side may export no `TEXCOORD`).
            .filter(|a| a.1 != 0)
            .map(|&(n, _, _)| element("TEXCOORD", u32::from(n), 0, u32::from(n), 0xf))
            .collect();
        let mut next_row = attrs.iter().map(|a| u32::from(a.0) + 1).max().unwrap_or(0);
        halves.sort_unstable();
        for &(n, lo, hi) in &halves {
            for (index, m) in [(2 * u32::from(n), lo), (2 * u32::from(n) + 1, hi)] {
                if m != 0 {
                    // Four channels, as the vertex side declares them: Metal links an input
                    // only to an output of the same type.
                    ins.push(element(HALF, index, 0, next_row, 0xf));
                    next_row += 1;
                }
            }
        }
        let mut outs: Vec<SigElement> = targets
            .iter()
            .map(|&(n, m)| element("SV_Target", u32::from(n), 16, u32::from(n), m))
            .collect();
        if depth {
            outs.push(element("SV_Depth", 0, 17, 0, 1));
        }
        let inputs = attrs
            .iter()
            .map(|&(n, m, flat)| PsInput {
                usage: Usage::Generic,
                row: n,
                mask: m,
                attr: n,
                flat,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        // Entry VGPRs, as `SPI_PS_INPUT_ADDR` enables them: barycentric pairs first (in common
        // order: PerspectiveCenter, PerspectiveCentroid, LinearCenter, LinearCentroid,
        // PerspectiveSample, LinearSample), then system values from position x (bit 8) on.
        // shortcut: without the register image, exact barycentric modes and sparse system-value
        // bits (e.g. FrontFace without Position.zw) cannot be distinguished; upgrade when
        // `SPI_PS_INPUT_ADDR` is decoded from the 0x1c8 register image.
        const BARY_BITS: [u32; 6] = [1, 2, 5, 6, 0, 4];
        let mut bary_pairs = barycentric_entry_vgprs(&p)
            .into_iter()
            .map(|r| usize::from(r) / 2 + 1)
            .max()
            .unwrap_or(0)
            .min(BARY_BITS.len());
        if interpolates && bary_pairs == 0 {
            bary_pairs = 1;
        }
        let mut addr = 0u32;
        let mut left = i32::from(live_in);
        for &bit in &BARY_BITS[..bary_pairs] {
            addr |= 1 << bit;
            left -= 2;
        }
        // Guess (docs/native-host.md, "Pixel input enables"): the last entry VGPR, when the code
        // reads it only as 16-bit words (SDWA `WORD_0` / `WORD_1` sources), is the fixed-point
        // position (bit 15: x in the low word, y in the high one), not a float system value;
        // the VGPRs before it are laid out as before.
        if left > 0 && live_in > 0 && word_only_entry_vgprs(&p).contains(&((live_in - 1) as u8)) {
            addr |= 1 << 15;
            left -= 1;
        }
        for bit in 8..=14 {
            if left > 0 {
                addr |= 1 << bit;
                left -= 1;
            }
        }
        // The register image's enables, when the description gives them, over the guess.
        if let Some(ena) = ps_input {
            addr = ena;
        }
        // The fixed-point position is made from the float one.
        if addr & (0xF << 8 | 1 << 15) != 0 {
            ins.push(SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(next_row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
            next_row += 1;
        }
        if addr & (1 << 12) != 0 {
            ins.push(SigElement {
                name: "SV_IsFrontFace".into(),
                index: 0,
                kind: 13,
                comp: 5,
                interp: 1,
                row: Some(next_row),
                col: 0,
                cols: 1,
                usage: 0,
                half: false,
            });
        }
        if addr & (1 << 13) != 0 {
            ins.push(SigElement {
                name: "SV_SampleIndex".into(),
                index: 0,
                kind: 12,
                comp: 5,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0,
                half: false,
            });
        }
        if addr & (1 << 14) != 0 {
            ins.push(SigElement {
                name: "SV_Coverage".into(),
                index: 0,
                kind: 14,
                comp: 5,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0,
                half: false,
            });
        }
        let db_shader_control = if uses_pops(&list) { 1 << 16 } else { 0 };
        (
            StageIo::Ps { inputs, input_addr: addr, db_shader_control, patches: Vec::new() },
            (ins, outs),
        )
    };
    Ok((NativeProgram { stage, wave64, vgprs, layout, used, io, code: code.to_vec() }, sigs))
}

/// What a guessed parameter's dwords hold, from the instructions that make them (its channels'
/// values followed back through moves, `v_cndmask_b32` and joins to their sources).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Packing {
    /// 32-bit values: every source is a 32-bit operation (`*_f32` but a 16-bit conversion,
    /// `*_u32`, `*_i32`), an inline constant or a literal that is a normal f32 with a low half
    /// of 0.
    Plain,
    /// Two f16 halves a dword: every source is a packing or 16-bit instruction (`v_fma_mix*`,
    /// `v_cvt_pk*`, `v_cvt_f16_*`, `v_pack_b32_f16`, `v_pk_*`, `*_f16`), an inline constant or
    /// a literal that is no normal f32 (as halves such as 0x3c00 or 0xffffbc00 read).
    Halves,
    /// Some sources are of the second kind, others not.
    Mixed,
    /// Neither: loads, SGPRs, other literals and instructions, with no 16-bit source. Program
    /// inputs count as no source (ids, or what lanes that export nothing on a path hold).
    Unknown,
}

/// Each parameter's (`exp param<n>`) [`Packing`]. A guess (docs/native-host.md, "16-bit
/// parameters of guessed pipelines") that keeps the halves to the parameters that can need them.
fn packed_params(p: &Program) -> std::collections::HashMap<u8, Packing> {
    use std::collections::{HashMap, HashSet};
    const PLAIN: u8 = 1;
    const HALVES: u8 = 2;
    const OTHER: u8 = 4;
    let mut insts: HashMap<Value, &Inst> = HashMap::new();
    let mut phis: HashMap<Value, &[Value]> = HashMap::new();
    for b in &p.blocks {
        for ph in &b.phis {
            phis.insert(ph.value, &ph.args);
        }
        for i in &b.insts {
            for &(_, w) in &i.writes {
                insts.insert(w, i);
            }
        }
    }
    // The kinds of source a value comes from.
    let sources = |v: Value| {
        let (mut todo, mut seen, mut kinds) = (vec![v], HashSet::new(), 0u8);
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(args) = phis.get(&v) {
                todo.extend(args.iter().copied());
                continue;
            }
            let Some(i) = insts.get(&v) else { continue };
            let name = i.name();
            // A write to part of the dword (`sdwa.dst_sel`) that preserves the other bits leaves
            // what the parameter held there, and that old value is as much a source of this one.
            // A half packed into a dword is written one word at a time, and the last write before
            // an export is often a zero to the half the lane does not export (`v_cvt_f16_f32 v3,
            // v9`, then `v_mov_b32 v3, 0 dst_sel:WORD_1`), which would otherwise hide the half.
            if let Fields::Valu(f) = &i.fields
                && let Some(sd) = f.sdwa
                && sd.dst_sel < 6
                && sd.dst_unused == 2
                && let Some(Operand::Vector { reg, .. }) = f.dst
                && let Some(old) = i.read(Reg::V(reg))
            {
                todo.push(old);
            }
            let srcs = match (&i.fields, name) {
                (Fields::Valu(f), "v_mov_b32") => &f.src[..f.src.len().min(1)],
                (Fields::Valu(f), "v_cndmask_b32") => &f.src[..f.src.len().min(2)],
                (Fields::Valu(_), _)
                    if name.starts_with("v_cvt_pk")
                        || name.starts_with("v_cvt_f16_")
                        || name.starts_with("v_fma_mix")
                        || name.starts_with("v_pk_")
                        || name == "v_pack_b32_f16"
                        || name.ends_with("_f16") =>
                {
                    kinds |= HALVES;
                    continue;
                }
                (Fields::Valu(_), _)
                    if name.ends_with("_f32") || name.ends_with("_u32") || name.ends_with("_i32") =>
                {
                    kinds |= PLAIN;
                    continue;
                }
                _ => {
                    kinds |= OTHER;
                    continue;
                }
            };
            for s in srcs {
                match *s {
                    Operand::Const(_) => {}
                    Operand::Literal(0) => {}
                    Operand::Literal(x) if matches!(x >> 23 & 0xff, 0 | 0xff) => kinds |= HALVES,
                    Operand::Literal(x) if x & 0xffff == 0 => kinds |= PLAIN,
                    Operand::Literal(_) => kinds |= OTHER,
                    Operand::Vector { reg, .. } => match i.read(Reg::V(reg)) {
                        Some(v) => todo.push(v),
                        None => kinds |= OTHER,
                    },
                    _ => kinds |= OTHER,
                }
            }
        }
        kinds
    };
    let mut kinds: HashMap<u8, u8> = HashMap::new();
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        if let Fields::Exp { target: t @ 32..=63, src, .. } = &i.fields {
            let k = kinds.entry(t - 32).or_insert(0);
            for s in src.iter().flatten() {
                *k |= match *s {
                    Operand::Vector { reg, .. } => i.read(Reg::V(reg)).map_or(OTHER, sources),
                    _ => OTHER,
                };
            }
        }
    }
    kinds
        .into_iter()
        .map(|(n, k)| {
            let packing = match k {
                0 | PLAIN => Packing::Plain,
                HALVES => Packing::Halves,
                _ if k & HALVES != 0 => Packing::Mixed,
                _ => Packing::Unknown,
            };
            (n, packing)
        })
        .collect()
}

/// `exp prim`'s target.
const EXP_PRIM: u8 = 20;

/// What a mesh-style (NGG) vertex program's stage data would say, inferred from its code. All of
/// it is a guess (docs/native-host.md, "Mesh-style vertex programs"): the register image that
/// holds the group size is not decoded.
/// * The group id arrives in v5 times the group stride, and the program shifts it right
///   (`v_lshrrev_b32 vN, k, v5`): the group is `1 << k` lanes, which is also its maximum
///   vertex and primitive count (the title's programs count both in 7 bits plus one, k = 7).
/// * Triangles, every output per vertex, no clip distances.
/// * LDS: up to the highest `ds_*` offset plus 16 bytes.
// shortcut: LDS addresses are taken as constant 0 plus the offset (all the title's NGG programs
// share three dwords at offsets 0, 4 and 8); a computed address beyond would be out of bounds.
fn mesh_io(
    p: &Program,
    list: &[Instruction],
    wave64: bool,
    outputs: Vec<VsOutput>,
) -> Result<crate::native::MeshIo, ShaderError> {
    let group = p.inputs.iter().find(|i| i.0 == Reg::V(5)).map(|i| i.1);
    let shift = p.blocks.iter().flat_map(|b| &b.insts).find_map(|i| match &i.fields {
        Fields::Valu(v) if i.name() == "v_lshrrev_b32" && group.is_some_and(|g| i.reads.contains(&(Reg::V(5), g))) => {
            match v.src.first() {
                Some(&Operand::Const(c @ 128..=135)) => Some(u32::from(c - 128)),
                _ => None,
            }
        }
        _ => None,
    });
    let Some(shift) = shift else {
        return Err(ShaderError::Unsupported { offset: 0, what: "a mesh-style vertex program whose group stride is not a shift" });
    };
    let threads = 1 << shift;
    let lds_bytes = list
        .iter()
        .filter_map(|i| match i.fields(wave64) {
            Fields::Ds { offset0, offset1, gds: false, .. } => Some((u32::from(offset1) << 8 | u32::from(offset0)) + 16),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    Ok(crate::native::MeshIo {
        outputs,
        clip_cntl: 0,
        threads,
        max_vertices: threads,
        max_primitives: threads,
        topology: 2,
        lds_bytes,
    })
}

/// Infers whether `list` runs as wave64 (else wave32) from ISA signals rather than formatted text
/// (formatting with `wave64 = false` prints every implicit-VCC VALU op as `vcc_lo`).
/// Default is wave64 when neither wave64-only nor wave32-only signals are present.
fn infer_wave64(list: &[Instruction]) -> bool {
    let mut strong_w64 = false;
    let mut strong_w32 = false;
    let mut weak_w64 = false;
    let mut weak_w32 = false;
    for i in list {
        let name = i.name().unwrap_or("");
        let fields = i.fields(false);
        if name.ends_with("_saveexec_b64")
            || name.ends_with("_wrexec_b64")
            || matches!(name, "s_wqm_b64" | "s_quadmask_b64")
        {
            strong_w64 = true;
        }
        if name.ends_with("_saveexec_b32")
            || name.ends_with("_wrexec_b32")
            || matches!(name, "s_wqm_b32" | "s_quadmask_b32")
        {
            strong_w32 = true;
        }
        let (hi_exec, hi_vcc) = touches_hi_mask(&fields);
        if hi_exec {
            strong_w64 = true;
        }
        if hi_vcc {
            weak_w64 = true;
        }
        if let Fields::Sop { dst, src, .. } = &fields {
            let is_64 = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
            let is_32 = name.ends_with("_b32") || name.ends_with("_u32") || name.ends_with("_i32");
            for op in dst.iter().chain(src) {
                if let Operand::Scalar { code, .. } = *op {
                    if is_64 && code == 126 {
                        strong_w64 = true;
                    }
                    // A wave32 program may use the VCC pair as a spare 64-bit SGPR pair
                    // (`s_mov_b64 vcc, s[82:83]` beside `s_and_saveexec_b32`), so only weak.
                    if is_64 && code == 106 {
                        weak_w64 = true;
                    }
                    if is_32 && code == 126 {
                        weak_w32 = true;
                    }
                }
            }
        }
    }
    strong_w64 || (!strong_w32 && (weak_w64 || !weak_w32))
}

/// Whether `fields` (decoded with `wave64 = false`) explicitly names `exec_hi` (127) or `vcc_hi`
/// (107).
fn touches_hi_mask(fields: &Fields) -> (bool, bool) {
    let mut hi_exec = false;
    let mut hi_vcc = false;
    let mut check = |op: &Operand| {
        if let Operand::Scalar { code, .. } = *op {
            if code == 127 {
                hi_exec = true;
            } else if code == 107 {
                hi_vcc = true;
            }
        }
    };
    match fields {
        Fields::Sop { dst, src, .. } => dst.iter().chain(src).for_each(check),
        Fields::Smem { data, base, soffset, .. } => {
            data.iter().chain([base, soffset]).for_each(check);
        }
        Fields::Valu(v) => v.dst.iter().chain(&v.carry).chain(&v.src).for_each(check),
        Fields::Buffer { rsrc, soffset, .. } => {
            check(rsrc);
            check(soffset);
        }
        Fields::Image { rsrc, sampler, .. } => {
            check(rsrc);
            sampler.iter().for_each(check);
        }
        Fields::Flat { saddr, .. } => saddr.iter().for_each(check),
        Fields::Sopp { .. } | Fields::Vintrp { .. } | Fields::Ds { .. } | Fields::Exp { .. } => {}
    }
    (hi_exec, hi_vcc)
}

/// Whether a pixel shader uses Primitive Ordered Pixel Shading (POPS / ROVs).
fn uses_pops(list: &[Instruction]) -> bool {
    let is_pops_const = |op: &Operand| matches!(*op, Operand::Const(239));
    list.iter().any(|i| {
        let name = i.name().unwrap_or("");
        if name == "s_endpgm_ordered_ps_done" {
            return true;
        }
        match i.fields(false) {
            Fields::Sopp { imm } => {
                matches!(name, "s_sendmsg" | "s_sendmsghalt") && imm & 0xF == 7
            }
            Fields::Sop { src, .. } => src.iter().any(is_pops_const),
            Fields::Valu(v) => v.src.iter().any(is_pops_const),
            Fields::Smem { soffset, .. } | Fields::Buffer { soffset, .. } => {
                is_pops_const(&soffset)
            }
            _ => false,
        }
    })
}

/// Entry VGPRs that are explicitly read as source operands before being overwritten (ignoring
/// writes whose only read of the VGPR is the IR's inactive-lane old-value tie).
fn explicit_entry_vgprs(p: &Program) -> Vec<u8> {
    let entry: std::collections::HashMap<Value, u8> = p
        .inputs
        .iter()
        .filter_map(|&(reg, v)| match reg {
            Reg::V(n) => Some((v, n)),
            _ => None,
        })
        .collect();
    let mut found = Vec::new();
    let mark = |found: &mut Vec<u8>, inst: &Inst, reg: u8| {
        if let Some(v) = inst.read(Reg::V(reg))
            && let Some(&n) = entry.get(&v)
            && !found.contains(&n)
        {
            found.push(n);
        }
    };
    let mark_op = |found: &mut Vec<u8>, inst: &Inst, op: &Operand| {
        if let Operand::Vector { reg, dwords } = *op {
            for k in 0..dwords {
                if let Some(r) = reg.checked_add(k) {
                    mark(found, inst, r);
                }
            }
        }
    };
    for block in &p.blocks {
        for inst in &block.insts {
            let name = inst.name();
            match &inst.fields {
                Fields::Valu(v) => {
                    let src_indexed = matches!(
                        name,
                        "v_movrels_b32"
                            | "v_movrelsd_b32"
                            | "v_movrelsd_2_b32"
                            | "v_swaprel_b32"
                    );
                    for (idx, s) in v.src.iter().enumerate() {
                        if idx == 0
                            && src_indexed
                            && let Operand::Vector { reg, .. } = *s
                        {
                            for r in u16::from(reg)..p.vgprs {
                                mark(&mut found, inst, r as u8);
                            }
                        } else {
                            mark_op(&mut found, inst, s);
                        }
                    }
                    let reads_dst = name.contains("fmac")
                        || name.contains("_mac_")
                        || name.contains("dot2c")
                        || name.contains("dot4c")
                        || name.contains("dot8c")
                        || matches!(name, "v_swap_b32" | "v_swaprel_b32" | "v_writelane_b32");
                    if reads_dst && let Some(d) = &v.dst {
                        if name == "v_swaprel_b32"
                            && let Operand::Vector { reg, .. } = *d
                        {
                            for r in u16::from(reg)..p.vgprs {
                                mark(&mut found, inst, r as u8);
                            }
                        } else {
                            mark_op(&mut found, inst, d);
                        }
                    }
                }
                Fields::Vintrp { dst, src, .. } => {
                    mark_op(&mut found, inst, src);
                    if name == "v_interp_p2_f32" {
                        mark_op(&mut found, inst, dst);
                    }
                }
                Fields::Ds { addr, data, .. } => {
                    for o in addr.iter().chain(data) {
                        mark_op(&mut found, inst, o);
                    }
                }
                Fields::Buffer { data, addr, offen, idxen, .. } => {
                    if *offen || *idxen {
                        mark_op(&mut found, inst, addr);
                    }
                    if (name.contains("_store_") || name.contains("_atomic_"))
                        && let Some(d) = data
                    {
                        mark_op(&mut found, inst, d);
                    }
                }
                Fields::Image { data, addr, .. } => {
                    for a in addr {
                        mark_op(&mut found, inst, a);
                    }
                    if name.contains("_store") || name.contains("_atomic_") {
                        mark_op(&mut found, inst, data);
                    }
                }
                Fields::Flat { addr, data, .. } => {
                    for o in [addr, data].into_iter().flatten() {
                        mark_op(&mut found, inst, o);
                    }
                }
                Fields::Exp { src, .. } => {
                    for s in src.iter().flatten() {
                        mark_op(&mut found, inst, s);
                    }
                }
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => {}
            }
        }
    }
    found
}

/// Entry VGPRs every explicit read of which is a VALU source taken as a 16-bit word (SDWA
/// `WORD_0` / `WORD_1`): how console code unpacks the fixed-point pixel position.
fn word_only_entry_vgprs(p: &Program) -> Vec<u8> {
    let entry: std::collections::HashMap<Value, u8> = p
        .inputs
        .iter()
        .filter_map(|&(reg, v)| match reg {
            Reg::V(n) => Some((v, n)),
            _ => None,
        })
        .collect();
    let (mut words, mut other) = (Vec::new(), Vec::new());
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &inst.fields else { continue };
        for (idx, s) in v.src.iter().enumerate() {
            let Operand::Vector { reg, dwords } = *s else { continue };
            for r in (0..dwords).filter_map(|k| reg.checked_add(k)) {
                let Some(&n) = inst.read(Reg::V(r)).and_then(|v| entry.get(&v)) else { continue };
                let word = dwords == 1
                    && v.sdwa.is_some_and(|w| w.src_sel.get(idx).is_some_and(|&sel| sel == 4 || sel == 5));
                let list = if word { &mut words } else { &mut other };
                if !list.contains(&n) {
                    list.push(n);
                }
            }
        }
    }
    // Reads the walk above does not classify (interpolation, memory addresses, exports...).
    let all = explicit_entry_vgprs(p);
    words.retain(|n| !other.contains(n) && all.contains(n));
    words
}

/// Entry VGPR indices read as barycentrics (`i`/`j`) by `v_interp_p1*` / `v_interp_p2*`,
/// following plain `v_mov_b32` copies and phis.
fn barycentric_entry_vgprs(p: &Program) -> Vec<u8> {
    let entry: std::collections::HashMap<Value, u8> = p
        .inputs
        .iter()
        .filter_map(|&(reg, v)| match reg {
            Reg::V(n) => Some((v, n)),
            _ => None,
        })
        .collect();
    let defs: std::collections::HashMap<Value, &Inst> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .flat_map(|i| i.writes.iter().map(move |w| (w.1, i)))
        .collect();
    let phis: std::collections::HashMap<Value, &[Value]> = p
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .map(|phi| (phi.value, phi.args.as_slice()))
        .collect();

    let mut out = Vec::new();
    let mut trace = |start: Value| {
        let mut stack = vec![start];
        let mut seen = Vec::new();
        while let Some(v) = stack.pop() {
            if seen.contains(&v) {
                continue;
            }
            seen.push(v);
            if let Some(&n) = entry.get(&v) {
                if !out.contains(&n) {
                    out.push(n);
                }
            } else if let Some(&args) = phis.get(&v) {
                stack.extend_from_slice(args);
            } else if let Some(&inst) = defs.get(&v)
                && inst.name() == "v_mov_b32"
                && let Fields::Valu(f) = &inst.fields
                && f.abs == 0
                && f.neg == 0
                && f.sdwa.is_none()
                && f.dpp.is_none()
                && let Some(&Operand::Vector { reg, .. }) = f.src.first()
                && let Some(src_v) = inst.read(Reg::V(reg))
            {
                stack.push(src_v);
            }
        }
    };

    for block in &p.blocks {
        for inst in &block.insts {
            let name = inst.name();
            match &inst.fields {
                Fields::Vintrp { src: Operand::Vector { reg, .. }, .. }
                    if matches!(name, "v_interp_p1_f32" | "v_interp_p2_f32") =>
                {
                    if let Some(v) = inst.read(Reg::V(*reg)) {
                        trace(v);
                    }
                }
                Fields::Valu(v) if matches!(name, "v_interp_p1ll_f16" | "v_interp_p2_f16") => {
                    if let Some(&Operand::Vector { reg, .. }) = v.src.get(1)
                        && let Some(val) = inst.read(Reg::V(reg))
                    {
                        trace(val);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDPGM: u32 = 0xBF81_0000;

    fn words(ws: &[u32]) -> Vec<u8> {
        ws.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn meta_with(records: &[[u8; 32]]) -> Vec<u8> {
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        meta[14] = records.len() as u8;
        for r in records {
            meta.extend_from_slice(r);
        }
        let mut hash = [0u8; 32];
        hash[0] = 0x43;
        meta.extend_from_slice(&hash);
        meta
    }

    fn rec(kind: u8, root: u8, user_data: u8, slot: u8) -> [u8; 32] {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4] = kind;
        r[5] = root;
        r[20..23].copy_from_slice(&[4, user_data, slot]);
        r
    }

    /// A pixel program exporting a float colour to mrt0 and, in mrt1.x, the bits of a float it
    /// made (pi): with mrt1 an integer target (`Options::integer_targets` bit 1), output row 1
    /// is uint, row 0 stays float (the store is `export_tests::an_integer_target_stores_the_bits`).
    #[test]
    fn integer_targets_declare_uint_outputs_and_store_the_bits() {
        let code = words(&[
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0x7E02_02F0, // v_mov_b32 v1, 0.5
            0x7E06_02FF, 0x4049_0FDB, // v_mov_b32 v3, pi
            0x0604_0680, // v_add_f32 v2, 0, v3
            0xF800_100F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 vm
            0xF800_1811, 0x0000_0002, // exp mrt1 v2, off, off, off done vm
            ENDPGM,
        ]);
        let c = container(HwStage::Ps, &code, &[0; 0x10]).unwrap();
        let rows = |o: super::super::Options| {
            let dxil = super::super::translate_with(&c, o).unwrap().dxil;
            let part = crate::Container::parse(&dxil).unwrap().part(FourCC::OSG1).unwrap().data.to_vec();
            // Each 32-byte element: register (row) at 20, component type at 16.
            let base = crate::dxbc::u32_at(&part, 4).unwrap() as usize;
            let n = crate::dxbc::u32_at(&part, 0).unwrap() as usize;
            let mut rows: Vec<_> = (0..n)
                .map(|i| (crate::dxbc::u32_at(&part, base + 32 * i + 20).unwrap(), crate::dxbc::u32_at(&part, base + 32 * i + 16).unwrap()))
                .collect();
            rows.sort();
            (rows, dxil)
        };
        let int = super::super::Options { integer_targets: 0b10, ..Default::default() };
        // D3D component types: 1 uint, 3 float.
        let (r, made) = rows(int);
        assert_eq!(r, vec![(0, 3), (1, 1)]);
        let (r, plain) = rows(Default::default());
        assert_eq!(r, vec![(0, 3), (1, 3)]);
        assert_ne!(made, plain);
        // A mask naming targets the program does not export changes nothing, byte for byte.
        let other = super::super::Options { integer_targets: 0b1100, ..Default::default() };
        assert_eq!(rows(other).1, plain);
    }

    /// A pixel program exporting only blue and alpha (`exp ... compr`, `en = 0xc`) or only alpha
    /// (`en = 0x8`): the translated `SV_Target0` starts at red and marks only the exported
    /// channels written. Metal Shader Converter maps a target's output from red onward, so an
    /// element starting at blue put blue in red and alpha in green
    /// (`state_tests::a_partial_pixel_export_writes_the_alpha_channel` draws it).
    #[test]
    fn a_partial_colour_export_keeps_its_channels() {
        for (export, sources, written) in [
            (0xF800_1C0C, 0x0000_0080, 0xC), // exp mrt0, off, off, v0, v0 done compr vm
            (0xF800_1808, 0x0000_0000, 0x8), // exp mrt0, off, off, off, v0 done vm
        ] {
            let code = words(&[0x7E00_02F2, export, sources, ENDPGM]); // v_mov_b32 v0, 1.0
            let c = container(HwStage::Ps, &code, &[0; 0x10]).unwrap();
            let dxil = super::super::translate_with(&c, Default::default()).unwrap().dxil;
            let part = crate::Container::parse(&dxil).unwrap().part(FourCC::OSG1).unwrap().data.to_vec();
            // One 32-byte element: the mask at 24, the never-written mask at 25.
            assert_eq!(crate::dxbc::u32_at(&part, 0).unwrap(), 1);
            let at = crate::dxbc::u32_at(&part, 4).unwrap() as usize;
            assert_eq!((part[at + 24], part[at + 25]), (0xF, !written & 0xF), "export {export:#x}");
        }
    }

    /// `v_interp_p1_f32 v2, v0, attr0.x`, `v_interp_p2_f32 v2, v1, attr0.x`, then `exp mrt0` of
    /// v2 in x and `s_endpgm`: a pixel shader of one attribute and one colour.
    fn pixel_code() -> Vec<u8> {
        words(&[0xC808_0000, 0xC809_0001, 0xF800_0801, 0x0000_0002, ENDPGM])
    }

    #[test]
    fn a_pixel_shaders_attributes_and_exports_are_inferred() {
        let meta = [0u8; 0x10];
        let (p, (ins, outs)) = infer(HwStage::Ps, &pixel_code(), &meta).unwrap();
        let StageIo::Ps { inputs, input_addr, .. } = &p.io else {
            panic!("not a pixel program");
        };
        assert_eq!((inputs.len(), inputs[0].attr, inputs[0].mask), (1, 0, 1));
        // Perspective-centre barycentrics only.
        assert_eq!(*input_addr, 2);
        assert_eq!(ins.len(), 1);
        assert_eq!(
            (outs[0].name.as_str(), outs[0].kind, outs[0].row),
            ("SV_Target", 16, Some(0))
        );
        let c = container(HwStage::Ps, &pixel_code(), &meta).unwrap();
        let c = crate::Container::parse(&c).unwrap();
        assert!(c.part(FourCC::ISG1).is_some() && c.part(FourCC::OSG1).is_some());
        let part = c.part(FourCC::ACCC).unwrap();
        assert_eq!(program(part.data).unwrap().stage, HwStage::Ps);
    }

    #[test]
    fn wave64_inference_uses_isa_signals_not_formatted_vcc_lo() {
        let meta = [0u8; 0x10];
        // Implicit-VCC VALU ops (v_cmp_lt_f32_e32 + v_cndmask_b32_e32) format as `vcc_lo` in
        // `text(false)`, yet must default to wave64=true.
        let implicit_vcc = words(&[0x7C02_0300, 0x0204_0903, ENDPGM]);
        assert!(infer(HwStage::Ps, &implicit_vcc, &meta).unwrap().0.wave64);

        // Wave64 saveexec_b64.
        let w64_saveexec = words(&[0xBE80_246A, ENDPGM]);
        assert!(infer(HwStage::Ps, &w64_saveexec, &meta).unwrap().0.wave64);

        // Wave64 split exec_lo + exec_hi moves (exec_hi wins over exec_lo).
        let w64_split = words(&[0xBE80_037E, 0xBE81_037F, ENDPGM]);
        assert!(infer(HwStage::Ps, &w64_split, &meta).unwrap().0.wave64);

        // Wave64 vcc_hi move.
        let w64_vcc_hi = words(&[0xBE80_036B, ENDPGM]);
        assert!(infer(HwStage::Ps, &w64_vcc_hi, &meta).unwrap().0.wave64);

        // Wave32 saveexec_b32 (does not name exec_lo/vcc_lo in text!).
        let w32_saveexec = words(&[0xBE80_3C01, ENDPGM]);
        assert!(!infer(HwStage::Ps, &w32_saveexec, &meta).unwrap().0.wave64);

        // Wave32 SOP touching exec_lo.
        let w32_exec_lo = words(&[0x877E_007E, ENDPGM]);
        assert!(!infer(HwStage::Ps, &w32_exec_lo, &meta).unwrap().0.wave64);

        // Wave32 saveexec_b32 with vcc_hi used as a scratch SGPR: strong wave32 wins.
        let w32_with_vcc_hi = words(&[0xBE80_3C01, 0xBEEB_0302, ENDPGM]);
        assert!(!infer(HwStage::Ps, &w32_with_vcc_hi, &meta).unwrap().0.wave64);

        // s_mov_b64 vcc, s[2:3] alone: wave64 (the default holds).
        let vcc_pair = words(&[0xBEEA_0402, ENDPGM]);
        assert!(infer(HwStage::Ps, &vcc_pair, &meta).unwrap().0.wave64);
        // Beside s_and_saveexec_b32 the VCC pair is a spare SGPR pair: wave32.
        let w32_vcc_pair = words(&[0xBE80_3C01, 0xBEEA_0402, ENDPGM]);
        assert!(!infer(HwStage::Ps, &w32_vcc_pair, &meta).unwrap().0.wave64);
    }

    #[test]
    fn pixel_system_inputs_and_multiple_barycentrics_populate_isg1() {
        let meta = [0u8; 0x10];
        // Two barycentric pairs (v0..v3) + Position (v4..v7) + FrontFace (v8) + Ancillary (v9) +
        // SampleCoverage (v10); v20 is written via v_mov_b32 (not live-in!).
        let code = words(&[
            0xBEFC_0300, // s_mov_b32 m0, s0
            0xC830_0000, // v_interp_p1_f32 v12, v0, attr0.x
            0xC831_0001, // v_interp_p2_f32 v12, v1, attr0.x
            0xC834_0002, // v_interp_p1_f32 v13, v2, attr0.x
            0xC835_0003, // v_interp_p2_f32 v13, v3, attr0.x
            0x0618_090C, // v_add_f32 v12, v12, v4
            0x0618_110C, // v_add_f32 v12, v12, v8
            0x0618_130C, // v_add_f32 v12, v12, v9
            0x0618_150C, // v_add_f32 v12, v12, v10
            0x7E28_02F2, // v_mov_b32 v20, 1.0
            0xF800_180F,
            0x1414_0D0C, // exp mrt0 v12, v13, v20, v20 done vm
            ENDPGM,
        ]);
        let (p, (ins, _)) = infer(HwStage::Ps, &code, &meta).unwrap();
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        // Barycentrics bits 1 & 2 (v0..v3), plus bits 8..=14 (v4..v10).
        let want_addr = (1 << 1) | (1 << 2) | (0x7F << 8);
        assert_eq!(input_addr, want_addr);
        // ISG1 declares TEXCOORD0 + SV_Position + SV_IsFrontFace + SV_SampleIndex + SV_Coverage.
        let kinds: Vec<(u8, Option<u32>, u8)> =
            ins.iter().map(|e| (e.kind, e.row, e.cols)).collect();
        assert_eq!(
            kinds,
            [
                (0, Some(0), 4), // TEXCOORD: four channels, as the vertex side declares them
                (3, Some(1), 4),
                (13, Some(2), 1),
                (12, None, 1),
                (14, None, 1),
            ]
        );
    }

    #[test]
    fn entry_vgpr_read_before_interp_dst_overwrite_stays_live_in() {
        let meta = [0u8; 0x10];
        // v2 is read before v_interp_p1_f32 overwrites v2: must still be counted as Position.x.
        let code = words(&[
            0xD503_0004,
            0x0001_E502, // v_add_f32_e64 v4, v2, 1.0
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0404_0402, // exp mrt0 v2, v4, v4, v4 done vm
            ENDPGM,
        ]);
        let (p, (ins, _)) = infer(HwStage::Ps, &code, &meta).unwrap();
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        assert_eq!(input_addr, (1 << 1) | (1 << 8));
        assert!(ins.iter().any(|e| e.kind == 3 && e.name == "SV_Position"));
    }

    #[test]
    fn the_pixel_input_enables_are_read_from_the_register_image_by_its_kind() {
        let image = |kind: u32, at: usize, w: u32| {
            let mut b = vec![0u8; 0x180];
            b[4..8].copy_from_slice(&kind.to_le_bytes());
            b[at..at + 4].copy_from_slice(&w.to_le_bytes());
            b
        };
        assert_eq!(ps_input_ena(&image(4, 0x58, 0x8080)), Some(0x8080));
        assert_eq!(ps_input_ena(&image(6, 0xac, 0x8c02)), Some(0x8c02));
        assert_eq!(ps_input_ena(&image(4, 0xac, 0x8080)), None, "kind 4 keeps it at 0x58");
        assert_eq!(ps_input_ena(&image(5, 0x58, 0x8080)), None, "another kind");
        assert_eq!(ps_input_ena(&image(4, 0x58, 0)), None, "no pixel inputs");
        assert_eq!(ps_input_ena(&image(4, 0x58, 0x1_0002)), None, "not a 16-bit enable");
        assert_eq!(ps_input_ena(&[4, 0, 0, 0, 4, 0, 0, 0]), None, "short image");
    }

    #[test]
    fn the_pixel_user_sgprs_are_read_from_the_register_image_by_its_kind() {
        let image = |kind: u32, at: usize, w: u32| {
            let mut b = vec![0u8; 0x180];
            b[4..8].copy_from_slice(&kind.to_le_bytes());
            b[at..at + 4].copy_from_slice(&w.to_le_bytes());
            b
        };
        assert_eq!(ps_user_sgprs(&image(4, 0x3c, 13 << 1)), Some(13));
        assert_eq!(
            ps_user_sgprs(&image(6, 0x50, 0x2C00_0000 | 17 << 1 | 1)),
            Some(17),
            "other fields"
        );
        assert_eq!(
            ps_user_sgprs(&image(4, 0x50, 13 << 1)),
            None,
            "kind 4 keeps it at 0x3c"
        );
        assert_eq!(
            ps_user_sgprs(&image(5, 0x3c, 13 << 1)),
            None,
            "another kind"
        );
        assert_eq!(ps_user_sgprs(&image(4, 0x3c, 1)), None, "no user SGPRs");
        assert_eq!(
            ps_user_sgprs(&[4, 0, 0, 0, 4, 0, 0, 0]),
            None,
            "short image"
        );
    }

    #[test]
    fn a_guessed_vertex_program_binds_its_trailing_draw_constants() {
        let code = words(&[
            0x7E00_020A, // v_mov_b32 v0, s10
            0x7E02_020B, // v_mov_b32 v1, s11
            0x7E04_020C, // v_mov_b32 v2, s12
            0x7E06_020D, // v_mov_b32 v3, s13
            0x7E08_020F, // v_mov_b32 v4, s15 (a separate live-in after the gap)
            0xF800_0201, 0x0404_0404, // exp param0, v4, off, off, off
            0xF800_08CF, 0x0302_0100, // exp pos0, v0, v1, v2, v3 done
            ENDPGM,
        ]);
        let meta = meta_with(&[rec(0, 3, 8, 0), rec(0, 3, 9, 1), rec(2, 0, 10, 2)]);
        let container = container(HwStage::Vs, &code, &meta).unwrap();
        let shader = super::super::translate_with(&container, super::super::Options::default()).unwrap();
        let entries: Vec<_> = shader.user_data.iter()
            .filter(|arg| arg.root == RootType::Constants)
            .map(|arg| (arg.slot, arg.index, arg.dword))
            .collect();
        assert_eq!(entries, [(2, 10, 0), (2, 11, 1), (2, 12, 2), (2, 13, 3)]);
    }

    /// The Series X upscale program reads its b500 root constants as s9, s10 and s12, not s11,
    /// from a metadata record that names only s9 (and interpolates nothing). Reading as far as
    /// the program reads on entry stops at s11, and s12 was refused as a hardware SGPR input. The
    /// register image's user SGPR count (13) takes the constants to s12.
    #[test]
    fn a_pixel_programs_last_root_constants_reach_its_register_images_user_sgprs() {
        let code = words(&[
            0x7E00_0209, // v_mov_b32 v0, s9
            0x7E02_020A, // v_mov_b32 v1, s10
            0x7E04_020C, // v_mov_b32 v2, s12
            0xF800_080F,
            0x0202_0100, // exp mrt0 v0, v1, v2, v2 done
            ENDPGM,
        ]);
        let meta = meta_with(&[rec(0, 3, 8, 0), rec(2, 0, 9, 1)]);
        let constants = |p: &NativeProgram| {
            p.layout
                .iter()
                .find(|r| r.root == RootType::Constants)
                .map(|r| (r.user_data, r.sgprs))
        };
        let (p, _) = infer(HwStage::Ps, &code, &meta).unwrap();
        assert_eq!(constants(&p), Some((9, 2)));
        let c = container(HwStage::Ps, &code, &meta).unwrap();
        let refused =
            super::super::translate_with(&c, super::super::Options::default()).unwrap_err();
        assert!(
            refused.to_string().contains("a hardware SGPR input"),
            "{refused}"
        );

        let c = container_with_inputs(HwStage::Ps, &code, &meta, None, Some(13)).unwrap();
        let at = c.windows(4).position(|w| w == MAGIC).unwrap();
        assert_eq!(constants(&program(&c[at..]).unwrap()), Some((9, 4)));
        super::super::translate_with(&c, super::super::Options::default()).unwrap();
        // With the input enables too, both ride in the part.
        let c = container_with_inputs(HwStage::Ps, &code, &meta, Some(0x8080), Some(13)).unwrap();
        let at = c.windows(4).position(|w| w == MAGIC).unwrap();
        let p = program(&c[at..]).unwrap();
        assert_eq!(constants(&p), Some((9, 4)));
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        assert_eq!(input_addr, 0x8080);
    }

    #[test]
    fn decoded_pixel_input_enables_replace_the_guess_and_declare_the_position() {
        // Reads v1 only: the guess takes it as the second barycentric VGPR.
        let code = words(&[0xF800_180F, 0x0101_0101, ENDPGM]); // exp mrt0 v1, v1, v1, v1 done vm
        let meta = [0u8; 0x10];
        let (p, (ins, _)) = infer_with(HwStage::Ps, &code, &meta, Some(0x8080), None, None).unwrap();
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        assert_eq!(input_addr, 0x8080);
        assert!(ins.iter().any(|e| e.kind == 3 && e.name == "SV_Position"), "{ins:?}");
        // The enables ride in the container's FSPG part, after the metadata.
        let c = container_with_inputs(HwStage::Ps, &code, &meta, Some(0x8080), None).unwrap();
        let at = c.windows(4).position(|w| w == MAGIC).unwrap();
        let StageIo::Ps { input_addr, .. } = program(&c[at..]).unwrap().io else {
            panic!("not PS");
        };
        assert_eq!(input_addr, 0x8080);
    }

    #[test]
    fn an_entry_vgpr_read_only_as_words_is_guessed_as_the_fixed_point_position() {
        let meta = [0u8; 0x10];
        // v_cvt_f32_u32 v0, v1 src0_sel:WORD_0; v_cvt_f32_u32 v2, v1 src0_sel:WORD_1;
        // exp mrt0 v0, v2, v0, v2 done vm
        let code = words(&[0x7E00_0CF9, 0x0604_1601, 0x7E04_0CF9, 0x0605_1601, 0xF800_180F, 0x0200_0200, ENDPGM]);
        let (p, (ins, _)) = infer(HwStage::Ps, &code, &meta).unwrap();
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        // v0 keeps the old guess (position x), v1 is the fixed-point position.
        assert_eq!(input_addr, (1 << 8) | (1 << 15));
        assert!(ins.iter().any(|e| e.kind == 3 && e.name == "SV_Position"), "{ins:?}");
        // Read whole as well (v_mov_b32 v3, v1), it stays a float system value.
        let code = words(&[0x7E00_0CF9, 0x0604_1601, 0x7E06_0301, 0xF800_180F, 0x0300_0300, ENDPGM]);
        let (p, _) = infer(HwStage::Ps, &code, &meta).unwrap();
        let StageIo::Ps { input_addr, .. } = p.io else {
            panic!("not PS");
        };
        assert_eq!(input_addr, (1 << 8) | (1 << 9));
    }

    #[test]
    fn pops_pixel_shader_enables_db_shader_control() {
        let meta = [0u8; 0x10];
        let pops_const = words(&[0x8102_81EF, ENDPGM]); // s_add_i32 s2, src_pops_exiting_wave_id, 1
        let pops_msg = words(&[0xBF90_0007, ENDPGM]); // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        for code in [pops_const, pops_msg] {
            let (p, _) = infer(HwStage::Ps, &code, &meta).unwrap();
            let StageIo::Ps { db_shader_control, .. } = p.io else {
                panic!("not PS");
            };
            assert_eq!(db_shader_control, 1 << 16);
        }
        let (plain, _) = infer(HwStage::Ps, &pixel_code(), &meta).unwrap();
        let StageIo::Ps { db_shader_control, .. } = plain.io else {
            panic!("not PS");
        };
        assert_eq!(db_shader_control, 0);
    }

    #[test]
    fn vs_infers_heaps_avoids_vertex_table_collision_and_expands_constants() {
        // Metadata: Constants at s4 (slot 0), Table at s8 (slot 1) -> Constants expands to 4 SGPRs.
        let meta = meta_with(&[rec(2, 0, 4, 0), rec(0, 3, 8, 1)]);
        let code = words(&[
            0xBE8C_030A, // s_mov_b32 s12, s10
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0x1200_0000, // s_load_dwordx8 s[16:23], s[12:13], s9
            0xBE8E_030B, // s_mov_b32 s14, s11
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0010, // s_load_dwordx4 s[24:27], s[14:15], 0x10
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
            0xF800_08CF,
            0x0706_0504, // exp pos0 v4, v5, v6, v7 done
            ENDPGM,
        ]);
        let (p, _) = infer(HwStage::Vs, &code, &meta).unwrap();
        assert!(p.layout.iter().any(|r| r.root == RootType::Constants && r.user_data == 4 && r.sgprs == 4));
        assert!(p.layout.iter().any(|r| r.root == RootType::ResourceHeap && r.user_data == 10));
        assert!(p.layout.iter().any(|r| r.root == RootType::SamplerHeap && r.user_data == 11));
        assert!(p.layout.iter().any(|r| r.slot == VERTEX_TABLE && r.user_data == 0));

        // When metadata occupies s0, VERTEX_TABLE must not collide with s0, and an indexed vertex
        // fetch from s[2:3] infers VERTEX_TABLE at s[2:3].
        let meta_s0 = meta_with(&[rec(0, 3, 0, 0)]);
        let vs_vt2 = words(&[
            0xF408_0201,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[2:3], 0x0
            0xEA52_2000,
            0x8002_0100, // tbuffer_load_format_xyz v[1:3], v0, s[8:11], 0 format:32_32_32_FLOAT idxen
            0xF800_08CF,
            0x0303_0201, // exp pos0 v1, v2, v3, v3 done
            ENDPGM,
        ]);
        let (p2, _) = infer(HwStage::Vs, &vs_vt2, &meta_s0).unwrap();
        assert!(p2.layout.iter().any(|r| r.root == RootType::Table && r.user_data == 0));
        assert!(p2.layout.iter().any(|r| r.slot == VERTEX_TABLE && r.user_data == 2));
        assert!(!p2.layout.iter().any(|r| r.slot == VERTEX_TABLE && r.user_data == 0));

        // Genuinely unknown SGPR address (non-descriptor s_load_dword from s[6:7]) is NOT promoted
        // to a root parameter; it tracks as a title-memory address.
        let unknown = words(&[
            0xF400_0203,
            0xFA00_0000, // s_load_dword s8, s[6:7], 0x0
            0xF800_08CF,
            0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            ENDPGM,
        ]);
        let (p3, _) = infer(HwStage::Vs, &unknown, &meta_s0).unwrap();
        let ir = crate::ir::build(&p3.code, p3.wave64, p3.vgprs).unwrap();
        let r = crate::resource::track(&ir, &p3.layout, p3.stage, None).unwrap();
        assert!(
            r.scalar
                .iter()
                .any(|&(_, a)| a.param == crate::resource::MEMORY),
            "{r:?}"
        );
    }

    /// A mesh-style vertex program as the title's start: lane 0 alone (EXEC 1) takes the group
    /// id from v5 by a shift of 7, then every lane exports a position and a primitive.
    pub(crate) fn ngg_code() -> Vec<u8> {
        words(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF,
            0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941,
            0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
    }

    #[test]
    fn a_vertex_program_exporting_primitives_is_a_mesh_program() {
        let (p, _) = infer(HwStage::Vs, &ngg_code(), &meta_with(&[])).unwrap();
        assert_eq!(p.stage, HwStage::Ms);
        let StageIo::Ms(ms) = &p.io else { panic!("not a mesh program: {:?}", p.io) };
        assert_eq!((ms.threads, ms.max_vertices, ms.max_primitives, ms.topology), (128, 128, 128, 2));
        // Translated as a mesh shader; its EXEC of a constant 1 is lane 0 of each console wave.
        let c = container(HwStage::Vs, &ngg_code(), &meta_with(&[])).unwrap();
        let options = super::super::Options { wave32_host: true, zero_copy_memory: true, ..Default::default() };
        let h = super::super::translate_with(&c, options).unwrap();
        assert_eq!(h.stage, HwStage::Ms);
    }

    /// The program of a container's `FSPG` part.
    fn part_program(c: &[u8]) -> NativeProgram {
        let c = dxbc::Container::parse(c).unwrap();
        crate::native_programs(c.part(FourCC::ACCC).unwrap().data).unwrap().remove(0)
    }

    /// A pixel part with a root signature but no input words writes them as 0, which reads as
    /// none: the inputs and root parameters are guessed as without it, and the root signature is
    /// found after them. A part without one is as before (no tag).
    #[test]
    fn a_pixel_part_with_a_root_signature_and_no_input_words_reads_as_none() {
        let meta = meta_with(&[rec(2, 0, 0, 0)]);
        let root = crate::native::tests::rts0(&[(1, 1)]);
        let with = container_with_root(HwStage::Ps, &pixel_code(), &meta, None, None, Some(&root)).unwrap();
        let without = container(HwStage::Ps, &pixel_code(), &meta).unwrap();
        let (a, b) = (part_program(&with), part_program(&without));
        assert_eq!((a.io, a.layout), (b.io, b.layout));
        let c = dxbc::Container::parse(&with).unwrap();
        let part = c.part(FourCC::ACCC).unwrap().data;
        let after_meta = 16 + u32_at(part, 8).unwrap() as usize + u32_at(part, 12).unwrap() as usize;
        assert_eq!(root_of(part, after_meta + 8), Some(&root[..]));
        assert!(!without.ends_with(ROOT_TAG));
        assert_eq!(without, container_with_root(HwStage::Ps, &pixel_code(), &meta, None, None, None).unwrap());
    }

    /// The vertex buffer table (s0/s1) is no root argument: where root views are title memory
    /// (a vertex program with `zero_copy_memory`), its address is not read from user data, which
    /// no host could fill (the fetch then read from address 0, and nothing was drawn).
    #[test]
    fn the_vertex_table_is_not_read_from_user_data_where_root_views_are_title_memory() {
        let code = words(&[
            0xBE82_0300, // s_mov_b32 s2, s0
            0xBE83_0301, // s_mov_b32 s3, s1
            0xF408_0201,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[2:3], 0x0
            0xEA52_2000,
            0x8002_0100, // tbuffer_load_format_xyz v[1:3], v0, s[8:11], 0 format:32_32_32_FLOAT idxen
            0xF800_08CF,
            0x0303_0201, // exp pos0 v1, v2, v3, v3 done
            ENDPGM,
        ]);
        let (p, _) = infer(HwStage::Vs, &code, &meta_with(&[])).unwrap();
        assert!(p.layout.iter().any(|r| r.slot == VERTEX_TABLE && r.user_data == 0));
        let c = container(HwStage::Vs, &code, &meta_with(&[])).unwrap();
        for zero_copy_memory in [false, true] {
            let options = super::super::Options { wave32_host: true, zero_copy_memory, ..Default::default() };
            let h = super::super::translate_with(&c, options).unwrap();
            assert!(h.user_data.iter().all(|u| u.slot != VERTEX_TABLE), "{zero_copy_memory}: {:?}", h.user_data);
            assert!(!h.memory);
        }
    }

    /// The vertex buffer table's address is only an address: a program that uses s0 as a number
    /// (exports it, as it is, copied, or with an offset added) is refused, with and without
    /// `zero_copy_memory`. No host has a value for it.
    #[test]
    fn the_vertex_tables_address_used_as_a_number_is_refused() {
        let exported = [
            0x7E02_0200, // v_mov_b32 v1, s0
            0xF800_08CF,
            0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        let copied = [
            0xBE82_0300, // s_mov_b32 s2, s0
            0x7E02_0202, // v_mov_b32 v1, s2
            0xF800_08CF,
            0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        let offset = [
            0x8002_9000, // s_add_u32 s2, s0, 16
            0x7E02_0202, // v_mov_b32 v1, s2
            0xF800_08CF,
            0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        for (name, code) in [("exported", &exported[..]), ("copied", &copied[..]), ("offset", &offset[..])] {
            let code = words(code);
            let (p, _) = infer(HwStage::Vs, &code, &meta_with(&[])).unwrap();
            assert!(p.layout.iter().any(|r| r.slot == VERTEX_TABLE && r.user_data == 0), "{name}");
            let c = container(HwStage::Vs, &code, &meta_with(&[])).unwrap();
            for zero_copy_memory in [false, true] {
                let options = super::super::Options { wave32_host: true, zero_copy_memory, ..Default::default() };
                let e = super::super::translate_with(&c, options).err().map(|e| e.to_string());
                assert!(
                    e.as_deref().is_some_and(|e| e.contains("a root descriptor")),
                    "{name}, zero_copy_memory {zero_copy_memory}: {e:?}"
                );
            }
        }
    }

    /// Only parameters that may hold two f16 halves get `HALF` outputs, those that can hold
    /// nothing else first and their `TEXCOORD` last: param0 is a 32-bit float product (plain),
    /// param1 a literal of two f16s (either), param2 a `v_cvt_pkrtz_f16_f32` or 0 (halves).
    #[test]
    fn halves_go_to_parameters_that_may_hold_them() {
        let code = [
            0x7E02_02F2, // v_mov_b32 v1, 1.0
            0x1004_0301, // v_mul_f32 v2, v1, v1
            0x7E06_02FF, 0x3C00_3800, // v_mov_b32 v3, 0x3c003800
            0x5E08_0301, // v_cvt_pkrtz_f16_f32 v4, v1, v1
            0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
            0x020A_0880, // v_cndmask_b32 v5, 0, v4, vcc
            0xF800_0201, 0x0000_0002, // exp param0 v2
            0xF800_0211, 0x0000_0003, // exp param1 v3
            0xF800_0221, 0x0000_0005, // exp param2 v5
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        let (_, (_, outs)) = infer(HwStage::Vs, &words(&code), &meta_with(&[])).unwrap();
        let named = |name: &str| -> Vec<u32> { outs.iter().filter(|o| o.name == name).map(|o| o.index).collect() };
        assert_eq!(named(HALF), [4, 5, 2, 3], "{outs:?}");
        assert_eq!(named("TEXCOORD"), [0, 1, 2], "{outs:?}");
        let k = packed_params(&crate::ir::build(&words(&code), true, 256).unwrap());
        assert_eq!((k[&0], k[&1], k[&2]), (Packing::Plain, Packing::Unknown, Packing::Halves));
    }

    /// A parameter whose last write zeroes one half of its dword and keeps the other (`v_mov_b32
    /// v2, 0 dst_sel:WORD_1` after `v_cvt_f16_f32 v2, v1`) still holds halves: the bits the write
    /// keeps are the half. Judged by the write alone the parameter is plain 0 and the vertex
    /// program exports no `HALF` rows, so the pixel program's `user(half10)` links to nothing (the
    /// world's particle pass, refused by the converter).
    #[test]
    fn a_half_kept_below_a_zeroed_word_still_counts() {
        let code = [
            0x7E02_02F2, // v_mov_b32 v1, 1.0
            0x7E04_1501, // v_cvt_f16_f32 v2, v1
            0x7E04_02F9, 0x0086_1580, // v_mov_b32 v2, 0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE
            0xF800_0201, 0x0000_0002, // exp param0 v2
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        let k = packed_params(&crate::ir::build(&words(&code), true, 256).unwrap());
        assert_eq!(k[&0], Packing::Halves);
        let (_, (_, outs)) = infer(HwStage::Vs, &words(&code), &meta_with(&[])).unwrap();
        let named = |name: &str| -> Vec<u32> { outs.iter().filter(|o| o.name == name).map(|o| o.index).collect() };
        assert_eq!(named(HALF), [0, 1], "{outs:?}");
    }

    /// A parameter its pixel shader reads and the vertex program does not write is written too
    /// (`Options::extra_params`), even when a `HALF` element of another parameter has its index:
    /// the converter refused the pipeline (`user(texcoord8)` not written by the vertex shader).
    #[test]
    fn an_extra_parameter_is_written_beside_a_half_of_its_index() {
        let code = [
            0x7E02_02F2, // v_mov_b32 v1, 1.0
            0x7E06_02FF, 0x3C00_3800, // v_mov_b32 v3, 0x3c003800
            0xF800_0201, 0x0000_0001, // exp param0 v1
            0xF800_0211, 0x0000_0003, // exp param1 v3 (HALF2, HALF3)
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            ENDPGM,
        ];
        let c = container(HwStage::Vs, &words(&code), &meta_with(&[])).unwrap();
        let options = super::super::Options { extra_params: 1 << 2, ..Default::default() };
        let h = super::super::translate_with(&c, options).unwrap();
        let c = crate::Container::parse(&h.dxil).unwrap();
        let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let named = |name: &str| -> Vec<u32> { outs.iter().filter(|o| o.name == name).map(|o| o.index).collect() };
        assert_eq!(named(HALF), [2, 3], "{outs:?}");
        assert_eq!(named("TEXCOORD"), [0, 1, 2], "{outs:?}");
    }

    /// Translates `code` as a guessed vertex program with root constants in user data 0 (s8 of a
    /// mesh program).
    fn mesh(code: &[u32]) -> Result<super::super::HostShader, ShaderError> {
        let c = container(HwStage::Vs, &words(code), &meta_with(&[rec(2, 0, 0, 0)])).unwrap();
        let options = super::super::Options { wave32_host: true, zero_copy_memory: true, ..Default::default() };
        super::super::translate_with(&c, options)
    }

    #[test]
    fn mesh_spill_retry_restores_the_mask_from_both_arms() {
        const NOP: u32 = 0xBF80_0000;
        let code = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5 (128 mesh threads)
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xD765_0000, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBF06_8008, // s_cmp_eq_u32 s8, 0
            0xBF85_0006, // s_cbranch_scc1 RIGHT
            0xBE94_046A, // s_mov_b64 s[20:21], vcc
            0xD761_000E, 0x0001_0014, // v_writelane_b32 v14, s20, 0
            0xD761_000E, 0x0001_0415, // v_writelane_b32 v14, s21, 2
            0xBF82_0008, // s_branch RESTORE
            0xBE98_046A, // RIGHT: s_mov_b64 s[24:25], vcc
            0xD761_000E, 0x0001_0018, // v_writelane_b32 v14, s24, 0
            0xD761_000E, 0x0001_0419, // v_writelane_b32 v14, s25, 2
            NOP, NOP, NOP, // Room for a write with a literal lane selector.
            0xD760_0014, 0x0001_010E, // RESTORE: v_readlane_b32 s20, v14, 0
            0xD760_0015, 0x0001_050E, // v_readlane_b32 s21, v14, 2
            0xBF06_8108, // s_cmp_eq_u32 s8, 1
            0xBF85_0002, // s_cbranch_scc1 JOIN
            0xD4C4_0014, 0x0002_0089, // v_cmp_gt_u32 s[20:21], 9, v0
            0xD501_0001, 0x0051_0280, // JOIN: v_cndmask_b32 v1, 0, 1, s[20:21]
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let emit = |code: &[u32], enabled| {
            let previous = super::super::PROVE_MESH_SPILL_COPIES.replace(Some(enabled));
            let result = mesh(code);
            super::super::PROVE_MESH_SPILL_COPIES.set(previous);
            result
        };
        let err = emit(&code, false).unwrap_err();
        assert!(matches!(
            err,
            ShaderError::Unsupported { what: super::super::UNMADE_MASK_JOIN, .. }
        ), "{err}");
        let restored = emit(&code, true).unwrap();

        let mut direct = code;
        direct[10] = 0x0001_006A; // Spill vcc_lo directly in both arms.
        direct[12] = 0x0001_046B; // Spill vcc_hi directly in both arms.
        direct[16] = direct[10];
        direct[18] = direct[12];
        assert_eq!(restored.dxil, emit(&direct, false).unwrap().dxil);

        for lane in [64, 66] {
            let mut overwritten = code;
            overwritten[19..22].copy_from_slice(&[0xD761_000E, 0x0001_FE81, lane]);
            assert!(matches!(
                emit(&overwritten, true),
                Err(ShaderError::Unsupported { what: super::super::UNMADE_MASK_JOIN, .. })
            ), "selector {lane}");
        }

        let mut dynamic = code;
        dynamic[19..22].copy_from_slice(&[0xD761_000E, 0x0000_1081, NOP]); // Lane selector s8.
        assert!(emit(&dynamic, true).is_err());

        let mut wave32 = code;
        wave32[0] = 0xBEFE_0381; // s_mov_b32 exec_lo, 1
        wave32[2] = 0xBEFE_03C1; // s_mov_b32 exec_lo, -1
        wave32[8] = 0xBE94_036A; // s_mov_b32 s20, vcc_lo
        wave32[14] = 0xBE98_036A; // s_mov_b32 s24, vcc_lo
        for first in [11, 17, 24] {
            wave32[first..first + 2].fill(NOP); // No high dword on Wave32.
        }
        let err = emit(&wave32, false).unwrap_err();
        assert!(matches!(
            err,
            ShaderError::Unsupported { what: super::super::UNMADE_MASK_JOIN, .. }
        ), "{err}");
        assert_eq!(emit(&wave32, true).unwrap_err(), err);

        let mut pixel = code[..27].to_vec();
        pixel[..5].fill(NOP);
        pixel.extend([
            0xD4C4_0014, 0x0002_0089, // v_cmp_gt_u32 s20, 9, v0
            0xD501_0001, 0x0051_0280, // v_cndmask_b32 v1, 0, 1, s20
            0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            ENDPGM,
        ]);
        let pixel = container(HwStage::Ps, &words(&pixel), &meta_with(&[rec(2, 0, 8, 0)])).unwrap();
        let c = crate::Container::parse(&pixel).unwrap();
        let native = program(c.part(FourCC::ACCC).unwrap().data).unwrap();
        assert_eq!(native.stage, HwStage::Ps);
        assert!(native.wave64);
        let previous = super::super::PROVE_MESH_SPILL_COPIES.replace(Some(false));
        let off = super::super::translate(&pixel).map(|shader| shader.dxil);
        super::super::PROVE_MESH_SPILL_COPIES.set(Some(true));
        let on = super::super::translate(&pixel).map(|shader| shader.dxil);
        super::super::PROVE_MESH_SPILL_COPIES.set(previous);
        assert!(off == on, "pixel output must be independent of the mesh retry");
    }

    #[test]
    fn a_mesh_mask_join_reads_each_lanes_bit_of_the_scalar_pair() {
        let code = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5 (128 mesh threads)
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xD765_0000, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
            0x8014_8108, // s_add_u32 s20, s8, 1
            0x8095_8108, // s_sub_u32 s21, s8, 1
            0xBF06_8008, // s_cmp_eq_u32 s8, 0
            0xBF85_0002, // s_cbranch_scc1 join
            0xD4C4_0014, 0x0002_0089, // v_cmp_gt_u32 s[20:21], 9, v0
            0xD501_0001, 0x0051_0280, // join: v_cndmask_b32 v1, 0, 1, s[20:21]
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let shader = mesh(&code).unwrap();
        assert_eq!(shader.stage, HwStage::Ms);

        let mut missing_high = code;
        missing_high[6] = 0xBF80_0000; // s_nop 0: s21 is an unknown hardware input
        let err = mesh(&missing_high).unwrap_err();
        assert!(err.to_string().contains("high dword is not known"), "{err}");

        // Wave32 needs only s20, even when s21 has no value on the data edge.
        let mut wave32 = missing_high;
        wave32[0] = 0xBEFE_0381; // s_mov_b32 exec_lo, 1
        wave32[2] = 0xBEFE_03C1; // s_mov_b32 exec_lo, -1
        mesh(&wave32).unwrap();

        // Each 32-lane host wave can read a different first lane of v0.
        let mut split = code.to_vec();
        split.splice(7..8, [
            0x7E14_0500, // v_readfirstlane_b32 s10, v0
            0xBF06_800A, // s_cmp_eq_u32 s10, 0
        ]);
        let err = mesh(&split).unwrap_err();
        assert!(err.to_string().contains("lane-mask join"), "{err}");
        let mut split_high = code;
        split_high[6] = 0x7E2A_0500; // v_readfirstlane_b32 s21, v0
        let err = mesh(&split_high).unwrap_err();
        assert!(err.to_string().contains("lane-mask join"), "{err}");

        // Both arms jump to the join, but different lanes enter them. The
        // compare before the fork can include lanes that take the data arm.
        let divergent = [
            &code[..5],
            &[
                0xD4C4_000A, 0x0002_0089, // v_cmp_gt_u32 s[10:11], 9, v0
                0x7DA8_0084, // v_cmpx_gt_u32 4, v0
                0xBF88_0003, // s_cbranch_execz mask
                code[5], code[6], // data arm
                0xBF82_0001, // s_branch join
                0xBE94_040A, // mask: s_mov_b64 s[20:21], s[10:11]
                0xBEFE_04C1, // join: s_mov_b64 exec, -1
            ],
            &code[11..],
        ].concat();
        let err = mesh(&divergent).unwrap_err();
        assert!(err.to_string().contains("lane-mask join"), "{err}");
    }

    /// An NGG/mesh epilogue that saves `exec = 1` in `s[8:9]`, restores `exec` from `s[8:9]`
    /// before `s_cbranch_execz`, and then overwrites `s8` with `v_readfirstlane_b32` (such as
    /// `f89a0ef85ac9fbda` and `5b54d21b22f3c507`): because `exec` is a non-zero constant,
    /// `s_cbranch_execz` is never taken and every lane sees the `v_readfirstlane_b32` result in
    /// `s8` instead of the old lane mask.
    #[test]
    fn a_mesh_program_reading_first_lane_behind_a_constant_execz_branch_translates() {
        let code = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0xBE88_047E, // s_mov_b64 s[8:9], exec
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5 (128 mesh threads)
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBEFE_0408, // s_mov_b64 exec, s[8:9]
            0xBF88_0002, // s_cbranch_execz join
            0x7E02_0287, // v_mov_b32 v1, 7
            0x7E10_0501, // v_readfirstlane_b32 s8, v1
            0xBEFE_04C1, // join: s_mov_b64 exec, -1
            0x7E02_0208, // v_mov_b32 v1, s8 (read s8 as data)
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let shader = mesh(&code).unwrap();
        assert_eq!(shader.stage, HwStage::Ms);
    }

    /// The title's mesh programs read root constants of two dwords (b500, user data 13 and 14 in
    /// their metadata, which gives one) just below the descriptor heap's SGPR (15, inferred).
    /// The constants reach up to the heap, so the second dword is user data, not a hardware SGPR.
    #[test]
    fn root_constants_reach_up_to_an_inferred_heap() {
        let code = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE8B_0380, // s_mov_b32 s11, 0
            0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
            0x8010_0908, // s_add_u32 s16, s8, s9
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE030_0000, 0x1003_0100, // buffer_load_dword v1, off, s[12:15], s16
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let meta = meta_with(&[rec(2, 0, 0, 0)]);
        let (p, _) = infer(HwStage::Vs, &words(&code), &meta).unwrap();
        assert!(p.layout.iter().any(|r| r.root == RootType::ResourceHeap && r.user_data == 2), "{:?}", p.layout);
        assert!(p.layout.iter().any(|r| r.root == RootType::Constants && r.user_data == 0 && r.sgprs == 2), "{:?}", p.layout);
        mesh(&code).unwrap();
    }

    /// The title's upscale pixel program reads its b500 root constants as four dwords, s9 to s12,
    /// from a metadata record that names only s9 (and interpolates nothing). The constants take
    /// the SGPRs after them that the program reads on entry, so s10 to s12 are user data, not
    /// hardware SGPR inputs.
    #[test]
    fn a_pixel_programs_last_root_constants_take_the_sgprs_it_reads_after_them() {
        let code = [
            0x7E00_0209, // v_mov_b32 v0, s9
            0x7E02_020A, // v_mov_b32 v1, s10
            0x7E04_020B, // v_mov_b32 v2, s11
            0x7E06_020C, // v_mov_b32 v3, s12
            0xF800_080F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done
            ENDPGM,
        ];
        let meta = meta_with(&[rec(0, 3, 8, 0), rec(2, 0, 9, 1)]);
        let (p, _) = infer(HwStage::Ps, &words(&code), &meta).unwrap();
        assert!(p.layout.iter().any(|r| r.root == RootType::Constants && r.user_data == 9 && r.sgprs == 4), "{:?}", p.layout);
        let c = container(HwStage::Ps, &words(&code), &meta).unwrap();
        super::super::translate_with(&c, super::super::Options::default()).unwrap();
        // An interpolating program's primitive mask, which follows its user SGPRs and only
        // reaches M0, is not taken.
        let interp = [
            0x7E00_0209, // v_mov_b32 v0, s9
            0xBEFC_030A, // s_mov_b32 m0, s10
            0xC808_0000, 0xC809_0001, // v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x
            0xF800_0803, 0x0000_0200, // exp mrt0 v0, v2 done
            ENDPGM,
        ];
        let (p, _) = infer(HwStage::Ps, &words(&interp), &meta).unwrap();
        assert!(p.layout.iter().any(|r| r.root == RootType::Constants && r.user_data == 9 && r.sgprs == 1), "{:?}", p.layout);
        // Constants the program reads past SGPRs it writes first (s10, s11) reach up to its
        // primitive mask (s13): s12 is theirs (two of the title's G-buffer pixel programs).
        let gap = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xBE8B_0380, // s_mov_b32 s11, 0
            0x7E06_020C, // v_mov_b32 v3, s12
            0xBEFC_030D, // s_mov_b32 m0, s13
            0xC808_0000, 0xC809_0001, // v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x
            0xF800_0803, 0x0000_0203, // exp mrt0 v3, v2 done
            ENDPGM,
        ];
        let (p, _) = infer(HwStage::Ps, &words(&gap), &meta).unwrap();
        assert!(p.layout.iter().any(|r| r.root == RootType::Constants && r.user_data == 9 && r.sgprs == 4), "{:?}", p.layout);
        let c = container(HwStage::Ps, &words(&gap), &meta).unwrap();
        super::super::translate_with(&c, super::super::Options::default()).unwrap();
    }

    /// `s_sext_i32_i16` and `s_sext_i32_i8` (some of the title's mesh programs) translate.
    #[test]
    fn scalar_sign_extensions_translate() {
        mesh(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_1A08, // s_sext_i32_i16 s9, s8
            0xBE8A_1909, // s_sext_i32_i8 s10, s9
            0x7E02_020A, // v_mov_b32 v1, s10
            0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
        .unwrap();
    }

    /// The title's G-buffer pixel programs compare a value with its quad neighbour's
    /// (`v_cmp_gt_f32 vcc, v9, -v9 quad_perm:[2,3,0,1]`): a compare with DPP reads src0 from the
    /// lane the pattern names, as other DPP operations do.
    #[test]
    fn a_pixel_program_compares_with_dpp() {
        let code = [
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0x7C08_04FA, 0xFF4C_4E02, // v_cmp_gt_f32 vcc, v2, -v2 quad_perm:[2,3,0,1] bound_ctrl:1 fi:1
            0xD501_0003, 0x01A9_E480, // v_cndmask_b32 v3, 0, 1.0, vcc
            0xF800_180F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
            ENDPGM,
        ];
        let c = container(HwStage::Ps, &words(&code), &meta_with(&[])).unwrap();
        let options = super::super::Options { wave32_host: true, ..Default::default() };
        super::super::translate_with(&c, options).unwrap();
    }

    #[test]
    fn pixel_compares_with_16bit_dpp_and_64bit_or_partial_mask_refusals() {
        let options = super::super::Options { wave32_host: true, ..Default::default() };
        let run = |cmp: [u32; 2], restore_exec: bool| {
            let mut code = vec![
                0x7E04_02FF,
                0x0000_3C00, // v_mov_b32 v2, 0x3c00 (1.0f16)
                0x7E06_02FF,
                0x0000_0204, // v_mov_b32 v3, 0x204 (+inf | -inf class mask)
            ];
            if restore_exec {
                code.extend([
                    0x7E06_0280, // v_mov_b32 v3, 0
                    0xBE84_037E, // s_mov_b32 s4, exec_lo
                    cmp[0],
                    cmp[1],
                    0x7E06_02F2, // v_mov_b32 v3, 1.0
                    0xBEFE_0304, // s_mov_b32 exec_lo, s4
                    0xF800_180F,
                    0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
                    ENDPGM,
                ]);
            } else {
                code.extend([
                    cmp[0],
                    cmp[1],
                    0xD501_0003,
                    0x01A9_E480, // v_cndmask_b32 v3, 0, 1.0, vcc
                    0xF800_180F,
                    0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
                    ENDPGM,
                ]);
            }
            let c = container(HwStage::Ps, &words(&code), &meta_with(&[])).unwrap();
            super::super::translate_with(&c, options)
        };
        // Full-mask 16-bit DPP compares (`v_cmp_gt_f16`, `v_cmp_lt_i16`, `v_cmp_class_f16`,
        // `v_cmpx_eq_u16`) lower through `Lower::half_src`.
        run([0x7D98_04FA, 0xFF4C_4E02], false).expect("v_cmp_gt_f16 dpp");
        run([0x7D12_04FA, 0xFF08_1102], false).expect("v_cmp_lt_i16 row_shr:1 bound_ctrl:1");
        run([0x7D1E_06FA, 0xFF0C_1B02], false).expect("v_cmp_class_f16 dpp");
        run([0x7D74_04FA, 0xFF0C_B102], true).expect("v_cmpx_eq_u16 dpp");

        // 64-bit compare with DPP and partial `row_mask`/`bank_mask` compares stay refused.
        let err64 = run([0x7DC4_04FA, 0xFF0C_B102], false).unwrap_err();
        assert!(err64.to_string().contains("a 64-bit compare with DPP"), "{err64}");
        let err_mask = run([0x7D98_04FA, 0x530C_4E02], false).unwrap_err();
        assert!(
            err_mask.to_string().contains("a compare with DPP row masks or bounds"),
            "{err_mask}"
        );
    }

    /// The title's G-buffer mesh programs test a uniform value as a lane mask: in the lanes of
    /// an EXEC region (lane < count), a VALU compare of an SGPR, ANDed with EXEC, its SCC kept in
    /// an SGPR and branched on later. The compare holds the same bit in every lane, so SCC (some
    /// lane set) is that bit, in every lane.
    #[test]
    fn a_mesh_program_keeps_the_scc_of_a_uniform_lane_mask() {
        // EXEC as a v_cmpx sets it, or as the join of two lane conditions.
        let cmpx: &[u32] = &[0x7DA8_0008]; // v_cmpx_gt_u32 s8, v0
        let join: &[u32] = &[
            0xD4C4_001E, 0x0002_0008, // v_cmp_gt_u32 s[30:31], s8, v0
            0xD4C1_0020, 0x0002_0208, // v_cmp_lt_u32 s[32:33], s8, v1
            0x88FE_201E, // s_or_b64 exec, s[30:31], s[32:33]
        ];
        let program = |exec: &[u32], cmp: [u32; 2]| {
            let mut code = vec![
                0xBEFE_0481, // s_mov_b64 exec, 1
                0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
                0xBEFE_04C1, // s_mov_b64 exec, -1
            ];
            code.extend(exec);
            code.extend([
                0xBF88_0007, // s_cbranch_execz 7
                cmp[0], cmp[1], // v_cmp_ge_f32 vcc, <src0>, 0
                0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
                0xBE94_03FD, // s_mov_b32 s20, src_scc
                0xBF01_8014, // s_cmp_lg_i32 s20, 0
                0xBF84_0001, // s_cbranch_scc0 1
                0x7E00_02F2, // v_mov_b32 v0, 1.0
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
                0xF800_0941, 0x0000_0001, // exp prim v1 done
                ENDPGM,
            ]);
            code
        };
        for exec in [cmpx, join] {
            mesh(&program(exec, [0xD406_006A, 0x0001_0008])).unwrap(); // src0 s8: uniform
            // A compare of a VGPR differs between lanes: SCC is a ballot the mesh stage cannot
            // take.
            let e = mesh(&program(exec, [0xD406_006A, 0x0001_0100])).unwrap_err(); // src0 v0
            assert!(e.to_string().contains("lane mask"), "{e}");
        }
    }

    /// The NGG vertex programs ahead of the G-buffer test EXEC without such a mask: the compare
    /// ANDed with an `s_cselect` of -1 and 0 by SCC, then `s_andn2_b64 sN, exec, mask`, its SCC
    /// kept and branched on (was refused: "a lane mask read as data"). On EXEC the mask is a
    /// function of uniform atoms, so SCC (some lane of EXEC outside it) is its complement.
    #[test]
    fn a_mesh_program_keeps_the_scc_of_exec_without_a_uniform_lane_mask() {
        let program = |cmp: [u32; 2]| {
            [
                0xBEFE_0481, // s_mov_b64 exec, 1
                0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
                0xBF88_000A, // s_cbranch_execz 10
                cmp[0], cmp[1], // v_cmp_ge_f32 vcc, <src0>, 0
                0xBF0D_8008, // s_bitcmp1_b32 s8, 0
                0x8598_80C1, // s_cselect_b64 s[24:25], -1, 0
                0x8798_186A, // s_and_b64 s[24:25], vcc, s[24:25]
                0x8A96_187E, // s_andn2_b64 s[22:23], exec, s[24:25]
                0xBE94_03FD, // s_mov_b32 s20, src_scc
                0xBF01_8014, // s_cmp_lg_i32 s20, 0
                0xBF84_0001, // s_cbranch_scc0 1
                0x7E00_02F2, // v_mov_b32 v0, 1.0
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
                0xF800_0941, 0x0000_0001, // exp prim v1 done
                ENDPGM,
            ]
        };
        mesh(&program([0xD406_006A, 0x0001_0008])).unwrap(); // src0 s8: uniform
        let e = mesh(&program([0xD406_006A, 0x0001_0100])).unwrap_err(); // src0 v0
        assert!(e.to_string().contains("lane mask"), "{e}");
    }

    /// Mesh programs compute wave-uniform floats in VGPRs (`v_sub_f32`, `v_mul_f32`, `v_max_f32`),
    /// compare them (`v_cmp_gt_f32`), and recover a scalar boolean via `s_and_b64 ..., exec` +
    /// `s_mul_i32 ..., 1.0, src_scc`. Proves wave-uniform VGPR chains translate while per-lane
    /// VGPR inputs, narrower-EXEC writes, and `v_readfirstlane_b32` sources stay refused.
    #[test]
    fn a_mesh_program_tests_a_compare_of_a_wave_uniform_vgpr_chain() {
        // 1. Uniform VGPR chain inside a branched EXEC region (`s_cbranch_execz`): translates.
        let uniform = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_03F0, // s_mov_b32 s9, 0.5
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_0009, // s_cbranch_execz +9
            0xD504_000A, 0x0000_1208, // v_sub_f32_e64 v10, s8, s9
            0x1014_14F4, // v_mul_f32 v10, 2.0, v10
            0x2014_1480, // v_max_f32 v10, 0.0, v10
            0xD404_0016, 0x0002_14F2, // v_cmp_gt_f32 s[22:23], 1.0, v10
            0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        mesh(&uniform).unwrap();

        // 1a. Uniform VGPR chain written under full EXEC before a narrowed-EXEC compare without
        //     a branch: every lane reaching the block holds the uniform value, so translates.
        let full_exec_then_narrow = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_03F0, // s_mov_b32 s9, 0.5
            0xD504_000A, 0x0000_1208, // v_sub_f32_e64 v10, s8, s9 (full EXEC)
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0 (narrowed EXEC, no branch)
            0xD404_0016, 0x0002_14F2, // v_cmp_gt_f32 s[22:23], 1.0, v10
            0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        mesh(&full_exec_then_narrow).unwrap();

        // 2. Per-lane VGPR input (v0) in the chain: stays refused.
        let mut per_lane = uniform;
        per_lane[7] = 0x0002_0008; // v_sub_f32_e64 v10, s8, v0
        let e = mesh(&per_lane).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 3. Uniform VALU write under a narrower per-lane EXEC than the compare: stays refused
        //    because inactive lanes retain their prior per-lane value in v10.
        let narrower = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_03F0, // s_mov_b32 s9, 0.5
            0x7E14_0300, // v_mov_b32 v10, v0 (per-lane initial value)
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE98_246A, // s_and_saveexec_b64 s[24:25], vcc
            0xD504_000A, 0x0000_1208, // v_sub_f32_e64 v10, s8, s9 (narrower EXEC!)
            0xBEFE_0418, // s_mov_b64 exec, s[24:25]
            0xD404_0016, 0x0002_14F2, // v_cmp_gt_f32 s[22:23], 1.0, v10
            0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&narrower).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 4. Unbranched narrowed-EXEC block: v10 is written and compared under the same narrowed
        //    EXEC, then s20 is read after restoring EXEC. Because lanes outside EXEC still run
        //    the lowered compare with their stale per-lane v10, this must stay refused.
        let unbranched_narrow = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_03F0, // s_mov_b32 s9, 0.5
            0x7E14_0300, // v_mov_b32 v10, v0 (per-lane prior value)
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0 (narrows EXEC without branching)
            0xD504_000A, 0x0000_1208, // v_sub_f32_e64 v10, s8, s9 (guarded by narrowed EXEC)
            0xD404_0016, 0x0002_14F2, // v_cmp_gt_f32 s[22:23], 1.0, v10
            0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x1000_0014, // v_mul_f32 v0, s20, v0 (read in lanes outside narrowed EXEC!)
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&unbranched_narrow).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 5. Scalar leaf from v_readfirstlane_b32 (could split across 32-lane halves): refused.
        let readfirst = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_000A, // s_cbranch_execz +10
            0x7E12_0500, // v_readfirstlane_b32 s9, v0
            0xD504_000A, 0x0000_1208, // v_sub_f32_e64 v10, s8, s9
            0x1014_14F4, // v_mul_f32 v10, 2.0, v10
            0x2014_1480, // v_max_f32 v10, 0.0, v10
            0xD404_0016, 0x0002_14F2, // v_cmp_gt_f32 s[22:23], 1.0, v10
            0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&readfirst).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");
    }

    /// Same mesh `s_andn2_b64` / `src_scc` test, but under a disjunctive EXEC
    /// (`exec = (s8 > v0) & (!bit0(s8) | !(v1 > 0))`) where `v1 > 0` is not decided by
    /// `exec == true` alone yet cancels out of `exec & cmp` on every active lane.
    #[test]
    fn a_mesh_program_tests_a_uniform_mask_under_a_disjunctive_exec() {
        let program = |cmp: [u32; 2]| {
            [
                0xBEFE_0481, // s_mov_b64 exec, 1
                0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
                0xBF0D_8008, // s_bitcmp1_b32 s8, 0
                0x8598_80C1, // s_cselect_b64 s[24:25], -1, 0
                0xD404_006A, 0x0001_0101, // v_cmp_gt_f32 vcc, v1, 0 (per-lane)
                0x87EA_186A, // s_and_b64 vcc, vcc, s[24:25]
                0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc (disjunctive EXEC)
                0xBF88_0008, // s_cbranch_execz 8
                cmp[0], cmp[1], // v_cmp_ge_f32 vcc, <src0>, 0
                0x8A96_6A7E, // s_andn2_b64 s[22:23], exec, vcc
                0xBE94_03FD, // s_mov_b32 s20, src_scc
                0xBF01_8014, // s_cmp_lg_i32 s20, 0
                0xBF84_0001, // s_cbranch_scc0 1
                0x7E00_02F2, // v_mov_b32 v0, 1.0
                0xBEFE_04C1, // s_mov_b64 exec, -1
                0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
                0xF800_0941, 0x0000_0001, // exp prim v1 done
                ENDPGM,
            ]
        };
        mesh(&program([0xD406_006A, 0x0001_0008])).unwrap(); // src0 s8: uniform
        let e = mesh(&program([0xD406_006A, 0x0001_0101])).unwrap_err(); // src0 v1: per-lane
        assert!(e.to_string().contains("lane mask"), "{e}");
    }

    /// Mesh programs join two uniform lane masks (`s_cselect_b64` and `-1`) at an acyclic
    /// wave-uniform join before testing `s_and_b64 ..., vcc, exec` + `s_mul_i32 ..., 1.0, src_scc`.
    /// `uniform_mask_atom` + `Bools::share_uniform` prove the `Atom::Phi` mask wave-uniform, while
    /// a per-lane join, per-lane arm, split-wave (`v_readfirstlane_b32`) join, loop-enclosed join,
    /// acyclic join fed by loop exits on a loop-defined SCC, or Wave64 rewritten `vcc_hi` stays
    /// refused.
    #[test]
    fn a_mesh_program_tests_a_uniform_mask_phi_at_a_uniform_join() {
        // 1. Uniform diamond (s_cbranch_scc1) joining s_cselect_b64(-1, 0) and -1: translates.
        let uniform = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_0009, // s_cbranch_execz +9
            0xBF0D_8008, // s_bitcmp1_b32 s8, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1
            0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
            0xBF82_0001, // s_branch +1
            0xBEEA_04C1, // s_mov_b64 vcc, -1
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        mesh(&uniform).unwrap();

        // 2. Per-lane split (v_cmp_eq_u32 + s_cbranch_vccz) into the same join: refused.
        let mut per_lane_join = uniform;
        per_lane_join[5] = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
        per_lane_join[6] = 0xBF86_0003; // s_cbranch_vccz +3
        let e = mesh(&per_lane_join).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 3. Uniform diamond, but arm A sets vcc from a per-lane compare: refused.
        let mut per_lane_arm = uniform;
        per_lane_arm[7] = 0xD401_006A; // v_cmp_lt_f32 vcc, v0, 0.0
        per_lane_arm[8] = 0x0001_0100;
        let e = mesh(&per_lane_arm).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 4. Split-wave diamond (`v_readfirstlane_b32` -> `split_scc`): two host waves of a
        // wave64 mesh program can take opposite arms, so refused.
        let split_wave = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_000A, // s_cbranch_execz +10
            0x7E12_0500, // v_readfirstlane_b32 s9, v0
            0xBF0D_8009, // s_bitcmp1_b32 s9, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1
            0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
            0xBF82_0001, // s_branch +1
            0xBEEA_04C1, // s_mov_b64 vcc, -1
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&split_wave).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 5. Uniform diamond inside a loop (`on_cycle(b)`): refused.
        let in_loop = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_0380, // s_mov_b32 s9, 0
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_000C, // s_cbranch_execz +12
            0xBF0D_8009, // s_bitcmp1_b32 s9, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1
            0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
            0xBF82_0001, // s_branch +1
            0xBEEA_04C1, // s_mov_b64 vcc, -1
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0x8009_8109, // s_add_u32 s9, s9, 1
            0xBF0A_0809, // s_cmp_lt_u32 s9, s8
            0xBF85_FFF4, // s_cbranch_scc1 -12
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&in_loop).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 6. Acyclic join fed by two loop exits (`s_cbranch_scc1 OUT1` on loop-defined `w`, and
        // `v_cmpx_gt_u32` + `s_cbranch_execz OUT2`): lanes can leave on different iterations, so
        // `w` is not wave-uniform across exits even though OUT1, OUT2, and J are acyclic; refused.
        let loop_exit_join = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE89_0380, // s_mov_b32 s9, 0
            0x8009_8109, // LOOP: s_add_u32 s9, s9, 1
            0xBF0A_0809, // s_cmp_lt_u32 s9, s8 (loop-defined w)
            0xBF85_0003, // s_cbranch_scc1 +3 -> OUT1
            0x7DA8_0009, // v_cmpx_gt_u32 s9, v0 (per-lane exit)
            0xBF88_0003, // s_cbranch_execz +3 -> OUT2
            0xBF82_FFFA, // s_branch -6 -> LOOP
            0xBEEA_04C1, // OUT1: s_mov_b64 vcc, -1
            0xBF82_0001, // s_branch +1 -> J
            0xBEEA_0480, // OUT2: s_mov_b64 vcc, 0
            0xBEFE_04C1, // J: s_mov_b64 exec, -1
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&loop_exit_join).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 7. Wave64 arm B rewrites only `vcc_hi` before the join: `pair_high` mismatch refuses.
        let rewritten_hi_arm = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_000A, // s_cbranch_execz +10
            0xBF0D_8008, // s_bitcmp1_b32 s8, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1
            0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
            0xBF82_0002, // s_branch +2
            0xBEEA_04C1, // s_mov_b64 vcc, -1
            0xBEEB_0380, // s_mov_b32 vcc_hi, 0 (corrupts high 32 lanes!)
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&rewritten_hi_arm).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 8. Wave64 rewrites `vcc_hi` after the join (even when `vcc_hi`'s phi is live) before
        // `s_and_b64`: `Lanes::join` reuses `Atom::Phi(phi_lo)` for `(phi_lo, 0)`, so `split_use`
        // must refuse.
        let rewritten_hi_after = [
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            0xBF88_000B, // s_cbranch_execz +11
            0xBF0D_8008, // s_bitcmp1_b32 s8, 0
            0xBF85_0003, // s_cbranch_scc1 +3
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1
            0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
            0xBF82_0001, // s_branch +1
            0xBEEA_04C1, // s_mov_b64 vcc, -1
            0xBE98_046A, // s_mov_b64 s[24:25], vcc (keeps phi_hi live at join)
            0xBEEB_0380, // s_mov_b32 vcc_hi, 0 (splits phi_lo from phi_hi!)
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
            0x1000_0014, // v_mul_f32 v0, s20, v0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        let e = mesh(&rewritten_hi_after).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");
    }

    /// The NGG vertex programs ahead of the G-buffer spill SGPRs to VGPR lanes on two paths
    /// into a join and read the lane back after it (was refused: "a cross-lane operation in a
    /// mesh shader"): the read is a phi of the SGPRs written.
    #[test]
    fn a_mesh_program_reads_back_an_sgpr_spilled_on_two_paths() {
        mesh(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE94_03F2, // s_mov_b32 s20, 1.0
            0xBE95_0380, // s_mov_b32 s21, 0
            0xBF0D_9F08, // s_bitcmp1_b32 s8, 31
            0xBF85_0003, // s_cbranch_scc1 3
            0xD761_000E, 0x0001_0614, // v_writelane_b32 v14, s20, 3
            0xBF82_0002, // s_branch 2
            0xD761_000E, 0x0001_0615, // v_writelane_b32 v14, s21, 3
            0xD760_0016, 0x0001_070E, // v_readlane_b32 s22, v14, 3
            0x7E00_0216, // v_mov_b32 v0, s22
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
        .unwrap();
    }

    /// Mesh programs spill `src_scc` (`Operand::Const(253)`) to a VGPR lane with
    /// `v_writelane_b32 vN, src_scc, lane` and read it back via `v_readlane_b32` (matching
    /// `678ca6e4dc2733d9`, which was refused as `"a VGPR of spilled SGPRs read per lane"`).
    /// Covers both single-path `st.restored` and two-path diamond `spill_slot` joins.
    #[test]
    fn a_mesh_program_reads_back_spilled_src_scc_from_single_and_joined_paths() {
        // 1. Single-path spill/restore of `src_scc` (`st.restored`).
        mesh(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBF01_8008, // s_cmp_lg_i32 s8, 0
            0xD761_000E, 0x0001_08FD, // v_writelane_b32 v14, src_scc, 4
            0xBF00_8008, // s_cmp_eq_i32 s8, 0 (clobbers SCC before restore)
            0xD760_0016, 0x0001_090E, // v_readlane_b32 s22, v14, 4
            0xBF01_8016, // s_cmp_lg_i32 s22, 0
            0xBF84_0001, // s_cbranch_scc0 +1
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
        .unwrap();

        // 2. Two-path diamond joining `src_scc` on arm A with SGPR `s20` on arm B (`spill_slot`).
        mesh(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE94_0381, // s_mov_b32 s20, 1
            0xBF0D_8008, // s_bitcmp1_b32 s8, 0
            0xBF85_0004, // s_cbranch_scc1 +4
            0xBF0D_8108, // s_bitcmp1_b32 s8, 1 (sets SCC)
            0xD761_000E, 0x0001_08FD, // v_writelane_b32 v14, src_scc, 4
            0xBF82_0002, // s_branch +2
            0xD761_000E, 0x0001_0814, // v_writelane_b32 v14, s20, 4
            0xD760_0016, 0x0001_090E, // v_readlane_b32 s22, v14, 4
            0xBF01_8016, // s_cmp_lg_i32 s22, 0
            0xBF84_0001, // s_cbranch_scc0 +1
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
        .unwrap();
    }

    /// They also swap a mask and data between two SGPRs by three XORs (was refused: "a lane
    /// mask read as data"): the last XOR gives back the data.
    #[test]
    fn a_mesh_program_swaps_a_mask_and_data_by_three_xors() {
        mesh(&[
            0xBEFE_0481, // s_mov_b64 exec, 1
            0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xBE96_0308, // s_mov_b32 s22, s8
            0xBE98_047E, // s_mov_b64 s[24:25], exec
            0x8918_1618, // s_xor_b32 s24, s24, s22
            0x8916_1618, // s_xor_b32 s22, s24, s22
            0x8918_1618, // s_xor_b32 s24, s24, s22
            0x7E00_0218, // v_mov_b32 v0, s24
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ])
        .unwrap();
    }

    /// Mesh programs join an earlier scalar phi `P` (with two distinct incoming values) with a
    /// copy of `P` that a divergent arm routed through two chained three-XOR swaps with lane masks
    /// (`6f85a72819335f92` et al., previously refused as `"a lane mask read as data"`):
    /// `Lower::copy_leaf` stops at the common dominating phi `P` instead of expanding `P` into its
    /// own distinct inputs, and `live_edges_from` keeps `P`'s edges live when both arms bring
    /// missing copies of `P`.
    #[test]
    fn a_mesh_join_of_swapped_copies_of_an_earlier_phi_resolves_to_that_phi() {
        // 1. Positive: earlier uniform diamond produces `P = phi(s8, 1.0)` in `s20`; a later
        //    divergent arm swaps `s[20:21]` through lane mask `s[22:23]` and back (putting the
        //    returned copy in `Val::Missing(LANE_MASK)`); the join of `[P, swapped_copy(P)]`
        //    resolves to `P`.
        let same_earlier_phi = [
            0xBEFE_0481, // 0: s_mov_b64 exec, 1
            0x2C0A_0A87, // 1: v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // 2: s_mov_b64 exec, -1
            0xBE95_03F2, // 3: s_mov_b32 s21, 1.0
            0xBF0D_8008, // 4: s_bitcmp1_b32 s8, 0
            0xBF85_0002, // 5: s_cbranch_scc1 +2
            0xBE94_0308, // 6: s_mov_b32 s20, s8
            0xBF82_0001, // 7: s_branch +1
            0xBE94_03F2, // 8: s_mov_b32 s20, 1.0
            // Merge 1: P = phi(s8, 1.0) in s20.
            0xD4C2_0016, 0x0002_0080, // 9..10: v_cmp_eq_u32 s[22:23], 0, v0 (mask 1)
            0xD4C4_0018, 0x0002_0090, // 11..12: v_cmp_gt_u32 s[24:25], 16, v0 (mask 2)
            0xBE9A_2418, // 13: s_and_saveexec_b64 s[26:27], s[24:25]
            0xBF88_0006, // 14: s_cbranch_execz +6
            // Swap #1: s[20:21] <-> s[22:23] => s[22:23] holds P, s[20:21] holds mask 1.
            0x8996_1416, // 15: s_xor_b64 s[22:23], s[22:23], s[20:21]
            0x8994_1416, // 16: s_xor_b64 s[20:21], s[22:23], s[20:21]
            0x8996_1416, // 17: s_xor_b64 s[22:23], s[22:23], s[20:21]
            // Swap #2: s[20:21] <-> s[22:23] => s[20:21] holds P again (Val::Missing in Lower).
            0x8994_1614, // 18: s_xor_b64 s[20:21], s[20:21], s[22:23]
            0x8996_1614, // 19: s_xor_b64 s[22:23], s[20:21], s[22:23]
            0x8994_1614, // 20: s_xor_b64 s[20:21], s[20:21], s[22:23]
            // Merge 2: phi(s20) = [P, swapped_copy(P)].
            0x88FE_1A7E, // 21: s_or_b64 exec, exec, s[26:27]
            0x7E00_0214, // 22: v_mov_b32 v0, s20
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        mesh(&same_earlier_phi).unwrap();

        // 2. Negative: overwriting `s20` with a different value (0.0) in the divergent arm before
        //    the two swaps makes the join bring two distinct values (`P` vs `0.0`), so it stays
        //    refused.
        let mut two_values = same_earlier_phi.to_vec();
        two_values[14] = 0xBF88_0007; // s_cbranch_execz +7
        two_values.insert(15, 0xBE94_0380); // s_mov_b32 s20, 0
        let e = mesh(&two_values).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");

        // 3. Positive + Negative (`live_edges_from`): when BOTH arms of a second diamond route `P`
        //    through two swaps with lane masks (`P` is not directly an arg of Merge 2's phi),
        //    valid `P` translates while an invalid `P` (one arm writes a lane mask) is still
        //    refused rather than defaulting `P` to 0.
        let both_arms_swapped = [
            0xBEFE_0481, // 0: s_mov_b64 exec, 1
            0x2C0A_0A87, // 1: v_lshrrev_b32 v5, 7, v5
            0xBEFE_04C1, // 2: s_mov_b64 exec, -1
            0xBE95_03F2, // 3: s_mov_b32 s21, 1.0
            0xD4C2_0016, 0x0002_0080, // 4..5: v_cmp_eq_u32 s[22:23], 0, v0 (mask 1)
            0xBF0D_8008, // 6: s_bitcmp1_b32 s8, 0
            0xBF85_0002, // 7: s_cbranch_scc1 +2
            0xBE94_0308, // 8: s_mov_b32 s20, s8
            0xBF82_0001, // 9: s_branch +1
            0xBE94_03F2, // 10: s_mov_b32 s20, 1.0  (replaced with lane mask s22 in negative case)
            // Merge 1: P in s20 (never read directly).
            0xBF0D_8108, // 11: s_bitcmp1_b32 s8, 1
            0xBF85_0007, // 12: s_cbranch_scc1 +7
            // Arm A: double-swap s[20:21] with mask 1 s[22:23].
            0x8996_1416, // 13: s_xor_b64 s[22:23], s[22:23], s[20:21]
            0x8994_1416, // 14: s_xor_b64 s[20:21], s[22:23], s[20:21]
            0x8996_1416, // 15: s_xor_b64 s[22:23], s[22:23], s[20:21]
            0x8994_1614, // 16: s_xor_b64 s[20:21], s[20:21], s[22:23]
            0x8996_1614, // 17: s_xor_b64 s[22:23], s[20:21], s[22:23]
            0x8994_1614, // 18: s_xor_b64 s[20:21], s[20:21], s[22:23]
            0xBF82_0006, // 19: s_branch +6
            // Arm B: double-swap s[20:21] with mask 1 s[22:23].
            0x8996_1416, // 20: s_xor_b64 s[22:23], s[22:23], s[20:21]
            0x8994_1416, // 21: s_xor_b64 s[20:21], s[22:23], s[20:21]
            0x8996_1416, // 22: s_xor_b64 s[22:23], s[22:23], s[20:21]
            0x8994_1614, // 23: s_xor_b64 s[20:21], s[20:21], s[22:23]
            0x8996_1614, // 24: s_xor_b64 s[22:23], s[20:21], s[22:23]
            0x8994_1614, // 25: s_xor_b64 s[20:21], s[20:21], s[22:23]
            // Merge 2: phi(s20) = [armA_missing(P), armB_missing(P)].
            0x7E00_0214, // 26: v_mov_b32 v0, s20
            0xF800_08CF, 0x0000_0000, // exp pos0 v0, v0, v0, v0 done
            0xF800_0941, 0x0000_0001, // exp prim v1 done
            ENDPGM,
        ];
        mesh(&both_arms_swapped).unwrap();

        let mut invalid_earlier_phi = both_arms_swapped;
        invalid_earlier_phi[10] = 0xBE94_0316; // s_mov_b32 s20, s22 (mask 1!)
        let e = mesh(&invalid_earlier_phi).unwrap_err();
        assert!(e.to_string().contains("lane mask"), "{e}");
    }
}
