//! Static DXIL classification of unbounded (bindless-indexed) resource-heap accesses.
//!
//! Splits legacy `unbounded` into [`StageHeapAccess::unbounded_textures`] (DXIL `ResourceKind`
//! `1..=9`) and [`StageHeapAccess::unbounded_buffers`] (DXIL `ResourceKind` `10..=16`, or any
//! unannotated or unrecognized handle) so compute hazard planning can soundly elide buffer RAW
//! barriers when only textures are bindless-indexed without ignoring unified-heap buffer SRVs.

use super::{HEAP_VIEWS, MEMORY_SPACE, ROOT_SRV_VIEW, ROOT_UAV_VIEW, USER_DATA_SPACE, UserData};
use crate::RootType;

/// Resource-heap unbounded access summary of a translated shader stage.
///
/// Always maintains `unbounded == (unbounded_textures || unbounded_buffers)` and
/// `unbounded_writes == (unbounded_texture_writes || unbounded_buffer_writes)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageHeapAccess {
    /// Legacy combined flag: whether this stage has any unbounded resource-heap access.
    pub unbounded: bool,
    /// Whether this stage has any unbounded texture (`ResourceKind` `1..=9`) heap access.
    pub unbounded_textures: bool,
    /// Whether this stage has any unbounded buffer/CBV/typed-buffer/RTAS or unknown/unannotated
    /// resource-heap access (`ResourceKind` outside `1..=9`, or unannotated).
    pub unbounded_buffers: bool,
    /// Whether this stage has any unbounded typed-buffer (`ResourceKind` `10`, or unannotated/unknown)
    /// resource-heap access.
    pub unbounded_typed_buffers: bool,
    /// Whether any unbounded resource-heap handle in this stage is writable (UAV).
    pub unbounded_writes: bool,
    /// Whether any unbounded texture handle in this stage is writable (UAV).
    pub unbounded_texture_writes: bool,
    /// Whether any unbounded buffer/non-texture handle in this stage is writable (UAV).
    pub unbounded_buffer_writes: bool,
}

impl Default for StageHeapAccess {
    /// Conservative fallback when DXIL bitcode cannot be decoded: every kind may be unbounded.
    fn default() -> Self {
        Self::conservative()
    }
}

impl StageHeapAccess {
    /// No unbounded resource-heap accesses of any kind.
    pub const fn none() -> Self {
        Self {
            unbounded: false,
            unbounded_textures: false,
            unbounded_buffers: false,
            unbounded_typed_buffers: false,
            unbounded_writes: false,
            unbounded_texture_writes: false,
            unbounded_buffer_writes: false,
        }
    }

    /// Conservative summary when a shader's DXIL bitcode cannot be classified.
    pub const fn conservative() -> Self {
        Self {
            unbounded: true,
            unbounded_textures: true,
            unbounded_buffers: true,
            unbounded_typed_buffers: true,
            unbounded_writes: true,
            unbounded_texture_writes: true,
            unbounded_buffer_writes: true,
        }
    }

    /// Backward-compatible accessor matching `self.unbounded`.
    pub const fn any_unbounded(&self) -> bool {
        self.unbounded_textures || self.unbounded_buffers
    }
}

/// Inspects a DXBC-wrapped DXIL module emitted by `baremetal-shader` and classifies every
/// resource-heap `dx.op.createHandleFromHeap` / `dx.op.annotateHandle` pair as statically
/// bounded or unbounded, splitting unbounded accesses into textures (`ResourceKind` `1..=9`)
/// and buffers/non-textures (`10..=16` or unannotated/unknown).
///
/// Defaults conservatively to [`StageHeapAccess::conservative`] on unrecognized or abbreviated
/// bitcode.
pub fn classify_heap_access(dxil: &[u8], user_data: &[UserData]) -> StageHeapAccess {
    dxil_bitcode(dxil)
        .and_then(|bc| scan_dxil_heap_access(bc, user_data))
        .unwrap_or_else(StageHeapAccess::conservative)
}

/// Extracts the LLVM 3.7 bitcode stream (after the `BC\xC0\xDE` magic) from a DXBC container's
/// `DXIL` part.
fn dxil_bitcode(dxil: &[u8]) -> Option<&[u8]> {
    if dxil.len() < 32 || &dxil[..4] != b"DXBC" {
        return None;
    }
    let parts = u32::from_le_bytes(dxil[28..32].try_into().ok()?) as usize;
    if 32usize.checked_add(parts.checked_mul(4)?)? > dxil.len() {
        return None;
    }
    for i in 0..parts {
        let off = u32::from_le_bytes(dxil[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        let hdr = dxil.get(off..off.checked_add(8)?)?;
        if &hdr[..4] != b"DXIL" {
            continue;
        }
        let part_len = u32::from_le_bytes(hdr[4..8].try_into().ok()?) as usize;
        let part = dxil.get(off + 8..(off + 8).checked_add(part_len)?)?;
        if part.len() < 24 || &part[8..12] != b"DXIL" {
            return None;
        }
        let bc_off = 8usize.checked_add(u32::from_le_bytes(part[16..20].try_into().ok()?) as usize)?;
        let bc_len = u32::from_le_bytes(part[20..24].try_into().ok()?) as usize;
        let bc = part.get(bc_off..bc_off.checked_add(bc_len)?)?;
        return (bc.len() >= 4 && &bc[..4] == b"BC\xC0\xDE" && bc.len().is_multiple_of(4))
            .then(|| &bc[4..]);
    }
    None
}

struct BitReader<'a> {
    words: &'a [u8],
    bit: usize,
}

impl BitReader<'_> {
    fn bits(&mut self, width: u32, end: usize) -> Option<u64> {
        let mut left = width as usize;
        if self.bit.checked_add(left)? > end {
            return None;
        }
        let (mut out, mut shift) = (0u64, 0usize);
        while left > 0 {
            let word_idx = self.bit >> 5;
            let bit_in_word = self.bit & 31;
            let bytes: [u8; 4] = self.words.get(word_idx * 4..word_idx * 4 + 4)?.try_into().ok()?;
            let word = u32::from_le_bytes(bytes);
            let take = left.min(32 - bit_in_word);
            let mask = if take == 32 { u64::from(u32::MAX) } else { (1u64 << take) - 1 };
            out |= ((u64::from(word) >> bit_in_word) & mask) << shift;
            self.bit += take;
            shift += take;
            left -= take;
        }
        Some(out)
    }

    fn vbr(&mut self, width: u32, end: usize) -> Option<u64> {
        let step = width - 1;
        let hi = 1u64 << step;
        let (mut out, mut shift) = (0u64, 0u32);
        loop {
            let chunk = self.bits(width, end)?;
            if shift >= 64 {
                return None;
            }
            out |= (chunk & (hi - 1)) << shift;
            if chunk & hi == 0 {
                return Some(out);
            }
            shift += step;
        }
    }

    fn align32(&mut self) {
        self.bit = (self.bit + 31) & !31;
    }
}

fn decode_signed(raw: u64) -> i64 {
    if raw & 1 == 0 {
        (raw >> 1) as i64
    } else {
        -((raw >> 1) as i64)
    }
}

/// Whether DXIL `ResourceProperties` word 0 names a texture resource (`1..=9`:
/// Texture1D, Texture2D, Texture2DMS, Texture3D, TextureCube, Texture1DArray,
/// Texture2DArray, Texture2DMSArray, TextureCubeArray).
const fn is_texture_kind(kind: u32) -> bool {
    matches!(kind, 1..=9)
}

fn scan_dxil_heap_access(bc: &[u8], user_data: &[UserData]) -> Option<StageHeapAccess> {
    #[derive(Clone, Copy)]
    enum PendingStruct {
        None,
        Props,
        Bind,
    }

    #[derive(Clone, Copy)]
    enum Node {
        Other,
        UserCbv,
        MemoryTable,
        BindingHandle,
        HeapHandle(u32),
        AnnotatedHeap { hh_idx: u32, kind: u8 },
        AnnotatedHeapUnknown(u32),
        UserRow(u32),
        UserDword(u32),
        MemLoadVec,
        MemLoadF32,
        PairIndex,
        Add(u32, u32),
        Sub(u32, u32),
        LShr(u32, u32),
        And(u32, u32),
        Or(u32, u32),
        Select(u32, u32),
        Phi(u32, u16),
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WriteOpKind {
        Texture,
        TypedBuffer,
        RawBuffer,
        Atomic,
    }

    struct HeapHandle {
        index: u32,
        annotated: bool,
        has_texture: bool,
        has_buffer: bool,
        has_typed_buffer: bool,
        unknown_props: bool,
        writes: bool,
        texture_writes: bool,
        buffer_writes: bool,
    }

    let total_bits = bc.len().checked_mul(8)?;
    let mut r = BitReader { words: bc, bit: 0 };
    if r.bits(2, total_bits)? != 1 || r.vbr(8, total_bits)? != 8 {
        return None;
    }
    let mod_w = r.vbr(4, total_bits)? as u32;
    r.align32();
    let mod_words = r.bits(32, total_bits)? as usize;
    let mod_end = r.bit.checked_add(mod_words.checked_mul(32)?)?;
    if mod_end > total_bits {
        return None;
    }

    let mut void_ty: Option<u64> = None;
    let mut props_ty: Option<u64> = None;
    let mut bind_ty: Option<u64> = None;
    let mut func_types: Vec<Option<(bool, u32)>> = Vec::new();
    let mut defined_func_tys: Vec<u64> = Vec::new();
    let mut func_idx = 0usize;
    let mut value_base = 0u64;
    let mut const_int: Vec<Option<u32>> = Vec::new();
    let mut res_props: Vec<Option<u32>> = Vec::new();
    let mut res_bind: Vec<Option<(u32, u32, u8)>> = Vec::new();
    let mut seen_symtab = false;
    let mut fn_create_from_binding: Option<u64> = None;
    let mut fn_create_from_heap: Option<u64> = None;
    let mut fn_annotate: Option<u64> = None;
    let mut fn_cbuf_load_i32: Option<u64> = None;
    let mut fn_raw_buf_load_f32: Option<u64> = None;
    let mut write_fns: Vec<(u64, WriteOpKind)> = Vec::new();
    let mut unknown_create_handle = false;
    let mut out = StageHeapAccess::none();
    let mut scratch = Vec::new();
    let mut ops = Vec::new();

    while r.bit < mod_end {
        match r.bits(mod_w, mod_end)? {
            0 => break,
            3 => {
                let code = r.vbr(6, mod_end)?;
                let n = r.vbr(6, mod_end)? as usize;
                ops.clear();
                for _ in 0..n {
                    ops.push(r.vbr(6, mod_end)?);
                }
                if code == 7 {
                    value_base += 1;
                } else if code == 8 {
                    value_base += 1;
                    if ops.len() >= 3 && ops[2] == 0 {
                        defined_func_tys.push(ops[0]);
                    }
                }
            }
            1 => {
                let sub_id = r.vbr(8, mod_end)?;
                let sub_w = r.vbr(4, mod_end)? as u32;
                r.align32();
                let sub_words = r.bits(32, mod_end)? as usize;
                let sub_end = r.bit.checked_add(sub_words.checked_mul(32)?)?;
                if sub_end > mod_end {
                    return None;
                }
                match sub_id {
                    // TYPE_BLOCK
                    17 => {
                        let (mut ty_idx, mut pending) = (0u64, PendingStruct::None);
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 19 {
                                        scratch.clear();
                                        for _ in 0..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        pending = if scratch == b"dx.types.ResourceProperties" {
                                            PendingStruct::Props
                                        } else if scratch == b"dx.types.ResBind" {
                                            PendingStruct::Bind
                                        } else {
                                            PendingStruct::None
                                        };
                                    } else {
                                        ops.clear();
                                        for _ in 0..n {
                                            ops.push(r.vbr(6, sub_end)?);
                                        }
                                        if code != 1 {
                                            let fty = if code == 2 {
                                                void_ty = Some(ty_idx);
                                                None
                                            } else if code == 20 {
                                                match pending {
                                                    PendingStruct::Props => props_ty = Some(ty_idx),
                                                    PendingStruct::Bind => bind_ty = Some(ty_idx),
                                                    PendingStruct::None => {}
                                                }
                                                None
                                            } else if code == 21 && ops.len() >= 2 {
                                                Some((Some(ops[1]) == void_ty, (ops.len() - 2) as u32))
                                            } else {
                                                None
                                            };
                                            func_types.push(fty);
                                            pending = PendingStruct::None;
                                            ty_idx += 1;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // CONSTANTS_BLOCK
                    11 => {
                        let mut cur_ty = None;
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    ops.clear();
                                    for _ in 0..n {
                                        ops.push(r.vbr(6, sub_end)?);
                                    }
                                    if code == 1 && !ops.is_empty() {
                                        cur_ty = Some(ops[0]);
                                    } else if code == 2 {
                                        const_int.push(Some(0));
                                        res_props.push((cur_ty == props_ty && props_ty.is_some()).then_some(0));
                                        res_bind.push((cur_ty == bind_ty && bind_ty.is_some()).then_some((0, 0, 0)));
                                    } else if code == 4 && !ops.is_empty() {
                                        let val = decode_signed(ops[0]) as u32;
                                        const_int.push(Some(val));
                                        res_props.push(None);
                                        res_bind.push(None);
                                    } else if code == 7 {
                                        let int_at = |id: u64, ci: &[Option<u32>]| {
                                            id.checked_sub(value_base)
                                                .and_then(|k| ci.get(k as usize).copied().flatten())
                                        };
                                        let p = if cur_ty == props_ty && props_ty.is_some() && !ops.is_empty() {
                                            int_at(ops[0], &const_int)
                                        } else {
                                            None
                                        };
                                        let b = if cur_ty == bind_ty && bind_ty.is_some() && ops.len() >= 4 {
                                            match (
                                                int_at(ops[0], &const_int),
                                                int_at(ops[2], &const_int),
                                                int_at(ops[3], &const_int),
                                            ) {
                                                (Some(lo), Some(sp), Some(cl)) => Some((lo, sp, cl as u8)),
                                                _ => None,
                                            }
                                        } else {
                                            None
                                        };
                                        const_int.push(None);
                                        res_props.push(p);
                                        res_bind.push(b);
                                    } else {
                                        const_int.push(None);
                                        res_props.push(None);
                                        res_bind.push(None);
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // VALUE_SYMTAB_BLOCK
                    14 => {
                        seen_symtab = true;
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 1 && n >= 1 {
                                        let val_id = r.vbr(6, sub_end)?;
                                        scratch.clear();
                                        for _ in 1..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        if scratch == b"dx.op.createHandleFromBinding" {
                                            fn_create_from_binding = Some(val_id);
                                        } else if scratch == b"dx.op.createHandleFromHeap" {
                                            fn_create_from_heap = Some(val_id);
                                        } else if scratch.starts_with(b"dx.op.createHandle") {
                                            unknown_create_handle = true;
                                        } else if scratch == b"dx.op.annotateHandle" {
                                            fn_annotate = Some(val_id);
                                        } else if scratch == b"dx.op.cbufferLoadLegacy.i32" {
                                            fn_cbuf_load_i32 = Some(val_id);
                                        } else if scratch == b"dx.op.rawBufferLoad.f32" {
                                            fn_raw_buf_load_f32 = Some(val_id);
                                        } else if scratch.starts_with(b"dx.op.textureStore.")
                                            || scratch.starts_with(b"dx.op.textureStoreSample.")
                                        {
                                            write_fns.push((val_id, WriteOpKind::Texture));
                                        } else if scratch.starts_with(b"dx.op.bufferStore.") {
                                            write_fns.push((val_id, WriteOpKind::TypedBuffer));
                                        } else if scratch.starts_with(b"dx.op.rawBufferStore.")
                                            || scratch == b"dx.op.bufferUpdateCounter"
                                        {
                                            write_fns.push((val_id, WriteOpKind::RawBuffer));
                                        } else if scratch.starts_with(b"dx.op.atomicBinOp.")
                                            || scratch.starts_with(b"dx.op.atomicCompareExchange.")
                                        {
                                            write_fns.push((val_id, WriteOpKind::Atomic));
                                        }
                                    } else {
                                        for _ in 0..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // FUNCTION_BLOCK
                    12 => {
                        if !seen_symtab {
                            return None;
                        }
                        let fty = *defined_func_tys.get(func_idx)?;
                        func_idx += 1;
                        if unknown_create_handle {
                            return None;
                        }
                        if fn_create_from_heap.is_none() {
                            r.bit = sub_end;
                            continue;
                        }
                        let (_, n_params) = (*func_types.get(fty as usize)?)?;
                        let inst_base = value_base
                            .checked_add(const_int.len() as u64)?
                            .checked_add(u64::from(n_params))?;
                        let mut inst_id = inst_base;
                        let mut nodes: Vec<Node> = Vec::new();
                        let mut phi_args: Vec<u32> = Vec::new();
                        let mut heap_handles: Vec<HeapHandle> = Vec::new();
                        let mut write_calls: Vec<(WriteOpKind, Option<u32>)> = Vec::new();

                        let const_raw = |id: u64| -> Option<u32> {
                            id.checked_sub(value_base)
                                .and_then(|k| const_int.get(k as usize).copied().flatten())
                        };
                        let props_raw = |id: u64| -> Option<u32> {
                            id.checked_sub(value_base)
                                .and_then(|k| res_props.get(k as usize).copied().flatten())
                        };
                        let bind_raw = |id: u64| -> Option<(u32, u32, u8)> {
                            id.checked_sub(value_base)
                                .and_then(|k| res_bind.get(k as usize).copied().flatten())
                        };

                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    ops.clear();
                                    for _ in 0..n {
                                        ops.push(r.vbr(6, sub_end)?);
                                    }
                                    let node_at = |id: u32, nodes: &[Node]| -> Option<Node> {
                                        u64::from(id)
                                            .checked_sub(inst_base)
                                            .and_then(|k| nodes.get(k as usize).copied())
                                    };
                                    match code {
                                        1 | 10 | 11 | 44 => {}
                                        2 => {
                                            if ops.len() < 3 {
                                                return None;
                                            }
                                            let a = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let b = u32::try_from(inst_id.checked_sub(ops[1])?).ok()?;
                                            let node = match ops[2] {
                                                0 => Node::Add(a, b),
                                                1 => Node::Sub(a, b),
                                                8 => Node::LShr(a, b),
                                                10 => Node::And(a, b),
                                                11 => Node::Or(a, b),
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        3 => {
                                            if ops.is_empty() {
                                                return None;
                                            }
                                            let v = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let node = match node_at(v, &nodes) {
                                                Some(Node::MemLoadF32) => Node::PairIndex,
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        26 => {
                                            if ops.len() < 2 {
                                                return None;
                                            }
                                            let agg = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let idx = ops[1];
                                            let node = match node_at(agg, &nodes) {
                                                Some(Node::UserRow(row)) if idx < 4 => {
                                                    Node::UserDword(row * 4 + idx as u32)
                                                }
                                                Some(Node::MemLoadVec) if idx == 0 => Node::MemLoadF32,
                                                _ => Node::Other,
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        29 => {
                                            if ops.len() < 3 {
                                                return None;
                                            }
                                            let t = u32::try_from(inst_id.checked_sub(ops[0])?).ok()?;
                                            let f = u32::try_from(inst_id.checked_sub(ops[1])?).ok()?;
                                            nodes.push(Node::Select(t, f));
                                            inst_id += 1;
                                        }
                                        16 => {
                                            if ops.is_empty() || !(ops.len() - 1).is_multiple_of(2) {
                                                return None;
                                            }
                                            let pairs = (ops.len() - 1) / 2;
                                            let start = u32::try_from(phi_args.len()).ok()?;
                                            let len = u16::try_from(pairs).ok()?;
                                            for k in 0..pairs {
                                                let srel = decode_signed(ops[1 + 2 * k]);
                                                let target = i64::try_from(inst_id).ok()?.checked_sub(srel)?;
                                                phi_args.push(u32::try_from(target).ok()?);
                                            }
                                            nodes.push(Node::Phi(start, len));
                                            inst_id += 1;
                                        }
                                        19 | 20 | 28 | 38 | 43 | 46 => {
                                            nodes.push(Node::Other);
                                            inst_id += 1;
                                        }
                                        34 => {
                                            if ops.len() < 4 || ops[1] & (1 << 15) == 0 {
                                                return None;
                                            }
                                            let (is_void, _) = (*func_types.get(ops[2] as usize)?)?;
                                            let callee = inst_id.checked_sub(ops[3])?;
                                            let arg = |k: usize| -> Option<u64> {
                                                inst_id.checked_sub(*ops.get(4 + k)?)
                                            };
                                            if let Some(&(_, write_kind)) =
                                                write_fns.iter().find(|&&(id, _)| id == callee)
                                            {
                                                let h_val =
                                                    arg(1).and_then(|v| u32::try_from(v).ok());
                                                write_calls.push((write_kind, h_val));
                                            }
                                            if is_void {
                                                continue;
                                            }
                                            let node = if Some(callee) == fn_create_from_binding && ops.len() == 8 {
                                                match bind_raw(arg(1)?) {
                                                    Some((0, USER_DATA_SPACE, 2)) => Node::UserCbv,
                                                    Some((0, MEMORY_SPACE, 0)) => Node::MemoryTable,
                                                    _ => Node::BindingHandle,
                                                }
                                            } else if Some(callee) == fn_annotate && ops.len() == 7 {
                                                let h_val = u32::try_from(arg(1)?).ok()?;
                                                let p_val = arg(2)?;
                                                let props = props_raw(p_val);
                                                match node_at(h_val, &nodes) {
                                                    Some(
                                                        Node::HeapHandle(hh_idx)
                                                        | Node::AnnotatedHeap { hh_idx, .. }
                                                        | Node::AnnotatedHeapUnknown(hh_idx),
                                                    ) => {
                                                        let handle = &mut heap_handles[hh_idx as usize];
                                                        handle.annotated = true;
                                                        match props {
                                                            Some(p0) => {
                                                                let kind = p0 & 0xFF;
                                                                if is_texture_kind(kind) {
                                                                    handle.has_texture = true;
                                                                    if handle.unknown_props {
                                                                        Node::AnnotatedHeapUnknown(hh_idx)
                                                                    } else {
                                                                        Node::AnnotatedHeap {
                                                                            hh_idx,
                                                                            kind: kind as u8,
                                                                        }
                                                                    }
                                                                } else if kind == 10 {
                                                                    handle.has_buffer = true;
                                                                    handle.has_typed_buffer = true;
                                                                    if handle.unknown_props {
                                                                        Node::AnnotatedHeapUnknown(hh_idx)
                                                                    } else {
                                                                        Node::AnnotatedHeap {
                                                                            hh_idx,
                                                                            kind: kind as u8,
                                                                        }
                                                                    }
                                                                } else if matches!(kind, 11..=16) {
                                                                    // Raw/structured buffers, CBVs, Samplers, and
                                                                    // RTAccelerationStructure (kind 16) are never
                                                                    // treated as textures or typed buffers.
                                                                    handle.has_buffer = true;
                                                                    if handle.unknown_props {
                                                                        Node::AnnotatedHeapUnknown(hh_idx)
                                                                    } else {
                                                                        Node::AnnotatedHeap {
                                                                            hh_idx,
                                                                            kind: kind as u8,
                                                                        }
                                                                    }
                                                                } else {
                                                                    handle.unknown_props = true;
                                                                    handle.has_texture = true;
                                                                    handle.has_buffer = true;
                                                                    handle.has_typed_buffer = true;
                                                                    handle.writes = true;
                                                                    handle.texture_writes = true;
                                                                    handle.buffer_writes = true;
                                                                    Node::AnnotatedHeapUnknown(hh_idx)
                                                                }
                                                            }
                                                            None => {
                                                                handle.unknown_props = true;
                                                                handle.has_texture = true;
                                                                handle.has_buffer = true;
                                                                handle.has_typed_buffer = true;
                                                                handle.writes = true;
                                                                handle.texture_writes = true;
                                                                handle.buffer_writes = true;
                                                                Node::AnnotatedHeapUnknown(hh_idx)
                                                            }
                                                        }
                                                    }
                                                    Some(Node::UserCbv) => Node::UserCbv,
                                                    Some(Node::MemoryTable) => Node::MemoryTable,
                                                    Some(Node::BindingHandle) => Node::BindingHandle,
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_cbuf_load_i32 && ops.len() == 7 {
                                                let cbv_h = u32::try_from(arg(1)?).ok()?;
                                                match (node_at(cbv_h, &nodes), const_raw(arg(2)?)) {
                                                    (Some(Node::UserCbv), Some(row)) => Node::UserRow(row),
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_raw_buf_load_f32 && ops.len() == 10 {
                                                let srv_h = u32::try_from(arg(1)?).ok()?;
                                                match node_at(srv_h, &nodes) {
                                                    Some(Node::MemoryTable) => Node::MemLoadVec,
                                                    _ => Node::Other,
                                                }
                                            } else if Some(callee) == fn_create_from_heap && ops.len() == 8 {
                                                let idx_val = u32::try_from(arg(1)?).ok()?;
                                                match const_raw(arg(2)?) {
                                                    // Sampler heap handle (`i1 true` is encoded as
                                                    // `-1` in LLVM 3.7 bitcode, or `1`): does not
                                                    // alias the resource heap.
                                                    Some(1 | u32::MAX) => Node::Other,
                                                    Some(0) => {
                                                        let hh_idx = u32::try_from(heap_handles.len()).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            index: idx_val,
                                                            annotated: false,
                                                            has_texture: false,
                                                            has_buffer: false,
                                                            has_typed_buffer: false,
                                                            unknown_props: false,
                                                            writes: false,
                                                            texture_writes: false,
                                                            buffer_writes: false,
                                                        });
                                                        Node::HeapHandle(hh_idx)
                                                    }
                                                    // Non-constant sampler-heap selector: conservative.
                                                    _ => {
                                                        let hh_idx = u32::try_from(heap_handles.len()).ok()?;
                                                        heap_handles.push(HeapHandle {
                                                            index: idx_val,
                                                            annotated: false,
                                                            has_texture: true,
                                                            has_buffer: true,
                                                            has_typed_buffer: true,
                                                            unknown_props: true,
                                                            writes: true,
                                                            texture_writes: true,
                                                            buffer_writes: true,
                                                        });
                                                        Node::HeapHandle(hh_idx)
                                                    }
                                                }
                                            } else {
                                                Node::Other
                                            };
                                            nodes.push(node);
                                            inst_id += 1;
                                        }
                                        _ => return None,
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;

                        let node_of = |id: u32| -> Option<Node> {
                            u64::from(id)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                        };
                        fn eval_const(
                            v: u32,
                            depth: u8,
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<u32> {
                            if depth > 16 {
                                return None;
                            }
                            if let Some(c) = u64::from(v)
                                .checked_sub(value_base)
                                .and_then(|k| const_int.get(k as usize).copied().flatten())
                            {
                                return Some(c);
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::Add(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        .wrapping_add(eval_const(
                                            b,
                                            depth + 1,
                                            value_base,
                                            const_int,
                                            inst_base,
                                            nodes,
                                        )?),
                                ),
                                Node::Sub(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        .wrapping_sub(eval_const(
                                            b,
                                            depth + 1,
                                            value_base,
                                            const_int,
                                            inst_base,
                                            nodes,
                                        )?),
                                ),
                                Node::And(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        & eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?,
                                ),
                                Node::Or(a, b) => Some(
                                    eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)?
                                        | eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?,
                                ),
                                Node::LShr(a, b) => {
                                    let s = eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?;
                                    (s < 32).then(|| {
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes)
                                            .map(|x| x >> s)
                                    })?
                                }
                                _ => None,
                            }
                        }
                        fn eval_table_bytes(
                            v: u32,
                            depth: u8,
                            user_data: &[UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::UserDword(ud_idx) => user_data
                                    .iter()
                                    .find(|u| u.index == ud_idx && u.root == RootType::Table && u.dword == 0)
                                    .map(|u| (u.slot, 0)),
                                Node::Add(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_bytes(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((slot, off.wrapping_add(k)))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_bytes(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((slot, off.wrapping_add(k)))
                                    } else {
                                        None
                                    }
                                }
                                Node::Sub(a, b) => {
                                    let (slot, off) = eval_table_bytes(
                                        a,
                                        depth + 1,
                                        user_data,
                                        value_base,
                                        const_int,
                                        inst_base,
                                        nodes,
                                    )?;
                                    let k = eval_const(b, depth + 1, value_base, const_int, inst_base, nodes)?;
                                    Some((slot, off.wrapping_sub(k)))
                                }
                                Node::Or(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_bytes(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (off & k) == 0 && k < 32
                                    {
                                        Some((slot, off | k))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_bytes(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) && (off & k) == 0 && k < 32
                                    {
                                        Some((slot, off | k))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        fn eval_table_index(
                            v: u32,
                            depth: u8,
                            user_data: &[UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::LShr(addr, shift)
                                    if eval_const(shift, depth + 1, value_base, const_int, inst_base, nodes)
                                        == Some(5) =>
                                {
                                    let (slot, byte_off) = eval_table_bytes(
                                        addr,
                                        depth + 1,
                                        user_data,
                                        value_base,
                                        const_int,
                                        inst_base,
                                        nodes,
                                    )?;
                                    ((byte_off as i32) >= 0).then_some((slot, byte_off >> 5))
                                }
                                Node::Add(a, b) => {
                                    if let (Some((slot, off)), Some(k)) = (
                                        eval_table_index(a, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, off.checked_add(k)?))
                                    } else if let (Some(k), Some((slot, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_table_index(b, depth + 1, user_data, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, off.checked_add(k)?))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        fn eval_root_const_add(
                            v: u32,
                            depth: u8,
                            user_data: &[UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                        ) -> Option<(u8, u8, u32)> {
                            if depth > 16 {
                                return None;
                            }
                            let n = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())?;
                            match n {
                                Node::UserDword(ud_idx) => user_data
                                    .iter()
                                    .find(|u| {
                                        u.index == ud_idx
                                            && u.root == RootType::Constants
                                            && u.slot < 64
                                    })
                                    .and_then(|u| u8::try_from(u.dword).ok().map(|dw| (u.slot, dw, 0))),
                                Node::Add(a, b) => {
                                    if let (Some((slot, dword, off)), Some(k)) = (
                                        eval_root_const_add(
                                            a,
                                            depth + 1,
                                            user_data,
                                            value_base,
                                            const_int,
                                            inst_base,
                                            nodes,
                                        ),
                                        eval_const(b, depth + 1, value_base, const_int, inst_base, nodes),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, dword, off.checked_add(k)?))
                                    } else if let (Some(k), Some((slot, dword, off))) = (
                                        eval_const(a, depth + 1, value_base, const_int, inst_base, nodes),
                                        eval_root_const_add(
                                            b,
                                            depth + 1,
                                            user_data,
                                            value_base,
                                            const_int,
                                            inst_base,
                                            nodes,
                                        ),
                                    ) && (k as i32) >= 0
                                    {
                                        Some((slot, dword, off.checked_add(k)?))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        #[allow(clippy::too_many_arguments)]
                        fn is_bounded_index(
                            v: u32,
                            user_data: &[UserData],
                            value_base: u64,
                            const_int: &[Option<u32>],
                            inst_base: u64,
                            nodes: &[Node],
                            phi_args: &[u32],
                            visiting: &mut Vec<u32>,
                            seen: &mut Vec<u32>,
                            leaves: &mut usize,
                        ) -> bool {
                            if seen.contains(&v) {
                                return true;
                            }
                            if *leaves > 128 {
                                return false;
                            }
                            if eval_const(v, 0, value_base, const_int, inst_base, nodes).is_some() {
                                *leaves += 1;
                                seen.push(v);
                                return true;
                            }
                            let Some(n) = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                            else {
                                return false;
                            };
                            let ok = match n {
                                Node::PairIndex => {
                                    *leaves += 1;
                                    true
                                }
                                Node::Add(a, b) => {
                                    let node_a = u64::from(a)
                                        .checked_sub(inst_base)
                                        .and_then(|k| nodes.get(k as usize).copied());
                                    let node_b = u64::from(b)
                                        .checked_sub(inst_base)
                                        .and_then(|k| nodes.get(k as usize).copied());
                                    let is_pair_plus_one = (matches!(node_a, Some(Node::PairIndex))
                                        && eval_const(b, 0, value_base, const_int, inst_base, nodes) == Some(1))
                                        || (eval_const(a, 0, value_base, const_int, inst_base, nodes) == Some(1)
                                            && matches!(node_b, Some(Node::PairIndex)));
                                    if is_pair_plus_one
                                        || eval_table_index(
                                            v, 0, user_data, value_base, const_int, inst_base, nodes,
                                        )
                                        .is_some()
                                        || eval_root_const_add(
                                            v, 0, user_data, value_base, const_int, inst_base, nodes,
                                        )
                                        .is_some()
                                    {
                                        *leaves += 1;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::UserDword(ud_idx) => {
                                    let is_root_pair = user_data.iter().any(|u| {
                                        u.index == ud_idx
                                            && u.root == RootType::Descriptor
                                            && matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW)
                                    });
                                    if is_root_pair
                                        || eval_root_const_add(
                                            v, 0, user_data, value_base, const_int, inst_base, nodes,
                                        )
                                        .is_some()
                                    {
                                        *leaves += 1;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::LShr(addr, shift)
                                    if eval_const(shift, 0, value_base, const_int, inst_base, nodes) == Some(5) =>
                                {
                                    if eval_table_index(
                                        v, 0, user_data, value_base, const_int, inst_base, nodes,
                                    )
                                    .is_some()
                                    {
                                        *leaves += 1;
                                        true
                                    } else if let Some((_, _, byte_off)) = eval_root_const_add(
                                        addr,
                                        0,
                                        user_data,
                                        value_base,
                                        const_int,
                                        inst_base,
                                        nodes,
                                    ) && (byte_off as i32) >= 0
                                    {
                                        *leaves += 1;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Or(a, b) => {
                                    let pair = if let (Some((_, off)), Some(k)) = (
                                        eval_table_index(
                                            a, 0, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                        eval_const(b, 0, value_base, const_int, inst_base, nodes),
                                    ) {
                                        Some((off, k))
                                    } else if let (Some(k), Some((_, off))) = (
                                        eval_const(a, 0, value_base, const_int, inst_base, nodes),
                                        eval_table_index(
                                            b, 0, user_data, value_base, const_int, inst_base, nodes,
                                        ),
                                    ) {
                                        Some((off, k))
                                    } else {
                                        None
                                    };
                                    if let Some((off, k)) = pair
                                        && k.is_power_of_two()
                                        && k <= 64
                                        && off.checked_add(k).is_some()
                                    {
                                        *leaves += 2;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Select(t, f) => {
                                    is_bounded_index(
                                        t, user_data, value_base, const_int, inst_base, nodes, phi_args, visiting,
                                        seen, leaves,
                                    ) && is_bounded_index(
                                        f, user_data, value_base, const_int, inst_base, nodes, phi_args, visiting,
                                        seen, leaves,
                                    )
                                }
                                Node::Phi(start, len) => {
                                    if len == 0 || visiting.contains(&v) {
                                        return false;
                                    }
                                    visiting.push(v);
                                    let args = &phi_args[start as usize..start as usize + usize::from(len)];
                                    let all_ok = args.iter().all(|&arg| {
                                        is_bounded_index(
                                            arg, user_data, value_base, const_int, inst_base, nodes, phi_args,
                                            visiting, seen, leaves,
                                        )
                                    });
                                    visiting.pop();
                                    all_ok
                                }
                                _ => false,
                            };
                            if ok {
                                seen.push(v);
                            }
                            ok
                        }

                        #[allow(clippy::too_many_arguments)]
                        fn mark_write_targets(
                            v: u32,
                            write_kind: WriteOpKind,
                            inst_base: u64,
                            nodes: &[Node],
                            phi_args: &[u32],
                            heap_handles: &mut [HeapHandle],
                            visiting: &mut Vec<u32>,
                            seen: &mut Vec<u32>,
                            leaves: &mut usize,
                        ) -> bool {
                            if seen.contains(&v) {
                                return true;
                            }
                            if *leaves > 128 {
                                return false;
                            }
                            let Some(n) = u64::from(v)
                                .checked_sub(inst_base)
                                .and_then(|k| nodes.get(k as usize).copied())
                            else {
                                return false;
                            };
                            let ok = match n {
                                Node::UserCbv | Node::MemoryTable | Node::BindingHandle => {
                                    *leaves += 1;
                                    true
                                }
                                Node::AnnotatedHeap { hh_idx, kind } => {
                                    *leaves += 1;
                                    if let Some(h) = heap_handles.get_mut(hh_idx as usize) {
                                        h.writes = true;
                                        match write_kind {
                                            WriteOpKind::Texture => {
                                                h.texture_writes = true;
                                                if !is_texture_kind(u32::from(kind)) {
                                                    h.buffer_writes = true;
                                                }
                                            }
                                            WriteOpKind::TypedBuffer => {
                                                h.buffer_writes = true;
                                                h.has_typed_buffer = true;
                                                if is_texture_kind(u32::from(kind)) {
                                                    h.texture_writes = true;
                                                }
                                            }
                                            WriteOpKind::RawBuffer => {
                                                h.buffer_writes = true;
                                                if is_texture_kind(u32::from(kind)) {
                                                    h.texture_writes = true;
                                                }
                                            }
                                            WriteOpKind::Atomic => {
                                                if is_texture_kind(u32::from(kind)) {
                                                    h.texture_writes = true;
                                                } else {
                                                    h.buffer_writes = true;
                                                }
                                            }
                                        }
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::HeapHandle(hh_idx) | Node::AnnotatedHeapUnknown(hh_idx) => {
                                    *leaves += 1;
                                    if let Some(h) = heap_handles.get_mut(hh_idx as usize) {
                                        h.writes = true;
                                        h.texture_writes = true;
                                        h.buffer_writes = true;
                                        true
                                    } else {
                                        false
                                    }
                                }
                                Node::Select(t, f) => {
                                    mark_write_targets(
                                        t,
                                        write_kind,
                                        inst_base,
                                        nodes,
                                        phi_args,
                                        heap_handles,
                                        visiting,
                                        seen,
                                        leaves,
                                    ) && mark_write_targets(
                                        f,
                                        write_kind,
                                        inst_base,
                                        nodes,
                                        phi_args,
                                        heap_handles,
                                        visiting,
                                        seen,
                                        leaves,
                                    )
                                }
                                Node::Phi(start, len) => {
                                    if len == 0 || visiting.contains(&v) {
                                        return false;
                                    }
                                    visiting.push(v);
                                    let args = &phi_args[start as usize..start as usize + usize::from(len)];
                                    let all_ok = args.iter().all(|&arg| {
                                        mark_write_targets(
                                            arg,
                                            write_kind,
                                            inst_base,
                                            nodes,
                                            phi_args,
                                            heap_handles,
                                            visiting,
                                            seen,
                                            leaves,
                                        )
                                    });
                                    visiting.pop();
                                    all_ok
                                }
                                _ => false,
                            };
                            if ok {
                                seen.push(v);
                            }
                            ok
                        }

                        let constant = |v| eval_const(v, 0, value_base, &const_int, inst_base, &nodes);
                        let skip_null_guard = |v| match node_of(v) {
                            Some(Node::Select(t, f)) if constant(t) == Some(HEAP_VIEWS - 1) => f,
                            _ => v,
                        };
                        let mut visiting = Vec::new();
                        let mut seen = Vec::new();
                        for (write_kind, h_val) in write_calls {
                            visiting.clear();
                            seen.clear();
                            let mut leaves = 0usize;
                            let resolved = h_val.is_some_and(|hv| {
                                mark_write_targets(
                                    hv,
                                    write_kind,
                                    inst_base,
                                    &nodes,
                                    &phi_args,
                                    &mut heap_handles,
                                    &mut visiting,
                                    &mut seen,
                                    &mut leaves,
                                )
                            });
                            if !resolved {
                                match write_kind {
                                    WriteOpKind::Texture => {
                                        out.unbounded_textures = true;
                                        out.unbounded_texture_writes = true;
                                    }
                                    WriteOpKind::TypedBuffer => {
                                        out.unbounded_buffers = true;
                                        out.unbounded_typed_buffers = true;
                                        out.unbounded_buffer_writes = true;
                                    }
                                    WriteOpKind::RawBuffer => {
                                        out.unbounded_buffers = true;
                                        out.unbounded_buffer_writes = true;
                                    }
                                    WriteOpKind::Atomic => {
                                        out.unbounded_textures = true;
                                        out.unbounded_buffers = true;
                                        out.unbounded_typed_buffers = true;
                                        out.unbounded_texture_writes = true;
                                        out.unbounded_buffer_writes = true;
                                    }
                                }
                            }
                        }
                        for handle in heap_handles {
                            let idx_id = skip_null_guard(handle.index);
                            visiting.clear();
                            seen.clear();
                            let mut leaves = 0usize;
                            if is_bounded_index(
                                idx_id,
                                user_data,
                                value_base,
                                &const_int,
                                inst_base,
                                &nodes,
                                &phi_args,
                                &mut visiting,
                                &mut seen,
                                &mut leaves,
                            ) {
                                continue;
                            }
                            if !handle.annotated || handle.unknown_props {
                                out.unbounded_textures = true;
                                out.unbounded_buffers = true;
                                out.unbounded_typed_buffers = true;
                                out.unbounded_writes = true;
                                out.unbounded_texture_writes = true;
                                out.unbounded_buffer_writes = true;
                            } else {
                                out.unbounded_textures |= handle.has_texture;
                                out.unbounded_buffers |= handle.has_buffer;
                                out.unbounded_typed_buffers |= handle.has_typed_buffer;
                                out.unbounded_writes |= handle.writes;
                                out.unbounded_texture_writes |= handle.texture_writes;
                                out.unbounded_buffer_writes |= handle.buffer_writes;
                            }
                        }
                    }
                    _ => r.bit = sub_end,
                }
            }
            _ => return None,
        }
    }

    if !seen_symtab || defined_func_tys.is_empty() || func_idx != defined_func_tys.len() {
        return None;
    }
    out.unbounded = out.unbounded_textures || out.unbounded_buffers;
    out.unbounded_writes = out.unbounded_texture_writes || out.unbounded_buffer_writes;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term};
    use crate::emit::shader::Shader;

    /// Builds a minimal valid DXBC-wrapped DXIL compute shader using `Shader` with custom
    /// `createHandleFromHeap` / `annotateHandle` emissions for classification testing.
    fn build_cs_with_handles(
        user_data: &[UserData],
        emit_handles: impl FnOnce(&mut Shader),
    ) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
        emit_handles(&mut s);
        let b = s.entry;
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    fn emit_raw_store(s: &mut Shader, h: crate::emit::bitcode::V, val: crate::emit::bitcode::V) {
        let b = s.entry;
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let f_undef = s.m.undef(s.t.f32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void_t = s.t.void;
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void_t,
            140,
            &[h, zero, undef, val, f_undef, f_undef, f_undef, mask, align],
        );
    }

    #[test]
    fn no_heap_handles_is_bounded() {
        let dxil = build_cs_with_handles(&[], |_| {});
        let access = classify_heap_access(&dxil, &[]);
        assert_eq!(access, StageHeapAccess::none());
        assert!(!access.unbounded && !access.unbounded_textures && !access.unbounded_buffers);
        assert!(!access.any_unbounded());
    }

    #[test]
    fn statically_bounded_texture_and_buffer_handles_are_not_unbounded() {
        let user_data = vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Table,
            dword: 0,
        }];
        let dxil = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            // Fixed constant index 7 as Texture2D SRV (kind 2).
            let fixed = s.m.i32(7);
            let h_tex = s.heap_handle(b, fixed, false, false, (2, 0));
            // Table-relative index (user_data[0] + 32) >> 5 as RawBuffer UAV (kind 11 | 0x1000).
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let base = s.m.extract(b, row, 0);
            let off = s.m.i32(32);
            let addr = s.m.bin(b, Bin::Add, base, off);
            let five = s.m.i32(5);
            let idx = s.m.bin(b, Bin::LShr, addr, five);
            let h_buf = s.heap_handle(b, idx, false, false, (11 | 0x1000, 0));
            let undef = s.m.undef(s.t.i32);
            let res_ret = s.t.res_ret;
            let tex_ret = s.op(
                b,
                "textureLoad.f32",
                Attr::ReadOnly,
                res_ret,
                66,
                &[h_tex, zero, zero, zero, undef, undef, undef, undef],
            );
            let val = s.m.extract(b, tex_ret, 0);
            emit_raw_store(s, h_buf, val);
        });
        let access = classify_heap_access(&dxil, &user_data);
        assert_eq!(access, StageHeapAccess::none());
    }

    #[test]
    fn bindless_texture_only_sets_unbounded_textures_and_not_buffers() {
        let dxil = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let zero = s.m.i32(0);
            let i32_t = s.t.i32;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            // Dynamic Texture2D SRV (kind 2) + dynamic Sampler (ignored for resource heap).
            let h_tex = s.heap_handle(b, tid, false, true, (2, 0));
            let h_samp = s.heap_handle(b, tid, true, true, (14, 0));
            // Bounded fixed RawBuffer UAV (kind 11 | 0x1000) to sink the value.
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let fzero = s.m.f32(0);
            let fundef = s.m.undef(s.t.f32);
            let iundef = s.m.undef(s.t.i32);
            let res_ret = s.t.res_ret;
            let tex_ret = s.op(
                b,
                "sampleLevel.f32",
                Attr::ReadOnly,
                res_ret,
                62,
                &[h_tex, h_samp, fzero, fzero, fundef, fundef, iundef, iundef, iundef, fzero],
            );
            let val = s.m.extract(b, tex_ret, 0);
            emit_raw_store(s, h_out, val);
        });
        let access = classify_heap_access(&dxil, &[]);
        assert!(access.unbounded && access.any_unbounded());
        assert!(access.unbounded_textures);
        assert!(!access.unbounded_buffers);
        assert!(!access.unbounded_writes);
        assert!(!access.unbounded_texture_writes);
        assert!(!access.unbounded_buffer_writes);
    }

    #[test]
    fn bindless_texture_uav_sets_unbounded_texture_writes_only() {
        let dxil = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let zero = s.m.i32(0);
            let i32_t = s.t.i32;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex = s.heap_handle(b, tid, false, true, (2 | 0x1000, 0));
            let fzero = s.m.f32(0);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let void_t = s.t.void;
            s.op(
                b,
                "textureStore.f32",
                Attr::NoUnwind,
                void_t,
                67,
                &[h_tex, zero, zero, undef, fzero, fzero, fzero, fzero, mask],
            );
        });
        let access = classify_heap_access(&dxil, &[]);
        assert!(access.unbounded);
        assert!(access.unbounded_textures);
        assert!(!access.unbounded_buffers);
        assert!(access.unbounded_writes);
        assert!(access.unbounded_texture_writes);
        assert!(!access.unbounded_buffer_writes);
    }

    #[test]
    fn bindless_buffer_srv_and_uav_set_unbounded_buffers_and_not_textures() {
        for (props, expect_write) in [
            (11u32, false),          // RawBuffer SRV
            (11u32 | 0x1000, true),  // RawBuffer UAV
            (10u32, false),          // TypedBuffer SRV
            (12u32, false),          // StructuredBuffer SRV
        ] {
            let dxil = build_cs_with_handles(&[], |s| {
                let b = s.entry;
                let zero = s.m.i32(0);
                let i32_t = s.t.i32;
                let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
                let h_dyn = s.heap_handle(b, tid, false, true, (props, 0));
                let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
                let undef = s.m.undef(s.t.i32);
                let mask = s.m.i8(1);
                let align = s.m.i32(4);
                let res_ret = s.t.res_ret;
                if expect_write {
                    let fz = s.m.f32(0);
                    emit_raw_store(s, h_dyn, fz);
                } else {
                    let ret = if props & 0xFF == 10 {
                        s.op(b, "bufferLoad.f32", Attr::ReadOnly, res_ret, 68, &[h_dyn, zero, undef])
                    } else {
                        s.op(
                            b,
                            "rawBufferLoad.f32",
                            Attr::ReadOnly,
                            res_ret,
                            139,
                            &[h_dyn, zero, undef, mask, align],
                        )
                    };
                    let val = s.m.extract(b, ret, 0);
                    emit_raw_store(s, h_out, val);
                }
            });
            let access = classify_heap_access(&dxil, &[]);
            assert!(access.unbounded, "props={props:#x}");
            assert!(!access.unbounded_textures, "props={props:#x}");
            assert!(access.unbounded_buffers, "props={props:#x}");
            assert_eq!(access.unbounded_writes, expect_write, "props={props:#x}");
            assert!(!access.unbounded_texture_writes, "props={props:#x}");
            assert_eq!(access.unbounded_buffer_writes, expect_write, "props={props:#x}");
        }
    }

    #[test]
    fn unified_heap_bindless_texture_and_buffer_sets_both() {
        let dxil = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let zero = s.m.i32(0);
            let i32_t = s.t.i32;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex = s.heap_handle(b, tid, false, true, (2, 0));
            let h_buf = s.heap_handle(b, tid, false, true, (11, 0));
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let res_ret = s.t.res_ret;
            let tex_ret = s.op(
                b,
                "textureLoad.f32",
                Attr::ReadOnly,
                res_ret,
                66,
                &[h_tex, zero, zero, zero, undef, undef, undef, undef],
            );
            let buf_ret = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                139,
                &[h_buf, zero, undef, mask, align],
            );
            let a = s.m.extract(b, tex_ret, 0);
            let c = s.m.extract(b, buf_ret, 0);
            emit_raw_store(s, h_out, a);
            emit_raw_store(s, h_out, c);
        });
        let access = classify_heap_access(&dxil, &[]);
        assert!(access.unbounded);
        assert!(access.unbounded_textures);
        assert!(access.unbounded_buffers);
        assert!(!access.unbounded_writes);
    }

    #[test]
    fn unannotated_dynamic_handle_and_malformed_dxil_fall_back_conservatively() {
        let dxil = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let zero = s.m.i32(0);
            let i32_t = s.t.i32;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            // Emit raw createHandleFromHeap without annotateHandle.
            let is_sampler = s.m.bool(false);
            let non_uniform = s.m.bool(true);
            let handle_t = s.t.handle;
            let h_raw = s.op(
                b,
                "createHandleFromHeap",
                Attr::ReadNone,
                handle_t,
                218,
                &[tid, is_sampler, non_uniform],
            );
            let fzero = s.m.f32(0);
            emit_raw_store(s, h_raw, fzero);
        });
        assert_eq!(classify_heap_access(&dxil, &[]), StageHeapAccess::conservative());
        assert_eq!(classify_heap_access(b"not dxbc", &[]), StageHeapAccess::conservative());
    }

    #[test]
    fn alloca_before_bindless_texture_srv_does_not_fall_back_conservatively() {
        let dxil = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let f32_t = s.t.f32;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            // Emit Op::Alloca (record code 19) + store + load before bindless heap handles so
            // any missed Alloca record would shift/abort `inst_id` and fall back to conservative().
            let slot = s.m.alloca(b, f32_t);
            s.m.store(b, slot, fzero);
            let loaded = s.m.load(b, slot);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex = s.heap_handle(b, tid, false, true, (2, 0));
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let undef = s.m.undef(i32_t);
            let res_ret = s.t.res_ret;
            let tex_ret = s.op(
                b,
                "textureLoad.f32",
                Attr::ReadOnly,
                res_ret,
                66,
                &[h_tex, zero, zero, zero, undef, undef, undef, undef],
            );
            let tex_v = s.m.extract(b, tex_ret, 0);
            let sum = s.m.bin(b, Bin::Add, loaded, tex_v);
            emit_raw_store(s, h_out, sum);
        });
        let access = classify_heap_access(&dxil, &[]);
        assert!(access.unbounded);
        assert!(access.unbounded_textures);
        assert!(!access.unbounded_buffers, "Op::Alloca must not cause conservative fallback");
        assert!(!access.unbounded_writes);
        assert!(!access.unbounded_texture_writes);
        assert!(!access.unbounded_buffer_writes);
    }

    #[test]
    fn uav_annotated_bindless_handles_only_mark_writes_on_actual_write_ops_and_rtas_is_not_texture() {
        // 1. Read-only UAV-annotated Texture2D (2 | 0x1000) + RawBuffer (11 | 0x1000) with only
        //    load ops and a bounded store sink: must NOT set unbounded_writes /
        //    unbounded_texture_writes / unbounded_buffer_writes.
        let dxil_ro = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let res_ret = s.t.res_ret;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex_uav_ro = s.heap_handle(b, tid, false, true, (2 | 0x1000, 0));
            let h_buf_uav_ro = s.heap_handle(b, tid, false, true, (11 | 0x1000, 0));
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let tex_ret = s.op(
                b,
                "textureLoad.f32",
                Attr::ReadOnly,
                res_ret,
                66,
                &[h_tex_uav_ro, zero, zero, zero, undef, undef, undef, undef],
            );
            let buf_ret = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                139,
                &[h_buf_uav_ro, zero, undef, mask, align],
            );
            let v0 = s.m.extract(b, tex_ret, 0);
            let v1 = s.m.extract(b, buf_ret, 0);
            let sum = s.m.bin(b, Bin::Add, v0, v1);
            emit_raw_store(s, h_out, sum);
        });
        let ro = classify_heap_access(&dxil_ro, &[]);
        assert!(ro.unbounded);
        assert!(ro.unbounded_textures);
        assert!(ro.unbounded_buffers);
        assert!(!ro.unbounded_writes, "read-only UAV-annotated handles must not set unbounded_writes");
        assert!(!ro.unbounded_texture_writes);
        assert!(!ro.unbounded_buffer_writes);

        // 2. Dynamic RTAccelerationStructure (kind 16) must never be classified as a texture.
        let dxil_rtas = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let res_ret = s.t.res_ret;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_rtas = s.heap_handle(b, tid, false, true, (16, 0));
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let r_ret = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                139,
                &[h_rtas, zero, undef, mask, align],
            );
            let v = s.m.extract(b, r_ret, 0);
            emit_raw_store(s, h_out, v);
        });
        let rtas = classify_heap_access(&dxil_rtas, &[]);
        assert!(!rtas.unbounded_textures, "RTAccelerationStructure (kind 16) must never count as a texture");
        assert!(rtas.unbounded_buffers);
        assert!(!rtas.unbounded_writes);

        // 3. Actual atomicBinOp on a dynamic Texture2D UAV sets unbounded_texture_writes only;
        //    actual bufferStore on a dynamic TypedBuffer UAV sets unbounded_buffer_writes only.
        let dxil_tex_atomic = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let undef = s.m.undef(i32_t);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex = s.heap_handle(b, tid, false, true, (2 | 0x1000, 0));
            let _old = s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32_t, 78, &[h_tex, zero, zero, zero, undef, one]);
        });
        let tex_atomic = classify_heap_access(&dxil_tex_atomic, &[]);
        assert!(tex_atomic.unbounded_textures && tex_atomic.unbounded_texture_writes);
        assert!(!tex_atomic.unbounded_buffers && !tex_atomic.unbounded_buffer_writes);

        let dxil_typed_store = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let fzero = s.m.f32(0);
            let mask = s.m.i8(15);
            let void_t = s.t.void;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_typed = s.heap_handle(b, tid, false, true, (10 | 0x1000, 0));
            s.op(
                b,
                "bufferStore.f32",
                Attr::NoUnwind,
                void_t,
                69,
                &[h_typed, zero, undef, fzero, fzero, fzero, fzero, mask],
            );
        });
        let typed_store = classify_heap_access(&dxil_typed_store, &[]);
        assert!(!typed_store.unbounded_textures && !typed_store.unbounded_texture_writes);
        assert!(typed_store.unbounded_buffers && typed_store.unbounded_buffer_writes);

        // 4. Positive control: atomicCompareExchange on a dynamic RawBuffer UAV marks buffer_writes.
        let dxil_buf_cmpxchg = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let undef = s.m.undef(i32_t);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_buf = s.heap_handle(b, tid, false, true, (11 | 0x1000, 0));
            let _old = s.op(
                b,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32_t,
                79,
                &[h_buf, zero, undef, undef, zero, one],
            );
        });
        let buf_cmpxchg = classify_heap_access(&dxil_buf_cmpxchg, &[]);
        assert!(!buf_cmpxchg.unbounded_textures && !buf_cmpxchg.unbounded_texture_writes);
        assert!(buf_cmpxchg.unbounded_buffers && buf_cmpxchg.unbounded_buffer_writes);

        // 5. Negative control: unknown handle (e.g. loaded from an alloca slot) reaching a write
        //    op must fail closed rather than silently dropping the write.
        let dxil_unk_write = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let undef = s.m.undef(i32_t);
            let mask = s.m.i8(15);
            let void_t = s.t.void;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_tex = s.heap_handle(b, tid, false, true, (2 | 0x1000, 0));
            let slot = s.m.alloca(b, s.t.handle);
            s.m.store(b, slot, h_tex);
            let h_loaded = s.m.load(b, slot);
            s.op(
                b,
                "textureStore.f32",
                Attr::NoUnwind,
                void_t,
                67,
                &[h_loaded, zero, zero, undef, fzero, fzero, fzero, fzero, mask],
            );
        });
        let unk_w = classify_heap_access(&dxil_unk_write, &[]);
        assert!(unk_w.unbounded_textures && unk_w.unbounded_texture_writes && unk_w.unbounded_writes);
    }

    #[test]
    fn unbounded_raw_buffer_does_not_set_unbounded_typed_buffers() {
        // 1. Dynamic RawBuffer SRV (kind 11) + StructuredBuffer UAV (kind 12 | 0x1000) with raw store
        //    must set unbounded_buffers (and unbounded_buffer_writes) without unbounded_typed_buffers.
        let dxil_raw = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let res_ret = s.t.res_ret;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_raw_srv = s.heap_handle(b, tid, false, true, (11, 0));
            let h_struct_uav = s.heap_handle(b, tid, false, true, (12 | 0x1000, 0));
            let loaded = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                139,
                &[h_raw_srv, zero, undef, mask, align],
            );
            let val = s.m.extract(b, loaded, 0);
            emit_raw_store(s, h_struct_uav, val);
        });
        let raw = classify_heap_access(&dxil_raw, &[]);
        assert!(raw.unbounded && raw.unbounded_buffers && raw.unbounded_buffer_writes);
        assert!(!raw.unbounded_textures && !raw.unbounded_texture_writes);
        assert!(
            !raw.unbounded_typed_buffers,
            "RawBuffer/StructuredBuffer bindless handles must not set unbounded_typed_buffers"
        );

        // 2. Unresolved rawBufferStore (loaded from alloca) sets unbounded_buffers/writes, NOT typed.
        let dxil_unk_raw = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let h_raw = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let slot = s.m.alloca(b, s.t.handle);
            s.m.store(b, slot, h_raw);
            let h_loaded = s.m.load(b, slot);
            emit_raw_store(s, h_loaded, fzero);
        });
        let unk_raw = classify_heap_access(&dxil_unk_raw, &[]);
        assert!(unk_raw.unbounded_buffers && unk_raw.unbounded_buffer_writes);
        assert!(!unk_raw.unbounded_typed_buffers);

        // 3. Positive control: dynamic TypedBuffer SRV (kind 10) sets unbounded_typed_buffers.
        let dxil_typed = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let res_ret = s.t.res_ret;
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32_t, 93, &[zero]);
            let h_typed = s.heap_handle(b, tid, false, true, (10, 0));
            let h_out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
            let loaded = s.op(b, "bufferLoad.f32", Attr::ReadOnly, res_ret, 68, &[h_typed, zero, undef]);
            let val = s.m.extract(b, loaded, 0);
            emit_raw_store(s, h_out, val);
        });
        let typed = classify_heap_access(&dxil_typed, &[]);
        assert!(typed.unbounded && typed.unbounded_buffers && typed.unbounded_typed_buffers);
        assert!(!typed.unbounded_writes);

        // 4. Positive control: unresolved bufferStore sets unbounded_typed_buffers.
        let dxil_unk_typed = build_cs_with_handles(&[], |s| {
            let b = s.entry;
            let i32_t = s.t.i32;
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32_t);
            let fzero = s.m.f32(0);
            let mask = s.m.i8(15);
            let void_t = s.t.void;
            let h_typed = s.heap_handle(b, zero, false, false, (10 | 0x1000, 0));
            let slot = s.m.alloca(b, s.t.handle);
            s.m.store(b, slot, h_typed);
            let h_loaded = s.m.load(b, slot);
            s.op(
                b,
                "bufferStore.f32",
                Attr::NoUnwind,
                void_t,
                69,
                &[h_loaded, zero, undef, fzero, fzero, fzero, fzero, mask],
            );
        });
        let unk_typed = classify_heap_access(&dxil_unk_typed, &[]);
        assert!(unk_typed.unbounded_buffers && unk_typed.unbounded_typed_buffers && unk_typed.unbounded_buffer_writes);
    }

    #[test]
    fn bounded_post_shift_add_and_sound_or_and_root_constant() {
        let user_data = vec![
            UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 1, slot: 2, root: RootType::Constants, dword: 3 },
            UserData { index: 2, slot: 64, root: RootType::Constants, dword: 0 },
        ];
        // Positive controls: all 6 new statically-bounded index forms must classify as `none()`.
        let dxil_ok = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let tbl_base = s.m.extract(b, row, 0);
            let rc = s.m.extract(b, row, 1);

            let five = s.m.i32(5);
            let c1 = s.m.i32(1);
            let c3 = s.m.i32(3);
            let c16 = s.m.i32(16);
            let c32 = s.m.i32(32);
            let c64 = s.m.i32(64);
            let fzero = s.m.f32(0);

            // (a) Add(LShr(Add(Table, 32), 5), 3)
            let tbl_plus_32 = s.m.bin(b, Bin::Add, tbl_base, c32);
            let tbl_idx = s.m.bin(b, Bin::LShr, tbl_plus_32, five);
            let post_add = s.m.bin(b, Bin::Add, tbl_idx, c3);
            let h0 = s.heap_handle(b, post_add, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h0, fzero);

            // (b) LShr(Or(Add(Table, 32), 16), 5) (sub-32 disjoint bit OR on aligned table base)
            let bytes_or = s.m.bin(b, Bin::Or, tbl_plus_32, c16);
            let idx_bytes_or = s.m.bin(b, Bin::LShr, bytes_or, five);
            let h1 = s.heap_handle(b, idx_bytes_or, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h1, fzero);

            // (c) Or(Add(LShr(Add(Table, 32), 5), 3), 1) (power-of-two <= 64 parity-independent OR)
            let idx_or = s.m.bin(b, Bin::Or, post_add, c1);
            let h2 = s.heap_handle(b, idx_or, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h2, fzero);

            // (d) Direct RootConstant
            let h3 = s.heap_handle(b, rc, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h3, fzero);

            // (e) Add(RootConstant, 3)
            let rc_add = s.m.bin(b, Bin::Add, rc, c3);
            let h4 = s.heap_handle(b, rc_add, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h4, fzero);

            // (f) LShr(Add(RootConstant, 64), 5)
            let rc_bytes = s.m.bin(b, Bin::Add, rc, c64);
            let rc_shifted = s.m.bin(b, Bin::LShr, rc_bytes, five);
            let h5 = s.heap_handle(b, rc_shifted, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h5, fzero);
        });
        assert_eq!(classify_heap_access(&dxil_ok, &user_data), StageHeapAccess::none());

        // Negative controls: unsound patterns must remain unbounded.
        // 1. Negative post-shift add: Add(LShr(Table, 5), -1).
        let dxil_neg_add = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let tbl_base = s.m.extract(b, row, 0);
            let five = s.m.i32(5);
            let neg1 = s.m.i32(u32::MAX);
            let tbl_idx = s.m.bin(b, Bin::LShr, tbl_base, five);
            let bad = s.m.bin(b, Bin::Add, tbl_idx, neg1);
            let h = s.heap_handle(b, bad, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h, fzero);
        });
        assert!(classify_heap_access(&dxil_neg_add, &user_data).unbounded_buffers);

        // 2. Non-power-of-two Or(LShr(Table, 5), 3).
        let dxil_bad_or = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let tbl_base = s.m.extract(b, row, 0);
            let five = s.m.i32(5);
            let c3 = s.m.i32(3);
            let tbl_idx = s.m.bin(b, Bin::LShr, tbl_base, five);
            let bad = s.m.bin(b, Bin::Or, tbl_idx, c3);
            let h = s.heap_handle(b, bad, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h, fzero);
        });
        assert!(classify_heap_access(&dxil_bad_or, &user_data).unbounded_buffers);

        // 3. Out-of-range table-bytes Or(Table, 32) (bit 5 of table_base is not known 0).
        let dxil_bad_byte_or = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let tbl_base = s.m.extract(b, row, 0);
            let five = s.m.i32(5);
            let c32 = s.m.i32(32);
            let bad_bytes = s.m.bin(b, Bin::Or, tbl_base, c32);
            let bad = s.m.bin(b, Bin::LShr, bad_bytes, five);
            let h = s.heap_handle(b, bad, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h, fzero);
        });
        assert!(classify_heap_access(&dxil_bad_byte_or, &user_data).unbounded_buffers);

        // 4. Sentinel RootType::Constants slot >= 64 must not be treated as a bounded root constant.
        let dxil_bad_slot = build_cs_with_handles(&user_data, |s| {
            let b = s.entry;
            let cbv = s.user_data_handle();
            let zero = s.m.i32(0);
            let fzero = s.m.f32(0);
            let cb_ret = s.t.cbuf_ret;
            let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cb_ret, 59, &[cbv, zero]);
            let bad_rc = s.m.extract(b, row, 2);
            let h = s.heap_handle(b, bad_rc, false, false, (11 | 0x1000, 0));
            emit_raw_store(s, h, fzero);
        });
        assert!(classify_heap_access(&dxil_bad_slot, &user_data).unbounded_buffers);
    }
}
