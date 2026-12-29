//! A read-only view of a PE image with RVA addressing, plus the code-discovery
//! seeds (.pdata, exports, relocations) the recompiler starts from.

use anyhow::{Result, bail};
use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use baremetal_pe::layout::{self, dir};
use baremetal_pe::{ImageInfo, SectionInfo};

pub const SCN_EXEC: u32 = 0x2000_0000;
pub const SCN_WRITE: u32 = 0x8000_0000;

/// Which build of a PE image this is, from its headers: the COFF timestamp, `SizeOfImage`, and an FNV-1a hash of
/// the first `SizeOfHeaders` bytes without `ImageBase`. A mapped image keeps its headers unchanged at its base, so
/// the host can compare a mapped image with the one a unit was lifted from (`rt_image_id`, `RtImageId` in rt.h).
/// `lift_input`'s patched copies keep the original headers, so they match the original file. Limit: the code is
/// not covered, so changed code under unchanged headers (a copy patched for other switches) matches too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ImageId {
    pub timestamp: u32,
    pub size_of_image: u32,
    pub header_hash: u64,
}

impl ImageId {
    /// The id of the image whose headers start `headers`, which must hold at least `SizeOfHeaders` bytes. `None`
    /// if they are not PE32+ headers.
    pub fn of_headers(headers: &[u8]) -> Option<ImageId> {
        let u32_at = |at: usize| Some(u32::from_le_bytes(headers.get(at..at + 4)?.try_into().ok()?));
        let pe = u32_at(0x3c)? as usize;
        if headers.get(pe..pe + 4)? != b"PE\0\0" {
            return None;
        }
        let opt = pe + 24;
        if headers.get(opt..opt + 2)? != 0x20bu16.to_le_bytes() {
            return None;
        }
        let size_of_headers = Self::size_of_headers(headers)?;
        let image_base = opt + 24..opt + 32;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for (i, &b) in headers.get(..size_of_headers)?.iter().enumerate() {
            if !image_base.contains(&i) {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        Some(ImageId {
            timestamp: u32_at(pe + 8)?,
            size_of_image: u32_at(opt + 56)?,
            header_hash: hash,
        })
    }

    /// `SizeOfHeaders` of the headers that start `start` (which need only reach that field).
    pub fn size_of_headers(start: &[u8]) -> Option<usize> {
        let u32_at = |at: usize| Some(u32::from_le_bytes(start.get(at..at + 4)?.try_into().ok()?));
        let pe = u32_at(0x3c)? as usize;
        Some(u32_at(pe + 24 + 60)? as usize)
    }

    /// The C definition of `rt_image_id` for a lifted unit of this image.
    pub fn c_definition(&self) -> String {
        format!(
            "const RtImageId rt_image_id = {{ {:#x}, {:#x}, {:#x}ull }};\n",
            self.timestamp, self.size_of_image, self.header_hash
        )
    }
}

/// One `RUNTIME_FUNCTION` from the exception directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Func {
    pub begin: u32,
    pub end: u32,
    pub unwind: u32,
    /// `UNW_FLAG_CHAININFO`: a continuation of another function (cold part or
    /// funclet), not an entry point of its own.
    pub chained: bool,
}

pub struct Image<'a> {
    pub data: &'a [u8],
    pub info: ImageInfo,
}

impl<'a> Image<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Ok(Self {
            data,
            info: ImageInfo::parse(data)?,
        })
    }

    pub fn section_of(&self, rva: u32) -> Option<&SectionInfo> {
        self.info.sections.iter().find(|s| {
            rva.checked_sub(s.rva)
                .is_some_and(|d| d < s.virtual_size.max(s.file_size))
        })
    }

    pub fn is_exec(&self, rva: u32) -> bool {
        self.section_of(rva)
            .is_some_and(|s| s.characteristics & SCN_EXEC != 0)
    }

    /// File-backed bytes at `rva`, up to `len` (clamped to the section's raw data).
    pub fn bytes(&self, rva: u32, len: usize) -> Option<&'a [u8]> {
        let off = self.info.rva_to_file_offset(rva)? as usize;
        let s = self.section_of(rva)?;
        let room = (s.file_offset as usize + s.file_size as usize).saturating_sub(off);
        self.data.get(off..off + len.min(room))
    }

    pub fn read_u32(&self, rva: u32) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(rva, 4)?.try_into().ok()?))
    }

    pub fn dir(&self, index: usize) -> Option<(u32, u32)> {
        let at = layout::data_directory_offset(self.data, index)?;
        let rva = layout::read_u32(self.data, at)?;
        let size = layout::read_u32(self.data, at + 4)?;
        (rva != 0 && size != 0).then_some((rva, size))
    }

    /// The `.pdata` table. On x64 every non-leaf function is listed, which
    /// makes it the best function-start oracle available.
    pub fn functions(&self) -> Result<Vec<Func>> {
        let Some((rva, size)) = self.dir(dir::EXCEPTION) else {
            return Ok(vec![]);
        };
        let Some(raw) = self.bytes(rva, size as usize) else {
            bail!("exception directory is not file-backed")
        };
        let mut out = Vec::with_capacity(raw.len() / 12);
        for e in raw.as_chunks::<12>().0 {
            let w = |i: usize| u32::from_le_bytes(e[i..i + 4].try_into().unwrap());
            let (begin, end, unwind) = (w(0), w(4), w(8));
            if begin == 0 && end == 0 {
                continue;
            }
            let chained = self.unwind_flags(unwind & !1).is_some_and(|f| f & 4 != 0);
            out.push(Func {
                begin,
                end,
                unwind,
                chained,
            });
        }
        out.sort_by_key(|f| f.begin);
        Ok(out)
    }

    /// The `.pdata` `RUNTIME_FUNCTION` covering `rva`, same binary search the loader's
    /// `RtlLookupFunctionEntry` uses on the mapped table. `None` when no entry holds it.
    pub fn function_at(&self, rva: u32) -> Result<Option<Func>> {
        let funcs = self.functions()?;
        let mut lo = 0;
        let mut hi = funcs.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            let f = funcs[mid];
            if rva < f.begin {
                hi = mid;
            } else if rva >= f.end {
                lo = mid + 1;
            } else {
                return Ok(Some(f));
            }
        }
        Ok(None)
    }

    /// Lifted C name for a guest RVA (`f_<hex>`), matching `lift::name`.
    pub fn lifted_name(rva: u32) -> String {
        format!("f_{rva:x}")
    }

    /// The parent `RUNTIME_FUNCTION` a chained entry continues (UNWIND_INFO ends with the parent's
    /// 12-byte entry when CHAININFO is set); returns the parent's begin RVA.
    pub fn chain_parent(&self, f: &Func) -> Option<u32> {
        if !f.chained {
            return None;
        }
        let u = f.unwind & !1;
        let hdr = self.bytes(u, 4)?;
        let codes = hdr[2] as u32;
        let at = u + 4 + ((codes + 1) & !1) * 2;
        self.read_u32(at)
    }

    /// `UNWIND_INFO.Flags` (EHANDLER=1, UHANDLER=2, CHAININFO=4).
    pub fn unwind_flags(&self, unwind_rva: u32) -> Option<u8> {
        Some(self.bytes(unwind_rva, 1)?[0] >> 3)
    }

    /// The language handler of `f` (the personality routine) and the C scope table behind it (`__try`:
    /// begin, end, handler, jump target), if its unwind info has an exception or termination handler and the
    /// handler data looks like such a table (a C++ frame handler's data starts differently, so it is not
    /// read). shortcut: the handler is not checked to be `__C_specific_handler`.
    fn scope_table(&self, f: &Func) -> Option<(u32, Vec<[u32; 4]>)> {
        let u = f.unwind & !1;
        let h = self.bytes(u, 4)?;
        if f.chained || (h[0] >> 3) & 3 == 0 {
            return None;
        }
        let at = u + 4 + ((h[2] as u32 + 1) & !1) * 2;
        let handler = self.read_u32(at)?;
        let count = self.read_u32(at + 4).filter(|c| (1..=512).contains(c))?;
        let mut scopes = vec![];
        for i in 0..count {
            let e = at + 8 + i * 16;
            let s = [self.read_u32(e)?, self.read_u32(e + 4)?, self.read_u32(e + 8)?, self.read_u32(e + 12)?];
            if s[0] >= s[1] || !self.is_exec(s[0]) {
                return None;
            }
            scopes.push(s);
        }
        Some((handler, scopes))
    }

    /// The landing pads of `f`: the addresses an unwinder (or the C++ runtime that drives it) resumes at inside it.
    /// - the `JumpTarget`s of its C scope table (`__except` blocks);
    /// - where its C++ catch blocks continue: the catch funclets named by its `FuncInfo` (`__CxxFrameHandler3`, or
    ///   the compressed FH4 form) return the address of the code after the `try`, which the C++ runtime then jumps to
    ///   with the frame's registers; the funclet loads it with `lea rax, [rip + L]` (FH3), and FH4 also lists it;
    /// - in a function that calls `RtlUnwindEx` (the runtime itself), the labels it passes as the target.
    ///
    /// Only targets inside the function.
    pub fn landing_pads(&self, f: &Func) -> Vec<u32> {
        let mut pads: Vec<u32> = self
            .scope_table(f)
            .into_iter()
            .flat_map(|(_, scopes)| scopes)
            .map(|s| s[3])
            .filter(|j| (f.begin..f.end).contains(j))
            .collect();
        pads.extend(self.cxx_pads(f));
        pads.extend(self.unwind_target_pads(f));
        pads.sort_unstable();
        pads.dedup();
        pads
    }

    /// The language handler of `f` and where its handler data starts.
    fn handler_data(&self, f: &Func) -> Option<(u32, u32)> {
        let u = f.unwind & !1;
        let h = self.bytes(u, 4)?;
        if f.chained || (h[0] >> 3) & 3 == 0 {
            return None;
        }
        let at = u + 4 + ((h[2] as u32 + 1) & !1) * 2;
        Some((self.read_u32(at)?, at + 4))
    }

    /// The name of the import a one-instruction thunk `jmp qword ptr [rip + slot]` at `rva` goes through (how a
    /// frame handler in another DLL is reached: the unwind info holds an RVA inside the image).
    fn thunk_import(&self, rva: u32) -> Option<String> {
        let b = self.bytes(rva, 6)?;
        if b[0] != 0xFF || b[1] != 0x25 {
            return None;
        }
        let slot = (rva as i64 + 6 + i32::from_le_bytes(b[2..6].try_into().ok()?) as i64) as u32;
        self.import_at(slot)
    }

    fn import_at(&self, slot: u32) -> Option<String> {
        self.info
            .imports
            .iter()
            .flat_map(|m| &m.entries)
            .find(|e| e.iat_slot_rva == slot)
            .and_then(|e| match &e.symbol {
                baremetal_pe::ImportSymbol::Name { name, .. } => Some(name.clone()),
                _ => None,
            })
    }

    /// The C++ exception data behind `f`'s language handler: which form (by the handler's import name, else by the
    /// FH3 magic number) and the RVA of the `FuncInfo`.
    fn cxx_info(&self, f: &Func) -> Option<(bool, u32)> {
        let (handler, data) = self.handler_data(f)?;
        let info = self.read_u32(data)?;
        if let Some(name) = self.thunk_import(handler) {
            if name.contains("CxxFrameHandler4") || name.contains("GSHandlerCheck_EH4") {
                return Some((true, info));
            }
            if name.contains("CxxFrameHandler") || name.contains("GSHandlerCheck_EH") {
                return Some((false, info));
            }
            return None;
        }
        // A handler in the image itself (a static runtime): only FH3 is told by its data.
        let magic = self.read_u32(info)?;
        (0x1993_0520..=0x1993_0522).contains(&(magic & 0x1fff_ffff)).then_some((false, info))
    }

    /// The funclets `f`'s C++ data names, `(unwind actions, catch handlers, continuation addresses FH4 lists)`.
    /// shortcut: the FH4 layout is implemented from memory of ehdata4; no FH4 binary was at hand to check it against.
    fn cxx_funclets(&self, f: &Func) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let (fh4, info) = self.cxx_info(f)?;
        let (mut actions, mut handlers, mut conts) = (vec![], vec![], vec![]);
        if !fh4 {
            // FuncInfo: magic, maxState, dispUnwindMap, nTryBlocks, dispTryBlockMap, ...
            let (max_state, unwind, tries, try_map) =
                (self.read_u32(info + 4)?, self.read_u32(info + 8)?, self.read_u32(info + 12)?, self.read_u32(info + 16)?);
            if max_state > 4096 || tries > 1024 {
                return None;
            }
            if unwind != 0 {
                for k in 0..max_state {
                    // UnwindMapEntry: toState, action (RVA, or 0)
                    if let Some(a) = self.read_u32(unwind + 8 * k + 4).filter(|&a| a != 0 && self.is_exec(a)) {
                        actions.push(a);
                    }
                }
            }
            for t in 0..tries {
                // TryBlockMapEntry: tryLow, tryHigh, catchHigh, nCatches, dispHandlerArray
                let tb = try_map + 20 * t;
                let (n, array) = (self.read_u32(tb + 12)?, self.read_u32(tb + 16)?);
                if n > 256 {
                    return None;
                }
                for h in 0..n {
                    // HandlerType: adjectives, dispType, dispCatchObj, dispOfHandler, dispFrame
                    if let Some(funclet) = self.read_u32(array + 20 * h + 12).filter(|&x| self.is_exec(x)) {
                        handlers.push(funclet);
                    }
                }
            }
        } else {
            let mut c = Cursor { img: self, at: info };
            let header = c.u8()?;
            let (catch, bbt, unwind_map, try_map) = (header & 1 != 0, header & 4 != 0, header & 8 != 0, header & 16 != 0);
            let _ = catch;
            if bbt {
                c.varint()?;
            }
            if unwind_map {
                c.i32()?;
            }
            if !try_map {
                return Some((actions, handlers, conts));
            }
            let map = c.i32()? as u32;
            let mut m = Cursor { img: self, at: map };
            let tries = m.varint()?;
            if tries > 1024 {
                return None;
            }
            for _ in 0..tries {
                // tryLow, tryHigh (as a delta), catchHigh (as a delta), dispHandlerArray
                m.varint()?;
                m.varint()?;
                m.varint()?;
                let array = m.i32()? as u32;
                let mut h = Cursor { img: self, at: array };
                let n = h.varint()?;
                if n > 256 {
                    return None;
                }
                for _ in 0..n {
                    // header: adjectives, dispType, dispCatchObj present; continuations are function-relative;
                    // how many continuation addresses (0, 1 or 2)
                    let flags = h.u8()?;
                    if flags & 1 != 0 {
                        h.varint()?;
                    }
                    if flags & 2 != 0 {
                        h.i32()?;
                    }
                    if flags & 4 != 0 {
                        h.varint()?;
                    }
                    let funclet = h.i32()? as u32;
                    if self.is_exec(funclet) {
                        handlers.push(funclet);
                    }
                    for _ in 0..(flags >> 4) & 3 {
                        let rel = flags & 8 != 0;
                        let v = if rel { f.begin.wrapping_add(h.varint()?) } else { h.i32()? as u32 };
                        conts.push(v);
                    }
                }
            }
        }
        Some((actions, handlers, conts))
    }

    /// Where `f`'s catch blocks continue (see [`Self::landing_pads`]).
    fn cxx_pads(&self, f: &Func) -> Vec<u32> {
        let Some((_, handlers, conts)) = self.cxx_funclets(f) else { return vec![] };
        let base = self.info.image_base;
        let inside = |v: u32| (f.begin..f.end).contains(&v);
        let mut pads: Vec<u32> = conts.into_iter().filter(|&v| inside(v)).collect();
        for funclet in handlers {
            // A funclet is outside the function it belongs to; its `lea rax, [rip + L]` names a label in the parent.
            if inside(funclet) {
                continue;
            }
            let Some(code) = self.bytes(funclet, 0x400) else { continue };
            let mut dec = Decoder::with_ip(64, code, base + funclet as u64, DecoderOptions::NONE);
            while dec.can_decode() {
                let i = dec.decode();
                if i.is_invalid() || i.mnemonic() == Mnemonic::Int3 {
                    break;
                }
                if i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand() {
                    let t = i.ip_rel_memory_address().wrapping_sub(base);
                    if t < u32::MAX as u64 && inside(t as u32) {
                        pads.push(t as u32);
                    }
                }
            }
        }
        pads
    }

    /// In a function that calls `RtlUnwindEx` (or `RtlRestoreContext`): the labels of the function whose address it
    /// takes, which it can hand over as the place to continue at. This is how a C++ runtime that is itself lifted
    /// resumes after unwinding; they are landing pads like a scope table's.
    fn unwind_target_pads(&self, f: &Func) -> Vec<u32> {
        let slots: Vec<u32> = self
            .info
            .imports
            .iter()
            .flat_map(|m| &m.entries)
            .filter(|e| matches!(&e.symbol, baremetal_pe::ImportSymbol::Name { name, .. } if matches!(name.as_str(), "RtlUnwindEx" | "RtlUnwind" | "RtlRestoreContext")))
            .map(|e| e.iat_slot_rva)
            .collect();
        if slots.is_empty() || f.chained {
            return vec![];
        }
        let base = self.info.image_base;
        let (ins, _) = crate::analyze::decode_function(self, f);
        let rva = |a: u64| a.wrapping_sub(base);
        let calls_unwind = ins.iter().any(|i| {
            i.is_ip_rel_memory_operand()
                && matches!(i.mnemonic(), Mnemonic::Call | Mnemonic::Jmp)
                && slots.contains(&(rva(i.ip_rel_memory_address()) as u32))
        });
        if !calls_unwind {
            return vec![];
        }
        ins.iter()
            .filter(|i| i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand())
            .map(|i| rva(i.ip_rel_memory_address()))
            .filter(|&t| t < u32::MAX as u64 && (f.begin..f.end).contains(&(t as u32)) && t as u32 != f.begin)
            .map(|t| t as u32)
            .collect()
    }

    /// Code the unwinder calls that nothing in the image calls by name: the language handler of `f` (often a
    /// thunk to an import) and the filter and termination funclets of its scope table (frameless leaves have
    /// no `.pdata`), and the funclets of its C++ data (destructor actions, catch blocks). Seeds for code discovery.
    pub fn handler_seeds(&self, f: &Func) -> Vec<u32> {
        let mut seeds = vec![];
        if let Some((handler, _)) = self.handler_data(f) {
            seeds.push(handler);
        }
        if let Some((handler, scopes)) = self.scope_table(f) {
            seeds.push(handler);
            seeds.extend(scopes.iter().map(|s| s[2]).filter(|&h| h > 1));
        }
        if let Some((actions, handlers, _)) = self.cxx_funclets(f) {
            seeds.extend(actions);
            seeds.extend(handlers);
        }
        seeds
    }

    /// RVAs of every `IMAGE_REL_BASED_DIR64` relocation slot.
    pub fn dir64_relocs(&self) -> Vec<u32> {
        let mut out = vec![];
        let Some((rva, size)) = self.dir(dir::BASERELOC) else {
            return out;
        };
        let Some(raw) = self.bytes(rva, size as usize) else {
            return out;
        };
        let mut p = 0;
        while p + 8 <= raw.len() {
            let page = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
            let blk = u32::from_le_bytes(raw[p + 4..p + 8].try_into().unwrap()) as usize;
            if blk < 8 {
                break;
            }
            for e in raw[p + 8..(p + blk).min(raw.len())].as_chunks::<2>().0 {
                let v = u16::from_le_bytes([e[0], e[1]]);
                if v >> 12 == 10 {
                    out.push(page + (v & 0xfff) as u32);
                }
            }
            p += blk;
        }
        out
    }
}

/// A reader of the compressed data FH4 exception tables use.
struct Cursor<'a, 'b> {
    img: &'b Image<'a>,
    at: u32,
}

impl Cursor<'_, '_> {
    fn u8(&mut self) -> Option<u8> {
        let b = self.img.bytes(self.at, 1)?[0];
        self.at += 1;
        Some(b)
    }

    fn i32(&mut self) -> Option<i32> {
        let v = self.img.read_u32(self.at)?;
        self.at += 4;
        Some(v as i32)
    }

    /// FH4's variable-length unsigned integer, see [`read_varint`].
    fn varint(&mut self) -> Option<u32> {
        let bytes = self.img.bytes(self.at, 5).or_else(|| self.img.bytes(self.at, 1))?;
        let (v, n) = read_varint(bytes)?;
        self.at += n as u32;
        Some(v)
    }
}

/// FH4's variable-length unsigned integer: the number of trailing one bits of the first byte (up to four) gives the
/// number of bytes that follow, which carry the higher bits; four ones and a whole 32-bit word after the byte is the
/// longest form. Returns the value and the bytes used.
fn read_varint(b: &[u8]) -> Option<(u32, usize)> {
    let first = *b.first()? as u32;
    let extra = first.trailing_ones().min(4) as usize;
    if extra == 4 {
        return Some((u32::from_le_bytes(b.get(1..5)?.try_into().ok()?), 5));
    }
    let mut v = first >> (extra + 1);
    for k in 0..extra {
        v |= (*b.get(1 + k)? as u32) << (7 - extra + 8 * k);
    }
    Some((v, 1 + extra))
}

#[cfg(test)]
mod tests {
    use super::{Func, Image, read_varint};

    #[test]
    fn fh4_integers_decode_in_every_length() {
        assert_eq!(read_varint(&[0x0A]), Some((5, 1)));
        assert_eq!(read_varint(&[0x00]), Some((0, 1)));
        // 2 bytes: low bits 01, then 6 bits + 8 more
        assert_eq!(read_varint(&[0x15, 0x01]), Some((5 | 1 << 6, 2)));
        // 3 bytes: low bits 011
        assert_eq!(read_varint(&[0x2B, 0x01, 0x02]), Some((5 | 1 << 5 | 2 << 13, 3)));
        // 4 bytes: low bits 0111
        assert_eq!(read_varint(&[0x57, 0x01, 0x02, 0x03]), Some((5 | 1 << 4 | 2 << 12 | 3 << 20, 4)));
        // 5 bytes: low bits 1111, then the word
        assert_eq!(read_varint(&[0x0F, 0x78, 0x56, 0x34, 0x12]), Some((0x1234_5678, 5)));
        // a truncated one is nothing
        assert_eq!(read_varint(&[0x15]), None);
    }

    /// PE32+ with `.text` and a two-entry `.pdata` covering [0x1000,0x1020) and [0x1100,0x1140).
    fn pe_with_pdata() -> Vec<u8> {
        let text_rva = 0x1000u32;
        let pdata_rva = 0x2000u32;
        let text = [0xc3u8; 0x200];
        let raw_off = 0x400u32;
        let text_raw = 0x200u32;
        let pdata_raw_off = raw_off + text_raw;
        let pdata_raw = 0x200u32;
        let mut d = vec![0u8; (pdata_raw_off + pdata_raw) as usize];
        d[0..2].copy_from_slice(b"MZ");
        d[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        d[0x80..0x84].copy_from_slice(b"PE\0\0");
        d[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        d[0x86..0x88].copy_from_slice(&2u16.to_le_bytes());
        d[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        d[0x96..0x98].copy_from_slice(&0x22u16.to_le_bytes());
        let opt = 0x98;
        d[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        d[opt + 16..opt + 20].copy_from_slice(&text_raw.to_le_bytes());
        d[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
        d[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        d[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        d[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes());
        d[opt + 60..opt + 64].copy_from_slice(&raw_off.to_le_bytes());
        d[opt + 92..opt + 94].copy_from_slice(&0x3u16.to_le_bytes());
        d[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        // EXCEPTION directory (index 3).
        let dd = opt + 112;
        d[dd + 3 * 8..dd + 3 * 8 + 4].copy_from_slice(&pdata_rva.to_le_bytes());
        d[dd + 3 * 8 + 4..dd + 3 * 8 + 8].copy_from_slice(&24u32.to_le_bytes());
        let sec = opt + 240;
        d[sec..sec + 5].copy_from_slice(b".text");
        d[sec + 8..sec + 12].copy_from_slice(&text_raw.to_le_bytes());
        d[sec + 12..sec + 16].copy_from_slice(&text_rva.to_le_bytes());
        d[sec + 16..sec + 20].copy_from_slice(&text_raw.to_le_bytes());
        d[sec + 20..sec + 24].copy_from_slice(&raw_off.to_le_bytes());
        d[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        let sec2 = sec + 40;
        d[sec2..sec2 + 6].copy_from_slice(b".pdata");
        d[sec2 + 8..sec2 + 12].copy_from_slice(&pdata_raw.to_le_bytes());
        d[sec2 + 12..sec2 + 16].copy_from_slice(&pdata_rva.to_le_bytes());
        d[sec2 + 16..sec2 + 20].copy_from_slice(&pdata_raw.to_le_bytes());
        d[sec2 + 20..sec2 + 24].copy_from_slice(&pdata_raw_off.to_le_bytes());
        d[sec2 + 36..sec2 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());
        d[raw_off as usize..raw_off as usize + text.len()].copy_from_slice(&text);
        let entries = [(0x1000u32, 0x1020u32, 0u32), (0x1100, 0x1140, 0)];
        for (i, &(b, e, u)) in entries.iter().enumerate() {
            let at = pdata_raw_off as usize + i * 12;
            d[at..at + 4].copy_from_slice(&b.to_le_bytes());
            d[at + 4..at + 8].copy_from_slice(&e.to_le_bytes());
            d[at + 8..at + 12].copy_from_slice(&u.to_le_bytes());
        }
        d
    }

    #[test]
    fn function_at_matches_pdata_extent_and_lifted_name() {
        let pe = pe_with_pdata();
        let img = Image::parse(&pe).unwrap();
        let hit = img.function_at(0x1010).unwrap().expect("inside first");
        assert_eq!(
            hit,
            Func {
                begin: 0x1000,
                end: 0x1020,
                unwind: 0,
                chained: false
            }
        );
        assert_eq!(Image::lifted_name(hit.begin), "f_1000");
        let mid = img.function_at(0x1100).unwrap().expect("at second start");
        assert_eq!(mid.begin, 0x1100);
        assert_eq!(mid.end, 0x1140);
        assert!(img.function_at(0x1020).unwrap().is_none());
        assert!(img.function_at(0x10ff).unwrap().is_none());
        assert!(img.function_at(0x1140).unwrap().is_none());
    }
}
