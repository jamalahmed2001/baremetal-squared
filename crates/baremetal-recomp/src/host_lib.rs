//! Byte-signature matching for native host replacements of hot guest library routines (L2).

use std::collections::HashMap;
use std::fmt::Write as _;

use anyhow::{Result, bail};

use crate::image::{Func, Image};
use crate::lift::{self, Ctx, FuncIn, Unit};

pub const RT_HOST_LIB_H: &str = include_str!("rt_host_lib.h");
pub const ANY: u16 = 0x100;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostLibMode { #[default] Off, On, Check }

impl HostLibMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "" | "0" | "off" => Ok(Self::Off),
            "1" | "on" => Ok(Self::On),
            "check" => Ok(Self::Check),
            other => bail!("invalid host-lib mode {other:?} (expected off, on, or check)"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routine {
    Memcpy, Memmove, Memset, Memcmp, Strlen, Wcslen, Strcmp, Strchr,
    Sqrt, Sqrtf, Floor, Ceil, Trunc, Floorf, Ceilf, Truncf,
    SpinLockU32, SpinUnlockU32, AtomicIncU32, AtomicDecU32,
}

impl Routine {
    pub fn c_suffix(self) -> &'static str {
        match self {
            Self::Memcpy => "memcpy", Self::Memmove => "memmove", Self::Memset => "memset", Self::Memcmp => "memcmp",
            Self::Strlen => "strlen", Self::Wcslen => "wcslen", Self::Strcmp => "strcmp", Self::Strchr => "strchr",
            Self::Sqrt => "sqrt", Self::Sqrtf => "sqrtf", Self::Floor => "floor", Self::Ceil => "ceil",
            Self::Trunc => "trunc", Self::Floorf => "floorf", Self::Ceilf => "ceilf", Self::Truncf => "truncf",
            Self::SpinLockU32 => "spin_lock_u32", Self::SpinUnlockU32 => "spin_unlock_u32",
            Self::AtomicIncU32 => "atomic_inc_u32", Self::AtomicDecU32 => "atomic_dec_u32",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Signature { pub name: &'static str, pub routine: Routine, pub exact_len: bool, pub pattern: &'static [u16] }
#[derive(Clone, Copy, Debug)]
pub struct Match { pub rva: u32, pub sig: &'static Signature }

const fn sig(name: &'static str, routine: Routine, exact_len: bool, pattern: &'static [u16]) -> Signature {
    Signature { name, routine, exact_len, pattern }
}

/// Verified x86-64 byte signatures for standard CRT, string, math and lock helpers.
pub const SIGNATURES: &[Signature] = &[
    sig("msvc_memcpy_sse", Routine::Memmove, false, &[0x48,0x8b,0xc1,0x49,0x83,0xf8,0x10,0x72,ANY,0x49,0x83,0xf8,0x20,0x77,ANY,0xf3,0x0f,0x6f,0x02,0x42,0xf3,0x0f,0x6f,0x4c,0x02,0xf0,0xf3,0x0f,0x7f,0x01,0x42,0xf3,0x0f,0x7f,0x4c,0x01,0xf0,0xc3]),
    sig("msvc_memcpy_avx", Routine::Memmove, false, &[0x48,0x8b,0xc1,0x49,0x83,0xf8,0x20,0x72,ANY,0x49,0x83,0xf8,0x40,0x77,ANY,0xc5,0xfe,0x6f,0x02,0xc4,0xa1,0x7e,0x6f,0x4c,0x02,0xe0,0xc5,0xfe,0x7f,0x01,0xc4,0xa1,0x7e,0x7f,0x4c,0x01,0xe0,0xc5,0xf8,0x77,0xc3]),
    sig("rep_movsb_memcpy", Routine::Memcpy, true, &[0x57,0x56,0x48,0x8b,0xc1,0x48,0x8b,0xf9,0x48,0x8b,0xf2,0x49,0x8b,0xc8,0xf3,0xa4,0x5e,0x5f,0xc3]),
    sig("msvc_memset_64", Routine::Memset, false, &[0x4c,0x8b,0xd9,0x0f,0xb6,0xd2,0x49,0xb9,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x49,0x0f,0xaf,0xd1,0x49,0x83,0xf8,0x10]),
    sig("rep_stosb_memset", Routine::Memset, true, &[0x57,0x4c,0x8b,0xd9,0x48,0x8b,0xf9,0x0f,0xb6,0xc2,0x49,0x8b,0xc8,0xf3,0xaa,0x4c,0x89,0xd8,0x5f,0xc3]),
    sig("msvc_memcmp_qword", Routine::Memcmp, false, &[0x48,0x2b,0xd1,0x49,0x83,0xf8,0x08,0x72,ANY,0x48,0x8b,0x04,0x0a,0x48,0x3b,0x01,0x75,ANY,0x48,0x83,0xc1,0x08]),
    sig("byte_memcmp", Routine::Memcmp, true, &[0x31,0xc0,0x4d,0x85,0xc0,0x74,0x17,0x0f,0xb6,0x01,0x44,0x0f,0xb6,0x0a,0x44,0x29,0xc8,0x75,0x0b,0x48,0xff,0xc1,0x48,0xff,0xc2,0x49,0xff,0xc8,0x75,0xe9,0xc3]),
    sig("repne_strlen", Routine::Strlen, true, &[0x57,0x48,0x8b,0xf9,0x48,0x83,0xc9,0xff,0x31,0xc0,0xf2,0xae,0x48,0xf7,0xd1,0x48,0x8d,0x41,0xff,0x5f,0xc3]),
    sig("msvc_strlen_align", Routine::Strlen, false, &[0x48,0x8b,0xc1,0x48,0xf7,0xd9,0x48,0x83,0xe1,0x07,0x74,ANY,0x80,0x38,0x00,0x74,ANY,0x48,0xff,0xc0]),
    sig("byte_wcslen", Routine::Wcslen, true, &[0x48,0x89,0xc8,0x66,0x83,0x38,0x00,0x74,0x06,0x48,0x83,0xc0,0x02,0xeb,0xf4,0x48,0x29,0xc8,0x48,0xd1,0xe8,0xc3]),
    sig("byte_strcmp", Routine::Strcmp, true, &[0x0f,0xb6,0x01,0x44,0x0f,0xb6,0x02,0x44,0x29,0xc0,0x75,0x0d,0x45,0x85,0xc0,0x74,0x08,0x48,0xff,0xc1,0x48,0xff,0xc2,0xeb,0xe7,0xc3]),
    sig("byte_strchr", Routine::Strchr, true, &[0x0f,0xb6,0x01,0x38,0xd0,0x74,0x09,0x84,0xc0,0x74,0x09,0x48,0xff,0xc1,0xeb,0xf0,0x48,0x89,0xc8,0xc3,0x31,0xc0,0xc3]),
    sig("sse2_sqrt", Routine::Sqrt, true, &[0xf2,0x0f,0x51,0xc0,0xc3]),
    sig("avx_sqrt", Routine::Sqrt, true, &[0xc5,0xfb,0x51,0xc0,0xc3]),
    sig("sse2_sqrtf", Routine::Sqrtf, true, &[0xf3,0x0f,0x51,0xc0,0xc3]),
    sig("avx_sqrtf", Routine::Sqrtf, true, &[0xc5,0xfa,0x51,0xc0,0xc3]),
    sig("sse41_floor", Routine::Floor, true, &[0x66,0x0f,0x3a,0x0b,0xc0,0x01,0xc3]),
    sig("avx_floor", Routine::Floor, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x01,0xc3]),
    sig("avx_floor_noexc", Routine::Floor, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x09,0xc3]),
    sig("sse41_ceil", Routine::Ceil, true, &[0x66,0x0f,0x3a,0x0b,0xc0,0x02,0xc3]),
    sig("avx_ceil", Routine::Ceil, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x02,0xc3]),
    sig("avx_ceil_noexc", Routine::Ceil, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x0a,0xc3]),
    sig("sse41_trunc", Routine::Trunc, true, &[0x66,0x0f,0x3a,0x0b,0xc0,0x03,0xc3]),
    sig("avx_trunc", Routine::Trunc, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x03,0xc3]),
    sig("avx_trunc_noexc", Routine::Trunc, true, &[0xc4,0xe3,0x79,0x0b,0xc0,0x0b,0xc3]),
    sig("sse41_floorf", Routine::Floorf, true, &[0x66,0x0f,0x3a,0x0a,0xc0,0x01,0xc3]),
    sig("avx_floorf", Routine::Floorf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x01,0xc3]),
    sig("avx_floorf_noexc", Routine::Floorf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x09,0xc3]),
    sig("sse41_ceilf", Routine::Ceilf, true, &[0x66,0x0f,0x3a,0x0a,0xc0,0x02,0xc3]),
    sig("avx_ceilf", Routine::Ceilf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x02,0xc3]),
    sig("avx_ceilf_noexc", Routine::Ceilf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x0a,0xc3]),
    sig("sse41_truncf", Routine::Truncf, true, &[0x66,0x0f,0x3a,0x0a,0xc0,0x03,0xc3]),
    sig("avx_truncf", Routine::Truncf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x03,0xc3]),
    sig("avx_truncf_noexc", Routine::Truncf, true, &[0xc4,0xe3,0x79,0x0a,0xc0,0x0b,0xc3]),
    sig("spin_lock_u32_xchg", Routine::SpinLockU32, true, &[0xb8,0x01,0x00,0x00,0x00,0x87,0x01,0x85,0xc0,0x74,0x04,0xf3,0x90,0xeb,0xf1,0xc3]),
    sig("spin_unlock_u32", Routine::SpinUnlockU32, true, &[0xc7,0x01,0x00,0x00,0x00,0x00,0xc3]),
    sig("atomic_inc_u32", Routine::AtomicIncU32, true, &[0xb8,0x01,0x00,0x00,0x00,0xf0,0x0f,0xc1,0x01,0xff,0xc0,0xc3]),
    sig("atomic_dec_u32", Routine::AtomicDecU32, true, &[0xb8,0xff,0xff,0xff,0xff,0xf0,0x0f,0xc1,0x01,0xff,0xc8,0xc3]),
];

fn matches_bytes(bytes: &[u8], sig: &Signature) -> bool {
    let mut end = bytes.len();
    if sig.exact_len {
        while end > 0 && matches!(bytes[end - 1], 0x90 | 0xcc) { end -= 1; }
        if end != sig.pattern.len() { return false; }
    } else if end < sig.pattern.len() {
        return false;
    }
    sig.pattern.iter().enumerate().all(|(i, &p)| p == ANY || bytes[i] == p as u8)
}

pub fn match_function(img: &Image, f: &Func) -> Option<Match> {
    let bytes = img.bytes(f.begin, f.end.checked_sub(f.begin)? as usize)?;
    SIGNATURES.iter().find(|s| matches_bytes(bytes, s)).map(|sig| Match { rva: f.begin, sig })
}

pub fn scan(img: &Image, funcs: &[(Func, Vec<Func>)], entries: &HashMap<u32, Vec<u64>>) -> HashMap<u32, Match> {
    funcs.iter().filter(|(f, p)| p.is_empty() && !entries.contains_key(&f.begin) && img.landing_pads(f).is_empty())
        .filter_map(|(f, _)| match_function(img, f).map(|m| (f.begin, m)))
        .collect()
}

fn rewrite_unit(u: &mut Unit, base: u64, matched: &[(u32, Match)], mode: HostLibMode, keep_static: bool) {
    for &(rva, m) in matched {
        if keep_static && !u.lifted.contains(&(base + rva as u64)) { continue; }
        let sfx = m.sig.routine.c_suffix();
        if keep_static {
            u.c = u.c.replacen(&format!("void f_{rva:x}(Cpu *c) {{"), &format!("static void fl_{rva:x}(Cpu *c) {{"), 1);
        }
        match mode {
            HostLibMode::On if keep_static => { let _ = writeln!(u.c, "/* host_lib: {} */\nvoid f_{rva:x}(Cpu *c) {{ (void)fl_{rva:x}; rt_host_{sfx}(c); }}", m.sig.name); }
            HostLibMode::On => { let _ = writeln!(u.c, "/* host_lib: {} */\nvoid f_{rva:x}(Cpu *c) {{ rt_host_{sfx}(c); }}", m.sig.name); u.lifted.push(base + rva as u64); }
            HostLibMode::Check => { let _ = writeln!(u.c, "/* host_lib check: {} */\nvoid f_{rva:x}(Cpu *c) {{ rt_host_check_{sfx}(c, fl_{rva:x}, {rva:#x}u); }}", m.sig.name); }
            HostLibMode::Off => unreachable!(),
        }
    }
}

pub fn lift_part(ctx: &Ctx, funcs: &[FuncIn], matches: &HashMap<u32, Match>, mode: HostLibMode) -> Unit {
    let matched: Vec<_> = if mode == HostLibMode::Off { vec![] } else {
        funcs.iter().filter_map(|f| { let r = (f.begin_va - ctx.image_base) as u32; matches.get(&r).copied().map(|m| (r, m)) }).collect()
    };
    if matched.is_empty() { return lift::lift_part(ctx, funcs); }
    let mut u = if mode == HostLibMode::On {
        let keep: Vec<_> = funcs.iter().filter(|f| !matches.contains_key(&((f.begin_va - ctx.image_base) as u32)))
            .map(|f| FuncIn { begin_va: f.begin_va, end_va: f.end_va, ins: f.ins, tables: f.tables.clone(), extra: f.extra.clone(), landing_pads: f.landing_pads.clone(), entries: f.entries.clone() })
            .collect();
        lift::lift_part(ctx, &keep)
    } else {
        lift::lift_part(ctx, funcs)
    };
    u.c = u.c.replacen("#include \"rt.h\"\n", "#include \"rt.h\"\n#include \"rt_host_lib.h\"\n", 1);
    rewrite_unit(&mut u, ctx.image_base, &matched, mode, mode == HostLibMode::Check);
    u
}

pub fn lift_unit(ctx: &Ctx, funcs: &[FuncIn], matches: &HashMap<u32, Match>, mode: HostLibMode) -> Unit {
    let matched: Vec<_> = if mode == HostLibMode::Off { vec![] } else {
        funcs.iter().filter_map(|f| { let r = (f.begin_va - ctx.image_base) as u32; matches.get(&r).copied().map(|m| (r, m)) }).collect()
    };
    if matched.is_empty() { return lift::lift_unit(ctx, funcs); }
    let mut u = lift::lift_unit(ctx, funcs);
    let marker = format!("#define IMAGE_BASE {:#x}ull\n{}", ctx.image_base, lift::RT_HEADER);
    if let Some(rest) = u.c.strip_prefix(&marker) { u.c = format!("{marker}\n{RT_HOST_LIB_H}\n{rest}"); }
    rewrite_unit(&mut u, ctx.image_base, &matched, mode, true);
    u
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions};

    #[test]
    fn signatures_decode_and_reject_single_byte_mutation() {
        for s in SIGNATURES {
            let mut raw: Vec<u8> = s.pattern.iter().map(|&b| if b == ANY { 0x12 } else { b as u8 }).collect();
            assert!(matches_bytes(&raw, s), "{}", s.name);
            if s.exact_len {
                let ins: Vec<_> = Decoder::with_ip(64, &raw, 0x1_4000_1000, DecoderOptions::NONE).iter().collect();
                assert!(!ins.is_empty() && ins.iter().all(|i| !i.is_invalid()), "{}", s.name);
                assert_eq!(ins.last().unwrap().mnemonic(), iced_x86::Mnemonic::Ret, "{}", s.name);
                assert_eq!(ins.iter().map(|i| i.len()).sum::<usize>(), raw.len(), "{}", s.name);
                let ips: std::collections::HashSet<u64> = ins.iter().map(|i| i.ip()).collect();
                for i in &ins {
                    if i.op0_kind() == iced_x86::OpKind::NearBranch64 { assert!(ips.contains(&i.near_branch_target()), "{}", s.name); }
                }
            }
            raw[0] ^= 0xff;
            assert!(!matches_bytes(&raw, s), "{}", s.name);
        }
    }
}
