//! `BAREMETAL_LIFT_WRITE_SPILL` (#745): the spills of a lifted function store only the guest registers its own code
//! writes.
//!
//! `FUNC_PROLOGUE` loads every guest register from the `Cpu` into a local and `RELOAD` loads them again after a call.
//! A register the function never assigns therefore holds what the `Cpu` holds at every spill, and storing it back is
//! redundant. clang cannot drop those stores itself: a guest store or an ordered access between the load and the
//! store may alias the `Cpu` for all it knows, so each unchanged register costs a load, a stack slot and a store per
//! call and return. Functions with landing pads keep the full spills (their frame is resumed from the `Cpu`). A
//! narrowed function is `noinline`, so a fault in it is still found in its own host code.

/// Bits 0..16: `r0`..`r15`; 16..32: `x0`..`x15`; 32..48: `xh0`..`xh15`.
type Set = u64;

const R: Set = 0xffff;
const X: Set = 0xffff << 16;
const XH: Set = 0xffff << 32;
/// The registers `SPILL_CALL` stores (rt.h): `rax`, `rcx`, `rdx`, `rsp`, `rbp`, `r8`-`r11` and `xmm0`-`xmm5`.
const CALL: Set = 0b0000_1111_0011_0111 | (0x3f << 16) | (0x3f << 32);

/// The spill macros the lifter emits, longest first, with the registers each stores.
const SPILLS: [(&str, Set); 4] =
    [("SPILLY_CALL()", CALL), ("SPILL_CALL()", CALL & (R | X)), ("SPILLY()", R | X | XH), ("SPILL()", R | X)];

/// How the spills are written ([`crate::write_spill`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Every register the macro names (the default).
    Full,
    /// Only the registers the function writes.
    Narrow,
    /// Every register, but the ones `Narrow` leaves out are first compared with the `Cpu` (`RT_WS_CHECK`, rt.h): a
    /// difference means this module missed a write.
    Check,
}

/// Rewrites the spills of every function in `src` (lifted C, one or more function definitions).
pub fn narrow(src: &str, mode: Mode) -> String {
    if mode == Mode::Full {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len());
    let mut chunk = String::new();
    for line in src.split_inclusive('\n') {
        if starts_function(line) && !chunk.is_empty() {
            out.push_str(&narrow_function(&chunk, mode));
            chunk.clear();
        }
        chunk.push_str(line);
    }
    out.push_str(&narrow_function(&chunk, mode));
    out
}

fn starts_function(line: &str) -> bool {
    (line.starts_with("void ") || line.starts_with("static void ")) && line.contains("(Cpu *c") && line.contains(") {")
}

fn narrow_function(f: &str, mode: Mode) -> String {
    // A frame that an unwinder resumes reloads from the `Cpu` at a landing pad: keep what it was written with.
    if !starts_function(f) || f.contains("resume") || f.contains("rt_frame") || f.contains("RT_MARK") {
        return f.to_string();
    }
    let w = writes(f);
    // A narrowed function can get small enough for clang to inline it into its caller. A fault in it would then be
    // taken as the caller's (librt finds the guest function by the host address), outside the caller's `__try`.
    let mut out = String::with_capacity(f.len() + 32);
    out.push_str("__attribute__((noinline)) ");
    let b = f.as_bytes();
    let mut k = 0;
    'scan: while k < f.len() {
        if b[k] == b'S' && (k == 0 || !ident_byte(b[k - 1])) {
            for (m, set) in SPILLS {
                if f[k..].starts_with(m) {
                    out.push_str(&stores(w & set, if mode == Mode::Check { set & !w } else { 0 }));
                    k += m.len();
                    continue 'scan;
                }
            }
        }
        let c = f[k..].chars().next().unwrap_or('\0');
        out.push(c);
        k += c.len_utf8().max(1);
    }
    out
}

/// The stores of `set`, then a checked store of each register in `check`.
fn stores(set: Set, check: Set) -> String {
    let mut s = String::from("do {");
    for (bit, file, local) in (0..48).map(|b| match b {
        0..16 => (b, "r", format!("r{b}")),
        16..32 => (b, "x", format!("x{}", b - 16)),
        _ => (b, "xh", format!("xh{}", b - 32)),
    }) {
        let slot = format!("c->{file}[{}]", bit % 16);
        if set >> bit & 1 != 0 {
            s.push_str(&format!(" {slot}={local};"));
        } else if check >> bit & 1 != 0 {
            s.push_str(&format!(" RT_WS_CHECK({bit}, {slot}, {local});"));
        }
    }
    s.push_str(" } while (0)");
    s
}

fn ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// The guest register locals `f` assigns: `r3 = `, `r4 -= `, `x1.q[0] = `, `++r2`, and so on. Text in string literals
/// does not count; a local that shadows a register name counts (a store too many is only slower).
pub fn writes(f: &str) -> Set {
    let b = f.as_bytes();
    let mut w = 0;
    let mut k = 0;
    while k < b.len() {
        let c = b[k];
        if c == b'"' {
            k += 1;
            while k < b.len() && b[k] != b'"' {
                k += if b[k] == b'\\' { 2 } else { 1 };
            }
            k += 1;
            continue;
        }
        if !(c.is_ascii_alphabetic() || c == b'_') || (k > 0 && (ident_byte(b[k - 1]) || b[k - 1] == b'.' || b[k - 1] == b'>')) {
            k += 1;
            continue;
        }
        let start = k;
        while k < b.len() && ident_byte(b[k]) {
            k += 1;
        }
        let Some(bit) = register_bit(&f[start..k]) else { continue };
        if preceded_by_increment(b, start) || assigned_after(b, k) {
            w |= 1 << bit;
        }
    }
    w
}

fn register_bit(id: &str) -> Option<u32> {
    let (base, n) = if let Some(n) = id.strip_prefix("xh") {
        (32, n)
    } else if let Some(n) = id.strip_prefix('x') {
        (16, n)
    } else {
        (0, id.strip_prefix('r')?)
    };
    if n.is_empty() || n.len() > 2 || !n.bytes().all(|c| c.is_ascii_digit()) || (n.len() == 2 && n.starts_with('0')) {
        return None;
    }
    let n: u32 = n.parse().ok()?;
    (n < 16).then_some(base + n)
}

fn preceded_by_increment(b: &[u8], start: usize) -> bool {
    let mut k = start;
    while k > 0 && b[k - 1] == b' ' {
        k -= 1;
    }
    k >= 2 && (&b[k - 2..k] == b"++" || &b[k - 2..k] == b"--")
}

/// Whether an assignment follows the register at `k`, past any member and index accesses (`.q[0]`, `.f[k]`).
fn assigned_after(b: &[u8], mut k: usize) -> bool {
    loop {
        if k < b.len() && b[k] == b'.' {
            k += 1;
            while k < b.len() && ident_byte(b[k]) {
                k += 1;
            }
        } else if k < b.len() && b[k] == b'[' {
            let mut depth = 0;
            while k < b.len() {
                depth += match b[k] {
                    b'[' => 1,
                    b']' => -1,
                    _ => 0,
                };
                k += 1;
                if depth == 0 {
                    break;
                }
            }
        } else {
            break;
        }
    }
    while k < b.len() && b[k] == b' ' {
        k += 1;
    }
    let rest = &b[k..b.len().min(k + 3)];
    let op = |s: &[u8]| rest.starts_with(s);
    (op(b"=") && !op(b"=="))
        || [b"+=", b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^="].iter().any(|s| op(*s))
        || op(b"<<=")
        || op(b">>=")
        || op(b"++")
        || op(b"--")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(w: Set) -> Vec<String> {
        (0..48)
            .filter(|&n| w >> n & 1 != 0)
            .map(|n| match n {
                0..16 => format!("r{n}"),
                16..32 => format!("x{}", n - 16),
                _ => format!("xh{}", n - 32),
            })
            .collect()
    }

    #[test]
    fn finds_every_form_of_assignment() {
        let f = "void f_1(Cpu *c) { FUNC_PROLOGUE_Y();\nr3 = r1 + r2;\nr4 -= 8; st64((u8*)r4, r5);\nx1.q[0] = 0;\n\
                 { X128 t = x2; x7 = t; }\nxh9 = xz();\nfor (int k = 0; k < 4; k++) x11.f[k] = x12.f[k];\n++r6; r8++;\n\
                 r12 <<= 1;\nif (r13 == r14 || r15 >= r0) rt_trap(\"r9 = 1\");\nF.r = r10; c->r[11] = 0;\n";
        assert_eq!(names(writes(f)), ["r3", "r4", "r6", "r8", "r12", "x1", "x7", "x11", "xh9"]);
    }

    #[test]
    fn spills_store_only_what_the_function_writes() {
        let f = "void f_1(Cpu *c) { FUNC_PROLOGUE_Y();\nr0 = 1; x2 = x3; xh2 = xz();\n\
                 { r4 -= 8; SPILLY(); f_2(c); RELOADY(); }\n{ SPILLY_CALL(); f_3(c); RELOADY_CALL(); }\nr4 += 8; SPILLY(); return;\n\
                 rt_trap(\"fell off end of function\"); }\n";
        let n = narrow(f, Mode::Narrow);
        let all = "do { c->r[0]=r0; c->r[4]=r4; c->x[2]=x2; c->xh[2]=xh2; } while (0)";
        assert_eq!(n.matches(all).count(), 3, "{n}");
        assert!(n.contains("{ do { c->r[0]=r0; c->r[4]=r4; c->x[2]=x2; c->xh[2]=xh2; } while (0); f_3(c); RELOADY_CALL(); }"), "{n}");
        assert!(n.contains("RELOADY();") && !n.contains("SPILLY()"), "{n}");
        assert!(n.starts_with("__attribute__((noinline)) void f_1(Cpu *c) {"), "{n}");
    }

    #[test]
    fn frames_with_landing_pads_and_other_functions_keep_their_spills() {
        let f = "void f_1(Cpu *c);\nstatic void fb_1(Cpu *c, int resume) { FUNC_PROLOGUE();\nr0 = 1; SPILL(); return; }\n\
                 void f_2(Cpu *c) { FUNC_PROLOGUE();\nSPILL(); return; }\n";
        let n = narrow(f, Mode::Narrow);
        assert!(n.contains("r0 = 1; SPILL(); return; }"), "{n}");
        assert!(n.contains("\nstatic void fb_1(Cpu *c, int resume)") && !n.starts_with("__attr"), "{n}");
        assert!(n.contains("void f_2(Cpu *c) { FUNC_PROLOGUE();\ndo { } while (0); return; }"), "{n}");
        assert_eq!(narrow(f, Mode::Full), f);
    }

    #[test]
    fn check_mode_stores_everything_and_compares_what_narrow_leaves_out() {
        let f = "void f_1(Cpu *c) { FUNC_PROLOGUE();\nr1 = 2; x3.q[0] = 0; SPILL_CALL(); f_2(c); RELOAD_CALL(); return; }\n";
        let n = narrow(f, Mode::Check);
        assert!(n.contains("do { RT_WS_CHECK(0, c->r[0], r0); c->r[1]=r1; RT_WS_CHECK(2, c->r[2], r2); RT_WS_CHECK(4, c->r[4], r4);"), "{n}");
        assert!(n.contains("RT_WS_CHECK(11, c->r[11], r11); RT_WS_CHECK(16, c->x[0], x0); RT_WS_CHECK(17, c->x[1], x1); RT_WS_CHECK(18, c->x[2], x2); c->x[3]=x3;"), "{n}");
        assert!(!n.contains("r[3]") && !n.contains("xh"), "{n}");
    }

    // s333: GPR-only SPILLY loop (f_4d9e570 shape) must drop all xmm/xh stores.
    #[test]
    fn gpr_only_loop_spill_drops_all_vector_stores() {
        let f = "void f_loop(Cpu *c) { FUNC_PROLOGUE_Y();\n\
                 r12 = (u32)((u64)sld32((u8*)(r2 + (u64)(s64)100ll)));\n\
                 r6 = r2; r7 = r1; r14 = (u32)(0);\n\
                 L_1:; r1 = r15;\n\
                 { r4 -= 8; st64((u8*)r4, (u64)H(0x1ull)); SPILLY(); f_a(c); RELOADY(); }\n\
                 { r4 -= 8; st64((u8*)r4, (u64)H(0x2ull)); SPILLY(); f_b(c); RELOADY(); }\n\
                 { r4 -= 8; st64((u8*)r4, (u64)H(0x3ull)); SPILLY(); f_c(c); RELOADY(); }\n\
                 sst32((u8*)(r13 + r14*4 + (u64)(s64)0ll), x0.d[0]);\n\
                 r14 = r14 + 1;\n\
                 if (!fl_zf(&F)) goto L_1;\n\
                 r4 += 8; SPILLY(); return;\n}\n";
        let w = writes(f);
        assert_eq!(w & (X | XH), 0, "x0.d[0] read must not count as an xmm write: {:#x}", w);
        let n = narrow(f, Mode::Narrow);
        assert!(!n.contains("c->x["), "{n}");
        assert!(!n.contains("c->xh["), "{n}");
        assert!(n.contains("c->r[1]=r1") && n.contains("c->r[14]=r14"), "{n}");
        // writes: r1,r4,r6,r7,r12,r14 — four SPILLY sites × 6 stores
        assert_eq!(n.matches("c->r[").count(), 4 * 6, "{n}");
    }
}
