//! `BAREMETAL_LIFT_REG_PASS=<N>|check` (#745, s355): pass the first N Windows x64 integer and
//! vector argument registers as C parameters on internal lifted calls, instead of only through
//! `Cpu *` memory.
//!
//! Integer args follow the Win64 order `rcx, rdx, r8, r9` (guest `r1, r2, r8, r9`). Vector args are
//! `xmm0..xmm{N-1}` (guest `x0..`). Direct calls emit `f_<rva>_r(c, …)`; `void f_<rva>(Cpu *)` remains
//! the dispatch / import entry and forwards into `_r`. Callees with landing pads or inner entries keep
//! a full `Cpu` body: their `_r` only writes the passed args into `c` and calls `f_<rva>`.
//!
//! `=check` also compares each passed arg with the matching `Cpu` slot at `_r` entry (traps on mismatch).

/// Max N: four integer and four vector Win64 register arguments.
pub const MAX: usize = 4;

/// Guest GPR indices for the first four Win64 integer args: rcx, rdx, r8, r9.
pub const INT_ARGS: [usize; MAX] = [1, 2, 8, 9];

/// Guest XMM indices for the first four Win64 vector args.
pub const VEC_ARGS: [usize; MAX] = [0, 1, 2, 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Pass N integer and N vector args in C parameters (`1..=4`).
    On(usize),
    /// Like [`On`], and assert params match `Cpu` on entry.
    Check(usize),
}

impl Mode {
    pub fn n(self) -> Option<usize> {
        match self {
            Mode::Off => None,
            Mode::On(n) | Mode::Check(n) => Some(n),
        }
    }

    pub fn check(self) -> bool {
        matches!(self, Mode::Check(_))
    }
}

/// Reads `BAREMETAL_LIFT_REG_PASS`: unset/`0`/`off` → off; `1`..`4` → on; `check` → check with N=4;
/// `check:<N>` → check with that N.
pub fn mode() -> Mode {
    match std::env::var("BAREMETAL_LIFT_REG_PASS") {
        Ok(v) => parse(&v),
        Err(_) => Mode::Off,
    }
}

pub fn parse(raw: &str) -> Mode {
    let v = raw.trim();
    if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
        return Mode::Off;
    }
    if v.eq_ignore_ascii_case("check") {
        return Mode::Check(MAX);
    }
    if let Some(rest) = v.strip_prefix("check:") {
        return match rest.trim().parse::<usize>() {
            Ok(n) if (1..=MAX).contains(&n) => Mode::Check(n),
            _ => Mode::Off,
        };
    }
    match v.parse::<usize>() {
        Ok(n) if (1..=MAX).contains(&n) => Mode::On(n),
        _ => Mode::Off,
    }
}

/// C parameter list after `Cpu *c` for an `_r` entry (`n` int + `n` vec).
pub fn params(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        s.push_str(&format!(", u64 a_r{}", INT_ARGS[i]));
    }
    for i in 0..n {
        s.push_str(&format!(", X128 a_x{}", VEC_ARGS[i]));
    }
    s
}

/// Arguments passed at a direct call site from the caller's locals.
pub fn call_args(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        s.push_str(&format!(", r{}", INT_ARGS[i]));
    }
    for i in 0..n {
        s.push_str(&format!(", x{}", VEC_ARGS[i]));
    }
    s
}

/// Arguments a `Cpu *` wrapper forwards into `_r`.
pub fn forward_args(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        s.push_str(&format!(", c->r[{}]", INT_ARGS[i]));
    }
    for i in 0..n {
        s.push_str(&format!(", c->x[{}]", VEC_ARGS[i]));
    }
    s
}

/// `FUNC_PROLOGUE` / `FUNC_PROLOGUE_Y` replacement: passed args come from parameters, the rest from `c`.
pub fn prologue(n: usize, y: bool, check: bool) -> String {
    let mut s = String::from("u64 ");
    for i in 0..16 {
        if i > 0 {
            s.push(',');
        }
        if let Some(k) = (0..n).find(|&k| INT_ARGS[k] == i) {
            s.push_str(&format!("r{i}=a_r{}", INT_ARGS[k]));
        } else {
            s.push_str(&format!("r{i}=c->r[{i}]"));
        }
    }
    s.push_str("; X128 ");
    for i in 0..16 {
        if i > 0 {
            s.push(',');
        }
        if let Some(k) = (0..n).find(|&k| VEC_ARGS[k] == i) {
            s.push_str(&format!("x{i}=a_x{}", VEC_ARGS[k]));
        } else {
            s.push_str(&format!("x{i}=c->x[{i}]"));
        }
    }
    s.push_str("; Fl F = {0}; (void)F");
    if y {
        s.push_str(
            "; X128 xh0=c->xh[0],xh1=c->xh[1],xh2=c->xh[2],xh3=c->xh[3],xh4=c->xh[4],xh5=c->xh[5],xh6=c->xh[6],xh7=c->xh[7],xh8=c->xh[8],xh9=c->xh[9],xh10=c->xh[10],xh11=c->xh[11],xh12=c->xh[12],xh13=c->xh[13],xh14=c->xh[14],xh15=c->xh[15]",
        );
    }
    if check {
        for i in 0..n {
            let r = INT_ARGS[i];
            s.push_str(&format!(
                "; if (a_r{r} != c->r[{r}]) rt_trap(\"REG_PASS check: r{r} mismatch\")"
            ));
        }
        for i in 0..n {
            let x = VEC_ARGS[i];
            s.push_str(&format!(
                "; if (memcmp(&a_x{x}, &c->x[{x}], 16)) rt_trap(\"REG_PASS check: x{x} mismatch\")"
            ));
        }
    }
    s
}

/// Spill at a reg-pass call site: store every guest local except the N int / N vec args passed in registers.
pub fn spill_except_args(n: usize, y: bool) -> String {
    let skip_r: u16 = (0..n).fold(0u16, |m, i| m | (1u16 << INT_ARGS[i]));
    let skip_x: u16 = (0..n).fold(0u16, |m, i| m | (1u16 << VEC_ARGS[i]));
    let mut s = String::from("do {");
    for i in 0..16u16 {
        if skip_r & (1 << i) == 0 {
            s.push_str(&format!(" c->r[{i}]=r{i};"));
        }
    }
    for i in 0..16u16 {
        if skip_x & (1 << i) == 0 {
            s.push_str(&format!(" c->x[{i}]=x{i};"));
        }
    }
    if y {
        for i in 0..16u16 {
            s.push_str(&format!(" c->xh[{i}]=xh{i};"));
        }
    }
    s.push_str(" } while (0)");
    s
}

/// `_r` shim for a function that keeps a classic `void f(Cpu *)` body (landing pads / inner entries).
pub fn shim_to_cpu(name: &str, n: usize) -> String {
    let mut s = format!("void {name}_r(Cpu *c{}); {{\n", params(n));
    for i in 0..n {
        s.push_str(&format!("  c->r[{}] = a_r{};\n", INT_ARGS[i], INT_ARGS[i]));
    }
    for i in 0..n {
        s.push_str(&format!("  c->x[{}] = a_x{};\n", VEC_ARGS[i], VEC_ARGS[i]));
    }
    s.push_str(&format!("  {name}(c);\n}}\n"));
    s
}

/// Dispatch wrapper around an `_r` body.
pub fn wrapper_from_r(name: &str, n: usize) -> String {
    format!("void {name}(Cpu *c) {{ {name}_r(c{}); }}\n", forward_args(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_values() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("0"), Mode::Off);
        assert_eq!(parse("off"), Mode::Off);
        assert_eq!(parse("4"), Mode::On(4));
        assert_eq!(parse("2"), Mode::On(2));
        assert_eq!(parse("check"), Mode::Check(4));
        assert_eq!(parse("check:2"), Mode::Check(2));
        assert_eq!(parse("9"), Mode::Off);
    }

    #[test]
    fn spill_skips_passed_args() {
        let s = spill_except_args(2, false);
        assert!(!s.contains("c->r[1]=r1"), "{s}");
        assert!(!s.contains("c->r[2]=r2"), "{s}");
        assert!(s.contains("c->r[8]=r8"), "{s}");
        assert!(!s.contains("c->x[0]=x0"), "{s}");
        assert!(!s.contains("c->x[1]=x1"), "{s}");
        assert!(s.contains("c->x[2]=x2"), "{s}");
        assert!(s.contains("c->r[4]=r4"), "{s}");
    }

    #[test]
    fn prologue_binds_args() {
        let p = prologue(2, false, false);
        assert!(p.contains("r1=a_r1"), "{p}");
        assert!(p.contains("r2=a_r2"), "{p}");
        assert!(p.contains("r8=c->r[8]"), "{p}");
        assert!(p.contains("x0=a_x0"), "{p}");
        assert!(p.contains("x1=a_x1"), "{p}");
        assert!(p.contains("x2=c->x[2]"), "{p}");
    }

    #[test]
    fn hot_chain_shapes_use_win64_arg_regs() {
        // f_4e5f640 live-ins are r1/r2; f_4d9e5f0/f_4d9e6a0 take r1/r2(/r8/r9).
        assert_eq!(&INT_ARGS[..2], &[1, 2]);
        assert_eq!(&INT_ARGS, &[1, 2, 8, 9]);
        assert_eq!(&VEC_ARGS[..2], &[0, 1]);
    }
}
