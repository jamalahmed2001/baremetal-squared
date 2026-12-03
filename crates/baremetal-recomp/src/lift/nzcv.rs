//! `BAREMETAL_LIFT_NATIVE_NZCV`: compute ALU results with arm64 adds/subs/ands (CC set);
//! keep lazy `Fl` (FK_*) so flag reads stay cheap. No `mrs` (that regresses host count).

#[derive(Clone, Copy)]
pub enum Op {
    Add,
    Sub,
    Logic,
}

pub fn supported(bits: u32) -> bool {
    bits == 32 || bits == 64
}

pub fn emit(op: Op, bits: u32, a: &str, b: &str, expr: &str, write: &str, mask: &str) -> String {
    let kind = match op {
        Op::Add => "FK_ADD",
        Op::Sub => "FK_SUB",
        Op::Logic => "FK_LOGIC",
    };
    if bits == 64 {
        match op {
            Op::Add => format!(
                "{{ u64 a = {a}, b = {b}; u64 r; \
                 __asm__ volatile(\"adds %0, %1, %2\" : \"=r\"(r) : \"r\"(a), \"r\"(b) : \"cc\"); \
                 {write} F.k = {kind}; F.sz = 64; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
            Op::Sub => format!(
                "{{ u64 a = {a}, b = {b}; u64 r; \
                 __asm__ volatile(\"subs %0, %1, %2\" : \"=r\"(r) : \"r\"(a), \"r\"(b) : \"cc\"); \
                 {write} F.k = {kind}; F.sz = 64; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
            Op::Logic => format!(
                "{{ u64 a = {a}, b = {b}; u64 r = ({expr}) & {mask}; \
                 __asm__ volatile(\"tst %0, %0\" : : \"r\"(r) : \"cc\"); \
                 {write} F.k = {kind}; F.sz = 64; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
        }
    } else {
        match op {
            Op::Add => format!(
                "{{ u64 a = {a}, b = {b}; u32 aa = (u32)a, bb = (u32)b, r32; \
                 __asm__ volatile(\"adds %w0, %w1, %w2\" : \"=r\"(r32) : \"r\"(aa), \"r\"(bb) : \"cc\"); \
                 u64 r = r32; {write} F.k = {kind}; F.sz = 32; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
            Op::Sub => format!(
                "{{ u64 a = {a}, b = {b}; u32 aa = (u32)a, bb = (u32)b, r32; \
                 __asm__ volatile(\"subs %w0, %w1, %w2\" : \"=r\"(r32) : \"r\"(aa), \"r\"(bb) : \"cc\"); \
                 u64 r = r32; {write} F.k = {kind}; F.sz = 32; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
            Op::Logic => format!(
                "{{ u64 a = {a}, b = {b}; u64 r = ({expr}) & {mask}; u32 rr = (u32)r; \
                 __asm__ volatile(\"tst %w0, %w0\" : : \"r\"(rr) : \"cc\"); \
                 {write} F.k = {kind}; F.sz = 32; F.a = a; F.b = b; F.r = r; F.c = 0; }}"
            ),
        }
    }
}
