//! BAREMETAL_LIFT_NATIVE_FMA toggles h_fma* vs n_fma* in emitted C.
use iced_x86::code_asm::*;
use baremetal_recomp::lift::{self, Ctx, FuncIn};

fn lift_vfmadd231ps(native: bool) -> String {
    if native {
        unsafe { std::env::set_var("BAREMETAL_LIFT_NATIVE_FMA", "1") };
    } else {
        unsafe { std::env::remove_var("BAREMETAL_LIFT_NATIVE_FMA") };
    }
    let mut a = CodeAssembler::new(64).unwrap();
    a.vfmadd231ps(xmm0, xmm1, xmm2).unwrap();
    a.ret().unwrap();
    let bytes = a.assemble(0x140001000).unwrap();
    let mut dec = iced_x86::Decoder::with_ip(64, &bytes, 0x140001000, iced_x86::DecoderOptions::NONE);
    let ins: Vec<_> = dec.iter().collect();
    let f = FuncIn {
        begin_va: 0x140001000,
        end_va: 0x140001000 + bytes.len() as u64,
        ins: &ins,
        tables: Default::default(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let ctx = Ctx {
        image_base: 0x140000000,
        is_func: &|_| false,
        saved_reads: None,
    };
    lift::lift_function(&ctx, &f).unwrap()
}

#[test]
fn default_emits_h_fma_ps() {
    let s = lift_vfmadd231ps(false);
    assert!(s.contains("h_fma_ps("), "default emit:\n{s}");
    assert!(!s.contains("n_fma_ps("), "default must not emit n_fma:\n{s}");
}

#[test]
fn native_emits_n_fma_ps() {
    let s = lift_vfmadd231ps(true);
    assert!(s.contains("n_fma_ps("), "native emit:\n{s}");
    assert!(!s.contains("h_fma_ps("), "native must not emit h_fma:\n{s}");
    unsafe { std::env::remove_var("BAREMETAL_LIFT_NATIVE_FMA") };
}
