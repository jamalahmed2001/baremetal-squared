//! BAREMETAL_LIFT_XORPS_ZERO toggles h_vxorps vs xz() for xor-with-self.
use iced_x86::code_asm::*;
use baremetal_recomp::lift::{self, Ctx, FuncIn};

fn lift_vxorps_self(zero: bool) -> String {
    if zero {
        unsafe { std::env::set_var("BAREMETAL_LIFT_XORPS_ZERO", "1") };
    } else {
        unsafe { std::env::remove_var("BAREMETAL_LIFT_XORPS_ZERO") };
    }
    let mut a = CodeAssembler::new(64).unwrap();
    a.vxorps(xmm0, xmm0, xmm0).unwrap();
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
fn default_emits_h_vxorps() {
    let s = lift_vxorps_self(false);
    assert!(s.contains("h_vxorps(x0, x0)"), "default emit:\n{s}");
    assert!(!s.contains("x0 = xz();"), "default must keep helper:\n{s}");
}

#[test]
fn zero_emits_xz() {
    let s = lift_vxorps_self(true);
    assert!(s.contains("x0 = xz();"), "zero emit:\n{s}");
    assert!(!s.contains("h_vxorps("), "zero must not call helper:\n{s}");
    unsafe { std::env::remove_var("BAREMETAL_LIFT_XORPS_ZERO") };
}
