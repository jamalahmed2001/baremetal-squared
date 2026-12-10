#![cfg(target_os = "macos")]

mod common;

use baremetal_metal::backend::{
    BarrierBefore, ComputeBackend, Dispatch, Heaps, RootArgs, RootLayout, RootParam,
};
use baremetal_metal::resources::{HeapKind, ResourceBackend};
use baremetal_shader::emit::{HostShader, MEMORY_SPACE, Options, USER_DATA_SPACE, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo,
    UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};
use common::{Arena, backend, run};

fn enable_exact_float_shortcuts() {
    // Only the free exact-float bits (8 flush, 8192 math). Do not OR the usual 253696 default:
    // that includes FAST_MINMAX (4096), which skips FTZ and would hide these shortcuts.
    let want = 8u32 | 8192;
    // SAFETY: test process; must run before SHADER_OPT OnceLock init.
    unsafe {
        std::env::set_var("BAREMETAL_SHADER_OPT", want.to_string());
    }
}

fn shader(body: &[u32]) -> HostShader {
    let words = [
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0200, // v_mov_b32 v1, s0
    ];
    let end = [0xE070_0000, 0x8002_0000, 0xBF81_0000]; // buffer_store_dword v0; s_endpgm
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            NativeRoot {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            NativeRoot {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 2,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: words
            .iter()
            .chain(body)
            .chain(&end)
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let mut empty = [0; 32];
    empty[..4].copy_from_slice(b"DXBC");
    empty[20] = 1;
    empty[24] = 32;
    let c = Container::parse(&empty).unwrap();
    emit_with(&c, &native, &p, &st, &io, &res, Options::default()).unwrap()
}

#[test]
fn float_shortcuts_preserve_gpu_output_bits() {
    enable_exact_float_shortcuts();
    let Some(m) = backend() else { return };
    let arena = Arena::new(&m, 1);
    let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
    m.write_buffer(&heap, 0, &arena.buf, arena.at(0), 4);
    let layout = RootLayout {
        params: vec![
            RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: 4,
            },
            RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            },
        ],
        bounds_checked: true,
        static_samplers: vec![],
        ..Default::default()
    };
    let both_v1 = 257 | (257 << 9);
    let inputs = [
        0,
        0x8000_0000,
        1,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
        0xffc0_5678,
        0x7f80_0203,
    ];
    let cases: &[&[u32]] = &[
        &[0xD510_0000, both_v1], // v_max_f32 v0, v1, v1
        &[0xD50F_0000, both_v1], // v_min_f32 v0, v1, v1
        &[0x7E04_02FF, 0x3f80_0000, 0xD510_0000, 257 | (258 << 9)], // max(v1, 1.0)
        &[0x7E04_02FF, 0xbf80_0000, 0xD50F_0000, 258 | (257 << 9)], // min(-1.0, v1)
        &[(0x07 << 25) | (1 << 9) | 0x80], // v_mul_legacy_f32 v0, 0, v1
        &[0xD510_0002, both_v1, 0xD50F_0000, 257 | (258 << 9)], // min(v1, max(v1, v1))
    ];
    let mut results = blake3::Hasher::new();
    let mut translated = blake3::Hasher::new();
    for (case, body) in cases.iter().enumerate() {
        let cs = shader(body);
        translated.update(&cs.dxil);
        let pso = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();
        for input in inputs {
            let mut data = [0; 4];
            for u in &cs.user_data {
                if (u.slot, u.dword) == (0, 0) {
                    data[u.index as usize] = input;
                }
            }
            arena.write(0, &[0xdead_beefu32]);
            run(
                &m,
                &[Dispatch {
                    pipeline: &pso,
                    root: RootArgs::default()
                        .constants(&data)
                        .address(m.gpu_address(&arena.buf, arena.at(16).cast())),
                    resources: vec![],
                    heaps: Heaps {
                        resource: Some(&heap),
                        sampler: None,
                    },
                    heap_access: Default::default(),
                    root_heap_views: None,
                    groups: [1, 1, 1],
                    threads_per_group: [1, 1, 1],
                    indirect: None,
                    count: None,
                    barrier_before: BarrierBefore::None,
                }],
            );
            let value = arena.read::<u32>(0, 1)[0];
            assert_ne!(
                value, 0xdead_beef,
                "case {case} input {input:#010x} did not write"
            );
            let flushed = if input & 0x7f80_0000 == 0 {
                input & 0x8000_0000
            } else {
                input
            };
            let operand = f32::from_bits(flushed);
            let expected = match case {
                4 => 0,
                _ if operand.is_nan() => {
                    if matches!(case, 0 | 1 | 5) {
                        assert!(f32::from_bits(value).is_nan());
                    }
                    // Compare the hardware's NaN result bit for bit between the switch arms.
                    value
                }
                2 => operand.max(1.0).to_bits(),
                3 => operand.min(-1.0).to_bits(),
                _ => flushed,
            };
            assert_eq!(value, expected, "case {case} input {input:#010x}");
            results.update(&value.to_le_bytes());
        }
    }
    println!("float GPU output bits {}", results.finalize().to_hex());
    println!("float GPU fixture DXIL {}", translated.finalize().to_hex());
}
