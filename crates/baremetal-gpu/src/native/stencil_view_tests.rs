//! A shader-resource view of a depth-stencil texture's stencil plane (DXGI 22
//! X32_TYPELESS_G8X24_UINT, the console's 120), read by a synthetic GFX10 program through DXIL,
//! MSC and Metal. The console and D3D give the stencil in green; the host used to show such a
//! view as the depth texture, so the program read depth bits there. No instructions or data
//! come from a title.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::{list::NativeList, shaders, title::Pipe};
use baremetal_backend::resources::HeapKind;
use baremetal_shader::emit::{HostShader, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

const W: usize = 16;
const OUTPUT: usize = 0x6_0000; // Fixture: VA_A + 0x4_0000.

fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// One wave64 per 8 x 8 group, 2 x 2 groups: `image_load` of the green channel at the thread's
/// texel, stored as a dword at `(y * 16 + x) * 4` of the output buffer.
fn program() -> NativeProgram {
    let mut w = Vec::new();
    for k in 0..2 {
        w.push(0x8f00_0000 | (6 + k) << 16 | 0x83 << 8 | (6 + k)); // s_lshl_b32 s[6+k], s[6+k], 3
        w.push(vop2(0x25, k, 6 + k, k)); // v_add_nc_u32: global coordinate
    }
    w.extend([0xbe8a_0304, 0xbe8b_0380]); // s[10:11] = resource table, 0
    w.extend([0xf408_0405, 0xfa00_0000]); // s_load_dwordx4 s[16:19], s[10:11], 0 (the output)
    w.extend([0xf40c_0605, 0xfa00_0020]); // s_load_dwordx8 s[24:31], s[10:11], 32 (the stencil view)
    w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
    w.push(0x7e08_0280); // v_mov_b32 v4, 0
    // image_load v4, v[0:1], s[24:31] dmask:0x2 dim:2D unorm
    w.extend([0xf000_1000 | 0x2 << 8 | 1 << 3, 4 << 8 | (24 / 4) << 16]);
    w.extend([
        vop2(0x1a, 8, 0x84, 1),  // v_lshlrev_b32 v8, 4, v1
        vop2(0x25, 8, 0x100, 8), // v_add_nc_u32 v8, v0, v8
        vop2(0x1a, 8, 0x82, 8),  // v_lshlrev_b32 v8, 2, v8
    ]);
    w.push(0xbf8c_3f70); // s_waitcnt vmcnt(0)
    w.extend([0xe070_1000, 0x8004_0408]); // buffer_store_dword v4, v8, s[16:19], 0 offen
    w.push(0xbf81_0000);
    let used = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 4,
        slot: 1,
    };
    let param = |root, user_data, sgprs, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![param(RootType::Constants, 0, 4, 0), param(RootType::Table, 4, 1, 1)],
        used: vec![used(ResourceType::Uav, 0, 4), used(ResourceType::Srv, 8, 8)],
        io: StageIo::Cs(ComputeIo {
            // Six user SGPRs, group x and y, thread x and y (TIDIG_COMP_CNT = 1).
            rsrc2: 6 << 1 | 1 << 7 | 1 << 8 | 1 << 11,
            threads: [8, 8, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate() -> HostShader {
    let native = program();
    let mut p = ir::build(&native.code, true, native.vgprs).expect("stencil IR");
    let options = shaders::options();
    p.thread_counts = options.thread_counts;
    let st = structure::structure(&p).expect("stencil structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("stencil resources");
    let io = io::raise(&p, &native).expect("stencil IO");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    emit_with(&Container::parse(&empty).unwrap(), &native, &p, &st, &io, &res, options).expect("stencil DXIL")
}

/// What the program reads through a stencil view of DXGI format `format` of a 16 x 16
/// D32_FLOAT_S8X24_UINT texture cleared to depth 0.5 and stencil 0x5A.
fn read_stencil(format: u32) -> Option<Vec<u32>> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = translate();
    // DXGI 19 (D32_FLOAT_S8X24_UINT), flags 2 (a depth target).
    let object = crate::resource::test_texture_at(VA_A + 0x8_0000, (W as u64, W as u32), 1, 19, baremetal_formats::texture::Swizzle::LINEAR.0, 2);
    let key = object as usize;
    t.texture_created(key, crate::resource::texture_info(object).unwrap());
    let tex = t.texture_of(key).expect("realize the depth texture");
    let slots = [0u32; 16];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 2).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, (W * W) as u32, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    // TEXTURE2D, default mapping, level 0, one level, plane 1 (the stencil).
    let srv = [format, 4, 5768, 0, 0, 1, 1, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), object, &srv, handle + 32);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "stencil view") else { panic!("stencil pipeline: {:?}", t.shaders) };
    let mut l = NativeList::default();
    l.clear_depth_stencil(&tex, Some(0.5), Some(0x5A));
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[0; 4]);
    l.set_compute_root_table(1, &heap, 0);
    l.dispatch(2, 2, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let result = f.get(OUTPUT, W * W);
    t.host.drop_heap(handle);
    t.host.forget_resource(key);
    t.texture_released(key);
    crate::descriptor::forget(key);
    Some(result)
}

/// The fixture translates without touching Metal.
#[test]
fn the_stencil_program_translates() {
    translate();
}

/// Every texel reads the cleared stencil, 0x5A, in green, through the console's stencil view
/// format (120) and the PC one (22).
#[test]
fn a_stencil_view_reads_the_stencil_in_green() {
    for format in [120, 22] {
        let Some(got) = read_stencil(format) else { return };
        assert!(got.iter().all(|&v| v == 0x5A), "DXGI {format}: {:x?}", &got[..8]);
    }
}
