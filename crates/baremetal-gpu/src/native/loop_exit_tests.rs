//! A loop whose lanes leave one at a time, as the title's light-proxy pixel program runs it
//! over depth slices: a per-lane counter carried round the back edge by a move placed before
//! the entry's jump target, the lanes that are done taken out of EXEC with `v_cmpx` and out of
//! the remaining mask with `s_andn2`, and the back edge taken while that mask is not empty; in
//! a compute program, a pixel program, and a pixel program that ends in a null export after it
//! (whose loop end was taken for a discard's exit). Synthetic GFX10 (assembled with llvm-mc for
//! gfx1030, wave64), translated and run on Metal. No instructions or data come from a title.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::{list::NativeList, shaders, title::Pipe};
use baremetal_backend::resources::HeapKind;
use baremetal_shader::emit::{HostShader, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

const OUTPUT: usize = 0x6_0000; // Fixture: VA_A + 0x4_0000.

/// Lane `l` loops from 0 to `l & 7`, counting its passes, and stores the count at `l * 4`.
const LOOP: [u32; 23] = [
    0xbe85_0380, // s_mov_b32 s5, 0
    0xf408_0402, 0xfa00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0
    0x7e0e_0280, // v_mov_b32 v7, 0 (passes)
    0x3606_0087, // v_and_b32 v3, 7, v0 (last pass)
    0x7e0c_0280, // v_mov_b32 v6, 0 (first pass)
    0xbeb6_047e, // s_mov_b64 s[54:55], exec
    0xbe88_047e, // s_mov_b64 s[8:9], exec (lanes still looping)
    0xbf82_0002, // s_branch BODY
    // BACK:
    0x87fe_0802, // s_and_b64 exec, s[2:3], s[8:9]
    0x7e0c_0335, // v_mov_b32 v6, v53
    // BODY:
    0x4a6a_0c81, // v_add_nc_u32 v53, 1, v6
    0x4a0e_0e81, // v_add_nc_u32 v7, 1, v7
    0xbe82_047e, // s_mov_b64 s[2:3], exec
    0x7da8_0735, // v_cmpx_gt_u32 v53, v3 (EXEC: the lanes that are done)
    0x8a88_7e08, // s_andn2_b64 s[8:9], s[8:9], exec
    0xbf85_fff8, // s_cbranch_scc1 BACK
    0xbefe_0436, // s_mov_b64 exec, s[54:55]
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xe070_1000, 0x8004_0708, // buffer_store_dword v7, v8, s[16:19], 0 offen
    0xbf81_0000, // s_endpgm
];

fn program() -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 64,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
        code: LOOP.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate() -> HostShader {
    let native = program();
    let mut p = ir::build(&native.code, true, native.vgprs).expect("loop IR");
    let options = shaders::options();
    p.thread_counts = options.thread_counts;
    let st = structure::structure(&p).expect("loop structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("loop resources");
    let io = io::raise(&p, &native).expect("loop IO");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    emit_with(&Container::parse(&empty).unwrap(), &native, &p, &st, &io, &res, options).expect("loop DXIL")
}

#[test]
fn the_loop_program_translates() {
    translate();
}

/// Every lane makes `(lane & 7) + 1` passes, then the loop ends.
#[test]
fn lanes_leave_a_loop_one_at_a_time_after_their_own_passes() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = translate();
    let slots = [0u32; 8];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    assert!(t.host.mirror(handle).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "loop exit") else { panic!("loop pipeline: {:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[0; 4]);
    l.set_compute_root_table(1, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(OUTPUT, 64);
    t.host.drop_heap(handle);
    let want: Vec<u32> = (0..64).map(|l| (l & 7) + 1).collect();
    assert_eq!(got, want);
}

/// The same loop in a pixel program: lane `l` of the wave (`v_mbcnt`) makes `(l & 7) + 1`
/// passes; red is the passes made, green the passes it should make, as unorm bytes.
const PIXEL_LOOP: [u32; 29] = [
    0xd765_0000, 0x0201_00c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0x7e0e_0280, // v_mov_b32 v7, 0 (passes)
    0x3606_0087, // v_and_b32 v3, 7, v0 (last pass)
    0x7e0c_0280, // v_mov_b32 v6, 0 (first pass)
    0xbeb6_047e, // s_mov_b64 s[54:55], exec
    0xbe88_047e, // s_mov_b64 s[8:9], exec (lanes still looping)
    0xbf82_0002, // s_branch BODY
    // BACK:
    0x87fe_0802, // s_and_b64 exec, s[2:3], s[8:9]
    0x7e0c_0335, // v_mov_b32 v6, v53
    // BODY:
    0x4a6a_0c81, // v_add_nc_u32 v53, 1, v6
    0x4a0e_0e81, // v_add_nc_u32 v7, 1, v7
    0xbe82_047e, // s_mov_b64 s[2:3], exec
    0x7da8_0735, // v_cmpx_gt_u32 v53, v3 (EXEC: the lanes that are done)
    0x8a88_7e08, // s_andn2_b64 s[8:9], s[8:9], exec
    0xbf85_fff8, // s_cbranch_scc1 BACK
    0xbefe_0436, // s_mov_b64 exec, s[54:55]
    0x4a08_0681, // v_add_nc_u32 v4, 1, v3
    0x7e0e_0d07, // v_cvt_f32_u32 v7, v7
    0x7e08_0d04, // v_cvt_f32_u32 v4, v4
    0x100e_0eff, 0x3b80_8081, // v_mul_f32 v7, 1/255, v7
    0x1008_08ff, 0x3b80_8081, // v_mul_f32 v4, 1/255, v4
    0x7e0a_0280, // v_mov_b32 v5, 0
    0x7e10_02f2, // v_mov_b32 v8, 1.0
    0xf800_180f, 0x0805_0407, // exp mrt0 v7, v4, v5, v8 done vm
    0xbf81_0000, // s_endpgm
];

/// Every pixel of a triangle over an 8 x 8 target makes the passes its lane should.
#[test]
fn pixel_lanes_leave_a_loop_one_at_a_time_after_their_own_passes() {
    use crate::native::state::Graphics;
    use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let (vs, ps) = (translate(HwStage::Vs, &super::addr_tests::SCREEN_TRIANGLE), translate(HwStage::Ps, &PIXEL_LOOP));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "pixel loop") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut l = NativeList::default();
    l.set_render_targets(std::slice::from_ref(&color), None);
    l.clear_render_target(&color, [0.0; 4]);
    l.set_graphics_pipeline(&pso, Topology::Triangles);
    l.set_graphics_binding(binding);
    l.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let mut p = [0u8; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut p, 8 * 4, 0);
    let px: Vec<[u8; 2]> = p.chunks(4).map(|c| [c[0], c[1]]).collect();
    assert!(px.iter().all(|&[made, want]| made == want && (1..=8).contains(&want)), "{px:?}");
}


/// Pixels of a program whose lanes leave [`PIXEL_LOOP`]'s loop for a null export (no colour; a
/// light-proxy program's shape) write depth: none of them was killed. A triangle at depth 0 drawn
/// with it over a target cleared to 1, then a red one at 0.5 with "less or equal": none of the red
/// passes. Taken for a discard's exit, the loop's end discarded every pixel (and each ran on as a
/// helper to the iteration limit), so no depth was written and the red covered the target.
#[test]
fn pixels_that_leave_a_loop_through_a_null_export_write_depth() {
    use crate::native::state::Graphics;
    use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let mut null_loop = PIXEL_LOOP[..17].to_vec(); // through s_mov_b64 exec, s[54:55]
    null_loop.extend([0xf800_1890, 0x0000_0000, 0xbf81_0000]); // exp null done vm; s_endpgm
    let red = [
        0x7e00_02f2, // v_mov_b32 v0, 1.0
        0x7e02_0280, // v_mov_b32 v1, 0
        0xf800_180f, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xbf81_0000, // s_endpgm
    ];
    let mut half = super::addr_tests::SCREEN_TRIANGLE;
    half[8] = 0x7e06_02f0; // v_mov_b32 v3, 0.5 (depth)
    let near = translate(HwStage::Vs, &super::addr_tests::SCREEN_TRIANGLE);
    let (half, null_loop, red) = (translate(HwStage::Vs, &half), translate(HwStage::Ps, &null_loop), translate(HwStage::Ps, &red));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], Some(Format::D32Float), vec![], &[], false);
    let Pipe::Render(lp, lb) = t.render_pipe(&near, Some(&null_loop), &state, "null loop") else { panic!("{:?}", t.shaders) };
    let Pipe::Render(rp, rb) = t.render_pipe(&half, Some(&red), &state, "red") else { panic!("{:?}", t.shaders) };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut desc = TextureDesc::d2(Format::D32Float, 8, 8);
    desc.render_target = true;
    let depth = t.host.texture(&desc).unwrap();
    let mut l = NativeList::default();
    l.set_render_targets(std::slice::from_ref(&color), Some(&depth));
    l.clear_render_target(&color, [0.0; 4]);
    l.clear_depth_stencil(&depth, Some(1.0), None);
    l.set_graphics_pipeline(&lp, Topology::Triangles);
    l.set_graphics_binding(lb);
    l.draw_instanced(3, 1, 0, 0).unwrap();
    l.set_graphics_pipeline(&rp, Topology::Triangles);
    l.set_graphics_binding(rb);
    l.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let mut p = [0u8; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut p, 8 * 4, 0);
    assert!(p.chunks(4).all(|c| c == [0; 4]), "red where no depth was written: {:?}", &p[..16]);
}
