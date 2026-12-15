//! Mesh-style (NGG) vertex programs of guessed pipelines on the native host: hand-assembled GFX10
//! translated as mesh shaders, made into Metal mesh pipelines and drawn.

use super::addr_tests::title;
use crate::native::list::{Binding, NativeList};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use std::rc::Rc;
use baremetal_backend::resources::{Format, GraphicsBackend, ResourceBackend, TextureDesc, Topology};
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use baremetal_shader::native::HwStage;

type Texture = <Metal as ResourceBackend>::Texture;

/// A mesh-style vertex program as the title's start (lane 0 alone takes the group id, shifted by
/// 7: groups of 128 lanes), whose lanes 0-2 export the corners of a triangle covering the target
/// and whose lane 0 exports primitive (0, 1, 2).
pub(super) const TRIANGLE: &[u32] = &[
    0xBEFE_0481, // s_mov_b64 exec, 1
    0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
    0xBEFE_04C1, // s_mov_b64 exec, -1
    0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
    0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
    0x7DA4_0280, // v_cmpx_eq_u32 0, v1
    0xF800_0941, 0x0000_0007, // exp prim v7 done
    0xBF81_0000, // s_endpgm
];

/// Writes (1.0, 0.5, 0.5, 1.0) to mrt0.
pub(super) const RED: &[u32] = &[
    0x7E00_02F2, // v_mov_b32 v0, 1.0
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
    0xBF81_0000, // s_endpgm
];

pub(super) fn translate(stage: HwStage, words: &[u32]) -> HostShader {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    translate_with(stage, words, &meta)
}

fn translate_with(stage: HwStage, words: &[u32], meta: &[u8]) -> HostShader {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap();
    shaders::translate(&c).unwrap()
}

/// A guessed pipeline whose vertex program is mesh-style becomes a Metal mesh pipeline, with the
/// thread-group size the converter reflects for its mesh shader.
#[test]
fn a_mesh_style_vertex_program_makes_a_mesh_pipeline() {
    let ms = translate(HwStage::Vs, TRIANGLE);
    assert_eq!(ms.stage, HwStage::Ms);
    let ps = translate(HwStage::Ps, RED);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, _) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    assert_eq!(pso.mesh_threads(), Some([128, 1, 1]));
}

#[test]
fn an_over_limit_mesh_keeps_its_dispatch_refusal_reason() {
    use crate::native::title::MeshRefusal;
    let mut ms = translate(HwStage::Vs, TRIANGLE);
    // Raise the declared maximum in our synthetic shader so no conversion is attempted.
    let offset = {
        let c = baremetal_shader::Container::parse(&ms.dxil).unwrap();
        c.part(baremetal_shader::FourCC::PSV0).unwrap().data.as_ptr() as usize - ms.dxil.as_ptr() as usize
    };
    ms.dxil[offset + 16..offset + 18].copy_from_slice(&4096u16.to_le_bytes());
    assert!(shaders::metal_mesh_bytes(&ms.dxil).unwrap() > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES);
    let Some(mut t) = title() else { return };
    let guessed = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    for state in [Graphics::default(), guessed] {
        assert!(matches!(t.render_pipe(&ms, None, &state, "large mesh"), Pipe::MeshRefused(MeshRefusal::OverLimit)));
    }
}

/// An 8x8 RGBA8 target cleared to black, `pso` and `binding` set on a list.
fn list_into(
    t: &Title<Metal>,
    pso: &Rc<<Metal as GraphicsBackend>::RenderPipeline>,
    binding: Option<Rc<Binding>>,
) -> (Rc<Texture>, NativeList<Metal>) {
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.clear_render_target(&color, [0.0; 4]);
    list.set_graphics_pipeline(pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    (color, list)
}

fn pixels(t: &Title<Metal>, color: &Texture) -> Vec<[u8; 4]> {
    let mut p = [0; 8 * 8 * 4];
    t.host.backend.read_texture(color, 0, 0, &mut p, 8 * 4, 0);
    p.chunks(4).map(|c| c.try_into().unwrap()).collect()
}

/// `DispatchMesh` of one group of the triangle program colours the whole target.
#[test]
fn a_mesh_draw_colours_the_target() {
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [255, 128, 128, 255]), "{:?}", pixels(&t, &color));
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// [`TRIANGLE`] with its corners scaled by half the first lane read of each lane's index under EXEC
/// = lane 2 (#147). Each console wave of the group reads 2, so the scale is 1.0 and the triangle
/// covers the target. A wave64 mesh program's first lane read is exchanged between the two host
/// waves (`mesh_first_lane`); its ballot of the lanes on counted every thread, so lane 0 was read,
/// the scale was 0 and nothing was drawn.
#[test]
fn a_mesh_first_lane_read_under_a_narrowed_exec_reads_the_first_lane_on() {
    const WORDS: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0xBEFE_0484, // s_mov_b64 exec, 4
        0x7E24_0501, // v_readfirstlane_b32 s18, v1
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7E18_0C12, // v_cvt_f32_u32 v12, s18
        0x1018_18F0, // v_mul_f32 v12, 0.5, v12
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1902, // v_mul_f32 v2, v2, v12
        0x1006_1903, // v_mul_f32 v3, v3, v12
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, WORDS), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [255, 128, 128, 255]), "{:?}", pixels(&t, &color));
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// The mesh stage gets its root arguments: the triangle program with its corners scaled by the
/// root constant in user data dword 0 (s8 of a mesh program), 1.0. Without them it reads 0 and
/// draws nothing.
#[test]
fn a_mesh_shader_reads_its_root_constants() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0x7E08_0280).unwrap(); // before v_mov_b32 v4, 0
    words.splice(at..at, [
        0x1004_0408, // v_mul_f32 v2, s8, v2
        0x1006_0608, // v_mul_f32 v3, s8, v3
    ]);
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0, user data dword 0.
    let ms = translate_with(HwStage::Vs, &words, &meta);
    let ps = translate(HwStage::Ps, RED);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.set_graphics_root_constants(0, &[1.0f32.to_bits()]);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [255, 128, 128, 255]), "{:?}", pixels(&t, &color));
}

/// `ExecuteIndirect` of `DispatchMesh` with a count buffer: the record (one group) and the count
/// (1) are read on the GPU, so record 0 colours the target and record 1 of the same count, not
/// below it, leaves it black.
#[test]
fn a_counted_indirect_mesh_dispatch_runs_only_the_records_below_the_count() {
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let pool = super::Pool::new(&t.host, 1);
    let (records, count) = (0, 64);
    pool.write(records, &[1u32, 1, 1, 1, 1, 1]);
    pool.write(count, &[1u32]);
    for (i, want) in [(0, [255, 128, 128, 255]), (1, [0; 4])] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.dispatch_mesh_indirect(pool.va(records + 12 * i as usize), Some((pool.va(count), i)), [0; 3])
            .unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "record {i}: {:?}", pixels(&t, &color));
    }
}

/// `ExecuteIndirect` of `DispatchMesh` recorded as one command ([`super::NativeList::indirect_records`])
/// draws what the records one by one do: record 0 of no groups, record 1 of one, with no count or
/// a count of 0, 1 or 2 (only a count of 2, or none, reaches record 1 and colours the target).
#[test]
fn batched_indirect_mesh_dispatches_draw_what_one_by_one_ones_do() {
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let pool = super::Pool::new(&t.host, 1);
    let (records, count) = (0, 64);
    pool.write(records, &[0u32, 1, 1, 1, 1, 1]);
    for counted in [None, Some(0u32), Some(1), Some(2)] {
        pool.write(count, &[counted.unwrap_or(0)]);
        let draw = |batched: bool| {
            let (color, mut list) = list_into(&t, &pso, binding.clone());
            let before = list.cmds.len();
            let at = |i: u32| pool.va(records + 12 * i as usize);
            if batched {
                list.indirect_records(at(0), 12, 2, counted.map(|_| pool.va(count)), |l, r, c| l.dispatch_mesh_indirect(r, c, [0; 3]))
                    .unwrap();
                assert_eq!(list.cmds.len() - before, 1, "one command");
            } else {
                for i in 0..2 {
                    list.dispatch_mesh_indirect(at(i), counted.map(|_| (pool.va(count), i)), [0; 3]).unwrap();
                }
            }
            super::run(&t.host, &[&list]);
            pixels(&t, &color)
        };
        let one_by_one = draw(false);
        let want = if matches!(counted, None | Some(2)) { [255, 128, 128, 255] } else { [0; 4] };
        assert!(one_by_one.iter().all(|p| *p == want), "{counted:?}: the per-record path itself");
        assert_eq!(draw(true), one_by_one, "{counted:?}");
    }
}

/// A mesh dispatch record that asks for more than 2^22 groups in all (D3D12's most for
/// `DispatchMesh`) is what a culling pass left unfinished in title memory: it draws nothing
/// (Metal would run it, for as long as it takes), and one below that still draws.
#[test]
fn an_indirect_mesh_dispatch_past_the_most_groups_draws_nothing() {
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let pool = super::Pool::new(&t.host, 1);
    let red = [255, 128, 128, 255];
    for (record, want) in [([1u32, 1, 1], red), ([256, 256, 65], [0; 4]), ([1, 1_182_027_346, 1_314_076_063], [0; 4]), ([1, 1, 64], red)] {
        pool.write(0, &record);
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.dispatch_mesh_indirect(pool.va(0), None, [0; 3]).unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "record {record:?}: {:?}", pixels(&t, &color));
    }
}

/// 16-bit parameters across guessed stages (`graphics::HALF`): the triangle program exports
/// param0 as two packed dwords (x: 1.0 high, 0.5 low; y: 0.25 high, 0.75 low), and the pixel
/// program interpolates each half with `v_interp_p1ll_f16`/`v_interp_p2_f16` (low and `high`)
/// and writes them to mrt0 as (x.lo, x.hi, y.lo, y.hi). Without a cross-stage convention the
/// pixel program is refused.
#[test]
fn packed_half_parameters_reach_the_pixel_program() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [
        0x7E10_02FF, 0x3C00_3800, // v_mov_b32 v8, 0x3c003800 (1.0, 0.5)
        0x7E12_02FF, 0x3400_3A00, // v_mov_b32 v9, 0x34003a00 (0.25, 0.75)
        0xF800_0203, 0x0000_0908, // exp param0 v8, v9
    ]);
    let ps_words = [
        0xD742_0002, 0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003, 0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xD742_0002, 0x0202_0100, // v_interp_p1ll_f16 v2, v0, attr0.x high
        0xD75A_0004, 0x040A_0300, // v_interp_p2_f16 v4, v1, attr0.x high, v2
        0xD742_0002, 0x0202_0040, // v_interp_p1ll_f16 v2, v0, attr0.y
        0xD75A_0005, 0x040A_0240, // v_interp_p2_f16 v5, v1, attr0.y, v2
        0xD742_0002, 0x0202_0140, // v_interp_p1ll_f16 v2, v0, attr0.y high
        0xD75A_0006, 0x040A_0340, // v_interp_p2_f16 v6, v1, attr0.y high, v2
        0x7E06_1703, // v_cvt_f32_f16 v3, v3
        0x7E08_1704, // v_cvt_f32_f16 v4, v4
        0x7E0A_1705, // v_cvt_f32_f16 v5, v5
        0x7E0C_1706, // v_cvt_f32_f16 v6, v6
        0xF800_180F, 0x0605_0403, // exp mrt0 v3, v4, v5, v6 done vm
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, &words), translate(HwStage::Ps, &ps_words));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [128, 255, 191, 64]), "{:?}", pixels(&t, &color));
}

/// The uniform-mask SCC rule on the GPU (`Lower::uniform_and_exec`): inside an EXEC region of
/// lanes 0-2 (`v_cmpx`), the triangle program compares the root constant (s8) with 0, ANDs the
/// mask with EXEC and keeps SCC in s20; only when it is set does it keep the triangle's size
/// (else it scales the corners by 0 and draws nothing). s8 = 1.0 colours the target, -1.0
/// leaves it black.
#[test]
fn a_mesh_program_branches_on_the_scc_of_a_uniform_lane_mask() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0x7E08_0280).unwrap(); // before v_mov_b32 v4, 0
    words.splice(at..at, [
        0x7E1A_0280, // v_mov_b32 v13, 0
        0x7DA8_0283, // v_cmpx_gt_u32 3, v1
        0xBF88_0007, // s_cbranch_execz 7
        0xD406_006A, 0x0001_0008, // v_cmp_ge_f32 vcc, s8, 0
        0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
        0xBE94_03FD, // s_mov_b32 s20, src_scc
        0xBF01_8014, // s_cmp_lg_i32 s20, 0
        0xBF84_0001, // s_cbranch_scc0 1
        0x7E1A_02F2, // v_mov_b32 v13, 1.0
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x1004_050D, // v_mul_f32 v2, v13, v2
        0x1006_070D, // v_mul_f32 v3, v13, v3
    ]);
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0, user data dword 0.
    let ms = translate_with(HwStage::Vs, &words, &meta);
    let ps = translate(HwStage::Ps, RED);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    for (s8, want) in [(1.0f32, [255, 128, 128, 255]), (-1.0, [0; 4])] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8.to_bits()]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "s8 = {s8}: {:?}", pixels(&t, &color));
    }
}

/// As above, but SCC is that of EXEC without the compare ANDed with an `s_cselect` by bit 29 of
/// s8 (`s_andn2_b64 sN, exec, mask`, as the NGG vertex programs ahead of the G-buffer test it):
/// set, so the triangle drawn, unless s8 is at least 0 with bit 29 set. 1.0 leaves the target
/// black; -1.0 (below 0) and 2.0 (bit 29 clear) colour it.
#[test]
fn a_mesh_program_branches_on_the_scc_of_exec_without_a_uniform_lane_mask() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0x7E08_0280).unwrap(); // before v_mov_b32 v4, 0
    words.splice(at..at, [
        0x7E1A_0280, // v_mov_b32 v13, 0
        0x7DA8_0283, // v_cmpx_gt_u32 3, v1
        0xBF88_000A, // s_cbranch_execz 10
        0xD406_006A, 0x0001_0008, // v_cmp_ge_f32 vcc, s8, 0
        0xBF0D_9D08, // s_bitcmp1_b32 s8, 29
        0x8598_80C1, // s_cselect_b64 s[24:25], -1, 0
        0x8798_186A, // s_and_b64 s[24:25], vcc, s[24:25]
        0x8A96_187E, // s_andn2_b64 s[22:23], exec, s[24:25]
        0xBE94_03FD, // s_mov_b32 s20, src_scc
        0xBF01_8014, // s_cmp_lg_i32 s20, 0
        0xBF84_0001, // s_cbranch_scc0 1
        0x7E1A_02F2, // v_mov_b32 v13, 1.0
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x1004_050D, // v_mul_f32 v2, v13, v2
        0x1006_070D, // v_mul_f32 v3, v13, v3
    ]);
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0, user data dword 0.
    let ms = translate_with(HwStage::Vs, &words, &meta);
    let ps = translate(HwStage::Ps, RED);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    let red = [255, 128, 128, 255];
    for (s8, want) in [(1.0f32, [0; 4]), (-1.0, red), (2.0, red)] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8.to_bits()]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "s8 = {s8}: {:?}", pixels(&t, &color));
    }
}

/// An SGPR spilled to a VGPR lane on two paths and read back after the join, then swapped with
/// a mask by three XORs and read as data (the NGG vertex programs ahead of the G-buffer do
/// both): the triangle's scale is 1.0 when s8 is not negative, else 0. 1.0 colours the target,
/// -1.0 leaves it black.
#[test]
fn a_mesh_program_reads_back_a_spill_joined_and_swapped_with_a_mask() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0x7E08_0280).unwrap(); // before v_mov_b32 v4, 0
    words.splice(at..at, [
        0xBE94_03F2, // s_mov_b32 s20, 1.0
        0xBE95_0380, // s_mov_b32 s21, 0
        0xBF0D_9F08, // s_bitcmp1_b32 s8, 31
        0xBF85_0003, // s_cbranch_scc1 3
        0xD761_000E, 0x0001_0614, // v_writelane_b32 v14, s20, 3
        0xBF82_0002, // s_branch 2
        0xD761_000E, 0x0001_0615, // v_writelane_b32 v14, s21, 3
        0xD760_0016, 0x0001_070E, // v_readlane_b32 s22, v14, 3
        0xBE98_047E, // s_mov_b64 s[24:25], exec
        0x8918_1618, // s_xor_b32 s24, s24, s22
        0x8916_1618, // s_xor_b32 s22, s24, s22
        0x8918_1618, // s_xor_b32 s24, s24, s22
        0x7E1A_0218, // v_mov_b32 v13, s24
        0x1004_050D, // v_mul_f32 v2, v13, v2
        0x1006_070D, // v_mul_f32 v3, v13, v3
    ]);
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0, user data dword 0.
    let ms = translate_with(HwStage::Vs, &words, &meta);
    let ps = translate(HwStage::Ps, RED);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    for (s8, want) in [(1.0f32, [255, 128, 128, 255]), (-1.0, [0; 4])] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8.to_bits()]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "s8 = {s8}: {:?}", pixels(&t, &color));
    }
}

/// A pixel program reading the halves of fewer channels than the vertex side exports still links
/// (parameter elements are four channels on both sides, those the export leaves out written a
/// copy of one it has): only x's low half, of a parameter of x and y. Before, the converter
/// refused such pairs as mismatching types, and crashed when the channels were left unwritten.
#[test]
fn halves_of_some_channels_link() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [
        0x7E10_02FF, 0x3C00_3800, // v_mov_b32 v8, 0x3c003800 (1.0, 0.5)
        0x7E12_02FF, 0x3400_3A00, // v_mov_b32 v9, 0x34003a00 (0.25, 0.75)
        0xF800_0203, 0x0000_0908, // exp param0 v8, v9
    ]);
    let ps_words = [
        0xD742_0002, 0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003, 0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0x7E06_1703, // v_cvt_f32_f16 v3, v3
        0xF800_180F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, &words), translate(HwStage::Ps, &ps_words));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders.refused);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [128; 4]), "{:?}", pixels(&t, &color));
}

/// The halves fit the converter's mesh size (32 KiB of outputs): ten parameters a literal fills
/// (so each may hold halves) still make a mesh pipeline, those past the room left without them.
#[test]
fn halves_of_many_parameters_stay_within_the_mesh_size() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [0x7E10_02FF, 0x3C00_3800]); // v_mov_b32 v8, 0x3c003800
    let at = at + 2;
    // exp param<n> v8, v8, v8, v8
    words.splice(at..at, (0..10u32).flat_map(|n| [0xF800_020F | n << 4, 0x0808_0808]));
    let (ms, ps) = (translate(HwStage::Vs, &words), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(..) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders.refused);
    };
}

/// Halves a pixel program reads that the mesh program's guess left out for room (those of the
/// last of ten parameters) link once the mesh program exports what the pixel program reads
/// (`Options::pixel_reads`, as the guessed pipeline asks): before, the converter refused the
/// pair, the fragment inputs mismatching the mesh outputs.
#[test]
fn halves_left_out_for_room_are_exported_for_the_pixel_program_that_reads_them() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [0x7E10_02FF, 0x3C00_3800]); // v_mov_b32 v8, 0x3c003800 (0.5 low, 1.0 high)
    let at = at + 2;
    // exp param<n> v8, v8, v8, v8
    words.splice(at..at, (0..10u32).flat_map(|n| [0xF800_020F | n << 4, 0x0808_0808]));
    let ps_words = [
        0xD742_0002, 0x0202_0009, // v_interp_p1ll_f16 v2, v0, attr9.x
        0xD75A_0003, 0x040A_0209, // v_interp_p2_f16 v3, v1, attr9.x, v2
        0x7E06_1703, // v_cvt_f32_f16 v3, v3
        0xF800_180F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let ps = translate(HwStage::Ps, &ps_words);
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &meta).unwrap();
    let ms = shaders::translate(&c).unwrap();
    let halves = crate::native::state::halves(&ps.dxil, baremetal_shader::FourCC::ISG1);
    assert_eq!(halves, 1 << 18); // HALF18: the low half of param 9
    assert_eq!(halves & crate::native::state::halves(&ms.dxil, baremetal_shader::FourCC::OSG1), 0, "the guess has room for them now");
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    assert!(matches!(t.render_pipe(&ms, Some(&ps), &state, "guess"), Pipe::MeshRefused(crate::native::title::MeshRefusal::ConversionFailed)), "the guess alone links");
    let reads = (crate::native::state::texcoords(&ps.dxil, baremetal_shader::FourCC::ISG1), halves);
    let ms = shaders::translate_extra(&c, false, 0, [0; 32], Some(reads)).unwrap();
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders.refused);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [128; 4]), "{:?}", pixels(&t, &color));
}

/// A parameter only a packing instruction makes (`v_cvt_pkrtz_f16_f32`: 0.5 low, 1.0 high) is
/// exported as its halves alone, and the pixel program's f16 interpolations of both halves of
/// x read them.
#[test]
fn a_parameter_of_halves_only_reaches_the_pixel_program() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [
        0x5E10_0CF0, // v_cvt_pkrtz_f16_f32 v8, 0.5, v6 (1.0)
        0xF800_0201, 0x0000_0008, // exp param0 v8
    ]);
    let ps_words = [
        0xD742_0002, 0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003, 0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xD742_0002, 0x0202_0100, // v_interp_p1ll_f16 v2, v0, attr0.x high
        0xD75A_0004, 0x040A_0300, // v_interp_p2_f16 v4, v1, attr0.x high, v2
        0x7E06_1703, // v_cvt_f32_f16 v3, v3
        0x7E08_1704, // v_cvt_f32_f16 v4, v4
        0xF800_180F, 0x0403_0403, // exp mrt0 v3, v4, v3, v4 done vm
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, &words), translate(HwStage::Ps, &ps_words));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders.refused);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [128, 255, 128, 255]), "{:?}", pixels(&t, &color));
}

/// The library the converter writes for a mesh program is valid IR: the triangle program also
/// exports the lane's number, a value of the run, as param0's two dwords, so each store of that
/// output takes a cast or a 16-bit conversion made for it. The converter gathers the stores of
/// one output into a vector at the first of them; with a value made between two stores the
/// library used it before its definition ("Instruction does not dominate all uses" from
/// `metal-as`, and compiler failures in Metal for larger programs). The library is taken apart
/// with `metal-objdump` and put together again with `metal-as`, which verifies it. Skipped
/// without the converter or those tools.
#[test]
fn a_converted_mesh_program_with_run_time_parameters_is_valid_ir() {
    use std::process::Command;
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [
        0xF800_0203, 0x0000_0101, // exp param0 v1, v1
    ]);
    let ms = translate(HwStage::Vs, &words);
    assert_eq!(ms.stage, HwStage::Ms);
    let Some(msc) = baremetal_metal::msc::converter_for_test() else {
        return;
    };
    let tool = |name: &str| {
        let found = Command::new("xcrun").args(["-f", name]).output().ok()?;
        found.status.success().then(|| String::from_utf8_lossy(&found.stdout).trim().to_owned())
    };
    let (Some(objdump), Some(assembler)) = (tool("metal-objdump"), tool("metal-as")) else {
        eprintln!("skipped: no metal-objdump or metal-as (the Metal toolchain is not installed)");
        return;
    };
    let layout = Binding::of(&ms).layout();
    let (stage, lib) = msc.convert_with(&ms.dxil, None, layout.as_ref(), false).unwrap();
    assert_eq!(stage, baremetal_metal::msc::STAGE_MESH);
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("mesh.metallib"), lib).unwrap();
    let listing = Command::new(objdump).arg("--disassemble").arg(path("mesh.metallib")).output().unwrap();
    assert!(listing.status.success(), "{}", String::from_utf8_lossy(&listing.stderr));
    // The module's text follows the tool's own heading.
    let text = String::from_utf8_lossy(&listing.stdout);
    let module = &text[text.find("source_filename").expect("a module in the listing")..];
    assert!(module.contains("air.set_vertex_data_mesh"), "{module}");
    std::fs::write(path("mesh.ll"), module).unwrap();
    let assembled = Command::new(assembler).arg(path("mesh.ll")).arg("-o").arg(path("mesh.air")).output().unwrap();
    assert!(assembled.status.success(), "{}", String::from_utf8_lossy(&assembled.stderr));
}

/// A legacy vertex program that takes its position from the vertex id alone (no vertex fetch):
/// id 1 is (1, -1), id 2 (-1, 1), any other (-1, -1). As a rectangle list's three corners
/// (0, 1, 2), the rectangle is the whole target.
const RECT_BY_ID: &[u32] = &[
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02F2, // v_mov_b32 v11, 1.0
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// A rectangle-list pipeline of [`RECT_BY_ID`] translated as `guess` does (`Options::rect_list`),
/// and a list into a black 8x8 target with it set as a strip.
fn rect_list_into(t: &mut Title<Metal>) -> (Rc<Texture>, NativeList<Metal>) {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = RECT_BY_ID.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &meta).unwrap();
    let vs = shaders::translate_rect(&c).unwrap();
    assert_eq!(vs.stage, HwStage::Vs);
    let ps = translate(HwStage::Ps, RED);
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], true);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "rect") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(t, &pso, binding);
    list.set_graphics_pipeline(&pso, Topology::TriangleStrip);
    (color, list)
}

fn lit(t: &Title<Metal>, color: &Texture) -> usize {
    pixels(t, color).iter().filter(|p| **p == [255, 128, 128, 255]).count()
}

/// A rectangle-list pipeline whose vertex program takes its corners from `SV_VertexID` alone runs
/// the program for console vertex ids `3 * instance + 0..2`, finds the right-angle corner from
/// `SV_Position.xy`, and extrapolates the fourth corner `p + q - r`, covering all 64 texels of the
/// 8x8 target instead of only the lower-left 28 texels.
#[test]
fn a_rectangle_of_a_vertex_id_program_covers_half_its_rectangle() {
    let Some(mut t) = title() else { return };
    let (color, mut list) = rect_list_into(&mut t);
    list.draw_instanced(4, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let n = lit(&t, &color);
    assert_eq!(n, 64, "{n} of 64 lit");
}

/// Multi-rectangle `SV_VertexID` draws (`vertices = 3 * N`, direct and `ExecuteIndirect`) advance
/// `v0` by `3 * instance + corner`, handle half-size and quarter-size tiles regardless of which
/// corner holds the right angle, and extrapolate `TEXCOORD` varyings linearly across the fourth
/// corner.
#[test]
fn vertex_id_rectangle_lists_draw_half_tiles_multiple_rects_and_interpolated_params() {
    // Rectangle 0 (`v0 = 0..2`, right angle at corner 0): left half `x in [-1, 0], y in [-1, 1]`,
    // `param0 = (u, v)` in `[0, 0.5] x [0.5, 1.0]` (32 of 64 texels).
    // Rectangle 1 (`v0 = 3..5`, right angle at corner 1): top-right quarter `x in [0, 1], y in [0, 1]`,
    // `param0 = (u, v)` in `[0.5, 1.0] x [0.0, 0.5]` (16 of 64 texels).
    const TILE_RECTS_BY_ID: &[u32] = &[
        0x7E10_0280, // v_mov_b32 v8, 0.0
        0x7E12_02F0, // v_mov_b32 v9, 0.5
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02F2, // v_mov_b32 v11, 1.0
        0x7E04_030A, // v_mov_b32 v2, v10 (-1.0)
        0x7E06_030A, // v_mov_b32 v3, v10 (-1.0)
        0x7E0E_0308, // v_mov_b32 v7, v8  (0.0)
        0x7E18_0309, // v_mov_b32 v12, v9 (0.5)
        0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
        0x0204_1102, // v_cndmask_b32 v2, v2, v8, vcc
        0x020E_1307, // v_cndmask_b32 v7, v7, v9, vcc
        0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
        0x0206_1703, // v_cndmask_b32 v3, v3, v11, vcc
        0x0218_170C, // v_cndmask_b32 v12, v12, v11, vcc
        0x7D84_0083, // v_cmp_eq_u32 vcc, 3, v0
        0x0204_1102, // v_cndmask_b32 v2, v2, v8, vcc
        0x0206_1703, // v_cndmask_b32 v3, v3, v11, vcc
        0x020E_1307, // v_cndmask_b32 v7, v7, v9, vcc
        0x0218_110C, // v_cndmask_b32 v12, v12, v8, vcc
        0x7D84_0084, // v_cmp_eq_u32 vcc, 4, v0
        0x0204_1702, // v_cndmask_b32 v2, v2, v11, vcc
        0x0206_1703, // v_cndmask_b32 v3, v3, v11, vcc
        0x020E_1707, // v_cndmask_b32 v7, v7, v11, vcc
        0x0218_110C, // v_cndmask_b32 v12, v12, v8, vcc
        0x7D84_0085, // v_cmp_eq_u32 vcc, 5, v0
        0x0204_1702, // v_cndmask_b32 v2, v2, v11, vcc
        0x0206_1103, // v_cndmask_b32 v3, v3, v8, vcc
        0x020E_1707, // v_cndmask_b32 v7, v7, v11, vcc
        0x0218_130C, // v_cndmask_b32 v12, v12, v9, vcc
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_0203, 0x0000_0C07, // exp param0 v7, v12
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xBF81_0000, // s_endpgm
    ];
    const INTERP_UV_PS: &[u32] = &[
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC80C_0100, // v_interp_p1_f32 v3, v0, attr0.y
        0xC80D_0101, // v_interp_p2_f32 v3, v1, attr0.y
        0x7E08_02F0, // v_mov_b32 v4, 0.5
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
        0xBF81_0000, // s_endpgm
    ];

    let Some(mut t) = title() else { return };
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    let vs_bytes: Vec<_> = TILE_RECTS_BY_ID.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs_c = baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &meta).unwrap();
    let vs = shaders::translate_rect(&vs_c).unwrap();
    let ps = translate(HwStage::Ps, INTERP_UV_PS);
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], true);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "tile_rect") else {
        panic!("{:?}", t.shaders.refused);
    };

    // 1. Half-size tile alone (`1` instance = 3 console vertices): exact 32 of 64 texels (`x < 4`).
    let (color, mut list) = list_into(&t, &pso, binding.clone());
    list.set_graphics_pipeline(&pso, Topology::TriangleStrip);
    list.draw_instanced(4, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let half = pixels(&t, &color);
    let half_lit = half.iter().filter(|p| p[3] == 255).count();
    assert_eq!(half_lit, 32, "half-size tile must light 32 of 64 texels, got {half_lit}");
    for y in 0..8usize {
        for x in 0..8usize {
            let p = half[y * 8 + x];
            if x < 4 {
                let want_u = ((x as f32 + 0.5) / 8.0 * 255.0).round() as i32;
                let want_v = ((1.0 - (y as f32 + 0.5) / 16.0) * 255.0).round() as i32;
                assert!((p[0] as i32 - want_u).abs() <= 2 && (p[1] as i32 - want_v).abs() <= 2 && p[3] == 255, "half ({x},{y})={p:?}");
            } else {
                assert_eq!(p, [0; 4], "half outside ({x},{y})={p:?}");
            }
        }
    }

    // 2. Both tiles (`2` instances = 6 console vertices), checked for both direct and indirect draws:
    //    32 + 16 = 48 texels lit, with the bottom-right 4x4 untouched.
    let pool = super::Pool::new(&t.host, 1);
    pool.write(0, &[6u32, 1, 0, 0]);
    for indirect in [false, true] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_pipeline(&pso, Topology::TriangleStrip);
        if indirect {
            list.draw_rects_indirect(pool.va(0), None).unwrap();
        } else {
            list.draw_instanced(4, 2, 0, 0).unwrap();
        }
        super::run(&t.host, &[&list]);
        let got = pixels(&t, &color);
        let count_lit = got.iter().filter(|p| p[3] == 255).count();
        assert_eq!(count_lit, 48, "indirect={indirect}: expected 48 of 64 texels, got {count_lit}");
        for y in 0..8usize {
            for x in 0..8usize {
                let p = got[y * 8 + x];
                if x < 4 {
                    assert_eq!(p, half[y * 8 + x], "indirect={indirect} rect0 ({x},{y})");
                } else if y < 4 {
                    // Top-right quarter: `u` in `[0.5, 1.0]` across `x = 4..8`, `v` in `[0.0, 0.5]`
                    // top-to-bottom across `y = 0..4`.
                    let want_u = ((0.5 + (x as f32 - 3.5) / 8.0) * 255.0).round() as i32;
                    let want_v = (((y as f32 + 0.5) / 8.0) * 255.0).round() as i32;
                    assert!(
                        (p[0] as i32 - want_u).abs() <= 2 && (p[1] as i32 - want_v).abs() <= 2 && p[3] == 255,
                        "indirect={indirect} rect1 ({x},{y})={p:?} want=({want_u},{want_v})"
                    );
                } else {
                    assert_eq!(p, [0; 4], "indirect={indirect} unlit ({x},{y})={p:?}");
                }
            }
        }
    }
}

/// `ExecuteIndirect` of a rectangle list draws each record as the direct path draws its arguments
/// (the record rewritten on the GPU to four-vertex instances): a record of 3 vertices lights what
/// the direct draw does, one of 0 vertices, an instanced one, or one past the count, nothing.
#[test]
fn an_indirect_rectangle_list_draws_its_records_as_a_direct_one() {
    let Some(mut t) = title() else { return };
    let direct = {
        let (color, mut list) = rect_list_into(&mut t);
        list.draw_instanced(4, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
        pixels(&t, &color)
    };
    let pool = super::Pool::new(&t.host, 1);
    let count = 64;
    // Records: 3 vertices; 0 vertices; 3 vertices of 2 instances.
    pool.write(0, &[3u32, 1, 0, 0, 0, 1, 0, 0, 3, 2, 0, 0]);
    pool.write(count, &[1u32]);
    for (record, counted, draws) in [(0, None, true), (1, None, false), (2, None, false), (0, Some(0), true), (0, Some(1), false)] {
        let (color, mut list) = rect_list_into(&mut t);
        list.draw_rects_indirect(pool.va(16 * record), counted.map(|i| (pool.va(count), i))).unwrap();
        super::run(&t.host, &[&list]);
        let got = pixels(&t, &color);
        if draws {
            assert_eq!(got, direct, "record {record} {counted:?}");
        } else {
            assert!(got.iter().all(|p| *p == [0; 4]), "record {record} {counted:?}");
        }
    }
}

/// `ExecuteIndirect` of a rectangle list recorded as one command draws what the records one by
/// one do: records of 0 and of 3 vertices, 16 bytes apart, with no count or a count of 1 or 2.
#[test]
fn batched_indirect_rectangle_lists_draw_what_one_by_one_ones_do() {
    let Some(mut t) = title() else { return };
    let pool = super::Pool::new(&t.host, 1);
    let count = 64;
    pool.write(0, &[0u32, 1, 0, 0, 3, 1, 0, 0]);
    for counted in [None, Some(1u32), Some(2)] {
        pool.write(count, &[counted.unwrap_or(0)]);
        let mut draw = |batched: bool| {
            let (color, mut list) = rect_list_into(&mut t);
            let before = list.cmds.len();
            let at = |i: u32| pool.va(16 * i as usize);
            if batched {
                list.indirect_records(at(0), 16, 2, counted.map(|_| pool.va(count)), |l, r, c| l.draw_rects_indirect(r, c))
                    .unwrap();
                assert_eq!(list.cmds.len() - before, 1, "one command");
            } else {
                for i in 0..2 {
                    list.draw_rects_indirect(at(i), counted.map(|_| (pool.va(count), i))).unwrap();
                }
            }
            super::run(&t.host, &[&list]);
            pixels(&t, &color)
        };
        let one_by_one = draw(false);
        let lit = one_by_one.iter().any(|p| *p != [0; 4]);
        assert_eq!(lit, counted != Some(1), "{counted:?}: the per-record path itself");
        assert_eq!(draw(true), one_by_one, "{counted:?}");
    }
}

/// The deferred-lighting shape: a pixel program writing a float colour to mrt0 and, in mrt1.x,
/// the bits of a float it made (pi, 0x40490fdb) into an R32Uint target. Translated for the
/// integer target (`Options::integer_targets`, the mask `glue::make_host_pipe` computes from the
/// formats), Metal makes the pipeline and the target holds the bits, not 3 (a conversion).
#[test]
fn a_pixel_program_writes_exact_bits_to_an_r32uint_target() {
    const BITS: &[u32] = &[
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0x7E06_02FF, 0x4049_0FDB, // v_mov_b32 v3, pi
        0x0604_0680, // v_add_f32 v2, 0, v3
        0xF800_100F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 vm
        0xF800_1811, 0x0000_0002, // exp mrt1 v2, off, off, off done vm
        0xBF81_0000, // s_endpgm
    ];
    let formats = [Format::Rgba16Float, Format::R32Uint];
    let integer = shaders::integer_targets(&formats);
    assert_eq!(integer, 0b10);
    let bytes: Vec<_> = BITS.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let c = baremetal_shader::emit::graphics::container(HwStage::Ps, &bytes, &meta).unwrap();
    let ms = translate(HwStage::Vs, TRIANGLE);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(formats.to_vec(), None, vec![], &[], false);
    // Float outputs mismatch the integer attachment: a mesh conversion refusal.
    let float = shaders::translate(&c).unwrap();
    assert!(matches!(t.render_pipe(&ms, Some(&float), &state, "float"),
        Pipe::MeshRefused(crate::native::title::MeshRefusal::ConversionFailed)));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.contains("color attachment")), "{:?}", t.shaders.refused);
    let ps = shaders::translate_targets(&c, integer).unwrap();
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "integer") else {
        panic!("{:?}", t.shaders);
    };
    let target = |f| {
        let mut desc = TextureDesc::d2(f, 8, 8);
        desc.render_target = true;
        t.host.texture(&desc).unwrap()
    };
    let (color, ids) = (target(Format::Rgba16Float), target(Format::R32Uint));
    let mut list = NativeList::default();
    list.set_render_targets(&[color.clone(), ids.clone()], None);
    list.clear_render_target(&color, [0.0; 4]);
    list.clear_render_target(&ids, [0.0; 4]);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let mut p = [0u8; 8 * 8 * 4];
    t.host.backend.read_texture(&ids, 0, 0, &mut p, 8 * 4, 0);
    let words: Vec<u32> = p.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(words.iter().all(|&w| w == 0x4049_0FDB), "{words:x?}");
    let mut h = [0u8; 8 * 8 * 8];
    t.host.backend.read_texture(&color, 0, 0, &mut h, 8 * 8, 0);
    // 1.0, 0.5, 0.5, 1.0 as halves.
    assert_eq!(&h[..8], &[0x00, 0x3c, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c]);
}

/// A pixel program with compressed exports (`exp mrt<n> ... compr`) targeting both a float target
/// (`Rgba16Float`), a 4-channel `Rgba16Uint` target and a 1-channel `R16Uint` target (packed with
/// `v_cvt_pk_u16_u32`, as world pixel programs `cba42e6f40917fe3` and `134f45123d4ef042` do): the
/// integer targets unpack 16-bit unsigned halves (preserving bit 15, e.g. `0x8123`, `0x8055`)
/// while the float target keeps FP16 conversion.
#[test]
fn a_pixel_program_writes_compressed_16bit_halves_to_integer_targets() {
    const PS: &[u32] = &[
        0x7E00_02FF, 0x3800_3C00, // v_mov_b32 v0, 0x38003c00 (1.0f16, 0.5f16)
        0x7E02_02FF, 0x3C00_3800, // v_mov_b32 v1, 0x3c003800 (0.5f16, 1.0f16)
        0x7E04_02FF, 0xABCD_8123, // v_mov_b32 v2, 0xabcd8123
        0x7E06_02FF, 0x0042_FFFF, // v_mov_b32 v3, 0x0042ffff
        0x7E08_02FF, 0x0000_8055, // v_mov_b32 v4, 0x00008055
        0xD76A_0005, 0x0201_0104, // v_cvt_pk_u16_u32 v5, v4, 0
        0xF800_140F, 0x0000_0100, // exp mrt0 v0, v0, v1, v1 compr vm
        0xF800_141F, 0x0000_0302, // exp mrt1 v2, v2, v3, v3 compr vm
        0xF800_1C23, 0x0000_0005, // exp mrt2 v5, v5, off, off done compr vm
        0xBF81_0000, // s_endpgm
    ];
    let formats = [Format::Rgba16Float, Format::Rgba16Uint, Format::R16Uint];
    let integer = shaders::integer_targets(&formats);
    assert_eq!(integer, 0b110);
    let bytes: Vec<_> = PS.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let c = baremetal_shader::emit::graphics::container(HwStage::Ps, &bytes, &meta).unwrap();
    let ms = translate(HwStage::Vs, TRIANGLE);
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(formats.to_vec(), None, vec![], &[], false);
    let ps = shaders::translate_targets(&c, integer).unwrap();
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "compr-int") else {
        panic!("{:?}", t.shaders);
    };
    let target = |f| {
        let mut desc = TextureDesc::d2(f, 8, 8);
        desc.render_target = true;
        t.host.texture(&desc).unwrap()
    };
    let (color, u4, u1) = (
        target(Format::Rgba16Float),
        target(Format::Rgba16Uint),
        target(Format::R16Uint),
    );
    let mut list = NativeList::default();
    list.set_render_targets(&[color.clone(), u4.clone(), u1.clone()], None);
    list.clear_render_target(&color, [0.0; 4]);
    list.clear_render_target(&u4, [0.0; 4]);
    list.clear_render_target(&u1, [0.0; 4]);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);

    let mut h = [0u8; 8 * 8 * 8];
    t.host.backend.read_texture(&color, 0, 0, &mut h, 8 * 8, 0);
    assert_eq!(&h[..8], &[0x00, 0x3c, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c]);

    let mut p4 = [0u8; 8 * 8 * 8];
    t.host.backend.read_texture(&u4, 0, 0, &mut p4, 8 * 8, 0);
    let px4: Vec<[u16; 4]> = p4
        .chunks_exact(8)
        .map(|c| {
            [
                u16::from_le_bytes([c[0], c[1]]),
                u16::from_le_bytes([c[2], c[3]]),
                u16::from_le_bytes([c[4], c[5]]),
                u16::from_le_bytes([c[6], c[7]]),
            ]
        })
        .collect();
    assert!(px4.iter().all(|&p| p == [0x8123, 0xABCD, 0xFFFF, 0x0042]), "{px4:x?}");

    let mut p1 = [0u8; 8 * 8 * 2];
    t.host.backend.read_texture(&u1, 0, 0, &mut p1, 8 * 2, 0);
    let px1: Vec<u16> = p1
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert!(px1.iter().all(|&p| p == 0x8055), "{px1:x?}");
}

/// The bits of input VGPR `v` an R32Uint target gets, per texel of an 8x8 target, from a pixel
/// program whose register image gives input enables `ena`.
fn exported_input(ena: u32, v: u32) -> Option<Vec<u32>> {
    let code = [
        0xF800_1801, v, // exp mrt0 v<v>, off, off, off done vm
        0xBF81_0000, // s_endpgm
    ];
    let bytes: Vec<_> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let c = baremetal_shader::emit::graphics::container_with_inputs(HwStage::Ps, &bytes, &meta, Some(ena), None).unwrap();
    let ms = translate(HwStage::Vs, TRIANGLE);
    let mut t = title()?;
    let state = Graphics::guess_base().for_draw(vec![Format::R32Uint], None, vec![], &[], false);
    let ps = shaders::translate_targets(&c, 1).unwrap();
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "pixel input") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::R32Uint, 8, 8);
    desc.render_target = true;
    let ids = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&ids), None);
    list.clear_render_target(&ids, [1.0; 4]);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let mut p = [0u8; 8 * 8 * 4];
    t.host.backend.read_texture(&ids, 0, 0, &mut p, 8 * 4, 0);
    Some(p.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// A pixel program whose register image enables the fixed-point position (`SPI_PS_INPUT_ENA`
/// 0x8080: line stipple in v0, unread, the fixed-point position in v1) gets the pixel's x | y << 16
/// in v1: each texel holds its own coordinates. Guessed from the VGPRs it reads, v1 was the float y
/// position.
#[test]
fn a_pixel_program_reads_its_fixed_point_position_where_the_register_image_says() {
    let Some(words) = exported_input(0x8080, 1) else { return };
    let want: Vec<u32> = (0..64u32).map(|i| i % 8 | (i / 8) << 16).collect();
    assert_eq!(words, want);
}

/// Line stipple alone enabled (0x80): v0 is its coordinate, 0 for a triangle (a guess).
#[test]
fn a_pixel_program_reads_a_zero_line_stipple_coordinate_on_a_triangle() {
    let Some(words) = exported_input(0x80, 0) else { return };
    assert_eq!(words, vec![0; 64]);
}

/// Over a perspective triangle whose corners have `w = 1, 2, 4` at NDC `(-1, -1)`, `(3, -1)`,
/// `(-1, 3)`, pull-model barycentrics (`SPI_PS_INPUT_ENA` bit 3) read `<I / W, J / W, 1 / W>` even
/// when `SV_Position` was not otherwise enabled, and `POS_W_FLOAT` (bit 11) supplies `1 / W` so a
/// console pixel shader's `v_rcp_f32` recovers `W` (#557).
#[test]
fn pull_model_barycentrics_and_pixel_pos_w_match_perspective_weights() {
    let mut ms_words = TRIANGLE.to_vec();
    let at = ms_words.iter().position(|&w| w == 0xF800_08CF).unwrap();
    ms_words.splice(
        at..at,
        [
            0x7E10_02F4, // v_mov_b32 v8, 2.0
            0x7E12_02F6, // v_mov_b32 v9, 4.0
            0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
            0x020C_1106, // v_cndmask_b32 v6, v6, v8, vcc
            0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
            0x020C_1306, // v_cndmask_b32 v6, v6, v9, vcc
            0x1004_0506, // v_mul_f32 v2, v6, v2
            0x1006_0706, // v_mul_f32 v3, v6, v3
        ],
    );
    let ms = translate(HwStage::Vs, &ms_words);
    let Some(mut t) = title() else { return };

    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    for (ena, code) in [
        (
            1u32 << 3,
            vec![
                0x7E06_5502u32, // v_rcp_f32 v3, v2 (recover W from pull-model 1/W)
                0xF800_180F,
                0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
                0xBF81_0000,
            ],
        ),
        (
            (1u32 << 3) | (1u32 << 11),
            vec![
                0x7E06_5503u32, // v_rcp_f32 v3, v3 (recover W from POS_W_FLOAT)
                0xF800_180F,
                0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
                0xBF81_0000,
            ],
        ),
    ] {
        let bytes: Vec<_> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container_with_inputs(
            HwStage::Ps,
            &bytes,
            &meta,
            Some(ena),
            None,
        )
        .unwrap();
        let ps = shaders::translate(&c).unwrap();
        let state =
            Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "pull model") else {
            panic!("ena={ena:#x}: {:?}", t.shaders);
        };
        let mut desc = TextureDesc::d2(Format::Rgba32Float, 8, 8);
        desc.render_target = true;
        let out = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&out), None);
        list.clear_render_target(&out, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let mut raw = [0u8; 8 * 8 * 16];
        t.host.backend.read_texture(&out, 0, 0, &mut raw, 8 * 16, 0);
        for (n, texel) in raw.chunks_exact(16).enumerate() {
            let got: [f32; 4] = std::array::from_fn(|k| {
                f32::from_le_bytes(texel[k * 4..k * 4 + 4].try_into().unwrap())
            });
            let (px, py) = ((n % 8) as f32 + 0.5, (n / 8) as f32 + 0.5);
            let (x, y) = (px / 4.0 - 1.0, 1.0 - py / 4.0);
            let (l1, l2) = ((x + 1.0) / 4.0, (y + 1.0) / 4.0);
            let l0 = 1.0 - l1 - l2;
            let rcp_w = l0 + l1 / 2.0 + l2 / 4.0;
            let want = [l1 / 2.0, l2 / 4.0, rcp_w, 1.0 / rcp_w];
            for k in 0..4 {
                assert!(
                    (got[k] - want[k]).abs() <= 1e-3,
                    "ena={ena:#x} texel {n} ch {k}: got {got:?}, want {want:?}"
                );
            }
        }
    }
}

/// A pixel program that packs its colour as the title's do. It interpolates param0 with the
/// barycentric inputs v0 and v1. Then `v_fma_mixlo_f16` writes the low half of v1 and keeps the
/// high half, which still holds the barycentric, and `v_fma_mixhi_f16` replaces that high half
/// (the test also runs the two in the other order).
/// `exp ... compr` writes the pairs. The barycentric is never read for the colour, so the program
/// translates (it was refused as "barycentrics read directly") and draws (1.0, 0.5, 1.0, 1.0).
const PACKED_BY_MIX: &[u32] = &[
    0xC80C_0000, // v_interp_p1_f32 v3, v0, attr0.x
    0xC80D_0001, // v_interp_p2_f32 v3, v1, attr0.x
    0xCC21_0001, 0x0201_E4F2, // v_fma_mixlo_f16 v1, 1.0, 1.0, 0
    0xCC22_0001, 0x0201_E4F0, // v_fma_mixhi_f16 v1, 0.5, 1.0, 0
    0x7E04_02FF, 0x3C00_3C00, // v_mov_b32 v2, 0x3c003c00 (two f16 1.0)
    0xF800_1C0F, 0x0000_0201, // exp mrt0 v1, v1, v2, v2 done compr vm (vsrc0 v1, vsrc1 v2)
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_half_kept_by_mixlo_and_replaced_by_mixhi_draws_without_the_barycentric() {
    // The triangle program, exporting param0 for the pixel program's interpolation.
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [0xF800_0201, 0x0000_0006]); // exp param0 v6 (1.0)
    // Also in the other order: `mixhi` first keeps the low half, `mixlo` replaces it.
    let mut swapped = PACKED_BY_MIX.to_vec();
    let at = swapped.iter().position(|&w| w == 0xCC21_0001).unwrap();
    let (lo, hi) = (swapped[at..at + 2].to_vec(), swapped[at + 2..at + 4].to_vec());
    swapped.splice(at..at + 4, hi.into_iter().chain(lo));
    let ms = translate(HwStage::Vs, &words);
    let Some(mut t) = title() else { return };
    for (order, ps_words) in [("mixlo, mixhi", PACKED_BY_MIX), ("mixhi, mixlo", &swapped[..])] {
        let ps = translate(HwStage::Ps, ps_words);
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mix") else {
            panic!("{order}: {:?}", t.shaders);
        };
        let (color, mut list) = list_into(&t, &pso, binding);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let got = pixels(&t, &color);
        assert!(got.iter().all(|p| *p == [255, 128, 255, 255]), "{order}: {got:?}");
    }
}

/// A pixel program that exports its barycentrics as data: `exp mrt0 v0, v1, 0, 1.0`, after an
/// interpolation that makes v0 and v1 the perspective-centre pair. `i` and `j` weigh the second
/// and third corners of the triangle program's triangle, (3, -1) and (-1, 3), from (-1, -1): at a
/// pixel centre `i = (x + 1) / 4` and `j = (y + 1) / 4` in normalized coordinates (w is 1). They
/// were refused as "barycentrics read directly" and come from `SV_Barycentrics` now.
#[test]
fn barycentrics_read_as_data_weigh_the_second_and_third_corners() {
    let mut words = TRIANGLE.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    words.splice(at..at, [0xF800_0201, 0x0000_0006]); // exp param0 v6 (1.0)
    let ps_words = [
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_02F2, // v_mov_b32 v3, 1.0
        0xF800_180F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, &words), translate(HwStage::Ps, &ps_words));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "barycentrics") else {
        panic!("{:?}", t.shaders);
    };
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let got = pixels(&t, &color);
    for (n, p) in got.iter().enumerate() {
        let (px, py) = ((n % 8) as f32 + 0.5, (n / 8) as f32 + 0.5);
        let (x, y) = (px / 4.0 - 1.0, 1.0 - py / 4.0);
        let want = [((x + 1.0) / 4.0 * 255.0).round(), ((y + 1.0) / 4.0 * 255.0).round()];
        for c in 0..2 {
            assert!((f32::from(p[c]) - want[c]).abs() <= 1.0, "texel {n}: {p:?}, want {want:?}");
        }
        assert_eq!(&p[2..], &[0, 255], "texel {n}");
    }
}

/// Mesh programs over Metal's mesh output limit (32,768 bytes of outputs a thread group), linked
/// to their pixel programs and made to fit (`baremetal_shader::emit::translate_fitted`): what
/// they draw is compared, bit for bit, with the same programs declared small enough to fit as
/// they are. Our own programs (`baremetal_shader::native::synthetic`): 56 triangles that overlap
/// nowhere, whose pixel program weighs every channel of every parameter differently.
mod over_limit {
    use super::*;
    use crate::native::title::MeshRefusal;
    use baremetal_shader::emit::{Fitted, HostShader, METAL_MESH_OUTPUT_BYTES, metal_mesh_bytes};
    use baremetal_shader::native::synthetic;

    const SIDE: usize = 16;

    /// One group of mesh program `passes` (drawn one after the other when there are several)
    /// with pixel program `ps`, into a 16 x 16 float target cleared to zero: the target's bytes
    /// and the pipeline's passes.
    fn drawn(t: &mut Title<Metal>, passes: &[&HostShader], ps: &HostShader) -> Result<(Vec<u8>, usize), Pipe<Metal>> {
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![], &[], false);
        let (pso, binding) = match t.render_pipe_passes(passes[0], &passes[1..], Some(ps), &state, "mesh over the limit") {
            Pipe::Render(pso, binding) => (pso, binding),
            other => return Err(other),
        };
        // The descriptor trace (#15) takes a pipeline of more than one pass for one its binding
        // doesn't describe whole.
        assert_eq!(binding.as_ref().map(|b| b.split_mesh), Some(passes.len() > 1));
        let mut desc = TextureDesc::d2(Format::Rgba32Float, SIDE, SIDE);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.clear_render_target(&color, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::super::run(&t.host, &[&list]);
        let mut bytes = vec![0; SIDE * SIDE * 16];
        t.host.backend.read_texture(&color, 0, 0, &mut bytes, SIDE * 16, 0);
        Ok((bytes, pso.mesh_passes()))
    }

    /// The grid pair of `rows` parameter rows declared with `max_vertices` vertices, linked (and
    /// fitted, if `fit`) as the host links a pipeline's mesh and pixel programs.
    fn linked(rows: u8, split: bool, max_vertices: u16, fit: bool) -> crate::pipeline::Linked {
        let (ms, ps) = synthetic::grid_pair(rows, split, max_vertices);
        crate::pipeline::link(&ms, Some(&ps), fit).unwrap()
    }

    fn picture(t: &mut Title<Metal>, l: &crate::pipeline::Linked) -> (Vec<u8>, usize) {
        let passes: Vec<&HostShader> = l.passes.iter().map(|p| &**p).collect();
        match drawn(t, &passes, l.pixel.as_deref().unwrap()) {
            Ok(made) => made,
            Err(_) => panic!("{:?}", t.shaders),
        }
    }

    /// The pixels a picture's triangles cover (the target was cleared to zero, and every
    /// triangle writes something else), and that the picture is a picture: finite values that
    /// differ from pixel to pixel.
    fn covered(bytes: &[u8]) -> Vec<bool> {
        let pixels: Vec<[f32; 4]> = bytes
            .chunks_exact(16)
            .map(|p| std::array::from_fn(|c| f32::from_le_bytes(p[4 * c..4 * c + 4].try_into().unwrap())))
            .collect();
        assert!(pixels.iter().flatten().all(|v| v.is_finite()));
        pixels.iter().map(|p| *p != [0.0; 4]).collect()
    }

    /// The reference: the program declared with the 64 vertices it stores fits as linked, and
    /// draws its grid (four of the seven columns of cells, all seven rows).
    fn reference(t: &mut Title<Metal>, rows: u8, split: bool) -> Vec<u8> {
        let l = linked(rows, split, 64, true);
        assert_eq!(l.fit, Fitted::AsLinked);
        let (bytes, passes) = picture(t, &l);
        assert_eq!(passes, 1);
        let covered = covered(&bytes);
        let count = covered.iter().filter(|c| **c).count();
        assert!((120..=160).contains(&count), "the grid covers 4/7 of the target: {count} of 256 pixels");
        let distinct: std::collections::HashSet<&[u8]> = bytes.chunks_exact(16).collect();
        assert!(distinct.len() > count / 2, "interpolated values differ: {} distinct", distinct.len());
        bytes
    }

    /// Outputs that are over the limit only through the padding of their declared order (eleven
    /// rows of a float3 and a float: 280 bytes a vertex, 35,840 a group) are declared in the
    /// tightest order (192 bytes, 24,576) and draw what the in-limit program draws.
    #[test]
    fn reordered_outputs_draw_what_the_declared_order_draws() {
        let Some(mut t) = title() else { return };
        let expected = reference(&mut t, 11, true);
        let l = linked(11, true, 128, true);
        assert_eq!(l.fit, Fitted::Reordered { from: 35_840, bytes: 24_576 });
        let (bytes, passes) = picture(&mut t, &l);
        assert_eq!(passes, 1);
        assert!(bytes == expected, "the reordered program draws another picture");
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    }

    /// Outputs over the limit in any order are drawn in four passes of fewer vertices: sixteen
    /// float4 rows (272 bytes a vertex), and sixteen rows of a float3 and a float (400 bytes as
    /// declared, 272 reordered). The four passes together draw what the in-limit program draws;
    /// each pass alone draws a part of it, no two of them the same pixel.
    #[test]
    fn a_program_split_in_passes_draws_what_the_whole_program_draws() {
        let Some(mut t) = title() else { return };
        for split in [false, true] {
            let expected = reference(&mut t, 16, split);
            let l = linked(16, split, 128, true);
            assert!(matches!(l.fit, Fitted::Split { excluded: 8, bytes: 32_640, .. }), "{:?}", l.fit);
            assert_eq!(l.passes.len(), 4);
            for pass in &l.passes {
                assert!(metal_mesh_bytes(&pass.dxil).unwrap() <= METAL_MESH_OUTPUT_BYTES);
            }
            let (bytes, passes) = picture(&mut t, &l);
            assert_eq!(passes, 4);
            assert!(bytes == expected, "split {split}: the passes together draw another picture");
            assert_eq!(t.shaders.mesh_split, 1 + u64::from(split));

            // Each pass by itself, as a pipeline of one pass.
            let whole = covered(&expected);
            let mut seen = vec![false; whole.len()];
            for (n, pass) in l.passes.iter().enumerate() {
                let (part, _) = drawn(&mut t, &[&**pass], l.pixel.as_deref().unwrap()).ok().unwrap();
                let part_covered = covered(&part);
                assert!(part_covered.iter().any(|c| *c), "pass {n} draws nothing");
                for (i, _) in part_covered.iter().enumerate().filter(|c| *c.1) {
                    assert!(whole[i] && !seen[i], "pass {n} draws pixel {i} that is not its own");
                    assert!(part[16 * i..16 * i + 16] == expected[16 * i..16 * i + 16], "pass {n}, pixel {i}");
                    seen[i] = true;
                }
            }
            assert!(seen == whole, "the passes leave pixels out");
        }
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    }

    /// With the fitting off (`BAREMETAL_MESH_FIT=0`) such a program is left as linked and refused
    /// with its size, as before; so is a program whose outputs are too large even for passes.
    #[test]
    fn a_program_that_is_not_fitted_is_refused_with_its_size() {
        let Some(mut t) = title() else { return };
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![], &[], false);
        for (rows, fit, bytes) in [(16, false, 128 * 272), (22, true, 128 * 368)] {
            let l = linked(rows, false, 128, fit);
            assert_eq!(l.passes.len(), 1);
            assert_eq!(metal_mesh_bytes(&l.passes[0].dxil), Some(bytes));
            assert_eq!(l.fit, if fit { Fitted::TooLarge { from: bytes, bytes } } else { Fitted::AsLinked });
            let pipe = t.render_pipe(&l.passes[0], l.pixel.as_deref(), &state, &format!("mesh of {rows} rows"));
            assert!(matches!(pipe, Pipe::MeshRefused(MeshRefusal::OverLimit)));
            assert!(
                t.shaders.refused.iter().any(|(why, _)| why.contains(&format!("mesh of {rows} rows: mesh outputs {bytes} bytes exceed"))),
                "{:?}",
                t.shaders.refused
            );
        }
    }

    /// A mesh program's linked translation is kept per pixel partner: what it keeps of its
    /// outputs, their order and its passes depend on what the pixel program reads. One partner
    /// here reads all sixteen rows (the mesh program is split), one reads four (it fits).
    #[test]
    fn a_linked_translation_is_kept_by_the_mesh_and_the_pixel_program() {
        use crate::pipeline::{link, link_key};
        let (ms, all) = synthetic::grid_pair(16, false, 128);
        let few = synthetic::pixel(&synthetic::weighted_pixel_code(4), 4, &synthetic::row_elements(4, false, false));
        let keys = [link_key(&ms, Some(&all)), link_key(&ms, Some(&few)), link_key(&ms, None)];
        assert!(keys[0] != keys[1] && keys[0] != keys[2] && keys[1] != keys[2]);
        assert_eq!(link_key(&ms, Some(&all)), keys[0]);
        let (with_all, with_few) = (link(&ms, Some(&all), true).unwrap(), link(&ms, Some(&few), true).unwrap());
        assert_eq!((with_all.passes.len(), with_few.passes.len()), (4, 1));
        assert_eq!(with_few.fit, Fitted::AsLinked);
        assert_ne!(with_all.passes[0].dxil, with_few.passes[0].dxil);
        // The four-row partner's picture is drawn by the unsplit program.
        let Some(mut t) = title() else { return };
        let (_, passes) = picture(&mut t, &with_few);
        assert_eq!(passes, 1);
    }

    /// A pipeline of passes is one pipeline of the host's library, kept by all its passes: the
    /// first pass alone is another pipeline.
    #[test]
    fn a_pipeline_of_passes_is_kept_by_all_its_passes() {
        let Some(mut t) = title() else { return };
        let l = linked(16, false, 128, true);
        let passes: Vec<&HostShader> = l.passes.iter().map(|p| &**p).collect();
        let ps = l.pixel.as_deref().unwrap();
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![], &[], false);
        let made = |t: &mut Title<Metal>, passes: &[&HostShader]| match t.render_pipe_passes(passes[0], &passes[1..], Some(ps), &state, "passes") {
            Pipe::Render(pso, _) => pso.mesh_passes(),
            _ => panic!("{:?}", t.shaders),
        };
        assert_eq!(made(&mut t, &passes), 4);
        assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 0));
        assert_eq!(made(&mut t, &passes), 4);
        assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 1));
        assert_eq!(made(&mut t, &passes[..1]), 1);
        assert_eq!((t.shaders.pipelines, t.shaders.cached), (2, 1));
    }

    /// Past the frame's pipeline budget, an unlinked `(mesh, pixel)` pair is handed to a
    /// `shader-put-off` worker (`why::PUT_OFF_TRANSLATION`) instead of translating synchronously
    /// under the host lock; once ready, a subsequent bind builds the render pipeline (#112).
    #[test]
    fn a_cold_linked_mesh_pair_past_frame_budget_is_put_off_then_made() {
        let Some(mut t) = title() else { return };
        let (ms_bytes, mut ps_bytes) = synthetic::grid_pair(6, false, 64);
        // Append trailing padding to give this test a unique `(mesh, pixel)` link key.
        ps_bytes.extend_from_slice(b"put-off-unique-112");
        let mesh = std::sync::Arc::new(crate::pipeline::Shader::for_test("mesh", &ms_bytes));
        let pixel = std::sync::Arc::new(crate::pipeline::Shader::for_test("pixel", &ps_bytes));
        assert!(!mesh.linked_ready(Some(&pixel)));

        let state = Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![], &[], false);
        let first = crate::native::glue::with_spent_frame_budget(|| {
            crate::native::glue::make_host_pipe_for_test(
                &mut t,
                vec![("mesh", std::sync::Arc::clone(&mesh)), ("pixel", std::sync::Arc::clone(&pixel))],
                Some(state.clone()),
            )
        });
        assert!(
            matches!(first, Pipe::Refused(w) if crate::native::title::why::is_put_off(w)),
            "expected put-off refusal, got: {:?}",
            t.shaders
        );
        assert_eq!((t.shaders.put_off, t.shaders.refusals()), (1, 0));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !mesh.linked_ready(Some(&pixel)) {
            assert!(std::time::Instant::now() < deadline, "background linked translation timed out");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        t.compile_wait = std::time::Duration::from_secs(30);
        let second = crate::native::glue::with_spent_frame_budget(|| {
            crate::native::glue::make_host_pipe_for_test(
                &mut t,
                vec![("mesh", mesh), ("pixel", pixel)],
                Some(state),
            )
        });
        assert!(matches!(second, Pipe::Render(..)), "made once linked_ready: {:?}", t.shaders);
        assert_eq!(t.shaders.refusals(), 0);
    }
}

/// The title's meshlet structure (vertex `8bb97616`, a character's suit): 128 lanes in two
/// console waves. Lane 0 of each wave alone (EXEC = 1) shifts the group input into the meshlet
/// index (wave 0, stored in LDS) or reads it back after a barrier (wave 1), and every lane takes it
/// with `v_readfirstlane`; wave 0 then stores the counts and requests the allocation (wave 1's
/// reads of them are left out: see docs/native-host.md). A 9x9 grid of vertices (81) and 128
/// primitives, two per 2x2-pixel cell; each of two groups draws in its half of a 32x16 target,
/// placed by its meshlet index. The count is 100 (a partial last meshlet) and every primitive `i`
/// with `i % 7 == 3` is culled (bit 31): 172 pixels per group, as with a constant index.
/// Lanes 32-63 and 96-127 are the upper host waves (32 lanes): their first lane is outside
/// EXEC, so they read the unshifted input as the index and drew off the target (256 pixels).
#[test]
fn a_two_wave_meshlet_draws_each_primitive_below_its_count_not_culled() {
    const MESHLET: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0xBE88_047E, // s_mov_b64 s[8:9], exec
        0x870A_FF03, 0x0F00_0000, // s_and_b32 s10, s3, 0xf000000
        0xBF85_0007, // s_cbranch_scc1 HW1
        0x2C0A_0A87, // v_lshrrev_b32_e32 v5, 7, v5
        0x7E00_0280, // v_mov_b32_e32 v0, 0
        0xD834_0008, 0x0000_0500, // ds_write_b32 v0, v5 offset:8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xBF82_0004, // s_branch HJOIN
        0xBF8A_0000, // s_barrier
        0x7E00_0280, // v_mov_b32_e32 v0, 0
        0xD8D8_0008, 0x0500_0000, // ds_read_b32 v5, v0 offset:8
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xB027_0064, // s_movk_i32 s39, 0x64
        0xB026_0051, // s_movk_i32 s38, 0x51
        0x9396_FF03, 0x0004_0018, // s_bfe_u32 s22, s3, 0x40018
        0x8F1C_8616, // s_lshl_b32 s28, s22, 6
        0xD765_0000, 0x0200_38C1, // v_mbcnt_lo_u32_b32 v0, -1, s28
        0xD766_0000, 0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x7E10_0D00, // v_cvt_f32_u32_e32 v8, v0
        0x0610_10F0, // v_add_f32_e32 v8, 0.5, v8
        0x1010_10FF, 0x3DE3_8E39, // v_mul_f32_e32 v8, 0x3de38e39, v8
        0x7E10_4908, // v_floor_f32_e32 v8, v8
        0x7E12_0F08, // v_cvt_u32_f32_e32 v9, v8
        0x1614_1289, // v_mul_u32_u24_e32 v10, 9, v9
        0x4C14_1500, // v_sub_nc_u32_e32 v10, v0, v10
        0x7E16_0D0A, // v_cvt_f32_u32_e32 v11, v10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E24_0505, // v_readfirstlane_b32 s18, v5
        0x7E3E_0C12, // v_cvt_f32_u32_e32 v31, s18
        0xD54B_0002, 0x047D_FF0B, 0x3E00_0000, // v_fma_f32 v2, v11, 0x3e000000, v31
        0x0604_04F3, // v_add_f32_e32 v2, -1.0, v2
        0xD54B_0003, 0x03CD_FF08, 0x3E80_0000, // v_fma_f32 v3, v8, 0x3e800000, -1.0
        0x7E08_0280, // v_mov_b32_e32 v4, 0
        0x7E0C_02F2, // v_mov_b32_e32 v6, 1.0
        0x2C18_0081, // v_lshrrev_b32_e32 v12, 1, v0
        0x361A_1887, // v_and_b32_e32 v13, 7, v12
        0x2C1C_1883, // v_lshrrev_b32_e32 v14, 3, v12
        0xD543_000F, 0x0435_130E, // v_mad_u32_u24 v15, v14, 9, v13
        0x4A20_1E81, // v_add_nc_u32_e32 v16, 1, v15
        0x4A22_1E89, // v_add_nc_u32_e32 v17, 9, v15
        0x4A24_1E8A, // v_add_nc_u32_e32 v18, 10, v15
        0x3626_0081, // v_and_b32_e32 v19, 1, v0
        0x7D84_2680, // v_cmp_eq_u32_e32 vcc, 0, v19
        0x0228_1F10, // v_cndmask_b32_e32 v20, v16, v15, vcc
        0x022A_2112, // v_cndmask_b32_e32 v21, v18, v16, vcc
        0x342A_2A8A, // v_lshlrev_b32_e32 v21, 10, v21
        0x342C_2294, // v_lshlrev_b32_e32 v22, 20, v17
        0xD772_0007, 0x045A_2B14, // v_or3_b32 v7, v20, v21, v22
        0x7E2E_0D00, // v_cvt_f32_u32_e32 v23, v0
        0x062E_2EF0, // v_add_f32_e32 v23, 0.5, v23
        0x102E_2EFF, 0x3E12_4925, // v_mul_f32_e32 v23, 0x3e124925, v23
        0x7E2E_4917, // v_floor_f32_e32 v23, v23
        0x7E2E_0F17, // v_cvt_u32_f32_e32 v23, v23
        0x1630_2E87, // v_mul_u32_u24_e32 v24, 7, v23
        0x4C30_3100, // v_sub_nc_u32_e32 v24, v0, v24
        0x7D84_3083, // v_cmp_eq_u32_e32 vcc, 3, v24
        0xD501_0007, 0x01A9_FF07, 0x8000_0000, // v_cndmask_b32_e64 v7, v7, 0x80000000, vcc
        0xBF06_8016, // s_cmp_eq_u32 s22, 0
        0xBF84_0012, // s_cbranch_scc0 BB_W1
        0xB027_0064, // s_movk_i32 s39, 0x64
        0xB026_0051, // s_movk_i32 s38, 0x51
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBF88_0007, // s_cbranch_execz BB_W0X
        0x7E38_0227, // v_mov_b32_e32 v28, s39
        0x7E3A_0280, // v_mov_b32_e32 v29, 0
        0x7E3C_0226, // v_mov_b32_e32 v30, s38
        0xD834_0000, 0x0000_1C1D, // ds_write_b32 v29, v28
        0xD834_0004, 0x0000_1E1D, // ds_write_b32 v29, v30 offset:4
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x8F08_8C27, // s_lshl_b32 s8, s39, 12
        0x887C_2608, // s_or_b32 m0, s8, s38
        0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xBF82_000A, // s_branch BB_EXP
        0xBF8A_0000, // s_barrier
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBF88_0006, // s_cbranch_execz BB_W1X
        0x7E38_0280, // v_mov_b32_e32 v28, 0
        0xD8D8_0000, 0x1D00_001C, // ds_read_b32 v29, v28
        0xD8D8_0004, 0x1C00_001C, // ds_read_b32 v28, v28 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7D28_0026, // v_cmpx_gt_i32_e32 s38, v0
        0xF800_08CF, 0x0604_0302, // exp pos0, v2, v3, v4, v6 done
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7D28_0027, // v_cmpx_gt_i32_e32 s39, v0
        0xF800_0941, 0x0000_0007, // exp prim, v7, off, off, off done
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, MESHLET), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "meshlet") else {
        panic!("{:?}", t.shaders);
    };
    for _ in 0..8 {
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 32, 16);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.clear_render_target(&color, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.dispatch_mesh(2, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let mut p = [0; 32 * 16 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut p, 32 * 4, 0);
        let lit = p.chunks(4).filter(|c| c[0] != 0).count();
        assert_eq!(lit, 344);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// The title's own mesh programs over Metal's mesh output limit, linked and fitted as the host
/// does (`crate::pipeline::link`), then made into pipelines by the converter and Metal: the
/// measure of Metal's count (`baremetal_shader::emit::mesh_footprint`) is checked on the title's
/// programs, not only on ours. Needs your own dump of the title's containers (nothing of the
/// title is in the repository): `BAREMETAL_TITLE_SHADERS=<folder>` of the `<stage>_<hash>.bin`
/// files `BAREMETAL_DUMP_ALL_SHADERS=1 BAREMETAL_DUMP_REFUSED=<folder>` writes. Skipped without it
/// or without the converter. A pair whose containers the folder lacks is passed over, but a folder
/// with none of the pairs fails: the test has to build at least one.
mod title_pairs {
    use super::*;
    use baremetal_shader::emit::{Fitted, METAL_MESH_OUTPUT_BYTES, metal_mesh_bytes};
    use baremetal_shader::{Container, FourCC};
    use std::path::{Path, PathBuf};

    /// The interior walls of the first story scene (issue #3), mesh and pixel container hashes:
    /// as linked their outputs take 38,400, 36,864, 33,792 and 33,792 bytes, and Metal refused
    /// them ("Total mesh size (36864) exceeds the maximum mesh size allowed (32768)"), so the
    /// walls had holes. `BAREMETAL_TITLE_MESH_PAIRS=<file>` checks other pairs instead: one
    /// `mesh pixel` pair of hashes a line, `-` for no pixel program.
    const WALLS: [(&str, &str); 4] = [
        ("1c451759513efb4c", "43fba4644854c38e"),
        ("1c451759513efb4c", "64d9a8c65c927eaf"),
        ("a9184e594aae6932", "7d0f14ce44746d7e"),
        ("b68376181e9c8b2f", "d20282109da0cc14"),
    ];

    fn folder() -> Option<PathBuf> {
        let dir = std::env::var_os("BAREMETAL_TITLE_SHADERS").map(PathBuf::from);
        if dir.is_none() {
            eprintln!("skipped: BAREMETAL_TITLE_SHADERS is not set");
        }
        dir
    }

    fn pairs() -> Vec<(String, String)> {
        let Some(file) = std::env::var_os("BAREMETAL_TITLE_MESH_PAIRS") else {
            return WALLS
                .iter()
                .map(|&(m, p)| (m.to_owned(), p.to_owned()))
                .collect();
        };
        let text =
            std::fs::read_to_string(&file).expect("BAREMETAL_TITLE_MESH_PAIRS: a file of pairs");
        let hash = |w: &str| {
            w.trim_start_matches("mesh_")
                .trim_start_matches("pixel_")
                .trim_end_matches(".bin")
                .to_owned()
        };
        text.lines()
            .filter_map(|line| {
                let mut words = line.split_whitespace();
                Some((hash(words.next()?), hash(words.next()?)))
            })
            .collect()
    }

    fn container(dir: &Path, stage: &str, hash: &str) -> Option<Vec<u8>> {
        let name = format!("{stage}_{hash}.bin");
        std::fs::read(dir.join(&name))
            .map_err(|e| eprintln!("skipped: {name}: {e}"))
            .ok()
    }

    /// The channels of a translated mesh program's clip distance outputs (`OSG1`, system value 2).
    fn clip_channels(dxil: &[u8]) -> u32 {
        let c = Container::parse(dxil).unwrap();
        let d = c.part(FourCC::OSG1).unwrap().data;
        let w = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
        (0..w(0) as usize)
            .map(|i| 8 + 32 * i)
            .filter(|&at| w(at + 12) == 2)
            .map(|at| d[at + 24].count_ones())
            .sum()
    }

    /// A target for each of the pixel program's outputs: float outputs a float target, integer
    /// ones an integer target (Metal refuses a pipeline whose output type is not its target's).
    fn colors(ps: Option<&HostShader>) -> Vec<Format> {
        let Some(ps) = ps else { return Vec::new() };
        let c = Container::parse(&ps.dxil).unwrap();
        let d = c.part(FourCC::OSG1).map_or(&[][..], |p| p.data);
        let w = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
        let mut targets: Vec<(u32, u32)> = (0..w(0) as usize)
            .map(|i| 8 + 32 * i)
            .filter(|&at| w(at + 12) == 64)
            .map(|at| (w(at + 8), w(at + 16)))
            .collect();
        targets.sort();
        targets
            .iter()
            .map(|t| {
                if t.1 == 3 {
                    Format::Rgba16Float
                } else {
                    Format::Rgba32Uint
                }
            })
            .collect()
    }

    /// Each pair's mesh program is fitted within the limit (every pass by the measure), keeps
    /// its clip distances (the walls clip by four: without them a mesh draws past what they
    /// bound), and Metal builds its pipeline with every pass. A pair over the limit as linked is
    /// not left as linked.
    #[test]
    fn the_titles_mesh_programs_over_metals_limit_are_built_once_fitted() {
        let Some(dir) = folder() else { return };
        let Some(mut t) = title() else { return };
        let mut built = 0;
        for (mesh, pixel) in pairs() {
            let Some(ms) = container(&dir, "mesh", &mesh) else {
                continue;
            };
            let ps = match pixel.as_str() {
                "-" => None,
                p => match container(&dir, "pixel", p) {
                    Some(ps) => Some(ps),
                    None => continue,
                },
            };
            let as_linked = crate::pipeline::link(&ms, ps.as_deref(), false).unwrap();
            let from = metal_mesh_bytes(&as_linked.passes[0].dxil).unwrap();
            let fitted = crate::pipeline::link(&ms, ps.as_deref(), true).unwrap();
            assert_eq!(
                from > METAL_MESH_OUTPUT_BYTES,
                fitted.fit != Fitted::AsLinked,
                "{mesh} {pixel}: {from} bytes, {:?}",
                fitted.fit
            );
            let clip = clip_channels(&as_linked.passes[0].dxil);
            for pass in &fitted.passes {
                let bytes = metal_mesh_bytes(&pass.dxil).unwrap();
                assert!(
                    bytes <= METAL_MESH_OUTPUT_BYTES,
                    "{mesh} {pixel}: a pass of {bytes} bytes"
                );
                assert_eq!(
                    clip_channels(&pass.dxil),
                    clip,
                    "{mesh} {pixel}: the clip distances are kept"
                );
            }
            let state = Graphics::guess_base().for_draw(
                colors(fitted.pixel.as_deref()),
                Some(Format::D32Float),
                vec![],
                &[],
                false,
            );
            let more: Vec<&HostShader> = fitted.passes[1..].iter().map(|p| &**p).collect();
            match t.render_pipe_passes(
                &fitted.passes[0],
                &more,
                fitted.pixel.as_deref(),
                &state,
                &format!("mesh {mesh}"),
            ) {
                Pipe::Render(pso, _) => {
                    assert_eq!(pso.mesh_passes(), fitted.passes.len(), "{mesh} {pixel}")
                }
                _ => panic!(
                    "{mesh} {pixel}: {from} bytes as linked, {:?}: not built: {:?}",
                    fitted.fit, t.shaders.refused
                ),
            }
            eprintln!(
                "{mesh} {pixel}: {from} bytes as linked, {} clip distances, {:?}: built",
                clip, fitted.fit
            );
            built += 1;
        }
        eprintln!("{built} pairs built");
        assert!(
            built > 0,
            "BAREMETAL_TITLE_SHADERS={}: none of the pairs' containers are in the folder",
            dir.display()
        );
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    }
}

#[test]
fn a_two_wave_meshlet_reads_wave0_counts_behind_const_execz() {
    // Same two-wave 128-lane meshlet as `a_two_wave_meshlet_draws_each_primitive_below_its_count_not_culled`,
    // except wave 1 does NOT start with `s38`/`s39` preloaded (and reuses `s8` — the saved lane-0
    // EXEC mask — for the primitive count, matching the title's NGG epilogue in `f89a0ef85ac9fbda`):
    // wave 0 writes the vertex (81) and primitive (100) counts to LDS and wave 1 reads them back
    // under `s_mov_b64 exec, s[8:9]; s_cbranch_execz` via `ds_read_b32` + `v_readfirstlane_b32`.
    const MESHLET: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0xBE88_047E, // s_mov_b64 s[8:9], exec
        0x870A_FF03, 0x0F00_0000, // s_and_b32 s10, s3, 0xf000000
        0xBF85_0007, // s_cbranch_scc1 HW1
        0x2C0A_0A87, // v_lshrrev_b32_e32 v5, 7, v5
        0x7E00_0280, // v_mov_b32_e32 v0, 0
        0xD834_0008, 0x0000_0500, // ds_write_b32 v0, v5 offset:8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xBF82_0004, // s_branch HJOIN
        0xBF8A_0000, // s_barrier
        0x7E00_0280, // v_mov_b32_e32 v0, 0
        0xD8D8_0008, 0x0500_0000, // ds_read_b32 v5, v0 offset:8
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xB026_0000, // s_movk_i32 s38, 0 (wave 1 must read real vertex count from LDS)
        0x7E3A_0280, // v_mov_b32_e32 v29, 0 (initialize v29=0 so stale upper-half read is deterministic)
        0x7E38_0280, // v_mov_b32_e32 v28, 0
        0x9396_FF03, 0x0004_0018, // s_bfe_u32 s22, s3, 0x40018
        0x8F1C_8616, // s_lshl_b32 s28, s22, 6
        0xD765_0000, 0x0200_38C1, // v_mbcnt_lo_u32_b32 v0, -1, s28
        0xD766_0000, 0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x7E10_0D00, // v_cvt_f32_u32_e32 v8, v0
        0x0610_10F0, // v_add_f32_e32 v8, 0.5, v8
        0x1010_10FF, 0x3DE3_8E39, // v_mul_f32_e32 v8, 0x3de38e39, v8
        0x7E10_4908, // v_floor_f32_e32 v8, v8
        0x7E12_0F08, // v_cvt_u32_f32_e32 v9, v8
        0x1614_1289, // v_mul_u32_u24_e32 v10, 9, v9
        0x4C14_1500, // v_sub_nc_u32_e32 v10, v0, v10
        0x7E16_0D0A, // v_cvt_f32_u32_e32 v11, v10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E24_0505, // v_readfirstlane_b32 s18, v5
        0x7E3E_0C12, // v_cvt_f32_u32_e32 v31, s18
        0xD54B_0002, 0x047D_FF0B, 0x3E00_0000, // v_fma_f32 v2, v11, 0x3e000000, v31
        0x0604_04F3, // v_add_f32_e32 v2, -1.0, v2
        0xD54B_0003, 0x03CD_FF08, 0x3E80_0000, // v_fma_f32 v3, v8, 0x3e800000, -1.0
        0x7E08_0280, // v_mov_b32_e32 v4, 0
        0x7E0C_02F2, // v_mov_b32_e32 v6, 1.0
        0x2C18_0081, // v_lshrrev_b32_e32 v12, 1, v0
        0x361A_1887, // v_and_b32_e32 v13, 7, v12
        0x2C1C_1883, // v_lshrrev_b32_e32 v14, 3, v12
        0xD543_000F, 0x0435_130E, // v_mad_u32_u24 v15, v14, 9, v13
        0x4A20_1E81, // v_add_nc_u32_e32 v16, 1, v15
        0x4A22_1E89, // v_add_nc_u32_e32 v17, 9, v15
        0x4A24_1E8A, // v_add_nc_u32_e32 v18, 10, v15
        0x3626_0081, // v_and_b32_e32 v19, 1, v0
        0x7D84_2680, // v_cmp_eq_u32_e32 vcc, 0, v19
        0x0228_1F10, // v_cndmask_b32_e32 v20, v16, v15, vcc
        0x022A_2112, // v_cndmask_b32_e32 v21, v18, v16, vcc
        0x342A_2A8A, // v_lshlrev_b32_e32 v21, 10, v21
        0x342C_2294, // v_lshlrev_b32_e32 v22, 20, v17
        0xD772_0007, 0x045A_2B14, // v_or3_b32 v7, v20, v21, v22
        0x7E2E_0D00, // v_cvt_f32_u32_e32 v23, v0
        0x062E_2EF0, // v_add_f32_e32 v23, 0.5, v23
        0x102E_2EFF, 0x3E12_4925, // v_mul_f32_e32 v23, 0x3e124925, v23
        0x7E2E_4917, // v_floor_f32_e32 v23, v23
        0x7E2E_0F17, // v_cvt_u32_f32_e32 v23, v23
        0x1630_2E87, // v_mul_u32_u24_e32 v24, 7, v23
        0x4C30_3100, // v_sub_nc_u32_e32 v24, v0, v24
        0x7D84_3083, // v_cmp_eq_u32_e32 vcc, 3, v24
        0xD501_0007, 0x01A9_FF07, 0x8000_0000, // v_cndmask_b32_e64 v7, v7, 0x80000000, vcc
        0xBF06_8016, // s_cmp_eq_u32 s22, 0
        0xBF84_0013, // s_cbranch_scc0 BB_W1 (+19 dwords)
        0xB027_0064, // s_movk_i32 s39, 0x64
        0xB026_0051, // s_movk_i32 s38, 0x51
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBF88_0007, // s_cbranch_execz BB_W0X
        0x7E38_0227, // v_mov_b32_e32 v28, s39
        0x7E3A_0280, // v_mov_b32_e32 v29, 0
        0x7E3C_0226, // v_mov_b32_e32 v30, s38
        0xD834_0000, 0x0000_1C1D, // ds_write_b32 v29, v28
        0xD834_0004, 0x0000_1E1D, // ds_write_b32 v29, v30 offset:4
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x8F08_8C27, // s_lshl_b32 s8, s39, 12
        0x887C_2608, // s_or_b32 m0, s8, s38
        0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xBE88_0327, // s_mov_b32 s8, s39
        0xBF82_000C, // s_branch BB_EXP (+12 dwords)
        // BB_W1:
        0xBF8A_0000, // s_barrier
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBF88_0008, // s_cbranch_execz BB_W1X (+8 dwords)
        0x7E38_0280, // v_mov_b32_e32 v28, 0
        0xD8D8_0000, 0x1D00_001C, // ds_read_b32 v29, v28
        0xD8D8_0004, 0x1C00_001C, // ds_read_b32 v28, v28 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E10_051D, // v_readfirstlane_b32 s8, v29 (overwrites saved EXEC mask s8!)
        0x7E4C_051C, // v_readfirstlane_b32 s38, v28
        // BB_W1X:
        0xBEFE_04C1, // s_mov_b64 exec, -1
        // BB_EXP:
        0x7D28_0026, // v_cmpx_gt_i32_e32 s38, v0
        0xF800_08CF, 0x0604_0302, // exp pos0, v2, v3, v4, v6 done
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7D28_0008, // v_cmpx_gt_i32_e32 s8, v0
        0xF800_0941, 0x0000_0007, // exp prim, v7, off, off, off done
        0xBF81_0000, // s_endpgm
    ];
    let (ms, ps) = (translate(HwStage::Vs, MESHLET), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "meshlet-const-execz") else {
        panic!("{:?}", t.shaders);
    };
    for i in 0..8 {
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 32, 16);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.clear_render_target(&color, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.dispatch_mesh(2, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let mut p = [0; 32 * 16 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut p, 32 * 4, 0);
        let lit = p.chunks(4).filter(|c| c[0] != 0).count();
        assert_eq!(lit, 344, "iteration {i}");
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// Mesh uniform float computation in VGPRs (`v12 = max(0.0, (s8 - 0.5) * 2.0)`) compared via
/// `v_cmp_gt_f32 s[22:23], 1.0, v12; s_and_b64 s[22:23], s[22:23], exec; s_mul_i32 s20, 1.0, src_scc`
/// (the `0417ed059965af63` idiom): `uniform_atom_on` + `uniform_vgpr` prove `v12` wave-uniform on
/// every active lane so `s20` evaluates to `1.0f` when `s8 < 1.0` and `0.0f` when `s8 >= 1.0`.
#[test]
fn a_mesh_uniform_vgpr_compare_scales_output_via_src_scc_on_metal() {
    let words: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E1A_0280, // v_mov_b32 v13, 0.0
        0xBE89_03F0, // s_mov_b32 s9, 0.5
        0x7DA8_0290, // v_cmpx_gt_u32 16, v1 (exec = v1 < 16)
        0xBF88_0009, // s_cbranch_execz +9
        0xD504_000C, 0x0000_1208, // v_sub_f32_e64 v12, s8, s9
        0x1018_18F4, // v_mul_f32 v12, 2.0, v12
        0x2018_1880, // v_max_f32 v12, 0.0, v12
        0xD404_0016, 0x0002_18F2, // v_cmp_gt_f32 s[22:23], 1.0, v12
        0x8796_7E16, // s_and_b64 s[22:23], s[22:23], exec
        0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
        0x7E1A_0214, // v_mov_b32 v13, s20
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1B02, // v_mul_f32 v2, v2, v13
        0x1006_1B03, // v_mul_f32 v3, v3, v13
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constant in slot 0 -> s8.
    let (ms, ps) = (translate_with(HwStage::Vs, words, &meta), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh-uniform-vgpr") else {
        panic!("{:?}", t.shaders);
    };
    for (s8, expect_red) in [
        (0.25f32, true),  // max(0, -0.5) = 0.0 < 1.0
        (0.75f32, true),  // max(0,  0.5) = 0.5 < 1.0
        (1.00f32, false), // max(0,  1.0) = 1.0 >= 1.0
        (1.50f32, false), // max(0,  2.0) = 2.0 >= 1.0
    ] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8.to_bits()]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = if expect_red { [255, 128, 128, 255] } else { [0, 0, 0, 0] };
        let got = pixels(&t, &color);
        assert!(got.iter().all(|p| *p == want), "s8={s8}: expected {want:?}, got {:?}", got[0]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// Mesh `s_andn2_b64` + `s_mov_b32 ..., src_scc` under a disjunctive EXEC
/// (`exec = (v1 < 16) & (!(v1 > 2) | !bit0(s8))`): `uniform_with_exec` proves the mask equals
/// `s8 < 0.0` on every active lane via `Bools::agrees_on` regardless of `bit0(s8)`. Verifies all
/// four combinations of `(sign(s8), bit0(s8))` on real Metal GPU hardware.
#[test]
fn a_mesh_uniform_mask_under_disjunctive_exec_branches_cleanly_on_metal() {
    let words: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E18_0280, // v_mov_b32 v12, 0.0
        0x7DA8_0290, // v_cmpx_gt_u32 16, v1 (exec = v1 < 16)
        0xBF0D_8008, // s_bitcmp1_b32 s8, 0 (uniform bit0)
        0x8598_80C1, // s_cselect_b64 s[24:25], -1, 0
        0x7D82_0282, // v_cmp_lt_u32 vcc, 2, v1 (per-lane: v1 > 2; lanes 0..2 stay active)
        0x87EA_186A, // s_and_b64 vcc, vcc, s[24:25]
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc (disjunctive EXEC)
        0xBF88_0007, // s_cbranch_execz +7
        0xD401_006A, 0x0001_0008, // v_cmp_lt_f32 vcc, s8, 0.0 (uniform)
        0x8A96_6A7E, // s_andn2_b64 s[22:23], exec, vcc (SCC = 1 iff s8 >= 0.0)
        0xBE94_03FD, // s_mov_b32 s20, src_scc
        0xBF01_8014, // s_cmp_lg_i32 s20, 0
        0xBF84_0001, // s_cbranch_scc0 +1
        0x7E18_02F2, // v_mov_b32 v12, 1.0
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1902, // v_mul_f32 v2, v2, v12
        0x1006_1903, // v_mul_f32 v3, v3, v12
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constant in slot 0 -> s8.
    let (ms, ps) = (translate_with(HwStage::Vs, words, &meta), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh-disj-exec") else {
        panic!("{:?}", t.shaders);
    };
    for (bits, expect_red) in [
        (0x3F80_0000u32, true),  // +1.0f, bit0 = 0
        (0x3F80_0001u32, true),  // +1.0f+ulp, bit0 = 1
        (0xBF80_0000u32, false), // -1.0f, bit0 = 0
        (0xBF80_0001u32, false), // -1.0f-ulp, bit0 = 1
    ] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[bits]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = if expect_red { [255, 128, 128, 255] } else { [0, 0, 0, 0] };
        let got = pixels(&t, &color);
        assert!(got.iter().all(|p| *p == want), "s8=0x{bits:08x}: expected {want:?}, got {:?}", got[0]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// Mesh program spilling `src_scc` (`Operand::Const(253)`) to a VGPR lane with `v_writelane_b32`
/// and reading it back via `v_readlane_b32` on both a single path (`st.restored`) and a two-path
/// diamond (`spill_slot` phi joining `src_scc` with `s20 = 1`): verifies exact boolean output
/// across all four `(bit0(s8), bit1(s8))` inputs on real Metal GPU hardware.
#[test]
fn a_mesh_program_restores_spilled_src_scc_on_metal() {
    let words: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E18_0280, // v_mov_b32 v12, 0.0
        0xBE94_0381, // s_mov_b32 s20, 1
        // Single-path spill/restore of bit 2 into s21 (must survive clobbering SCC).
        0xBF0D_8208, // s_bitcmp1_b32 s8, 2
        0xD761_000E, 0x0001_06FD, // v_writelane_b32 v14, src_scc, 3
        // Two-path diamond spilling `bit 1` (via `src_scc`) on arm A and `s20 = 1` on arm B.
        0xBF0D_8008, // s_bitcmp1_b32 s8, 0
        0xBF85_0004, // s_cbranch_scc1 +4
        0xBF0D_8108, // s_bitcmp1_b32 s8, 1
        0xD761_000E, 0x0001_08FD, // v_writelane_b32 v14, src_scc, 4
        0xBF82_0002, // s_branch +2
        0xD761_000E, 0x0001_0814, // v_writelane_b32 v14, s20, 4
        0xD760_0015, 0x0001_070E, // v_readlane_b32 s21, v14, 3 (bit 2)
        0xD760_0016, 0x0001_090E, // v_readlane_b32 s22, v14, 4 (bit 0 | bit 1)
        0x8716_1516, // s_and_b32 s22, s22, s21 (1 iff bit2 && (bit0 || bit1))
        0xBF01_8016, // s_cmp_lg_i32 s22, 0
        0xBF84_0001, // s_cbranch_scc0 +1
        0x7E18_02F2, // v_mov_b32 v12, 1.0
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1902, // v_mul_f32 v2, v2, v12
        0x1006_1903, // v_mul_f32 v3, v3, v12
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constant in slot 0 -> s8.
    let (ms, ps) = (translate_with(HwStage::Vs, words, &meta), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh-spill-scc") else {
        panic!("{:?}", t.shaders);
    };
    for (s8, expect_red) in [
        (0b011u32, false), // bit2 = 0 -> false
        (0b100u32, false), // bit2 = 1, bit0|bit1 = 0 -> false
        (0b101u32, true),  // bit2 = 1, arm B (s20 = 1) -> true
        (0b110u32, true),  // bit2 = 1, arm A (bit1 = 1 via src_scc) -> true
    ] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = if expect_red { [255, 128, 128, 255] } else { [0, 0, 0, 0] };
        let got = pixels(&t, &color);
        assert!(got.iter().all(|p| *p == want), "s8={s8:#b}: expected {want:?}, got {:?}", got[0]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}


/// Mesh uniform mask phi joining `s_cselect_b64 vcc, -1, 0` (arm A, when `s8` bit 0 is 0) and
/// `s_mov_b64 vcc, -1` (arm B, when `s8` bit 0 is 1) at an acyclic wave-uniform diamond before
/// `s_and_b64 s[22:23], vcc, exec; s_mul_i32 s20, 1.0, src_scc` (the `07d71b5447491335` idiom):
/// `s20` evaluates to `0.0` only when both bits 0 and 1 of `s8` are clear, and `1.0` otherwise.
#[test]
fn a_mesh_uniform_mask_phi_scales_output_on_metal() {
    let words: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E1A_0280, // v_mov_b32 v13, 0.0
        0x7DA8_0290, // v_cmpx_gt_u32 16, v1 (exec = v1 < 16)
        0xBF88_0009, // s_cbranch_execz +9
        0xBF0D_8008, // s_bitcmp1_b32 s8, 0
        0xBF85_0003, // s_cbranch_scc1 +3
        0xBF0D_8108, // s_bitcmp1_b32 s8, 1
        0x85EA_80C1, // s_cselect_b64 vcc, -1, 0
        0xBF82_0001, // s_branch +1
        0xBEEA_04C1, // s_mov_b64 vcc, -1
        0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
        0x9314_FDF2, // s_mul_i32 s20, 1.0, src_scc
        0x7E1A_0214, // v_mov_b32 v13, s20
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1B02, // v_mul_f32 v2, v2, v13
        0x1006_1B03, // v_mul_f32 v3, v3, v13
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constant in slot 0 -> s8.
    let (ms, ps) = (translate_with(HwStage::Vs, words, &meta), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh-uniform-phi") else {
        panic!("{:?}", t.shaders);
    };
    for (s8, expect_red) in [
        (0b00u32, false), // arm A: bit 1 = 0 -> vcc = 0
        (0b01u32, true),  // arm B: vcc = -1
        (0b10u32, true),  // arm A: bit 1 = 1 -> vcc = -1
        (0b11u32, true),  // arm B: vcc = -1
    ] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[s8]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = if expect_red { [255, 128, 128, 255] } else { [0, 0, 0, 0] };
        let got = pixels(&t, &color);
        assert!(got.iter().all(|p| *p == want), "s8={s8:#b}: expected {want:?}, got {:?}", got[0]);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}


/// Mesh program joining an earlier uniform phi `P` (arm A: `s8`, arm B: `s8 ^ 0x3F80_0001`, chosen
/// by bit 0 of `s8`) with a double-swapped copy of `P` through a lane mask on a divergent arm
/// (`Lower::copy_leaf`, #13): verifies on real Metal GPU hardware that all four `(arm, scale)`
/// combinations produce the exact value of `P` across lanes from both edges.
#[test]
fn a_mesh_join_of_swapped_copies_of_an_earlier_phi_preserves_value_on_metal() {
    let words: &[u32] = &[
        0xBEFE_0481, // s_mov_b64 exec, 1
        0x2C0A_0A87, // v_lshrrev_b32 v5, 7, v5
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0xBE95_03F2, // s_mov_b32 s21, 1.0
        // Earlier uniform diamond: P = (s8 & 1) == 0 ? s8 : (s8 ^ 0x3F80_0001) in s20.
        0xBF0D_8008, // s_bitcmp1_b32 s8, 0
        0xBF85_0002, // s_cbranch_scc1 +2
        0xBE94_0308, // s_mov_b32 s20, s8
        0xBF82_0002, // s_branch +2
        0x8914_FF08, 0x3F80_0001, // s_xor_b32 s20, s8, 0x3F80_0001
        // Divergent arm swaps s[20:21] through lane mask s[22:23] and back, then rejoins P.
        0xD4C2_0016, 0x0002_0280, // v_cmp_eq_u32 s[22:23], 0, v1 (mask 1)
        0xD4C4_0018, 0x0002_0282, // v_cmp_gt_u32 s[24:25], 2, v1 (lanes 0..1 take arm, lane 2 skips)
        0xBE9A_2418, // s_and_saveexec_b64 s[26:27], s[24:25]
        0xBF88_0006, // s_cbranch_execz +6
        0x8996_1416, // s_xor_b64 s[22:23], s[22:23], s[20:21]
        0x8994_1416, // s_xor_b64 s[20:21], s[22:23], s[20:21]
        0x8996_1416, // s_xor_b64 s[22:23], s[22:23], s[20:21]
        0x8994_1614, // s_xor_b64 s[20:21], s[20:21], s[22:23]
        0x8996_1614, // s_xor_b64 s[22:23], s[20:21], s[22:23]
        0x8994_1614, // s_xor_b64 s[20:21], s[20:21], s[22:23]
        0x88FE_1A7E, // s_or_b64 exec, exec, s[26:27]
        // Scale all 3 triangle vertices (lanes 0, 1 from swapped arm; lane 2 from skip edge) by s20.
        0x7E18_0214, // v_mov_b32 v12, s20
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x1004_1902, // v_mul_f32 v2, v2, v12
        0x1006_1903, // v_mul_f32 v3, v3, v12
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0x7E0E_02FF, 0x0020_0400, // v_mov_b32 v7, 0x200400 (corners 0, 1, 2)
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constant in slot 0 -> s8.
    let (ms, ps) = (translate_with(HwStage::Vs, words, &meta), translate(HwStage::Ps, RED));
    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh-copy-leaf-phi") else {
        panic!("{:?}", t.shaders);
    };
    for (bits, expect_red) in [
        (0x0000_0000u32, false), // arm A -> 0.0f
        (0x3F80_0000u32, true),  // arm A -> 1.0f
        (0x0000_0001u32, true),  // arm B -> 0x0000_0001 ^ 0x3F80_0001 = 1.0f
        (0x3F80_0001u32, false), // arm B -> 0x3F80_0001 ^ 0x3F80_0001 = 0.0f
    ] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.set_graphics_root_constants(0, &[bits]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = if expect_red { [255, 128, 128, 255] } else { [0, 0, 0, 0] };
        let got = pixels(&t, &color);
        assert!(
            got.iter().all(|p| *p == want),
            "s8=0x{bits:08x}: expected {want:?}, got {:?}",
            got[0]
        );
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}
