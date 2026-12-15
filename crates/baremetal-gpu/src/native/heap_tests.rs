//! Guessed graphics shaders that take descriptors from the resource heap themselves (an SGPR the
//! translator infers as a `ResourceHeap` base, not a table): hand-assembled GFX10 drawn on Metal,
//! with the title's heap bound for the vertex, mesh and pixel stages; and a compute program with
//! no heap record whose user SGPR the translator infers as the heap (`native::infer_heaps`).

use super::addr_tests::title;
use crate::native::list::{NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use std::rc::Rc;
use baremetal_backend::resources::*;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use baremetal_shader::native::HwStage;

fn translate(stage: HwStage, words: &[u32]) -> HostShader {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
    shaders::translate(&c).unwrap()
}

/// A title resource heap of two 1x1 RGBA8 textures: entry 0 red, entry 1 green. A shader that
/// reads entry 1 sees green; one that read entry 0 (or nothing) would not. Entry 2 is left for a
/// test's own view.
struct Heap {
    heap: Rc<NativeHeap<Metal>>,
    _records: Vec<u32>,
}

impl Heap {
    fn new(t: &Title<Metal>) -> Heap {
        Self::sized(t, 3)
    }

    /// The same with `count` entries (those after the first two are empty).
    fn sized(t: &Title<Metal>, count: usize) -> Heap {
        let records = vec![0u32; 8 * count];
        let start = records.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, count).unwrap();
        for (i, texel) in [[255, 0, 0, 255], [0, 255, 0, 255]].into_iter().enumerate() {
            let tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1)).unwrap();
            t.host.backend.upload_texture(&tex, 0, 0, &texel, 4, 0);
            let key = 0x4EA9_0000 + i;
            t.host.register_texture(key, &tex);
            // DXGI_FORMAT_R8G8B8A8_UNORM, TEXTURE2D, one mip.
            let mut srv = [0u32; 10];
            (srv[0], srv[1], srv[5]) = (28, 4, 1);
            let slot = start + 32 * i as u64;
            crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, slot);
            assert!(t.host.mirror(slot).unwrap());
        }
        Heap { heap, _records: records }
    }
}

/// Draws `vs` and `ps` as a guessed pipeline into an 8x8 RGBA8 target cleared to black, with the
/// heap bound and `record` issuing the draw; the target's pixels.
fn draw(
    t: &mut Title<Metal>,
    heap: &Heap,
    vs: &HostShader,
    ps: &HostShader,
    record: impl FnOnce(&mut NativeList<Metal>),
) -> Vec<[u8; 4]> {
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(vs, Some(ps), &state, "heap") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.clear_render_target(&color, [0.0; 4]);
    list.set_heaps(Some(&heap.heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    record(&mut list);
    super::run(&t.host, &[&list]);
    let mut p = [0; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut p, 8 * 4, 0);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    p.chunks(4).map(|c| c.try_into().unwrap()).collect()
}

/// A vertex shader whose vertices 0-2 are the corners of a triangle covering the target.
const COVER: &[u32] = &[
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// A pixel input the vertex shader does not write, added to it (`translate_extra`) with another
/// parameter's values, beside a `HALF` of the same index: the pair converts, the input gets the
/// copied values and the `HALF` keeps its own. The vertex shader exports param1 and param3 as
/// packed halves (0.25 and 0.5: `HALF2`, `HALF6`) and param2 as 1.0; `TEXCOORD6` is written with
/// param2's values. The pixel shader writes attr6.x (flat) to red and blue, and attr3.x's low half
/// to green. Before, the converter refused the pair (`TEXCOORD6` was taken for written), and the
/// copy then overwrote `HALF6` with `HALF2` (green 64).
#[test]
fn an_extra_parameter_beside_a_half_of_its_index_links_with_its_own_values() {
    let mut vs_words = COVER.to_vec();
    let at = vs_words.iter().position(|&w| w == 0xF800_08CF).unwrap(); // before exp pos0
    vs_words.splice(
        at..at,
        [
            0x7E0A_02F0, // v_mov_b32 v5, 0.5
            0x7E0E_02FF,
            0x3E80_0000, // v_mov_b32 v7, 0.25
            0x5E10_0B05, // v_cvt_pkrtz_f16_f32 v8, v5, v5
            0x5E12_0F07, // v_cvt_pkrtz_f16_f32 v9, v7, v7
            0x1018_0D06, // v_mul_f32 v12, v6, v6 (1.0)
            // param3 first: a copy made at param1's export would be the last write to `HALF6`.
            0xF800_0231,
            0x0000_0008, // exp param3 v8
            0xF800_0211,
            0x0000_0009, // exp param1 v9
            0xF800_0221,
            0x0000_000C, // exp param2 v12
        ],
    );
    let ps_words = [
        0xC80E_1802, // v_interp_mov_f32 v3, p0, attr6.x
        0xD742_0002,
        0x0202_0003, // v_interp_p1ll_f16 v2, v0, attr3.x
        0xD75A_0004,
        0x040A_0203, // v_interp_p2_f16 v4, v1, attr3.x, v2
        0x7E08_1704, // v_cvt_f32_f16 v4, v4
        0xF800_180F,
        0x0303_0403, // exp mrt0 v3, v4, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = vs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &meta).unwrap();
    let mut copy = [0; 32];
    copy[6] = 3; // TEXCOORD2 + 1
    let vs = shaders::translate_extra(&c, false, 1 << 6, copy, None).unwrap();
    let ps = translate(HwStage::Ps, &ps_words);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let pixels = draw(&mut t, &heap, &vs, &ps, |l| {
        l.draw_instanced(3, 1, 0, 0).unwrap()
    });
    assert!(
        pixels.iter().all(|p| *p == [255, 128, 255, 255]),
        "{pixels:?}"
    );
}

/// A pixel shader that loads the image descriptor at heap entry 1 (byte 0x20 from the heap base in
/// s2, high half 0) and writes its texel (0, 0).
const PS_HEAP: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101, 0xFA00_0020, // s_load_dwordx8 s[4:11], s[2:3], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0001_0000, // image_load v[0:3], v[0:1], s[4:11] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF800_180F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
    0xBF81_0000, // s_endpgm
];

/// Follow the image handle back through the translated raw load to the exact draw constant.
#[test]
fn a_texture_index_loaded_from_a_table_srv_keeps_its_source() {
    use crate::native::list::{Binding, StageTextureIndex};

    let mut code = vec![
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0303, 0xFA00_0AC0, // s_load_dwordx4 s[12:15], s[6:7], 2752
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x870A_C404, // s_and_b32 s10, s4, -4
        0xF420_0406, 0x1400_0018, // s_buffer_load_dword s16, s[12:15], s10 offset:24
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8F10_8510, // s_lshl_b32 s16, s16, 5
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0101, 0x2000_0000, // s_load_dwordx8 s[4:11], s[2:3], s16
    ];
    code.extend_from_slice(&PS_HEAP[3..]);
    use baremetal_shader::native::{NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    let param = |root, user_data, slot| RootParam {
        root, user_data, slot, sgprs: 1, table_offset_dwords: 0, base_register: 0,
    };
    let program = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![
            param(RootType::ResourceHeap, 2, 252),
            param(RootType::Constants, 4, 0),
            param(RootType::Table, 6, 1),
        ],
        used: vec![UsedResource {
            kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 688,
            lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 1,
        }],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    use baremetal_shader::{Container, emit, io, ir, resource, structure};
    let mut metadata = [0; 0x10];
    metadata[12] = 0x40;
    let data = emit::graphics::container(HwStage::Ps, &program.code, &metadata).unwrap();
    let container = Container::parse(&data).unwrap();
    let ir = ir::build(&program.code, program.wave64, program.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &program.layout, program.stage, Some(&structured)).unwrap();
    let raised = io::raise(&ir, &program).unwrap();
    let ps = emit::emit_with(&container, &program, &ir, &structured, &raised, &resources, shaders::options()).unwrap();
    assert_eq!(
        Binding::of(&ps).texture_indices,
        [StageTextureIndex { base_view: None, stride: 0, wide: false, table: 1, entry: 86, constants: 0, dword: 0, mask: !3, byte_offset: 24 }],
    );
}

/// The texture indices found in a pixel shader whose table 1 entry 7 (in `s[12:15]`) and table 2
/// entry 20 (in `s[16:19]`) are loaded before `offset` computes `s21`, the byte offset of a heap
/// index in entry 20 that it then samples through.
fn texture_indices_at(offset: &[u32]) -> Vec<crate::native::list::StageTextureIndex> {
    texture_indices_with(offset, &[])
}

/// As [`texture_indices_at`], with `after_shift` between the index's shift to a descriptor offset
/// and the descriptor load.
fn texture_indices_with(offset: &[u32], after_shift: &[u32]) -> Vec<crate::native::list::StageTextureIndex> {
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0302, 0xFA00_00E0, // s_load_dwordx4 s[12:15], s[4:5], 224 (entry 7)
        0xF408_0403, 0xFA00_0280, // s_load_dwordx4 s[16:19], s[6:7], 640 (entry 20)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    code.extend_from_slice(offset);
    code.extend_from_slice(&[
        0xF420_0548, 0x2A00_0000, // s_buffer_load_dword s21, s[16:19], s21
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8F15_8515, // s_lshl_b32 s21, s21, 5
    ]);
    code.extend_from_slice(after_shift);
    code.extend_from_slice(&[
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0101, 0x2A00_0000, // s_load_dwordx8 s[4:11], s[2:3], s21
    ]);
    code.extend_from_slice(&PS_HEAP[3..]);
    use baremetal_shader::native::{NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    let param = |root, user_data, slot| RootParam {
        root, user_data, slot, sgprs: 1, table_offset_dwords: 0, base_register: 0,
    };
    let used = |table_offset_dwords, user_data, slot| UsedResource {
        kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0, dwords: 4,
        user_data, slot,
    };
    let program = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![
            param(RootType::ResourceHeap, 2, 252),
            param(RootType::Table, 4, 1),
            param(RootType::Table, 6, 2),
        ],
        used: vec![used(56, 4, 1), used(160, 6, 2)],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    use baremetal_shader::{Container, emit, io, ir, resource, structure};
    let mut metadata = [0; 0x10];
    metadata[12] = 0x40;
    let data = emit::graphics::container(HwStage::Ps, &program.code, &metadata).unwrap();
    let container = Container::parse(&data).unwrap();
    let ir = ir::build(&program.code, program.wave64, program.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &program.layout, program.stage, Some(&structured)).unwrap();
    let raised = io::raise(&ir, &program).unwrap();
    let ps = emit::emit_with(&container, &program, &ir, &structured, &raised, &resources, shaders::options()).unwrap();
    crate::native::list::Binding::of(&ps).texture_indices
}

/// A texture index read from a raw table SRV at an offset that is a dword of another raw table
/// view (a character's per-figure block offset, #230) keeps both views as its source.
#[test]
fn a_texture_index_at_an_offset_from_another_table_view_keeps_its_source() {
    use crate::native::list::StageTextureIndex;
    let found = texture_indices_at(&[
        0xF420_0506, 0xFA00_001C, // s_buffer_load_dword s20, s[12:15], 28
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8714_C414, // s_and_b32 s20, s20, -4
        0x8015_8814, // s_add_u32 s21, s20, 8
    ]);
    assert_eq!(
        found,
        [StageTextureIndex {
            base_view: Some((1, 7)), stride: 0, wide: true, table: 2, entry: 20, constants: 0, dword: 7, mask: !3, byte_offset: 8,
        }],
    );
}

/// An offset that also adds a material slot times 16 bytes keeps that stride, so every slot's
/// index can be prepared (#230).
#[test]
fn a_texture_index_past_a_material_slot_keeps_the_slot_stride() {
    use crate::native::list::StageTextureIndex;
    let found = texture_indices_at(&[
        0xF420_0506, 0xFA00_001C, // s_buffer_load_dword s20, s[12:15], 28
        0xF420_0586, 0xFA00_0020, // s_buffer_load_dword s22, s[12:15], 32 (the slot)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8714_C414, // s_and_b32 s20, s20, -4
        0x8F16_8416, // s_lshl_b32 s22, s22, 4
        0x8015_8814, // s_add_u32 s21, s20, 8
        0x8015_1615, // s_add_u32 s21, s21, s22
    ]);
    assert_eq!(
        found,
        [StageTextureIndex {
            base_view: Some((1, 7)), stride: 16, wide: true, table: 2, entry: 20, constants: 0, dword: 7, mask: !3, byte_offset: 8,
        }],
    );
}

/// A material slot computed on two paths that merge (a phi of `slot << 4` on both) still gives
/// the slot stride, here or-ed with the index's place in the slot (#230).
#[test]
fn a_material_slot_from_two_paths_keeps_the_slot_stride() {
    use crate::native::list::StageTextureIndex;
    let found = texture_indices_at(&[
        0xF420_0506, 0xFA00_001C, // s_buffer_load_dword s20, s[12:15], 28
        0xF420_0586, 0xFA00_0020, // s_buffer_load_dword s22, s[12:15], 32 (one slot)
        0xF420_05C6, 0xFA00_0024, // s_buffer_load_dword s23, s[12:15], 36 (another slot)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8F16_8416, // s_lshl_b32 s22, s22, 4
        0xBF07_8017, // s_cmp_lg_u32 s23, 0
        0xBF84_0001, // s_cbranch_scc0 1
        0x8F16_8417, // s_lshl_b32 s22, s23, 4
        0x8816_8416, // s_or_b32 s22, s22, 4
        0x8015_FF14, 0x0000_0790, // s_add_u32 s21, s20, 0x790
        0x8015_1615, // s_add_u32 s21, s21, s22
    ]);
    assert_eq!(
        found,
        [StageTextureIndex {
            base_view: Some((1, 7)), stride: 16, wide: true, table: 2, entry: 20, constants: 0, dword: 7, mask: u32::MAX, byte_offset: 0x794,
        }],
    );
}

/// A descriptor offset a lane picks between (the index's, or a fallback that is not a loaded
/// word) still gives the loaded index its source (#230).
#[test]
fn a_texture_index_picked_after_its_shift_keeps_its_source() {
    use crate::native::list::StageTextureIndex;
    let found = texture_indices_with(
        &[
            0xF420_0506, 0xFA00_001C, // s_buffer_load_dword s20, s[12:15], 28
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x8015_8814, // s_add_u32 s21, s20, 8
        ],
        &[
            0xBF07_8014, // s_cmp_lg_u32 s20, 0
            0x8515_8015, // s_cselect_b32 s21, s21, 0
        ],
    );
    assert_eq!(
        found,
        [StageTextureIndex {
            base_view: Some((1, 7)), stride: 0, wide: true, table: 2, entry: 20, constants: 0, dword: 7, mask: u32::MAX, byte_offset: 8,
        }],
    );
}

/// A pixel shader indexing the heap itself is not refused, and reads the entry it names.
#[test]
fn a_pixel_shader_loads_a_texture_by_heap_index() {
    let (vs, ps) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, PS_HEAP));
    assert!(ps.heap && !vs.heap);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let pixels = draw(&mut t, &heap, &vs, &ps, |l| l.draw_instanced(3, 1, 0, 0).unwrap());
    assert!(pixels.iter().all(|p| *p == [0, 255, 0, 255]), "{pixels:?}");
}

/// A pixel shader that stores 1.0 in every channel of texel (0, 0) of the image at heap entry 2
/// (byte 0x40 from the heap base in s2) and exports no colour.
const PS_STORE: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101, 0xFA00_0040, // s_load_dwordx8 s[4:11], s[2:3], 0x40
    0x7E00_02F2, // v_mov_b32 v0, 1.0
    0x7E02_02F2, // v_mov_b32 v1, 1.0
    0x7E04_02F2, // v_mov_b32 v2, 1.0
    0x7E06_02F2, // v_mov_b32 v3, 1.0
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF020_1F08, 0x0001_0004, // image_store v[0:3], v[4:5], s[4:11] dmask:0xf dim:2D unorm
    0xF800_1890, 0x0000_0000, // exp null, off, off, off, off done vm
    0xBF81_0000, // s_endpgm
];

/// A title draws with no render target at all when its pixel shader only writes through
/// unordered access views: the lighting rasterizes its light volumes so, into the per-tile light
/// masks every lit pixel then reads. Such a draw runs, in a pass without attachments over its
/// viewport; dropped, the masks stay empty and no local light reaches the scene. Without a
/// viewport nothing says where to draw: that one is skipped, and what follows it still runs.
#[test]
fn a_draw_with_no_render_target_runs_and_writes_through_its_unordered_view() {
    let (vs, ps) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, PS_STORE));
    assert!(ps.heap);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 1, 1);
    desc.unordered_access = true;
    let written = t.host.texture(&desc).unwrap();
    t.host.backend.upload_texture(&written, 0, 0, &[0, 0, 0, 0], 4, 0);
    let key = 0x4EA9_0002;
    t.host.register_texture(key, &written);
    // DXGI_FORMAT_R8G8B8A8_UNORM, TEXTURE2D, mip 0.
    let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &uav, slot);
    assert!(t.host.mirror(slot).unwrap());
    let state = Graphics::guess_base().for_draw(vec![], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "no target") else {
        panic!("{:?}", t.shaders);
    };
    let texel = |t: &Title<Metal>| {
        let mut p = [0u8; 4];
        t.host.backend.read_texture(&written, 0, 0, &mut p, 4, 0);
        p
    };
    let dropped = t.host.no_targets();
    let draw = |t: &Title<Metal>, viewport: Option<Viewport>| {
        let mut list = NativeList::default();
        list.set_render_targets(&[], None);
        list.set_viewport(viewport);
        list.set_heaps(Some(&heap.heap), None);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
    };
    draw(&t, None);
    assert_eq!(texel(&t), [0; 4], "no viewport: nowhere to draw");
    // The lighting's grid of screen tiles: 27 by 15.
    draw(&t, Some(Viewport { x: 0.0, y: 0.0, width: 27.0, height: 15.0, min_depth: 0.0, max_depth: 1.0 }));
    assert_eq!(texel(&t), [255; 4], "the pixel shader ran and stored through its view");
    assert_eq!(t.host.no_targets(), dropped, "neither draw was dropped by the host");
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

/// A pixel shader that ORs 16 into texel (1, 1, 5) of the 3D R32_UINT image at heap entry 2
/// (byte 0x40 from the heap base in s2) and exports no colour: the lighting's light-volume draw
/// ORs each light's bit into its 27x15x192 cluster grid so, with no render target (#54).
const PS_ATOMIC_3D: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101, 0xFA00_0040, // s_load_dwordx8 s[4:11], s[2:3], 0x40
    0x7E00_0281, // v_mov_b32 v0, 1
    0x7E02_0281, // v_mov_b32 v1, 1
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7E08_0290, // v_mov_b32 v4, 16
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF064_1110, 0x0001_0400, // image_atomic_or v4, v[0:2], s[4:11] dmask:0x1 dim:3D unorm
    0xF800_1890, 0x0000_0000, // exp null, off, off, off, off done vm
    0xBF81_0000, // s_endpgm
];

/// The light-volume draw's write: a draw with no render target whose pixel shader ORs a bit into
/// a 3D R32_UINT texture through an unordered view of all its depth. The bit lands in the texel
/// and slice the shader names, and nowhere else. Made without Metal's `ShaderAtomic` usage, the
/// texture took the OR at slice 0 whatever slice the shader named (a store reached the slice), so
/// the lighting's cluster grid kept only its reset slice and no local light reached a room (#54).
#[test]
fn a_targetless_draw_ors_into_a_3d_unordered_view() {
    let (vs, ps) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, PS_ATOMIC_3D));
    assert!(ps.heap);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let (w, h, d) = (27usize, 15usize, 192usize);
    let mut desc = TextureDesc::d2(Format::R32Uint, w, h);
    desc.dim = TexDim::D3;
    desc.depth_or_layers = d;
    desc.unordered_access = true;
    let grid = t.host.texture(&desc).unwrap();
    t.host.backend.upload_texture(&grid, 0, 0, &vec![0u8; w * h * d * 4], w * 4, w * h * 4);
    let key = 0x4EA9_0002;
    t.host.register_texture(key, &grid);
    // DXGI_FORMAT_R32_UINT, D3D12_UAV_DIMENSION_TEXTURE3D, mip 0, first W slice 0, all of them.
    let uav = [42u32, 8, 0, 0, u32::MAX, 0, 0, 0, 0, 0];
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &uav, slot);
    assert!(t.host.mirror(slot).unwrap());
    let state = Graphics::guess_base().for_draw(vec![], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "no target") else {
        panic!("{:?}", t.shaders);
    };
    let mut list = NativeList::default();
    list.set_render_targets(&[], None);
    list.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 27.0, height: 15.0, min_depth: 0.0, max_depth: 1.0 }));
    list.set_heaps(Some(&heap.heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.draw_instanced(3, 7, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let mut out = vec![0u8; w * h * d * 4];
    t.host.backend.read_texture(&grid, 0, 0, &mut out, w * 4, w * h * 4);
    let texels: Vec<u32> = out.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let set: Vec<(usize, u32)> = texels.iter().copied().enumerate().filter(|&(_, v)| v != 0).collect();
    assert_eq!(set, [((5 * h + 1) * w + 1, 16)], "only texel (1, 1, 5) holds the bit");
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn a_pixel_shader_reads_the_heap_entry_after_masking_the_address_carry() {
    // Address entry 1 explicitly, then run the same image load and export as PS_HEAP.
    let mut words = vec![
        0x8002_A002, // s_add_u32 s2, s2, 32
        0x8203_8080, // s_addc_u32 s3, 0, 0
        0x8703_FF03, 0xff, // s_and_b32 s3, s3, 0xff
        0xF40C_0101, 0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], 0
    ];
    words.extend_from_slice(&PS_HEAP[3..]);
    let ps = translate(HwStage::Ps, &words);
    assert!(ps.heap);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let vs = translate(HwStage::Vs, COVER);
    let pixels = draw(&mut t, &heap, &vs, &ps, |l| l.draw_instanced(3, 1, 0, 0).unwrap());
    assert!(pixels.iter().all(|p| *p == [0, 255, 0, 255]), "{pixels:?}");
}

/// Loads the image descriptor at heap entry 1 (heap base in `base`, high half 0) into s[12:19] and
/// its texel (0, 0) into v[12:15], then scales the position in v2, v3 by its green channel: 1.0
/// for entry 1, 0.0 (no area, nothing drawn) for entry 0 or an unbound heap.
fn scaled_by_heap(base: u8) -> Vec<u32> {
    let b = u32::from(base);
    vec![
        0xBE80_0380 | (b + 1) << 16, // s_mov_b32 s[base+1], 0
        0xF40C_0300 | b >> 1, 0xFA00_0020, // s_load_dwordx8 s[12:19], s[base:base+1], 0x20
        0x7E10_0280, // v_mov_b32 v8, 0
        0x7E12_0280, // v_mov_b32 v9, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0003_0C08, // image_load v[12:15], v[8:9], s[12:19] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x1004_050D, // v_mul_f32 v2, v13, v2
        0x1006_070D, // v_mul_f32 v3, v13, v3
    ]
}

/// `words` with `scaled_by_heap(base)` before its `v_mov_b32 v4, 0` (after the corners).
fn with_heap_scale(words: &[u32], base: u8) -> Vec<u32> {
    let mut words = words.to_vec();
    let at = words.iter().position(|&w| w == 0x7E08_0280).unwrap();
    words.splice(at..at, scaled_by_heap(base));
    words
}

/// Writes (1.0, 0.5, 0.5, 1.0) to mrt0.
const RED: &[u32] = &[
    0x7E00_02F2, // v_mov_b32 v0, 1.0
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
    0xBF81_0000, // s_endpgm
];

/// A vertex shader indexing the heap itself (base in s2) reads the entry it names.
#[test]
fn a_vertex_shader_loads_a_texture_by_heap_index() {
    let vs = translate(HwStage::Vs, &with_heap_scale(COVER, 2));
    let ps = translate(HwStage::Ps, RED);
    assert!(vs.heap && vs.stage == HwStage::Vs);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let pixels = draw(&mut t, &heap, &vs, &ps, |l| l.draw_instanced(3, 1, 0, 0).unwrap());
    assert!(pixels.iter().all(|p| *p == [255, 128, 128, 255]), "{pixels:?}");
}

/// A mesh shader indexing the heap itself (base in s10, user data 2 of a mesh program) reads the
/// entry it names: the heap is bound for the mesh stage.
#[test]
fn a_mesh_shader_loads_a_texture_by_heap_index() {
    let ms = translate(HwStage::Vs, &with_heap_scale(super::mesh_tests::TRIANGLE, 10));
    let ps = translate(HwStage::Ps, RED);
    assert!(ms.heap && ms.stage == HwStage::Ms);
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let pixels = draw(&mut t, &heap, &ms, &ps, |l| l.dispatch_mesh(1, 1, 1).unwrap());
    assert!(pixels.iter().all(|p| *p == [255, 128, 128, 255]), "{pixels:?}");
}

/// Forgetting a texture retains its heap entries for work that may still read them.
/// Re-registration refreshes them; final release clears them and prevents stale remirroring.
#[test]
fn a_released_texture_leaves_the_heap() {
    use crate::native::host::{NativeHost, mirror_tests::Recording};
    let h = NativeHost::new(Recording::default());
    let records = [0u32; 16];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 2).unwrap();
    let (red, green) = (0x4EA9_0000, 0x4EA9_0001);
    for (i, key) in [red, green].into_iter().enumerate() {
        h.register_texture(key, &Rc::new(i + 1));
        crate::descriptor::create_srv(std::ptr::null(), key as _, std::ptr::null(), start + 32 * i as u64);
        assert!(h.mirror(start + 32 * i as u64).unwrap());
    }
    h.forget_resource(red);
    assert!(!h.knows(red));
    assert_eq!(h.cleared(), 0, "forgetting retains entries for work in flight");
    assert!(heap.shows_texture(red) && heap.shows_texture(green));
    assert_eq!(heap.heap.borrow()[&0], (1, u32::MAX), "the backend retains the old view");
    assert!(heap.mirrored.borrow().contains_key(&0), "forgetting preserves the old stamp");
    h.register_texture(red, &Rc::new(3));
    assert!(h.mirror(start).unwrap(), "the resource version invalidates the retained stamp");
    assert_eq!(heap.heap.borrow()[&0], (3, u32::MAX));
    h.release_resource(green);
    assert_eq!(h.cleared(), 1);
    assert!(!h.knows(green) && h.knows(red));
    assert_eq!(heap.heap.borrow()[&1], (0, 0));
    assert!(heap.mirrored.borrow().contains_key(&1), "its old record is not mirrored again");
    assert!(!heap.shows_texture(green) && heap.shows_texture(red));
    h.release_resource(green);
    assert_eq!(h.cleared(), 1, "releasing again clears nothing");
    h.register_texture(green, &Rc::new(4));
    assert!(!heap.mirrored.borrow().contains_key(&1));
    assert!(h.mirror(start + 32).unwrap());
    assert_eq!(heap.heap.borrow()[&1], (4, u32::MAX));
}

/// A compute program of the title's shape: a raw UAV in the table at user data 4, and the
/// resource heap's base in s6, which no metadata record names. It loads the image descriptor at
/// heap entry 1 and stores its texel's green channel (1.0; 0.0 for entry 0) through the UAV.
const CS_HEAP: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF40C_0400, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[0:1], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// A compute program that indexes the heap through an undeclared user SGPR is translated with
/// that SGPR as the heap, is not refused, and reads the entry it names.
#[test]
fn a_compute_shader_loads_a_texture_by_heap_index() {
    // A raw UAV (kind 3) in a table (root type 3) at user data 4, slot 0.
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0x3F80_0000, super::addr_tests::CANARY]);
}

/// The descriptor trace reads that program's own metadata (#15). Its view from the heap at the
/// fixed index 1 sets `heap` but leaves its reads bounded: `heap` alone doesn't make the heap's
/// entries undetermined, and entry 1 is needed. The program also reads view addresses, at
/// entries its metadata doesn't place, so the other entries are undetermined for that reason
/// only; without it, they are needed by nothing else.
#[test]
fn a_view_taken_from_the_heap_at_a_fixed_index_is_needed_and_leaves_its_reads_bounded() {
    use crate::native::descriptor_trace::{Past, Submission, capture, heap_reads, past_bound};
    use crate::native::list::{Binding, StageHeapElem};
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let cs = shaders::translate(&crate::pipeline::test_compute_container(CS_HEAP, &[uav], 7)).unwrap();
    let binding = Binding::of(&cs);
    assert!(cs.heap && binding.view_addresses && !binding.heap_access.unbounded, "{:?}", binding.heap_access);
    assert!(
        binding.heap_access.bounded.iter().any(|e| matches!(e, StageHeapElem::Fixed { index: 1, .. })),
        "{:?}",
        binding.heap_access
    );
    // Entries 1 and 2 attempted past another table's bound: 1 is the view's, 2 nothing's.
    let counted = |binding: &Binding| {
        capture(|| {
            past_bound(0x1000, 2, &[1, 2]);
            heap_reads(Some(0x1000), Some(binding));
            drop(Submission);
        })
        .past
    };
    assert_eq!(counted(&binding), Past { tables: 1, entries: 2, attempts: 2, unneeded: 0, undetermined: 1, as_data: 1 });
    let bounded = Binding { view_addresses: false, ..binding.clone() };
    assert_eq!(counted(&bounded), Past { tables: 1, entries: 2, attempts: 2, unneeded: 1, undetermined: 0, as_data: 0 });
}

/// A compute program whose lane 0 subtracts 3 from the first dword of the raw UAV in its table
/// (`buffer_atomic_sub` with `glc`) and stores the value it returns, the old one, in the second.
const CS_ATOMIC_SUB: &[u32] = &[
    0x7DA4_0080, // v_cmpx_eq_u32 0, v0
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0x7E04_0283, // v_mov_b32 v2, 3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE0CC_4000, 0x8003_0200, // buffer_atomic_sub v2, off, s[12:15], 0 glc
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0004, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0 offset:4
    0xBF81_0000, // s_endpgm
];

/// `buffer_atomic_sub` has no DXIL operation; it runs as an add of the negated data, which leaves
/// the same dword and returns the same old value, wrapping below zero as the console does.
#[test]
fn a_buffer_atomic_sub_leaves_the_difference_and_returns_the_old_value() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_ATOMIC_SUB, &[uav], 7);
    let cs = shaders::translate(&c).expect("buffer_atomic_sub translates");
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "atomic sub") else { panic!("{:?}", t.shaders) };
    for (before, after) in [(10u32, 7u32), (1, u32::MAX - 1)] {
        f.put(0x2_0000, &[before]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 2);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(f.get(0x2_0000, 2), [after, before], "{before} - 3");
    }
}

/// A compute program of our own with a raw UAV in the table at user data 4: it loads the dword at
/// byte `at` of the view, swaps it for one more if it still holds what was loaded
/// (`buffer_atomic_cmpswap`, which returns what the dword held), and stores what it loaded at byte
/// 0 and what the swap returned at byte 4. The title's counted appends loop on that pair until
/// the swap returns what was loaded.
fn cs_load_then_swap(at: u32) -> Vec<u32> {
    vec![
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0x7E08_02FF, at, // v_mov_b32 v4, at
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000, 0x8003_0104, // buffer_load_dword v1, v4, s[12:15], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A0C_0281, // v_add_nc_u32 v6, 1, v1
        0x7E0E_0301, // v_mov_b32 v7, v1
        0xE0C4_5000, 0x8003_0604, // buffer_atomic_cmpswap v[6:7], v4, s[12:15], 0 offen glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_0000, 0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0
        0xE070_0004, 0x8003_0600, // buffer_store_dword v6, off, s[12:15], 4
        0xBF81_0000, // s_endpgm
    ]
}

/// A load and a compare-and-swap of the same dword of a view agree on what it holds, inside the
/// view and past its end: a swap that returned something else than the load read would keep a
/// retry loop going for good (the GPU never finishes that command buffer). Guess: past the end of
/// a view the console reads 0 and its atomics write nothing and return 0, as its loads and stores
/// do.
#[test]
fn a_swap_agrees_with_a_load_of_the_same_dword_inside_a_view_and_past_its_end() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    // Byte 0x10 is in the view (256 bytes), byte 0x110 is title memory after it.
    for (at, held, loaded, after) in [(0x10u32, 41u32, 41u32, 42u32), (0x110, 77, 0, 77)] {
        let c = crate::pipeline::test_compute_container(&cs_load_then_swap(at), &[uav], 7);
        let cs = shaders::translate(&c).unwrap();
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "swap") else { panic!("{:?}", t.shaders) };
        f.put(0x2_0000, &[0u32, 0]);
        f.put(0x2_0000 + at as usize, &[held]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 2);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let out = f.get(0x2_0000, 2);
        assert_eq!(out, [loaded, loaded], "byte {at:#x}: what the load read, what the swap returned");
        assert_eq!(f.get(0x2_0000 + at as usize, 1), [after], "byte {at:#x}: the dword after the swap");
    }
}

/// A compute program of our own, of the shape of the title's counted appends: every lane adds one
/// to the dword at byte 16 of the raw UAV in the table at user data 4, by loading it and swapping
/// it for one more until the swap returns what was loaded. A lane leaves the loop once the count
/// or its own tries pass 60 (the title's leave at a full count; the tries are there so that a
/// swap that never agrees with the load ends the test instead of hanging the GPU), and stores
/// its tries at byte 64 + 4 x lane.
const CS_APPEND: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0x7E08_0290, // v_mov_b32 v4, 16
        0x7E12_0280, // v_mov_b32 v9, 0
        0xBE90_037E, // s_mov_b32 s16, exec_lo
        0xBE91_0380, // s_mov_b32 s17, 0
        0xBE92_037E, // s_mov_b32 s18, exec_lo
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000, 0x8003_0104, // buffer_load_dword v1, v4, s[12:15], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x2814_1301, // v_max_u32 v10, v1, v9
        0x7DA2_14BC, // v_cmpx_lt_u32 exec_lo, 60, v10
        0x8811_7E11, // s_or_b32 s17, s17, exec_lo
        0x8A10_7E10, // s_andn2_b32 s16, s16, exec_lo
        0xBF84_000A, // s_cbranch_scc0 exit
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A0C_0281, // v_add_nc_u32 v6, 1, v1
        0x7E0E_0301, // v_mov_b32 v7, v1
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0xE0C4_5000, 0x8003_0604, // buffer_atomic_cmpswap v[6:7], v4, s[12:15], 0 offen glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7D24_0D01, // v_cmpx_eq_i32 exec_lo, v1, v6
        0xBE90_4710, // s_andn2_wrexec_b32 s16, s16
        0xBF85_FFEE, // s_cbranch_scc1 loop
        0xBEFE_0312, // s_mov_b32 exec_lo, s18
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xE070_1040, 0x8003_0905, // buffer_store_dword v9, v5, s[12:15], 0 offen offset:0x40
        0xBF81_0000, // s_endpgm
];

/// Lanes that append to one count at once all get in: each try, the lane whose swap finds what it
/// loaded wins and the others load again. The count is the lanes, and no lane runs out of tries.
#[test]
fn lanes_that_swap_one_count_at_once_all_append() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_APPEND, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "append") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.put(0x2_0000, &[0u32; 64]);
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let tries = f.get(0x2_0000 + 64, 32);
    assert_eq!(f.get(0x2_0000 + 16, 1), [32], "the count; tries a lane: {tries:?}");
    assert!(tries.iter().all(|n| (1..=32).contains(n)), "{tries:?}");
}

/// [`CS_APPEND`] in 64-lane waves, as the title's is: lane `i` appends to the count at dword
/// `i & 7`, and stores its tries at byte 256 + 4 x lane.
const CS_APPEND_64: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0x3608_0087, // v_and_b32 v4, 7, v0
    0x3408_0882, // v_lshlrev_b32 v4, 2, v4
    0x7E12_0280, // v_mov_b32 v9, 0
    0xBE90_047E, // s_mov_b64 s[16:17], exec
    0xBE92_0480, // s_mov_b64 s[18:19], 0
    0xBE94_047E, // s_mov_b64 s[20:21], exec
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE030_1000, 0x8003_0104, // buffer_load_dword v1, v4, s[12:15], 0 offen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x2814_1301, // v_max_u32 v10, v1, v9
    0x7DA2_14BC, // v_cmpx_lt_u32 exec, 60, v10
    0x8892_7E12, // s_or_b64 s[18:19], s[18:19], exec
    0x8A90_7E10, // s_andn2_b64 s[16:17], s[16:17], exec
    0xBF84_000A, // s_cbranch_scc0 exit
    0xBEFE_0410, // s_mov_b64 exec, s[16:17]
    0x4A0C_0281, // v_add_nc_u32 v6, 1, v1
    0x7E0E_0301, // v_mov_b32 v7, v1
    0x4A12_1281, // v_add_nc_u32 v9, 1, v9
    0xE0C4_5000, 0x8003_0604, // buffer_atomic_cmpswap v[6:7], v4, s[12:15], 0 offen glc
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7D24_0D01, // v_cmpx_eq_i32 exec, v1, v6
    0xBE90_3A10, // s_andn2_wrexec_b64 s[16:17], s[16:17]
    0xBF85_FFEE, // s_cbranch_scc1 loop
    0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    0x340A_0082, // v_lshlrev_b32 v5, 2, v0
    0xE070_1100, 0x8003_0905, // buffer_store_dword v9, v5, s[12:15], 0 offen offset:0x100
    0xBF81_0000, // s_endpgm
];

/// The same in the title's shape: 256 lanes a group in 64-lane waves, which the host runs as
/// eight waves of 32. Each of the eight counts is appended to by 32 lanes, eight from each
/// console wave.
#[test]
fn lanes_of_split_waves_that_swap_counts_at_once_all_append() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container_of(CS_APPEND_64, &[uav], 7, 256, true);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    // Entry 2: a raw buffer UAV of 512 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 512, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "append 64") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.put(0x2_0000, &[0u32; 512]);
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let tries = f.get(0x2_0000 + 256, 256);
    assert_eq!(f.get(0x2_0000, 8), [32; 8], "the counts; tries a lane: {tries:?}");
    assert!(tries.iter().all(|n| (1..=32).contains(n)), "{tries:?}");
}

/// A compute program that takes its output buffer from the resource heap itself (entry 2, by
/// the heap's base in s6): no table names that entry. It stores the green channel of entry 1's
/// texel (1.0) at bytes 0 and 8.
const CS_HEAP_BUFFER: &[u32] = &[
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF408_0300, 0xFA00_0040, // s_load_dwordx4 s[12:15], s[0:1], 0x40
    0xF40C_0400, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[0:1], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0
    0xE070_0008, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 8
    0xBF81_0000, // s_endpgm
];

/// A compute program that takes a buffer view from the resource heap itself reads the heap's
/// view-stride table (the translator's root SRV 255) before the entry: it runs, where its
/// dispatch used to be dropped ("root parameter 255 was never set"). While the entry holds no
/// buffer view the table holds 0 there and the program reads the host's null view (nothing is
/// stored); once the title writes one, the mirrored write brings the table's dword up to date
/// and the stores land.
#[test]
fn a_compute_shader_stores_through_a_buffer_view_it_takes_from_the_heap() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP_BUFFER, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap && cs.root_srvs == [baremetal_shader::emit::VIEW_STRIDES]);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap buffer") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let run = |t: &Title<Metal>| {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 3)
    };
    let canary = super::addr_tests::CANARY;
    // Entry 2 is empty: stride 0, so the null view.
    assert_eq!(run(&t), [canary; 3]);
    assert_eq!((t.host.unset_roots(), t.host.failed()), (0, 0), "the dispatch ran");
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    assert_eq!(run(&t), [0x3F80_0000, canary, 0x3F80_0000]);
    assert_eq!((t.host.unset_roots(), t.host.unmapped(), t.host.failed()), (0, 0, 0));
}

/// #264 review: the title zeroes a heap record with plain stores (no device call). The record is
/// in a bound table and a view was mirrored there, so the next submission mirrors it: its
/// view-stride dword goes to 0 and the shader reads the null view, not the old buffer.
#[test]
fn a_heap_record_the_title_zeroes_with_plain_stores_reads_the_null_view_at_the_next_dispatch() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP_BUFFER, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap buffer") else { panic!("{:?}", t.shaders) };
    let canary = super::addr_tests::CANARY;
    let run = |t: &Title<Metal>| {
        f.put(0x2_0000, &[canary; 3]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 3)
    };
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let stored = [0x3F80_0000, canary, 0x3F80_0000];
    assert_eq!(run(&t), stored);
    // The title zeroes entry 2's record with plain stores.
    // SAFETY: entry 2's 32 bytes inside `heap._records`, which the heap's records are.
    unsafe { std::ptr::write_bytes(slot as *mut u8, 0, 32) };
    assert!(crate::descriptor::view(slot).is_none(), "an empty record");
    // Seen at the dispatch: the stride is 0 and the stores go to the null view.
    assert_eq!(run(&t), [canary; 3], "the zeroed record's old view");
    assert!(!heap.heap.mirrored.borrow().contains_key(&2), "nothing mirrored there any more");
    assert_eq!(run(&t), [canary; 3], "a second dispatch");
    // A view written there again with plain stores is mirrored again.
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert_eq!(run(&t), stored, "a view written there again");
    assert_eq!((t.host.unset_roots(), t.host.unmapped(), t.host.failed()), (0, 0, 0));
}

/// A compute program that stores 1.0 at bytes 0 and 8 of the raw buffer UAV its table (user
/// data 4) names first.
const CS_TABLE_STORE: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0x7E08_02F2, // v_mov_b32 v4, 1.0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_0000, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0
    0xE070_0008, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0 offset:8
    0xBF81_0000, // s_endpgm
];

/// #14: a null buffer UAV (no resource) written over a table entry that showed a buffer drops the
/// program's stores, as the console's NUM_RECORDS 0 does: nothing lands in the buffer the entry
/// showed before, nor in the host's null view.
#[test]
fn stores_through_a_null_buffer_uav_in_a_table_are_dropped() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_TABLE_STORE, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "table store") else { panic!("{:?}", t.shaders) };
    let canary = super::addr_tests::CANARY;
    let run = |t: &Title<Metal>| {
        f.put(0x2_0000, &[canary; 3]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 3)
    };
    // A raw UAV of 64 dwords of a buffer at `VA_A`.
    let key = 0x57D_0014;
    t.host.register_buffer(key, super::addr_tests::VA_A, 256);
    let mut desc = [0u32; 10];
    (desc[1], desc[4], desc[8]) = (1, 64, 1);
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &desc, start);
    assert!(t.host.mirror(start).unwrap());
    assert_eq!(run(&t), [0x3F80_0000, canary, 0x3F80_0000]);
    // The title writes a null UAV (no resource, the same description) over it.
    crate::descriptor::create_uav(std::ptr::null(), std::ptr::null(), std::ptr::null(), &desc, start);
    // Its result is `tests::a_null_buffer_uav_replaces_the_view_the_slot_held`'s; here, the stores.
    let _ = t.host.mirror(start);
    assert_eq!(run(&t), [canary; 3], "no store in the buffer the entry showed before");
    let null = t.host.null_view().unwrap();
    // SAFETY: the null view's buffer is at least a page; nothing else writes it during the test.
    let words = unsafe { std::slice::from_raw_parts(null.ptr().cast::<u32>(), 4) };
    assert_eq!(words, [0; 4], "no store in the null view either");
    assert_eq!((t.host.unset_roots(), t.host.unmapped(), t.host.failed()), (0, 0, 0));
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    drop(records);
}

/// A compute program asking a writable image for its size: a table at user data 4 holds the raw
/// output UAV (dwords 0-3) and a texture UAV (dwords 8-15), as the title's metadata declares them.
/// `image_get_resinfo` at level 0 (v0) returns width and height, which go to the output's dwords 0
/// and 1, and the height the descriptor's own bits hold (less 1) goes to dword 2; the program also
/// stores to the image, as the title's programs that query it do.
const CS_UAV_SIZE: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_0280, // v_mov_b32 v7, 0
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_0280, // v_mov_b32 v9, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF038_1308, 0x0004_0200, // image_get_resinfo v[2:3], v0, s[16:23] dmask:0x3 dim:2D unorm
    0xF020_1F08, 0x0004_0600, // image_store v[6:9], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0
    0xE070_0004, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0 offset:4
    // Its height read from the descriptor's own bits (dword 2 bits 14-29: height - 1).
    0x9018_8E12, // s_lshr_b32 s24, s18, 14
    0x8718_FF18, 0x0000_3FFF, // s_and_b32 s24, s24, 0x3fff
    0x7E08_0218, // v_mov_b32 v4, s24
    0xE070_0008, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0 offset:8
    0xBF81_0000, // s_endpgm
];

/// The size a program reads of a writable image is its own (16x8 here), not 0: a writable view has
/// one level, so the query is of level 0. (Under Wine, D3DMetal answered the query with no level
/// at all with 0, and the title's sun-shadow min/max program then lit or shadowed whole 16x16
/// tiles: halfwave50/VIctory-macOS-halfwave50 0f3ed38.)
#[test]
fn a_size_query_of_a_writable_image_reads_its_size() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    // The texture UAV (kind 3) in the same table (root type 3), 8 dwords from its start, 8 dwords.
    let mut image = [0u8; 32];
    image[0] = 0x41;
    image[4..6].copy_from_slice(&[3, 3]);
    image[8] = 8;
    image[16] = 1;
    image[20..23].copy_from_slice(&[8, 4, 1]);
    let c = crate::pipeline::test_compute_container(CS_UAV_SIZE, &[uav, image], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    // Entry 0: a raw buffer UAV of 64 dwords at `VA_A`; entry 1: a 16x8 RGBA8 texture UAV.
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 8);
    desc.unordered_access = true;
    let tex = t.host.texture(&desc).unwrap();
    let key = 0x4EA9_0100;
    t.host.register_texture(key, &tex);
    // DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_UAV_DIMENSION_TEXTURE2D, mip 0.
    let mut uav_desc = [0u32; 10];
    (uav_desc[0], uav_desc[1]) = (28, 4);
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &uav_desc, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "uav size") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(f.get(0x2_0000, 3), [16, 8, 7], "width, height and height - 1 from the descriptor");
    drop(records);
}

/// [`CS_NULL_TEST`] with no image instruction: the descriptor is only read as data, so its words
/// come from the heap's view addresses.
const CS_NULL_TEST_DATA: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBF00_8011, // s_cmp_eq_i32 s17, 0
    0x8518_8180, // s_cselect_b32 s24, 0, 1
    0x7E08_0218, // v_mov_b32 v4, s24
    0xE070_0000, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// The null test of [`an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor`] on a
/// descriptor read only as data (the view-address table): a 5x8 view is no null descriptor, an
/// entry never written is one.
#[test]
fn a_null_test_of_view_addresses_tells_a_view_from_an_empty_entry() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_NULL_TEST_DATA, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "null test data") else { panic!("{:?}", t.shaders) };
    let test = |t: &Title<Metal>| {
        f.put(0x2_0000, &[super::addr_tests::CANARY]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 1)
    };
    assert_eq!(test(&t), [0], "an entry never written");
    // A 5x8 RGBA8 texture placed at 0x12000 (its view's size fields come from these words).
    let tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 5, 8)).unwrap();
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, 5, 8, 1 | 1 << 16, 1);
    t.host.register_texture(crate::native::textures::placed_key(0x12000, &resource), &tex);
    let mut srv = [0u32; 16];
    (srv[0], srv[1], srv[5], srv[10]) = (28, 4, 1, 0x12000);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &srv, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    assert_eq!(test(&t), [1], "a view");
    drop(records);
}

/// The size query of the texture at table entry 1 (`image_get_resinfo`), width and height stored.
const CS_SIZE: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF038_1308, 0x0004_0200, // image_get_resinfo v[2:3], v0, s[16:23] dmask:0x3 dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0
    0xE070_0004, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0 offset:4
    0xBF81_0000, // s_endpgm
];

/// What the host reports as the size of a texture entry no view was ever written to (the heap's
/// zeroed entry, as also left by a released or evicted texture), and of one a view of no resource
/// (D3D12's null descriptor) was written to over a texture's view: 0 by 0, the size the null-test
/// rule of `Lower::descriptor_data` takes for a null view. The view of no resource used to leave
/// the entry as it was, showing the texture's size.
#[test]
fn a_texture_entry_never_written_or_null_has_size_0() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let mut image = [0u8; 32];
    image[0] = 0x41;
    image[4..6].copy_from_slice(&[0, 3]);
    image[8] = 8;
    image[16] = 1;
    image[20..23].copy_from_slice(&[8, 4, 1]);
    let c = crate::pipeline::test_compute_container(CS_SIZE, &[uav, image], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    let canary = super::addr_tests::CANARY;
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "null size") else { panic!("{:?}", t.shaders) };
    let size = |t: &Title<Metal>| {
        f.put(0x2_0000, &[canary; 2]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 2)
    };
    assert_eq!(size(&t), [0, 0], "an entry never written");
    // A 5x8 texture's view there, then a view of no resource (D3D12's null descriptor).
    let tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 5, 8)).unwrap();
    let key = 0x4EA9_0300;
    t.host.register_texture(key, &tex);
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    assert_eq!(size(&t), [5, 8], "a view");
    crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    assert_eq!(size(&t), [0, 0], "a view of no resource");
    drop(records);
}

/// `buffer_store_format_xyzw` and `buffer_load_format_xyzw` with `idxen` through a 16-byte
/// structured writable buffer view, an `R32G32B32A32_UINT` typed writable buffer view, an
/// `R32G32B32A32_FLOAT` view, an `R32_UINT` view, and an `R8G8B8A8_UNORM` view write and read back
/// through the same heap entry that `buffer_store_dwordx4` writes (`#255`).
#[test]
fn formatted_buffer_stores_and_loads_through_structured_and_typed_uavs() {
    use crate::native::list::Binding;
    // Table at s4: entry 0 (dwords 0..4) is the tested UAV, entry 1 (dwords 4..8) is a raw output UAV.
    // Lane 0 stores `[v1..v4]` to element 1 of entry 0 with `buffer_store_format_xyzw ... idxen`,
    // loads element 1 back with `buffer_load_format_xyzw ... idxen` into `v[6:9]`, and writes
    // `[v6..v9, s14 (num_records)]` to entry 1 via `buffer_store_dwordx4` + `buffer_store_dword`.
    const CS_FMT_STORE: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0281, // v_mov_b32 v0, 1 (element index 1)
        0xE038_0800, 0x8004_0100, // buffer_load_dwordx4 v[1:4], off, s[16:19], 0 offset:2048
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE01C_2000, 0x8003_0100, // buffer_store_format_xyzw v[1:4], v0, s[12:15], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE00C_2000, 0x8003_0600, // buffer_load_format_xyzw v[6:9], v0, s[12:15], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
        0x7E14_020E, // v_mov_b32 v10, s14 (getDimensions)
        0xE070_0010, 0x8004_0A00, // buffer_store_dword v10, off, s[16:19], 0 offset:16
        0xBF81_0000, // s_endpgm
    ];
    // Raw `buffer_store_dwordx4` through the same entry 0 descriptor (`gpuVA` in word[0]).
    const CS_RAW_STORE: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_0800, 0x8004_0100, // buffer_load_dwordx4 v[1:4], off, s[16:19], 0 offset:2048
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_0020, 0x8003_0100, // buffer_store_dwordx4 v[1:4], off, s[12:15], 0 offset:32
        0xBF81_0000, // s_endpgm
    ];

    let mut uav0 = [0u8; 32];
    uav0[0] = 0x41;
    uav0[4..6].copy_from_slice(&[3, 3]);
    uav0[16] = 1;
    uav0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav1 = uav0;
    uav1[8] = 8; // +8 dwords = +32 bytes (entry 1)
    let c_fmt = crate::pipeline::test_compute_container(CS_FMT_STORE, &[uav0, uav1], 7);
    let cs_fmt = shaders::translate(&c_fmt).unwrap();
    let c_raw = crate::pipeline::test_compute_container(CS_RAW_STORE, &[uav0, uav1], 7);
    let cs_raw = shaders::translate(&c_raw).unwrap();
    let mut img_uav = uav1;
    img_uav[20..23].copy_from_slice(&[8, 4, 1]);
    let c_img = crate::pipeline::test_compute_container(CS_UAV_SIZE, &[uav0, img_uav], 7);
    let cs_img = shaders::translate(&c_img).unwrap();
    let [fmt, raw, img] = [&cs_fmt, &cs_raw, &cs_img].map(Binding::of);
    assert!(fmt.typed_buffers, "bufferLoad/bufferStore marks TypedBuffer use");
    assert!(!raw.typed_buffers, "rawBufferLoad/rawBufferStore does not mark TypedBuffer use");
    assert!(!img.typed_buffers, "Texture2D getDimensions does not mark TypedBuffer use");
    assert!(raw.buffer_only);
    assert!(!fmt.buffer_only, "typed buffers can use Metal texture views");
    assert!(!img.buffer_only, "a texture read keeps full scope");
    let unrecognized = HostShader { dxil: Vec::new(), ..cs_raw.clone() };
    assert!(!Binding::of(&unrecognized).buffer_only);
    // The converter's switch for unaligned typed views (`baremetal_backend::dxil`, read by `Msc`)
    // sees the same typed buffer use as the host's binding.
    for (cs, binding) in [(&cs_fmt, fmt), (&cs_raw, raw), (&cs_img, img)] {
        assert_eq!(
            baremetal_backend::dxil::dxil_uses_typed_buffers(&cs.dxil),
            binding.typed_buffers
        );
    }
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 20];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 20).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1; // BUFFER

    // Entry 1: raw output/input UAV of 1024 dwords (4096 B) at `VA_A + 0x1000`.
    let mut raw_out = [0u32; 16];
    (raw_out[1], raw_out[4], raw_out[8]) = (1, 1024, 1);
    [raw_out[10], raw_out[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &raw_out, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());

    // Entry 19 (past the 16-entry default table check): an unbound 16-byte structured UAV must
    // never materialize a Metal texture view.
    let mut unbound_struct = [0u32; 16];
    (unbound_struct[1], unbound_struct[4], unbound_struct[5]) = (1, 8, 16);
    [unbound_struct[10], unbound_struct[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x2000);
    crate::descriptor::create_placed_uav(
        std::ptr::null_mut(),
        &resource,
        &unbound_struct,
        start + 19 * 32,
    );
    assert!(t.host.mirror(start + 19 * 32).unwrap());
    assert_eq!(t.host.typed_views(), 0, "mirror() makes no Metal texture_buffer views");

    let Pipe::Compute(pso_fmt) = t.compute_pipe(&cs_fmt, "fmt store") else {
        panic!("{:?}", t.shaders)
    };
    let Pipe::Compute(pso_raw) = t.compute_pipe(&cs_raw, "raw store") else {
        panic!("{:?}", t.shaders)
    };

    let bits = [0x0000_0001u32, 0xDEAD_BEEF, 0x7F80_0001, 0x3F80_0000];
    for (idx, (label, fmt, stride)) in [
        ("structured 16B", 0u32, 16u32),
        ("R32G32B32A32_UINT", 3, 0),
        ("R32G32B32A32_FLOAT", 2, 0),
    ]
    .into_iter()
    .enumerate()
    {
        f.put(0x2_0000, &[0u32; 16]);
        f.put(0x2_1000, &[0u32; 8]);
        f.put(0x2_1800, &bits);
        let mut view = [0u32; 16];
        (view[0], view[1], view[4], view[5]) = (fmt, 1, 8, stride);
        [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
        assert!(t.host.mirror(start).unwrap());
        let views_before = t.host.typed_views();
        assert!(heap.typed_pending.borrow().contains(0));

        // Running `pso_raw` first must not materialize `texture_buffer` views.
        let mut l_raw = NativeList::default();
        l_raw.set_heaps(Some(&heap), None);
        l_raw.set_compute_pipeline(&pso_raw);
        l_raw.set_compute_root_table(0, &heap, 0);
        l_raw.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l_raw]);
        assert_eq!(
            t.host.typed_views(),
            views_before,
            "{label}: raw shader leaves typed_pending unmaterialized"
        );
        assert!(heap.typed_pending.borrow().contains(0));

        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso_fmt);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(
            t.host.typed_views(),
            views_before + 1,
            "{label}: formatted shader materializes only the bound candidate (case {idx})"
        );
        assert_eq!(
            t.host.live_typed_views(),
            1,
            "{label}: overwriting slot 0 drops its previous view so only 1 stays live"
        );
        assert!(!heap.typed_pending.borrow().contains(0));
        assert!(
            heap.typed_pending.borrow().contains(19),
            "{label}: unbound structured UAV outside the table stays unmaterialized"
        );
        assert_eq!(f.get(0x2_0000, 4), [0; 4], "{label}: element 0 untouched");
        assert_eq!(f.get(0x2_0010, 4), bits, "{label}: element 1 written by buffer_store_format_xyzw");
        assert_eq!(f.get(0x2_0020, 4), bits, "{label}: element 2 written by buffer_store_dwordx4");
        assert_eq!(
            f.get(0x2_1000, 5),
            [bits[0], bits[1], bits[2], bits[3], 8],
            "{label}: buffer_load_format_xyzw + getDimensions"
        );
    }

    // A placed buffer with an R32_UINT UAV was bound to a formatted xyzw store in a world trace
    // (#255). Only the first component fits the format. A dword store still writes all four.
    f.put(0x2_0000, &[0u32; 24]);
    f.put(0x2_1000, &[0u32; 8]);
    let uint_in = [bits[1], bits[0], bits[2], bits[3]];
    f.put(0x2_1800, &uint_in);
    let mut view_uint = [0u32; 16];
    (view_uint[0], view_uint[1], view_uint[2], view_uint[4]) = (42, 1, 4, 16);
    [view_uint[10], view_uint[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_uint, start);
    assert!(t.host.mirror(start).unwrap());

    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    l.set_compute_pipeline(&pso_raw);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0010, 4), [0, uint_in[0], 0, 0], "R32_UINT formatted store");
    assert_eq!(f.get(0x2_0030, 4), uint_in, "R32_UINT dword store");
    let uint_out = f.get(0x2_1000, 5);
    assert_eq!((uint_out[0], uint_out[4]), (uint_in[0], 16), "R32_UINT readback and dimensions");

    // A view that starts 1, 2 or 3 elements into a 16-byte unit (the room's R32 views at +4, +8
    // and +12 bytes): the texture buffer starts at the unit and the entry carries the element
    // offset, which the shader adds, so element 1 is the view's, not the unit's.
    for first in 1..4u32 {
        f.put(0x2_0000, &[0u32; 24]);
        f.put(0x2_1000, &[0u32; 8]);
        let mut view_off = [0u32; 16];
        (view_off[0], view_off[1], view_off[2], view_off[4]) = (42, 1, first, 16);
        [view_off[10], view_off[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_off, start);
        assert!(t.host.mirror(start).unwrap());
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso_fmt);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let mut want = [0u32; 8];
        want[first as usize + 1] = uint_in[0];
        assert_eq!(f.get(0x2_0000, 8), want, "view at +{} bytes: element 1 stored", first * 4);
        let out = f.get(0x2_1000, 5);
        // The size (`num_records`) is the view's 16 elements, not the texture buffer's width,
        // which holds the skipped ones too (16 + `first`): the translator reads a typed view's
        // record count from the view addresses on this host (#203).
        assert_eq!((out[0], out[4]), (uint_in[0], 16), "view at +{} bytes: readback and dimensions", first * 4);
    }

    // Format-converting typed UAVs: `R8G8B8A8_UNORM` (28) and `R16G16B16A16_FLOAT` (10).
    f.put(0x2_0000, &[0u32; 16]);
    f.put(0x2_1000, &[0u32; 8]);
    let unorm_in = [0.0f32, 1.0, 1.0, 0.0].map(f32::to_bits);
    f.put(0x2_1800, &unorm_in);
    let mut view_unorm = [0u32; 16];
    (view_unorm[0], view_unorm[1], view_unorm[4]) = (28, 1, 8);
    [view_unorm[10], view_unorm[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_unorm, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0, 0x00FF_FF00], "R8G8B8A8_UNORM packed texel 1");
    assert_eq!(
        f.get(0x2_1000, 5),
        [unorm_in[0], unorm_in[1], unorm_in[2], unorm_in[3], 8],
        "R8G8B8A8_UNORM readback + getDimensions"
    );

    f.put(0x2_0000, &[0u32; 16]);
    f.put(0x2_1000, &[0u32; 8]);
    let f16_in = [1.0f32, -2.0, 0.5, 4.0].map(f32::to_bits);
    f.put(0x2_1800, &f16_in);
    let mut view_f16 = [0u32; 16];
    (view_f16[0], view_f16[1], view_f16[4]) = (10, 1, 8);
    [view_f16[10], view_f16[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_f16, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(
        f.get(0x2_0000, 4),
        [0, 0, 0xC000_3C00, 0x4400_3800],
        "R16G16B16A16_FLOAT packed texel 1"
    );
    assert_eq!(
        f.get(0x2_1000, 5),
        [f16_in[0], f16_in[1], f16_in[2], f16_in[3], 8],
        "R16G16B16A16_FLOAT readback + getDimensions"
    );

    f.put(0x2_0000, &[0u32; 16]);
    f.put(0x2_1000, &[0u32; 8]);
    let u16_in = [0x0000_0012u32, 0x0000_3456, 0x0000_789A, 0x0000_BCDE];
    f.put(0x2_1800, &u16_in);
    let mut view_u16 = [0u32; 16];
    (view_u16[0], view_u16[1], view_u16[4]) = (12, 1, 8);
    [view_u16[10], view_u16[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_u16, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(
        f.get(0x2_0000, 4),
        [0, 0, 0x3456_0012, 0xBCDE_789A],
        "R16G16B16A16_UINT packed texel 1"
    );
    assert_eq!(
        f.get(0x2_1000, 5),
        [u16_in[0], u16_in[1], u16_in[2], u16_in[3], 8],
        "R16G16B16A16_UINT readback + getDimensions"
    );

    // 1-channel signed 32-bit integer `R32_SINT` (43 -> `R32Uint`) and 2-channel `R16G16_SNORM` (37).
    f.put(0x2_0000, &[0u32; 16]);
    f.put(0x2_1000, &[0u32; 8]);
    f.put(0x2_1800, &[0xDEAD_BEEFu32, 0x1111_2222, 0x3333_4444, 0x5555_6666]);
    let mut view_i32 = [0u32; 16];
    (view_i32[0], view_i32[1], view_i32[4]) = (43, 1, 8);
    [view_i32[10], view_i32[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_i32, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 3), [0, 0xDEAD_BEEF, 0], "R32_SINT single-channel texel 1");
    let i32_out = f.get(0x2_1000, 5);
    assert_eq!((i32_out[0], i32_out[4]), (0xDEAD_BEEF, 8), "R32_SINT negative i32 + getDimensions");

    f.put(0x2_0000, &[0u32; 16]);
    f.put(0x2_1000, &[0u32; 8]);
    let snorm_in = [-1.0f32, 1.0, 0.5, -0.5].map(f32::to_bits);
    f.put(0x2_1800, &snorm_in);
    let mut view_snorm = [0u32; 16];
    (view_snorm[0], view_snorm[1], view_snorm[4]) = (37, 1, 8);
    [view_snorm[10], view_snorm[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_snorm, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 3), [0, 0x7FFF_8001, 0], "R16G16_SNORM packed [-1.0, 1.0] texel 1");
    let snorm_out = f.get(0x2_1000, 5);
    assert_eq!(
        (snorm_out[0], snorm_out[1], snorm_out[4]),
        ((-1.0f32).to_bits(), 1.0f32.to_bits(), 8),
        "R16G16_SNORM readback + getDimensions"
    );
    assert_eq!(t.host.typed_views(), 12, "one promotion per tested typed descriptor");
    assert_eq!(t.host.live_typed_views(), 1, "only 1 entry holds a typed view at the end");

    // A typed view over a committed buffer (host memory no pool holds) is made over the host's
    // wrap of that buffer ([`NativeHost::resolve`]), at the right offset into it.
    let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
    // SAFETY: non-zero size; freed below, after the GPU is done with it.
    let mem = unsafe { std::alloc::alloc_zeroed(layout) };
    let at = mem as u64 + 0x100;
    t.host.register_own_buffer(0xC0FFEE, mem as u64, layout.size() as u64);
    f.put(0x2_1000, &[0u32; 8]);
    f.put(0x2_1800, &bits);
    let mut view_own = [0u32; 16];
    (view_own[0], view_own[1], view_own[4]) = (3, 1, 8);
    [view_own[10], view_own[11]] = super::addr_tests::halves(at);
    let views_before_committed = t.host.typed_views();
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view_own, start);
    assert!(t.host.mirror(start).unwrap());
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_fmt);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.host.typed_views(), views_before_committed + 1, "promoted over the committed buffer");
    assert_eq!(t.host.unmapped(), 0);
    // SAFETY: inside the allocation; read after the run waited for the GPU.
    let own = unsafe { std::slice::from_raw_parts(at as *const u32, 8) };
    assert_eq!((&own[..4], &own[4..8]), (&[0; 4][..], &bits[..]), "texel 1 in committed memory");
    assert_eq!(f.get(0x2_1000, 5), [bits[0], bits[1], bits[2], bits[3], 8], "committed: readback");
    t.host.release_resource(0xC0FFEE);
    // SAFETY: allocated above with this layout; the GPU is idle.
    unsafe { std::alloc::dealloc(mem, layout) };
    drop(records);
}

/// If `Binding`'s DXIL scan ever missed a `TypedBuffer` operation (`typed_buffers == false` on
/// purpose), `NativeHost::mirror` wrote `[gpu, 0, size]` (`textureViewID == 0`), so both SRV and
/// UAV `texture_buffer` loads read zero cleanly on Metal without faulting - both on a fresh heap
/// slot and after overwriting a previously promoted slot. The record count a program reads (dword 2
/// as a number) is the view's own 8 from the view addresses, not the empty texture's width (#203).
#[test]
fn wrong_typed_buffer_scan_reads_zero_without_crashing() {
    // Entry 0 (dwords 0..4) is a read-only SRV `Buffer<float4>`, entry 1 (dwords 8..12) is a raw output UAV.
    const CS_FMT_SRV_LOAD: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0281, // v_mov_b32 v0, 1 (element index 1)
        0xE00C_2000, 0x8003_0600, // buffer_load_format_xyzw v[6:9], v0, s[12:15], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
        0x7E14_020E, // v_mov_b32 v10, s14 (getDimensions)
        0xE070_0010, 0x8004_0A00, // buffer_store_dword v10, off, s[16:19], 0 offset:16
        0xBF81_0000, // s_endpgm
    ];
    // Entry 0 is a read-write UAV `RWBuffer<float4>`; stores to element 1, loads element 1, and queries size.
    const CS_FMT_UAV_RW: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0281, // v_mov_b32 v0, 1 (element index 1)
        0xE038_0800, 0x8004_0100, // buffer_load_dwordx4 v[1:4], off, s[16:19], 0 offset:2048
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE01C_2000, 0x8003_0100, // buffer_store_format_xyzw v[1:4], v0, s[12:15], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE00C_2000, 0x8003_0600, // buffer_load_format_xyzw v[6:9], v0, s[12:15], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
        0x7E14_020E, // v_mov_b32 v10, s14 (getDimensions)
        0xE070_0010, 0x8004_0A00, // buffer_store_dword v10, off, s[16:19], 0 offset:16
        0xBF81_0000, // s_endpgm
    ];

    let mut srv0 = [0u8; 32];
    srv0[0] = 0x41;
    srv0[4..6].copy_from_slice(&[1, 3]); // SRV in table
    srv0[16] = 1;
    srv0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav0 = srv0;
    uav0[4] = 3; // UAV in table
    let mut uav1 = uav0;
    uav1[8] = 8; // +8 dwords (entry 1)

    let cs_srv = shaders::translate(&crate::pipeline::test_compute_container(
        CS_FMT_SRV_LOAD,
        &[srv0, uav1],
        7,
    ))
    .unwrap();
    let cs_uav = shaders::translate(&crate::pipeline::test_compute_container(
        CS_FMT_UAV_RW,
        &[uav0, uav1],
        7,
    ))
    .unwrap();
    assert!(crate::native::list::Binding::of(&cs_srv).typed_buffers);
    assert!(crate::native::list::Binding::of(&cs_uav).typed_buffers);

    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1; // BUFFER

    let mut raw_out = [0u32; 16];
    (raw_out[1], raw_out[4], raw_out[8]) = (1, 1024, 1);
    [raw_out[10], raw_out[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &raw_out, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());

    let make_wrong_pso = |t: &Title<Metal>, cs: &HostShader, name: &str| {
        let mut b = crate::native::list::Binding {
            name: name.into(),
            ..crate::native::list::Binding::of(cs)
        };
        // Force the scan flags wrong on purpose so `materialize_typed_buffers` skips promotion.
        b.typed_buffers = false;
        b.heap_typed_buffers = false;
        let threads = shaders::threads_of(&cs.dxil).unwrap();
        let pso = baremetal_backend::backend::ComputeBackend::create_compute_pipeline_with(
            &t.host.backend,
            &cs.dxil,
            b.layout().as_ref().unwrap(),
        )
        .unwrap();
        Rc::new(crate::native::list::ComputePso {
            pso,
            threads,
            binding: Some(b),
        })
    };
    let Pipe::Compute(pso_srv_right) = t.compute_pipe(&cs_srv, "srv right") else {
        panic!("{:?}", t.shaders)
    };
    let pso_srv_wrong = make_wrong_pso(&t, &cs_srv, "srv wrong");
    let pso_uav_wrong = make_wrong_pso(&t, &cs_uav, "uav wrong");

    let elem0 = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let elem1 = [1.5f32, -2.0, 0.5, 4.0].map(f32::to_bits);
    f.put(0x2_0000, &elem0);
    f.put(0x2_0010, &elem1);
    f.put(0x2_1000, &[0xCAFE_BABEu32; 8]);

    // 1. Fresh SRV slot (`mirror()` wrote `[gpu, 0, size]`): wrong scan reads zeros, no crash.
    let mut srv_desc = [0u32; 16];
    (srv_desc[0], srv_desc[1], srv_desc[6]) = (2, 1, 8); // RGBA32_FLOAT, BUFFER, 8 elements
    [srv_desc[10], srv_desc[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &srv_desc, start);
    assert!(t.host.mirror(start).unwrap());
    assert_eq!(t.host.live_typed_views(), 0);

    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_srv_wrong);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.host.typed_views(), 0);
    assert_eq!(t.host.live_typed_views(), 0);
    assert_eq!(
        f.get(0x2_1000, 5),
        [0, 0, 0, 0, 8],
        "fresh SRV with forced-false scan reads [0, 0, 0, 0] and its 8 records over canary"
    );

    // 2. Promote the SRV slot with the real scan (`live_typed_views == 1`), verify non-zero read,
    // then overwrite slot 0 via `mirror()` (`live_typed_views == 0`) and run the wrong-scan UAV
    // shader: store is dropped cleanly, the load reads `[0, 0, 0, 0]` and the size 8.
    let mut l_ok = NativeList::default();
    l_ok.set_heaps(Some(&heap), None);
    l_ok.set_compute_pipeline(&pso_srv_right);
    l_ok.set_compute_root_table(0, &heap, 0);
    l_ok.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l_ok]);
    assert_eq!(t.host.typed_views(), 1);
    assert_eq!(t.host.live_typed_views(), 1);
    assert_eq!(f.get(0x2_1000, 5), [elem1[0], elem1[1], elem1[2], elem1[3], 8]);

    f.put(0x2_1000, &[0xCAFE_BABEu32; 8]);
    f.put(0x2_1800, &[0xDEAD_0001u32, 0xDEAD_0002, 0xDEAD_0003, 0xDEAD_0004]);
    let mut uav_desc = [0u32; 16];
    (uav_desc[0], uav_desc[1], uav_desc[4]) = (2, 1, 8); // RGBA32_FLOAT UAV, 8 elements
    [uav_desc[10], uav_desc[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav_desc, start);
    assert!(t.host.mirror(start).unwrap());
    assert_eq!(
        t.host.live_typed_views(),
        0,
        "re-mirroring slot 0 drops its previous texture_buffer view"
    );

    let mut l_uav = NativeList::default();
    l_uav.set_heaps(Some(&heap), None);
    l_uav.set_compute_pipeline(&pso_uav_wrong);
    l_uav.set_compute_root_table(0, &heap, 0);
    l_uav.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l_uav]);
    assert_eq!(t.host.typed_views(), 1, "wrong-scan UAV did not promote slot 0");
    assert_eq!(t.host.live_typed_views(), 0);
    assert_eq!(
        f.get(0x2_0010, 4),
        elem1,
        "null texture_buffer UAV store leaves title memory untouched"
    );
    assert_eq!(
        f.get(0x2_1000, 5),
        [0, 0, 0, 0, 8],
        "overwritten UAV with forced-false scan reads [0, 0, 0, 0] and its 8 records"
    );
    drop(records);
}

#[test]
#[ignore = "benchmark: cargo test -p baremetal-gpu world_heap_mirror_lazy_benchmark -- --ignored --nocapture"]
fn world_heap_mirror_lazy_benchmark() {
    fn phys_footprint() -> usize {
        const TASK_VM_INFO: i32 = 22;
        unsafe extern "C" {
            fn mach_task_self() -> u32;
            fn task_info(task: u32, flavor: i32, info: *mut u64, count: *mut u32) -> i32;
        }
        let mut info = [0u64; 64];
        let mut count = 128u32;
        // SAFETY: local buffer of `count` 32-bit words for `TASK_VM_INFO`.
        let kr = unsafe { task_info(mach_task_self(), TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
        if kr == 0 && count >= 38 { info[18] as usize } else { 0 }
    }

    let Some(t) = title() else { return };
    let _f = super::addr_tests::Fixture::new(&t);
    const TOTAL: usize = 40_000;
    let records = vec![0u32; 8 * TOTAL];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, TOTAL).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1; // BUFFER

    let mut raw_view = [0u32; 16];
    (raw_view[1], raw_view[4], raw_view[8]) = (1, 16, 1); // FLAG_RAW (`main` baseline: 0 pending bits)
    [raw_view[10], raw_view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    for i in 0..TOTAL {
        crate::descriptor::create_placed_uav(
            std::ptr::null_mut(),
            &resource,
            &raw_view,
            start + (i as u64) * 32,
        );
    }
    assert!(t.host.mirror(start).unwrap());
    let fp_base0 = phys_footprint();
    let t_base = std::time::Instant::now();
    for i in 0..TOTAL {
        assert!(t.host.mirror(start + (i as u64) * 32).unwrap());
    }
    let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    let fp_base1 = phys_footprint();
    println!(
        "baseline NativeHost::mirror 40,000 raw entries: {base_ms:.2} ms ({:.2} us/entry), phys_footprint = {:.2} MiB (cold delta {:.1} KiB)",
        base_ms * 1000.0 / TOTAL as f64,
        fp_base1 as f64 / (1024.0 * 1024.0),
        (fp_base1 as isize - fp_base0 as isize) as f64 / 1024.0,
    );

    for i in 0..TOTAL {
        let mut view = [0u32; 16];
        match i % 4 {
            0 => (view[0], view[1], view[4], view[5]) = (0, 1, 16, 16), // structured 16B
            1 => (view[0], view[1], view[4], view[5]) = (0, 1, 16, 8),  // structured 8B
            2 => (view[0], view[1], view[4], view[5]) = (0, 1, 16, 4),  // structured 4B
            _ => (view[0], view[1], view[4], view[5]) = (2, 1, 16, 0),  // typed RGBA32_FLOAT
        }
        [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
        crate::descriptor::create_placed_uav(
            std::ptr::null_mut(),
            &resource,
            &view,
            start + (i as u64) * 32,
        );
    }

    let fp_before = phys_footprint();
    let t0 = std::time::Instant::now();
    for i in 0..TOTAL {
        assert!(t.host.mirror(start + (i as u64) * 32).unwrap());
    }
    let mirror_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fp_after = phys_footprint();
    println!(
        "lazy NativeHost::mirror 40,000 structured+typed entries: {mirror_ms:.2} ms ({:.2} us/entry), typed_views = {}, pending = {}, phys_footprint delta over raw = {:.1} KiB",
        mirror_ms * 1000.0 / TOTAL as f64,
        t.host.typed_views(),
        heap.typed_pending.borrow().count(),
        (fp_after as isize - fp_before as isize) as f64 / 1024.0,
    );
    assert_eq!(t.host.typed_views(), 0);
    assert_eq!(heap.typed_pending.borrow().count(), TOTAL);
    drop(records);
}

/// #264 review (cost): what a resource heap as long as `HEAP_VIEWS` and its view-stride table add
/// to the process footprint and to Metal's allocated size, beside a heap of 40,000 title entries
/// plus the reserved pairs (its length before #264).
#[test]
#[ignore = "benchmark: cargo test -p baremetal-gpu long_resource_heap_cost_benchmark -- --ignored --nocapture"]
fn long_resource_heap_cost_benchmark() {
    use baremetal_backend::backend::ComputeBackend;
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let mb = |b: usize| b as f64 / (1 << 20) as f64;
    let measure = |t: &Title<Metal>| (baremetal_platform::mem::footprint(), t.host.backend.allocated_bytes() as usize);
    let report = |what: &str, a: (usize, usize), b: (usize, usize)| {
        println!("{what}: footprint {:+.1} MiB, Metal allocated {:+.1} MiB", mb(b.0) - mb(a.0), mb(b.1) - mb(a.1));
    };
    let m0 = measure(&t);
    let short = t.host.backend.create_heap(HeapKind::Resource, 40_000 + crate::native::addr::RESERVED).unwrap();
    let m1 = measure(&t);
    report("heap of 40,000 + reserved entries (before #264)", m0, m1);
    let long = t.host.backend.create_heap(HeapKind::Resource, baremetal_shader::emit::HEAP_VIEWS as usize).unwrap();
    let m2 = measure(&t);
    report("heap of HEAP_VIEWS entries (#264)", m1, m2);
    // A host heap (HEAP_VIEWS long) bound to a shader that reads the stride table: the table is
    // made, the null views written and the heap made resident for the dispatch.
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP_BUFFER, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap buffer") else { panic!("{:?}", t.shaders) };
    let dispatch = |t: &Title<Metal>, heap: &Heap| {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
    };
    // The first dispatch also pays for the device's first command buffer and the fixture's pool
    // becoming resident: measured apart, on a heap of its own.
    let m3 = measure(&t);
    let first = Heap::new(&t);
    dispatch(&t, &first);
    let m4 = measure(&t);
    report("first host heap and first dispatch (device warm-up included)", m3, m4);
    for round in 0..3 {
        let a = measure(&t);
        let heap = Heap::new(&t);
        let b = measure(&t);
        report(&format!("another host resource heap made (HEAP_VIEWS long), #{round}"), a, b);
        dispatch(&t, &heap);
        let c = measure(&t);
        report(&format!("its first dispatch (stride table, null views, residency), #{round}"), b, c);
        dispatch(&t, &heap);
        report(&format!("its second dispatch, #{round}"), c, measure(&t));
        std::mem::forget(heap);
    }
    drop((short, long, f));
}

/// Loads an image SRV from the table at `s4` by adding a `v_readfirstlane_b32` byte offset (`32`,
/// entry 1) with `s_add_u32 s0, s4, s8; s_add_u32 s1, 0, src_scc`, and stores its green channel
/// (`1.0`) to the raw UAV at byte offset `64` (entry 2) of the same table (`#258`).
const CS_TABLE_SCC_CARRY: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0040, // s_load_dwordx4 s[12:15], s[10:11], 0x40
    0x7E08_02A0, // v_mov_b32 v4, 32 (entry 1 byte offset)
    0x7E10_0504, // v_readfirstlane_b32 s8, v4
    0x8000_0804, // s_add_u32 s0, s4, s8
    0x8001_FD80, // s_add_u32 s1, 0, src_scc
    0xF40C_0400, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[0:1], 0x0
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_compute_shader_loads_a_texture_with_scc_carry() {
    // SRV range (kind 2) of 2 textures at dwords 0..16, and raw UAV (kind 3) at dword 16, in
    // table (root type 3) at user data 4, slot 0.
    let mut srv = [0u8; 32];
    srv[0] = 0x41;
    srv[4..6].copy_from_slice(&[2, 3]);
    srv[12] = 1; // upper_bound = 1 (2 entries: 0 and 1)
    srv[16] = 2; // count = 2
    srv[20..23].copy_from_slice(&[8, 4, 0]);
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[8] = 16; // table_offset_dwords = 16 (byte 64, entry 2)
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_TABLE_SCC_CARRY, &[srv, uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
    assert!(t.host.mirror(slot).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "table scc carry") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap.heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0x3F80_0000, super::addr_tests::CANARY]);
}

/// A compute program that walks title memory from a buffer view's own address, as the BVH walks
/// of the title's ray-traced passes do: a table at user data 4 holds the raw output UAV (dwords
/// 0-3) and a buffer SRV (dwords 8-11); the SRV's descriptor dwords 0-1 are read as its title
/// address (dword 1's low 16 bits), and the word there is loaded and stored to the output.
const CS_VIEW_ADDRESS: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8711_FF11, 0x0000_FFFF, // s_and_b32 s17, s17, 0xffff
    0x7E00_0280, // v_mov_b32 v0, 0
    0xDC30_8000, 0x0110_0000, // global_load_dword v1, v0, s[16:17]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// The heap's view addresses (`t1` of the memory space) give a program the title address of a
/// buffer view in the heap (#306). The native host bound no such table and refused the program
/// ("needs view addresses or write marks"), as it did 7 compute programs of the world.
#[test]
fn a_compute_shader_reads_title_memory_at_a_heap_views_address() {
    // A raw UAV and a raw SRV (kinds 3 and 0) in a table (root type 3) at user data 4.
    let record = |kind: u8, offset: u8, register: u8| {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4..6].copy_from_slice(&[kind, 3]);
        (r[8], r[12], r[16]) = (offset, register, 1);
        r[20..23].copy_from_slice(&[4, 4, 0]);
        r
    };
    let c = crate::pipeline::test_compute_container(CS_VIEW_ADDRESS, &[record(3, 0, 0), record(0, 8, 1)], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.view_addresses && cs.memory, "{cs:?}");
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    // The word the program finds by the view's address: pool offset 0x2_1000 (`VA_A + 0x1000`).
    f.put(0x2_1000, &[0x1234_5678u32]);
    let records = vec![0u32; 8 * 3];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 6).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let view_at = |address: u64| {
        let mut v = [0u32; 16];
        (v[1], v[4], v[6], v[8]) = (1, 64, 64, 1);
        [v[10], v[11]] = super::addr_tests::halves(address);
        v
    };
    // Entry 0: the output, 64 raw dwords at `VA_A` (pool offset 0x2_0000); entry 1: the SRV.
    let mut uav = view_at(super::addr_tests::VA_A);
    uav[6] = 0;
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav, start);
    let mut srv = view_at(super::addr_tests::VA_A + 0x1000);
    srv[4] = 0;
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &srv, start + 32);
    assert!(t.host.mirror(start).unwrap());
    assert!(t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "view address") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0x1234_5678, super::addr_tests::CANARY]);
    drop(records);
}

/// A compute program that needs both of the host's per-heap tables: the view-stride table (root
/// SRV 255, among its root views) for the output buffer it takes from the resource heap itself
/// (entry 2, by the heap's base in s6), and the view addresses (`t1` of the memory space, after
/// the page table) for the title address of the SRV in its table (entry 1). The converter lays
/// the argument buffer out by `Binding::layout` and the host fills it in the same order (user
/// data, root views, page table, view addresses): were two swapped, the shader would read one
/// table as the other and store nothing, or the wrong word.
const CS_STRIDES_AND_ADDRESSES: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0405, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF408_0300, 0xFA00_0040, // s_load_dwordx4 s[12:15], s[0:1], 0x40
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8711_FF11, 0x0000_FFFF, // s_and_b32 s17, s17, 0xffff
    0x7E00_0280, // v_mov_b32 v0, 0
    0xDC30_8000, 0x0110_0000, // global_load_dword v1, v0, s[16:17]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_compute_shader_reads_both_the_view_strides_and_the_view_addresses() {
    // A raw SRV (kind 0) in a table (root type 3) at user data 4.
    let mut record = [0u8; 32];
    record[0] = 0x41;
    record[4..6].copy_from_slice(&[0, 3]);
    record[16] = 1;
    record[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_STRIDES_AND_ADDRESSES, &[record], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.view_addresses && cs.memory && cs.heap, "{cs:?}");
    assert_eq!(cs.root_srvs, [baremetal_shader::emit::VIEW_STRIDES]);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    // The word the program finds by the SRV's address: pool offset 0x2_1000 (`VA_A + 0x1000`);
    // a decoy at `VA_A + 0x2000`, which entry 0 views.
    f.put(0x2_1000, &[0x1234_5678u32]);
    f.put(0x2_2000, &[0xDEC0_DEC0u32]);
    let records = vec![0u32; 8 * 3];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 6).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let view_at = |address: u64| {
        let mut v = [0u32; 16];
        (v[1], v[4], v[8]) = (1, 64, 1);
        [v[10], v[11]] = super::addr_tests::halves(address);
        v
    };
    // Entry 0: the decoy; entry 1: the SRV (the table starts there); entry 2: the output, 64 raw
    // dwords at `VA_A` (pool offset 0x2_0000). A program that read the page table as the view
    // addresses, or the other way round, would not find the SRV's word.
    let srv = |address: u64| {
        let mut v = view_at(address);
        (v[4], v[6]) = (0, 64);
        v
    };
    let views = [
        srv(super::addr_tests::VA_A + 0x2000),
        srv(super::addr_tests::VA_A + 0x1000),
    ];
    for (entry, view) in views.iter().enumerate() {
        let at = start + 32 * entry as u64;
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, view, at);
        assert!(t.host.mirror(at).unwrap());
    }
    let uav = view_at(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav, start + 64);
    assert!(t.host.mirror(start + 64).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "strides and addresses") else {
        panic!("{:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 1);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0x1234_5678, super::addr_tests::CANARY]);
    assert_eq!((t.host.unset_roots(), t.host.failed()), (0, 0));
    drop(records);
}

/// An FSPX compute shader loads a structured SRV at `+0x20` (`table_offset = 8` dwords) in table 0
/// (`s0`) whose metadata record has no stride (`0`), reads dword 1 (`offset:4`) of element `lane`
/// via `idxen`, and stores it to dword `lane` of a raw UAV in table 1 (`s1`). Running the same
/// compiled pipeline over an 8-byte structured SRV (24 elements) and a 12-byte structured SRV (20
/// elements), with a 4-byte decoy at entry 1, verifies that the element size comes from the host's
/// `VIEW_STRIDES` table at `table_base + descriptor_offset` and reads `0` past `NumElements`.
#[test]
fn batch_sync_preserves_indexed_structured_buffer_stride_and_bounds_on_the_gpu() {
    const CS_INDEXED_TABLE_SRV: &[u32] = &[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0020, // s_load_dwordx4 s[8:11], s[4:5], 0x20 (descriptor 1 in table 0)
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0 (descriptor 0 in table 1)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_2004,
        0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen offset:4
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x8004_0201, // buffer_store_dword v2, v1, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let mut srv_rec = [0u8; 32];
    srv_rec[0] = 0x41;
    srv_rec[4..6].copy_from_slice(&[0, 3]); // SRV, root type Table
    srv_rec[8..12].copy_from_slice(&8u32.to_le_bytes()); // +8 dwords = +0x20 bytes
    srv_rec[16] = 1;
    srv_rec[20..23].copy_from_slice(&[4, 0, 0]);
    srv_rec[24..28].copy_from_slice(&u32::MAX.to_le_bytes());

    let mut uav_rec = [0u8; 32];
    uav_rec[0] = 0x41;
    uav_rec[4..6].copy_from_slice(&[1, 3]); // UAV, root type Table
    uav_rec[16] = 1;
    uav_rec[20..23].copy_from_slice(&[4, 1, 1]);
    uav_rec[24..28].copy_from_slice(&u32::MAX.to_le_bytes());

    let c = crate::pipeline::test_compute_container(CS_INDEXED_TABLE_SRV, &[srv_rec, uav_rec], 2);
    let mut cs = shaders::translate(&c).expect("translates");
    assert_eq!(cs.root_srvs, [baremetal_shader::emit::VIEW_STRIDES]);

    let Some(mut t) = title() else { return };
    t.host.enable_descriptor_batch_for_test();
    let f = super::addr_tests::Fixture::new(&t);

    // Decoy at VA_A + 0x800 (pool 0x2_0800), 8-byte elements at VA_A + 0x1000 (pool 0x2_1000),
    // 12-byte elements at VA_A + 0x2000 (pool 0x2_2000).
    let decoy: Vec<u32> = vec![0xBAD0_BAD0; 64];
    let elem8: Vec<u32> = (0..48u32).map(|i| 0x8000_0000 | i * 13 + 7).collect();
    let elem12: Vec<u32> = (0..60u32).map(|i| 0xC000_0000 | i * 17 + 9).collect();
    f.put(0x2_0800, &decoy);
    f.put(0x2_1000, &elem8);
    f.put(0x2_2000, &elem12);

    // The wide bound span below makes the submission cross the parallel batch threshold.
    const ENTRIES: usize = 4098;
    let mut records = vec![0u32; 8 * ENTRIES];
    let start = records.as_mut_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, ENTRIES).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;

    // Entry 0: raw UAV of 32 dwords at VA_A (pool 0x2_0000).
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 32, 1);
    [uav[10], uav[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav, start);
    assert!(t.host.mirror(start).unwrap());

    let structured_srv = |address: u64, count: u32, stride: u32| {
        let mut v = [0u32; 16];
        (v[1], v[6], v[7]) = (1, count, stride);
        [v[10], v[11]] = super::addr_tests::halves(address);
        v
    };
    for (entry, view) in [
        (1u64, structured_srv(super::addr_tests::VA_A + 0x800, 32, 4)),
        (2, structured_srv(super::addr_tests::VA_A + 0x1000, 24, 8)),
        (3, structured_srv(super::addr_tests::VA_A + 0x2000, 20, 12)),
    ] {
        let at = start + 32 * entry;
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &view, at);

    }

    for index in 4..ENTRIES {
        // SAFETY: these are disjoint 32-byte records within the fixture's live storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (start + 2 * 32) as *const u8,
                (start + 32 * index as u64) as *mut u8,
                32,
            );
        }
    }
    cs.table_entries.push((0, ENTRIES as u32));
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "indexed table srv without stride") else {
        panic!("{:?}", t.shaders)
    };

    for (table_base, count, words_per_elem, src) in [
        (1usize, 24usize, 2usize, &elem8),
        (2, 20, 3, &elem12),
    ] {
        f.put(0x2_0000, &[super::addr_tests::CANARY; 32]);
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, table_base);
        l.set_compute_root_table(1, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let copied = heap.heap.argument_words(2);
        assert_ne!(copied[0], 0);
        assert_eq!(heap.heap.argument_words(ENTRIES - 1), copied);
        let want: Vec<u32> = (0..32)
            .map(|lane| if lane < count { src[lane * words_per_elem + 1] } else { 0 })
            .collect();
        assert_eq!(f.get(0x2_0000, 32), want, "table_base={table_base}");
    }
    assert_eq!((t.host.unset_roots(), t.host.failed()), (0, 0));
    drop(records);
}


/// The original whole-dword probe: the image descriptor at heap entry 1 (dwords 1-3) and
/// the buffer descriptor at entry 2 (dwords 0-1), including fields the address table lacks,
/// stored through the raw UAV in the table at user data 4. No image or buffer instruction uses
/// either load, so the translator would read them from the heap's view addresses (`t1` of the
/// memory space). Kept intact as a negative test; `view_address_program` adds actual field
/// extraction for the execution tests. Entry 0's image load identifies s6 as the resource heap.
const CS_VIEW_ADDRESSES: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF40C_0400, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[0:1], 0x20
    0xF408_0600, 0xFA00_0040, // s_load_dwordx4 s[24:27], s[0:1], 0x40
    0xF40C_0700, 0xFA00_0000, // s_load_dwordx8 s[28:35], s[0:1], 0x0
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0007_0800, // image_load v[8:11], v[0:1], s[28:35] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E06_0211, // v_mov_b32 v3, s17
    0x7E08_0212, // v_mov_b32 v4, s18
    0x7E0A_0213, // v_mov_b32 v5, s19
    0x7E0C_0218, // v_mov_b32 v6, s24
    0x7E0E_0219, // v_mov_b32 v7, s25
    0xE070_0000, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0
    0xE070_0004, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 4
    0xE070_0008, 0x8003_0500, // buffer_store_dword v5, off, s[12:15], 8
    0xE070_000C, 0x8003_0600, // buffer_store_dword v6, off, s[12:15], 12
    0xE070_0010, 0x8003_0700, // buffer_store_dword v7, off, s[12:15], 16
    0xBF81_0000, // s_endpgm
];


fn view_address_container(code: &[u32]) -> Vec<u8> {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    crate::pipeline::test_compute_container(code, &[uav], 7)
}

fn view_address_program() -> HostShader {
    // Keep the original whole-dword fixture above intact, including its unsupported fields.
    // A title's size query instead extracts width, height and first level. Exercise those
    // computations, and an address mask hoisted into an SGPR, without pre-masking the image.
    let mut query = CS_VIEW_ADDRESSES.to_vec();
    let at = query.iter().position(|&w| w == 0x7E06_0211).unwrap();
    query.splice(at..at, [
        0x9011_9E11,             // s_lshr_b32 s17, s17, 30
        0x8F14_8212,             // s_lshl_b32 s20, s18, 2
        0x8811_1411,             // s_or_b32 s17, s17, s20
        0x8711_FF11, 0xFFFF,     // s_and_b32 s17, s17, 0xffff
        0x8111_8111,             // s_add_i32 s17, s17, 1 (width)
        0x9392_FF12, 0x0010_000E, // s_bfe_u32 s18, s18, offset:14 width:16
        0x8112_8112,             // s_add_i32 s18, s18, 1 (height)
        0x9393_FF13, 0x0004_000C, // s_bfe_u32 s19, s19, offset:12 width:4 (first level)
        0xBE94_03FF, 0xFFFF,     // s_mov_b32 s20, 0xffff
        0x8719_1419,             // s_and_b32 s25, s25, s20 (address high bits)
    ]);
    let c = view_address_container(&query);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.view_addresses && !cs.view_marks);
    cs
}

#[test]
fn view_address_program_translates_without_a_gpu() {
    let cs = view_address_program();
    assert!(cs.view_addresses && !cs.view_marks);
    // Unlike the title's queries, the original raw stores observe image address, format and
    // tiling too. Those fields were zero before the merge, not correct console descriptors.
    let err = baremetal_shader::emit::translate_with(&view_address_container(CS_VIEW_ADDRESSES), shaders::options()).unwrap_err();
    assert!(err.to_string().contains("a view address field the table gives as 0: an image's minimum level or format (dword 1)"), "{err}");
}

/// A shader that reads descriptors as numbers is not refused on the native host: it gets the
/// heap's view addresses, made from the heap as it is at the first such dispatch and kept current
/// by later mirrored writes (the D3D12 host's `view_addresses`).
#[test]
fn a_compute_shader_reads_view_addresses_on_the_gpu() {
    let cs = view_address_program();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    let start = heap._records.as_ptr() as u64;
    // Entry 1: a shader view of a `width` x `height` 2D texture of one level the title placed
    // itself (the record carries the resource description).
    let texture = |width: u32, height: u32| {
        let mut resource = [0u32; 14];
        (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, width, height, 1 | 1 << 16, 1);
        let mut view = [0u32; 16];
        (view[0], view[1], view[5]) = (28, 4, 1);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &view, start + 32);
    };
    texture(64, 32);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000).
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    let [lo, hi] = super::addr_tests::halves(super::addr_tests::VA_A);
    [view[10], view[11]] = [lo, hi];
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start + 64);
    assert!(t.host.mirror(start + 64).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "view addresses") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let run = |t: &Title<Metal>| {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 2);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        f.get(0x2_0000, 6)
    };
    // The program reconstructs the title's dimensions and first level from descriptor fields.
    let canary = super::addr_tests::CANARY;
    assert_eq!(run(&t), [64, 32, 0, lo, hi & 0xFFFF, canary]);
    // The title writes another view at entry 1: the mirrored write brings its words up to date.
    texture(128, 16);
    let _ = t.host.mirror(start + 32);
    assert_eq!(run(&t), [128, 16, 0, lo, hi & 0xFFFF, canary]);
}


/// A buffer view over 64 KiB pages of two pools (a title maps physical pages into its
/// reservations in any order and makes views across them): the host shows the range through one
/// buffer of its own, so a shader's stores through the view land in both pools' pages, where
/// the view used to be null (nothing read, nothing written). Then the title maps another pool's
/// page into the range: the next mirrored write of the view reaches that page.
#[test]
fn a_buffer_view_over_pages_of_two_pools_reaches_both_on_the_gpu() {
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_metal::mem::Alias;
    let cs = view_address_program();
    let Some(mut t) = title() else { return };
    let heap = Heap::new(&t);
    let start = heap._records.as_ptr() as u64;
    // Three pools of 128 KiB; title pages at `VA`: pool 11's second page, then pool 12's first.
    const VA: usize = 0x23_4560_0000;
    const PAGE: usize = 0x1_0000;
    let pools: Vec<(Alias, PoolInfo)> = (11..14)
        .map(|id| {
            let mem = Alias::new(2 * PAGE).unwrap();
            let info = PoolInfo { id, base: mem.primary as usize, len: 2 * PAGE, memory_entry: None };
            (mem, info)
        })
        .collect();
    let words = |pool: usize, at: usize, n: usize| -> Vec<u32> {
        // SAFETY: inside the pool's own mapping; read after the fence wait.
        unsafe { std::slice::from_raw_parts(pools[pool].0.primary.add(at).cast::<u32>(), n).to_vec() }
    };
    let m = t.host.memory();
    pools.iter().for_each(|p| m.pool_created(&p.1));
    m.mapped(VA, PAGE, &pools[0].1, PAGE);
    m.mapped(VA + PAGE, PAGE, &pools[1].1, 0);
    // Entry 1: any texture view (the program reads its size fields). Entry 2: a raw buffer UAV
    // of 64 dwords that starts 8 bytes before the page boundary.
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, 64, 32, 1 | 1 << 16, 1);
    let mut view = [0u32; 16];
    (view[0], view[1], view[5]) = (28, 4, 1);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &view, start + 32);
    let at = (VA + PAGE - 8) as u64;
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(at);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start + 64);
    assert!(t.host.mirror(start + 64).unwrap(), "a view over two pools is mirrored");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "span") else { panic!("{:?}", t.shaders) };
    let run = |t: &Title<Metal>| {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 2);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
    };
    run(&t);
    // The five dwords the program stores: the texture's size fields, then the view's address.
    let stored = [64, 32, 0, at as u32, (at >> 32) as u32 & 0xFFFF];
    assert_eq!(words(0, 2 * PAGE - 8, 2), stored[..2], "the end of pool 11's page");
    assert_eq!(words(1, 0, 4), [stored[2], stored[3], stored[4], 0], "the start of pool 12's page");
    assert_eq!(t.host.unmapped(), 0);
    // The title maps pool 13's first page where pool 12's was and writes the view again.
    m.mapped(VA + PAGE, PAGE, &pools[2].1, 0);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start + 64);
    assert!(t.host.mirror(start + 64).unwrap());
    run(&t);
    assert_eq!(words(2, 0, 4), [stored[2], stored[3], stored[4], 0], "the start of pool 13's page");
}


/// A heap entry no bound table covers follows the title's memory: the title writes a buffer view
/// once, while none of its range is mapped, then maps the first page, then the second, then
/// another pool's page in place of the second. Nothing reports the view again, and no table
/// check reaches it (the bound table starts 20 entries on), yet each submission's stores land in
/// the pages mapped at that time. Without `NativeHost::refresh_spans` the entry kept the null
/// view, then the first buffer made for the range (zeros where pages came later).
#[test]
fn a_heap_entry_outside_every_table_shows_pages_mapped_after_the_view_was_made() {
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_metal::mem::Alias;
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP_BUFFER, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let heap = Heap::sized(&t, 40);
    let start = heap._records.as_ptr() as u64;
    const VA: usize = 0x23_4570_0000;
    const PAGE: usize = 0x1_0000;
    let pools: Vec<(Alias, PoolInfo)> = (21..24)
        .map(|id| {
            let mem = Alias::new(2 * PAGE).unwrap();
            let info = PoolInfo { id, base: mem.primary as usize, len: 2 * PAGE, memory_entry: None };
            (mem, info)
        })
        .collect();
    let word = |pool: usize, at: usize| -> u32 {
        // SAFETY: inside the pool's own mapping; read after the fence wait.
        unsafe { pools[pool].0.primary.add(at).cast::<u32>().read() }
    };
    let clear = |pool: usize, at: usize| {
        // SAFETY: inside the pool's own mapping; nothing is in flight.
        unsafe { pools[pool].0.primary.add(at).cast::<u32>().write(0) }
    };
    let m = t.host.memory();
    pools.iter().for_each(|p| m.pool_created(&p.1));
    // Entry 2: a raw buffer UAV of 64 dwords that starts 8 bytes before a page boundary.
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves((VA + PAGE - 8) as u64);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start + 64);
    assert!(t.host.mirror(start + 64).is_err(), "a view of unmapped memory is the null view");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap buffer") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let run = |t: &Title<Metal>| {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap.heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap.heap, 20);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
    };
    const ONE: u32 = 0x3F80_0000;
    // Nothing mapped: the stores go nowhere.
    run(&t);
    // The first page (pool 21's second): the entry left null is written when the table changes.
    m.mapped(VA, PAGE, &pools[0].1, PAGE);
    run(&t);
    assert_eq!(word(0, 2 * PAGE - 8), ONE, "the page mapped after the view was written");
    // The second page (pool 22's first): the range is now two pool runs, shown through a span.
    m.mapped(VA + PAGE, PAGE, &pools[1].1, 0);
    clear(0, 2 * PAGE - 8);
    run(&t);
    assert_eq!([word(0, 2 * PAGE - 8), word(1, 0)], [ONE, ONE], "both pages of the span");
    // Pool 23's first page in place of pool 22's: the span is made again and the entry with it.
    m.mapped(VA + PAGE, PAGE, &pools[2].1, 0);
    clear(1, 0);
    run(&t);
    assert_eq!([word(1, 0), word(2, 0)], [0, ONE], "the page mapped in place of another");
    // The second page unmapped: the first is still reached, the old page is not.
    m.unmapped(VA + PAGE, PAGE);
    clear(0, 2 * PAGE - 8);
    clear(2, 0);
    run(&t);
    assert_eq!([word(0, 2 * PAGE - 8), word(2, 0)], [ONE, 0], "a page unmapped from the span");
    assert_eq!((t.host.unmapped(), t.host.unset_roots(), t.host.failed()), (0, 0, 0));
}

/// [`CS_HEAP`] with a sample at level 0 (`image_sample_lz` at (0.5, 0.5), an immediate sampler
/// with point mips and no LOD limit in s[24:27]) in place of the load: it stores the sampled
/// texel's green channel.
const CS_HEAP_SAMPLE_LZ: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF40C_0400, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[0:1], 0x20
    0xBE98_0380, // s_mov_b32 s24, 0
    0xBE99_03FF, 0x00FF_F000, // s_mov_b32 s25, 0xfff000 (MAX_LOD 15.99)
    0xBE9A_03FF, 0x0400_0000, // s_mov_b32 s26, 0x4000000 (MIP_FILTER point)
    0xBE9B_0380, // s_mov_b32 s27, 0
    0x7E00_02F0, // v_mov_b32 v0, 0.5
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF09C_0F08, 0x00C4_0200, // image_sample_lz v[2:5], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// A sample at an explicit level honours the view's minimum LOD clamp: heap entry 1 shows a 4x4
/// texture whose mip 0 is green 0 and mip 1 green 1.0, through a view clamped at mip 1. Metal
/// applies an entry's clamp only to samples that pick their own level, so the translator raises
/// the level to the clamp the view-stride table holds; before, this read mip 0 (0.0).
#[test]
fn a_sample_at_level_zero_reads_no_finer_mip_than_the_views_clamp() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_HEAP_SAMPLE_LZ, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let heap = Heap::new(&t);
    let mut d = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    d.mips = 3;
    let tex = t.host.texture(&d).unwrap();
    for (mip, (w, g)) in [(4usize, 0u8), (2, 255), (1, 128)].into_iter().enumerate() {
        t.host.backend.upload_texture(&tex, mip, 0, &[0, g, 0, 255].repeat(w * w), w * 4, 0);
    }
    let key = 0x4EA9_0010;
    t.host.register_texture(key, &tex);
    // DXGI_FORMAT_R8G8B8A8_UNORM, TEXTURE2D, every mip, ResourceMinLODClamp 1.0.
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5], srv[7]) = (28, 4, u32::MAX, 1.0f32.to_bits());
    let records = heap._records.as_ptr() as u64;
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, records + 32);
    assert!(t.host.mirror(records + 32).unwrap());
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, records + 64);
    assert!(t.host.mirror(records + 64).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "heap") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(f.get(0x2_0000, 2), [0x3F80_0000, super::addr_tests::CANARY]);
}

/// The title's guard before it sizes an image from its descriptor: dword 1 tested against 0 (a
/// null descriptor), 1 stored for a view and 0 for a null one. The image is written so the load
/// is a descriptor the program uses.
const CS_NULL_TEST: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_0280, // v_mov_b32 v7, 0
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_0280, // v_mov_b32 v9, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF020_1F08, 0x0004_0600, // image_store v[6:9], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF00_8011, // s_cmp_eq_i32 s17, 0
    0x8518_8180, // s_cselect_b32 s24, 0, 1
    0x7E08_0218, // v_mov_b32 v4, s24
    0xE070_0000, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// An image 5 wide is no null descriptor: its dword 1 (width - 1 in bits 30-31, 0 here) was 0 as
/// rebuilt, so the program took it for null and sized it 0 (the console's dword 1 holds a nonzero
/// format as well).
#[test]
fn an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let mut image = [0u8; 32];
    image[0] = 0x41;
    image[4..6].copy_from_slice(&[3, 3]);
    image[8] = 8;
    image[16] = 1;
    image[20..23].copy_from_slice(&[8, 4, 1]);
    let c = crate::pipeline::test_compute_container(CS_NULL_TEST, &[uav, image], 7);
    let cs = shaders::translate(&c).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    // Entry 0: a raw buffer UAV of 64 dwords at `VA_A`; entry 1: a 5x8 RGBA8 texture UAV.
    let records = vec![0u32; 8 * 3];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 6).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 5, 8);
    desc.unordered_access = true;
    let tex = t.host.texture(&desc).unwrap();
    let key = 0x4EA9_0200;
    t.host.register_texture(key, &tex);
    let mut uav_desc = [0u32; 10];
    (uav_desc[0], uav_desc[1]) = (28, 4);
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &uav_desc, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "null test") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(f.get(0x2_0000, 1), [1], "a view, not a null descriptor");
    drop(records);
}

/// A pixel shader that indexes `ResourceDescriptorHeap` directly (`s2`, so `dwords == 0`,
/// `views.is_empty()`, `!memory`) and queries a texture's dimensions from its image descriptor
/// (`view_addresses == true`) still keeps its own `ps` binding on `Title::make_render`, rather
/// than falling back to the vertex shader's `root` bytes at fragment `buffer(2)` (#410).
#[test]
fn a_pixel_shader_with_only_view_addresses_gets_its_own_fragment_root() {
    let mut vs_words = vec![
        // Read s4 so the vertex shader keeps its 2-dword root-constant block (`0xDEAD_BEEF` x 2).
        0x8708_8004, // s_and_b32 s8, s4, 0 (reads s4; 0)
    ];
    vs_words.extend_from_slice(&COVER[..7]);
    vs_words.extend_from_slice(&[
        0x7E08_0208, // v_mov_b32 v4, s8 (z = 0.0 when s4 == 0xdeadbeef)
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xBF81_0000, // s_endpgm
    ]);
    let mut vs_meta = [0u8; 0x30];
    vs_meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    vs_meta[0x10] = 0x41;
    vs_meta[0x14] = 2; // Root constants in slot 0 at user data 4 (`s4..s5`).
    vs_meta[0x24..0x26].copy_from_slice(&[2, 4]);
    let vs_bytes: Vec<_> = vs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs = shaders::translate(
        &baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &vs_meta).unwrap(),
    )
    .unwrap();
    assert!(vs.user_data_dwords() > 0);

    // Samples entry 0 (`0x0`) from `ResourceDescriptorHeap` in `s2` (so `s2` is inferred as the
    // resource heap with `dwords == 0`) AND loads entry 1's (`0x20`) 8-dword image descriptor
    // purely to extract its width and height through `view_addresses` (`t1, space3`).
    const PS_IMAGE_SIZE: &[u32] = &[
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0401, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[2:3], 0x0
        0xF40C_0101, 0xFA00_0020, // s_load_dwordx8 s[4:11], s[2:3], 0x20
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0004_0600, // image_load v[6:9], v[0:1], s[16:23] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x870C_FF05, 0xC000_0000, // s_and_b32 s12, s5, 0xc0000000
        0x900C_9E0C, // s_lshr_b32 s12, s12, 30
        0x870D_FF06, 0x0000_3FFF, // s_and_b32 s13, s6, 0x3fff
        0x8F0D_820D, // s_lshl_b32 s13, s13, 2
        0x880C_0D0C, // s_or_b32 s12, s12, s13
        0x800C_810C, // s_add_u32 s12, s12, 1 (width)
        0x870E_FF06, 0x3FFF_C000, // s_and_b32 s14, s6, 0x3fffc000
        0x900E_8E0E, // s_lshr_b32 s14, s14, 14
        0x800E_810E, // s_add_u32 s14, s14, 1 (height)
        0x7E04_0C0C, // v_cvt_f32_u32_e32 v2, s12
        0x7E06_0C0E, // v_cvt_f32_u32_e32 v3, s14
        0x1004_04FF, 0x3B80_8081, // v_mul_f32_e32 v2, 1/255, v2
        0x1006_06FF, 0x3B80_8081, // v_mul_f32_e32 v3, 1/255, v3
        0x7E0A_02F2, // v_mov_b32_e32 v5, 1.0
        0xF800_180F, 0x0508_0302, // exp mrt0 v2, v3, v8, v5 done vm
        0xBF81_0000, // s_endpgm
    ];
    let ps = translate(HwStage::Ps, PS_IMAGE_SIZE);
    assert!(
        ps.view_addresses
            && !ps.memory
            && ps.user_data_dwords() == 0
            && ps.root_cbvs.is_empty()
            && ps.root_srvs.is_empty()
            && ps.root_uavs.is_empty(),
        "{ps:?}"
    );

    let Some(mut t) = title() else { return };
    let records = vec![0u32; 8 * 3];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 6).unwrap();
    // Entry 0: 1x1 RGBA8 texture `[0, 0, 200, 255]` sampled by `image_load`.
    let tex0 = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1)).unwrap();
    t.host.backend.upload_texture(&tex0, 0, 0, &[0, 0, 200, 255], 4, 0);
    let res_iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let tex0_words = [3u32, 0, 0, 0, 1, 0, 1, 1 | 1 << 16, 28, 1, 0, 1, 0, 0];
    let mut tex0_obj = std::ptr::null();
    assert_eq!(
        crate::resource::create_at_address(
            std::ptr::null(),
            0x1_0000,
            tex0_words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &res_iid,
            &mut tex0_obj,
        ),
        0,
    );
    t.host.register_texture(tex0_obj as usize, &tex0);
    let mut srv0 = [0u32; 10];
    (srv0[0], srv0[1], srv0[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null(), tex0_obj, &srv0, start);
    assert!(t.host.mirror(start).unwrap());
    // Entry 1: 13x7 RGBA8 2D texture view (`start + 32`).
    let tex1 = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 13, 7)).unwrap();
    let tex1_words = [3u32, 0, 0, 0, 13, 0, 7, 1 | 1 << 16, 28, 1, 0, 1, 0, 0];
    let mut tex1_obj = std::ptr::null();
    assert_eq!(
        crate::resource::create_at_address(
            std::ptr::null(),
            0x2_0000,
            tex1_words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &res_iid,
            &mut tex1_obj,
        ),
        0,
    );
    t.host.register_texture(tex1_obj as usize, &tex1);
    crate::descriptor::create_srv(std::ptr::null(), tex1_obj, &srv0, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "ps view_addresses") else {
        panic!("{:?}", t.shaders);
    };
    assert!(
        binding.as_ref().and_then(|b| b.ps.as_ref()).is_some_and(|p| p.view_addresses),
        "ps_binding must be preserved when view_addresses is true"
    );

    let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    rt_desc.render_target = true;
    let rt = t.host.texture(&rt_desc).unwrap();
    let mut list = NativeList::default();
    list.set_render_targets(std::slice::from_ref(&rt), None);
    list.clear_render_target(&rt, [0.0; 4]);
    list.set_heaps(Some(&heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    // Non-pointer sentinel in vertex root slot 0: would GPU-fault if bound as fragment `t1`.
    list.set_graphics_root_constants(0, &[0xDEAD_BEEF, 0xDEAD_BEEF]);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);

    let mut px = [0u8; 4 * 4 * 4];
    t.host.backend.read_texture(&rt, 0, 0, &mut px, 16, 0);
    assert!(
        px.chunks(4).all(|c| c == [13, 7, 200, 255]),
        "expected [13, 7, 200, 255], got {:?}",
        &px[..4]
    );
    for obj in [tex0_obj, tex1_obj] {
        crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(obj, 0x10)(obj);
    }
    drop(records);
}

#[test]
fn encoder_residency_scopes_bounded_passes_and_batches_bindless_passes() {
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let mut t = Title::new(
        Metal::new().unwrap().with_residency_sets(false),
        std::sync::Arc::new(crate::native::memory::PoolTable::default()),
    );
    let f = super::addr_tests::Fixture::new(&t);
    f.put(0x2_1000, &[0xCAFE_BABEu32]);

    // Populate a 260-entry heap:
    // - 0..256: 256 distinct 1x1 Rgba8Unorm SRV textures (`[i, 255 - i, 64, 255]`)
    // - 256: 1x1 Rgba8Unorm UAV texture (`unordered_access = true`)
    // - 257: raw placed UAV buffer at `VA_A`
    // - 258: raw placed SRV buffer at `VA_A + 0x1000`
    const N_SRV: usize = 256;
    const TOTAL: usize = N_SRV + 3;
    let records = vec![0u32; 8 * TOTAL];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, TOTAL).unwrap();
    let res_iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let make_tex_obj = |flags: u32| -> crate::object::This {
        let words = [3u32, 0, 0, 0, 1, 0, 1, 1 | 1 << 16, 28, 1, 0, 1, flags, 0];
        let mut out = std::ptr::null();
        assert_eq!(
            crate::resource::create_at_address(
                std::ptr::null(),
                0x1_0000,
                words.as_ptr().cast(),
                0,
                std::ptr::null(),
                &res_iid,
                &mut out,
            ),
            0,
        );
        out
    };
    let mut com_objs = Vec::with_capacity(N_SRV + 1);
    for i in 0..N_SRV {
        let tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1)).unwrap();
        let px = [i as u8, (255 - i) as u8, 64, 255];
        t.host.backend.upload_texture(&tex, 0, 0, &px, 4, 0);
        let obj = make_tex_obj(0);
        com_objs.push(obj);
        t.host.register_texture(obj as usize, &tex);
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        let slot = start + 32 * i as u64;
        crate::descriptor::create_srv(std::ptr::null(), obj, &srv, slot);
        assert!(t.host.mirror(slot).unwrap());
    }
    let mut uav_desc = TextureDesc::d2(Format::Rgba8Unorm, 1, 1);
    uav_desc.unordered_access = true;
    let uav_tex = t.host.texture(&uav_desc).unwrap();
    let uav_obj = make_tex_obj(4);
    com_objs.push(uav_obj);
    t.host.register_texture(uav_obj as usize, &uav_tex);
    let mut uav_img = [0u32; 10];
    (uav_img[0], uav_img[1]) = (28, 4);
    crate::descriptor::create_uav(std::ptr::null(), uav_obj, std::ptr::null(), &uav_img, start + 256 * 32);
    assert!(t.host.mirror(start + 256 * 32).unwrap());

    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut buf_uav = [0u32; 16];
    (buf_uav[1], buf_uav[4], buf_uav[8]) = (1, 64, 1);
    [buf_uav[10], buf_uav[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &buf_uav, start + 257 * 32);
    assert!(t.host.mirror(start + 257 * 32).unwrap());
    let mut buf_srv = buf_uav;
    (buf_srv[4], buf_srv[6]) = (0, 64);
    [buf_srv[10], buf_srv[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &buf_srv, start + 258 * 32);
    assert!(t.host.mirror(start + 258 * 32).unwrap());

    // 1. Render pass whose VS and PS never access the resource heap (`COVER` + `RED`), even with
    // `set_heaps` bound on the list: names 0 heap resources instead of 259.
    let (vs_cover, ps_red) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, RED));
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso_plain, bind_plain) = t.render_pipe(&vs_cover, Some(&ps_red), &state, "plain") else {
        panic!("{:?}", t.shaders);
    };
    let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    rt_desc.render_target = true;
    let rt = t.host.texture(&rt_desc).unwrap();
    let before = t.host.backend.residency_counts().heap_resources;
    let mut l = NativeList::default();
    l.set_render_targets(std::slice::from_ref(&rt), None);
    l.set_heaps(Some(&heap), None);
    l.set_graphics_pipeline(&pso_plain, Topology::Triangles);
    l.set_graphics_binding(bind_plain);
    l.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.host.backend.residency_counts().heap_resources - before, 0);
    let mut px = [0u8; 4 * 4 * 4];
    t.host.backend.read_texture(&rt, 0, 0, &mut px, 16, 0);
    assert!(px.chunks(4).all(|c| c == [255, 128, 128, 255]));

    // 2. Bounded compute pass writing a UAV texture (`table_uav[0]` = entry 256) from an SRV
    // texture (`table_srv[0]` = entry 42), followed in the same submission by a bounded render pass
    // reading `table[0]` = entry 256: proves both scoped counts (3 and 2 instead of 259) and
    // Metal's UAV Write -> SRV Read hazard ordering without residency sets.
    const CS_COPY_TEX: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4 (table 0: SRV)
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xBE8E_0306, // s_mov_b32 s14, s6 (table 1: UAV)
        0xBE8F_0380, // s_mov_b32 s15, 0
        0xF40C_0405, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
        0xF40C_0607, 0xFA00_0000, // s_load_dwordx8 s[24:31], s[14:15], 0x0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF020_1F08, 0x0006_0200, // image_store v[2:5], v[0:1], s[24:31] dmask:0xf dim:2D unorm
        0xBF81_0000, // s_endpgm
    ];
    let mut rec_srv = [0u8; 32];
    rec_srv[0] = 0x41;
    rec_srv[4..6].copy_from_slice(&[2, 3]);
    rec_srv[16] = 1;
    rec_srv[20..23].copy_from_slice(&[8, 4, 0]);
    let mut rec_uav = [0u8; 32];
    rec_uav[0] = 0x41;
    rec_uav[4..6].copy_from_slice(&[3, 3]);
    (rec_uav[6], rec_uav[16]) = (1, 1);
    rec_uav[20..23].copy_from_slice(&[8, 6, 1]);
    let cs_copy = shaders::translate(&crate::pipeline::test_compute_container(CS_COPY_TEX, &[rec_srv, rec_uav], 8)).unwrap();
    let Pipe::Compute(pso_copy) = t.compute_pipe(&cs_copy, "copy tex") else { panic!("{:?}", t.shaders) };
    assert!(!pso_copy.binding.as_ref().unwrap().heap_access.unbounded);

    const PS_TABLE: &[u32] = &[
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0101, 0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], 0x0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0001_0000, // image_load v[0:3], v[0:1], s[4:11] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_180F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let mut ps_meta = [0u8; 0x30];
    ps_meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    ps_meta[0x10] = 0x41;
    ps_meta[0x14..0x16].copy_from_slice(&[2, 3]);
    ps_meta[0x20] = 1;
    ps_meta[0x24..0x27].copy_from_slice(&[8, 2, 0]);
    let ps_bytes: Vec<_> = PS_TABLE.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_table = shaders::translate(
        &baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_bytes, &ps_meta).unwrap(),
    )
    .unwrap();
    let Pipe::Render(pso_sample, bind_sample) = t.render_pipe(&vs_cover, Some(&ps_table), &state, "ps table") else {
        panic!("{:?}", t.shaders);
    };

    let before = t.host.backend.residency_counts().heap_resources;
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_copy);
    l.set_compute_root_table(0, &heap, 42);
    l.set_compute_root_table(1, &heap, 256);
    l.dispatch(1, 1, 1).unwrap();
    l.set_render_targets(std::slice::from_ref(&rt), None);
    l.set_graphics_pipeline(&pso_sample, Topology::Triangles);
    l.set_graphics_binding(bind_sample);
    l.set_graphics_root_table(0, &heap, 256);
    l.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&l]);
    // Compute pass: heap.buf + tex[42] + uav_tex[256] = 3.
    // Render pass:  heap.buf + uav_tex[256]           = 2. Total = 5 (vs 2 * 259 = 518).
    assert_eq!(t.host.backend.residency_counts().heap_resources - before, 5);
    t.host.backend.read_texture(&rt, 0, 0, &mut px, 16, 0);
    assert!(
        px.chunks(4).all(|c| c == [42, 255 - 42, 64, 255]),
        "got {:?}",
        &px[..4]
    );

    // 3. Bounded `Lower::memory` + `view_addresses` compute pass (`CS_VIEW_ADDRESS`) over entries
    // 257..259: names only `heap.buf` + null buffer + the pool buffer = 3 resources (0 of the 256
    // unrelated textures!).
    let rec = |kind: u8, offset: u8, register: u8| {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4..6].copy_from_slice(&[kind, 3]);
        (r[8], r[12], r[16]) = (offset, register, 1);
        r[20..23].copy_from_slice(&[4, 4, 0]);
        r
    };
    let cs_va = shaders::translate(&crate::pipeline::test_compute_container(
        CS_VIEW_ADDRESS,
        &[rec(3, 0, 0), rec(0, 8, 1)],
        7,
    ))
    .unwrap();
    let Pipe::Compute(pso_va) = t.compute_pipe(&cs_va, "va") else { panic!("{:?}", t.shaders) };
    assert!(!pso_va.binding.as_ref().unwrap().heap_access.unbounded);
    let before = t.host.backend.residency_counts().heap_resources;
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_va);
    l.set_compute_root_table(0, &heap, 257);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.host.backend.residency_counts().heap_resources - before, 3);
    assert_eq!(f.get(0x2_0000, 2), [0xCAFE_BABE, super::addr_tests::CANARY]);

    // 4. Waterfall dynamic-offset table read + bounded UAV store (`CS_TABLE_SCC_CARRY`):
    // `unbounded == true` and `unbounded_writes == false`, naming all allocations via batched
    // `useResources` while keeping non-ShaderWrite textures `Read` and writing entry 257 accurately.
    f.put(0x2_0000, &[0u32]);
    let mut wf_srv = rec_srv;
    wf_srv[12] = 1;
    wf_srv[16] = 2;
    let mut wf_uav = rec(3, 16, 0);
    wf_uav[6] = 0;
    let cs_wf = shaders::translate(&crate::pipeline::test_compute_container(
        CS_TABLE_SCC_CARRY,
        &[wf_srv, wf_uav],
        7,
    ))
    .unwrap();
    let Pipe::Compute(pso_wf) = t.compute_pipe(&cs_wf, "wf") else { panic!("{:?}", t.shaders) };
    let wf_access = &pso_wf.binding.as_ref().unwrap().heap_access;
    assert!(wf_access.unbounded && !wf_access.unbounded_writes, "{wf_access:?}");
    let before = t.host.backend.residency_counts().heap_resources;
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso_wf);
    l.set_compute_root_table(0, &heap, 255); // entry 255 + 1 = 256 (UAV tex), entry 255 + 2 = 257 (buf UAV)
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    // 1 (`heap.buf`) + 256 SRV textures + 1 UAV texture + 1 null buffer + 1 pool buffer = 260.
    assert_eq!(t.host.backend.residency_counts().heap_resources - before, 260);
    // Green channel of entry 256 (`(255 - 42) / 255.0` stored earlier by `CS_COPY_TEX`):
    let got = f32::from_bits(f.get(0x2_0000, 1)[0]);
    assert!((got - (213.0 / 255.0)).abs() < 1e-4, "got {got}");
    for obj in com_objs {
        crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(obj, 0x10)(obj);
    }
    drop(records);
}

#[test]
#[ignore = "benchmark: cargo test -p baremetal-gpu per_encoder_residency_10k_textures_benchmark -- --ignored --nocapture"]
fn per_encoder_residency_10k_textures_benchmark() {
    if baremetal_metal::msc::converter_for_test().is_none() {
        return;
    }
    let mut t = Title::new(
        Metal::new().unwrap().with_residency_sets(false),
        std::sync::Arc::new(crate::native::memory::PoolTable::default()),
    );
    let f = super::addr_tests::Fixture::new(&t);
    const TEX_COUNT: usize = 10_000;
    let records = vec![0u32; 8 * (TEX_COUNT + 2)];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, TEX_COUNT + 2).unwrap();
    for i in 0..TEX_COUNT {
        let tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let key = 0xBEEF_0000 + i;
        t.host.register_texture(key, &tex);
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[5]) = (28, 4, 1);
        let slot = start + 32 * i as u64;
        crate::descriptor::create_srv(std::ptr::null(), key as _, &srv, slot);
        assert!(t.host.mirror(slot).unwrap());
    }
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut buf_uav = [0u32; 16];
    (buf_uav[1], buf_uav[4], buf_uav[8]) = (1, 64, 1);
    [buf_uav[10], buf_uav[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &buf_uav, start + (TEX_COUNT as u64) * 32);
    assert!(t.host.mirror(start + (TEX_COUNT as u64) * 32).unwrap());

    let mut rec_srv = [0u8; 32];
    rec_srv[0] = 0x41;
    rec_srv[4..6].copy_from_slice(&[2, 3]);
    rec_srv[16] = 1;
    rec_srv[20..23].copy_from_slice(&[8, 4, 0]);
    let mut rec_uav = [0u8; 32];
    rec_uav[0] = 0x41;
    rec_uav[4..6].copy_from_slice(&[3, 3]);
    (rec_uav[8], rec_uav[16]) = (8, 1);
    rec_uav[20..23].copy_from_slice(&[4, 4, 0]);
    const CS_BOUNDED: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF40C_0405, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
        0xF408_0305, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[10:11], 0x20
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_0000, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0
        0xBF81_0000, // s_endpgm
    ];
    let cs_bounded = shaders::translate(&crate::pipeline::test_compute_container(
        CS_BOUNDED,
        &[rec_srv, rec_uav],
        7,
    ))
    .unwrap();
    let Pipe::Compute(pso_bounded) = t.compute_pipe(&cs_bounded, "bounded") else { panic!("{:?}", t.shaders) };
    let (vs_cover, ps_red) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, RED));
    let mut ps_dyn = vec![
        0x8002_0402, // s_add_u32 s2, s2, s4 (dynamic root-constant offset into ResourceHeap)
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0101, 0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], 0x0
    ];
    ps_dyn.extend_from_slice(&PS_HEAP[3..]);
    let mut dyn_meta = [0u8; 0x30];
    dyn_meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    dyn_meta[0x10] = 0x41;
    dyn_meta[0x14] = 2; // Root constants in slot 0 at user_data 4 (`s4`)
    dyn_meta[0x24..0x26].copy_from_slice(&[1, 4]);
    let dyn_bytes: Vec<_> = ps_dyn.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_bindless = shaders::translate(
        &baremetal_shader::emit::graphics::container(HwStage::Ps, &dyn_bytes, &dyn_meta).unwrap(),
    )
    .unwrap();
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso_plain, bind_plain) = t.render_pipe(&vs_cover, Some(&ps_red), &state, "plain") else { panic!("{:?}", t.shaders) };
    let Pipe::Render(pso_bindless, bind_bindless) = t.render_pipe(&vs_cover, Some(&ps_bindless), &state, "bindless") else { panic!("{:?}", t.shaders) };
    assert!(bind_bindless.as_ref().unwrap().ps_heap_access.as_ref().unwrap().unbounded);
    let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
    rt_desc.render_target = true;
    let rt = t.host.texture(&rt_desc).unwrap();

    // Warm-up submission.
    {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso_bounded);
        l.set_compute_root_table(0, &heap, TEX_COUNT - 1);
        l.dispatch(1, 1, 1).unwrap();
        l.set_render_targets(std::slice::from_ref(&rt), None);
        l.set_graphics_pipeline(&pso_bindless, Topology::Triangles);
        l.set_graphics_binding(bind_bindless.clone());
        l.set_graphics_root_constants(0, &[32]);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
    }

    // Simulated world frame: 100 bounded compute + 100 render passes alternating with compute, plus
    // 10 bindless render passes over a 10,000-texture heap (`with_residency_sets(false)`).
    let before = t.host.backend.residency_counts().heap_resources;
    let t0 = std::time::Instant::now();
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    for pass in 0..100 {
        l.set_compute_pipeline(&pso_bounded);
        l.set_compute_root_table(0, &heap, TEX_COUNT - 1);
        l.dispatch(1, 1, 1).unwrap();
        l.set_render_targets(std::slice::from_ref(&rt), None);
        if pass % 10 == 0 {
            l.set_graphics_pipeline(&pso_bindless, Topology::Triangles);
            l.set_graphics_binding(bind_bindless.clone());
            l.set_graphics_root_constants(0, &[(pass as u32) * 32]);
        } else {
            l.set_graphics_pipeline(&pso_plain, Topology::Triangles);
            l.set_graphics_binding(bind_plain.clone());
        }
        l.draw_instanced(3, 1, 0, 0).unwrap();
    }
    super::run(&t.host, &[&l]);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let named = t.host.backend.residency_counts().heap_resources - before;
    println!(
        "200 passes (190 bounded + 10 bindless) over 10,000-texture heap (residency_sets=false): {elapsed_ms:.2} ms total ({:.3} ms/pass), heap_resources named = {named} (vs {} unscoped)",
        elapsed_ms / 200.0,
        200 * (TEX_COUNT + 2)
    );
    drop((records, f));
}
/// Lane 0 stores `[v1..v4]` (read from byte 2048 of the raw entry 1) to element 1 of entry 0 with
/// `buffer_store_format_xyzw ... idxen`, loads element 1 back and element 0 (what was there
/// before) with `buffer_load_format_xyzw ... idxen`, and writes them to entry 1 at bytes 0 and 32.
const CS_FMT_STORE_THEN_LOAD_BOTH: &[u32] = &[
    0x7DA4_0080, // v_cmpx_eq_u32 0, v0
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E00_0281, // v_mov_b32 v0, 1 (element 1)
    0xE038_0800, 0x8004_0100, // buffer_load_dwordx4 v[1:4], off, s[16:19], 0 offset:2048
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE01C_2000, 0x8003_0100, // buffer_store_format_xyzw v[1:4], v0, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE00C_2000, 0x8003_0600, // buffer_load_format_xyzw v[6:9], v0, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
    0x7E00_0280, // v_mov_b32 v0, 0 (element 0)
    0xE00C_2000, 0x8003_0600, // buffer_load_format_xyzw v[6:9], v0, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE078_0020, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0 offset:32
    0xBF81_0000, // s_endpgm
];

/// Lane 0 adds 5 to element 1 of entry 0 (`buffer_atomic_add ... idxen glc`, which returns the old
/// value), then loads element 1 typed (`buffer_load_format_x ... idxen`), and writes the old value
/// and the loaded one to entry 1 at bytes 0 and 4.
const CS_TYPED_ATOMIC_ADD: &[u32] = &[
    0x7DA4_0080, // v_cmpx_eq_u32 0, v0
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E00_0281, // v_mov_b32 v0, 1 (element 1)
    0x7E04_0285, // v_mov_b32 v2, 5
    0xE0C8_6000, 0x8003_0200, // buffer_atomic_add v2, v0, s[12:15], 0 idxen glc
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE000_2000, 0x8003_0300, // buffer_load_format_x v3, v0, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8004_0200, // buffer_store_dword v2, off, s[16:19], 0
    0xE070_0004, 0x8004_0300, // buffer_store_dword v3, off, s[16:19], 0 offset:4
    0xBF81_0000, // s_endpgm
];

/// Typed buffer views that start inside a 16-byte unit (Metal's texture-buffer alignment): an
/// `R16_UINT` view whose first element is at byte 2, an `R32G32_FLOAT` view at byte 8 and an
/// `R32_UINT` view at byte 4 (all `FirstElement = 1`). The irradiance cache's ray records and
/// probe lists are views like these (r190 `Rg32Float` at `0x83aee88`, r195 `R16Uint` at
/// `0x84c1dd2`). Typed loads must read the title's elements and typed stores must land in its
/// memory, at the view's elements, not the 16-byte unit's; the R32 view's atomics too. Before the
/// fix `write_typed_buffer` gave such views a raw entry with no texture:
/// loads read 0 and stores went nowhere.
#[test]
fn typed_views_that_start_inside_a_16_byte_unit_read_and_write_the_titles_elements() {
    let mut uav0 = [0u8; 32];
    uav0[0] = 0x41;
    uav0[4..6].copy_from_slice(&[3, 3]);
    uav0[16] = 1;
    uav0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav1 = uav0;
    uav1[8] = 8; // +8 dwords = +32 bytes (entry 1)
    let c_fmt = crate::pipeline::test_compute_container(CS_FMT_STORE_THEN_LOAD_BOTH, &[uav0, uav1], 7);
    let cs_fmt = shaders::translate(&c_fmt).unwrap();
    let c_atomic = crate::pipeline::test_compute_container(CS_TYPED_ATOMIC_ADD, &[uav0, uav1], 7);
    let cs_atomic = shaders::translate(&c_atomic).unwrap();
    assert!(crate::native::list::Binding::of(&cs_fmt).typed_buffers);
    assert!(crate::native::list::Binding::of(&cs_atomic).typed_buffers);

    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1; // BUFFER
    // Entry 1: a raw UAV of 1024 dwords at `VA_A + 0x1000` (pool offset 0x2_1000).
    let mut raw_out = [0u32; 16];
    (raw_out[1], raw_out[4], raw_out[8]) = (1, 1024, 1);
    [raw_out[10], raw_out[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &raw_out, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    // Entry 0: a typed UAV of `format` over `VA_A` (pool offset 0x2_0000), first element 1.
    let typed_view = |t: &Title<Metal>, format: u32| {
        let mut view = [0u32; 16];
        (view[0], view[1], view[2], view[4]) = (format, 1, 1, 8);
        [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
        assert!(t.host.mirror(start).unwrap());
    };
    let run = |t: &mut Title<Metal>, cs: &HostShader, label: &str| {
        let Pipe::Compute(pso) = t.compute_pipe(cs, label) else { panic!("{:?}", t.shaders) };
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(t.shaders.refusals(), 0, "{label}: {:?}", t.shaders.refused);
    };
    let mut failures = Vec::new();
    let mut check = |what: &str, got: Vec<u32>, want: Vec<u32>| {
        if got != want {
            failures.push(format!("{what}: {got:08x?}, want {want:08x?}"));
        }
    };

    // R16_UINT (57): elements are the halves after byte 0x2_0000's first; element 0 of the view is
    // 0x2222 (bytes 2-3), element 1 is 0x3333 (bytes 4-5).
    f.put(0x2_0000, &[0x2222_1111u32, 0x4444_3333, 0x6666_5555, 0x8888_7777]);
    f.put(0x2_1000, &[0u32; 16]);
    f.put(0x2_1800, &[0x0000_ABCDu32, 0, 0, 1]);
    typed_view(&t, 57);
    run(&mut t, &cs_fmt, "R16_UINT at byte 2");
    check("R16_UINT at byte 2: memory", f.get(0x2_0000, 4), vec![0x2222_1111, 0x4444_ABCD, 0x6666_5555, 0x8888_7777]);
    check("R16_UINT at byte 2: element 1 loaded", f.get(0x2_1000, 1), vec![0xABCD]);
    check("R16_UINT at byte 2: element 0 loaded", f.get(0x2_1020, 1), vec![0x2222]);

    // R32G32_FLOAT (16): element 0 of the view is bytes 8-15, element 1 bytes 16-23.
    let (e0, e1) = ([0.25f32, 4.0].map(f32::to_bits), [1.5f32, -2.0].map(f32::to_bits));
    f.put(0x2_0000, &[0x1111_1111u32, 0x2222_2222, e0[0], e0[1], 0, 0, 0x7777_7777, 0x8888_8888]);
    f.put(0x2_1000, &[0u32; 16]);
    f.put(0x2_1800, &[e1[0], e1[1], 0, 0]);
    typed_view(&t, 16);
    run(&mut t, &cs_fmt, "R32G32_FLOAT at byte 8");
    check(
        "R32G32_FLOAT at byte 8: memory",
        f.get(0x2_0000, 8),
        vec![0x1111_1111, 0x2222_2222, e0[0], e0[1], e1[0], e1[1], 0x7777_7777, 0x8888_8888],
    );
    check("R32G32_FLOAT at byte 8: element 1 loaded", f.get(0x2_1000, 2), e1.to_vec());
    check("R32G32_FLOAT at byte 8: element 0 loaded", f.get(0x2_1020, 2), e0.to_vec());

    // R32_UINT (42): element 0 of the view is bytes 4-7 (10), element 1 bytes 8-11 (100).
    f.put(0x2_0000, &[7u32, 10, 100, 1000]);
    f.put(0x2_1000, &[0u32; 16]);
    typed_view(&t, 42);
    run(&mut t, &cs_atomic, "R32_UINT at byte 4");
    check("R32_UINT at byte 4: memory after the add", f.get(0x2_0000, 4), vec![7, 10, 105, 1000]);
    check("R32_UINT at byte 4: old value and element 1 loaded", f.get(0x2_1000, 2), vec![100, 105]);

    // The same atomic through an aligned R32_UINT view (first element 0 at byte 0): the add and
    // the typed load of the same element agree.
    f.put(0x2_0000, &[7u32, 10, 100, 1000]);
    f.put(0x2_1000, &[0u32; 16]);
    let mut view = [0u32; 16];
    (view[0], view[1], view[4]) = (42, 1, 8);
    [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    run(&mut t, &cs_atomic, "R32_UINT at byte 0");
    check("R32_UINT at byte 0: memory after the add", f.get(0x2_0000, 4), vec![7, 15, 100, 1000]);
    check("R32_UINT at byte 0: old value and element 1 loaded", f.get(0x2_1000, 2), vec![10, 15]);

    assert!(failures.is_empty(), "{}", failures.join("\n"));
    drop(records);
}

/// Lane 0 reads four dwords of data (byte 2048 of the raw entry 1) and three element indices
/// (bytes 2064, 2068, 2072); stores the data typed at the first index of entry 0
/// (`buffer_store_format_xyzw ... idxen`), then loads entry 0 typed at the second and third
/// indices (`buffer_load_format_xyzw ... idxen`) and writes them to entry 1 at bytes 0 and 32.
const CS_TYPED_STORE_AT_LOAD_AT: &[u32] = &[
    0x7DA4_0080, // v_cmpx_eq_u32 0, v0
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE038_0800, 0x8004_0100, // buffer_load_dwordx4 v[1:4], off, s[16:19], 0 offset:2048
    0xE030_0810, 0x8004_0A00, // buffer_load_dword v10, off, s[16:19], 0 offset:2064
    0xE030_0814, 0x8004_0B00, // buffer_load_dword v11, off, s[16:19], 0 offset:2068
    0xE030_0818, 0x8004_0C00, // buffer_load_dword v12, off, s[16:19], 0 offset:2072
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE01C_2000, 0x8003_010A, // buffer_store_format_xyzw v[1:4], v10, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE00C_2000, 0x8003_060B, // buffer_load_format_xyzw v[6:9], v11, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE078_0000, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0
    0xE00C_2000, 0x8003_060C, // buffer_load_format_xyzw v[6:9], v12, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE078_0020, 0x8004_0600, // buffer_store_dwordx4 v[6:9], off, s[16:19], 0 offset:32
    0xBF81_0000, // s_endpgm
];

/// One format of [`typed_views_of_every_format_and_offset_keep_to_their_own_elements`]: DXGI
/// format, bytes an element, channels, and how a channel is held (`'u'` unsigned integer, `'f'`
/// 32-bit float, `'h'` half, `'n'` 8-bit unorm).
const TYPED_CASES: &[(&str, u32, usize, usize, char)] = &[
    ("R32_UINT", 42, 4, 1, 'u'),
    ("R32_FLOAT", 41, 4, 1, 'f'),
    ("R32G32_FLOAT", 16, 8, 2, 'f'),
    ("R32G32_UINT", 17, 8, 2, 'u'),
    ("R16_UINT", 57, 2, 1, 'u'),
    ("R16G16_UINT", 36, 4, 2, 'u'),
    ("R16_FLOAT", 54, 2, 1, 'h'),
    ("R16G16_FLOAT", 34, 4, 2, 'h'),
    ("R16G16B16A16_FLOAT", 10, 8, 4, 'h'),
    ("R8_UINT", 62, 1, 1, 'u'),
    ("R8G8B8A8_UINT", 30, 4, 4, 'u'),
    ("R8G8B8A8_UNORM", 28, 4, 4, 'n'),
];

/// Typed buffer views of every format the irradiance cache and its neighbours use, at an aligned
/// start (16 bytes), at every element start inside a 16-byte unit (the element offset in
/// the entry's metadata), and inside an element (still a raw entry), in a module converted with
/// `IRCompilerSupportUnAlignedTypedBuffers` (as every module with typed buffers is now). For each:
/// a store at element 3 lands there and nowhere else; loads of the first and last element read
/// the title's; a store one past the end changes nothing (neither the view's last element nor
/// the bytes after it) and a load there reads 0, and so for element 0xffffffff (no wrap into the
/// bytes before the view); the element offset never exceeds 15 elements
/// (the 16-byte unit), far below the metadata's 255. A view inside an element keeps the old
/// raw-entry behaviour: loads read 0 and stores go nowhere.
#[test]
fn typed_views_of_every_format_and_offset_keep_to_their_own_elements() {
    let mut uav0 = [0u8; 32];
    uav0[0] = 0x41;
    uav0[4..6].copy_from_slice(&[3, 3]);
    uav0[16] = 1;
    uav0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav1 = uav0;
    uav1[8] = 8;
    let cs = shaders::translate(&crate::pipeline::test_compute_container(CS_TYPED_STORE_AT_LOAD_AT, &[uav0, uav1], 7)).unwrap();
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut raw_out = [0u32; 16];
    (raw_out[1], raw_out[4], raw_out[8]) = (1, 1024, 1);
    [raw_out[10], raw_out[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &raw_out, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "typed store and loads") else { panic!("{:?}", t.shaders) };

    let half = |v: f32| -> u16 {
        // Exact for the values used (small multiples of 1/4).
        let b = v.to_bits();
        if v == 0.0 { return 0 }
        let s = (b >> 16) & 0x8000;
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
        (s | (e as u32) << 10 | (b >> 13) & 0x3ff) as u16
    };
    // Channel c of grid element j (title memory from the base, in elements), as the GPU returns it.
    let value = |kind: char, j: usize, c: usize| -> u32 {
        match kind {
            'u' => ((j * 4 + c) % 200 + 1) as u32,
            'f' | 'h' => (((j * 4 + c) % 64) as f32 * 0.25 + 0.5).to_bits(),
            _ => ((((j * 4 + c) * 7) % 256) as f32 / 255.0).to_bits(),
        }
    };
    let encode = |kind: char, eb: usize, n: usize, v: &[u32]| -> Vec<u8> {
        let cb = eb / n;
        let mut out = Vec::new();
        for &x in &v[..n] {
            match (kind, cb) {
                ('f', 4) | ('u', 4) => out.extend(x.to_le_bytes()),
                ('h', 2) => out.extend(half(f32::from_bits(x)).to_le_bytes()),
                ('u', 2) => out.extend((x as u16).to_le_bytes()),
                ('u', 1) => out.push(x as u8),
                ('n', 1) => out.push((f32::from_bits(x) * 255.0).round() as u8),
                _ => unreachable!(),
            }
        }
        out
    };
    let base = 0x2_0000usize;
    let mut failures = Vec::new();
    for &(name, dxgi, eb, n, kind) in TYPED_CASES {
        let grid = 64usize;
        let elem = |j: usize| (0..4).map(|c| value(kind, j, c)).collect::<Vec<u32>>();
        let memory: Vec<u8> = (0..grid).flat_map(|j| encode(kind, eb, n, &elem(j))).collect();
        // Element starts at and inside the 16-byte unit at base + 32, then one inside an element.
        let mut starts: Vec<(usize, bool)> = (0..16 / eb.min(16)).map(|k| (32 + k * eb, true)).collect();
        if eb > 1 {
            starts.push((32 + 1, false));
        }
        for (offset, own) in starts {
            let first = offset / eb; // grid element of the view's element 0 (exact when `own`)
            let count = 8usize;
            let data: Vec<u32> = match kind {
                'u' => vec![0x5A, 0x3C, 0x7E, 0x11],
                'n' => vec![1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0],
                _ => vec![1.5f32.to_bits(), (-2.0f32).to_bits(), 0.25f32.to_bits(), 4.0f32.to_bits()],
            };
            let mut view = [0u32; 16];
            (view[0], view[1], view[4]) = (dxgi, 1, count as u32);
            [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A + offset as u64);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
            assert!(t.host.mirror(start).unwrap());
            let label = format!("{name} at byte {offset}");
            // Index 0xffffffff (-1): past the end on the console; with an element offset the
            // texture index wraps to `skip - 1`, inside the 16-byte unit before the view (another
            // object's bytes) unless the bounds check comes first.
            for (store, loads) in [(3usize, [0usize, count - 1]), (count, [count, 1]), (u32::MAX as usize, [u32::MAX as usize, 2])] {
                f.put(base, &memory);
                f.put(0x2_1000, &[0u32; 16]);
                let mut params = data.clone();
                params.extend([store as u32, loads[0] as u32, loads[1] as u32, 0]);
                f.put(0x2_1800, &params);
                let mut l = NativeList::default();
                l.set_heaps(Some(&heap), None);
                l.set_compute_pipeline(&pso);
                l.set_compute_root_table(0, &heap, 0);
                l.dispatch(1, 1, 1).unwrap();
                super::run(&t.host, &[&l]);
                let after = f.get(base, memory.len() / 4);
                let after: Vec<u8> = after.iter().flat_map(|w| w.to_le_bytes()).collect();
                let mut want_mem = memory.clone();
                if own && store < count {
                    let at = offset + store * eb;
                    want_mem[at..at + eb].copy_from_slice(&encode(kind, eb, n, &data));
                }
                if after != want_mem {
                    let diff: Vec<usize> = (0..want_mem.len()).filter(|&i| after[i] != want_mem[i]).collect();
                    failures.push(format!("{label}: store at {store}: bytes changed {:?}..{:?} ({} bytes), want {}", diff.first(), diff.last(), diff.len(), if own && store < count { "only the stored element" } else { "none" }));
                }
                let got = f.get(0x2_1000, 16);
                for (k, &li) in loads.iter().enumerate() {
                    let want: Vec<u32> = if !own {
                        // A raw entry has no texture: loads read 0.
                        vec![0; n]
                    } else if li >= count {
                        vec![0; n]
                    } else if li == store {
                        // What the store wrote, as the format holds it.
                        match kind {
                            'n' => data[..n].iter().map(|&x| ((f32::from_bits(x) * 255.0).round() / 255.0).to_bits()).collect(),
                            _ => data[..n].to_vec(),
                        }
                    } else {
                        elem(first + li)[..n].to_vec()
                    };
                    let have = &got[k * 8..k * 8 + n];
                    let close = have.iter().zip(&want).all(|(&h, &w)| h == w || kind == 'n' && (f32::from_bits(h) - f32::from_bits(w)).abs() < 1e-6);
                    if !close {
                        failures.push(format!("{label}: load of element {li} (after a store at {store}): {have:08x?}, want {want:08x?}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    drop(records);
}


/// A compute program (32 lanes) that stores four dwords per lane through the writable buffer view
/// in its table at user data 4, by element index (`idxen`, the lane): `0x100 + lane`, `0x200 +
/// lane`, `0x300 + lane`, `0x400 + lane`. `store` is the store's two words. Assembled with llvm-mc
/// (gfx1030).
fn cs_store(store: &[u32]) -> Vec<u32> {
    vec![
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0x4A02_00FF, 0x0000_0100, // v_add_nc_u32 v1, 0x100, v0
        0x4A04_00FF, 0x0000_0200, // v_add_nc_u32 v2, 0x200, v0
        0x4A06_00FF, 0x0000_0300, // v_add_nc_u32 v3, 0x300, v0
        0x4A08_00FF, 0x0000_0400, // v_add_nc_u32 v4, 0x400, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ]
    .into_iter()
    .chain(store.iter().copied())
    .chain([0xBF81_0000]) // s_endpgm
    .collect()
}
/// `v_lshlrev_b32 v5, 4, v0; buffer_store_dwordx4 v[1:4], v5, s[12:15], 0 offen`: the control,
/// by byte offset through a raw view.
const STORE_DWORDX4_OFFEN: [u32; 3] = [0x340A_0084, 0xE078_1000, 0x8003_0105];
/// `buffer_store_format_xyzw v[1:4], v0, s[12:15], 0 idxen`
const STORE_FORMAT_XYZW: [u32; 2] = [0xE01C_2000, 0x8003_0100];
/// `buffer_store_dwordx4 v[1:4], v0, s[12:15], 0 idxen`
const STORE_DWORDX4: [u32; 2] = [0xE078_2000, 0x8003_0100];

/// #255: stores by element index (`idxen`) through a structured (16-byte) or typed
/// (`R32G32B32A32_UINT`) writable buffer view, made the way the title makes them (through
/// `CreateUnorderedAccessView`'s description, not descriptor words by hand), with
/// `buffer_store_format_xyzw` and with `buffer_store_dwordx4`, against a raw view stored by byte
/// offset as the control.
///
/// On main 2a3b03d1 the control stored all 128 dwords and the four indexed cases stored none,
/// anywhere in the pool: the loss was not the formatted store's. A table entry from FSPX metadata
/// gives no stride, so the translation reads the view's stride from the host's view-stride table
/// (`VIEW_STRIDES`), which only the D3D12 host bound then; the native host now binds it too
/// (`NativeHost::view_strides`, #264), and every row stores all 128.
#[test]
fn formatted_and_dword_stores_through_structured_and_typed_buffer_views() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let want: Vec<u32> = (0..32u32).flat_map(|l| [0x100 + l, 0x200 + l, 0x300 + l, 0x400 + l]).collect();
    // (what, DXGI format, structure stride, view flags, elements, stores)
    let idx: &[(&str, &[u32])] = &[("buffer_store_format_xyzw", &STORE_FORMAT_XYZW), ("buffer_store_dwordx4", &STORE_DWORDX4)];
    let views: [(&str, u32, u32, u32, u32, &[(&str, &[u32])]); 3] = [
        ("raw (control)", 0, 0, 1, 128, &[("buffer_store_dwordx4 offen", &STORE_DWORDX4_OFFEN)]),
        ("structured 16-byte", 0, 16, 0, 32, idx),
        ("typed R32G32B32A32_UINT", 3, 0, 0, 32, idx),
    ];
    let mut report = Vec::new();
    for (what, format, stride, flags, elements, stores) in views {
        for &(store_name, store) in stores {
            f.put(0x2_0000, &[0u32; 128]);
            let c = crate::pipeline::test_compute_container(&cs_store(store), &[uav], 7);
            let cs = shaders::translate(&c).unwrap();
            let records = vec![0u32; 8];
            let start = records.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, start, 1).unwrap();
            let mut resource = [0u32; 14];
            resource[0] = 1;
            // D3D12_UNORDERED_ACCESS_VIEW_DESC: format, BUFFER, the elements, the stride, the flags.
            let mut view = [0u32; 16];
            (view[0], view[1], view[4], view[5], view[8]) = (format, 1, elements, stride, flags);
            [view[10], view[11]] = super::addr_tests::halves(super::addr_tests::VA_A);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
            assert!(t.host.mirror(start).unwrap(), "{what}");
            let Pipe::Compute(pso) = t.compute_pipe(&cs, "store") else { panic!("{:?}", t.shaders) };
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), None);
            l.set_compute_pipeline(&pso);
            l.set_compute_root_table(0, &heap, 0);
            l.dispatch(1, 1, 1).unwrap();
            super::run(&t.host, &[&l]);
            let got = f.get(0x2_0000, 128);
            let right = got.iter().zip(&want).filter(|(a, b)| a == b).count();
            report.push(format!("{what} {store_name}: {right}/128 dwords right, first {:x?}", &got[..4]));
            drop(records);
        }
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let bad: Vec<_> = report.iter().filter(|r| !r.contains(" 128/128 ")).collect();
    assert!(bad.is_empty(), "{report:#?}");
}

/// `BAREMETAL_TRACE_IC`'s snapshot (`ic_trace::copy_view`): a typed view is copied on the GPU, in
/// list order after a dispatch that writes it, into a row of an `R32Uint` texture of the host's
/// own, and read back from its first element; a row no copy reaches keeps the fill. The dispatch
/// adds 5 to element 1 of the view (`CS_TYPED_ATOMIC_ADD`): the copy shows the value after it.
#[test]
fn the_irradiance_cache_trace_copies_a_view_after_the_dispatch_that_writes_it() {
    use crate::native::host::EntryView;
    use crate::native::ic_trace::{ROW_WORDS, UNWRITTEN, copy_view, view_words};
    use super::addr_tests::{Fixture, VA_A, halves};
    let mut uav0 = [0u8; 32];
    uav0[0] = 0x41;
    uav0[4..6].copy_from_slice(&[3, 3]);
    uav0[16] = 1;
    uav0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut uav1 = uav0;
    uav1[8] = 8;
    let cs = shaders::translate(&crate::pipeline::test_compute_container(CS_TYPED_ATOMIC_ADD, &[uav0, uav1], 7)).unwrap();
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let records = vec![0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    // Entry 1: a raw view of 1,024 dwords at VA_A + 0x1000.
    let mut raw_out = [0u32; 16];
    (raw_out[1], raw_out[4], raw_out[8]) = (1, 1024, 1);
    [raw_out[10], raw_out[11]] = halves(VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &raw_out, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    // Entry 0: R32_UINT, first element 4 (byte 16), 8 elements.
    let mut view = [0u32; 16];
    (view[0], view[1], view[2], view[4]) = (42, 1, 4, 8);
    [view[10], view[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    f.put(0x2_0000, &[7u32, 10, 100, 1000, 11, 12, 13, 14, 15, 16, 17, 18]);

    let Pipe::Compute(pso) = t.compute_pipe(&cs, "atomic") else { panic!("{:?}", t.shaders) };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    let entry = t.host.entry_view(l.compute_args(), 0, 0).expect("entry 0 is a buffer view");
    assert!(matches!(entry, EntryView::Buffer { addr, size: 32, element: 4, format: Some(Format::R32Uint) } if addr == VA_A + 16), "{entry:?}");
    let mut desc = TextureDesc::d2(Format::R32Uint, ROW_WORDS, 2);
    desc.mips = 1;
    let tex = t.host.texture(&desc).unwrap();
    let fill: Vec<u8> = std::iter::repeat_n(UNWRITTEN.to_le_bytes(), ROW_WORDS * 2).flatten().collect();
    t.host.backend.upload_texture(&tex, 0, 0, &fill, ROW_WORDS * 4, fill.len());
    let region = copy_view(&mut l, &tex, 1, "counters", entry).expect("a region");
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let mut raw = vec![0u8; ROW_WORDS * 4 * 2];
    let n = raw.len();
    t.host.backend.read_texture(&tex, 0, 0, &mut raw, ROW_WORDS * 4, n);
    let (words, landed) = view_words(&raw, 1, &region);
    assert!(landed);
    assert_eq!(&words[..8], [11, 17, 13, 14, 15, 16, 17, 18]);
    assert_eq!(f.get(0x2_1000, 2), [12, 17], "the old value and the one loaded after the add");
    let unreached = crate::native::ic_trace::Region { skip: 0, len: 64, ..region.clone() };
    assert!(!view_words(&raw, 0, &unreached).1, "row 0 keeps the fill");
    drop(records);
}

/// A compute program's 64-bit image atomic (`image_atomic_umax` of two dwords, as the alpha
/// prepasses' `InterlockedMax` on R32G32_UINT views): on a GPU without such atomics (Apple7) the
/// host translates it under lock words and the pipeline is made, where Metal used to refuse it
/// at creation ("Unsupported i64 atomic operation", #117). The lock words the host binds start
/// free. On a GPU with the atomics the program keeps them and needs no lock words.
#[test]
fn a_64_bit_image_atomic_makes_a_pipeline_on_this_gpu() {
    const CS_UMAX_64: &[u32] = &[
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF40C_0405, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0285, // v_mov_b32 v2, 5 (low dword)
        0x7E06_0281, // v_mov_b32 v3, 1 (high dword)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF05C_1308, 0x0004_0200, // image_atomic_umax v[2:3], v[0:1], s[16:23] dmask:0x3 dim:2D
        0xBF81_0000, // s_endpgm
    ];
    let cs = shaders::translate(&view_address_container(CS_UMAX_64)).unwrap();
    let locks = shaders::options().atomic_locks;
    assert_eq!(cs.view_marks, locks, "lock words only under locks: {cs:?}");
    let Some(mut t) = title() else { return };
    let Pipe::Compute(_pso) = t.compute_pipe(&cs, "64-bit image atomic") else {
        panic!("refused: {:?}", t.shaders.refused)
    };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    if locks {
        let words = t.host.lock_words().unwrap();
        let bytes = baremetal_shader::emit::VIEW_WRITES_BYTES as usize;
        // SAFETY: the host's own mapped buffer of at least `bytes` bytes, not in use by the GPU.
        let all = unsafe { std::slice::from_raw_parts(words.ptr(), bytes) };
        assert!(all.iter().all(|&b| b == 0), "the lock words start free");
    }
}

/// An `own_buffer` released while a Metal command buffer reading it (both via a heap descriptor
/// and via direct buffer copy) is still in flight on the GPU:
/// 1. `release_resource` clears the heap entry immediately (`cleared() == 1`).
/// 2. `defer_or_return_memory` keeps the backing pages mapped while the command buffer waits on
///    its gate fence (`!freed`).
/// 3. Once the gate fence is signalled, the GPU reads the exact magic words without faulting, and
///    `take_ready_memory` returns the `RawMemory` to be freed on the host thread after Metal's
///    no-copy deallocator fires (`freed`).
#[test]
fn own_buffer_released_while_metal_cb_is_in_flight_stays_mapped_and_clears_heap() {
    use baremetal_backend::backend::ComputeBackend;
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

    let Some(t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    f.put(0x2_1000, &[0u32; 4]);

    let freed = Arc::new(AtomicBool::new(false));
    let raw = {
        let flag = freed.clone();
        crate::resource::RawMemory::zeroed_with_drop(65536, 65536, move || {
            flag.store(true, Ordering::Release);
        })
    };
    let magic = [0xDEAD_BEEFu32, 0xCAFE_BABE, 0x1357_9BDF, 0x2468_ACE0];
    // SAFETY: `raw` is a live 64 KiB page-aligned zeroed allocation; GPU work has not started.
    unsafe {
        std::ptr::copy_nonoverlapping(magic.as_ptr(), raw.as_ptr().cast::<u32>(), magic.len());
    }
    let own_addr = raw.address();
    const OWN_KEY: usize = 0x7000_BEEF;
    t.host.register_own_buffer(OWN_KEY, own_addr, 65536);

    // Mirror the own_buffer into a descriptor heap slot as well, so both heap residency and
    // direct command-buffer retention are exercised on real Metal hardware.
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    crate::descriptor::record(start, crate::descriptor::View::Constant(own_addr, 64));
    assert!(t.host.mirror(start).unwrap());

    let queue = t.host.backend.create_queue().unwrap();
    let gate = Rc::new(t.host.backend.create_fence(0).unwrap());
    let done = t.host.backend.create_fence(0).unwrap();

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.copy_buffer_region(super::addr_tests::VA_A + 0x1000, own_addr, 16);
    t.host
        .execute(&queue, &[&list], &[(&gate, 1)], &[(&done, 1)])
        .unwrap();

    // Release the own_buffer and hand its backing RawMemory over while the Metal CB is blocked on `gate`.
    t.host.release_resource(OWN_KEY);
    assert_eq!(t.host.cleared(), 1, "own_buffer heap entry must clear on resource release");
    assert!(
        t.host.defer_or_return_memory(raw).is_none(),
        "backing memory must be deferred while the Metal command buffer is in flight"
    );
    assert!(t.host.take_ready_memory().is_empty());
    assert!(!freed.load(Ordering::Acquire), "pages must stay mapped while GPU work is in flight");

    // Let the in-flight Metal CB run and wait for completion.
    t.host.backend.signal(&gate, 1);
    assert!(t.host.backend.wait(&done, 1, 10_000), "Metal command buffer did not finish");
    assert_eq!(
        f.get(0x2_1000, 4),
        magic,
        "GPU copy from deferred own_buffer must read the exact bytes without faulting"
    );

    // Metal tears down the finished command buffer asynchronously on GCD; poll briefly for its
    // no-copy deallocator block to flip `released` and let `take_ready_memory` reclaim `raw`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut reclaimed = Vec::new();
    while std::time::Instant::now() < deadline {
        reclaimed = t.host.take_ready_memory();
        if !reclaimed.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(reclaimed.len(), 1, "deferred RawMemory must become ready after Metal releases the buffer");
    drop(reclaimed);
    assert!(freed.load(Ordering::Acquire), "RawMemory::drop must run once reclaimed");
    drop(records);
}

/// A vertex shader of two triangles (vertices 0-2 and 3-5) that cover the target between them and
/// meet on its diagonal, with the instance as parameter 0. Under 4 samples a pixel on the diagonal
/// is shaded for both triangles, each covering other samples of it.
const SPLIT: &[u32] = &[
    0x7E18_0303, // v_mov_b32 v12, v3 (the instance, before v3 is written)
    0x7E14_029A, // v_mov_b32 v10, 26 (x is 1 for vertices 1, 3, 4)
    0x7E16_02B4, // v_mov_b32 v11, 52 (y is 1 for vertices 2, 4, 5)
    0x2C14_1500, // v_lshrrev_b32 v10, v0, v10
    0x2C16_1700, // v_lshrrev_b32 v11, v0, v11
    0x3614_1481, // v_and_b32 v10, 1, v10
    0x3616_1681, // v_and_b32 v11, 1, v11
    0x7E14_0D0A, // v_cvt_f32_u32 v10, v10
    0x7E16_0D0B, // v_cvt_f32_u32 v11, v11
    0x0614_150A, // v_add_f32 v10, v10, v10
    0x0616_170B, // v_add_f32 v11, v11, v11
    0x0604_14F3, // v_add_f32 v2, -1.0, v10
    0x0606_16F3, // v_add_f32 v3, -1.0, v11
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_0201, 0x0000_000C, // exp param0 v12
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// 64-bit maxima at each pixel of a 64x64 R32G32_UINT view by `write` (GFX10 code from v[0:1], the
/// pixel, and v[6:7], its value), 256 instances of [`SPLIT`] deep, without a render target (4
/// samples) or with one (1): the texels that do not hold the exact maximum, and how many of them
/// are on the triangles' shared edge.
fn wrong_maxima(write: &[u32], target: bool) -> Option<(usize, usize)> {
    const N: usize = 64;
    const DEEP: u64 = 256;
    let mut ps = vec![
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0101, 0xFA00_0040, // s_load_dwordx8 s[4:11], s[2:3], 0x40
        0x7E00_0F02, // v_cvt_u32_f32 v0, v2 (x)
        0x7E02_0F03, // v_cvt_u32_f32 v1, v3 (y)
        0xC822_0002, // v_interp_mov_f32 v8, p0, attr0.x (the instance)
        0x1612_10FF, 167, // v_mul_u32_u24 v9, 167, v8
        0x4A12_1300, // v_add_nc_u32 v9, v0, v9
        0x1614_0283, // v_mul_u32_u24 v10, 3, v1
        0x4A12_130A, // v_add_nc_u32 v9, v10, v9
        0x360E_12FF, 0xFF, // v_and_b32 v7, 0xff, v9 (high dword)
        0x7E0C_0308, // v_mov_b32 v6, v8 (low dword)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    ps.extend(write);
    ps.extend([0xF800_1890, 0, 0xBF81_0000]); // exp null, off, off, off, off done vm; s_endpgm
    let code: Vec<u8> = ps.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    // PERSP_CENTER, POS_X, POS_Y.
    let ena = Some(1 << 1 | 3 << 8);
    let c = baremetal_shader::emit::graphics::container_with_inputs(HwStage::Ps, &code, &meta, ena, None).unwrap();
    // Locks on, as on a GPU without the atomics, whatever this one has.
    let o = baremetal_shader::emit::Options { atomic_locks: true, ..shaders::options() };
    let ps = baremetal_shader::emit::translate_with(&c, o).unwrap();
    assert!(!ps.view_marks, "no lock words");
    let vs = translate(HwStage::Vs, SPLIT);
    let mut t = title()?;
    let heap = Heap::new(&t);
    let mut desc = TextureDesc::d2(Format::Rg32Uint, N, N);
    desc.unordered_access = true;
    let tex = t.host.texture(&desc).unwrap();
    t.host.backend.upload_texture(&tex, 0, 0, &vec![0; N * N * 8], N * 8, N * N * 8);
    let key = 0x4EA9_0002;
    t.host.register_texture(key, &tex);
    // DXGI_FORMAT_R32G32_UINT, D3D12_UAV_DIMENSION_TEXTURE2D, mip 0.
    let slot = heap._records.as_ptr() as u64 + 64;
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &[17u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], slot);
    assert!(t.host.mirror(slot).unwrap());
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, N, N);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let formats = if target { vec![Format::Rgba8Unorm] } else { vec![] };
    let state = Graphics::guess_base().for_draw(formats, None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "64-bit maximum") else {
        panic!("{:?}", t.shaders);
    };
    let mut list = NativeList::default();
    list.set_render_targets(if target { std::slice::from_ref(&color) } else { &[] }, None);
    list.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: N as f32, height: N as f32, min_depth: 0.0, max_depth: 1.0 }));
    list.set_heaps(Some(&heap.heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    // Two draws of one pass: the second one's pixels overlap the first one's.
    for _ in 0..2 {
        list.draw_instanced(6, DEEP as u32, 0, 0).unwrap();
    }
    super::run(&t.host, &[&list]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let mut out = vec![0u8; N * N * 8];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, N * 8, N * N * 8);
    let wrong = |x: usize, y: usize| {
        let want = (0..DEEP).map(|i| ((i * 167 + x as u64 + 3 * y as u64) & 0xFF) << 32 | i).max().unwrap();
        u64::from_le_bytes(out[(y * N + x) * 8..][..8].try_into().unwrap()) != want
    };
    let all = (0..N * N).filter(|i| wrong(i % N, i / N)).count();
    Some((all, (0..N).filter(|&k| wrong(k, k)).count()))
}

/// Overlapping pixels that each take a 64-bit maximum at their own pixel, through the ordered view
/// that replaces the lock words (`emit`, "Ordered atomics"): every texel holds the exact maximum,
/// also where the overlapping pixels cover other samples of it.
#[test]
fn own_pixel_64_bit_maxima_are_exact_without_locks() {
    // image_atomic_umax v[6:7], v[0:1], s[4:11] dmask:0x3 dim:2D
    let umax = [0xF05C_1308, 0x0001_0600];
    if !baremetal_metal::metal::raster_order_groups() {
        eprintln!("skipped: no raster order groups");
        return;
    }
    for target in [false, true] {
        let Some(wrong) = wrong_maxima(&umax, target) else { return };
        assert_eq!(wrong, (0, 0), "target {target}");
    }
}

