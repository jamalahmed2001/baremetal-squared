//! Hand-assembled GFX10 unit tests covering all 6 graphics shader refusal
//! classes (both positive sequences that must lower - across `wave32_host`
//! false/true where relevant - and genuinely unsupported variants that must
//! remain refused). Encodings assembled with `llvm-mc -mcpu=gfx1030` (plus
//! `-mattr=+wavefrontsize64` for wave64).

use super::container::SigElement;
use super::lower::{self, Lowered, Parts};
use super::{Options, graphics, translate_with};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, PsInput, ResourceType, RootParam, RootType, StageIo, Usage,
    UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `v_pk_fmac_f16` (VOP2) with a constant first source translates: an inline float constant is
/// its f16 in the low half and 0 in the high one, an integer one its 32-bit value, a literal its
/// two halves (llvm-mc's encodings for gfx1030). Values: `valu_tests`.
#[test]
fn packed_fmac_takes_constant_operands() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |fmac: &[u32]| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        ];
        code.extend_from_slice(fmac);
        code.extend([
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let table = [fspx_resource(3, 3, 0, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [1, 1, 1], true, &table);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    for fmac in [
        &[0x7800_00F2][..],          // v_pk_fmac_f16 v0, 1.0, v0
        &[0x7800_00C1],              // v_pk_fmac_f16 v0, -1, v0
        &[0x7800_00FF, 0x4000_3C00], // v_pk_fmac_f16 v0, 0x40003c00, v0
    ] {
        translate_with(&program(fmac), Options::default()).unwrap();
    }
}

/// Joins of values with no DXIL form are all found by one lowering pass, however many there are:
/// a pass for each made pixel shaders with some hundreds of them take 40 s instead of 0.2 s.
/// Here a branch's arm copies a descriptor's dword (nothing the host has) to 32 SGPRs, each
/// joined after it with what it held on entry and copied to a VGPR nothing reads.
#[test]
fn joins_without_a_value_are_found_in_one_pass() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |joins: u32| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBE8C_0380, // s_mov_b32 s12, 0
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0000 | joins, // s_cbranch_scc1 past the arm
        ];
        code.extend((0..joins).map(|k| 0xBE80_0308 | (20 + k) << 16)); // s_mov_b32 s(20 + k), s8
        code.extend((0..joins).map(|k| 0x7E00_0200 | (1 + k) << 17 | (20 + k))); // v_mov_b32 v(1 + k), s(20 + k)
        code.extend([
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let table = [fspx_resource(3, 3, 0, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [1, 1, 1], true, &table);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    for joins in [1, 32] {
        translate_with(&program(joins), Options::default()).unwrap();
        // The dword's value is a table read, so the joins need no further pass.
        assert_eq!(lower::PASSES.get(), 1, "{joins} joins");
    }
}

/// A buffer descriptor read only as numbers takes its record count (dword 2) and its format and
/// type word (dword 3) from the host's view addresses: the console compiler reads them to size a
/// loop (`GetDimensions`) or to make a raw view of a structured one (stride cleared, OOB_SELECT
/// set to raw). Both used to refuse the program ("a descriptor read only as data").
#[test]
fn a_buffer_descriptors_record_count_and_type_word_read_as_numbers_translate() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the results go to)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (an SRV read only as numbers)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_020E, // v_mov_b32 v0, s14 (record count)
        0x7E02_020F, // v_mov_b32 v1, s15 (format and type)
        0xE070_0000,
        0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        0xE070_0004,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        0xBF81_0000, // s_endpgm
    ];
    let table = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 1)];
    let part = fspx(&bytes_of(&code), 5 << 1, [1, 1, 1], true, &table);
    let shader = translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &part)]), Options::default())
        .expect("dwords 2 and 3 of a buffer descriptor read as numbers translate");
    assert!(shader.view_addresses, "they are read from the host's view addresses");
}

/// A typed buffer's record count (dword 2 read as a number) on the native Metal host comes from
/// the view addresses: the host view's size counts the elements a typed view at an unaligned
/// offset skips (#203; on Metal, `heap_tests::formatted_buffer_stores_and_loads_through_
/// structured_and_typed_uavs`). Nothing else binds the table for it: a raw buffer's size is
/// already right, and a typed load whose size is never read keeps its code. The view is the
/// second half of an eight-dword load and the results go to LDS, so no buffer descriptor's
/// dword 0 (which a buffer instruction's own read takes from the table) binds it instead.
#[test]
fn a_typed_buffers_record_count_on_the_metal_host_comes_from_the_view_addresses() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |load: u32, size: bool| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF40C_0202,
            0xFA00_0010, // s_load_dwordx8 s[8:15], s[4:5], 0x10 (the view: s[12:15], record 1)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            load,
            0x8003_0100, // ... v1, v0, s[12:15], 0 idxen
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
        ];
        if size {
            code.extend([
                0x7E04_020E, // v_mov_b32 v2, s14 (record count)
                0xD834_0004,
                0x0000_0200, // ds_write_b32 v0, v2 offset:4
            ]);
        }
        code.push(0xBF81_0000); // s_endpgm
        let table = [fspx_resource(3, 3, 8, 0, 4, 0)];
        // Five user SGPRs, one LDS block.
        let rsrc2 = 5 << 1 | 1 << 15;
        crate::dxbc::build(&[(FourCC::ACCC, &fspx(&bytes_of(&code), rsrc2, [1, 1, 1], true, &table))])
    };
    const FORMAT_X: u32 = 0xE000_2000; // buffer_load_format_x
    const DWORD: u32 = 0xE030_2000; // buffer_load_dword
    let tables = |load, size, options| {
        translate_with(&program(load, size), options)
            .unwrap_or_else(|e| panic!("{load:#x} {size}: {e}"))
            .view_addresses
    };
    let metal = Options { wave32_host: true, zero_copy_memory: true, ..Options::default() };
    assert!(tables(FORMAT_X, true, metal), "a typed view's size, on the Metal host");
    assert!(!tables(FORMAT_X, true, Options::default()), "D3D12: the host view's size");
    assert!(!tables(FORMAT_X, false, metal), "a typed load alone");
    assert!(!tables(DWORD, true, metal), "a raw view's size");
}

#[test]
fn guessed_pixel_computed_buffer_loads_use_title_memory() {
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // CBV, root constants in slot 0, live-in s0
    let code = [
        0x8004_9000, // s_add_u32 s4, s0, 16
        0x8205_8080, // s_addc_u32 s5, 0, 0
        0x8705_FF05,
        0x0000_FFFF, // s_and_b32 s5, s5, 0xffff
        0x8F06_9090, // s_lshl_b32 s6, 16, 16
        0x8805_0605, // s_or_b32 s5, s5, s6
        0xBE86_0384, // s_mov_b32 s6, 4
        0xBE87_03FF,
        0x0001_4FAC, // s_mov_b32 s7, 0x00014fac
        0xE034_3004,
        0x8001_0200, // buffer_load_dwordx2 v[2:3], v[0:1], s[4:7], 0 idxen offen offset:4
        0xF420_0202,
        0xFA00_000C, // s_buffer_load_dword s8, s[4:7], 12
        0x7E08_0208, // v_mov_b32 v4, s8
        0xF800_180F,
        0x0404_0302, // exp mrt0 v2, v3, v4, v4 done vm
        0xBF81_0000,
    ];
    let container = |code: &[u32]| graphics::container(HwStage::Ps, &bytes_of(code), &meta).unwrap();
    let options = Options { wave32_host: true, zero_copy_memory: true, ..Options::default() };
    for flags in [0x0001_4FAC, 0x3001_4FAC] {
        let mut code = code;
        code[8] = flags;
        let shader = translate_with(&container(&code), options).unwrap();
        assert!(shader.memory);
        assert!(!shader.memory_writes && !shader.heap);
        assert_eq!(shader.user_data.len(), 1);
        assert_eq!(shader.user_data[0].slot, 0);
    }
    let mut dynamic_count = code;
    dynamic_count[6] = 0xBE86_0300; // s_mov_b32 s6, s0
    assert!(translate_with(&container(&dynamic_count), options).unwrap().memory);
    assert!(translate_with(&container(&code), Options::default()).is_err());

    let mut swizzled = code;
    swizzled[5] = 0x8805_FF05; // s_or_b32 s5, s5, 0x80000000
    let mut swizzled = swizzled.to_vec();
    swizzled.insert(6, 0x8000_0000);
    let err = translate_with(&container(&swizzled), options).err().unwrap();
    assert!(err.to_string().contains("computed buffer descriptor with swizzling"), "{err}");
}

/// A guessed vertex shader's buffer descriptor built around a computed address reads title
/// memory through the page table too: the Metal host binds the table for the vertex stage.
#[test]
fn guessed_vertex_computed_buffer_loads_use_title_memory() {
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // CBV, root constants in slot 0, live-in s0
    let code = [
        0x8004_9000, // s_add_u32 s4, s0, 16
        0x8205_8080, // s_addc_u32 s5, 0, 0
        0x8705_FF05,
        0x0000_FFFF, // s_and_b32 s5, s5, 0xffff
        0x8F06_9090, // s_lshl_b32 s6, 16, 16
        0x8805_0605, // s_or_b32 s5, s5, s6
        0xBE86_0384, // s_mov_b32 s6, 4
        0xBE87_03FF,
        0x0001_4FAC, // s_mov_b32 s7, 0x00014fac
        0xE034_3004,
        0x8001_0200, // buffer_load_dwordx2 v[2:3], v[0:1], s[4:7], 0 idxen offen offset:4
        0xF420_0202,
        0xFA00_000C, // s_buffer_load_dword s8, s[4:7], 12
        0x7E08_0208, // v_mov_b32 v4, s8
        0xF800_08CF,
        0x0404_0302, // exp pos0 v2, v3, v4, v4 done
        0xBF81_0000,
    ];
    let container = graphics::container(HwStage::Vs, &bytes_of(&code), &meta).unwrap();
    let options = Options { wave32_host: true, zero_copy_memory: true, ..Options::default() };
    let shader = translate_with(&container, options).unwrap();
    assert!(shader.memory);
    assert!(!shader.memory_writes && !shader.heap);
    assert!(translate_with(&container, Options::default()).is_err());
}

#[test]
fn guessed_pixel_computed_subword_loads_use_title_memory() {
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2;
    let code = [
        0x8004_9000, // s_add_u32 s4, s0, 16
        0x8205_8080, // s_addc_u32 s5, 0, 0
        0x8705_FF05, 0x0000_FFFF, // s_and_b32 s5, s5, 0xffff
        0x8F06_9090, // s_lshl_b32 s6, 16, 16
        0x8805_0605, // s_or_b32 s5, s5, s6
        0xBE86_0384, // s_mov_b32 s6, 4
        0xBE87_03FF, 0x3001_4FAC, // s_mov_b32 s7, flags
        0xE020_3000, 0x8001_0200, // buffer_load_ubyte v2, v[0:1], s[4:7], 0 idxen offen
        0xF800_180F, 0x0202_0202, // exp mrt0 v2, v2, v2, v2 done vm
        0xBF81_0000,
    ];
    let translate = |words: &[u32], wave32_host| {
        let container = graphics::container(HwStage::Ps, &bytes_of(words), &meta).unwrap();
        translate_with(&container, Options { wave32_host, zero_copy_memory: true, ..Options::default() })
    };
    for wave32_host in [false, true] {
        for op in 8..=11 {
            for bounds in 0..4 {
                for offset in [0, 1, 2, 3, 15, 16, 4095] {
                    let mut words = code;
                    words[8] = 0x0001_4FAC | bounds << 28;
                    words[9] = 0xE000_3000 | op << 18 | offset;
                    let shader = translate(&words, wave32_host).unwrap();
                    assert!(shader.memory && !shader.memory_writes && !shader.heap);
                }
            }
        }
    }
    // Typed loads, stores and atomics must not gain support accidentally.
    for op in [0, 24, 26, 28, 50] {
        let mut words = code;
        words[9] = 0xE000_3000 | op << 18;
        assert!(translate(&words, true).is_err(), "opcode {op}");
    }
    for flags in [0x3081_4FAC, 0x7001_4FAC] {
        let mut words = code;
        words[8] = flags; // ADD_TID or non-buffer type
        assert!(translate(&words, true).is_err());
    }
    let mut swizzled = code.to_vec();
    swizzled[5] = 0x8805_FF05;
    swizzled.insert(6, 0x8000_0000);
    assert!(translate(&swizzled, true).is_err());
}

/// Exercise the graphics descriptor classification with a compute entry point
/// so the Windows test host can dispatch it and read back exact integer results.
/// This does not enable computed descriptors for production compute shaders.
pub(super) fn computed_subword_test_shader(op: u32, bounds: u32) -> super::HostShader {
    use crate::native::{ComputeIo, ResourceType, UsedResource};
    let words = [
        0xBE88_0300, // s_mov_b32 s8, s0 (base low)
        0x8709_FF01, 0x3FFF_FFFF, // s_and_b32 s9, s1, 0x3fffffff (base high + stride)
        0xBE8A_0302, // s_mov_b32 s10, s2 (record count)
        0xBE8B_03FF, 0x0001_4FAC | bounds << 28,
        0x7E00_0203, // v_mov_b32 v0, s3 (index)
        0x7E02_0204, // v_mov_b32 v1, s4 (vector offset)
        0xE000_3000 | op << 18, 0x0502_0200, // buffer_load_* v2, v[0:1], s[8:11], s5 idxen offen
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0303, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[6:7], 0
        0xBF8C_0000, // s_waitcnt
        0xE070_0000, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0
        0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs, wave64: false, vgprs: 4,
        layout: vec![root_const(0, 6), RootParam {
            root: RootType::Table, table_offset_dwords: 0, sgprs: 1,
            base_register: 0, user_data: 6, slot: 1,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0,
            lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 1,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [1, 1, 1] }),
        code: bytes_of(&words),
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track_graphics(&p, &native.layout, HwStage::Ps, Some(&st), true).unwrap();
    assert!(res.descriptors.iter().any(|d| matches!(d.source, resource::Source::BuiltMemory { .. })));
    let io = io::raise(&p, &native).unwrap();
    let l = lower::lower(&Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false, bias_as_gradients: false, narrow_waves: false,
        wave32_host: false, zero_copy_memory: true, volume_uav_range: false, view_marks: false,
        rect_list: false, copy_params: [0; 32], bvh_no_hit: false, builder_fenced: false,
    }).unwrap();
    super::HostShader {
        stage: HwStage::Cs, dxil: l.dxil, splits: l.splits, table_entries: l.table_entries,
        uses_hw_rt: false,
        user_data: l.user_data, samplers: l.samplers, static_samplers: vec![],
        root_cbvs: l.root_cbvs, root_srvs: l.root_srvs, root_uavs: l.root_uavs,
        memory: l.memory, memory_writes: l.memory_writes, view_addresses: l.view_addresses,
        sampler_words: l.sampler_words, heap: l.heap, heap_writes: l.heap_writes,
        view_marks: l.view_marks,
    }
}

#[test]
fn computed_subword_execution_fixtures_lower() {
    for op in 8..=11 {
        for bounds in 0..4 {
            assert!(computed_subword_test_shader(op, bounds).memory);
        }
    }
}

fn sig_el(
    name: &str,
    index: u32,
    kind: u8,
    comp: u8,
    interp: u8,
    row: Option<u32>,
    cols: u8,
) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp,
        row,
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_ps(
    words: &[u32],
    wave64: bool,
    layout: Vec<RootParam>,
    ps_inputs: Vec<PsInput>,
    input_addr: u32,
    db_shader_control: u32,
    inputs: Vec<SigElement>,
    wave32_host: bool,
) -> Result<Lowered, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64,
        vgprs: 16,
        layout,
        used: vec![],
        io: StageIo::Ps {
            inputs: ps_inputs,
            input_addr,
            db_shader_control,
            patches: vec![],
        },
        code: bytes_of(words),
    };
    let p = ir::build(&native.code, wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs,
        outputs: vec![sig_el("SV_Target", 0, 16, 9, 0, Some(0), 4)],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    })
}

fn lower_vs(
    words: &[u32],
    wave64: bool,
    layout: Vec<RootParam>,
    rect_list: bool,
) -> Result<Lowered, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64,
        vgprs: 16,
        layout,
        used: vec![],
        io: StageIo::Vs {
            inputs: vec![],
            outputs: vec![],
        },
        code: bytes_of(words),
    };
    let p = ir::build(&native.code, wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower_graphics(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![sig_el("SV_Position", 0, 3, 9, 0, Some(0), 4)],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    }, true)
}

fn parsed_isg1(dxil: &[u8]) -> Vec<SigElement> {
    let c = Container::parse(dxil).unwrap();
    let part = c.part(FourCC::ISG1).expect("ISG1");
    super::signature(part.data).unwrap()
}

fn root_const(user_data: u8, sgprs: u32) -> RootParam {
    RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot: 0,
    }
}

fn vertex_table_layout() -> Vec<RootParam> {
    vec![RootParam {
        root: RootType::Descriptor,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: graphics::VERTEX_TABLE,
    }]
}

// =========================================================================
// Refusal #1: "opaque lane mask" / "a constant lane mask" in MaskData::Host
// =========================================================================

#[test]
fn refusal1_mask_scc_lowers_in_pixel_shader() {
    // v_cmp_lt_u32_e32 vcc, 5, v0
    // s_and_b64 s[2:3], vcc, exec
    // s_cselect_b32 s4, 7, 9
    // v_mov_b32_e32 v0, s4
    // exp mrt0 v0, v0, v0, v0 done vm
    // s_endpgm
    let code = [
        0x7D82_0085,
        0x8782_7E6A,
        0x8504_8987,
        0x7E00_0204,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    for wave32_host in [false, true] {
        let out = lower_ps(&code, true, vec![], vec![], 0, 0, vec![], wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
        assert!(out.wave_ops);
    }
}

#[test]
fn refusal1_wave_is_first_lane_idioms_lower_in_pixel_shader() {
    // Wave64: 1 << s_ff1_i32_b64(exec)
    let w64_lshl = [
        0xBE80_147E, // s_ff1_i32_b64 s0, exec
        0x8F82_0081, // s_lshl_b64 s[2:3], 1, s0
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    // Wave64: s_bitset1_b64(0, s_ff1_i32_b64(exec))
    let w64_bitset1 = [
        0xBE82_0480, // s_mov_b64 s[2:3], 0
        0xBE80_147E, // s_ff1_i32_b64 s0, exec
        0xBE82_1E00, // s_bitset1_b64 s[2:3], s0
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave64: 1 << (63 - s_flbit_i32_b64(exec))
    let w64_flbit = [
        0xBE80_167E, // s_flbit_i32_b64 s0, exec
        0x8180_00BF, // s_sub_i32 s0, 63, s0
        0x8F82_0081, // s_lshl_b64 s[2:3], 1, s0
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: 1 << s_ff1_i32_b32(exec_lo)
    let w32_lshl = [
        0xBE80_137E, // s_ff1_i32_b32 s0, exec_lo
        0x8F02_0081, // s_lshl_b32 s2, 1, s0
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: 1 << (31 - s_flbit_i32_b32(exec_lo))
    let w32_flbit = [
        0xBE80_157E, // s_flbit_i32_b32 s0, exec_lo
        0x8180_009F, // s_sub_i32 s0, 31, s0
        0x8F02_0081, // s_lshl_b32 s2, 1, s0
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    for (label, code, wave64) in [
        ("w64_lshl", &w64_lshl[..], true),
        ("w64_bitset1", &w64_bitset1[..], true),
        ("w64_flbit", &w64_flbit[..], true),
        ("w32_lshl", &w32_lshl[..], false),
        ("w32_flbit", &w32_flbit[..], false),
    ] {
        for wave32_host in [false, true] {
            let out = lower_ps(code, wave64, vec![], vec![], 0, 0, vec![], wave32_host)
                .unwrap_or_else(|e| panic!("{label} wave32_host={wave32_host}: {e}"));
            assert!(out.wave_ops, "{label}");
        }
    }
}

#[test]
fn refusal1_mask_bit_tricks_lower_in_pixel_shader() {
    // Wave64: mask & -mask
    let w64_neg = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
        0x8082_6A80, // s_sub_u32 s2, 0, vcc_lo
        0x8283_6B80, // s_subb_u32 s3, 0, vcc_hi
        0x8782_026A, // s_and_b64 s[2:3], vcc, s[2:3]
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave64: mask & (mask - 1)
    let w64_dec = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
        0x8082_816A, // s_sub_u32 s2, vcc_lo, 1
        0x8283_806B, // s_subb_u32 s3, vcc_hi, 0
        0x8782_026A, // s_and_b64 s[2:3], vcc, s[2:3]
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave64: s_bitset0_b64(mask, s_ff1_i32_b64(mask))
    let w64_bitset0 = [
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0xBE80_1402, // s_ff1_i32_b64 s0, s[2:3]
        0xBE82_1C00, // s_bitset0_b64 s[2:3], s0
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: mask & -mask
    let w32_neg = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc_lo, 5, v0
        0x8182_6A80, // s_sub_i32 s2, 0, vcc_lo
        0x8702_026A, // s_and_b32 s2, vcc_lo, s2
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: mask & (mask - 1)
    let w32_dec = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc_lo, 5, v0
        0x8182_816A, // s_sub_i32 s2, vcc_lo, 1
        0x8702_026A, // s_and_b32 s2, vcc_lo, s2
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    for (label, code, wave64) in [
        ("w64_neg", &w64_neg[..], true),
        ("w64_dec", &w64_dec[..], true),
        ("w64_bitset0", &w64_bitset0[..], true),
        ("w32_neg", &w32_neg[..], false),
        ("w32_dec", &w32_dec[..], false),
    ] {
        for wave32_host in [false, true] {
            lower_ps(code, wave64, vec![], vec![], 0, 0, vec![], wave32_host)
                .unwrap_or_else(|e| panic!("{label} wave32_host={wave32_host}: {e}"));
        }
    }
}

#[test]
fn refusal1_uniform_and_quad_periodic_masks_lower_in_pixel_shader() {
    // Wave32: s_cselect_b32 -1, 0
    let w32_cselect = [
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0x8502_80C1, // s_cselect_b32 s2, -1, 0
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: s_ashr_i32 x, 31
    let w32_ashr = [
        0x9102_9F00, // s_ashr_i32 s2, s0, 31
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32: s_sub_i32 0, (s0 & 1)
    let w32_sub_flag = [
        0x8701_8100, // s_and_b32 s1, s0, 1
        0x8182_0180, // s_sub_i32 s2, 0, s1
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave64: s_cselect_b64 -1, 0
    let w64_cselect = [
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0x8582_80C1, // s_cselect_b64 s[2:3], -1, 0
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave64 quad-periodic constant 0x5555_5555_5555_5555
    let w64_quad = [
        0xBE82_03FF,
        0x5555_5555, // s_mov_b32 s2, 0x55555555
        0xBE83_03FF,
        0x5555_5555, // s_mov_b32 s3, 0x55555555
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // Wave32 quad-periodic constant 0x5555_5555
    let w32_quad = [
        0xBE84_3CFF,
        0x5555_5555, // s_and_saveexec_b32 s4, 0x55555555
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    for (label, code, wave64) in [
        ("w32_cselect", &w32_cselect[..], false),
        ("w32_ashr", &w32_ashr[..], false),
        ("w32_sub_flag", &w32_sub_flag[..], false),
        ("w64_cselect", &w64_cselect[..], true),
        ("w64_quad", &w64_quad[..], true),
        ("w32_quad", &w32_quad[..], false),
    ] {
        for wave32_host in [false, true] {
            lower_ps(
                code,
                wave64,
                vec![root_const(0, 1)],
                vec![],
                0,
                0,
                vec![],
                wave32_host,
            )
            .unwrap_or_else(|e| panic!("{label} wave32_host={wave32_host}: {e}"));
        }
    }
}

#[test]
fn refusal1_split_exec_and_guessed_wave64_inference() {
    // Split 32-bit moves of EXEC in wave64 PS
    let split_exec = [
        0xBE82_037E, // s_mov_b32 s2, exec_lo
        0xBE83_037F, // s_mov_b32 s3, exec_hi
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0xBEFF_0303, // s_mov_b32 exec_hi, s3
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    lower_ps(&split_exec, true, vec![], vec![], 0, 0, vec![], true).unwrap();

    // Guessed wave64 PS with v_cmp_lt_u32_e32 (which formats implicit vcc as
    // `vcc_lo` in text(false)): must be inferred as wave64 and lower cleanly.
    let guessed_w64 = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
        0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    let code = bytes_of(&guessed_w64);
    let container = graphics::container(HwStage::Ps, &code, &[0u8; 0x10]).unwrap();
    let translated = translate_with(
        &container,
        Options {
            wave32_host: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert!(!translated.dxil.is_empty());
}

#[test]
fn refusal1_console_layout_dependent_masks_remain_refused() {
    // 1. Opaque mask from root constants s[0:1]
    let from_root = [
        0xBE84_2400, // s_and_saveexec_b64 s[4:5], s[0:1]
        0x7E00_0281, // v_mov_b32_e32 v0, 1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // 2. Ballot shifted by non-zero constant: s_lshl_b64 s[2:3], vcc, 1
    let shifted_ballot = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc, 5, v0
        0x8F82_816A, // s_lshl_b64 s[2:3], vcc, 1
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281,
        0xBEFE_0404,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // 3. Constant single-lane mask: 1 << 5
    let const_bit = [
        0x8F82_8581, // s_lshl_b64 s[2:3], 1, 5
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281,
        0xBEFE_0404,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // 4. Non-quad-periodic constant: 0xFFFF_FFFF_0000_0000 (wave64)
    let non_quad_w64 = [
        0xBE82_0380, // s_mov_b32 s2, 0
        0xBE83_03C1, // s_mov_b32 s3, -1
        0xBE84_2402, // s_and_saveexec_b64 s[4:5], s[2:3]
        0x7E00_0281,
        0xBEFE_0404,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // 5. Non-quad-periodic constant: 0x0000_FFFF (wave32)
    let non_quad_w32 = [
        0xBE84_3CFF,
        0x0000_FFFF, // s_and_saveexec_b32 s4, 0xffff
        0x7E00_0281,
        0xBEFE_0304,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    // 6. Multiply of a mask: s_mul_i32 s2, vcc_lo, 3 (wave32)
    let mul_mask = [
        0x7D82_0085, // v_cmp_lt_u32_e32 vcc_lo, 5, v0
        0x9302_836A, // s_mul_i32 s2, vcc_lo, 3
        0xBE84_3C02, // s_and_saveexec_b32 s4, s2
        0x7E00_0281,
        0xBEFE_0304,
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    for (label, code, wave64, expect) in [
        ("from_root", &from_root[..], true, "opaque lane mask"),
        ("shifted_ballot", &shifted_ballot[..], true, "opaque lane mask"),
        ("const_bit", &const_bit[..], true, "opaque lane mask"),
        ("non_quad_w64", &non_quad_w64[..], true, "lane mask"),
        ("non_quad_w32", &non_quad_w32[..], false, "constant lane mask"),
        ("mul_mask", &mul_mask[..], false, "opaque lane mask"),
    ] {
        let err = lower_ps(
            code,
            wave64,
            vec![root_const(0, 2)],
            vec![],
            0,
            0,
            vec![],
            true,
        )
        .err()
        .unwrap_or_else(|| panic!("{label}: expected refusal"));
        assert!(
            err.to_string().contains(expect),
            "{label}: expected `{expect}`, got `{err}`"
        );
    }
}

// =========================================================================
// Refusal #2: "a pixel system input the signature lacks"
// =========================================================================

/// A 32-lane pixel program moving two SGPRs at once, as the title's do (issue #12): `s_mov_b64`
/// moving a compare's mask beside a float, either way round. Each dword is its own register: the
/// mask dword is that mask, the data dword data. Both were refused ("an opaque lane mask", then
/// "a lane mask read as data" for the float beside a mask in the low dword). The Metal value test is
/// `baremetal-gpu`'s `addr_tests::a_32_lane_pixel_program_moving_a_mask_and_data_at_once_is_drawn`.
#[test]
fn a_32_lane_pixel_program_moving_a_mask_and_data_at_once_translates() {
    let code = [
        0xBE89_037E, // s_mov_b32 s9, exec_lo
        0x7E00_0289, // v_mov_b32_e32 v0, 9
        0xD4C1_0004, 0x0002_0085, // v_cmp_lt_u32_e64 s4, 5, v0
        0xBE85_03F0, // s_mov_b32 s5, 0.5
        0xBE86_0404, // s_mov_b64 s[6:7], s[4:5]: mask low, data high
        0xD4C4_000B, 0x0002_0085, // v_cmp_gt_u32_e64 s11, 5, v0
        0xBE8A_03FF, 0x3E80_0000, // s_mov_b32 s10, 0.25
        0xBE8C_040A, // s_mov_b64 s[12:13], s[10:11]: data low, mask high
        0xD501_0001, 0x0019_E480, // v_cndmask_b32_e64 v1, 0, 1.0, s6
        0x1004_0207, // v_mul_f32_e32 v2, s7, v1
        0xD501_0003, 0x0035_E480, // v_cndmask_b32_e64 v3, 0, 1.0, s13
        0x0606_060C, // v_add_f32_e32 v3, s12, v3
        0x7E08_02F2, // v_mov_b32_e32 v4, 1.0
        0xF800_180F, 0x0403_0201, // exp mrt0 v1, v2, v3, v4 done vm
        0xBF81_0000, // s_endpgm
    ];
    // Without `Lanes::pair_dword` s13 is opaque; without the per-dword move in `Lower::sop`
    // the float in s7 is "a lane mask read as data".
    for wave32_host in [false, true] {
        lower_ps(&code, false, vec![], vec![], 0, 0, vec![], wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
    }
}

/// The pixel program's swap of a wave64 compare mask's high dword into `vcc_hi` by three
/// `s_xor_b32`, its low dword moved by `s_mov_b32` (issue #12): VCC is that compare's mask, half
/// by half (`Lanes::unwrap_half_step` follows the swap's last XOR). It was "an opaque lane
/// mask". The Metal value test is `baremetal-gpu`'s
/// `addr_tests::a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_is_drawn`.
const MASK_SWAPPED_INTO_VCC: [u32; 15] = [
    0xBE8A_047E, // s_mov_b64 s[10:11], exec
    0x7E00_0289, // v_mov_b32_e32 v0, 9
    0xD4C1_0004, 0x0002_0085, // v_cmp_lt_u32_e64 s[4:5], 5, v0
    0xBEEB_0380, // s_mov_b32 vcc_hi, 0
    0x896B_056B, // s_xor_b32 vcc_hi, vcc_hi, s5
    0x8905_056B, // s_xor_b32 s5, vcc_hi, s5
    0x896B_056B, // s_xor_b32 vcc_hi, vcc_hi, s5
    0xBEEA_0304, // s_mov_b32 vcc_lo, s4
    0x7E04_02F2, // v_mov_b32_e32 v2, 1.0
    0x0202_0480, // v_cndmask_b32_e32 v1, 0, v2, vcc
    0x7E06_02F0, // v_mov_b32_e32 v3, 0.5
    0xF800_180F, 0x0103_0301, // exp mrt0 v1, v3, v3, v1 done vm
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_translates() {
    for wave32_host in [false, true] {
        lower_ps(&MASK_SWAPPED_INTO_VCC, true, vec![], vec![], 0, 0, vec![], wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
    }
}

/// A buffer descriptor's dwords read as data are served: dword 0 and 1 from the view's address
/// and stride, dword 3 as the host's nominal format and type word.
#[test]
fn descriptor_dwords_read_as_data_are_served() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |read: u32| {
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE030_1000,
            0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
            read,        // v_mov_b32 v2, s<12 + n>
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x4A02_0501, // v_add_nc_u32 v1, v1, v2
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        // A raw UAV at table dword 0, the buffer read at dword 8.
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    // Dwords 0 and 1 are the view's address in memory, which the table holds and the
    // translator's binding completes; dword 3 (format and type) is the host's nominal word, which
    // the console compiler reads to rebuild a raw twin of a structured view: all are served.
    for read in [0x7E04_020C, 0x7E04_020D, 0x7E04_020F] {
        let ok = translate_with(&program(read), Options::default());
        assert!(ok.as_ref().is_ok_and(|s| s.view_addresses), "{read:x}: {:?}", ok.err());
    }
}

/// A register that holds a descriptor dword with no host value on one path and data on another,
/// read after the join under the condition that guarded the write (the console compiler reuses
/// the register; the condition is a run-time value, so no constant proves the other edge dead):
/// refused by default, naming the dword, and translated with `BAREMETAL_STALE_JOINS=1`, which
/// takes the join as two variables sharing a register. The dword is dword 7 of an eight-dword
/// load of a buffer's descriptor (a buffer's dword 3 has the host's nominal word now). Only the
/// outcome is checked: these helpers do not run the program, so the 0 the edge brings is not.
#[test]
fn a_join_of_data_with_a_stale_descriptor_dword_translates_with_stale_joins() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF40C_0302,
        0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20 (the buffer is s[12:15])
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000,
        0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
        0xBF06_800C, // s_cmp_eq_u32 s12, 0
        0xBF85_0001, // s_cbranch_scc1 past the write
        0xBE93_0387, // s_mov_b32 s19, 7 (the register of the load's dword 7, reused)
        0xBF06_800C, // s_cmp_eq_u32 s12, 0
        0xBF85_0001, // s_cbranch_scc1 past the read
        0x7E04_0213, // v_mov_b32 v2, s19
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    // A raw UAV at table dword 0, the buffer read at dword 8.
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    lower::STALE_JOINS.set(Some(false));
    let err = translate_with(&container, Options::default()).err();
    assert!(
        matches!(err, Some(ShaderError::Unsupported { what, .. }) if what.ends_with("a dword outside the descriptor")),
        "{err:?}"
    );
    lower::STALE_JOINS.set(Some(true));
    let made = translate_with(&container, Options::default());
    lower::STALE_JOINS.set(None);
    assert!(made.is_ok(), "{:?}", made.err());
}

/// `BAREMETAL_STALE_JOINS` at a spill join: a lane one path fills with a descriptor dword that has
/// no host value (dword 7 of an eight-dword load of buffer A) and the other with a constant
/// translates with the switch (two variables sharing the lane). Where the other path fills it
/// with such a dword too (dword 7 of buffer B), no edge brings a value and it stays refused.
#[test]
fn a_spill_join_of_two_stale_descriptor_dwords_stays_refused_with_stale_joins() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |other: u32| {
        [
            0xBE85_0380, // s_mov_b32 s5, 0
            0x7E04_0280, // v_mov_b32 v2, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xF40C_0302,
            0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20 (buffer A is s[12:15])
            0xF40C_0502,
            0xFA00_0040, // s_load_dwordx8 s[20:27], s[4:5], 0x40 (buffer B is s[20:23])
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE030_1000,
            0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
            0xE030_1000,
            0x8005_0300, // buffer_load_dword v3, v0, s[20:23], 0 offen
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0003, // s_cbranch_scc1 else
            0xD761_0004,
            0x0001_0013, // v_writelane_b32 v4, s19, 0
            0xBF82_0002, // s_branch join
            0xD761_0004, // else:
            other,       // v_writelane_b32 v4, <other>, 0
            0xD760_001C, // join:
            0x0001_0104, // v_readlane_b32 s28, v4, 0
            0x7E04_021C, // v_mov_b32 v2, s28
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x4A02_0501, // v_add_nc_u32 v1, v1, v2
            0x4A02_0701, // v_add_nc_u32 v1, v1, v3
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]
    };
    let resources =
        [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0), fspx_resource(0, 3, 16, 1, 4, 0)];
    let translate = |other: u32, on: bool| {
        let part = fspx(&bytes_of(&program(other)), 5 << 1, [32, 1, 1], true, &resources);
        let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
        lower::STALE_JOINS.set(Some(on));
        let made = translate_with(&container, Options::default());
        lower::STALE_JOINS.set(None);
        made
    };
    const SEVEN: u32 = 0x0001_0087; // the constant 7
    const B7: u32 = 0x0001_001B; // s27, buffer B's dword 7
    assert!(translate(SEVEN, false).is_err());
    let made = translate(SEVEN, true);
    assert!(made.is_ok(), "{:?}", made.err());
    let err = translate(B7, true).err();
    assert!(
        matches!(err, Some(ShaderError::Unsupported { what, .. }) if what.ends_with("a dword outside the descriptor")),
        "{err:?}"
    );
}

/// `BAREMETAL_STALE_JOINS` needs a path that brings the lane a value from outside the joins'
/// cycle. In two nested loops (outer phi x = (A's dword 7, y), inner phi y = (x, B's dword 7
/// written at the inner latch)), every path fills lane 0 with a dword with no host value: x and
/// y each see the other as an edge, but neither brings a value, and it stays refused (the two
/// dwords are different values, so the structure does not take the reload for one of them). So
/// does a join of A's dword 7 with the register as the program found it (undefined), on the path
/// that skips the write. So does a lane written round a back edge from an SGPR not made yet when
/// the lane's join is filled, whose own joins bring A's and B's dwords 7 (with a constant there,
/// it translates).
#[test]
fn a_stale_descriptor_dword_round_nested_loops_or_with_an_undefined_lane_stays_refused() {
    use crate::native::tests::{fspx, fspx_resource};
    let head = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF40C_0302,
        0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20 (buffer A is s[12:15])
        0xF40C_0502,
        0xFA00_0040, // s_load_dwordx8 s[20:27], s[4:5], 0x40 (buffer B is s[20:23])
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000,
        0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
        0xE030_1000,
        0x8005_0300, // buffer_load_dword v3, v0, s[20:23], 0 offen
    ];
    let nested = [
        0xD761_0004,
        0x0001_0013, // v_writelane_b32 v4, s19, 0
        0xBF80_0000, // outer: s_nop 0
        0xBF06_800E, // inner: s_cmp_eq_u32 s14, 0
        0xBF85_0002, // s_cbranch_scc1 skip
        0xD761_0004,
        0x0001_001B, // v_writelane_b32 v4, s27, 0
        0xD761_0004, // skip:
        0x0001_0205, // v_writelane_b32 v4, s5, 1
        0xD760_001C,
        0x0001_0104, // v_readlane_b32 s28, v4, 0
        0xBF06_800C, // s_cmp_eq_u32 s12, 0
        0xBF85_FFF6, // s_cbranch_scc1 inner
        0xBF06_800D, // s_cmp_eq_u32 s13, 0
        0xBF85_FFF3, // s_cbranch_scc1 outer
    ];
    let undefined = [
        0xBF06_800C, // s_cmp_eq_u32 s12, 0
        0xBF85_0002, // s_cbranch_scc1 join
        0xD761_0004,
        0x0001_0013, // v_writelane_b32 v4, s19, 0
        0xD760_001C, // join:
        0x0001_0104, // v_readlane_b32 s28, v4, 0
    ];
    // The loop header's spill join takes A's dword 7 on entry and, round the back edge, s19 as
    // the inner join leaves it: A's dword 7 or (`other`) a copy of B's. When the spill join is
    // filled, that s19 is not made yet, so it counts as a value and the entry edge brings 0; the
    // filling of s19's own joins then decides.
    let unmade = |other: u32| {
        [
            0xD761_0004,
            0x0001_0013, // v_writelane_b32 v4, s19, 0
            0xD760_001C, // loop:
            0x0001_0104, // v_readlane_b32 s28, v4, 0
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0001, // s_cbranch_scc1 skip
            other,       // s_mov_b32 s19, <other>
            0xD761_0004, // skip:
            0x0001_0013, // v_writelane_b32 v4, s19, 0
            0xBF06_800D, // s_cmp_eq_u32 s13, 0
            0xBF85_FFF7, // s_cbranch_scc1 loop
        ]
    };
    let tail = [
        0x7E04_021C, // v_mov_b32 v2, s28
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
        0x4A02_0701, // v_add_nc_u32 v1, v1, v3
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let resources =
        [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0), fspx_resource(0, 3, 16, 1, 4, 0)];
    let translate = |body: &[u32]| {
        let code: Vec<u32> = [&head[..], body, &tail[..]].concat();
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
        lower::STALE_JOINS.set(Some(true));
        let made = translate_with(&container, Options::default());
        lower::STALE_JOINS.set(None);
        made
    };
    // With a constant on the inner path, s19's joins bring a value: it translates.
    let made = translate(&unmade(0xBE93_0387)); // s_mov_b32 s19, 7
    assert!(made.is_ok(), "{:?}", made.err());
    let unmade_b7 = unmade(0xBE93_031B); // s_mov_b32 s19, s27 (B's dword 7)
    for (name, body) in
        [("nested loops", &nested[..]), ("undefined lane", &undefined[..]), ("an SGPR not made yet", &unmade_b7[..])]
    {
        let err = translate(body).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what.ends_with("a dword outside the descriptor")),
            "{name}: {err:?}"
        );
    }
}

/// A 32-lane program samples with a sampler from the sampler heap (`s[24:27]`), then in an if on
/// a run-time value the whole wave shares reuses one of the sampler's registers for a compare's
/// lane mask, joins it with what the skip edge leaves there (the sampler's dword) and spills the
/// join to a VGPR lane, read back as a mask: the world compute programs' shape (#102). No table
/// holds a sampler's console words, and the mask read on the skip edge picks the stored value
/// (`v_cndmask_b32`), so the console's sampler bits would be seen: refused in every try, by the
/// dword's name, no 0 guessed there (the audit on #102). So are a dword the program computed
/// with first (`s_not_b32`) and a join whose every edge brings the sampler's dword.
#[test]
fn a_samplers_dword_a_mask_join_finds_on_an_edge_is_refused() {
    use crate::native::tests::{fspx, fspx_resource};
    #[derive(Clone, Copy)]
    enum Edge {
        Mask,
        Not,
        Sampler,
    }
    let program = |r: u32, edge: Edge| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
        ];
        if let Edge::Not = edge {
            code.push(0xBE80_0700 | r << 16 | r); // s_not_b32 s<r>, s<r>
        }
        code.extend([0x7E3C_0500, 0xBF06_801E, 0xBF85_0002]); // v_readfirstlane_b32 s30, v0; s_cmp_eq_u32 s30, 0; s_cbranch_scc1 JOIN
        code.extend(match edge {
            // s_mov_b32 s<r>, s<r>; s_nop 0 (the arm copies the sampler's dword)
            Edge::Sampler => [0xBE80_0300 | r << 16 | r, 0xBF80_0000],
            _ => [0xD4C4_0000 | r, 0x0002_0088], // v_cmp_gt_u32 s<r>, 8, v0
        });
        code.extend([
            0xD761_0003,     // JOIN:
            0x0001_0000 | r, // v_writelane_b32 v3, s<r>, 0
            0xD760_001D,
            0x0001_0103, // v_readlane_b32 s29, v3, 0
            0xD501_0002,
            0x0075_E480, // v_cndmask_b32 v2, 0, 1.0, s29
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        // A raw UAV at table dword 0; the heaps (s6, s7) are found from their loads.
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    // Without the companion sampler-words table (`sampler_words: false`), every edge stays refused.
    let options = Options {
        wave32_host: true,
        sampler_words: false,
        ..Default::default()
    };
    let refused = |r: u32, edge: Edge| {
        let err = translate_with(&program(r, edge), options).err();
        let dword = (r - 24) as usize;
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
            "dword {dword}: {err:?}"
        );
    };
    for r in 24..28 {
        // In every try: the edge's 0 would be read (#102).
        refused(r, Edge::Mask);
        refused(r, Edge::Not);
        refused(r, Edge::Sampler);
    }
}

/// A VGPR lane that holds a lane mask on one path and, on the other, a sampler's dword the
/// compiler spilled there (`v_writelane_b32`), read back as a mask (`v_readlane_b32`): the world
/// compute programs' spill lanes (#102). The mask read back decides what is stored, so the
/// console's sampler bits would be seen: refused in every try, by the dword's name, no 0 guessed
/// there (the audit on #102). So are a dword the program computed with first (`s_not_b32`) and a
/// lane both paths fill with the sampler's dword.
#[test]
fn a_samplers_dword_a_spill_lane_holds_is_refused() {
    use crate::native::tests::{fspx, fspx_resource};
    #[derive(Clone, Copy)]
    enum Edge {
        Mask,
        Not,
        Sampler,
    }
    let program = |r: u32, edge: Edge| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
        ];
        if let Edge::Not = edge {
            code.push(0xBE80_0700 | r << 16 | r); // s_not_b32 s<r>, s<r>
        }
        code.extend([0x7E3C_0500, 0xBF06_801E, 0xBF85_0005]); // v_readfirstlane_b32 s30, v0; s_cmp_eq_u32 s30, 0; s_cbranch_scc1 SPILL
        code.extend(match edge {
            // s_mov_b32 s28, s<r>; s_nop 0 (the other path spills the sampler's dword too)
            Edge::Sampler => [0xBE9C_0300 | r, 0xBF80_0000],
            _ => [0xD4C4_001C, 0x0002_0088], // v_cmp_gt_u32 s28, 8, v0
        });
        code.extend([
            0xD761_0003,
            0x0001_001C,     // v_writelane_b32 v3, s28, 0
            0xBF82_0002,     // s_branch JOIN
            0xD761_0003,     // SPILL:
            0x0001_0000 | r, // v_writelane_b32 v3, s<r>, 0
            0xD760_001D,     // JOIN:
            0x0001_0103,     // v_readlane_b32 s29, v3, 0
            0xD501_0002,
            0x0075_E480, // v_cndmask_b32 v2, 0, 1.0, s29
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        // A raw UAV at table dword 0; the heaps (s6, s7) are found from their loads.
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    // Without the companion sampler-words table (`sampler_words: false`), every edge stays refused.
    let options = Options {
        wave32_host: true,
        sampler_words: false,
        ..Default::default()
    };
    let refused = |r: u32, edge: Edge| {
        let err = translate_with(&program(r, edge), options).err();
        let dword = (r - 24) as usize;
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
            "dword {dword}: {err:?}"
        );
    };
    for r in 24..28 {
        // In every try: the edge's 0 would be read (#102).
        refused(r, Edge::Mask);
        refused(r, Edge::Not);
        refused(r, Edge::Sampler);
    }
}

/// A data join that finds a sampler's dword on one edge (the register the compiler reused) and a
/// number on the other, read as a number past the join: the world compute programs' data joins
/// (#102). The join's value is added into what is stored, so the console's sampler bits would be
/// seen: refused in every try, by the dword's name, no 0 guessed there (the audit on #102). So
/// are a dword the program computed with first (`s_not_b32`) and a join whose every edge brings
/// the sampler's dword.
#[test]
fn a_samplers_dword_a_data_join_finds_on_an_edge_is_refused() {
    use crate::native::tests::{fspx, fspx_resource};
    #[derive(Clone, Copy)]
    enum Edge {
        Data,
        Not,
        Sampler,
    }
    let program = |r: u32, edge: Edge| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
        ];
        if let Edge::Not = edge {
            code.push(0xBE80_0700 | r << 16 | r); // s_not_b32 s<r>, s<r>
        }
        code.extend([
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0001, // s_cbranch_scc1 JOIN
            match edge {
                Edge::Sampler => 0xBE80_0300 | r << 16 | r, // s_mov_b32 s<r>, s<r> (a copy of the dword)
                _ => 0xBE80_031E | r << 16,                 // s_mov_b32 s<r>, s30
            },
            0x7E04_0200 | r, // JOIN: v_mov_b32 v2, s<r>
            0xBF8C_3F70,     // s_waitcnt vmcnt(0)
            0x0604_0504,     // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        // A raw UAV at table dword 0; the heaps (s6, s7) are found from their loads.
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    // Without the companion sampler-words table (`sampler_words: false`), every edge stays refused.
    let options = Options {
        wave32_host: true,
        sampler_words: false,
        ..Default::default()
    };
    let refused = |r: u32, edge: Edge| {
        let err = translate_with(&program(r, edge), options).err();
        let dword = (r - 24) as usize;
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
            "dword {dword}: {err:?}"
        );
    };
    for r in 24..28 {
        // In every try: the edge's 0 would be read (#102).
        refused(r, Edge::Data);
        refused(r, Edge::Not);
        refused(r, Edge::Sampler);
    }
}

/// A 32-lane program samples with a sampler from the sampler heap (`s[24:27]`), then, in an if on
/// a run-time value the whole wave shares, moves a compare's lane mask (`s29`) to `s31` by two
/// swaps of three `s_xor_b32` (the console compiler's swap of two SGPRs), the first one through a
/// register of the sampler, and reads the join of `s31` as a number (#102). The last XOR of a
/// swap is the value it XORs back out bit for bit, whatever the other register holds, so no
/// value is needed for the sampler's dword and the program translates, in the last try only
/// (`lower::SAMPLER_SWAPS`). Stays refused, by name: a mask XORed with the sampler's dword once,
/// which is no swap.
#[test]
fn a_mask_swapped_through_a_samplers_dword_is_the_mask() {
    use crate::native::tests::{fspx, fspx_resource};
    let xor = |d: u32, a: u32, b: u32| 0x8900_0000 | d << 16 | b << 8 | a; // s_xor_b32 s<d>, s<a>, s<b>
    let program = |r: u32, swap: bool| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
            0xD4C4_001D,
            0x0002_0088, // v_cmp_gt_u32 s29, 8, v0
            0xD4C4_001F,
            0x0002_0084, // v_cmp_gt_u32 s31, 4, v0
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
        ];
        let arm = if swap {
            // s29 <-> s<r>, then s<r> <-> s31: s31 holds the mask, s29 the sampler's dword.
            vec![
                xor(29, 29, r),
                xor(r, 29, r),
                xor(29, 29, r),
                xor(r, r, 31),
                xor(31, r, 31),
                xor(r, r, 31),
            ]
        } else {
            vec![xor(31, 29, r)]
        };
        code.push(0xBF85_0000 | arm.len() as u32); // s_cbranch_scc1 JOIN
        code.extend(arm);
        code.extend([
            0x7E04_021F, // JOIN: v_mov_b32 v2, s31
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let options = Options {
        wave32_host: true,
        ..Default::default()
    };
    let no_sw = Options {
        sampler_words: false,
        ..options
    };
    for r in 24..28 {
        let dword = (r - 24) as usize;
        let made = translate_with(&program(r, true), options);
        assert!(made.as_ref().is_ok_and(|s| !s.sampler_words), "dword {dword}: {:?}", made.err());
        // Not in the fourth try (data joins) alone: only in the last one.
        {
            let _dead = super::Raised::new(&lower::DEAD_LANES);
            let _samplers = super::Raised::new(&lower::SAMPLER_JOINS);
            let _data = super::Raised::new(&lower::SAMPLER_DATA_JOINS);
            let err = translate_with(&program(r, true), options).err();
            assert!(
                matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
                "dword {dword}: {err:?}"
            );
        }
        let err = translate_with(&program(r, false), no_sw).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
            "dword {dword}: {err:?}"
        );
    }
}

/// A 32-lane program spills a sampler from the sampler heap (`s[24:27]`) to lanes 0-3 of `v3`,
/// then runs a loop that reads it back each time as the sampler of an `image_sample_lz` and
/// writes only lane 4 (its counter), so the loop's join of `v3` keeps the sampler in lanes 0-3:
/// the world compute programs' waterfall loops (#102). Past the loop, an if on a run-time value
/// the whole wave shares writes a compare's lane mask over one of those lanes, and the join reads
/// it back as a mask. The loop's join holds the sampler's dword on every path, so the edge that
/// skipped the if brings that dword, as a lane written straight from the sampler does, in the last
/// try (`lower::SAMPLER_SPILL_JOINS`). That edge gets no 0 there: the `v_cndmask_b32` reads the
/// lane's bits, so the 0 would be seen, and the program stays refused by name (#126). So does the
/// same with the if writing another copy of the sampler's dword.
#[test]
fn a_samplers_dword_a_loop_keeps_in_a_spill_lane_is_that_dword() {
    use crate::native::tests::{fspx, fspx_resource};
    // v_writelane_b32 v3, s<s>, <lane> and v_readlane_b32 s<s>, v3, <lane>.
    let write = |s: u32, lane: u32| [0xD761_0003, (0x80 + lane) << 9 | s];
    let read = |s: u32, lane: u32| [0xD760_0000 | s, (0x80 + lane) << 9 | 0x103];
    let program = |r: u32, mask: bool| {
        let lane = r - 24;
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ];
        for k in 0..4 {
            code.extend(write(24 + k, k)); // the sampler to lanes 0-3
        }
        code.push(0xBE9F_0380); // s_mov_b32 s31, 0
        // LOOP: the counter to lane 4, the sampler back to s[36:39], a sample with it.
        code.extend(write(31, 4));
        for k in 0..4 {
            code.extend(read(36 + k, k));
        }
        code.extend([
            0xF09C_0F08,
            0x0124_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[36:39] dmask:0xf dim:2D
            0x801F_811F, // s_add_u32 s31, s31, 1
            0xBF0A_841F, // s_cmp_lt_u32 s31, 4
            0xBF85_FFF1, // s_cbranch_scc1 LOOP
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0004, // s_cbranch_scc1 JOIN
        ]);
        code.extend(match mask {
            true => [0xD4C4_001C, 0x0002_0088], // v_cmp_gt_u32 s28, 8, v0
            // s_mov_b32 s28, s<r>; s_nop 0 (the if writes the sampler's dword too)
            false => [0xBE9C_0300 | r, 0xBF80_0000],
        });
        code.extend(write(28, lane));
        code.extend(read(29, lane)); // JOIN
        code.extend([
            0xD501_0002,
            0x0075_E480, // v_cndmask_b32 v2, 0, 1.0, s29
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let options = Options {
        wave32_host: true,
        sampler_words: false,
        ..Default::default()
    };
    let refused = |r: u32, mask: bool| {
        let dword = (r - 24) as usize;
        let err = translate_with(&program(r, mask), options).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
            "dword {dword}: {err:?}"
        );
    };
    for r in 24..28 {
        refused(r, true);
        // In the last try alone too.
        {
            let _dead = super::Raised::new(&lower::DEAD_LANES);
            let _samplers = super::Raised::new(&lower::SAMPLER_JOINS);
            let _data = super::Raised::new(&lower::SAMPLER_DATA_JOINS);
            let _swaps = super::Raised::new(&lower::SAMPLER_SWAPS);
            let _spills = super::Raised::new(&lower::SAMPLER_SPILL_JOINS);
            refused(r, true);
        }
        refused(r, false);
    }
}

/// A 32-lane program samples with a sampler from the sampler heap (`s[24:27]`), then joins `s20`:
/// on one edge the NOT of the sampler's dword 3 with `s21` = 0, on the other a run-time value
/// with `s21` = -1. Past the join, `vcc_lo` is a compare of `s20`, and EXEC is ANDed with
/// `s21` around a read of `s20` (no lane runs it on the sampler's edge). Then, under an EXEC
/// narrowed to lanes 0-15 with no branch, a compare writes `vcc_lo` again; in the next block an
/// `s_and_b32` reads `vcc_lo` whole and a `v_cndmask_b32` uses the result in every lane (the shape
/// of 32fc6814, c17ffa04, cf6f7b3e and df8cffc3, #102). A compare writes 0 in the bits of the lanes
/// outside EXEC (RDNA2 ISA guide, 3.9), so no lane reads a bit the sampler's edge left in `vcc_lo`
/// and the join translates. Stays refused, by name: the same with a carry-out (`v_add_co_u32`)
/// written there instead, whose bits outside EXEC no source settles, and the compare skipped by
/// `s_cbranch_execz` (on that edge `vcc_lo` keeps the sampler's bits).
#[test]
fn a_compare_under_a_narrowed_exec_replaces_every_lanes_bit() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |compare: bool, skip: bool| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0x7E06_0280, // v_mov_b32 v3, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV the result goes to)
            0xBE8C_0306, // s_mov_b32 s12, s6 (the resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (the sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
            0xF420_0784,
            0xFA00_0000, // s_buffer_load_dword s30, s[8:11], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0003, // s_cbranch_scc1 SKIP
            0xBE94_031E, // s_mov_b32 s20, s30
            0xBE95_03C1, // s_mov_b32 s21, -1
            0xBF82_0002, // s_branch JOIN
            0xBE94_071B, // SKIP: s_not_b32 s20, s27
            0xBE95_0380, // s_mov_b32 s21, 0
            0xBF06_8014, // JOIN: s_cmp_eq_u32 s20, 0
            0x7D84_0014, // v_cmp_eq_u32 vcc_lo, s20, v0
            0x8516_80C1, // s_cselect_b32 s22, -1, 0
            0x8816_6A16, // s_or_b32 s22, s22, vcc_lo
            0x8716_1516, // s_and_b32 s22, s22, s21
            0xBE9C_037E, // s_mov_b32 s28, exec_lo
            0x877E_7E16, // s_and_b32 exec_lo, s22, exec_lo
            0xBF88_0001, // s_cbranch_execz END
            0x7E06_0214, // v_mov_b32 v3, s20
            0xBEFE_031C, // END: s_mov_b32 exec_lo, s28
            0xD4C4_001F,
            0x0002_0090, // v_cmp_gt_u32 s31, 16, v0
            0xBE9D_3C1F, // s_and_saveexec_b32 s29, s31
        ];
        if skip {
            code.push(0xBF88_0001); // s_cbranch_execz +1 (over the compare)
        }
        match compare {
            true => code.push(0x7D82_0084), // v_cmp_lt_u32 vcc_lo, 4, v0
            false => code.extend([0xD70F_6A05, 0x0002_0100]), // v_add_co_u32 v5, vcc_lo, v0, v0
        }
        code.extend([
            0xBEFE_031D, // s_mov_b32 exec_lo, s29
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0000, // s_cbranch_scc1 NEXT (a new block)
            0x8717_FF6A,
            0x0000_FFFF, // NEXT: s_and_b32 s23, vcc_lo, 0xffff
            0xD501_0002,
            0x005D_E480, // v_cndmask_b32 v2, 0, 1.0, s23
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0x0604_0503, // v_add_f32 v2, v3, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let options = Options {
        wave32_host: true,
        ..Default::default()
    };
    let made = translate_with(&program(true, false), options);
    assert!(made.as_ref().is_ok_and(|s| !s.sampler_words), "{:?}", made.err());
    let no_sw = Options {
        sampler_words: false,
        ..options
    };
    for (compare, skip) in [(false, false), (true, true)] {
        let err = translate_with(&program(compare, skip), no_sw).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[3]),
            "compare {compare}, skip {skip}: {err:?}"
        );
    }
}

/// A pixel program in whole-quad mode branching on a uniform float compare: `v_cmp` of an SGPR
/// and a constant, `s_and_b64 sN, vcc, exec`, its SCC kept with `s_mov_b32 sY, src_scc` and
/// branched on (the world pixel programs, #102). The compare's mask carries the quad atom, so no
/// ballot gives it; every lane of the block is in that EXEC, so SCC is the compare's bit, with no
/// ballot. A compare of a VGPR differs between lanes and stays refused. EXEC set again before the
/// AND (`again`): to the same lanes, the compare's EXEC and the AND's both hold every lane of the
/// block, so SCC is the same bit, and the program lowers to the same DXIL; with the compare made
/// under a narrower EXEC (`narrow`), whether some lane of it is set is not known: refused by name.
#[test]
fn a_uniform_compare_anded_with_exec_in_whole_quad_mode_keeps_its_scc() {
    let program = |src0: u32, again: bool, narrow: bool| {
        let skip = 7 + 2 * u32::from(again) + 4 * u32::from(narrow);
        let mut code = vec![
            0x7C02_0280,        // v_cmp_lt_f32 vcc, 0, v1
            0xBEFE_0A6A,        // s_wqm_b64 exec, vcc (the quad atom)
            0xBF88_0000 | skip, // s_cbranch_execz
        ];
        if narrow {
            code.extend([0xD401_001A, 0x0002_0480, 0xBE98_241A]); // v_cmp_lt_f32 s[26:27], 0, v2; s_and_saveexec_b64 s[24:25], s[26:27]
        }
        code.extend([0xD406_006A, 0x0001_0000 | src0]); // v_cmp_ge_f32 vcc, <src0>, 0
        if again {
            code.extend([0xBE98_047E, 0xBEFE_0418]); // s_mov_b64 s[24:25], exec; s_mov_b64 exec, s[24:25]
        }
        if narrow {
            code.push(0xBEFE_0418); // s_mov_b64 exec, s[24:25]
        }
        code.extend([
            0x8796_7E6A, // s_and_b64 s[22:23], vcc, exec
            0xBE94_03FD, // s_mov_b32 s20, src_scc
            0xBF01_8014, // s_cmp_lg_i32 s20, 0
            0xBF84_0001, // s_cbranch_scc0 1
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_180F,
            0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
            0xBF81_0000, // s_endpgm
        ]);
        code
    };
    let lower = |src0, again, narrow, wave32_host| {
        lower_ps(
            &program(src0, again, narrow),
            true,
            vec![root_const(0, 1)],
            vec![],
            0,
            0,
            vec![],
            wave32_host,
        )
    };
    for wave32_host in [false, true] {
        // s0: the compare's bit, no ballot taken.
        let out = lower(0, false, false, wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
        assert!(
            !out.wave_ops,
            "wave32_host={wave32_host}: a ballot was taken"
        );
        // EXEC set again to the same lanes: the same bit, so the same program.
        let again = lower(0, true, false, wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}, again: {e}"));
        assert!(
            again.dxil == out.dxil,
            "wave32_host={wave32_host}: EXEC set again changed the program"
        );
        for (src0, narrow, why) in [
            (256, false, "not written by a scalar ALU instruction"), // v0
            (0, true, "a uniform compare made under another EXEC"),
        ] {
            let err = lower(src0, false, narrow, wave32_host).err();
            assert!(
                matches!(&err, Some(ShaderError::Unsupported { what, .. }) if what.contains(why)),
                "wave32_host={wave32_host}: {err:?}"
            );
        }
    }
}

/// A wave64 mesh program of two console waves (128 threads) as the console compiler writes its
/// vertex part: `v_cmpx_gt_u32 exec, <vertex count>, <thread>` then `s_cbranch_execz` round the
/// vertex code, which sets `s[20:21]` to every lane or none (`s_cselect_b64 -1, 0`). The register
/// holds data (user data 1 and 2) on the edge that skips, and every lane reads its bit after the
/// join. The console's register is the wave's: a lane that skipped reads the vertex code's value
/// when a lane of its wave ran it, and its bit of the data only when its whole wave skipped. The
/// threads of a wave exchange that through group-shared memory (`Lower::mesh_wave_join`), with no
/// host wave operation, and the test runs the DXIL for every thread: with 100 vertices both waves
/// ran the code, with 40 the second wave skipped, with 0 both did (#102).
/// Refused without the exchange, as it stays ("data, on the host's lanes") where the vertex code
/// leaves a mask that is neither every lane nor none, where the branch is `s_cbranch_execnz`
/// (a wave takes that one with some lanes left behind), where the region's SCC or the skip's
/// data is per host lane, and where a thread can leave inside the region (no barrier at the join).
#[test]
fn a_mesh_waves_skip_of_a_region_that_sets_a_whole_mask_takes_the_waves_value() {
    use crate::native::{MeshIo, VsOutput};
    let program = |branch: u32, set: u32| {
        vec![
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x9004_9203, // s_lshr_b32 s4, s3, 18 (the wave's first thread)
            0xD765_0000,
            0x0200_08C1, // v_mbcnt_lo_u32_b32 v0, -1, s4
            0xD766_0000,
            0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0 (the thread)
            0xBE94_0309, // s_mov_b32 s20, s9
            0xBE95_030A, // s_mov_b32 s21, s10
            0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
            branch,      // s_cbranch_execz join
            0xBF0D_800B, // s_bitcmp1_b32 s11, 0
            set,         // s_cselect_b64 s[20:21], -1, 0
            // join:
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xD501_0009,
            0x0051_E480, // v_cndmask_b32 v9, 0, 1.0, s[20:21]
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0xF800_020F,
            0x0909_0909, // exp param0 v9, v9, v9, v9
            0xF800_0941,
            0x0000_0000, // exp prim v0, off, off, off done
            0xF800_08CF,
            0x0707_0707, // exp pos0 v7, v7, v7, v7 done
            0xBF81_0000, // s_endpgm
        ]
    };
    let lower = |code: &[u32], wave32_host: bool| {
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 16,
            layout: vec![root_const(0, 4)],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
            }),
            code: bytes_of(code),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        lower::lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![
                sig_el("SV_Position", 0, 3, 9, 0, Some(0), 4),
                sig_el("TEXCOORD", 0, 0, 9, 0, Some(1), 4),
            ],
            prims: vec![],
            mesh_stride: 32,
            mesh_fit: Default::default(),
            bvh_no_hit: false,
            builder_fenced: false,
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host,
            zero_copy_memory: false,
            volume_uav_range: false,
            view_marks: false,
            rect_list: false,
            copy_params: [0; 32],
        })
    };
    let (execz, whole) = (0xBF88_0002, 0x8594_80C1);
    let (lo, hi) = (0xA5A5_0F31u32, 0x1234_8CEFu32);
    for wave32_host in [false, true] {
        let l = lower(&program(execz, whole), wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
        assert!(
            !l.wave_ops,
            "wave32_host={wave32_host}: a host wave operation"
        );
        for (count, flag, reverse) in [
            (100, 1, false),
            (100, 0, true),
            (40, 1, true),
            (40, 0, false),
            (0, 1, false),
        ] {
            let run = l.values.as_ref().unwrap().run_with_user_data(
                128,
                &[],
                reverse,
                &[count, lo, hi, flag],
            );
            // The cost: one exchange, a store and 64 loads a thread.
            assert_eq!(
                (run.barriers, run.exchange_writes, run.exchange_reads),
                (2, 128, 128 * 64)
            );
            for thread in 0..128usize {
                let wave = thread as u32 / 64 * 64;
                let data = if thread % 64 < 32 {
                    lo >> (thread % 32)
                } else {
                    hi >> (thread % 32)
                };
                let bit = if wave < count { flag } else { data & 1 };
                assert_eq!(
                    run.vertices.get(&(1, 0, thread)),
                    Some(&(bit * 1.0f32.to_bits())),
                    "wave32_host={wave32_host}, {count} vertices, flag {flag}, thread {thread}"
                );
            }
        }
        // s12 set to s11 under the same compare first: each host lane holds what its own edge
        // brought, which the region's SCC or the skip's data then reads.
        let per_lane = |tail: &[u32]| {
            let mut code = program(execz, whole);
            let head = [
                0xBE8C_0309, // s_mov_b32 s12, s9
                0x7DA8_0008, // v_cmpx_gt_u32 s8, v0
                0xBF88_0001, // s_cbranch_execz +1
                0xBE8C_030B, // s_mov_b32 s12, s11
                0xBEFE_04C1, // s_mov_b64 exec, -1
            ];
            code.splice(8..8, head.iter().chain(tail).copied());
            code
        };
        let mut lane_scc = per_lane(&[]);
        lane_scc[15] = 0xBF0D_800C; // s_bitcmp1_b32 s12, 0
        let lane_data = per_lane(&[0x8014_800C]); // s_add_u32 s20, s12, 0
        // s_cbranch_scc0 to s_endpgm inside the region: not every thread reaches the join, so
        // a barrier there could wait for threads that left.
        let mut exits = program(0xBF88_0003, whole);
        exits.insert(11, 0xBF84_000B);
        for (what, code) in [
            ("some lanes", program(execz, 0xBE94_0481)), // s_mov_b64 s[20:21], 1
            ("execnz", program(0xBF89_0002, whole)),
            ("per-lane SCC", lane_scc),
            ("per-lane data", lane_data),
            ("early exit", exits),
        ] {
            let err = lower(&code, wave32_host).err();
            assert!(
                matches!(&err, Some(ShaderError::Unsupported { what, .. }) if what.contains("data, on the host's lanes")),
                "wave32_host={wave32_host}, {what}: {err:?}"
            );
        }
    }
}

/// A descriptor read only as data takes its dwords from the view addresses (`t1`), which hold a
/// buffer's address, stride, record count and type word and an image's size fields and give every
/// other field as 0: a program that can see a bit of those is refused naming the field, and one
/// that keeps only what the table holds translates.
#[test]
fn view_address_fields_the_table_gives_as_0_are_refused() {
    use crate::native::tests::{fspx, fspx_resource};
    // The view at table dword 8, loaded as a buffer's four dwords to s[12:15] or an image's
    // eight to s[12:19]; `read` leaves what it keeps in s20, which is stored.
    let program = |image: bool, read: &[u32]| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            if image { 0xF40C_0302 } else { 0xF408_0302 },
            0xFA00_0020, // s_load_dwordx4 (x8) s[12:15] (s[12:19]), s[4:5], 0x20
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ];
        code.extend_from_slice(read);
        code.extend_from_slice(&[
            0x7E02_0214, // v_mov_b32 v1, s20
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let resources = [
            fspx_resource(3, 3, 0, 0, 4, 0),
            fspx_resource(0, 3, 8, 0, 4, 0),
        ];
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let and = |src: u32, mask: u32| vec![0x8714_FF00 | src, mask]; // s_and_b32 s20, s<src>, mask
    let mov = |src: u32| vec![0xBE94_0300 | src]; // s_mov_b32 s20, s<src>
    // s_lshr_b64 s[20:21], s[12:13], 8, then s_and_b32 s20, s21, mask: dword 1 bits 8 on.
    let shifted = |mask: u32| vec![0x9094_880C, 0x8714_FF15, mask];
    // The compiler can hoist an address mask into an SGPR. This is still exactly 16 bits.
    let register_mask = |mask: u32| vec![0xBE95_03FF, mask, 0x8714_150D];
    let extract = |src: u32, offset: u32, width: u32| vec![0x9394_FF00 | src, width << 16 | offset];
    let accepted = [
        // Both kinds' dword 0 is the view's address in title memory.
        (false, mov(12)),
        (true, mov(12)),
        (false, and(13, 0xFFFF)),
        (false, shifted(0xFF)),
        (false, register_mask(0xFFFF)),
        // The stride (dword 1 bits 16-29), the record count and the type word.
        (false, and(13, 0x3FFF_0000)),
        (false, shifted(0xFFFF)),
        (false, mov(14)),
        (false, mov(15)),

        (true, and(13, 0xC000_0000)),
        (true, and(14, 0x3FFF_FFFF)),
        (true, and(15, 0xF00F_FFFF)),
        (true, vec![0x9014_9E0D]), // width's low two bits: dword 1 >> 30
        (true, extract(14, 14, 16)), // height - 1
        (true, extract(15, 12, 4)), // first level
        // Width: (dword 2 << 2 | dword 1 >> 30) & 0xffff. Neither OR operand is a literal.
        (true, vec![0x8F15_820E, 0x9016_9E0D, 0x8814_1615, 0x8714_FF14, 0xFFFF]),
        // A scalar move between the load and extraction does not expose additional bits.
        (true, vec![0xBE95_030D, 0x9014_9E15]),
    ];
    for (image, read) in accepted {
        let shader = translate_with(&program(image, &read), Options::default());
        assert!(
            shader.as_ref().is_ok_and(|s| s.view_addresses),
            "{read:x?}: {:?}",
            shader.err()
        );
    }
    let prefix = "a view address field the table gives as 0: ";
    let dword_1 = "an image's minimum level or format (dword 1)";
    let refused = [
        (false, mov(13), "a buffer's swizzle (or a texture's dword 1, #407)"),
        (false, and(13, 0xC000_FFFF), "a buffer's swizzle (or a texture's dword 1, #407)"),
        (true, and(13, 0xFF), dword_1),
        (true, and(13, 0x1FF0_0000), dword_1),
        (true, vec![0x9014_9D0D], dword_1), // one bit beyond width
        (true, mov(14), "an image's dword 2"),
        (true, extract(14, 14, 17), "an image's dword 2"),
        (true, and(15, 0x01F0_0000), "an image's tiling"),
        (true, extract(15, 12, 9), "an image's tiling"),
        // A narrowed data result does not hide the whole-word zero test consumed through SCC.
        (true, vec![0x8815_800D, 0x8514_8081], dword_1),
        (true, mov(16), "an image's dwords 4-7"),
    ];
    for (image, read, why) in refused {
        let err = translate_with(&program(image, &read), Options::default()).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. })
                if what.strip_prefix(prefix) == Some(why)),
            "{read:x?}: {err:?}"
        );
    }
}

#[test]
fn a_size_query_of_a_view_at_a_descriptor_index_reads_the_table() {
    use crate::native::tests::{fspx, fspx_resource};
    // The view addresses at table dword 8 (`s[8:11]`, a buffer's four dwords in a table at
    // s[4:5]). A size query scales a descriptor index to whole descriptors into s12 and adds it
    // to the table, loading dwords 0-3 into s[24:27]; `read` leaves what it keeps in s20, which
    // is stored.
    let code_of = |read: &[u32], scaled: bool| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0 (the table's high half)
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBE8C_0381, // s_mov_b32 s12, 1 (the descriptor index)
        ];
        code.extend_from_slice(if scaled {
            &[0x8F0C_850C] // s_lshl_b32 s12, s12, 5
        } else {
            &[0xBE8C_03FF, 0x0000_0004] // s_mov_b32 s12, 4 (a dword into the descriptor)
        });
        code.extend_from_slice(&[
            0x8006_040C, // s_add_u32 s6, s4, s12
            0x8007_FDFF,
            0x0000_0000, // s_add_u32 s7, scc, 0
            0xF408_0603,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[6:7], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ]);
        code.extend_from_slice(read);
        code.extend_from_slice(&[
            0x7E02_0214, // v_mov_b32 v1, s20
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        code
    };
    let program = |read: &[u32], scaled: bool| {
        let resources = [
            fspx_resource(3, 3, 0, 0, 4, 0),
            fspx_resource(0, 3, 8, 0, 4, 0),
        ];
        let part = fspx(&bytes_of(&code_of(read, scaled)), 5 << 1, [32, 1, 1], true, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let and = |src: u32, mask: u32| vec![0x8714_FF00 | src, mask]; // s_and_b32 s20, s<src>, mask
    // A size query's readers: dword 1's width bits, dword 2's width and height, dword 3's
    // levels, and the null test of dword 1 against 0 that decides whether to size at all.
    let accepted = [
        // Dword 1's low bits are a buffer's, the table gives them as 0: the buffer reading.
        and(25, 0xFF),
        and(25, 0xC000_0000),
        and(26, 0x3FFF_FFFF),
        and(27, 0xF00F_FFFF),
        vec![0xBF00_8019, 0x8514_8081], // s_cmp_eq_i32 s25, 0; s_cselect_b32 s20, 1, 0
        vec![0xBF00_8019, 0x8714_FF1A, 0x3FFF_FFFF], // null test, then the height of dword 2
    ];
    for read in accepted {
        let shader = translate_with(&program(&read, true), Options::default());
        assert!(shader.as_ref().is_ok_and(|s| s.view_addresses), "{read:x?}: {:?}", shader.err());
    }
    // Other readers keep the buffer reading, whose stride and record count the table holds
    // (`descriptors::buffer_words`, merged with #545): a buffer's dword 1 bits 0-29 and dword 2.
    for (read, scaled) in [(and(25, 0x1FFF_FFFF), true), (and(25, 0x3FFF_FFFF), true), (and(26, 0x3FFF_FFFF), false)] {
        let shader = translate_with(&program(&read, scaled), Options::default());
        assert!(shader.as_ref().is_ok_and(|s| s.view_addresses), "{read:x?}: {:?}", shader.err());
    }
    // A reader the table cannot feed keeps the refusal: dword 1's top bits (a buffer's swizzle).
    let prefix = "a view address field the table gives as 0: ";
    let (read, why) = (and(25, 0xC000_FFFF), "a buffer's swizzle (or a texture's dword 1, #407)");
    let err = translate_with(&program(&read, true), Options::default()).err();
    assert!(
        matches!(err, Some(ShaderError::Unsupported { what, .. })
            if what.strip_prefix(prefix) == Some(why)),
        "{read:x?}: {err:?}"
    );
}

/// The tail dwords of an image descriptor the program also samples from (a whole eight-dword
/// load used by `image_load`) are built from the view beside its size fields: dword 5 carries
/// the array pitch, the last level and the tuning value, dwords 6 and 7 the compression fields
/// (0 here). The console compiler re-loads a descriptor it samples with to size from it, so a
/// program that reads those dwords as data used to be refused.
#[test]
fn an_image_descriptors_tail_dwords_read_as_data_translate() {
    use crate::native::tests::{fspx, fspx_resource};
    // The view at table dword 8, whole: dwords 0-7 into s[24:31], then sampled and dword 5
    // read as data to s20, which is stored.
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the result UAV)
        0xBE8C_0388, // s_mov_b32 s12, 8 (the descriptor's byte offset)
        0x8006_040C, // s_add_u32 s6, s4, s12
        0x8007_FDFF,
        0x0000_0000, // s_add_u32 s7, scc, 0
        0xF40C_0603,
        0xFA00_0000, // s_load_dwordx8 s[24:31], s[6:7], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0281, // v_mov_b32 v0, 0
        0x7E02_0282, // v_mov_b32 v1, 0
        0xF000_1F08,
        0x0006_0200, // image_load v[2:5], v[0:1], s[24:31] dmask:0xf dim:2D unorm
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_021D, // v_mov_b32 v1, s29 (dword 5)
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let resources = [
        fspx_resource(3, 3, 0, 0, 4, 0),
        fspx_resource(0, 3, 8, 0, 4, 0),
    ];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let program = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    let shader = translate_with(&program, Options::default());
    assert!(shader.is_ok(), "{:?}", shader.err());
}

/// A cube's descriptor read as data beside a size query of it (`image_get_resinfo`, dim 3):
/// its size fields are built from the view as a 2D view's are, with the cube type (11) in
/// dword 3. The tiled-lighting programs size their cube probes so; they were refused as "an
/// image dimension (cube or MSAA)".
#[test]
fn a_cube_descriptor_read_as_data_translates() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the result UAV)
        0xBE8C_0388, // s_mov_b32 s12, 8 (the descriptor's byte offset)
        0x8006_040C, // s_add_u32 s6, s4, s12
        0x8007_FDFF,
        0x0000_0000, // s_add_u32 s7, scc, 0
        0xF40C_0603,
        0xFA00_0000, // s_load_dwordx8 s[24:31], s[6:7], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0280, // v_mov_b32 v0, 0 (level 0)
        0xF038_1F18,
        0x0006_0200, // image_get_resinfo v[2:5], v0, s[24:31] dmask:0xf dim:CUBE unorm
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_021A, // v_mov_b32 v1, s26 (dword 2: width's high bits and height)
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let resources = [
        fspx_resource(3, 3, 0, 0, 4, 0),
        fspx_resource(0, 3, 8, 0, 4, 0),
    ];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let program = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    let shader = translate_with(&program, Options::default());
    assert!(shader.is_ok(), "{:?}", shader.err());
}

// `memory_tests`' descriptor-word dispatches (#545) run only on Windows (WARP), so their
// programs live here and translate on every host too. Each scales the descriptor index of root
// constant s0 to whole descriptors and adds it to the table at s[4:5], whose high half is the
// inline constant 0 (source 0x80: 0x00 would copy s0, a high half the tracer cannot follow)
// carried through SCC, then loads the entry and stores what it reads through the result UAV.
const INDEXED_ENTRY: [u32; 7] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0202,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the result UAV, table dword 0)
    0x8F02_8500, // s_lshl_b32 s2, s0, 5
    0x8002_0402, // s_add_u32 s2, s4, s2
    0x8003_FDFF,
    0x0000_0000, // s_add_u32 s3, scc, 0
];

/// A size query: dwords 0-3 of the entry, dword 1 null-tested, then only the size fields of
/// dwords 1-3 the table holds (a whole dword would show bits it gives as 0, which is refused).
pub(super) fn size_query_at_an_index() -> Vec<u32> {
    let mut w = INDEXED_ENTRY.to_vec();
    w.extend([
        0xF408_0401,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[2:3], 0
        0xBF8C_0000, // s_waitcnt 0
        0xBF00_8011, // s_cmp_eq_i32 s17, 0
        0x8714_FF11,
        0xC000_0001, // s_and_b32 s20, s17, 0xc0000001 (width low bits, texture marker)
        0x8712_FF12,
        0x3FFF_FFFF, // s_and_b32 s18, s18, 0x3fffffff
        0x8713_FF13,
        0xF00F_FFFF, // s_and_b32 s19, s19, 0xf00fffff (all but tiling)
        0x7E02_0214, // v_mov_b32 v1, s20
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0x7E02_0212, // v_mov_b32 v1, s18
        0xE070_0004,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        0x7E02_0213, // v_mov_b32 v1, s19
        0xE070_0008,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:8
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// A buffer's address words: dwords 0-1 of the entry, stored without dword 1's swizzle (bits
/// 30-31, which the table gives as 0).
pub(super) fn buffer_address_at_an_index() -> Vec<u32> {
    let mut w = INDEXED_ENTRY.to_vec();
    w.extend([
        0xF404_0401,
        0xFA00_0000, // s_load_dwordx2 s[16:17], s[2:3], 0
        0xBF8C_0000, // s_waitcnt 0
        0x8711_FF11,
        0x3FFF_FFFF, // s_and_b32 s17, s17, 0x3fffffff (address high, stride)
        0x7E02_0210, // v_mov_b32 v1, s16
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0x7E02_0211, // v_mov_b32 v1, s17
        0xE070_0004,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// An image's tail dwords: the whole entry, read by an `image_load`, then dwords 5-7 stored.
pub(super) fn tail_dwords_at_an_index() -> Vec<u32> {
    let mut w = INDEXED_ENTRY.to_vec();
    w.extend([
        0xF40C_0301,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[2:3], 0
        0xBF8C_0000, // s_waitcnt 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xF000_1F08,
        0x0003_0200, // image_load v[2:5], v[0:1], s[12:19] dmask:0xf dim:2D unorm
        0xBF8C_0000, // s_waitcnt 0
        0x7E02_0211, // v_mov_b32 v1, s17
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0x7E02_0212, // v_mov_b32 v1, s18
        0xE070_0004,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        0x7E02_0213, // v_mov_b32 v1, s19
        0xE070_0008,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:8
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// The layout of those programs: the index as a root constant (user data 0), the table at user
/// data 4 with the result UAV at its dword 0 and the entry's view (`kind`, `stride`, `dwords`)
/// at dword 32.
pub(super) fn indexed_entry_layout(
    kind: ResourceType,
    stride: u32,
    dwords: u8,
) -> (Vec<RootParam>, Vec<UsedResource>) {
    let table = RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 4,
        slot: 1,
    };
    let view = |kind, table_offset_dwords, stride, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 4,
        slot: 1,
    };
    (
        vec![root_const(0, 1), table],
        vec![view(ResourceType::Uav, 0, 0, 4), view(kind, 32, stride, dwords)],
    )
}

/// Those programs track (the table's address and its SCC carry) and lower, reading the view
/// addresses: `memory_tests` dispatches them only on Windows.
#[test]
fn descriptor_words_at_an_index_translate() {
    let programs = [
        ("size query", size_query_at_an_index(), ResourceType::Srv, 0, 4),
        ("buffer address", buffer_address_at_an_index(), ResourceType::Srv, 16, 4),
        ("tail dwords, SRV", tail_dwords_at_an_index(), ResourceType::Srv, 0, 8),
        ("tail dwords, UAV", tail_dwords_at_an_index(), ResourceType::Uav, 0, 8),
    ];
    for (label, words, kind, stride, dwords) in programs {
        let (layout, used) = indexed_entry_layout(kind, stride, dwords);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [1, 1, 1] }),
            code: bytes_of(&words),
        };
        let p = ir::build(&native.code, false, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .unwrap_or_else(|e| panic!("{label}: track: {e:?}"));
        let io = io::raise(&p, &native).unwrap();
        let l = lower::lower(&Parts {
            native: &native, p: &p, st: &st, io: &io, res: &res,
            inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0, mesh_fit: Default::default(),
            atomic_locks: false, bias_as_gradients: false, narrow_waves: false,
            wave32_host: false, zero_copy_memory: false, volume_uav_range: false, view_marks: false,
            rect_list: false, copy_params: [0; 32], bvh_no_hit: false, builder_fenced: false,
        })
        .unwrap_or_else(|e| panic!("{label}: lower: {e:?}"));
        assert!(l.view_addresses, "{label}");
    }
}

/// A per-lane `global_load_dword` of the resource heap's own bytes (the 32-bit heap base plus
/// each lane's index times 32, as the console compiler reads a heap-indexed buffer's record count
/// for `GetDimensions`) reads the host's view addresses at the same byte offset. It used to
/// refuse as "a root UAV or typed root view". Dwords the table does not hold as the console's
/// (dword 1, dwords 4-7, also across 2^32 from a negative offset), an offset not known to be whole
/// descriptors (a shift some lanes skip under a narrower EXEC), an address register (or a copy
/// of it, or its high half) written in fewer lanes than the load, a dword read not 4-byte aligned
/// and a read before the heap stay refused.
#[test]
fn a_per_lane_read_of_the_resource_heaps_bytes_takes_the_view_addresses() {
    const DWORD: u32 = 0xDC30_8000; // global_load_dword v3, v[1:2], off offset:<low 12 bits>
    const DWORDX2: u32 = 0xDC34_8000; // global_load_dwordx2 v[3:4], v[1:2], off offset:<low 12 bits>
    let program = |body: &[u32], load: u32, offset: i32, tail: &[u32]| {
        let mut ops = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (the result UAV)
            0x7E04_0280, // v_mov_b32 v2, 0 (the address high)
        ];
        ops.extend(body);
        ops.extend([
            load | (offset as u32 & 0xFFF),
            0x037D_0001,
            0xBF8C_0000, // s_waitcnt 0
            0xE070_0000,
            0x8002_0300, // buffer_store_dword v3, off, s[8:11], 0
        ]);
        ops.extend(tail);
        ops.push(0xBF81_0000); // s_endpgm
        bytes_of(&ops)
    };
    let indexed = |shift: u32| {
        [
            0x3402_0080 | shift, // v_lshlrev_b32 v1, shift, v0
            0x4A02_0206,         // v_add_nc_u32 v1, s6, v1 (the heap base)
        ]
    };
    const BASE: [u32; 1] = [0x7E02_0206]; // v_mov_b32 v1, s6 (the heap base, no index)
    // v1 = v0, then v1 = v0 << 5 only where v0 < 4: the other lanes keep v0.
    const NARROWED: [u32; 5] = [
        0x7E02_0300, // v_mov_b32 v1, v0
        0x7D88_0084, // v_cmp_gt_u32 vcc_lo, 4, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0x3402_0085, // v_lshlrev_b32 v1, 5, v0
        0x4A02_0206, // v_add_nc_u32 v1, s6, v1
    ];
    const RESTORE: u32 = 0x887E_0C7E; // s_or_b32 exec_lo, exec_lo, s12
    let lowered = |code: Vec<u8>| {
        let table = RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        };
        let heap = RootParam { root: RootType::ResourceHeap, user_data: 6, slot: 1, ..table };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 5,
            layout: vec![table, heap],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [32, 1, 1] }),
            code,
        };
        let p = ir::build(&native.code, false, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower::lower(&Parts {
            native: &native, p: &p, st: &st, io: &io, res: &res,
            inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0, mesh_fit: Default::default(),
            atomic_locks: false, bias_as_gradients: false, narrow_waves: false,
            wave32_host: false, zero_copy_memory: true, volume_uav_range: false, view_marks: false,
            rect_list: false, copy_params: [0; 32], bvh_no_hit: false, builder_fenced: false,
        })
    };
    let l = lowered(program(&indexed(5), DWORD, 8, &[])).expect("a record count read per lane from the heap translates");
    assert!(l.view_addresses, "it reads the host's view addresses");
    // At the heap base alone, the view addresses' load takes the console's byte offset as it is.
    let l = lowered(program(&BASE, DWORD, 8, &[])).expect("the first descriptor's record count translates");
    let offsets: Vec<_> = l.raw_loads.iter().map(|(_, args)| args.get(2).copied().flatten()).collect();
    assert_eq!(offsets, [Some(8)], "{:?}", l.raw_loads);
    // The previous descriptor's record count, at a negative offset.
    lowered(program(&indexed(5), DWORD, -24, &[])).expect("dword 2 at a negative offset translates");
    // Under the same EXEC as the shift, every lane the load runs in was shifted.
    lowered(program(&NARROWED, DWORD, 8, &[RESTORE])).expect("a load under the shift's own EXEC translates");
    // A copy of the address register, written in every lane, is followed.
    const COPIED: [u32; 3] = [
        0x3402_0085, // v_lshlrev_b32 v1, 5, v0
        0x4A08_0206, // v_add_nc_u32 v4, s6, v1 (the heap base)
        0x7E02_0304, // v_mov_b32 v1, v4
    ];
    lowered(program(&COPIED, DWORD, 8, &[])).expect("a copied heap address translates");
    // EXEC restored before the load: the lanes the shift skipped load at the base plus v0.
    let shift_narrowed = [&NARROWED[..4], &[RESTORE, NARROWED[4]]].concat();
    // The shift in every lane, the heap base added under v0 < 4: the other lanes load at v0 << 5.
    let base_narrowed = [0x3402_0085, NARROWED[1], NARROWED[2], NARROWED[4], RESTORE];
    // The same through a copy of the address made under v0 < 4.
    let copy_narrowed = [COPIED[0], COPIED[1], NARROWED[1], NARROWED[2], COPIED[2], RESTORE];
    // The address high written under v0 < 4 (proved for the lanes the move wrote only).
    let high_narrowed = [&indexed(5)[..], &[NARROWED[1], NARROWED[2], 0x7E04_0280, RESTORE]].concat();
    for (body, load, offset, tail, why) in [
        (&base_narrowed[..], DWORD, 8, &[][..], "written in fewer lanes"),
        (&copy_narrowed, DWORD, 8, &[], "written in fewer lanes"),
        (&high_narrowed, DWORD, 8, &[], "written in fewer lanes"),
        // The host's raw load reads 4-byte aligned dwords: offset 10 would read 8.
        (&indexed(5), DWORD, 10, &[], "not 4-byte aligned"),
        (&indexed(5), DWORD, 4, &[], "dword 1"),
        (&indexed(5), DWORD, 16, &[], "a dword past a buffer's descriptor"),
        // Dwords 7 and 0: the last byte wraps past 2^32.
        (&indexed(5), DWORDX2, -4, &[], "a dword past a buffer's descriptor"),
        (&indexed(2), DWORD, 8, &[], "not in whole descriptors"),
        (&shift_narrowed, DWORD, 8, &[], "not in whole descriptors"),
        (&BASE, DWORD, -24, &[], "before the resource heap"),
    ] {
        let e = lowered(program(body, load, offset, tail)).err().unwrap_or_else(|| panic!("{why}: lowered"));
        assert!(format!("{e:?}").contains(why), "{why}: {e:?}");
    }
}

#[test]
fn refusal2_pixel_system_inputs_lower_when_declared() {
    // Reads v0..v6 = Position.xyzw, FrontFace, Ancillary, SampleCoverage
    let code = [
        0x4A00_0300, // v_add_nc_u32_e32 v0, v0, v1
        0x4A00_0500, // v_add_nc_u32_e32 v0, v0, v2
        0x4A00_0700, // v_add_nc_u32_e32 v0, v0, v3
        0x4A00_0900, // v_add_nc_u32_e32 v0, v0, v4
        0x4A00_0B00, // v_add_nc_u32_e32 v0, v0, v5
        0x4A00_0D00, // v_add_nc_u32_e32 v0, v0, v6
        0xF800_180F,
        0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let inputs = vec![
        sig_el("SV_Position", 0, 3, 9, 4, Some(0), 4),
        sig_el("SV_IsFrontFace", 0, 13, 5, 1, Some(1), 1),
        sig_el("SV_SampleIndex", 0, 12, 5, 0, None, 1),
        sig_el("SV_Coverage", 0, 14, 5, 0, None, 1),
    ];
    let out = lower_ps(&code, true, vec![], vec![], 0x7F00, 0, inputs, false).unwrap();
    let isg1 = parsed_isg1(&out.dxil);
    assert!(isg1.iter().any(|e| e.kind == 3));
    assert!(isg1.iter().any(|e| e.kind == 13));
    assert!(isg1.iter().any(|e| e.kind == 12));
    assert!(isg1.iter().any(|e| e.kind == 14));

    // Guessed PS (`FSPG`) infers all 4 system values automatically.
    let container = graphics::container(HwStage::Ps, &bytes_of(&code), &[0u8; 0x10]).unwrap();
    let translated = translate_with(&container, Options::default()).unwrap();
    let guessed_isg1 = parsed_isg1(&translated.dxil);
    for kind in [3u8, 12, 13, 14] {
        assert!(
            guessed_isg1.iter().any(|e| e.kind == kind),
            "guessed ISG1 missing system value kind {kind}"
        );
    }
}

#[test]
fn signed_flbit_i64_lowers_in_pixel_shader() {
    let code = [
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBE84_1800, // s_flbit_i32_i64 s4, s[0:1]
        0x7E00_0204, // v_mov_b32 v0, s4
        0x7E02_02FD, // v_mov_b32 v1, src_scc
        0xF800_180F, 0x0100_0100, // exp mrt0 v0, v1, v0, v1 done vm
        0xBF81_0000,
    ];
    lower_ps(&code, false, vec![root_const(0, 3)], vec![], 0, 0, vec![], false).unwrap();
}

/// `s_absdiff_i32` translates (values: `baremetal-gpu` `addr_tests`).
#[test]
fn absdiff_translates() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x9606_0504, // s_absdiff_i32 s6, s4, s5
        0x7E02_0206, // v_mov_b32 v1, s6
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &part)]), Options::default()).unwrap();
}

/// The DS instructions whose LDS address is M0's (and the lane's) translate (values:
/// `baremetal-gpu` `addr_tests`). An append or consume where the host splits the console's wave
/// (wave64 on 32-lane host waves) makes one atomic for both halves (values: `split_wave_tests`).
#[test]
fn lds_instructions_addressed_by_m0_translate() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |ds: [u32; 2], wave32: bool, threads: u16| {
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBEFC_0380, // s_mov_b32 m0, 0
            ds[0],
            ds[1],
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        // Five user SGPRs and 512 bytes of LDS.
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
        let rsrc2 = 1 << 15 | 5 << 1;
        let part = fspx(&bytes_of(&code), rsrc2, [threads, 1, 1], wave32, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let append = [0xD8F8_0000, 0x0100_0000]; // ds_append v1
    let consume = [0xD8F4_0004, 0x0100_0000]; // ds_consume v1 offset:4
    for ds in [
        append,
        consume,
        [0xDAC4_0000, 0x0100_0000], // ds_read_addtid_b32 v1
    ] {
        translate_with(&program(ds, true, 32), Options::default()).unwrap();
    }
    let host32 = Options { wave32_host: true, ..Options::default() };
    for (ds, threads) in [(append, 32), (append, 64), (consume, 64), (append, 128)] {
        translate_with(&program(ds, false, threads), host32).unwrap();
    }
    // Divergent `ds_append` in a 2-wave (128-thread) group where wave 1 skips the branch cannot
    // meet at a group barrier on the fast path (`DIVERGENT_EXCHANGE`); the communicating
    // schedule takes it, its exchanges outside the lane guard (values: `baremetal-gpu`
    // `split_wave_tests`). The 1-wave (64-thread) version lowers via lockstep.
    let div_code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBEFC_0380, // s_mov_b32 m0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz +2
        append[0],
        append[1],
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let div_prog = |threads: u16| {
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
        let rsrc2 = 1 << 15 | 5 << 1;
        let part = fspx(&bytes_of(&div_code), rsrc2, [threads, 1, 1], false, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    translate_with(&div_prog(64), host32).unwrap();
    for threads in [128, 256] {
        translate_with(&div_prog(threads), host32).unwrap();
    }
    let fast = Options { no_comm_waves: true, ..host32 };
    let err = translate_with(&div_prog(128), fast).err();
    assert!(
        matches!(err, Some(ShaderError::Unsupported { what: super::lower::DIVERGENT_EXCHANGE, .. })),
        "{err:?}"
    );
    // Lockstep's paired form runs each console wave in one host wave, two lanes a thread: the
    // divergent append is one atomic per host wave, of both lanes' valid counts (values:
    // `console_tests`).
    let paired = Options { paired_waves: true, ..host32 };
    for threads in [128, 256] {
        translate_with(&div_prog(threads), paired).unwrap();
    }
}

/// Some of the title's compute programs append to a counter in LDS without setting M0 (the counter
/// at 0 + offset, zeroed and read there by address): M0 read before it is written is LDS address 0,
/// not "a hardware SGPR input".
#[test]
fn an_append_with_m0_never_set_addresses_lds_from_0() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xD8F8_0004, 0x0100_0000, // ds_append v1 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 1 << 15 | 5 << 1, [32, 1, 1], true, &resources);
    translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &part)]), Options::default()).unwrap();
}

/// A loaded buffer descriptor whose stride the program clears (`s_and_b32` of dword 1 with
/// 0xc000ffff, a title's form) is the loaded view read raw, the index adding nothing (RDNA2 ISA
/// 8.1.5): its dword loads translate, by index or by offset. A mask that clears only part of the
/// stride (which may then not be 0), one that also clears base address bits, and a typed load stay
/// refused.
#[test]
fn a_descriptor_with_its_stride_cleared_reads_the_loaded_view_raw() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |mask: u32, load: u32| {
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x870D_FF0D,
            mask, // s_and_b32 s13, s13, mask
            load,
            0x8003_0100, // buffer_load_* v1, v0, s[12:15], 0 (idxen or offen)
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        // A raw UAV at table dword 0, the buffer read at dword 8.
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &part)]), Options::default())
    };
    let (idxen, offen, typed) = (0xE030_2000, 0xE030_1000, 0xE000_2000);
    program(0xC000_FFFF, idxen).unwrap();
    program(0xC000_FFFF, offen).unwrap();
    let refused = |r: Result<_, ShaderError>| match r {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Ok(_) => panic!("translated"),
        Err(e) => panic!("{e}"),
    };
    // A stride of 16 (bit 20) survives 0xc03fffff: the index would still count.
    let part = refused(program(0xC03F_FFFF, idxen));
    assert!(part.contains("dword 1 masked or merged"), "{part}");
    let base = refused(program(0xC000_FFFE, idxen));
    assert!(base.contains("dword 1 masked or merged"), "{base}");
    let format = refused(program(0xC000_FFFF, typed));
    assert!(format.contains("dword 1 masked or merged"), "{format}");
}

/// A buffer descriptor made raw (stride cleared, records times max(stride, 1), bounds in bytes:
/// a title's form before typed loads too) read by a typed load that names its own format
/// (`tbuffer_load_format_*`, by offset) is the loaded view read by bytes. A
/// `buffer_load_format_*`, which reads the view's elements by its format, stays refused.
#[test]
fn a_descriptor_made_raw_serves_a_typed_load_of_its_own_format() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |load: u32| {
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x9390_FF0D,
            0x000E_0010, // s_bfe_u32 s16, s13, 0x000e0010
            0x8490_8110, // s_max_u32 s16, s16, 1
            0x870D_FF0D,
            0xC000_FFFF, // s_and_b32 s13, s13, 0xc000ffff
            0x870F_FF0F,
            0xCFFF_FFFF, // s_and_b32 s15, s15, 0xcfffffff
            0x930E_100E, // s_mul_i32 s14, s14, s16
            0x880F_FF0F,
            0x3000_0000, // s_or_b32 s15, s15, 0x30000000
            load,
            0x8003_0100, // v1 from v0 through s[12:15], offen
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        translate_with(&crate::dxbc::build(&[(FourCC::ACCC, &part)]), Options::default())
    };
    // tbuffer_load_format_x v1, v0, s[12:15], 0 offen format:[BUF_FMT_16_FLOAT]
    program(0xE868_1000).unwrap();
    // The same descriptor's dword loads translated before.
    program(0xE030_1000).unwrap();
    // buffer_load_format_x v1, v0, s[12:15], 0 offen
    match program(0xE000_1000) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert!(what.contains("dword 1 masked or merged"), "{what}")
        }
        r => panic!("{:?}", r.err()),
    }
}

#[test]
fn refusal2_missing_pixel_system_inputs_remain_refused() {
    let read_v0 = [
        0xF800_180F,
        0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    for (label, addr) in [
        ("Position", 1u32 << 8),
        ("FrontFace", 1u32 << 12),
        ("Ancillary", 1u32 << 13),
        ("SampleCoverage", 1u32 << 14),
    ] {
        let err = lower_ps(&read_v0, true, vec![], vec![], addr, 0, vec![], false)
            .err()
            .unwrap_or_else(|| panic!("{label}: expected refusal"));
        assert!(
            err.to_string()
                .contains("a pixel system input the signature lacks"),
            "{label}: got `{err}`"
        );
    }
}

// =========================================================================
// Refusal #3: "a hardware SGPR input"
// =========================================================================

#[test]
fn refusal3_interp_m0_sgpr_and_pops_lower() {
    let ps_in = vec![PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 1,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 0,
    }];
    let sig_in = vec![sig_el("TEXCOORD", 0, 0, 9, 0, Some(0), 4)];

    // 1. Direct `s_mov_b32 m0, s0` (s0 is below default `initialized_sgprs - 2`)
    //    plus `s_sendmsg(MSG_ORDERED_PS_DONE)` which implicitly reads M0 in IR.
    let direct_m0 = [
        0xBEFC_0300, // s_mov_b32 m0, s0
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xBF90_0007, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        0xF800_180F,
        0x0404_0404, // exp mrt0 v4, v4, v4, v4 done vm
        0xBF81_0000,
    ];
    let out = lower_ps(
        &direct_m0,
        true,
        vec![],
        ps_in.clone(),
        1 << 1,
        0,
        sig_in.clone(),
        false,
    )
    .unwrap();
    assert!(!out.rovs);

    // 2. Spilled through `v_writelane_b32` / `v_readlane_b32` into `m0`.
    let spilled_m0 = [
        0xD761_0007,
        0x0001_0000, // v_writelane_b32 v7, s0, 0
        0xD760_0001,
        0x0001_0107, // v_readlane_b32 s1, v7, 0
        0xBEFC_0301, // s_mov_b32 m0, s1
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xF800_180F,
        0x0404_0404,
        0xBF81_0000,
    ];
    lower_ps(&spilled_m0, true, vec![], ps_in, 1 << 1, 0, sig_in, false).unwrap();

    // 3. Guessed PS with POPS (`src_pops_exiting_wave_id` + `MSG_ORDERED_PS_DONE`).
    let guessed_pops = [
        0xBF06_EF09, // s_cmp_eq_u32 s9, src_pops_exiting_wave_id
        0x8502_8281, // s_cselect_b32 s2, 1, 2
        0x7E00_0202, // v_mov_b32_e32 v0, s2
        0xBF90_0007, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    let container =
        graphics::container(HwStage::Ps, &bytes_of(&guessed_pops), &[0u8; 0x10]).unwrap();
    translate_with(&container, Options::default()).unwrap();
}

#[test]
fn refusal3_non_interp_hardware_sgpr_remains_refused() {
    // 1. Live-in s0 read by VALU and exported.
    let alu_sgpr = [
        0x7E00_0200, // v_mov_b32_e32 v0, s0
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    let err = lower_ps(&alu_sgpr, true, vec![], vec![], 0, 0, vec![], false)
        .err()
        .expect("expected refusal");
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");

    // 2. Non-guessed PS with db_shader_control == 0 reading collision id s9.
    let pops_no_ctrl = [
        0x7E00_0209, // v_mov_b32_e32 v0, s9
        0xF800_180F,
        0x0000_0000,
        0xBF81_0000,
    ];
    let err = lower_ps(&pops_no_ctrl, true, vec![], vec![], 0, 0, vec![], false)
        .err()
        .expect("expected refusal");
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");

    // 3. Live-in s0 moved to m0 and read by both v_interp AND v_movrels_b32.
    let ps_in = vec![PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 1,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 0,
    }];
    let sig_in = vec![sig_el("TEXCOORD", 0, 0, 9, 0, Some(0), 4)];
    let m0_movrels = [
        0xBEFC_0300, // s_mov_b32 m0, s0
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0x7E0A_8700, // v_movrels_b32_e32 v5, v0
        0x0608_0B04, // v_add_f32_e32 v4, v4, v5
        0xF800_180F,
        0x0404_0404,
        0xBF81_0000,
    ];
    let err = lower_ps(&m0_movrels, true, vec![], ps_in, 1 << 1, 0, sig_in, false)
        .err()
        .expect("expected refusal");
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");
}

#[test]
fn guessed_pixel_masked_prim_mask_anchors_the_pops_input() {
    let code = [
        0x8705_FF06,
        0x0000_FFFF, // s_and_b32 s5, s6, 0xffff
        0xBEFC_0305, // s_mov_b32 m0, s5
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xBF06_EF07, // s_cmp_eq_u32 s7, src_pops_exiting_wave_id
        0x8512_8081, // s_cselect_b32 s18, 1, 0
        0x7E0A_0212, // v_mov_b32 v5, s18
        0xBF90_0007, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        0xF800_180F,
        0x0404_0504, // exp mrt0 v4, v5, v4, v4 done vm
        0xBF81_0000,
    ];
    let lower = |code: &[u32]| {
        let container = graphics::container(HwStage::Ps, &bytes_of(code), &[0; 0x10]).unwrap();
        translate_with(&container, Options::default())
    };
    lower(&code).unwrap();

    let mut mixed = code;
    mixed[7] = 0x7E0A_0206; // v_mov_b32 v5, s6: the mask also escapes into the export.
    let err = lower(&mixed).err().unwrap();
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");

    let mut scc_use = code;
    scc_use.swap(5, 6); // The select now consumes the SCC result of the mask operation.
    let err = lower(&scc_use).err().unwrap();
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");
}

#[test]
fn guessed_pixel_extracted_prim_mask_anchors_the_pops_input() {
    // Bit-field extraction is another way to prepare M0 for interpolation.
    // The collision ID is s7 because the primitive mask is live-in s6.
    let code = [
        0x9385_FF06,
        0x0010_0000, // s_bfe_u32 s5, s6, 0x00100000 (offset 0, width 16)
        0xBEFC_0305, // s_mov_b32 m0, s5
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xBF06_EF07, // s_cmp_eq_u32 s7, src_pops_exiting_wave_id
        0x8512_8081, // s_cselect_b32 s18, 1, 0
        0x7E0A_0212, // v_mov_b32 v5, s18
        0xBF90_0007, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        0xF800_180F,
        0x0404_0504, // exp mrt0 v4, v5, v4, v4 done vm
        0xBF81_0000,
    ];
    for wave32_host in [false, true] {
        let lower = |code: &[u32]| {
            let container = graphics::container(HwStage::Ps, &bytes_of(code), &[0; 0x10]).unwrap();
            translate_with(&container, Options { wave32_host, ..Options::default() })
        };
        lower(&code).unwrap();

        let mut mixed = code;
        mixed[7] = 0x7E0A_0206; // The live-in mask also escapes into an export.
        let err = lower(&mixed).expect_err("exported mask must remain refused");
        assert!(err.to_string().contains("a hardware SGPR input"), "{err}");

        let mut extracted = code;
        extracted[7] = 0x7E0A_0205; // The extracted mask escapes into an export.
        let err = lower(&extracted).expect_err("exported extraction must remain refused");
        assert!(err.to_string().contains("a hardware SGPR input"), "{err}");

        let mut scc_use = code;
        scc_use.swap(5, 6); // The select consumes the extraction's SCC result.
        let err = lower(&scc_use).expect_err("observable SCC must remain refused");
        assert!(err.to_string().contains("a hardware SGPR input"), "{err}");
    }
}

// =========================================================================
// Refusal #4: "one input interpolated two ways"
// =========================================================================

#[test]
fn refusal4_dual_interpolated_generic_input_splits_onto_fresh_row() {
    // Interpolates attr0.x with PerspectiveCenter (v[0:1]), PerspectiveCentroid
    // (v[2:3]), AND flat provoking vertex (v_interp_mov_f32 p0).
    let code = [
        0xBEFC_0300, // s_mov_b32 m0, s0
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xC814_0002, // v_interp_p1_f32 v5, v2, attr0.x
        0xC815_0003, // v_interp_p2_f32 v5, v3, attr0.x
        0xC81A_0002, // v_interp_mov_f32 v6, p0, attr0.x
        0x0608_0B04, // v_add_f32_e32 v4, v4, v5
        0x0608_0D04, // v_add_f32_e32 v4, v4, v6
        0xF800_180F,
        0x0404_0404, // exp mrt0 v4, v4, v4, v4 done vm
        0xBF81_0000,
    ];
    let ps_in = vec![PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 1,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 0,
    }];
    let sig_in = vec![sig_el("TEXCOORD", 0, 0, 9, 0, Some(0), 4)];
    let out = lower_ps(
        &code,
        true,
        vec![],
        ps_in,
        (1 << 1) | (1 << 2),
        0,
        sig_in,
        false,
    )
    .unwrap();
    let isg1 = parsed_isg1(&out.dxil);
    assert_eq!(isg1.len(), 3, "expected 3 split TEXCOORD elements: {isg1:?}");
    let mut rows: Vec<u32> = isg1.iter().filter_map(|e| e.row).collect();
    rows.sort_unstable();
    rows.dedup();
    assert_eq!(rows.len(), 3, "each mode must live on its own row");
    let mut indices: Vec<u32> = isg1.iter().map(|e| e.index).collect();
    indices.sort_unstable();
    indices.dedup();
    assert_eq!(indices, vec![0, 1, 2], "semantic indices must be unique");

    // Also via guessed graphics (`FSPG`) inferring multiple barycentric pairs.
    let container = graphics::container(HwStage::Ps, &bytes_of(&code), &[0u8; 0x10]).unwrap();
    translate_with(&container, Options::default()).unwrap();
}

#[test]
fn refusal4_non_generic_and_non_provoking_interp_remain_refused() {
    let ps_in = vec![PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 1,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 0,
    }];
    // 1. Non-provoking vertex (p10) stays refused.
    let non_provoking = [
        0xBEFC_0300, // s_mov_b32 m0, s0
        0xC81A_0000, // v_interp_mov_f32 v6, p10, attr0.x
        0xF800_180F,
        0x0606_0606,
        0xBF81_0000,
    ];
    let err = lower_ps(
        &non_provoking,
        true,
        vec![],
        ps_in.clone(),
        1 << 1,
        0,
        vec![sig_el("TEXCOORD", 0, 0, 9, 0, Some(0), 4)],
        false,
    )
    .err()
    .expect("expected refusal");
    assert!(
        err.to_string().contains("non-provoking vertex"),
        "got `{err}`"
    );

    // 2. Non-generic input (kind != 0) interpolated two ways stays refused.
    let dual = [
        0xBEFC_0300,
        0xC810_0000,
        0xC811_0001,
        0xC814_0002,
        0xC815_0003,
        0x0608_0B04,
        0xF800_180F,
        0x0404_0404,
        0xBF81_0000,
    ];
    let err = lower_ps(
        &dual,
        true,
        vec![],
        ps_in,
        (1 << 1) | (1 << 2),
        0,
        vec![sig_el("SV_ClipDistance", 0, 6, 9, 0, Some(0), 4)],
        false,
    )
    .err()
    .expect("expected refusal");
    assert!(
        err.to_string().contains("one input interpolated two ways"),
        "got `{err}`"
    );
}

// =========================================================================
// Former refusal #5: "an address in an SGPR that is no root parameter".
// Such an address now tracks as title memory and plain loads through it
// lower; what still refuses is reading the SGPR itself when nothing declares
// it ("a hardware SGPR input") or building a descriptor around it.
// =========================================================================

#[test]
fn refusal5_guessed_vs_inferred_heap_lowers_while_nonguessed_refuses() {
    // s_mov_b32 s3, 0
    // s_load_dwordx4 s[4:7], s[2:3], 0x0
    // s_waitcnt lgkmcnt(0)
    // buffer_load_dword v1, v0, s[4:7], 0 idxen
    // s_waitcnt vmcnt(0)
    // exp pos0 v1, v1, v1, v1 done
    // s_endpgm
    let guessed_heap_vs = [
        0xBE83_0380,
        0xF408_0101,
        0xFA00_0000,
        0xBF8C_C07F,
        0xE030_2000,
        0x8001_0100,
        0xBF8C_3F70,
        0xF800_08CF,
        0x0101_0101,
        0xBF81_0000,
    ];
    let container =
        graphics::container(HwStage::Vs, &bytes_of(&guessed_heap_vs), &[0u8; 0x10]).unwrap();
    translate_with(&container, Options::default()).unwrap();

    // Non-guessed VS (`layout = []`) reading from undeclared s[2:3] MUST still refuse:
    // the address tracks as title memory, but lowering then reads s[2:3] itself.
    let undeclared_load = [
        0xF400_0101,
        0xFA00_0000, // s_load_dword s4, s[2:3], 0x0
        0xBF8C_C07F,
        0x7E02_0204, // v_mov_b32_e32 v1, s4
        0xF800_08CF,
        0x0101_0101,
        0xBF81_0000,
    ];
    let err = lower_vs(&undeclared_load, true, vec![], false)
        .err()
        .expect("expected refusal");
    assert!(
        err.to_string().contains("a hardware SGPR input"),
        "got `{err}`"
    );
}

#[test]
fn guessed_vertex_rebases_a_header_relative_table_alongside_vertex_fetch() {
    let mut meta = [0u8; 0x30];
    meta[0] = 2;
    meta[12..15].copy_from_slice(&[0x40, 4, 1]);
    meta[0x10] = 0x41;
    meta[0x14..0x16].copy_from_slice(&[2, 3]); // CBV in a table
    meta[0x18] = 8; // descriptor at byte 32 of the table
    meta[0x24..0x27].copy_from_slice(&[4, 0, 3]); // four dwords, relative s0, title slot 3
    let code = [
        0xF408_0200,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 32
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_2000,
        0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
        0xF420_0406,
        0xFA00_0000, // s_buffer_load_dword s16, s[12:15], 0
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x7E04_0210, // v_mov_b32 v2, s16
        0xF800_08CF,
        0x0202_0201, // exp pos0 v1, v2, v2, v2 done
        0xBF81_0000,
    ];
    let lower = |code: &[u32], meta: &[u8]| {
        let container = graphics::container(HwStage::Vs, &bytes_of(code), meta).unwrap();
        translate_with(&container, Options::default())
    };
    let shader = lower(&code, &meta).unwrap();
    assert!(!shader.heap);
    assert_eq!(shader.user_data.len(), 1);
    assert_eq!(shader.user_data[0].slot, 3);
    assert_eq!(shader.user_data[0].root, RootType::Table);
    assert_eq!(shader.table_entries, [(3, 2)]);
    assert!(parsed_isg1(&shader.dxil).iter().any(|e| e.name == "VBU1"));

    // Reading a descriptor past the 16-entry table window (entry 20 = byte 640 = 0x280,
    // table_offset_dwords = 160) reports table_entries = [(3, 21)] for host re-mirroring.
    let mut wide_meta = meta;
    wide_meta[0x18] = 160;
    let mut wide_code = code;
    wide_code[4] = 0xFA00_0280; // s_load_dwordx4 s[12:15], s[4:5], 640
    let wide_shader = lower(&wide_code, &wide_meta).unwrap();
    assert_eq!(wide_shader.table_entries, [(3, 21)]);

    meta[0x25] = 4; // The original absolute interpretation also supports an explicit s4 record.
    assert_eq!(lower(&code, &meta).unwrap().user_data, shader.user_data);

    let unbound = [
        0xF400_0103,
        0xFA00_0000, // s_load_dword s4, s[6:7], 0
        0x7E02_0204, // v_mov_b32 v1, s4
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1, v1, v1, v1 done
        0xBF81_0000,
    ];
    meta[0x25] = 0;
    // An address in the undeclared s[6:7] pair is title memory: inference
    // declares the pair as root constants and the load lowers through the
    // memory space.
    let unbound_shader = lower(&unbound, &meta).unwrap();
    assert!(
        unbound_shader
            .user_data
            .iter()
            .any(|u| u.index == 6 && u.root == RootType::Constants)
            && unbound_shader
                .user_data
                .iter()
                .any(|u| u.index == 7 && u.root == RootType::Constants),
        "{:?}",
        unbound_shader.user_data
    );
}

#[test]
fn guessed_vertex_rebases_a_header_relative_root_view() {
    let mut meta = [0u8; 0x30];
    meta[0] = 2;
    meta[12..15].copy_from_slice(&[0x40, 4, 1]);
    meta[0x10] = 0x41;
    meta[0x14..0x16].copy_from_slice(&[2, 1]); // Root CBV
    meta[0x26] = 3; // Title slot 3
    let code = bytes_of(&[
        0xBE88_0404, // s_mov_b64 s[8:9], s[4:5]
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x3001_4FAC, // s_mov_b32 s11, 0x30014fac
        0xF420_0304,
        0xFA00_0000, // s_buffer_load_dword s12, s[8:11], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_020C, // v_mov_b32 v1, s12
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1, v1, v1, v1 done
        0xBF81_0000,
    ]);
    let lower = |meta: &[u8]| {
        let container = graphics::container(HwStage::Vs, &code, meta).unwrap();
        translate_with(&container, Options::default())
    };
    assert_eq!(lower(&meta).unwrap().root_cbvs, [3]);
    meta[13] = 6;
    let err = lower(&meta).err().unwrap();
    assert!(
        err.to_string()
            .contains("a buffer descriptor built around a computed address"),
        "{err}"
    );
}

// =========================================================================
// Refusal #6: "a vertex fetch format the host's vertex layout lacks"
// =========================================================================

/// Encodes `tbuffer_load_format_{x,xy,xyz,xyzw} v[1..], v0, s[4:7], 0 format:<fmt> idxen`.
fn tbuffer_fetch_vs(fmt: u8, count: u32) -> [u32; 10] {
    let w0 = 0xE800_2000 | (u32::from(fmt) << 19) | ((count - 1) << 16);
    let w1 = 0x8001_0100;
    let exp_v = match count {
        1 => 0x0101_0101,
        2 => 0x0202_0201,
        3 => 0x0303_0201,
        _ => 0x0403_0201,
    };
    [
        0xF408_0100,
        0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        w0,
        w1,          // tbuffer_load_format_* v[1..], v0, s[4:7], 0 format:<fmt> idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF,
        exp_v,       // exp pos0 ... done
        0xBF81_0000, // s_endpgm
        0xBF80_0000, // s_nop 0 (padding)
    ]
}

#[test]
fn refusal6_all_42_vertex_fetch_formats_and_partial_loads_lower() {
    // (GFX10 unified format number, load count, expected semantic name, expected comp, expected cols)
    let cases: &[(u8, u32, &str, u8, u8)] = &[
        // 8-bit 1/2/4 channels
        (1, 1, "VBN1", 9, 1),
        (2, 1, "VBQ1", 9, 1),
        (5, 1, "VBB1", 5, 1),
        (6, 1, "VBC1", 4, 1),
        (14, 2, "VBN2", 9, 2),
        (15, 2, "VBQ2", 9, 2),
        (18, 2, "VBB2", 5, 2),
        (19, 2, "VBC2", 4, 2),
        (56, 4, "VBN4", 9, 4),
        (57, 4, "VBQ4", 9, 4),
        (60, 4, "VBB4", 5, 4),
        (61, 4, "VBC4", 4, 4),
        // 16-bit 1/2/4 channels
        (7, 1, "VBM1", 9, 1),
        (8, 1, "VBS1", 9, 1),
        (11, 1, "VBW1", 5, 1),
        (12, 1, "VBK1", 4, 1),
        (13, 1, "VBH1", 9, 1),
        (23, 2, "VBM2", 9, 2),
        (24, 2, "VBS2", 9, 2),
        (27, 2, "VBW2", 5, 2),
        (28, 2, "VBK2", 4, 2),
        (29, 2, "VBH2", 9, 2),
        (65, 4, "VBM4", 9, 4),
        (66, 4, "VBS4", 9, 4),
        (69, 4, "VBW4", 5, 4),
        (70, 4, "VBK4", 4, 4),
        (71, 4, "VBH4", 9, 4),
        // 32-bit 1/2/3/4 channels
        (20, 1, "VBU1", 5, 1),
        (21, 1, "VBI1", 4, 1),
        (22, 1, "VBF1", 9, 1),
        (62, 2, "VBU2", 5, 2),
        (63, 2, "VBI2", 4, 2),
        (64, 2, "VBF2", 9, 2),
        (72, 3, "VBU3", 5, 3),
        (73, 3, "VBI3", 4, 3),
        (74, 3, "VBF3", 9, 3),
        (75, 4, "VBU4", 5, 4),
        (76, 4, "VBI4", 4, 4),
        (77, 4, "VBF4", 9, 4),
        // Packed formats
        (36, 3, "VBG3", 9, 3), // [11, 11, 10] Float
        (50, 4, "VBP4", 9, 4), // [10, 10, 10, 2] Unorm
        (51, 4, "VBT4", 9, 4), // [10, 10, 10, 2] Snorm
        // Partial channel loads (w.len() > count)
        (71, 3, "VBH4", 9, 4), // xyz of [16,16,16,16] Float
        (50, 3, "VBP4", 9, 4), // xyz of [10,10,10,2] Unorm
        (56, 3, "VBN4", 9, 4), // xyz of [8,8,8,8] Unorm
    ];
    for &(fmt, count, expect_name, expect_comp, expect_cols) in cases {
        let code = tbuffer_fetch_vs(fmt, count);
        for rect_list in [false, true] {
            let out = lower_vs(&code, true, vertex_table_layout(), rect_list)
                .unwrap_or_else(|e| panic!("fmt={fmt} count={count} rect={rect_list}: {e}"));
            let isg1 = parsed_isg1(&out.dxil);
            let el = isg1
                .iter()
                .find(|e| e.name == expect_name)
                .unwrap_or_else(|| {
                    panic!("fmt={fmt} count={count}: missing `{expect_name}` in {isg1:?}")
                });
            assert_eq!(el.comp, expect_comp, "{expect_name}");
            assert_eq!(el.cols, expect_cols, "{expect_name}");
        }
    }
}

#[test]
fn refusal6_unsupported_vertex_fetch_formats_remain_refused() {
    let bad_tbuffer: &[(u8, u32, &str)] = &[
        (9, 1, "16 Uscaled"),
        (10, 1, "16 Sscaled"),
        (44, 4, "2_10_10_10 Unorm (low 2-bit)"),
        (43, 3, "10_11_11 Float (reversed)"),
        (54, 4, "10_10_10_2 Uint"),
        (55, 4, "10_10_10_2 Sint"),
        (29, 4, "xyzw load from 2-channel 16_16 Float (count > w.len())"),
    ];
    for &(fmt, count, label) in bad_tbuffer {
        let code = tbuffer_fetch_vs(fmt, count);
        let err = lower_vs(&code, true, vertex_table_layout(), false)
            .err()
            .unwrap_or_else(|| panic!("{label}: expected refusal"));
        assert!(
            err.to_string()
                .contains("a vertex fetch format the host's vertex layout lacks"),
            "{label}: got `{err}`"
        );
    }

    // Untyped `buffer_load_format_xyzw` (format == None) must remain refused.
    let untyped_format = [
        0xF408_0100,
        0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
        0xBF8C_C07F,
        0xE00C_2000,
        0x8001_0100, // buffer_load_format_xyzw v[1:4], v0, s[4:7], 0 idxen
        0xBF8C_3F70,
        0xF800_08CF,
        0x0403_0201,
        0xBF81_0000,
    ];
    let err = lower_vs(&untyped_format, true, vertex_table_layout(), false)
        .err()
        .expect("expected refusal");
    assert!(
        err.to_string()
            .contains("a vertex fetch format the host's vertex layout lacks"),
        "untyped buffer_load_format: got `{err}`"
    );
}

// =========================================================================
// Compute: "a typed buffer store of some channels or at an offset"
// =========================================================================

/// A wave32 compute program whose table in user data 0 holds a typed buffer
/// UAV: each lane stores registers from v1 on (copies of its lane number) to
/// element `lane` with the typed store `store` (two words).
fn typed_store_cs(store: [u32; 2]) -> Result<Lowered, ShaderError> {
    typed_store_cs_after(&[], store)
}

/// [`typed_store_cs`] with the words `setup` run just before the store.
fn typed_store_cs_after(setup: &[u32], store: [u32; 2]) -> Result<Lowered, ShaderError> {
    store_cs(4, setup, store)
}

/// [`typed_store_cs_after`] with a descriptor of `dwords` (4, or 8 for an
/// image) in s[8:].
fn store_cs(dwords: u8, setup: &[u32], store: [u32; 2]) -> Result<Lowered, ShaderError> {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        // s_load_dwordx4 s[8:11] (x8 s[8:15]), s[4:5], 0x0
        if dwords == 8 {
            0xF40C_0202
        } else {
            0xF408_0202
        },
        0xFA00_0000,
        0x7E02_0300, // v_mov_b32 v1, v0
        0x7E04_0300, // v_mov_b32 v2, v0
        0x7E06_0300, // v_mov_b32 v3, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend_from_slice(setup);
    words.extend([store[0], store[1], 0xBF81_0000]); // then s_endpgm
    let table = RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![table],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [32, 1, 1] }),
        code: bytes_of(&words),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    })
}

#[test]
fn signed_i16_add_and_sub_lower_with_and_without_clamp() {
    for (opcode, opsel) in [(0x30d, 0b0001), (0x30e, 0b1010)] {
        for clamp in [false, true] {
            let setup = [
                0x7E02_02FF, 0xA1B2_C3D4, // v1: old destination
                0x7E04_02FF, 0x7FFF_8000, // v2: 32767 high, -32768 low
                0x7E06_02FF, 0x0001_0001, // v3: 1 in either half
                0xD400_0001 | opcode << 16 | u32::from(clamp) << 15 | opsel << 11,
                0x0002_0702, // v1 = op(v2, v3)
            ];
            store_cs(4, &setup, [0xE070_0000, 0x8002_0100]).unwrap();
        }
    }
}

/// Typed stores of one, two or three channels write the whole element (0 in
/// the channels they do not name: `stride_tests` runs one), so they lower as
/// the four-channel store does.
#[test]
fn typed_buffer_stores_of_some_channels_lower() {
    let stores: &[(u32, &str)] = &[
        (0xE010_2000, "buffer_store_format_x v1, v0, s[8:11], 0 idxen"),
        (0xE014_2000, "buffer_store_format_xy v[1:2], v0, s[8:11], 0 idxen"),
        (0xE018_2000, "buffer_store_format_xyz v[1:3], v0, s[8:11], 0 idxen"),
        (0xE01C_2000, "buffer_store_format_xyzw v[1:4], v0, s[8:11], 0 idxen"),
        (0xE210_2000, "buffer_store_format_d16_x v1, v0, s[8:11], 0 idxen"),
        (0xE214_2000, "buffer_store_format_d16_xy v1, v0, s[8:11], 0 idxen"),
        (0xE218_2000, "buffer_store_format_d16_xyz v[1:2], v0, s[8:11], 0 idxen"),
        (0xE21C_2000, "buffer_store_format_d16_xyzw v[1:2], v0, s[8:11], 0 idxen"),
    ];
    for &(w0, asm) in stores {
        let l = typed_store_cs([w0, 0x8002_0100]).unwrap_or_else(|e| panic!("{asm}: {e}"));
        assert!(!l.dxil.is_empty(), "{asm}");
    }
}

/// A typed view has no bytes inside an element to address: a typed store at
/// an offset stays refused.
#[test]
fn typed_buffer_stores_at_an_offset_remain_refused() {
    let stores: &[([u32; 2], &str)] = &[
        ([0xE010_2004, 0x8002_0100], "buffer_store_format_x v1, v0, s[8:11], 0 idxen offset:4"),
        ([0xE010_3000, 0x8002_0102], "buffer_store_format_x v1, v[2:3], s[8:11], 0 idxen offen"),
        ([0xE01C_2004, 0x8002_0100], "buffer_store_format_xyzw v[1:4], v0, s[8:11], 0 idxen offset:4"),
    ];
    for &(store, asm) in stores {
        let err = typed_store_cs(store).err().unwrap_or_else(|| panic!("{asm}: expected refusal"));
        assert!(err.to_string().contains("a typed buffer store at an offset"), "{asm}: got `{err}`");
    }
}

/// A scalar offset register that provably holds 0 (a move of the constant) is
/// no offset: the store lowers, whatever its channel count.
#[test]
fn typed_buffer_stores_at_a_zero_sgpr_offset_lower() {
    let stores: &[(u32, &str)] = &[
        (0xE01C_2000, "buffer_store_format_xyzw v[1:4], v0, s[8:11], s2 idxen"),
        (0xE010_2000, "buffer_store_format_x v1, v0, s[8:11], s2 idxen"),
    ];
    for &(w0, asm) in stores {
        // s_mov_b32 s2, 0
        let l = typed_store_cs_after(&[0xBE82_0380], [w0, 0x0202_0100])
            .unwrap_or_else(|e| panic!("{asm}: {e}"));
        assert!(!l.dxil.is_empty(), "{asm}");
    }
}

/// A scalar offset register holding another constant, or a value that is not
/// known, is an offset: refused, not dropped.
#[test]
fn typed_buffer_stores_at_a_nonzero_or_unknown_sgpr_offset_remain_refused() {
    let setups: &[(u32, &str)] = &[
        (0xBE82_0384, "s_mov_b32 s2, 4"),
        (0xBE82_0300, "s_mov_b32 s2, s0"),
    ];
    for &(setup, asm) in setups {
        // buffer_store_format_xyzw v[1:4], v0, s[8:11], s2 idxen
        let err = typed_store_cs_after(&[setup], [0xE01C_2000, 0x0202_0100])
            .err()
            .unwrap_or_else(|| panic!("{asm}: expected refusal"));
        assert!(err.to_string().contains("a typed buffer store at an offset"), "{asm}: got `{err}`");
    }
}

// =========================================================================
// "v_cvt_pknorm_u16_f32 is not supported"
// =========================================================================

#[test]
fn normalized_16_bit_packing_lowers_in_pixel_shader() {
    // v_mov_b32_e32 v1, 0.5
    // v_mov_b32_e32 v2, 1.0
    // <pack> v0, <src0>, <src1>
    // exp mrt0 v0, v0, v0, v0 done vm
    // s_endpgm
    let code = |pack: [u32; 2]| {
        [
            0x7E02_02F0,
            0x7E04_02F2,
            pack[0],
            pack[1],
            0xF800_180F,
            0x0000_0000,
            0xBF81_0000,
        ]
    };
    for (what, pack) in [
        (
            "v_cvt_pknorm_u16_f32 v0, v1, v2",
            [0xD769_0000, 0x0202_0501],
        ),
        (
            "v_cvt_pknorm_i16_f32 v0, v1, v2",
            [0xD768_0000, 0x0202_0501],
        ),
        (
            "v_cvt_pknorm_u16_f32 v0, |v1|, -v2",
            [0xD769_0100, 0x4202_0501],
        ),
        (
            "v_cvt_pknorm_u16_f32 v0, 0.5, v2",
            [0xD769_0000, 0x0202_04F0],
        ),
    ] {
        for wave32_host in [false, true] {
            lower_ps(&code(pack), true, vec![], vec![], 0, 0, vec![], wave32_host)
                .unwrap_or_else(|e| panic!("{what}, wave32_host={wave32_host}: {e}"));
        }
    }
    // v_cvt_pknorm_u16_f16 v0, v1, v2: the f16 forms stay refused.
    let f16 = code([0xD713_0000, 0x0202_0501]);
    let err = lower_ps(&f16, true, vec![], vec![], 0, 0, vec![], false)
        .err()
        .expect("expected refusal");
    assert!(
        err.to_string()
            .contains("v_cvt_pknorm_u16_f16 is not supported"),
        "got `{err}`"
    );
}

// =========================================================================
// "s_pack_ll_b32_b16 / s_bfm_b64 / s_bitreplicate_b64_b32 / v_mad_u32_u16
// is not supported"
// =========================================================================

#[test]
fn scalar_packs_masks_and_16_bit_mads_lower_in_pixel_shader() {
    // s_mov_b32 s0, 0x12345678
    // s_mov_b32 s1, 0x9abcdef0
    // <op>: a scalar result in s2 (s[2:3]), or the mad's in v0
    // v_mov_b32_e32 v0, s2         (scalar ops)
    // v_mov_b32_e32 v1, s2 (s3)    (scalar ops)
    // exp mrt0 v0, v1, v0, v1 done vm
    // s_endpgm
    let code = |op: &[u32], wide: bool| {
        let mut w = vec![0xBE80_03FF, 0x1234_5678, 0xBE81_03FF, 0x9ABC_DEF0];
        w.extend_from_slice(op);
        if op.len() == 1 {
            w.extend([0x7E00_0202, if wide { 0x7E02_0203 } else { 0x7E02_0202 }]);
        }
        w.extend([0xF800_180F, 0x0100_0100, 0xBF81_0000]);
        w
    };
    // v_mov_b32_e32 v1, s0; v_mov_b32_e32 v2, s1; then the mad.
    let mad = |word0: u32, word1: u32| [0x7E02_0200, 0x7E04_0201, word0, word1];
    for (what, op) in [
        ("s_pack_ll_b32_b16 s2, s0, s1", code(&[0x9902_0100], false)),
        ("s_pack_lh_b32_b16 s2, s0, s1", code(&[0x9982_0100], false)),
        ("s_pack_hh_b32_b16 s2, s0, s1", code(&[0x9A02_0100], false)),
        ("s_bfm_b64 s[2:3], s0, s1", code(&[0x9282_0100], true)),
        ("s_bfm_b64 s[2:3], 40, 3", code(&[0x9282_83A8], true)),
        (
            "s_bitreplicate_b64_b32 s[2:3], s0",
            code(&[0xBE82_3B00], true),
        ),
        (
            "v_mad_u32_u16 v0, v1, v2, v1",
            code(&mad(0xD773_0000, 0x0406_0501), false),
        ),
        (
            "v_mad_u32_u16 v0, v1, v2, v1 op_sel:[1,0,0,0]",
            code(&mad(0xD773_0800, 0x0406_0501), false),
        ),
        (
            "v_mad_u32_u16 v0, v1, v2, v1 op_sel:[0,1,0,0]",
            code(&mad(0xD773_1000, 0x0406_0501), false),
        ),
        (
            "v_mad_u32_u16 v0, v1, v2, v1 op_sel:[1,1,0,0]",
            code(&mad(0xD773_1800, 0x0406_0501), false),
        ),
        (
            "v_mad_u32_u16 v0, s0, 7, v1",
            code(&mad(0xD773_0000, 0x0405_0E00), false),
        ),
    ] {
        for wave32_host in [false, true] {
            lower_ps(&op, true, vec![], vec![], 0, 0, vec![], wave32_host)
                .unwrap_or_else(|e| panic!("{what}, wave32_host={wave32_host}: {e}"));
        }
    }
    // v_mad_u32_u16 v0, v1, v2, v1 op_sel:[0,0,1,0]: op_sel on the 32-bit
    // addend has no meaning in the manual and stays refused.
    let opsel2 = code(&mad(0xD773_2000, 0x0406_0501), false);
    let err = lower_ps(&opsel2, true, vec![], vec![], 0, 0, vec![], false)
        .err()
        .expect("expected refusal");
    assert!(
        err.to_string()
            .contains("op_sel or modifiers on a 32-bit operand"),
        "got `{err}`"
    );
}

/// What "a computed buffer descriptor used as a view" names: only an image
/// instruction asks for a view of four computed dwords, as its sampler (told
/// apart here) or as a 128-bit image descriptor (`r128`, instruction bit 15).
/// The refusal is reported where the missing result is first needed.
#[test]
fn guessed_pixel_computed_samplers_and_short_images_remain_refused() {
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // CBV, root constants in slot 0, live-in s0
    let head = [
        0xBE8C_030A, // s_mov_b32 s12, s10
        0xBE8D_0380, // s_mov_b32 s13, 0
        0xF40C_0406,
        0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0x0
        0xBE98_03FF,
        0x0001_2345, // s_mov_b32 s24, 0x12345
        0xBE99_03FF,
        0x00FF_F000, // s_mov_b32 s25, 0xfff000
        0xBE9A_0300, // s_mov_b32 s26, s0
        0xBE9B_0380, // s_mov_b32 s27, 0
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC80C_0100, // v_interp_p1_f32 v3, v0, attr0.y
        0xC80D_0101, // v_interp_p2_f32 v3, v1, attr0.y
    ];
    // image_sample_lz v[4:7], v[2:3], s[16:23], s[24:27] dmask:0xf dim:2D
    let sample = [0xF09C_0F08, 0x00C4_0402];
    let tail = [
        0xF800_180F,
        0x0706_0504, // exp mrt0 v4, v5, v6, v7 done vm
        0xBF81_0000,
    ];
    let options = Options { wave32_host: true, zero_copy_memory: true, ..Options::default() };
    let run = |mid: &[u32]| {
        let code: Vec<u32> = head.iter().chain(mid).chain(&tail).copied().collect();
        let c = graphics::container(HwStage::Ps, &bytes_of(&code), &meta).unwrap();
        translate_with(&c, options)
    };
    // Sampler dword 2 from a root constant: refused at the export, 8 bytes on.
    let at = 4 * head.len() + 8;
    let err = run(&sample).err().unwrap();
    assert_eq!(err, ShaderError::Unsupported { offset: at, what: "a sampler built from computed words" });
    // The same sampler with dword 2 fixed is an immediate sampler.
    let fixed = [0xBE9A_0380, sample[0], sample[1]]; // s_mov_b32 s26, 0
    assert_eq!(run(&fixed).unwrap().samplers, [[0x0001_2345, 0x00FF_F000, 0, 0]]);
    // Scalar construction is folded only when every contributing word is
    // known. This shift used to hide the immediate sampler behind BuiltMemory.
    let computed = [0xBE9C_0381, 0x8F1A_841C, sample[0], sample[1]];
    assert_eq!(run(&computed).unwrap().samplers, [[0x0001_2345, 0x00FF_F000, 16, 0]]);
    // Exact bit identities preserve the identity of a loaded texture view.
    let identity = [0x8710_C110, fixed[0], sample[0], sample[1]]; // s_and_b32 s16, s16, -1
    assert_eq!(run(&identity).unwrap().samplers, [[0x0001_2345, 0x00FF_F000, 0, 0]]);
    // A 64-bit bit-field mask constructs both sampler words, including
    // fields in the high dword. Counts use only their low six bits.
    for (width, shift) in [(0u32, 54u32), (2, 54), (31, 31), (32, 0), (63, 1), (64, 0), (65, 65)] {
        let mask = ((1u64 << (width & 63)) - 1) << (shift & 63);
        let built = [
            0xBE9C_03FF, width, // s_mov_b32 s28, width
            0xBE9D_03FF, shift, // s_mov_b32 s29, shift
            0x9298_1D1C, // s_bfm_b64 s[24:25], s28, s29
            fixed[0], sample[0], sample[1],
        ];
        assert_eq!(run(&built).unwrap().samplers, [[mask as u32, (mask >> 32) as u32, 0, 0]]);
    }
    let dynamic = [0x9298_B600, fixed[0], sample[0], sample[1]]; // s_bfm_b64 s[24:25], s0, 54
    assert!(run(&dynamic).is_err(), "a runtime mask is not an immediate sampler");
    // Pair identities must preserve both words' load provenance.
    let pair_identity = [0x8790_C110, fixed[0], sample[0], sample[1]]; // s_and_b64 s[16:17], s[16:17], -1
    assert_eq!(run(&pair_identity).unwrap().samplers, [[0x0001_2345, 0x00FF_F000, 0, 0]]);
    let pair_changed = [0x8790_FF10, 0xffff_fffe, fixed[0], sample[0], sample[1]];
    assert!(run(&pair_changed).err().unwrap().to_string().contains("descriptor changed after loading"));
    // Compilers XOR-encode spilled descriptor words with a live mask, then
    // decode them with the same mask. Cancel both 32- and 64-bit identities.
    for xor in [0x8910_0010, 0x8990_0010] { // s_xor_b32/b64 s16, s16, s0
        let decoded = [xor, xor, fixed[0], sample[0], sample[1]];
        assert!(run(&decoded).is_ok());
        let edited = [xor, fixed[0], sample[0], sample[1]];
        assert!(run(&edited).err().unwrap().to_string().contains("descriptor changed after loading"));
    }
    // Associative cancellation, through two distinct masks and reordered terms.
    let decoded = [0x8910_0010, 0x8910_0110, 0x8910_0010, 0x8910_0110, fixed[0], sample[0], sample[1]];
    assert!(run(&decoded).is_ok());
    let different_masks = [0x8910_0010, 0x8910_0110, fixed[0], sample[0], sample[1]];
    assert!(run(&different_masks).err().unwrap().to_string().contains("descriptor changed after loading"));
    // A real descriptor edit still needs a corresponding host view. Do not
    // silently sample the original texture when any descriptor bit changes.
    let changed = [0x8710_FF10, 0xffff_fffe, fixed[0], sample[0], sample[1]];
    assert!(run(&changed).err().unwrap().to_string().contains("descriptor changed after loading"));
    // A 128-bit image descriptor of loaded and built dwords.
    let short = [
        0xBE93_03FF,
        0x0001_2345, // s_mov_b32 s19, 0x12345
        fixed[0],
        sample[0] | 1 << 15, // ... s[16:19], s[24:27] ... r128
        sample[1],
    ];
    let err = run(&short).err().unwrap();
    assert_eq!(
        err,
        ShaderError::Unsupported { offset: at + 12, what: "a computed buffer descriptor used as a view" }
    );
}

// =========================================================================
// Compute: "an image store of some channels"
// =========================================================================

/// Image stores of some channels write the whole texel (0 in the channels
/// dmask leaves out: `valu_tests` runs some), the data holding the dmask's
/// channels in turn, so they lower as the four-channel store does.
#[test]
fn image_stores_of_some_channels_lower() {
    // v_mov_b32 v5, v0; v_mov_b32 v6, 0: the texel (lane, 0).
    let at = [0x7E0A_0300, 0x7E0C_0280];
    let stores: &[(u32, u32, &str)] = &[
        (
            0xF020_1108,
            0x0002_0105,
            "image_store v1, v[5:6], s[8:15] dmask:0x1 dim:2D unorm",
        ),
        (
            0xF020_1308,
            0x0002_0105,
            "image_store v[1:2], v[5:6], s[8:15] dmask:0x3 dim:2D unorm",
        ),
        (
            0xF020_1508,
            0x0002_0105,
            "image_store v[1:2], v[5:6], s[8:15] dmask:0x5 dim:2D unorm",
        ),
        (
            0xF020_1E08,
            0x0002_0105,
            "image_store v[1:3], v[5:6], s[8:15] dmask:0xe dim:2D unorm",
        ),
        (
            0xF020_1F08,
            0x0002_0105,
            "image_store v[1:4], v[5:6], s[8:15] dmask:0xf dim:2D unorm",
        ),
        (
            0xF020_1508,
            0x8002_0105,
            "image_store v1, v[5:6], s[8:15] dmask:0x5 dim:2D unorm d16",
        ),
    ];
    for &(w0, w1, asm) in stores {
        let l = store_cs(8, &at, [w0, w1]).unwrap_or_else(|e| panic!("{asm}: {e}"));
        assert!(!l.dxil.is_empty(), "{asm}");
    }
    // dmask 0: what the hardware stores is not documented.
    let err = store_cs(8, &at, [0xF020_1008, 0x0002_0105])
        .err()
        .expect("expected refusal");
    assert!(
        err.to_string().contains("an image store of no channel"),
        "got `{err}`"
    );
}

// =========================================================================
// Compute: "a buffer descriptor built around a computed address"
// =========================================================================

/// A wave32 compute program: s0 is a root constant holding a title address,
/// s2 a table with a raw UAV. Each lane builds a descriptor over `s0 + 16`
/// in s[4:7], loads dword `lane` from it by byte offset and stores it to
/// dword `lane` of the UAV. `computed` is what the translation of a
/// computed descriptor asks for (title memory, as the native host does).
fn computed_descriptor_cs(computed: bool) -> Result<Lowered, ShaderError> {
    let words = [
        0x8004_9000u32, // s_add_u32 s4, s0, 16
        0x8205_8080,    // s_addc_u32 s5, 0, 0
        0x8705_FF05,
        0x0000_FFFF, // s_and_b32 s5, s5, 0xffff
        0xBE86_0384, // s_mov_b32 s6, 4
        0xBE87_03FF,
        0x0001_4FAC, // s_mov_b32 s7, 0x00014fac
        0xBE8C_0302, // s_mov_b32 s12, s2
        0xBE8D_0380, // s_mov_b32 s13, 0
        0xF408_0406,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000,
        0x8001_0201, // buffer_load_dword v2, v1, s[4:7], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x8004_0201, // buffer_store_dword v2, v1, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(RootType::Constants, 2, 0, 0), param(RootType::Table, 1, 2, 1)],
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
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [32, 1, 1] }),
        code: bytes_of(&words),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), computed)?;
    let io = io::raise(&p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: computed,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    })
}

/// A compute buffer load through a descriptor built around a computed
/// address reads title memory, as the guessed pixel path does.
#[test]
fn compute_computed_buffer_loads_use_title_memory() {
    let err = computed_descriptor_cs(false).err().expect("refused without title memory");
    assert!(
        err.to_string().contains("a buffer descriptor built around a computed address"),
        "got `{err}`"
    );
    let l = computed_descriptor_cs(true).unwrap_or_else(|e| panic!("{e}"));
    assert!(!l.dxil.is_empty());
}

// =========================================================================
// Compute: "a structured buffer of unknown stride"
// =========================================================================

/// A wave32 compute program: s0 a table with an SRV, s1 a table with a raw
/// UAV. Each lane reads dword 1 of element `lane` of the SRV by index and
/// stores it to dword `lane` of the UAV. `stride` is what the metadata says
/// of the SRV (FSPX records say 0).
fn indexed_srv_cs(stride: u32) -> Result<Lowered, ShaderError> {
    let words = [
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_2004,
        0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen offset:4
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x8004_0201, // buffer_store_dword v2, v1, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let table = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, user_data, slot, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride,
        dwords: 4,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![table(0, 0), table(1, 1)],
        used: vec![used(ResourceType::Srv, 0, 0, stride), used(ResourceType::Uav, 1, 1, 0)],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [32, 1, 1] }),
        code: bytes_of(&words),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    })
}

/// A table SRV the metadata gives no stride is read by element at the
/// stride of its view in the host's view-stride table, as a heap-indexed
/// one is; one with a stride keeps it.
#[test]
fn indexed_table_buffers_without_a_stride_use_the_view_stride_table() {
    for stride in [0, 16] {
        let l = indexed_srv_cs(stride).unwrap_or_else(|e| panic!("stride {stride}: {e}"));
        assert!(!l.dxil.is_empty());
    }
}

/// A compute program adds dword 2 of 4-dword root constants (s6) to a 1-dword constant (s2) and
/// stores the sum through the table two slots on (s8): each read names its parameter and dword.
/// Without the root signature the 4-dword block is guessed one dword (no slot 2), so s6 is
/// refused.
#[test]
fn compute_root_constants_reach_the_user_data() {
    use crate::native::tests::{fspx_resource, fspx_with, rts0};
    let code = bytes_of(&[
        0xBE89_0380, // s_mov_b32 s9, 0
        0xF408_0304,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[8:9], 0x0
        0x7E00_0206, // v_mov_b32 v0, s6
        0x4A00_0002, // v_add_nc_u32 v0, s2, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x8003_0001, // buffer_store_dword v0, v1, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let records = [
        fspx_resource(2, 0, 0, 0, 2, 0),
        fspx_resource(2, 0, 0, 1, 4, 1),
        fspx_resource(3, 3, 0, 0, 8, 3),
    ];
    let container = |root: Option<&[u8]>| {
        let part = fspx_with(&code, 9 << 1, [64, 1, 1], true, &records, root);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let root = rts0(&[(1, 1), (1, 4), (0, 0), (0, 0)]);
    let shader = translate_with(&container(Some(&root)), Options::default()).unwrap();
    let reads: Vec<_> = shader
        .user_data
        .iter()
        .map(|u| (u.index, u.slot, u.root, u.dword))
        .collect();
    for read in [
        (2, 0, RootType::Constants, 0),
        (6, 1, RootType::Constants, 2),
        (8, 3, RootType::Table, 0),
    ] {
        assert!(reads.contains(&read), "{reads:?}");
    }
    let err = translate_with(&container(None), Options::default()).unwrap_err();
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");
}


/// SOP2 ABS(DIFF) subtracts and takes the absolute value in signed 32 bits;
/// SCC observes the result, including wrapped overflow and INT_MIN.
#[test]
fn absdiff_i32_and_its_scc_lower() {
    for (a, b) in [(1, 7), (7, 1), (0, 0), (0x8000_0000, 0), (0x7fff_ffff, 0xffff_ffff)] {
        let code = [
            0xBE80_03FF, a, 0xBE81_03FF, b, // s0, s1
            0x9602_0100, // s_absdiff_i32 s2, s0, s1
            0x8503_8180, // s_cselect_b32 s3, 0, 1 (consume SCC)
            0x7E00_0202, 0x7E02_0203, // v0 = result, v1 = SCC selection
            0xF800_180F, 0x0100_0100, 0xBF81_0000,
        ];
        assert!(!lower_ps(&code, true, vec![], vec![], 0, 0, vec![], true).unwrap().dxil.is_empty());
    }
}

#[test]
fn ldexp_f32_lowers_integer_exponents_and_special_values() {
    for (bits, exponent) in [
        (0x3f80_0000, 3), (0xbf80_0000, -3), (0x0080_0000, -1),
        (0x7f7f_ffff, 1), (0x8000_0000, i32::MAX), (1, i32::MAX),
        (0x7f80_0000, i32::MIN), (0x7f80_0001, 1), (0x3f80_0000, i32::MIN),
    ] {
        let code = [
            0xBE80_03FF, exponent as u32, // s0: signed integer exponent
            0x7E02_02FF, bits, // v1: float significand
            0xD762_0000, 0x0000_0101, // v_ldexp_f32 v0, v1, s0
            0xF800_180F, 0, 0xBF81_0000,
        ];
        assert!(!lower_ps(&code, true, vec![], vec![], 0, 0, vec![], true).unwrap().dxil.is_empty());
        let mut bad = code;
        bad[4] |= 1 << 9; // abs on integer exponent has no defined float meaning
        assert!(lower_ps(&bad, true, vec![], vec![], 0, 0, vec![], true)
            .err().unwrap().to_string().contains("float modifiers on an integer exponent"));
    }
}

fn whole_wave_minimum(
    setup: &[u32],
    identity: u32,
    selectors: u32,
) -> Result<super::HostShader, ShaderError> {
    use crate::native::tests::{fspx, fspx_resource};
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D82_0085, // v_cmp_lt_u32 vcc_lo, 5, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
    ];
    code.extend_from_slice(setup);
    code.extend([0xD501_0001, 0x000A_0000 | identity]); // v_cndmask_b32 v1, identity, v0, s2
    if identity == 255 {
        code.push(i32::MAX as u32);
    }
    // Each row of 16 reduces in four butterflies.
    for ctrl in [0xB1, 0x4E, 0x141, 0x140] {
        code.extend([0x2202_02FA, 0xFF00_0001 | ctrl << 8]); // v_min_i32_dpp v1, v1, v1
    }
    code.extend([
        0xD778_0002,
        selectors,   // v_permlanex16_b32 v2, v1, src1, src2
        0x2202_0501, // v_min_i32 v1, v1, v2
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xE070_1000,
        0x8002_0103, // buffer_store_dword v1, v3, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    translate_with(&container, Options::default())
}

/// Reduce the active lanes with signed min. Each inactive lane contributes INT_MAX,
/// supplied either directly to v_cndmask or through an SGPR in the whole-wave section.
#[test]
fn a_whole_wave_minimum_accepts_a_scalar_literal_identity() {
    let minimum = |setup: &[u32], identity| whole_wave_minimum(setup, identity, 0x0305_8301);
    let direct = minimum(&[], 255).expect("literal identity");
    let moved = minimum(&[0xBE86_03FF, 0x7FFF_FFFF], 6).expect("s_mov_b32 s6, INT_MAX");
    assert_eq!(moved.dxil, direct.dxil);

    let exec_off = [
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xBE86_03FF, 0x7FFF_FFFF, // s_mov_b32 s6, INT_MAX
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
    ];
    let moved = minimum(&exec_off, 6).expect("scalar move with EXEC off");
    assert_eq!(moved.dxil, direct.dxil);

    // Overwriting INT_MAX with -1 no longer supplies the signed-min identity.
    let wrong = minimum(&[0xBE86_03FF, 0x7FFF_FFFF, 0xBE86_03C1], 6);
    assert!(matches!(
        wrong,
        Err(ShaderError::Unsupported { what: super::wave::NO_SHAPE, .. })
    ));
    // A scalar register read is not a literal.
    let dynamic = minimum(&[0xBE86_0302], 6); // s_mov_b32 s6, s2 (saved EXEC)
    assert!(matches!(dynamic, Err(ShaderError::Unsupported { what, .. })
        if what.ends_with("a scalar ALU result")));
}

#[test]
fn a_whole_wave_minimum_requires_constant_sgpr_permlane_selectors() {
    let setup = [
        0xBE86_03C1, // s_mov_b32 s6, -1
        0xBE87_03FF,
        0x7654_3210, // s_mov_b32 s7, 0x76543210
    ];

    // s2 holds the saved EXEC mask from the lane comparison.
    let err = whole_wave_minimum(&setup, 255, 0x001C_0501) // v_permlanex16_b32 v2, v1, s2, s7
        .unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a whole-wave section step the simulation does not follow: a v_permlane with computed lane selects",
                ..
            }
        ),
        "{err}"
    );

    let direct = whole_wave_minimum(&[], 255, 0x0305_8301) // v_permlanex16_b32 v2, v1, -1, -1
        .expect("inline selectors lower");
    let moved = whole_wave_minimum(&setup, 255, 0x001C_0D01) // v_permlanex16_b32 v2, v1, s6, s7
        .expect("constant SGPR selectors lower");
    assert_eq!(moved.dxil, direct.dxil);
}

/// A value a whole-wave section leaves without a shape is refused naming the
/// first step the simulation does not model, or, when it models every step,
/// saying the value is no reduction or prefix.
#[test]
fn whole_wave_sections_name_the_step_they_do_not_follow() {
    use crate::native::tests::{fspx, fspx_resource};
    let program = |step: &[u32]| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        ];
        code.extend_from_slice(step);
        code.extend([
            0xBEFE_0302, // s_mov_b32 exec_lo, s2
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
        let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };
    let prefix = "a whole-wave section step the simulation does not follow: ";
    for (step, why) in [
        (&[0x0802_0100][..], "a VALU operation it does not model"), // v_sub_f32 v1, v0, v0
        // v_mov_b32_dpp v1, v0 row_shr:1: each lane its neighbour's value.
        (&[0x7E02_02FA, 0xFF01_1100], "a value that is no reduction or prefix"),
    ] {
        let err = translate_with(&program(step), Options::default()).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. })
                if what.strip_prefix(prefix) == Some(why)),
            "{err:?}"
        );
    }
}

/// Restoring EXEC before the final readlane must not turn a proven full-wave
/// reduction back into a hardware-lane shuffle in a graphics shader.
#[test]
fn pixel_readlane_of_a_completed_wave_reduction_is_uniform() {
    let mut words = vec![
        0x7E00_0200, // v_mov_b32 v0, s0
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        0xD501_0001, 0x000A_0080, // v_cndmask_b32 v1, 0, v0, s2
        0x4A02_02FA, 0xFF00_B101, // add, quad xor 1
        0x4A02_02FA, 0xFF00_4E01, // add, quad xor 2
        0x4A02_02FA, 0xFF01_4101, // add, row half mirror
        0x4A02_02FA, 0xFF01_4001, // add, row mirror
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0xD760_0004, 0x0001_0101, // v_readlane_b32 s4, v1, 0
        0x7E06_0204, // v_mov_b32 v3, s4
        0xF800_180F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
        0xBF81_0000,
    ];
    for host32 in [false, true] {
        let lowered = lower_ps(&words, false, vec![root_const(0, 1)], vec![], 0, 0, vec![], host32).unwrap();
        assert_eq!(lowered.barriers, 0);
    }
    // The row sum before combining both rows is not uniform over the wave.
    words[17] = 0x0001_0102; // read v2 (the other row's sum), not v1
    let err = lower_ps(&words, false, vec![root_const(0, 1)], vec![], 0, 0, vec![], true).err().unwrap();
    assert!(err.to_string().contains("whole-wave section step"), "{err}");
}

#[test]
fn guessed_vertex_mesh_lane_partition_still_requires_mesh_stage_information() {
    let words = [
        0x7E00_0280, // v_mov_b32 v0, 0
        0xBEFE_04FF, 0x0F00_0000, // s_mov_b64 exec, 0x0f000000
        0xF800_08CF, 0, // exp pos0 v0, v0, v0, v0 done
        0xBF81_0000,
    ];
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2;
    let c = graphics::container(HwStage::Vs, &bytes_of(&words), &meta).unwrap();
    for host32 in [false, true] {
        let err = translate_with(&c, Options { wave32_host: host32, ..Options::default() }).err().unwrap();
        assert!(err.to_string().contains("constant lane mask"), "{err}");
    }
}

/// "a cross-lane operation outside compute" names the operation and the stage, so a tester log
/// shows which form the title's pixel programs use (127 of 639 refusals in the M5 Ultra log of
/// #147, all graphics). A quad permutation still lowers in a pixel program, not in a vertex one.
#[test]
fn a_cross_lane_operation_outside_compute_says_which_and_where() {
    const MRT0: [u32; 2] = [0xF800_180F, 0x0101_0101]; // exp mrt0 v1, v1, v1, v1 done vm
    const POS0: [u32; 2] = [0xF800_08CF, 0x0101_0101]; // exp pos0 v1, v1, v1, v1 done
    const END: u32 = 0xBF81_0000; // s_endpgm
    let row_shr = [0x7E02_02FA, 0xFF01_1100]; // v_mov_b32_dpp v1, v0 row_shr:1
    let quad = [0x7E02_02FA, 0xFF00_B100]; // v_mov_b32_dpp v1, v0 quad_perm:[1,0,3,2]
    // ds_bpermute_b32 v1, v0, v0; s_waitcnt lgkmcnt(0)
    let bpermute = [0xDACC_0000, 0x0100_0000, 0xBF8C_C07F];
    // v_readlane_b32 s4, v0, 3; v_mov_b32 v1, s4
    let readlane = [0xD760_0004, 0x0201_0700, 0x7E02_0204];
    let with = |op: &[u32], exp: [u32; 2]| [op, &exp[..], &[END]].concat();
    let ps = |code: &[u32]| lower_ps(code, false, vec![], vec![], 0, 0, vec![], false);

    ps(&with(&quad, MRT0)).unwrap_or_else(|e| panic!("quad_perm: {e}"));
    for (op, want) in [
        (
            &row_shr[..],
            "DPP row_shl, row_shr or row_ror in a pixel program",
        ),
        (&bpermute[..], "ds_bpermute_b32 in a pixel program"),
        (
            &readlane[..],
            "v_readlane_b32 of a constant lane in a pixel program",
        ),
    ] {
        let err = ps(&with(op, MRT0)).err().expect(want).to_string();
        assert!(
            err.contains(&format!("a cross-lane operation outside compute: {want}")),
            "{err}"
        );
    }
    for (op, want) in [
        (&bpermute[..], "ds_bpermute_b32 in a vertex program"),
        (&quad[..], "DPP quad_perm in a vertex program"),
    ] {
        let vs = lower_vs(&with(op, POS0), false, vec![], false);
        let err = vs.err().expect(want).to_string();
        assert!(
            err.contains(&format!("a cross-lane operation outside compute: {want}")),
            "{err}"
        );
    }
}

/// `BAREMETAL_SHADER_OPT` bit 128: a constant quad permutation in a pixel program (DPP
/// `quad_perm`, `ds_swizzle_b32`'s quad mode) is one quad operation where it is the identity, a
/// broadcast or a swap, and four `QuadReadLaneAt`s as before where it is not; without the bit,
/// always four.
#[test]
fn a_quad_swap_in_a_pixel_program_is_one_quad_operation_with_the_bit() {
    const MRT0: [u32; 2] = [0xF800_180F, 0x0101_0101]; // exp mrt0 v1, v1, v1, v1 done vm
    const END: u32 = 0xBF81_0000; // s_endpgm
    // v_mov_b32_dpp v1, v0 quad_perm:<pattern>
    let dpp = |pattern: u32| vec![0x7E02_02FA, 0xFF00_0000 | pattern << 8];
    // ds_swizzle_b32 v1, v0 offset:<offset>; s_waitcnt lgkmcnt(0)
    let swizzle = |offset: u32| vec![0xD8D4_0000 | offset, 0x0100_0000, 0xBF8C_C07F];
    let calls = |op: &[u32], bits: u32| {
        let code = [op, &MRT0[..], &[END]].concat();
        super::lower::SHADER_OPT_BITS.set(Some(bits));
        let lowered = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], false);
        super::lower::SHADER_OPT_BITS.set(None);
        let lowered = lowered.unwrap_or_else(|e| panic!("{op:x?}: {e}"));
        lowered
            .quad_calls
            .iter()
            .map(|(name, args)| (name.clone(), args.get(2).copied().flatten()))
            .collect::<Vec<_>>()
    };
    let lane_at = |n: i64| ("dx.op.quadReadLaneAt.i32".to_string(), Some(n));
    let across = |k: i64| ("dx.op.quadOp.i32".to_string(), Some(k));
    for (op, want) in [
        (dpp(0xB1), vec![across(0)]),        // [1,0,3,2]
        (dpp(0x4E), vec![across(1)]),        // [2,3,0,1]
        (dpp(0x1B), vec![across(2)]),        // [3,2,1,0]
        (dpp(0xAA), vec![lane_at(2)]),       // [2,2,2,2]
        (dpp(0xE4), vec![]),                 // [0,1,2,3]
        (swizzle(0x80B1), vec![across(0)]),  // quad mode [1,0,3,2]
        (swizzle(0x041F), vec![across(0)]),  // bit-mask mode: lane XOR 1
    ] {
        let four: Vec<_> = (0..4).map(lane_at).collect();
        assert_eq!(calls(&op, 0), four, "{op:x?} without the bit");
        assert_eq!(calls(&op, 128), want, "{op:x?} with the bit");
    }
    // [1,1,3,3] has no quad form: four reads with the bit too.
    let four: Vec<_> = (0..4).map(lane_at).collect();
    assert_eq!(calls(&dpp(0xF5), 128), four);
}

/// A pixel program reads back an SGPR spilled to lane 3 on two paths into a join. At 57b7ebd
/// this counted as "a cross-lane operation outside compute: v_readlane_b32 of a constant lane";
/// since `Lower::spill_slot` (269e7d5) it is a phi of the spilled SGPRs, in a pixel program too.
#[test]
fn a_pixel_program_reads_back_an_sgpr_spilled_on_two_paths() {
    let code = [
        0xBE94_03F2, // s_mov_b32 s20, 1.0
        0xBE95_0380, // s_mov_b32 s21, 0
        0xBF0D_9F08, // s_bitcmp1_b32 s8, 31
        0xBF85_0003, // s_cbranch_scc1 3
        0xD761_000E, 0x0001_0614, // v_writelane_b32 v14, s20, 3
        0xBF82_0002, // s_branch 2
        0xD761_000E, 0x0001_0615, // v_writelane_b32 v14, s21, 3
        0xD760_0016, 0x0001_070E, // v_readlane_b32 s22, v14, 3
        0x7E02_0216, // v_mov_b32 v1, s22
        0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ];
    let l = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], false).expect("lowers");
    assert!(l.wave_read_lane_calls.is_empty(), "{:?}", l.wave_read_lane_calls);
}

/// The same reload inside a whole-wave section (`s_or_saveexec_b32 -1` ... restore): the title's
/// pixel programs reload a spilled SGPR there, before a reduction. The section's shape for it is
/// a read of lane 3, which a pixel program cannot make; it is the spilled SGPR, as outside a
/// section (it was refused as "v_readlane_b32 of a constant lane in a pixel program").
#[test]
fn a_pixel_program_reads_back_a_spilled_sgpr_inside_a_whole_wave_section() {
    let code = [
        0xBE94_03F2, // s_mov_b32 s20, 1.0
        0xD761_000E, 0x0001_0614, // v_writelane_b32 v14, s20, 3
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        0xD760_0016, 0x0001_070E, // v_readlane_b32 s22, v14, 3
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0x7E02_0216, // v_mov_b32 v1, s22
        0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ];
    let l = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], false).expect("lowers");
    assert!(l.wave_read_lane_calls.is_empty(), "{:?}", l.wave_read_lane_calls);
}

/// DPP8 in a pixel program stays refused under its own name. No open lowering (#259, #261,
/// #262) takes it; whether to lower it waits for the op tally of current main on #4.
#[test]
fn a_pixel_program_with_dpp8_is_refused_by_name() {
    let code = [
        0x7E02_02E9, 0xDE54_C100, // v_mov_b32_dpp8 v1, v0 dpp8:[1,0,3,2,5,4,7,6]
        0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ];
    let err = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], false)
        .err()
        .expect("refused")
        .to_string();
    assert!(
        err.contains("a cross-lane operation outside compute: DPP8 in a pixel program"),
        "{err}"
    );
}

/// A pixel program reads lane 31 of a whole-wave minimum in a second section: every lane of
/// the first section's result holds the minimum, so the lane read is the reduction itself, with
/// no read of a console lane (`WaveReadLaneAt`) in the host's wave. Outside a section too.
#[test]
fn a_pixel_program_reads_a_lane_of_a_whole_wave_reduction_as_the_reduction() {
    let mut code = vec![
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        0xD501_0001, 0x000A_00C1, // v_cndmask_b32 v1, -1, v0, s2
    ];
    // Each row of 16 reduces in four butterflies.
    for ctrl in [0xB1, 0x4E, 0x141, 0x140] {
        code.extend([0x2602_02FA, 0xFF00_0001 | ctrl << 8]); // v_min_u32_dpp v1, v1, v1
    }
    code.extend([
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x2602_0501, // v_min_u32 v1, v1, v2
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0xBE83_3DC1, // s_or_saveexec_b32 s3, -1
        0xD760_0004, 0x0001_3F01, // v_readlane_b32 s4, v1, 31
        0xBEFE_0303, // s_mov_b32 exec_lo, s3
        0x7E02_0204, // v_mov_b32 v1, s4
        0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ]);
    // The same read outside a section, under the program's EXEC.
    let mut bare = code.clone();
    bare.retain(|&w| w != 0xBE83_3DC1 && w != 0xBEFE_0303);
    for code in [code, bare] {
        let l = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], false).expect("lowers");
        assert!(!l.wave_active_calls.is_empty());
        assert!(l.wave_read_lane_calls.is_empty(), "{:?}", l.wave_read_lane_calls);
    }
}

/// A wave64 pixel program's loop carries a mask that is SCC's all-or-nothing on entry and
/// `s_mov_b64 -1` on the way round. The structure cannot join it (it is not a function of fixed
/// lane bits), and the host's lanes are not the console's, but data of every lane or none is that
/// bit in any lane. Any other constant stays refused.
#[test]
fn a_pixel_program_joins_a_loop_mask_of_all_lanes_or_none_on_the_hosts_lanes() {
    let program = |back: u32| {
        [
            0x7E08_0500, // v_readfirstlane_b32 s4, v0
            0xBF06_8004, // s_cmp_eq_u32 s4, 0
            0x8586_80C1, // s_cselect_b64 s[6:7], -1, 0
            0xBE88_0383, // s_mov_b32 s8, 3
            0x7E02_0280, // v_mov_b32 v1, 0
            // loop:
            0x4A04_0281, // v_add_nc_u32 v2, 1, v1
            0xD501_0001, 0x001A_0501, // v_cndmask_b32 v1, v1, v2, s[6:7]
            0xBE86_0400 | back, // s_mov_b64 s[6:7], back
            0x8088_8108, // s_sub_u32 s8, s8, 1
            0xBF07_8008, // s_cmp_lg_u32 s8, 0
            0xBF85_FFF9, // s_cbranch_scc1 loop
            0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            0xBF81_0000, // s_endpgm
        ]
    };
    let ps = |code: &[u32]| lower_ps(code, true, vec![], vec![], 0, 0, vec![], false);
    ps(&program(0xC1)).unwrap_or_else(|e| panic!("-1: {e}"));
    ps(&program(0x80)).unwrap_or_else(|e| panic!("0: {e}"));
    let err = ps(&program(0x81)).err().expect("1 is some lanes").to_string();
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// A wave64 pixel program's if joins a mask (`s_mov_b64 0` in the then part) with data the else
/// edge brings (the register as before the if; the console takes that edge only when no lane
/// runs the then part), spills it to VGPR lanes (`spills`: by default both dwords, `s4` to lane 0
/// and `s5` to lane 1), and branches on the else part's EXEC: where that is empty the lanes run
/// `skip` (by default: restore the spill to `s[12:13]`), else `else_part`, which by default
/// spills a compare over the slots first. `s[12:13]` is then read whole.
fn wave64_skip_join(spills: &[u32], else_part: &[u32], skip: &[u32]) -> Vec<u32> {
    let mut code = vec![
        0x7E08_0500, // v_readfirstlane_b32 s4, v0
        0x7E0A_0501, // v_readfirstlane_b32 s5, v1
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7C28_0300, // v_cmpx_gt_f32 v0, v1
        0xBF88_0002, // s_cbranch_execz ELSE
        0xBE84_0480, // s_mov_b64 s[4:5], 0
        0xBF82_0001, // s_branch JOIN
        0xBF80_0000, // ELSE: s_nop 0
    ];
    code.extend(spills); // JOIN
    code.extend([
        0x8AFE_7E0A,                                // s_andn2_b64 exec, s[10:11], exec
        0xBF88_0000 | (else_part.len() as u32 + 1), // s_cbranch_execz SKIP
    ]);
    code.extend(else_part);
    code.push(0xBF82_0000 | skip.len() as u32); // s_branch END
    code.extend(skip); // SKIP
    code.extend([
        0xBEFE_040A, // END: s_mov_b64 exec, s[10:11]
        0xD501_0001,
        0x0031_E480, // v_cndmask_b32 v1, 0, 1.0, s[12:13]
        0xF800_180F,
        0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ]);
    code
}

/// [`wave64_skip_join`]'s default spills: `s4` to lane 0 of `v3`, `s5` to lane 1.
const SPILL_PAIR: [u32; 4] = [
    0xD761_0003,
    0x0201_0004, // v_writelane_b32 v3, s4, 0
    0xD761_0003,
    0x0201_0205, // v_writelane_b32 v3, s5, 1
];
/// [`wave64_skip_join`]'s default else part: a compare spilled over both slots.
const SPILL_COMPARE: [u32; 6] = [
    0xD401_000C,
    0x0202_0500, // v_cmp_lt_f32 s[12:13], v0, v2
    0xD761_0003,
    0x0201_000C, // v_writelane_b32 v3, s12, 0
    0xD761_0003,
    0x0201_020D, // v_writelane_b32 v3, s13, 1
];
/// [`wave64_skip_join`]'s default skip: both slots restored to `s[12:13]`.
const RESTORE_PAIR: [u32; 4] = [
    0xD760_000C,
    0x0201_0103, // v_readlane_b32 s12, v3, 0
    0xD760_000D,
    0x0201_0303, // v_readlane_b32 s13, v3, 1
];

/// [`wave64_skip_join`] lowered on a 32- or 64-lane host.
fn lower_skip_join(code: &[u32], wave32_host: bool) -> Result<Lowered, ShaderError> {
    lower_ps(code, true, vec![], vec![], 0, 0, vec![], wave32_host)
}

/// [`wave64_skip_join`]: a lane on the data's edge is in the else part's EXEC, so it never
/// restores the data: the join takes any bit there, in the retry a host-lanes refusal asks for
/// (#102). Stays refused: that retry's switches down, and an else part that restores the spill
/// before writing it.
#[test]
fn a_wave64_pixel_join_whose_data_no_lane_of_its_edge_reads_takes_any_bit() {
    let reads = [
        0xD760_000C,
        0x0201_0103, // v_readlane_b32 s12, v3, 0
        0xD760_000D,
        0x0201_0303, // v_readlane_b32 s13, v3, 1
        0xBF80_0000,
        0xBF80_0000, // s_nop 0; s_nop 0
    ];
    let writes = wave64_skip_join(&SPILL_PAIR, &SPILL_COMPARE, &RESTORE_PAIR);
    for wave32_host in [false, true] {
        let refused = |code: &[u32]| {
            let err = lower_skip_join(code, wave32_host)
                .err()
                .expect("refused")
                .to_string();
            assert!(err.contains("data, on the host's lanes"), "{err}");
        };
        refused(&writes);
        {
            let _dead = super::Raised::new(&lower::DEAD_LANES);
            refused(&writes);
            let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
            lower_skip_join(&writes, wave32_host)
                .unwrap_or_else(|e| panic!("wave32 host {wave32_host}: {e}"));
            refused(&wave64_skip_join(&SPILL_PAIR, &reads, &RESTORE_PAIR));
        }
    }
}

/// [`wave64_skip_join`]'s retry stays refused where a lane on the data's edge may read a bit of
/// it (#102): the else part reads the high dword's slot alone (`s5`, into the compare it then
/// spills), so the pair's high dword must be dead too; or the low dword also reaches a slot
/// `skip` restores (lane 3) by way of a register or lane of the other half (a copy, a logical
/// operation, a spill or a restore across halves), whose bits are other lanes' (wave64's half
/// rule), so no fact on the data's lanes holds there, nor one on the other operand's lanes (an
/// `s_andn2` by EXEC) or on a lane's own operands (an `s_add`).
#[test]
fn a_wave64_pixel_join_stays_refused_where_its_data_may_reach_a_lane_of_its_edge() {
    let high_read = [
        0xD760_0009,
        0x0201_0303, // v_readlane_b32 s9, v3, 1
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let restore_lane_3 = [
        0xD760_000C,
        0x0201_0103, // v_readlane_b32 s12, v3, 0
        0xD760_000D,
        0x0201_0703, // v_readlane_b32 s13, v3, 3
    ];
    // SPILL_PAIR, then `then` (with `spill_s9` after it, but for the spill across halves).
    let through = |then: &[u32]| [&SPILL_PAIR[..], then].concat();
    let spill_s9 = [0xD761_0003, 0x0201_0609]; // v_writelane_b32 v3, s9, 3
    let across = |then: &[u32]| wave64_skip_join(&through(then), &SPILL_COMPARE, &restore_lane_3);
    let programs = [
        (
            "high dword read",
            wave64_skip_join(
                &SPILL_PAIR,
                &[&high_read[..], &SPILL_COMPARE].concat(),
                &RESTORE_PAIR,
            ),
        ),
        // s_mov_b32 s9, s4
        (
            "copied across halves",
            across(&[&[0xBE89_0304][..], &spill_s9].concat()),
        ),
        // s_and_b32 s9, s4, exec_lo
        (
            "anded across halves",
            across(&[&[0x8709_7E04][..], &spill_s9].concat()),
        ),
        // s_andn2_b32 s9, s4, exec_lo: the lanes EXEC keeps are the low half's
        (
            "and-notted across halves",
            across(&[&[0x8A09_7E04][..], &spill_s9].concat()),
        ),
        // s_add_u32 s9, s4, 1: a lane's result is its own operands', but they are the low half's
        (
            "added across halves",
            across(&[&[0x8009_8104][..], &spill_s9].concat()),
        ),
        // v_writelane_b32 v3, s4, 3
        ("spilled across halves", across(&[0xD761_0003, 0x0201_0604])),
        // v_readlane_b32 s9, v3, 0
        (
            "restored across halves",
            across(&[&[0xD760_0009, 0x0201_0103][..], &spill_s9].concat()),
        ),
    ];
    let _dead = super::Raised::new(&lower::DEAD_LANES);
    let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
    for wave32_host in [false, true] {
        for (what, code) in &programs {
            let err = lower_skip_join(code, wave32_host)
                .err()
                .unwrap_or_else(|| panic!("{what}: translated"));
            assert!(
                err.to_string().contains("data, on the host's lanes"),
                "{what}: {err}"
            );
        }
    }
}

/// A hand-made wave64 pixel program lowered on a 32- or 64-lane host: `TEXCOORD0.xyz` comes
/// flat into `v0` to `v2` (`v_interp_mov_f32`), and `s0` to `s3` are four root constants.
fn lower_lane_ps(code: &[u32], wave32_host: bool) -> Result<Lowered, ShaderError> {
    let ps_in = vec![PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 7,
        attr: 0,
        flat: true,
        fp16: false,
        pack2: false,
        row2: 0,
    }];
    let sig_in = vec![sig_el("TEXCOORD", 0, 0, 9, 0, Some(0), 4)];
    lower_ps(
        code,
        true,
        vec![root_const(0, 4)],
        ps_in,
        0,
        0,
        sig_in,
        wave32_host,
    )
}

/// The DXIL of [`lower_lane_ps`] run for 64 pixels, pixel `x + 4 y + 16 z` with the inputs
/// `(x, y, z)`, each 0 to 3, and the root constants `user`: each pixel's four output columns.
fn run_lane_ps(l: &Lowered, user: &[u32; 4]) -> Vec<[u32; 4]> {
    let mut input = vec![0u32; 16 * 64];
    for t in 0..64 {
        input[16 * t..16 * t + 3].copy_from_slice(&[
            t as u32 & 3,
            t as u32 >> 2 & 3,
            t as u32 >> 4,
        ]);
    }
    let run = l
        .values
        .as_ref()
        .expect("a test program")
        .run_with_user_data(64, &input, false, user);
    (0..64)
        .map(|t| [0, 1, 2, 3].map(|c| run.vertices[&(0, c, t)]))
        .collect()
}

/// A wave64 pixel program keeps data in `s4` through a region lanes diverge in (saved in `s8`
/// while the pair holds other data, then restored; `s5` is not), so the join after the region
/// brings the same number by every path and no mask. An if then joins it with a mask
/// (`s_mov_b64 s[4:5], 0` in the then part) and spills the pair, as [`wave64_skip_join`]: a lane
/// on the data's edge is in the else part's EXEC, so it never restores it. The structure makes
/// the first join a lane function for the second, which asked for it as a mask: refused. Known
/// for that refusal, the second join takes any bit on that edge by its own proof, and the
/// data's readers keep its number (#102). Before that, a loop in one block, its own latch,
/// joins the data (lanes that skip an if, which no read takes) or a mask; its exit block reads
/// the join, which the self edge brings back, by the lanes leaving it. The test runs the DXIL:
/// `x <= y && x < z` in column 0, the data in column 1, the loop's `y < z && x < z` in column
/// 3, whatever the data. Stays refused: that retry's switches down, and
/// an else part that restores the spill before writing it.
#[test]
fn a_wave64_pixel_join_of_data_alone_asked_for_as_a_mask_stays_data() {
    let program = |else_part: &[u32]| -> Vec<u32> {
        let head = [
            0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
            0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
            0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
            0xBE96_047E, // s_mov_b64 s[22:23], exec
            0xBE94_0302, // s_mov_b32 s20, s2
            0xBE95_0303, // s_mov_b32 s21, s3
            0x7E08_0301, // v_mov_b32 v4, v1
            0x7DA8_0302, // v_cmpx_gt_u32 v2, v1
            0xBE98_047E, // s_mov_b64 s[24:25], exec
            0xBF88_0002, // s_cbranch_execz LOOP
            0xD4C1_0014,
            0x0202_0500, // v_cmp_lt_u32 s[20:21], v0, v2
            0x7DA8_0900, // LOOP: v_cmpx_gt_u32 v0, v4
            0x4A08_0881, // v_add_nc_u32 v4, 1, v4
            0xBF89_FFFD, // s_cbranch_execnz LOOP
            0x8AFE_7E18, // s_andn2_b64 exec, s[24:25], exec
            0x879A_7E14, // s_and_b64 s[26:27], s[20:21], exec
            0xBEFE_0416, // s_mov_b64 exec, s[22:23]
            0xD501_0005,
            0x0069_0280, // v_cndmask_b32 v5, 0, 1, s[26:27]
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0301, // s_mov_b32 s5, s1
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0x7DA8_0302, // v_cmpx_gt_u32 v2, v1
            0xBF88_0008, // s_cbranch_execz OUTER
            0xBE90_047E, // s_mov_b64 s[16:17], exec
            0x7DA8_0102, // v_cmpx_gt_u32 v2, v0
            0xBF88_0004, // s_cbranch_execz INNER
            0xBE88_0304, // s_mov_b32 s8, s4
            0xBE84_0302, // s_mov_b32 s4, s2
            0xBE85_0303, // s_mov_b32 s5, s3
            0xBE84_0308, // s_mov_b32 s4, s8
            0xBEFE_0410, // INNER: s_mov_b64 exec, s[16:17]
            0xBEFE_040E, // OUTER: s_mov_b64 exec, s[14:15]
            0xBE8A_047E, // s_mov_b64 s[10:11], exec
            0x7DA8_0300, // v_cmpx_gt_u32 v0, v1
            0xBF88_0003, // s_cbranch_execz ELSE
            0xBE89_0304, // s_mov_b32 s9, s4
            0xBE84_0480, // s_mov_b64 s[4:5], 0
            0xBF82_0001, // s_branch JOIN
            0xBE89_0304, // ELSE: s_mov_b32 s9, s4
            0xD761_0003,
            0x0201_0004, // JOIN: v_writelane_b32 v3, s4, 0
            0xD761_0003,
            0x0201_0205, // v_writelane_b32 v3, s5, 1
            0x8AFE_7E0A, // s_andn2_b64 exec, s[10:11], exec
            0xBF88_0007, // s_cbranch_execz SKIP
        ];
        let tail = [
            0xBF82_0004, // s_branch END
            0xD760_000C,
            0x0201_0103, // SKIP: v_readlane_b32 s12, v3, 0
            0xD760_000D,
            0x0201_0303, // v_readlane_b32 s13, v3, 1
            0xBEFE_040A, // END: s_mov_b64 exec, s[10:11]
            0xD501_0001,
            0x0031_E480, // v_cndmask_b32 v1, 0, 1.0, s[12:13]
            0x7E04_0209, // v_mov_b32 v2, s9
            0xF800_180F,
            0x0501_0201, // exp mrt0, v1, v2, v1, v5 done vm
            0xBF81_0000, // s_endpgm
        ];
        [&head[..], else_part, &tail[..]].concat()
    };
    let writes = [
        0xD4C1_000C,
        0x0202_0500, // v_cmp_lt_u32 s[12:13], v0, v2
        0xD761_0003,
        0x0201_000C, // v_writelane_b32 v3, s12, 0
        0xD761_0003,
        0x0201_020D, // v_writelane_b32 v3, s13, 1
    ];
    let reads = [
        0xD760_000C,
        0x0201_0103, // v_readlane_b32 s12, v3, 0
        0xD760_000D,
        0x0201_0303, // v_readlane_b32 s13, v3, 1
        0xBF80_0000,
        0xBF80_0000, // s_nop 0; s_nop 0
    ];
    for wave32_host in [false, true] {
        let refused = |code: &[u32]| {
            let err = lower_lane_ps(code, wave32_host)
                .err()
                .expect("refused")
                .to_string();
            assert!(err.contains("data, on the host's lanes"), "{err}");
        };
        refused(&program(&writes));
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        refused(&program(&writes));
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        let l = lower_lane_ps(&program(&writes), wave32_host)
            .unwrap_or_else(|e| panic!("wave32 host {wave32_host}: {e}"));
        for user in [
            [0x1234_5678, 0x9ABC_DEF0, 4, 7],
            [u32::MAX, u32::MAX, 0, 0],
            [0, 0, u32::MAX, u32::MAX],
        ] {
            for (t, got) in run_lane_ps(&l, &user).into_iter().enumerate() {
                let (x, y, z) = (t & 3, t >> 2 & 3, t >> 4);
                let bit = if x <= y && x < z { 1f32.to_bits() } else { 0 };
                let looped = u32::from(y < z && x < z);
                assert_eq!(
                    got,
                    [bit, user[0], bit, looped],
                    "wave32 host {wave32_host}, data {user:x?}, pixel {t}"
                );
            }
        }
        refused(&program(&reads));
    }
}

/// A wave64 pixel program's loop reuses `s[4:5]`, as the console compiler does a register it
/// has no more value in: an if/else merges a mask into it lane by lane (`s_andn2_b64` by EXEC
/// in the else part, then `s_or_b64`), a compare then writes it whole, a counted loop some lanes
/// run counts in `s4`, and an if joins what that leaves with its own mask and ANDs the join with
/// EXEC, which is empty for a lane that skipped the if. So the count comes to a mask join on
/// one edge, and to the merge of the next pass through the loop's header. No lane reads a bit
/// of it: the lanes of the merge's skipped then part are all in the else part's EXEC, a read
/// in the block straight after the join's, which the unread-edges proof follows inside a loop
/// only in the try that refusal asks for (#102). The test runs the DXIL for two passes: the
/// merged bits counted in column 0, the last if's in column 1, the count read as data summed
/// in column 2, whatever `s[4:5]` held before the loop. Stays refused: that retry's switches
/// down; a merge by another mask than EXEC, which leaves the count's bits in; a merge in a
/// block with two ways in (`fork`), which is not straight after the join's; and a loop whose
/// back edge brings data to a header read straight after it, by lanes that leave the loop then
/// (the lanes the back edge's facts name stayed in one pass earlier).
#[test]
fn a_wave64_pixel_register_a_loop_counts_in_is_a_mask_no_lane_reads_a_bit_of() {
    let program = |merge: u32, fork: &[u32]| -> Vec<u32> {
        let more = fork.len() as u32;
        let head = [
            0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
            0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
            0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
            0x7E06_0280, // v_mov_b32 v3, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E0C_0280, // v_mov_b32 v6, 0
            0xBE94_0382, // s_mov_b32 s20, 2
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0301, // s_mov_b32 s5, s1
            0xBE8A_047E, // LOOP: s_mov_b64 s[10:11], exec
            0x7DA8_0300, // v_cmpx_gt_u32 v0, v1
            0xBF88_0002, // s_cbranch_execz ELSE
            0xD4C1_0004,
            0x0202_0500,        // v_cmp_lt_u32 s[4:5], v0, v2
            0x8AFE_7E0A,        // ELSE: s_andn2_b64 exec, s[10:11], exec
            0xBF88_0004 + more, // s_cbranch_execz END
            0xD4C1_000C,
            0x0202_0501, // v_cmp_lt_u32 s[12:13], v1, v2
        ];
        let tail = [
            0x8884_0C04, // s_or_b64 s[4:5], s[4:5], s[12:13]
            0xBEFE_040A, // END: s_mov_b64 exec, s[10:11]
            0x8786_7E04, // s_and_b64 s[6:7], s[4:5], exec
            0xD501_0004,
            0x0019_0280, // v_cndmask_b32 v4, 0, 1, s[6:7]
            0x4A06_0903, // v_add_nc_u32 v3, v3, v4
            0xD4C1_0004,
            0x0202_0102, // v_cmp_lt_u32 s[4:5], v2, v0
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0x7DA2_0501, // v_cmpx_lt_u32 v1, v2
            0xBF88_0005, // s_cbranch_execz COUNTED
            0xBE84_0381, // s_mov_b32 s4, 1
            0x4A0C_0C04, // COUNT: v_add_nc_u32 v6, s4, v6
            0x8004_8104, // s_add_u32 s4, s4, 1
            0xBF0A_0204, // s_cmp_lt_u32 s4, s2
            0xBF85_FFFC, // s_cbranch_scc1 COUNT
            0xBEFE_040E, // COUNTED: s_mov_b64 exec, s[14:15]
            0xBE90_047E, // s_mov_b64 s[16:17], exec
            0x7DA8_0302, // v_cmpx_gt_u32 v2, v1
            0xBF88_0002, // s_cbranch_execz TAKEN
            0xBE84_0480, // s_mov_b64 s[4:5], 0
            0x8884_7E04, // s_or_b64 s[4:5], s[4:5], exec
            0x8788_7E04, // TAKEN: s_and_b64 s[8:9], s[4:5], exec
            0xBEFE_0410, // s_mov_b64 exec, s[16:17]
            0xD501_0004,
            0x0021_0280,        // v_cndmask_b32 v4, 0, 1, s[8:9]
            0x4A0A_0905,        // v_add_nc_u32 v5, v5, v4
            0x4A02_0282,        // v_add_nc_u32 v1, 2, v1
            0x8094_8114,        // s_sub_u32 s20, s20, 1
            0xBF07_8014,        // s_cmp_lg_u32 s20, 0
            0xBF85_FFD7 - more, // s_cbranch_scc1 LOOP
            0xF800_180F,
            0x0306_0503, // exp mrt0, v3, v5, v6, v3 done vm
            0xBF81_0000, // s_endpgm
        ];
        [&head[..], fork, &[merge], &tail[..]].concat()
    };
    // s_andn2_b64 s[4:5], s[4:5], exec; s_andn2_b64 s[4:5], s[4:5], s[12:13]
    let (by_exec, by_another) = (0x8A84_7E04, 0x8A84_0C04);
    let fork = [
        0xBF07_8003, // s_cmp_lg_u32 s3, 0
        0xBF85_0001, // s_cbranch_scc1 MERGE
        0xBF80_0000, // s_nop 0 (MERGE: the merge)
    ];
    let back = [
        0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
        0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
        0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
        0xBE84_0480, // s_mov_b64 s[4:5], 0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7DA8_0300, // LOOP: v_cmpx_gt_u32 v0, v1
        0xBF88_0004, // s_cbranch_execz EXIT
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0303, // s_mov_b32 s5, s3
        0xBF82_FFFA, // s_branch LOOP
        0x8AFE_7E0A, // EXIT: s_andn2_b64 exec, s[10:11], exec
        0x8786_7E04, // s_and_b64 s[6:7], s[4:5], exec
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xD501_0003,
        0x0019_0280, // v_cndmask_b32 v3, 0, 1, s[6:7]
        0xF800_180F,
        0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    for wave32_host in [false, true] {
        let refused = |code: &[u32]| {
            let err = lower_lane_ps(code, wave32_host)
                .err()
                .expect("refused")
                .to_string();
            assert!(err.contains("data, on the host's lanes"), "{err}");
        };
        refused(&program(by_exec, &[]));
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        refused(&program(by_exec, &[]));
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        let l = lower_lane_ps(&program(by_exec, &[]), wave32_host)
            .unwrap_or_else(|e| panic!("wave32 host {wave32_host}: {e}"));
        for user in [
            [0x1234_5678, 0x9ABC_DEF0, 4, 0],
            [u32::MAX, u32::MAX, 1, 0],
            [0, 0, 3, 0],
        ] {
            // `s4` from 1 while below `s2`, the test after each pass.
            let count: u32 = (1..user[2].max(2)).sum();
            for (t, got) in run_lane_ps(&l, &user).into_iter().enumerate() {
                let (x, z) = (t as u32 & 3, t as u32 >> 4);
                let mut want = [0u32; 4];
                for y in [t as u32 >> 2 & 3, (t as u32 >> 2 & 3) + 2] {
                    want[0] += u32::from(if x > y { x < z } else { y < z });
                    want[1] += u32::from(z > y);
                    want[2] += if y < z { count } else { 0 };
                }
                want[3] = want[0];
                assert_eq!(
                    got, want,
                    "wave32 host {wave32_host}, data {user:x?}, pixel {t}"
                );
            }
        }
        refused(&program(by_another, &[]));
        refused(&program(by_exec, &fork));
        refused(&back);
    }
}

/// A loop's back edge brings data to a lane-mask join at its header, and lanes that leave the
/// loop in a later pass read their bit of it: `read_at_the_header` ANDs the join with the EXEC
/// of the lanes leaving in that pass, in the header's block; `read_past_the_exit` reads the
/// join that takes it at the exit; `read_in_a_one_block_loop` is the first in a loop of one
/// block, its own latch. The lanes of the back edge are those that stayed a pass
/// earlier, and the compare that kept them in has run again since: what was known of them then
/// (`Lower::lane_edge`) says nothing of them at the read or at the branch out. Taken as
/// holding, it showed no lane reads the data, and both programs translated, with 0 where the
/// console gives the lane's bit of the data (#102). Such a join is refused now, on every try:
/// a host lane does not know its bit of the wave's data. Were one translated again, the test
/// runs its DXIL with all-ones data: a pixel with `x > y` stays a pass, so the wave it is in
/// has run the body, and the pixel reads 1.
#[test]
fn a_back_edges_lane_facts_say_nothing_of_a_read_a_pass_later() {
    let read_at_the_header = [
        0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
        0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
        0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
        0xBE84_0480, // s_mov_b64 s[4:5], 0
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7DA6_0300, // LOOP: v_cmpx_le_u32 v0, v1
        0x8786_7E04, // s_and_b64 s[6:7], s[4:5], exec
        0x8888_0608, // s_or_b64 s[8:9], s[8:9], s[6:7]
        0x8AFE_7E0A, // s_andn2_b64 exec, s[10:11], exec
        0xBF88_0005, // s_cbranch_execz EXIT
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0303, // s_mov_b32 s5, s3
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBF82_FFF6, // s_branch LOOP
        0xBEFE_040E, // EXIT: s_mov_b64 exec, s[14:15]
        0xD501_0003,
        0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0xF800_180F,
        0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let read_past_the_exit = [
        0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
        0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
        0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBE84_04C1, // s_mov_b64 s[4:5], -1
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0007, // s_cbranch_scc1 EXIT
        0xBE84_0480, // s_mov_b64 s[4:5], 0
        0x7DA8_0300, // LOOP: v_cmpx_gt_u32 v0, v1
        0xBF88_0004, // s_cbranch_execz EXIT
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0303, // s_mov_b32 s5, s3
        0xBF82_FFFA, // s_branch LOOP
        0xBEFE_040A, // EXIT: s_mov_b64 exec, s[10:11]
        0x8786_7E04, // s_and_b64 s[6:7], s[4:5], exec
        0xD501_0003,
        0x0019_0280, // v_cndmask_b32 v3, 0, 1, s[6:7]
        0xF800_180F,
        0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    let read_in_a_one_block_loop = [
        0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
        0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
        0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
        0xBE84_0480, // s_mov_b64 s[4:5], 0
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x7DA6_0300, // LOOP: v_cmpx_le_u32 v0, v1
        0x8786_7E04, // s_and_b64 s[6:7], s[4:5], exec
        0x8888_0608, // s_or_b64 s[8:9], s[8:9], s[6:7]
        0x8AFE_7E0A, // s_andn2_b64 exec, s[10:11], exec
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0303, // s_mov_b32 s5, s3
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBF89_FFF7, // s_cbranch_execnz LOOP
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD501_0003,
        0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0xF800_180F,
        0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    for wave32_host in [false, true] {
        let check = |code: &[u32], why: &str| match lower_lane_ps(code, wave32_host) {
            Err(e) => assert!(
                e.to_string().contains("data, on the host's lanes"),
                "{why}: {e}"
            ),
            Ok(l) => {
                for (t, got) in run_lane_ps(&l, &[1, 0, u32::MAX, u32::MAX])
                    .into_iter()
                    .enumerate()
                {
                    if t & 3 > t >> 2 & 3 {
                        assert_eq!(got[0], 1, "{why}, wave32 host {wave32_host}, pixel {t}");
                    }
                }
            }
        };
        for (code, name) in [
            (&read_at_the_header[..], "header"),
            (&read_past_the_exit[..], "exit"),
            (&read_in_a_one_block_loop[..], "one block"),
        ] {
            check(code, name);
            let _dead = super::Raised::new(&lower::DEAD_LANES);
            check(code, &format!("{name}, dead lanes"));
            let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
            check(code, &format!("{name}, host-lane joins"));
        }
    }
}

/// A loop's header joins a mask made before the loop (`x <= y`, the lanes that skip the loop)
/// with data its back edge brings, and reads the join ANDed with EXEC each pass. No lane of the
/// back edge is in the mask, so `Lower::no_mask_lane_on_edge` (and, through joins,
/// `Lower::no_mask_lane_through_joins`) took 0 for them: the lanes of an edge read their bit of
/// a mask another edge brings. That other edge's block ran before the loop, and the latch has
/// written the register since: a lane on the back edge reads its bit of the data (#102). The
/// test runs any translation with all-ones data: a pixel with `x >= y + 2` stays a second pass
/// and reads 1, the others 0.
#[test]
fn a_back_edges_lanes_read_the_data_it_brings_not_a_mask_from_before_the_loop() {
    let code = [
        0xC802_0002, // v_interp_mov_f32 v0, p0, attr0.x
        0xC806_0102, // v_interp_mov_f32 v1, p0, attr0.y
        0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD4C3_0004,
        0x0202_0300, // v_cmp_le_u32_e64 s[4:5], v0, v1
        0x8AFE_047E, // s_andn2_b64 exec, exec, s[4:5]
        0xBF88_0007, // s_cbranch_execz EXIT
        0x8786_7E04, // LOOP: s_and_b64 s[6:7], s[4:5], exec
        0x8888_0608, // s_or_b64 s[8:9], s[8:9], s[6:7]
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0x7DA8_0300, // v_cmpx_gt_u32 v0, v1
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0303, // s_mov_b32 s5, s3
        0xBF89_FFF9, // s_cbranch_execnz LOOP
        0xBEFE_040E, // EXIT: s_mov_b64 exec, s[14:15]
        0xD501_0003,
        0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0xF800_180F,
        0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    for wave32_host in [false, true] {
        let check = |why: &str| match lower_lane_ps(&code, wave32_host) {
            Err(e) => assert!(
                e.to_string().contains("data, on the host's lanes"),
                "{why}: {e}"
            ),
            Ok(l) => {
                for (t, got) in run_lane_ps(&l, &[1, 0, u32::MAX, u32::MAX])
                    .into_iter()
                    .enumerate()
                {
                    let want = (t & 3 >= (t >> 2 & 3) + 2) as u32;
                    assert_eq!(got[0], want, "{why}, wave32 host {wave32_host}, pixel {t}");
                }
            }
        };
        check("first try");
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        check("dead lanes");
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        check("host-lane joins");
    }
}

/// A wave64 mesh program's per-lane loop, as the console compiler writes it: the header joins
/// data (user data 1 and 2, the register before the loop) with the mask the loop carries; lanes
/// not done run a region that sets `s[20:21]` to every lane or none (`s_cselect_b64 -1, 0`), and
/// after it `s_or_b64` with `vcc` (the lanes done) and `s_and_b64 exec` take the lanes out. A
/// lane that skips the region has its `vcc` bit set, so the OR gives it 1 whatever the register
/// held: neither edge of the header needs a bit (#102). The test runs the DXIL for every thread:
/// with the flag set every lane leaves after one pass, without it thread `t` after `(t & 7) + 1`,
/// whatever the data. Stays refused: that retry's switches down, and an OR with data, which does
/// not hold those lanes (its bits then reach EXEC).
#[test]
fn a_wave64_loop_joins_data_only_an_or_with_vcc_reads_on_its_edge() {
    use crate::native::{MeshIo, VsOutput};
    let program = |or: u32| {
        vec![
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x9004_9203, // s_lshr_b32 s4, s3, 18 (the wave's first thread)
            0xD765_0000,
            0x0200_08C1, // v_mbcnt_lo_u32_b32 v0, -1, s4
            0xD766_0000,
            0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0 (the thread)
            0xBE94_0309, // s_mov_b32 s20, s9
            0xBE95_030A, // s_mov_b32 s21, s10
            0x7E04_0280, // v_mov_b32 v2, 0
            0x3602_0087, // v_and_b32 v1, 7, v0
            0x4A04_0481, // LOOP: v_add_nc_u32 v2, 1, v2
            0x7D82_0501, // v_cmp_lt_u32 vcc, v1, v2
            0xBE86_086A, // s_not_b64 s[6:7], vcc
            0xBE86_2406, // s_and_saveexec_b64 s[6:7], s[6:7]
            0xBF88_0002, // s_cbranch_execz JOIN
            0xBF0D_800B, // s_bitcmp1_b32 s11, 0
            0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
            0xBEFE_0406, // JOIN: s_mov_b64 exec, s[6:7]
            or,          // s_or_b64 s[20:21], s[20:21], vcc (or s[8:9])
            0x87FE_7E14, // s_and_b64 exec, s[20:21], exec
            0xBE86_3A06, // s_andn2_wrexec_b64 s[6:7], s[6:7]
            0xBF85_FFF4, // s_cbranch_scc1 LOOP
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0xF800_020F,
            0x0202_0202, // exp param0 v2, v2, v2, v2
            0xF800_0941,
            0x0000_0000, // exp prim v0, off, off, off done
            0xF800_08CF,
            0x0707_0707, // exp pos0 v7, v7, v7, v7 done
            0xBF81_0000, // s_endpgm
        ]
    };
    let lower = |code: &[u32], wave32_host: bool| {
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 16,
            layout: vec![root_const(0, 4)],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
            }),
            code: bytes_of(code),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        lower::lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![
                sig_el("SV_Position", 0, 3, 9, 0, Some(0), 4),
                sig_el("TEXCOORD", 0, 0, 9, 0, Some(1), 4),
            ],
            prims: vec![],
            mesh_stride: 32,
            mesh_fit: Default::default(),
            bvh_no_hit: false,
            builder_fenced: false,
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host,
            zero_copy_memory: false,
            volume_uav_range: false,
            view_marks: false,
            rect_list: false,
            copy_params: [0; 32],
        })
    };
    let (vcc, data) = (0x8894_6A14, 0x8894_0814);
    let refused = |code: &[u32], wave32_host: bool, why: &str| {
        let err = lower(code, wave32_host).err();
        assert!(
            matches!(&err, Some(ShaderError::Unsupported { what, .. }) if what.contains(why)),
            "wave32_host={wave32_host}: {err:?}"
        );
    };
    let joins = "data, on the host's lanes";
    for wave32_host in [false, true] {
        refused(&program(vcc), wave32_host, joins);
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        refused(&program(vcc), wave32_host, joins);
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        let l = lower(&program(vcc), wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
        for (flag, lo, hi) in [
            (1, 0, 0),
            (1, 0xA5A5_0F31, 0x1234_8CEF),
            (0, 0, 0),
            (0, u32::MAX, u32::MAX),
        ] {
            let run = l.values.as_ref().unwrap().run_with_user_data(
                128,
                &[],
                false,
                &[128, lo, hi, flag],
            );
            for thread in 0..128usize {
                let passes = if flag == 1 {
                    1
                } else {
                    (thread as u32 & 7) + 1
                };
                assert_eq!(
                    run.vertices.get(&(1, 0, thread)),
                    Some(&passes),
                    "wave32_host={wave32_host}, flag {flag}, data {lo:#x} {hi:#x}, thread {thread}"
                );
            }
        }
        // The data's bits reach EXEC through the OR.
        refused(&program(data), wave32_host, "an opaque lane mask");
    }
}

/// A wave64 pixel if/else: the then part sets a mask to all lanes (`s_mov_b64 -1`), the skip of
/// an empty then part brings data, and the else part's skip relays that join to the end, where
/// it is ANDed with EXEC. A lane on the data's edge is in the else part's EXEC (the lane is on
/// that edge because it is not in the then part's), so it never takes the relay: the relay's
/// lanes all bring -1, and the join at the end takes bit 1 there (#102). Stays refused: that
/// retry's switches down, and a then part that leaves data rather than a constant.
#[test]
fn a_wave64_pixel_relays_a_then_parts_whole_mask_past_an_else_part() {
    let program = |then: u32| {
        [
            0x7E08_0500, // v_readfirstlane_b32 s4, v0
            0x7E0A_0501, // v_readfirstlane_b32 s5, v1
            0x7C08_0300, // v_cmp_gt_f32 vcc, v0, v1
            0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
            0xBF88_0002, // s_cbranch_execz ELSE
            0x7C22_0500, // v_cmpx_lt_f32 v0, v2
            then,        // s_mov_b64 s[4:5], -1 (or s[6:7])
            0x8AFE_7E02, // ELSE: s_andn2_b64 exec, s[2:3], exec
            0xBF88_0002, // s_cbranch_execz JOIN
            0x7C02_0500, // v_cmp_lt_f32 vcc, v0, v2
            0x8B84_7E6A, // s_orn2_b64 s[4:5], vcc, exec
            0xBEFE_0402, // JOIN: s_mov_b64 exec, s[2:3]
            0x8784_7E04, // s_and_b64 s[4:5], s[4:5], exec
            0xD501_0001, 0x0011_E480, // v_cndmask_b32 v1, 0, 1.0, s[4:5]
            0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            0xBF81_0000, // s_endpgm
        ]
    };
    let (all, data) = (0xBE84_04C1, 0xBE84_0406);
    let ps = |code: &[u32]| lower_ps(code, true, vec![], vec![], 0, 0, vec![], false);
    let refused = |code: &[u32]| {
        let err = ps(code).err().expect("refused").to_string();
        assert!(err.contains("data, on the host's lanes"), "{err}");
    };
    refused(&program(all));
    let _dead = super::Raised::new(&lower::DEAD_LANES);
    refused(&program(all));
    let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
    ps(&program(all)).unwrap_or_else(|e| panic!("{e}"));
    refused(&program(data));
}

/// A register holding data is reused as a mask in an if's then part, and the else part, a block
/// further down, first clears its own lanes' bits of it (`s_andn2` by EXEC). No lane that skipped
/// the then part reads the data, so the join needs no bit from that edge. With `s_and` by EXEC
/// the else lanes read it, and that stays refused.
#[test]
fn a_pixel_program_joins_data_an_else_part_clears_with_its_exec() {
    let program = |clear: u32| {
        [
            0x7E00_0500, // v_readfirstlane_b32 s0, v0
            0xD404_0001, 0x0002_0300, // v_cmp_gt_f32 s1, v0, v1
            0xBE82_3C01, // s_and_saveexec_b32 s2, s1
            0xBF88_0001, // s_cbranch_execz else
            0xBE80_03C1, // s_mov_b32 s0, -1
            // else:
            0x8A7E_7E02, // s_andn2_b32 exec_lo, s2, exec_lo
            0xBF88_0004, // s_cbranch_execz end
            0xD401_0003, 0x0002_0500, // v_cmp_lt_f32 s3, v0, v2
            clear,       // s_andn2_b32 (or s_and_b32) s0, s0, exec_lo
            0x8800_0300, // s_or_b32 s0, s0, s3
            // end:
            0xBEFE_0302, // s_mov_b32 exec_lo, s2
            0xD501_0001, 0x0002_0300, // v_cndmask_b32 v1, v0, v1, s0
            0xF800_180F, 0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            0xBF81_0000, // s_endpgm
        ]
    };
    let ps = |code: &[u32]| lower_ps(code, false, vec![], vec![], 0, 0, vec![], false);
    ps(&program(0x8A00_7E00)).unwrap_or_else(|e| panic!("s_andn2: {e}"));
    let err = ps(&program(0x8700_7E00)).err().expect("s_and keeps the data").to_string();
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// A WaveActiveProduct butterfly, followed by an optional step before restoring EXEC.
fn whole_wave_product(step: &[u32]) -> Result<super::HostShader, ShaderError> {
    use crate::native::tests::{fspx, fspx_resource};
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        0xD501_0001,
        0x000A_00F2, // v_cndmask_b32_e64 v1, 1.0, v0, s2
        0x1002_02FA,
        0xFF00_B101, // v_mul_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x1002_02FA,
        0xFF00_4E01, // v_mul_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x1002_02FA,
        0xFF01_4101, // v_mul_f32_dpp v1, v1, v1 row_half_mirror
        0x1002_02FA,
        0xFF01_4001, // v_mul_f32_dpp v1, v1, v1 row_mirror
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x1002_0501, // v_mul_f32_e32 v1, v1, v2
    ];
    code.extend_from_slice(step);
    code.extend([
        0xBEFE_0302, // s_mov_b32 exec_lo, s2
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ]);
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    translate_with(&container, Options::default())
}

#[test]
fn whole_wave_float_products_lower() {
    let product = whole_wave_product(&[]).expect("pure wave product");
    let dead_move = whole_wave_product(&[0x7E04_0280]).expect("v_mov_b32 v2, 0");
    assert_eq!(product.dxil, dead_move.dxil);
}

#[test]
fn whole_wave_sections_refuse_unmodeled_effects_at_the_instruction() {
    for (name, step) in [
        ("buffer_store_dword", &[0xE070_0004, 0x8002_0100][..]),
        ("buffer_atomic_add", &[0xE0C8_4004, 0x8002_0000]), // glc, unused result in v0
        ("global_store_dword", &[0xDC70_8000, 0x007D_0100]),
        ("image_store", &[0xF020_9F08, 0x0002_0100]),
        ("exp", &[0xF800_1890, 0x0000_0000]), // exp null, done vm
        ("ds_write_b32", &[0xD834_0000, 0x0000_0001]),
        ("s_barrier", &[0xBF8A_0000]),
        ("s_setreg_imm32_b32", &[0xBA80_0881, 3]), // change FP rounding mode
    ] {
        let err = whole_wave_product(step).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { offset: 68, what }) if what == name),
            "{name}: {err:?}"
        );
    }
}

/// A wave64 compute program of `threads` lanes with five root-constant SGPRs (`s[2:3]` an
/// address), through `emit_with` as `translate_with` runs it on a 32-lane host.
fn emit_wave64_cs(words: &[u32], threads: u32, lds: bool) -> Result<super::HostShader, ShaderError> {
    emit_cs(words, true, threads, lds)
}

/// [`emit_wave64_cs`] for a program of either wave size.
fn emit_cs(words: &[u32], wave64: bool, threads: u32, lds: bool) -> Result<super::HostShader, ShaderError> {
    emit_cs_by(words, wave64, threads, lds, false)
}

/// [`emit_cs`], or with `fast` the fast path alone, without the lockstep one behind it.
fn emit_cs_by(
    words: &[u32],
    wave64: bool,
    threads: u32,
    lds: bool,
    fast: bool,
) -> Result<super::HostShader, ShaderError> {
    with_cs(words, wave64, threads, lds, |c, native, p, st, io, res, options| {
        if fast {
            return super::emit_fast(c, native, p, st, io, res, options, None, super::MeshFit::default());
        }
        super::emit_with(c, native, p, st, io, res, options)
    })
}

/// `f` of [`emit_cs`]'s program of `threads` lanes, its parts and the options of a 32-lane host.
#[allow(clippy::type_complexity)]
fn with_cs<R>(
    words: &[u32],
    wave64: bool,
    threads: u32,
    lds: bool,
    f: impl FnOnce(
        &Container, &NativeProgram, &ir::Program, &structure::Structured, &io::Io, &resource::Resources, Options,
    ) -> Result<R, ShaderError>,
) -> Result<R, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![root_const(0, 5)],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: u32::from(lds) << 15 | 5 << 1, threads: [threads, 1, 1] }),
        code: bytes_of(words),
    };
    let p = ir::build(&native.code, wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty)?;
    let options = Options { wave32_host: true, ..Options::default() };
    f(&c, &native, &p, &st, &io, &res, options)
}

/// Each lane writes its id to LDS at `4 * id` and stores the word at `4 * id + 4`: in a group of
/// one console wave on a 32-lane host, lane 31 reads what lane 32, in the other host wave, wrote.
const NEIGHBOUR_LDS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xD834_0000,
    0x0000_0001, // ds_write_b32 v1, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD8D8_0004,
    0x0200_0001, // ds_read_b32 v2, v1 offset:4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

/// `BAREMETAL_SHADER_OPT` bit 512 (#745, B3.3): for a wave64 group of one console wave with LDS
/// and no atomic, the translation is lockstep's where that writes fewer group barriers, else the
/// fast path's as before. Here lockstep's guards cost one barrier more than the fast path's
/// exchange (2 against 1), so the fast path stays; a two-wave group, a program without LDS and
/// one with an LDS atomic are not looked at.
#[test]
fn one_split_wave_with_lds_keeps_the_translation_with_fewer_barriers_with_bit_512() {
    let emit = |words: &[u32], threads: u32, lds: bool, bits: u32| {
        super::lower::SHADER_OPT_BITS.set(Some(bits));
        let shader = emit_wave64_cs(words, threads, lds);
        super::lower::SHADER_OPT_BITS.set(None);
        shader.unwrap_or_else(|e| panic!("{threads} lanes, bits {bits}: {e}")).dxil
    };
    let (fast, fast_barriers) = super::counting_barriers(|| emit_cs_by(NEIGHBOUR_LDS, true, 64, true, true));
    let (lockstep, lockstep_barriers) = super::counting_barriers(|| {
        with_cs(NEIGHBOUR_LDS, true, 64, true, |c, native, p, _, io, res, options| {
            super::lockstep::retry(c, native, p, io, res, options, false)
        })
    });
    assert_eq!((fast_barriers, lockstep_barriers), (Some(1), Some(2)));
    assert_ne!(fast.as_ref().unwrap().dxil, lockstep.unwrap().dxil, "the two translations differ");
    let fast = fast.unwrap().dxil;
    assert_eq!(emit(NEIGHBOUR_LDS, 64, true, 0), fast, "without the bit: the fast path");
    assert_eq!(emit(NEIGHBOUR_LDS, 64, true, 512), fast, "with the bit: still the fast path");

    // ds_add_u32 v1, v0 in place of the write: an LDS atomic is not looked at.
    let atomic = [&NEIGHBOUR_LDS[..1], &[0xD800_0000, 0x0000_0001], &NEIGHBOUR_LDS[3..]].concat();
    for (words, threads, lds) in [(NEIGHBOUR_LDS, 128, true), (LOCKSTEP_READLANE, 64, false), (&atomic[..], 64, true)] {
        assert_eq!(emit(words, threads, lds, 512), emit(words, threads, lds, 0), "{threads} lanes, lds {lds}");
    }
}

/// Bit 512's choice: lockstep only with strictly fewer group barriers, both counted.
#[test]
fn lockstep_wins_only_with_fewer_barriers() {
    assert!(super::lockstep_wins(Some(96), Some(152)));
    assert!(!super::lockstep_wins(Some(2), Some(1)));
    assert!(!super::lockstep_wins(Some(4), Some(4)));
    assert!(!super::lockstep_wins(None, Some(4)));
    assert!(!super::lockstep_wins(Some(0), None));
}

/// The predicate behind bit 512 ([`super::lower::lockstep_first`]) and the count behind its choice
/// ([`super::counting_barriers`]): a program the rule takes, with the bit, is the program of the
/// two with fewer barriers, whichever that is.
#[test]
fn bit_512_takes_the_program_with_fewer_barriers_of_the_two() {
    let n = NEIGHBOUR_LDS.len() - 1;
    // Four branches on lanes below 40, each storing again: lockstep tests each whole mask.
    let branch = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0002, // s_cbranch_execz +2
        0xDC70_8000,
        0x0002_0201, // global_store_dword v1, v2, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
    ];
    let words = [&NEIGHBOUR_LDS[..n], &branch[..], &branch[..], &branch[..], &branch[..], &NEIGHBOUR_LDS[n..]].concat();
    let (fast, f) = super::counting_barriers(|| emit_cs_by(&words, true, 64, true, true));
    let (lock, l) = super::counting_barriers(|| {
        with_cs(&words, true, 64, true, |c, native, p, _, io, res, options| {
            super::lockstep::retry(c, native, p, io, res, options, false)
        })
    });
    let want = if super::lockstep_wins(l, f) { lock.unwrap().dxil } else { fast.unwrap().dxil };
    super::lower::SHADER_OPT_BITS.set(Some(512));
    let (got, barriers) = super::counting_barriers(|| emit_wave64_cs(&words, 64, true));
    super::lower::SHADER_OPT_BITS.set(None);
    assert_eq!(got.unwrap().dxil, want);
    assert_eq!(barriers, f.min(l), "the count read is the returned program's");
}

/// Lanes below 40 read lane 35 and `exec_hi` as data behind an EXEC branch (`lockstep.rs`): the
/// halves no longer meet at the exchange on the fast path, so the lockstep one translates it.
pub(crate) const LOCKSTEP_READLANE: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A06_00FF,
    0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
    0xBF88_0008, // s_cbranch_execz 8
    0xD760_0006,
    0x0001_4703, // v_readlane_b32 s6, v3, 35
    0x7E04_0206, // v_mov_b32 v2, s6
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0x7E04_027F, // v_mov_b32 v2, exec_hi
    0xDC70_8100,
    0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
    0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_lane_read_behind_an_exec_branch_translates_in_lockstep() {
    if let Err(e) = emit_wave64_cs(LOCKSTEP_READLANE, 64, false) {
        panic!("{e}");
    }
}

#[test]
fn divergent_readlane_in_a_two_wave_group_is_if_converted() {
    // Only local IDs 0..40 enter the branch. They should all read 1035 from lane 35;
    // the second console wave skips the branch. If-conversion keeps it at every exchange
    // barrier, with its vector effects disabled by the wave's path predicate.
    emit_wave64_cs(LOCKSTEP_READLANE, 128, false).unwrap();
}

/// A 32-lane program of ours in the shape the console compiler leaves when it runs out of SGPRs:
/// an inner if rewrites a mask register for the lanes that run it (`s8`: lanes below 5, then
/// below 2), the join of the two is spilled to lane 2 of `v10`, and it is read back where the
/// outer if's skip joins, to take its lanes out of EXEC. The console wave runs the inner if
/// whole, so every lane reads the mask it wrote (lanes 0 and 1); a lane on its own would read
/// what its own path left (lanes 2 to 4: the first compare). Lanes that stay store the number.
pub(crate) const SPILLED_JOIN_32: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7E14_0280, // v_mov_b32 v10, 0
    0xD4C4_0006,
    0x0202_0094, // v_cmp_gt_u32 s6, 20, v0
    0xBE87_3C06, // s_and_saveexec_b32 s7, s6
    0xBF88_0009, // s_cbranch_execz JOIN
    0xD4C4_0008,
    0x0202_0085, // v_cmp_gt_u32 s8, 5, v0
    0xBE8A_3C08, // s_and_saveexec_b32 s10, s8
    0xBF88_0002, // s_cbranch_execz SKIP
    0xD4C4_0008,
    0x0202_0082, // v_cmp_gt_u32 s8, 2, v0
    0xBEFE_030A, // SKIP: s_mov_b32 exec_lo, s10
    0xD761_000A,
    0x0201_0408, // v_writelane_b32 v10, s8, 2
    0xD760_0009,
    0x0201_050A, // JOIN: v_readlane_b32 s9, v10, 2
    0xBE8B_0309, // s_mov_b32 s11, s9
    0x8C09_7E09, // s_nand_b32 s9, s9, exec_lo
    0xBEFE_0307, // s_mov_b32 exec_lo, s7
    0x877E_7E09, // s_and_b32 exec_lo, s9, exec_lo
    0xBF88_0003, // s_cbranch_execz END
    0x7E04_020B, // v_mov_b32 v2, s11
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // END: s_endpgm
];

/// The fast path cannot give the spilled join as a number (it runs each lane on its own way);
/// lockstep can: a 32-lane console wave is one host wave, in a group of one wave or of several.
#[test]
fn a_32_lane_wave_translates_in_lockstep_where_the_fast_path_refuses() {
    for threads in [32, 64, 256] {
        let fast = emit_cs_by(SPILLED_JOIN_32, false, threads, false, true).err().map(|e| e.to_string());
        assert!(fast.as_deref().is_some_and(|e| e.contains("a lane mask read as data")), "{threads}: {fast:?}");
        if let Err(e) = emit_cs(SPILLED_JOIN_32, false, threads, false) {
            panic!("{threads}: {e}");
        }
    }
}

/// [`SPILLED_JOIN_32`] with an `s_barrier` of its own. Each wave of a lockstep group follows its
/// own program counter, so lockstep takes a barrier every thread reaches once (before the end)
/// in a group of any size. One in the outer if's body is reached by a wave whose lanes enter it
/// and skipped by one that ends there: the console's barrier does not wait for a wave that ended,
/// so it is taken too. With a barrier at the end as well, a wave that skips the body would pair
/// that one with the others' first: refused in a group of several waves.
#[test]
fn a_32_lane_program_runs_in_lockstep_with_a_barrier_every_wave_reaches_once() {
    let mut once = SPILLED_JOIN_32.to_vec();
    once.insert(once.len() - 1, 0xBF8A_0000); // END: s_barrier
    for threads in [32, 256] {
        if let Err(e) = emit_cs(&once, false, threads, false) {
            panic!("{threads}: {e}");
        }
    }
    // s_barrier first in the body; the `s_cbranch_execz END` before it one word further.
    let at = SPILLED_JOIN_32.iter().position(|&x| x == 0xBF88_0003).unwrap();
    let mut body = SPILLED_JOIN_32.to_vec();
    body[at] = 0xBF88_0004;
    body.insert(at + 1, 0xBF8A_0000);
    for threads in [32, 64] {
        if let Err(e) = emit_cs(&body, false, threads, false) {
            panic!("{threads}: {e}");
        }
    }
    let mut both = body.clone();
    both.insert(both.len() - 1, 0xBF8A_0000); // END: s_barrier
    emit_cs(&both, false, 32, false).unwrap();
    let err = emit_cs(&both, false, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{err:?}");

    // An early-exit block that writes LDS or memory before `s_endpgm` is not `free`: Metal does
    // not order an exiting simdgroup's writes against waves released from the barrier (#145).
    for (label, exit_write, lds) in [
        ("ds_write_b32 on early exit", &[0xD834_0000u32, 0x0000_0001][..], true),
        ("global_store_dword on early exit", &[0xDC70_8000u32, 0x0002_0001][..], false),
    ] {
        let mut with_write = body.clone();
        let end = with_write.len() - 1;
        with_write.splice(end..end, exit_write.iter().copied());
        emit_cs(&with_write, false, 32, lds).unwrap();
        let err = emit_cs(&with_write, false, 64, lds).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{label}: {err:?}");
    }
}

/// Every lane writes LDS word 0 and the group reads it back after a barrier: a first lane read
/// the waves' branch to a barrier tests, while in that phase each thread also writes its own
/// dword at `12 * thread id + off` (the tiled lighting's group flag, issue #1). With `off` 4 the
/// array starts past word 0, so every wave reads the word alike and lockstep takes the barrier;
/// with `off` 0 thread 0's write is word 0 itself: refused.
#[test]
fn a_flag_word_past_a_per_thread_array_is_read_alike_by_the_group() {
    let program = |off: u32| {
        // After [`SPILLED_JOIN_32`] (which the fast path refuses), with EXEC whole again.
        let mut w = SPILLED_JOIN_32[..SPILLED_JOIN_32.len() - 1].to_vec();
        w.extend([
            0xBEFE_03C1, // END: s_mov_b32 exec_lo, -1
            0x7E06_0280, // v_mov_b32 v3, 0
            0xD834_0000,
            0x0000_0003, // ds_write_b32 v3, v0
            0xBF8A_0000, // s_barrier
            0xD8D8_0000,
            0x0200_0003, // ds_read_b32 v2, v3
            0x1608_008C, // v_mul_u32_u24 v4, 12, v0
            0xD834_0000 | off,
            0x0000_0004, // ds_write_b32 v4, v0 offset:off
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E18_0502, // v_readfirstlane_b32 s12, v2
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF8A_0000, // s_barrier
            0xBF8A_0000, // s_barrier
            0xBF81_0000, // s_endpgm
        ]);
        w
    };
    if let Err(e) = emit_cs(&program(4), false, 64, true) {
        panic!("{e}");
    }
    let err = emit_cs(&program(0), false, 64, true).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{err:?}");
}

/// A barrier behind a branch on a user SGPR, with another after the join: every wave of the
/// group takes the branch the same way, so lockstep takes both barriers in a group of several
/// waves. Behind a branch on a first lane read of a VGPR, which each wave reads of its own
/// lanes, a wave that skips the first would pair the second with the others' first: refused.
#[test]
fn a_barrier_behind_a_branch_the_whole_group_takes_alike_runs_in_lockstep() {
    let program = |first_lane: bool| {
        let mut w = SPILLED_JOIN_32.to_vec();
        let end = w.len() - 1;
        let test: &[u32] = if first_lane {
            &[0x7E18_0500, 0xBF06_800C] // v_readfirstlane_b32 s12, v0; s_cmp_eq_u32 s12, 0
        } else {
            &[0xBF06_8004] // s_cmp_eq_u32 s4, 0 (a user SGPR)
        };
        let mut tail = test.to_vec();
        tail.extend([0xBF85_0001, 0xBF8A_0000, 0xBF8A_0000]); // s_cbranch_scc1 +1; s_barrier; s_barrier
        w.splice(end..end, tail);
        w
    };
    emit_cs(&program(false), false, 64, false).unwrap();
    let err = emit_cs(&program(true), false, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{err:?}");
}

/// A scalar loop counted up to a user SGPR or a constant-buffer `s_buffer_load_dword`, then a
/// barrier behind a branch on a user SGPR and one after the join, and further on a branch on a
/// first lane read of a VGPR with no barrier behind it (the tiled lighting's light loop,
/// `7675b795738af176`, issues #1 and #145). The loop's counter is a join of different values,
/// but every wave leaves the loop at the same pass, so the waves reach the barrier alike: the
/// branch that splits them comes later and decides no edge into the loop. With the bound a first
/// lane read of a VGPR, each wave counts to its own, but every wave leaves the loop for the block
/// after it, which each runs once, before it meets either barrier: taken too (#273, where reaching
/// a block beyond one every wave runs once is decided only by what follows that block). With the
/// branch over the first barrier on that first lane read as well: refused.
#[test]
fn a_barrier_after_a_scalar_loop_to_a_uniform_bound_runs_in_lockstep() {
    let program_by = |own_bound: bool, cbv_bound: bool, own_branch: bool| {
        let mut w = SPILLED_JOIN_32.to_vec();
        let end = w.len() - 1;
        let mut tail = Vec::new();
        if cbv_bound {
            tail.extend([
                0xBE90_0400, // s_mov_b64 s[16:17], s[0:1]
                0xBE92_03C1, // s_mov_b32 s18, -1
                0xBE93_03FF,
                0x3001_4FAC, // s_mov_b32 s19, 0x30014fac
                0xF420_0388,
                0xFA00_0000, // s_buffer_load_dword s14, s[16:19], 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            ]);
        }
        tail.extend([
            0x7E18_0500, // v_readfirstlane_b32 s12, v0
            0xBE8D_0380, // s_mov_b32 s13, 0
            0x808D_810D, // LOOP: s_add_u32 s13, s13, 1
            if own_bound {
                0xBF09_0C0D // s_cmp_ge_u32 s13, s12
            } else if cbv_bound {
                0xBF09_0E0D // s_cmp_ge_u32 s13, s14
            } else {
                0xBF09_040D // s_cmp_ge_u32 s13, s4
            },
            0xBF84_FFFD, // s_cbranch_scc0 LOOP
            if own_branch { 0xBF06_800C } else { 0xBF06_8004 }, // s_cmp_eq_u32 s12 | s4, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF8A_0000, // s_barrier
            0xBF8A_0000, // s_barrier
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF80_0000, // s_nop 0
        ]);
        w.splice(end..end, tail);
        w
    };
    let program = |own_bound: bool, cbv_bound: bool| program_by(own_bound, cbv_bound, false);
    for own_bound in [false, true] {
        if let Err(e) = emit_cs(&program(own_bound, false), false, 64, false) {
            panic!("own bound {own_bound}: {e}");
        }
    }
    let err = emit_cs(&program_by(true, false, true), false, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{err:?}");

    // Bound loaded via `s_buffer_load_dword` from a root CBV at `s[0:1]` (`7675b795738af176`'s
    // constant-buffer light count; rests on `group_split`'s uniform-SMEM-load guess, #145).
    let cbv_words = program(false, true);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            root_const(2, 3),
        ],
        used: vec![crate::native::UsedResource {
            kind: crate::native::ResourceType::Cbv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: bytes_of(&cbv_words),
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty).unwrap();
    super::emit_with(&c, &native, &p, &st, &io, &res, Options { wave32_host: true, ..Options::default() })
        .expect("s_buffer_load_dword loop bound runs in lockstep");
}

/// A title barrier inside a scalar loop (#273). Counted to a user SGPR, every wave of the group
/// makes the same passes and reaches the barrier on each, as on the console, so lockstep takes
/// it in a group of several waves. A constant count is not used: the loop would be unrolled,
/// which hides the cycle. Refused: counted to a first lane read of a VGPR (each wave counts to
/// its own), also when the loop's exit runs straight to the end (no early-exit allowance inside
/// a cycle), and a barrier behind a branch on EXEC inside the loop (a wave with no lane there
/// skips it on that pass).
#[test]
fn a_barrier_in_a_scalar_loop_to_a_uniform_bound_runs_in_lockstep() {
    let program_by = |own_bound: bool, skip_barrier: bool, store_after: bool| {
        let mut w = SPILLED_JOIN_32.to_vec();
        let end = w.len() - 1;
        let mut tail = vec![
            0x7E18_0500, // v_readfirstlane_b32 s12, v0
            0xBE8D_0380, // s_mov_b32 s13, 0
        ];
        let body: &[u32] = if skip_barrier {
            &[
                0xD4C4_0008,
                0x0202_0094, // LOOP: v_cmp_gt_u32 s8, 20, v0
                0xBE87_3C08, // s_and_saveexec_b32 s7, s8
                0xBF88_0001, // s_cbranch_execz +1
                0xBF8A_0000, // s_barrier
                0xBEFE_0307, // s_mov_b32 exec_lo, s7
            ]
        } else {
            &[0xBF8A_0000] // LOOP: s_barrier
        };
        tail.extend(body);
        tail.extend([
            0x808D_810D, // s_add_u32 s13, s13, 1
            if own_bound { 0xBF09_0C0D } else { 0xBF09_040D }, // s_cmp_ge_u32 s13, s12 | s4
        ]);
        let back = -(body.len() as i32 + 3);
        tail.push(0xBF84_0000 | (back as u32 & 0xFFFF)); // s_cbranch_scc0 LOOP
        // A store after the loop: a wave that leaves the loop early does not just end.
        if store_after {
            tail.extend([0xDC70_8000, 0x0002_0201]); // global_store_dword v1, v2, s[2:3]
        }
        w.splice(end..end, tail);
        w
    };
    let program = |own_bound: bool, skip_barrier: bool| program_by(own_bound, skip_barrier, true);
    for threads in [64, 256] {
        if let Err(e) = emit_cs(&program(false, false), false, threads, false) {
            panic!("{threads}: {e}");
        }
    }
    for (label, own, skip, store) in [
        ("own bound", true, false, true),
        ("barrier behind EXEC", false, true, true),
        // A wave leaving at its own pass straight to the end: no early-exit allowance in a cycle.
        ("own bound, then the end", true, false, false),
    ] {
        let err = emit_cs(&program_by(own, skip, store), false, 64, false)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{label}: {err:?}");
    }
}

/// A loop shaped like `fb9c7f430da14c4c`'s, but from a user SGPR, not a constant (#273; the
/// constant one is unrolled, #291): a counter halved each pass, an LDS
/// read and write that only the lanes below the counter make (a branch on EXEC inside the loop,
/// which each wave takes its own way but which joins before the barrier), then the barrier and
/// the back branch on the counter. Every wave makes the same passes, so lockstep takes the
/// barrier in a group of several waves, also after a loop on EXEC and a barrier (the waterfall
/// loop before `30bfa2f7a5230ba7`'s barrier loop). With the back branch on EXEC (a wave leaves
/// the loop when none of its lanes is below the counter) the waves make their own passes: refused.
#[test]
fn a_barrier_after_a_join_in_a_halving_scalar_loop_runs_in_lockstep() {
    let program = |back_on_exec: bool, lane_loop_first: bool| {
        let mut w = SPILLED_JOIN_32.to_vec();
        let end = w.len() - 1;
        let mut tail = Vec::new();
        if lane_loop_first {
            // A loop each wave leaves at its own pass (on EXEC), then a barrier every thread
            // reaches once: what the barrier loop's blocks are reached under still names the
            // first loop's exit, which every wave has passed by then.
            tail.extend([
                0xBE94_037E, // s_mov_b32 s20, exec_lo
                0x7E06_0300, // v_mov_b32 v3, v0
                0x4A06_06C1, // LANES: v_add_nc_u32 v3, -1, v3
                0x7D8A_0680, // v_cmp_ne_u32 vcc_lo, 0, v3
                0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
                0xBF89_FFFC, // s_cbranch_execnz LANES
                0xBEFE_0314, // s_mov_b32 exec_lo, s20
                0xBF8A_0000, // s_barrier
            ]);
        }
        tail.extend([
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xBE8D_0304, // s_mov_b32 s13, s4
            0xBE89_037E, // s_mov_b32 s9, exec_lo
        ]);
        let top = tail.len();
        tail.extend([
            0xD4C4_0008,
            0x0202_000D, // LOOP: v_cmp_gt_u32 s8, s13, v0
            0xBE87_3C08, // s_and_saveexec_b32 s7, s8
            0xBF88_0006, // s_cbranch_execz SKIP
            0xD8D8_0000,
            0x0200_0001, // ds_read_b32 v2, v1
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A04_0481, // v_add_nc_u32 v2, 1, v2
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xBEFE_0307, // SKIP: s_mov_b32 exec_lo, s7
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x900D_810D, // s_lshr_b32 s13, s13, 1
        ]);
        let back = |tail: &Vec<u32>| (top as i32 - tail.len() as i32 - 1) as u32 & 0xFFFF;
        if back_on_exec {
            tail.extend([
                0xD4C4_0008,
                0x0202_000D, // v_cmp_gt_u32 s8, s13, v0
                0xBEFE_0308, // s_mov_b32 exec_lo, s8
            ]);
            tail.push(0xBF89_0000 | back(&tail)); // s_cbranch_execnz LOOP
        } else {
            tail.push(0xBF06_800D); // s_cmp_eq_u32 s13, 0
            tail.push(0xBF84_0000 | back(&tail)); // s_cbranch_scc0 LOOP
        }
        tail.push(0xBEFE_0309); // s_mov_b32 exec_lo, s9
        tail.extend([0xDC70_8000, 0x0002_0201]); // global_store_dword v1, v2, s[2:3]
        w.splice(end..end, tail);
        w
    };
    for (threads, lane_loop_first) in [(64, false), (256, false), (64, true)] {
        if let Err(e) = emit_cs(&program(false, lane_loop_first), false, threads, true) {
            panic!("{threads}, lane loop first {lane_loop_first}: {e}");
        }
    }
    for lane_loop_first in [false, true] {
        let err = emit_cs(&program(true, lane_loop_first), false, 64, true)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err.contains(super::lockstep::UNEVEN_BARRIER), "{lane_loop_first}: {err:?}");
    }
}

#[test]
fn scaled_byte_vertex_fetches_lower_with_integer_inputs() {
    for (format, channels, name, comp) in [
        (3, 1, "VBB1", 5), (4, 1, "VBC1", 4),
        (16, 2, "VBB2", 5), (17, 2, "VBC2", 4),
        (58, 4, "VBB4", 5), (59, 4, "VBC4", 4),
    ] {
        for count in 1..=channels {
            for rect in [false, true] {
                for wave64 in [false, true] {
                    let code = tbuffer_fetch_vs(format, count);
                    let out = lower_vs(&code, wave64, vertex_table_layout(), rect).unwrap();
                    let inputs = parsed_isg1(&out.dxil);
                    let elements: Vec<_> = inputs.iter().filter(|e| e.name == name).collect();
                    assert_eq!(elements.len(), if rect { 3 } else { 1 });
                    for e in elements {
                        assert_eq!(e.comp, comp);
                        assert_eq!(u32::from(e.cols), channels);
                    }
                }
            }
        }
        if channels < 4 {
            let code = tbuffer_fetch_vs(format, channels + 1);
            assert!(lower_vs(&code, true, vertex_table_layout(), false).is_err());
        }
    }
}

/// Lanes below 40 enter a region an EXEC skip jumps over; `s[10:11]` is a mask there, data on
/// the skip's edge, and read at the join only ANDed with EXEC.
const SKIP: &[u32] = &[
    0xD4C4_000A,
    0x0202_0090, // v_cmp_gt_u32 s[10:11], 16, v0
    0xBE8A_0385, // s_mov_b32 s10, 5 (data; s11 keeps the mask's high dword)
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A06_00FF,
    0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
    0xBF88_0005, // s_cbranch_execz SKIP
    0xD760_0008,
    0x0201_4703, // v_readlane_b32 s8, v3, 35 (refused on the fast path: lockstep)
    0x7E04_0208, // v_mov_b32 v2, s8
    0xD4C4_000A,
    0x0202_0088, // v_cmp_gt_u32 s[10:11], 8, v0 (a mask on this path only)
    0x878C_7E0A, // SKIP: s_and_b64 s[12:13], s[10:11], exec
    0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
    0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
    0x4A04_0487, // v_add_nc_u32 v2, 7, v2
    0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

/// An SGPR joined after an EXEC skip, read only ANDed with EXEC, in a program the lockstep path
/// translates (there every join is uniform and an SGPR join is taken as a number): on the edge
/// the skip takes EXEC is empty, so what the SGPR holds there is not needed. Here its low dword
/// is data and its high dword what a mask left; in the title's programs it was a
/// descriptor's dwords left over. It was refused as "a lane-mask join of an untracked mask: data
/// whose high dword is not known" (a world lighting pass of #258, with 27 other compute programs).
#[test]
fn a_join_read_only_with_exec_needs_nothing_from_an_exec_skip() {
    if let Err(e) = emit_wave64_cs(SKIP, 64, false) {
        panic!("{e}");
    }
}

/// [`SKIP`] with `s_cbranch_execz` made `s_cbranch_execnz`: the edge the branch takes to the join
/// now brings a non-empty EXEC, so the data `s[10:11]` holds there is needed and stays refused.
#[test]
fn a_join_read_with_exec_needs_the_data_an_execnz_branch_brings() {
    let w: Vec<u32> = SKIP.iter().map(|&x| if x == 0xBF88_0005 { 0xBF89_0005 } else { x }).collect();
    assert_ne!(w, SKIP);
    let err = emit_wave64_cs(&w, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("data whose high dword is not known"), "{err:?}");
}

/// [`SKIP`] with an else part: the skip lands on a block that sets `s9` and falls into the join,
/// and the region jumps over it. The skip's empty EXEC reaches the join through that block (the
/// world compute programs whose skipped if leaves a sampler's dword in a mask's register).
fn skip_through_else(else_part: u32) -> Vec<u32> {
    let mut w = Vec::new();
    for &x in SKIP {
        match x {
            0xBF88_0005 => w.push(0xBF88_0006), // s_cbranch_execz ELSE
            0x878C_7E0A => w.extend([0xBF82_0001, else_part, x]), // s_branch JOIN; ELSE; JOIN
            _ => w.push(x),
        }
    }
    w
}

#[test]
fn a_join_read_only_with_exec_needs_nothing_from_an_exec_skip_through_an_else_part() {
    // s_mov_b32 s9, 0
    if let Err(e) = emit_wave64_cs(&skip_through_else(0xBE89_0380), 64, false) {
        panic!("{e}");
    }
}

/// [`skip_through_else`] with the else part setting EXEC (`s_mov_b64 exec, s[6:7]`): the EXEC the
/// join reads is not the one the skip found empty, so the data is needed and stays refused.
#[test]
fn an_else_part_that_rewrites_exec_still_needs_the_data() {
    let err = emit_wave64_cs(&skip_through_else(0xBEFE_0406), 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("data whose high dword is not known"), "{err:?}");
}

/// [`skip_through_else`] with the else part setting only the high half of EXEC
/// (`s_mov_b32 exec_hi, -1`): the low half the join's readers name is the skip's SSA value still,
/// but the upper lanes are back in EXEC, so the data is needed and stays refused (the high half
/// joined at the else part makes the data a mask read as data there).
#[test]
fn an_else_part_that_rewrites_only_exec_hi_still_needs_the_data() {
    let err = emit_wave64_cs(&skip_through_else(0xBEFF_03C1), 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("a lane mask read as data"), "{err:?}");
}

/// A 32-lane program rotates a value through a lane mask's register by two swaps of three XORs
/// each, on the path of the lanes below 20 only, and reads it after the join: `s21` is 7 on both
/// edges (a copy before the branch, a swap's last XOR giving back what an earlier swap's last XOR
/// gave back), so it is 7 in every lane whichever edge it took. The last XOR's operand was a lane
/// mask in the structure (an XOR with the mask's register), so the swapped copy was no number and
/// the join was refused as "a lane mask read as data" (four world compute programs, and pixel and
/// vertex programs of the same shape).
const SWAPPED_COPIES: &[u32] = &[
    0xD4C4_000A,
    0x0002_0090, // v_cmp_gt_u32 s10, 16, v0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xBE94_0387, // s_mov_b32 s20, 7
    0xBE95_0314, // s_mov_b32 s21, s20
    0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
    0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
    0xBF88_0006, // s_cbranch_execz JOIN
    0x890A_140A, // s_xor_b32 s10, s10, s20
    0x8914_140A, // s_xor_b32 s20, s10, s20
    0x890A_140A, // s_xor_b32 s10, s10, s20 (s10: 7)
    0x8915_0A15, // s_xor_b32 s21, s21, s10
    0x890A_0A15, // s_xor_b32 s10, s21, s10
    0x8915_0A15, // s_xor_b32 s21, s21, s10 (s21: what s10 held, 7)
    0x887E_067E, // JOIN: s_or_b32 exec_lo, exec_lo, s6
    0x7E04_0215, // v_mov_b32 v2, s21
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_join_of_swapped_copies_of_one_value_is_that_value() {
    if let Err(e) = emit_cs(SWAPPED_COPIES, false, 32, false) {
        panic!("{e}");
    }
}

/// A 32-lane program swaps two SGPR pairs by three `s_xor_b64`, where `s[10:11]` holds a lane mask
/// in `s10` and data in `s11` (7): after the swap `s20` is the mask, used as one, and `s21` is 7,
/// read as data. The mask's dword kept the swap's last XOR from being a copy, so `s21` had no
/// number and was refused as "a lane mask read as data" (world lighting compute programs).
const SWAPPED_MASK_AND_DATA_PAIR: &[u32] = &[
    0xD4C4_000A,
    0x0002_0090, // v_cmp_gt_u32 s10, 16, v0
    0xBE8B_0387, // s_mov_b32 s11, 7
    0xBE94_0385, // s_mov_b32 s20, 5
    0xBE95_0389, // s_mov_b32 s21, 9
    0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21]
    0x8994_140A, // s_xor_b64 s[20:21], s[10:11], s[20:21] (s20: the mask, s21: 7)
    0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21] (s10: 5, s11: 9)
    0xBE86_3C14, // s_and_saveexec_b32 s6, s20
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7E04_0215, // v_mov_b32 v2, s21
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_pair_swap_of_a_mask_and_data_gives_the_data_back_as_a_number() {
    if let Err(e) = emit_cs(SWAPPED_MASK_AND_DATA_PAIR, false, 32, false) {
        panic!("{e}");
    }
}

/// Companion to [`SWAPPED_MASK_AND_DATA_PAIR`] with the lane mask in the HIGH dword (`s11`) and
/// data in the LOW dword (`s10`), in a 32-lane pixel program (`MaskData::Host`): after three
/// `s_xor_b64` swaps with `s[20:21]`, `s20` holds the float data (and `s21` the compare mask).
/// Previously `xor_copies` only handled low-dword masks (`self.is_mask(lo)`), falling through to
/// XORing the mask as data and refusing `s20` as `"a lane mask read as data"`.
#[test]
fn a_wave32_pair_swap_with_mask_in_high_dword_gives_low_dword_data_back() {
    let code = [
        0xBE8A_03F2u32, // s_mov_b32 s10, 1.0 (data in low dword)
        0xD4C4_000B,
        0x0002_0090, // v_cmp_gt_u32_e64 s11, 16, v0 (lane mask in high dword)
        0xBE94_03F4, // s_mov_b32 s20, 2.0
        0xBE95_03F5, // s_mov_b32 s21, -2.0
        0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21]
        0x8994_140A, // s_xor_b64 s[20:21], s[10:11], s[20:21] (s20: 1.0 data, s21: mask)
        0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21] (s10: 2.0, s11: -2.0)
        0xD501_0000,
        0x0055_0214, // v_cndmask_b32_e64 v0, s20, 1.0, s21 (reads s20 as data, s21 as mask)
        0x7E02_020A, // v_mov_b32 v1, s10 (reads s10 as data)
        0xF800_180F,
        0x0100_0100, // exp mrt0 v0, v1, v0, v1 done
        0xBF81_0000, // s_endpgm
    ];
    let made = lower_ps(&code, false, vec![], vec![], 0, 0, vec![], true);
    assert!(made.is_ok(), "{:?}", made.err());
}

/// A wave64 program swaps a lane mask (`s[10:11]`) with data (`s[20:21]`) by three `s_xor_b64`,
/// where `s20` is a join: 7 on one path, dword 4 of an eight-dword load of a buffer's descriptor
/// (a dword outside the descriptor: no host value) on the other, the register reused. The first
/// XOR is a mask to the structure, so only the swap's last XOR reads the join, as the data it
/// gives back. That read went round `Lower::get`, so the join was never marked read and its
/// descriptor edge was filled with 0 silently. Now the join is read and refused, naming the dword.
/// With 5 written over the dword before the branch, the join is of two numbers: it translates,
/// and run in lockstep's paired form every lane stores the 7 of the path the program takes.
#[test]
fn a_swap_giving_back_a_join_reads_the_join() {
    let body = [
        0xF40C_0401,
        0xFA00_0000, // s_load_dwordx8 s[16:23], s[2:3], 0 (s[20:23] outside the descriptor)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3608_00BF, // v_and_b32 v4, 63, v0 (the lane in its console wave)
        0xBE95_0380, // s_mov_b32 s21, 0
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_0001, // s_cbranch_scc0 past the write
        0xBE94_0387, // s_mov_b32 s20, 7 (the register of the load's dword 4, reused)
        0xD4C4_000A,
        0x0002_0890, // v_cmp_gt_u32 s[10:11], 16, v4
        0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21]
        0x8994_140A, // s_xor_b64 s[20:21], s[10:11], s[20:21] (s[20:21]: the mask)
        0x898A_140A, // s_xor_b64 s[10:11], s[10:11], s[20:21] (s[10:11]: the join)
        0x7E04_020A, // v_mov_b32 v2, s10
    ];
    let options = Options { wave32_host: true, paired_waves: true, ..Default::default() };
    // The fast path refuses too, naming what its retry without the join could not make.
    let fast = super::console_tests::lower_body(&body, 128, false);
    assert!(fast.is_err(), "the fast path translated it");
    let err = super::console_tests::lower_body_options(&body, 128, 0, options).err();
    assert!(
        matches!(&err, Some(ShaderError::Unsupported { what, .. }) if what.ends_with("a dword outside the descriptor")),
        "{err:?}"
    );
    // s_mov_b32 s20, 5 after the wait: the other edge is a number.
    let mut numbers = body.to_vec();
    numbers.insert(3, 0xBE94_0385);
    let l = super::console_tests::lower_body_options(&numbers, 128, 0, options).unwrap();
    for reverse in [false, true] {
        let got = l.values.as_ref().unwrap().run_paired(64, reverse);
        assert!(got.output.iter().all(|&x| x == 7), "{:?}, reverse {reverse}", got.output);
    }
}

/// A 32-lane program counts lanes by constant lane sets, as the world's compute programs rank
/// equal keys: a select on a compare ANDed with a constant (`s18`: lanes 1-15), then a carry-in
/// from a constant (`s10`: lanes 2-31). The carry-in's constant is held with the masks made
/// without EXEC (`Structured::other`), which only selects looked in: "a carry-in from an untracked
/// mask". Neither mask is a branch guard, so console lanes came only on a second pass, after "a
/// constant lane mask" reached an effect; in the world's programs the result reaches the store
/// only through an else section's guarded write, which keeps a value with no DXIL form as 0, so
/// nothing was refused and the lanes that ran the ranking stored with 0. Console lanes are now
/// taken on the first pass.
const CONSTANT_LANE_SET_SELECT_AND_CARRY: &[u32] = &[
    0xD4C4_0011,
    0x0002_0090, // v_cmp_gt_u32 s17, 16, v0
    0x8712_C211, // s_and_b32 s18, s17, -2
    0xD501_0001,
    0x0049_0280, // v_cndmask_b32 v1, 0, 1, s18
    0xBE8A_03C4, // s_mov_b32 s10, -4
    0xD528_0A02,
    0x002A_0280, // v_add_co_ci_u32 v2, s10, 0, v1, s10
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0xDC70_8000,
    0x0002_0203, // global_store_dword v3, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_select_and_a_carry_in_on_constant_lane_sets_take_each_lanes_bit() {
    if let Err(e) = emit_cs(CONSTANT_LANE_SET_SELECT_AND_CARRY, false, 32, false) {
        panic!("{e}");
    }
    assert_eq!(lower::PASSES.get(), 1, "console lanes taken on the first pass");
}

/// A 64-lane program reads the pair s[10:11] as a mask twice, with the same low dword (lanes 2-31)
/// and two high dwords: 0, then all lanes. `Structured::mask_or_other` keeps exact `(lo, hi)`
/// pairs in `paired_masks` / `paired_other` so both selects get their own 64-bit constant masks
/// without being confused for each other; meanwhile a re-paired `Atom::Opaque` of an ambiguous low
/// dword stays refused because lowering `Atom::Opaque` looks up `pair_high(lo)` by low dword alone.
const PAIRS_SHARING_A_LOW_DWORD: &[u32] = &[
    0xBE8A_03C4, // s_mov_b32 s10, -4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xD501_0001,
    0x0029_0280, // v_cndmask_b32 v1, 0, 1, s[10:11]
    0xBE8B_03C1, // s_mov_b32 s11, -1
    0xD501_0002,
    0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
    0x4A02_0501, // v_add_nc_u32 v1, v1, v2
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0xDC70_8000,
    0x0002_0103, // global_store_dword v3, v1, s[2:3]
    0xBF81_0000, // s_endpgm
];

#[test]
fn two_wave64_masks_sharing_a_low_dword_are_not_taken_for_each_other() {
    // 1. Two constant Wave64 pairs sharing s10 resolve to distinct `Atom::Constant` masks on the
    //    first pass (`selects_by_lane_set` + `v_cndmask_b32` via `mask_or_other`).
    let code: Vec<u8> = PAIRS_SHARING_A_LOW_DWORD
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let p = ir::build(&code, true, 8).unwrap();
    let st = structure::structure(&p).unwrap();
    let selects: Vec<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name() == "v_cndmask_b32")
        .map(|i| {
            let lo = i.read(ir::Reg::S(10)).unwrap();
            let hi = i.read(ir::Reg::S(11));
            assert!(!st.masks.contains_key(&lo) && !st.other.contains_key(&lo));
            st.mask_or_other(lo, hi).unwrap()
        })
        .collect();
    assert_eq!(selects.len(), 2);
    assert_ne!(selects[0], selects[1]);
    emit_cs(PAIRS_SHARING_A_LOW_DWORD, true, 64, false).unwrap();

    // 2. A Wave64 compare pair `s[10:11]` used in both `v_cndmask_b32` and `v_add_co_ci_u32`
    //    still translates when `s11` is later overwritten and re-paired (`0f2e7d54`, `2e847f25`).
    let cmp_repaired_unused = [
        0xD4C4_000A,
        0x0002_00A8, // v_cmp_gt_u32_e64 s[10:11], 40, v0
        0xD501_0001,
        0x0029_1480, // v_cndmask_b32_e64 v1, 0, 10, s[10:11]
        0xD528_0C02,
        0x002A_0280, // v_add_co_ci_u32 v2, s[12:13], 0, v1, s[10:11]
        0xBE8B_0380, // s_mov_b32 s11, 0 (re-pairs s10 with a new high dword)
        0x870E_7E0A, // s_and_b64 s[14:15], s[10:11], exec (makes s10 ambiguous in st.masks)
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        0x0002_0203, // global_store_dword v3, v2, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    emit_cs(&cmp_repaired_unused, true, 64, false).unwrap();

    // 3. Reading the re-paired `(s10, new_s11)` (`Atom::Split(s10)` on an ambiguous low dword) in
    //    `v_cndmask_b32` stays refused so lowering cannot borrow `v_cmp`'s high dword via `pair_high`.
    let cmp_repaired_selected = [
        0xD4C4_000A,
        0x0002_00A8, // v_cmp_gt_u32_e64 s[10:11], 40, v0
        0xD501_0001,
        0x0029_1480, // v_cndmask_b32_e64 v1, 0, 10, s[10:11]
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xD501_0002,
        0x0029_0280, // v_cndmask_b32_e64 v2, 0, 1, s[10:11] (re-paired Atom::Opaque)
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        0x0002_0103, // global_store_dword v3, v1, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    let err = emit_cs(&cmp_repaired_selected, true, 64, false)
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(err.contains("untracked mask"), "{err}");
}

/// [`LOCKSTEP_READLANE`] with EXEC set, in the branch, to `s_bitreplicate_b64_b32` of a constant
/// (bit `i` to bits `2i` and `2i + 1`: 0xff00ff00 is the upper sixteen lanes of each half, as the
/// world's 64-lane prefix sums select them) before a store. In lockstep the store's guard is that
/// EXEC's number, the constant on the console's lanes; it was refused as "a lane mask holding
/// lanes elsewhere read as data: written by a scalar instruction of the other width" (the
/// instruction's name ends in `_b32`).
const LOCKSTEP_REPLICATED_EXEC: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A06_00FF,
    0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
    0xBF88_0007, // s_cbranch_execz 7
    0xD760_0006,
    0x0001_4703, // v_readlane_b32 s6, v3, 35
    0xBEFE_3BFF,
    0xFF00_FF00, // s_bitreplicate_b64_b32 exec, 0xff00ff00
    0x7E04_0206, // v_mov_b32 v2, s6
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_replicated_constant_exec_guards_by_its_constant_in_lockstep() {
    if let Err(e) = emit_wave64_cs(LOCKSTEP_REPLICATED_EXEC, 64, false) {
        panic!("{e}");
    }
}

/// [`SWAPPED_COPIES`] with `s21` set to 8 before the branch: the edges bring 8 and 7, so what the
/// register holds after the join depends on the path the wave ran last. The fast path, where each
/// lane takes its own edge, refuses it; lockstep runs the wave's one path and translates it.
#[test]
fn a_join_of_copies_of_two_values_is_refused_on_the_fast_path_and_runs_in_lockstep() {
    let w: Vec<u32> =
        SWAPPED_COPIES.iter().map(|&x| if x == 0xBE95_0314 { 0xBE95_0388 } else { x }).collect();
    assert_ne!(w, SWAPPED_COPIES);
    let err = emit_cs_by(&w, false, 32, false, true).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("a lane mask read as data"), "{err:?}");
    if let Err(e) = emit_cs(&w, false, 32, false) {
        panic!("{e}");
    }
}

/// [`SKIP`] with the skip written as `s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1` and the region
/// entered by lanes 32 and up: in a wave64 program that compare sees only EXEC's low half, so the
/// high lanes reach the join with the data and it stays refused.
#[test]
fn a_wave64_skip_on_exec_lo_alone_does_not_make_an_edge_unneeded() {
    let mut w = Vec::new();
    for &x in SKIP {
        match x {
            0x7D88_00A8 => w.push(0x7D86_00A0), // v_cmp_le_u32 vcc, 32, v0
            0xBF88_0005 => w.extend([0xBF06_807E, 0xBF85_0005]), // s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1
            _ => w.push(x),
        }
    }
    let err = emit_wave64_cs(&w, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("data whose high dword is not known"), "{err:?}");
}

/// [`SKIP`] with a second EXEC skip inside the region: the join `s[10:11]` reaches is not read in
/// its own block (J1) but relayed unchanged, by one unconditional jump, into the next block's phi
/// (J2) and read there only ANDed with EXEC. The outer skip (to J2) brings an empty EXEC there.
const RELAY: &[u32] = &[
    0xD4C4_000A,
    0x0202_0090, // v_cmp_gt_u32 s[10:11], 16, v0
    0xBE8A_0385, // s_mov_b32 s10, 5 (data; s11 keeps the mask's high dword)
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A06_00FF,
    0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
    0xBF88_0008, // s_cbranch_execz J2 (the outer skip)
    0x7DA8_0004, // v_cmpx_gt_u32 s4, v0
    0xBF88_0005, // s_cbranch_execz J1 (the inner skip)
    0xD760_0008,
    0x0201_4703, // v_readlane_b32 s8, v3, 35 (refused on the fast path: lockstep)
    0x7E04_0208, // v_mov_b32 v2, s8
    0xD4C4_000A,
    0x0202_0088, // v_cmp_gt_u32 s[10:11], 8, v0 (a mask on this path only)
    0xBE89_0380, // J1: s_mov_b32 s9, 0 (the join is not read here, only relayed on)
    0x878C_7E0A, // J2: s_and_b64 s[12:13], s[10:11], exec
    0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
    0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
    0x4A04_0487, // v_add_nc_u32 v2, 7, v2
    0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
    0xDC70_8000,
    0x0002_0201, // global_store_dword v1, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

/// A join read only by an AND with EXEC in the block after an unconditional jump (`RELAY`): on the
/// edge the outer skip takes, that EXEC is empty, so the relayed value is not needed there either.
#[test]
fn a_join_relayed_by_a_jump_and_read_only_with_exec_needs_nothing_from_an_exec_skip() {
    if let Err(e) = emit_wave64_cs(RELAY, 64, false) {
        panic!("{e}");
    }
}

/// [`RELAY`] with J1 making EXEC `s_mov_b64 exec, s[6:7]`: the relay block now writes EXEC, so the
/// EXEC J2 reads is not the one the skip found empty and the data is needed: still refused.
#[test]
fn a_relay_block_that_rewrites_exec_still_needs_the_data() {
    let w: Vec<u32> = RELAY.iter().map(|&x| if x == 0xBE89_0380 { 0xBEFE_0406 } else { x }).collect();
    assert_ne!(w, RELAY);
    let err = emit_wave64_cs(&w, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("lane-mask join") && err.contains("0x44"), "{err:?}");
}

/// [`RELAY`] with the inner skip written as `s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1`: in wave64
/// that sees only half of EXEC, so the edge is not proved empty and stays refused.
#[test]
fn a_wave64_relay_skip_on_exec_lo_alone_does_not_make_an_edge_unneeded() {
    let mut w = Vec::new();
    for &x in RELAY {
        match x {
            0xBF88_0005 => w.extend([0xBF06_807E, 0xBF85_0005]), // s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1 J1
            0xBF88_0008 => w.push(0xBF88_0009), // the outer branch, one word further
            _ => w.push(x),
        }
    }
    let err = emit_wave64_cs(&w, 64, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("lane-mask join") && err.contains("0x48"), "{err:?}");
}

#[test]
fn a_saved_exec_mask_joined_with_data_names_the_host_lanes_case() {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE88_3C6A, // s_and_saveexec_b32 s8, vcc_lo
        0xBF88_0002, // s_cbranch_execz +2
        0xD4C4_0006,
        0x0002_0088, // v_cmp_gt_u32 s6, 8, v0
        0xBEFE_0308, // s_mov_b32 exec_lo, s8
        0xD501_0003,
        0x0019_0280, // v_cndmask_b32 v3, 0, 1, s6
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    // The saved EXEC instead of the compare: every lane, so the skipping
    // lanes' bit would be 1 on the console.
    words[10..12].copy_from_slice(&[0xBE86_0308, 0xBF80_0000]); // s_mov_b32 s6, s8; s_nop 0
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 16),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 1, threads: [32, 1, 1] }),
        code: bytes_of(&words),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io");
    let r = lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        mesh_fit: Default::default(),
        bvh_no_hit: false,
        builder_fenced: false,
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
    });
    let Err(ShaderError::Unsupported { what, .. }) = r else {
        panic!("a saved-EXEC mask joined with data translated");
    };
    assert!(
        what == "a lane-mask join of an untracked mask: data, on the host's lanes",
        "{what}"
    );
}

/// Build a wave32 compute shader that constructs a buffer descriptor around an appended constant
/// table via `s_getpc_b64`, performs a `buffer_load_*` (`op`: 8=ubyte, 9=sbyte, 10=ushort,
/// 11=sshort, 12=dword, 13=dwordx2, 14=dwordx3, 15=dwordx4; `flags`: bit 12 = offen, bit 13 =
/// idxen, bits 0..11 = immediate byte offset; `soffset`: scalar offset code, e.g. `0x80` for 0 or
/// `1` for `s1`), and writes the first loaded dword to `s[2:3]`.
fn code_table_buffer_words(
    op: u32,
    flags: u32,
    soffset: u32,
    stride: u32,
    records: u32,
    control: u32,
    swizzle_bits: u32,
) -> Vec<u32> {
    let hi_bits = (stride << 16) | (swizzle_bits << 30);
    let mut w = vec![
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xBE84_1F00, // s_getpc_b64 s[4:5] (returns byte offset 8)
        0x8004_FF04,
        0,           // s_add_u32 s4, s4, <table_offset> (patched below)
        0x8205_8005, // s_addc_u32 s5, s5, 0
        0x8805_FF05,
        hi_bits,     // s_or_b32 s5, s5, hi_bits (stride / swizzle)
        0xBE86_03FF,
        records,     // s_mov_b32 s6, records
        0xBE87_03FF,
        control,     // s_mov_b32 s7, control
        0x7E04_0200, // v_mov_b32 v2, s0 (index or voffset)
        0x7E06_0201, // v_mov_b32 v3, s1 (voffset when idxen+offen)
        0xE000_0000 | (op << 18) | flags,
        (soffset << 24) | 0x0001_0402, // buffer_load_* v4.., v2[..], s[4:7], soffset
        0xDC70_8000,
        0x0002_0401, // global_store_dword v1, v4, s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    w[3] = (w.len() * 4 - 8) as u32;
    w.extend([0x8433_2211, 0x8877_6695, 0xCCBB_AA99, 0xFFEE_DDCC]);
    w
}

#[test]
fn code_table_buffer_subword_and_indexed_loads_lower_across_oob_modes() {
    // All subword (ubyte, sbyte, ushort, sshort) and dword (x1..x4) loads, both unindexed
    // (offen) and indexed (idxen / idxen+offen), across all four RDNA2 OOB_SELECT modes.
    for op in 8..=15 {
        for bounds in 0..4u32 {
            let control = 0x0101_6FAC | (bounds << 28);
            // Unindexed offen (stride = 0, raw byte count = 16).
            let raw = code_table_buffer_words(op, 0x1000, 0x80, 0, 16, control, 0);
            if let Err(e) = emit_cs(&raw, false, 32, false) {
                panic!("raw op={op} bounds={bounds}: {e}");
            }
            // Indexed idxen only (stride = 4, 4 records).
            let idx = code_table_buffer_words(op, 0x2000, 0x80, 4, 4, control, 0);
            if let Err(e) = emit_cs(&idx, false, 32, false) {
                panic!("idxen op={op} bounds={bounds}: {e}");
            }
            // Indexed idxen + offen with non-zero scalar offset (s4) and immediate offset 2.
            let both = code_table_buffer_words(op, 0x3002, 4, 8, 2, control, 0);
            if let Err(e) = emit_cs(&both, false, 32, false) {
                panic!("idxen+offen op={op} bounds={bounds}: {e}");
            }
        }
    }
    // Empty descriptor (`records = 0`), static-only immediate offset past/at end, and `idxen`
    // with `stride = 0` all lower cleanly.
    for (op, flags, stride, records, control) in [
        (10, 0x1000, 0, 0, 0x3101_6FAC),  // ushort, records = 0
        (12, 0x100C, 0, 16, 0x3101_6FAC), // dword, immediate = 12, records = 16 (last valid)
        (12, 0x1010, 0, 16, 0x3101_6FAC), // dword, immediate = 16, records = 16 (statically OOB)
        (15, 0x1000, 0, 12, 0x3101_6FAC), // dwordx4, records = 12 (4th dword statically OOB)
        (11, 0x0003, 0, 16, 0x3101_6FAC), // sshort, static unaligned offset 3 straddling dwords
        (12, 0x2000, 0, 4, 0x1101_6FAC),  // dword, idxen with stride = 0, OOB_SELECT = 1
    ] {
        let w = code_table_buffer_words(op, flags, 0x80, stride, records, control, 0);
        if let Err(e) = emit_cs(&w, false, 32, false) {
            panic!("edge case op={op} flags={flags:#x} records={records}: {e}");
        }
    }
}

#[test]
fn code_table_buffer_raw_range_check_counts_soffset() {
    let sfi0_flags = |dxil: &[u8]| -> u64 {
        let container = Container::parse(dxil).expect("valid DXIL container");
        let part = container.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(part.data.try_into().expect("8-byte SFI0"))
    };
    const SFI0_INT64: u64 = 0x8000;

    // SOFFSET-only raw load (no offen, no idxen, soffset = s0, records = 16): OOB_SELECT 3 must
    // emit a 32-bit range check on SOFFSET (differs from OOB_SELECT 2 which disables checks), and
    // does not need 64-bit widening.
    let so_oob2 = emit_cs(
        &code_table_buffer_words(12, 0x0000, 0, 0, 16, 0x2101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("soffset-only OOB_SELECT 2");
    let so_oob3 = emit_cs(
        &code_table_buffer_words(12, 0x0000, 0, 0, 16, 0x3101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("soffset-only OOB_SELECT 3");
    assert_ne!(so_oob3.dxil, so_oob2.dxil, "OOB_SELECT 3 must range-check SOFFSET");
    assert!(so_oob3.dxil.len() > so_oob2.dxil.len());
    assert_eq!(sfi0_flags(&so_oob3.dxil) & SFI0_INT64, 0, "single dynamic term stays 32-bit");

    // offen + non-zero SOFFSET (voffset = s0, soffset = s1, records = 16): OOB_SELECT 3 widens
    // `voffset + soffset` to 64-bit so u32 wraparound cannot bypass the bound, whereas offen-only
    // (soffset = 0) stays 32-bit.
    let vo_only = emit_cs(
        &code_table_buffer_words(12, 0x1000, 0x80, 0, 16, 0x3101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("offen-only OOB_SELECT 3");
    let vo_and_so_oob2 = emit_cs(
        &code_table_buffer_words(12, 0x1000, 1, 0, 16, 0x2101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("offen+soffset OOB_SELECT 2");
    let vo_and_so_oob3 = emit_cs(
        &code_table_buffer_words(12, 0x1000, 1, 0, 16, 0x3101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("offen+soffset OOB_SELECT 3");
    assert_eq!(sfi0_flags(&vo_only.dxil) & SFI0_INT64, 0, "offen-only stays 32-bit");
    assert_eq!(sfi0_flags(&vo_and_so_oob2.dxil) & SFI0_INT64, 0, "OOB_SELECT 2 needs no INT64");
    assert_ne!(
        sfi0_flags(&vo_and_so_oob3.dxil) & SFI0_INT64,
        0,
        "offen + soffset widens range check to i64"
    );
    assert_ne!(vo_and_so_oob3.dxil, vo_and_so_oob2.dxil);

    // Inline constant SOFFSET = 8 (0x88) with offen + 16-byte table lowers cleanly as well.
    let inline_so = emit_cs(
        &code_table_buffer_words(12, 0x1000, 0x88, 0, 16, 0x3101_6FAC, 0),
        false,
        32,
        false,
    )
    .expect("offen + inline SOFFSET 8");
    Container::parse(&inline_so.dxil).expect("valid DXIL container");
}

#[test]
fn code_table_buffer_rejects_swizzled_add_tid_non_buffer_and_stores() {
    // Swizzled dword 1 (bit 30 set).
    let swizzled = code_table_buffer_words(12, 0x1000, 0x80, 0, 16, 0x3101_6FAC, 1);
    let err = emit_cs(&swizzled, false, 32, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("swizzling, ADD_TID or a non-buffer type"), "{err:?}");

    // ADD_TID_ENABLE (bit 23) set in control word.
    let add_tid = code_table_buffer_words(12, 0x1000, 0x80, 0, 16, 0x3181_6FAC, 0);
    let err = emit_cs(&add_tid, false, 32, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("swizzling, ADD_TID or a non-buffer type"), "{err:?}");

    // Non-buffer TYPE (bits 30-31 non-zero) in control word.
    let non_buf = code_table_buffer_words(12, 0x1000, 0x80, 0, 16, 0x7101_6FAC, 0);
    let err = emit_cs(&non_buf, false, 32, false).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("swizzling, ADD_TID or a non-buffer type"), "{err:?}");

    // buffer_store_dword (op 0x1C) and buffer_load_format_x (op 0) stay refused.
    for op in [0x1C, 0x00] {
        let w = code_table_buffer_words(op, 0x1000, 0x80, 0, 16, 0x3101_6FAC, 0);
        let err = emit_cs(&w, false, 32, false).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            err.contains(
                "an access other than a load through a descriptor built around a table in the code"
            ),
            "op={op:#x}: {err:?}"
        );
    }
}

/// Data passed through a lane mask's register by swaps of three `s_xor_b32`, as the console
/// compiler shuffles SGPRs: a mask (`s21`) and dword 7 of an eight-dword load of a buffer's
/// descriptor (`s19`, a dword outside the descriptor: no host value) trade registers, then data
/// (`s20`) and another mask (`s22`), then `s22` and `s19`, so `s19` ends with the data, read as
/// data. The swaps' last XORs are copies, but the structure took any XOR with a mask for a mask,
/// so the copy of the data in `s22`, and its copy in `s19`, were lane masks whose number was
/// worked out through the XORs, the descriptor dword among them: refused, naming that dword
/// (three world lighting programs, there through a join, as "a descriptor read only as data").
/// The fast path still refuses it (the per-lane form keeps such copies masks): without the
/// 32-lane host option, lockstep's condition, it stays refused. The value: the wave64 paired form
/// below, which the test executor runs.
#[test]
fn data_swapped_through_a_mask_register_comes_back_as_data() {
    use crate::native::tests::{fspx, fspx_resource};
    let code = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xF40C_0302,
        0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20 (the buffer is s[12:15])
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_1000,
        0x8003_0100, // buffer_load_dword v1, v0, s[12:15], 0 offen
        0xD4C4_0015,
        0x0002_0090, // v_cmp_gt_u32 s21, 16, v0
        0xD4C4_0016,
        0x0002_0088, // v_cmp_gt_u32 s22, 8, v0
        0x7E28_0500, // v_readfirstlane_b32 s20, v0 (the data)
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0x8913_1513, // s_xor_b32 s19, s19, s21
        0x8915_1513, // s_xor_b32 s21, s19, s21 (s21: the load's dword 7)
        0x8913_1513, // s_xor_b32 s19, s19, s21 (s19: the first mask)
        0x8916_1416, // s_xor_b32 s22, s22, s20
        0x8914_1416, // s_xor_b32 s20, s22, s20 (s20: the second mask)
        0x8916_1416, // s_xor_b32 s22, s22, s20 (s22: the data)
        0x8916_1316, // s_xor_b32 s22, s22, s19
        0x8913_1316, // s_xor_b32 s19, s22, s19 (s19: the data)
        0x8916_1316, // s_xor_b32 s22, s22, s19 (s22: the first mask)
        0x7E04_0213, // v_mov_b32 v2, s19
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
        0xBF81_0000, // s_endpgm
    ];
    // A raw UAV at table dword 0, the buffer read at dword 8.
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0), fspx_resource(0, 3, 8, 0, 4, 0)];
    let part = fspx(&bytes_of(&code), 5 << 1, [32, 1, 1], true, &resources);
    let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    // Without the native host's 32-lane option a refused 32-lane program does not run in lockstep.
    let fast = translate_with(&container, Options::default()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(fast.contains("a dword outside the descriptor"), "{fast:?}");
    let made = translate_with(&container, Options { wave32_host: true, ..Options::default() });
    assert!(made.is_ok(), "{:?}", made.err());
}

/// [`data_swapped_through_a_mask_register_comes_back_as_data`] in a wave64 program, swapped by
/// `s_xor_b64` (dwords 6 and 7 of an eight-dword load of the output buffer's descriptor through two
/// masks' registers), run in lockstep's paired form by the test executor: every lane stores the
/// data, 1000 plus the first lane's thread id (`v5`, read by `v_readfirstlane_b32`) plus the 5 of
/// its high dword: 1005 in the first console wave, 1069 in the second. Before,
/// refused for the descriptor dword the copies' numbers were worked out through.
#[test]
fn data_swapped_through_mask_registers_holds_the_data_in_paired_lockstep() {
    let body = [
        0xF40C_0301,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[2:3], 0 (s[18:19] outside the descriptor)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD4C4_0016,
        0x0002_0090, // v_cmp_gt_u32 s[22:23], 16, v0
        0xD4C4_0018,
        0x0002_0088, // v_cmp_gt_u32 s[24:25], 8, v0
        0x4A0A_00FF,
        0x0000_03E8, // v_add_nc_u32 v5, 1000, v0
        0x7E28_0505, // v_readfirstlane_b32 s20, v5
        0xBE95_0385, // s_mov_b32 s21, 5 (s[20:21]: the data)
        0x3608_00BF, // v_and_b32 v4, 63, v0 (the lane in its console wave)
        0x7D88_0894, // v_cmp_gt_u32 vcc, 20, v4
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0x8992_1612, // s_xor_b64 s[18:19], s[18:19], s[22:23]
        0x8996_1612, // s_xor_b64 s[22:23], s[18:19], s[22:23]
        0x8992_1612, // s_xor_b64 s[18:19], s[18:19], s[22:23] (s[18:19]: the first mask)
        0x8998_1418, // s_xor_b64 s[24:25], s[24:25], s[20:21]
        0x8994_1418, // s_xor_b64 s[20:21], s[24:25], s[20:21]
        0x8998_1418, // s_xor_b64 s[24:25], s[24:25], s[20:21] (s[24:25]: the data)
        0x8998_1218, // s_xor_b64 s[24:25], s[24:25], s[18:19]
        0x8992_1218, // s_xor_b64 s[18:19], s[24:25], s[18:19] (s[18:19]: the data)
        0x8998_1218, // s_xor_b64 s[24:25], s[24:25], s[18:19]
        0x7E04_0212, // v_mov_b32 v2, s18
        0x4A04_0413, // v_add_nc_u32 v2, s19, v2
    ];
    let options = Options { wave32_host: true, paired_waves: true, ..Default::default() };
    let l = super::console_tests::lower_body_options(&body, 128, 0, options).unwrap();
    for reverse in [false, true] {
        let got = l.values.as_ref().unwrap().run_paired(64, reverse);
        // Each console wave's first lane: thread 0, then thread 64; lanes 20 and up store nothing.
        for (id, &x) in got.output.iter().enumerate() {
            let want = if id % 64 < 20 { 1005 + id as u32 / 64 * 64 } else { 0xcccc_cccc };
            assert_eq!(x, want, "thread {id}, reverse {reverse}");
        }
    }
}

/// [`structure`]'s `a_swap_copy_of_a_loop_join_stays_a_mask_in_lockstep` in a wave64 program run
/// in lockstep's paired form: `s[12:13]`, a swap's copy of `s[10:11]` joined at the loop header
/// (0 before the loop, the compare of the lanes below 16 round the back edge), is that compare
/// after the loop's four trips, and EXEC from it keeps the lanes below 16 of each console wave.
/// The value only: it is the same with the copy taken for data (lockstep gives a join the number
/// its edge brought, here the compare's ballot), so this passes without `loop_judged` too.
#[test]
fn a_swap_copy_of_a_loop_join_is_the_mask_the_back_edge_brings_in_paired_lockstep() {
    let body = [
        0xBE8A_0480, // s_mov_b64 s[10:11], 0
        0xBE8E_0380, // s_mov_b32 s14, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x3608_00BF, // v_and_b32 v4, 63, v0 (the lane in its console wave)
        0xD4C4_000C,
        0x0002_0890, // LOOP: v_cmp_gt_u32 s[12:13], 16, v4
        0x898A_0C0A, // s_xor_b64 s[10:11], s[10:11], s[12:13]
        0x898C_0C0A, // s_xor_b64 s[12:13], s[10:11], s[12:13] (s[12:13]: the join of s[10:11])
        0x898A_0C0A, // s_xor_b64 s[10:11], s[10:11], s[12:13] (s[10:11]: the compare)
        0x800E_810E, // s_add_u32 s14, s14, 1
        0xBF0A_840E, // s_cmp_lt_u32 s14, 4
        0xBF85_FFF8, // s_cbranch_scc1 LOOP
        0xBE90_240C, // s_and_saveexec_b64 s[16:17], s[12:13]
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0410, // s_mov_b64 exec, s[16:17]
    ];
    let options = Options { wave32_host: true, paired_waves: true, ..Default::default() };
    let l = super::console_tests::lower_body_options(&body, 128, 0, options).unwrap();
    for reverse in [false, true] {
        let got = l.values.as_ref().unwrap().run_paired(64, reverse);
        for (id, &x) in got.output.iter().enumerate() {
            assert_eq!(x, u32::from(id % 64 < 16), "thread {id}, reverse {reverse}");
        }
    }
}

/// An `Reg::Scc` phi joining a lazy mask-op SCC (`s_and_saveexec_b32` / `s_and_b32`) with a
/// scalar compare (`s_cmp_eq_u32`):
/// 1. Across a divergent `s_cbranch_execz` skip, per-lane control flow must NOT resolve the
///    `mask_scc` edge (each lane would see a different edge's SCC); lockstep (`wave32_host: true`)
///    makes the branch wave-uniform and resolves the `mask_scc` edge at its defining block.
/// 2. Across a truly wave-uniform `s_cbranch_scc1`, even the fast per-lane path resolves the
///    `mask_scc` edge cleanly.
#[test]
fn scc_phi_resolves_lazy_mask_scc_only_at_uniform_joins() {
    use crate::native::tests::{fspx, fspx_resource};

    // 1. Wave32 compute: `s_and_saveexec_b32` + `s_cbranch_execz` joins with `s_cmp_eq_u32` into
    // `PHI Scc -> s_cbranch_scc1`. Per-lane control flow must refuse the divergent SCC join so it
    // falls back to lockstep (where the branch is wave-uniform).
    let divergent_code = [
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_008A, // v_cmp_gt_u32 vcc_lo, 10, v0
        0xBE87_3C6A, // s_and_saveexec_b32 s7, vcc_lo (writes lazy mask_scc)
        0xBF88_0002, // s_cbranch_execz join (+2 dwords)
        0x7E04_028A, // v_mov_b32 v2, 10
        0xBF06_8004, // s_cmp_eq_u32 s4, 0 (writes plain Val::Bit SCC)
        // join:
        0xBEFE_0307, // s_mov_b32 exec_lo, s7
        0xBF85_0001, // s_cbranch_scc1 after (+1 dword; reads PHI Scc)
        0x4A04_04B2, // v_add_nc_u32 v2, 50, v2
        // after:
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let resources = [fspx_resource(3, 3, 0, 0, 4, 0)];
    let part = fspx(&bytes_of(&divergent_code), 5 << 1, [32, 1, 1], true, &resources);
    let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
    // Fast per-lane path only (`wave32_host: false`): divergent join stays refused (never miscompiled).
    let fast_err = translate_with(&container, Options::default()).unwrap_err().to_string();
    assert!(fast_err.contains("a lane mask read as data"), "{fast_err}");
    // Lockstep (`wave32_host: true`): wave-uniform join resolves the `mask_scc` phi edge.
    let lockstep = translate_with(
        &container,
        Options { wave32_host: true, ..Options::default() },
    );
    assert!(lockstep.is_ok(), "{:?}", lockstep.err());

    // 2. Truly uniform `s_cbranch_scc1` joining `s_and_b32` mask SCC with `s_cmp_eq_u32` SCC:
    // translates even on the fast per-lane path (`wave32_host: false`).
    let uniform_code = [
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_008A, // v_cmp_gt_u32 vcc_lo, 10, v0
        0xBF06_8004, // s_cmp_eq_u32 s4, 0 (uniform branch)
        0xBF85_0002, // s_cbranch_scc1 arm_b (+2 dwords)
        0x8706_7E6A, // s_and_b32 s6, vcc_lo, exec_lo (lazy mask_scc)
        0xBF82_0001, // s_branch join (+1 dword)
        // arm_b:
        0xBF06_8104, // s_cmp_eq_u32 s4, 1 (plain Val::Bit SCC)
        // join:
        0xBF85_0001, // s_cbranch_scc1 after (+1 dword; reads PHI Scc)
        0x4A04_04B2, // v_add_nc_u32 v2, 50, v2
        // after:
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let upart = fspx(&bytes_of(&uniform_code), 5 << 1, [32, 1, 1], true, &resources);
    let ucontainer = crate::dxbc::build(&[(FourCC::ACCC, &upart)]);
    let fast_ok = translate_with(&ucontainer, Options::default());
    assert!(fast_ok.is_ok(), "{:?}", fast_ok.err());
}

/// The title's mesh programs `2a3a85a9ac995a85` and `ba47036981c5c8eb` (#11): metadata records
/// for three tables (user data 8 to 10), a root SRV (11 and 12) and b500 (13), nothing at 14, and
/// a waterfall over the resource heap in user data 15 (s23) with the high dword the carry
/// (`resource::tests::mesh_heap_waterfall`). Their root signature gives b500 two dwords and is
/// flagged `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`, so the heap follows the parameters at 15
/// (`native::graphics_heaps`) and the program translates. It stays "a descriptor outside the
/// heaps" without a root signature, without the flag, and for a twin whose base is user data 14,
/// which that root signature makes b500's second dword. With a one-dword b500 (the G-buffer
/// programs' root signature, `6727d4b9c8c84c2f`), the heap is at 14, and that twin translates:
/// the guesses that widen root constants (`expand_constants`, up to a heap) leave b500 one dword,
/// clear of the placed heap.
#[test]
fn a_mesh_waterfall_over_the_heap_the_root_signature_places_translates() {
    use crate::native::tests::rts0;
    let rec = |kind: u8, root: u8, user_data: u8, slot: u8| {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4] = kind;
        r[5] = root;
        r[20..23].copy_from_slice(&[4, user_data, slot]);
        r
    };
    let mut meta = vec![0u8; 0x10];
    meta[12] = 0x40;
    for r in [rec(0, 3, 8, 0), rec(0, 3, 9, 1), rec(2, 3, 10, 2), rec(0, 1, 11, 3), rec(2, 0, 13, 4)] {
        meta.extend(r);
    }
    let mut end = [0u8; 32];
    end[0] = 0x43;
    meta.extend(end);
    let root = |b500: u32, flags: u32| {
        let mut root = rts0(&[(0, 0), (0, 0), (0, 0), (3, 0), (1, b500)]);
        root[20..24].copy_from_slice(&flags.to_le_bytes());
        root
    };
    let translate = |base: u8, root: Option<&[u8]>| {
        let code = bytes_of(&resource::tests::mesh_heap_waterfall(base));
        let c = graphics::container_with_root(HwStage::Vs, &code, &meta, None, None, root).unwrap();
        let options = Options { wave32_host: true, zero_copy_memory: true, ..Options::default() };
        translate_with(&c, options).map_err(|e| e.to_string())
    };
    let shader = translate(23, Some(&root(2, 0x400))).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(shader.stage, HwStage::Ms);
    assert!(shader.heap, "the lanes read the resource heap");
    // Both heaps flagged: the resource heap is still the first after the parameters.
    assert!(translate(23, Some(&root(2, 0xC00))).unwrap_or_else(|e| panic!("{e}")).heap);
    for (base, root) in [
        (23, None),
        (23, Some(root(2, 0))),
        (23, Some(root(2, 0x800))),
        (22, Some(root(2, 0x400))),
        (22, Some(root(2, 0xC00))),
    ] {
        let err = translate(base, root.as_deref()).err().unwrap_or_else(|| panic!("s{base} {root:?} translated"));
        assert!(err.contains("a descriptor outside the heaps"), "s{base}: {err}");
    }
    assert!(translate(22, Some(&root(1, 0x400))).unwrap_or_else(|e| panic!("{e}")).heap);
}

/// A wave64 mesh program (128 threads, two console waves) lowered with the vertex output of
/// `v9` at param 0; user data 0-3 in `s8`-`s11`.
fn lower_ms(code: &[u32], wave32_host: bool) -> Result<Lowered, ShaderError> {
    use crate::native::{MeshIo, VsOutput};
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: vec![root_const(0, 4)],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
            lds_bytes: 0,
        }),
        code: bytes_of(code),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![
            sig_el("SV_Position", 0, 3, 9, 0, Some(0), 4),
            sig_el("TEXCOORD", 0, 0, 9, 0, Some(1), 4),
        ],
        prims: vec![],
        mesh_stride: 32,
        mesh_fit: Default::default(),
        bvh_no_hit: false,
        builder_fenced: false,
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
    })
}

/// The mesh form of [`a_wave64_pixel_relays_a_then_parts_whole_mask_past_an_else_part`]:
/// threads below user data 0 run the then part, which sets `s[20:21]` to every lane; its skip
/// brings data (user data 1 and 2); the else part sets the bits of its threads below user data
/// 3, and its skip relays the first join to the end. A wave whose threads all ran the then part
/// takes that relay, and every one of its lanes must read 1 there (#102).
#[test]
fn a_wave64_mesh_relay_of_a_then_parts_whole_mask_takes_bit_1() {
    let program = [
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0x9004_9203, // s_lshr_b32 s4, s3, 18 (the wave's first thread)
        0xD765_0000,
        0x0200_08C1, // v_mbcnt_lo_u32_b32 v0, -1, s4
        0xD766_0000,
        0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0 (the thread)
        0x7E28_0500, // v_readfirstlane_b32 s20, v0
        0x7E2A_0500, // v_readfirstlane_b32 s21, v0
        0x3602_0081, // v_and_b32 v1, 1, v0
        0x7D88_0008, // v_cmp_gt_u32 vcc, s8, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz ELSE
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1 (the even threads)
        0xBE94_04C1, // s_mov_b64 s[20:21], -1
        0x8AFE_7E06, // ELSE: s_andn2_b64 exec, s[6:7], exec
        0xBF88_0002, // s_cbranch_execz JOIN
        0x7D88_000B, // v_cmp_gt_u32 vcc, s11, v0
        0x8B94_7E6A, // s_orn2_b64 s[20:21], vcc, exec
        0xBEFE_0406, // JOIN: s_mov_b64 exec, s[6:7]
        0x8794_7E14, // s_and_b64 s[20:21], s[20:21], exec
        0xD501_0009,
        0x0051_E480, // v_cndmask_b32 v9, 0, 1.0, s[20:21]
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_020F,
        0x0909_0909, // exp param0 v9, v9, v9, v9
        0xF800_0941,
        0x0000_0000, // exp prim v0, off, off, off done
        0xF800_08CF,
        0x0707_0707, // exp pos0 v7, v7, v7, v7 done
        0xBF81_0000, // s_endpgm
    ];
    for wave32_host in [false, true] {
        let refused = || {
            let err = lower_ms(&program, wave32_host)
                .err()
                .expect("refused")
                .to_string();
            assert!(
                err.contains("data, on the host's lanes"),
                "wave32_host={wave32_host}: {err}"
            );
        };
        refused();
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        refused();
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        let l = lower_ms(&program, wave32_host)
            .unwrap_or_else(|e| panic!("wave32_host={wave32_host}: {e}"));
        let (lo, hi) = (0xA5A5_0F31u32, 0x1234_8CEFu32);
        for (count, below) in [(128, 0), (100, 90), (40, 20), (0, 70), (64, 100)] {
            let run = l.values.as_ref().unwrap().run_with_user_data(
                128,
                &[],
                false,
                &[count, lo, hi, below],
            );
            for thread in 0..128usize {
                let t = thread as u32;
                let bit = u32::from(t < count && t.is_multiple_of(2) || t < below);
                assert_eq!(
                    run.vertices.get(&(1, 0, thread)),
                    Some(&(bit * 1.0f32.to_bits())),
                    "wave32_host={wave32_host}, count {count}, below {below}, thread {thread}"
                );
            }
        }
    }
}

/// The program of [`a_wave64_pixel_relays_a_then_parts_whole_mask_past_an_else_part`] up to
/// its read of the joined mask (into `v1`), with `head` before the if (ending in the compare that
/// sets `vcc`), `then` its then part (after its `v_cmpx`) and `else_` the start of the else part.
fn relay_program(head: &[u32], then: &[u32], else_: &[u32]) -> Vec<u32> {
    let mut code = head.to_vec();
    code.extend([
        0xBE82_246A,                     // s_and_saveexec_b64 s[2:3], vcc
        0xBF88_0001 + then.len() as u32, // s_cbranch_execz ELSE
        0x7C22_0500,                     // v_cmpx_lt_f32 v0, v2
    ]);
    code.extend(then);
    code.extend(else_);
    code.extend([
        0x8AFE_7E02, // ELSE: s_andn2_b64 exec, s[2:3], exec
        0xBF88_0002, // s_cbranch_execz JOIN
        0x7C02_0500, // v_cmp_lt_f32 vcc, v0, v2
        0x8B84_7E6A, // s_orn2_b64 s[4:5], vcc, exec
        0xBEFE_0402, // JOIN: s_mov_b64 exec, s[2:3]
        0x8784_7E04, // s_and_b64 s[4:5], s[4:5], exec
        0xD501_0001,
        0x0011_E480, // v_cndmask_b32 v1, 0, 1.0, s[4:5]
    ]);
    code
}

/// [`relay_program`] as a pixel program, lowered in the retry a host-lanes join asks for
/// (`DEAD_LANES` and `HOST_LANE_JOINS`): the error, if any.
fn relay_in_retry(head: &[u32], then: &[u32], else_: &[u32]) -> Option<String> {
    let mut code = relay_program(head, then, else_);
    code.extend([
        0xF800_180F,
        0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
        0xBF81_0000, // s_endpgm
    ]);
    let _dead = super::Raised::new(&lower::DEAD_LANES);
    let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
    lower_ps(&code, true, vec![], vec![], 0, 0, vec![], false)
        .err()
        .map(|e| e.to_string())
}

/// `s[4:5]` as data, and the if's compare.
const DATA_AND_COMPARE: [u32; 3] = [
    0x7E08_0500, // v_readfirstlane_b32 s4, v0
    0x7E0A_0501, // v_readfirstlane_b32 s5, v1
    0x7C08_0300, // v_cmp_gt_f32 vcc, v0, v1
];

/// The then part ends in a uniform branch (`s_cmp_eq_u32 s4, 0`, `s_cbranch_scc1`) round its
/// last write, so the else part's join has three edges: the skip's data, which no lane that
/// takes the relay brings, and two constants. The same constant on both is that bit; -1 on one
/// and 0 on the other stays refused, as either may be the wave's (#102).
#[test]
fn a_wave64_pixel_relay_takes_a_joined_constant_only_where_every_edge_brings_it() {
    let then = |first: u32| [0xBF06_8004, first, 0xBF85_0001, 0xBE84_04C1];
    let (all, none) = (0xBE84_04C1, 0xBE84_0480); // s_mov_b64 s[4:5], -1 (or 0)
    assert_eq!(relay_in_retry(&DATA_AND_COMPARE, &then(all), &[]), None);
    let err = relay_in_retry(&DATA_AND_COMPARE, &then(none), &[]).expect("refused");
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// The relay's join needs no bit from the skip's edge only where neither dword of the pair is
/// read on it: with the high dword's join also copied out (`s_mov_b32 s6, s5`), that edge is not
/// one the lanes never see, and the join stays refused (#102).
#[test]
fn a_wave64_pixel_relay_skips_an_edge_only_where_both_dwords_are_unneeded() {
    let then = [0xBE84_04C1]; // s_mov_b64 s[4:5], -1
    assert_eq!(relay_in_retry(&DATA_AND_COMPARE, &then, &[]), None);
    let err = relay_in_retry(&DATA_AND_COMPARE, &then, &[0xBE86_0305]).expect("refused");
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// The high dword is joined in an earlier block (an if round `s_mov_b32 s5, -1`), the then part
/// writes only the low one: the relay's two dwords are not one join's, and it stays refused
/// (#102).
#[test]
fn a_wave64_pixel_relay_stays_refused_where_its_high_dword_joins_in_another_block() {
    let head = [
        0x7E08_0500, // v_readfirstlane_b32 s4, v0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x7C02_0500, // v_cmp_lt_f32 vcc, v0, v2
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0xBE85_03C1, // s_mov_b32 s5, -1
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7C08_0300, // v_cmp_gt_f32 vcc, v0, v1
    ];
    let err = relay_in_retry(&head, &[0xBE84_03C1], &[]).expect("refused"); // s_mov_b32 s4, -1
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// An if before the program's own joins `vcc`, which the program's if then takes as its
/// compare: a mask joined in another block on the lanes' paths into the else part's three-edge join: the relay rule takes cases only on masks joined
/// in that block, and the program translates (8efb4233's shape, where the other block's join
/// has fewer edges than this one, #102).
#[test]
fn a_wave64_pixel_relay_takes_no_case_on_a_mask_joined_in_another_block() {
    let head = [
        0x7E08_0500, // v_readfirstlane_b32 s4, v0
        0x7E0A_0501, // v_readfirstlane_b32 s5, v1
        0x7C08_0300, // v_cmp_gt_f32 vcc, v0, v1
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0x7C02_0500, // v_cmp_lt_f32 vcc, v0, v2
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    ];
    // s_cmp_eq_u32 s4, 0; s_mov_b64 s[4:5], -1; s_cbranch_scc1 +1; s_mov_b64 s[4:5], -1
    let then = [0xBF06_8004, 0xBE84_04C1, 0xBF85_0001, 0xBE84_04C1];
    assert_eq!(relay_in_retry(&head, &then, &[]), None);
}

/// The program of [`a_wave64_pixel_relays_a_then_parts_whole_mask_past_an_else_part`] as wave64
/// compute (the bit stored to LDS): the relay of a joined constant is not taken there, and it
/// stays refused in the same retry (#102).
#[test]
fn a_wave64_compute_relay_of_a_joined_constant_stays_refused() {
    use crate::native::ComputeIo;
    let mut code = relay_program(&DATA_AND_COMPARE, &[0xBE84_04C1], &[]);
    code.extend([
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        0xBF81_0000, // s_endpgm
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code: bytes_of(&code),
    };
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let _dead = super::Raised::new(&lower::DEAD_LANES);
    let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
    let err = lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        mesh_fit: Default::default(),
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    })
    .err()
    .expect("refused")
    .to_string();
    assert!(err.contains("data, on the host's lanes"), "{err}");
}

/// A wave32 pixel program in whole-quad mode that discards (`s_wqm_b32` of the live mask and
/// `s_cbranch_execz` to a null export), then discards again inside a region (`v_cmpx`, then
/// `s_andn2` of the live mask by a per-lane compare, `s_cselect_b32 exec_lo, exec_lo, 0` and
/// `s_cbranch_scc0` to the same export), then joins a mask (`s_mov_b32 s4, 0` in a then part)
/// with the data the skip brings, spilled to a VGPR lane that the else part overwrites before any
/// lane of that edge restores it (the world pixel programs 3a8707e6 and c4aed9a5, #102). The first
/// form refuses the join ("on the host's lanes"); the killing form (`structure::killing`) refuses
/// EXEC joined at the export, the second discard's SCC being a number of lanes outside the region.
/// Both refused, the first form's refusal is the one the ladder sees, so the host-lanes retry
/// (`lower::HOST_LANE_JOINS`) runs and translates the first form: the same program as with that
/// retry's switches up from the start. Stays refused, by the join, where the else part restores
/// the spill before writing it.
#[test]
fn a_discarding_pixel_program_both_forms_refuse_takes_the_host_lanes_retry() {
    let program = |else_part: &[u32]| {
        let mut code = vec![
            0xBE8E_037E, // s_mov_b32 s14, exec_lo (the live mask)
            0x7C02_0280, // v_cmp_lt_f32 vcc_lo, 0, v1
            0x8A0E_6A0E, // s_andn2_b32 s14, s14, vcc_lo (a first discard)
            0xBEFE_090E, // s_wqm_b32 exec_lo, s14
            0xBF88_0000, // s_cbranch_execz EXIT (set below)
            0x7C22_0480, // v_cmpx_lt_f32 0, v2
            0xBF88_0005, // s_cbranch_execz JOIN0
            0x7C02_0680, // v_cmp_lt_f32 vcc_lo, 0, v3
            0x8712_7E6A, // s_and_b32 s18, vcc_lo, exec_lo
            0x8A0E_120E, // s_andn2_b32 s14, s14, s18 (the discard)
            0x857E_807E, // s_cselect_b32 exec_lo, exec_lo, 0
            0xBF84_0000, // s_cbranch_scc0 EXIT (set below)
            0xBEFE_090E, // JOIN0: s_wqm_b32 exec_lo, s14
            0x7E08_0500, // v_readfirstlane_b32 s4, v0
            0xBE8A_037E, // s_mov_b32 s10, exec_lo
            0x7C28_0300, // v_cmpx_gt_f32 v0, v1
            0xBF88_0002, // s_cbranch_execz ELSE
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF82_0001, // s_branch JOIN
            0xBF80_0000, // ELSE: s_nop 0
            0xD761_0003,
            0x0201_0004, // JOIN: v_writelane_b32 v3, s4, 0
            0x8A7E_7E0A, // s_andn2_b32 exec_lo, s10, exec_lo
            0xBF88_0000 | (else_part.len() as u32 + 1), // s_cbranch_execz SKIP
        ];
        code.extend(else_part);
        code.extend([
            0xBF82_0002, // s_branch END
            0xD760_000C,
            0x0201_0103, // SKIP: v_readlane_b32 s12, v3, 0
            0xBEFE_030A, // END: s_mov_b32 exec_lo, s10
            0xD501_0001,
            0x0031_E480, // v_cndmask_b32 v1, 0, 1.0, s12
            0xF800_180F,
            0x0101_0101, // exp mrt0 v1, v1, v1, v1 done vm
            0xBF81_0000, // s_endpgm
        ]);
        let exit = code.len() as u32;
        code[4] |= exit - 5;
        code[11] |= exit - 12;
        code.extend([
            0xF800_1890,
            0x0000_0000, // EXIT: exp null off, off, off, off done vm
            0xBF81_0000, // s_endpgm
        ]);
        code
    };
    let writes = [
        0xD401_000C,
        0x0202_0500, // v_cmp_lt_f32 s12, v0, v2
        0xD761_0003,
        0x0201_000C, // v_writelane_b32 v3, s12, 0
    ];
    let restores = [
        0xD760_000C,
        0x0201_0103, // v_readlane_b32 s12, v3, 0
        0xBF80_0000,
        0xBF80_0000, // s_nop 0; s_nop 0
    ];
    let shader = |else_part: &[u32]| {
        translate_with(
            &crate::native::synthetic::pixel(&program(else_part), 0, &[]),
            Options::default(),
        )
    };
    let made = shader(&writes).unwrap_or_else(|e| panic!("{e}"));
    let retried = {
        let _dead = super::Raised::new(&lower::DEAD_LANES);
        let _joins = super::Raised::new(&lower::HOST_LANE_JOINS);
        shader(&writes).unwrap_or_else(|e| panic!("with the retry's switches: {e}"))
    };
    assert!(
        made.dxil == retried.dxil,
        "not the host-lanes retry's program"
    );
    let Err(err) = shader(&restores) else {
        panic!("translated")
    };
    assert!(
        err.to_string().contains("data, on the host's lanes"),
        "{err}"
    );
}

/// Extract PSV0 resource bindings as `(kind, space, lower_reg, upper_reg, dxil_kind)` tuples from
/// an emitted DXIL container.
fn psv_bindings(dxil: &[u8]) -> Vec<(u32, u32, u32, u32, u32)> {
    use crate::dxbc::u32_at;
    let c = Container::parse(dxil).unwrap();
    let psv = c.part(FourCC::PSV0).unwrap().data;
    let info_size = u32_at(psv, 0).unwrap() as usize;
    let count = u32_at(psv, 4 + info_size).unwrap() as usize;
    if count == 0 {
        return Vec::new();
    }
    let rec_size = u32_at(psv, 8 + info_size).unwrap() as usize;
    let base = 12 + info_size;
    (0..count)
        .map(|i| {
            let at = base + i * rec_size;
            (
                u32_at(psv, at).unwrap(),
                u32_at(psv, at + 4).unwrap(),
                u32_at(psv, at + 8).unwrap(),
                u32_at(psv, at + 12).unwrap(),
                u32_at(psv, at + 16).unwrap(),
            )
        })
        .collect()
}

/// Reading sampler dwords 0..3 as data across direct reads, PHI joins, and spill lanes translates
/// via Retry 7 (`t3, space 2` raw SRV loads at the clamped sampler-heap index) when
/// `options.sampler_words == true`, and refuses with `SAMPLER_WORDS[dword]` when `false` (#11).
#[test]
fn sampler_words_retry_translates_phi_joins_and_spill_lanes_via_t3_space2() {
    use crate::native::tests::{fspx, fspx_resource};

    let t3_space2 = (4u32, super::MEMORY_SPACE, super::SAMPLER_WORDS_REG, super::SAMPLER_WORDS_REG, 11u32);
    let with_sw = Options {
        wave32_host: true,
        sampler_words: true,
        ..Default::default()
    };
    let without_sw = Options {
        sampler_words: false,
        ..with_sw
    };

    // 1. PHI data join reading sampler dword 0..3 across a uniform branch.
    let phi_program = |r: u32| {
        let code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0001, // s_cbranch_scc1 JOIN
            0xBE80_031E | (r << 16), // s_mov_b32 s<r>, s30
            0x7E04_0200 | r, // JOIN: v_mov_b32 v2, s<r>
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };

    // 2. Spill lane (`v_writelane_b32` / `v_readlane_b32`) holding sampler dword 0..3 across a branch.
    let spill_program = |r: u32| {
        let code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0005, // s_cbranch_scc1 SPILL
            0xD4C4_001C,
            0x0002_0088, // v_cmp_gt_u32 s28, 8, v0
            0xD761_0003,
            0x0001_001C, // v_writelane_b32 v3, s28, 0
            0xBF82_0002, // s_branch JOIN
            0xD761_0003, // SPILL:
            0x0001_0000 | r, // v_writelane_b32 v3, s<r>, 0
            0xD760_001D, // JOIN:
            0x0001_0103, // v_readlane_b32 s29, v3, 0
            0xD501_0002,
            0x0075_E480, // v_cndmask_b32 v2, 0, 1.0, s29
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };

    for r in 24..28u32 {
        let dword = (r - 24) as usize;
        for (label, container) in [("phi", phi_program(r)), ("spill", spill_program(r))] {
            let ok = translate_with(&container, with_sw)
                .unwrap_or_else(|e| panic!("{label} dword {dword}: {e}"));
            assert!(ok.sampler_words, "{label} dword {dword}: sampler_words must be true");
            let bindings = psv_bindings(&ok.dxil);
            assert!(
                bindings.contains(&t3_space2),
                "{label} dword {dword}: expected t3 space 2 in PSV0, got {bindings:?}"
            );
            let err = translate_with(&container, without_sw).err();
            assert!(
                matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword]),
                "{label} dword {dword}: expected refusal when sampler_words=false, got {err:?}"
            );
        }
    }

    // 3. Execute lowered DXIL in the bitcode interpreter to prove exact byte offset & clamping
    //    to `HEAP_SAMPLERS - 1` (2047):
    //    - static offset 32 (sampler 2) -> reads dword `2 * 4 + dword`
    //    - out-of-bounds static offset 2050 * 16 = 32800 -> clamped to `2047 * 4 + dword`
    //    - dynamic sampler index from user data (`s6 << 4`): in-bounds (5) and OOB (9999 -> 2047)
    let direct_code = |offset: u32, dynamic: bool, r: u32| {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
        ];
        if dynamic {
            code.extend([
                0x8F1E_8406, // s_lshl_b32 s30, s6, 4 (user-data index * 16)
                0xF408_0607,
                (30u32 << 25) | (offset & 0x001F_FFFF), // s_load_dwordx4 s[24:27], s[14:15], s30 offset:...
            ]);
        } else {
            code.extend([
                0xF408_0607,
                0xFA00_0000 | (offset & 0x001F_FFFF), // s_load_dwordx4 s[24:27], s[14:15], offset
            ]);
        }
        code.extend([
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E04_0200 | r, // v_mov_b32 v2, s<r>
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        code
    };

    let lower_direct = |code: Vec<u32>, dynamic: bool| {
        let table = RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        };
        let mut layout = vec![
            table,
            RootParam { root: RootType::SamplerHeap, user_data: 7, slot: 1, ..table },
        ];
        if dynamic {
            layout.push(RootParam { root: RootType::Constants, user_data: 6, slot: 2, ..table });
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout,
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [32, 1, 1] }),
            code: bytes_of(&code),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let _words = super::Raised::new(&lower::SAMPLER_WORDS_LOAD);
        lower::lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            mesh_fit: Default::default(),
            atomic_locks: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: true,
            zero_copy_memory: true,
            volume_uav_range: false,
            view_marks: false,
            rect_list: false,
            copy_params: [0; 32],
            bvh_no_hit: false,
            builder_fenced: false,
        })
        .unwrap()
    };

    // Populate a mock 2048-entry sampler-words table where every dword has a distinct sentinel.
    let mut table = vec![0u32; (super::HEAP_SAMPLERS * 4) as usize];
    for idx in 0..super::HEAP_SAMPLERS {
        for dw in 0..4u32 {
            table[(idx * 4 + dw) as usize] = 0xA000_0000 | (idx << 4) | dw;
        }
    }

    for (label, offset, expected_idx) in [
        ("in-bounds sampler 2", 32u32, 2u32),
        ("clamped OOB sampler 2050", 2050 * 16, super::HEAP_SAMPLERS - 1),
    ] {
        for dword in 0..4u32 {
            let lowered = lower_direct(direct_code(offset, false, 24 + dword), false);
            assert!(lowered.sampler_words, "{label} dword {dword}");
            assert!(psv_bindings(&lowered.dxil).contains(&t3_space2));
            let exec = lowered.values.as_ref().unwrap().run(32, &table, false);
            let expected_slot = (expected_idx * 4 + dword) as usize;
            assert!(
                exec.reads.iter().all(|&r| r == expected_slot) && !exec.reads.is_empty(),
                "{label} dword {dword}: expected reads at dword {expected_slot}, got {:?}",
                &exec.reads[..exec.reads.len().min(4)]
            );
            assert_eq!(exec.output[0], table[expected_slot], "{label} dword {dword}");
        }
    }

    // Dynamic sampler-heap index: in-bounds (5) and OOB (9999 -> clamped to 2047).
    for dword in 0..4u32 {
        let lowered = lower_direct(direct_code(0, true, 24 + dword), true);
        assert!(lowered.sampler_words, "dynamic dword {dword}");
        assert!(psv_bindings(&lowered.dxil).contains(&t3_space2));
        for (raw_idx, expected_idx) in [(5u32, 5u32), (9999u32, super::HEAP_SAMPLERS - 1)] {
            let mut ud = [0u32; 8];
            ud[6] = raw_idx;
            let exec = lowered
                .values
                .as_ref()
                .unwrap()
                .run_with_user_data(32, &table, false, &ud);
            let expected_slot = (expected_idx * 4 + dword) as usize;
            assert_eq!(exec.output[0], table[expected_slot], "dynamic idx {raw_idx} dword {dword}");
        }
    }

    // Dynamic sampler-heap index through full `translate_with` also translates via t3, space 2
    // and refuses when `options.sampler_words == false`.
    for dword in 0..4u32 {
        let mut code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0x8F1E_841E, // s_lshl_b32 s30, s30, 4 (index * 16)
            0xF408_0607,
            30u32 << 25, // s_load_dwordx4 s[24:27], s[14:15], s30
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
            0x7E04_0200 | (24 + dword), // v_mov_b32 v2, s<r>
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let _ = &mut code;
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        let container = crate::dxbc::build(&[(FourCC::ACCC, &part)]);
        let ok = translate_with(&container, with_sw)
            .unwrap_or_else(|e| panic!("dynamic dword {dword}: {e}"));
        assert!(ok.sampler_words);
        assert!(psv_bindings(&ok.dxil).contains(&t3_space2));
        let err = translate_with(&container, without_sw).err();
        assert!(
            matches!(err, Some(ShaderError::Unsupported { what, .. }) if what == lower::SAMPLER_WORDS[dword as usize]),
            "dynamic dword {dword}: {err:?}"
        );
    }
}

/// Shaders that already translate in tries 1..6 (normal sampling and Retry 5 `SAMPLER_SWAPS`)
/// must NOT emit `t3, space 2` and must produce byte-identical DXIL with `sampler_words == true`
/// vs `sampler_words == false` (#11 zero-regression invariant).
#[test]
fn sampler_words_retry_does_not_emit_t3_on_shaders_passing_tries_1_to_6() {
    use crate::native::tests::{fspx, fspx_resource};

    let t3_space2 = (4u32, super::MEMORY_SPACE, super::SAMPLER_WORDS_REG, super::SAMPLER_WORDS_REG, 11u32);
    let with_sw = Options {
        wave32_host: true,
        sampler_words: true,
        ..Default::default()
    };
    let without_sw = Options {
        sampler_words: false,
        ..with_sw
    };

    // Case 1: Try 1 — ordinary SamplerHeap `image_sample_lz` with no data read of sampler dwords.
    let plain = {
        let code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };

    // Case 2: Try 5 (`SAMPLER_SWAPS`) — 3-XOR swap through a sampler's dword.
    let xor = |d: u32, a: u32, b: u32| 0x8900_0000 | (d << 16) | (b << 8) | a;
    let swap = {
        let r = 24u32;
        let code = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (UAV)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0000, // s_load_dwordx4 s[24:27], s[14:15], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x00C4_0400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27]
            0xD4C4_001D,
            0x0002_0088, // v_cmp_gt_u32 s29, 8, v0
            0xD4C4_001F,
            0x0002_0084, // v_cmp_gt_u32 s31, 4, v0
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0006, // s_cbranch_scc1 JOIN
            xor(29, 29, r),
            xor(r, 29, r),
            xor(29, 29, r),
            xor(r, r, 31),
            xor(31, r, 31),
            xor(r, r, 31),
            0x7E04_021F, // JOIN: v_mov_b32 v2, s31
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x0604_0504, // v_add_f32 v2, v4, v2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let part = fspx(
            &bytes_of(&code),
            8 << 1,
            [32, 1, 1],
            true,
            &[fspx_resource(3, 3, 0, 0, 4, 0)],
        );
        crate::dxbc::build(&[(FourCC::ACCC, &part)])
    };

    for (label, container) in [("try1-plain", plain), ("try5-xor-swap", swap)] {
        let a = translate_with(&container, with_sw).unwrap_or_else(|e| panic!("{label}: {e}"));
        let b = translate_with(&container, without_sw).unwrap_or_else(|e| panic!("{label} off: {e}"));
        assert!(!a.sampler_words, "{label}: must not set sampler_words");
        assert!(!psv_bindings(&a.dxil).contains(&t3_space2), "{label}: must not declare t3 space 2");
        assert_eq!(a.dxil, b.dxil, "{label}: DXIL must be byte-identical");
    }
}
