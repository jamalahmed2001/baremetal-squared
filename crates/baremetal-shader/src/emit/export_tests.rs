//! The order of output stores: every component's value is made before the first store of its
//! output, for `storeOutput` (pixel and vertex programs), `storeVertexOutput` and
//! `storePrimitiveOutput` (mesh programs). Apple's Metal Shader Converter gathers the component
//! stores of one output into a vector at the first of them, so a value made between two stores
//! is used before its definition in the library it writes. Hand-assembled programs
//! (`llvm-mc -mcpu=gfx1030` encodings).

use super::container::SigElement;
use super::lower::{self, Lowered, Parts};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use crate::{ShaderError, io, ir, resource, structure};

fn element(name: &str, index: u32, kind: u8, row: u32, cols: u8, half: bool) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half,
    }
}

fn lowered(
    stage: HwStage,
    stage_io: StageIo,
    words: &[u32],
    outputs: Vec<SigElement>,
    prims: Vec<SigElement>,
) -> Result<Lowered, ShaderError> {
    lowered_waves(stage, stage_io, words, outputs, prims, false)
}

fn lowered_waves(
    stage: HwStage,
    stage_io: StageIo,
    words: &[u32],
    outputs: Vec<SigElement>,
    prims: Vec<SigElement>,
    wave64: bool,
) -> Result<Lowered, ShaderError> {
    let native = NativeProgram {
        stage,
        wave64,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: stage_io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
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
        outputs,
        prims,
        mesh_stride: 32,
        mesh_fit: Default::default(),
        atomic_locks: false,
        bvh_no_hit: false,
        builder_fenced: false,
        builder_coherent: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
    })
}

/// The stores named `dx.op.<name>.*`, checked: per block and output element, no stored value is
/// made after the first store. Returns how many stores there are and how many of them store a
/// value an instruction made (a constant has no place to be late at).
fn check(l: &Lowered, name: &str) -> (usize, usize) {
    let prefix = format!("dx.op.{name}.");
    let stores: Vec<_> = l
        .output_stores
        .iter()
        .filter(|s| s.name.starts_with(&prefix))
        .collect();
    let mut made = 0;
    for s in &stores {
        // Arguments after the opcode: the element, its row, the column, the value.
        let (Some(id), _) = s.args[0] else {
            panic!("{name}: an element that is no constant: {s:?}")
        };
        let first = stores
            .iter()
            .filter(|o| o.block == s.block && o.args[0].0 == Some(id))
            .map(|o| o.place)
            .min()
            .expect("its own store");
        if let (_, Some(value)) = s.args[3] {
            made += 1;
            assert!(
                value < first,
                "{name}: element {id}'s value at place {value} is made after its first store at place {first}: {stores:#?}"
            );
        }
    }
    (stores.len(), made)
}

#[test]
fn a_pixel_export_makes_every_value_before_its_first_store() {
    let words = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F,
        0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let io = StageIo::Ps {
        inputs: vec![],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let target = element("SV_Target", 0, 16, 0, 4, false);
    let l = lowered(HwStage::Ps, io, &words, vec![target], vec![]).unwrap();
    // Four channels, each a dword made a float by a cast.
    assert_eq!(check(&l, "storeOutput"), (4, 4));
}

/// An integer colour target (declared uint, `Options::integer_targets`) stores the bits of the
/// float a program made as they are, as an `i32`: a bit-cast, not a conversion. The float target
/// beside it stores floats.
#[test]
fn an_integer_target_stores_the_bits() {
    let words = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E06_02FF, 0x4049_0FDB, // v_mov_b32 v3, pi
        0x0604_0680, // v_add_f32 v2, 0, v3
        0xF800_100F, 0x0000_0000, // exp mrt0 v0, v0, v0, v0 vm
        0xF800_1811, 0x0000_0002, // exp mrt1 v2, off, off, off done vm
        0xBF81_0000, // s_endpgm
    ];
    let io = || StageIo::Ps {
        inputs: vec![],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let float = element("SV_Target", 0, 16, 0, 4, false);
    let uint = SigElement { comp: 5, ..element("SV_Target", 1, 16, 1, 1, false) };
    let l = lowered(HwStage::Ps, io(), &words, vec![float.clone(), uint], vec![]).unwrap();
    let stores = |l: &Lowered| -> Vec<(u32, String)> {
        l.output_stores
            .iter()
            .filter(|s| s.name.starts_with("dx.op.storeOutput."))
            .map(|s| (s.args[0].0.expect("an element constant") as u32, s.name.clone()))
            .collect()
    };
    let f32s = |n: usize| vec![(0u32, "dx.op.storeOutput.f32".to_owned()); n];
    let mut want = f32s(4);
    want.push((1, "dx.op.storeOutput.i32".into()));
    assert_eq!(stores(&l), want);
    // Declared float (no mask), mrt1 stores the float.
    let l = lowered(HwStage::Ps, io(), &words, vec![float.clone(), element("SV_Target", 1, 16, 1, 1, false)], vec![]).unwrap();
    let mut want = f32s(4);
    want.push((1, "dx.op.storeOutput.f32".into()));
    assert_eq!(stores(&l), want);
}

#[test]
fn a_vertex_export_makes_every_value_before_its_first_store() {
    let words = [
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_08CF,
        0x0001_0100, // exp pos0 v0, v1, v1, v0 done
        0xBF81_0000, // s_endpgm
    ];
    let io = StageIo::Vs {
        inputs: vec![],
        outputs: vec![],
    };
    let position = element("SV_Position", 0, 3, 0, 4, false);
    let l = lowered(HwStage::Vs, io, &words, vec![position], vec![]).unwrap();
    assert_eq!(check(&l, "storeOutput"), (4, 4));
}

#[test]
fn a_vertex_id_rect_list_export_makes_every_value_before_its_first_store() {
    let words: [u32; 13] = [
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02F2, // v_mov_b32 v11, 1.0
        0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_0203,
        0x0000_0302, // exp param0 v2, v3, off, off
        0xF800_08CF,
        0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xBF81_0000, // s_endpgm
    ];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    let raw = super::graphics::container(HwStage::Vs, &bytes, &meta).unwrap();
    let c = crate::Container::parse(&raw).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)).unwrap();
    let native = crate::native_programs(dxil.data).unwrap().into_iter().next().unwrap();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), true).unwrap();
    let io = io::raise_graphics(&p, &native, true).unwrap();
    let outputs = super::signature(c.part(crate::FourCC::OSG1).unwrap().data).unwrap();
    let l = lower::lower_graphics(
        &Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs,
            prims: vec![],
            mesh_stride: 0, mesh_fit: Default::default(),
            atomic_locks: false,
        bvh_no_hit: false,
        builder_fenced: false,
        builder_coherent: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: true,
            zero_copy_memory: true,
            volume_uav_range: false,
            view_marks: false,
            rect_list: true,
            copy_params: [0; 32],
        },
        true,
    )
    .unwrap();
    // SV_Position (4) + TEXCOORD0 padded to 4 = 8 stores, all computed before their element's
    // first `storeOutput`.
    assert_eq!(check(&l, "storeOutput"), (8, 8));
}

/// A one-wave triangle mesh program. Each lane exports, as its vertex: the position
/// (two computed floats, which need no cast, then two dwords, which do), parameter 0 (four
/// dwords declared floats) and parameter 2 (four 16-bit values, each converted to a float);
/// and as its primitive: parameter 1 (two dwords declared floats) and the corners.
#[test]
fn a_mesh_export_makes_every_value_before_its_first_store() {
    let words = [
        0xD765_0001u32,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_020F,
        0x0706_0201, // exp param0 v1, v2, v6, v7
        0xF800_0213,
        0x0000_0103, // exp param1 v3, v1, off, off
        0xF800_022F,
        0x0103_0201, // exp param2 v1, v2, v3, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04F6, // v_mul_f32 v4, 4.0, v2
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06F4, // v_mul_f32 v5, 2.0, v3
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E12_02FF,
        0x0020_0400, // v_mov_b32 v9, 0x200400 (corners 0, 1, 2)
        0xF800_0941,
        0x0000_0009, // exp prim v9, off, off, off done
        0xF800_08CF,
        0x0706_0504, // exp pos0 v4, v5, v6, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let output = |row, param, fp16| VsOutput {
        usage: Usage::Generic,
        row,
        param,
        fp16,
        pack2: false,
    };
    let io = StageIo::Ms(MeshIo {
        // Bit 7: a per-primitive output, its row one of the primitive signature.
        outputs: vec![
            output(1, 0, false),
            output(0, 0x81, false),
            output(2, 2, true),
        ],
        clip_cntl: 0,
        threads: 32,
        max_vertices: 32,
        max_primitives: 32,
        topology: 2,
        lds_bytes: 0,
    });
    let outputs = vec![
        element("SV_Position", 0, 3, 0, 4, false),
        element("TEXCOORD", 0, 0, 1, 4, false),
        element("TEXCOORD", 1, 0, 2, 4, true),
    ];
    let prims = vec![element("TEXCOORD", 2, 0, 0, 2, false)];
    let l = lowered(HwStage::Ms, io, &words, outputs, prims).unwrap();
    // Position (two of its values are casts), parameter 0 (four casts), parameter 2 (four
    // conversions); the primitive's two casts.
    assert_eq!(check(&l, "storeVertexOutput"), (12, 12));
    assert_eq!(check(&l, "storePrimitiveOutput"), (2, 2));
    // Mesh stores name the lane's vertex or primitive, taken once for all of them.
    assert!(
        l.output_stores
            .iter()
            .all(|s| s.args.len() == 5 && s.args[4] == l.output_stores[0].args[4])
    );
}

/// A wave64 mesh program of 64 threads whose vertex takes a `v_readfirstlane_b32` of the lane
/// index as its first parameter. Its threads are console lanes, and a 32-lane host wave is half
/// of the console wave: each half reading its own first lane would give lanes 32 to 63 the value
/// of lane 32, not of lane 0. The read goes through the group-shared exchange (between group
/// barriers) instead; a wave32 program, one host wave per console wave, keeps the host's read.
#[test]
fn a_wave64_mesh_programs_first_lane_read_is_its_console_waves() {
    let words = [
        0xD765_0001u32,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E28_0501, // v_readfirstlane_b32 s20, v1
        0x7E0C_0214, // v_mov_b32 v6, s20
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_020F,
        0x0707_0706, // exp param0 v6, v7, v7, v7
        0x7E12_02FF,
        0x0020_0400, // v_mov_b32 v9, 0x200400 (corners 0, 1, 2)
        0xF800_0941,
        0x0000_0009, // exp prim v9, off, off, off done
        0xF800_08CF,
        0x0707_0707, // exp pos0 v7, v7, v7, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let io = |threads| {
        StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads,
            max_vertices: threads,
            max_primitives: threads,
            topology: 2,
            lds_bytes: 0,
        })
    };
    let outputs = || vec![element("SV_Position", 0, 3, 0, 4, false), element("TEXCOORD", 0, 0, 1, 4, false)];
    let wide = lowered_waves(HwStage::Ms, io(64), &words, outputs(), vec![], true).unwrap();
    assert!(wide.exchanges, "the console wave's first lane, through the exchange");
    let narrow = lowered_waves(HwStage::Ms, io(32), &words, outputs(), vec![], false).unwrap();
    assert!(!narrow.exchanges, "one host wave per console wave reads its own");
}

#[test]
fn guarded_post_barrier_lds_first_lane_read_in_wave_divergent_mesh_block_needs_no_wave_op() {
    // Two-wave wave64 mesh epilogue: wave 0 writes a count to LDS[0] and hits a barrier; wave 1
    // hits the barrier, sets `exec` from saved `s[8:9]` (= 1), branches on `s_cbranch_execz`,
    // loads LDS[0] into `v2` under that lane-0 guard, and broadcasts it into `s8` (overwriting
    // the saved EXEC mask) via `v_readfirstlane_b32`.
    // - Without `nonzero_const_exec`, `s_cbranch_execz` skips `v_readfirstlane_b32` on lanes 1..63
    //   and refuses `s8` as "a lane mask read as data".
    // - Without `guarded_uniform`, `v_readfirstlane_b32` in the non-`once` wave-1 block falls back
    //   to `waveReadLaneFirst` (`wave_ops = true`), reading unwritten lane 32 on 32-lane hosts.
    let words = [
        0xBEFE_0481u32, // s_mov_b64 exec, 1
        0xBE88_047E,    // s_mov_b64 s[8:9], exec
        0xBEFE_04C1,    // s_mov_b64 exec, -1
        0xBF06_8003,    // s_cmp_eq_i32 s3, 0 (wave 0 vs wave 1)
        0xBF84_000A,    // s_cbranch_scc0 W1 (+10 dwords)
        0xBEFE_0408,    // W0: s_mov_b64 exec, s[8:9]
        0xBF88_0004,    // s_cbranch_execz W0X (+4 dwords)
        0x7E00_0280,    // v_mov_b32 v0, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD834_0000,
        0x0000_0100,    // ds_write_b32 v0, v1
        0xBEFE_04C1,    // W0X: s_mov_b64 exec, -1
        0xBF8A_0000,    // s_barrier
        0xBE88_0387,    // s_mov_b32 s8, 7
        0xBF82_0007,    // s_branch JOIN (+7 dwords)
        0xBF8A_0000,    // W1: s_barrier
        0xBEFE_0408,    // s_mov_b64 exec, s[8:9]
        0xBF88_0004,    // s_cbranch_execz W1X (+4 dwords)
        0x7E00_0280,    // v_mov_b32 v0, 0
        0xD8D8_0000,
        0x0200_0000,    // ds_read_b32 v2, v0
        0x7E10_0502,    // v_readfirstlane_b32 s8, v2
        0xBEFE_04C1,    // W1X: s_mov_b64 exec, -1
        0x7E0C_0208,    // JOIN: v_mov_b32 v6, s8
        0x7E0E_02F2,    // v_mov_b32 v7, 1.0
        0xF800_020F,
        0x0707_0706,    // exp param0 v6, v7, v7, v7
        0x7E12_02FF,
        0x0020_0400,    // v_mov_b32 v9, 0x200400
        0xF800_0941,
        0x0000_0009,    // exp prim v9, off, off, off done
        0xF800_08CF,
        0x0707_0707,    // exp pos0 v7, v7, v7, v7 done
        0xBF81_0000,    // s_endpgm
    ];
    let io = StageIo::Ms(MeshIo {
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
        lds_bytes: 16,
    });
    let outputs = vec![
        element("SV_Position", 0, 3, 0, 4, false),
        element("TEXCOORD", 0, 0, 1, 4, false),
    ];
    let lowered = lowered_waves(HwStage::Ms, io.clone(), &words, outputs.clone(), vec![], true).unwrap();
    assert!(
        !lowered.wave_ops,
        "post-barrier guarded LDS v_readfirstlane_b32 must lower directly without host waveReadLaneFirst"
    );

    // Without the separating barrier, LDS[0] is written in the same barrier phase as the read,
    // so `lds_read_phase_clean` stays false and `v_readfirstlane_b32` does not assume uniformity.
    let mut no_barrier_words = words;
    for w in &mut no_barrier_words {
        if *w == 0xBF8A_0000 {
            *w = 0xBF80_0000; // s_nop 0
        }
    }
    let unsync = lowered_waves(HwStage::Ms, io, &no_barrier_words, outputs, vec![], true).unwrap();
    assert!(
        unsync.wave_ops,
        "same-phase LDS read must not bypass waveReadLaneFirst"
    );
}

fn lowered_ps(
    words: &[u32],
    inputs: Vec<SigElement>,
    outputs: Vec<SigElement>,
    guessed: bool,
) -> Result<Lowered, ShaderError> {
    use crate::native::{PsInput, RootParam, RootType};
    let ps_inputs = inputs
        .iter()
        .filter(|e| e.kind == 0)
        .map(|e| PsInput {
            usage: Usage::Generic,
            row: e.row.unwrap_or(0) as u8,
            mask: (1 << e.cols) - 1,
            attr: e.index as u8,
            flat: false,
            fp16: e.half,
            pack2: false,
            row2: 0,
        })
        .collect();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Ps {
            inputs: ps_inputs,
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = if guessed {
        resource::track_graphics(&p, &native.layout, native.stage, Some(&st), true)?
    } else {
        resource::track(&p, &native.layout, native.stage, Some(&st))?
    };
    let io = if guessed {
        io::raise_graphics(&p, &native, true)?
    } else {
        io::raise(&p, &native)?
    };
    lower::lower_graphics(
        &Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs,
            outputs,
            prims: vec![],
            mesh_stride: 32, mesh_fit: Default::default(),
            atomic_locks: false,
            bvh_no_hit: false,
            builder_fenced: false,
            builder_coherent: false,
            bias_as_gradients: false,
            narrow_waves: false,
            wave32_host: false,
            zero_copy_memory: false,
            volume_uav_range: false,
            view_marks: false,
            rect_list: false,
            copy_params: [0; 32],
        },
        guessed,
    )
}

#[test]
fn compressed_exports_and_half_ops_follow_known_16bit_halves() {
    let mut attr0 = element("TEXCOORD", 0, 0, 0, 4, true);
    attr0.interp = 2;
    let inputs = || vec![attr0.clone()];

    // v2 gets a first interpolation half, then `v_fma_mixlo_f16` writes only its low half;
    // v0 holds a barycentric, then `v_fma_mixhi_f16` writes only its high half.
    // Every 16-bit and half-selecting operation reads only the known half of each.
    let ops = [
        0xD742_0002u32,
        0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003,
        0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xCC21_0002,
        0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
        0xCC22_0000,
        0x0A01_E103, // v_fma_mixhi_f16 v0, sel_lo(v3), 0.5, 0
        0xCC20_0805,
        0x0A01_E500, // v_fma_mix_f32 v5, sel_hi(v0), 1.0, 0
        0xD711_1004,
        0x0202_0102, // v_pack_b32_f16 v4, v2, v0 op_sel:[0,1,0]
        0xCC10_4004,
        0x0A02_0504, // v_pk_mul_f16 v4, v4, v2 op_sel_hi:[1,0]
        0xD74B_0806,
        0x0201_E500, // v_fma_f16 v6, v0, 1.0, 0 op_sel:[1,0,0,0]
        0x7E0C_16F9,
        0x0005_1600, // v_cvt_f32_f16_sdwa v6, v0 src0_sel:WORD_1
        0x2C0E_0090, // v_lshrrev_b32 v7, 16, v0
        0x3610_04FF,
        0x0000_FFFF, // v_and_b32 v8, 0xffff, v2
        0x3612_00FF,
        0xFFFF_0000, // v_and_b32 v9, 0xffff0000, v0
        0xD76F_000A,
        0x0421_2102, // v_lshl_or_b32 v10, v2, 16, v8
        0xD54A_000B,
        0x0402_04FF,
        0x0000_FFFF, // v_bfi_b32 v11, 0xffff, v2, v0
        0xD548_000C,
        0x0241_2100, // v_bfe_u32 v12, v0, 16, 16
        0xD744_000D,
        0x03FE_0500,
        0x0706_0100, // v_perm_b32 v13, v0, v2, 0x07060100
        0x7E1C_0302, // v_mov_b32 v14, v2
        0xF800_1C0F,
        0x0000_0E04, // exp mrt0 v4, v4, v14, v14 done compr vm
        0xBF81_0000, // s_endpgm
    ];
    // 3-channel OSG1 (`float3 SV_Target0`): channel 3 of `v14` is outside `cols`, and channel 2
    // reads `low16` of the copied `v14`.
    let l = lowered_ps(
        &ops,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 3, false)],
        false,
    )
    .unwrap();
    assert_eq!(check(&l, "storeOutput").0, 3);

    // 1-channel OSG1 (`float SV_Target0`) with `exp mrt0 v2, v2, off, off done compr vm` (`en = 0x3`).
    let mut one_ch = ops[..10].to_vec();
    one_ch.extend([0xF800_1C03, 0x0000_0002, 0xBF81_0000]);
    let l = lowered_ps(
        &one_ch,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 1, false)],
        false,
    )
    .unwrap();
    assert_eq!(check(&l, "storeOutput").0, 1);

    // Non-guessed 4-channel OSG1 (`float4 SV_Target0`): the unwritten high half of `v14`, left
    // from a first interpolation half, exports as 0 (it was refused).
    let l = lowered_ps(
        &ops,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    )
    .unwrap();
    assert_eq!(check(&l, "storeOutput").0, 4);

    // Guessed 4-channel signature (synthesized from `en = 0xf` for a 3-channel target) pads the
    // trailing odd half of `v14`, and a missing high half in the first pair (`v2`) too.
    lowered_ps(
        &ops,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        true,
    )
    .unwrap();
    let mut bad_first_pair = ops[..ops.len() - 3].to_vec();
    bad_first_pair.extend([0xF800_1C0F, 0x0000_0402, 0xBF81_0000]); // exp mrt0 v2, v2, v4, v4 done compr vm
    lowered_ps(
        &bad_first_pair,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        true,
    )
    .unwrap();

    // Writing the high half of `v2` via `write_half` (`v_fma_f16 op_sel:[0,0,0,1]`) keeps `low16`
    // and completes all 32 bits for a non-guessed 4-channel export.
    let mut completed = ops[..8].to_vec();
    completed.extend([
        0xD74B_4002,
        0x0201_E4F0, // v_fma_f16 v2, 0.5, 1.0, 0 op_sel:[0,0,0,1]
        0xF800_1C0F,
        0x0000_0202, // exp mrt0 v2, v2, v2, v2 done compr vm
        0xBF81_0000,
    ]);
    lowered_ps(
        &completed,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    )
    .unwrap();
}

#[test]
fn half_only_phis_and_overwritten_movreld_loops_translate_while_other_half_reads_refuse() {
    let mut attr0 = element("TEXCOORD", 0, 0, 0, 4, true);
    attr0.interp = 2;
    let inputs = || vec![attr0.clone()];

    // Both branches write `v2`'s low half over a first interpolation half; after the join,
    // reading only `v2`'s low half (or replacing its high half with `v_fma_mixhi_f16`) translates,
    // while reading `v2` as 32 bits refuses.
    let diamond = |tail: &[u32]| {
        let mut w = vec![
            0xD742_0002u32,
            0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0003, // s_cbranch_scc1 else (+3 dwords)
            0xCC21_0002,
            0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
            0xBF82_0002, // s_branch join (+2 dwords)
            0xCC21_0002,
            0x0A01_E103, // else: v_fma_mixlo_f16 v2, sel_lo(v3), 0.5, 0
        ];
        w.extend_from_slice(tail);
        w
    };

    lowered_ps(
        &diamond(&[
            0x7E08_1702, // v_cvt_f32_f16 v4, v2
            0xF800_180F,
            0x0404_0404, // exp mrt0 v4, v4, v4, v4 done vm
            0xBF81_0000,
        ]),
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    )
    .unwrap();

    lowered_ps(
        &diamond(&[
            0xCC22_0002,
            0x0201_E0F0, // v_fma_mixhi_f16 v2, 0.5, 0.5, 0
            0xF800_1C0F,
            0x0000_0202, // exp mrt0 v2, v2, v2, v2 done compr vm
            0xBF81_0000,
        ]),
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    )
    .unwrap();

    let err = lowered_ps(
        &diamond(&[
            0x0608_04F2, // v_add_f32 v4, 1.0, v2
            0xF800_180F,
            0x0404_0404,
            0xBF81_0000,
        ]),
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    )
    .err()
    .expect("refused");
    assert!(err.to_string().contains("first half"), "{err}");

    // Counted unguarded `v_movreld_b32` loop overwriting `v2` (which held a first interpolation half)
    // before anything reads it.
    let movreld_words = [
        0xD742_0002u32,
        0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003,
        0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xBE84_0380, // s_mov_b32 s4, 0
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF82_0001, // s_branch header (+1 dword)
        0xBE84_0305, // latch: s_mov_b32 s4, s5
        0xBEFC_0304, // header: s_mov_b32 m0, s4
        0x8105_8104, // s_add_i32 s5, s4, 1
        0x7E00_8504, // v_movreld_b32 v0, v4 (writes v[0 + m0], covering v0..v3)
        0xBF06_8405, // s_cmp_eq_u32 s5, 4
        0xBF84_FFFA, // s_cbranch_scc0 latch (-6 dwords)
        0xF800_1801,
        0x0000_0002, // exp mrt0 v2, off, off, off done vm
        0xBF81_0000,
    ];
    lowered_ps(
        &movreld_words,
        inputs(),
        vec![element("SV_Target", 0, 16, 0, 1, false)],
        false,
    )
    .unwrap();
}

/// `v_fma_mixhi_f16` writes the high half of `v2`, which held a first interpolation half, and a
/// compressed colour export sends both halves (pixel `0eddadea40aff05a`): the low half is part of
/// a partial interpolation and exports as 0. It was refused as "the first half of an
/// interpolation".
#[test]
fn compressed_export_of_a_half_left_from_a_first_interpolation_half() {
    let mut attr0 = element("TEXCOORD", 0, 0, 0, 4, true);
    attr0.interp = 2;
    let words = [
        0xD742_0002u32,
        0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003,
        0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xCC22_0002,
        0x0201_E0F0, // v_fma_mixhi_f16 v2, 0.5, 0.5, 0
        0xF800_1C0C,
        0x0000_0200, // exp mrt0 off, off, v2, v2 done compr vm
        0xBF81_0000,
    ];
    lowered_ps(&words, vec![attr0], vec![element("SV_Target", 0, 16, 0, 4, false)], false).unwrap();
}

/// A join of a first interpolation half (no DXIL form) and 0, which a guarded write keeps in the
/// lanes outside it, exported after EXEC is restored: those lanes read 0 for the half (a guess,
/// docs/native-host-2.md "A guarded write that keeps a value with no DXIL form"). Only the kept
/// value reads the join; #5 refused the program as "the first half of an interpolation" (the
/// title's; here a second pass gives up on the join and reads it through the guess for kept values).
#[test]
fn a_join_read_only_through_a_kept_value_brings_0_for_an_interpolation_half() {
    let mut attr0 = element("TEXCOORD", 0, 0, 0, 4, false);
    attr0.interp = 2;
    let ops = [
        0x7E04_0280u32, // v_mov_b32 v2, 0
        0x7C02_00F0, // v_cmp_lt_f32 vcc_lo, 0.5, v0
        0xBE84_3C6A, // s_and_saveexec_b32 s4, vcc_lo
        0xBF88_0001, // s_cbranch_execz: the lanes past 0.5 take the half
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0x887E_047E, // s_or_b32 exec_lo, exec_lo, s4
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0
        0x7E04_0282, // v_mov_b32 v2, 2 (the other lanes keep the join)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xF800_180F,
        0x0202_0202, // exp mrt0 v2, v2, v2, v2 done vm
        0xBF81_0000, // s_endpgm
    ];
    let l = lowered_ps(&ops, vec![attr0], vec![element("SV_Target", 0, 16, 0, 4, false)], false);
    assert!(l.is_ok(), "{:?}", l.err());
    // Two passes, the second for the barycentrics the half reads directly: the join is not
    // given up on and lowered a third time.
    assert_eq!(lower::PASSES.get(), 2);
}

/// A compressed colour export (`exp mrt<n> ... compr`) into an integer colour target unpacks
/// two 16-bit integer halves per VGPR instead of converting FP16 halves: zero-extended for
/// unsigned targets (`comp == 5`, `Options::integer_targets`) and sign-extended for signed
/// targets (`comp == 4`), while float targets (`comp == 9`) keep `legacyF16ToF32`.
#[test]
fn compressed_export_to_integer_targets_unpacks_16bit_integer_halves() {
    let words = [
        0x7E00_02FF,
        0xABCD_8123, // v_mov_b32 v0, 0xabcd8123
        0x7E02_02FF,
        0x0042_FFFF, // v_mov_b32 v1, 0x0042ffff
        0x7E04_02FF,
        0xFFFB_8001, // v_mov_b32 v2, 0xfffb8001 (-5, -32767 as i16)
        0x7E06_02FF,
        0x3800_3C00, // v_mov_b32 v3, 0x38003c00 (1.0f16, 0.5f16)
        0xF800_140F,
        0x0000_0100, // exp mrt0 v0, v0, v1, v1 compr vm
        0xF800_1413,
        0x0000_0002, // exp mrt1 v2, v2, off, off compr vm
        0xF800_1C23,
        0x0000_0003, // exp mrt2 v3, v3, off, off done compr vm
        0xBF81_0000, // s_endpgm
    ];
    let io = || StageIo::Ps {
        inputs: vec![],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let uint = SigElement { comp: 5, ..element("SV_Target", 0, 16, 0, 4, false) };
    let sint = SigElement { comp: 4, ..element("SV_Target", 1, 16, 1, 2, false) };
    let float = element("SV_Target", 2, 16, 2, 2, false);
    let l = lowered(HwStage::Ps, io(), &words, vec![uint.clone(), sint.clone(), float], vec![]).unwrap();
    let stores: Vec<(u32, String)> = l
        .output_stores
        .iter()
        .filter(|s| s.name.starts_with("dx.op.storeOutput."))
        .map(|s| (s.args[0].0.expect("an element constant") as u32, s.name.clone()))
        .collect();
    assert_eq!(
        stores,
        vec![
            (0, "dx.op.storeOutput.i32".into()),
            (0, "dx.op.storeOutput.i32".into()),
            (0, "dx.op.storeOutput.i32".into()),
            (0, "dx.op.storeOutput.i32".into()),
            (1, "dx.op.storeOutput.i32".into()),
            (1, "dx.op.storeOutput.i32".into()),
            (2, "dx.op.storeOutput.f32".into()),
            (2, "dx.op.storeOutput.f32".into()),
        ]
    );
    // With only integer compressed targets, no `legacyF16ToF32` conversion is emitted.
    let int_only = [
        0x7E00_02FF,
        0xABCD_8123, // v_mov_b32 v0, 0xabcd8123
        0x7E02_02FF,
        0xFFFB_8001, // v_mov_b32 v1, 0xfffb8001
        0xF800_1403,
        0x0000_0000, // exp mrt0 v0, v0, off, off compr vm
        0xF800_1C13,
        0x0000_0001, // exp mrt1 v1, v1, off, off done compr vm
        0xBF81_0000, // s_endpgm
    ];
    let l_int = lowered(
        HwStage::Ps,
        io(),
        &int_only,
        vec![
            SigElement { comp: 5, ..element("SV_Target", 0, 16, 0, 2, false) },
            SigElement { comp: 4, ..element("SV_Target", 1, 16, 1, 2, false) },
        ],
        vec![],
    )
    .unwrap();
    assert!(!l_int.dxil.windows(b"legacyF16ToF32".len()).any(|w| w == b"legacyF16ToF32"));
    // Non-float/non-integer component types stay refused.
    let bad = SigElement { comp: 1, ..element("SV_Target", 0, 16, 0, 2, false) };
    let err = lowered(HwStage::Ps, io(), &int_only, vec![bad, sint], vec![]).err().expect("refused");
    assert!(err.to_string().contains("compressed export to an integer target"), "{err}");
}

/// Pixel discard followed by `s_cselect_b64 exec, exec, 0; s_cbranch_scc0 .kill_exit`:
/// `s_andn2_b64` lowers to a host `discard` and `s_cselect_b64` uses its surviving+helper
/// lane mask instead of forcing lowering of the raw mask-op SCC (which would read the live
/// mask as data and refuse on wave64 pixel shaders).
#[test]
fn pixel_discard_cselect_exec_translates_without_reading_live_mask_as_data() {
    // Discard inside a narrowed branch where `s[4:5]` (the live-lane mask) is joined at a phi
    // and holds lanes outside the branch's EXEC: without `select_scc`, `s_cselect_b64 exec, exec, 0`
    // keeps `Atom::Uniform(scc)` of `s_andn2_b64 s[4:5], s[4:5], exec`, forcing lowering to read
    // `s[4:5]` as data and refuse ("a lane mask holding lanes elsewhere read as data").
    let words: [u32; 22] = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0x7C02_00F0, // v_cmp_lt_f32 vcc, 0.5, v0 (v0 = SV_Position.x)
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec (creates phi for s[4:5])
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7C02_00F2, // v_cmp_lt_f32 vcc, 1.0, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0004, // s_cbranch_execz -> join (skip 4 dwords)
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec (discard)
        0x85FE_807E, // s_cselect_b64 exec, exec, 0
        0xBF84_0005, // s_cbranch_scc0 -> kill_exit (skip 5 dwords)
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0xBEFE_0404, // join: s_mov_b64 exec, s[4:5]
        0xF800_180F,
        0x0202_0202, // exp mrt0 v2, v2, v2, v2 done vm
        0xBF81_0000, // s_endpgm
        0xF800_1890,
        0x0000_0000, // kill_exit: exp null off, off, off, off done vm
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 8,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let l = lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![element("SV_Position", 0, 3, 0, 4, false)],
        outputs: vec![element("SV_Target", 0, 16, 0, 4, false)],
        prims: vec![],
        mesh_stride: 32,
        mesh_fit: Default::default(),
        atomic_locks: false,
        bvh_no_hit: false,
        builder_fenced: false,
        builder_coherent: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        volume_uav_range: false,
        view_marks: false,
        rect_list: false,
        copy_params: [0; 32],
    });
    assert_eq!(st.discards.len(), 1);
    assert!(l.is_ok(), "{:?}", l.err());
    let l = l.unwrap();
    assert_eq!(
        l.output_stores
            .iter()
            .filter(|s| s.name == "dx.op.storeOutput.f32")
            .count(),
        4
    );
}

/// A first interpolation half (`v_interp_p1_f32`) written on one branch arm, skipped by
/// `v_cndmask_b32` for that arm's lanes, and overwritten by a full 32-bit `v_cvt_f32_f16` is
/// dead on that incoming phi edge and must translate instead of refusing as
/// `"the first half of an interpolation"`.
#[test]
fn first_half_of_interpolation_skipped_by_cndmask_and_overwritten_translates() {
    let mut attr0 = element("TEXCOORD", 0, 0, 0, 4, false);
    attr0.interp = 2;
    let ops = [
        0x7E04_0280u32, // v_mov_b32 v2, 0
        0x7E08_02F2,    // v_mov_b32 v4, 1.0
        0x7C02_00F0,    // v_cmp_lt_f32 vcc_lo, 0.5, v0
        0xBE84_3C6A,    // s_and_saveexec_b32 s4, vcc_lo
        0xBF88_0001,    // s_cbranch_execz +1
        0xC808_0000,    // v_interp_p1_f32 v2, v0, attr0.x
        0x887E_047E,    // s_or_b32 exec_lo, exec_lo, s4
        0x0206_0902,    // v_cndmask_b32 v3, v2, v4, vcc_lo (reads v2 only where !vcc_lo)
        0x7E04_1704,    // v_cvt_f32_f16 v2, v4 (full 32-bit overwrite of v2)
        0xF800_180F,
        0x0202_0303,    // exp mrt0 v3, v3, v2, v2 done vm
        0xBF81_0000,    // s_endpgm
    ];
    let l = lowered_ps(
        &ops,
        vec![attr0],
        vec![element("SV_Target", 0, 16, 0, 4, false)],
        false,
    );
    assert!(l.is_ok(), "{:?}", l.err());
}
