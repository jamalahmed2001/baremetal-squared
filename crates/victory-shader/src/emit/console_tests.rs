//! Translation-only #439 regression programs. No GPU or validator is opened.
use super::lower::{self, Lowered, Parts};
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

pub(super) fn lower_body(body: &[u32], threads: u32, lds: bool) -> Result<Lowered, ShaderError> {
    lower_body_with_lds(body, threads, u32::from(lds) * 512)
}

pub(super) fn lower_body_with_lds(
    body: &[u32],
    threads: u32,
    lds_bytes: u32,
) -> Result<Lowered, ShaderError> {
    lower_body_options(body, threads, lds_bytes, super::Options::default())
}

pub(super) fn lower_body_options(
    body: &[u32], threads: u32, lds_bytes: u32, options: super::Options,
) -> Result<Lowered, ShaderError> {
    let mut words = vec![
        0xBE82_0300,
        0xBE83_0380,
        0xF408_0101,
        0xFA00_0000,
        0x9308_FF01,
        threads * 4,
        0xBF8C_C07F,
    ];
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0x3406_0082,
        0x4A06_0608,
        0xE070_1000,
        0x8001_0203,
        0xBF81_0000,
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 1 << 7 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut p = ir::build(&native.code, native.wave64, native.vgprs)?;
    p.thread_counts = options.thread_counts;
    lower_native_options(&native, &p, options)
}

pub(super) fn lower_native(native: &NativeProgram) -> Result<Lowered, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    lower_native_program(native, &p)
}

pub(super) fn lower_native_program(
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<Lowered, ShaderError> {
    lower_native_options(native, p, super::Options::default())
}

fn lower_native_options(native: &NativeProgram, p: &ir::Program, options: super::Options) -> Result<Lowered, ShaderError> {
    let st = structure::structure(p)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(p, native)?;
    lower::lower_graphics_pruned(&Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0, mesh_fit: Default::default(),
        view_marks: false,
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: true,
        paired_waves: options.paired_waves,
        zero_copy_memory: true,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
    }, false, None, options)
}

#[test]
fn exchanges_inside_a_branch_one_half_skips() {
    let body = [
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0003, // s_cbranch_execz +3
        0xD760_0009,
        0x0001_1500, // v_readlane_b32 s9, v0, 10
        0x7E04_0209, // v_mov_b32 v2, s9
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn loops_run_while_any_lane_of_the_console_wave_does() {
    let body = [
        0xBE89_0380, // s_mov_b32 s9, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D8A_0080, // v_cmp_ne_u32 vcc, 0, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0006, // s_cbranch_execz end
        // loop:
        0xD760_0009,
        0x0001_5100, // v_readlane_b32 s9, v0, 40
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0x7D82_0102, // v_cmp_lt_u32 vcc, v2, v0
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        0xBF89_FFFA, // s_cbranch_execnz loop
        // end:
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
        0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn first_lane_reads_are_the_console_waves() {
    let body = [
        0x7E06_02FA,
        0xFF00_E400, // v_mov_b32_dpp v3, v0 quad_perm:[0,1,2,3]
        0x7E12_0500, // v_readfirstlane_b32 s9, v0
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn lane_writes_reach_lanes_outside_the_branch() {
    let body = [
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0004, // s_cbranch_execz +4
        0xBE89_03FF,
        0x0000_004D, // s_mov_b32 s9, 77
        0xD761_0002,
        0x0001_5009, // v_writelane_b32 v2, s9, 40
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn loops_with_an_exit_mask_grown_from_zero() {
    let body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0480, // s_mov_b64 s[10:11], 0
        0xBE89_0380, // s_mov_b32 s9, 0
        // loop:
        0xD760_0009,
        0x0001_5100, // v_readlane_b32 s9, v0, 40
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x888A_0A6A, // s_or_b64 s[10:11], vcc, s[10:11]
        0x8AFE_0A7E, // s_andn2_b64 exec, exec, s[10:11]
        0xBF89_FFF9, // s_cbranch_execnz loop
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
        0xBE8C_100A, // s_bcnt1_i32_b64 s12, s[10:11]
        0x7E04_0209, // v_mov_b32 v2, s9
        0x4A04_040C, // v_add_nc_u32 v2, s12, v2
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn saveexec_scc_tests_new_exec_not_saved_exec() {
    let body = [
        0xBE89_03AA, // s_mov_b32 s9, 42
        0x7D88_0080, // v_cmp_gt_u32 vcc, 0, v0 (false in every lane)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc (old != 0, new == 0 -> SCC = 0)
        0xBF84_0003, // s_cbranch_scc0 +3 (must skip the body)
        0xD760_000E,
        0x0001_1500, // v_readlane_b32 s14, v0, 10 (takes the console flow)
        0xBE89_03BC, // s_mov_b32 s9, 60 (must not run)
        0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn loops_leave_on_the_new_exec_of_saveexec() {
    let body = [
        0xD760_000E,
        0x0001_1500, // v_readlane_b32 s14, v0, 10 (takes the console flow)
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBE89_0380, // s_mov_b32 s9, 0
        // loop:
        0x8009_8109, // s_add_u32 s9, s9, 1
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D82_0280, // v_cmp_lt_u32 vcc, 0, v1
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF85_FFFB, // s_cbranch_scc1 loop
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert_eq!(l.wave_size, Some(32));
    assert!(l.exchanges);
}

#[test]
fn copied_masks_terminate_without_recursing() {
    let body = [
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0x878C_6A7E, // s_and_b64 s[12:13], exec, vcc
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0xBEFF_030D, // s_mov_b32 exec_hi, s13
        0xD760_0009,
        0x0001_1500, // v_readlane_b32 s9, v0, 10
        0x7E04_0209, // v_mov_b32 v2, s9
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
    ];
    let _ = lower_body(&body, 64, false);
}

#[test]
fn several_console_waves_if_convert_acyclic_divergent_flow() {
    let body = [
        0x7E04_0281, // v2 = 1
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0003, // skip readlane and move
        0xD760_0009,
        0x0001_5100, // readlane s9, v0, 40
        0x7E04_0209, // v2 = s9
        0x88FE_0A7E, // restore EXEC
    ];
    assert!(lower_body(&body, 64, false).unwrap().console_flow);
    let l = lower_body(&body, 128, false).unwrap();
    assert!(l.predicated && l.uniform_barriers);
}

#[test]
fn title_memory_with_lds_does_not_enter_console_flow() {
    let branch = [
        0x7E04_0281,
        0x7D88_0094,
        0xBE8A_246A,
        0xBF88_0003,
        0xD760_0009,
        0x0001_5100,
        0x7E04_0209,
        0x88FE_0A7E,
    ];
    assert!(lower_body(&branch, 64, true).unwrap().console_flow);
    let mut body = vec![
        0xBE8C_03FF,
        0x0000_1000, // s12 = an arbitrary address
        0xBE8D_0380, // s13 = 0
        0xF400_0386,
        0xFA00_0000, // s_load_dword s14, s[12:13], null
    ];
    body.extend(branch);
    body.push(0x4A04_040E); // consume the title-memory load
    let err = lower_body(&body, 64, true)
        .err()
        .expect("conservative #439 exclusion");
    assert!(
        err.to_string()
            .contains("cross-lane operation between host waves"),
        "{err}"
    );
}

#[test]
fn a_whole_wave_section_outside_the_sum_simulator_uses_console_flow() {
    // LDEXP is not a reduction step the section simulator recognizes.
    // Use the result in a store so silently dropping it cannot pass the test.
    let body = [
        0xBE8A_25C1, // s_or_saveexec_b64 s[10:11], -1
        0x7E04_0300, // v_mov_b32 v2, v0
        0xD762_0002,
        0x0001_0302, // v_ldexp_f32 v2, v2, 1
        0xD760_000C,
        0x0001_5102, // v_readlane_b32 s12, v2, 40
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x7E04_020C, // v_mov_b32 v2, s12
    ];
    let l = lower_body(&body, 64, false).unwrap();
    assert!(l.console_flow && l.exchanges);
    assert_eq!(l.wave_size, Some(32));
}

/// Froxel-class: LDS-free EXEC bounds, no readlane/ballot/permute — pairs without console_cf.
#[test]
fn lds_free_exec_bounds_without_cross_lane_ops_pair() {
    // s[10:11] for saveexec: lower_body's prologue holds the descriptor in s[0:3].
    let body = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    ];
    let on = super::Options { paired_waves: true, ..Default::default() };
    let l = lower_body_options(&body, 64, 0, on).unwrap();
    assert!(!l.console_flow, "froxel shape stays on the fast path");
    assert!(l.paired && !l.exchanges);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.threads, Some([32, 1, 1]));
    let off = super::Options { paired_waves: false, ..Default::default() };
    let h = lower_body_options(&body, 64, 0, off).unwrap();
    assert!(!h.paired && h.threads == Some([64, 1, 1]));
}

/// LDS-free v_cndmask of a lane-mask: console-flow retry pairs (fast-path alu_free still excludes it).
#[test]
fn lds_free_cndmask_of_mask_console_flow_retry_pairs() {
    let body = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xD501_0002, 0x01A9_0280, // v_cndmask_b32 v2, 0, 1, vcc
    ];
    let on = super::Options { paired_waves: true, ..Default::default() };
    let l = lower_body_options(&body, 64, 0, on).unwrap();
    assert!(l.console_flow, "cndmask-of-mask takes console-flow retry");
    assert!(l.paired && !l.exchanges);
    assert_eq!(l.threads, Some([32, 1, 1]));
}

/// Ballot-as-number without console_cf keeps halves under paired_waves (not froxel clause).
#[test]
fn lds_free_ballot_without_console_cf_stays_on_halves_when_paired() {
    let body = [
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E04_020C, // v_mov_b32 v2, s12
    ];
    let on = super::Options { paired_waves: true, ..Default::default() };
    let l = lower_body_options(&body, 64, 0, on).unwrap();
    assert!(!l.console_flow, "bcnt alone is not preferred console flow");
    assert!(!l.paired, "console_lanes from mask-as-data blocks the froxel pair clause");
    assert!(l.exchanges);
    assert_eq!(l.wave_size, Some(32));
    assert_eq!(l.threads, Some([64, 1, 1]));
}

/// Not Dot4AddI8Packed: MSC expands that to ~40 non-CSE'd AIR ops per call.
#[test]
fn v_dot4c_emits_byte_products_not_dot4_add() {
    let vgpr = |n: u8| 256u32 + u32::from(n);
    let vop1 = |op: u16, vdst: u8, src0: u16| {
        0x7E00_0000 | u32::from(vdst) << 17 | u32::from(op) << 9 | u32::from(src0) & 0x1FF
    };
    let body = [
        vop1(0x001, 1, 0xFF),
        0x0302_FB02, // v1 = packed bytes
        vop1(0x001, 2, 0xFF),
        0x80FF_7F01, // v2
        vop1(0x001, 3, 0xFF),
        0x1234_5678, // v3
        vop1(0x001, 0, vgpr(3) as u16), // v0 = acc
        0x0d << 25 | 2 << 9 | vgpr(1),  // v_dot4c v0, v1, v2
        0x0d << 25 | 3 << 9 | vgpr(1),  // v_dot4c v0, v1, v3 (CSE v1)
        vop1(0x001, 2, vgpr(0) as u16), // keep result live for the store
    ];
    let l = lower_body(&body, 64, false).expect("lower");
    assert!(
        !l.dxil
            .windows(b"dot4AddPacked".len())
            .any(|w| w == b"dot4AddPacked"),
        "Dot4AddI8Packed must not appear in the DXIL"
    );
}

fn psv0_threads(dxil: &[u8]) -> [u32; 3] {
    let c = crate::Container::parse(dxil).unwrap();
    let part = c.part(crate::FourCC::PSV0).unwrap();
    let d = &part.data[40..52];
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap());
    [n(0), n(1), n(2)]
}

/// Local first-binds dump: one-wave LDS-free EXEC+ALU (1-D/2-D/3-D) pairs; LDS / cndmask stay off.
#[test]
fn froxel_corpus_containers_pair_host_threads() {
    let dir = std::path::Path::new("/Users/jamalahmed/Desktop/Projects/gta6-as-compat/dumps/first-binds-corpus");
    if !dir.is_dir() {
        return;
    }
    let on = super::Options {
        paired_waves: true,
        wave32_host: true,
        zero_copy_memory: true,
        ..Default::default()
    };
    for name in ["compute_983e955837be6c7b.bin", "compute_9708d4b79d6c030e.bin"] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let hs = super::translate_with(&bytes, on).unwrap();
        let threads = psv0_threads(&hs.dxil);
        assert_eq!(threads, [32, 1, 1], "{name}");
    }
    // 2-D / 3-D one-wave EXEC+ALU (was excluded only by the 1-D froxel gate).
    for (name, host) in [
        ("compute_0428bca298cb08d4.bin", [32, 1, 1]),
        ("compute_dbcb0d5ae60bd5f7.bin", [32, 1, 1]),
        ("compute_e09fc1ee4cdb5920.bin", [32, 1, 1]),
    ] {
        let path = dir.join(name);
        if !path.is_file() {
            continue;
        }
        let hs = super::translate_with(&std::fs::read(&path).unwrap(), on).unwrap();
        assert_eq!(psv0_threads(&hs.dxil), host, "{name}");
    }
    let bytes = std::fs::read(dir.join("compute_c6f6953bcc9ee1e0.bin")).unwrap();
    let hs = super::translate_with(&bytes, on).unwrap();
    // LDS → not the one-wave-ALU clause (console threads stay [4,64,1], not flattened halves).
    assert_eq!(psv0_threads(&hs.dxil), [4, 64, 1]);
    // v_cndmask of a mask SGPR: prefers console flow → pairs (fast-path alu_free still excludes it).
    let path = dir.join("compute_5a9b8ff14bb89281.bin");
    if path.is_file() {
        let hs = super::translate_with(&std::fs::read(&path).unwrap(), on).unwrap();
        assert_eq!(psv0_threads(&hs.dxil), [32, 1, 1], "LDS-free cndmask pairs via console_cf");
    }
    // Multi-wave LDS-free ALU (no cross-lane / cndmask): pairs to half flat host threads.
    let path = dir.join("compute_9b7421243fe7a738.bin");
    if path.is_file() {
        let hs = super::translate_with(&std::fs::read(&path).unwrap(), on).unwrap();
        assert_eq!(psv0_threads(&hs.dxil), [128, 1, 1], "multi-wave ALU-free pairs");
    }
}
