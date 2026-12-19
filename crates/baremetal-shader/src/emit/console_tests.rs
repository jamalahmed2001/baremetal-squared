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
    let native = body_native(body, threads, lds_bytes);
    let mut p = ir::build(&native.code, native.wave64, native.vgprs)?;
    p.thread_counts = options.thread_counts;
    if options.paired_waves {
        // Lockstep's paired form, as `lockstep::retry` takes it for a group of several waves.
        let q = super::lockstep::branches(&p);
        let lower = |mut st: structure::Structured| {
            st.paired = true;
            lower_structured(&native, &q, &st, options)
        };
        // Swaps judged by what they give back only where the plain form refuses (`emit_kept`).
        return lower(structure::lockstep(&q)?).or_else(|_| lower(structure::lockstep_swaps(&q)?));
    }
    lower_native_options(&native, &p, options)
}

/// `f` of the [`Parts`] [`lower_body_with_lds`] lowers, before lowering (for the checks that
/// choose a lowering).
pub(super) fn with_body_parts<R>(
    body: &[u32], threads: u32, lds_bytes: u32, f: impl FnOnce(&Parts) -> R,
) -> Result<R, ShaderError> {
    let native = body_native(body, threads, lds_bytes);
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    with_native_parts(&native, &p, &structure::structure(&p)?, f)
}

/// `body` between [`lower_body`]'s prologue and epilogue, as a wave64 compute program of
/// `threads` with `lds_bytes` of LDS.
fn body_native(body: &[u32], threads: u32, lds_bytes: u32) -> NativeProgram {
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
    NativeProgram {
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
    }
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
    lower_structured(native, p, &structure::structure(p)?, options)
}

fn lower_structured(
    native: &NativeProgram, p: &ir::Program, st: &structure::Structured, options: super::Options,
) -> Result<Lowered, ShaderError> {
    with_native_parts(native, p, st, |parts| lower::lower_graphics_pruned(parts, false, None, options))?
}

fn with_native_parts<R>(
    native: &NativeProgram, p: &ir::Program, st: &structure::Structured, f: impl FnOnce(&Parts) -> R,
) -> Result<R, ShaderError> {
    let res = resource::track(p, &native.layout, native.stage, Some(st))?;
    let io = io::raise(p, native)?;
    Ok(f(&Parts {
        native,
        p,
        st,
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
        zero_copy_memory: true,
        volume_uav_range: false,
        rect_list: false,
        copy_params: [0; 32],
        bvh_no_hit: false,
        builder_fenced: false,
    }))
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

/// `ds_append` (`ds_consume`) under a divergent EXEC in lockstep's paired form (each console wave
/// one host wave, two lanes a thread): one atomic per console wave, of the valid lanes of both
/// lanes of each thread, by the first host thread with a valid lane, and its pre-op value in every
/// valid lane of the wave; the others keep theirs (7).
#[test]
fn a_paired_append_is_one_atomic_per_console_wave() {
    // (the compare, the DS instruction, the counter's byte offset, the console lanes it takes, the
    // host thread that leads, whether it subtracts)
    let cases = [
        // v_cmp_gt_u32 vcc, 40, v4 (lanes 0-39, in both halves), ds_append v1
        (0x7D88_08A8, 0xD8F8_0000, 0, 0..40, 0, false),
        // v_cmp_lt_u32 vcc, 39, v4 (lanes 40-63: no lower lane valid, so threads 0-7 have no valid
        // lane), ds_consume v1 offset:4
        (0x7D82_08A7, 0xD8F4_0004, 4, 40..64, 8, true),
    ];
    for (cmp, ds, offset, lanes, lead, sub) in cases {
        let body = [
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD834_0000 | offset, 0x0000_0101, // ds_write_b32 v1, v1 offset:<offset> (the counter, 0)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x7E02_0287, // v_mov_b32 v1, 7
            0xBEFC_0380, // s_mov_b32 m0, 0
            0x3608_00BF, // v_and_b32 v4, 63, v0
            cmp,
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // s_cbranch_execz +2
            ds, 0x0100_0000, // v1
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x7E04_0301, // v_mov_b32 v2, v1
        ];
        let options = super::Options { wave32_host: true, paired_waves: true, ..Default::default() };
        let l = lower_body_options(&body, 128, 512, options).unwrap();
        let n = lanes.len() as u32;
        for reverse in [false, true] {
            let got = l.values.as_ref().unwrap().run_paired(64, reverse);
            for &(id, at, old, new) in &got.lds_atomics {
                assert_eq!((id % 32, at), (lead, offset as usize / 4), "the leading thread, at M0 + offset");
                assert_eq!(if sub { old.wrapping_sub(new) } else { new.wrapping_sub(old) }, n);
            }
            assert_eq!(got.lds_atomics.len(), 2, "one atomic per console wave");
            // Each wave's base: the old value of the atomic its host wave (threads 32 w..) made.
            let base = |w: usize| got.lds_atomics.iter().find(|a| a.0 / 32 == w).unwrap().2;
            for (lane, &x) in got.output.iter().enumerate() {
                let want = if lanes.contains(&(lane % 64)) { base(lane / 64) } else { 7 };
                assert_eq!(x, want, "lane {lane}");
            }
        }
    }
}

#[test]
fn single_wave_lockstep_lds_barriers_keep_their_uav_fence() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004, 0x0200_0001, // ds_read_b32 v2, v1 offset:4
    ];
    let native = body_native(&body, 64, 512);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let p = super::lockstep::branches(&p);
    let st = structure::lockstep(&p).unwrap();
    let lowered = lower_structured(
        &native, &p, &st, super::Options { wave32_host: true, ..Default::default() },
    ).unwrap();
    assert!(lowered.split_barriers > 0);
    assert!(lowered.uav_fences >= lowered.split_barriers);
}

#[test]
fn multi_wave_divergent_lds_is_refused_on_the_fast_path_and_runs_in_paired_lockstep() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
        0x3608_0081, // v_and_b32 v4, 1, v0
        0x4A08_0D04, // v_add_nc_u32 v4, v4, v6
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        0xBF88_0008, // s_cbranch_execz +8
        0xD8D8_0000,
        0x0200_0003, // ds_read_b32 v2, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A0A_0505, // v_add_nc_u32 v5, v5, v2
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF5, // s_branch loop
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E04_0305, // v_mov_b32 v2, v5
    ];
    let fast_only = super::Options {
        wave32_host: true,
        no_if_convert: true,
        no_sync_loops: true,
        no_comm_waves: true,
        ..Default::default()
    };
    let err = lower_body_options(&body, 128, 512, fast_only)
        .err()
        .expect("unsynced multi-wave intra-wave LDS must be refused on the fast path");
    assert!(
        err.to_string().contains("LDS shared in a wave the host splits, in divergent code"),
        "{err}"
    );

    let trips = |i: usize| (i & 1) + (i >> 6);
    let (mut acc, mut lds): (Vec<u32>, Vec<u32>) = ((0..128).collect(), (0..128).collect());
    for trip in 0..2 {
        let on: Vec<usize> = (0..128).filter(|&i| trips(i) > trip).collect();
        let read: Vec<u32> = on.iter().map(|&i| lds[i ^ 32]).collect();
        for (&i, r) in on.iter().zip(read) {
            acc[i] += r;
            lds[i] = acc[i];
        }
    }

    let paired = lower_body_options(
        &body,
        128,
        512,
        super::Options { wave32_host: true, paired_waves: true, ..Default::default() },
    )
    .unwrap();
    for reverse in [false, true] {
        let got = paired.values.as_ref().unwrap().run_paired(64, reverse);
        assert_eq!(got.output, acc, "paired reverse={reverse}");
    }

    let scheduled = lower_body_options(
        &body,
        128,
        512,
        super::Options { wave32_host: true, ..Default::default() },
    )
    .unwrap();
    assert!(scheduled.synchronized);
    assert!(scheduled.split_barriers > 0);
    assert_eq!(scheduled.uav_fences, 0, "the split-LDS retry orders only LDS without a title barrier");
    for reverse in [false, true] {
        let got = scheduled.values.as_ref().unwrap().run(128, &[], reverse);
        assert_eq!(got.output, acc, "scheduled reverse={reverse}");
    }
}

#[test]
fn paired_lds_fences_a_join_read_after_an_else_read_and_clears_after_s_barrier() {
    // Lane 0 of each wave writes 77 in the `then` arm while the other lanes read LDS in the
    // `else` arm (`lds_last == Some(false)` in RPO order), then all lanes read wave-base slot 0
    // at the join. Without resetting `lds_last` at block entries, `reverse = true` lets threads
    // 1..31 read slot 0 at the join before thread 0 writes 77.
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x360C_00BF, // v_and_b32 v6, 63, v0 (lane in wave)
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0 (wave id)
        0x340E_0E88, // v_lshlrev_b32 v7, 8, v7 (wave base byte offset: 64 * 4 * w)
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1 (immediately after s_barrier)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D84_0C80, // v_cmp_eq_u32 vcc, 0, v6
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz else (+4)
        0x7E0A_02FF,
        77, // v_mov_b32 v5, 77
        0xD834_0000,
        0x0000_0507, // ds_write_b32 v7, v5
        0x8AFE_7E0C, // else: s_andn2_b64 exec, s[12:13], exec
        0xBF88_0003, // s_cbranch_execz join (+3)
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_040C, // join: s_mov_b64 exec, s[12:13]
        0xD8D8_0000,
        0x0200_0007, // ds_read_b32 v2, v7
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    let paired = lower_body_options(
        &body,
        128,
        512,
        super::Options { wave32_host: true, paired_waves: true, ..Default::default() },
    )
    .unwrap();
    for reverse in [false, true] {
        let got = paired.values.as_ref().unwrap().run_paired(64, reverse);
        // 9 plus the UAV fences before and after each of the two s_barriers.
        assert_eq!(got.barriers, 13, "no extra lds_fence immediately after s_barrier");
        assert_eq!(got.output, vec![77; 128], "reverse={reverse}");
    }
}

#[test]
fn commutative_non_returning_lds_atomics_between_barriers_keep_the_fast_path() {
    // Multi-wave loop clearing LDS, syncing with `s_barrier`, accumulating via multiple
    // non-returning `ds_add_u32` ops under a divergent branch, syncing with `s_barrier`, and
    // reading the sum. Non-returning `ds_add_u32`s commute across host halves without extra fences.
    let body = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBE8E_0382, // s_mov_b32 s14, 2
        0xD834_0000,
        0x0000_0101, // loop: ds_write_b32 v1, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x3608_0081, // v_and_b32 v4, 1, v0
        0x7D84_0880, // v_cmp_eq_u32 vcc, 0, v4
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz +4
        0xD800_0000,
        0x0000_0501, // ds_add_u32 v1, v5
        0xD800_0000,
        0x0000_0501, // ds_add_u32 v1, v5
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x800E_C10E, // s_add_u32 s14, s14, -1
        0xBF07_800E, // s_cmp_lg_u32 s14, 0
        0xBF85_FFEA, // s_cbranch_scc1 loop
    ];
    let fast_only = super::Options {
        wave32_host: true,
        no_if_convert: true,
        no_sync_loops: true,
        no_comm_waves: true,
        ..Default::default()
    };
    let l = lower_body_options(&body, 128, 512, fast_only).unwrap();
    assert!(!l.synchronized);
    assert_eq!(l.split_barriers, 0);
    assert_eq!(l.barriers, 3, "only the three title s_barriers");

    // Mixing a non-commuting `ds_max_u32` in the same divergent phase must still be refused.
    let mut mixed = body;
    mixed[13] = 0xD81E_0000; // ds_max_u32 v1, v5
    let err = lower_body_options(&mixed, 128, 512, fast_only)
        .err()
        .expect("mixed non-commuting atomics in divergent code must be refused");
    assert!(
        err.to_string().contains("LDS shared in a wave the host splits, in divergent code"),
        "{err}"
    );
}

/// A one-wave wave64 group on the fast path runs as two 32-lane host waves, so an LDS write after
/// a read or another write of the other half's slot needs a barrier between them (write after
/// read, write after write; #254). Two reads need none.
#[test]
fn split_wave_lds_writes_after_reads_and_writes_get_a_barrier() {
    const SETUP: [u32; 4] = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: lane i's slot
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot (the other half)
        0x7E0A_0300, // v_mov_b32 v5, v0
    ];
    const READ_OTHER: [u32; 3] = [
        0xD8D8_0000,
        0x0200_0003, // ds_read_b32 v2, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    const WRITE_OWN: [u32; 2] = [
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
    ];
    const WRITE_OTHER: [u32; 2] = [
        0xD834_0000,
        0x0000_0503, // ds_write_b32 v3, v5
    ];
    let fast_only = super::Options {
        wave32_host: true,
        no_if_convert: true,
        no_sync_loops: true,
        no_comm_waves: true,
        ..Default::default()
    };
    let war: Vec<u32> = [&SETUP[..], &READ_OTHER, &WRITE_OWN].concat();
    let waw: Vec<u32> = [&SETUP[..], &WRITE_OWN, &WRITE_OTHER].concat();
    let rar: Vec<u32> = [&SETUP[..], &READ_OTHER, &READ_OTHER].concat();
    for (what, body, barriers) in [("write after read", &war, 1), ("write after write", &waw, 1), ("two reads", &rar, 0)] {
        let l = lower_body_options(body, 64, 512, fast_only).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(l.split_barriers, barriers, "{what}");
    }
    // Behind a lane branch the same pairs take lockstep's form, which fences every LDS write on
    // both sides (`lockstep::lds_barriers`), so they were already safe there.
}

/// A root constant whose first read is past a join (#272): one arm copies it away, clears its
/// register and copies it back, so both edges bring the input itself, and nothing read it before.
/// Root parameters are loaded on their first use; the join has to load it, or lockstep's paired
/// form refused the program ("a join of mismatched values").
#[test]
fn a_root_constant_first_read_past_a_join_is_loaded_there() {
    let words = [
        0xBE8A_0300, // s_mov_b32 s10, s0 (the table's address)
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0105,
        0xFA00_0000, // s_load_dwordx4 s[4:7], s[10:11], 0
        0x9308_FF02,
        128 * 4, // s_mul_i32 s8, 512, s2 (the group id)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0003, // s_cbranch_scc0 +3
        0xBE8C_0301, // s_mov_b32 s12, s1 (the root constant)
        0xBE81_0380, // s_mov_b32 s1, 0
        0xBE81_030C, // s_mov_b32 s1, s12
        0x7E04_0201, // v_mov_b32 v2, s1
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A06_0608, // v_add_nc_u32 v3, s8, v3
        0xE070_1000,
        0x8001_0203, // buffer_store_dword v2, v3, s[4:7], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 1, slot: 0 },
        ],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7, threads: [128, 1, 1] }),
        code: words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
    };
    let options = super::Options { wave32_host: true, paired_waves: true, ..Default::default() };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let q = super::lockstep::branches(&p);
    let mut st = structure::lockstep(&q).unwrap();
    st.paired = true;
    let l = lower_structured(&native, &q, &st, options).unwrap();
    const K: u32 = 0x0BAD_F00D;
    for reverse in [false, true] {
        let got = l.values.as_ref().unwrap().run_paired_with_user_data(64, reverse, &[0, K]);
        assert_eq!(got.output, vec![K; 128], "reverse={reverse}");
    }
}

#[test]
fn lds_bounds_drop_out_of_range_accesses_in_a_paired_wave() {
    let body = [
        0x7E02_02FF, 1024, // v_mov_b32 v1, 1024
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0xD8D8_0000, 0x0300_0001, // ds_read_b32 v3, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFC_03FF, 1024, // s_mov_b32 m0, 1024
        0xD8F8_0000, 0x0100_0000, // ds_append v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0303, // v_add_nc_u32 v2, v3, v1
    ];
    let options = super::Options {
        wave32_host: true,
        paired_waves: true,
        lds_bounds: true,
        ..Default::default()
    };
    let lowered = lower_body_options(&body, 128, 512, options).unwrap();
    for reverse in [false, true] {
        let got = lowered.values.as_ref().unwrap().run_paired(64, reverse);
        assert_eq!(got.output, vec![0; 128]);
        assert!(got.lds_writes.is_empty());
        assert!(got.lds_reads.is_empty());
        assert!(got.lds_atomics.is_empty());
    }
}

#[test]
fn paired_v_cmp_class_f32_neg_abs_preserves_denormal_class_4_without_float_ops() {
    // RDNA2 compilers test bit 4 (class 4 = -denormal) via `v_cmp_class_f32` with
    // `src0 = 1` (+denormal 0x0000_0001) and `neg=1` -> 0x8000_0001 (-denormal),
    // and test bit 12 via SDWA `src1_sel:BYTE_1` with `src0 = 1, neg=1`.
    // Lowering `neg`/`abs` through float `fsub`/`fabs` flushes denormals on Apple GPU
    // (turning class 4 into class 5 = -0.0) and also fails the integer DXIL executor.
    // v1 = 1 << (v0 & 15) (lane k sets bit k&15); bit 4 -> lanes 4,20,36,52, bit 12 -> 12,28,44,60.
    // v2 = (class4_bit4 ? 1 : 0) | (class4_bit12 ? 2 : 0) | (abs_neg_denorm_bit7 ? 4 : 0).
    let vop3 = |op: u32, dst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [0xD400_0000 | (op << 16) | dst, (s2 << 18) | (s1 << 9) | s0]
    };
    let cnd1 = vop3(0x101, 2, 0x80, 0x81, 12); // v_cndmask_b32_e64 v2, 0, 1, s[12:13]
    let cnd2 = vop3(0x101, 3, 0x80, 0x82, 14); // v_cndmask_b32_e64 v3, 0, 2, s[14:15]
    let cnd4 = vop3(0x101, 3, 0x80, 0x84, 12); // v_cndmask_b32_e64 v3, 0, 4, s[12:13]
    let body = [
        0x3602_008F, // v_and_b32 v1, 15, v0
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x3402_0B01, // v_lshlrev_b32 v1, v1, v5  (v1 = 1 << (v0 & 15))
        // v_cmp_class_f32_e64 s[12:13], -1 (const 1 = 0x81 with neg=1 -> 0x8000_0001 = class 4), v1
        0xD488_000C, 0x2002_0281,
        cnd1[0], cnd1[1],
        // v_cmp_class_f32_sdwa s[14:15], -1 (const 1 = 0x81 with neg=1), v1 src1_sel:BYTE_1 (tests bit 12)
        0x7D10_02F9, 0x0196_8E81,
        cnd2[0], cnd2[1],
        0x3804_0702, // v_or_b32 v2, v2, v3
        // v_cmp_class_f32_e64 s[12:13], |-0x8000_0001| (v4 = 0x8000_0001 with abs=1 -> +denormal = class 7), v1
        0x7E08_02FF, 0x8000_0001, // v_mov_b32 v4, 0x8000_0001
        0xD488_010C, 0x0002_0304, // v_cmp_class_f32_e64 s[12:13], |v4|, v1 (abs bit 8 of w0)
        cnd4[0], cnd4[1],
        0x3804_0702, // v_or_b32 v2, v2, v3
    ];
    let options = super::Options {
        wave32_host: true,
        paired_waves: true,
        ..Default::default()
    };
    let lowered = lower_body_options(&body, 128, 0, options).unwrap();
    let expected: Vec<u32> = (0..128u32)
        .map(|lane| match lane & 15 {
            4 => 1,
            12 => 2,
            7 => 4,
            _ => 0,
        })
        .collect();
    for reverse in [false, true] {
        let got = lowered.values.as_ref().unwrap().run_paired(64, reverse);
        assert_eq!(got.output, expected, "reverse={reverse}");
    }
}

fn wave32_body_native(body: &[u32], threads: u32) -> NativeProgram {
    let mut native = body_native(body, threads, 0);
    native.wave64 = false;
    native
}

/// On RDNA2, `v_writelane_b32` ignores `EXEC`, so writing to an inactive lane under narrowed
/// `EXEC` must still update that lane in both fast-path and lockstep lowerings (reproduces the
/// wave-shared BVH stack corruption in half-res RT shadow passes on partial/silhouette tiles).
#[test]
fn wave32_v_writelane_ignores_exec_guard_on_inactive_lane() {
    let body = [
        0x7E2E_0291, // v_mov_b32 v23, 17
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8A_0386, // s_mov_b32 s10, 6
        0xD4C3_000B, 0x0202_0090, // v_cmp_le_u32 s11, 16, v0 (lanes 16..31)
        0xBE8C_3C0B, // s_and_saveexec_b32 s12, s11 (lane 6 is inactive)
        0xD761_0017, 0x0001_0CAA, // v_writelane_b32 v23, 42, 6
        0xD760_000D, 0x0000_1517, // v_readlane_b32 s13, v23, s10 (dynamic lane 6)
        0x7E04_020D, // v_mov_b32 v2, s13
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
    ];
    let native = wave32_body_native(&body, 32);
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let options = super::Options { wave32_host: true, ..Default::default() };
    let expected: Vec<u32> = (0..32).map(|lane| if lane >= 16 { 42 } else { 0 }).collect();

    // Fast path (no divergent branch, straight-line narrowed EXEC).
    let fast = lower_structured(&native, &p, &structure::structure(&p).unwrap(), options).unwrap();
    assert_eq!(fast.values.as_ref().unwrap().run(32, &[], false).output, expected, "fast path");

    // Lockstep path (same EXEC narrowing as 52f01bcb9deb1536 / caa50df725bcb2cb).
    let q = super::lockstep::branches(&p);
    let st = structure::lockstep(&q).unwrap();
    let lock = lower_structured(&native, &q, &st, options).unwrap();
    assert_eq!(lock.values.as_ref().unwrap().run(32, &[], false).output, expected, "lockstep");
}

/// A Wave32 `v_writelane_b32`/`v_readlane_b32` inside a divergent `s_cbranch_execz` region must be
/// refused by the per-lane fast path (`DIVERGENT_EXCHANGE`) so the emitter retries in lockstep;
/// otherwise inactive lanes jump over the lane write and corrupt the wave-shared VGPR stack.
#[test]
fn wave32_divergent_writelane_refuses_fast_path_and_preserves_inactive_lane_in_lockstep() {
    let body = [
        0x7E2E_0291, // v_mov_b32 v23, 17
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8A_0386, // s_mov_b32 s10, 6
        0xD4C3_000B, 0x0202_0090, // v_cmp_le_u32 s11, 16, v0 (lanes 16..31)
        0xBE8C_3C0B, // s_and_saveexec_b32 s12, s11
        0xBF88_0005, // s_cbranch_execz restore (skip 5 words)
        0xD761_0017, 0x0001_0CAA, // v_writelane_b32 v23, 42, 6
        0xD760_000D, 0x0000_1517, // v_readlane_b32 s13, v23, s10
        0x7E04_020D, // v_mov_b32 v2, s13
        0xBEFE_030C, // restore: s_mov_b32 exec_lo, s12
    ];
    let native = wave32_body_native(&body, 32);
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let options = super::Options { wave32_host: true, ..Default::default() };

    let err = lower_structured(&native, &p, &structure::structure(&p).unwrap(), options)
        .err()
        .expect("per-lane fast path must refuse divergent v_writelane_b32");
    assert!(
        matches!(err, ShaderError::Unsupported { what: super::lower::DIVERGENT_EXCHANGE, .. }),
        "unexpected refusal: {err}"
    );

    let q = super::lockstep::branches(&p);
    let st = structure::lockstep(&q).unwrap();
    let lock = lower_structured(&native, &q, &st, options).unwrap();
    let expected: Vec<u32> = (0..32).map(|lane| if lane >= 16 { 42 } else { 0 }).collect();
    assert_eq!(lock.values.as_ref().unwrap().run(32, &[], false).output, expected);
}

/// Positive control: a Wave32 `v_readlane_b32` at a reconvergence point after a divergent
/// `s_cbranch_execz` diamond is reached by all 32 lanes together and stays on the fast path.
#[test]
fn wave32_reconverged_readlane_after_divergent_diamond_stays_on_fast_path() {
    let body = [
        0x7E2E_0291, // v_mov_b32 v23, 17
        0xBE8A_0394, // s_mov_b32 s10, 20
        0xD4C3_000B, 0x0202_0090, // v_cmp_le_u32 s11, 16, v0 (lanes 16..31)
        0xBE8C_3C0B, // s_and_saveexec_b32 s12, s11
        0xBF88_0001, // s_cbranch_execz join (skip 1 word)
        0x7E2E_02AA, // v_mov_b32 v23, 42 (lanes 16..31 only)
        0xBEFE_030C, // join: s_mov_b32 exec_lo, s12 (all 32 lanes reconverge)
        0xD760_000D, 0x0000_1517, // v_readlane_b32 s13, v23, s10 (lane 20 -> 42)
        0x7E04_020D, // v_mov_b32 v2, s13
    ];
    let native = wave32_body_native(&body, 32);
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let options = super::Options { wave32_host: true, ..Default::default() };

    let fast = lower_structured(&native, &p, &structure::structure(&p).unwrap(), options)
        .expect("reconverged v_readlane_b32 must stay on fast path");
    assert_eq!(fast.values.as_ref().unwrap().run(32, &[], false).output, vec![42; 32]);
}
